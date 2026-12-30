import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize
import Rime.Ptx.Gemm
import Rime.Ptx.Storage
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
  DecodeMerge (of the parts its split takes) / PrefillForward / PrefillBackward,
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

/-- Whether Blackwell `BackwardDq` packs `dS` in disjoint TMEM columns (`dq_packs_ds_in_tmem`). -/
def dqPacksDsInTmem (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (bkv hd : Nat) : Bool :=
  match family with
  | .BlackwellTcgen05Tmem =>
    let base := hd + 2 * bkv
    if base > 512 then false
    else
      let alloc :=
        if base ≤ 32 then 32 else if base ≤ 64 then 64 else if base ≤ 128 then 128
        else if base ≤ 256 then 256 else 512
      decide (base + (bkv * mmaElemBits dtype) / 32 ≤ alloc)
  | _ => false

/-- Whether Blackwell `BackwardDq` uses asymmetric `2*K + 1*V` staging (`dq_asym_staged`). -/
def dqAsymStaged (family : codegen.legalize.NvidiaIsaFamily) (is_bwd walks_keys : Bool)
    (dtype : codegen.ir.MmaDType) (bq bkv hd dv stages : Nat) (split : Bool) : Bool :=
  is_bwd && walks_keys &&
  (match family with | .BlackwellTcgen05Tmem => true | _ => false) &&
  decide (stages = 1) && !split &&
  decide (bq = 128) && decide (bkv = 64) &&
  decide (hd > 128 ∨ dv > 128) && decide (hd ≤ 256) && decide (dv ≤ 256) &&
  dqPacksDsInTmem family dtype bkv hd

/-- Whether Blackwell split-CTA backward uses the `128x64` BF16/FP8 ping-pong layout (`split_bf16_128_bwd`). -/
def splitBf16128Bwd (family : codegen.legalize.NvidiaIsaFamily) (is_bwd walks_keys : Bool)
    (dtype : codegen.ir.MmaDType) (bq bkv hd dv : Nat)
    (key_grads query_grads adds_query_grads : Bool) (stages : Nat) (split ordered : Bool) : Bool :=
  is_bwd && !walks_keys &&
  (match family with | .BlackwellTcgen05Tmem => true | _ => false) &&
  (match dtype with | .F16 => false | _ => true) &&
  decide (stages = 1) && !split && !ordered &&
  key_grads && query_grads && !adds_query_grads &&
  decide (bq = 128) && decide (bkv = 64) &&
  decide (hd > 192) && decide (dv > 192) && decide (hd ≤ 256) && decide (dv ≤ 256) &&
  prefillSplitsKeyTile bkv hd dv key_grads

/-- Exact minimum shared memory bytes for a prefill tile (`compute_prefill_smem_for_cfg`), matching
forward (Q + KV stages + code areas + trailer) and backward (header + held + ring + P/dS or
Blackwell `split_bf16_128` / `dq_asym` / TMEM `dS` layouts, `dQ` writeback floor, `owns`, and band scratch). -/
def prefillSmemBytesMin (family : codegen.legalize.NvidiaIsaFamily) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (split : Bool) (local_q local_kv hd dv block_kv stages staged : Nat)
    (key_grads queries adds_query_grads owns keys ordered one_walk : Bool) : Nat :=
  let pv_k := prefillPvK family is_bwd dtype block_kv
  if is_bwd = true then
    let hdr := alignUp1024 (stages * 16 + 288)
    let k_al := alignedTileBytesNat dtype (block_kv * hd)
    let v_al := alignedTileBytesNat dtype (block_kv * dv)
    let kv := k_al + v_al
    let qdo := alignedTileBytesNat dtype (local_q * hd) + alignedTileBytesNat (gradDt dtype split) (local_q * dv)
    let p_al := alignedTileBytesNat dtype (local_q * block_kv)
    let base :=
      if splitBf16128Bwd family true keys dtype local_q block_kv hd dv key_grads queries adds_query_grads stages split ordered then
        max (hdr + kv + qdo + p_al) (hdr + k_al + qdo + p_al)
      else if dqAsymStaged family true keys dtype local_q block_kv hd dv stages split then
        hdr + qdo + 2 * k_al + v_al
      else if keys = true then
        hdr + qdo + stages * kv + (if dqPacksDsInTmem family dtype block_kv hd then 0 else 1) * p_al
      else
        hdr + kv + stages * qdo + (if queries = true then 2 else 0) * p_al
    let s3 := if keys = true then max base (hdr + local_q * (hd * 4 + 32)) else base
    s3 + (if owns = true then p_al else 0) + bandBytes ordered keys local_q block_kv
  else
    keyTileSets family stages staged * alignUp1024 (tileBytesNat dtype (local_kv * hd) + tileBytesNat dtype (pv_k * dv)) +
    (if one_walk = true then 1 else codeAreas family stages) * alignUp1024 (local_kv * staged) +
    alignedTileBytesNat dtype (local_q * hd) +
    alignUp1024 (stages * (ringBarrierBytes family dv staged stages + 4) + 256)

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

/-- The widest heads of `dtype` a backward's warps take whole (`wide_heads`): 128 columns, 32 of TF32. -/
def wideLimit (dtype : codegen.ir.MmaDType) : Std.U32 :=
  match dtype with
  | .Tf32 => 32#u32
  | _ => 128#u32

/-- Whether Hopper backward reduces `dQ` via TMA (`hopper_reduces_dq`): `4 * local_q * hd ≤ q_slot + do_slot`. -/
def hopperReducesDq (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (split : Bool) (local_q hd dv : Nat) : Bool :=
  match family with
  | .HopperWgmmaTma =>
    decide (local_q * hd * 4 ≤ alignedTileBytesNat dtype (local_q * hd) + alignedTileBytesNat (gradDt dtype split) (local_q * dv))
  | _ => false

/-- The shared memory of Hopper backward's optional dedicated fp32 `dQ` TMA reduction buffer (`hopper_dq_buf_bytes`). -/
def hopperDqBufBytes (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (walks_keys adds_dq split ordered : Bool) (local_q hd dv : Nat) : Nat :=
  match family with
  | .HopperWgmmaTma =>
    if walks_keys = false ∧ adds_dq = true ∧ ordered = false ∧
       hd ≤ (wideLimit dtype).val ∧ dv ≤ (wideLimit dtype).val ∧
       hopperReducesDq family dtype split local_q hd dv = true
    then alignedTileBytesNat .Tf32 (local_q * hd)
    else 0
  | _ => 0

/-- Fitted Hopper dedicated `dQ` bytes (`hopper_fitted_dq_buf_bytes`): `dq_buf` when `base + dq_buf ≤ max_smem`, else `0`. -/
def hopperFittedDqBufBytes (base dq_buf max_smem : Nat) : Nat :=
  if dq_buf > 0 ∧ base + dq_buf ≤ max_smem then dq_buf else 0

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
    (block_q = 64 ∨
      (block_q = 128 ∧ (is_bwd = false ∨ (family ≠ .HopperWgmmaTma ∧ head_dim ≤ (wideLimit dtype).val ∧ value_dim ≤ (wideLimit dtype).val))) ∨
      (block_q = 32 ∧ is_bwd = true ∧ family ≠ .HopperWgmmaTma)) ∧
    (is_bwd = true → block_kv = block_q ∨
      (block_q = 64 ∧ block_kv = 128 ∧ head_dim ≤ (wideLimit dtype).val ∧ value_dim ≤ (wideLimit dtype).val)) ∧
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

/-- The shared memory of a delta call from the output (`output_delta_resources`): zero in default coalesced vector
mode (`!accurate`), or the header and its tiles of `dO` and of `O`'s `min(bkv, bq)` rows in `accurate` mode. -/
def outputDeltaSmem (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType) (split accurate : Bool)
    (bq bkv dv : Nat) : Nat :=
  if accurate then 1024 + deltaGradBytes family dtype split (bq * dv) + alignedTileBytesNat dtype (min bkv bq * dv)
  else 0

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

/-- Whether a cached decode CTA walks at most one key tile (`walks_one_cached_tile`). -/
def walksOneCachedTile (mask : codegen.attention.AttentionMask) (tile_tokens block_kv kv_splits : Nat) : Bool :=
  match mask with
  | .SlidingWindow window_size =>
    if window_size.val = 0 ∨ tile_tokens = 0 ∨ block_kv = 0 then false
    else
      let splits := if kv_splits = 0 then 1 else kv_splits
      decide (window_size.val + tile_tokens - 1 + block_kv - 1 ≤ block_kv * splits)
  | .Full | .Causal => false

private def PrefillCandOkWalk
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (dtype : codegen.ir.MmaDType) (mask : codegen.attention.AttentionMask) (keeps : Bool) (staged : Nat)
    (values_in_key : Bool) (makes : codegen.attention.plan.BackwardMakes) (split accurate one_walk : Bool)
    (block_q block_kv head_dim value_dim stages : Std.U32)
    (res : codegen.attention.plan.PrefillResources) : Prop :=
  PrefillFamilyTilesOk facts.family dtype is_bwd block_q.val block_kv.val head_dim.val value_dim.val ∧
  (if deltaOfOutput is_bwd makes then outputDeltaSmem facts.family dtype split accurate block_q.val block_kv.val value_dim.val ≤ res.smem_bytes.val
   else
    prefillSmemBytesMin facts.family is_bwd dtype split block_q.val block_kv.val head_dim.val
      (prefillLocalDv facts.family is_bwd values_in_key dtype staged block_kv.val value_dim.val) block_kv.val
      stages.val staged (!is_bwd || makes.key_grads) (!is_bwd || makesGradients makes) (is_bwd && makes.adds_query_grads)
      (ownsProbTile facts.family block_kv.val head_dim.val value_dim.val (!is_bwd || makes.key_grads) keeps)
      (backwardWalksKeys is_bwd makes) (is_bwd && makes.ordered_band) one_walk ≤ res.smem_bytes.val) ∧
  res.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  128 ≤ res.threads_per_block.val ∧ res.threads_per_block.val ≤ 1024 ∧
  res.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  res.tmem_columns.val ≤ facts.max_tmem_columns.val ∧ res.tmem_columns.val ≤ 512 ∧
  (facts.family = .BlackwellTcgen05Tmem →
    ((deltaOfOutput is_bwd makes = false ∨ accurate = true) → 32 ≤ res.tmem_columns.val) ∧
    (is_bwd = true →
      if deltaOfOutput is_bwd makes then (accurate = true → min block_kv.val block_q.val ≤ res.tmem_columns.val)
      else prefillBwdCols block_kv.val head_dim.val value_dim.val makes.key_grads
        (makesGradients makes) makes.adds_query_grads ≤
        res.tmem_columns.val) ∧
    (is_bwd = false →
      prefillTmemNeed (walksOneTile is_bwd mask block_q.val block_kv.val) (prefillPCols dtype block_kv.val) block_q.val
        block_kv.val (valuePart false value_dim.val) stages.val ≤ res.tmem_columns.val))

private def PrefillCandOk
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_bwd : Bool) (dtype : codegen.ir.MmaDType) (mask : codegen.attention.AttentionMask) (keeps : Bool) (staged : Nat)
    (values_in_key : Bool) (makes : codegen.attention.plan.BackwardMakes) (split accurate : Bool)
    (block_q block_kv head_dim value_dim stages : Std.U32)
    (res : codegen.attention.plan.PrefillResources) : Prop :=
  PrefillCandOkWalk facts is_bwd dtype mask keeps staged values_in_key makes split accurate
    (walksOneTile is_bwd mask block_q.val block_kv.val) block_q block_kv head_dim value_dim stages res

/-- A merge's shared memory (`decode_merge_smem_bytes`): a weight a part and the carried values', in 16-byte units. -/
def mergeSmemBytes (splits : Nat) : Nat := (4 * (splits + 1) + 15) / 16 * 16

/-- Number of query-tile × head-group grid blocks of a decode-on-forward launch (`q_blks` in `plan_decode_forward`). -/
def decodeQBlks (p : codegen.attention.plan.AttentionLaunchPlan)
    (req : codegen.attention.plan.AttentionPlanRequest) : Nat :=
  let tile_tokens := p.block_q.val / p.gqa_group_tile.val
  let q_tiles := (req.seq_q.val - 1) / tile_tokens + 1
  let groups := if 1 < p.gqa_group_tile.val then p.gqa_ratio.val / p.gqa_group_tile.val else 1
  q_tiles * groups

/-- A decode call's plan on the prefill forward over its cache (`plan_decode_forward`): a forward tile the family
takes, of every resource `PrefillCandOk` bounds over a walk of all keys, packing at least one query head, with no
document ids, and a grid whose `(q_blks, batch)` pair fits CUDA's `(2^31 - 1, 65535)` limits in either natural or
swapped orientation alongside heads × splits × parts ≤ 65535. -/
def DecodeForwardOk (p : codegen.attention.plan.AttentionLaunchPlan)
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) : Prop :=
  req.has_doc_ids = false ∧ 1 ≤ p.gqa_group_tile.val ∧
  ((decodeQBlks p req ≤ 2147483647 ∧ req.batch.val ≤ 65535) ∨
   (req.batch.val ≤ 2147483647 ∧ decodeQBlks p req ≤ 65535)) ∧
  (∃ res : codegen.attention.plan.PrefillResources,
    PrefillCandOkWalk facts false req.dtype .Full req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads req.accurate
      (decide (0 < req.staged_key_bytes.val) && walksOneCachedTile req.mask (p.block_q.val / p.gqa_group_tile.val) p.block_kv.val p.kv_splits.val)
      p.block_q p.block_kv req.head_dim req.value_dim p.stages res ∧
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
  (req.kind = .PrefillForward →
    p.uses_tensor_core = true ∧
    req.page_size.val = 0 ∧
    req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.num_q_heads.val * valueParts false req.value_dim.val ≤ 65535 ∧
    req.seq_q.val ≤ 2147483647 ∧
    PrefillFamilyTilesOk facts.family req.dtype false p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val ∧
    prefillSmemBytesMin facts.family false req.dtype req.split_grads p.block_q.val p.block_kv.val p.head_dim.val
      (prefillLocalDv facts.family false req.values_in_key req.dtype req.staged_key_bytes.val p.block_kv.val p.value_dim.val)
      p.block_kv.val p.stages.val
      req.staged_key_bytes.val true true false (ownsProbTile facts.family p.block_kv.val p.head_dim.val p.value_dim.val true req.keeps_probabilities) false false
      (walksOneTile false req.mask p.block_q.val p.block_kv.val)
      ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧
      prefillTmemNeed (walksOneTile false req.mask p.block_q.val p.block_kv.val) (prefillPCols req.dtype p.block_kv.val)
        p.block_q.val p.block_kv.val (valuePart false p.value_dim.val) p.stages.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .PrefillBackward →
    p.uses_tensor_core = (!deltaOfOutput true req.makes || req.accurate) ∧
    req.page_size.val = 0 ∧
    (makesGradients req.makes = false → mmaElemBits req.dtype ≠ 8) ∧
    (if deltaOfOutput true req.makes || backwardWalksKeys true req.makes then req.batch.val * req.num_q_heads.val ≤ 65535 ∧ req.seq_q.val ≤ 2147483647
     else req.batch.val * req.num_kv_heads.val ≤ 65535 ∧ req.seq_kv.val ≤ 2147483647) ∧
    (deltaOfOutput true req.makes → p.stages.val = 1) ∧
    PrefillFamilyTilesOk facts.family req.dtype true p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val ∧
    (if deltaOfOutput true req.makes then outputDeltaSmem facts.family req.dtype req.split_grads req.accurate p.block_q.val p.block_kv.val p.value_dim.val ≤ p.smem_bytes.val
     else
      prefillSmemBytesMin facts.family true req.dtype req.split_grads p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val
        p.block_kv.val p.stages.val req.staged_key_bytes.val req.makes.key_grads (makesGradients req.makes) req.makes.adds_query_grads
        (ownsProbTile facts.family p.block_kv.val p.head_dim.val p.value_dim.val req.makes.key_grads req.keeps_probabilities)
        (backwardWalksKeys true req.makes) req.makes.ordered_band (walksOneTile true req.mask p.block_q.val p.block_kv.val)
        ≤ p.smem_bytes.val) ∧
    (facts.family = .BlackwellTcgen05Tmem →
      ((deltaOfOutput true req.makes = false ∨ req.accurate = true) → 32 ≤ p.tmem_columns.val) ∧
      (if deltaOfOutput true req.makes then (req.accurate = true → min p.block_kv.val p.block_q.val ≤ p.tmem_columns.val)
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
             | .DecodeDirect => ok true) ⦃ _ => True ⦄ := by
          cases req.kind <;> simp only [WP.spec_ok]
        -- A split call's sinks: its merge's.
        have hspl :
            (match req.kind with
             | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
             | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
             | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, true)
             | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, false)
             | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, false)) ⦃ p => p.1 = req.kind ⦄ := by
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
    codegen.attention.plan.walk_columns block_kv head_dim ⦃ o =>
      match o with
      | none => head_dim.val + 2 * block_kv.val > U32.max
      | some v => v.val = head_dim.val + 2 * block_kv.val ⦄ := by
  unfold codegen.attention.plan.walk_columns
  simp only [lift, bind_ok]
  have h2 : (2#u32 : U32).val = 2 := by decide
  cases hm : U32.checked_mul block_kv 2#u32 with
  | none =>
    have hov := U32.checked_mul_bv_spec block_kv 2#u32
    rw [hm, h2] at hov
    simp only [WP.spec_ok]
    omega
  | some two =>
    have htwo := attn_u32_checked_mul_some hm
    rw [h2] at htwo
    dsimp only
    cases ha : U32.checked_add head_dim two with
    | none =>
      have hov := U32.checked_add_bv_spec head_dim two
      rw [ha] at hov
      simp only [WP.spec_ok]
      omega
    | some v =>
      have hv := attn_u32_checked_add_some ha
      simp only [WP.spec_ok]
      omega

@[step]
private theorem dq_packs_ds_in_tmem_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (block_kv head_dim : Std.U32) :
    codegen.attention.plan.dq_packs_ds_in_tmem family dtype block_kv head_dim ⦃ b =>
      b = dqPacksDsInTmem family dtype block_kv.val head_dim.val ⦄ := by
  unfold codegen.attention.plan.dq_packs_ds_in_tmem dqPacksDsInTmem
  cases family <;> simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  step as ⟨o, ho⟩
  cases o with
  | none =>
    simp only [WP.spec_ok]
    have hgt : head_dim.val + 2 * block_kv.val > 512 := by
      have : U32.max = 4294967295 := U32.max_eq
      omega
    simp only [hgt, ↓reduceIte]
  | some base =>
    rw [← ho]
    by_cases h512 : base > 512#u32
    · simp only [h512, ↓reduceIte, WP.spec_ok]
      have hgt : base.val > 512 := by scalar_tac
      simp only [hgt, ↓reduceIte]
    · simp only [h512, ↓reduceIte]
      have hle512 : base.val ≤ 512 := by scalar_tac
      have hnotgt : ¬ base.val > 512 := by omega
      simp only [hnotgt, ↓reduceIte]
      have halloc :
          (if base ≤ 32#u32 then ok 32#u32
           else if base ≤ 64#u32 then ok 64#u32
           else if base ≤ 128#u32 then ok 128#u32
           else if base ≤ 256#u32 then ok 256#u32
           else ok 512#u32) ⦃ a =>
            a.val = (if base.val ≤ 32 then 32 else if base.val ≤ 64 then 64
                     else if base.val ≤ 128 then 128 else if base.val ≤ 256 then 256 else 512) ∧
            a.val ≤ 512 ⦄ := by
        by_cases h32 : base ≤ 32#u32
        · have h32' : base.val ≤ 32 := (UScalar.le_equiv _ _).mp h32
          simp only [h32, h32', ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide⟩
        · have h32' : ¬ base.val ≤ 32 := fun h => h32 ((UScalar.le_equiv _ _).mpr h)
          simp only [h32, h32', ↓reduceIte]
          by_cases h64 : base ≤ 64#u32
          · have h64' : base.val ≤ 64 := (UScalar.le_equiv _ _).mp h64
            simp only [h64, h64', ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide⟩
          · have h64' : ¬ base.val ≤ 64 := fun h => h64 ((UScalar.le_equiv _ _).mpr h)
            simp only [h64, h64', ↓reduceIte]
            by_cases h128 : base ≤ 128#u32
            · have h128' : base.val ≤ 128 := (UScalar.le_equiv _ _).mp h128
              simp only [h128, h128', ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide⟩
            · have h128' : ¬ base.val ≤ 128 := fun h => h128 ((UScalar.le_equiv _ _).mpr h)
              simp only [h128, h128', ↓reduceIte]
              by_cases h256 : base ≤ 256#u32
              · have h256' : base.val ≤ 256 := (UScalar.le_equiv _ _).mp h256
                simp only [h256, h256', ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide⟩
              · have h256' : ¬ base.val ≤ 256 := fun h => h256 ((UScalar.le_equiv _ _).mpr h)
                simp only [h256, h256', ↓reduceIte, WP.spec_ok]; exact ⟨by decide, by decide⟩
      apply WP.spec_bind halloc
      intro alloc ⟨ha_eq, ha_le⟩
      have hbits : codegen.ir.MmaDType.element_bits dtype ⦃ eb => eb.val = mmaElemBits dtype ∧ eb.val ≤ 32 ⦄ := by
        cases dtype <;> simp only [codegen.ir.MmaDType.element_bits, mmaElemBits, WP.spec_ok] <;> exact ⟨rfl, by decide⟩
      apply WP.spec_bind hbits
      intro eb ⟨heb_eq, heb_le⟩
      have hbkv_le : block_kv.val ≤ 256 := by omega
      have hmul_fit : block_kv.val * eb.val ≤ U32.max := by
        have : U32.max = 4294967295 := U32.max_eq
        have := Nat.mul_le_mul hbkv_le heb_le
        omega
      step as ⟨i1, hi1⟩
      have hi1_le : i1.val ≤ 8192 := by
        rw [hi1]; exact Nat.mul_le_mul hbkv_le heb_le
      step as ⟨p_cols, hp_cols⟩
      have hp_le : p_cols.val ≤ 256 := by rw [hp_cols]; omega
      have hadd_fit : base.val + p_cols.val ≤ U32.max := by
        have : U32.max = 4294967295 := U32.max_eq
        omega
      step as ⟨i2, hi2⟩
      simp only [decide_eq_decide]
      rw [UScalar.le_equiv, hi2, hp_cols, hi1, heb_eq, ha_eq]

@[step]
private theorem dq_asym_staged_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd walks_keys : Bool)
    (dtype : codegen.ir.MmaDType) (block_q block_kv head_dim value_dim stages : Std.U32)
    (split_grads : Bool) :
    codegen.attention.plan.dq_asym_staged family is_bwd walks_keys dtype block_q block_kv head_dim value_dim stages split_grads ⦃ b =>
      b = dqAsymStaged family is_bwd walks_keys dtype block_q.val block_kv.val head_dim.val value_dim.val stages.val split_grads ⦄ := by
  unfold codegen.attention.plan.dq_asym_staged dqAsymStaged
  cases is_bwd
  · simp [WP.spec_ok]
  cases walks_keys
  · simp [WP.spec_ok]
  cases family <;> simp [WP.spec_ok]
  by_cases hst : stages = 1#u32
  · simp only [hst, ↓reduceIte]
    cases split_grads
    · simp only [Bool.false_eq_true, Bool.not_false, ↓reduceIte]
      by_cases hbq : block_q = 128#u32
      · simp only [hbq, ↓reduceIte]
        by_cases hbkv : block_kv = 64#u32
        · simp only [hbkv, ↓reduceIte]
          split
          · rename_i hhd
            have hhd' : 128 < head_dim.val := by scalar_tac
            split
            · rename_i hhd2
              have hhd2' : head_dim.val ≤ 256 := by scalar_tac
              split
              · rename_i hvd2
                have hvd2' : value_dim.val ≤ 256 := by scalar_tac
                step as ⟨r, hr⟩
                simp [hr, hhd', hhd2', hvd2']
              · rename_i hvd2
                simp only [WP.spec_ok]
                have hvd2' : ¬ value_dim.val ≤ 256 := by scalar_tac
                simp [hvd2']
            · rename_i hhd2
              simp only [WP.spec_ok]
              have hhd2' : ¬ head_dim.val ≤ 256 := by scalar_tac
              simp [hhd2']
          · rename_i hhd
            have hhd' : ¬ 128 < head_dim.val := by scalar_tac
            split
            · rename_i hvd
              have hvd' : 128 < value_dim.val := by scalar_tac
              split
              · rename_i hhd2
                have hhd2' : head_dim.val ≤ 256 := by scalar_tac
                split
                · rename_i hvd2
                  have hvd2' : value_dim.val ≤ 256 := by scalar_tac
                  step as ⟨r, hr⟩
                  simp [hr, hvd', hhd2', hvd2']
                · rename_i hvd2
                  simp only [WP.spec_ok]
                  have hvd2' : ¬ value_dim.val ≤ 256 := by scalar_tac
                  simp [hvd2']
              · rename_i hhd2
                simp only [WP.spec_ok]
                have hhd2' : ¬ head_dim.val ≤ 256 := by scalar_tac
                simp [hhd2']
            · rename_i hvd
              simp only [WP.spec_ok]
              have hvd' : ¬ 128 < value_dim.val := by scalar_tac
              simp [hhd', hvd']
        · simp only [hbkv, ↓reduceIte, WP.spec_ok]
          have hbkv' : block_kv.val ≠ 64 := by scalar_tac
          simp [hbkv']
      · simp only [hbq, ↓reduceIte, WP.spec_ok]
        have hbq' : block_q.val ≠ 128 := by scalar_tac
        simp [hbq']
    · simp [WP.spec_ok]
  · simp only [hst, ↓reduceIte, WP.spec_ok]
    have hst' : stages.val ≠ 1 := by scalar_tac
    simp [hst']

@[step]
private theorem split_bf16_128_bwd_spec
    (family : codegen.legalize.NvidiaIsaFamily) (is_bwd walks_keys : Bool)
    (dtype : codegen.ir.MmaDType) (block_q block_kv head_dim value_dim : Std.U32)
    (key_grads query_grads adds_query_grads : Bool) (stages : Std.U32)
    (split_grads ordered_band : Bool) :
    codegen.attention.plan.split_bf16_128_bwd family is_bwd walks_keys dtype block_q block_kv head_dim value_dim
      key_grads query_grads adds_query_grads stages split_grads ordered_band ⦃ b =>
      b = splitBf16128Bwd family is_bwd walks_keys dtype block_q.val block_kv.val head_dim.val value_dim.val
        key_grads query_grads adds_query_grads stages.val split_grads ordered_band ⦄ := by
  unfold codegen.attention.plan.split_bf16_128_bwd splitBf16128Bwd
  cases is_bwd
  · simp [WP.spec_ok]
  cases walks_keys
  · simp only [Bool.false_eq_true, Bool.not_false, Bool.true_and, ↓reduceIte]
    cases family <;> simp [WP.spec_ok]
    cases dtype <;> simp [WP.spec_ok]
    all_goals
      by_cases hst : stages = 1#u32
      · simp only [hst, ↓reduceIte]
        cases split_grads
        · simp only [Bool.false_eq_true, Bool.not_false, ↓reduceIte]
          cases ordered_band
          · simp only [Bool.false_eq_true, Bool.not_false, ↓reduceIte]
            cases key_grads
            · simp [WP.spec_ok]
            cases query_grads
            · simp [WP.spec_ok]
            cases adds_query_grads
            · simp only [Bool.false_eq_true, Bool.not_false, ↓reduceIte]
              by_cases hbq : block_q = 128#u32
              · simp only [hbq, ↓reduceIte]
                by_cases hbkv : block_kv = 64#u32
                · simp only [hbkv, ↓reduceIte]
                  split
                  · rename_i hhd1
                    have hhd1' : 192 < head_dim.val := by scalar_tac
                    split
                    · rename_i hvd1
                      have hvd1' : 192 < value_dim.val := by scalar_tac
                      split
                      · rename_i hhd2
                        have hhd2' : head_dim.val ≤ 256 := by scalar_tac
                        split
                        · rename_i hvd2
                          have hvd2' : value_dim.val ≤ 256 := by scalar_tac
                          step as ⟨r, hr⟩
                          simp [hr, hhd1', hvd1', hhd2', hvd2']
                        · rename_i hvd2
                          simp only [WP.spec_ok]
                          have hvd2' : ¬ value_dim.val ≤ 256 := by scalar_tac
                          simp [hvd2']
                      · rename_i hhd2
                        simp only [WP.spec_ok]
                        have hhd2' : ¬ head_dim.val ≤ 256 := by scalar_tac
                        simp [hhd2']
                    · rename_i hvd1
                      simp only [WP.spec_ok]
                      have hvd1' : ¬ 192 < value_dim.val := by scalar_tac
                      simp [hvd1']
                  · rename_i hhd1
                    simp only [WP.spec_ok]
                    have hhd1' : ¬ 192 < head_dim.val := by scalar_tac
                    simp [hhd1']
                · simp only [hbkv, ↓reduceIte, WP.spec_ok]
                  have hbkv' : block_kv.val ≠ 64 := by scalar_tac
                  simp [hbkv']
              · simp only [hbq, ↓reduceIte, WP.spec_ok]
                have hbq' : block_q.val ≠ 128 := by scalar_tac
                simp [hbq']
            · simp [WP.spec_ok]
          · simp [WP.spec_ok]
        · simp [WP.spec_ok]
      · simp only [hst, ↓reduceIte, WP.spec_ok]
        have hst' : stages.val ≠ 1 := by scalar_tac
        simp [hst']
  · simp [WP.spec_ok]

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

/-- Query/dO stage slot bytes (`query_slot_bytes`), exact against `alignedTileBytesNat`. -/
@[step]
private theorem query_slot_bytes_spec
    (dtype : codegen.ir.MmaDType) (block_q head_dim value_dim : Std.U32) (split_grads : Bool) :
    codegen.attention.plan.query_slot_bytes dtype block_q head_dim value_dim split_grads ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p =>
        p.1.val = alignedTileBytesNat dtype (block_q.val * head_dim.val) ∧
        p.2.val = alignedTileBytesNat (gradDt dtype split_grads) (block_q.val * value_dim.val) ⦄ := by
  unfold codegen.attention.plan.query_slot_bytes
  simp only [lift, bind_ok]
  cases hm1 : U32.checked_mul block_q head_dim with
  | none => simp only [WP.spec_ok]
  | some q_elems =>
    have hq := attn_u32_checked_mul_some hm1
    dsimp only
    cases hm2 : U32.checked_mul block_q value_dim with
    | none => simp only [WP.spec_ok]
    | some do_elems =>
      have hdo := attn_u32_checked_mul_some hm2
      dsimp only
      step as ⟨rq, hrq⟩
      cases rq with
      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok q_slot =>
        simp only [attn_try_branch_ok, bind_ok]
        step as ⟨gdt, hgdt⟩
        step as ⟨rdo, hrdo⟩
        cases rdo with
        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok do_slot =>
          simp only [attn_try_branch_ok, bind_ok, WP.spec_ok]
          exact ⟨by rw [hrq, hq], by rw [hrdo, hgdt, hdo]⟩

/-- Hopper TMA `dQ` reduction eligibility (`hopper_reduces_dq`), exact against `hopperReducesDq`. -/
@[step]
private theorem hopper_reduces_dq_spec
    (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (block_q head_dim value_dim : Std.U32) (split_grads : Bool) :
    codegen.attention.plan.hopper_reduces_dq family dtype block_q head_dim value_dim split_grads ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b = hopperReducesDq family dtype split_grads block_q.val head_dim.val value_dim.val ⦄ := by
  unfold codegen.attention.plan.hopper_reduces_dq
  cases family
  · simp [hopperReducesDq, bind_ok]
  · simp only [bind_ok, ↓reduceIte]
    step as ⟨rs, hrs⟩
    cases rs with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok slots =>
      rcases slots with ⟨q_slot, do_slot⟩
      simp only [attn_try_branch_ok, bind_ok, lift]
      dsimp only at hrs
      change
        (match U32.checked_mul block_q head_dim with
        | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
        | some v =>
          match U32.checked_mul v 4#u32 with
          | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
          | some v1 =>
            match U32.checked_add q_slot do_slot with
            | none => ok (core.result.Result.Err codegen.attention.plan.AttentionPlanError.SmemBudgetExceeded)
            | some v2 => if v1 ≤ v2 then ok (core.result.Result.Ok true) else ok (core.result.Result.Ok false)) ⦃ _ ⦄
      cases hm1 : U32.checked_mul block_q head_dim with
      | none => simp only [WP.spec_ok]
      | some dq_elems =>
        have h1 := attn_u32_checked_mul_some hm1
        dsimp only
        have h4 : (4#u32 : U32).val = 4 := by decide
        cases hm2 : U32.checked_mul dq_elems 4#u32 with
        | none => simp only [WP.spec_ok]
        | some dq_bytes =>
          have h2 := attn_u32_checked_mul_some hm2
          rw [h4, h1] at h2
          dsimp only
          cases ha : U32.checked_add q_slot do_slot with
          | none => simp only [WP.spec_ok]
          | some stage_bytes =>
            have h3 := attn_u32_checked_add_some ha
            rw [hrs.1, hrs.2] at h3
            dsimp only
            by_cases hle : dq_bytes ≤ stage_bytes
            · have hlt : dq_bytes.val ≤ stage_bytes.val := by scalar_tac
              simp only [hle, ↓reduceIte, WP.spec_ok, hopperReducesDq]
              exact (decide_eq_true (by omega)).symm
            · have hgt : stage_bytes.val < dq_bytes.val := by scalar_tac
              simp only [hle, ↓reduceIte, WP.spec_ok, hopperReducesDq]
              exact (decide_eq_false (by omega)).symm
  · simp [hopperReducesDq, bind_ok]
  · simp [hopperReducesDq, bind_ok]

/-- Hopper backward's optional dedicated fp32 `dQ` TMA reduction buffer (`hopper_dq_buf_bytes`), as `hopperDqBufBytes` has it. -/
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
            step as ⟨rred, hrred⟩
            cases rred with
            | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
            | Ok red =>
              simp only [attn_try_branch_ok, bind_ok]
              cases red
              · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                simp only [hopperDqBufBytes, ← hrred, Bool.false_eq_true, and_false, ↓reduceIte, h0]
              · simp only [↓reduceIte, lift, bind_ok]
                cases hm : U32.checked_mul local_q head_dim with
                | none => simp only [WP.spec_ok]
                | some elems =>
                  have helems := attn_u32_checked_mul_some hm
                  step as ⟨r, hr⟩
                  cases r with
                  | Err _ => trivial
                  | Ok b =>
                    simp [hopperDqBufBytes, hr, helems, hnw.1, hnw.2, ← hrred]
          · simp only [↓reduceIte, WP.spec_ok]
            have h0 : (0#u32 : U32).val = 0 := by decide
            have hgt := hw.mp rfl
            simp only [hopperDqBufBytes]
            split_ifs <;> omega
        · simp [hopperDqBufBytes, bind_ok]
    · simp [hopperDqBufBytes, bind_ok]
  · simp [hopperDqBufBytes, bind_ok]
  · simp [hopperDqBufBytes, bind_ok]

/-- Fitted Hopper dedicated `dQ` bytes (`hopper_fitted_dq_buf_bytes`), exact against `hopperFittedDqBufBytes`. -/
@[step]
private theorem hopper_fitted_dq_buf_bytes_spec (base_bytes dq_buf max_smem_bytes : Std.U32) :
    codegen.attention.plan.hopper_fitted_dq_buf_bytes base_bytes dq_buf max_smem_bytes ⦃ r =>
      r.val = hopperFittedDqBufBytes base_bytes.val dq_buf.val max_smem_bytes.val ⦄ := by
  unfold codegen.attention.plan.hopper_fitted_dq_buf_bytes hopperFittedDqBufBytes
  have h0 : (0#u32 : U32).val = 0 := by decide
  by_cases hz : dq_buf = 0#u32
  · simp only [hz, ↓reduceIte, WP.spec_ok, h0]; split_ifs <;> omega
  · simp only [hz, ↓reduceIte]
    by_cases hgt : base_bytes > max_smem_bytes
    · simp only [hgt, ↓reduceIte, WP.spec_ok, h0]
      have : max_smem_bytes.val < base_bytes.val := by scalar_tac
      split_ifs <;> omega
    · simp only [hgt, ↓reduceIte]
      have hle : base_bytes.val ≤ max_smem_bytes.val := by scalar_tac
      step as ⟨rem, hrem⟩
      by_cases hfit : dq_buf ≤ rem
      · simp only [hfit, ↓reduceIte, WP.spec_ok]
        have : dq_buf.val ≤ rem.val := by scalar_tac
        split_ifs <;> omega
      · simp only [hfit, ↓reduceIte, WP.spec_ok, h0]
        have : rem.val < dq_buf.val := by scalar_tac
        split_ifs <;> omega

@[step]
private theorem warpgroups_hold_spec (is_hopper is_bwd wide : Bool) (rows : Std.U32) :
    codegen.attention.plan.warpgroups_hold is_hopper is_bwd wide rows ⦃ r =>
      r = true → (rows.val = 64 ∧ (is_bwd = true → wide = true → is_hopper = true)) ∨
        (rows.val = 128 ∧ (is_bwd = false ∨ (is_hopper = false ∧ wide = false))) ∨
        (rows.val = 32 ∧ is_bwd = true ∧ is_hopper = false) ⦄ := by
  unfold codegen.attention.plan.warpgroups_hold
  by_cases h64 : rows = 64#u32
  · simp only [h64, ↓reduceIte]
    cases is_hopper <;> cases is_bwd <;> cases wide <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok, WP.spec_ok] <;>
      decide
  · simp only [h64, ↓reduceIte]
    by_cases h128 : rows = 128#u32
    · simp only [h128, ↓reduceIte]
      cases is_bwd <;> cases is_hopper <;> cases wide <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
        decide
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
    · simp only [↓reduceIte]
      cases is_bwd
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]; intro h; cases h
      · simp only [↓reduceIte, WP.spec_ok]
        intro h
        rw [of_decide_eq_true h]
        exact Or.inl rfl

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
        (is_hopper = false ∧ (block_kv.val = local_q.val ∨ (wide = false ∧ local_q.val = 64 ∧ block_kv.val = 128))) ⦄ := by
  unfold codegen.attention.plan.backward_kv_ok
  cases is_hopper
  · simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases heq : block_kv = local_q
    · simp only [heq, ↓reduceIte, WP.spec_ok]; intro _; exact Or.inr ⟨trivial, Or.inl trivial⟩
    · simp only [heq, ↓reduceIte]
      cases wide
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hq64 : local_q = 64#u32
        · simp only [hq64, ↓reduceIte, WP.spec_ok, decide_eq_true_eq]
          intro hk128
          exact Or.inr ⟨trivial, Or.inr ⟨trivial, by decide, by rw [hk128]; decide⟩⟩
        · simp only [hq64, ↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
      · simp only [↓reduceIte, WP.spec_ok]; intro h; exact absurd h (by decide)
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
                        · rcases hq_ok with ⟨h, _⟩ | ⟨h, _⟩ | ⟨_, hb, _⟩
                          · exact Or.inl h
                          · exact Or.inr (Or.inl ⟨h, Or.inl rfl⟩)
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
                      rcases hq_ok with ⟨h, hnw⟩ | ⟨h, hb_or⟩ | ⟨h, _, hh⟩
                      · rcases hkv with ⟨hhop, h64 | ⟨h128, hnw0⟩⟩ | ⟨hnhop, hkv_eq | ⟨hnw0, hq64, h128⟩⟩
                        · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inl (by omega), fun hnh => ?_, fun _ hw => ?_⟩⟩
                          · first | exact absurd rfl hnh | omega
                          · first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                        · have hle : head_dim.val ≤ (wideLimit dtype).val ∧ value_dim.val ≤ (wideLimit dtype).val := by
                            have hnot : ¬ ((wideLimit dtype).val < head_dim.val ∨ (wideLimit dtype).val < value_dim.val) := by
                              intro hor; exact absurd (hwide.mpr hor) (by simp [hnw0])
                            omega
                          refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inr ⟨h, h128, hle.1, hle.2⟩, fun hnh => ?_, fun _ hw => ?_⟩⟩
                          · first | exact absurd rfl hnh | exact absurd hhop (by decide)
                          · first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                        · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inl hkv_eq, fun _ => by omega, fun _ hw => ?_⟩⟩
                          first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                        · have hle : head_dim.val ≤ (wideLimit dtype).val ∧ value_dim.val ≤ (wideLimit dtype).val := by
                            have hnot : ¬ ((wideLimit dtype).val < head_dim.val ∨ (wideLimit dtype).val < value_dim.val) := by
                              intro hor; exact absurd (hwide.mpr hor) (by simp [hnw0])
                            omega
                          refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inl h, fun _ => Or.inr ⟨hq64, h128, hle.1, hle.2⟩, fun _ => by omega, fun _ hw => ?_⟩⟩
                          first | exact Or.inr rfl | exact absurd (hnw rfl (hwide.mpr hw)) (by decide)
                      · rcases hb_or with hb | ⟨hnhop, hnw0⟩
                        · exact absurd hb (by decide)
                        · have hle : head_dim.val ≤ (wideLimit dtype).val ∧ value_dim.val ≤ (wideLimit dtype).val := by
                            have hnot : ¬ ((wideLimit dtype).val < head_dim.val ∨ (wideLimit dtype).val < value_dim.val) := by
                              intro hor; exact absurd (hwide.mpr hor) (by simp [hnw0])
                            omega
                          rcases hkv with ⟨hhop, _⟩ | ⟨_, hkv_eq | ⟨_, hq64, _⟩⟩
                          · simp at hnhop hhop
                          · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                              (fun h => nomatch h), fun _ => ⟨Or.inr (Or.inl ⟨h, Or.inr ⟨?_, hle.1, hle.2⟩⟩), fun _ => Or.inl hkv_eq, fun _ => by omega, fun _ hw => by omega⟩⟩
                            intro hhop; simp at hnhop hhop
                          · omega
                      · rcases hkv with ⟨hhop, _⟩ | ⟨_, hkv_eq | ⟨_, hq64, _⟩⟩
                        · simp at hh hhop
                        · refine ⟨by omega, by omega, by omega, by scalar_tac, fun _ => by scalar_tac, hd_mod, hv16, hvp, hvm,
                            (fun h => nomatch h), fun _ => ⟨Or.inr (Or.inr ⟨h, rfl, ?_⟩), fun _ => Or.inl hkv_eq, fun _ => by omega,
                              fun _ _ => Or.inl h⟩⟩
                          intro hhop
                          simp at hh hhop
                        · omega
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

private theorem alignUpNat_1024_eq (n : Nat) : Rime.Cute.alignUpNat n 1024 = alignUp1024 n := by
  unfold Rime.Cute.alignUpNat alignUp1024
  split_ifs <;> omega

@[step]
private theorem smem_cursor_1024_spec :
    codegen.attention.plan.smem_cursor_1024 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s => PtxSmemStorageOk s 1024 ∧ s.end.val = 0 ⦄ := by
  unfold codegen.attention.plan.smem_cursor_1024
  apply WP.spec_bind (ptx_smem_storage_new_spec 1024#u32)
  intro r hr
  cases r with
  | Err _ => rw [WP.spec_ok]; trivial
  | Ok s => rw [WP.spec_ok]; exact ⟨hr.2.2, hr.2.1⟩

@[step]
private theorem smem_reserve_spec (s : rime_ptx.rime_cute.storage.SmemStorage) (count bytes : Std.U32)
    (hs : PtxSmemStorageOk s 1024) :
    codegen.attention.plan.smem_reserve s count bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s' => PtxSmemStorageOk s' 1024 ∧
          s'.end.val = s.end.val + alignUp1024 (count.val * bytes.val) ∧
          s.end.val + count.val * bytes.val ≤ s'.end.val ⦄ := by
  unfold codegen.attention.plan.smem_reserve
  apply WP.spec_bind (ptx_smem_storage_tile_spec s count bytes 1#u32 hs)
  rintro ⟨r, s'⟩ hr
  cases r with
  | Err _ => change ok (core.result.Result.Err _) ⦃ _ ⦄; rw [WP.spec_ok]; trivial
  | Ok off =>
    dsimp only at hr
    obtain ⟨hoff, hok, heq, hle⟩ := hr
    have h1 : (1#u32 : U32).val = 1 := rfl
    rw [h1, Nat.mul_one, alignUpNat_1024_eq] at heq
    rw [hoff, h1, Nat.mul_one] at hle
    change ok (core.result.Result.Ok s') ⦃ _ ⦄
    rw [WP.spec_ok]
    exact ⟨hok, heq, hle⟩

@[step]
private theorem smem_reserve_pair_spec (s : rime_ptx.rime_cute.storage.SmemStorage) (a b : Std.U32)
    (hs : PtxSmemStorageOk s 1024) :
    codegen.attention.plan.smem_reserve_pair s a b ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s' => PtxSmemStorageOk s' 1024 ∧ s.end.val + a.val + b.val ≤ s'.end.val ⦄ := by
  unfold codegen.attention.plan.smem_reserve_pair
  apply WP.spec_bind (smem_reserve_spec s 1#u32 a hs)
  intro r hr
  cases r with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok s1 =>
    simp only [attn_try_branch_ok, bind_ok]
    apply WP.spec_mono (smem_reserve_spec s1 1#u32 b hr.1)
    intro r1 hr1
    cases r1 with
    | Err _ => trivial
    | Ok s2 =>
      have h1 : (1#u32 : U32).val = 1 := rfl
      have hle1 := hr.2.2; have hle2 := hr1.2.2
      rw [h1, Nat.one_mul] at hle1 hle2
      exact ⟨hr1.1, by omega⟩

@[step]
private theorem smem_overlay_spec (s other : rime_ptx.rime_cute.storage.SmemStorage)
    (hs : PtxSmemStorageOk s 1024) :
    codegen.attention.plan.smem_overlay s other ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s' => PtxSmemStorageOk s' 1024 ∧ s.end.val ≤ s'.end.val ∧ other.end.val ≤ s'.end.val ⦄ := by
  unfold codegen.attention.plan.smem_overlay
  apply WP.spec_bind (ptx_smem_storage_overlay_spec s other hs)
  rintro ⟨r, s'⟩ hr
  cases r with
  | Err _ => change ok (core.result.Result.Err _) ⦃ _ ⦄; rw [WP.spec_ok]; trivial
  | Ok _ =>
    dsimp only at hr
    change ok (core.result.Result.Ok s') ⦃ _ ⦄
    rw [WP.spec_ok]
    exact ⟨hr.1, hr.2.1, hr.2.2.1⟩

@[step]
private theorem bwd_split_smem_spec (base : rime_ptx.rime_cute.storage.SmemStorage)
    (k_aligned v_aligned q_bytes do_bytes p_bytes : Std.U32)
    (hbase : PtxSmemStorageOk base 1024) :
    codegen.attention.plan.bwd_split_smem base k_aligned v_aligned q_bytes do_bytes p_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s' => PtxSmemStorageOk s' 1024 ∧
          max (base.end.val + (k_aligned.val + v_aligned.val) + (q_bytes.val + do_bytes.val) + p_bytes.val)
              (base.end.val + k_aligned.val + (q_bytes.val + do_bytes.val) + p_bytes.val) ≤ s'.end.val ⦄ := by
  unfold codegen.attention.plan.bwd_split_smem
  apply WP.spec_bind (smem_reserve_pair_spec base k_aligned v_aligned hbase)
  intro r hr
  cases r with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok s1 =>
    simp only [attn_try_branch_ok, bind_ok]
    apply WP.spec_bind (smem_reserve_pair_spec s1 q_bytes do_bytes hr.1)
    intro r1 hr1
    cases r1 with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok s2 =>
      simp only [attn_try_branch_ok, bind_ok]
      apply WP.spec_bind (smem_reserve_spec s2 1#u32 p_bytes hr1.1)
      intro r2 hr2
      cases r2 with
      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok dk =>
        simp only [attn_try_branch_ok, bind_ok]
        apply WP.spec_bind (smem_reserve_pair_spec base k_aligned q_bytes hbase)
        intro r3 hr3
        cases r3 with
        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok dv1 =>
          simp only [attn_try_branch_ok, bind_ok]
          apply WP.spec_bind (smem_reserve_pair_spec dv1 do_bytes p_bytes hr3.1)
          intro r4 hr4
          cases r4 with
          | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok dv =>
            simp only [attn_try_branch_ok, bind_ok]
            apply WP.spec_mono (smem_overlay_spec dk dv hr2.1)
            intro r5 hr5
            cases r5 with
            | Err _ => trivial
            | Ok out =>
              have h1 : (1#u32 : U32).val = 1 := rfl
              have hdk := hr2.2.2; rw [h1, Nat.one_mul] at hdk
              exact ⟨hr5.1, Nat.max_le.mpr ⟨by omega, by omega⟩⟩

@[step]
private theorem bwd_tail_extra_spec
    (smem : rime_ptx.rime_cute.storage.SmemStorage)
    (cfg : codegen.attention.plan.PrefillTileConfig) (local_q : Std.U32)
    (hsmem : PtxSmemStorageOk smem 1024) :
    codegen.attention.plan.bwd_tail_extra smem cfg local_q ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok bytes =>
        let afterBand := smem.end.val + alignUp1024 (bandBytes cfg.ordered_band cfg.walks_keys local_q.val cfg.block_kv.val)
        smem.end.val + bandBytes cfg.ordered_band cfg.walks_keys local_q.val cfg.block_kv.val ≤ afterBand ∧
        afterBand +
          hopperFittedDqBufBytes afterBand
            (hopperDqBufBytes cfg.family cfg.dtype cfg.walks_keys cfg.adds_query_grads cfg.split_grads
              cfg.ordered_band local_q.val cfg.head_dim.val cfg.value_dim.val)
            cfg.max_smem_bytes.val ≤ bytes.val ⦄ := by
  unfold codegen.attention.plan.bwd_tail_extra
  have h1 : (1#u32 : U32).val = 1 := rfl
  step as ⟨rb, hrb⟩
  cases rb with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok bb =>
    simp only [attn_try_branch_ok, bind_ok]
    apply WP.spec_bind (smem_reserve_spec smem 1#u32 bb hsmem)
    intro rs1 hrs1
    cases rs1 with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok s1 =>
      simp only [attn_try_branch_ok, bind_ok]
      step as ⟨rd, hrd⟩
      cases rd with
      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok dw =>
        simp only [attn_try_branch_ok, bind_ok]
        step as ⟨base, hbase⟩
        step as ⟨db, hdb⟩
        apply WP.spec_bind (smem_reserve_spec s1 1#u32 db hrs1.1)
        intro rs2 hrs2
        cases rs2 with
        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok s2 =>
          simp only [attn_try_branch_ok, bind_ok]
          step as ⟨bytes, hbytes⟩
          have h1e := hrs1.2.1; rw [h1, Nat.one_mul, hrb] at h1e
          have h1a := hrs1.2.2; rw [h1, Nat.one_mul, hrb] at h1a
          have h2a := hrs2.2.2; rw [h1, Nat.one_mul] at h2a
          rw [hbase, h1e, hrd] at hdb
          rw [hbytes]
          exact ⟨by omega, by omega⟩

@[step]
private theorem bwd_tail_smem_spec
    (smem dq_wb : rime_ptx.rime_cute.storage.SmemStorage)
    (cfg : codegen.attention.plan.PrefillTileConfig) (local_q p_bytes : Std.U32)
    (hsmem : PtxSmemStorageOk smem 1024) (hdq : PtxSmemStorageOk dq_wb 1024) :
    codegen.attention.plan.bwd_tail_smem smem dq_wb cfg local_q p_bytes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok bytes =>
        (if cfg.walks_keys = true then
          max smem.end.val (dq_wb.end.val + local_q.val * (cfg.head_dim.val * 4 + 32))
        else smem.end.val) +
        (if ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities = true
          then p_bytes.val else 0) +
        bandBytes cfg.ordered_band cfg.walks_keys local_q.val cfg.block_kv.val ≤ bytes.val ⦄ := by
  let goalBase :=
    (if cfg.walks_keys = true then
      max smem.end.val (dq_wb.end.val + local_q.val * (cfg.head_dim.val * 4 + 32))
    else smem.end.val) +
    (if ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities = true
      then p_bytes.val else 0)
  have howns : ∀ (cur : rime_ptx.rime_cute.storage.SmemStorage), PtxSmemStorageOk cur 1024 →
      (if cfg.walks_keys = true then
        max smem.end.val (dq_wb.end.val + local_q.val * (cfg.head_dim.val * 4 + 32))
      else smem.end.val) ≤ cur.end.val →
      (do
        let b ← codegen.attention.plan.owns_probability_tile cfg.family cfg.block_kv cfg.head_dim cfg.value_dim
          cfg.key_grads cfg.keeps_probabilities
        if b then
          let r2 ← codegen.attention.plan.smem_reserve cur 1#u32 p_bytes
          let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
          match cf2 with
          | core.ops.control_flow.ControlFlow.Continue val2 =>
            codegen.attention.plan.bwd_tail_extra val2 cfg local_q
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              Std.U32 (core.convert.FromSame codegen.attention.plan.AttentionPlanError) residual
        else
          codegen.attention.plan.bwd_tail_extra cur cfg local_q) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok bytes =>
          goalBase + bandBytes cfg.ordered_band cfg.walks_keys local_q.val cfg.block_kv.val ≤ bytes.val ⦄ := by
    intro cur hcur hge
    apply WP.spec_bind (owns_probability_tile_spec cfg.family cfg.block_kv cfg.head_dim cfg.value_dim
      cfg.key_grads cfg.keeps_probabilities)
    intro owns howns_eq
    cases owns
    · simp only [Bool.false_eq_true, ↓reduceIte]
      apply WP.spec_mono (bwd_tail_extra_spec cur cfg local_q hcur)
      intro r hr; cases r with
      | Err _ => trivial
      | Ok bytes =>
        obtain ⟨hband_le, hfit_le⟩ := hr
        dsimp only [goalBase] at *
        rw [← howns_eq]; simp only [Bool.false_eq_true, ↓reduceIte]; omega
    · simp only [↓reduceIte]
      apply WP.spec_bind (smem_reserve_spec cur 1#u32 p_bytes hcur)
      intro rp hrp
      cases rp with
      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok cur1 =>
        simp only [attn_try_branch_ok, bind_ok]
        apply WP.spec_mono (bwd_tail_extra_spec cur1 cfg local_q hrp.1)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok bytes =>
          obtain ⟨hband_le, hfit_le⟩ := hr
          have h1 : (1#u32 : U32).val = 1 := rfl
          have hle := hrp.2.2; rw [h1, Nat.one_mul] at hle
          dsimp only [goalBase] at *
          rw [← howns_eq]; simp only [↓reduceIte]; omega
  unfold codegen.attention.plan.bwd_tail_smem
  split
  · rename_i hwk
    simp only [lift, bind_ok]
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
        apply WP.spec_bind (smem_reserve_spec dq_wb local_q vp hdq)
        intro r hr
        cases r with
        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok dq1 =>
          simp only [attn_try_branch_ok, bind_ok]
          apply WP.spec_bind (smem_overlay_spec smem dq1 hsmem)
          intro r1 hr1
          cases r1 with
          | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
          | Ok smem1 =>
            simp only [attn_try_branch_ok, bind_ok]
            apply WP.spec_mono (howns smem1 hr1.1 (by
              rw [ite_eq_left hwk]
              exact Nat.max_le.mpr ⟨hr1.2.1, by rw [← hvp]; exact le_trans hr.2.2 hr1.2.2⟩))
            intro r2 hr2
            cases r2 with
            | Err _ => trivial
            | Ok _ => dsimp only [goalBase] at hr2; rwa [ite_eq_left hwk] at hr2
  · rename_i hwk
    apply WP.spec_mono (howns smem hsmem (by rw [ite_eq_right hwk]))
    intro r2 hr2
    cases r2 with
    | Err _ => trivial
    | Ok _ => dsimp only [goalBase] at hr2; rwa [ite_eq_right hwk] at hr2

@[step]
private theorem prefill_fwd_smem_spec
    (cfg : codegen.attention.plan.PrefillTileConfig)
    (q_bytes local_q local_kv local_dv pv_k : Std.U32)
    (hq : q_bytes.val = alignedTileBytesNat cfg.dtype (local_q.val * cfg.head_dim.val))
    (hpvk : pv_k.val = prefillPvK cfg.family false cfg.dtype cfg.block_kv.val) :
    codegen.attention.plan.prefill_fwd_smem cfg q_bytes local_kv local_dv pv_k ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok smem =>
        prefillSmemBytesMin cfg.family false cfg.dtype cfg.split_grads
          local_q.val local_kv.val cfg.head_dim.val local_dv.val cfg.block_kv.val cfg.stages.val
          cfg.staged_key_bytes.val cfg.key_grads cfg.query_grads cfg.adds_query_grads
          (ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities)
          cfg.walks_keys cfg.ordered_band cfg.one_walk_tile ≤ smem.val ⦄ := by
  unfold codegen.attention.plan.prefill_fwd_smem
  have h1 : (1#u32 : U32).val = 1 := rfl
  have h1024 : (1024#u32 : U32).val = 1024 := by decide
  step as ⟨r0, hr0⟩
  cases r0 with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok s0 =>
    simp only [attn_try_branch_ok, bind_ok]
    apply WP.spec_bind (smem_reserve_spec s0 1#u32 q_bytes hr0.1)
    intro r1 hr1
    cases r1 with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok s1 =>
      simp only [attn_try_branch_ok, bind_ok, lift]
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
              rw [hv3, hpvk] at ho4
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
                  rw [h1024] at h6b h6c
                  have hv6_eq : v6.val = alignUp1024 v5.val := alignUp1024_eq_of_bounds h6a h6b h6c
                  dsimp only
                  step as ⟨sets, hsets⟩
                  apply WP.spec_bind (smem_reserve_spec s1 sets v6 hr1.1)
                  intro r2 hr2
                  cases r2 with
                  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                  | Ok s2 =>
                    simp only [attn_try_branch_ok, bind_ok]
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
                        have hareas_spec :
                            (if cfg.one_walk_tile = true then ok 1#u32 else codegen.attention.plan.code_areas cfg.family cfg.stages)
                            ⦃ areas => areas.val = if cfg.one_walk_tile = true then 1 else codeAreas cfg.family cfg.stages.val ⦄ := by
                          cases cfg.one_walk_tile
                          · simp only [Bool.false_eq_true, ↓reduceIte]
                            exact code_areas_spec cfg.family cfg.stages
                          · simp only [↓reduceIte, WP.spec_ok]; rfl
                        apply WP.spec_bind hareas_spec
                        intro areas hareas
                        apply WP.spec_bind (smem_reserve_spec s2 areas va hr2.1)
                        intro r3 hr3
                        cases r3 with
                        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                        | Ok s3 =>
                          simp only [attn_try_branch_ok, bind_ok]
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
                                apply WP.spec_bind (smem_reserve_spec s3 1#u32 v12 hr3.1)
                                intro r4 hr4
                                cases r4 with
                                | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                | Ok s4 =>
                                  simp only [attn_try_branch_ok, bind_ok]
                                  step as ⟨smem, hsmem⟩
                                  rw [hsmem]
                                  have hq1 := hr1.2.2; rw [h1, Nat.one_mul, hr0.2, hq] at hq1
                                  have hkv2 := hr2.2.2; rw [hsets, hv6_eq, hv5, ho2, ho4] at hkv2
                                  have hst3 := hr3.2.2; rw [hareas, hva, hvs] at hst3
                                  have htr4 := hr4.2.1; rw [h1, Nat.one_mul, hv12, hv11] at htr4
                                  unfold prefillSmemBytesMin
                                  dsimp only
                                  simp only [Bool.false_eq_true, ↓reduceIte]
                                  omega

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
          cfg.staged_key_bytes.val cfg.key_grads cfg.query_grads cfg.adds_query_grads
          (ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities)
          cfg.walks_keys cfg.ordered_band cfg.one_walk_tile ≤ smem.val ⦄ := by
  unfold codegen.attention.plan.compute_prefill_smem_for_cfg
  simp only [lift, bind_ok]
  cases hm_q : U32.checked_mul local_q cfg.head_dim with
  | none => simp only [WP.spec_ok]
  | some v =>
    have hv := attn_u32_checked_mul_some hm_q
    dsimp only
    step as ⟨r, hr⟩
    cases r with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [attn_try_branch_ok, bind_ok]
      rw [hv] at hr
      cases hisbwd : cfg.is_bwd
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hpvk_f : pv_k.val = prefillPvK cfg.family false cfg.dtype cfg.block_kv.val := by
          rw [← hisbwd]; exact hpvk
        exact prefill_fwd_smem_spec cfg val local_q local_kv local_dv pv_k hr hpvk_f
      · simp only [↓reduceIte]
        rw [hd_eq hisbwd]
        have hpvk_eq : pv_k.val = cfg.block_kv.val := by
          rw [hisbwd] at hpvk
          cases hfc : cfg.family <;> simp [prefillPvK, hfc] at hpvk <;> exact hpvk
        have h1 : (1#u32 : U32).val = 1 := rfl
        have h2 : (2#u32 : U32).val = 2 := by decide
        have h16 : (16#u32 : U32).val = 16 := by decide
        have h288 : (288#u32 : U32).val = 288 := by decide
        cases hm1 : U32.checked_mul cfg.block_kv cfg.head_dim with
        | none => simp only [WP.spec_ok]
        | some v1 =>
          have hv1 := attn_u32_checked_mul_some hm1
          dsimp only
          step as ⟨r1, hr1⟩
          cases r1 with
          | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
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
              | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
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
                  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                  | Ok val3 =>
                    simp only [attn_try_branch_ok, bind_ok]
                    rw [hv3, hpvk_eq] at hr3
                    cases hm4 : U32.checked_mul local_q cfg.value_dim with
                    | none => simp only [WP.spec_ok]
                    | some v4 =>
                      have hv4 := attn_u32_checked_mul_some hm4
                      dsimp only
                      step as ⟨md, hmd⟩
                      step as ⟨r4, hr4⟩
                      cases r4 with
                      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                      | Ok val4 =>
                        simp only [attn_try_branch_ok, bind_ok]
                        rw [hv4, hmd] at hr4
                        cases hmb : U32.checked_mul cfg.stages 16#u32 with
                        | none => simp only [WP.spec_ok]
                        | some vb =>
                          have hvb := attn_u32_checked_mul_some hmb
                          rw [h16] at hvb
                          dsimp only
                          cases hab : U32.checked_add vb 288#u32 with
                          | none => simp only [WP.spec_ok]
                          | some vh =>
                            have hvh := attn_u32_checked_add_some hab
                            rw [h288, hvb] at hvh
                            dsimp only
                            step as ⟨r5, hr5⟩
                            cases r5 with
                            | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                            | Ok s0 =>
                              simp only [attn_try_branch_ok, bind_ok]
                              apply WP.spec_bind (smem_reserve_spec s0 1#u32 vh hr5.1)
                              intro r6 hr6
                              cases r6 with
                              | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                              | Ok base =>
                                simp only [attn_try_branch_ok, bind_ok]
                                have hbase_eq : base.end.val = alignUp1024 (cfg.stages.val * 16 + 288) := by
                                  have he := hr6.2.1
                                  rw [hr5.2, h1, Nat.one_mul, hvh, Nat.zero_add] at he
                                  exact he
                                let bwdBase :=
                                  let hdrN := alignUp1024 (cfg.stages.val * 16 + 288)
                                  let kAl := alignedTileBytesNat cfg.dtype (cfg.block_kv.val * cfg.head_dim.val)
                                  let vAl := alignedTileBytesNat cfg.dtype (cfg.block_kv.val * cfg.value_dim.val)
                                  let kvN := kAl + vAl
                                  let qdoN := alignedTileBytesNat cfg.dtype (local_q.val * cfg.head_dim.val) +
                                    alignedTileBytesNat (gradDt cfg.dtype cfg.split_grads) (local_q.val * cfg.value_dim.val)
                                  let pAl := alignedTileBytesNat cfg.dtype (local_q.val * cfg.block_kv.val)
                                  if splitBf16128Bwd cfg.family true cfg.walks_keys cfg.dtype local_q.val cfg.block_kv.val
                                      cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.query_grads cfg.adds_query_grads
                                      cfg.stages.val cfg.split_grads cfg.ordered_band then
                                    max (hdrN + kvN + qdoN + pAl) (hdrN + kAl + qdoN + pAl)
                                  else if dqAsymStaged cfg.family true cfg.walks_keys cfg.dtype local_q.val cfg.block_kv.val
                                      cfg.head_dim.val cfg.value_dim.val cfg.stages.val cfg.split_grads then
                                    hdrN + qdoN + 2 * kAl + vAl
                                  else if cfg.walks_keys = true then
                                    hdrN + qdoN + cfg.stages.val * kvN +
                                      (if dqPacksDsInTmem cfg.family cfg.dtype cfg.block_kv.val cfg.head_dim.val then 0 else 1) * pAl
                                  else
                                    hdrN + kvN + cfg.stages.val * qdoN + (if cfg.query_grads = true then 2 else 0) * pAl
                                have htail : ∀ (cur : rime_ptx.rime_cute.storage.SmemStorage), PtxSmemStorageOk cur 1024 →
                                    bwdBase ≤ cur.end.val →
                                    codegen.attention.plan.bwd_tail_smem cur base cfg local_q val3 ⦃ r =>
                                      match r with
                                      | .Err _ => True
                                      | .Ok smem =>
                                        prefillSmemBytesMin cfg.family true cfg.dtype cfg.split_grads
                                          local_q.val local_kv.val cfg.head_dim.val cfg.value_dim.val cfg.block_kv.val cfg.stages.val
                                          cfg.staged_key_bytes.val cfg.key_grads cfg.query_grads cfg.adds_query_grads
                                          (ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities)
                                          cfg.walks_keys cfg.ordered_band cfg.one_walk_tile ≤ smem.val ⦄ := by
                                  intro cur hcur hge
                                  apply WP.spec_mono (bwd_tail_smem_spec cur base cfg local_q val3 hcur hr6.1)
                                  intro rt hrt
                                  cases rt with
                                  | Err _ => trivial
                                  | Ok bytes =>
                                    rw [hbase_eq, hr3] at hrt
                                    unfold prefillSmemBytesMin
                                    dsimp only [bwdBase] at hge ⊢
                                    simp only [↓reduceIte]
                                    cases hwk : cfg.walks_keys
                                    · simp only [hwk, Bool.false_eq_true, ↓reduceIte] at hge hrt ⊢
                                      omega
                                    · simp only [hwk, ↓reduceIte] at hge hrt ⊢
                                      omega
                                step as ⟨bs, hbs⟩
                                cases hsp : bs
                                · simp only [Bool.false_eq_true, ↓reduceIte]
                                  rw [hsp] at hbs
                                  step as ⟨ba, hba⟩
                                  cases hasym : ba
                                  · simp only [Bool.false_eq_true, ↓reduceIte]
                                    rw [hasym] at hba
                                    cases ha7 : U32.checked_add val1 val2 with
                                    | none => simp only [WP.spec_ok]
                                    | some kv2 =>
                                      have hkv2 := attn_u32_checked_add_some ha7
                                      dsimp only
                                      cases ha8 : U32.checked_add val val4 with
                                      | none => simp only [WP.spec_ok]
                                      | some qst =>
                                        have hqst := attn_u32_checked_add_some ha8
                                        dsimp only
                                        apply WP.spec_bind (Pₘ := fun (n : U32) =>
                                          (cfg.walks_keys = true → n.val = qst.val) ∧ (cfg.walks_keys = false → n.val = kv2.val))
                                        · split
                                          · rename_i hw; rw [WP.spec_ok]; exact ⟨fun _ => rfl, fun h' => by rw [hw] at h'; cases h'⟩
                                          · rename_i hw; rw [WP.spec_ok]; exact ⟨fun h' => absurd h' hw, fun _ => rfl⟩
                                        intro held hheld
                                        apply WP.spec_bind (Pₘ := fun (n : U32) =>
                                          (cfg.walks_keys = true → n.val = kv2.val) ∧ (cfg.walks_keys = false → n.val = qst.val))
                                        · split
                                          · rename_i hw; rw [WP.spec_ok]; exact ⟨fun _ => rfl, fun h' => by rw [hw] at h'; cases h'⟩
                                          · rename_i hw; rw [WP.spec_ok]; exact ⟨fun h' => absurd h' hw, fun _ => rfl⟩
                                        intro staged hstaged
                                        apply WP.spec_bind (Pₘ := fun (n : U32) =>
                                          (cfg.walks_keys = true → n.val = if dqPacksDsInTmem cfg.family cfg.dtype cfg.block_kv.val cfg.head_dim.val then 0 else 1) ∧
                                          (cfg.walks_keys = false → n.val = if cfg.query_grads = true then 2 else 0))
                                        · split
                                          · rename_i hw
                                            step as ⟨bt, hbt⟩
                                            split
                                            · rename_i hbt_t
                                              rw [WP.spec_ok]
                                              exact ⟨fun _ => by rw [← hbt, hbt_t]; decide, fun h' => by rw [hw] at h'; cases h'⟩
                                            · rename_i hbt_f
                                              rw [WP.spec_ok]
                                              exact ⟨fun _ => by rw [← hbt]; simp [hbt_f], fun h' => by rw [hw] at h'; cases h'⟩
                                          · rename_i hw
                                            split
                                            · rw [WP.spec_ok]; exact ⟨fun h' => absurd h' hw, fun _ => by decide⟩
                                            · rw [WP.spec_ok]; exact ⟨fun h' => absurd h' hw, fun _ => by decide⟩
                                        intro pn hpn
                                        apply WP.spec_bind (smem_reserve_spec base 1#u32 held hr6.1)
                                        intro r7 hr7
                                        cases r7 with
                                        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                        | Ok s7 =>
                                          simp only [attn_try_branch_ok, bind_ok]
                                          apply WP.spec_bind (smem_reserve_spec s7 cfg.stages staged hr7.1)
                                          intro r8 hr8
                                          cases r8 with
                                          | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                          | Ok s8 =>
                                            simp only [attn_try_branch_ok, bind_ok]
                                            apply WP.spec_bind (smem_reserve_spec s8 pn val3 hr8.1)
                                            intro r9 hr9
                                            cases r9 with
                                            | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                            | Ok s9 =>
                                              simp only [attn_try_branch_ok, bind_ok]
                                              apply htail s9 hr9.1
                                              have h7le := hr7.2.2; rw [h1, Nat.one_mul, hbase_eq] at h7le
                                              have h8le := hr8.2.2
                                              have h9le := hr9.2.2; rw [hr3] at h9le
                                              simp only [bwdBase, ← hbs, ← hba, Bool.false_eq_true, ↓reduceIte]
                                              cases hwk : cfg.walks_keys
                                              · have hh := hheld.2 hwk; have hs := hstaged.2 hwk; have hp := hpn.2 hwk
                                                rw [hkv2, hr1, hr2] at hh; rw [hqst, hr, hr4] at hs
                                                rw [hh] at h7le; rw [hs] at h8le; rw [hp] at h9le
                                                simp only [Bool.false_eq_true, ↓reduceIte]
                                                split_ifs at h9le ⊢ <;> omega
                                              · have hh := hheld.1 hwk; have hs := hstaged.1 hwk; have hp := hpn.1 hwk
                                                rw [hqst, hr, hr4] at hh; rw [hkv2, hr1, hr2] at hs
                                                rw [hh] at h7le; rw [hs] at h8le; rw [hp] at h9le
                                                simp only [↓reduceIte]
                                                split_ifs at h9le ⊢ <;> omega
                                  · simp only [↓reduceIte]
                                    rw [hasym] at hba
                                    apply WP.spec_bind (smem_reserve_pair_spec base val val4 hr6.1)
                                    intro r7 hr7
                                    cases r7 with
                                    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                    | Ok s7 =>
                                      simp only [attn_try_branch_ok, bind_ok]
                                      apply WP.spec_bind (smem_reserve_spec s7 2#u32 val1 hr7.1)
                                      intro r8 hr8
                                      cases r8 with
                                      | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                      | Ok s8 =>
                                        simp only [attn_try_branch_ok, bind_ok]
                                        apply WP.spec_bind (smem_reserve_spec s8 1#u32 val2 hr8.1)
                                        intro r9 hr9
                                        cases r9 with
                                        | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                        | Ok s9 =>
                                          simp only [attn_try_branch_ok, bind_ok]
                                          apply htail s9 hr9.1
                                          have h7le := hr7.2; rw [hbase_eq, hr, hr4] at h7le
                                          have h8le := hr8.2.2; rw [h2, hr1] at h8le
                                          have h9le := hr9.2.2; rw [h1, Nat.one_mul, hr2] at h9le
                                          simp only [bwdBase, ← hbs, ← hba, Bool.false_eq_true, ↓reduceIte]
                                          omega
                                · simp only [↓reduceIte]
                                  rw [hsp] at hbs
                                  apply WP.spec_bind (bwd_split_smem_spec base val1 val2 val val4 val3 hr6.1)
                                  intro r7 hr7
                                  cases r7 with
                                  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                                  | Ok s7 =>
                                    simp only [attn_try_branch_ok, bind_ok]
                                    apply htail s7 hr7.1
                                    have h7le := hr7.2
                                    rw [hbase_eq, hr1, hr2, hr, hr4, hr3] at h7le
                                    simp only [bwdBase, ← hbs, ↓reduceIte]
                                    exact h7le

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
          cfg.staged_key_bytes.val cfg.key_grads cfg.query_grads cfg.adds_query_grads
          (ownsProbTile cfg.family cfg.block_kv.val cfg.head_dim.val cfg.value_dim.val cfg.key_grads cfg.keeps_probabilities)
          cfg.walks_keys cfg.ordered_band cfg.one_walk_tile ≤ res.smem_bytes.val ∧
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
        have hne2 : ¬(cfg.cta_div = 2#u32) := by rw [hdiv1]; decide
        simp only [hne2, ↓reduceIte]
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
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    split_ifs <;> simp only [WP.spec_ok] <;> exact ⟨hr1, by decide, by decide, hr2.2.1, htm⟩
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
    (block_q block_kv value_dim : Std.U32) (split accurate : Bool) :
    codegen.attention.plan.output_delta_resources family dtype block_q block_kv value_dim split accurate ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => outputDeltaSmem family dtype split accurate block_q.val block_kv.val value_dim.val ≤ res.smem_bytes.val ∧
          res.threads_per_block.val = (if accurate then 128 else 512) ∧ res.tmem_columns.val ≤ 512 ∧
          (family = .BlackwellTcgen05Tmem → accurate = true →
            32 ≤ res.tmem_columns.val ∧ (min block_kv.val block_q.val ≤ 512 → min block_kv.val block_q.val ≤ res.tmem_columns.val)) ⦄ := by
  unfold codegen.attention.plan.output_delta_resources
  apply WP.spec_bind (Pₘ := fun (rows : U32) => rows.val = min block_kv.val block_q.val)
  · split
    · rename_i h; simp only [WP.spec_ok]; have : block_kv.val < block_q.val := by scalar_tac
      omega
    · rename_i h; simp only [WP.spec_ok]; have : ¬ block_kv.val < block_q.val := by scalar_tac
      omega
  intro rows hrows
  cases accurate
  · simp [WP.spec_ok, outputDeltaSmem]
  · simp only [↓reduceIte, lift, bind_ok]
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
            step as ⟨r2, hr2⟩
            cases r2 with
            | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
            | Ok s0 =>
              simp only [attn_try_branch_ok, bind_ok]
              apply WP.spec_bind (smem_reserve_spec s0 1#u32 1024#u32 hr2.1)
              intro r3 hr3
              cases r3 with
              | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
              | Ok s1 =>
                simp only [attn_try_branch_ok, bind_ok]
                apply WP.spec_bind (smem_reserve_pair_spec s1 t0 t1 hr3.1)
                intro r4 hr4
                cases r4 with
                | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
                | Ok s2 =>
                  simp only [attn_try_branch_ok, bind_ok]
                  step as ⟨v3, hv3⟩
                  have h1 : (1#u32 : U32).val = 1 := rfl
                  have h1024 : (1024#u32 : U32).val = 1024 := by decide
                  have hle1 := hr3.2.2; rw [hr2.2, h1, Nat.one_mul, h1024, Nat.zero_add] at hle1
                  have hle2 := hr4.2; rw [← hv3] at hle2
                  rw [hv] at hr0; rw [hv1, hrows] at hr1
                  have hsm : outputDeltaSmem family dtype split true block_q.val block_kv.val value_dim.val ≤ v3.val := by
                    unfold outputDeltaSmem
                    simp only [↓reduceIte]
                    omega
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
private theorem blackwell_fwd_fits_2cta_spec
    (facts : codegen.legalize.NvidiaTargetFacts)
    (cta_div block_kv tmem_columns smem_bytes : Std.U32) :
    codegen.attention.plan.blackwell_fwd_fits_2cta
      facts cta_div block_kv tmem_columns smem_bytes ⦃ b =>
      b = true ↔
        (facts.family = .BlackwellTcgen05Tmem ∧ cta_div = 1#u32 ∧ block_kv.val ≤ 64 ∧
         tmem_columns.val * 2 ≤ facts.max_tmem_columns.val ∧
         (smem_bytes.val + facts.reserved_smem_per_cta.val) * 2 ≤ facts.smem_per_sm.val) ⦄ := by
  unfold codegen.attention.plan.blackwell_fwd_fits_2cta
  cases facts.family
  · simp [WP.spec_ok]
  · simp [WP.spec_ok]
  · simp only [bind_ok, ↓reduceIte]
    by_cases h1 : cta_div = 1#u32
    · simp only [h1, ↓reduceIte]
      by_cases hkv : block_kv ≤ 64#u32
      · simp only [hkv, ↓reduceIte, lift, bind_ok]
        have htu : (UScalar.cast .U64 tmem_columns).val ≤ U32.max := by scalar_tac
        have htm2 : (UScalar.cast .U64 tmem_columns).val * (2#u64).val ≤ U64.max := by
          rw [U32.max_eq] at htu; rw [U64.max_eq]; scalar_tac
        step as ⟨it2, hit2⟩
        by_cases h3 : it2 ≤ UScalar.cast .U64 facts.max_tmem_columns
        · simp only [h3, ↓reduceIte]
          have h1u : (UScalar.cast .U64 smem_bytes).val ≤ U32.max := by scalar_tac
          have h2u : (UScalar.cast .U64 facts.reserved_smem_per_cta).val ≤ U32.max := by scalar_tac
          have hadd : (UScalar.cast .U64 smem_bytes).val + (UScalar.cast .U64 facts.reserved_smem_per_cta).val ≤ U64.max := by
            rw [U32.max_eq] at h1u h2u; rw [U64.max_eq]; omega
          step as ⟨i2, hi2⟩
          have hmul : i2.val * (2#u64).val ≤ U64.max := by
            rw [U32.max_eq] at h1u h2u; rw [U64.max_eq]; scalar_tac
          step as ⟨i3, hi3⟩
          have hval : i3.val = (smem_bytes.val + facts.reserved_smem_per_cta.val) * 2 := by scalar_tac
          have hsm : (UScalar.cast .U64 facts.smem_per_sm).val = facts.smem_per_sm.val := by scalar_tac
          have hkv_le : block_kv.val ≤ 64 := by scalar_tac
          have htmem : tmem_columns.val * 2 ≤ facts.max_tmem_columns.val := by
            have : it2.val ≤ (UScalar.cast .U64 facts.max_tmem_columns).val := by scalar_tac
            scalar_tac
          by_cases h4 : i3 ≤ UScalar.cast .U64 facts.smem_per_sm
          · have hle : (smem_bytes.val + facts.reserved_smem_per_cta.val) * 2 ≤ facts.smem_per_sm.val := by
              have : i3.val ≤ (UScalar.cast .U64 facts.smem_per_sm).val := by scalar_tac
              omega
            simp [h4, hkv_le, htmem, hle]
          · have hgt : ¬((smem_bytes.val + facts.reserved_smem_per_cta.val) * 2 ≤ facts.smem_per_sm.val) := by
              have : ¬(i3.val ≤ (UScalar.cast .U64 facts.smem_per_sm).val) := by scalar_tac
              omega
            simp [h4, hgt]
        · have hnt : ¬(tmem_columns.val * 2 ≤ facts.max_tmem_columns.val) := by
            have : ¬(it2.val ≤ (UScalar.cast .U64 facts.max_tmem_columns).val) := by scalar_tac
            scalar_tac
          simp [h3, hnt, WP.spec_ok]
      · have hnkv : ¬(block_kv.val ≤ 64) := by scalar_tac
        simp [hkv, hnkv, WP.spec_ok]
    · simp [h1, WP.spec_ok]
  · simp [WP.spec_ok]

@[step]
private theorem blackwell_fwd_promote_2cta_threads_spec
    (facts : codegen.legalize.NvidiaTargetFacts)
    (cta_div block_kv threads_per_block tmem_columns smem_bytes : Std.U32) :
    codegen.attention.plan.blackwell_fwd_promote_2cta_threads
      facts cta_div block_kv threads_per_block tmem_columns smem_bytes ⦃ t =>
      (facts.family = .BlackwellTcgen05Tmem ∧ cta_div = 1#u32 ∧ block_kv.val ≤ 64 ∧
       threads_per_block = 192#u32 ∧ tmem_columns.val * 2 ≤ facts.max_tmem_columns.val ∧
       (smem_bytes.val + facts.reserved_smem_per_cta.val) * 2 ≤ facts.smem_per_sm.val ∧
       ¬(tmem_columns.val * 3 ≤ facts.max_tmem_columns.val ∧
         (smem_bytes.val + facts.reserved_smem_per_cta.val) * 3 ≤ facts.smem_per_sm.val) →
       t = 256#u32) ∧
      (¬(facts.family = .BlackwellTcgen05Tmem ∧ cta_div = 1#u32 ∧ block_kv.val ≤ 64 ∧
         threads_per_block = 192#u32 ∧ tmem_columns.val * 2 ≤ facts.max_tmem_columns.val ∧
         (smem_bytes.val + facts.reserved_smem_per_cta.val) * 2 ≤ facts.smem_per_sm.val ∧
         ¬(tmem_columns.val * 3 ≤ facts.max_tmem_columns.val ∧
           (smem_bytes.val + facts.reserved_smem_per_cta.val) * 3 ≤ facts.smem_per_sm.val)) →
       t = threads_per_block) ∧
      (t = threads_per_block ∨ t = 256#u32) ⦄ := by
  unfold codegen.attention.plan.blackwell_fwd_promote_2cta_threads
  by_cases h2 : threads_per_block = 192#u32
  · simp only [h2, ↓reduceIte]
    step as ⟨b2, hb2⟩
    cases b2
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      refine ⟨fun h => ?_, by simp, by simp⟩
      have := hb2.mpr
      simp_all
    · have hf2 := hb2.mp rfl
      simp only [↓reduceIte, lift, bind_ok]
      have htu : (UScalar.cast .U64 tmem_columns).val ≤ U32.max := by scalar_tac
      have htm3 : (UScalar.cast .U64 tmem_columns).val * (3#u64).val ≤ U64.max := by
        rw [U32.max_eq] at htu; rw [U64.max_eq]; scalar_tac
      step as ⟨it3, hit3⟩
      by_cases h3 : it3 ≤ UScalar.cast .U64 facts.max_tmem_columns
      · simp only [h3, ↓reduceIte]
        have h1u : (UScalar.cast .U64 smem_bytes).val ≤ U32.max := by scalar_tac
        have h2u : (UScalar.cast .U64 facts.reserved_smem_per_cta).val ≤ U32.max := by scalar_tac
        have hadd : (UScalar.cast .U64 smem_bytes).val + (UScalar.cast .U64 facts.reserved_smem_per_cta).val ≤ U64.max := by
          rw [U32.max_eq] at h1u h2u; rw [U64.max_eq]; omega
        step as ⟨i2, hi2⟩
        have hmul : i2.val * (3#u64).val ≤ U64.max := by
          rw [U32.max_eq] at h1u h2u; rw [U64.max_eq]; scalar_tac
        step as ⟨i3, hi3⟩
        have hval : i3.val = (smem_bytes.val + facts.reserved_smem_per_cta.val) * 3 := by scalar_tac
        have hsm : (UScalar.cast .U64 facts.smem_per_sm).val = facts.smem_per_sm.val := by scalar_tac
        have ht3 : tmem_columns.val * 3 ≤ facts.max_tmem_columns.val := by
          have : it3.val ≤ (UScalar.cast .U64 facts.max_tmem_columns).val := by scalar_tac
          scalar_tac
        by_cases h4 : i3 ≤ UScalar.cast .U64 facts.smem_per_sm
        · have hle3 : (smem_bytes.val + facts.reserved_smem_per_cta.val) * 3 ≤ facts.smem_per_sm.val := by
            have : i3.val ≤ (UScalar.cast .U64 facts.smem_per_sm).val := by scalar_tac
            omega
          simp [h4, ht3, hle3, WP.spec_ok]
        · have hgt3 : ¬((smem_bytes.val + facts.reserved_smem_per_cta.val) * 3 ≤ facts.smem_per_sm.val) := by
            have : ¬(i3.val ≤ (UScalar.cast .U64 facts.smem_per_sm).val) := by scalar_tac
            omega
          simp [h4, hgt3, hf2.1, hf2.2.1, hf2.2.2.1, hf2.2.2.2.1, hf2.2.2.2.2, WP.spec_ok]
      · have hnt3 : ¬(tmem_columns.val * 3 ≤ facts.max_tmem_columns.val) := by
          have : ¬(it3.val ≤ (UScalar.cast .U64 facts.max_tmem_columns).val) := by scalar_tac
          scalar_tac
        simp [h3, hnt3, hf2.1, hf2.2.1, hf2.2.2.1, hf2.2.2.2.1, hf2.2.2.2.2, WP.spec_ok]
  · simp [h2, WP.spec_ok]

private theorem walks_one_cached_tile_spec
    (mask : codegen.attention.AttentionMask) (tile_tokens block_kv kv_splits : Std.U32) :
    codegen.attention.plan.walks_one_cached_tile mask tile_tokens block_kv kv_splits ⦃ b =>
      b = walksOneCachedTile mask tile_tokens.val block_kv.val kv_splits.val ⦄ := by
  unfold codegen.attention.plan.walks_one_cached_tile walksOneCachedTile
  cases mask with
  | Full | Causal => simp only [WP.spec_ok]
  | SlidingWindow window_size =>
    dsimp only
    by_cases hw : window_size = 0#u32
    · simp [hw]
    · by_cases ht : tile_tokens = 0#u32
      · simp [hw, ht]
      · by_cases hb : block_kv = 0#u32
        · simp [hw, ht, hb]
        · have hw0 : window_size.val ≠ 0 := by scalar_tac
          have ht0 : tile_tokens.val ≠ 0 := by scalar_tac
          have hb0 : block_kv.val ≠ 0 := by scalar_tac
          simp only [hw, ht, hb, hw0, ht0, hb0, or_self, ↓reduceIte, lift, bind_ok]
          have hu32 : U32.max = 4294967295 := U32.max_eq
          have hu64 : U64.max = 18446744073709551615 := U64.max_eq
          have h1 : (1#u64 : U64).val = 1 := rfl
          have hws_le : window_size.val ≤ 4294967295 := by scalar_tac
          have htt_le : tile_tokens.val ≤ 4294967295 := by scalar_tac
          have hbk_le : block_kv.val ≤ 4294967295 := by scalar_tac
          have hks_le : kv_splits.val ≤ 4294967295 := by scalar_tac
          by_cases hsp : kv_splits = 0#u32
          · simp only [hsp, ↓reduceIte]
            step*
          · have hsp0 : kv_splits.val ≠ 0 := by scalar_tac
            simp only [hsp, hsp0, ↓reduceIte]
            step*

private theorem try_prefill_candidate_walk_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (mask : codegen.attention.AttentionMask)
    (block_q block_kv head_dim value_dim stages : Std.U32) (keeps : Bool) (staged : Std.U32) (values_in_key : Bool)
    (makes : codegen.attention.plan.BackwardMakes) (split accurate one_walk_tile : Bool) :
    codegen.attention.plan.try_prefill_candidate_walk facts is_bwd dtype mask block_q block_kv head_dim value_dim stages
      keeps staged values_in_key makes split accurate one_walk_tile ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => PrefillCandOkWalk facts is_bwd dtype mask keeps staged.val values_in_key makes split accurate
          one_walk_tile block_q block_kv head_dim value_dim stages res ⦄ := by
  unfold codegen.attention.plan.try_prefill_candidate_walk
  step as ⟨rv, hrv⟩
  cases rv with
  | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok _ =>
    simp only [attn_try_branch_ok, bind_ok]
    -- The checks every candidate's resources pass, then the contract of what they bound.
    have hchecks : ∀ (res : codegen.attention.plan.PrefillResources),
        (if deltaOfOutput is_bwd makes then outputDeltaSmem facts.family dtype split accurate block_q.val block_kv.val value_dim.val ≤ res.smem_bytes.val
         else
          prefillSmemBytesMin facts.family is_bwd dtype split block_q.val block_kv.val head_dim.val
            (prefillLocalDv facts.family is_bwd values_in_key dtype staged.val block_kv.val value_dim.val) block_kv.val
            stages.val staged.val (!is_bwd || makes.key_grads) (!is_bwd || makesGradients makes) (is_bwd && makes.adds_query_grads)
            (ownsProbTile facts.family block_kv.val head_dim.val value_dim.val (!is_bwd || makes.key_grads) keeps)
            (backwardWalksKeys is_bwd makes) (is_bwd && makes.ordered_band) one_walk_tile ≤ res.smem_bytes.val) →
        128 ≤ res.threads_per_block.val → res.threads_per_block.val ≤ 1024 → res.tmem_columns.val ≤ 512 →
        (facts.family = .BlackwellTcgen05Tmem →
          ((deltaOfOutput is_bwd makes = false ∨ accurate = true) → 32 ≤ res.tmem_columns.val) ∧
          (is_bwd = true →
            if deltaOfOutput is_bwd makes then (accurate = true → min block_kv.val block_q.val ≤ res.tmem_columns.val)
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
          | .Ok res => PrefillCandOkWalk facts is_bwd dtype mask keeps staged.val values_in_key makes split accurate
              one_walk_tile block_q block_kv head_dim value_dim stages res ⦄ := by
      intro res hsm h128 h1024 h512 hbw
      by_cases hsmx : res.smem_bytes > facts.max_smem_bytes
      · simp only [hsmx, ↓reduceIte, WP.spec_ok]
      · simp only [hsmx, ↓reduceIte]
        by_cases htmx : res.tmem_columns > facts.max_tmem_columns
        · simp only [htmx, ↓reduceIte, WP.spec_ok]
        · simp only [htmx, ↓reduceIte]
          by_cases htpx : res.threads_per_block > facts.max_threads_per_block
          · simp only [htpx, ↓reduceIte, WP.spec_ok]
          · simp only [htpx, ↓reduceIte, WP.spec_ok, PrefillCandOkWalk]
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
              one_tile, one_walk_tile, walks_keys := false, key_grads := true, query_grads := true, adds_query_grads := false,
              keeps_probabilities := keeps, staged_key_bytes := staged, values_in_key, split_grads := split,
              ordered_band := false, max_smem_bytes := facts.max_smem_bytes } rfl)
        intro rr hrr
        cases rr with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok res =>
          simp only [attn_try_branch_ok, bind_ok]
          step as ⟨t2, _, _, ht2⟩
          have ht128 : 128 ≤ t2.val := by
            rcases ht2 with rfl | rfl
            · exact hrr.2.1
            · decide
          have ht1024 : t2.val ≤ 1024 := by
            rcases ht2 with rfl | rfl
            · exact hrr.2.2.1
            · decide
          apply hchecks { res with threads_per_block := t2 }
            (by simpa [deltaOfOutput, backwardWalksKeys] using hrr.1) ht128 ht1024 hrr.2.2.2.1
          intro hbw
          obtain ⟨h32, _, hf⟩ := hrr.2.2.2.2 hbw
          exact ⟨fun _ => h32, fun h => absurd h (by decide), fun _ => hone ▸ hf rfl⟩
      · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
        step as ⟨one_tile, hone⟩
        step as ⟨wk, hwk⟩
        step as ⟨mg, hmg⟩
        subst hmg
        apply WP.spec_bind
          (derive_prefill_resources_spec
            { family := facts.family, is_bwd := true, dtype, block_q, block_kv, head_dim, value_dim, stages, cta_div := 1#u32,
              one_tile, one_walk_tile, walks_keys := wk, key_grads := makes.key_grads,
              query_grads := makesGradients makes,
              adds_query_grads := makes.adds_query_grads, keeps_probabilities := keeps, staged_key_bytes := staged,
              values_in_key, split_grads := split, ordered_band := makes.ordered_band,
              max_smem_bytes := facts.max_smem_bytes } rfl)
        intro rr hrr
        cases rr with
        | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
        | Ok res =>
          simp only [attn_try_branch_ok, bind_ok]
          apply hchecks res (by rw [← hb, ← hwk]; simpa using hrr.1) hrr.2.1 hrr.2.2.1 hrr.2.2.2.1
          intro hbw
          obtain ⟨h32, hbc, _⟩ := hrr.2.2.2.2 hbw
          exact ⟨fun _ => h32, fun _ => by rw [← hb]; simpa using hbc rfl, fun h => absurd h (by decide)⟩
    · -- A delta of the output alone: its own kernel's resources.
      have hbwd : is_bwd = true := by
        cases is_bwd
        · simp [deltaOfOutput] at hb
        · rfl
      subst hbwd
      simp only [↓reduceIte]
      apply WP.spec_bind (output_delta_resources_spec facts.family dtype block_q block_kv value_dim split accurate)
      intro rr hrr
      cases rr with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok res =>
        simp only [attn_try_branch_ok, bind_ok]
        obtain ⟨hsm, hthr, h512, hbw⟩ := hrr
        apply hchecks res (by rw [← hb]; simpa using hsm) (by cases accurate <;> simp at hthr <;> omega) (by cases accurate <;> simp at hthr <;> omega) h512
        intro hb'
        refine ⟨fun hor => ?_, fun _ => by rw [← hb]; simpa using fun ha => (hbw hb' ha).2 (by omega), fun h => absurd h (by decide)⟩
        rcases hor with hno | ha
        · rw [← hb] at hno; cases hno
        · exact (hbw hb' ha).1

@[step]
private theorem try_prefill_candidate_spec
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (dtype : codegen.ir.MmaDType) (mask : codegen.attention.AttentionMask)
    (block_q block_kv head_dim value_dim stages : Std.U32) (keeps : Bool) (staged : Std.U32) (values_in_key : Bool)
    (makes : codegen.attention.plan.BackwardMakes) (split accurate : Bool) :
    codegen.attention.plan.try_prefill_candidate facts is_bwd dtype mask block_q block_kv head_dim value_dim stages
      keeps staged values_in_key makes split accurate ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => PrefillCandOk facts is_bwd dtype mask keeps staged.val values_in_key makes split accurate block_q block_kv head_dim value_dim stages res ⦄ := by
  unfold codegen.attention.plan.try_prefill_candidate
  step as ⟨ow, how⟩
  rw [how]
  exact try_prefill_candidate_walk_spec facts is_bwd dtype mask block_q block_kv head_dim value_dim stages
    keeps staged values_in_key makes split accurate (walksOneTile is_bwd mask block_q.val block_kv.val)

private theorem wp_spec_with_eq {α : Type} {m : Result α} {P : α → Prop}
    (h : m ⦃ P ⦄) : m ⦃ x => P x ∧ m = ok x ⦄ := by
  cases hm : m with
  | ok v =>
    rw [hm, WP.spec_ok] at h ⊢
    exact ⟨h, rfl⟩
  | fail _ => simp [hm] at h
  | div => simp [hm] at h

/-- `decode_packed_heads` always succeeds and returns at least 1. -/
private theorem decode_packed_heads_pos (gqa_ratio rows : Std.U32) :
    codegen.attention.plan.decode_packed_heads gqa_ratio rows ⦃ p => 1 ≤ p.val ∧ p.val ≤ max rows.val 1 ⦄ := by
  unfold codegen.attention.plan.decode_packed_heads
  have hinit : (if gqa_ratio < rows then ok gqa_ratio else ok rows) ⦃ s => s.val ≤ rows.val ⦄ := by
    split
    · exact (WP.spec_ok _).mpr (by scalar_tac)
    · exact (WP.spec_ok _).mpr (le_refl _)
  apply WP.spec_bind hinit
  intro start hstart
  apply WP.spec_bind (Pₘ := fun p => p.val ≤ rows.val)
  · unfold codegen.attention.plan.decode_packed_heads_loop
    apply loop.spec_decr_nat (fun (p : Std.U32) => p.val) (fun p => p.val ≤ rows.val)
    · intro p hle
      unfold codegen.attention.plan.decode_packed_heads_loop.body
      split
      · rename_i hgt
        have hgt' : 1 < p.val := by scalar_tac
        step as ⟨b, _⟩
        split
        · exact (WP.spec_ok _).mpr hle
        · step as ⟨p1, hp1⟩
          exact ⟨by omega, by omega⟩
      · exact (WP.spec_ok _).mpr hle
    · exact hstart
  · intro p hp
    split
    · exact (WP.spec_ok _).mpr ⟨by decide, by scalar_tac⟩
    · rename_i hne
      have hp1 : 1 ≤ p.val := by scalar_tac
      exact (WP.spec_ok _).mpr ⟨hp1, by omega⟩

/-- A decode's tile packs at least one query head and at most its rows (`decode_packed_heads`). -/
@[step]
private theorem decode_packed_heads_spec (gqa_ratio rows : Std.U32) (hrows : 1 ≤ rows.val) :
    codegen.attention.plan.decode_packed_heads gqa_ratio rows ⦃ p => 1 ≤ p.val ∧ p.val ≤ rows.val ⦄ :=
  WP.spec_mono (decode_packed_heads_pos gqa_ratio rows) (fun _ h => ⟨h.1, by omega⟩)

/-- `decode_kv_splits` always returns at least 1, returns 1 on `DecodeDirect`, and honors positive
`requested_splits` on `DecodeSplitKv`. -/
private theorem decode_kv_splits_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (gqa_ratio packed block_q block_kv : Std.U32) :
    codegen.attention.plan.decode_kv_splits req facts gqa_ratio packed block_q block_kv ⦃ k =>
      1 ≤ k.val ∧ (req.kind = .DecodeDirect → k.val = 1) ∧
      (req.kind = .DecodeSplitKv → req.requested_splits.val > 0 → k = req.requested_splits) ⦄ := by
  unfold codegen.attention.plan.decode_kv_splits
  cases hkind : req.kind <;> dsimp only
  · -- PrefillForward
    by_cases hreq : req.requested_splits > 0#u32
    · simp only [hreq, ↓reduceIte, WP.spec_ok]
      exact ⟨by scalar_tac, fun h => by cases h, fun h => by cases h⟩
    · simp only [hreq, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases hp : packed > 0#u32
        · simp only [hp, ↓reduceIte]; step*; trivial
        · simp only [hp, ↓reduceIte, WP.spec_ok]
      intro tile_tokens _
      by_cases h0 : tile_tokens = 0#u32
      · simp only [h0, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
      · simp only [h0, ↓reduceIte]
        by_cases hsq : req.seq_q = 0#u32
        · simp only [hsq, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
        · simp only [hsq, ↓reduceIte]
          by_cases hskv : req.seq_kv = 0#u32
          · simp only [hskv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
          · simp only [hskv, ↓reduceIte]
            by_cases hbkv : block_kv = 0#u32
            · simp only [hbkv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
            · simp only [hbkv, ↓reduceIte, lift, bind_ok]
              have htok_pos : (UScalar.cast .U64 tile_tokens).val ≠ 0 := by scalar_tac
              have hseq_pos : 1 ≤ (UScalar.cast .U64 req.seq_q).val := by scalar_tac
              step as ⟨i1, hi1⟩
              step as ⟨i3, hi3⟩
              have hi3_le : i3.val ≤ i1.val := by rw [hi3]; exact Nat.div_le_self _ _
              step as ⟨q_tiles, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · by_cases hgt : packed > 1#u32
                · simp only [hgt, ↓reduceIte]; step*; trivial
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
              intro groups _
              step as ⟨q_blks, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · split <;> simp only [WP.spec_ok]
              intro heads _
              step as ⟨part_ctas⟩
              step as ⟨c1, _⟩
              step as ⟨c2, _⟩
              step as ⟨ctas, _⟩
              have hskv_pos : 1 ≤ req.seq_kv.val := by scalar_tac
              have hbkv_pos : 1 ≤ block_kv.val := by scalar_tac
              step as ⟨i12, hi12⟩
              step as ⟨i13, hi13⟩
              have hi13_le : i13.val ≤ i12.val := by rw [hi13]; exact Nat.div_le_self _ _
              have hseq_le : req.seq_kv.val ≤ U32.max := by scalar_tac
              have htiles_fit : i13.val + 1 ≤ U32.max := by omega
              step as ⟨tiles, _⟩
              apply WP.spec_bind (u32_saturating_mul_spec facts.multiprocessors 2#u32)
              intro wave _
              apply WP.spec_mono (Rime.Facts.split_parts_spec _ tiles 1#u32 _ wave)
              intro k hk
              exact ⟨hk.1, fun h => by cases h, fun h => by cases h⟩
  · -- PrefillBackward
    by_cases hreq : req.requested_splits > 0#u32
    · simp only [hreq, ↓reduceIte, WP.spec_ok]
      exact ⟨by scalar_tac, fun h => by cases h, fun h => by cases h⟩
    · simp only [hreq, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases hp : packed > 0#u32
        · simp only [hp, ↓reduceIte]; step*; trivial
        · simp only [hp, ↓reduceIte, WP.spec_ok]
      intro tile_tokens _
      by_cases h0 : tile_tokens = 0#u32
      · simp only [h0, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
      · simp only [h0, ↓reduceIte]
        by_cases hsq : req.seq_q = 0#u32
        · simp only [hsq, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
        · simp only [hsq, ↓reduceIte]
          by_cases hskv : req.seq_kv = 0#u32
          · simp only [hskv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
          · simp only [hskv, ↓reduceIte]
            by_cases hbkv : block_kv = 0#u32
            · simp only [hbkv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
            · simp only [hbkv, ↓reduceIte, lift, bind_ok]
              have htok_pos : (UScalar.cast .U64 tile_tokens).val ≠ 0 := by scalar_tac
              have hseq_pos : 1 ≤ (UScalar.cast .U64 req.seq_q).val := by scalar_tac
              step as ⟨i1, hi1⟩
              step as ⟨i3, hi3⟩
              have hi3_le : i3.val ≤ i1.val := by rw [hi3]; exact Nat.div_le_self _ _
              step as ⟨q_tiles, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · by_cases hgt : packed > 1#u32
                · simp only [hgt, ↓reduceIte]; step*; trivial
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
              intro groups _
              step as ⟨q_blks, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · split <;> simp only [WP.spec_ok]
              intro heads _
              step as ⟨part_ctas⟩
              step as ⟨c1, _⟩
              step as ⟨c2, _⟩
              step as ⟨ctas, _⟩
              have hskv_pos : 1 ≤ req.seq_kv.val := by scalar_tac
              have hbkv_pos : 1 ≤ block_kv.val := by scalar_tac
              step as ⟨i12, hi12⟩
              step as ⟨i13, hi13⟩
              have hi13_le : i13.val ≤ i12.val := by rw [hi13]; exact Nat.div_le_self _ _
              have hseq_le : req.seq_kv.val ≤ U32.max := by scalar_tac
              have htiles_fit : i13.val + 1 ≤ U32.max := by omega
              step as ⟨tiles, _⟩
              apply WP.spec_bind (u32_saturating_mul_spec facts.multiprocessors 2#u32)
              intro wave _
              apply WP.spec_mono (Rime.Facts.split_parts_spec _ tiles 1#u32 _ wave)
              intro k hk
              exact ⟨hk.1, fun h => by cases h, fun h => by cases h⟩
  · -- DecodeSplitKv
    by_cases hreq : req.requested_splits > 0#u32
    · simp only [hreq, ↓reduceIte, WP.spec_ok]
      exact ⟨by scalar_tac, fun h => by cases h, fun _ _ => rfl⟩
    · simp only [hreq, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases hp : packed > 0#u32
        · simp only [hp, ↓reduceIte]; step*; trivial
        · simp only [hp, ↓reduceIte, WP.spec_ok]
      intro tile_tokens _
      by_cases h0 : tile_tokens = 0#u32
      · simp only [h0, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun _ hpos => absurd hpos (by scalar_tac)⟩
      · simp only [h0, ↓reduceIte]
        by_cases hsq : req.seq_q = 0#u32
        · simp only [hsq, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun _ hpos => absurd hpos (by scalar_tac)⟩
        · simp only [hsq, ↓reduceIte]
          by_cases hskv : req.seq_kv = 0#u32
          · simp only [hskv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun _ hpos => absurd hpos (by scalar_tac)⟩
          · simp only [hskv, ↓reduceIte]
            by_cases hbkv : block_kv = 0#u32
            · simp only [hbkv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun _ hpos => absurd hpos (by scalar_tac)⟩
            · simp only [hbkv, ↓reduceIte, lift, bind_ok]
              have htok_pos : (UScalar.cast .U64 tile_tokens).val ≠ 0 := by scalar_tac
              have hseq_pos : 1 ≤ (UScalar.cast .U64 req.seq_q).val := by scalar_tac
              step as ⟨i1, hi1⟩
              step as ⟨i3, hi3⟩
              have hi3_le : i3.val ≤ i1.val := by rw [hi3]; exact Nat.div_le_self _ _
              step as ⟨q_tiles, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · by_cases hgt : packed > 1#u32
                · simp only [hgt, ↓reduceIte]; step*; trivial
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
              intro groups _
              step as ⟨q_blks, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · split <;> simp only [WP.spec_ok]
              intro heads _
              step as ⟨part_ctas⟩
              step as ⟨c1, _⟩
              step as ⟨c2, _⟩
              step as ⟨ctas, _⟩
              have hskv_pos : 1 ≤ req.seq_kv.val := by scalar_tac
              have hbkv_pos : 1 ≤ block_kv.val := by scalar_tac
              step as ⟨i12, hi12⟩
              step as ⟨i13, hi13⟩
              have hi13_le : i13.val ≤ i12.val := by rw [hi13]; exact Nat.div_le_self _ _
              have hseq_le : req.seq_kv.val ≤ U32.max := by scalar_tac
              have htiles_fit : i13.val + 1 ≤ U32.max := by omega
              step as ⟨tiles, _⟩
              apply WP.spec_bind (u32_saturating_mul_spec facts.multiprocessors 2#u32)
              intro wave _
              apply WP.spec_mono (Rime.Facts.split_parts_spec _ tiles 1#u32 _ wave)
              intro k hk
              exact ⟨hk.1, fun h => by cases h, fun _ hpos => absurd hpos (by scalar_tac)⟩
  · -- DecodeMerge
    by_cases hreq : req.requested_splits > 0#u32
    · simp only [hreq, ↓reduceIte, WP.spec_ok]
      exact ⟨by scalar_tac, fun h => by cases h, fun h => by cases h⟩
    · simp only [hreq, ↓reduceIte]
      apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
      · by_cases hp : packed > 0#u32
        · simp only [hp, ↓reduceIte]; step*; trivial
        · simp only [hp, ↓reduceIte, WP.spec_ok]
      intro tile_tokens _
      by_cases h0 : tile_tokens = 0#u32
      · simp only [h0, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
      · simp only [h0, ↓reduceIte]
        by_cases hsq : req.seq_q = 0#u32
        · simp only [hsq, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
        · simp only [hsq, ↓reduceIte]
          by_cases hskv : req.seq_kv = 0#u32
          · simp only [hskv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
          · simp only [hskv, ↓reduceIte]
            by_cases hbkv : block_kv = 0#u32
            · simp only [hbkv, ↓reduceIte, WP.spec_ok]; exact ⟨by decide, fun h => by cases h, fun h => by cases h⟩
            · simp only [hbkv, ↓reduceIte, lift, bind_ok]
              have htok_pos : (UScalar.cast .U64 tile_tokens).val ≠ 0 := by scalar_tac
              have hseq_pos : 1 ≤ (UScalar.cast .U64 req.seq_q).val := by scalar_tac
              step as ⟨i1, hi1⟩
              step as ⟨i3, hi3⟩
              have hi3_le : i3.val ≤ i1.val := by rw [hi3]; exact Nat.div_le_self _ _
              step as ⟨q_tiles, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · by_cases hgt : packed > 1#u32
                · simp only [hgt, ↓reduceIte]; step*; trivial
                · simp only [hgt, ↓reduceIte, WP.spec_ok]
              intro groups _
              step as ⟨q_blks, _⟩
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · split <;> simp only [WP.spec_ok]
              intro heads _
              step as ⟨part_ctas⟩
              step as ⟨c1, _⟩
              step as ⟨c2, _⟩
              step as ⟨ctas, _⟩
              have hskv_pos : 1 ≤ req.seq_kv.val := by scalar_tac
              have hbkv_pos : 1 ≤ block_kv.val := by scalar_tac
              step as ⟨i12, hi12⟩
              step as ⟨i13, hi13⟩
              have hi13_le : i13.val ≤ i12.val := by rw [hi13]; exact Nat.div_le_self _ _
              have hseq_le : req.seq_kv.val ≤ U32.max := by scalar_tac
              have htiles_fit : i13.val + 1 ≤ U32.max := by omega
              step as ⟨tiles, _⟩
              apply WP.spec_bind (u32_saturating_mul_spec facts.multiprocessors 2#u32)
              intro wave _
              apply WP.spec_mono (Rime.Facts.split_parts_spec _ tiles 1#u32 _ wave)
              intro k hk
              exact ⟨hk.1, fun h => by cases h, fun h => by cases h⟩
  · -- DecodeDirect
    simp only [WP.spec_ok]
    exact ⟨by decide, fun _ => by decide, fun h => by cases h⟩

private def decodePackedVal (gqa block_q : Std.U32) : Std.U32 :=
  match codegen.attention.plan.decode_packed_heads gqa block_q with
  | .ok p => p
  | _ => 1#u32

private def decodeKvSplitsVal (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (gqa packed block_q block_kv : Std.U32) : Nat :=
  match codegen.attention.plan.decode_kv_splits req facts gqa packed block_q block_kv with
  | .ok k => k.val
  | _ => 1

private def decodeOneWalk (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (block_q block_kv : Std.U32) : Bool :=
  if 0 < req.staged_key_bytes.val ∧ 0 < req.num_kv_heads.val then
    match req.num_q_heads / req.num_kv_heads with
    | .ok gqa =>
      let packed := decodePackedVal gqa block_q
      walksOneCachedTile req.mask (block_q.val / packed.val) block_kv.val
        (decodeKvSplitsVal req facts gqa packed block_q block_kv)
    | _ => false
  else false

private def ReqCandOk
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (block_q block_kv stages : Std.U32)
    (res : codegen.attention.plan.PrefillResources) : Prop :=
  if is_bwd = false ∧ (req.kind = .DecodeDirect ∨ req.kind = .DecodeSplitKv) then
    PrefillCandOkWalk facts false req.dtype .Full req.keeps_probabilities req.staged_key_bytes.val
      req.values_in_key req.makes req.split_grads req.accurate
      (decodeOneWalk req facts block_q block_kv)
      block_q block_kv req.head_dim req.value_dim stages res
  else
    PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val
      req.values_in_key req.makes req.split_grads req.accurate
      block_q block_kv req.head_dim req.value_dim stages res

private theorem decode_kv_splits_tile_overrides
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (gqa packed block_q block_kv ps rbq rbkv rst : Std.U32) :
    codegen.attention.plan.decode_kv_splits
      { req with page_size := ps, requested_block_q := rbq, requested_block_kv := rbkv, requested_stages := rst }
      facts gqa packed block_q block_kv =
    codegen.attention.plan.decode_kv_splits req facts gqa packed block_q block_kv := by
  cases req; rfl

private theorem reqCandOk_tile_overrides
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (block_q block_kv stages ps rbq rbkv rst : Std.U32)
    (res : codegen.attention.plan.PrefillResources) :
    ReqCandOk
      { req with page_size := ps, requested_block_q := rbq, requested_block_kv := rbkv, requested_stages := rst }
      facts is_bwd block_q block_kv stages res ↔
    ReqCandOk req facts is_bwd block_q block_kv stages res := by
  simp only [ReqCandOk, decodeOneWalk, decodeKvSplitsVal, decode_kv_splits_tile_overrides]

@[step]
private theorem try_req_candidate_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (block_q block_kv stages : Std.U32) :
    codegen.attention.plan.try_req_candidate req facts is_bwd block_q block_kv stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res => ReqCandOk req facts is_bwd block_q block_kv stages res ⦄ := by
  unfold codegen.attention.plan.try_req_candidate
  cases is_bwd
  · cases hkind : req.kind
    all_goals dsimp only
    · -- PrefillForward
      simpa [ReqCandOk, hkind] using
        try_prefill_candidate_spec facts false req.dtype req.mask block_q block_kv req.head_dim req.value_dim
          stages req.keeps_probabilities req.staged_key_bytes req.values_in_key req.makes req.split_grads req.accurate
    · -- PrefillBackward
      simpa [ReqCandOk, hkind] using
        try_prefill_candidate_spec facts false req.dtype req.mask block_q block_kv req.head_dim req.value_dim
          stages req.keeps_probabilities req.staged_key_bytes req.values_in_key req.makes req.split_grads req.accurate
    · -- DecodeSplitKv
      have hd_cond : (false = false ∧ (req.kind = .DecodeDirect ∨ req.kind = .DecodeSplitKv)) := ⟨rfl, Or.inr hkind⟩
      apply WP.spec_bind (Pₘ := fun (ow : Bool) => ow = decodeOneWalk req facts block_q block_kv)
      · by_cases hst : req.staged_key_bytes > 0#u32
        · simp only [hst, ↓reduceIte]
          by_cases hkv : req.num_kv_heads > 0#u32
          · simp only [hkv, ↓reduceIte]
            have hst_n : 0 < req.staged_key_bytes.val := by scalar_tac
            have hkv_n : 0 < req.num_kv_heads.val := by scalar_tac
            have hdiv : (req.num_q_heads / req.num_kv_heads) ⦃ g => g.val = req.num_q_heads.val / req.num_kv_heads.val ⦄ := by
              step*; exact rfl
            apply WP.spec_bind (wp_spec_with_eq hdiv)
            rintro gqa ⟨_, hgqa_eq⟩
            apply WP.spec_bind (wp_spec_with_eq (decode_packed_heads_pos gqa block_q))
            rintro packed ⟨⟨hp1, _⟩, hp_eq⟩
            step as ⟨tile_tokens, htok⟩
            apply WP.spec_bind (wp_spec_with_eq (decode_kv_splits_spec req facts gqa packed block_q block_kv))
            rintro kv_splits ⟨_, hkv_eq⟩
            apply WP.spec_mono (walks_one_cached_tile_spec req.mask tile_tokens block_kv kv_splits)
            intro b hb
            rw [hb, htok]
            simp only [decodeOneWalk, hst_n, hkv_n, and_self, ↓reduceIte, hgqa_eq, decodePackedVal, hp_eq,
              decodeKvSplitsVal, hkv_eq]
          · simp only [hkv, ↓reduceIte, WP.spec_ok]
            have hkv_n : ¬(0 < req.num_kv_heads.val) := by scalar_tac
            simp [decodeOneWalk, hkv_n]
        · simp only [hst, ↓reduceIte, WP.spec_ok]
          have hst_n : ¬(0 < req.staged_key_bytes.val) := by scalar_tac
          simp [decodeOneWalk, hst_n]
      intro one_walk how
      rw [how]
      apply WP.spec_mono (try_prefill_candidate_walk_spec facts false req.dtype .Full block_q block_kv
        req.head_dim req.value_dim stages req.keeps_probabilities req.staged_key_bytes req.values_in_key
        req.makes req.split_grads req.accurate (decodeOneWalk req facts block_q block_kv))
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok res => simpa [ReqCandOk, hd_cond] using hr
    · -- DecodeMerge
      simpa [ReqCandOk, hkind] using
        try_prefill_candidate_spec facts false req.dtype req.mask block_q block_kv req.head_dim req.value_dim
          stages req.keeps_probabilities req.staged_key_bytes req.values_in_key req.makes req.split_grads req.accurate
    · -- DecodeDirect
      have hd_cond : (false = false ∧ (req.kind = .DecodeDirect ∨ req.kind = .DecodeSplitKv)) := ⟨rfl, Or.inl hkind⟩
      apply WP.spec_bind (Pₘ := fun (ow : Bool) => ow = decodeOneWalk req facts block_q block_kv)
      · by_cases hst : req.staged_key_bytes > 0#u32
        · simp only [hst, ↓reduceIte]
          by_cases hkv : req.num_kv_heads > 0#u32
          · simp only [hkv, ↓reduceIte]
            have hst_n : 0 < req.staged_key_bytes.val := by scalar_tac
            have hkv_n : 0 < req.num_kv_heads.val := by scalar_tac
            have hdiv : (req.num_q_heads / req.num_kv_heads) ⦃ g => g.val = req.num_q_heads.val / req.num_kv_heads.val ⦄ := by
              step*; exact rfl
            apply WP.spec_bind (wp_spec_with_eq hdiv)
            rintro gqa ⟨_, hgqa_eq⟩
            apply WP.spec_bind (wp_spec_with_eq (decode_packed_heads_pos gqa block_q))
            rintro packed ⟨⟨hp1, _⟩, hp_eq⟩
            step as ⟨tile_tokens, htok⟩
            apply WP.spec_bind (wp_spec_with_eq (decode_kv_splits_spec req facts gqa packed block_q block_kv))
            rintro kv_splits ⟨_, hkv_eq⟩
            apply WP.spec_mono (walks_one_cached_tile_spec req.mask tile_tokens block_kv kv_splits)
            intro b hb
            rw [hb, htok]
            simp only [decodeOneWalk, hst_n, hkv_n, and_self, ↓reduceIte, hgqa_eq, decodePackedVal, hp_eq,
              decodeKvSplitsVal, hkv_eq]
          · simp only [hkv, ↓reduceIte, WP.spec_ok]
            have hkv_n : ¬(0 < req.num_kv_heads.val) := by scalar_tac
            simp [decodeOneWalk, hkv_n]
        · simp only [hst, ↓reduceIte, WP.spec_ok]
          have hst_n : ¬(0 < req.staged_key_bytes.val) := by scalar_tac
          simp [decodeOneWalk, hst_n]
      intro one_walk how
      rw [how]
      apply WP.spec_mono (try_prefill_candidate_walk_spec facts false req.dtype .Full block_q block_kv
        req.head_dim req.value_dim stages req.keeps_probabilities req.staged_key_bytes req.values_in_key
        req.makes req.split_grads req.accurate (decodeOneWalk req facts block_q block_kv))
      intro r hr
      cases r with
      | Err _ => trivial
      | Ok res => simpa [ReqCandOk, hd_cond] using hr
  · -- is_bwd = true
    simpa [ReqCandOk] using
      try_prefill_candidate_spec facts true req.dtype req.mask block_q block_kv req.head_dim req.value_dim
        stages req.keeps_probabilities req.staged_key_bytes req.values_in_key req.makes req.split_grads req.accurate

@[step]
private theorem pick_prefill_kv_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (is_bwd : Bool)
    (block_q stages : Std.U32) :
    codegen.attention.plan.pick_prefill_kv req facts is_bwd block_q stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => ReqCandOk req facts is_bwd block_q p.1 stages p.2 ⦄ := by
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
private theorem hopper_rows_hold_values_spec (block_q block_kv value_dim : Std.U32) :
    codegen.attention.plan.hopper_rows_hold_values block_q block_kv value_dim ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.hopper_rows_hold_values
  split
  · simp only [WP.spec_ok]
  · step as ⟨part, _⟩
    split <;> simp only [WP.spec_ok]

@[step]
private theorem pick_prefill_rows_spec
    (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (rows stages : Std.U32) :
    codegen.attention.plan.pick_prefill_rows req facts rows stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => ReqCandOk req facts false t.1 t.2.1 stages t.2.2 ⦄ := by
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
      | .Ok t => (rows.val > 0 → t.1 = rows) ∧ ReqCandOk req facts is_bwd t.1 t.2.1 stages t.2.2 ⦄ := by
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
      rw [WP.spec_ok]; exact ⟨fun _ => rfl, hr⟩
  · simp only [hrows, ↓reduceIte]
    -- No rows asked for: a forward, its tile as the family has it.
    have hrows0 : ¬(rows.val > 0) := by scalar_tac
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
          | .Ok t => (rows.val > 0 → t.1 = rows) ∧ ReqCandOk req facts false t.1 t.2.1 stages t.2.2 ⦄ := by
      step as ⟨r, hr⟩
      cases r with
      | Err e => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
      | Ok p =>
        rcases p with ⟨bkv, res⟩
        simp only [attn_try_branch_ok, bind_ok]
        change ok (core.result.Result.Ok (64#u32, bkv, res)) ⦃ _ ⦄
        rw [WP.spec_ok]; exact ⟨fun h => absurd h hrows0, hr⟩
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
      exact WP.spec_mono (pick_prefill_rows_spec req facts r64 stages)
        (fun r hr => by cases r with | Err _ => trivial | Ok t => exact ⟨fun h => absurd h hrows0, hr⟩)
    · -- Two warpgroups of 128 rows where they fit, else the rows the Hopper and older tiles have.
      dsimp only
      step as ⟨r, hr⟩
      cases r with
      | Ok p =>
        rcases p with ⟨bkv, res⟩
        change ok (core.result.Result.Ok (256#u32, bkv, res)) ⦃ _ ⦄
        rw [WP.spec_ok]; exact ⟨fun h => absurd h hrows0, hr⟩
      | Err _ =>
        step as ⟨r1, hr1⟩
        cases r1 with
        | Ok t => simp only [WP.spec_ok]; exact ⟨fun h => absurd h hrows0, hr1⟩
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
       | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, true)) ⦃ p =>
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
         | .DecodeDirect => ok false) ⦃ b =>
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
         | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, false)) ⦃ p =>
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
    (hok : ReqCandOk req facts is_bwd block_q block_kv stages res) :
    codegen.attention.plan.deepen_prefill req facts is_bwd stages block_q block_kv res ⦃ t =>
      1 ≤ t.1.val ∧ t.2.1 = block_q ∧ ReqCandOk req facts is_bwd t.2.1 t.2.2.1 t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.deepen_prefill
  step as ⟨want⟩
  apply WP.spec_bind (Pₘ := fun (p : Std.U32 × codegen.attention.plan.PrefillResources) =>
    1 ≤ p.1.val ∧ ReqCandOk req facts is_bwd block_q block_kv p.1 p.2)
  · unfold codegen.attention.plan.deepen_prefill_loop
    have h1v : (1#u32 : Std.U32).val = 1 := by decide
    apply loop.spec_decr_nat
      (fun (x : Std.U32 × codegen.attention.plan.PrefillResources × Bool) =>
        want.val - x.1.val + (if x.2.2 then 1 else 0))
      (fun x => 1 ≤ x.1.val ∧ ReqCandOk req facts is_bwd block_q block_kv x.1 x.2.1)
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
            apply WP.spec_bind (try_req_candidate_spec req facts is_bwd block_q block_kv next)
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
    exact (WP.spec_ok _).mpr ⟨hs1, rfl, hsok⟩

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
          (rows.val > 0 → t.2.1 = rows) ∧ ReqCandOk req facts is_bwd t.2.1 t.2.2.1 t.1 t.2.2.2 ⦄ := by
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
      obtain ⟨hbq_eq, hcand⟩ := hr
      dsimp only at hbq_eq hcand ⊢
      cases ringless
      · simp only [Bool.false_eq_true, ↓reduceIte]
        split
        · exact (WP.spec_ok _).mpr ⟨hs1, hsone, hbq_eq, hcand⟩
        · apply WP.spec_bind (deepen_prefill_spec req facts1 is_bwd s bq bkv res hs1 hcand)
          rintro ⟨s', bq', bkv', res'⟩ ⟨hs1', hbq', hok'⟩
          dsimp only at hbq' hok' ⊢
          exact (WP.spec_ok _).mpr ⟨hs1', fun hd => absurd (hring.trans hd) (by decide), fun h => hbq'.trans (hbq_eq h), hok'⟩
      · simp only [↓reduceIte]
        exact (WP.spec_ok _).mpr ⟨hs1, hsone, hbq_eq, hcand⟩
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
          (req.requested_block_q.val > 0 → t.2.1 = req.requested_block_q) ∧
          ReqCandOk req facts is_bwd t.2.1 t.2.2.1 t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_prefill
  by_cases hreq : req.requested_block_q > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact pick_prefill_staged_spec req facts is_bwd req.requested_block_q (fun h => absurd h (by scalar_tac))
  · simp only [hreq, ↓reduceIte]
    have hreq0 : ¬(req.requested_block_q.val > 0) := by scalar_tac
    cases is_bwd
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact WP.spec_mono (pick_prefill_staged_spec req facts false 0#u32 (fun _ => rfl))
        (fun r hr => by cases r with | Err _ => trivial | Ok t => exact ⟨hr.1, hr.2.1, fun h => absurd h hreq0, hr.2.2.2⟩)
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
        | Ok _ => simp only [WP.spec_ok]; exact ⟨hr.1, hr.2.1, fun h => absurd h hreq0, hr.2.2.2⟩
        | Err _ =>
          apply WP.spec_bind (pick_prefill_staged_spec req facts true 32#u32 (fun h => absurd h (by decide)))
          intro r1 hr1
          cases r1 with
          | Ok _ => simp only [WP.spec_ok]; exact ⟨hr1.1, hr1.2.1, fun h => absurd h hreq0, hr1.2.2.2⟩
          | Err _ => simp only [WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_bind (pick_prefill_staged_spec req facts true 128#u32 (fun h => absurd h (by decide)))
        intro r hr
        cases r with
        | Ok _ => simp only [WP.spec_ok]; exact ⟨hr.1, hr.2.1, fun h => absurd h hreq0, hr.2.2.2⟩
        | Err _ =>
          apply WP.spec_bind (pick_prefill_staged_spec req facts true 64#u32 (fun h => absurd h (by decide)))
          intro r1 hr1
          cases r1 with
          | Ok _ => simp only [WP.spec_ok]; exact ⟨hr1.1, hr1.2.1, fun h => absurd h hreq0, hr1.2.2.2⟩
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

@[step]
private theorem try_decode_stage_spec
    (tile_req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (block_q block_kv stages half_smem : Std.U32)
    (hbq : tile_req.requested_block_q.val > 0 → block_q = tile_req.requested_block_q) :
    codegen.attention.plan.try_decode_stage tile_req facts block_q block_kv stages half_smem ⦃ o =>
      match o with
      | none => True
      | some t => 1 ≤ t.1.val ∧ (tile_req.requested_block_q.val > 0 → t.2.1 = tile_req.requested_block_q) ∧
          ReqCandOk tile_req facts false t.2.1 t.2.2.1 t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.try_decode_stage
  apply WP.spec_bind (pick_prefill_spec _ facts false)
  intro r hr
  cases r with
  | Err _ => dsimp only; rw [WP.spec_ok]; trivial
  | Ok alt =>
    dsimp only
    rcases alt with ⟨s1, bq1, bkv1, pr1⟩
    change (if pr1.smem_bytes ≤ half_smem then ok (some (s1, bq1, bkv1, pr1)) else ok none) ⦃ _ ⦄
    split
    · rw [WP.spec_ok]
      refine ⟨hr.1, fun hpos => ?_, ?_⟩
      · have hbq_eq := hbq hpos
        rw [← hbq_eq] at hpos
        exact (hr.2.2.1 hpos).trans hbq_eq
      · exact (reqCandOk_tile_overrides tile_req facts false bq1 bkv1 s1 tile_req.page_size block_q block_kv stages pr1).mp hr.2.2.2
    · rw [WP.spec_ok]; trivial

/-- An occupancy-tuned decode tile (`pick_decode_tile_occupancy`) is a forward tile of the request's (`pick_prefill`), at
least one stage deep. -/
@[step]
private theorem pick_decode_tile_occupancy_spec
    (tile_req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.attention.plan.pick_decode_tile_occupancy tile_req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧ (tile_req.requested_block_q.val > 0 → t.2.1 = tile_req.requested_block_q) ∧
          ReqCandOk tile_req facts false t.2.1 t.2.2.1 t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_decode_tile_occupancy
  apply WP.spec_bind (pick_prefill_spec tile_req facts false)
  intro r hr
  cases r with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok val =>
    rcases val with ⟨stages, block_q, block_kv, res⟩
    simp only [attn_try_branch_ok, bind_ok]
    step as ⟨half_smem, _⟩
    have hbq : tile_req.requested_block_q.val > 0 → block_q = tile_req.requested_block_q := hr.2.2.1
    split
    · split
      · split
        · apply WP.spec_bind (try_decode_stage_spec tile_req facts block_q block_kv 3#u32 half_smem hbq)
          intro o ho
          cases o with
          | some alt => dsimp only; rw [WP.spec_ok]; exact ho
          | none =>
            dsimp only
            split
            · apply WP.spec_bind (try_decode_stage_spec tile_req facts block_q block_kv 2#u32 half_smem hbq)
              intro o1 ho1
              cases o1 with
              | some alt => dsimp only; rw [WP.spec_ok]; exact ho1
              | none => dsimp only; rw [WP.spec_ok]; exact ⟨hr.1, hr.2.2.1, hr.2.2.2⟩
            · rw [WP.spec_ok]; exact ⟨hr.1, hr.2.2.1, hr.2.2.2⟩
        · split
          · apply WP.spec_bind (try_decode_stage_spec tile_req facts block_q block_kv 2#u32 half_smem hbq)
            intro o ho
            cases o with
            | some alt => dsimp only; rw [WP.spec_ok]; exact ho
            | none => dsimp only; rw [WP.spec_ok]; exact ⟨hr.1, hr.2.2.1, hr.2.2.2⟩
          · rw [WP.spec_ok]; exact ⟨hr.1, hr.2.2.1, hr.2.2.2⟩
      · rw [WP.spec_ok]; exact ⟨hr.1, hr.2.2.1, hr.2.2.2⟩
    · rw [WP.spec_ok]; exact ⟨hr.1, hr.2.2.1, hr.2.2.2⟩

/-- A decode's tile of keys (`pick_decode_key_tile`) is a forward tile of the request's (`pick_prefill`), at least one
stage deep. -/
@[step]
private theorem pick_decode_key_tile_spec
    (tile_req : codegen.attention.plan.AttentionPlanRequest) (page_size : Std.U32)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.attention.plan.pick_decode_key_tile tile_req page_size facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧ (tile_req.requested_block_q.val > 0 → t.2.1 = tile_req.requested_block_q) ∧
          ReqCandOk tile_req facts false t.2.1 t.2.2.1 t.1 t.2.2.2 ⦄ := by
  unfold codegen.attention.plan.pick_decode_key_tile
  split
  · exact pick_decode_tile_occupancy_spec tile_req facts
  · have hstart :
        (if page_size >= 8#u32 then
           do
           let b ← core.num.U32.is_multiple_of page_size 8#u32
           if b then if page_size >= 128#u32 then ok 128#u32 else ok 64#u32 else ok 0#u32
         else ok 0#u32) ⦃ _ => True ⦄ := by
      split
      · step as ⟨b, _⟩
        split
        · split <;> simp only [WP.spec_ok]
        · simp only [WP.spec_ok]
      · simp only [WP.spec_ok]
    apply WP.spec_bind hstart
    intro block_kv _
    apply WP.spec_bind (Pₘ := fun (found : core.result.Result (Std.U32 × Std.U32 × Std.U32 ×
        codegen.attention.plan.PrefillResources) codegen.attention.plan.AttentionPlanError) =>
      match found with
      | .Err _ => True
      | .Ok t => 1 ≤ t.1.val ∧ (tile_req.requested_block_q.val > 0 → t.2.1 = tile_req.requested_block_q) ∧
          ReqCandOk tile_req facts false t.2.1 t.2.2.1 t.1 t.2.2.2)
    · unfold codegen.attention.plan.pick_decode_key_tile_loop
      apply loop.spec_decr_nat
        (fun (s : core.result.Result (Std.U32 × Std.U32 × Std.U32 × codegen.attention.plan.PrefillResources)
            codegen.attention.plan.AttentionPlanError × Std.U32) => s.2.val)
        (fun s => match s.1 with
          | .Err _ => True
          | .Ok t => 1 ≤ t.1.val ∧ (tile_req.requested_block_q.val > 0 → t.2.1 = tile_req.requested_block_q) ∧
              ReqCandOk tile_req facts false t.2.1 t.2.2.1 t.1 t.2.2.2)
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
            | .Ok t => 1 ≤ t.1.val ∧ (tile_req.requested_block_q.val > 0 → t.2.1 = tile_req.requested_block_q) ∧
                ReqCandOk tile_req facts false t.2.1 t.2.2.1 t.1 t.2.2.2)
          · split
            · exact WP.spec_mono (pick_decode_tile_occupancy_spec { tile_req with requested_block_kv := bkv } facts)
                (fun r hr => by
                  cases r with
                  | Err _ => trivial
                  | Ok t =>
                    exact ⟨hr.1, hr.2.1,
                      (reqCandOk_tile_overrides tile_req facts false t.2.1 t.2.2.1 t.1 tile_req.page_size
                        tile_req.requested_block_q bkv tile_req.requested_stages t.2.2.2).mp hr.2.2⟩)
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
      | Err _ => exact pick_decode_tile_occupancy_spec tile_req facts

/-- A decode's tile has one, two, or four warpgroups of rows (`decode_rows`). -/
@[step]
private theorem decode_rows_spec (family : codegen.legalize.NvidiaIsaFamily) (gqa_ratio seq_q value_dim : Std.U32) :
    codegen.attention.plan.decode_rows family gqa_ratio seq_q value_dim ⦃ r => 64 ≤ r.val ∧ r.val ≤ 256 ⦄ := by
  unfold codegen.attention.plan.decode_rows
  simp only [lift, bind_ok, core.num.U64.saturating_mul]
  cases family
  · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]; rw [WP.spec_ok]; scalar_tac
  · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
    step as ⟨hold⟩
    split
    · split <;> rw [WP.spec_ok] <;> scalar_tac
    · rw [WP.spec_ok]; scalar_tac
  · simp only [↓reduceIte, bind_ok]
    split
    · split
      · rw [WP.spec_ok]; scalar_tac
      · split <;> rw [WP.spec_ok] <;> scalar_tac
    · split <;> rw [WP.spec_ok] <;> scalar_tac
  · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]; rw [WP.spec_ok]; scalar_tac

@[step]
private theorem decode_tile_rows_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (family : codegen.legalize.NvidiaIsaFamily) (gqa_ratio : Std.U32) :
    codegen.attention.plan.decode_tile_rows req family gqa_ratio ⦃ r => 1 ≤ r.val ⦄ := by
  unfold codegen.attention.plan.decode_tile_rows
  split
  · rw [WP.spec_ok]; scalar_tac
  · exact WP.spec_mono (decode_rows_spec family gqa_ratio req.seq_q req.value_dim) (fun r hr => by omega)

/-- A decode's tile request on the forward (`decode_tile_request`): preserves `req`'s mask,
`seq_q`, and `requested_splits`, normalizing `DecodeMerge` to `DecodeSplitKv` (`has_sinks = false`). -/
private theorem decode_tile_request_spec (req : codegen.attention.plan.AttentionPlanRequest) (rows : Std.U32) :
    codegen.attention.plan.decode_tile_request req rows ⦃ t =>
      t = { req with
        kind := match req.kind with | .DecodeDirect => .DecodeDirect | _ => .DecodeSplitKv,
        has_sinks := match req.kind with | .DecodeMerge => false | _ => req.has_sinks,
        page_size := 0#u32, requested_block_q := rows } ⦄ := by
  unfold codegen.attention.plan.decode_tile_request
  cases req.kind <;> simp only [WP.spec_ok]

/-- Whether a forward tile fits a decode (`decode_tile_fits`) is decided without failing. -/
private theorem decode_tile_fits_spec (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (gqa_ratio : Std.U32) :
    codegen.attention.plan.decode_tile_fits req facts gqa_ratio ⦃ _ => True ⦄ := by
  unfold codegen.attention.plan.decode_tile_fits
  step as ⟨rows, hrows⟩
  apply WP.spec_bind (decode_tile_request_spec req rows)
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
  have hx : codegen.attention.plan.CUDA_MAX_GRID_X.val = 2147483647 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_X]
  have hyz_top : codegen.attention.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
    simp [codegen.attention.plan.CUDA_MAX_GRID_YZ]
  have hk :
      (match req.kind with
       | .PrefillForward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillForward, false)
       | .PrefillBackward => ok (codegen.attention.plan.AttentionScheduleKind.PrefillBackward, false)
       | .DecodeSplitKv => ok (codegen.attention.plan.AttentionScheduleKind.DecodeSplitKv, false)
       | .DecodeMerge => ok (codegen.attention.plan.AttentionScheduleKind.DecodeMerge, false)
       | .DecodeDirect => ok (codegen.attention.plan.AttentionScheduleKind.DecodeDirect, true)) ⦃ p =>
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
  apply WP.spec_bind (wp_spec_with_eq (decode_packed_heads_spec gqa rows hrows))
  rintro packed ⟨⟨hp1, hp_le⟩, hpacked_eq⟩
  apply WP.spec_bind (decode_tile_request_spec req rows)
  intro tile_req htile_req
  have htile_eq : tile_req = { req with page_size := 0#u32, requested_block_q := rows } := by
    rw [htile_req]
    rcases hkind with h | h <;> cases req <;> cases h <;> rfl
  rw [htile_eq]
  apply WP.spec_bind (pick_decode_key_tile_spec _ req.page_size facts)
  intro r hr
  cases r with
  | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
  | Ok val =>
    simp only [attn_try_branch_ok, bind_ok]
    rcases val with ⟨stages, block_q, block_kv, res⟩
    dsimp only at hr ⊢
    obtain ⟨hst1, hbq_rows, hcand_req⟩ := hr
    have hbq_eq_rows : block_q = rows := hbq_rows hrows
    have hcand_req' : ReqCandOk req facts false block_q block_kv stages res :=
      (reqCandOk_tile_overrides req facts false block_q block_kv stages 0#u32 rows req.requested_block_kv
        req.requested_stages res).mp hcand_req
    have hd_cond : false = false ∧ (req.kind = .DecodeDirect ∨ req.kind = .DecodeSplitKv) :=
      ⟨rfl, hkind.symm⟩
    have hcand : PrefillCandOkWalk facts false req.dtype .Full req.keeps_probabilities req.staged_key_bytes.val
        req.values_in_key req.makes req.split_grads req.accurate (decodeOneWalk req facts block_q block_kv)
        block_q block_kv req.head_dim req.value_dim stages res := by
      simpa [ReqCandOk, hd_cond] using hcand_req'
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
    step as ⟨tile_tokens, htok⟩
    split
    · exact (WP.spec_ok _).mpr trivial
    rename_i htok_nz
    have htok_pos : (UScalar.cast .U64 tile_tokens).val ≠ 0 := by scalar_tac
    have hseq_pos : 1 ≤ (UScalar.cast .U64 req.seq_q).val := by scalar_tac
    step as ⟨i4, hi4⟩
    step as ⟨i6, hi6⟩
    have hi6_le : i6.val ≤ i4.val := by rw [hi6]; exact Nat.div_le_self _ _
    step as ⟨q_tiles, hqt⟩
    apply WP.spec_bind (Pₘ := fun (g : Std.U32) =>
      g.val = (if 1 < packed.val then gqa.val / packed.val else 1))
    · split
      · rename_i hgt
        step as ⟨g, hg⟩
        have h1 : 1 < packed.val := by scalar_tac
        simp only [h1, ↓reduceIte, hg]
      · rename_i hle
        have h1 : ¬ 1 < packed.val := by scalar_tac
        simp only [WP.spec_ok, h1, ↓reduceIte]; decide
    intro groups hgroups
    step as ⟨grid_y, hgy⟩
    have hqblks_eq : q_tiles.val * groups.val =
        ((req.seq_q.val - 1) / (block_q.val / packed.val) + 1) *
          (if 1 < packed.val then gqa.val / packed.val else 1) := by
      have hi4' : i4.val = req.seq_q.val - 1 := by
        rw [hi4, U32.cast_U64_val_eq]
      have hi6' : i6.val = (req.seq_q.val - 1) / (block_q.val / packed.val) := by
        rw [hi6, hi4', U32.cast_U64_val_eq, htok]
      rw [hqt, hi6', hgroups]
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
    apply WP.spec_bind (Pₘ := fun (b : Bool) => b = true → q_tiles.val * groups.val ≤ 2147483647 ∧ req.batch.val ≤ 65535)
    · split
      · rename_i hqx
        refine (WP.spec_ok _).mpr (fun hb => ?_)
        have hqle : grid_y.val ≤ 2147483647 := by
          have : grid_y.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_X).val := by scalar_tac
          rw [U32.cast_U64_val_eq, hx] at this; exact this
        have hgy' : grid_y.val = min U64.max (q_tiles.val * groups.val) := by
          rw [hgy, U32.cast_U64_val_eq]
        have hu64 : U64.max = 18446744073709551615 := U64.max_eq
        have hbl : req.batch.val ≤ 65535 := by
          have : req.batch.val ≤ codegen.attention.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
          omega
        exact ⟨by omega, hbl⟩
      · exact (WP.spec_ok _).mpr (fun h => by cases h)
    intro fits_natural hnat
    apply WP.spec_bind (Pₘ := fun (b : Bool) => b = true → req.batch.val ≤ 2147483647 ∧ q_tiles.val * groups.val ≤ 65535)
    · split
      · refine (WP.spec_ok _).mpr (fun hqy => ?_)
        have hbl : req.batch.val ≤ 2147483647 := by
          have : req.batch.val ≤ codegen.attention.plan.CUDA_MAX_GRID_X.val := by scalar_tac
          omega
        have hqle : grid_y.val ≤ 65535 := by
          have : grid_y.val ≤ (UScalar.cast .U64 codegen.attention.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
          rw [U32.cast_U64_val_eq, hyz_top] at this; exact this
        have hgy' : grid_y.val = min U64.max (q_tiles.val * groups.val) := by
          rw [hgy, U32.cast_U64_val_eq]
        have hu64 : U64.max = 18446744073709551615 := U64.max_eq
        exact ⟨hbl, by omega⟩
      · exact (WP.spec_ok _).mpr (fun h => by cases h)
    intro fits_swapped hsw
    apply WP.spec_bind (Pₘ := fun (b : Bool) => b = true →
      (q_tiles.val * groups.val ≤ 2147483647 ∧ req.batch.val ≤ 65535) ∨
      (req.batch.val ≤ 2147483647 ∧ q_tiles.val * groups.val ≤ 65535))
    · split
      · rename_i hn
        exact (WP.spec_ok _).mpr (fun _ => Or.inl (hnat hn))
      · exact (WP.spec_ok _).mpr (fun h => Or.inr (hsw h))
    intro fits_grid hgrid
    split
    swap
    · exact (WP.spec_ok _).mpr trivial
    rename_i hfits
    have hgrid_ok := hgrid hfits
    rw [hqblks_eq] at hgrid_ok
    clear hqblks_eq hnat hsw hgrid hfits hi4 hi6 hi6_le hqt hgroups hgy htok_pos hseq_pos
    split
    · exact (WP.spec_ok _).mpr trivial
    -- Each part of the value head (`value_parts`) is a CTA of its own beside the heads of every split.
    step as ⟨parts, hparts⟩
    apply WP.spec_bind (wp_spec_with_eq (decode_kv_splits_spec req facts gqa packed block_q block_kv))
    rintro kv_splits ⟨⟨hk1, hk_dir, hk_req⟩, hkv_eq⟩
    step as ⟨i11, hi11⟩
    step as ⟨i13, hi13⟩
    split
    · exact (WP.spec_ok _).mpr trivial
    rename_i hfit
    have hhkp : heads.val * kv_splits.val * parts.val ≤ 65535 := by
      clear hgrid_ok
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
      clear hgrid_ok
      have := Nat.le_mul_of_pos_left kv_splits.val hheads_pos
      omega
    have hgqa_div : req.num_q_heads / req.num_kv_heads = ok gqa := by
      have hnz : req.num_kv_heads ≠ 0#u32 := by intro h; rw [h] at hkv_pos; simp at hkv_pos
      have hd : (req.num_q_heads / req.num_kv_heads) ⦃ x => x.val = req.num_q_heads.val / req.num_kv_heads.val ⦄ := by
        step*; exact rfl
      cases hm : req.num_q_heads / req.num_kv_heads with
      | ok x =>
        rw [hm, WP.spec_ok] at hd
        have : x = gqa := UScalar.eq_of_val_eq (by rw [hd, hgqa_eq])
        rw [this]
      | fail _ => simp [hm] at hd
      | div => simp [hm] at hd
    have how_eq : decodeOneWalk req facts block_q block_kv =
        (decide (0 < req.staged_key_bytes.val) &&
          walksOneCachedTile req.mask (block_q.val / packed.val) block_kv.val kv_splits.val) := by
      unfold decodeOneWalk
      by_cases hst : 0 < req.staged_key_bytes.val
      · simp only [hst, hkv_pos, and_self, ↓reduceIte, decide_true, Bool.true_and, hgqa_div,
          decodePackedVal, hbq_eq_rows, hpacked_eq, decodeKvSplitsVal]
        rw [← hbq_eq_rows, hkv_eq]
      · simp only [hst, false_and, ↓reduceIte, decide_false, Bool.false_and]
    rw [how_eq] at hcand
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
      fun _ _ => ⟨hdoc_f, hp1, by unfold decodeQBlks; dsimp only; exact hgrid_ok, ⟨res, hcand, rfl, rfl, rfl⟩, by rw [← hheads, ← hparts]; exact hhkp⟩,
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
    have hmk : ∀ (st bq bkv : U32) (res : codegen.attention.plan.PrefillResources)
        (swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) (uses_tc : Bool),
        1 ≤ st.val → (deltaOfOutput is_bwd req.makes = true → st.val = 1) →
        uses_tc = (!deltaOfOutput is_bwd req.makes || req.accurate) →
        PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val req.values_in_key req.makes req.split_grads req.accurate bq bkv req.head_dim req.value_dim st res →
        AttentionPlanOk
          ({ family := facts.family, block_q := bq, block_kv := bkv,
             head_dim := req.head_dim, value_dim := req.value_dim,
             gqa_ratio := gqa, gqa_packed_q := false, gqa_group_tile := 1#u32,
             uses_tensor_core := uses_tc, stages := st,
             cluster_ctas := 1#u32, uses_cta_group_2 := false,
             threads_per_block := res.threads_per_block, smem_bytes := res.smem_bytes,
             tmem_columns := res.tmem_columns, kv_splits := 1#u32, page_size := 0#u32,
             swizzle } : codegen.attention.plan.AttentionLaunchPlan) req facts := by
      intro st bq bkv res swizzle uses_tc hst1 hst_one hutc hcand
      unfold AttentionPlanOk
      obtain ⟨htiles, hsm_min, hsm_max, htp128, htp256, htp_hw, htm_hw, htm512, htm_bw⟩ := hcand
      have hbq_pos : bq.val > 0 := by
        cases hfam_c : facts.family with
        | BlackwellTcgen05Tmem =>
          have hq := (htiles.2.2.2.2.2.2.2.2.2.1 hfam_c).1; omega
        | AmpereAdaMmaSync | HopperWgmmaTma | BlackwellConsumerMmaTma =>
          have hq := (htiles.2.2.2.2.2.2.2.2.2.2 (by rw [hfam_c]; intro h; cases h)).1; omega
      have hbkv_pos : bkv.val > 0 := by have := htiles.1; omega
      refine ⟨rfl, rfl, rfl, hhd_pos, hvd_pos, hbq_pos, hbkv_pos,
        hq_lo, hq_hi, hgqa_eq, hgqa_ge1, hgqa_mod, by scalar_tac, hst1, htp128, htp256, htp_hw,
        hsm_max, htm_hw, htm512, by scalar_tac, by scalar_tac, fun h => False.elim (h.elim hnot_ds hnot_dm),
        fun hp => by omega, hpdl_ok,
        fun h => False.elim (hnot_ds h), fun h => False.elim (hnot_dm h),
        fun h => False.elim (hnot_dd h), fun h => False.elim (h.elim hnot_ds hnot_dd),
        fun hpf => ?_, fun hpb => ?_⟩
      · have hf : is_bwd = false := by
          cases h : is_bwd with
          | false => rfl
          | true => have := hisbwd_iff.mp h; rw [hpf] at this; cases this
        obtain ⟨hg1, hgp, hg2⟩ := hgf (by simp [walksKeys, hf])
        rw [hf] at htiles hsm_min hgp hutc
        refine ⟨by simpa [deltaOfOutput] using hutc, hpg0, hg1, hgp, hg2, htiles,
          by simpa [deltaOfOutput, backwardWalksKeys] using hsm_min, fun hbw => ?_⟩
        obtain ⟨hc32, _, hcf⟩ := htm_bw hbw
        exact ⟨hc32 (Or.inl (by simp [deltaOfOutput, hf])), by simpa [hf] using hcf hf⟩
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
        rw [ht] at htiles hst_one hutc
        refine ⟨hutc, hpg0, fun hq => hdt ht hq, hgrid, hst_one, htiles, by simpa using hsm_min, fun hbw => ?_⟩
        obtain ⟨hc32, hcb, _⟩ := htm_bw hbw
        exact ⟨by simpa [ht] using hc32, by simpa [ht] using hcb ht⟩
    step as ⟨r1, hr1⟩
    cases r1 with
    | Err _ => simp only [attn_try_branch_err, bind_ok, attn_from_residual_err, WP.spec_ok]
    | Ok t =>
      obtain ⟨st, bq, bkv, res⟩ := t
      simp only [attn_try_branch_ok, bind_ok]
      apply WP.spec_bind (derive_gemm_swizzle_spec facts.family req.dtype req.head_dim)
      intro swizzle _
      step as ⟨b_delta, hb_delta⟩
      have hr1_cand : PrefillCandOk facts is_bwd req.dtype req.mask req.keeps_probabilities req.staged_key_bytes.val
          req.values_in_key req.makes req.split_grads req.accurate bq bkv req.head_dim req.value_dim st res := by
        have h := hr1.2.2.2
        rcases hkind with hk | hk <;> simpa [ReqCandOk, hk] using h
      cases b_delta
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact hmk st bq bkv res swizzle true hr1.1 hr1.2.1 (by simp [← hb_delta]) hr1_cand
      · simp only [↓reduceIte, WP.spec_ok]
        exact hmk st bq bkv res swizzle req.accurate hr1.1 hr1.2.1 (by simp [← hb_delta]) hr1_cand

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
CUDA grid, per-family tile legality, thread, layout-size SMEM lower/upper, TMEM,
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
    -- The vector decode plans the call's own request.
    have hdecode := fun hk => planned_spec (Or.inl rfl) hfit
      (plan_attention_decode_spec req facts gqa hk hsq_pos hhd_pos hvd_pos hq_lo hq_hi hgqa_eq hgqa_ge1 hgqa_mod hpdl_ok)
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

end Rime.Ptx
