import RimePtx.Funs
import Rime.Ptx.Ir
import Rime.Ptx.Legalize
import Rime.Ptx.Gemm
import Rime.Ptx.Attention
import Rime.Ptx.Storage

/-!
# Stage 4 `recurrence` (GDN/KDA/SSD/GLA) & Causal Conv1D hardware planners (`rime_ptx::codegen::recurrence::plan`)

Unbounded Lean 4 proofs over all 4 Aeneas-extracted certifying planners and validators in
`rime_ptx::codegen::recurrence::plan` (zero `sorry`, zero extra axioms):
- `validate_chunked_recurrence_tiles_spec`: exact family, dtype, decay, tile bounds, and
  dtype-specific K-alignment legality (`ChunkedFamilyTilesOk`), `derive_recurrence_plan`'s.
- `derive_chunked_recurrence_resources_spec`: exact layout-size SMEM lower bound
  (`chunkedSmemBytesMin`), Blackwell TMEM sufficiency (`chunkedTmemMin ≤ tmem_columns ≤ 512`),
  a CTA of whole warps, and `ChunkedFamilyTilesOk`.
- `validate_conv1d_spec_sound`: positive causal depthwise conv1d width (no arbitrary cutoff),
  positive channels, PDL, and warp-aligned threads `∈ {128, 256}` within `facts.max_threads_per_block`.
- `derive_recurrence_plan_sound`: end-to-end certified `RecurrenceLaunchPlan` invariants across
  `ChunkIntra` / `ChunkState` / `ChunkOutput` / `RecurrentStep` / `RecurrentBackward` /
  `DepthwiseConv1dFwd` / `DepthwiseConv1dBwd`, carrying value-dim divisibility (`Dv % Vb = 0`; a sequence's last
  chunk is a tail of the `T` tokens chunks of `C` leave, `⌈T / C⌉` chunks in all), independent K and V TMA descriptor
  swizzle legality
  (`TmaRowSwizzleOk`), exact layout-size SMEM lower/upper bounds, exact dtype-aware
  `ChunkedFamilyTilesOk`, exact Blackwell TMEM sufficiency, explicit option scoping (no silent
  flag drops), and CUDA grid bounds.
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
    (inner : Nat) (swz : rime_ptx.rime_cute.swizzle.SwizzleMode) : Prop :=
  let rb := tileBytesNat dtype inner
  16 ≤ rb ∧ rb % 16 = 0 ∧
  (swz = .None → (family = .BlackwellTcgen05Tmem ∨ family = .HopperWgmmaTma) → rb = 16) ∧
  (swz = .B32 → 32 ≤ rb ∧ rb % 32 = 0) ∧
  (swz = .B64 → 64 ≤ rb ∧ rb % 64 = 0) ∧
  (swz = .B128 → 128 ≤ rb ∧ rb % 128 = 0)

/-- Full 3D TMA descriptor legality across BOTH inner row/swizzle AND outer box (`1 <= box <= 256`,
exact divisor of `outer`, matching `tma::validate_tma_tiled_spec` and `emit_tma_3d_atoms_offset`). -/
def Tma3dDescOk (family : codegen.legalize.NvidiaIsaFamily) (dtype : codegen.ir.MmaDType)
    (outer inner outer_box : Nat) (swz : rime_ptx.rime_cute.swizzle.SwizzleMode) : Prop :=
  1 ≤ outer_box ∧ outer_box ≤ 256 ∧ outer % outer_box = 0 ∧
  TmaRowSwizzleOk family dtype inner swz

/-- Bytes a step keeps for its gains: a vector of them where each key dimension has its own. -/
def gainBytes (decay : codegen.recurrence.DecayKind) (key_dim : Nat) : Nat :=
  match decay with
  | .PerKeyDim => key_dim * 4
  | .None | .PerHead => 0

/-- Exact layout-size SMEM lower bound for `RecurrentStep` / `RecurrentBackward`. -/
def stepSmemBytesMin (is_bwd : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (dk dv : Nat) : Nat :=
  let k_mult := match decay with | .PerKeyDim => 12 | _ => 8
  let v_mult := if is_bwd = true then (if delta_rule = true then 12 else 8) else 0
  alignUp128 (128 + dk * k_mult + dv * v_mult)

/-- Token element width in bytes for chunked recurrence tiles (`chunk_elem_bytes`). -/
def chunkElemBytes (dtype : codegen.ir.MmaDType) : Nat :=
  match dtype with
  | .Tf32 => 4
  | _ => 2

/-- Maximum value-block width for chunked backward launches (`chunk_bwd_max_vb`): striped
`ChunkBwdDqDh` holds one 64-col `K·dH` slice without value-block slicing, while non-striped
`ChunkBwdDqDh` and `ChunkBwdWyKey` support up to 128 columns across BF16/F16/TF32. -/
def chunkBwdMaxVb (is_wy_key striped : Bool) : Nat :=
  if is_wy_key = false ∧ striped = true then 64 else 128

/-- Admissible `(dtype, decay)` pairs for chunked backward (`chunk_bwd_dtype_ok`): BF16/F16 for all
decays, and TF32 (FP32 tokens) for non-keywise decays (`None`, `PerHead`). -/
def ChunkBwdDTypeOk (dtype : codegen.ir.MmaDType) (decay : codegen.recurrence.DecayKind) : Prop :=
  dtype = .Bf16 ∨ dtype = .F16 ∨ (dtype = .Tf32 ∧ decay ≠ .PerKeyDim)

/-- Admissible striped-key mode for chunked backward (`chunk_bwd_striped_ok`): WY/key supports any
stripe width, while `ChunkBwdDqDh` stripes only TF32 non-keywise walks wider than one chunk (`dk > 64`). -/
def ChunkBwdStripedOk (is_wy_key striped : Bool) (dtype : codegen.ir.MmaDType)
    (decay : codegen.recurrence.DecayKind) (dk : Nat) : Prop :=
  is_wy_key = true ∨ striped = false ∨ (dtype = .Tf32 ∧ decay ≠ .PerKeyDim ∧ dk > 64)

/-- Bytes of the tiled decay table selected by `gate_columns`. -/
def chunkBwdGBytes (decay : codegen.recurrence.DecayKind) (c dk : Nat) : Nat :=
  match decay with
  | .None => 0
  | .PerHead => alignUp1024 (c * 4)
  | .PerKeyDim => alignUp1024 (c * dk * 4)

/-- Bytes of the Gram matrix's own buffer. Only `PerKeyDim` has one: elsewhere the matrix replaces `Q`. -/
def chunkBwdGramBytes (decay : codegen.recurrence.DecayKind) (c : Nat) (elem_bytes : Nat := 2) : Nat :=
  match decay with
  | .PerKeyDim => alignUp1024 (c * c * elem_bytes)
  | _ => 0

/-- A keywise update stages W in stripes over the retired Gram matrix. -/
def chunkBwdW (decay : codegen.recurrence.DecayKind) (width : Nat) : Nat :=
  match decay with
  | .PerKeyDim => 0
  | _ => width

/-- A one-stage carry can put the input in a tile released before it is read. -/
def prefetchedBytes (reuse : Bool) (need retired : Nat) : Nat :=
  if reuse = true ∧ need ≤ retired then 0 else need

/-- The operands held together at the start of a step, with space for a later input
only if no retired buffer can hold it or if the next step loads concurrently. -/
def chunkBwdStageBytes (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (reuse : Bool) (c dk vb : Nat) (elem_bytes : Nat := 2) (striped : Bool := false) : Nat :=
  let g := chunkBwdGBytes decay c dk
  let do_b := alignUp1024 (c * vb * elem_bytes)
  if striped = true then
    g + prefetchedBytes reuse do_b g
  else
    let qk := alignUp1024 (c * alignUp dk 64 * elem_bytes)
    let w := chunkBwdW decay (if delta_rule = true then qk else 0)
    let dh16 := alignUp1024 (alignUp dk 64 * vb * elem_bytes)
    g + qk + qk + prefetchedBytes reuse do_b g + prefetchedBytes reuse w dh16

/-- Whether a `ChunkBwdWyKey` launch aligns its shared tiles to 1024 bytes (Hopper's swizzled
core-matrix base requirement for 16-bit operands) rather than 128 bytes. -/
def wyAlign1024 (facts : codegen.legalize.NvidiaTargetFacts)
    (dtype : codegen.ir.MmaDType := .Bf16) : Bool :=
  match facts.family with
  | .HopperWgmmaTma => decide (chunkElemBytes dtype = 2)
  | _ => false

/-- Tile alignment in bytes for `ChunkBwdWyKey`: 1024 on Hopper (`align_1024 = true`), 128 elsewhere. -/
def wyAlignNat (align_1024 : Bool) : Nat := if align_1024 = true then 1024 else 128

/-- Ceiling alignment for a `ChunkBwdWyKey` tile: 1024 bytes on Hopper, 128 bytes elsewhere. -/
def alignUpWy (align_1024 : Bool) (x : Nat) : Nat :=
  if align_1024 = true then alignUp1024 x else alignUp128 x

/-- The WY/key launch's decay table at its tile alignment: a column for a head's decay (or `dk / 16`
columns when striped at 4B elements so warp-sum reduction reuses it), a key's for each key's, none without one. -/
def chunkWyGBytes (decay : codegen.recurrence.DecayKind) (c dk : Nat) (align_1024 : Bool := false)
    (elem_bytes : Nat := 2) (striped : Bool := false) : Nat :=
  match decay with
  | .None => 0
  | .PerHead => alignUpWy align_1024 (c * (if striped = true ∧ elem_bytes = 4 then dk / 16 else 1) * 4)
  | .PerKeyDim => alignUpWy align_1024 (c * dk * 4)

/-- The WY/key launch's header: tensor memory's barriers on a tcgen05 family, none on warp tensor cores. -/
def chunkWyHeader (uses_tmem : Bool) : Nat := if uses_tmem = true then 1024 else 0

/-- Exact layout-size SMEM bytes for `ChunkBwdDqDh` (`is_wy_key = false`, 1024-byte tiles) and
`ChunkBwdWyKey` (`is_wy_key = true`, 1024-byte tiles on Hopper 16-bit and 128-byte tiles elsewhere) matching
`backward_tiles` byte-for-byte: a WY/key launch over one value block holds no `dW` tile (`single`) and,
unstriped, lays its state over the scores it no longer reads (`overlay`). -/
def chunkBwdSmemBytes (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (reuse : Bool) (registers c dk vb : Nat) (overlay single uses_tmem : Bool)
    (align_1024 : Bool := false) (elem_bytes : Nat := 2) (striped : Bool := false) : Nat :=
  if is_wy_key = false then
    let dk_pad := alignUp dk 64
    let streamed := if striped = true then 2 * alignUp1024 (c * c * elem_bytes) else 0
    1024 + chunkBwdStageBytes decay delta_rule reuse c dk vb elem_bytes striped +
    streamed +
    (if striped = true then 0 else chunkBwdGramBytes decay c elem_bytes) +
    prefetchedBytes true (alignUp1024 (dk_pad * vb * 4)) registers +
    alignUp1024 (dk_pad * vb * elem_bytes)
  else
    let head := chunkWyHeader uses_tmem + chunkWyGBytes decay c dk align_1024 elem_bytes striped
    let grad := alignUpWy align_1024 (c * dk * 4)
    let dw := if delta_rule = true ∧ single = false then grad else 0
    let sa := alignUpWy align_1024 (c * max vb dk * elem_bytes)
    let ds := alignUpWy align_1024 (c * c * 4)
    if overlay = true then
      head + grad + grad + dw + sa + max (sa + ds) (alignUpWy align_1024 (max c dk * vb * elem_bytes))
    else
      let sb := max (alignUpWy align_1024 (max c dk * vb * elem_bytes)) (alignUpWy align_1024 (c * dk * elem_bytes))
      -- The copied inputs' tiles are sized as a chunk tile is (`chunk_tile_bytes`), in whole 1024s.
      let qk := alignUp1024 (c * dk * elem_bytes)
      let do_b := alignUp1024 (c * vb * elem_bytes)
      head + ds + grad + grad + dw + sa + sb + prefetchedBytes reuse qk qk + prefetchedBytes reuse qk qk +
        prefetchedBytes reuse do_b do_b

/-- Whether a `ChunkBwdWyKey` launch copies its queries, keys and output adjoint ahead (`wy_copies_ahead`):
on warp tensor cores over one value block with 16-bit elements. -/
def copiesAhead (facts : codegen.legalize.NvidiaTargetFacts) (vb dv : Nat)
    (dtype : codegen.ir.MmaDType := .Bf16) : Bool :=
  (match facts.family with
    | .HopperWgmmaTma => false
    | _ => true) && vb == dv && chunkElemBytes dtype == 2

/-- A WY/key launch over its head's whole value width (`single`): it stores `dW` from its registers. -/
def wySingle (wy : Bool) (vb dv : Nat) : Bool := wy && vb == dv

/-- A single WY/key launch over its keys whole (unstriped) lays its state over its retired scores. -/
def wyOverlay (wy : Bool) (vb dv : Nat) (striped : Bool) : Bool := wySingle wy vb dv && !striped

/-- Whether the family's WY/key launch keeps tensor memory's barriers in its header (tcgen05's). -/
def usesTmem (facts : codegen.legalize.NvidiaTargetFacts) : Bool :=
  match facts.family with
  | .BlackwellTcgen05Tmem => true
  | _ => false

def reuseInputs (facts : codegen.legalize.NvidiaTargetFacts) (wy : Bool) (dtype : codegen.ir.MmaDType)
    (decay : codegen.recurrence.DecayKind) (delta : Bool) (c dk vb dv : Nat) (striped : Bool) : Bool :=
  decide (facts.max_smem_bytes.val < chunkBwdSmemBytes wy decay delta false 0 c dk vb
    (wyOverlay wy vb dv striped) (wySingle wy vb dv) (usesTmem facts)
    (wyAlign1024 facts dtype) (chunkElemBytes dtype) striped) ||
    (wy && !copiesAhead facts vb dv dtype)

/-- Two registers per fp32 carry component for the current and arriving values of
the accumulator. The block still allocates registers for all four warps. -/
def carryRegisterBytes (facts : codegen.legalize.NvidiaTargetFacts) (decay : codegen.recurrence.DecayKind)
    (bytes : Nat) (extra_fixed : Nat := 0) : Nat :=
  let owners : Nat := match facts.family with
    | .BlackwellTcgen05Tmem => 64
    | _ => 128
  let fixed : Nat := match facts.family, decay with
    | .AmpereAdaMmaSync, .PerHead | .BlackwellConsumerMmaTma, .PerHead => 128
    | _, _ => 120
  let count := fixed + extra_fixed + bytes / (2 * owners)
  if count ≤ facts.thread_registers.val ∧ count ≤ facts.block_registers.val / 128 then bytes else 0

def residentRegisters (facts : codegen.legalize.NvidiaTargetFacts) (wy : Bool)
    (dtype : codegen.ir.MmaDType) (decay : codegen.recurrence.DecayKind) (dk vb : Nat) : Nat :=
  carryRegisterBytes facts decay (if wy then 0 else alignUp1024 (alignUp dk 64 * vb * 4))
    (if chunkElemBytes dtype = 4 then 72 else 0)

def residentBytes (facts : codegen.legalize.NvidiaTargetFacts) (wy : Bool) (dtype : codegen.ir.MmaDType)
    (decay : codegen.recurrence.DecayKind) (delta : Bool) (c dk vb dv : Nat) (striped : Bool) : Nat :=
  let reuse := reuseInputs facts wy dtype decay delta c dk vb dv striped
  chunkBwdSmemBytes wy decay delta reuse (residentRegisters facts wy dtype decay dk vb) c dk vb
    (wyOverlay wy vb dv striped) (wySingle wy vb dv) (usesTmem facts)
    (wyAlign1024 facts dtype) (chunkElemBytes dtype) striped

/-- Both stages use the same operand layout, excluding the CTA's persistent state. -/
def residentStageBytes (facts : codegen.legalize.NvidiaTargetFacts) (dtype : codegen.ir.MmaDType)
    (decay : codegen.recurrence.DecayKind) (delta : Bool) (c dk vb : Nat) (striped : Bool) : Nat :=
  chunkBwdStageBytes decay delta (reuseInputs facts false dtype decay delta c dk vb vb striped)
    c dk vb (chunkElemBytes dtype) striped

/-- Extra SMEM bytes of a second async stage (`ChunkBwdDqDh`'s per-chunk ring or striped
`ChunkBwdWyKey`'s double-buffered `(Q, K)` key-stripe pair). -/
def chunkBwdExtraStageBytes (facts : codegen.legalize.NvidiaTargetFacts) (is_wy_key : Bool)
    (dtype : codegen.ir.MmaDType) (decay : codegen.recurrence.DecayKind) (delta : Bool)
    (c dk vb : Nat) (striped : Bool) : Nat :=
  if is_wy_key = true then 2 * alignUp1024 (c * dk * chunkElemBytes dtype)
  else residentStageBytes facts dtype decay delta c dk vb striped

/-- Blackwell TMEM columns that hold values at once, before power-of-2 rounding: a slice of at most 64 and,
for `ChunkBwdDqDh` (`is_wy_key = false`) but with `PerKeyDim`, the Gram matrix beside it. The slices of
`ChunkBwdWyKey` have up to `chunk_size` columns. -/
def chunkBwdTmemMin (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind)
    (c vb : Nat) : Nat :=
  match is_wy_key, decay with
  | false, .PerKeyDim => min vb 64
  | false, _ => min vb 64 + c
  | true, _ => c

/-- Exact prefix sums of the simultaneously live tiles. Keywise W reuses the retired Gram tile.
The last tile ends at `lay.total_bytes = chunkBwdSmemBytes ...`. -/
def ChunkBwdSmemLayoutOk (lay : codegen.recurrence.plan.ChunkBwdSmemLayout)
    (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (reuse : Bool) (registers c dk vb : Nat) (overlay single uses_tmem : Bool)
    (align_1024 : Bool := false) (elem_bytes : Nat := 2) (striped : Bool := false) : Prop :=
  lay.total_bytes.val = chunkBwdSmemBytes is_wy_key decay delta_rule reuse registers c dk vb overlay single
    uses_tmem align_1024 elem_bytes striped ∧
  (is_wy_key = false →
    let g := chunkBwdGBytes decay c dk
    let dk_pad := alignUp dk 64
    let do_b := alignUp1024 (c * vb * elem_bytes)
    let dh_f32 := alignUp1024 (dk_pad * vb * 4)
    let dh_16 := alignUp1024 (dk_pad * vb * elem_bytes)
    lay.total_bytes.val % 1024 = 0 ∧
    lay.g_off.val = 1024 ∧
    (striped = false →
      let qk := alignUp1024 (c * dk_pad * elem_bytes)
      let s_b := chunkBwdGramBytes decay c elem_bytes
      lay.q_off.val = 1024 + g ∧
      lay.k_off.val = lay.q_off.val + qk ∧
      lay.do_off.val = lay.k_off.val + qk ∧
      lay.w_off.val = lay.do_off.val + prefetchedBytes reuse do_b g ∧
      lay.s_off.val = lay.w_off.val +
        prefetchedBytes reuse (chunkBwdW decay (if delta_rule = true then qk else 0)) dh_16 ∧
      lay.s_off.val % 1024 = 0 ∧
      lay.dh_f32_off.val = lay.s_off.val + s_b ∧
      lay.dh_16_off.val = lay.dh_f32_off.val + prefetchedBytes true dh_f32 registers ∧
      lay.total_bytes.val = lay.dh_16_off.val + dh_16) ∧
    (striped = true →
      let cc := alignUp1024 (c * c * elem_bytes)
      lay.do_off.val = 1024 + g ∧
      lay.w_off.val = lay.do_off.val + prefetchedBytes reuse do_b g ∧
      lay.s_off.val = lay.w_off.val ∧
      lay.s_off.val % 1024 = 0 ∧
      lay.q_off.val = lay.s_off.val ∧
      lay.k_off.val = lay.q_off.val + cc ∧
      lay.dh_f32_off.val = lay.k_off.val + cc ∧
      lay.dh_16_off.val = lay.dh_f32_off.val + prefetchedBytes true dh_f32 registers ∧
      lay.total_bytes.val = lay.dh_16_off.val + dh_16)) ∧
  (is_wy_key = true →
    let head := chunkWyHeader uses_tmem
    let g := chunkWyGBytes decay c dk align_1024 elem_bytes striped
    let ds := alignUpWy align_1024 (c * c * 4)
    let grad := alignUpWy align_1024 (c * dk * 4)
    let dw := if delta_rule = true ∧ single = false then grad else 0
    let sa := alignUpWy align_1024 (c * max vb dk * elem_bytes)
    lay.total_bytes.val % wyAlignNat align_1024 = 0 ∧
    lay.dh_16_off.val = 0 ∧ lay.dh_f32_off.val = 0 ∧ lay.w_off.val = 0 ∧ lay.s_off.val = 0 ∧
    lay.g_off.val = head ∧
    (overlay = true →
      lay.q_off.val = 0 ∧ lay.k_off.val = 0 ∧ lay.do_off.val = 0 ∧
      lay.dq_off.val = head + g ∧
      lay.dk_off.val = lay.dq_off.val + grad ∧
      lay.dw_off.val = lay.dk_off.val + grad ∧
      lay.sa_off.val = lay.dk_off.val + grad + dw ∧
      lay.sb_off.val = lay.sa_off.val + sa ∧
      lay.ds_off.val = lay.sb_off.val + sa ∧
      lay.total_bytes.val = lay.sb_off.val + max (sa + ds) (alignUpWy align_1024 (max c dk * vb * elem_bytes))) ∧
    (overlay = false →
      let sb := max (alignUpWy align_1024 (max c dk * vb * elem_bytes)) (alignUpWy align_1024 (c * dk * elem_bytes))
      let qk := alignUp1024 (c * dk * elem_bytes)
      let do_b := alignUp1024 (c * vb * elem_bytes)
      lay.ds_off.val = head + g ∧
      lay.dq_off.val = lay.ds_off.val + ds ∧
      lay.dk_off.val = lay.dq_off.val + grad ∧
      lay.dw_off.val = lay.dk_off.val + grad ∧
      lay.sa_off.val = lay.dk_off.val + grad + dw ∧
      lay.sb_off.val = lay.sa_off.val + sa ∧
      lay.q_off.val = lay.sb_off.val + sb ∧
      lay.k_off.val = lay.q_off.val + prefetchedBytes reuse qk qk ∧
      lay.do_off.val = lay.k_off.val + prefetchedBytes reuse qk qk ∧
      lay.total_bytes.val = lay.do_off.val + prefetchedBytes reuse do_b do_b))

/-- The bytes of the tile a chunk's stage loads beside its keys (`values_bytes`). -/
def chunkedValueBytes (stage : codegen.recurrence.RecurrenceStage) (dtype : codegen.ir.MmaDType)
    (c dk vb : Nat) : Nat :=
  match stage with
  | .IntraChunkSolve => 0
  | .InterChunkState => tileBytesNat dtype (c * vb)
  | .ChunkOutput => tileBytesNat dtype (dk * vb)

/-- The rows and columns of `IntraChunkSolve`'s fp32 Gram matrix, none past it. -/
def chunkedGram (stage : codegen.recurrence.RecurrenceStage) (c : Nat) : Nat :=
  match stage with
  | .IntraChunkSolve => c
  | _ => 0

/-- The chunk decays `IntraChunkSolve` keeps under a head-wide decay. -/
def chunkedGate (decay : codegen.recurrence.DecayKind) (gram : Nat) : Nat :=
  match decay with
  | .PerHead => gram
  | _ => 0

/-- Exact SMEM bytes of a chunked full-tile kernel (`IntraChunkSolve`, `InterChunkState`, `ChunkOutput`)
matching `derive_chunked_smem_layout` byte-for-byte: the barrier header with Blackwell's TMEM slot, `stages` ring
stages of the chunk's keys and its value or state tile, and `IntraChunkSolve`'s Gram matrix and head-wide decays. -/
def chunkedSmemBytesMin (stage : codegen.recurrence.RecurrenceStage) (decay : codegen.recurrence.DecayKind)
    (dtype : codegen.ir.MmaDType) (c dk vb stages : Nat) : Nat :=
  alignUp1024 (alignUp (stages * 16) 64 + 4) +
  stages * alignUp1024 (tileBytesNat dtype (c * dk) + chunkedValueBytes stage dtype c dk vb) +
  alignUp1024 (chunkedGram stage c * chunkedGram stage c * 4) +
  alignUp1024 (chunkedGate decay (chunkedGram stage c) * 4)

/-- Exact Blackwell TMEM column requirement before power-of-2 rounding. -/
def chunkedTmemMin (stage : codegen.recurrence.RecurrenceStage) (dtype : codegen.ir.MmaDType)
    (c vb : Nat) : Nat :=
  (match stage with
   | .IntraChunkSolve => c
   | .InterChunkState => vb * 2
   | .ChunkOutput => vb) +
  (if isFp4DType dtype = true then 8 else 0)

/-- Whether a stage's tile of `tm` key rows is products of `unit` rows (`rows_fit`): a chunk's state holds any number of
them, and every other stage's tile is one product of 64 rows. -/
def RowsFit (stage : codegen.recurrence.RecurrenceStage) (tm unit : Nat) : Prop :=
  match stage with
  | .InterChunkState => tm % unit = 0
  | _ => tm = 64

/-- What a family's MMA takes of a stage's tile of `tm × tn × tk` in `dtype` (`family_tiles`). A chunk's state holds
its key rows as products of 64 rows (a consumer warpgroup's) on Hopper and of 16 (a warp's) under `mma.sync`; every
other stage's tile is one product of 64 rows there. -/
abbrev FamilyTileOk (family : codegen.legalize.NvidiaIsaFamily) (stage : codegen.recurrence.RecurrenceStage)
    (dtype : codegen.ir.MmaDType) (tm tn tk : Nat) : Prop :=
  1 ≤ tn ∧ tn % 8 = 0 ∧ tk > 0 ∧
  (family = .BlackwellTcgen05Tmem →
    (isFp4DType dtype = true → stage = .IntraChunkSolve ∧ tm = 128) ∧
    (tm = 64 ∨ tm = 128) ∧ tn ≤ 256 ∧ tk % tcgen05K dtype = 0) ∧
  (family = .HopperWgmmaTma →
    (stage ≠ .IntraChunkSolve → dtype = .Bf16 ∨ dtype = .F16) ∧
    RowsFit stage tm 64 ∧
    tn ≤ (match stage with | .InterChunkState => 128 | _ => 256) ∧
    tk % wgmmaK dtype = 0) ∧
  (family ≠ .BlackwellTcgen05Tmem → family ≠ .HopperWgmmaTma →
    (dtype = .Bf16 ∨ dtype = .F16) ∧ RowsFit stage tm 16 ∧
    tn ≤ 128 ∧ tk % mmaSyncK dtype = 0)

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
  FamilyTileOk family stage dtype tm tn tk

/-- The threads of a stage's CTA (`chunked_threads`), of a chunk's state of `dk` key rows: a consumer warpgroup per 64
of them beside a producer warpgroup on Hopper, a warp per 16 under `mma.sync`; every other stage's, two warpgroups on
Hopper and four warps under `mma.sync`; one warpgroup on Blackwell's tensor memory. -/
def chunkedThreads (family : codegen.legalize.NvidiaIsaFamily) (stage : codegen.recurrence.RecurrenceStage)
    (dk : Nat) : Nat :=
  match family with
  | .HopperWgmmaTma => match stage with | .InterChunkState => (dk / 64 + 1) * 128 | _ => 256
  | .BlackwellTcgen05Tmem => 128
  | .AmpereAdaMmaSync | .BlackwellConsumerMmaTma => match stage with | .InterChunkState => dk / 16 * 32 | _ => 128

/-- A legal tile's CTA is whole warps, one at least. -/
theorem chunkedThreads_warps {family : codegen.legalize.NvidiaIsaFamily}
    {stage : codegen.recurrence.RecurrenceStage} {decay : codegen.recurrence.DecayKind}
    {dtype : codegen.ir.MmaDType} {c dk vb : Nat} (h : ChunkedFamilyTilesOk family stage decay dtype c dk vb) :
    32 ≤ chunkedThreads family stage dk ∧ chunkedThreads family stage dk % 32 = 0 := by
  obtain ⟨_, hdk, _, _, _, _, _, _, _, hmma⟩ := h
  cases family <;> cases stage <;> simp [chunkedThreads] <;> try omega
  all_goals
    have h16 := (hmma (fun h => by cases h) (fun h => by cases h)).2.1
    simp only [RowsFit] at h16
    omega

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

/-- `Rime.Cute.alignUpNat` at the step's packing and a chunk's swizzle period. -/
private theorem rec_align_one (n : Nat) : Rime.Cute.alignUpNat n 1 = n := by
  unfold Rime.Cute.alignUpNat
  simp [Nat.mod_one]

private theorem rec_align_period (n : Nat) : Rime.Cute.alignUpNat n 1024 = alignUp1024 n := by
  unfold Rime.Cute.alignUpNat alignUp1024
  split <;> omega

private theorem rec_cursor_overlay (left right : rime_ptx.rime_cute.storage.SmemStorage)
    (hl : PtxSmemStorageOk left 1024) (hr : PtxSmemStorageOk right 1024) :
    rime_ptx.rime_cute.storage.SmemStorage.overlay left right ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok _ => p.2.end.val = max left.end.val right.end.val ∧ PtxSmemStorageOk p.2 1024 ⦄ := by
  apply WP.spec_mono (ptx_smem_storage_overlay_spec left right hl)
  rintro ⟨r, out⟩ h
  cases r with
  | Err _ => trivial
  | Ok _ =>
    obtain ⟨hok, _, _, he⟩ := h
    have aligned : Rime.Cute.alignUpNat right.end.val 1024 = right.end.val := by
      rw [rec_align_period]; have := hr.2.2; unfold alignUp1024; omega
    exact ⟨by rw [he, aligned], hok⟩

private theorem rec_chunk_tile (s : rime_ptx.rime_cute.storage.SmemStorage) (rows columns elem : U32)
    (hs : PtxSmemStorageOk s 1024) :
    rime_ptx.rime_cute.storage.SmemStorage.tile s rows columns elem ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok off => off.val = s.end.val ∧ PtxSmemStorageOk p.2 1024 ∧
          p.2.end.val = s.end.val + alignUp1024 (rows.val * columns.val * elem.val) ⦄ := by
  apply WP.spec_mono (ptx_smem_storage_tile_spec s rows columns elem hs)
  rintro ⟨r, out⟩ h
  cases r with
  | Err _ => trivial
  | Ok off =>
    obtain ⟨ho, hok, he, _⟩ := h
    exact ⟨by rw [ho], hok, by rw [he, rec_align_period]⟩

private theorem rec_align_wy (n : Nat) : Rime.Cute.alignUpNat n 128 = alignUp128 n := by
  unfold Rime.Cute.alignUpNat alignUp128
  split <;> omega

/-- A tile of the WY/key launch's 128-byte storage. -/
private theorem rec_wy_tile (s : rime_ptx.rime_cute.storage.SmemStorage) (rows columns elem : U32)
    (hs : PtxSmemStorageOk s 128) :
    rime_ptx.rime_cute.storage.SmemStorage.tile s rows columns elem ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok off => off.val = s.end.val ∧ PtxSmemStorageOk p.2 128 ∧
          p.2.end.val = s.end.val + alignUp128 (rows.val * columns.val * elem.val) ⦄ := by
  apply WP.spec_mono (ptx_smem_storage_tile_spec s rows columns elem hs)
  rintro ⟨r, out⟩ h
  cases r with
  | Err _ => trivial
  | Ok off =>
    obtain ⟨ho, hok, he, _⟩ := h
    exact ⟨by rw [ho], hok, by rw [he, rec_align_wy]⟩

/-- Two lifetimes of the WY/key launch's 128-byte storage over one base. -/
private theorem rec_wy_overlay (left right : rime_ptx.rime_cute.storage.SmemStorage)
    (hl : PtxSmemStorageOk left 128) (hr : PtxSmemStorageOk right 128) :
    rime_ptx.rime_cute.storage.SmemStorage.overlay left right ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok _ => p.2.end.val = max left.end.val right.end.val ∧ PtxSmemStorageOk p.2 128 ⦄ := by
  apply WP.spec_mono (ptx_smem_storage_overlay_spec left right hl)
  rintro ⟨r, out⟩ h
  cases r with
  | Err _ => trivial
  | Ok _ =>
    obtain ⟨hok, _, _, he⟩ := h
    have aligned : Rime.Cute.alignUpNat right.end.val 128 = right.end.val := by
      rw [rec_align_wy]; have := hr.2.2; unfold alignUp128; omega
    exact ⟨by rw [he, aligned], hok⟩

private theorem rec_word_tile (s : rime_ptx.rime_cute.storage.SmemStorage) (rows columns elem : U32)
    (hs : PtxSmemStorageOk s 1) :
    rime_ptx.rime_cute.storage.SmemStorage.tile s rows columns elem ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok off => off.val = s.end.val ∧ PtxSmemStorageOk p.2 1 ∧
          p.2.end.val = s.end.val + rows.val * columns.val * elem.val ⦄ := by
  apply WP.spec_mono (ptx_smem_storage_tile_spec s rows columns elem hs)
  rintro ⟨r, out⟩ h
  cases r with
  | Err _ => trivial
  | Ok off =>
    obtain ⟨ho, hok, he, _⟩ := h
    exact ⟨by rw [ho], hok, by rw [he, rec_align_one]⟩

private theorem rec_layout_error {T : Type} (e : rime_ptx.rime_cute.layout.LayoutError) :
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual T
      codegen.recurrence.plan.RecurrencePlanError.Insts.CoreConvertFromLayoutError (.Err e) =
        ok (.Err (match e with | .Overflow => .SmemBudgetExceeded | _ => .InvalidDimensions)) := by
  cases e <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    codegen.recurrence.plan.RecurrencePlanError.Insts.CoreConvertFromLayoutError.from]

/-- A successful reservation continues with the returned offset and
updated storage. The plan translates an allocation error immediately. -/
local macro "place_tile " h:term : tactic =>
  `(tactic| (
    apply rec_spec_bind_prod2 $h
    intro result
    cases result
    case Err =>
      intro _ _
      simp only [rec_try_branch_err, bind_ok, rec_layout_error, WP.spec_ok]
    rename_i off
    revert off
    simp only [rec_try_branch_ok, bind_ok]))

private theorem rec_cursor_new (a : U32) (ha : a ≠ 0#u32) :
    rime_ptx.rime_cute.storage.SmemStorage.new a = ok (.Ok { «end» := 0#u32, alignment := a }) := by
  simp only [rime_ptx.rime_cute.storage.SmemStorage.new, ha, ↓reduceIte]

private theorem rec_chunk_bytes (rows cols elem : U32) :
    codegen.recurrence.plan.chunk_tile_bytes rows cols elem ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = alignUp1024 (rows.val * cols.val * elem.val) ∧ b.val % 1024 = 0 ⦄ := by
  unfold codegen.recurrence.plan.chunk_tile_bytes
  simp only [rec_cursor_new 1024#u32 (by decide), bind_ok, rec_try_branch_ok]
  place_tile (rec_chunk_tile ⟨0#u32, 1024#u32⟩ rows cols elem ⟨rfl, by decide, rfl⟩)
  rintro _ s ⟨_, hs, he⟩
  simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok, WP.spec_ok]
  exact ⟨by simpa using he, hs.2.2⟩

private theorem rec_pack_after (last align : U32) :
    codegen.recurrence.plan.packed_after last align ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s => PtxSmemStorageOk s 1 ∧ last.val ≤ s.end.val ∧ s.end.val % align.val = 0 ⦄ := by
  unfold codegen.recurrence.plan.packed_after
  apply WP.spec_bind (checked_align_up_spec last align)
  intro o h
  cases o with | none => simp only [WP.spec_ok] | some start =>
  simp only [rec_cursor_new 1#u32 (by decide), bind_ok, rec_try_branch_ok]
  place_tile (rec_word_tile ⟨0#u32, 1#u32⟩ 1#u32 start 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ s ⟨_, hs, he⟩
  have heq : s.end.val = start.val := by simpa using he
  simp only [WP.spec_ok, heq]
  exact ⟨hs, h.2.2.1, h.2.2.2.2⟩

private theorem rec_aligned (n : Nat) : alignUp1024 n % 1024 = 0 := by simp [alignUp1024]

private theorem rec_unpadded (n : Nat) (h : n % 1024 = 0) : alignUp1024 n = n := by
  unfold alignUp1024
  omega

/-- The step's rows packed after its warp-reduce scratch, each where the last ends. -/
def StepSmemLayoutOk (l : codegen.recurrence.plan.StepSmemLayout) (is_bwd : Bool)
    (decay : codegen.recurrence.DecayKind) (delta_rule : Bool) (dk dv : Nat) : Prop :=
  l.total_bytes.val = stepSmemBytesMin is_bwd decay delta_rule dk dv ∧
  l.q_off.val = 128 ∧
  l.k_off.val = l.q_off.val + dk * 4 ∧
  l.g_off.val = l.k_off.val + dk * 4 ∧
  l.do_off.val = l.g_off.val + gainBytes decay dk ∧
  l.v_off.val = l.do_off.val + (if is_bwd = true then dv else 0) * 4 ∧
  l.u_off.val = l.v_off.val + (if is_bwd = true then dv else 0) * 4

private theorem rec_gain_columns (decay : codegen.recurrence.DecayKind) (key : U32) :
    codegen.recurrence.plan.gate_columns decay key 0#u32 ⦃ w => w.val * 4 = gainBytes decay key.val ⦄ := by
  cases decay <;> simp [codegen.recurrence.plan.gate_columns, WP.spec_ok, gainBytes]

/-- `derive_step_smem_layout` never panics and places each row of a step where the one before it ends, its
total `stepSmemBytesMin`'s exactly. -/
@[step]
theorem derive_step_smem_layout_spec
    (is_bwd : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (key_dim value_dim : Std.U32) :
    codegen.recurrence.plan.derive_step_smem_layout is_bwd decay delta_rule key_dim value_dim ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l => StepSmemLayoutOk l is_bwd decay delta_rule key_dim.val value_dim.val ⦄ := by
  unfold codegen.recurrence.plan.derive_step_smem_layout
  have hvalues : (if is_bwd then ok value_dim else ok 0#u32 : Result U32) ⦃ v =>
      v.val = if is_bwd = true then value_dim.val else 0 ⦄ := by
    cases is_bwd <;> simp [WP.spec_ok]
  apply WP.spec_bind hvalues
  intro values hv
  have herrors : (if delta_rule then ok values else ok 0#u32 : Result U32) ⦃ e =>
      e.val = if delta_rule = true then values.val else 0 ⦄ := by
    cases delta_rule <;> simp [WP.spec_ok]
  apply WP.spec_bind herrors
  intro errors he
  simp only [rec_cursor_new 1#u32 (by decide), rec_try_branch_ok, bind_ok]
  place_tile (rec_word_tile ⟨0#u32, 1#u32⟩ 1#u32 128#u32 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ hdr ⟨_, ahdr, hhdr⟩
  place_tile (rec_word_tile hdr 1#u32 key_dim 4#u32 ahdr)
  rintro q fQ ⟨oq, aq, hq⟩
  place_tile (rec_word_tile fQ 1#u32 key_dim 4#u32 aq)
  rintro k fK ⟨okey, ak, hk⟩
  apply WP.spec_bind (rec_gain_columns decay key_dim)
  intro cols hcols
  place_tile (rec_word_tile fK 1#u32 cols 4#u32 ak)
  rintro g fG ⟨og, ag, hg⟩
  place_tile (rec_word_tile fG 1#u32 values 4#u32 ag)
  rintro dO fD ⟨od, ad, hd⟩
  place_tile (rec_word_tile fD 1#u32 values 4#u32 ad)
  rintro v fV ⟨ov, av, hvv⟩
  place_tile (rec_word_tile fV 1#u32 errors 4#u32 av)
  rintro u fU ⟨ou, _, hu⟩
  simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok]
  apply WP.spec_bind (checked_align_up_spec fU.end 128#u32)
  intro o htotal
  cases o with | none => simp only [WP.spec_ok] | some total =>
  obtain ⟨_, _, hge, hlt, hmod⟩ := htotal
  have halign : total.val = alignUp128 fU.end.val := alignUp128_eq_of_bounds hge hlt hmod
  have header : hdr.end.val = 128 := by simpa using hhdr
  simp only [show (1#u32 : U32).val = 1 from rfl, show (4#u32 : U32).val = 4 from rfl, one_mul] at hq hk hg hd hvv hu
  simp only [WP.spec_ok, StepSmemLayoutOk]
  refine ⟨?_, by rw [oq, header], by rw [okey, oq, hq], by rw [og, okey, hk], ?_, ?_, ?_⟩
  · have hsum : fU.end.val = 128 + key_dim.val * 8 + gainBytes decay key_dim.val
        + (if is_bwd = true then value_dim.val else 0) * 8
        + (if delta_rule = true then (if is_bwd = true then value_dim.val else 0) else 0) * 4 := by
      rw [hu, hvv, hd, hg, hk, hq, header, he, hv, ← hcols]; ring
    rw [halign, hsum]
    unfold stepSmemBytesMin
    cases is_bwd <;> cases delta_rule <;> cases decay <;>
      simp only [Bool.false_eq_true, ↓reduceIte, gainBytes] <;> congr 1 <;> omega
  · rw [od, og, hg, hcols]
  · rw [ov, od, hd, hv]
  · rw [ou, ov, hvv, hv]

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
    (inner_elems : Std.U32) (swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) :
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
    (value_block : Std.U32) (k_swizzle : rime_ptx.rime_cute.swizzle.SwizzleMode) :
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

/-- The tail every family's tile check ends with: `tn ∈ [1, max_n]`, `8 ∣ tn`, `tk > 0`, `k_unit ∣ tk`. -/
private theorem rec_tile_tail_spec (tm tn tk max_n k_unit : U32) :
    (if tn = 0#u32 then
      ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
     else if tn > max_n then
      ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
     else do
      let bm ← core.num.U32.is_multiple_of tn 8#u32
      if bm = true then
        if tk = 0#u32 then
          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
        else do
          let bk ← core.num.U32.is_multiple_of tk k_unit
          if bk = true then ok (core.result.Result.Ok (tm, tn, tk))
          else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
      else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)) ⦃ r =>
    match r with
    | .Err _ => True
    | .Ok t =>
      t = (tm, tn, tk) ∧ 1 ≤ tn.val ∧ tn.val ≤ max_n.val ∧ tn.val % 8 = 0 ∧
      tk.val > 0 ∧ tk.val % k_unit.val = 0 ⦄ := by
  by_cases htn0 : tn = 0#u32
  · simp only [htn0, ↓reduceIte, WP.spec_ok]
  · simp only [htn0, ↓reduceIte]
    by_cases htn_max : tn > max_n
    · simp only [htn_max, ↓reduceIte, WP.spec_ok]
    · simp only [htn_max, ↓reduceIte]
      step as ⟨bm, hbm⟩
      cases bm
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have htn8 : tn.val % 8 = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
        by_cases htk0 : tk = 0#u32
        · simp only [htk0, ↓reduceIte, WP.spec_ok]
        · simp only [htk0, ↓reduceIte]
          step as ⟨bk, hbk⟩
          cases bk
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]
            have htk_mod : tk.val % k_unit.val = 0 := by
              simpa [core.num.U32.is_multiple_of] using hbk
            exact ⟨trivial, by scalar_tac, by scalar_tac, htn8, by scalar_tac, htk_mod⟩

/-- Blackwell's tile check from its `tcgen05` K: `tm ∈ {64, 128}`, then the tail with `tn ≤ 256`. -/
private theorem rec_bw_tile_spec (dtype : codegen.ir.MmaDType) (tm tn tk : U32) :
    (do
      let tc_k ← codegen.ir.MmaDType.tcgen05_k dtype
      if tm != 64#u32 then
        if tm != 128#u32 then
          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
        else if tn = 0#u32 then
          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
        else if tn > 256#u32 then
          ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
        else do
          let bm ← core.num.U32.is_multiple_of tn 8#u32
          if bm = true then
            if tk = 0#u32 then
              ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
            else do
              let bk ← core.num.U32.is_multiple_of tk tc_k
              if bk = true then ok (core.result.Result.Ok (tm, tn, tk))
              else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
      else if tn = 0#u32 then
        ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
      else if tn > 256#u32 then
        ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
      else do
        let bm ← core.num.U32.is_multiple_of tn 8#u32
        if bm = true then
          if tk = 0#u32 then
            ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
          else do
            let bk ← core.num.U32.is_multiple_of tk tc_k
            if bk = true then ok (core.result.Result.Ok (tm, tn, tk))
            else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
        else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)) ⦃ r =>
    match r with
    | .Err _ => True
    | .Ok t =>
      t = (tm, tn, tk) ∧ (tm.val = 64 ∨ tm.val = 128) ∧
      1 ≤ tn.val ∧ tn.val ≤ 256 ∧ tn.val % 8 = 0 ∧
      tk.val > 0 ∧ tk.val % tcgen05K dtype = 0 ⦄ := by
  step as ⟨tc_k, htc_eq, _⟩
  by_cases h64 : tm != 64#u32
  · simp only [h64, ↓reduceIte]
    by_cases h128 : tm != 128#u32
    · simp only [h128, ↓reduceIte, WP.spec_ok]
    · simp only [h128]
      have htm128 : tm.val = 128 := by scalar_tac
      apply WP.spec_mono (rec_tile_tail_spec tm tn tk 256#u32 tc_k)
      intro r hr; cases r with
      | Err _ => trivial
      | Ok t =>
        obtain ⟨ht, h1, h2, h3, h4, h5⟩ := hr
        rw [htc_eq] at h5
        exact ⟨ht, Or.inr htm128, h1, h2, h3, h4, h5⟩
  · simp only [h64]
    have htm64 : tm.val = 64 := by scalar_tac
    apply WP.spec_mono (rec_tile_tail_spec tm tn tk 256#u32 tc_k)
    intro r hr; cases r with
    | Err _ => trivial
    | Ok t =>
      obtain ⟨ht, h1, h2, h3, h4, h5⟩ := hr
      rw [htc_eq] at h5
      exact ⟨ht, Or.inl htm64, h1, h2, h3, h4, h5⟩

/-- `rows_fit`: where it accepts a stage's tile of `tm` key rows, they are products of `unit` rows (`RowsFit`). -/
@[step]
private theorem rows_fit_spec (stage : codegen.recurrence.RecurrenceStage) (tm unit : Std.U32) :
    codegen.recurrence.plan.rows_fit stage tm unit ⦃ b => b = true → RowsFit stage tm.val unit.val ⦄ := by
  unfold codegen.recurrence.plan.rows_fit
  cases stage
  · simp only [WP.spec_ok, decide_eq_true_eq]
    intro h; subst h; simp [RowsFit]
  · apply WP.spec_mono (core.num.U32.is_multiple_of.spec tm unit)
    intro b hb h; subst h
    simp only [RowsFit]; simpa using hb
  · simp only [WP.spec_ok, decide_eq_true_eq]
    intro h; subst h; simp [RowsFit]

/-- `family_tiles`: where it accepts a stage's tile of `tm × tn × tk`, the family's MMA takes it in the config's
dtype (`FamilyTileOk`). -/
@[step]
private theorem family_tiles_spec (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) (tm tn tk : Std.U32) :
    codegen.recurrence.plan.family_tiles cfg tm tn tk ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t => t = (tm, tn, tk) ∧ FamilyTileOk cfg.family cfg.stage cfg.dtype tm.val tn.val tk.val ⦄ := by
  have hdt_bf16 :
      (match cfg.dtype with
       | .Bf16 => ok (codegen.ir.MmaDType.Bf16, true)
       | .F16 => ok (codegen.ir.MmaDType.F16, true)
       | .Tf32 => ok (codegen.ir.MmaDType.Tf32, false)
       | .F8E4M3 => ok (codegen.ir.MmaDType.F8E4M3, false)
       | .F8E5M2 => ok (codegen.ir.MmaDType.F8E5M2, false)
       | .NvFp4 => ok (codegen.ir.MmaDType.NvFp4, false)
       | .MxFp4 => ok (codegen.ir.MmaDType.MxFp4, false)) ⦃ p =>
        p.1 = cfg.dtype ∧ (p.2 = true ↔ (cfg.dtype = .Bf16 ∨ cfg.dtype = .F16)) ⦄ := by
    cases cfg.dtype <;> simp
  unfold codegen.recurrence.plan.family_tiles
  cases hfam : cfg.family
  -- `mma.sync`: bf16 or f16, key rows in warps' m16 products for a chunk's state, `tn ≤ 128`.
  case AmpereAdaMmaSync | BlackwellConsumerMmaTma =>
    apply rec_spec_bind_prod2 hdt_bf16
    rintro md b ⟨hmd, hb⟩
    dsimp only at hmd hb
    cases b
    · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
    · rw [ite_eq_left rfl]
      have hbf : cfg.dtype = .Bf16 ∨ cfg.dtype = .F16 := hb.mp rfl
      step as ⟨mk, hmk_eq, _⟩
      step as ⟨b1, hb1⟩
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        apply WP.spec_mono (rec_tile_tail_spec tm tn tk 128#u32 mk)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok t =>
          obtain ⟨rfl, htn1, htn_max, htn8, htk_pos, htk_mod⟩ := hr
          rw [hmk_eq, hmd] at htk_mod
          exact ⟨rfl, htn1, htn8, htk_pos, (fun h => by cases h), (fun h => by cases h),
            (fun _ _ => ⟨hbf, hb1 rfl, htn_max, htk_mod⟩)⟩
  -- Hopper: an intra-chunk solve in any dtype `wgmma` takes, every other stage in bf16 or f16; key rows in consumer
  -- warpgroups' m64 products for a chunk's state; `tn ≤ 128` there, else 256.
  case HopperWgmmaTma =>
    have hst_b :
        (match cfg.stage with
         | .IntraChunkSolve => ok (codegen.recurrence.RecurrenceStage.IntraChunkSolve, true)
         | .InterChunkState => ok (codegen.recurrence.RecurrenceStage.InterChunkState, false)
         | .ChunkOutput => ok (codegen.recurrence.RecurrenceStage.ChunkOutput, false)) ⦃ p =>
          p.1 = cfg.stage ∧ (p.2 = true ↔ cfg.stage = .IntraChunkSolve) ⦄ := by
      cases cfg.stage <;> simp
    -- The tile once its K step `wk` is known: `tn ≤ 128` for a chunk's state, else 256, and the rows `rows_fit` takes.
    have htail : ∀ (wk : U32), wk.val = wgmmaK cfg.dtype →
        (cfg.stage ≠ .IntraChunkSolve → cfg.dtype = .Bf16 ∨ cfg.dtype = .F16) →
        (do
          let b1 ← match cfg.stage with
            | .IntraChunkSolve => ok false
            | .InterChunkState => ok true
            | .ChunkOutput => ok false
          let max_n ← if b1 = true then ok 128#u32 else ok 256#u32
          let b2 ← codegen.recurrence.plan.rows_fit cfg.stage tm 64#u32
          if b2 = true then
            if tn = 0#u32 then
              ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
            else if tn > max_n then
              ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
            else do
              let bm ← core.num.U32.is_multiple_of tn 8#u32
              if bm = true then
                if tk = 0#u32 then
                  ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
                else do
                  let bk ← core.num.U32.is_multiple_of tk wk
                  if bk = true then ok (core.result.Result.Ok (tm, tn, tk))
                  else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
              else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok t => t = (tm, tn, tk) ∧
              FamilyTileOk .HopperWgmmaTma cfg.stage cfg.dtype tm.val tn.val tk.val ⦄ := by
      intro wk hwk hdt
      cases hst : cfg.stage <;>
        first
          | rw [bind_ok, ite_eq_left rfl, bind_ok]
          | rw [bind_ok, ite_eq_right Bool.false_ne_true, bind_ok]
      all_goals
        step as ⟨b, hbr⟩
        cases b
        · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
        · rw [ite_eq_left rfl]
          apply WP.spec_mono (rec_tile_tail_spec tm tn tk _ wk)
          intro r hr; cases r with
          | Err _ => trivial
          | Ok t =>
            obtain ⟨rfl, htn1, htn_max, htn8, htk_pos, htk_mod⟩ := hr
            rw [hwk] at htk_mod
            exact ⟨rfl, htn1, htn8, htk_pos, (fun h => by cases h),
              (fun _ => ⟨fun h => hdt (by rw [hst]; exact h), hbr rfl, htn_max, htk_mod⟩),
              (fun _ h => absurd rfl h)⟩
    apply rec_spec_bind_prod2 hst_b
    rintro rs b ⟨hrs, hb⟩
    dsimp only at hrs hb
    subst hrs
    cases b
    · -- Every other stage: bf16 or f16.
      rw [ite_eq_right Bool.false_ne_true]
      apply rec_spec_bind_prod2 hdt_bf16
      rintro md b1 ⟨hmd, hb1⟩
      dsimp only at hmd hb1
      cases b1
      · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
      · rw [ite_eq_left rfl]
        have hbf : cfg.dtype = .Bf16 ∨ cfg.dtype = .F16 := hb1.mp rfl
        step as ⟨wk, hwk_eq, _⟩
        rw [hmd] at hwk_eq
        exact htail wk hwk_eq (fun _ => hbf)
    · -- An intra-chunk solve: any dtype `wgmma` takes.
      rw [ite_eq_left rfl]
      have hi : cfg.stage = .IntraChunkSolve := hb.mp rfl
      step as ⟨wk, hwk_eq, _⟩
      exact htail wk hwk_eq (fun h => absurd hi h)
  -- Blackwell's tensor memory: block-scaled fp4 only for an intra-chunk solve of 128 rows, tf32 only for an
  -- intra-chunk solve; key rows 64 or 128, `tn ≤ 256` (`rec_bw_tile_spec`).
  case BlackwellTcgen05Tmem =>
    have hfin : ∀ t : U32 × U32 × U32,
        (t = (tm, tn, tk) ∧ (tm.val = 64 ∨ tm.val = 128) ∧ 1 ≤ tn.val ∧ tn.val ≤ 256 ∧ tn.val % 8 = 0 ∧
          tk.val > 0 ∧ tk.val % tcgen05K cfg.dtype = 0) →
        (isFp4DType cfg.dtype = true → cfg.stage = .IntraChunkSolve ∧ tm.val = 128) →
        t = (tm, tn, tk) ∧ FamilyTileOk .BlackwellTcgen05Tmem cfg.stage cfg.dtype tm.val tn.val tk.val := by
      rintro t ⟨rfl, htm, htn1, htn_max, htn8, htk_pos, htk_mod⟩ hfp4
      exact ⟨rfl, htn1, htn8, htk_pos, (fun _ => ⟨hfp4, htm, htn_max, htk_mod⟩), (fun h => by cases h),
        (fun h _ => absurd rfl h)⟩
    step as ⟨b, hb⟩
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have hnfp4 : isFp4DType cfg.dtype = true → cfg.stage = .IntraChunkSolve ∧ tm.val = 128 :=
        fun h => by rw [← hb] at h; cases h
      have hdt_tf32 :
          (match cfg.dtype with
           | .Bf16 => ok (codegen.ir.MmaDType.Bf16, false)
           | .F16 => ok (codegen.ir.MmaDType.F16, false)
           | .Tf32 => ok (codegen.ir.MmaDType.Tf32, true)
           | .F8E4M3 => ok (codegen.ir.MmaDType.F8E4M3, false)
           | .F8E5M2 => ok (codegen.ir.MmaDType.F8E5M2, false)
           | .NvFp4 => ok (codegen.ir.MmaDType.NvFp4, false)
           | .MxFp4 => ok (codegen.ir.MmaDType.MxFp4, false)) ⦃ p =>
            p.1 = cfg.dtype ⦄ := by
        cases cfg.dtype <;> simp
      apply rec_spec_bind_prod2 hdt_tf32
      rintro md b1 hmd
      dsimp only at hmd
      subst hmd
      cases b1
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_mono (rec_bw_tile_spec cfg.dtype tm tn tk)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok t => exact hfin t hr hnfp4
      · simp only [↓reduceIte]
        cases hs : cfg.stage <;> simp only [bind_ok, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
        apply WP.spec_mono (rec_bw_tile_spec cfg.dtype tm tn tk)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok t => rw [← hs]; exact hfin t hr hnfp4
    · simp only [↓reduceIte]
      cases hs : cfg.stage <;> simp only [bind_ok, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
      by_cases h128 : (tm != 128#u32) = true
      · rw [ite_eq_left h128, WP.spec_ok]; trivial
      · rw [ite_eq_right h128]
        have htm128 : tm.val = 128 := by scalar_tac
        apply WP.spec_mono (rec_bw_tile_spec cfg.dtype tm tn tk)
        intro r hr; cases r with
        | Err _ => trivial
        | Ok t => rw [← hs]; exact hfin t hr (fun _ => ⟨hs, htm128⟩)

/-- `validate_chunked_recurrence_tiles`: where it accepts a config, its stages are `1 ..= 8` and its stage's tile is
one its family's MMA takes in its dtype (`ChunkedFamilyTilesOk`). -/
@[step]
theorem validate_chunked_recurrence_tiles_spec
    (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) :
    codegen.recurrence.plan.validate_chunked_recurrence_tiles cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        1 ≤ cfg.stages.val ∧ cfg.stages.val ≤ 8 ∧
        ChunkedFamilyTilesOk cfg.family cfg.stage cfg.decay cfg.dtype
          cfg.chunk_size.val cfg.key_dim.val cfg.value_block.val ∧
        t.1.val = (match cfg.stage with | .IntraChunkSolve => cfg.chunk_size.val | .InterChunkState => cfg.key_dim.val | .ChunkOutput => cfg.chunk_size.val) ∧
        t.2.1.val = (match cfg.stage with | .IntraChunkSolve => cfg.chunk_size.val | .InterChunkState => cfg.value_block.val | .ChunkOutput => cfg.value_block.val) ∧
        t.2.2.val = (match cfg.stage with | .IntraChunkSolve => cfg.key_dim.val | .InterChunkState => cfg.chunk_size.val | .ChunkOutput => cfg.key_dim.val) ⦄ := by
  have spec_bind_prod4 : ∀ {α β γ δ ε : Type} {x : Result (α × β × γ × δ)}
      {f : α → β → γ → δ → Result ε} {P : α × β × γ × δ → Prop} {Q : ε → Prop},
      x ⦃ P ⦄ → (∀ a b c d, P (a, b, c, d) → f a b c d ⦃ Q ⦄) →
      (do let (a, b, c, d) ← x; f a b c d) ⦃ Q ⦄ :=
    fun hx hf => WP.spec_bind hx (fun ⟨a, b, c, d⟩ h => hf a b c d h)
  unfold codegen.recurrence.plan.validate_chunked_recurrence_tiles
  by_cases hs0 : cfg.stages = 0#u32
  · simp only [hs0, ↓reduceIte, WP.spec_ok]
  · simp only [hs0, ↓reduceIte]
    by_cases hs8 : cfg.stages > 8#u32
    · simp only [hs8, ↓reduceIte, WP.spec_ok]
    · simp only [hs8, ↓reduceIte]
      have hst1 : 1 ≤ cfg.stages.val := by scalar_tac
      have hst8 : cfg.stages.val ≤ 8 := by scalar_tac
      by_cases hc0 : cfg.chunk_size = 0#u32
      · simp only [hc0, ↓reduceIte, WP.spec_ok]
      · simp only [hc0, ↓reduceIte]
        by_cases hdk0 : cfg.key_dim = 0#u32
        · simp only [hdk0, ↓reduceIte, WP.spec_ok]
        · simp only [hdk0, ↓reduceIte]
          by_cases hvb0 : cfg.value_block = 0#u32
          · simp only [hvb0, ↓reduceIte, WP.spec_ok]
          · simp only [hvb0, ↓reduceIte]
            have hc_pos : cfg.chunk_size.val > 0 := by scalar_tac
            have hdk_pos : cfg.key_dim.val > 0 := by scalar_tac
            have hvb_pos : cfg.value_block.val > 0 := by scalar_tac
            -- The stage's tile of the config's dims, which `family_tiles` checks.
            have htail : ¬ (isFp4DType cfg.dtype = true ∧ cfg.decay = .PerKeyDim) →
                (do
                  let (rs, tile_m, tile_n, tile_k) ←
                    match cfg.stage with
                    | .IntraChunkSolve => ok (codegen.recurrence.RecurrenceStage.IntraChunkSolve, cfg.chunk_size, cfg.chunk_size, cfg.key_dim)
                    | .InterChunkState => ok (codegen.recurrence.RecurrenceStage.InterChunkState, cfg.key_dim, cfg.value_block, cfg.chunk_size)
                    | .ChunkOutput => ok (codegen.recurrence.RecurrenceStage.ChunkOutput, cfg.chunk_size, cfg.value_block, cfg.key_dim)
                  codegen.recurrence.plan.family_tiles { cfg with stage := rs } tile_m tile_n tile_k) ⦃ r =>
                  match r with
                  | .Err _ => True
                  | .Ok t =>
                    1 ≤ cfg.stages.val ∧ cfg.stages.val ≤ 8 ∧
                    ChunkedFamilyTilesOk cfg.family cfg.stage cfg.decay cfg.dtype
                      cfg.chunk_size.val cfg.key_dim.val cfg.value_block.val ∧
                    t.1.val = (match cfg.stage with | .IntraChunkSolve => cfg.chunk_size.val | .InterChunkState => cfg.key_dim.val | .ChunkOutput => cfg.chunk_size.val) ∧
                    t.2.1.val = (match cfg.stage with | .IntraChunkSolve => cfg.chunk_size.val | .InterChunkState => cfg.value_block.val | .ChunkOutput => cfg.value_block.val) ∧
                    t.2.2.val = (match cfg.stage with | .IntraChunkSolve => cfg.key_dim.val | .InterChunkState => cfg.chunk_size.val | .ChunkOutput => cfg.key_dim.val) ⦄ := by
              intro hno
              have hdims :
                  (match cfg.stage with
                   | .IntraChunkSolve => ok (codegen.recurrence.RecurrenceStage.IntraChunkSolve, cfg.chunk_size, cfg.chunk_size, cfg.key_dim)
                   | .InterChunkState => ok (codegen.recurrence.RecurrenceStage.InterChunkState, cfg.key_dim, cfg.value_block, cfg.chunk_size)
                   | .ChunkOutput => ok (codegen.recurrence.RecurrenceStage.ChunkOutput, cfg.chunk_size, cfg.value_block, cfg.key_dim)) ⦃ q =>
                    q.1 = cfg.stage ∧
                    q.2.1.val = (match cfg.stage with | .IntraChunkSolve => cfg.chunk_size.val | .InterChunkState => cfg.key_dim.val | .ChunkOutput => cfg.chunk_size.val) ∧
                    q.2.2.1.val = (match cfg.stage with | .IntraChunkSolve => cfg.chunk_size.val | .InterChunkState => cfg.value_block.val | .ChunkOutput => cfg.value_block.val) ∧
                    q.2.2.2.val = (match cfg.stage with | .IntraChunkSolve => cfg.key_dim.val | .InterChunkState => cfg.chunk_size.val | .ChunkOutput => cfg.key_dim.val) ⦄ := by
                cases cfg.stage <;> simp
              apply spec_bind_prod4 hdims
              rintro rs tile_m tile_n tile_k ⟨hrs, htm_eq, htn_eq, htk_eq⟩
              dsimp only at hrs htm_eq htn_eq htk_eq
              subst hrs
              apply WP.spec_mono (family_tiles_spec cfg tile_m tile_n tile_k)
              intro r hr; cases r with
              | Err _ => trivial
              | Ok t =>
                obtain ⟨rfl, hfam⟩ := hr
                rw [htm_eq, htn_eq, htk_eq] at hfam
                refine ⟨hst1, hst8, ?_, htm_eq, htn_eq, htk_eq⟩
                unfold ChunkedFamilyTilesOk
                exact ⟨hc_pos, hdk_pos, hvb_pos, hno, hfam⟩
            -- Block-scaled fp4 takes no per-key-dim decay.
            step as ⟨b, hb⟩
            cases b
            · simp only [Bool.false_eq_true, ↓reduceIte]
              exact htail (fun h => by rw [← hb] at h; cases h.1)
            · simp only [↓reduceIte]
              have hdec :
                  (match cfg.decay with
                   | .None => ok (codegen.recurrence.DecayKind.None, false)
                   | .PerHead => ok (codegen.recurrence.DecayKind.PerHead, false)
                   | .PerKeyDim => ok (codegen.recurrence.DecayKind.PerKeyDim, true)) ⦃ p =>
                    p.1 = cfg.decay ∧ (p.2 = true ↔ cfg.decay = .PerKeyDim) ⦄ := by
                cases cfg.decay <;> simp
              apply rec_spec_bind_prod2 hdec
              rintro dk b1 ⟨hdk, hb1⟩
              dsimp only at hdk hb1
              subst hdk
              cases b1
              · simp only [Bool.false_eq_true, ↓reduceIte]
                exact htail (fun h => absurd (hb1.mpr h.2) (by decide))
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

private theorem rec_operand_bytes (dtype : codegen.ir.MmaDType) (rows cols : U32) :
    codegen.recurrence.plan.operand_bytes dtype rows cols ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = tileBytesNat dtype (rows.val * cols.val) ⦄ := by
  unfold codegen.recurrence.plan.operand_bytes
  simp only [lift, bind_ok]
  cases hm : U32.checked_mul rows cols with
  | none => simp only [WP.spec_ok]
  | some e =>
    dsimp only
    have he := ptx_u32_checked_mul_some hm
    apply WP.spec_bind (rec_checked_tile_bytes_spec dtype e)
    intro o ho
    cases o with
    | none => simp only [WP.spec_ok]
    | some b =>
      simp only [WP.spec_ok]
      rw [ho, he]

private theorem rec_values_bytes (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) :
    codegen.recurrence.plan.values_bytes cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = chunkedValueBytes cfg.stage cfg.dtype cfg.chunk_size.val cfg.key_dim.val
          cfg.value_block.val ⦄ := by
  unfold codegen.recurrence.plan.values_bytes codegen.recurrence.plan.chunk_values_tile
  cases hs : cfg.stage
  · simp only [bind_ok, WP.spec_ok, chunkedValueBytes]; rfl
  · simp only [bind_ok]
    apply WP.spec_mono (rec_operand_bytes cfg.dtype cfg.chunk_size cfg.value_block)
    intro r hr; cases r with
    | Err _ => trivial
    | Ok b => simp only [chunkedValueBytes]; exact hr
  · simp only [bind_ok]
    apply WP.spec_mono (rec_operand_bytes cfg.dtype cfg.key_dim cfg.value_block)
    intro r hr; cases r with
    | Err _ => trivial
    | Ok b => simp only [chunkedValueBytes]; exact hr

private theorem rec_pack_after64 (last : U32) :
    codegen.recurrence.plan.packed_after last 64#u32 ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok s => PtxSmemStorageOk s 1 ∧ s.end.val = alignUp last.val 64 ⦄ := by
  unfold codegen.recurrence.plan.packed_after
  apply WP.spec_bind (checked_align_up_spec last 64#u32)
  intro o h
  cases o with | none => simp only [WP.spec_ok] | some start =>
  simp only [rec_cursor_new 1#u32 (by decide), bind_ok, rec_try_branch_ok]
  place_tile (rec_word_tile ⟨0#u32, 1#u32⟩ 1#u32 start 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ s ⟨_, hs, he⟩
  have heq : s.end.val = start.val := by simpa using he
  simp only [WP.spec_ok]
  exact ⟨hs, by rw [heq]; exact rec_alignUp64_eq_of_bounds h.2.2.1 h.2.2.2.1 h.2.2.2.2⟩

private theorem rec_gate_rows (decay : codegen.recurrence.DecayKind) (gram : U32) :
    codegen.recurrence.plan.gate_columns decay 0#u32 gram ⦃ g => g.val = chunkedGate decay gram.val ⦄ := by
  cases decay <;> simp [codegen.recurrence.plan.gate_columns, WP.spec_ok, chunkedGate]

/-- A chunked kernel's header, ring, Gram matrix and decays in order. -/
def ChunkedSmemLayoutOk (l : codegen.recurrence.plan.ChunkedSmemLayout)
    (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) : Prop :=
  l.total_bytes.val = chunkedSmemBytesMin cfg.stage cfg.decay cfg.dtype cfg.chunk_size.val cfg.key_dim.val
    cfg.value_block.val cfg.stages.val ∧
  l.release_off.val = cfg.stages.val * 8 ∧
  l.tmem_slot_off.val = alignUp (cfg.stages.val * 16) 64 ∧
  l.values_off.val = tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) ∧
  l.stage_bytes.val = l.values_off.val + chunkedValueBytes cfg.stage cfg.dtype cfg.chunk_size.val
    cfg.key_dim.val cfg.value_block.val ∧
  l.stage_stride.val = alignUp1024 l.stage_bytes.val ∧
  l.ring_off.val = alignUp1024 (l.tmem_slot_off.val + 4) ∧
  l.tri_off.val = l.ring_off.val + cfg.stages.val * l.stage_stride.val ∧
  l.g_off.val = l.tri_off.val + alignUp1024 (chunkedGram cfg.stage cfg.chunk_size.val *
    chunkedGram cfg.stage cfg.chunk_size.val * 4) ∧
  l.keys_bytes.val = tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) ∧
  l.values_bytes.val = chunkedValueBytes cfg.stage cfg.dtype cfg.chunk_size.val cfg.key_dim.val
    cfg.value_block.val

set_option maxHeartbeats 1000000 in
/-- `derive_chunked_smem_layout` never panics and reserves exactly `chunkedSmemBytesMin`'s bytes. -/
@[step]
theorem derive_chunked_smem_layout_spec (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) :
    codegen.recurrence.plan.derive_chunked_smem_layout cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l => ChunkedSmemLayoutOk l cfg ⦄ := by
  unfold codegen.recurrence.plan.derive_chunked_smem_layout
  apply WP.spec_bind (rec_operand_bytes cfg.dtype cfg.chunk_size cfg.key_dim)
  intro r hkeys
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok keys =>
  simp only [rec_try_branch_ok, bind_ok]
  apply WP.spec_bind (rec_values_bytes cfg)
  intro r hvalues
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok values =>
  simp only [rec_try_branch_ok, bind_ok, rec_cursor_new 1#u32 (by decide)]
  place_tile (rec_word_tile ⟨0#u32, 1#u32⟩ 1#u32 keys 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ fK ⟨_, aK, hK⟩
  place_tile (rec_word_tile fK 1#u32 values 1#u32 aK)
  rintro vo fV ⟨ovo, _, hV⟩
  simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok]
  place_tile (rec_word_tile ⟨0#u32, 1#u32⟩ cfg.stages 8#u32 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ fB ⟨_, aB, hB⟩
  place_tile (rec_word_tile fB cfg.stages 8#u32 1#u32 aB)
  rintro ro fR ⟨oro, _, hR⟩
  apply WP.spec_bind (rec_pack_after64 fR.end)
  intro r hs
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok slot =>
  simp only [rec_try_branch_ok, bind_ok]
  place_tile (rec_word_tile slot 1#u32 1#u32 4#u32 hs.1)
  rintro tslot fS ⟨oto, _, hS⟩
  simp only [rec_cursor_new 1024#u32 (by decide), rec_try_branch_ok, bind_ok]
  place_tile (rec_chunk_tile ⟨0#u32, 1024#u32⟩ 1#u32 fS.end 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ fH ⟨_, aH, hH⟩
  apply WP.spec_bind (rec_chunk_bytes 1#u32 fV.end 1#u32)
  intro r hstride
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok stride =>
  simp only [rec_try_branch_ok, bind_ok]
  place_tile (rec_chunk_tile fH cfg.stages stride 1#u32 aH)
  rintro ringo fRing ⟨oring, aRing, hRing⟩
  have hb : (match cfg.stage with
      | .IntraChunkSolve => ok true
      | .InterChunkState => ok false
      | .ChunkOutput => ok false : Result Bool) ⦃ b => (b = true ↔ cfg.stage = .IntraChunkSolve) ⦄ := by
    cases cfg.stage <;> simp
  apply WP.spec_bind hb
  intro b hbi
  have hgram_spec : (if b then ok cfg.chunk_size else ok 0#u32 : Result U32) ⦃ g =>
      g.val = chunkedGram cfg.stage cfg.chunk_size.val ⦄ := by
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      have hni : cfg.stage ≠ .IntraChunkSolve := fun h => absurd (hbi.mpr h) (by decide)
      cases hs : cfg.stage <;> simp_all [chunkedGram]
    · simp only [↓reduceIte, WP.spec_ok]
      simp [hbi.mp rfl, chunkedGram]
  apply WP.spec_bind hgram_spec
  intro gram hgram
  place_tile (rec_chunk_tile fRing gram gram 4#u32 aRing)
  rintro trio fT ⟨otri, aT, hT⟩
  apply WP.spec_bind (rec_gate_rows cfg.decay gram)
  intro gate hgate
  place_tile (rec_chunk_tile fT 1#u32 gate 4#u32 aT)
  rintro go fG ⟨ogo, _, hG⟩
  simp only [WP.spec_ok, ChunkedSmemLayoutOk]
  simp only [show (1#u32 : U32).val = 1 from rfl, show (4#u32 : U32).val = 4 from rfl,
    show (8#u32 : U32).val = 8 from rfl, one_mul, mul_one] at hK hV hB hR hS hH hstride hRing hT hG
  have hfK : fK.end.val = keys.val := by simpa using hK
  have hfB : fB.end.val = cfg.stages.val * 8 := by simpa using hB
  have hfH : fH.end.val = alignUp1024 fS.end.val := by simpa using hH
  have hslot : tslot.val = alignUp (cfg.stages.val * 16) 64 := by
    rw [oto, hs.2, hR, hfB]; ring_nf
  have hheader : fH.end.val = alignUp1024 (alignUp (cfg.stages.val * 16) 64 + 4) := by
    rw [hfH, hS, ← oto, hslot]
  have hstage : stride.val = alignUp1024 (tileBytesNat cfg.dtype (cfg.chunk_size.val * cfg.key_dim.val) +
      chunkedValueBytes cfg.stage cfg.dtype cfg.chunk_size.val cfg.key_dim.val cfg.value_block.val) := by
    rw [hstride.1, hV, hfK, hkeys, hvalues]
  have hring_pad : alignUp1024 (cfg.stages.val * stride.val) = cfg.stages.val * stride.val :=
    rec_unpadded _ (by rw [Nat.mul_mod, hstride.2, mul_zero, Nat.zero_mod])
  refine ⟨?_, by rw [oro, hfB], hslot, by rw [ovo, hfK, hkeys], by rw [hV, ovo, hvalues], hstride.1,
    by rw [oring, hfH, hS, ← oto], by rw [otri, hRing, hring_pad, oring], by rw [ogo, hT, otri, hgram], hkeys,
    hvalues⟩
  rw [hG, hT, hRing, hring_pad, hheader, hstage, hgate, hgram]
  unfold chunkedSmemBytesMin
  rfl

/-- A stage's threads read its tile's key rows only for a chunk's state, whose are `dk`. -/
theorem chunkedThreads_tile {family : codegen.legalize.NvidiaIsaFamily}
    {stage : codegen.recurrence.RecurrenceStage} {tm c dk : Nat}
    (h : tm = match stage with | .IntraChunkSolve => c | .InterChunkState => dk | .ChunkOutput => c) :
    chunkedThreads family stage tm = chunkedThreads family stage dk := by
  cases stage <;> cases family <;> simp_all [chunkedThreads]

/-- `chunked_threads`: the threads it derives are `chunkedThreads`. -/
@[step]
private theorem chunked_threads_spec (family : codegen.legalize.NvidiaIsaFamily)
    (stage : codegen.recurrence.RecurrenceStage) (tm : Std.U32) :
    codegen.recurrence.plan.chunked_threads family stage tm ⦃ o =>
      ∀ t, o = some t → t.val = chunkedThreads family stage tm.val ⦄ := by
  unfold codegen.recurrence.plan.chunked_threads
  cases family <;> cases stage <;> simp only [bind_ok, ↓reduceIte, Bool.false_eq_true, WP.spec_ok]
  -- One warpgroup, or four warps.
  all_goals try (intro t ht; cases ht; simp [chunkedThreads])
  -- A product of row tiles' warps, a warpgroup beside them on Hopper.
  all_goals
    step as ⟨q, hq⟩
    try (step as ⟨i, hi⟩)
    intro t ht
    have ht' := ptx_u32_checked_mul_some ht
    simp_all [chunkedThreads]

/-- `derive_chunked_recurrence_resources` never panics and certifies exact `ChunkedFamilyTilesOk`,
exact `chunkedSmemBytesMin`, exact Blackwell TMEM sufficiency `chunkedTmemMin ≤ tmem_columns ≤ 512`,
and a CTA of whole warps. -/
@[step]
theorem derive_chunked_recurrence_resources_spec
    (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) :
    codegen.recurrence.plan.derive_chunked_recurrence_resources cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
        1 ≤ cfg.stages.val ∧ cfg.stages.val ≤ 8 ∧
        ChunkedFamilyTilesOk cfg.family cfg.stage cfg.decay cfg.dtype
          cfg.chunk_size.val cfg.key_dim.val cfg.value_block.val ∧
        chunkedSmemBytesMin cfg.stage cfg.decay cfg.dtype cfg.chunk_size.val cfg.key_dim.val
          cfg.value_block.val cfg.stages.val ≤ res.smem_bytes.val ∧
        32 ≤ res.threads_per_block.val ∧ res.threads_per_block.val % 32 = 0 ∧
        res.tmem_columns.val ≤ 512 ∧
        (cfg.family = .BlackwellTcgen05Tmem →
          ¬ (cfg.stage = .IntraChunkSolve ∧ cfg.decay = .PerKeyDim) →
          32 ≤ res.tmem_columns.val ∧
          chunkedTmemMin cfg.stage cfg.dtype cfg.chunk_size.val cfg.value_block.val ≤
            res.tmem_columns.val) ⦄ := by
  unfold codegen.recurrence.plan.derive_chunked_recurrence_resources
  step as ⟨rt, hrt⟩
  cases rt with
  | Err e => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
  | Ok tiles =>
    simp only [rec_try_branch_ok, bind_ok]
    obtain ⟨hst1, hst8, htiles, htm_eq, _, _⟩ := hrt
    rcases tiles with ⟨tile_m, tile_n, tile_k⟩
    -- The CTA's threads: whole warps, for a tile its family takes.
    step as ⟨oth, hoth⟩
    cases oth with
    | none =>
      simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual]
    | some threads =>
      simp only [bind_ok, core.option.Option.ok_or, rec_try_branch_ok]
      have hthr : 32 ≤ threads.val ∧ threads.val % 32 = 0 := by
        rw [hoth threads rfl, chunkedThreads_tile htm_eq]
        exact chunkedThreads_warps htiles
      step as ⟨rsm, hrsm⟩
      cases rsm with
      | Err e => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
      | Ok lay =>
        simp only [rec_try_branch_ok, bind_ok]
        -- Blackwell's tensor memory columns: the stage's base, a block-scaled fp4's pad, rounded.
        have htmem_tail : ∀ (base : U32),
            (do
              let b1 ← codegen.ir.MmaDType.is_block_scaled_fp4 cfg.dtype
              if b1 = true then
                let o ← lift (U32.checked_add base 8#u32)
                match o with
                | none => ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TmemBudgetExceeded)
                | some v =>
                  let r2 ← codegen.recurrence.plan.round_tmem_cols v
                  let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
                  match cf2 with
                  | .Continue val2 =>
                    ok (core.result.Result.Ok ({ tile_m, tile_n, tile_k, smem_bytes := lay.total_bytes, tmem_columns := val2, threads_per_block := threads, direct_pkd_gram := false } : codegen.recurrence.plan.ChunkedRecurrenceResources))
                  | .Break residual =>
                    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                      codegen.recurrence.plan.ChunkedRecurrenceResources
                      (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
              else
                let r2 ← codegen.recurrence.plan.round_tmem_cols base
                let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
                match cf2 with
                | .Continue val2 =>
                  ok (core.result.Result.Ok ({ tile_m, tile_n, tile_k, smem_bytes := lay.total_bytes, tmem_columns := val2, threads_per_block := threads, direct_pkd_gram := false } : codegen.recurrence.plan.ChunkedRecurrenceResources))
                | .Break residual =>
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                    codegen.recurrence.plan.ChunkedRecurrenceResources
                    (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual) ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok res =>
                res.smem_bytes = lay.total_bytes ∧ res.threads_per_block = threads ∧
                32 ≤ res.tmem_columns.val ∧ res.tmem_columns.val ≤ 512 ∧
                base.val + (if isFp4DType cfg.dtype = true then 8 else 0) ≤ res.tmem_columns.val ⦄ := by
          intro base
          step as ⟨b1, hb1⟩
          cases b1
          · simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨r2, hr2⟩
            cases r2 with
            | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
            | Ok val2 =>
              simp only [rec_try_branch_ok, bind_ok, WP.spec_ok]
              obtain ⟨h32, h512, hle, _⟩ := hr2
              refine ⟨trivial, trivial, h32, h512, ?_⟩
              rw [← hb1]; simp only [Bool.false_eq_true, ↓reduceIte]; omega
          · simp only [↓reduceIte, lift, bind_ok]
            cases ha : U32.checked_add base 8#u32 with
            | none => simp only [WP.spec_ok]
            | some v =>
              dsimp only
              have hv := ptx_u32_checked_add_some ha
              step as ⟨r2, hr2⟩
              cases r2 with
              | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
              | Ok val2 =>
                simp only [rec_try_branch_ok, bind_ok, WP.spec_ok]
                obtain ⟨h32, h512, hle, _⟩ := hr2
                refine ⟨trivial, trivial, h32, h512, ?_⟩
                rw [← hb1]; simp only [↓reduceIte]; scalar_tac
        have hst_b :
            (match cfg.stage with
             | .IntraChunkSolve => ok (codegen.recurrence.RecurrenceStage.IntraChunkSolve, true)
             | .InterChunkState => ok (codegen.recurrence.RecurrenceStage.InterChunkState, false)
             | .ChunkOutput => ok (codegen.recurrence.RecurrenceStage.ChunkOutput, false)) ⦃ p =>
              p.1 = cfg.stage ∧ (p.2 = true ↔ cfg.stage = .IntraChunkSolve) ⦄ := by
          cases cfg.stage <;> simp
        apply WP.spec_bind hst_b
        rintro ⟨rs, b_intra⟩ ⟨hrs, hb_intra⟩
        dsimp only at hrs hb_intra
        have hdpkd :
            (if b_intra = true then
               match cfg.decay with
               | .None => ok false | .PerHead => ok false | .PerKeyDim => ok true
             else ok false) ⦃ d =>
              d = true ↔ (cfg.stage = .IntraChunkSolve ∧ cfg.decay = .PerKeyDim) ⦄ := by
          cases b_intra
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨(fun h => by cases h), fun h => absurd (hb_intra.mpr h.1) (by decide)⟩
          · simp only [↓reduceIte]
            have hi : cfg.stage = .IntraChunkSolve := hb_intra.mp rfl
            cases cfg.decay <;> simp [hi]
        apply WP.spec_bind hdpkd
        intro direct_pkd_gram hdpkd_iff
        have hbw_b :
            (match cfg.family with
             | .AmpereAdaMmaSync => ok false
             | .HopperWgmmaTma => ok false
             | .BlackwellTcgen05Tmem => ok true
             | .BlackwellConsumerMmaTma => ok false) ⦃ h =>
              h = true ↔ cfg.family = .BlackwellTcgen05Tmem ⦄ := by
          cases cfg.family <;> simp
        apply WP.spec_bind hbw_b
        intro is_blackwell_dc hbw_iff
        cases is_blackwell_dc
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          have hnbw : cfg.family ≠ .BlackwellTcgen05Tmem := fun h => absurd (hbw_iff.mpr h) (by decide)
          exact ⟨hst1, hst8, htiles, le_of_eq hrsm.1.symm, hthr.1, hthr.2, by decide, fun h => absurd h hnbw⟩
        · simp only [↓reduceIte]
          cases direct_pkd_gram
          · simp only [Bool.false_eq_true, ↓reduceIte]
            cases hrs_c : rs
            · have hst_i : cfg.stage = .IntraChunkSolve := hrs.symm.trans hrs_c
              apply WP.spec_mono (htmem_tail cfg.chunk_size)
              intro r hr; cases r with
              | Err _ => trivial
              | Ok res =>
                obtain ⟨hsm, hth, h32, h512, htm⟩ := hr
                exact ⟨hst1, hst8, htiles, by rw [hsm]; exact le_of_eq hrsm.1.symm, by rw [hth]; exact hthr.1,
                  by rw [hth]; exact hthr.2, h512,
                  fun _ _ => ⟨h32, by rw [hst_i]; unfold chunkedTmemMin; exact htm⟩⟩
            · have hst_s : cfg.stage = .InterChunkState := hrs.symm.trans hrs_c
              have hlift_opt : ∀ {α β : Type} (x : Option α) (f : Option α → Result β) (Q : β → Prop),
                  f x ⦃ Q ⦄ → (do let o ← lift x; f o) ⦃ Q ⦄ := by
                intro α β x f Q hf; simpa [lift, bind_ok] using hf
              cases hm : U32.checked_mul cfg.value_block 2#u32 with
              | none => simp only [lift, bind_ok, WP.spec_ok]
              | some v =>
                apply hlift_opt
                dsimp only
                have hv := ptx_u32_checked_mul_some hm
                apply WP.spec_mono (htmem_tail v)
                intro r hr; cases r with
                | Err _ => trivial
                | Ok res =>
                  obtain ⟨hsm, hth, h32, h512, htm⟩ := hr
                  exact ⟨hst1, hst8, htiles, by rw [hsm]; exact le_of_eq hrsm.1.symm, by rw [hth]; exact hthr.1,
                    by rw [hth]; exact hthr.2, h512,
                    fun _ _ => ⟨h32, by rw [hst_s]; unfold chunkedTmemMin; scalar_tac⟩⟩
            · have hst_o : cfg.stage = .ChunkOutput := hrs.symm.trans hrs_c
              apply WP.spec_mono (htmem_tail cfg.value_block)
              intro r hr; cases r with
              | Err _ => trivial
              | Ok res =>
                obtain ⟨hsm, hth, h32, h512, htm⟩ := hr
                exact ⟨hst1, hst8, htiles, by rw [hsm]; exact le_of_eq hrsm.1.symm, by rw [hth]; exact hthr.1,
                  by rw [hth]; exact hthr.2, h512,
                  fun _ _ => ⟨h32, by rw [hst_o]; unfold chunkedTmemMin; exact htm⟩⟩
          · simp only [↓reduceIte, WP.spec_ok]
            have hpkd := hdpkd_iff.mp rfl
            exact ⟨hst1, hst8, htiles, le_of_eq hrsm.1.symm, hthr.1, hthr.2, by decide, fun _ hnd => absurd hpkd hnd⟩

/-- Bundled invariants of a certified chunked recurrence candidate `(res, k_swz, v_swz)`. -/
def ChunkedCandOk (facts : codegen.legalize.NvidiaTargetFacts)
    (stage : codegen.recurrence.RecurrenceStage) (decay : codegen.recurrence.DecayKind)
    (dtype : codegen.ir.MmaDType) (c dk vb stages : Std.U32)
    (res : codegen.recurrence.plan.ChunkedRecurrenceResources)
    (k_swz v_swz : rime_ptx.rime_cute.swizzle.SwizzleMode) : Prop :=
  let v_outer := match stage with | .ChunkOutput => dk.val | _ => c.val
  1 ≤ stages.val ∧ stages.val ≤ 8 ∧
  ChunkedFamilyTilesOk facts.family stage decay dtype c.val dk.val vb.val ∧
  (facts.supports_tma = true →
    Tma3dDescOk facts.family dtype c.val dk.val (tmaOuterBoxNat c.val) k_swz ∧
    Tma3dDescOk facts.family dtype v_outer vb.val (tmaOuterBoxNat v_outer) v_swz) ∧
  chunkedSmemBytesMin stage decay dtype c.val dk.val vb.val stages.val ≤ res.smem_bytes.val ∧
  res.smem_bytes.val ≤ facts.max_smem_bytes.val ∧
  32 ≤ res.threads_per_block.val ∧ res.threads_per_block.val % 32 = 0 ∧
  res.threads_per_block.val ≤ facts.max_threads_per_block.val ∧
  res.tmem_columns.val ≤ facts.max_tmem_columns.val ∧
  res.tmem_columns.val ≤ 512 ∧
  (facts.family = .BlackwellTcgen05Tmem →
    ¬ (stage = .IntraChunkSolve ∧ decay = .PerKeyDim) →
    32 ≤ res.tmem_columns.val ∧
    chunkedTmemMin stage dtype c.val vb.val ≤ res.tmem_columns.val)

@[step]
private theorem try_chunked_candidate_spec
    (facts : codegen.legalize.NvidiaTargetFacts)
    (cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig)
    (hfam : cfg.family = facts.family) :
    codegen.recurrence.plan.try_chunked_candidate facts cfg ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        ChunkedCandOk facts cfg.stage cfg.decay cfg.dtype cfg.chunk_size cfg.key_dim
          cfg.value_block cfg.stages t.1 t.2.1 t.2.2 ⦄ := by
  unfold codegen.recurrence.plan.try_chunked_candidate
  step as ⟨k_swz⟩
  step as ⟨v_swz⟩
  have hres_tail : ∀ (c' : codegen.recurrence.plan.ChunkedRecurrenceConfig), c' = cfg →
      (facts.supports_tma = true →
        let v_outer := match cfg.stage with | .ChunkOutput => cfg.key_dim.val | _ => cfg.chunk_size.val
        Tma3dDescOk facts.family cfg.dtype cfg.chunk_size.val cfg.key_dim.val
          (tmaOuterBoxNat cfg.chunk_size.val) k_swz ∧
        Tma3dDescOk facts.family cfg.dtype v_outer cfg.value_block.val
          (tmaOuterBoxNat v_outer) v_swz) →
      (do
        let r ← codegen.recurrence.plan.derive_chunked_recurrence_resources c'
        let cf ← core.result.Result.Insts.CoreOpsTry.branch r
        match cf with
        | .Continue val =>
          if val.smem_bytes > facts.max_smem_bytes then
            ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
          else if val.tmem_columns > facts.max_tmem_columns then
            ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TmemBudgetExceeded)
          else if val.threads_per_block > facts.max_threads_per_block then
            ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
          else ok (core.result.Result.Ok (val, k_swz, v_swz))
        | .Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            (codegen.recurrence.plan.ChunkedRecurrenceResources × rime_ptx.rime_cute.swizzle.SwizzleMode × rime_ptx.rime_cute.swizzle.SwizzleMode)
            (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual) ⦃ r =>
        match r with
        | .Err _ => True
        | .Ok t =>
          ChunkedCandOk facts cfg.stage cfg.decay cfg.dtype cfg.chunk_size cfg.key_dim
            cfg.value_block cfg.stages t.1 t.2.1 t.2.2 ⦄ := by
    intro c' hc' htma
    subst hc'
    step as ⟨r, hr⟩
    cases r with
    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [rec_try_branch_ok, bind_ok]
      obtain ⟨hst1, hst8, htiles, hsm_min, htp128, htp256, htm512, htm_bw⟩ := hr
      rw [hfam] at htiles htm_bw
      by_cases hsm : val.smem_bytes > facts.max_smem_bytes
      · simp only [hsm, ↓reduceIte, WP.spec_ok]
      · simp only [hsm, ↓reduceIte]
        by_cases htm : val.tmem_columns > facts.max_tmem_columns
        · simp only [htm, ↓reduceIte, WP.spec_ok]
        · simp only [htm, ↓reduceIte]
          by_cases hth : val.threads_per_block > facts.max_threads_per_block
          · simp only [hth, ↓reduceIte, WP.spec_ok]
          · simp only [hth, ↓reduceIte, WP.spec_ok]
            exact ⟨hst1, hst8, htiles, htma, hsm_min, by scalar_tac, htp128, htp256,
              by scalar_tac, by scalar_tac, htm512, htm_bw⟩
  by_cases htma_b : facts.supports_tma = true
  · rw [ite_eq_left htma_b]
    have hvo :
        (match cfg.stage with
         | .IntraChunkSolve => ok (codegen.recurrence.RecurrenceStage.IntraChunkSolve, cfg.chunk_size)
         | .InterChunkState => ok (codegen.recurrence.RecurrenceStage.InterChunkState, cfg.chunk_size)
         | .ChunkOutput => ok (codegen.recurrence.RecurrenceStage.ChunkOutput, cfg.key_dim)) ⦃ p =>
          p.1 = cfg.stage ∧
          p.2.val = (match cfg.stage with | .ChunkOutput => cfg.key_dim.val | _ => cfg.chunk_size.val) ⦄ := by
      cases cfg.stage <;> simp
    apply WP.spec_bind hvo
    rintro ⟨rs, v_outer⟩ ⟨hrs, hvo_eq⟩
    dsimp only at hrs hvo_eq
    step as ⟨kob, hkob_eq, hkob_ok⟩
    by_cases hk0 : kob = 0#u32
    · simp only [hk0, ↓reduceIte, WP.spec_ok]
    · simp only [hk0, ↓reduceIte]
      have hkpos : kob.val > 0 := by scalar_tac
      obtain ⟨hk1, hk256, hkdiv⟩ := hkob_ok hkpos
      step as ⟨vob, hvob_eq, hvob_ok⟩
      by_cases hv0 : vob = 0#u32
      · simp only [hv0, ↓reduceIte, WP.spec_ok]
      · simp only [hv0, ↓reduceIte]
        have hvpos : vob.val > 0 := by scalar_tac
        obtain ⟨hv1, hv256, hvdiv⟩ := hvob_ok hvpos
        step as ⟨bk, hbk⟩
        cases bk
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        · simp only [↓reduceIte]
          step as ⟨bv, hbv⟩
          cases bv
          · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte]
            apply hres_tail _ (by cases cfg; dsimp only at hrs; rw [hrs])
            intro _
            rw [← hvo_eq]
            exact ⟨⟨by rw [← hkob_eq]; exact hk1, by rw [← hkob_eq]; exact hk256,
                    by rw [← hkob_eq]; exact hkdiv, hbk rfl⟩,
                   ⟨by rw [← hvob_eq]; exact hv1, by rw [← hvob_eq]; exact hv256,
                    by rw [← hvob_eq]; exact hvdiv, hbv rfl⟩⟩
  · rw [ite_eq_right htma_b]
    exact hres_tail cfg rfl (fun h => absurd h htma_b)

@[step]
private theorem try_vb_divisor_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (base_cfg : codegen.recurrence.plan.ChunkedRecurrenceConfig) (vb : Std.U32)
    (hfam : base_cfg.family = facts.family) :
    codegen.recurrence.plan.try_vb_divisor req facts base_cfg vb ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        req.value_dim.val % t.1.val = 0 ∧
        ChunkedCandOk facts base_cfg.stage base_cfg.decay base_cfg.dtype
          base_cfg.chunk_size base_cfg.key_dim t.1 base_cfg.stages t.2.1 t.2.2.1 t.2.2.2 ⦄ := by
  unfold codegen.recurrence.plan.try_vb_divisor
  step as ⟨bm, hbm⟩
  cases bm
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have hdiv : req.value_dim.val % vb.val = 0 := by simpa [core.num.U32.is_multiple_of] using hbm
    have hcand := try_chunked_candidate_spec facts { base_cfg with value_block := vb } hfam
    apply WP.spec_bind hcand
    intro r hr
    cases r with
    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
    | Ok val =>
      simp only [rec_try_branch_ok, bind_ok]
      rcases val with ⟨res, ks, vs⟩
      change ok (core.result.Result.Ok (E := codegen.recurrence.plan.RecurrencePlanError) (vb, res, ks, vs)) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact ⟨hdiv, hr⟩

@[step]
private theorem pick_chunked_vb_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (stage : codegen.recurrence.RecurrenceStage) (chunk_size stages : Std.U32) :
    codegen.recurrence.plan.pick_chunked_vb req facts stage chunk_size stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        req.value_dim.val % t.1.val = 0 ∧
        ChunkedCandOk facts stage req.decay req.dtype chunk_size req.key_dim
          t.1 stages t.2.1 t.2.2.1 t.2.2.2 ⦄ := by
  unfold codegen.recurrence.plan.pick_chunked_vb
  let cfg0 : codegen.recurrence.plan.ChunkedRecurrenceConfig :=
    { family := facts.family, stage, decay := req.decay, dtype := req.dtype,
      chunk_size, key_dim := req.key_dim, value_block := 128#u32, stages }
  have h128_chain :
      (do
        let r128 ← codegen.recurrence.plan.try_vb_divisor req facts cfg0 128#u32
        match r128 with
        | .Ok _ => ok r128
        | .Err _ =>
          let r1 ← codegen.recurrence.plan.try_vb_divisor req facts cfg0 64#u32
          match r1 with
          | .Ok _ => ok r1
          | .Err _ =>
            let r2 ← codegen.recurrence.plan.try_vb_divisor req facts cfg0 32#u32
            match r2 with
            | .Ok _ => ok r2
            | .Err _ =>
              let r3 ← codegen.recurrence.plan.try_vb_divisor req facts cfg0 16#u32
              match r3 with
              | .Ok _ => ok r3
              | .Err _ =>
                let r4 ← codegen.recurrence.plan.try_vb_divisor req facts cfg0 8#u32
                match r4 with
                | .Ok _ => ok r4
                | .Err _ => ok r128) ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        req.value_dim.val % t.1.val = 0 ∧
        ChunkedCandOk facts stage req.decay req.dtype chunk_size req.key_dim
          t.1 stages t.2.1 t.2.2.1 t.2.2.2 ⦄ := by
    apply WP.spec_bind (try_vb_divisor_spec req facts cfg0 128#u32 rfl)
    intro r128 hr128; cases r128 with
    | Ok _ => rw [WP.spec_ok]; exact hr128
    | Err _ =>
      apply WP.spec_bind (try_vb_divisor_spec req facts cfg0 64#u32 rfl)
      intro r64 hr64; cases r64 with
      | Ok _ => rw [WP.spec_ok]; exact hr64
      | Err _ =>
        apply WP.spec_bind (try_vb_divisor_spec req facts cfg0 32#u32 rfl)
        intro r32 hr32; cases r32 with
        | Ok _ => rw [WP.spec_ok]; exact hr32
        | Err _ =>
          apply WP.spec_bind (try_vb_divisor_spec req facts cfg0 16#u32 rfl)
          intro r16 hr16; cases r16 with
          | Ok _ => rw [WP.spec_ok]; exact hr16
          | Err _ =>
            apply WP.spec_bind (try_vb_divisor_spec req facts cfg0 8#u32 rfl)
            intro r8 hr8; cases r8 with
            | Ok _ => rw [WP.spec_ok]; exact hr8
            | Err _ => simp only [WP.spec_ok]
  by_cases hreq : req.requested_value_block > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact try_vb_divisor_spec req facts cfg0 req.requested_value_block rfl
  · simp only [hreq, ↓reduceIte]
    by_cases hle : req.value_dim ≤ 256#u32
    · simp only [hle, ↓reduceIte]
      apply WP.spec_bind (try_vb_divisor_spec req facts cfg0 req.value_dim rfl)
      intro r0 hr0; cases r0 with
      | Ok _ => rw [WP.spec_ok]; exact hr0
      | Err _ => exact h128_chain
    · simp only [hle, ↓reduceIte]
      exact h128_chain

@[step]
private theorem try_chunk_size_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (stage : codegen.recurrence.RecurrenceStage) (stages c : Std.U32) :
    codegen.recurrence.plan.try_chunk_size req facts stage stages c ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        req.value_dim.val % t.2.1.val = 0 ∧
        ChunkedCandOk facts stage req.decay req.dtype t.1 req.key_dim
          t.2.1 stages t.2.2.1 t.2.2.2.1 t.2.2.2.2 ⦄ := by
  unfold codegen.recurrence.plan.try_chunk_size
  step as ⟨r, hr⟩
  cases r with
  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
  | Ok val =>
    simp only [rec_try_branch_ok, bind_ok]
    rcases val with ⟨vb, res, ks, vs⟩
    change ok (core.result.Result.Ok (E := codegen.recurrence.plan.RecurrencePlanError) (c, vb, res, ks, vs)) ⦃ _ ⦄
    rw [WP.spec_ok]
    exact ⟨hr.1, hr.2⟩

@[step]
private theorem pick_chunked_for_stages_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (stage : codegen.recurrence.RecurrenceStage) (stages : Std.U32) :
    codegen.recurrence.plan.pick_chunked_for_stages req facts stage stages ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        req.value_dim.val % t.2.1.val = 0 ∧
        ChunkedCandOk facts stage req.decay req.dtype t.1 req.key_dim
          t.2.1 stages t.2.2.1 t.2.2.2.1 t.2.2.2.2 ⦄ := by
  unfold codegen.recurrence.plan.pick_chunked_for_stages
  by_cases hreq : req.requested_chunk_size > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact try_chunk_size_spec req facts stage stages req.requested_chunk_size
  · simp only [hreq, ↓reduceIte]
    step as ⟨r128, hr128⟩
    cases r128 with
    | Ok _ => rw [WP.spec_ok]; exact hr128
    | Err _ =>
      step as ⟨r64, hr64⟩
      cases r64 with
      | Ok _ => rw [WP.spec_ok]; exact hr64
      | Err _ =>
        step as ⟨r32, hr32⟩
        cases r32 with
        | Ok _ => rw [WP.spec_ok]; exact hr32
        | Err _ =>
          step as ⟨r16, hr16⟩
          cases r16 with
          | Ok _ => rw [WP.spec_ok]; exact hr16
          | Err _ => simp only [WP.spec_ok]

/-- End-to-end certified invariants of `RecurrenceLaunchPlan` across all 10 recurrence & conv1d kinds. -/
def RecurrencePlanOk (p : codegen.recurrence.plan.RecurrenceLaunchPlan)
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (striped : Bool := false) : Prop :=
  p.family = facts.family ∧
  p.chunk_size.val > 0 ∧ p.key_dim.val > 0 ∧ p.value_block.val > 0 ∧
  1 ≤ p.stages.val ∧ p.stages.val ≤ 8 ∧
  32 ≤ p.threads_per_block.val ∧ p.threads_per_block.val % 32 = 0 ∧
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
    ChunkBwdDTypeOk req.dtype req.decay ∧
    ChunkBwdStripedOk false striped req.dtype req.decay req.key_dim.val ∧
    p.chunk_size.val = 64 ∧ p.key_dim = req.key_dim ∧
    16 ≤ p.key_dim.val ∧ p.key_dim.val ≤ 256 ∧ p.key_dim.val % 16 = 0 ∧
    16 ≤ p.value_block.val ∧ p.value_block.val ≤ chunkBwdMaxVb false striped ∧ p.value_block.val % 16 = 0 ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.batch.val * req.num_heads.val ≤ 2147483647 ∧
    req.value_dim.val / p.value_block.val ≤
      (if req.batch.val * req.num_heads.val ≤ 65535 then 2147483647 else 65535) ∧
    p.smem_bytes.val = residentBytes facts false req.dtype req.decay req.delta_rule p.chunk_size.val req.key_dim.val p.value_block.val req.value_dim.val striped +
      (if p.stages.val ≤ 1 then 0 else
        residentStageBytes facts req.dtype req.decay req.delta_rule p.chunk_size.val req.key_dim.val p.value_block.val striped) ∧
    p.smem_bytes.val % 1024 = 0 ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkBwdTmemMin false req.decay p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkBwdWyKey →
    ChunkBwdDTypeOk req.dtype req.decay ∧
    p.chunk_size.val = 64 ∧ p.key_dim = req.key_dim ∧
    16 ≤ p.key_dim.val ∧ p.key_dim.val ≤ 256 ∧ p.key_dim.val % 16 = 0 ∧
    16 ≤ p.value_block.val ∧ p.value_block.val ≤ chunkBwdMaxVb true striped ∧ p.value_block.val % 16 = 0 ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    (req.seq_len.val + 63) / 64 ≤ 2147483647 ∧ req.batch.val * req.num_heads.val ≤ 65535 ∧
    p.smem_bytes.val = residentBytes facts true req.dtype req.decay req.delta_rule p.chunk_size.val req.key_dim.val p.value_block.val req.value_dim.val striped +
      (if p.stages.val ≤ 1 then 0 else 2 * alignUp1024 (p.chunk_size.val * req.key_dim.val * chunkElemBytes req.dtype)) ∧
    p.smem_bytes.val % 128 = 0 ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkBwdTmemMin true req.decay p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkIntra →
    p.key_dim = req.key_dim ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.has_state_in = false ∧ req.has_state_out = false ∧ req.accurate = false ∧
    req.batch.val * req.num_heads.val ≤ 65535 ∧
    (facts.supports_tma = true →
      Tma3dDescOk facts.family req.dtype p.chunk_size.val req.key_dim.val p.k_outer_box.val p.swizzle ∧
      Tma3dDescOk facts.family req.dtype p.chunk_size.val p.value_block.val p.v_outer_box.val p.v_swizzle) ∧
    ChunkedFamilyTilesOk facts.family .IntraChunkSolve req.decay req.dtype
      p.chunk_size.val req.key_dim.val p.value_block.val ∧
    chunkedSmemBytesMin .IntraChunkSolve req.decay req.dtype p.chunk_size.val req.key_dim.val p.value_block.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem → req.decay ≠ .PerKeyDim →
      32 ≤ p.tmem_columns.val ∧ chunkedTmemMin .IntraChunkSolve req.dtype p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkState →
    p.key_dim = req.key_dim ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.has_state_in = false ∧ req.has_state_out = false ∧ req.accurate = false ∧
    req.batch.val * req.num_heads.val ≤ 65535 ∧
    (facts.supports_tma = true →
      Tma3dDescOk facts.family req.dtype p.chunk_size.val req.key_dim.val p.k_outer_box.val p.swizzle ∧
      Tma3dDescOk facts.family req.dtype p.chunk_size.val p.value_block.val p.v_outer_box.val p.v_swizzle) ∧
    ChunkedFamilyTilesOk facts.family .InterChunkState req.decay req.dtype
      p.chunk_size.val req.key_dim.val p.value_block.val ∧
    chunkedSmemBytesMin .InterChunkState req.decay req.dtype p.chunk_size.val req.key_dim.val p.value_block.val p.stages.val ≤ p.smem_bytes.val ∧
    (facts.family = .BlackwellTcgen05Tmem →
      32 ≤ p.tmem_columns.val ∧ chunkedTmemMin .InterChunkState req.dtype p.chunk_size.val p.value_block.val ≤ p.tmem_columns.val)) ∧
  (req.kind = .ChunkOutput →
    p.key_dim = req.key_dim ∧
    req.value_dim.val % p.value_block.val = 0 ∧
    req.has_state_in = false ∧ req.has_state_out = false ∧ req.accurate = false ∧
    req.batch.val * req.num_heads.val ≤ 65535 ∧
    (facts.supports_tma = true →
      Tma3dDescOk facts.family req.dtype p.chunk_size.val req.key_dim.val p.k_outer_box.val p.swizzle ∧
      Tma3dDescOk facts.family req.dtype req.key_dim.val p.value_block.val p.v_outer_box.val p.v_swizzle) ∧
    ChunkedFamilyTilesOk facts.family .ChunkOutput req.decay req.dtype
      p.chunk_size.val req.key_dim.val p.value_block.val ∧
    chunkedSmemBytesMin .ChunkOutput req.decay req.dtype p.chunk_size.val req.key_dim.val p.value_block.val p.stages.val ≤ p.smem_bytes.val ∧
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
      obtain ⟨hw1, hc_pos, hpdl, _, _, htp_or, htp_hw⟩ := hrv
      have htp32 : 32 ≤ val.val := by omega
      have htpw : val.val % 32 = 0 := by omega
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
            exact ⟨rfl, by scalar_tac, by scalar_tac, hc_pos, by scalar_tac, by scalar_tac, htp32, htpw, htp_hw,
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
          exact ⟨rfl, by scalar_tac, by scalar_tac, hc_pos, by scalar_tac, by scalar_tac, htp32, htpw, htp_hw,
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
                              let r ← codegen.recurrence.plan.derive_step_smem_layout is_bwd req.decay req.delta_rule req.key_dim req.value_dim
                              let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                              match cf with
                              | .Continue val =>
                                if val.total_bytes > facts.max_smem_bytes then
                                  ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                else
                                  ok (core.result.Result.Ok
                                    ({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                       value_block := req.value_dim, conv_width := 0#u32, stages := 1#u32,
                                       threads_per_block := 128#u32, smem_bytes := val.total_bytes, tmem_columns := 0#u32,
                                       swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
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
                              by_cases hsmx : val.total_bytes > facts.max_smem_bytes
                              · simp only [hsmx, ↓reduceIte, WP.spec_ok]
                              · simp only [hsmx, ↓reduceIte]
                                rw [WP.spec_ok]; unfold RecurrencePlanOk
                                have hsm_max : val.total_bytes.val ≤ facts.max_smem_bytes.val := by scalar_tac
                                have hsm_min := le_of_eq hr.1.symm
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
                                  let r ← codegen.recurrence.plan.derive_step_smem_layout is_bwd req.decay req.delta_rule req.key_dim req.value_dim
                                  let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                                  match cf with
                                  | .Continue val =>
                                    if val.total_bytes > facts.max_smem_bytes then
                                      ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                    else
                                      ok (core.result.Result.Ok
                                        ({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                           value_block := req.value_dim, conv_width := 0#u32, stages := 1#u32,
                                           threads_per_block := 128#u32, smem_bytes := val.total_bytes, tmem_columns := 0#u32,
                                           swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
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
                                  let r ← codegen.recurrence.plan.derive_step_smem_layout is_bwd req.decay req.delta_rule req.key_dim req.value_dim
                                  let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                                  match cf with
                                  | .Continue val =>
                                    if val.total_bytes > facts.max_smem_bytes then
                                      ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.SmemBudgetExceeded)
                                    else
                                      ok (core.result.Result.Ok
                                        ({ family := facts.family, chunk_size := 1#u32, key_dim := req.key_dim,
                                           value_block := req.value_dim, conv_width := 0#u32, stages := 1#u32,
                                           threads_per_block := 128#u32, smem_bytes := val.total_bytes, tmem_columns := 0#u32,
                                           swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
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

private theorem plan_chunked_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (stage : codegen.recurrence.RecurrenceStage)
    (hmatch : (stage = .IntraChunkSolve ∧ req.kind = .ChunkIntra) ∨
              (stage = .InterChunkState ∧ req.kind = .ChunkState) ∨
              (stage = .ChunkOutput ∧ req.kind = .ChunkOutput))
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.recurrence.plan.plan_chunked req facts stage ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts ⦄ := by
  unfold codegen.recurrence.plan.plan_chunked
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
                cases hsin : req.has_state_in
                · simp only [Bool.false_eq_true, ↓reduceIte]
                  cases hsout : req.has_state_out
                  · simp only [Bool.false_eq_true, ↓reduceIte]
                    cases hacc : req.accurate
                    · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
                      have hmul_fit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 req.num_heads).val ≤ U64.max := by
                        have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
                        have h2 : (UScalar.cast .U64 req.num_heads).val ≤ U32.max := by scalar_tac
                        rw [U32.max_eq] at h1 h2; rw [U64.max_eq]; nlinarith
                      step as ⟨bh, hbh⟩
                      by_cases hgt : bh > UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                      · simp only [hgt, ↓reduceIte, WP.spec_ok]
                      · simp only [hgt, ↓reduceIte]
                        have hbh_le : req.batch.val * req.num_heads.val ≤ 65535 := by
                          have hgy : codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val = 65535 := by
                            simp [codegen.recurrence.plan.CUDA_MAX_GRID_YZ]
                          have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                          have h2 : (UScalar.cast .U64 req.num_heads).val = req.num_heads.val := by scalar_tac
                          have h3 : (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ).val = codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val := by scalar_tac
                          have hle : bh.val ≤ (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ).val := by scalar_tac
                          rw [hbh, h1, h2] at hle; omega
                        have hmk : ∀ (st c vb : U32) (res : codegen.recurrence.plan.ChunkedRecurrenceResources)
                            (ks vs : rime_ptx.rime_cute.swizzle.SwizzleMode),
                            req.value_dim.val % vb.val = 0 →
                            ChunkedCandOk facts stage req.decay req.dtype c req.key_dim vb st res ks vs →
                            (do
                              let k_outer_box ← codegen.recurrence.plan.tma_outer_box_dim c
                              let v_outer ←
                                match stage with
                                | .IntraChunkSolve => ok c
                                | .InterChunkState => ok c
                                | .ChunkOutput => ok req.key_dim
                              let v_outer_box ← codegen.recurrence.plan.tma_outer_box_dim v_outer
                              ok (core.result.Result.Ok (E := codegen.recurrence.plan.RecurrencePlanError)
                                ({ family := facts.family, chunk_size := c, key_dim := req.key_dim,
                                   value_block := vb, conv_width := 0#u32, stages := st,
                                   threads_per_block := res.threads_per_block, smem_bytes := res.smem_bytes,
                                   tmem_columns := res.tmem_columns, swizzle := ks, v_swizzle := vs,
                                   k_outer_box, v_outer_box } : codegen.recurrence.plan.RecurrenceLaunchPlan))) ⦃ r =>
                              match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts ⦄ := by
                          intro st c vb res ks vs hvb_div hcand
                          step as ⟨k_ob, hk_ob, _⟩
                          obtain ⟨hst1, hst8, htiles, htma, hsm_min, hsm_max, htp128, htp256, htp_hw, htm_hw, htm512, htm_bw⟩ := hcand
                          have hc_pos : c.val > 0 := htiles.1
                          have hdk_pos : req.key_dim.val > 0 := htiles.2.1
                          have hvb_pos : vb.val > 0 := htiles.2.2.1
                          rcases hmatch with ⟨hs, hk⟩ | ⟨hs, hk⟩ | ⟨hs, hk⟩
                          · rw [hs] at htiles htma hsm_min htm_bw ⊢
                            simp only [bind_ok]
                            step as ⟨v_ob, hv_ob, _⟩
                            unfold RecurrencePlanOk
                            have htma' : facts.supports_tma = true →
                                Tma3dDescOk facts.family req.dtype c.val req.key_dim.val k_ob.val ks ∧
                                Tma3dDescOk facts.family req.dtype c.val vb.val v_ob.val vs := by
                              intro h; obtain ⟨h1, h2⟩ := htma h
                              exact ⟨by rw [hk_ob]; exact h1, by rw [hv_ob]; exact h2⟩
                            exact ⟨rfl, hc_pos, hdk_pos, hvb_pos, hst1, hst8, htp128, htp256, htp_hw,
                              hsm_max, htm_hw, htm512, hpdl,
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h),
                              (fun _ => ⟨rfl, hvb_div, hsin, hsout, hacc, hbh_le, htma', htiles, hsm_min,
                                fun hbw hnd => htm_bw hbw (fun hp => hnd hp.2)⟩),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h)⟩
                          · rw [hs] at htiles htma hsm_min htm_bw ⊢
                            simp only [bind_ok]
                            step as ⟨v_ob, hv_ob, _⟩
                            unfold RecurrencePlanOk
                            have htma' : facts.supports_tma = true →
                                Tma3dDescOk facts.family req.dtype c.val req.key_dim.val k_ob.val ks ∧
                                Tma3dDescOk facts.family req.dtype c.val vb.val v_ob.val vs := by
                              intro h; obtain ⟨h1, h2⟩ := htma h
                              exact ⟨by rw [hk_ob]; exact h1, by rw [hv_ob]; exact h2⟩
                            exact ⟨rfl, hc_pos, hdk_pos, hvb_pos, hst1, hst8, htp128, htp256, htp_hw,
                              hsm_max, htm_hw, htm512, hpdl,
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun _ => ⟨rfl, hvb_div, hsin, hsout, hacc, hbh_le, htma', htiles, hsm_min,
                                fun hbw => htm_bw hbw (fun hp => by cases hp.1)⟩),
                              (fun h => by rw [hk] at h; cases h)⟩
                          · rw [hs] at htiles htma hsm_min htm_bw ⊢
                            simp only [bind_ok]
                            step as ⟨v_ob, hv_ob, _⟩
                            unfold RecurrencePlanOk
                            have htma' : facts.supports_tma = true →
                                Tma3dDescOk facts.family req.dtype c.val req.key_dim.val k_ob.val ks ∧
                                Tma3dDescOk facts.family req.dtype req.key_dim.val vb.val v_ob.val vs := by
                              intro h; obtain ⟨h1, h2⟩ := htma h
                              exact ⟨by rw [hk_ob]; exact h1, by rw [hv_ob]; exact h2⟩
                            exact ⟨rfl, hc_pos, hdk_pos, hvb_pos, hst1, hst8, htp128, htp256, htp_hw,
                              hsm_max, htm_hw, htm512, hpdl,
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                              (fun h => by rw [hk] at h; cases h),
                              (fun _ => ⟨rfl, hvb_div, hsin, hsout, hacc, hbh_le, htma', htiles, hsm_min,
                                fun hbw => htm_bw hbw (fun hp => by cases hp.1)⟩)⟩
                        step as ⟨r, hr⟩
                        cases r with
                        | Ok t =>
                          rcases t with ⟨c, vb, r1, ks, vs⟩
                          exact hmk 2#u32 c vb r1 ks vs hr.1 hr.2
                        | Err _ =>
                          step as ⟨r1, hr1⟩
                          cases r1 with
                          | Ok t =>
                            rcases t with ⟨c, vb, r2, ks, vs⟩
                            exact hmk 1#u32 c vb r2 ks vs hr1.1 hr1.2
                          | Err _ => simp only [WP.spec_ok]
                    · simp only [↓reduceIte, WP.spec_ok]
                  · simp only [↓reduceIte, WP.spec_ok]
                · simp only [↓reduceIte, WP.spec_ok]
              · simp only [↓reduceIte, WP.spec_ok]
            · simp only [↓reduceIte, WP.spec_ok]
          · simp only [↓reduceIte, WP.spec_ok]

private theorem rec_max_spec (x y : U32) :
    (if x > y then ok x else ok y) ⦃ v => v.val = max x.val y.val ⦄ := by
  by_cases h : x > y
  · simp [h, WP.spec_ok, max_eq_left (show y.val ≤ x.val by scalar_tac)]
  · simp [h, WP.spec_ok, max_eq_right (show x.val ≤ y.val by scalar_tac)]

private theorem overlayAligned (left right : Nat) :
    max (alignUp1024 left) (alignUp1024 right) = alignUp1024 (max left right) := by
  rcases le_total left right with h | h
  · rw [max_eq_right h, max_eq_right (show alignUp1024 left ≤ alignUp1024 right by unfold alignUp1024; omega)]
  · rw [max_eq_left h, max_eq_left (show alignUp1024 right ≤ alignUp1024 left by unfold alignUp1024; omega)]

private theorem prefetched_bytes_spec (reuse : Bool) (need retired : Std.U32)
    (aligned : need.val % 1024 = 0) :
    codegen.recurrence.plan.prefetched_bytes reuse need retired ⦃ b =>
      b.val = prefetchedBytes reuse need.val retired.val ∧ b.val % 1024 = 0 ⦄ := by
  unfold codegen.recurrence.plan.prefetched_bytes prefetchedBytes
  cases reuse
  · simp [WP.spec_ok, aligned]
  · by_cases fits : need ≤ retired
    · have hf : need.val ≤ retired.val := by scalar_tac
      simp [fits, hf, WP.spec_ok]
    · have hf : ¬ need.val ≤ retired.val := by scalar_tac
      simp [fits, hf, WP.spec_ok, aligned]

private theorem rec_chunk_columns (decay : codegen.recurrence.DecayKind) (c dk : U32) :
    codegen.recurrence.plan.gate_columns decay dk 1#u32 ⦃ w =>
      alignUp1024 (c.val * w.val * 4) = chunkBwdGBytes decay c.val dk.val ⦄ := by
  cases decay <;> simp [codegen.recurrence.plan.gate_columns, WP.spec_ok, chunkBwdGBytes, alignUp1024]

private def wyAlignU32 (align_1024 : Bool) : U32 := if align_1024 = true then 1024#u32 else 128#u32

private theorem rec_bwd_wy_tile (align_1024 : Bool) (s : rime_ptx.rime_cute.storage.SmemStorage)
    (rows columns elem : U32) (hs : PtxSmemStorageOk s (wyAlignNat align_1024)) :
    rime_ptx.rime_cute.storage.SmemStorage.tile s rows columns elem ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok off => off.val = s.end.val ∧ PtxSmemStorageOk p.2 (wyAlignNat align_1024) ∧
          p.2.end.val = s.end.val + alignUpWy align_1024 (rows.val * columns.val * elem.val) ⦄ := by
  cases align_1024
  · exact rec_wy_tile s rows columns elem hs
  · exact rec_chunk_tile s rows columns elem hs

private theorem rec_bwd_wy_overlay (align_1024 : Bool)
    (left right : rime_ptx.rime_cute.storage.SmemStorage)
    (hl : PtxSmemStorageOk left (wyAlignNat align_1024))
    (hr : PtxSmemStorageOk right (wyAlignNat align_1024)) :
    rime_ptx.rime_cute.storage.SmemStorage.overlay left right ⦃ p =>
      match p.1 with
      | .Err _ => True
      | .Ok _ => p.2.end.val = max left.end.val right.end.val ∧ PtxSmemStorageOk p.2 (wyAlignNat align_1024) ⦄ := by
  cases align_1024
  · exact rec_wy_overlay left right hl hr
  · exact rec_cursor_overlay left right hl hr

private theorem rec_bwd_wy_init_ok (align_1024 : Bool) :
    PtxSmemStorageOk ⟨0#u32, wyAlignU32 align_1024⟩ (wyAlignNat align_1024) := by
  cases align_1024 <;> exact ⟨rfl, by decide, rfl⟩

@[step]
private theorem chunk_elem_bytes_spec (dtype : codegen.ir.MmaDType) :
    codegen.recurrence.plan.chunk_elem_bytes dtype ⦃ b => b.val = chunkElemBytes dtype ⦄ := by
  cases dtype <;>
    simp only [codegen.recurrence.plan.chunk_elem_bytes, chunkElemBytes, bind_ok,
      Bool.false_eq_true, ↓reduceIte, WP.spec_ok] <;>
    decide

@[step]
private theorem chunk_bwd_max_vb_spec (is_wy_key striped : Bool) :
    codegen.recurrence.plan.chunk_bwd_max_vb is_wy_key striped ⦃ v =>
      v.val = chunkBwdMaxVb is_wy_key striped ⦄ := by
  cases is_wy_key <;> cases striped <;>
    simp only [codegen.recurrence.plan.chunk_bwd_max_vb, chunkBwdMaxVb,
      Bool.false_eq_true, ↓reduceIte, WP.spec_ok, and_self, and_false] <;>
    decide

@[step]
private theorem chunk_bwd_dtype_ok_spec (dtype : codegen.ir.MmaDType) (decay : codegen.recurrence.DecayKind) :
    codegen.recurrence.plan.chunk_bwd_dtype_ok dtype decay ⦃ b =>
      b = true ↔ ChunkBwdDTypeOk dtype decay ⦄ := by
  unfold codegen.recurrence.plan.chunk_bwd_dtype_ok ChunkBwdDTypeOk
  cases dtype <;> cases decay <;> simp [WP.spec_ok]

@[step]
private theorem chunk_bwd_striped_ok_spec (is_wy_key striped : Bool) (dtype : codegen.ir.MmaDType)
    (decay : codegen.recurrence.DecayKind) (dk : U32) :
    codegen.recurrence.plan.chunk_bwd_striped_ok is_wy_key striped dtype decay dk ⦃ b =>
      b = true ↔ ChunkBwdStripedOk is_wy_key striped dtype decay dk.val ⦄ := by
  unfold codegen.recurrence.plan.chunk_bwd_striped_ok ChunkBwdStripedOk
  cases is_wy_key <;> cases striped <;> cases dtype <;> cases decay <;> simp [WP.spec_ok]

private theorem rec_bwd_chunk_columns (striped : Bool) (elem_bytes : U32)
    (decay : codegen.recurrence.DecayKind) (c dk : U32) :
    codegen.recurrence.plan.bwd_gate_columns false striped elem_bytes decay dk ⦃ w =>
      alignUp1024 (c.val * w.val * 4) = chunkBwdGBytes decay c.val dk.val ⦄ := by
  unfold codegen.recurrence.plan.bwd_gate_columns
  simp only [Bool.false_eq_true, ↓reduceIte]
  exact rec_chunk_columns decay c dk

/-- The WY/key launch's decay table in its aligned storage (128B or 1024B). -/
private theorem rec_bwd_wy_columns (align_1024 striped : Bool) (elem_bytes : U32)
    (decay : codegen.recurrence.DecayKind) (c dk : U32) :
    codegen.recurrence.plan.bwd_gate_columns true striped elem_bytes decay dk ⦃ w =>
      alignUpWy align_1024 (c.val * w.val * 4) = chunkWyGBytes decay c.val dk.val align_1024 elem_bytes.val striped ⦄ := by
  unfold codegen.recurrence.plan.bwd_gate_columns
  cases striped
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases align_1024 <;> cases decay <;>
      simp [codegen.recurrence.plan.gate_columns, WP.spec_ok, chunkWyGBytes, alignUpWy, alignUp128, alignUp1024]
  · by_cases he : elem_bytes = 4#u32
    · cases decay
      · cases align_1024 <;>
          simp [he, codegen.recurrence.plan.gate_columns, WP.spec_ok, chunkWyGBytes, alignUpWy, alignUp128, alignUp1024]
      · simp only [↓reduceIte, he, bind_ok]
        have h16 : (16#u32 : U32).val ≠ 0 := by decide
        step as ⟨q, hq⟩
        rw [hq]
        simp [chunkWyGBytes]
      · cases align_1024 <;>
          simp [he, codegen.recurrence.plan.gate_columns, WP.spec_ok, chunkWyGBytes, alignUpWy, alignUp128, alignUp1024]
    · have hev : elem_bytes.val ≠ 4 := fun h => he (by rw [UScalar.eq_equiv_bv_eq]; exact BitVec.eq_of_toNat_eq h)
      cases align_1024 <;> cases decay <;>
        simp [he, hev, codegen.recurrence.plan.gate_columns, WP.spec_ok, chunkWyGBytes, alignUpWy, alignUp128, alignUp1024]

/-- The W matrix and the Gram matrix never need separate storage at the same time. -/
private theorem rec_gram_columns (decay : codegen.recurrence.DecayKind) (c w elem_bytes : U32)
    (hw : w.val % 1024 = 0) :
    (match decay with
    | .None => ok (w, 0#u32)
    | .PerHead => ok (w, 0#u32)
    | .PerKeyDim => ok (0#u32, c)) ⦃ p =>
      p.1.val = chunkBwdW decay w.val ∧ p.1.val % 1024 = 0 ∧
      alignUp1024 (c.val * p.2.val * elem_bytes.val) = chunkBwdGramBytes decay c.val elem_bytes.val ⦄ := by
  cases decay <;> simp [WP.spec_ok, chunkBwdW, chunkBwdGramBytes, hw, alignUp1024]

set_option maxHeartbeats 4000000 in
/-- Every resident stage count has an exact footprint with disjoint simultaneously live tiles. -/
@[step]
private theorem backward_tiles_spec
    (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (chunk_size key_dim value_block : Std.U32) (reuse : Bool) (registers : Std.U32)
    (overlay single uses_tmem align_1024 : Bool) (elem_bytes : Std.U32) (striped : Bool) :
    codegen.recurrence.plan.backward_tiles is_wy_key decay delta_rule chunk_size key_dim value_block reuse
      registers overlay single uses_tmem align_1024 elem_bytes striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok lay =>
        ChunkBwdSmemLayoutOk lay is_wy_key decay delta_rule reuse registers.val chunk_size.val key_dim.val
          value_block.val overlay single uses_tmem align_1024 elem_bytes.val striped ⦄ := by
  unfold codegen.recurrence.plan.backward_tiles
  apply WP.spec_bind (checked_align_up_spec key_dim 64#u32)
  intro o h
  cases o with | none => simp only [WP.spec_ok] | some dk =>
  have hdk : dk.val = alignUp key_dim.val 64 :=
    rec_alignUp64_eq_of_bounds h.2.2.1 h.2.2.2.1 h.2.2.2.2
  have h4 : (4#u32 : U32).val = 4 := rfl
  have h1 : (1#u32 : U32).val = 1 := rfl
  cases is_wy_key
  · simp (config := { decide := true }) only [rec_cursor_new 1024#u32 (by decide), rec_try_branch_ok,
      ↓reduceIte, bind_ok]
    place_tile (rec_chunk_tile ⟨0#u32, 1024#u32⟩ 1#u32 1024#u32 1#u32 ⟨rfl, by decide, rfl⟩)
    rintro _ hdr ⟨_, ahdr, hhdr⟩
    have header : hdr.end.val = 1024 := hhdr
    apply WP.spec_bind (rec_bwd_chunk_columns striped elem_bytes decay chunk_size key_dim)
    intro cols hcols
    place_tile (rec_chunk_tile hdr chunk_size cols 4#u32 ahdr)
    rintro gate g ⟨og, ag, hg⟩
    rw [h4, hcols] at hg
    simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok]
    apply WP.spec_bind (UScalar.sub_spec (x := g.end) (y := gate) (by omega))
    rintro gb ⟨hgb, _⟩
    have gateSize : gb.val = chunkBwdGBytes decay chunk_size.val key_dim.val := by omega
    apply WP.spec_bind (rec_chunk_bytes dk value_block elem_bytes)
    intro r hd
    cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok d =>
    simp only [rec_try_branch_ok, bind_ok]
    apply WP.spec_bind (rec_chunk_bytes chunk_size value_block elem_bytes)
    intro r ho
    cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok output =>
    simp only [rec_try_branch_ok, bind_ok]
    cases striped
    · simp only [Bool.false_eq_true, ↓reduceIte]
      place_tile (rec_chunk_tile g chunk_size dk elem_bytes ag)
      rintro q fQ ⟨oq, aq, hq⟩
      place_tile (rec_chunk_tile fQ chunk_size dk elem_bytes aq)
      rintro k fK ⟨okey, ak, hk⟩
      apply WP.spec_bind (UScalar.sub_spec (x := k) (y := q) (by omega))
      rintro qk ⟨hqk, _⟩
      have qkSize : qk.val = alignUp1024 (chunk_size.val * dk.val * elem_bytes.val) := by omega
      apply WP.spec_bind (prefetched_bytes_spec reuse output gb ho.2)
      rintro readO ⟨hro, aro⟩
      place_tile (rec_chunk_tile fK 1#u32 readO 1#u32 ak)
      rintro dout fO ⟨oo, ao, hout⟩
      have separate : (if delta_rule then ok qk else ok 0#u32) ⦃ w =>
          w.val = (if delta_rule then qk.val else 0) ∧ w.val % 1024 = 0 ⦄ := by
        cases delta_rule <;> simp [WP.spec_ok, qkSize, rec_aligned]
      apply WP.spec_bind separate
      rintro sep ⟨hsep, asep⟩
      apply rec_spec_bind_prod2 (rec_gram_columns decay chunk_size sep elem_bytes asep)
      rintro w gram ⟨hw, aw, hgram⟩
      apply WP.spec_bind (prefetched_bytes_spec reuse w d aw)
      rintro readW ⟨hrw, arw⟩
      place_tile (rec_chunk_tile fO 1#u32 readW 1#u32 ao)
      rintro woff fW ⟨ow, aW, hW⟩
      place_tile (rec_chunk_tile fW chunk_size gram elem_bytes aW)
      rintro soff fS ⟨os, aS, hS⟩
      apply WP.spec_bind (rec_chunk_bytes dk value_block 4#u32)
      intro r hc
      cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok carry =>
      simp only [rec_try_branch_ok, bind_ok]
      apply WP.spec_bind (prefetched_bytes_spec true carry registers hc.2)
      rintro readC ⟨hrc, arc⟩
      place_tile (rec_chunk_tile fS 1#u32 readC 1#u32 aS)
      rintro dh fC ⟨oc, ac, hC⟩
      place_tile (rec_chunk_tile fC 1#u32 d 1#u32 ac)
      rintro dh16 fD ⟨od, ad, hD⟩
      simp only [h1, one_mul, mul_one, rec_unpadded _ aro, rec_unpadded _ arw, rec_unpadded _ arc,
        rec_unpadded _ hd.2] at hout hW hC hD
      rw [hgram] at hS
      simp only [WP.spec_ok, ChunkBwdSmemLayoutOk,
        chunkBwdSmemBytes, chunkBwdStageBytes, ↓reduceIte, Bool.false_eq_true, Nat.add_zero]
      have smod := aW.2
      have dmod := ad.2.2
      simp only [hro, hrw, hrc, hw, hsep, qkSize, gateSize, ho.1, hd.1, hc.1, h4, hdk] at hout hW hC hD hq hk
      exact ⟨by omega, fun _ => ⟨dmod, by omega,
        fun _ => ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩,
        fun h => by cases h⟩, fun h => by cases h⟩
    · simp only [↓reduceIte]
      apply WP.spec_bind (prefetched_bytes_spec reuse output gb ho.2)
      rintro readO ⟨hro, aro⟩
      place_tile (rec_chunk_tile g 1#u32 readO 1#u32 ag)
      rintro dout fO ⟨oo, ao, hout⟩
      place_tile (rec_chunk_tile fO chunk_size chunk_size elem_bytes ao)
      rintro q fQ ⟨oq, aq, hq⟩
      place_tile (rec_chunk_tile fQ chunk_size chunk_size elem_bytes aq)
      rintro k fK ⟨okey, ak, hk⟩
      apply WP.spec_bind (rec_chunk_bytes dk value_block 4#u32)
      intro r hc
      cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok carry =>
      simp only [rec_try_branch_ok, bind_ok]
      apply WP.spec_bind (prefetched_bytes_spec true carry registers hc.2)
      rintro readC ⟨hrc, arc⟩
      place_tile (rec_chunk_tile fK 1#u32 readC 1#u32 ak)
      rintro dh fC ⟨oc, ac, hC⟩
      place_tile (rec_chunk_tile fC 1#u32 d 1#u32 ac)
      rintro dh16 fD ⟨od, ad, hD⟩
      simp only [h1, one_mul, mul_one, rec_unpadded _ aro, rec_unpadded _ arc, rec_unpadded _ hd.2] at hout hC hD
      simp only [WP.spec_ok, ChunkBwdSmemLayoutOk,
        chunkBwdSmemBytes, chunkBwdStageBytes, ↓reduceIte, Bool.false_eq_true, Nat.add_zero]
      have smod := ao.2
      have dmod := ad.2.2
      simp only [hro, hrc, gateSize, ho.1, hd.1, hc.1, h4, hdk] at hout hq hk hC hD
      exact ⟨by omega, fun _ => ⟨dmod, by omega,
        (fun h => by cases h),
        fun _ => ⟨by omega, by omega, trivial, by omega, by omega, by omega, by omega, by omega, by omega⟩⟩,
        (fun h => by cases h)⟩
  · simp only [↓reduceIte]
    have hAlign : (if align_1024 then ok 1024#u32 else ok 128#u32 : Result U32) ⦃ a =>
        a = wyAlignU32 align_1024 ⦄ := by
      cases align_1024 <;> simp [WP.spec_ok, wyAlignU32]
    apply WP.spec_bind hAlign
    intro a ha
    subst ha
    have hNew : rime_ptx.rime_cute.storage.SmemStorage.new (wyAlignU32 align_1024) =
        ok (.Ok { «end» := 0#u32, alignment := wyAlignU32 align_1024 }) := by
      cases align_1024 <;> simp [rec_cursor_new, wyAlignU32]
    simp only [hNew, rec_try_branch_ok, bind_ok]
    -- Each mode's tiles in order; an absent tile (the header off tcgen05, `dW` over one value block) is empty.
    cases overlay
    · cases uses_tmem <;> cases delta_rule <;> cases single <;>
        simp (config := { decide := true }) only [↓reduceIte]
      all_goals
        place_tile (rec_bwd_wy_tile align_1024 ⟨0#u32, wyAlignU32 align_1024⟩ 1#u32 _ 1#u32 (rec_bwd_wy_init_ok align_1024))
        rintro _ hdr ⟨_, ahdr, hhdr⟩
        apply WP.spec_bind (rec_bwd_wy_columns align_1024 striped elem_bytes decay chunk_size key_dim)
        intro cols hcols
        place_tile (rec_bwd_wy_tile align_1024 hdr chunk_size cols 4#u32 ahdr)
        rintro gate g ⟨og, ag, hg⟩
        rw [h4, hcols] at hg
        place_tile (rec_bwd_wy_tile align_1024 g chunk_size chunk_size 4#u32 ag)
        rintro ds fS ⟨os, aS, hS⟩
        place_tile (rec_bwd_wy_tile align_1024 fS chunk_size key_dim 4#u32 aS)
        rintro dq fQ ⟨oq, aq, hq⟩
        place_tile (rec_bwd_wy_tile align_1024 fQ chunk_size key_dim 4#u32 aq)
        rintro dkOff fK ⟨okey, ak, hk⟩
        place_tile (rec_bwd_wy_tile align_1024 fK chunk_size _ 4#u32 ak)
        rintro dw fW ⟨ow, aw, hw⟩
        apply WP.spec_bind (rec_max_spec value_block key_dim)
        intro aCols ha
        place_tile (rec_bwd_wy_tile align_1024 fW chunk_size aCols elem_bytes aw)
        rintro sa fA ⟨oa, aa, hA⟩
        apply WP.spec_bind (rec_max_spec chunk_size key_dim)
        intro bRows hb
        place_tile (rec_bwd_wy_tile align_1024 fA bRows value_block elem_bytes aa)
        rintro sb fB ⟨ob, ab, hB⟩
        place_tile (rec_bwd_wy_tile align_1024 fA chunk_size key_dim elem_bytes aa)
        rintro _ fKeys ⟨_, aKeys, hKeys⟩
        place_tile (rec_bwd_wy_overlay align_1024 fB fKeys ab aKeys)
        rintro _ placed ⟨total, aligned⟩
        apply WP.spec_bind (rec_chunk_bytes chunk_size key_dim elem_bytes)
        intro r hqk
        cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok qk =>
        simp only [rec_try_branch_ok, bind_ok]
        apply WP.spec_bind (prefetched_bytes_spec reuse qk qk hqk.2)
        rintro readQ ⟨hrq, arq⟩
        place_tile (rec_bwd_wy_tile align_1024 placed 1#u32 readQ 1#u32 aligned)
        rintro qoff fQs ⟨oqs, aqs, hQs⟩
        place_tile (rec_bwd_wy_tile align_1024 fQs 1#u32 readQ 1#u32 aqs)
        rintro koff fKs ⟨oks, aks, hKs⟩
        apply WP.spec_bind (rec_chunk_bytes chunk_size value_block elem_bytes)
        intro r hob
        cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok output =>
        simp only [rec_try_branch_ok, bind_ok]
        apply WP.spec_bind (prefetched_bytes_spec reuse output output hob.2)
        rintro readO ⟨hro, aro⟩
        place_tile (rec_bwd_wy_tile align_1024 fKs 1#u32 readO 1#u32 aks)
        rintro dooff fOs ⟨oos, aos, hOs⟩
        obtain ⟨-, -, amod⟩ := aos
        rw [hqk.1] at hrq
        rw [hob.1] at hro
        have h0 : (0#u32 : U32).val = 0 := rfl
        have h1024 : (1024#u32 : U32).val = 1024 := rfl
        simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok, WP.spec_ok, ChunkBwdSmemLayoutOk,
          chunkBwdSmemBytes, chunkWyHeader, Bool.true_eq_false, Bool.false_eq_true, and_self,
          ↓reduceIte, false_implies, true_implies, and_true, true_and, and_false,
          ]
        simp only [h0, h1, h4, h1024, ha, hb, Nat.one_mul, Nat.mul_one, Nat.zero_add] at *
        cases align_1024 <;>
          simp only [alignUpWy, wyAlignNat, alignUp128, alignUp1024, Bool.false_eq_true, ↓reduceIte] at * <;>
          (repeat' apply And.intro) <;>
          omega
    · cases uses_tmem <;> cases delta_rule <;> cases single <;>
        simp (config := { decide := true }) only [↓reduceIte]
      all_goals
        place_tile (rec_bwd_wy_tile align_1024 ⟨0#u32, wyAlignU32 align_1024⟩ 1#u32 _ 1#u32 (rec_bwd_wy_init_ok align_1024))
        rintro _ hdr ⟨_, ahdr, hhdr⟩
        apply WP.spec_bind (rec_bwd_wy_columns align_1024 striped elem_bytes decay chunk_size key_dim)
        intro cols hcols
        place_tile (rec_bwd_wy_tile align_1024 hdr chunk_size cols 4#u32 ahdr)
        rintro gate g ⟨og, ag, hg⟩
        rw [h4, hcols] at hg
        place_tile (rec_bwd_wy_tile align_1024 g chunk_size key_dim 4#u32 ag)
        rintro dq fQ ⟨oq, aq, hq⟩
        place_tile (rec_bwd_wy_tile align_1024 fQ chunk_size key_dim 4#u32 aq)
        rintro dkOff fK ⟨okey, ak, hk⟩
        place_tile (rec_bwd_wy_tile align_1024 fK chunk_size _ 4#u32 ak)
        rintro dw fW ⟨ow, aw, hw⟩
        apply WP.spec_bind (rec_max_spec value_block key_dim)
        intro aCols ha
        place_tile (rec_bwd_wy_tile align_1024 fW chunk_size aCols elem_bytes aw)
        rintro sa fA ⟨oa, aa, hA⟩
        place_tile (rec_bwd_wy_tile align_1024 fA chunk_size aCols elem_bytes aa)
        rintro sb fB ⟨ob, ab, hB⟩
        place_tile (rec_bwd_wy_tile align_1024 fB chunk_size chunk_size 4#u32 ab)
        rintro ds fS ⟨os, aS, hS⟩
        apply WP.spec_bind (rec_max_spec chunk_size key_dim)
        intro bRows hb
        place_tile (rec_bwd_wy_tile align_1024 fA bRows value_block elem_bytes aa)
        rintro _ fH ⟨_, aH, hH⟩
        place_tile (rec_bwd_wy_overlay align_1024 fS fH aS aH)
        rintro _ placed ⟨total, aligned⟩
        obtain ⟨-, -, amod⟩ := aligned
        have h0 : (0#u32 : U32).val = 0 := rfl
        have h1024 : (1024#u32 : U32).val = 1024 := rfl
        simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok, WP.spec_ok, ChunkBwdSmemLayoutOk,
          chunkBwdSmemBytes, chunkWyHeader, Bool.true_eq_false, Bool.false_eq_true, and_self,
          ↓reduceIte, false_implies, true_implies, and_true, true_and, and_false,
          ]
        simp only [h0, h1, h4, h1024, ha, hb, Nat.one_mul, Nat.mul_one, Nat.zero_add] at *
        cases align_1024 <;>
          simp only [alignUpWy, wyAlignNat, alignUp128, alignUp1024, Bool.false_eq_true, ↓reduceIte] at * <;>
          (repeat' apply And.intro) <;>
          omega

/-- The public layout reserves the input tiles before their reuse is considered. -/
@[step]
theorem derive_chunk_bwd_smem_layout_spec
    (is_wy_key : Bool) (decay : codegen.recurrence.DecayKind) (delta_rule : Bool)
    (chunk_size key_dim value_block : Std.U32) :
    codegen.recurrence.plan.derive_chunk_bwd_smem_layout is_wy_key decay delta_rule chunk_size key_dim value_block ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok lay => ChunkBwdSmemLayoutOk lay is_wy_key decay delta_rule false 0 chunk_size.val key_dim.val
          value_block.val false false true false 2 false ⦄ := by
  unfold codegen.recurrence.plan.derive_chunk_bwd_smem_layout
  exact backward_tiles_spec is_wy_key decay delta_rule chunk_size key_dim value_block false 0#u32 false false true false 2#u32 false

/-- Both directions charge the same register footprint for an equal number of live bytes. -/
@[step]
theorem carry_register_bytes_spec (facts : codegen.legalize.NvidiaTargetFacts)
    (decay : codegen.recurrence.DecayKind) (bytes extra_fixed : Std.U32)
    (hef : extra_fixed.val ≤ 72) :
    codegen.recurrence.plan.carry_register_bytes facts decay bytes extra_fixed ⦃ r =>
      r.val = carryRegisterBytes facts decay bytes.val extra_fixed.val ⦄ := by
  unfold codegen.recurrence.plan.carry_register_bytes carryRegisterBytes
  cases facts.family <;> cases decay <;>
    simp only [bind_ok, Std.uncurry_apply_pair, ↓reduceIte, reduceCtorEq, Nat.reduceMul]
  all_goals
    step as ⟨i, hi⟩
    step as ⟨j, hj⟩
    step as ⟨k, hk⟩
    rw [hj] at hk
    step as ⟨regs, hr⟩
    rw [hi, hk] at hr
    split
    · step
      split <;> simp only [WP.spec_ok] <;> split <;> scalar_tac
    · simp only [WP.spec_ok]
      split <;> scalar_tac

@[step]
private theorem wy_copies_ahead_spec (facts : codegen.legalize.NvidiaTargetFacts)
    (vb dv elem_bytes : Std.U32) :
    codegen.recurrence.plan.wy_copies_ahead facts vb dv elem_bytes ⦃ b =>
      b = ((match facts.family with | .HopperWgmmaTma => false | _ => true) &&
        (vb.val == dv.val) && (elem_bytes.val == 2)) ⦄ := by
  unfold codegen.recurrence.plan.wy_copies_ahead
  cases facts.family <;>
    simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, Bool.false_and, Bool.true_and, WP.spec_ok]
  all_goals
    by_cases e : vb.val = dv.val
    · have he : vb = dv := by rw [UScalar.eq_equiv_bv_eq]; exact BitVec.eq_of_toNat_eq e
      by_cases h2 : elem_bytes.val = 2
      · have h2e : elem_bytes = 2#u32 := by rw [UScalar.eq_equiv_bv_eq]; exact BitVec.eq_of_toNat_eq h2
        simp [he, h2e]
      · have h2e : elem_bytes ≠ 2#u32 := fun h => h2 (by rw [h]; rfl)
        simp [he, h2, h2e]
    · have he : vb ≠ dv := fun h => e (by rw [h])
      simp [e, he]

@[step]
private theorem resident_backward_tiles_mode_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (wy : Bool) (chunk vb : Std.U32) (striped : Bool) :
    codegen.recurrence.plan.resident_backward_tiles_mode req facts wy chunk vb striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok lay => ChunkBwdSmemLayoutOk lay wy req.decay req.delta_rule
          (reuseInputs facts wy req.dtype req.decay req.delta_rule
            chunk.val req.key_dim.val vb.val req.value_dim.val striped)
          (residentRegisters facts wy req.dtype req.decay req.key_dim.val vb.val)
          chunk.val req.key_dim.val vb.val (wyOverlay wy vb.val req.value_dim.val striped)
          (wySingle wy vb.val req.value_dim.val) (usesTmem facts)
          (wyAlign1024 facts req.dtype) (chunkElemBytes req.dtype) striped ⦄ := by
  unfold codegen.recurrence.plan.resident_backward_tiles_mode
  step as ⟨elem_bytes, heb⟩
  have modeSingle : (if wy then ok (decide (vb = req.value_dim)) else ok false) ⦃ q =>
      q = wySingle wy vb.val req.value_dim.val ⦄ := by
    cases wy
    · simp [WP.spec_ok, wySingle]
    · by_cases e : vb.val = req.value_dim.val
      · have h : vb = req.value_dim := by
          rw [UScalar.eq_equiv_bv_eq]
          exact BitVec.eq_of_toNat_eq e
        simp [WP.spec_ok, wySingle, h]
      · have h : vb ≠ req.value_dim := fun h => e (by rw [h])
        simp [WP.spec_ok, wySingle, h, e]
  apply WP.spec_bind modeSingle
  intro single hsingle
  subst single
  have modeOverlay : (if wySingle wy vb.val req.value_dim.val then ok (decide (¬ striped = true)) else ok false)
      ⦃ o => o = wyOverlay wy vb.val req.value_dim.val striped ⦄ := by
    unfold wyOverlay
    cases wySingle wy vb.val req.value_dim.val <;> cases striped <;> simp [WP.spec_ok]
  apply WP.spec_bind modeOverlay
  intro overlay hoverlay
  subst overlay
  have hfam : (match facts.family with
      | .AmpereAdaMmaSync => ok (codegen.legalize.NvidiaIsaFamily.AmpereAdaMmaSync, false)
      | .HopperWgmmaTma => ok (codegen.legalize.NvidiaIsaFamily.HopperWgmmaTma, false)
      | .BlackwellTcgen05Tmem => ok (codegen.legalize.NvidiaIsaFamily.BlackwellTcgen05Tmem, true)
      | .BlackwellConsumerMmaTma => ok (codegen.legalize.NvidiaIsaFamily.BlackwellConsumerMmaTma, false)) ⦃ q =>
        q.1 = facts.family ∧ q.2 = usesTmem facts ⦄ := by
    unfold usesTmem
    cases facts.family <;> simp [WP.spec_ok]
  apply rec_spec_bind_prod2 hfam
  rintro nif uses_tmem ⟨hnif, htmem⟩
  dsimp only at hnif htmem
  have hfeq : ({ facts with family := nif } : codegen.legalize.NvidiaTargetFacts) = facts := by
    cases facts; cases hnif; rfl
  rw [hfeq, hnif]
  subst uses_tmem
  have hb_fam : (match facts.family with
      | .AmpereAdaMmaSync => ok false
      | .HopperWgmmaTma => ok true
      | .BlackwellTcgen05Tmem => ok false
      | .BlackwellConsumerMmaTma => ok false : Result Bool) ⦃ b =>
      b = (match facts.family with | .HopperWgmmaTma => true | _ => false) ⦄ := by
    cases facts.family <;> simp [WP.spec_ok]
  apply WP.spec_bind hb_fam
  intro b hb
  subst b
  have halign : (if (match facts.family with | .HopperWgmmaTma => true | _ => false)
      then ok (decide (elem_bytes = 2#u32)) else ok false : Result Bool) ⦃ a =>
      a = wyAlign1024 facts req.dtype ⦄ := by
    unfold wyAlign1024
    cases facts.family <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    by_cases h : elem_bytes.val = 2
    · have he : elem_bytes = 2#u32 := by rw [UScalar.eq_equiv_bv_eq]; exact BitVec.eq_of_toNat_eq h
      simp [he, ← heb]
    · have he : elem_bytes ≠ 2#u32 := fun he => h (by rw [he]; rfl)
      simp [he, ← heb, h]
  apply WP.spec_bind halign
  intro align_1024 halign_eq
  subst align_1024
  apply WP.spec_bind (backward_tiles_spec wy req.decay req.delta_rule chunk req.key_dim vb false 0#u32
    (wyOverlay wy vb.val req.value_dim.val striped) (wySingle wy vb.val req.value_dim.val)
    (usesTmem facts) (wyAlign1024 facts req.dtype) elem_bytes striped)
  intro r hr
  cases r with
  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
  | Ok lay =>
    simp only [rec_try_branch_ok, bind_ok]
    have h0 : (0#u32 : U32).val = 0 := rfl
    have dims : lay.dh_16_off.val = lay.dh_f32_off.val +
        (if wy then 0 else alignUp1024 (alignUp req.key_dim.val 64 * vb.val * 4)) := by
      cases wy
      · have full (n : Nat) : prefetchedBytes true n 0 = n := by
          unfold prefetchedBytes
          split <;> omega
        obtain ⟨_, _, hsf, hst⟩ := hr.2.1 rfl
        cases striped
        · obtain ⟨_, _, _, _, _, _, _, h16, _⟩ := hsf rfl
          simpa only [Bool.false_eq_true, ↓reduceIte, h0, full] using h16
        · obtain ⟨_, _, _, _, _, _, _, h16, _⟩ := hst rfl
          simpa only [Bool.false_eq_true, ↓reduceIte, h0, full] using h16
      · obtain ⟨_, h16, h32, _⟩ := hr.2.2 rfl
        simp only [↓reduceIte]
        omega
    have hextra : (if elem_bytes = 4#u32 then ok 72#u32 else ok 0#u32 : Result U32) ⦃ e =>
        e.val = (if chunkElemBytes req.dtype = 4 then 72 else 0) ∧ e.val ≤ 72 ⦄ := by
      by_cases h4 : elem_bytes.val = 4
      · have he : elem_bytes = 4#u32 := by rw [UScalar.eq_equiv_bv_eq]; exact BitVec.eq_of_toNat_eq h4
        simp [he, ← heb, WP.spec_ok]
      · have he : elem_bytes ≠ 4#u32 := fun he => h4 (by rw [he]; rfl)
        simp [he, ← heb, h4, WP.spec_ok]
    apply WP.spec_bind hextra
    rintro extra_fixed ⟨hef_eq, hef_le⟩
    have nonneg : lay.dh_f32_off.val ≤ lay.dh_16_off.val := by omega
    step as ⟨bytes, hbytes⟩
    apply WP.spec_bind (carry_register_bytes_spec facts req.decay bytes extra_fixed hef_le)
    intro avail havail
    rw [hbytes, dims, Nat.add_sub_cancel_left, hef_eq] at havail
    have size := hr.1
    rw [heb, h0] at size
    step as ⟨ahead, hahead⟩
    have hahead' : ahead = copiesAhead facts vb.val req.value_dim.val req.dtype := by
      rw [hahead, heb]; rfl
    by_cases big : lay.total_bytes > facts.max_smem_bytes
    · have h : facts.max_smem_bytes.val < lay.total_bytes.val := by scalar_tac
      rw [size] at h
      simpa [big, reuseInputs, h, residentRegisters, havail, heb] using
        backward_tiles_spec wy req.decay req.delta_rule chunk req.key_dim vb true avail
          (wyOverlay wy vb.val req.value_dim.val striped) (wySingle wy vb.val req.value_dim.val)
          (usesTmem facts) (wyAlign1024 facts req.dtype) elem_bytes striped
    · have h : ¬ facts.max_smem_bytes.val < lay.total_bytes.val := by scalar_tac
      rw [size] at h
      cases wy
      · simpa [big, reuseInputs, h, residentRegisters, havail, hahead', heb] using
          backward_tiles_spec false req.decay req.delta_rule chunk req.key_dim vb false avail
            (wyOverlay false vb.val req.value_dim.val striped) (wySingle false vb.val req.value_dim.val)
            (usesTmem facts) (wyAlign1024 facts req.dtype) elem_bytes striped
      · cases hc : copiesAhead facts vb.val req.value_dim.val req.dtype
        · simpa [big, reuseInputs, h, residentRegisters, havail, hahead', hc, heb] using
            backward_tiles_spec true req.decay req.delta_rule chunk req.key_dim vb true avail
              (wyOverlay true vb.val req.value_dim.val striped) (wySingle true vb.val req.value_dim.val)
              (usesTmem facts) (wyAlign1024 facts req.dtype) elem_bytes striped
        · simpa [big, reuseInputs, h, residentRegisters, havail, hahead', hc, heb] using
            backward_tiles_spec true req.decay req.delta_rule chunk req.key_dim vb false avail
              (wyOverlay true vb.val req.value_dim.val striped) (wySingle true vb.val req.value_dim.val)
              (usesTmem facts) (wyAlign1024 facts req.dtype) elem_bytes striped

private theorem rec_u32_checked_sub_some {a b r : U32} (h : U32.checked_sub a b = some r) :
    r.val = a.val - b.val := by
  have hs := U32.checked_sub_bv_spec a b
  rw [h] at hs
  exact hs.2.1

@[step]
private theorem chunk_bwd_smem_bytes_spec
    (lay : codegen.recurrence.plan.ChunkBwdSmemLayout) (stages : Std.U32) (is_wy_key : Bool) :
    codegen.recurrence.plan.chunk_bwd_smem_bytes lay stages is_wy_key ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok b => b.val = lay.total_bytes.val +
          (if stages.val ≤ 1 then 0
           else if is_wy_key = true then lay.do_off.val - lay.q_off.val
           else lay.s_off.val - lay.g_off.val) ∧
          (¬ stages.val ≤ 1 → is_wy_key = true → lay.q_off.val < lay.do_off.val) ⦄ := by
  unfold codegen.recurrence.plan.chunk_bwd_smem_bytes
  by_cases h : stages <= 1#u32
  · have h' : stages.val ≤ 1 := by scalar_tac
    simp only [h, h', ↓reduceIte, WP.spec_ok, Nat.add_zero]
    exact ⟨trivial, fun hn _ => absurd trivial hn⟩
  · have h' : ¬ stages.val ≤ 1 := by scalar_tac
    simp only [h, h', ↓reduceIte]
    cases is_wy_key
    · simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
      cases hs : U32.checked_sub lay.s_off lay.g_off with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv := rec_u32_checked_sub_some hs
        dsimp only
        cases ha : U32.checked_add lay.total_bytes v with
        | none => simp only [WP.spec_ok]
        | some b =>
          have hb := ptx_u32_checked_add_some ha
          simp only [WP.spec_ok]
          exact ⟨by omega, fun _ hc => by cases hc⟩
    · simp only [↓reduceIte, lift, bind_ok]
      cases hs : U32.checked_sub lay.do_off lay.q_off with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv := rec_u32_checked_sub_some hs
        have hle : lay.q_off.val ≤ lay.do_off.val := by
          have hbv := U32.checked_sub_bv_spec lay.do_off lay.q_off
          rw [hs] at hbv
          exact hbv.1
        dsimp only
        by_cases h0 : v = 0#u32
        · simp only [h0, ↓reduceIte, WP.spec_ok]
        · have hv_pos : v.val > 0 := by
            have hne : v.val ≠ 0 := fun hzv => h0 (by rw [UScalar.eq_equiv_bv_eq]; exact BitVec.eq_of_toNat_eq hzv)
            omega
          simp only [h0, ↓reduceIte]
          cases ha : U32.checked_add lay.total_bytes v with
          | none => simp only [WP.spec_ok]
          | some b =>
            have hb := ptx_u32_checked_add_some ha
            simp only [WP.spec_ok]
            exact ⟨by omega, fun _ _ => by omega⟩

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
        have hv := ptx_u32_checked_add_some ha
        simp only [WP.spec_ok, chunkBwdTmemMin]
        omega
    · simp only [lift, bind_ok]
      cases ha : U32.checked_add slice chunk_size with
      | none => simp only [WP.spec_ok]
      | some v =>
        have hv := ptx_u32_checked_add_some ha
        simp only [WP.spec_ok, chunkBwdTmemMin]
        omega
    · simp only [WP.spec_ok, chunkBwdTmemMin]
      exact hslice
  · simp only [↓reduceIte, WP.spec_ok, chunkBwdTmemMin]

@[step]
private theorem try_chunk_bwd_vb_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (chunk_size vb stages : Std.U32) (striped : Bool) :
    codegen.recurrence.plan.try_chunk_bwd_vb req facts is_wy_key chunk_size vb stages striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        16 ≤ t.1.val ∧ t.1.val ≤ chunkBwdMaxVb is_wy_key striped ∧ t.1.val % 16 = 0 ∧
        req.value_dim.val % t.1.val = 0 ∧
        t.2.1.val = residentBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val
            req.value_dim.val striped +
          (if stages.val ≤ 1 then 0 else chunkBwdExtraStageBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val striped) ∧
        t.2.1.val % 128 = 0 ∧ (is_wy_key = false → t.2.1.val % 1024 = 0) ∧ t.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ t.2.2.val ∧
          chunkBwdTmemMin is_wy_key req.decay chunk_size.val t.1.val ≤ t.2.2.val) ⦄ := by
  unfold codegen.recurrence.plan.try_chunk_bwd_vb
  step as ⟨max_vb, hmax_vb⟩
  by_cases h16 : vb < 16#u32
  · simp only [h16, ↓reduceIte, WP.spec_ok]
  · simp only [h16, ↓reduceIte]
    by_cases h128 : vb > max_vb
    · simp only [h128, ↓reduceIte, WP.spec_ok]
    · simp only [h128, ↓reduceIte]
      have hvb_lo : 16 ≤ vb.val := by scalar_tac
      have hvb_hi : vb.val ≤ chunkBwdMaxVb is_wy_key striped := by rw [← hmax_vb]; scalar_tac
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
              have htot : lay.total_bytes.val = residentBytes facts is_wy_key req.dtype req.decay req.delta_rule
                  chunk_size.val req.key_dim.val vb.val req.value_dim.val striped := hr.1
              have htot_mod : lay.total_bytes.val % 128 = 0 ∧
                  (is_wy_key = false → lay.total_bytes.val % 1024 = 0) := by
                cases hw : is_wy_key
                · have h := (hr.2.1 hw).1
                  exact ⟨by omega, fun _ => h⟩
                · have h := (hr.2.2 hw).1
                  have h128 : lay.total_bytes.val % 128 = 0 := by
                    cases ha : wyAlign1024 facts req.dtype <;> simp [wyAlignNat, ha] at h <;> omega
                  exact ⟨h128, fun h => by cases h⟩
              have hsm : sm.val = residentBytes facts is_wy_key req.dtype req.decay req.delta_rule
                    chunk_size.val req.key_dim.val vb.val req.value_dim.val striped +
                  (if stages.val ≤ 1 then 0
                   else chunkBwdExtraStageBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val vb.val striped) ∧
                  sm.val % 128 = 0 ∧ (is_wy_key = false → sm.val % 1024 = 0) := by
                by_cases h1 : stages.val ≤ 1
                · simp only [h1, ↓reduceIte, Nat.add_zero] at hrb ⊢
                  exact ⟨by rw [hrb.1]; exact htot, by rw [hrb.1]; exact htot_mod.1, fun h => by rw [hrb.1]; exact htot_mod.2 h⟩
                · cases hw : is_wy_key
                  · have tmod := htot_mod.2 hw
                    obtain ⟨_, hg, hsf, hst_ok⟩ := hr.2.1 hw
                    have hstage : lay.s_off.val - lay.g_off.val =
                        residentStageBytes facts req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val vb.val striped ∧
                        lay.s_off.val % 1024 = 0 := by
                      cases striped
                      · obtain ⟨hq, hk, hdo, hw0, hs, hs_mod, _⟩ := hsf rfl
                        refine ⟨?_, hs_mod⟩
                        unfold residentStageBytes chunkBwdStageBytes
                        simp only [hw, reuseInputs, wyOverlay, wySingle, Bool.false_and, Bool.or_false,
                          Bool.false_eq_true, ↓reduceIte] at *
                        omega
                      · obtain ⟨hdo, hw0, hs, hs_mod, _⟩ := hst_ok rfl
                        refine ⟨?_, hs_mod⟩
                        unfold residentStageBytes chunkBwdStageBytes
                        simp only [hw, reuseInputs, wyOverlay, wySingle, Bool.false_and, Bool.or_false, Bool.false_eq_true, ↓reduceIte] at *
                        omega
                    have hs_mod := hstage.2
                    have hrb1 := hrb.1
                    simp only [h1, hw, Bool.false_eq_true, ↓reduceIte] at hrb1 ⊢
                    unfold chunkBwdExtraStageBytes
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    exact ⟨by rw [hrb1, hstage.1, htot, hw], by rw [hrb1]; omega, fun _ => by rw [hrb1]; omega⟩
                  · have hlt := hrb.2 h1 hw
                    have hrb1 := hrb.1
                    simp only [h1, hw, ↓reduceIte] at hrb1 ⊢
                    obtain ⟨_, _, _, _, _, _, hov, hnov⟩ := hr.2.2 hw
                    have hstage : lay.do_off.val - lay.q_off.val =
                        2 * alignUp1024 (chunk_size.val * req.key_dim.val * chunkElemBytes req.dtype) := by
                      cases ho : wyOverlay is_wy_key vb.val req.value_dim.val striped
                      · obtain ⟨_, _, _, _, _, _, _, hk, hdo, _⟩ := hnov ho
                        simp only [prefetchedBytes, le_refl, and_true] at hk hdo
                        split_ifs at hk hdo <;> omega
                      · obtain ⟨hq0, _, hdo0, _⟩ := hov ho
                        omega
                    have hal : alignUp1024 (chunk_size.val * req.key_dim.val * chunkElemBytes req.dtype) % 1024 = 0 := by
                      unfold alignUp1024; omega
                    unfold chunkBwdExtraStageBytes
                    simp only [↓reduceIte]
                    exact ⟨by rw [hrb1, hstage, htot, hw], by rw [hrb1, hstage]; omega, fun hc => by cases hc⟩
              obtain ⟨hsm_eq, hsm128, hsm_mod⟩ := hsm
              by_cases hgt : sm > facts.max_smem_bytes
              · simp only [hgt, ↓reduceIte, WP.spec_ok]
              · simp only [hgt, ↓reduceIte]
                have hsm_le : sm.val ≤ facts.max_smem_bytes.val := by scalar_tac
                cases hfam : facts.family
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm128, hsm_mod, hsm_le, Nat.zero_le _, by decide, (fun h => by cases h)⟩
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm128, hsm_mod, hsm_le, Nat.zero_le _, by decide, (fun h => by cases h)⟩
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
                        exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm128, hsm_mod, hsm_le, by scalar_tac, hrt.2.1,
                          ⟨hrt.1, by rw [← hrc]; exact hrt.2.2.1⟩⟩
                · simp only [bind_ok, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  exact ⟨hvb_lo, hvb_hi, hvb_mod, hvd_mod, hsm_eq, hsm128, hsm_mod, hsm_le, Nat.zero_le _, by decide, (fun h => by cases h)⟩

@[step]
private theorem pick_chunk_bwd_vb_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (chunk_size : Std.U32) (striped : Bool) :
    codegen.recurrence.plan.pick_chunk_bwd_vb req facts is_wy_key chunk_size striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        16 ≤ t.1.val ∧ t.1.val ≤ chunkBwdMaxVb is_wy_key striped ∧ t.1.val % 16 = 0 ∧
        req.value_dim.val % t.1.val = 0 ∧
        t.2.1.val = residentBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val
            req.value_dim.val striped +
          (if (1#u32 : U32).val ≤ 1 then 0 else chunkBwdExtraStageBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val t.1.val striped) ∧
        t.2.1.val % 128 = 0 ∧ (is_wy_key = false → t.2.1.val % 1024 = 0) ∧ t.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ t.2.2.val ∧
          chunkBwdTmemMin is_wy_key req.decay chunk_size.val t.1.val ≤ t.2.2.val) ⦄ := by
  unfold codegen.recurrence.plan.pick_chunk_bwd_vb
  by_cases hreq : req.requested_value_block > 0#u32
  · simp only [hreq, ↓reduceIte]
    exact try_chunk_bwd_vb_spec req facts is_wy_key chunk_size req.requested_value_block 1#u32 striped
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
          | Err _ => exact try_chunk_bwd_vb_spec req facts is_wy_key chunk_size 16#u32 1#u32 striped

@[step]
private theorem pick_chunk_bwd_stages_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (chunk_size : Std.U32) (striped : Bool) :
    codegen.recurrence.plan.pick_chunk_bwd_stages req facts is_wy_key chunk_size striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok t =>
        1 ≤ t.1.val ∧ t.1.val ≤ 2 ∧
        16 ≤ t.2.1.val ∧ t.2.1.val ≤ chunkBwdMaxVb is_wy_key striped ∧ t.2.1.val % 16 = 0 ∧
        req.value_dim.val % t.2.1.val = 0 ∧
        t.2.2.1.val = residentBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val t.2.1.val
            req.value_dim.val striped +
          (if t.1.val ≤ 1 then 0 else chunkBwdExtraStageBytes facts is_wy_key req.dtype req.decay req.delta_rule chunk_size.val req.key_dim.val t.2.1.val striped) ∧
        t.2.2.1.val % 128 = 0 ∧ (is_wy_key = false → t.2.2.1.val % 1024 = 0) ∧
        t.2.2.1.val ≤ facts.max_smem_bytes.val ∧
        t.2.2.2.val ≤ facts.max_tmem_columns.val ∧ t.2.2.2.val ≤ 512 ∧
        (facts.family = .BlackwellTcgen05Tmem →
          32 ≤ t.2.2.2.val ∧
          chunkBwdTmemMin is_wy_key req.decay chunk_size.val t.2.1.val ≤ t.2.2.2.val) ⦄ := by
  unfold codegen.recurrence.plan.pick_chunk_bwd_stages
  apply WP.spec_bind (pick_chunk_bwd_vb_spec req facts is_wy_key chunk_size striped)
  intro r hr
  cases r with
  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
  | Ok t =>
    rcases t with ⟨vb, sm, tm⟩
    simp only [rec_try_branch_ok, bind_ok]
    dsimp only at hr
    cases is_wy_key <;> cases striped <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
    · apply WP.spec_bind (try_chunk_bwd_vb_spec req facts false chunk_size vb 2#u32 false)
      intro r1 hr1
      cases r1 with
      | Ok t1 =>
        rcases t1 with ⟨vb1, sm1, tm1⟩; dsimp only at hr1
        change ok (core.result.Result.Ok (2#u32, vb1, sm1, tm1)) ⦃ _ ⦄; rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, by simpa only [eq_self_iff_true] using hr1⟩
      | Err _ =>
        change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, by simpa only [eq_self_iff_true] using hr⟩
    · apply WP.spec_bind (try_chunk_bwd_vb_spec req facts false chunk_size vb 2#u32 true)
      intro r1 hr1
      cases r1 with
      | Ok t1 =>
        rcases t1 with ⟨vb1, sm1, tm1⟩; dsimp only at hr1
        change ok (core.result.Result.Ok (2#u32, vb1, sm1, tm1)) ⦃ _ ⦄; rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, by simpa only [eq_self_iff_true] using hr1⟩
      | Err _ =>
        change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, by simpa only [eq_self_iff_true] using hr⟩
    · change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]
      exact ⟨by dsimp only; decide, by dsimp only; decide, hr⟩
    · by_cases hvb : decide (vb = req.value_dim) = true
      · change (if decide (vb = req.value_dim) = true then do
          let r1 ← codegen.recurrence.plan.try_chunk_bwd_vb req facts true chunk_size vb 2#u32 true
          match r1 with
          | core.result.Result.Ok t =>
            let (vb1, smem1, tmem1) := t
            ok (core.result.Result.Ok (2#u32, vb1, smem1, tmem1))
          | core.result.Result.Err _ => ok (core.result.Result.Ok (1#u32, vb, sm, tm))
        else ok (core.result.Result.Ok (1#u32, vb, sm, tm))) ⦃ _ ⦄
        simp only [hvb, ↓reduceIte]
        apply WP.spec_bind (try_chunk_bwd_vb_spec req facts true chunk_size vb 2#u32 true)
        intro r1 hr1
        cases r1 with
        | Ok t1 =>
          rcases t1 with ⟨vb1, sm1, tm1⟩; dsimp only at hr1
          change ok (core.result.Result.Ok (2#u32, vb1, sm1, tm1)) ⦃ _ ⦄; rw [WP.spec_ok]
          exact ⟨by dsimp only; decide, by dsimp only; decide, by simpa only [eq_self_iff_true] using hr1⟩
        | Err _ =>
          change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]
          exact ⟨by dsimp only; decide, by dsimp only; decide, by simpa only [eq_self_iff_true] using hr⟩
      · change (if decide (vb = req.value_dim) = true then do
          let r1 ← codegen.recurrence.plan.try_chunk_bwd_vb req facts true chunk_size vb 2#u32 true
          match r1 with
          | core.result.Result.Ok t =>
            let (vb1, smem1, tmem1) := t
            ok (core.result.Result.Ok (2#u32, vb1, smem1, tmem1))
          | core.result.Result.Err _ => ok (core.result.Result.Ok (1#u32, vb, sm, tm))
        else ok (core.result.Result.Ok (1#u32, vb, sm, tm))) ⦃ _ ⦄
        simp only [hvb]
        change ok (core.result.Result.Ok (1#u32, vb, sm, tm)) ⦃ _ ⦄; rw [WP.spec_ok]
        exact ⟨by dsimp only; decide, by dsimp only; decide, hr⟩

set_option maxHeartbeats 600000 in
private theorem plan_chunk_bwd_core_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key : Bool) (striped : Bool)
    (hdt : ChunkBwdDTypeOk req.dtype req.decay)
    (hmatch : (is_wy_key = false ∧ req.kind = .ChunkBwdDqDh) ∨ (is_wy_key = true ∧ req.kind = .ChunkBwdWyKey))
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true) :
    (do
       let bstr ← codegen.recurrence.plan.chunk_bwd_striped_ok is_wy_key striped req.dtype req.decay req.key_dim
       if bstr = true then
         if req.key_dim < 16#u32 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
         else if req.key_dim > 256#u32 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
         else do
           let b1 ← core.num.U32.is_multiple_of req.key_dim 16#u32
           if b1 = true then do
             let chunk_size ← if req.requested_chunk_size > 0#u32 then ok req.requested_chunk_size else ok 64#u32
             if chunk_size != 64#u32 then ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidChunkSize)
             else do
                 let num_chunks ← core.num.U32.div_ceil req.seq_len chunk_size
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
                       let r ← codegen.recurrence.plan.pick_chunk_bwd_stages req facts is_wy_key chunk_size striped
                       let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                       match cf with
                       | .Continue val =>
                         let (stages, value_block, smem_bytes, tmem_columns) := val
                         if is_wy_key = true then
                           ok (core.result.Result.Ok
                             ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                                conv_width := 0#u32, stages, threads_per_block := 128#u32,
                                smem_bytes, tmem_columns, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
                                v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                         else do
                           let i3 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ)
                           let v_limit ←
                             if bh ≤ i3 then ok codegen.recurrence.plan.CUDA_MAX_GRID_X
                             else ok codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                           let i4 ← req.value_dim / value_block
                           if i4 > v_limit then
                             ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                           else
                             ok (core.result.Result.Ok
                               ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                                  conv_width := 0#u32, stages, threads_per_block := 128#u32,
                                  smem_bytes, tmem_columns, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
                                  v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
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
                     let r ← codegen.recurrence.plan.pick_chunk_bwd_stages req facts is_wy_key chunk_size striped
                     let cf ← core.result.Result.Insts.CoreOpsTry.branch r
                     match cf with
                     | .Continue val =>
                       let (stages, value_block, smem_bytes, tmem_columns) := val
                       if is_wy_key = true then
                         ok (core.result.Result.Ok
                           ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                              conv_width := 0#u32, stages, threads_per_block := 128#u32,
                              smem_bytes, tmem_columns, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
                              v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                       else do
                         let i3 ← lift (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ)
                         let v_limit ←
                           if bh ≤ i3 then ok codegen.recurrence.plan.CUDA_MAX_GRID_X
                           else ok codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                         let i4 ← req.value_dim / value_block
                         if i4 > v_limit then
                           ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                         else
                           ok (core.result.Result.Ok
                             ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block,
                                conv_width := 0#u32, stages, threads_per_block := 128#u32,
                                smem_bytes, tmem_columns, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
                                v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))
                     | .Break residual =>
                       core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                         codegen.recurrence.plan.RecurrenceLaunchPlan
                         (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
           else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)
       else ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.TileUnsupportedOnFamily)) ⦃ r =>
      match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts striped ⦄ := by
  step as ⟨bstr, hbstr⟩
  cases bstr
  · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
  · simp only [↓reduceIte]
    have hstr : ChunkBwdStripedOk is_wy_key striped req.dtype req.decay req.key_dim.val := hbstr.mp rfl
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
            have hcs_ne : chunk_size.val ≠ 0 := by omega
            step as ⟨num_chunks, hnc_eq⟩
            simp only [lift, bind_ok]
            have hmul_fit : (UScalar.cast .U64 req.batch).val * (UScalar.cast .U64 req.num_heads).val ≤ U64.max := by
              have h1 : (UScalar.cast .U64 req.batch).val ≤ U32.max := by scalar_tac
              have h2 : (UScalar.cast .U64 req.num_heads).val ≤ U32.max := by scalar_tac
              rw [U32.max_eq] at h1 h2; rw [U64.max_eq]; nlinarith
            step as ⟨bh, hbh⟩
            rcases hmatch with ⟨hwy_f, hk⟩ | ⟨hwy_t, hk⟩
            · rw [hwy_f] at hstr ⊢; simp only [Bool.false_eq_true, ↓reduceIte]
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
                  step as ⟨r, hr⟩
                  cases r with
                  | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                  | Ok val =>
                    simp only [rec_try_branch_ok, bind_ok]
                    rcases val with ⟨st, vb, sm, tm⟩
                    dsimp only at hr
                    obtain ⟨hst1, hst2, hvb16, hvb128, hvb_mod, hvd_mod, hsm1024, hsm128, hsm_mod, hsm_le, htm_hw, htm512, htm_bw⟩ := hr
                    unfold chunkBwdExtraStageBytes at hsm1024
                    simp only [Bool.false_eq_true, ↓reduceIte] at hsm1024
                    change (do
                      let v_limit ← if bh ≤ UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ then
                          ok codegen.recurrence.plan.CUDA_MAX_GRID_X
                        else ok codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                      let i4 ← req.value_dim / vb
                      if i4 > v_limit then
                        ok (core.result.Result.Err codegen.recurrence.plan.RecurrencePlanError.InvalidDimensions)
                      else
                        ok (core.result.Result.Ok
                          ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block := vb,
                             conv_width := 0#u32, stages := st, threads_per_block := 128#u32,
                             smem_bytes := sm, tmem_columns := tm, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
                             v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan))) ⦃ _ ⦄
                    have hvlim : (if bh ≤ UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ then
                        ok codegen.recurrence.plan.CUDA_MAX_GRID_X
                      else ok codegen.recurrence.plan.CUDA_MAX_GRID_YZ) ⦃ l =>
                        l.val = if req.batch.val * req.num_heads.val ≤ 65535 then 2147483647 else 65535 ⦄ := by
                      have h1 : (UScalar.cast .U64 req.batch).val = req.batch.val := by scalar_tac
                      have h2 : (UScalar.cast .U64 req.num_heads).val = req.num_heads.val := by scalar_tac
                      have hgyv : (UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ).val = 65535 := by
                        have : codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val = 65535 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_YZ]
                        scalar_tac
                      have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
                      have hgy : codegen.recurrence.plan.CUDA_MAX_GRID_YZ.val = 65535 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_YZ]
                      by_cases hle : bh ≤ UScalar.cast .U64 codegen.recurrence.plan.CUDA_MAX_GRID_YZ
                      · have hnat : req.batch.val * req.num_heads.val ≤ 65535 := by
                          have : bh.val ≤ 65535 := by scalar_tac
                          rw [hbh, h1, h2] at this; omega
                        simp only [hle, hnat, ↓reduceIte, WP.spec_ok, hgx]
                      · have hnat : ¬ req.batch.val * req.num_heads.val ≤ 65535 := by
                          have : bh.val > 65535 := by scalar_tac
                          rw [hbh, h1, h2] at this; omega
                        simp only [hle, hnat, ↓reduceIte, WP.spec_ok, hgy]
                    apply WP.spec_bind hvlim
                    intro v_limit hvlim_eq
                    have hvb_pos : vb.val > 0 := by omega
                    step as ⟨i3, hi3⟩
                    by_cases hgy : i3 > v_limit
                    · simp only [hgy, ↓reduceIte, WP.spec_ok]
                    · simp only [hgy, ↓reduceIte, WP.spec_ok]; unfold RecurrencePlanOk
                      have hi3_le : req.value_dim.val / vb.val ≤
                          (if req.batch.val * req.num_heads.val ≤ 65535 then 2147483647 else 65535) := by
                        have : i3.val ≤ v_limit.val := by scalar_tac
                        rw [hi3, hvlim_eq] at this; exact this
                      exact ⟨rfl, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                        by scalar_tac, hsm_le, htm_hw, htm512, hpdl,
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h),
                        (fun _ => ⟨hdt, hstr, hcs_eq, rfl, hdk_lo, hdk_hi, hdk_mod, hvb16, hvb128, hvb_mod, hvd_mod, hbh_le, hi3_le,
                          hsm1024, hsm_mod, fun hbw => by simpa using htm_bw hbw⟩),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h)⟩
            · rw [hwy_t]; simp only [↓reduceIte]
              by_cases hncx : num_chunks > codegen.recurrence.plan.CUDA_MAX_GRID_X
              · simp only [hncx, ↓reduceIte, WP.spec_ok]
              · simp only [hncx, ↓reduceIte]
                have hnc_le : (req.seq_len.val + 63) / 64 ≤ 2147483647 := by
                  have hgx : codegen.recurrence.plan.CUDA_MAX_GRID_X.val = 2147483647 := by simp [codegen.recurrence.plan.CUDA_MAX_GRID_X]
                  have : num_chunks.val ≤ codegen.recurrence.plan.CUDA_MAX_GRID_X.val := by scalar_tac
                  rw [hnc_eq, hcs_eq, Nat.ceilDiv_eq_add_pred_div] at this; omega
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
                    step as ⟨r, hr⟩
                    cases r with
                    | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
                    | Ok val =>
                      simp only [rec_try_branch_ok, bind_ok]
                      rcases val with ⟨st, vb, sm, tm⟩
                      dsimp only at hr
                      obtain ⟨hst1, hst2, hvb16, hvb128, hvb_mod, hvd_mod, hsm1024, hsm128, hsm_mod, hsm_le, htm_hw, htm512, htm_bw⟩ := hr
                      unfold chunkBwdExtraStageBytes at hsm1024
                      simp only [↓reduceIte] at hsm1024
                      change ok (core.result.Result.Ok
                        ({ family := facts.family, chunk_size, key_dim := req.key_dim, value_block := vb,
                           conv_width := 0#u32, stages := st, threads_per_block := 128#u32,
                           smem_bytes := sm, tmem_columns := tm, swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
                           v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, k_outer_box := 1#u32, v_outer_box := 1#u32 } : codegen.recurrence.plan.RecurrenceLaunchPlan)) ⦃ _ ⦄
                      rw [WP.spec_ok]; unfold RecurrencePlanOk
                      exact ⟨rfl, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac, by scalar_tac,
                        by scalar_tac, hsm_le, htm_hw, htm512, hpdl,
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun _ => ⟨hdt, hcs_eq, rfl, hdk_lo, hdk_hi, hdk_mod, hvb16, hvb128, hvb_mod, hvd_mod, hnc_le, hbh_le,
                          hsm1024, hsm128, fun hbw => by simpa using htm_bw hbw⟩),
                        (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                        (fun h => by rw [hk] at h; cases h)⟩

private theorem plan_chunk_bwd_mode_spec
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts)
    (is_wy_key striped : Bool)
    (hmatch : (is_wy_key = false ∧ req.kind = .ChunkBwdDqDh) ∨ (is_wy_key = true ∧ req.kind = .ChunkBwdWyKey))
    (hpdl : req.uses_pdl = true → facts.supports_pdl = true) :
    codegen.recurrence.plan.plan_chunk_bwd_mode req facts is_wy_key striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts striped ⦄ := by
  unfold codegen.recurrence.plan.plan_chunk_bwd_mode
  step as ⟨b, hb⟩
  cases b
  · rw [ite_eq_right Bool.false_ne_true, WP.spec_ok]; trivial
  · rw [ite_eq_left rfl]
    have hdt : ChunkBwdDTypeOk req.dtype req.decay := hb.mp rfl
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
            by_cases hsilu : req.has_silu = true
            · rw [ite_eq_left hsilu, WP.spec_ok]; trivial
            rw [ite_eq_right hsilu]
            by_cases hbias : req.has_bias = true
            · rw [ite_eq_left hbias, WP.spec_ok]; trivial
            rw [ite_eq_right hbias]
            by_cases hskip : req.has_skip = true
            · rw [ite_eq_left hskip, WP.spec_ok]; trivial
            rw [ite_eq_right hskip]
            by_cases hin : req.has_state_in = true
            · rw [ite_eq_left hin, WP.spec_ok]; trivial
            rw [ite_eq_right hin]
            cases is_wy_key
            · rw [ite_eq_right Bool.false_ne_true]
              exact plan_chunk_bwd_core_spec req facts false striped hdt hmatch hpdl
            · rw [ite_eq_left rfl]
              by_cases hout : req.has_state_out = true
              · rw [ite_eq_left hout, WP.spec_ok]; trivial
              rw [ite_eq_right hout]
              exact plan_chunk_bwd_core_spec req facts true striped hdt hmatch hpdl

/-- A specification holds of a branch where it holds of both arms. -/
private theorem rec_spec_ite {α : Type} {c : Prop} [Decidable c] {a b : Result α} {p : α → Prop}
    (ht : c → a ⦃ r => p r ⦄) (hf : ¬ c → b ⦃ r => p r ⦄) : (if c then a else b) ⦃ r => p r ⦄ := by
  by_cases h : c
  · rw [ite_eq_left h]
    exact ht h
  · rw [ite_eq_right h]
    exact hf h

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

private theorem rec_history_rows (k v cw se he : U32) :
    codegen.recurrence.plan.staged_history_rows k v cw se he ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok rows => rows.val = histLen cw.val ∧ cw.val ≠ 1 ⦄ := by
  unfold codegen.recurrence.plan.staged_history_rows
  have rows (keep : cw.val ≠ 1) :
      (if cw ≥ 2#u32 then do
        let n ← cw - 1#u32
        ok (core.result.Result.Ok n)
      else ok (core.result.Result.Ok 0#u32) :
        Result (core.result.Result U32 codegen.recurrence.plan.RecurrencePlanError)) ⦃ r =>
          match r with
          | .Err _ => True
          | .Ok n => n.val = histLen cw.val ∧ cw.val ≠ 1 ⦄ := by
    by_cases h : cw ≥ 2#u32
    · rw [ite_eq_left h]
      refine WP.spec_bind (UScalar.sub_spec (x := cw) (y := 1#u32) (by scalar_tac)) ?_
      rintro n ⟨hn, _⟩
      refine (WP.spec_ok _).mpr ⟨?_, keep⟩
      unfold histLen
      rw [ite_eq_left (show cw.val ≥ 2 by scalar_tac)]
      exact hn
    · rw [ite_eq_right h]
      refine (WP.spec_ok _).mpr ⟨?_, keep⟩
      unfold histLen
      rw [ite_eq_right (show ¬ cw.val ≥ 2 by scalar_tac)]
      rfl
  refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => ?_
  refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => ?_
  refine rec_spec_ite (fun _ => rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => ?_) fun _ => ?_
  all_goals
    refine rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun h1 => ?_
    have valid := rows (fun h => h1 (by scalar_tac))
    exact rec_spec_ite (fun _ => rec_spec_ite
      (fun _ => rec_spec_ite (fun _ => (WP.spec_ok _).mpr trivial) fun _ => valid) fun _ => valid)
      fun _ => valid

/-- The vectors and histories are disjoint, both history and state start on
16-byte boundaries and the final extent is a whole swizzle period. -/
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
  apply WP.spec_bind (rec_history_rows key_dim value_dim conv_width state_elem_bytes hist_elem_bytes)
  intro r h
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok rows =>
  simp only [rec_cursor_new 1#u32 (by decide), rec_try_branch_ok, bind_ok]
  place_tile (rec_word_tile ⟨0#u32, 1#u32⟩ 1#u32 128#u32 1#u32 ⟨rfl, by decide, rfl⟩)
  rintro _ hdr ⟨_, ahdr, hhdr⟩
  have header : hdr.end.val = 128 := hhdr
  place_tile (rec_word_tile hdr 1#u32 key_dim 4#u32 ahdr)
  rintro q fQ ⟨oq, aq, hq⟩
  place_tile (rec_word_tile fQ 1#u32 key_dim 4#u32 aq)
  rintro k fK ⟨okey, ak, hk⟩
  apply WP.spec_bind (rec_gain_columns decay key_dim)
  intro cols hcols
  place_tile (rec_word_tile fK 1#u32 cols 4#u32 ak)
  rintro g fG ⟨og, ag, hg⟩
  place_tile (rec_word_tile fG 1#u32 value_dim 4#u32 ag)
  rintro v fV ⟨ov, av, hv⟩
  place_tile (rec_word_tile fV 1#u32 value_dim 4#u32 av)
  rintro out fO ⟨oo, _, ho⟩
  simp only [rime_ptx.rime_cute.storage.SmemStorage.bytes, bind_ok]
  apply WP.spec_bind (rec_pack_after fO.end 16#u32)
  intro r hh
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok hist =>
  simp only [rec_try_branch_ok, bind_ok]
  place_tile (rec_word_tile hist rows value_dim hist_elem_bytes hh.1)
  rintro heldV fHV ⟨ohv, ahv, hhv⟩
  place_tile (rec_word_tile fHV rows key_dim hist_elem_bytes ahv)
  rintro heldQ fHQ ⟨ohq, ahq, hhq⟩
  place_tile (rec_word_tile fHQ rows key_dim hist_elem_bytes ahq)
  rintro heldK fHK ⟨ohk, _, hhk⟩
  apply WP.spec_bind (rec_pack_after fHK.end 16#u32)
  intro r hs
  cases r with | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok] | Ok state =>
  simp only [rec_try_branch_ok, bind_ok]
  place_tile (rec_word_tile state key_dim value_dim state_elem_bytes hs.1)
  rintro stateOff fState ⟨os, _, hstate⟩
  apply WP.spec_bind (checked_align_up_spec fState.end 1024#u32)
  intro o htotal
  cases o with | none => simp only [WP.spec_ok] | some total =>
  simp only [WP.spec_ok, StagedStepSmemLayoutOk]
  simp only [show (1#u32 : U32).val = 1 from rfl, show (4#u32 : U32).val = 4 from rfl,
    one_mul, hcols] at hq hk hg hv ho
  rw [h.1] at hhv hhq hhk
  have hh0 : fO.end.val ≤ hist.end.val := hh.2.1
  have hs0 : fHK.end.val ≤ state.end.val := hs.2.1
  have ht0 : fState.end.val ≤ total.val := htotal.2.2.1
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by rw [ohv]; exact hh.2.2,
    by omega, by omega, by omega, by rw [os]; exact hs.2.2, by omega, htotal.2.2.2.2, h.2⟩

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
                                swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None, v_swizzle := rime_ptx.rime_cute.swizzle.SwizzleMode.None,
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

/-- A plan of any kind other than chunked backward reads no mode: its certificate holds striped or not. -/
private theorem rec_plan_ok_mode {p : codegen.recurrence.plan.RecurrenceLaunchPlan}
    {req : codegen.recurrence.plan.RecurrencePlanRequest} {facts : codegen.legalize.NvidiaTargetFacts}
    (striped : Bool) (hk1 : req.kind ≠ .ChunkBwdDqDh) (hk2 : req.kind ≠ .ChunkBwdWyKey)
    (h : RecurrencePlanOk p req facts) :
    RecurrencePlanOk p req facts striped := by
  unfold RecurrencePlanOk at h ⊢
  simp only [hk1, hk2, false_implies, true_and] at h ⊢
  exact h

private theorem rec_plan_mode
    {x : Result (core.result.Result codegen.recurrence.plan.RecurrenceLaunchPlan
      codegen.recurrence.plan.RecurrencePlanError)}
    {req : codegen.recurrence.plan.RecurrencePlanRequest} {facts : codegen.legalize.NvidiaTargetFacts}
    (striped : Bool) (hk1 : req.kind ≠ .ChunkBwdDqDh) (hk2 : req.kind ≠ .ChunkBwdWyKey)
    (h : x ⦃ r => match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts ⦄) :
    x ⦃ r => match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts striped ⦄ := by
  apply WP.spec_mono h
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok p => exact rec_plan_ok_mode striped hk1 hk2 hr

/-- `derive_recurrence_plan_mode` in either mode of chunked backward (`striped`, keys in stripes beside
state): every certificate of `derive_recurrence_plan_sound`. -/
theorem derive_recurrence_plan_mode_sound
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (striped : Bool) :
    codegen.recurrence.plan.derive_recurrence_plan_mode req facts striped ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts striped ⦄ := by
  unfold codegen.recurrence.plan.derive_recurrence_plan_mode
  by_cases hb : req.batch = 0#u32
  · simp only [hb, ↓reduceIte, WP.spec_ok]
  · simp only [hb, ↓reduceIte]
    by_cases hs : req.seq_len = 0#u32
    · simp only [hs, ↓reduceIte, WP.spec_ok]
    · simp only [hs, ↓reduceIte]
      step as ⟨bdt, _⟩
      cases bdt
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      · simp only [↓reduceIte]
        have hdispatch : (req.uses_pdl = true → facts.supports_pdl = true) →
            (match req.kind with
             | .ChunkIntra => codegen.recurrence.plan.plan_chunked req facts .IntraChunkSolve
             | .ChunkState => codegen.recurrence.plan.plan_chunked req facts .InterChunkState
             | .ChunkOutput => codegen.recurrence.plan.plan_chunked req facts .ChunkOutput
             | .RecurrentStep => codegen.recurrence.plan.plan_step_or_bwd req facts
             | .RecurrentStepPool => codegen.recurrence.plan.plan_step_or_bwd req facts
             | .RecurrentStepStaged => do
               let r ← codegen.recurrence.plan.derive_staged_step_plan req 4#u32 2#u32 facts
               let cf ← core.result.Result.Insts.CoreOpsTry.branch r
               match cf with
               | .Continue val =>
                 let (plan, _) := val
                 ok (core.result.Result.Ok plan)
               | .Break residual =>
                 core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
                   codegen.recurrence.plan.RecurrenceLaunchPlan
                   (core.convert.FromSame codegen.recurrence.plan.RecurrencePlanError) residual
             | .RecurrentBackward => codegen.recurrence.plan.plan_step_or_bwd req facts
             | .ChunkBwdDqDh => codegen.recurrence.plan.plan_chunk_bwd_mode req facts false striped
             | .ChunkBwdWyKey => codegen.recurrence.plan.plan_chunk_bwd_mode req facts true striped
             | .DepthwiseConv1dFwd => codegen.recurrence.plan.plan_conv1d req facts
             | .DepthwiseConv1dBwd => codegen.recurrence.plan.plan_conv1d req facts) ⦃ r =>
              match r with | .Err _ => True | .Ok p => RecurrencePlanOk p req facts striped ⦄ := by
          intro hpdl
          cases hk : req.kind
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_chunked_spec req facts .IntraChunkSolve (Or.inl ⟨rfl, hk⟩) hpdl)
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_chunked_spec req facts .InterChunkState (Or.inr (Or.inl ⟨rfl, hk⟩)) hpdl)
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_chunked_spec req facts .ChunkOutput (Or.inr (Or.inr ⟨rfl, hk⟩)) hpdl)
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_step_or_bwd_spec req facts (Or.inl hk) hpdl)
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_step_or_bwd_spec req facts (Or.inr (Or.inl hk)) hpdl)
          · step as ⟨rs, hrs⟩
            cases rs with
            | Err _ => simp only [rec_try_branch_err, bind_ok, rec_from_residual_err, WP.spec_ok]
            | Ok val =>
              obtain ⟨p, l⟩ := val
              simp only [rec_try_branch_ok, bind_ok]
              dsimp only [uncurry] at hrs ⊢
              obtain ⟨hfam, hcs, _, _, hdkp, hdvp, _, _, hst1, htp128, htphw, _, hsm_le, htm0, _, _, _⟩ := hrs
              refine (WP.spec_ok _).mpr ?_
              unfold RecurrencePlanOk
              exact ⟨hfam, by omega, hdkp, hdvp, by omega, by omega, by omega, by omega, htphw,
                hsm_le, by omega, by omega, hpdl,
                (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h),
                (fun h => by rw [hk] at h; cases h), (fun h => by rw [hk] at h; cases h)⟩
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_step_or_bwd_spec req facts (Or.inr (Or.inr hk)) hpdl)
          · exact plan_chunk_bwd_mode_spec req facts false striped (Or.inl ⟨rfl, hk⟩) hpdl
          · exact plan_chunk_bwd_mode_spec req facts true striped (Or.inr ⟨rfl, hk⟩) hpdl
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_conv1d_spec req facts (Or.inl hk))
          · exact rec_plan_mode striped (by rw [hk]; intro h; cases h) (by rw [hk]; intro h; cases h)
              (plan_conv1d_spec req facts (Or.inr hk))
        by_cases hpdl_b : req.uses_pdl = true
        · rw [ite_eq_left hpdl_b]
          by_cases hsup_b : facts.supports_pdl = true
          · rw [ite_eq_left hsup_b]
            exact hdispatch (fun _ => hsup_b)
          · rw [ite_eq_right hsup_b]
            simp only [WP.spec_ok]
        · rw [ite_eq_right hpdl_b]
          exact hdispatch (fun h => absurd h hpdl_b)

/-- `derive_recurrence_plan` never panics and certifies every chunk, value-block, divisibility,
per-operand TMA swizzle, conv1d width, CUDA grid, exact layout-size SMEM lower/upper,
dtype-aware per-family tile legality, Blackwell TMEM sufficiency, chunked backward `vq` held-sum
bounds, forked state-pool decode legality, staged verify SMEM layout, option scope, thread, stage,
and PDL invariant in `RecurrencePlanOk`. -/
theorem derive_recurrence_plan_sound
    (req : codegen.recurrence.plan.RecurrencePlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) :
    codegen.recurrence.plan.derive_recurrence_plan req facts ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok p => RecurrencePlanOk p req facts ⦄ := by
  unfold codegen.recurrence.plan.derive_recurrence_plan
  exact derive_recurrence_plan_mode_sound req facts false

end Rime.Ptx
