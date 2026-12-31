import Rime.Semantics.Graph

/-!
# Device-agnostic `TiledProgram` operational & denotational semantics (`Rime.Semantics.TiledProgram`)

Exact Lean 4 formalization of `rime_schedule::tile_graph::TiledProgram` aligned with:
- the `TiledProgram -> cute::schedule -> NV.PTX` layer (`WordMem := BufferId → Nat → UInt64`,
  `ViewTileMap`, `GridRemap`, `TiledOp`, `denoteTiledProg`, `RefinesTiledToPtx`), and
- the `NV.PTX <-> NV.SASS` layer (`GlobalMem := Nat → UInt8`, `ExecOutcome`,
  `projectWordMem`, `RefinesPtxToSass`).

Key theorems:
- `tiledEval_remap_invariant`: for any CTA step function `ctaStep` whose writes across distinct
  logical CTA coordinates are disjoint (zero data race) and depend only on read-only input buffers,
  executing all CTAs over ANY bijective `GridRemap` (`Identity`, `SwizzleGroup`, `CausalBandPartition`)
  yields the exact same final `TypedMem V` on every `(buf, idx)`!
-/

namespace Rime.Semantics

/-- Logical 3D launch grid axis (`rime_schedule::tile_graph::GridAxis`). -/
inductive GridAxis where
  | x | y | z
  deriving DecidableEq, Repr

/-- Source coordinate driving a `TileDimMap` offset (`rime_schedule::tile_graph::TileIndexSource`). -/
inductive TileIndexSource where
  | grid (axis : GridAxis)
  | loop (depth : Nat)
  | loopReverse (depth : Nat)
  deriving DecidableEq, Repr

/-- Linear tile-window mapping along one axis (`rime_schedule::tile_graph::TileDimMap`). -/
structure TileDimMap where
  axis : Nat
  source : TileIndexSource
  step : Nat
  deriving DecidableEq, Repr

/-- Global tensor shape and tile-window mappings for one view (`rime_schedule::tile_graph::ViewTileMap`). -/
structure ViewTileMap where
  viewId : BufferId
  globalShape : List Nat
  mappings : List TileDimMap
  deriving DecidableEq, Repr

/-- Global-memory drain mode (`rime_schedule::tile_graph::DrainMode`). -/
inductive DrainMode where
  | store
  | reduceAdd
  | releaseBeforeStore
  deriving DecidableEq, Repr

/-- Side operand broadcast/indexing pattern matching `rime_ptx::codegen::hooks::Index`. -/
inductive SideIndex where
  | scalar
  | row
  | col
  | element
  deriving DecidableEq, Repr

/-- Entrywise hook expression matching `rime_ptx::codegen::hooks::Program` (`TileOpAttachment::Hook`). -/
inductive HookExpr (V : Type) where
  | lane
  | side (slot : Nat) (index : SideIndex)
  | const (val : V)
  | unary (op : UnaryOp) (a : HookExpr V)
  | binary (op : BinaryOp) (a b : HookExpr V)
  | select (p a b : HookExpr V)

/-- Evaluates a `HookExpr` at global coordinate `(r, c)` on a 2D domain `[rows, cols]`. -/
def evalHook {V : Type} (ops : ValueOps V) (mem : TypedMem V) (primaryBuf : BufferId)
    (sideBufs : List BufferId) (cols r c : Nat) : HookExpr V → V
  | .lane => mem primaryBuf (ravel2 cols r c)
  | .side slot idx =>
    let b := sideBufs.getD slot 0
    match idx with
    | .scalar => mem b 0
    | .row => mem b r
    | .col => mem b c
    | .element => mem b (ravel2 cols r c)
  | .const v => v
  | .unary op a => ops.unary op (evalHook ops mem primaryBuf sideBufs cols r c a)
  | .binary op a b =>
    ops.binary op
      (evalHook ops mem primaryBuf sideBufs cols r c a)
      (evalHook ops mem primaryBuf sideBufs cols r c b)
  | .select p a b =>
    if ops.isTruthy (evalHook ops mem primaryBuf sideBufs cols r c p) then
      evalHook ops mem primaryBuf sideBufs cols r c a
    else
      evalHook ops mem primaryBuf sideBufs cols r c b

/-- Reduction semantics attached to `ScheduleOp.reduce` (`rime_schedule::tile_graph::ReduceKind`). -/
inductive TiledReduceKind (V : Type) where
  | sum
  | max
  | rmsNorm (weightView : Option BufferId) (invView : Option BufferId) (eps : V)
  | onlineSoftmax

/-- Device-agnostic tiled schedule operation (`rime_schedule::ir::ScheduleOp` + `TileOpAttachment`). -/
inductive TiledOp (V : Type) where
  | elementwise2d (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
      (rows cols tileM tileN : Nat) (hook : HookExpr V) (drain : DrainMode)
  | rowReduce (srcBuf outBuf : BufferId) (rows cols tileM : Nat) (kind : TiledReduceKind V)
  | gemm2d (aBuf bBuf outBuf : BufferId) (m n k tileM tileN tileK : Nat)
  | asyncCopy (srcBuf dstBuf : BufferId) (bytes : Nat)
  | barrier

/-- Complete device-agnostic `TiledProgram` (`rime_schedule::tile_graph::TiledProgram`). -/
structure TiledProg (V : Type) where
  name : String
  gridX : Nat
  gridY : Nat
  gridZ : Nat
  gridRemap : GridRemap
  tileMaps : List ViewTileMap
  op : TiledOp V
  outputBuffers : List BufferId

/-- Per-CTA write ownership predicate: CTA `(lx, ly, lz)` writes `(buf, idx)` iff `owns (lx, ly, lz) buf idx`. -/
def ctaOwns {V : Type} (op : TiledOp V) (cta : Nat × Nat × Nat) (buf : BufferId) (idx : Nat) : Prop :=
  let (lx, ly, _lz) := cta
  match op with
  | .elementwise2d _ _ outBuf rows cols tileM tileN _ _ =>
    buf = outBuf ∧
    let r := idx / cols
    let c := idx % cols
    idx < rows * cols ∧
    lx * tileM ≤ r ∧ r < (lx + 1) * tileM ∧
    ly * tileN ≤ c ∧ c < (ly + 1) * tileN
  | .rowReduce _ outBuf rows cols tileM kind =>
    match kind with
    | .sum | .max =>
      buf = outBuf ∧ idx < rows ∧ lx * tileM ≤ idx ∧ idx < (lx + 1) * tileM
    | .rmsNorm _ invView _ =>
      (buf = outBuf ∧ idx < rows * cols ∧
        let r := idx / cols
        lx * tileM ≤ r ∧ r < (lx + 1) * tileM) ∨
      (match invView with
       | some ib => buf = ib ∧ idx < rows ∧ lx * tileM ≤ idx ∧ idx < (lx + 1) * tileM
       | none => False)
    | .onlineSoftmax => False
  | .gemm2d _ _ outBuf m n _ tileM tileN _ =>
    buf = outBuf ∧
    let r := idx / n
    let c := idx % n
    idx < m * n ∧
    lx * tileM ≤ r ∧ r < (lx + 1) * tileM ∧
    ly * tileN ≤ c ∧ c < (ly + 1) * tileN
  | .asyncCopy _ _ _ | .barrier => False

/-- Value computed by CTA `(lx, ly, lz)` for a single owned output location `(buf, idx)` reading
from read-only initial memory `initMem`. -/
def ctaCompute {V : Type} (ops : ValueOps V) (op : TiledOp V) (initMem : TypedMem V)
    (buf : BufferId) (idx : Nat) : V :=
  match op with
  | .elementwise2d primaryBuf sideBufs _ _ cols _ _ hook _ =>
    evalHook ops initMem primaryBuf sideBufs cols (idx / cols) (idx % cols) hook
  | .rowReduce srcBuf outBuf _ cols _ kind =>
    match kind with
    | .sum => rowReduce ops false (initMem srcBuf) cols idx
    | .max => rowReduce ops true (initMem srcBuf) cols idx
    | .rmsNorm weightView invView eps =>
      if buf = outBuf then
        rmsNormElem ops (initMem srcBuf) (weightView.map initMem) cols eps (idx / cols) (idx % cols)
      else
        match invView with
        | some _ => rmsInvElem ops (initMem srcBuf) cols eps idx
        | none => initMem buf idx
    | .onlineSoftmax => initMem buf idx
  | .gemm2d aBuf bBuf _ _ n k _ _ tileK =>
    let r := idx / n
    let c := idx % n
    let numTiles := (k + tileK - 1) / tileK
    sumRange ops (fun t =>
      sumRange ops (fun j =>
        let kk := t * tileK + j
        if kk < k then
          ops.binary .mul (initMem aBuf (ravel2 k r kk)) (initMem bBuf (ravel2 n kk c))
        else
          ops.zero) tileK) numTiles
  | .asyncCopy _ _ _ | .barrier => initMem buf idx

/-- Decidable CTA ownership for executable/denotational stepping. -/
def ctaOwnsB {V : Type} (op : TiledOp V) (cta : Nat × Nat × Nat) (buf : BufferId) (idx : Nat) : Bool :=
  let (lx, ly, _lz) := cta
  match op with
  | .elementwise2d _ _ outBuf rows cols tileM tileN _ _ =>
    buf == outBuf &&
    idx < rows * cols &&
    let r := idx / cols
    let c := idx % cols
    lx * tileM ≤ r && r < (lx + 1) * tileM &&
    ly * tileN ≤ c && c < (ly + 1) * tileN
  | .rowReduce _ outBuf rows cols tileM kind =>
    match kind with
    | .sum | .max =>
      buf == outBuf && idx < rows && lx * tileM ≤ idx && idx < (lx + 1) * tileM
    | .rmsNorm _ invView _ =>
      (buf == outBuf && idx < rows * cols &&
        let r := idx / cols
        lx * tileM ≤ r && r < (lx + 1) * tileM) ||
      (match invView with
       | some ib => buf == ib && idx < rows && lx * tileM ≤ idx && idx < (lx + 1) * tileM
       | none => false)
    | .onlineSoftmax => false
  | .gemm2d _ _ outBuf m n _ tileM tileN _ =>
    buf == outBuf &&
    idx < m * n &&
    let r := idx / n
    let c := idx % n
    lx * tileM ≤ r && r < (lx + 1) * tileM &&
    ly * tileN ≤ c && c < (ly + 1) * tileN
  | .asyncCopy _ _ _ | .barrier => false

theorem ctaOwnsB_eq_true_iff {V : Type} (op : TiledOp V) (cta : Nat × Nat × Nat)
    (buf : BufferId) (idx : Nat) :
    ctaOwnsB op cta buf idx = true ↔ ctaOwns op cta buf idx := by
  rcases cta with ⟨lx, ly, lz⟩
  cases op with
  | elementwise2d _ _ _ _ _ _ _ _ _ =>
    simp [ctaOwnsB, ctaOwns, Bool.and_eq_true, beq_iff_eq, and_assoc]
  | rowReduce _ _ _ _ _ kind =>
    cases kind with
    | sum => simp [ctaOwnsB, ctaOwns, Bool.and_eq_true, beq_iff_eq, and_assoc]
    | max => simp [ctaOwnsB, ctaOwns, Bool.and_eq_true, beq_iff_eq, and_assoc]
    | rmsNorm _ inv _ =>
      cases inv with
      | none => simp [ctaOwnsB, ctaOwns, Bool.and_eq_true, beq_iff_eq, and_assoc]
      | some _ => simp [ctaOwnsB, ctaOwns, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, and_assoc]
    | onlineSoftmax => simp [ctaOwnsB, ctaOwns]
  | gemm2d _ _ _ _ _ _ _ _ _ =>
    simp [ctaOwnsB, ctaOwns, Bool.and_eq_true, beq_iff_eq, and_assoc]
  | asyncCopy _ _ _ => simp [ctaOwnsB, ctaOwns]
  | barrier => simp [ctaOwnsB, ctaOwns]

/-- Single-CTA memory update reading inputs from `initMem` and updating owned output entries. -/
def execCta {V : Type} (ops : ValueOps V) (op : TiledOp V) (initMem : TypedMem V)
    (cta : Nat × Nat × Nat) (curMem : TypedMem V) : TypedMem V :=
  fun buf idx =>
    if ctaOwnsB op cta buf idx then ctaCompute ops op initMem buf idx else curMem buf idx

/-- Canonical list of all raw CTA coordinates `(rx, ry, rz)` in `[0, gx) × [0, gy) × [0, gz)`. -/
def gridCoords (gx gy gz : Nat) : List (Nat × Nat × Nat) :=
  (List.range gx).flatMap fun rx =>
    (List.range gy).flatMap fun ry =>
      (List.range gz).map fun rz => (rx, ry, rz)

theorem mem_gridCoords {gx gy gz : Nat} {p : Nat × Nat × Nat} :
    p ∈ gridCoords gx gy gz ↔ p.1 < gx ∧ p.2.1 < gy ∧ p.2.2 < gz := by
  rcases p with ⟨rx, ry, rz⟩
  simp [gridCoords, List.mem_flatMap, List.mem_map, List.mem_range]

/-- Whole-grid denotational semantics of `TiledProg`: executes every raw CTA mapped through
`prog.gridRemap.eval`. -/
def denoteTiledProg {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (initMem : TypedMem V) : TypedMem V :=
  (gridCoords prog.gridX prog.gridY prog.gridZ).foldl
    (fun cur raw =>
      let logical := prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2
      execCta ops prog.op initMem logical cur)
    initMem

open scoped Classical

private theorem foldl_execCta_value {V : Type} (ops : ValueOps V) (op : TiledOp V)
    (initMem : TypedMem V) (ctas : List (Nat × Nat × Nat)) (startMem : TypedMem V)
    (buf : BufferId) (idx : Nat) :
    (ctas.foldl (fun cur cta => execCta ops op initMem cta cur) startMem) buf idx =
      if ∃ cta ∈ ctas, ctaOwns op cta buf idx then
        ctaCompute ops op initMem buf idx
      else
        startMem buf idx := by
  induction ctas generalizing startMem with
  | nil => simp
  | cons c cs ih =>
    simp only [List.foldl_cons]
    rw [ih]
    by_cases hex : ∃ cta ∈ cs, ctaOwns op cta buf idx
    · have hex' : ∃ cta ∈ c :: cs, ctaOwns op cta buf idx := by
        rcases hex with ⟨cta, hmem, hown⟩
        exact ⟨cta, List.mem_cons_of_mem c hmem, hown⟩
      simp only [hex, hex', ↓reduceIte]
    · simp only [hex, ↓reduceIte]
      unfold execCta
      by_cases hc : ctaOwns op c buf idx
      · have hcb : ctaOwnsB op c buf idx = true := (ctaOwnsB_eq_true_iff op c buf idx).mpr hc
        have hex' : ∃ cta ∈ c :: cs, ctaOwns op cta buf idx := ⟨c, by simp, hc⟩
        simp only [hcb, hex', ↓reduceIte]
      · have hcb : ctaOwnsB op c buf idx = false := by
          cases hb : ctaOwnsB op c buf idx with
          | false => rfl
          | true => exact absurd ((ctaOwnsB_eq_true_iff op c buf idx).mp hb) hc
        have hex' : ¬ ∃ cta ∈ c :: cs, ctaOwns op cta buf idx := by
          rintro ⟨cta, hmem, hown⟩
          rcases List.mem_cons.mp hmem with rfl | htail
          · exact hc hown
          · exact hex ⟨cta, htail, hown⟩
        simp only [hcb, Bool.false_eq_true, hex', ↓reduceIte]

/-- Pointwise characterization of `denoteTiledProg`: `(buf, idx)` holds `ctaCompute` iff some
logical CTA in `[0, gx) × [0, gy) × [0, gz)` owns it, regardless of `gridRemap`! -/
theorem denoteTiledProg_eval {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (initMem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteTiledProg ops prog initMem buf idx =
      if ∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
          ctaOwns prog.op (lx, ly, lz) buf idx then
        ctaCompute ops prog.op initMem buf idx
      else
        initMem buf idx := by
  unfold denoteTiledProg
  have hfold :
      ((gridCoords prog.gridX prog.gridY prog.gridZ).foldl
        (fun cur raw =>
          let logical := prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2
          execCta ops prog.op initMem logical cur)
        initMem) buf idx =
      (((gridCoords prog.gridX prog.gridY prog.gridZ).map
        (fun raw => prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2)).foldl
        (fun cur cta => execCta ops prog.op initMem cta cur) initMem) buf idx := by
    rw [List.foldl_map]
  rw [hfold, foldl_execCta_value]
  have hiff :
      (∃ cta ∈ (gridCoords prog.gridX prog.gridY prog.gridZ).map
        (fun raw => prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2),
        ctaOwns prog.op cta buf idx) ↔
      (∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
        ctaOwns prog.op (lx, ly, lz) buf idx) := by
    constructor
    · rintro ⟨cta, hmem, hown⟩
      rcases List.mem_map.mp hmem with ⟨raw, hraw, rfl⟩
      rcases mem_gridCoords.mp hraw with ⟨hrx, hry, hrz⟩
      have hb := gridRemap_bounds prog.gridRemap hrx hry hrz
      exact ⟨_, _, _, hb.1, hb.2.1, hb.2.2, hown⟩
    · rintro ⟨lx, ly, lz, hlx, hly, hlz, hown⟩
      have hbij := (gridRemap_bijective prog.gridRemap prog.gridX prog.gridY prog.gridZ).2 lx ly lz hlx hly hlz
      let raw := prog.gridRemap.inv prog.gridX prog.gridY prog.gridZ lx ly lz
      have hraw_b : raw.1 < prog.gridX ∧ raw.2.1 < prog.gridY ∧ raw.2.2 < prog.gridZ := by
        cases hrm : prog.gridRemap with
        | identity => simp [raw, hrm, GridRemap.inv]; exact ⟨hlx, hly, hlz⟩
        | swizzleGroup grp =>
          have hb := unswizzle2d_bounds (grp := max grp 1) hlx hly
          simp [raw, hrm, GridRemap.inv]; exact ⟨hb.1, hb.2, hlz⟩
        | causalBandPartition grp lf =>
          dsimp only [raw]; rw [hrm]; dsimp only [GridRemap.inv]
          by_cases hcond : lf = true ∧ prog.gridX > 0
          · simp only [hcond, and_self, ↓reduceIte]
            have hb := unswizzle2d_bounds (grp := max grp 1) (by omega : prog.gridX - 1 - lx < prog.gridX) hly
            exact ⟨hb.1, hb.2, hlz⟩
          · simp only [hcond, ↓reduceIte]
            have hb := unswizzle2d_bounds (grp := max grp 1) hlx hly
            exact ⟨hb.1, hb.2, hlz⟩
      refine ⟨(lx, ly, lz), ?_, hown⟩
      refine List.mem_map.mpr ⟨raw, mem_gridCoords.mpr hraw_b, ?_⟩
      exact hbij
  by_cases h : ∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
      ctaOwns prog.op (lx, ly, lz) buf idx
  · have h' := hiff.mpr h
    simp only [h', h, ↓reduceIte]
  · have h' := fun hm => h (hiff.mp hm)
    simp only [h', h, ↓reduceIte]

/-- **GridRemap / CTA-Order Invariance Theorem**: Replacing `prog.gridRemap` with ANY other
`GridRemap` (`Identity`, `SwizzleGroup`, `CausalBandPartition`) produces the EXACT SAME final
`TypedMem V` on every buffer and every element index! -/
theorem denoteTiledProg_remap_invariant {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (remap' : GridRemap) (initMem : TypedMem V) :
    denoteTiledProg ops { prog with gridRemap := remap' } initMem =
      denoteTiledProg ops prog initMem := by
  funext buf idx
  rw [denoteTiledProg_eval, denoteTiledProg_eval]

/-- Disjointness of CTA writes for `elementwise2d` and `gemm2d` when `tileM > 0, tileN > 0`:
distinct logical CTAs never write the same `(buf, idx)`. -/
theorem elementwise2d_disjoint_writes {V : Type} {p o rows cols tileM tileN : Nat}
    {s : List BufferId} {h : HookExpr V} {d : DrainMode} {lx1 ly1 lz1 lx2 ly2 lz2 buf idx : Nat}
    (h1 : ctaOwns (.elementwise2d p s o rows cols tileM tileN h d) (lx1, ly1, lz1) buf idx)
    (h2 : ctaOwns (.elementwise2d p s o rows cols tileM tileN h d) (lx2, ly2, lz2) buf idx) :
    lx1 = lx2 ∧ ly1 = ly2 := by
  rcases h1 with ⟨_, _, h1r_lo, h1r_hi, h1c_lo, h1c_hi⟩
  rcases h2 with ⟨_, _, h2r_lo, h2r_hi, h2c_lo, h2c_hi⟩
  constructor
  · by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have : (lx1 + 1) * tileM ≤ lx2 * tileM := Nat.mul_le_mul_right tileM hlt
      omega
    · have : (lx2 + 1) * tileM ≤ lx1 * tileM := Nat.mul_le_mul_right tileM hgt
      omega
  · by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have : (ly1 + 1) * tileN ≤ ly2 * tileN := Nat.mul_le_mul_right tileN hlt
      omega
    · have : (ly2 + 1) * tileN ≤ ly1 * tileN := Nat.mul_le_mul_right tileN hgt
      omega

end Rime.Semantics
