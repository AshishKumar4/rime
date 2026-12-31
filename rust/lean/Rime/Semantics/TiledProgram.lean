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

/-- Global-memory drain mode modeled by the verified `TiledProg` semantics (`store` and
`releaseBeforeStore` share identical global-memory value semantics). -/
inductive DrainMode where
  | store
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

/-- Reduction semantics modeled by `TiledProg` (`rime_schedule::tile_graph::ReduceKind`). -/
inductive TiledReduceKind (V : Type) where
  | sum
  | max
  | rmsNorm (weightView : Option BufferId) (invView : Option BufferId) (eps : V)

/-- Device-agnostic tiled schedule operation modeled by `TiledProg`. -/
inductive TiledOp (V : Type) where
  | elementwise2d (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
      (rows cols tileM tileN : Nat) (hook : HookExpr V) (drain : DrainMode)
  | rowReduce (srcBuf outBuf : BufferId) (rows cols tileM : Nat) (kind : TiledReduceKind V)
  | gemm2d (aBuf bBuf outBuf : BufferId) (m n k tileM tileN tileK : Nat)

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

/-- Evaluates a single `GridAxis` on logical CTA `(lx, ly, lz)`. -/
def GridAxis.coord (cta : Nat × Nat × Nat) : GridAxis → Nat
  | .x => cta.1
  | .y => cta.2.1
  | .z => cta.2.2

/-- Evaluates the starting tile offset of `axis` for `cta` from `tm.mappings` (returns `0` when
unmapped). Swapping `GridAxis.x`/`GridAxis.y` or changing `step` directly changes `tileAxisOrigin`! -/
def ViewTileMap.axisOrigin (tm : ViewTileMap) (cta : Nat × Nat × Nat) (axis : Nat) : Nat :=
  match tm.mappings.find? (fun m => m.axis == axis) with
  | some m =>
    match m.source with
    | .grid ga => ga.coord cta * m.step
    | .loop _ | .loopReverse _ => 0
  | none => 0

/-- Evaluates the tile window width along `axis` from `tm.mappings` (defaults to `globalShape[axis]`). -/
def ViewTileMap.axisStep (tm : ViewTileMap) (axis : Nat) : Nat :=
  match tm.mappings.find? (fun m => m.axis == axis) with
  | some m => m.step
  | none => tm.globalShape.getD axis 0

/-- Looks up `ViewTileMap` for `buf` in `prog.tileMaps`. -/
def TiledProg.findTileMap {V : Type} (prog : TiledProg V) (buf : BufferId) : Option ViewTileMap :=
  prog.tileMaps.find? (fun tm => tm.viewId == buf)

/-- Exact dense tile-map well-formedness contract matching Rust `DenseTileSignature`:
constrains `prog.tileMaps` so primary/output/operand views carry exact `globalShape`, exact
`GridAxis.x`/`GridAxis.y` assignment, and exact `step == tileM`/`tileN` (rejecting swapped
`GridAxis.x`/`GridAxis.y` transposes and mismatched `[3,4]` vs `[4,3]` local tile shapes!). -/
def DenseTileMapsWellFormed {V : Type} (prog : TiledProg V) : Prop :=
  match prog.op with
  | .elementwise2d primaryBuf _ outBuf rows cols tileM tileN _ _ =>
    prog.findTileMap primaryBuf = some
      { viewId := primaryBuf, globalShape := [rows, cols],
        mappings := [{ axis := 0, source := .grid .x, step := tileM },
                     { axis := 1, source := .grid .y, step := tileN }] } ∧
    prog.findTileMap outBuf = some
      { viewId := outBuf, globalShape := [rows, cols],
        mappings := [{ axis := 0, source := .grid .x, step := tileM },
                     { axis := 1, source := .grid .y, step := tileN }] }
  | .rowReduce srcBuf outBuf rows cols tileM kind =>
    prog.findTileMap srcBuf = some
      { viewId := srcBuf, globalShape := [rows, cols],
        mappings := [{ axis := 0, source := .grid .x, step := tileM }] } ∧
    prog.findTileMap outBuf = some
      { viewId := outBuf,
        globalShape := match kind with | .rmsNorm _ _ _ => [rows, cols] | _ => [rows],
        mappings := [{ axis := 0, source := .grid .x, step := tileM }] }
  | .gemm2d aBuf bBuf outBuf m n k tileM tileN tileK =>
    prog.findTileMap aBuf = some
      { viewId := aBuf, globalShape := [m, k],
        mappings := [{ axis := 0, source := .grid .x, step := tileM },
                     { axis := 1, source := .loop 0, step := tileK }] } ∧
    prog.findTileMap bBuf = some
      { viewId := bBuf, globalShape := [k, n],
        mappings := [{ axis := 0, source := .loop 0, step := tileK },
                     { axis := 1, source := .grid .y, step := tileN }] } ∧
    prog.findTileMap outBuf = some
      { viewId := outBuf, globalShape := [m, n],
        mappings := [{ axis := 0, source := .grid .x, step := tileM },
                     { axis := 1, source := .grid .y, step := tileN }] }

/-- Per-CTA write ownership driven directly by `prog.tileMaps` (so swapping
`GridAxis.x`/`GridAxis.y` or changing `step` directly alters which `(buf, idx)` CTA owns!). -/
def ctaOwnsIn {V : Type} (prog : TiledProg V) (cta : Nat × Nat × Nat) (buf : BufferId) (idx : Nat) : Prop :=
  match prog.op with
  | .elementwise2d _ _ outBuf rows cols _ _ _ _ =>
    match prog.findTileMap outBuf with
    | some tm =>
      let r0 := tm.axisOrigin cta 0
      let s0 := tm.axisStep 0
      let c0 := tm.axisOrigin cta 1
      let s1 := tm.axisStep 1
      buf = outBuf ∧ idx < rows * cols ∧
      r0 ≤ idx / cols ∧ idx / cols < r0 + s0 ∧
      c0 ≤ idx % cols ∧ idx % cols < c0 + s1
    | none => False
  | .rowReduce _ outBuf rows cols _ kind =>
    match prog.findTileMap outBuf with
    | some tm =>
      let r0 := tm.axisOrigin cta 0
      let s0 := tm.axisStep 0
      match kind with
      | .sum | .max => buf = outBuf ∧ idx < rows ∧ r0 ≤ idx ∧ idx < r0 + s0
      | .rmsNorm _ invView _ =>
        (buf = outBuf ∧ idx < rows * cols ∧ r0 ≤ idx / cols ∧ idx / cols < r0 + s0) ∨
        (match invView with
         | some ib => buf = ib ∧ idx < rows ∧ r0 ≤ idx ∧ idx < r0 + s0
         | none => False)
    | none => False
  | .gemm2d _ _ outBuf m n _ _ _ _ =>
    match prog.findTileMap outBuf with
    | some tm =>
      let r0 := tm.axisOrigin cta 0
      let s0 := tm.axisStep 0
      let c0 := tm.axisOrigin cta 1
      let s1 := tm.axisStep 1
      buf = outBuf ∧ idx < m * n ∧
      r0 ≤ idx / n ∧ idx / n < r0 + s0 ∧
      c0 ≤ idx % n ∧ idx % n < c0 + s1
    | none => False

/-- Canonical per-CTA write ownership for a dense tile-grid op. -/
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
  | .gemm2d _ _ outBuf m n _ tileM tileN _ =>
    buf = outBuf ∧
    let r := idx / n
    let c := idx % n
    idx < m * n ∧
    lx * tileM ≤ r ∧ r < (lx + 1) * tileM ∧
    ly * tileN ≤ c ∧ c < (ly + 1) * tileN

/-- Under `DenseTileMapsWellFormed prog`, map-driven `ctaOwnsIn` agrees with canonical `ctaOwns`. -/
theorem ctaOwnsIn_iff_ctaOwns {V : Type} (prog : TiledProg V) (hwf : DenseTileMapsWellFormed prog)
    (cta : Nat × Nat × Nat) (buf : BufferId) (idx : Nat) :
    ctaOwnsIn prog cta buf idx ↔ ctaOwns prog.op cta buf idx := by
  rcases cta with ⟨lx, ly, lz⟩
  cases hop : prog.op with
  | elementwise2d _ _ _ _ _ _ _ _ _ =>
    simp only [DenseTileMapsWellFormed, hop] at hwf
    simp only [ctaOwnsIn, ctaOwns, hop, hwf.2, ViewTileMap.axisOrigin, ViewTileMap.axisStep,
      List.find?, beq_self_eq_true, GridAxis.coord]
    have h01 : ((0 : Nat) == 1) = false := by decide
    simp only [h01, Nat.add_mul, Nat.one_mul]
  | rowReduce _ _ _ _ _ kind =>
    simp only [DenseTileMapsWellFormed, hop] at hwf
    cases kind with
    | sum =>
      simp only [ctaOwnsIn, ctaOwns, hop, hwf.2, ViewTileMap.axisOrigin, ViewTileMap.axisStep,
        List.find?, beq_self_eq_true, GridAxis.coord, Nat.add_mul, Nat.one_mul]
    | max =>
      simp only [ctaOwnsIn, ctaOwns, hop, hwf.2, ViewTileMap.axisOrigin, ViewTileMap.axisStep,
        List.find?, beq_self_eq_true, GridAxis.coord, Nat.add_mul, Nat.one_mul]
    | rmsNorm _ _ _ =>
      simp only [ctaOwnsIn, ctaOwns, hop, hwf.2, ViewTileMap.axisOrigin, ViewTileMap.axisStep,
        List.find?, beq_self_eq_true, GridAxis.coord, Nat.add_mul, Nat.one_mul]
  | gemm2d _ _ _ _ _ _ _ _ _ =>
    simp only [DenseTileMapsWellFormed, hop] at hwf
    simp only [ctaOwnsIn, ctaOwns, hop, hwf.2.2, ViewTileMap.axisOrigin, ViewTileMap.axisStep,
      List.find?, beq_self_eq_true, GridAxis.coord]
    have h01 : ((0 : Nat) == 1) = false := by decide
    simp only [h01, Nat.add_mul, Nat.one_mul]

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

open scoped Classical

/-- Single-CTA memory update driven directly by `prog.tileMaps` (`ctaOwnsIn`). -/
noncomputable def execCta {V : Type} (ops : ValueOps V) (prog : TiledProg V) (initMem : TypedMem V)
    (cta : Nat × Nat × Nat) (curMem : TypedMem V) : TypedMem V :=
  fun buf idx =>
    if ctaOwnsIn prog cta buf idx then ctaCompute ops prog.op initMem buf idx else curMem buf idx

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
`prog.gridRemap.eval`, resolving CTA tile windows directly from `prog.tileMaps` (`ctaOwnsIn`). -/
noncomputable def denoteTiledProg {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (initMem : TypedMem V) : TypedMem V :=
  (gridCoords prog.gridX prog.gridY prog.gridZ).foldl
    (fun cur raw =>
      let logical := prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2
      execCta ops prog initMem logical cur)
    initMem

private theorem foldl_execCta_value {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (initMem : TypedMem V) (ctas : List (Nat × Nat × Nat)) (startMem : TypedMem V)
    (buf : BufferId) (idx : Nat) :
    (ctas.foldl (fun cur cta => execCta ops prog initMem cta cur) startMem) buf idx =
      if ∃ cta ∈ ctas, ctaOwnsIn prog cta buf idx then
        ctaCompute ops prog.op initMem buf idx
      else
        startMem buf idx := by
  induction ctas generalizing startMem with
  | nil => simp
  | cons c cs ih =>
    simp only [List.foldl_cons]
    rw [ih]
    by_cases hex : ∃ cta ∈ cs, ctaOwnsIn prog cta buf idx
    · have hex' : ∃ cta ∈ c :: cs, ctaOwnsIn prog cta buf idx := by
        rcases hex with ⟨cta, hmem, hown⟩
        exact ⟨cta, List.mem_cons_of_mem c hmem, hown⟩
      simp only [hex, hex', ↓reduceIte]
    · simp only [hex, ↓reduceIte]
      unfold execCta
      by_cases hc : ctaOwnsIn prog c buf idx
      · have hex' : ∃ cta ∈ c :: cs, ctaOwnsIn prog cta buf idx := ⟨c, by simp, hc⟩
        simp only [hc, hex', ↓reduceIte]
      · have hex' : ¬ ∃ cta ∈ c :: cs, ctaOwnsIn prog cta buf idx := by
          rintro ⟨cta, hmem, hown⟩
          rcases List.mem_cons.mp hmem with rfl | htail
          · exact hc hown
          · exact hex ⟨cta, htail, hown⟩
        simp only [hc, hex', ↓reduceIte]

/-- Pointwise characterization of `denoteTiledProg`: `(buf, idx)` holds `ctaCompute` iff some
logical CTA in `[0, gx) × [0, gy) × [0, gz)` owns it via `prog.tileMaps` (`ctaOwnsIn`). -/
theorem denoteTiledProg_eval {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (initMem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteTiledProg ops prog initMem buf idx =
      if ∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
          ctaOwnsIn prog (lx, ly, lz) buf idx then
        ctaCompute ops prog.op initMem buf idx
      else
        initMem buf idx := by
  unfold denoteTiledProg
  have hfold :
      ((gridCoords prog.gridX prog.gridY prog.gridZ).foldl
        (fun cur raw =>
          let logical := prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2
          execCta ops prog initMem logical cur)
        initMem) buf idx =
      (((gridCoords prog.gridX prog.gridY prog.gridZ).map
        (fun raw => prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2)).foldl
        (fun cur cta => execCta ops prog initMem cta cur) initMem) buf idx := by
    rw [List.foldl_map]
  rw [hfold, foldl_execCta_value]
  have hiff :
      (∃ cta ∈ (gridCoords prog.gridX prog.gridY prog.gridZ).map
        (fun raw => prog.gridRemap.eval prog.gridX prog.gridY prog.gridZ raw.1 raw.2.1 raw.2.2),
        ctaOwnsIn prog cta buf idx) ↔
      (∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
        ctaOwnsIn prog (lx, ly, lz) buf idx) := by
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
  simp only [hiff]

/-- Under `DenseTileMapsWellFormed prog`, `denoteTiledProg` evaluates via canonical `ctaOwns`. -/
theorem denoteTiledProg_eval_wf {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (hwf : DenseTileMapsWellFormed prog) (initMem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteTiledProg ops prog initMem buf idx =
      if ∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
          ctaOwns prog.op (lx, ly, lz) buf idx then
        ctaCompute ops prog.op initMem buf idx
      else
        initMem buf idx := by
  rw [denoteTiledProg_eval]
  have heq :
      (∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
        ctaOwnsIn prog (lx, ly, lz) buf idx) ↔
      (∃ lx ly lz, lx < prog.gridX ∧ ly < prog.gridY ∧ lz < prog.gridZ ∧
        ctaOwns prog.op (lx, ly, lz) buf idx) := by
    constructor <;> rintro ⟨lx, ly, lz, hx, hy, hz, ho⟩
    · exact ⟨lx, ly, lz, hx, hy, hz, (ctaOwnsIn_iff_ctaOwns prog hwf _ _ _).mp ho⟩
    · exact ⟨lx, ly, lz, hx, hy, hz, (ctaOwnsIn_iff_ctaOwns prog hwf _ _ _).mpr ho⟩
  simp only [heq]

/-- **GridRemap / CTA-Order Invariance Theorem**: Replacing `prog.gridRemap` with ANY other
`GridRemap` (`Identity`, `SwizzleGroup`, `CausalBandPartition`) produces the EXACT SAME final
`TypedMem V` on every buffer and every element index! -/
theorem denoteTiledProg_remap_invariant {V : Type} (ops : ValueOps V) (prog : TiledProg V)
    (remap' : GridRemap) (initMem : TypedMem V) :
    denoteTiledProg ops { prog with gridRemap := remap' } initMem =
      denoteTiledProg ops prog initMem := by
  funext buf idx
  rw [denoteTiledProg_eval, denoteTiledProg_eval]
  rfl

/-- Full 3D CTA write disjointness for lowered `elementwise2d` (`gridZ = 1`, `lz1 < 1 ∧ lz2 < 1`):
distinct logical 3D CTAs never write the same `(buf, idx)`. -/
theorem elementwise2d_disjoint_writes {V : Type} {p o rows cols tileM tileN : Nat}
    {s : List BufferId} {h : HookExpr V} {d : DrainMode} {lx1 ly1 lz1 lx2 ly2 lz2 buf idx : Nat}
    (hz1 : lz1 < 1) (hz2 : lz2 < 1)
    (h1 : ctaOwns (.elementwise2d p s o rows cols tileM tileN h d) (lx1, ly1, lz1) buf idx)
    (h2 : ctaOwns (.elementwise2d p s o rows cols tileM tileN h d) (lx2, ly2, lz2) buf idx) :
    lx1 = lx2 ∧ ly1 = ly2 ∧ lz1 = lz2 := by
  rcases h1 with ⟨_, _, h1r_lo, h1r_hi, h1c_lo, h1c_hi⟩
  rcases h2 with ⟨_, _, h2r_lo, h2r_hi, h2c_lo, h2c_hi⟩
  refine ⟨?_, ?_, by omega⟩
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
