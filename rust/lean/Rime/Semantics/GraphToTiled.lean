import Lean
import NV.Formal.Outcomes
import Rime.Semantics.TiledProgram

/-!
# End-to-end `StableHLO/RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` Equivalence

Proves the complete front semantic link (`StableHLO/RimeGraph -> TiledProgram`) and establishes
the compositional master theorem plugging directly into:
- the `TiledProgram -> NV.PTX` lowering layer (`RefinesTiledToPtx`), and
- `NV.Formal.Outcomes` (`RefinesPtxToSass`, matching `sass_refines_ptx`).

Proved unbounded theorems (zero `sorry`, zero custom axioms — mechanically checked at build time
by the `run_cmd` axiom audit at the bottom of this file):
- `lowerElementwise_correct`: multi-CTA tiled hooked elementwise lowering matches `evalHook` on
  every element `[0, rows * cols)` for ALL shapes (including arbitrary odd tails) and ALL `GridRemap`s.
- `lowerRowReduce_correct`: multi-CTA tiled `Sum`/`Max` row reduction lowering matches `rowReduce`
  for ALL `[rows, cols]` and ALL `GridRemap`s.
- `lowerRmsNorm_correct`: multi-CTA tiled `RmsNorm` lowering matches `rmsNormElem` and `rmsInvElem`
  for ALL `[rows, cols]` and ALL `GridRemap`s.
- `lowerGemm_correct`: multi-CTA tiled-K GEMM lowering matches `dot2dElem` (for ALL `[M, N, K]`
  including odd non-multiple `M`, `N`, `K` tails and ALL `GridRemap`s) under `AddMonoidOps`.
- `end_to_end_pipeline_equivalence`: composes `RefinesGraphToTiled` + `RefinesTiledToPtx` +
  `RefinesPtxToSass` into full `StableHLO/RimeGraph -> NV.SASS` semantic equivalence over global
  byte memory with zero new faults.
-/

namespace Rime.Semantics

open scoped Classical

/-- Ceiling division `ceil(a / b)` for positive tile size `b`. -/
def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

private theorem lt_ceilDiv_mul {a b : Nat} (hb : 0 < b) : a ≤ ceilDiv a b * b := by
  unfold ceilDiv
  have hdm := Nat.div_add_mod (a + b - 1) b
  have hmod : (a + b - 1) % b < b := Nat.mod_lt _ hb
  rw [Nat.mul_comm] at hdm
  omega

private theorem div_lt_ceilDiv {x a b : Nat} (hx : x < a) (hb : 0 < b) : x / b < ceilDiv a b := by
  exact (Nat.div_lt_iff_lt_mul hb).mpr (lt_of_lt_of_le hx (lt_ceilDiv_mul hb))

private theorem mul_div_le_and_lt {x b : Nat} (hb : 0 < b) :
    (x / b) * b ≤ x ∧ x < (x / b + 1) * b := by
  have hdm := Nat.div_add_mod x b
  have hmod : x % b < b := Nat.mod_lt x hb
  rw [Nat.mul_comm] at hdm
  have h1 : (x / b + 1) * b = (x / b) * b + b := by ring
  omega

/-! ## Lowering compilers: `StableHLO/RimeGraph -> TiledProgram` -/

/-- Lowers a 2D hooked elementwise graph (`rows × cols`) into a multi-CTA `TiledProg`. -/
def lowerElementwiseToTiled {V : Type} (name : String) (primaryBuf : BufferId)
    (sideBufs : List BufferId) (outBuf : BufferId)
    (rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap) : TiledProg V :=
  { name
    gridX := ceilDiv rows tileM
    gridY := ceilDiv cols tileN
    gridZ := 1
    gridRemap := remap
    tileMaps :=
      [ { viewId := primaryBuf
          globalShape := [rows, cols]
          mappings :=
            [ { axis := 0, source := .grid .x, step := tileM },
              { axis := 1, source := .grid .y, step := tileN } ] },
        { viewId := outBuf
          globalShape := [rows, cols]
          mappings :=
            [ { axis := 0, source := .grid .x, step := tileM },
              { axis := 1, source := .grid .y, step := tileN } ] } ]
    op := .elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook .store
    outputBuffers := [outBuf] }

/-- Lowers a 2D row reduction (`Sum` or `Max`) into a multi-CTA `TiledProg`. -/
def lowerRowReduceToTiled {V : Type} (name : String) (srcBuf outBuf : BufferId)
    (rows cols tileM : Nat) (isMax : Bool) (remap : GridRemap) : TiledProg V :=
  { name
    gridX := ceilDiv rows tileM
    gridY := 1
    gridZ := 1
    gridRemap := remap
    tileMaps :=
      [ { viewId := srcBuf
          globalShape := [rows, cols]
          mappings := [{ axis := 0, source := .grid .x, step := tileM }] },
        { viewId := outBuf
          globalShape := [rows]
          mappings := [{ axis := 0, source := .grid .x, step := tileM }] } ]
    op := .rowReduce srcBuf outBuf rows cols tileM (if isMax then .max else .sum)
    outputBuffers := [outBuf] }

/-- Lowers 2D `RMSNorm` (with optional weight and `inv_rms`) into a multi-CTA `TiledProg`. -/
def lowerRmsNormToTiled {V : Type} (name : String) (srcBuf outBuf : BufferId)
    (weightView invView : Option BufferId) (rows cols tileM : Nat) (eps : V)
    (remap : GridRemap) : TiledProg V :=
  { name
    gridX := ceilDiv rows tileM
    gridY := 1
    gridZ := 1
    gridRemap := remap
    tileMaps :=
      [ { viewId := srcBuf
          globalShape := [rows, cols]
          mappings := [{ axis := 0, source := .grid .x, step := tileM }] },
        { viewId := outBuf
          globalShape := [rows, cols]
          mappings := [{ axis := 0, source := .grid .x, step := tileM }] } ]
    op := .rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView invView eps)
    outputBuffers := match invView with | none => [outBuf] | some ib => [outBuf, ib] }

/-- Lowers 2D matrix multiplication `C[M, N] = A[M, K] @ B[K, N]` into a multi-CTA tiled-K `TiledProg`. -/
def lowerGemmToTiled {V : Type} (name : String) (aBuf bBuf outBuf : BufferId)
    (m n k tileM tileN tileK : Nat) (remap : GridRemap) : TiledProg V :=
  { name
    gridX := ceilDiv m tileM
    gridY := ceilDiv n tileN
    gridZ := 1
    gridRemap := remap
    tileMaps :=
      [ { viewId := aBuf
          globalShape := [m, k]
          mappings :=
            [ { axis := 0, source := .grid .x, step := tileM },
              { axis := 1, source := .loop 0, step := tileK } ] },
        { viewId := bBuf
          globalShape := [k, n]
          mappings :=
            [ { axis := 0, source := .loop 0, step := tileK },
              { axis := 1, source := .grid .y, step := tileN } ] },
        { viewId := outBuf
          globalShape := [m, n]
          mappings :=
            [ { axis := 0, source := .grid .x, step := tileM },
              { axis := 1, source := .grid .y, step := tileN } ] } ]
    op := .gemm2d aBuf bBuf outBuf m n k tileM tileN tileK
    outputBuffers := [outBuf] }

theorem lowerElementwiseToTiled_wf {V : Type} (name : String) (primaryBuf : BufferId)
    (sideBufs : List BufferId) (outBuf : BufferId) (hdisj : primaryBuf ≠ outBuf)
    (rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap) :
    DenseTileMapsWellFormed
      (lowerElementwiseToTiled name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap) := by
  have hne : (primaryBuf == outBuf) = false := beq_false_of_ne hdisj
  simp [DenseTileMapsWellFormed, lowerElementwiseToTiled, TiledProg.findTileMap, List.find?, hne]

theorem lowerRowReduceToTiled_wf {V : Type} (name : String) (srcBuf outBuf : BufferId)
    (hdisj : srcBuf ≠ outBuf) (rows cols tileM : Nat) (isMax : Bool) (remap : GridRemap) :
    DenseTileMapsWellFormed
      (@lowerRowReduceToTiled V name srcBuf outBuf rows cols tileM isMax remap) := by
  have hne : (srcBuf == outBuf) = false := beq_false_of_ne hdisj
  cases isMax <;>
    simp [DenseTileMapsWellFormed, lowerRowReduceToTiled, TiledProg.findTileMap, List.find?, hne]

theorem lowerRmsNormToTiled_wf {V : Type} (name : String) (srcBuf outBuf : BufferId)
    (hdisj : srcBuf ≠ outBuf) (weightView invView : Option BufferId)
    (rows cols tileM : Nat) (eps : V) (remap : GridRemap) :
    DenseTileMapsWellFormed
      (lowerRmsNormToTiled name srcBuf outBuf weightView invView rows cols tileM eps remap) := by
  have hne : (srcBuf == outBuf) = false := beq_false_of_ne hdisj
  simp [DenseTileMapsWellFormed, lowerRmsNormToTiled, TiledProg.findTileMap, List.find?, hne]

theorem lowerGemmToTiled_wf {V : Type} (name : String) (aBuf bBuf outBuf : BufferId)
    (hab : aBuf ≠ bBuf) (hao : aBuf ≠ outBuf) (hbo : bBuf ≠ outBuf)
    (m n k tileM tileN tileK : Nat) (remap : GridRemap) :
    DenseTileMapsWellFormed
      (@lowerGemmToTiled V name aBuf bBuf outBuf m n k tileM tileN tileK remap) := by
  have h1 : (aBuf == bBuf) = false := beq_false_of_ne hab
  have h2 : (aBuf == outBuf) = false := beq_false_of_ne hao
  have h3 : (bBuf == outBuf) = false := beq_false_of_ne hbo
  simp [DenseTileMapsWellFormed, lowerGemmToTiled, TiledProg.findTileMap, List.find?, h1, h2, h3]

/-! ## Unbounded `RimeGraph -> TiledProgram` Equivalence Theorems -/

/-- **Theorem 1 (`lowerElementwise_correct`)**: Multi-CTA tiled hooked elementwise lowering equals
the graph-level hook denotation on every element `idx < rows * cols`, for ALL shapes (including
arbitrary odd non-multiple tails) and ALL `GridRemap`s, driven through `tileMaps`. -/
theorem lowerElementwise_correct {V : Type} (ops : ValueOps V) (name : String)
    (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
    (hdisj : primaryBuf ≠ outBuf)
    (rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap)
    (hcols : 0 < cols) (htm : 0 < tileM) (htn : 0 < tileN)
    (mem : TypedMem V) (idx : Nat) (hidx : idx < rows * cols) :
    denoteTiledProg ops
      (lowerElementwiseToTiled name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap)
      mem outBuf idx =
    evalHook ops mem primaryBuf sideBufs cols (idx / cols) (idx % cols) hook := by
  rw [denoteTiledProg_eval_wf ops _ (lowerElementwiseToTiled_wf name primaryBuf sideBufs outBuf hdisj rows cols tileM tileN hook remap)]
  have hr : idx / cols < rows := (Nat.div_lt_iff_lt_mul hcols).mpr hidx
  have hc : idx % cols < cols := Nat.mod_lt idx hcols
  have hrm := mul_div_le_and_lt (x := idx / cols) htm
  have hcn := mul_div_le_and_lt (x := idx % cols) htn
  have hex : ∃ lx ly lz,
      lx < ceilDiv rows tileM ∧ ly < ceilDiv cols tileN ∧ lz < 1 ∧
      ctaOwns (.elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook .store)
        (lx, ly, lz) outBuf idx :=
    ⟨(idx / cols) / tileM, (idx % cols) / tileN, 0,
      div_lt_ceilDiv hr htm, div_lt_ceilDiv hc htn, Nat.zero_lt_one,
      ⟨rfl, hidx, hrm.1, hrm.2, hcn.1, hcn.2⟩⟩
  simp only [lowerElementwiseToTiled, hex, ↓reduceIte, ctaCompute]

/-- **Theorem 2 (`lowerRowReduce_correct`)**: Multi-CTA tiled `Sum`/`Max` row reduction lowering
equals `denoteGraph` (`GraphOp.reduceRow`) on every row `r < rows` for ALL shapes and `GridRemap`s. -/
theorem lowerRowReduce_correct {V : Type} (ops : ValueOps V) (name : String)
    (srcBuf outBuf : BufferId) (hdisj : srcBuf ≠ outBuf)
    (rows cols tileM : Nat) (isMax : Bool) (remap : GridRemap)
    (htm : 0 < tileM) (mem : TypedMem V) (r : Nat) (hr : r < rows) :
    denoteTiledProg ops (lowerRowReduceToTiled name srcBuf outBuf rows cols tileM isMax remap)
      mem outBuf r =
    evalGraphOp ops mem (.reduceRow isMax srcBuf cols) r := by
  rw [denoteTiledProg_eval_wf ops _ (lowerRowReduceToTiled_wf (V := V) name srcBuf outBuf hdisj rows cols tileM isMax remap)]
  have hrm := mul_div_le_and_lt (x := r) htm
  cases isMax with
  | false =>
    have hex : ∃ lx ly lz,
        lx < ceilDiv rows tileM ∧ ly < 1 ∧ lz < 1 ∧
        ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.sum : TiledReduceKind V))
          (lx, ly, lz) outBuf r :=
      ⟨r / tileM, 0, 0, div_lt_ceilDiv hr htm, Nat.zero_lt_one, Nat.zero_lt_one,
        ⟨rfl, hr, hrm.1, hrm.2⟩⟩
    simp only [lowerRowReduceToTiled, Bool.false_eq_true, ↓reduceIte, hex, ctaCompute, evalGraphOp]
  | true =>
    have hex : ∃ lx ly lz,
        lx < ceilDiv rows tileM ∧ ly < 1 ∧ lz < 1 ∧
        ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.max : TiledReduceKind V))
          (lx, ly, lz) outBuf r :=
      ⟨r / tileM, 0, 0, div_lt_ceilDiv hr htm, Nat.zero_lt_one, Nat.zero_lt_one,
        ⟨rfl, hr, hrm.1, hrm.2⟩⟩
    simp only [lowerRowReduceToTiled, ↓reduceIte, hex, ctaCompute, evalGraphOp]

/-- **Theorem 3a (`lowerRmsNorm_correct`)**: Multi-CTA tiled `RmsNorm` lowering equals `GraphOp.rmsNorm`
on every output element `idx < rows * cols`. -/
theorem lowerRmsNorm_correct {V : Type} (ops : ValueOps V) (name : String)
    (srcBuf outBuf : BufferId) (hdisj : srcBuf ≠ outBuf)
    (weightView invView : Option BufferId)
    (rows cols tileM : Nat) (eps : V) (remap : GridRemap)
    (hcols : 0 < cols) (htm : 0 < tileM) (mem : TypedMem V) (idx : Nat) (hidx : idx < rows * cols) :
    denoteTiledProg ops
      (lowerRmsNormToTiled name srcBuf outBuf weightView invView rows cols tileM eps remap)
      mem outBuf idx =
    evalGraphOp ops mem (.rmsNorm srcBuf weightView cols eps) idx := by
  rw [denoteTiledProg_eval_wf ops _ (lowerRmsNormToTiled_wf name srcBuf outBuf hdisj weightView invView rows cols tileM eps remap)]
  have hr : idx / cols < rows := (Nat.div_lt_iff_lt_mul hcols).mpr hidx
  have hrm := mul_div_le_and_lt (x := idx / cols) htm
  have hex : ∃ lx ly lz,
      lx < ceilDiv rows tileM ∧ ly < 1 ∧ lz < 1 ∧
      ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView invView eps))
        (lx, ly, lz) outBuf idx :=
    ⟨(idx / cols) / tileM, 0, 0, div_lt_ceilDiv hr htm, Nat.zero_lt_one, Nat.zero_lt_one,
      Or.inl ⟨rfl, hidx, hrm.1, hrm.2⟩⟩
  simp only [lowerRmsNormToTiled, hex, ↓reduceIte, ctaCompute, evalGraphOp, eq_self]

/-- **Theorem 3b (`lowerRmsNorm_inv_correct`)**: When `invView = some ib` (`ib ≠ outBuf`),
multi-CTA tiled `RmsNorm` produces exact `rmsInvElem` on every row `r < rows` of `ib`. -/
theorem lowerRmsNorm_inv_correct {V : Type} (ops : ValueOps V) (name : String)
    (srcBuf outBuf ib : BufferId) (hdisj : srcBuf ≠ outBuf) (hib : ib ≠ outBuf)
    (weightView : Option BufferId) (rows cols tileM : Nat) (eps : V) (remap : GridRemap)
    (htm : 0 < tileM) (mem : TypedMem V) (r : Nat) (hr : r < rows) :
    denoteTiledProg ops
      (lowerRmsNormToTiled name srcBuf outBuf weightView (some ib) rows cols tileM eps remap)
      mem ib r =
    rmsInvElem ops (mem srcBuf) cols eps r := by
  rw [denoteTiledProg_eval_wf ops _ (lowerRmsNormToTiled_wf name srcBuf outBuf hdisj weightView (some ib) rows cols tileM eps remap)]
  have hrm := mul_div_le_and_lt (x := r) htm
  have hex : ∃ lx ly lz,
      lx < ceilDiv rows tileM ∧ ly < 1 ∧ lz < 1 ∧
      ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView (some ib) eps))
        (lx, ly, lz) ib r :=
    ⟨r / tileM, 0, 0, div_lt_ceilDiv hr htm, Nat.zero_lt_one, Nat.zero_lt_one,
      Or.inr ⟨rfl, hr, hrm.1, hrm.2⟩⟩
  simp only [lowerRmsNormToTiled, hex, hib, ↓reduceIte, ctaCompute]

/-- **Theorem 4 (`lowerGemm_correct`)**: Multi-CTA tiled-K GEMM lowering equals `GraphOp.dot2d`
on every element `idx < m * n`, for ALL `[M, N, K]` (including odd non-multiple `M`, `N`, `K`
tails!) and ALL `GridRemap`s, under `AddMonoidOps ops`. -/
theorem lowerGemm_correct {V : Type} {ops : ValueOps V} (hmon : AddMonoidOps ops)
    (name : String) (aBuf bBuf outBuf : BufferId)
    (hab : aBuf ≠ bBuf) (hao : aBuf ≠ outBuf) (hbo : bBuf ≠ outBuf)
    (m n k tileM tileN tileK : Nat) (remap : GridRemap)
    (hn : 0 < n) (htm : 0 < tileM) (htn : 0 < tileN) (htk : 0 < tileK)
    (mem : TypedMem V) (idx : Nat) (hidx : idx < m * n) :
    denoteTiledProg ops (lowerGemmToTiled name aBuf bBuf outBuf m n k tileM tileN tileK remap)
      mem outBuf idx =
    evalGraphOp ops mem (.dot2d aBuf bBuf n k) idx := by
  rw [denoteTiledProg_eval_wf ops _ (lowerGemmToTiled_wf (V := V) name aBuf bBuf outBuf hab hao hbo m n k tileM tileN tileK remap)]
  have hr : idx / n < m := (Nat.div_lt_iff_lt_mul hn).mpr hidx
  have hc : idx % n < n := Nat.mod_lt idx hn
  have hrm := mul_div_le_and_lt (x := idx / n) htm
  have hcn := mul_div_le_and_lt (x := idx % n) htn
  have hex : ∃ lx ly lz,
      lx < ceilDiv m tileM ∧ ly < ceilDiv n tileN ∧ lz < 1 ∧
      ctaOwns (.gemm2d aBuf bBuf outBuf m n k tileM tileN tileK : TiledOp V) (lx, ly, lz) outBuf idx :=
    ⟨(idx / n) / tileM, (idx % n) / tileN, 0,
      div_lt_ceilDiv hr htm, div_lt_ceilDiv hc htn, Nat.zero_lt_one,
      ⟨rfl, hidx, hrm.1, hrm.2, hcn.1, hcn.2⟩⟩
  simp only [lowerGemmToTiled, hex, ↓reduceIte, ctaCompute, evalGraphOp, dot2dElem]
  simpa only [ceilDiv] using sumRange_tiled hmon
    (fun kk => ops.binary .mul (mem aBuf (ravel2 k (idx / n) kk)) (mem bBuf (ravel2 n kk (idx % n))))
    k tileK (ceilDiv k tileK) (lt_ceilDiv_mul htk)

/-! ## Compositional End-to-End Interface (`RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS`) -/

/-- Projects a full `NV.Formal` memory valuation (`NV.Loc → UInt8`, pinned `NV.Formal.Outcomes`)
onto flat global byte memory `GlobalMem` (`a ↦ m ⟨.global, 0, a⟩`). -/
def globalMemOf (m : NV.Loc → UInt8) : GlobalMem :=
  fun a => m ⟨.global, 0, a⟩

/-- Layer 1 refinement (`StableHLO/RimeGraph -> TiledProgram`): on every output buffer `b` and
in-bounds element `idx < outSize b`, `denoteTiledProg` matches `denoteNodes ops g.nodes`. -/
def RefinesGraphToTiled {V : Type} (ops : ValueOps V) (g : RimeGraph V) (tp : TiledProg V)
    (outSize : BufferId → Nat) : Prop :=
  ∀ (mem : TypedMem V) (b : BufferId) (idx : Nat),
    b ∈ g.outputs → idx < outSize b →
    denoteTiledProg ops tp mem b idx = denoteNodes ops g.nodes mem b idx

/-- Concrete Layer 1 witness: multi-CTA tiled hooked elementwise lowering satisfies
`RefinesGraphToTiled` for its single-node `RimeGraph` on every `[rows, cols]` and `GridRemap`. -/
theorem lowerElementwise_refines_graph {V : Type} (ops : ValueOps V) (name : String)
    (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
    (hdisj : primaryBuf ≠ outBuf)
    (rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap)
    (hcols : 0 < cols) (htm : 0 < tileM) (htn : 0 < tileN) :
    RefinesGraphToTiled ops
      ⟨[⟨outBuf, .fusedCustom (primaryBuf :: sideBufs)
          (fun env i => evalHook ops env primaryBuf sideBufs cols (i / cols) (i % cols) hook)⟩],
        [outBuf]⟩
      (lowerElementwiseToTiled name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap)
      (fun _ => rows * cols) := by
  intro mem b idx hb hidx
  rw [List.mem_singleton.mp hb]
  simp only [denoteNodes, List.foldl_cons, List.foldl_nil, stepNode, ↓reduceIte, evalGraphOp]
  exact lowerElementwise_correct ops name primaryBuf sideBufs outBuf hdisj rows cols tileM tileN
    hook remap hcols htm htn mem idx hidx

/-- Concrete Layer 1 witness: multi-CTA tiled `RmsNorm` lowering satisfies `RefinesGraphToTiled`
for its single-node `RimeGraph` on every `[rows, cols]` and `GridRemap`. -/
theorem lowerRmsNorm_refines_graph {V : Type} (ops : ValueOps V) (name : String)
    (srcBuf outBuf : BufferId) (hdisj : srcBuf ≠ outBuf)
    (weightView invView : Option BufferId)
    (rows cols tileM : Nat) (eps : V) (remap : GridRemap)
    (hcols : 0 < cols) (htm : 0 < tileM) :
    RefinesGraphToTiled ops
      ⟨[⟨outBuf, .rmsNorm srcBuf weightView cols eps⟩], [outBuf]⟩
      (lowerRmsNormToTiled name srcBuf outBuf weightView invView rows cols tileM eps remap)
      (fun _ => rows * cols) := by
  intro mem b idx hb hidx
  rw [List.mem_singleton.mp hb]
  simp only [denoteNodes, List.foldl_cons, List.foldl_nil, stepNode, ↓reduceIte]
  exact lowerRmsNorm_correct ops name srcBuf outBuf hdisj weightView invView rows cols tileM eps
    remap hcols htm mem idx hidx

/-- Concrete Layer 1 witness: multi-CTA tiled-K GEMM lowering satisfies `RefinesGraphToTiled`
for its single-node `RimeGraph` on every `[m, n, k]` and every `GridRemap` under `AddMonoidOps`. -/
theorem lowerGemm_refines_graph {V : Type} {ops : ValueOps V} (hmon : AddMonoidOps ops)
    (name : String) (aBuf bBuf outBuf : BufferId)
    (hab : aBuf ≠ bBuf) (hao : aBuf ≠ outBuf) (hbo : bBuf ≠ outBuf)
    (m n k tileM tileN tileK : Nat) (remap : GridRemap)
    (hn : 0 < n) (htm : 0 < tileM) (htn : 0 < tileN) (htk : 0 < tileK) :
    RefinesGraphToTiled ops
      ⟨[⟨outBuf, .dot2d aBuf bBuf n k⟩], [outBuf]⟩
      (lowerGemmToTiled name aBuf bBuf outBuf m n k tileM tileN tileK remap)
      (fun _ => m * n) := by
  intro mem b idx hb hidx
  rw [List.mem_singleton.mp hb]
  simp only [denoteNodes, List.foldl_cons, List.foldl_nil, stepNode, ↓reduceIte]
  exact lowerGemm_correct hmon name aBuf bBuf outBuf hab hao hbo m n k tileM tileN tileK remap
    hn htm htn htk mem idx hidx

/-- Layer 2 refinement (`TiledProgram -> NV.PTX`) directly over pinned `NV.Formal.Outcome`:
on every valid initial global memory `initG`, `ptxOutcomes initG` makes progress (admits at least
one `.done` outcome), never faults or exits `.unsupported`, and every `.done m'` agrees via
`globalMemOf` and `layout` with `denoteTiledProg` on all output buffers. -/
def RefinesTiledToPtx (ops : ValueOps UInt64) (layout : BufferLayout) (tp : TiledProg UInt64)
    (outSize : BufferId → Nat) (validInit : GlobalMem → Prop)
    (ptxOutcomes : GlobalMem → NV.Formal.Outcome → Prop) : Prop :=
  (∀ initG, validInit initG → ∃ m', ptxOutcomes initG (.done m')) ∧
  (∀ initG m', validInit initG → ptxOutcomes initG (.done m') →
    ∀ b idx, b ∈ tp.outputBuffers → idx < outSize b →
      projectWordMem layout (globalMemOf m') b idx =
        denoteTiledProg ops tp (projectWordMem layout initG) b idx) ∧
  (∀ initG msg, validInit initG → ¬ ptxOutcomes initG (.fault msg)) ∧
  (∀ initG msg, validInit initG → ¬ ptxOutcomes initG (.unsupported msg))

/-- Layer 3 refinement (`NV.PTX <-> NV.SASS`) directly over pinned `NV.Formal.Outcome` (matching
`sass_refines_ptx` in `nvgpu-lean`): on valid inputs `sassOutcomes` makes non-vacuous progress
(admits at least one `.done` outcome), every `.done m` agrees on every global byte
`⟨.global, 0, a⟩` with some `.done m'` of `NV.PTX`, and `NV.SASS` introduces neither new faults
nor new unsupported outcomes. -/
def RefinesPtxToSass (validInit : GlobalMem → Prop)
    (ptxOutcomes sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop) : Prop :=
  (∀ initG, validInit initG → ∃ m, sassOutcomes initG (.done m)) ∧
  (∀ initG m, sassOutcomes initG (.done m) →
    ∃ m', ptxOutcomes initG (.done m') ∧ ∀ a, m ⟨.global, 0, a⟩ = m' ⟨.global, 0, a⟩) ∧
  (∀ initG msg, sassOutcomes initG (.fault msg) → ptxOutcomes initG (.fault msg)) ∧
  (∀ initG msg, sassOutcomes initG (.unsupported msg) → ptxOutcomes initG (.unsupported msg))

/-- **Compositional Master Theorem (`end_to_end_pipeline_equivalence`)**:
Composes Layer 1 (`RefinesGraphToTiled`), Layer 2 (`RefinesTiledToPtx`), and Layer 3
(`RefinesPtxToSass`) over pinned `NV.Formal.Outcome`: on every valid initial global memory `initG`,
decoded CUBIN `NV.SASS` makes progress (has a `.done` execution), never faults or leaves the
supported model, and every `.done m` execution agrees on EVERY output buffer element with the
StableHLO/`RimeGraph` denotation `denoteNodes ops g.nodes`! -/
theorem end_to_end_pipeline_equivalence
    (ops : ValueOps UInt64) (layout : BufferLayout)
    (g : RimeGraph UInt64) (tp : TiledProg UInt64)
    (outSize : BufferId → Nat) (validInit : GlobalMem → Prop)
    (ptxOutcomes sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (houts : ∀ b, b ∈ g.outputs → b ∈ tp.outputBuffers)
    (h1 : RefinesGraphToTiled ops g tp outSize)
    (h2 : RefinesTiledToPtx ops layout tp outSize validInit ptxOutcomes)
    (h3 : RefinesPtxToSass validInit ptxOutcomes sassOutcomes) :
    (∀ initG, validInit initG → ∃ m, sassOutcomes initG (.done m)) ∧
    (∀ initG m, validInit initG → sassOutcomes initG (.done m) →
      ∀ b idx, b ∈ g.outputs → idx < outSize b →
        projectWordMem layout (globalMemOf m) b idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) b idx) ∧
    (∀ initG msg, validInit initG → ¬ sassOutcomes initG (.fault msg)) ∧
    (∀ initG msg, validInit initG → ¬ sassOutcomes initG (.unsupported msg)) := by
  refine ⟨h3.1, ?_, ?_, ?_⟩
  · intro initG m hval hsass b idx hb hidx
    rcases h3.2.1 initG m hsass with ⟨m', hptx, hbytes⟩
    rw [projectWordMem_congr layout (m1 := globalMemOf m) (m2 := globalMemOf m') hbytes]
    rw [h2.2.1 initG m' hval hptx b idx (houts b hb) hidx]
    exact h1 (projectWordMem layout initG) b idx hb hidx
  · intro initG msg hval hfault
    exact h2.2.2.1 initG msg hval (h3.2.2.1 initG msg hfault)
  · intro initG msg hval hunsup
    exact h2.2.2.2 initG msg hval (h3.2.2.2 initG msg hunsup)

/-! ## Stage 6 `LoopsTiledLowerer` Bidirectional Semantics (`rime-ptx/src/codegen/loops/tiled.rs`) -/

/-- Lowers a 1D hooked elementwise graph (`[cols]`) into a multi-CTA `TiledProg`
(matching `rime-ptx/src/codegen/loops/tiled.rs::try_lift_elementwise_to_tiled` rank 1). -/
def lowerElementwise1dToTiled {V : Type} (name : String) (primaryBuf : BufferId)
    (sideBufs : List BufferId) (outBuf : BufferId)
    (cols tileN : Nat) (hook : HookExpr V) (remap : GridRemap) : TiledProg V :=
  lowerElementwiseToTiled name primaryBuf sideBufs outBuf 1 cols 1 tileN hook remap

/-- **1D Elementwise Lowering Equivalence**: `lowerElementwise1dToTiled` matches `evalHook` on
every `idx < cols` for all tile widths `tileN > 0` and all `GridRemap`s. -/
theorem lowerElementwise1d_correct {V : Type} (ops : ValueOps V) (name : String)
    (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
    (hdisj : primaryBuf ≠ outBuf)
    (cols tileN : Nat) (hook : HookExpr V) (remap : GridRemap)
    (htn : 0 < tileN) (mem : TypedMem V) (idx : Nat) (hidx : idx < cols) :
    denoteTiledProg ops
      (lowerElementwise1dToTiled name primaryBuf sideBufs outBuf cols tileN hook remap)
      mem outBuf idx =
    evalHook ops mem primaryBuf sideBufs cols 0 idx hook := by
  have hcols : 0 < cols := Nat.lt_of_le_of_lt (Nat.zero_le idx) hidx
  have h1 : idx < 1 * cols := by simpa using hidx
  have hdiv : idx / cols = 0 := Nat.div_eq_of_lt hidx
  have hmod : idx % cols = idx := Nat.mod_eq_of_lt hidx
  have hmain := lowerElementwise_correct ops name primaryBuf sideBufs outBuf hdisj
    1 cols 1 tileN hook remap hcols Nat.zero_lt_one htn mem idx h1
  simpa only [lowerElementwise1dToTiled, hdiv, hmod] using hmain

/-- 3D row-major linearization `(g, r, c) ↦ (g * rows + r) * cols + c`. -/
def ravel3 (rows cols g r c : Nat) : Nat := ravel2 cols (ravel2 rows g r) c

theorem ravel3_lt {groups rows cols g r c : Nat}
    (hg : g < groups) (hr : r < rows) (hc : c < cols) :
    ravel3 rows cols g r c < (groups * rows) * cols :=
  ravel2_lt (ravel2_lt hg hr) hc

theorem unravel2_ravel3 {rows cols g r c : Nat} (hc : c < cols) :
    unravel2 cols (ravel3 rows cols g r c) = (ravel2 rows g r, c) :=
  unravel2_ravel2 hc

/-- Rank-3 side-load indexing modes in Rust `rime-ptx/src/codegen/loops/tiled.rs`:
distinguishes grouped `[groups, rows]` / `[groups, cols]` side loads from shared
ungrouped `[rows]` / `[cols]` side loads at coordinates `(g, r, c)`. -/
inductive SideBroadcast3d where
  | full
  | groupedRow
  | sharedRow
  | groupedCol
  | sharedCol
  | scalar
  deriving DecidableEq, Repr

/-- Exact linear slot read for each rank-3 side-load mode at `(g, r, c)` in `[groups, rows, cols]`. -/
def sideIndex3d (rows cols g r c : Nat) : SideBroadcast3d → Nat
  | .full       => ravel3 rows cols g r c
  | .groupedRow => ravel2 rows g r
  | .sharedRow  => r
  | .groupedCol => ravel2 cols g c
  | .sharedCol  => c
  | .scalar     => 0

/-- Flattening `[groups, rows]` into 2D axis 0 agrees with rank-3 side indexing strictly for
`full`, `groupedRow`, `sharedCol`, and `scalar` modes (and differs from `sharedRow` when `g > 0`,
e.g. at `(g, r, c) = (1, 0, 0)`, `rows = 2`: `sharedRow` reads `0` while `groupedRow` reads `2`). -/
theorem sideIndex3d_flat_subset (rows cols g r c : Nat) :
    sideIndex3d rows cols g r c .full = ravel2 cols (ravel2 rows g r) c ∧
    sideIndex3d rows cols g r c .groupedRow = ravel2 rows g r ∧
    sideIndex3d rows cols g r c .sharedCol = c ∧
    sideIndex3d rows cols g r c .scalar = 0 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- Lowers a flat batched 3D hooked elementwise graph (`[groups, rows, cols]` whose side loads
belong to the flat-2D-compatible subset: `full`, `groupedRow` `[groups, rows]`, `sharedCol` `[cols]`,
or `scalar` — excluding ungrouped `sharedRow` `[rows]` and `groupedCol` `[groups, cols]`) into a
multi-CTA 2D `TiledProg` by flattening `[groups, rows]` along axis 0. -/
def lowerElementwise3dToTiled {V : Type} (name : String) (primaryBuf : BufferId)
    (sideBufs : List BufferId) (outBuf : BufferId)
    (groups rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap) : TiledProg V :=
  lowerElementwiseToTiled name primaryBuf sideBufs outBuf (groups * rows) cols tileM tileN hook remap

/-- **Flat-Subset 3D Batched Elementwise Lowering Equivalence**: `lowerElementwise3dToTiled`
matches `evalHook` over flattened row index `ravel2 rows g r` and column `c` at every
`(g, r, c) ∈ [0, groups) × [0, rows) × [0, cols)` for ALL tile sizes and ALL `GridRemap`s
(covering grouped-row / shared-col / full / scalar side loads; ungrouped `[rows]` / `[groups, cols]`
rank-3 sides require separate `(g, r, c)` indexing as captured by `sideIndex3d`). -/
theorem lowerElementwise3d_correct {V : Type} (ops : ValueOps V) (name : String)
    (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
    (hdisj : primaryBuf ≠ outBuf)
    (groups rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap)
    (htm : 0 < tileM) (htn : 0 < tileN) (mem : TypedMem V)
    (g r c : Nat) (hg : g < groups) (hr : r < rows) (hc : c < cols) :
    denoteTiledProg ops
      (lowerElementwise3dToTiled name primaryBuf sideBufs outBuf groups rows cols tileM tileN hook remap)
      mem outBuf (ravel3 rows cols g r c) =
    evalHook ops mem primaryBuf sideBufs cols (ravel2 rows g r) c hook := by
  have hcols : 0 < cols := Nat.lt_of_le_of_lt (Nat.zero_le c) hc
  have hlt := ravel3_lt hg hr hc
  have hun := unravel2_ravel3 (rows := rows) (g := g) (r := r) hc
  have hdiv : ravel3 rows cols g r c / cols = ravel2 rows g r := congrArg Prod.fst hun
  have hmod : ravel3 rows cols g r c % cols = c := congrArg Prod.snd hun
  have hmain := lowerElementwise_correct ops name primaryBuf sideBufs outBuf hdisj
    (groups * rows) cols tileM tileN hook remap hcols htm htn mem (ravel3 rows cols g r c) hlt
  simpa only [lowerElementwise3dToTiled, hdiv, hmod] using hmain

/-- Stage 6 `rime_ptx::codegen::loops::Loops` op lowered bidirectionally through
`LoopsTiledLowerer` (`rime-ptx/src/codegen/loops/tiled.rs`). -/
inductive LoopsOp (V : Type) where
  | elementwise2d (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
      (rows cols : Nat) (hook : HookExpr V)
  | rowReduce (srcBuf outBuf : BufferId) (rows cols : Nat) (kind : TiledReduceKind V)

/-- Complete Stage 6 `Loops` program lifted from / lowered into `TiledProg`. -/
structure LoopsProg (V : Type) where
  name : String
  op : LoopsOp V
  outputBuffers : List BufferId

/-- Buffer-disjointness and positive-column contract matching `loops/tiled.rs` validation. -/
def LoopsOp.Disjoint {V : Type} : LoopsOp V → Prop
  | .elementwise2d primaryBuf _ outBuf _ cols _ => primaryBuf ≠ outBuf ∧ 0 < cols
  | .rowReduce srcBuf outBuf _ cols kind =>
    srcBuf ≠ outBuf ∧
    match kind with
    | .sum | .max => True
    | .rmsNorm _ invView _ => 0 < cols ∧ invView ≠ some outBuf

/-- Denotational memory semantics of Stage 6 `LoopsProg`: computes every in-bounds output element
via `evalHook`/`rowReduce`/`rmsNormElem`/`rmsInvElem` and leaves all non-output locations untouched. -/
noncomputable def denoteLoops {V : Type} (ops : ValueOps V) (lp : LoopsProg V)
    (mem : TypedMem V) : TypedMem V :=
  fun buf idx =>
    match lp.op with
    | .elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
      if buf = outBuf ∧ idx < rows * cols then
        evalHook ops mem primaryBuf sideBufs cols (idx / cols) (idx % cols) hook
      else
        mem buf idx
    | .rowReduce srcBuf outBuf rows cols kind =>
      match kind with
      | .sum =>
        if buf = outBuf ∧ idx < rows then rowReduce ops false (mem srcBuf) cols idx else mem buf idx
      | .max =>
        if buf = outBuf ∧ idx < rows then rowReduce ops true (mem srcBuf) cols idx else mem buf idx
      | .rmsNorm weightView invView eps =>
        if buf = outBuf ∧ idx < rows * cols then
          rmsNormElem ops (mem srcBuf) (weightView.map mem) cols eps (idx / cols) (idx % cols)
        else if match invView with | some ib => buf = ib ∧ idx < rows | none => False then
          rmsInvElem ops (mem srcBuf) cols eps idx
        else
          mem buf idx

/-- Canonical output buffer list of a `LoopsOp` matching `TiledProgram` output buffers. -/
def LoopsOp.canonicalOutputs {V : Type} : LoopsOp V → List BufferId
  | .elementwise2d _ _ outBuf _ _ _ => [outBuf]
  | .rowReduce _ outBuf _ _ .sum => [outBuf]
  | .rowReduce _ outBuf _ _ .max => [outBuf]
  | .rowReduce _ outBuf _ _ (.rmsNorm _ none _) => [outBuf]
  | .rowReduce _ outBuf _ _ (.rmsNorm _ (some ib) _) => [outBuf, ib]

/-- Forward-lift eligibility matching Rust `loops/tiled.rs:638-674` (`loops_to_tiled_program`):
lifts single-output elementwise and `Sum`/`Max` row reductions whose `outputBuffers` match
`[outBuf]` exactly, while multi-output `RMSNorm` (including `inv` output) flows strictly in the
lowering direction (`tiledToLoops`). -/
def LoopsOp.Liftable {V : Type} : LoopsOp V → Prop
  | .elementwise2d _ _ _ _ _ _ => True
  | .rowReduce _ _ _ _ .sum => True
  | .rowReduce _ _ _ _ .max => True
  | .rowReduce _ _ _ _ (.rmsNorm _ _ _) => False

/-- Program-level forward-lift eligibility requiring BOTH liftable op and exact canonical
single-output buffer list (`lp.outputBuffers = lp.op.canonicalOutputs`, matching `loops/tiled.rs:653`). -/
def LoopsProg.Liftable {V : Type} (lp : LoopsProg V) : Prop :=
  lp.op.Liftable ∧ lp.outputBuffers = lp.op.canonicalOutputs

/-- Lean 4 model of `rime-ptx/src/codegen/loops/tiled.rs::tiled_program_to_loops`: lowers
eligible GMEM elementwise and row-reduction (including `RMSNorm` + optional `inv` output)
`TiledProg`s onto `LoopsProg`, returning `none` for MMA/staged schedules (`.gemm2d`) delegated
to `lower_tiled_schedule`. -/
def tiledToLoops {V : Type} (tp : TiledProg V) : Option (LoopsProg V) :=
  match tp.op with
  | .elementwise2d primaryBuf sideBufs outBuf rows cols _ _ hook _ =>
    some ⟨tp.name, .elementwise2d primaryBuf sideBufs outBuf rows cols hook, tp.outputBuffers⟩
  | .rowReduce srcBuf outBuf rows cols _ kind =>
    some ⟨tp.name, .rowReduce srcBuf outBuf rows cols kind, tp.outputBuffers⟩
  | .gemm2d _ _ _ _ _ _ _ _ _ => none

/-- Lean 4 model of `rime-ptx/src/codegen/loops/tiled.rs::loops_to_tiled_program`: lifts
single-output elementwise and `Sum`/`Max` `LoopsProg`s (requiring `lp.outputBuffers = [outBuf]`)
into exact-grid multi-CTA `TiledProg`s, returning `none` for `RMSNorm` or extra outputs. -/
def loopsToTiled {V : Type} (lp : LoopsProg V) (tileM tileN : Nat) (remap : GridRemap) :
    Option (TiledProg V) :=
  match lp.op with
  | .elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
    if lp.outputBuffers == [outBuf] then
      some (lowerElementwiseToTiled lp.name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap)
    else none
  | .rowReduce srcBuf outBuf rows cols .sum =>
    if lp.outputBuffers == [outBuf] then
      some (lowerRowReduceToTiled lp.name srcBuf outBuf rows cols tileM false remap)
    else none
  | .rowReduce srcBuf outBuf rows cols .max =>
    if lp.outputBuffers == [outBuf] then
      some (lowerRowReduceToTiled lp.name srcBuf outBuf rows cols tileM true remap)
    else none
  | .rowReduce _ _ _ _ (.rmsNorm _ _ _) => none

/-- Exact grid contract matching Rust `loops/tiled.rs:756-774`: positive tile sizes, exact
`ceilDiv` launch extents on active grid axes, `= 1` on unused axes (`gridZ = 1`, and `gridY = 1`
for row reductions), and distinct source/output buffers. -/
def GridCoversTiledOp {V : Type} (tp : TiledProg V) : Prop :=
  tp.gridZ = 1 ∧
  match tp.op with
  | .elementwise2d primaryBuf _ outBuf rows cols tileM tileN _ _ =>
    primaryBuf ≠ outBuf ∧ 0 < cols ∧ 0 < tileM ∧ 0 < tileN ∧
    tp.gridX = ceilDiv rows tileM ∧ tp.gridY = ceilDiv cols tileN
  | .rowReduce srcBuf outBuf rows cols tileM kind =>
    srcBuf ≠ outBuf ∧ 0 < tileM ∧ tp.gridY = 1 ∧ tp.gridX = ceilDiv rows tileM ∧
    match kind with
    | .sum | .max => True
    | .rmsNorm _ invView _ => 0 < cols ∧ invView ≠ some outBuf
  | .gemm2d _ _ _ _ _ _ _ _ _ => False

/-- `loopsToTiled` succeeds iff `lp.Liftable` (both liftable op and exact canonical single-output
buffer list `[outBuf]`, matching `loops/tiled.rs:638-674`). -/
theorem loopsToTiled_isSome_iff {V : Type} (lp : LoopsProg V) (tileM tileN : Nat)
    (remap : GridRemap) :
    (loopsToTiled lp tileM tileN remap).isSome = true ↔ lp.Liftable := by
  cases hop : lp.op with
  | elementwise2d _ _ outBuf _ _ _ =>
    simp only [loopsToTiled, LoopsProg.Liftable, LoopsOp.Liftable, LoopsOp.canonicalOutputs, hop]
    by_cases h : lp.outputBuffers = [outBuf] <;> simp [h]
  | rowReduce _ outBuf _ _ kind =>
    cases kind with
    | sum =>
      simp only [loopsToTiled, LoopsProg.Liftable, LoopsOp.Liftable, LoopsOp.canonicalOutputs, hop]
      by_cases h : lp.outputBuffers = [outBuf] <;> simp [h]
    | max =>
      simp only [loopsToTiled, LoopsProg.Liftable, LoopsOp.Liftable, LoopsOp.canonicalOutputs, hop]
      by_cases h : lp.outputBuffers = [outBuf] <;> simp [h]
    | rmsNorm _ _ _ =>
      simp [loopsToTiled, LoopsProg.Liftable, LoopsOp.Liftable, hop]

/-- **Full Program Round-Trip Theorem**: lifting any eligible `LoopsProg` via `loopsToTiled` and
re-lowering via `tiledToLoops` recovers the EXACT `LoopsProg` (`name`, `op`, and `outputBuffers`). -/
theorem tiledToLoops_loopsToTiled {V : Type} {lp : LoopsProg V} {tp : TiledProg V}
    {tileM tileN : Nat} {remap : GridRemap}
    (hlift : loopsToTiled lp tileM tileN remap = some tp) :
    tiledToLoops tp = some lp := by
  cases lp with
  | mk name op outBufs =>
    cases op with
    | elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
      simp only [loopsToTiled] at hlift
      split at hlift
      · rename_i hout
        simp only [beq_iff_eq] at hout
        simp only [Option.some.injEq] at hlift
        subst hlift; subst hout
        simp [lowerElementwiseToTiled, tiledToLoops]
      · cases hlift
    | rowReduce srcBuf outBuf rows cols kind =>
      cases kind with
      | sum =>
        simp only [loopsToTiled] at hlift
        split at hlift
        · rename_i hout
          simp only [beq_iff_eq] at hout
          simp only [Option.some.injEq] at hlift
          subst hlift; subst hout
          simp [lowerRowReduceToTiled, tiledToLoops]
        · cases hlift
      | max =>
        simp only [loopsToTiled] at hlift
        split at hlift
        · rename_i hout
          simp only [beq_iff_eq] at hout
          simp only [Option.some.injEq] at hlift
          subst hlift; subst hout
          simp [lowerRowReduceToTiled, tiledToLoops]
        · cases hlift
      | rmsNorm _ _ _ =>
        simp [loopsToTiled] at hlift

/-- Lifting any buffer-disjoint eligible `LoopsProg` via `loopsToTiled` satisfies `DenseTileMapsWellFormed`. -/
theorem loopsToTiled_wf {V : Type} {lp : LoopsProg V} {tp : TiledProg V}
    (hdisj : lp.op.Disjoint) {tileM tileN : Nat} {remap : GridRemap}
    (hlift : loopsToTiled lp tileM tileN remap = some tp) :
    DenseTileMapsWellFormed tp := by
  cases hop : lp.op with
  | elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    simp only [loopsToTiled, hop] at hlift
    split at hlift
    · simp only [Option.some.injEq] at hlift
      subst hlift
      exact lowerElementwiseToTiled_wf lp.name primaryBuf sideBufs outBuf hdisj.1 rows cols tileM tileN hook remap
    · cases hlift
  | rowReduce srcBuf outBuf rows cols kind =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    cases kind with
    | sum =>
      simp only [loopsToTiled, hop] at hlift
      split at hlift
      · simp only [Option.some.injEq] at hlift
        subst hlift
        exact lowerRowReduceToTiled_wf (V := V) lp.name srcBuf outBuf hdisj.1 rows cols tileM false remap
      · cases hlift
    | max =>
      simp only [loopsToTiled, hop] at hlift
      split at hlift
      · simp only [Option.some.injEq] at hlift
        subst hlift
        exact lowerRowReduceToTiled_wf (V := V) lp.name srcBuf outBuf hdisj.1 rows cols tileM true remap
      · cases hlift
    | rmsNorm _ _ _ =>
      simp [loopsToTiled, hop] at hlift

/-- Lifting any buffer-disjoint eligible `LoopsProg` with positive tile sizes satisfies the exact
`ceilDiv` `GridCoversTiledOp` contract. -/
theorem loopsToTiled_covers {V : Type} {lp : LoopsProg V} {tp : TiledProg V}
    (hdisj : lp.op.Disjoint) {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN)
    {remap : GridRemap} (hlift : loopsToTiled lp tileM tileN remap = some tp) :
    GridCoversTiledOp tp := by
  cases hop : lp.op with
  | elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    simp only [loopsToTiled, hop] at hlift
    split at hlift
    · simp only [Option.some.injEq] at hlift
      subst hlift
      simp only [GridCoversTiledOp, lowerElementwiseToTiled]
      exact ⟨rfl, hdisj.1, hdisj.2, htm, htn, rfl, rfl⟩
    · cases hlift
  | rowReduce srcBuf outBuf rows cols kind =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    cases kind with
    | sum =>
      simp only [loopsToTiled, hop] at hlift
      split at hlift
      · simp only [Option.some.injEq] at hlift
        subst hlift
        simp only [GridCoversTiledOp, lowerRowReduceToTiled]
        exact ⟨rfl, hdisj.1, htm, rfl, rfl, trivial⟩
      · cases hlift
    | max =>
      simp only [loopsToTiled, hop] at hlift
      split at hlift
      · simp only [Option.some.injEq] at hlift
        subst hlift
        simp only [GridCoversTiledOp, lowerRowReduceToTiled]
        exact ⟨rfl, hdisj.1, htm, rfl, rfl, trivial⟩
      · cases hlift
    | rmsNorm _ _ _ =>
      simp [loopsToTiled, hop] at hlift

/-- **Unbounded `LoopsTiledLowerer` Lowering Equivalence (`tiledToLoops_sound`)**:
Whenever `tiledToLoops tp = some lp` on a well-formed exact-grid `TiledProg tp` (including
elementwise, `Sum`/`Max`, and `RMSNorm` with optional `inv` output), the lowered Stage 6
`LoopsProg` produces the EXACT SAME `TypedMem V` on EVERY `(buf, idx)` for ALL shapes and `GridRemap`s. -/
theorem tiledToLoops_sound {V : Type} (ops : ValueOps V) {tp : TiledProg V} {lp : LoopsProg V}
    (hwf : DenseTileMapsWellFormed tp) (hcov : GridCoversTiledOp tp)
    (hlp : tiledToLoops tp = some lp) (mem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteLoops ops lp mem buf idx = denoteTiledProg ops tp mem buf idx := by
  rw [denoteTiledProg_eval_wf ops tp hwf mem buf idx]
  rcases hcov with ⟨hgz_eq, hcov_op⟩
  have hgz : 0 < tp.gridZ := by omega
  cases hop : tp.op with
  | elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook drain =>
    simp only [tiledToLoops, hop, Option.some.injEq] at hlp
    subst hlp
    simp only [hop] at hcov_op
    rcases hcov_op with ⟨_, hcols, htm, htn, hgx_eq, hgy_eq⟩
    by_cases h : buf = outBuf ∧ idx < rows * cols
    · rcases h with ⟨rfl, hidx⟩
      have hr : idx / cols < rows := (Nat.div_lt_iff_lt_mul hcols).mpr hidx
      have hc : idx % cols < cols := Nat.mod_lt idx hcols
      have hrm := mul_div_le_and_lt (x := idx / cols) htm
      have hcn := mul_div_le_and_lt (x := idx % cols) htn
      have hex : ∃ lx ly lz,
          lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
          ctaOwns (.elementwise2d primaryBuf sideBufs buf rows cols tileM tileN hook drain)
            (lx, ly, lz) buf idx :=
        ⟨(idx / cols) / tileM, (idx % cols) / tileN, 0,
          hgx_eq ▸ div_lt_ceilDiv hr htm,
          hgy_eq ▸ div_lt_ceilDiv hc htn, hgz,
          ⟨rfl, hidx, hrm.1, hrm.2, hcn.1, hcn.2⟩⟩
      simp only [denoteLoops, hidx, and_self, hex, ↓reduceIte, ctaCompute]
    · have hnex : ¬ ∃ lx ly lz,
          lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
          ctaOwns (.elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook drain)
            (lx, ly, lz) buf idx := by
        rintro ⟨_, _, _, _, _, _, hbuf, hidx, _⟩
        exact h ⟨hbuf, hidx⟩
      simp only [denoteLoops, h, hnex, ↓reduceIte]
  | rowReduce srcBuf outBuf rows cols tileM kind =>
    simp only [tiledToLoops, hop, Option.some.injEq] at hlp
    subst hlp
    simp only [hop] at hcov_op
    rcases hcov_op with ⟨_, htm, hgy_eq, hgx_eq, hkind⟩
    have hgy : 0 < tp.gridY := by omega
    cases kind with
    | sum =>
      by_cases h : buf = outBuf ∧ idx < rows
      · rcases h with ⟨rfl, hr⟩
        have hrm := mul_div_le_and_lt (x := idx) htm
        have hex : ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf buf rows cols tileM (.sum : TiledReduceKind V))
              (lx, ly, lz) buf idx :=
          ⟨idx / tileM, 0, 0, hgx_eq ▸ div_lt_ceilDiv hr htm, hgy, hgz,
            ⟨rfl, hr, hrm.1, hrm.2⟩⟩
        simp only [denoteLoops, hr, and_self, hex, ↓reduceIte, ctaCompute]
      · have hnex : ¬ ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.sum : TiledReduceKind V))
              (lx, ly, lz) buf idx := by
          rintro ⟨_, _, _, _, _, _, hbuf, hr, _⟩
          exact h ⟨hbuf, hr⟩
        simp only [denoteLoops, h, hnex, ↓reduceIte]
    | max =>
      by_cases h : buf = outBuf ∧ idx < rows
      · rcases h with ⟨rfl, hr⟩
        have hrm := mul_div_le_and_lt (x := idx) htm
        have hex : ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf buf rows cols tileM (.max : TiledReduceKind V))
              (lx, ly, lz) buf idx :=
          ⟨idx / tileM, 0, 0, hgx_eq ▸ div_lt_ceilDiv hr htm, hgy, hgz,
            ⟨rfl, hr, hrm.1, hrm.2⟩⟩
        simp only [denoteLoops, hr, and_self, hex, ↓reduceIte, ctaCompute]
      · have hnex : ¬ ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.max : TiledReduceKind V))
              (lx, ly, lz) buf idx := by
          rintro ⟨_, _, _, _, _, _, hbuf, hr, _⟩
          exact h ⟨hbuf, hr⟩
        simp only [denoteLoops, h, hnex, ↓reduceIte]
    | rmsNorm weightView invView eps =>
      rcases hkind with ⟨hcols, hinv_ne⟩
      by_cases h1 : buf = outBuf ∧ idx < rows * cols
      · rcases h1 with ⟨rfl, hidx⟩
        have hr : idx / cols < rows := (Nat.div_lt_iff_lt_mul hcols).mpr hidx
        have hrm := mul_div_le_and_lt (x := idx / cols) htm
        have hex : ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf buf rows cols tileM (.rmsNorm weightView invView eps))
              (lx, ly, lz) buf idx :=
          ⟨(idx / cols) / tileM, 0, 0, hgx_eq ▸ div_lt_ceilDiv hr htm, hgy, hgz,
            Or.inl ⟨rfl, hidx, hrm.1, hrm.2⟩⟩
        simp only [denoteLoops, hidx, and_self, hex, ↓reduceIte, ctaCompute]
      · cases invView with
        | none =>
          have hnex : ¬ ∃ lx ly lz,
              lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
              ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView none eps))
                (lx, ly, lz) buf idx := by
            rintro ⟨_, _, _, _, _, _, ho⟩
            rcases ho with ⟨hbuf, hidx, _⟩ | hfalse
            · exact h1 ⟨hbuf, hidx⟩
            · exact hfalse
          simp only [denoteLoops, h1, hnex, ↓reduceIte]
        | some ib =>
          have hib_ne : ib ≠ outBuf := fun heq => hinv_ne (congrArg some heq)
          by_cases h2 : buf = ib ∧ idx < rows
          · rcases h2 with ⟨hbuf_eq, hr⟩
            subst hbuf_eq
            have hrm := mul_div_le_and_lt (x := idx) htm
            have hex : ∃ lx ly lz,
                lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
                ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView (some buf) eps))
                  (lx, ly, lz) buf idx :=
              ⟨idx / tileM, 0, 0, hgx_eq ▸ div_lt_ceilDiv hr htm, hgy, hgz,
                Or.inr ⟨rfl, hr, hrm.1, hrm.2⟩⟩
            simp only [denoteLoops, hr, and_self, hex, hib_ne, false_and, ↓reduceIte, ctaCompute]
          · have hnex : ¬ ∃ lx ly lz,
                lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
                ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView (some ib) eps))
                  (lx, ly, lz) buf idx := by
              rintro ⟨_, _, _, _, _, _, ho⟩
              rcases ho with ⟨hbuf, hidx, _⟩ | ⟨hbuf, hr, _⟩
              · exact h1 ⟨hbuf, hidx⟩
              · exact h2 ⟨hbuf, hr⟩
            simp only [denoteLoops, h1, h2, hnex, ↓reduceIte]
  | gemm2d _ _ _ _ _ _ _ _ _ =>
    simp only [tiledToLoops, hop] at hlp
    cases hlp

/-- **Forward Lift Full-Memory Equivalence**: whenever an eligible buffer-disjoint `LoopsProg`
lifts via `loopsToTiled lp tileM tileN remap = some tp`, `tp` preserves `denoteLoops` identically
on EVERY `(buf, idx)` for ALL positive tile sizes and ALL `GridRemap`s. -/
theorem loopsToTiled_denote_eq {V : Type} (ops : ValueOps V) {lp : LoopsProg V} {tp : TiledProg V}
    (hdisj : lp.op.Disjoint) {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN)
    {remap : GridRemap} (hlift : loopsToTiled lp tileM tileN remap = some tp)
    (mem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteTiledProg ops tp mem buf idx = denoteLoops ops lp mem buf idx := by
  have hwf := loopsToTiled_wf hdisj hlift
  have hcov := loopsToTiled_covers hdisj htm htn hlift
  have hrt := tiledToLoops_loopsToTiled hlift
  exact (tiledToLoops_sound ops hwf hcov hrt mem buf idx).symm

/-- Stage 6 `RimeGraph -> Loops` front refinement contract. -/
def RefinesGraphToLoops {V : Type} (ops : ValueOps V) (g : RimeGraph V) (lp : LoopsProg V)
    (outSize : BufferId → Nat) : Prop :=
  ∀ (mem : TypedMem V) (b : BufferId) (idx : Nat),
    b ∈ g.outputs → idx < outSize b →
    denoteLoops ops lp mem b idx = denoteNodes ops g.nodes mem b idx

/-- Any `RimeGraph -> LoopsProg` lowering lifted via `loopsToTiled` satisfies `RefinesGraphToTiled`. -/
theorem loopsTiledLowerer_refines_graph {V : Type} (ops : ValueOps V)
    (g : RimeGraph V) {lp : LoopsProg V} {tp : TiledProg V} (outSize : BufferId → Nat)
    (hdisj : lp.op.Disjoint) {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN)
    {remap : GridRemap} (hlift : loopsToTiled lp tileM tileN remap = some tp)
    (hl : RefinesGraphToLoops ops g lp outSize) :
    RefinesGraphToTiled ops g tp outSize := by
  intro mem b idx hb hidx
  rw [loopsToTiled_denote_eq ops hdisj htm htn hlift mem b idx]
  exact hl mem b idx hb hidx

/-- **Parametric Pipeline Composition (`LoopsTiledLowerer`)**: composes three layer-refinement
hypotheses — `h1 : RefinesGraphToLoops` (front `RimeGraph -> Loops`), `h2 : RefinesTiledToPtx`
(`TiledToPtx.lean`), and `h3 : RefinesPtxToSass` (`NV.Formal.Outcome`) — across a lifted
`loopsToTiled lp tileM tileN remap = some tp` into end-to-end `RimeGraph -> NV.SASS` equivalence.
Concrete Rust-lowering witnesses (`h1`/`h2`/`h3`) are discharged separately per emitted kernel. -/
theorem loopsTiledLowerer_end_to_end_equivalence
    (ops : ValueOps UInt64) (layout : BufferLayout)
    (g : RimeGraph UInt64) {lp : LoopsProg UInt64} {tp : TiledProg UInt64}
    (outSize : BufferId → Nat) (validInit : GlobalMem → Prop)
    {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN) {remap : GridRemap}
    (hdisj : lp.op.Disjoint)
    (hlift : loopsToTiled lp tileM tileN remap = some tp)
    (ptxOutcomes sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (houts : ∀ b, b ∈ g.outputs → b ∈ tp.outputBuffers)
    (h1 : RefinesGraphToLoops ops g lp outSize)
    (h2 : RefinesTiledToPtx ops layout tp outSize validInit ptxOutcomes)
    (h3 : RefinesPtxToSass validInit ptxOutcomes sassOutcomes) :
    (∀ initG, validInit initG → ∃ m, sassOutcomes initG (.done m)) ∧
    (∀ initG m, validInit initG → sassOutcomes initG (.done m) →
      ∀ b idx, b ∈ g.outputs → idx < outSize b →
        projectWordMem layout (globalMemOf m) b idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) b idx) ∧
    (∀ initG msg, validInit initG → ¬ sassOutcomes initG (.fault msg)) ∧
    (∀ initG msg, validInit initG → ¬ sassOutcomes initG (.unsupported msg)) :=
  end_to_end_pipeline_equivalence ops layout g tp outSize
    validInit ptxOutcomes sassOutcomes houts
    (loopsTiledLowerer_refines_graph ops g outSize hdisj htm htn hlift h1) h2 h3

/-! ## Mechanical Zero-Axiom Audit (runs at `lake build Rime` time) -/

section AxiomAudit
open Lean

private def semanticsAuditTheorems : List Name :=
  [ ``Rime.Semantics.gridRemap_bijective,
    ``Rime.Semantics.fusion_preserves_denotation,
    ``Rime.Semantics.partition_milp_contraction_sound,
    ``Rime.Semantics.ctaOwnsIn_iff_ctaOwns,
    ``Rime.Semantics.denoteTiledProg_remap_invariant,
    ``Rime.Semantics.elementwise2d_disjoint_writes,
    ``Rime.Semantics.lowerElementwiseToTiled_wf,
    ``Rime.Semantics.lowerRowReduceToTiled_wf,
    ``Rime.Semantics.lowerRmsNormToTiled_wf,
    ``Rime.Semantics.lowerGemmToTiled_wf,
    ``Rime.Semantics.lowerElementwise_correct,
    ``Rime.Semantics.lowerRowReduce_correct,
    ``Rime.Semantics.lowerRmsNorm_correct,
    ``Rime.Semantics.lowerRmsNorm_inv_correct,
    ``Rime.Semantics.lowerGemm_correct,
    ``Rime.Semantics.lowerElementwise_refines_graph,
    ``Rime.Semantics.lowerRmsNorm_refines_graph,
    ``Rime.Semantics.lowerGemm_refines_graph,
    ``Rime.Semantics.end_to_end_pipeline_equivalence,
    ``Rime.Semantics.lowerElementwise1d_correct,
    ``Rime.Semantics.ravel3_lt,
    ``Rime.Semantics.unravel2_ravel3,
    ``Rime.Semantics.sideIndex3d_flat_subset,
    ``Rime.Semantics.lowerElementwise3d_correct,
    ``Rime.Semantics.loopsToTiled_isSome_iff,
    ``Rime.Semantics.tiledToLoops_loopsToTiled,
    ``Rime.Semantics.loopsToTiled_wf,
    ``Rime.Semantics.loopsToTiled_covers,
    ``Rime.Semantics.tiledToLoops_sound,
    ``Rime.Semantics.loopsToTiled_denote_eq,
    ``Rime.Semantics.loopsTiledLowerer_refines_graph,
    ``Rime.Semantics.loopsTiledLowerer_end_to_end_equivalence ]

private def allowedLeanAxioms : List Name :=
  [ ``propext, ``Classical.choice, ``Quot.sound ]

run_cmd do
  let mut failures : Array MessageData := #[]
  for thmName in semanticsAuditTheorems do
    for ax in ← collectAxioms thmName do
      unless allowedLeanAxioms.contains ax do
        failures := failures.push m!"{thmName} depends on disallowed axiom {ax}"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"Rime.Semantics: {semanticsAuditTheorems.length} end-to-end theorems verified axiom-clean"

end AxiomAudit

end Rime.Semantics
