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

/-- Lowers a 3D batched hooked elementwise graph (`[groups, rows, cols]`) into a multi-CTA
`TiledProg` by flattening `[groups, rows]` along axis 0 (matching `LoopsTiledLowerer` rank 3). -/
def lowerElementwise3dToTiled {V : Type} (name : String) (primaryBuf : BufferId)
    (sideBufs : List BufferId) (outBuf : BufferId)
    (groups rows cols tileM tileN : Nat) (hook : HookExpr V) (remap : GridRemap) : TiledProg V :=
  lowerElementwiseToTiled name primaryBuf sideBufs outBuf (groups * rows) cols tileM tileN hook remap

/-- **3D Batched Elementwise Lowering Equivalence**: `lowerElementwise3dToTiled` matches
`evalHook` at every `(g, r, c)` in `[0, groups) × [0, rows) × [0, cols)` for ALL tile sizes and
ALL `GridRemap`s. -/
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

/-- Lean 4 model of `rime-ptx/src/codegen/loops/tiled.rs::tiled_program_to_loops`: lowers
eligible GMEM elementwise and row-reduction `TiledProg`s onto `LoopsProg`, returning `none`
for MMA/staged schedules (`.gemm2d`) delegated to `lower_tiled_schedule`. -/
def tiledToLoops {V : Type} (tp : TiledProg V) : Option (LoopsProg V) :=
  match tp.op with
  | .elementwise2d primaryBuf sideBufs outBuf rows cols _ _ hook _ =>
    some ⟨tp.name, .elementwise2d primaryBuf sideBufs outBuf rows cols hook, tp.outputBuffers⟩
  | .rowReduce srcBuf outBuf rows cols _ kind =>
    some ⟨tp.name, .rowReduce srcBuf outBuf rows cols kind, tp.outputBuffers⟩
  | .gemm2d _ _ _ _ _ _ _ _ _ => none

/-- Lean 4 model of `rime-ptx/src/codegen/loops/tiled.rs::loops_to_tiled_program`: lifts a
Stage 6 `LoopsProg` into a well-formed multi-CTA `TiledProg`. -/
def loopsToTiled {V : Type} (lp : LoopsProg V) (tileM tileN : Nat) (remap : GridRemap) : TiledProg V :=
  match lp.op with
  | .elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
    lowerElementwiseToTiled lp.name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap
  | .rowReduce srcBuf outBuf rows cols .sum =>
    lowerRowReduceToTiled lp.name srcBuf outBuf rows cols tileM false remap
  | .rowReduce srcBuf outBuf rows cols .max =>
    lowerRowReduceToTiled lp.name srcBuf outBuf rows cols tileM true remap
  | .rowReduce srcBuf outBuf rows cols (.rmsNorm weightView invView eps) =>
    lowerRmsNormToTiled lp.name srcBuf outBuf weightView invView rows cols tileM eps remap

/-- Grid coverage contract for `LoopsTiledLowerer`: positive tile sizes and launch grid dimensions
at least `ceilDiv` of the corresponding tensor extents, with distinct source/output buffers. -/
def GridCoversTiledOp {V : Type} (tp : TiledProg V) : Prop :=
  0 < tp.gridZ ∧
  match tp.op with
  | .elementwise2d primaryBuf _ outBuf rows cols tileM tileN _ _ =>
    primaryBuf ≠ outBuf ∧ 0 < cols ∧ 0 < tileM ∧ 0 < tileN ∧
    ceilDiv rows tileM ≤ tp.gridX ∧ ceilDiv cols tileN ≤ tp.gridY
  | .rowReduce srcBuf outBuf rows cols tileM kind =>
    srcBuf ≠ outBuf ∧ 0 < tileM ∧ 0 < tp.gridY ∧ ceilDiv rows tileM ≤ tp.gridX ∧
    match kind with
    | .sum | .max => True
    | .rmsNorm _ invView _ => 0 < cols ∧ invView ≠ some outBuf
  | .gemm2d _ _ _ _ _ _ _ _ _ => False

/-- **Syntactic Round-Trip Theorem**: lifting any `LoopsProg` via `loopsToTiled` and re-lowering
via `tiledToLoops` recovers the exact `LoopsOp`. -/
theorem tiledToLoops_loopsToTiled {V : Type} (lp : LoopsProg V) (tileM tileN : Nat)
    (remap : GridRemap) :
    (tiledToLoops (loopsToTiled lp tileM tileN remap)).map LoopsProg.op = some lp.op := by
  cases hop : lp.op with
  | elementwise2d _ _ _ _ _ _ =>
    simp [loopsToTiled, lowerElementwiseToTiled, tiledToLoops, hop]
  | rowReduce _ _ _ _ kind =>
    cases kind <;>
      simp [loopsToTiled, lowerRowReduceToTiled, lowerRmsNormToTiled, tiledToLoops, hop]

/-- Lifting any buffer-disjoint `LoopsProg` via `loopsToTiled` satisfies `DenseTileMapsWellFormed`. -/
theorem loopsToTiled_wf {V : Type} (lp : LoopsProg V) (hdisj : lp.op.Disjoint)
    (tileM tileN : Nat) (remap : GridRemap) :
    DenseTileMapsWellFormed (loopsToTiled lp tileM tileN remap) := by
  cases hop : lp.op with
  | elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    simpa [loopsToTiled, hop] using
      lowerElementwiseToTiled_wf lp.name primaryBuf sideBufs outBuf hdisj.1 rows cols tileM tileN hook remap
  | rowReduce srcBuf outBuf rows cols kind =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    cases kind with
    | sum =>
      simpa [loopsToTiled, hop] using
        lowerRowReduceToTiled_wf (V := V) lp.name srcBuf outBuf hdisj.1 rows cols tileM false remap
    | max =>
      simpa [loopsToTiled, hop] using
        lowerRowReduceToTiled_wf (V := V) lp.name srcBuf outBuf hdisj.1 rows cols tileM true remap
    | rmsNorm weightView invView eps =>
      simpa [loopsToTiled, hop] using
        lowerRmsNormToTiled_wf lp.name srcBuf outBuf hdisj.1 weightView invView rows cols tileM eps remap

/-- Lifting any buffer-disjoint `LoopsProg` with positive tile sizes satisfies `GridCoversTiledOp`. -/
theorem loopsToTiled_covers {V : Type} (lp : LoopsProg V) (hdisj : lp.op.Disjoint)
    {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN) (remap : GridRemap) :
    GridCoversTiledOp (loopsToTiled lp tileM tileN remap) := by
  cases hop : lp.op with
  | elementwise2d primaryBuf sideBufs outBuf rows cols hook =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    simp only [GridCoversTiledOp, loopsToTiled, hop, lowerElementwiseToTiled]
    exact ⟨Nat.zero_lt_one, hdisj.1, hdisj.2, htm, htn, le_refl _, le_refl _⟩
  | rowReduce srcBuf outBuf rows cols kind =>
    simp only [LoopsOp.Disjoint, hop] at hdisj
    cases kind with
    | sum =>
      simp only [GridCoversTiledOp, loopsToTiled, hop, lowerRowReduceToTiled]
      exact ⟨Nat.zero_lt_one, hdisj.1, htm, Nat.zero_lt_one, le_refl _, trivial⟩
    | max =>
      simp only [GridCoversTiledOp, loopsToTiled, hop, lowerRowReduceToTiled]
      exact ⟨Nat.zero_lt_one, hdisj.1, htm, Nat.zero_lt_one, le_refl _, trivial⟩
    | rmsNorm weightView invView eps =>
      simp only [GridCoversTiledOp, loopsToTiled, hop, lowerRmsNormToTiled]
      exact ⟨Nat.zero_lt_one, hdisj.1, htm, Nat.zero_lt_one, le_refl _, hdisj.2⟩

/-- **Unbounded `LoopsTiledLowerer` Lowering Equivalence (`tiledToLoops_sound`)**:
Whenever `tiledToLoops tp = some lp` on a well-formed covering `TiledProg tp`, the lowered
Stage 6 `LoopsProg` produces the EXACT SAME `TypedMem V` on EVERY `(buf, idx)` — both inside all
output buffers and on every untouched non-output buffer/index — for ALL shapes and `GridRemap`s! -/
theorem tiledToLoops_sound {V : Type} (ops : ValueOps V) {tp : TiledProg V} {lp : LoopsProg V}
    (hwf : DenseTileMapsWellFormed tp) (hcov : GridCoversTiledOp tp)
    (hlp : tiledToLoops tp = some lp) (mem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteLoops ops lp mem buf idx = denoteTiledProg ops tp mem buf idx := by
  rw [denoteTiledProg_eval_wf ops tp hwf mem buf idx]
  rcases hcov with ⟨hgz, hcov_op⟩
  cases hop : tp.op with
  | elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook drain =>
    simp only [tiledToLoops, hop, Option.some.injEq] at hlp
    subst hlp
    simp only [hop] at hcov_op
    rcases hcov_op with ⟨_, hcols, htm, htn, hgx, hgy⟩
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
          lt_of_lt_of_le (div_lt_ceilDiv hr htm) hgx,
          lt_of_lt_of_le (div_lt_ceilDiv hc htn) hgy, hgz,
          ⟨rfl, hidx, hrm.1, hrm.2, hcn.1, hcn.2⟩⟩
      simp only [denoteLoops, hop, hidx, and_self, hex, ↓reduceIte, ctaCompute]
    · have hnex : ¬ ∃ lx ly lz,
          lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
          ctaOwns (.elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook drain)
            (lx, ly, lz) buf idx := by
        rintro ⟨_, _, _, _, _, _, hbuf, hidx, _⟩
        exact h ⟨hbuf, hidx⟩
      simp only [denoteLoops, hop, h, hnex, ↓reduceIte]
  | rowReduce srcBuf outBuf rows cols tileM kind =>
    simp only [tiledToLoops, hop, Option.some.injEq] at hlp
    subst hlp
    simp only [hop] at hcov_op
    rcases hcov_op with ⟨_, htm, hgy, hgx, hkind⟩
    cases kind with
    | sum =>
      by_cases h : buf = outBuf ∧ idx < rows
      · rcases h with ⟨rfl, hr⟩
        have hrm := mul_div_le_and_lt (x := idx) htm
        have hex : ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf buf rows cols tileM (.sum : TiledReduceKind V))
              (lx, ly, lz) buf idx :=
          ⟨idx / tileM, 0, 0, lt_of_lt_of_le (div_lt_ceilDiv hr htm) hgx, hgy, hgz,
            ⟨rfl, hr, hrm.1, hrm.2⟩⟩
        simp only [denoteLoops, hop, hr, and_self, hex, ↓reduceIte, ctaCompute]
      · have hnex : ¬ ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.sum : TiledReduceKind V))
              (lx, ly, lz) buf idx := by
          rintro ⟨_, _, _, _, _, _, hbuf, hr, _⟩
          exact h ⟨hbuf, hr⟩
        simp only [denoteLoops, hop, h, hnex, ↓reduceIte]
    | max =>
      by_cases h : buf = outBuf ∧ idx < rows
      · rcases h with ⟨rfl, hr⟩
        have hrm := mul_div_le_and_lt (x := idx) htm
        have hex : ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf buf rows cols tileM (.max : TiledReduceKind V))
              (lx, ly, lz) buf idx :=
          ⟨idx / tileM, 0, 0, lt_of_lt_of_le (div_lt_ceilDiv hr htm) hgx, hgy, hgz,
            ⟨rfl, hr, hrm.1, hrm.2⟩⟩
        simp only [denoteLoops, hop, hr, and_self, hex, ↓reduceIte, ctaCompute]
      · have hnex : ¬ ∃ lx ly lz,
            lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
            ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.max : TiledReduceKind V))
              (lx, ly, lz) buf idx := by
          rintro ⟨_, _, _, _, _, _, hbuf, hr, _⟩
          exact h ⟨hbuf, hr⟩
        simp only [denoteLoops, hop, h, hnex, ↓reduceIte]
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
          ⟨(idx / cols) / tileM, 0, 0, lt_of_lt_of_le (div_lt_ceilDiv hr htm) hgx, hgy, hgz,
            Or.inl ⟨rfl, hidx, hrm.1, hrm.2⟩⟩
        simp only [denoteLoops, hop, hidx, and_self, hex, ↓reduceIte, ctaCompute]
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
          simp only [denoteLoops, hop, h1, hnex, ↓reduceIte]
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
              ⟨idx / tileM, 0, 0, lt_of_lt_of_le (div_lt_ceilDiv hr htm) hgx, hgy, hgz,
                Or.inr ⟨rfl, hr, hrm.1, hrm.2⟩⟩
            have hbuf_ne : buf ≠ outBuf := hib_ne
            simp only [denoteLoops, hop, h1, hr, and_self, hex, hbuf_ne, ↓reduceIte, ctaCompute]
          · have hnex : ¬ ∃ lx ly lz,
                lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧
                ctaOwns (.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView (some ib) eps))
                  (lx, ly, lz) buf idx := by
              rintro ⟨_, _, _, _, _, _, ho⟩
              rcases ho with ⟨hbuf, hidx, _⟩ | ⟨hbuf, hr, _⟩
              · exact h1 ⟨hbuf, hidx⟩
              · exact h2 ⟨hbuf, hr⟩
            simp only [denoteLoops, hop, h1, h2, hnex, ↓reduceIte]
  | gemm2d _ _ _ _ _ _ _ _ _ =>
    simp only [tiledToLoops, hop] at hlp
    cases hlp

/-- **Bidirectional `Loops <-> TiledProgram` Full-Memory Equivalence**: lifting a buffer-disjoint
`LoopsProg` via `loopsToTiled` preserves `denoteLoops` identically on EVERY `(buf, idx)` for ALL
positive tile sizes and ALL `GridRemap`s. -/
theorem loopsToTiled_denote_eq {V : Type} (ops : ValueOps V) (lp : LoopsProg V)
    (hdisj : lp.op.Disjoint) {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN)
    (remap : GridRemap) (mem : TypedMem V) (buf : BufferId) (idx : Nat) :
    denoteTiledProg ops (loopsToTiled lp tileM tileN remap) mem buf idx =
      denoteLoops ops lp mem buf idx := by
  have hwf := loopsToTiled_wf lp hdisj tileM tileN remap
  have hcov := loopsToTiled_covers lp hdisj htm htn remap
  have hrt := tiledToLoops_loopsToTiled lp tileM tileN remap
  cases htl : tiledToLoops (loopsToTiled lp tileM tileN remap) with
  | none =>
    rw [htl] at hrt
    cases hrt
  | some lp' =>
    rw [htl] at hrt
    simp only [Option.map_some, Option.some.injEq] at hrt
    have hsound := tiledToLoops_sound ops hwf hcov htl mem buf idx
    rw [← hsound]
    simp only [denoteLoops, hrt]

/-- Stage 6 `RimeGraph -> Loops` front refinement contract. -/
def RefinesGraphToLoops {V : Type} (ops : ValueOps V) (g : RimeGraph V) (lp : LoopsProg V)
    (outSize : BufferId → Nat) : Prop :=
  ∀ (mem : TypedMem V) (b : BufferId) (idx : Nat),
    b ∈ g.outputs → idx < outSize b →
    denoteLoops ops lp mem b idx = denoteNodes ops g.nodes mem b idx

/-- Any `RimeGraph -> LoopsProg` lowering lifted via `loopsToTiled` satisfies `RefinesGraphToTiled`. -/
theorem loopsTiledLowerer_refines_graph {V : Type} (ops : ValueOps V)
    (g : RimeGraph V) (lp : LoopsProg V) (outSize : BufferId → Nat)
    (hdisj : lp.op.Disjoint) {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN)
    (remap : GridRemap) (hl : RefinesGraphToLoops ops g lp outSize) :
    RefinesGraphToTiled ops g (loopsToTiled lp tileM tileN remap) outSize := by
  intro mem b idx hb hidx
  rw [loopsToTiled_denote_eq ops lp hdisj htm htn remap mem b idx]
  exact hl mem b idx hb hidx

/-- **End-to-End `LoopsTiledLowerer` Pipeline Equivalence**: composes Stage 6 `RimeGraph -> Loops`
-> `loopsToTiled` (`TiledProgram`) -> `RefinesTiledToPtx` (`TiledToPtx.lean`) -> `RefinesPtxToSass`
(`NV.Formal.Outcome`) into full `StableHLO/RimeGraph -> NV.SASS` semantic equivalence. -/
theorem loopsTiledLowerer_end_to_end_equivalence
    (ops : ValueOps UInt64) (layout : BufferLayout)
    (g : RimeGraph UInt64) (lp : LoopsProg UInt64)
    (outSize : BufferId → Nat) (validInit : GlobalMem → Prop)
    {tileM tileN : Nat} (htm : 0 < tileM) (htn : 0 < tileN) (remap : GridRemap)
    (hdisj : lp.op.Disjoint)
    (ptxOutcomes sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (houts : ∀ b, b ∈ g.outputs → b ∈ (loopsToTiled lp tileM tileN remap).outputBuffers)
    (h1 : RefinesGraphToLoops ops g lp outSize)
    (h2 : RefinesTiledToPtx ops layout (loopsToTiled lp tileM tileN remap) outSize validInit ptxOutcomes)
    (h3 : RefinesPtxToSass validInit ptxOutcomes sassOutcomes) :
    (∀ initG, validInit initG → ∃ m, sassOutcomes initG (.done m)) ∧
    (∀ initG m, validInit initG → sassOutcomes initG (.done m) →
      ∀ b idx, b ∈ g.outputs → idx < outSize b →
        projectWordMem layout (globalMemOf m) b idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) b idx) ∧
    (∀ initG msg, validInit initG → ¬ sassOutcomes initG (.fault msg)) ∧
    (∀ initG msg, validInit initG → ¬ sassOutcomes initG (.unsupported msg)) :=
  end_to_end_pipeline_equivalence ops layout g (loopsToTiled lp tileM tileN remap) outSize
    validInit ptxOutcomes sassOutcomes houts
    (loopsTiledLowerer_refines_graph ops g lp outSize hdisj htm htn remap h1) h2 h3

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
    ``Rime.Semantics.lowerElementwise3d_correct,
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
