import Rime.Semantics.Tensor

/-!
# StableHLO / RimeGraph denotational semantics and fusion soundness (`Rime.Semantics.Graph`)

Formal denotational semantics for the `rime-pjrt` / `rime-fusion` SSA graph IR, parameterized over
any scalar value domain `V` equipped with `ValueOps V` (instantiable by exact `ℝ`/`ℚ` or IEEE-754
`NV.Num` / `UInt64` words):
- `denoteNode` and `denoteNodes` evaluate StableHLO / `rime-fusion` operations (`Unary`, `Binary`,
  `Select`, `Broadcast`, `Reshape`, `Transpose`, `ReduceSum`, `ReduceMax`, `Dot2d`, `RmsNorm`).
- `fusion_preserves_denotation`: replacing any contiguous region of nodes with a semantically
  equivalent fused node (`RegionEquiv`) preserves `denoteGraph` on every output value.
- `partition_milp_contraction_sound`: inductive soundness theorem for contracting an arbitrary
  sequence of verified node-disjoint fusion candidates (the output of `0c05baa15`'s
  `partition_milp::select_unified_fusion_regions_with_cuts`).
-/

namespace Rime.Semantics

/-- SSA value identifier in a `RimeGraph` (`rime_fusion::ir::ValueId` / `rime_pjrt::Value`). -/
abbrev ValueId := Nat

/-- Unary elementwise operations matching `rime_fusion::ir::UnaryOp` and `rime_pjrt::Unary`. -/
inductive UnaryOp where
  | neg | abs | exp | exp2 | log | log2 | sqrt | rsqrt | tanh | sigmoid | silu
  deriving DecidableEq, Repr

/-- Binary elementwise operations matching `rime_fusion::ir::BinaryOp` and `rime_pjrt::Binary`. -/
inductive BinaryOp where
  | add | sub | mul | div | max | min
  deriving DecidableEq, Repr

/-- Parameterized scalar operation semantics over value domain `V` (exact reals, rationals, or
IEEE-754 `UInt64` bit patterns matching `NV.Num`). -/
structure ValueOps (V : Type) where
  zero : V
  one : V
  negInf : V
  ofNat : Nat → V
  isTruthy : V → Bool
  unary : UnaryOp → V → V
  binary : BinaryOp → V → V → V

/-- Finite fold over `0, 1, ..., k - 1` using combiner `f` starting from `init`. -/
def foldRange {α : Type} (init : α) (f : α → Nat → α) : Nat → α
  | 0 => init
  | k + 1 => f (foldRange init f k) k

/-- Range sum `∑_{i=0}^{k-1} term i` using `ops.binary .add` starting at `ops.zero`. -/
def sumRange {V : Type} (ops : ValueOps V) (term : Nat → V) : Nat → V
  | 0 => ops.zero
  | k + 1 => ops.binary .add (sumRange ops term k) (term k)

/-- Range maximum `max_{i=0}^{k-1} term i` using `ops.binary .max` starting at `ops.negInf`. -/
def maxRange {V : Type} (ops : ValueOps V) (term : Nat → V) : Nat → V
  | 0 => ops.negInf
  | k + 1 => ops.binary .max (maxRange ops term k) (term k)

/-- Additive monoid laws on `ops.binary .add` and `ops.zero` (satisfied by exact `ℝ`/`ℚ`, `Int`,
and `UInt64` modular arithmetic). -/
structure AddMonoidOps {V : Type} (ops : ValueOps V) : Prop where
  add_zero : ∀ x, ops.binary .add x ops.zero = x
  zero_add : ∀ x, ops.binary .add ops.zero x = x
  add_assoc : ∀ x y z, ops.binary .add (ops.binary .add x y) z = ops.binary .add x (ops.binary .add y z)

theorem sumRange_add {V : Type} {ops : ValueOps V} (h : AddMonoidOps ops)
    (term : Nat → V) (a b : Nat) :
    sumRange ops term (a + b) =
      ops.binary .add (sumRange ops term a) (sumRange ops (fun i => term (a + i)) b) := by
  induction b with
  | zero =>
    simp only [Nat.add_zero, sumRange]
    exact (h.add_zero _).symm
  | succ b ih =>
    rw [Nat.add_succ]
    simp only [sumRange]
    rw [ih, h.add_assoc]

/-- Exact tiled-K summation theorem: summing over `t` tiles of width `tileK` (masking out-of-bounds
indices `i ≥ k` to `ops.zero`) equals the flat sum `sumRange ops term k` for ALL `k` (including
non-multiple odd tails!). -/
theorem sumRange_tiled {V : Type} {ops : ValueOps V} (h : AddMonoidOps ops)
    (term : Nat → V) (k tileK numTiles : Nat) (hcov : k ≤ numTiles * tileK) :
    sumRange ops (fun t =>
      sumRange ops (fun j => if t * tileK + j < k then term (t * tileK + j) else ops.zero) tileK) numTiles
      = sumRange ops term k := by
  have hzero : ∀ a b, k ≤ a →
      sumRange ops (fun i => if a + i < k then term (a + i) else ops.zero) b = ops.zero := by
    intro a b ha
    induction b with
    | zero => rfl
    | succ b ih =>
      simp only [sumRange]
      have hnot : ¬ (a + b < k) := by omega
      simp only [hnot, ↓reduceIte]
      rw [ih, h.add_zero]
  have hflat : ∀ n,
      sumRange ops (fun t =>
        sumRange ops (fun j => if t * tileK + j < k then term (t * tileK + j) else ops.zero) tileK) n
        = sumRange ops (fun i => if i < k then term i else ops.zero) (n * tileK) := by
    intro n
    induction n with
    | zero => simp [sumRange]
    | succ n ih =>
      simp only [sumRange, Nat.succ_mul]
      rw [ih, sumRange_add h]
  rw [hflat numTiles]
  have hsplit : numTiles * tileK = k + (numTiles * tileK - k) := by omega
  rw [hsplit, sumRange_add h, hzero k (numTiles * tileK - k) (le_refl k), h.add_zero]
  have hmatch : ∀ n, n ≤ k → sumRange ops (fun i => if i < k then term i else ops.zero) n = sumRange ops term n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hlt : n < k := by omega
      simp only [sumRange, hlt, ↓reduceIte]
      rw [ih (by omega)]
  exact hmatch k (le_refl k)

/-- Row reduction (`Sum` or `Max`) over a 2D row-major tensor `[rows, cols]`. -/
def rowReduce {V : Type} (ops : ValueOps V) (isMax : Bool) (src : Nat → V) (cols r : Nat) : V :=
  if isMax then
    maxRange ops (fun c => src (ravel2 cols r c)) cols
  else
    sumRange ops (fun c => src (ravel2 cols r c)) cols

/-- 2D matrix multiplication `C[r, c] = ∑_{k'=0}^{k-1} A[r, k'] * B[k', c]`. -/
def dot2dElem {V : Type} (ops : ValueOps V) (a b : Nat → V) (n k r c : Nat) : V :=
  sumRange ops (fun kk => ops.binary .mul (a (ravel2 k r kk)) (b (ravel2 n kk c))) k

/-- Per-row inverse RMS `rsqrt(mean_c(X[r, c]^2) + eps)`. -/
def rmsInvElem {V : Type} (ops : ValueOps V) (x : Nat → V) (cols : Nat) (eps : V) (r : Nat) : V :=
  let sumSq := sumRange ops (fun c =>
    let v := x (ravel2 cols r c)
    ops.binary .mul v v) cols
  let meanSq := ops.binary .div sumSq (ops.ofNat cols)
  ops.unary .rsqrt (ops.binary .add meanSq eps)

/-- RMSNorm element `Y[r, c] = X[r, c] * inv_rms[r] (* weight[c])`. -/
def rmsNormElem {V : Type} (ops : ValueOps V) (x : Nat → V) (w : Option (Nat → V))
    (cols : Nat) (eps : V) (r c : Nat) : V :=
  let base := ops.binary .mul (x (ravel2 cols r c)) (rmsInvElem ops x cols eps r)
  match w with
  | none => base
  | some wf => ops.binary .mul base (wf c)

/-- Core StableHLO / `rime-fusion` graph operations. -/
inductive GraphOp (V : Type) where
  | const (val : V)
  | unary (op : UnaryOp) (src : ValueId)
  | binary (op : BinaryOp) (lhs rhs : ValueId)
  | select (pred yes no : ValueId)
  | broadcastRow (src : ValueId) (cols : Nat)
  | broadcastCol (src : ValueId) (cols : Nat)
  | broadcastScalar (src : ValueId)
  | transpose2d (src : ValueId) (rows cols : Nat)
  | reduceRow (isMax : Bool) (src : ValueId) (cols : Nat)
  | dot2d (lhs rhs : ValueId) (n k : Nat)
  | rmsNorm (src : ValueId) (weight : Option ValueId) (cols : Nat) (eps : V)
  | fusedCustom (inputs : List ValueId) (eval : (ValueId → Nat → V) → Nat → V)

/-- One SSA node in a `RimeGraph` binding `result` to `op`. -/
structure GraphNode (V : Type) where
  result : ValueId
  op : GraphOp V

/-- Topologically ordered StableHLO / `rime-fusion` SSA graph. -/
structure RimeGraph (V : Type) where
  nodes : List (GraphNode V)
  outputs : List ValueId

/-- Evaluates a single `GraphOp` against valuation `env` at flat element index `idx`. -/
def evalGraphOp {V : Type} (ops : ValueOps V) (env : ValueId → Nat → V) : GraphOp V → Nat → V
  | .const v, _ => v
  | .unary op a, idx => ops.unary op (env a idx)
  | .binary op a b, idx => ops.binary op (env a idx) (env b idx)
  | .select p a b, idx => if ops.isTruthy (env p idx) then env a idx else env b idx
  | .broadcastRow src cols, idx => env src (idx / cols)
  | .broadcastCol src cols, idx => env src (idx % cols)
  | .broadcastScalar src, _ => env src 0
  | .transpose2d src rows cols, idx =>
    let r := idx / rows
    let c := idx % rows
    env src (ravel2 cols c r)
  | .reduceRow isMax src cols, idx => rowReduce ops isMax (env src) cols idx
  | .dot2d lhs rhs n k, idx =>
    let r := idx / n
    let c := idx % n
    dot2dElem ops (env lhs) (env rhs) n k r c
  | .rmsNorm src weight cols eps, idx =>
    let r := idx / cols
    let c := idx % cols
    rmsNormElem ops (env src) (weight.map env) cols eps r c
  | .fusedCustom _ f, idx => f env idx

/-- Updates valuation `env` with node `n`. -/
def stepNode {V : Type} (ops : ValueOps V) (env : ValueId → Nat → V) (n : GraphNode V) :
    ValueId → Nat → V :=
  fun v idx => if v = n.result then evalGraphOp ops env n.op idx else env v idx

/-- Evaluates a list of SSA nodes sequentially. -/
def denoteNodes {V : Type} (ops : ValueOps V) (nodes : List (GraphNode V))
    (env : ValueId → Nat → V) : ValueId → Nat → V :=
  nodes.foldl (stepNode ops) env

/-- Whole-graph denotation on every output value ID. -/
def denoteGraph {V : Type} (ops : ValueOps V) (g : RimeGraph V)
    (env : ValueId → Nat → V) : List (Nat → V) :=
  let finalEnv := denoteNodes ops g.nodes env
  g.outputs.map finalEnv

theorem denoteNodes_append {V : Type} (ops : ValueOps V) (xs ys : List (GraphNode V))
    (env : ValueId → Nat → V) :
    denoteNodes ops (xs ++ ys) env = denoteNodes ops ys (denoteNodes ops xs env) := by
  simp [denoteNodes, List.foldl_append]

/-- Semantic equivalence of replacing contiguous subgraph `sub` with replacement list `rep` on
every live value `v ∈ live` (including all outputs and all values read by downstream nodes). -/
def RegionEquiv {V : Type} (ops : ValueOps V) (sub rep : List (GraphNode V))
    (live : ValueId → Prop) : Prop :=
  ∀ env v idx, live v → denoteNodes ops rep env v idx = denoteNodes ops sub env v idx

/-- Set of input `ValueId`s directly referenced by a single `GraphOp`. -/
def GraphOp.reads {V : Type} : GraphOp V → List ValueId
  | .const _ => []
  | .unary _ a => [a]
  | .binary _ a b => [a, b]
  | .select p a b => [p, a, b]
  | .broadcastRow a _ => [a]
  | .broadcastCol a _ => [a]
  | .broadcastScalar a => [a]
  | .transpose2d a _ _ => [a]
  | .reduceRow _ a _ => [a]
  | .dot2d a b _ _ => [a, b]
  | .rmsNorm a w _ _ => match w with | none => [a] | some wv => [a, wv]
  | .fusedCustom ins _ => ins

/-- A `GraphOp` is extensional if its result depends only on the values of its declared `reads`. -/
def GraphOp.Extensional {V : Type} (ops : ValueOps V) (op : GraphOp V) : Prop :=
  ∀ env1 env2 idx, (∀ v ∈ op.reads, env1 v = env2 v) →
    evalGraphOp ops env1 op idx = evalGraphOp ops env2 op idx

theorem evalGraphOp_extensional_builtin {V : Type} (ops : ValueOps V) (op : GraphOp V)
    (hcustom : ∀ ins f, op = .fusedCustom ins f →
      ∀ env1 env2 idx, (∀ v ∈ ins, env1 v = env2 v) → f env1 idx = f env2 idx) :
    op.Extensional ops := by
  intro env1 env2 idx h
  cases op with
  | const _ => rfl
  | unary _ a => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
  | binary _ x y =>
    simp [evalGraphOp, h x (by simp [GraphOp.reads]), h y (by simp [GraphOp.reads])]
  | select p x y =>
    simp [evalGraphOp, h p (by simp [GraphOp.reads]), h x (by simp [GraphOp.reads]),
      h y (by simp [GraphOp.reads])]
  | broadcastRow a _ => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
  | broadcastCol a _ => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
  | broadcastScalar a => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
  | transpose2d a _ _ => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
  | reduceRow _ a _ => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
  | dot2d a b _ _ =>
    simp [evalGraphOp, h a (by simp [GraphOp.reads]), h b (by simp [GraphOp.reads])]
  | rmsNorm a w _ _ =>
    cases w with
    | none => simp [evalGraphOp, h a (by simp [GraphOp.reads])]
    | some wv =>
      simp [evalGraphOp, h a (by simp [GraphOp.reads]), h wv (by simp [GraphOp.reads])]
  | fusedCustom ins f => exact hcustom ins f rfl env1 env2 idx h

/-- Backward liveness predicate: values needed after a prefix to compute `after` and `outs`. -/
def liveBefore {V : Type} (after : List (GraphNode V)) (outs : List ValueId) (v : ValueId) : Prop :=
  v ∈ outs ∨ ∃ n ∈ after, v ∈ n.op.reads

/-- If two environments agree on every value read by `after` and every output in `outs`,
evaluating `after` preserves agreement on every output in `outs`. -/
theorem denoteNodes_congr_live {V : Type} (ops : ValueOps V) (after : List (GraphNode V))
    (outs : List ValueId)
    (hext : ∀ n ∈ after, n.op.Extensional ops)
    {env1 env2 : ValueId → Nat → V}
    (hagree : ∀ v, liveBefore after outs v → env1 v = env2 v) :
    ∀ v ∈ outs, denoteNodes ops after env1 v = denoteNodes ops after env2 v := by
  induction after generalizing env1 env2 with
  | nil =>
    intro v hv
    exact hagree v (Or.inl hv)
  | cons n ns ih =>
    simp only [denoteNodes, List.foldl_cons]
    apply ih (fun m hm => hext m (by simp [hm]))
    intro v hv
    funext idx
    simp only [stepNode]
    split_ifs with hres
    · apply hext n (by simp)
      intro r hr
      exact hagree r (Or.inr ⟨n, by simp, hr⟩)
    · rcases hv with hv_out | ⟨m, hm, hr⟩
      · exact congrFun (hagree v (Or.inl hv_out)) idx
      · exact congrFun (hagree v (Or.inr ⟨m, by simp [hm], hr⟩)) idx

/-- **Fusion Soundness Theorem**: Replacing any contiguous subgraph `sub` in `prefix ++ sub ++ suffix`
with a semantically equivalent replacement `rep` (`RegionEquiv` on all values live after `sub`)
preserves `denoteGraph` on EVERY output of the whole graph. -/
theorem fusion_preserves_denotation {V : Type} (ops : ValueOps V)
    (pfx sub rep sfx : List (GraphNode V)) (outs : List ValueId)
    (hext : ∀ n ∈ sfx, n.op.Extensional ops)
    (heq : RegionEquiv ops sub rep (liveBefore sfx outs)) :
    ∀ env,
      denoteGraph ops ⟨pfx ++ rep ++ sfx, outs⟩ env =
      denoteGraph ops ⟨pfx ++ sub ++ sfx, outs⟩ env := by
  intro env
  simp only [denoteGraph, List.append_assoc, denoteNodes_append]
  apply List.map_congr_left
  intro v hv
  apply denoteNodes_congr_live ops sfx outs hext _ v hv
  intro w hw
  funext idx
  exact heq (denoteNodes ops pfx env) w idx hw

/-- One contiguous subgraph rewrite step (`pfx ++ sub ++ sfx ↦ pfx ++ rep ++ sfx`) backed directly
by `RegionEquiv` on all values live after `sub` and suffix extensionality (as produced by
`partition_milp` candidate selection). -/
structure RegionRewriteStep (V : Type) (ops : ValueOps V) where
  pfx : List (GraphNode V)
  sub : List (GraphNode V)
  rep : List (GraphNode V)
  sfx : List (GraphNode V)
  outs : List ValueId
  hext : ∀ n ∈ sfx, n.op.Extensional ops
  hequiv : RegionEquiv ops sub rep (liveBefore sfx outs)

def RegionRewriteStep.before {V : Type} {ops : ValueOps V} (s : RegionRewriteStep V ops) : RimeGraph V :=
  ⟨s.pfx ++ s.sub ++ s.sfx, s.outs⟩

def RegionRewriteStep.after {V : Type} {ops : ValueOps V} (s : RegionRewriteStep V ops) : RimeGraph V :=
  ⟨s.pfx ++ s.rep ++ s.sfx, s.outs⟩

/-- **MILP Multi-Region Contraction Soundness**: Applying any finite sequence of `RegionEquiv`-backed
template or tile-loop contractions selected by `partition_milp` preserves whole-graph denotation,
derived inductively from `fusion_preserves_denotation` and backward liveness (`liveBefore`). -/
theorem partition_milp_contraction_sound {V : Type} (ops : ValueOps V)
    (g0 : RimeGraph V) :
    ∀ (steps : List (RegionRewriteStep V ops))
      (_hchain : ∀ i (hi : i < steps.length),
        (steps[i]'hi).before = if _h0 : i = 0 then g0 else (steps[i - 1]'(by omega)).after),
      ∀ env,
        denoteGraph ops (if h : steps.isEmpty then g0 else (steps.getLast (by simpa using h)).after) env
          = denoteGraph ops g0 env := by
  intro steps
  induction steps using List.reverseRecOn with
  | nil =>
    intro _ env
    rfl
  | append_singleton init last ih =>
    intro hchain env
    simp only [List.isEmpty_append, List.isEmpty_cons, Bool.and_false, Bool.false_eq_true, ↓reduceDIte,
      List.getLast_append_singleton]
    have hlast := hchain init.length (by simp)
    simp only [List.getElem_append_right (le_refl _), Nat.sub_self, List.getElem_cons_zero] at hlast
    have hstep := fusion_preserves_denotation ops last.pfx last.sub last.rep last.sfx last.outs
      last.hext last.hequiv env
    change denoteGraph ops last.after env = denoteGraph ops last.before env at hstep
    rw [hstep, hlast]
    by_cases h0 : init.length = 0
    · simp only [h0, ↓reduceDIte]
    · simp only [h0, ↓reduceDIte]
      have hne : init.isEmpty = false := by
        cases init with
        | nil => simp at h0
        | cons _ _ => rfl
      have hinit_ne : init ≠ [] := by
        intro heq; subst heq; exact h0 rfl
      have hprev_eq : (init ++ [last])[init.length - 1]'(by simp) =
          init.getLast hinit_ne := by
        rw [List.getElem_append_left (by omega), List.getLast_eq_getElem]
      rw [hprev_eq]
      have hih := ih (fun i hi => by
        have hc := hchain i (by simp; omega)
        rw [List.getElem_append_left hi] at hc
        by_cases hi0 : i = 0
        · simp only [hi0, ↓reduceDIte] at hc ⊢
          exact hc
        · simp only [hi0, ↓reduceDIte] at hc ⊢
          rw [List.getElem_append_left (by omega)] at hc
          exact hc) env
      simp only [hne, Bool.false_eq_true, ↓reduceDIte] at hih
      exact hih

end Rime.Semantics
