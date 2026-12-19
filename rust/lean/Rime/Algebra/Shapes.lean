import Mathlib.Data.List.Basic
import Mathlib.Data.Option.Basic

/-!
# JAX's shape rules

The shapes JAX's primitives give their results, as `jax/_src/lax/lax.py` (jax 0.11.1) computes them:
each function here is that rule, `none` exactly where JAX raises. The solver boundary's kernel
(`Rime.Algebra.Kernel`) is proved to compute them, so a kernel that accepted a shape JAX rejects
would be a theorem that does not hold.
-/

namespace Rime.Algebra

/-- One dimension of two broadcast operands: equal, or one of them `1` and the result the other
(`_try_broadcast_shapes`). -/
def dimJoin (a b : ℕ) : Option ℕ :=
  if a = b then some a else if a = 1 then some b else if b = 1 then some a else none

/-- Two equal-rank shapes' dimensions joined pairwise, `none` where one pair does not join. -/
def zipJoin : List ℕ → List ℕ → Option (List ℕ)
  | a :: as, b :: bs => (dimJoin a b).bind fun d => (zipJoin as bs).map (d :: ·)
  | _, _ => some []

/-- `broadcasting_shape_rule` for two operands (lax.py:4326): a rank-0 operand drops out; otherwise
the ranks agree and every dimension joins. -/
def broadcast2 (l r : List ℕ) : Option (List ℕ) :=
  if l = [] then some r
  else if r = [] then some l
  else if l.length = r.length then zipJoin l r
  else none

/-- `_select_shape_rule` (lax.py:8175) for a predicate and two cases: the cases share a shape, and
the predicate is a scalar or has it. -/
def selectShape (which x y : List ℕ) : Option (List ℕ) :=
  if x = y ∧ (which = [] ∨ which = x) then some x else none

/-- `_clamp_shape_rule` (lax.py:7162): each bound a scalar or the operand's shape. -/
def clampShape (lo x hi : List ℕ) : Option (List ℕ) :=
  if (lo = [] ∨ lo = x) ∧ (hi = [] ∨ hi = x) then some x else none

/-- The axes `axes` are distinct and below `rank`. -/
def AxesOk (rank : ℕ) (axes : List ℕ) : Prop := axes.Nodup ∧ ∀ a ∈ axes, a < rank

instance (rank : ℕ) (axes : List ℕ) : Decidable (AxesOk rank axes) := by
  unfold AxesOk; infer_instance

/-- The dimensions of `xs` whose axes are not in `axes`, in order. -/
def dropAxes (xs : List ℕ) (axes : List ℕ) : List ℕ :=
  ((List.range xs.length).filter (· ∉ axes)).map (fun i => xs[i]!)

/-- `_reduce_op_shape_rule` (lax.py:8532): distinct in-range axes, removed. -/
def reduceShape (xs : List ℕ) (axes : List ℕ) : Option (List ℕ) :=
  if AxesOk xs.length axes then some (dropAxes xs axes) else none

/-- `_transpose_shape_rule` (lax.py:8128): `perm` a permutation of the axes, the result's dimension
`i` the operand's `perm[i]`. -/
def transposeShape (xs : List ℕ) (perm : List ℕ) : Option (List ℕ) :=
  if perm.length = xs.length ∧ AxesOk xs.length perm then some (perm.map (fun i => xs[i]!))
  else none

/-- `_compute_squeeze_shape` (lax.py:7742): distinct in-range axes of size one, removed. -/
def squeezeShape (xs : List ℕ) (dims : List ℕ) : Option (List ℕ) :=
  if AxesOk xs.length dims ∧ ∀ d ∈ dims, xs[d]! = 1 then some (dropAxes xs dims) else none

/-- `_broadcast_in_dim_shape_rule` (lax.py:6910): one distinct target axis per operand axis, each
operand dimension `1` or the target's. -/
def broadcastInDimShape (xs : List ℕ) (target : List ℕ) (dims : List ℕ) : Option (List ℕ) :=
  if dims.length = xs.length ∧ AxesOk target.length dims ∧
      ∀ i < xs.length, xs[i]! = 1 ∨ xs[i]! = target[dims[i]!]!
  then some target else none

/-- `reshape`'s shape rule: the element counts agree; `dimensions`, where given, a permutation of
the operand's axes applied first. -/
def reshapeShape (xs : List ℕ) (dims : List ℕ) (perm : List ℕ) : Option (List ℕ) :=
  if (perm = [] ∨ (perm.length = xs.length ∧ AxesOk xs.length perm)) ∧ xs.prod = dims.prod
  then some dims else none

/-- `dot_general`'s dimension numbers on one side: batch then contracted axes, all distinct and in
range. -/
def DotSideOk (rank : ℕ) (batch contracted : List ℕ) : Prop := AxesOk rank (batch ++ contracted)

instance (rank : ℕ) (b c : List ℕ) : Decidable (DotSideOk rank b c) := by
  unfold DotSideOk; infer_instance

/-- `_dot_general_shape_computation` (lax.py:5750) with its rule's checks: the batch and contracted
axes pair up with equal dimensions, and the result is the batch dimensions, then the lhs's free
dimensions, then the rhs's. -/
def dotShape (l r : List ℕ) (lb rb lc rc : List ℕ) : Option (List ℕ) :=
  if lb.length = rb.length ∧ lc.length = rc.length ∧ DotSideOk l.length lb lc ∧
      DotSideOk r.length rb rc ∧ lb.map (fun i => l[i]!) = rb.map (fun i => r[i]!) ∧
      lc.map (fun i => l[i]!) = rc.map (fun i => r[i]!)
  then some (lb.map (fun i => l[i]!) ++ dropAxes l (lb ++ lc) ++ dropAxes r (rb ++ rc))
  else none

end Rime.Algebra
