import Rime.Algebra.Kernel

/-!
# JAX's typing of a solver-boundary DAG

`termRule c strs tys op ch` is the type JAX gives one `Term`-language node whose children have the
types `tys` at the indices `ch`: `none` where JAX's dtype or shape rule raises, a child has the
wrong sort, or an index leaves the tables of the contract frozen before saturation. The dtype
classes are `lax.py`'s (`_num`, `_any`, `_ordered`, `_bool_or_int`, `np.inexact`, `np.integer`); the
shape rules are `Rime.Algebra.Shapes`'. `TermTyped dag c tys` says the DAG is laid out in
topological order and `tys` is every node's type in order, the root's the frozen roots'.

`sortRule` is the same for the `Token`/`Affine` and `Chunk` languages, whose nodes carry no
abstract value: each constructor's children are its arguments' sorts.
-/

open Aeneas Aeneas.Std Result rime_algebra

namespace Rime.Algebra

open validate.kernel

deriving instance DecidableEq for BinaryPrim
deriving instance DecidableEq for ComparePrim
deriving instance DecidableEq for UnaryPrim
deriving instance DecidableEq for ShapedPrim
deriving instance DecidableEq for ReducePrim
deriving instance DecidableEq for DtypeKind

/-! ## JAX's dtype classes -/

/-- `np.integer`. -/
@[simp] def isIntK : DtypeKind → Bool
  | .Int | .Uint => true
  | _ => false

/-- `np.inexact`. -/
@[simp] def isInexactK : DtypeKind → Bool
  | .Float | .Complex => true
  | _ => false

/-- `_num`. -/
@[simp] def isNumK : DtypeKind → Bool
  | .Int | .Uint | .Float | .Complex => true
  | _ => false

/-- `_any`: every kind but an extended or an opaque one. -/
@[simp] def isAnyK : DtypeKind → Bool
  | .Extended | .Opaque => false
  | _ => true

/-- `_ordered`. -/
@[simp] def isOrderedK : DtypeKind → Bool
  | .Bool | .Int | .Uint | .Float => true
  | _ => false

/-- `_bool_or_int`. -/
@[simp] def isBoolOrIntK : DtypeKind → Bool
  | .Bool | .Int | .Uint => true
  | _ => false

/-- `np.floating`. -/
@[simp] def isFloatK : DtypeKind → Bool
  | .Float => true
  | _ => false

/-- A dtype `bitcast_convert_type` only keeps: bool, complex. -/
@[simp] def isFixedK : DtypeKind → Bool
  | .Bool | .Complex => true
  | _ => false

/-- Whether `bitcast_convert_type` takes kind `o` to kind `n` (of one dtype where `same`): neither
opaque, and a bool or complex value only to its own dtype. -/
def bitcastKindsOk (o n : DtypeKind) (same : Bool) : Bool :=
  isAnyK o && isAnyK n && (same || !(isFixedK o || isFixedK n))

/-- The kinds a binary primitive takes at each operand (`lax.py`'s `standard_naryop` classes;
`pow`'s first operand; the contracted primitives as their plain ones, `rescale` as an
exponential's operand). -/
def binaryAcceptsK : BinaryPrim → DtypeKind → Bool
  | .Add, k | .Sub, k | .Mul, k | .Div, k | .Fadd, k | .Fsub, k | .Fmul, k => isNumK k
  | .Max, k | .Min, k => isAnyK k
  | .Atan2, k | .Pow, k | .Rescale, k => isInexactK k
  | .Rem, k => isIntK k || isFloatK k
  | .Nextafter, k => isFloatK k
  | .And, k | .Or, k | .Xor, k => isBoolOrIntK k

/-- Operand kinds (of one dtype where `same`) a binary primitive takes: `naryop_dtype_rule`'s
classes and its one dtype, or `_pow_dtype_rule` (an inexact base, an integer or same-dtype
exponent). -/
def binaryKindsOk (p : BinaryPrim) (lk rk : DtypeKind) (same : Bool) : Bool :=
  match p with
  | .Pow => isInexactK lk && isNumK rk && (isIntK rk || same)
  | _ => binaryAcceptsK p lk && binaryAcceptsK p rk && same

/-- The kinds a comparison takes: `eq` and `ne` any or an extended one (`allow_extended_dtype`,
never an opaque one such as `float0`), the orderings `_ordered`. -/
def compareAcceptsK : ComparePrim → DtypeKind → Bool
  | .Eq, k | .Ne, k => isAnyK k || k == .Extended
  | .Lt, k | .Le, k | .Ge, k | .Gt, k => isOrderedK k

/-- The kinds a unary primitive takes (`standard_unop`'s classes; `integer_pow` no integer at a
negative exponent; `abs` signed integers, floats and complexes). -/
def unaryAcceptsK (p : UnaryPrim) (k : DtypeKind) (exponent : ℤ) : Bool :=
  match p with
  | .Sign | .Neg | .Square => isNumK k
  | .IntegerPow => isNumK k && !(decide (exponent < 0) && isIntK k)
  | .ErfInv | .Erf | .Floor | .Ceil | .Round | .IsFinite => isFloatK k
  | .OptimizationBarrier | .BitcastConvertType => true
  | .Exp | .Exp2 | .Log | .Log2 | .Log1p | .Expm1 | .Sqrt | .Rsqrt | .Tanh | .Logistic | .Sin
    | .Cos => isInexactK k
  | .Abs => match k with
    | .Int | .Float | .Complex => true
    | _ => false
  | .Not => isBoolOrIntK k

/-- The kinds a reduction takes: `reduce_sum` numbers, `reduce_max` and `reduce_min` any. -/
def reduceAcceptsK : ReducePrim → DtypeKind → Bool
  | .Sum, k => isNumK k
  | .Max, k | .Min, k => isAnyK k

/-! ## Which parameter entry a node may name -/

/-- A binary node names an entry binding its own primitive, the plain one a contracted primitive
is bound as, `add_any` (for `add` or `fadd`), or (`rescale`) an exponential among the `rescaled`
its derivation declares. -/
def binaryBindsP (rescaled : List UnaryPrim) : BinaryPrim → ParamPrim → Bool
  | .Fadd, .Binary q => q == .Add
  | .Fsub, .Binary q => q == .Sub
  | .Fmul, .Binary q => q == .Mul
  | .Add, .AddAny | .Fadd, .AddAny => true
  | .Rescale, .Unary q => (q == .Exp || q == .Exp2) && rescaled.contains q
  | .Rescale, _ => false
  | p, .Binary q => p == q
  | _, _ => false

def compareBindsP (p : ComparePrim) : ParamPrim → Bool
  | .Compare q => p == q
  | _ => false

def unaryBindsP (p : UnaryPrim) : ParamPrim → Bool
  | .Unary q => p == q
  | _ => false

def shapedBindsP (p : ShapedPrim) : ParamPrim → Bool
  | .Shaped q => p == q
  | _ => false

def reduceBindsP (p : ReducePrim) : ParamPrim → Bool
  | .Reduce q => p == q
  | _ => false

/-- The result dtype a `mul` entry fixes (`out_dtype`), which only `mul` binds. -/
def mulOut (pc : ParamContract) : Option Std.U32 :=
  match pc.prim with
  | .Binary .Mul => pc.out_dtype
  | _ => none

/-! ## Types -/

/-- An abstract value as numbers: its dimensions and its dtype's id. -/
abbrev Av := List ℕ × ℕ

/-- `a` as numbers. -/
def av (a : Aval) : Av := (vdims a.dims, a.dtype.val)

/-- A node's sort as numbers, a term's with its abstract value. -/
inductive Ty where
  | int (v : ℤ)
  | float
  | str
  | empty
  | ints (vs : List ℤ)
  | terms (avs : List Av)
  | term (a : Av)
  | bundle (avs : List Av)
  | token
  | affine
  | chunk
  deriving DecidableEq

/-- A checked node's type as numbers. -/
def ty : NodeType → Ty
  | .Int v => .int v.val
  | .Float => .float
  | .Str => .str
  | .Empty => .empty
  | .Ints vs => .ints (vs.val.map (·.val))
  | .Terms avs => .terms (avs.val.map av)
  | .Term a => .term (av a)
  | .Bundle avs => .bundle (avs.val.map av)
  | .Token => .token
  | .Affine => .affine
  | .Chunk => .chunk

def intOf : Option Ty → Option ℤ
  | some (.int v) => some v
  | _ => none

def termOf : Option Ty → Option Av
  | some (.term a) => some a
  | _ => none

/-- A vector's type: empty, or every element an integer, or every element a term. -/
def vecRule : List (Option Ty) → Option Ty
  | [] => some .empty
  | xs@(some (.int _) :: _) => (xs.mapM intOf).map .ints
  | xs@(some (.term _) :: _) => (xs.mapM termOf).map .terms
  | _ => none

/-! ## The frozen contract's tables -/

/-- `v` as an index below `len`. -/
def idx (v : ℤ) (len : ℕ) : Option ℕ := if 0 ≤ v ∧ v < len then some v.toNat else none

def infoAt (c : TermContract) (d : ℕ) : Option DtypeInfo := c.dtypes.val[d]?

def kindAt (c : TermContract) (d : ℕ) : Option DtypeKind := (infoAt c d).map (·.kind)

/-- The dtype comparisons and `is_finite` make, where the table holds it as a bool. -/
def boolDt (c : TermContract) : Option ℕ :=
  if kindAt c c.bool_dtype.val = some .Bool then some c.bool_dtype.val else none

def paramAt (c : TermContract) (t : Option Ty) : Option ParamContract := do
  let k ← idx (← intOf t) c.params.length
  c.params.val[k]?

/-- A side of a reduction state or a held value: 0 or 1. -/
def SideOk (t : Option Ty) : Prop := intOf t = some 0 ∨ intOf t = some 1

instance (t : Option Ty) : Decidable (SideOk t) := by unfold SideOk; infer_instance

/-- Whether a reduction's axes child is its entry's axes. -/
def AxesMatch (t : Option Ty) (axes : List ℕ) : Prop :=
  t = some .empty ∧ axes = [] ∨ t = some (.ints (axes.map Int.ofNat))

instance (t : Option Ty) (axes : List ℕ) : Decidable (AxesMatch t axes) := by
  unfold AxesMatch; infer_instance

/-! ## The rules -/

/-- A binary node's dtype (`naryop_dtype_rule`, `_pow_dtype_rule`): its operands' kinds, and the
dtype its `mul` entry fixes (`out`, which exempts the operands from sharing one), else its first
operand's. -/
def binaryDt (c : TermContract) (p : BinaryPrim) (l r : ℕ) (out : Option Std.U32) : Option ℕ := do
  let lk ← kindAt c l
  let rk ← kindAt c r
  let d ← match out with
    | some d => (kindAt c d.val).map fun _ => d.val
    | none => some l
  if binaryKindsOk p lk rk (out.isSome || l == r) then some d else none

/-- `bitcast_convert_type` (`_bitcast_convert_type_shape_rule` and `_dtype_rule`): a bool or
complex value only to its own dtype; equal widths keep the shape, a narrower result gains a
trailing axis of the ratio (where a `usize` counts the axes), a wider one consumes the trailing
axis (1 at rank 0) whose size times the operand's width is the result's. -/
def bitcastRule (c : TermContract) (x : Av) (target : Option Std.U32) : Option Ty := do
  let d := (← target).val
  let oi ← infoAt c x.2
  let ni ← infoAt c d
  let o := oi.bits.val
  let w := ni.bits.val
  if bitcastKindsOk oi.kind ni.kind (x.2 == d) then
    if o = w then some (.term (x.1, d))
    else if w < o then
      if x.1.length = Usize.max ∨ w = 0 then none else some (.term (x.1 ++ [o / w], d))
    else if x.1.getLastD 1 * o = w then some (.term (x.1.dropLast, d))
    else none
  else none

/-- A unary node's type: the primitive's dtype class, and its result (`is_finite` a bool, `abs`
of a complex its real dtype, `bitcast_convert_type` by widths, every other the operand's). -/
def unaryRule (c : TermContract) (p : UnaryPrim) (x : Av) (pc : ParamContract) : Option Ty := do
  let k ← kindAt c x.2
  if unaryAcceptsK p k pc.exponent.val then
    match p with
    | .IsFinite => some (.term (x.1, ← boolDt c))
    | .Abs => match k with
      | .Complex =>
        let r := (← infoAt c x.2).real.val
        if kindAt c r = some .Float then some (.term (x.1, r)) else none
      | _ => some (.term x)
    | .BitcastConvertType => bitcastRule c x pc.out_dtype
    | _ => some (.term x)
  else none

/-- A shape primitive's result shape from its entry's `dims` and `axes` (a reshape between
shapes of fewer than 2^128 elements). -/
def shapedRule (p : ShapedPrim) (x : List ℕ) (pc : ParamContract) : Option (List ℕ) :=
  match p with
  | .BroadcastInDim => broadcastInDimShape x (vdims pc.dims) (vdims pc.axes)
  | .Reshape =>
    if x.prod < 2 ^ 128 ∧ (vdims pc.dims).prod < 2 ^ 128 then
      reshapeShape x (vdims pc.dims) (vdims pc.axes)
    else none
  | .Transpose => transposeShape x (vdims pc.axes)
  | .Squeeze => squeezeShape x (vdims pc.axes)

/-- `dot_general`: the operands' dtypes are its entry's, and its shape rule (for operands whose
ranks fit in a `usize` together). -/
def dotRule (l r : Av) (d : DotContract) : Option Ty :=
  if l.2 = d.lhs_dtype.val ∧ r.2 = d.rhs_dtype.val ∧ l.1.length + r.1.length ≤ Usize.max then
    (dotShape l.1 r.1 (vdims d.lhs_batch) (vdims d.rhs_batch) (vdims d.lhs_contracted)
      (vdims d.rhs_contracted)).map fun dims => .term (dims, d.made_dtype.val)
  else none

/-- JAX's type of one `Term`-language node from its children's (`kid k` the type of child `k`). -/
def termRule (c : TermContract) (strs : ℕ) (tys : List Ty) (op : CheckedOp) (ch : List ℕ) :
    Option Ty :=
  let kid := fun k : ℕ => tys[ch[k]!]?
  match op with
  | .IntLit v => if ch.length = 0 then some (.int v.val) else none
  | .FloatLit _ => if ch.length = 0 then some .float else none
  | .StrLit s => if ch.length = 0 ∧ s.val < strs then some .str else none
  | .VecEmpty => if ch.length = 0 then some .empty else none
  | .VecOf => vecRule (ch.map (tys[·]?))
  | .TermLeaf => if ch.length = 1 then do
      let k ← idx (← intOf (kid 0)) c.leaves.length
      some (.term (av (← c.leaves.val[k]?)))
    else none
  | .TermLiteral => if ch.length = 1 then do
      let k ← idx (← intOf (kid 0)) c.literals.length
      some (.term (av (← c.literals.val[k]?)))
    else none
  | .TermBinary p => if ch.length = 3 then do
      let l ← termOf (kid 0)
      let r ← termOf (kid 1)
      let pc ← paramAt c (kid 2)
      if binaryBindsP c.rescaled.val p pc.prim then
        match pc.prim with
        | .AddAny => if l = r then some (.term l) else none
        | _ => do
          let d ← binaryDt c p l.2 r.2 (mulOut pc)
          (broadcast2 l.1 r.1).map fun dims => .term (dims, d)
      else none
    else none
  | .TermCompare p => if ch.length = 3 then do
      let l ← termOf (kid 0)
      let r ← termOf (kid 1)
      let pc ← paramAt c (kid 2)
      if compareBindsP p pc.prim then
        let lk ← kindAt c l.2
        let rk ← kindAt c r.2
        if compareAcceptsK p lk && compareAcceptsK p rk && l.2 == r.2 then
          let b ← boolDt c
          (broadcast2 l.1 r.1).map fun dims => .term (dims, b)
        else none
      else none
    else none
  | .TermUnary p => if ch.length = 2 then do
      let x ← termOf (kid 0)
      let pc ← paramAt c (kid 1)
      if unaryBindsP p pc.prim then unaryRule c p x pc else none
    else none
  | .TermSelect => if ch.length = 3 then do
      let w ← termOf (kid 0)
      let f ← termOf (kid 1)
      let t ← termOf (kid 2)
      if isBoolOrIntK (← kindAt c w.2) && f.2 == t.2 then
        (selectShape w.1 f.1 t.1).map fun dims => .term (dims, f.2)
      else none
    else none
  | .TermClamp => if ch.length = 3 then do
      let lo ← termOf (kid 0)
      let x ← termOf (kid 1)
      let hi ← termOf (kid 2)
      if isAnyK (← kindAt c x.2) && lo.2 == x.2 && hi.2 == x.2 then
        (clampShape lo.1 x.1 hi.1).map fun dims => .term (dims, x.2)
      else none
    else none
  | .TermConvert => if ch.length = 2 then do
      let x ← termOf (kid 0)
      let pc ← paramAt c (kid 1)
      match pc.prim, pc.out_dtype with
      | .Convert, some d =>
        if isAnyK (← kindAt c x.2) && isAnyK (← kindAt c d.val) then
          some (.term (x.1, d.val))
        else none
      | _, _ => none
    else none
  | .TermShaped p => if ch.length = 2 then do
      let x ← termOf (kid 0)
      let pc ← paramAt c (kid 1)
      if shapedBindsP p pc.prim then
        (shapedRule p x.1 pc).map fun dims => .term (dims, x.2)
      else none
    else none
  | .TermReduce p => if ch.length = 3 then do
      let x ← termOf (kid 0)
      let pc ← paramAt c (kid 2)
      if reduceBindsP p pc.prim ∧ AxesMatch (kid 1) (vdims pc.axes) then
        if reduceAcceptsK p (← kindAt c x.2) then
          (reduceShape x.1 (vdims pc.axes)).map fun dims => .term (dims, x.2)
        else none
      else none
    else none
  | .TermDot => if ch.length = 3 then do
      let l ← termOf (kid 0)
      let r ← termOf (kid 1)
      let pc ← paramAt c (kid 2)
      match pc.prim, pc.dot with
      | .Dot, some d => dotRule l r d
      | _, _ => none
    else none
  | .TermState => if ch.length = 2 ∧ SideOk (kid 1) then do
      let k ← idx (← intOf (kid 0)) c.states.length
      some (.term (av (← c.states.val[k]?)))
    else none
  | .TermHeld =>
    if c.markers ∧ ch.length = 2 ∧ SideOk (kid 1) then (termOf (kid 0)).map .term else none
  | .TermStepped | .TermMerged | .TermFinished =>
    if c.markers ∧ ch.length = 1 then (termOf (kid 0)).map .term else none
  | .TermBundle => if ch.length = 1 then
      match kid 0 with
      | some .empty => some (.bundle [])
      | some (.terms avs) => some (.bundle avs)
      | _ => none
    else none
  | _ => none

/-- Whether a root's type is the frozen roots': a bundle of them (and, where the contract allows
trailing roots, any others after them), or a single term that is the one root (or any term, with
trailing roots allowed and no frozen root). -/
def RootOk (c : TermContract) : Ty → Prop
  | .bundle avs =>
    let rs := c.roots.val.map av
    avs.take rs.length = rs ∧ rs.length ≤ avs.length ∧ (c.trailing_roots ∨ avs.length = rs.length)
  | .term a =>
    (c.roots.val = [] ∧ c.trailing_roots) ∨ c.roots.val.map av = [a]
  | _ => False

/-! ## The layout -/

/-- An index array of spans over `len` entries: it starts at 0, never decreases, and ends at
`len`. -/
def SpansOk (ip : List ℕ) (len : ℕ) : Prop :=
  ip ≠ [] ∧ ip[0]? = some 0 ∧ ip.getLast? = some len ∧ ∀ k, k + 1 < ip.length → ip[k]! ≤ ip[k + 1]!

/-- Node `i`'s children. -/
def childrenOf (dag : CheckedDag) (i : ℕ) : List ℕ :=
  let ip := vdims dag.child_indptr
  ((vdims dag.child_indices).drop ip[i]!).take (ip[i + 1]! - ip[i]!)

/-- The DAG's spans are well formed, its root is a node, and every child precedes its node. -/
def Layout (dag : CheckedDag) : Prop :=
  dag.root.val < dag.ops.length ∧ SpansOk (vdims dag.child_indptr) dag.child_indices.length ∧
    dag.child_indptr.length = dag.ops.length + 1 ∧
    SpansOk (vdims dag.str_indptr) dag.str_bytes.length ∧
    ∀ i < dag.ops.length, ∀ c ∈ childrenOf dag i, c < i

/-- Node `i`'s type by `rule`, from the types `pre` of the nodes before it and its children. -/
def nodeRule (dag : CheckedDag) (rule : List Ty → CheckedOp → List ℕ → Option Ty) (i : ℕ)
    (pre : List Ty) : Option Ty :=
  (dag.ops.val[i]?).bind fun op => rule pre op (childrenOf dag i)

/-- `tys` is every node's type in order, each by `rule` from the types of the nodes before it, on
a well laid out DAG. -/
def Passes (dag : CheckedDag) (rule : List Ty → CheckedOp → List ℕ → Option Ty) (tys : List Ty) :
    Prop :=
  Layout dag ∧ tys.length = dag.ops.length ∧
    ∀ i < dag.ops.length, nodeRule dag rule i (tys.take i) = tys[i]?

/-! ## Phases -/

/-- The sides of reduction state a value reads: the first, the second. -/
abbrev Sd := Bool × Bool

def sd (s : Sides) : Sd := (s.first, s.second)

def sdOr (a b : Sd) : Sd := (a.1 || b.1, a.2 || b.2)

instance : Inhabited Sides := ⟨⟨false, false⟩⟩

/-- The side a `TermState` or `TermHeld` node reads, by its side atom. -/
def ownSides (dag : CheckedDag) (op : CheckedOp) (ch : List ℕ) : Sd :=
  match op with
  | .TermState | .TermHeld =>
    match ch with
    | [_, k] =>
      match dag.ops.val[k]? with
      | some (.IntLit v) => (v.val = 0, v.val = 1)
      | _ => (false, false)
    | _ => (false, false)
  | _ => (false, false)

/-- The sides node `i` reads: its own and its children's (each a node before it). -/
def readsOf (dag : CheckedDag) (i : ℕ) : Sd :=
  (childrenOf dag i).foldl (fun acc k => if k < i then sdOr acc (readsOf dag k) else acc)
    (match dag.ops.val[i]? with
     | some op => ownSides dag op (childrenOf dag i)
     | none => (false, false))
termination_by i

/-- The DAG's roots: a bundle's elements (its vector's children), or the root itself. -/
def rootNodes (dag : CheckedDag) : List ℕ :=
  match dag.ops.val[dag.root.val]? with
  | some .TermBundle =>
    match childrenOf dag dag.root.val with
    | v :: _ => childrenOf dag v
    | [] => []
  | _ => [dag.root.val]

/-- Whether reading `got` stays within the sides `allowed`. -/
def withinS (got allowed : Sd) : Bool := (!got.1 || allowed.1) && (!got.2 || allowed.2)

/-- Each root reads only the sides of state its phase does, where the contract declares them. -/
def PhaseOk (dag : CheckedDag) (c : TermContract) : Prop :=
  ∀ ss, c.root_sides = some ss → (rootNodes dag).length = ss.length ∧
    ∀ j < ss.length, withinS (readsOf dag (rootNodes dag)[j]!) (sd ss.val[j]!) = true

/-- `tys` is every node's type in order, by JAX's rules from its children's, on a well laid out
DAG whose root has the frozen roots' abstract values and whose roots read only the sides of state
their phases do. -/
def TermTyped (dag : CheckedDag) (c : TermContract) (tys : List Ty) : Prop :=
  Passes dag (termRule c (dag.str_indptr.length - 1)) tys ∧
    (∃ t, tys[dag.root.val]? = some t ∧ RootOk c t) ∧ PhaseOk dag c

/-! ## Sorts -/

/-- Whether a child's sort is one an argument wants: an integer, a float, a string, a token or a
chunk. -/
def wantedT : Want → Option Ty → Bool
  | .Int, some (.int _) => true
  | .Float, some .float => true
  | .Str, some .str => true
  | .Token, some .token => true
  | .Chunk, some .chunk => true
  | _, _ => false

/-- Whether the children at `ks` are, in number and in order, the sorts `ws`. -/
def fits (tys : List Ty) : List Want → List ℕ → Bool
  | [], [] => true
  | w :: ws, k :: ks => wantedT w tys[k]? && fits tys ws ks
  | _, _ => false

/-- Each constructor of a language: its arguments' sorts, and the sort it builds. -/
def signature : Language → CheckedOp → Option (List Want × Ty)
  | .Token, .TokenState | .Token, .TokenSecond | .Token, .TokenZero => some ([], .token)
  | .Token, .TokenValue => some ([.Int], .token)
  | .Token, .TokenLiteral => some ([.Float], .token)
  | .Token, .TokenScalar | .Token, .TokenColumn | .Token, .TokenRow | .Token, .TokenExp
  | .Token, .TokenExp2 => some ([.Token], .token)
  | .Token, .TokenPair | .Token, .TokenTimes | .Token, .TokenPlus | .Token, .TokenRead
  | .Token, .TokenApplied => some ([.Token, .Token], .token)
  | .Token, .AffineDecayed => some ([.Int, .Int, .Token, .Token, .Token], .affine)
  | .Token, .AffineDecayedAcross | .Token, .AffineCorrected | .Token, .AffineCorrectedBefore =>
    some ([.Int, .Int, .Token, .Token, .Token, .Token], .affine)
  | .Token, .AffineErasedBefore =>
    some ([.Int, .Int, .Token, .Token, .Token, .Token, .Token], .affine)
  | .Token, .AffineCoupled => some ([.Int, .Token, .Token, .Token, .Token, .Token, .Token], .affine)
  | .Token, .AffineReadout | .Token, .AffineApplied => some ([.Token, .Token], .affine)
  | .Chunk, .ChunkEntering | .Chunk, .ChunkPrefix | .Chunk, .ChunkAcrossPrefix => some ([], .chunk)
  | .Chunk, .ChunkToken => some ([.Str], .chunk)
  | .Chunk, .ChunkDecay | .Chunk, .ChunkAcross => some ([.Str, .Chunk], .chunk)
  | .Chunk, .ChunkLoop | .Chunk, .ChunkPlain | .Chunk, .ChunkOutputs | .Chunk, .ChunkState
  | .Chunk, .ChunkDoubled => some ([.Chunk], .chunk)
  | .Chunk, .ChunkPair | .Chunk, .ChunkRows | .Chunk, .ChunkTimes | .Chunk, .ChunkMatmul
  | .Chunk, .ChunkPlus | .Chunk, .ChunkMinus | .Chunk, .ChunkColumns | .Chunk, .ChunkApplied
  | .Chunk, .ChunkDecayed | .Chunk, .ChunkSolve | .Chunk, .ChunkSubstituted =>
    some ([.Chunk, .Chunk], .chunk)
  | .Chunk, .ChunkWeighed | .Chunk, .ChunkWritten => some ([.Chunk, .Chunk, .Chunk], .chunk)
  | .Chunk, .ChunkGram => some ([.Chunk, .Chunk, .Int, .Chunk], .chunk)
  | .Chunk, .ChunkSpread => some ([.Chunk, .Chunk, .Chunk, .Chunk], .chunk)
  | _, _ => none

/-- One `Token`/`Affine` or `Chunk` node's sort from its children's: an atom of its language (an
integer in both, a float in `Token`, a string of the table in `Chunk`) with no children, or a
constructor whose children are its signature's sorts. -/
def sortRule (lang : Language) (strs : ℕ) (tys : List Ty) (op : CheckedOp) (ch : List ℕ) :
    Option Ty :=
  match lang, op with
  | _, .IntLit v => if ch.length = 0 then some (.int v.val) else none
  | .Token, .FloatLit _ => if ch.length = 0 then some .float else none
  | .Chunk, .StrLit s => if ch.length = 0 ∧ s.val < strs then some .str else none
  | lang, op => (signature lang op).bind fun (ws, t) => if fits tys ws ch then some t else none

/-- A language's roots: a token or an affine form, or a chunk. -/
def RootSorted : Language → Ty → Prop
  | .Token, .token | .Token, .affine | .Chunk, .chunk => True
  | _, _ => False

/-- `tys` is every node's sort in order, on a well laid out DAG whose root has its language's
sort. -/
def Sorted (dag : CheckedDag) (lang : Language) (tys : List Ty) : Prop :=
  Passes dag (sortRule lang (dag.str_indptr.length - 1)) tys ∧
    ∃ t, tys[dag.root.val]? = some t ∧ RootSorted lang t

end Rime.Algebra
