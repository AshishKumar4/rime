//! The solver boundary's pure checking kernel: what Lean proves of the e-graph's and the MILP
//! solver's outputs (`rust/lean/Rime/Algebra`). Every function here is total over its inputs, reads
//! only slices and integers, and loops only with its exit in the loop condition, so Charon and
//! Aeneas extract it as it is.
//!
//! The shape rules are JAX's own (`jax/_src/lax/lax.py`): each returns `None` exactly where JAX's
//! rule raises, and `Rime.Algebra.Shapes` states them independently of this code.

/// `xs`, copied.
fn copy_dims(xs: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        out.push(xs[i]);
        i += 1;
    }
    out
}

/// One dimension of two broadcast operands: equal, or one of them `1` and the result the other
/// (`_try_broadcast_shapes`).
fn dim_join(a: usize, b: usize) -> Option<usize> {
    if a == b {
        Some(a)
    } else if a == 1 {
        Some(b)
    } else if b == 1 {
        Some(a)
    } else {
        None
    }
}

/// `broadcasting_shape_rule` for two operands: a rank-0 operand drops out; otherwise the ranks
/// agree and every dimension joins.
pub fn broadcast2(l: &[usize], r: &[usize]) -> Option<Vec<usize>> {
    if l.is_empty() {
        return Some(copy_dims(r));
    }
    if r.is_empty() {
        return Some(copy_dims(l));
    }
    if l.len() != r.len() {
        return None;
    }
    let mut out = Vec::new();
    let mut joined = true;
    let mut i = 0;
    while joined && i < l.len() {
        match dim_join(l[i], r[i]) {
            Some(d) => out.push(d),
            None => joined = false,
        }
        i += 1;
    }
    if joined { Some(out) } else { None }
}

/// Whether two shapes are equal.
fn same_dims(a: &[usize], b: &[usize]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() && a[i] == b[i] {
        i += 1;
    }
    i == a.len()
}

/// `_select_shape_rule`: the cases share a shape, and the predicate is a scalar or has it.
pub fn select_shape(which: &[usize], x: &[usize], y: &[usize]) -> Option<Vec<usize>> {
    if same_dims(x, y) && (which.is_empty() || same_dims(which, x)) {
        Some(copy_dims(x))
    } else {
        None
    }
}

/// `_clamp_shape_rule`: each bound a scalar or the operand's shape.
pub fn clamp_shape(lo: &[usize], x: &[usize], hi: &[usize]) -> Option<Vec<usize>> {
    if (lo.is_empty() || same_dims(lo, x)) && (hi.is_empty() || same_dims(hi, x)) {
        Some(copy_dims(x))
    } else {
        None
    }
}

/// Marks `axes` in a mask of `rank` axes over `marked`: `None` where an axis is out of range or
/// already marked (the axes of a reduction, a squeeze or a permutation are distinct and in range).
fn mark_axes(rank: usize, axes: &[usize], marked: Vec<bool>) -> Option<Vec<bool>> {
    let mut mask = marked;
    let mut fresh = true;
    let mut i = 0;
    while fresh && i < axes.len() {
        let ax = axes[i];
        if ax < rank && !mask[ax] {
            mask[ax] = true;
        } else {
            fresh = false;
        }
        i += 1;
    }
    if fresh { Some(mask) } else { None }
}

/// The dimensions of `xs` whose axes `mask` leaves unmarked, in order.
fn unmarked_dims(xs: &[usize], mask: &[bool]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut a = 0;
    while a < xs.len() {
        if !mask[a] {
            out.push(xs[a]);
        }
        a += 1;
    }
    out
}

/// `_reduce_op_shape_rule`: distinct in-range axes, removed.
// A match, not `Option::map`'s closure: Charon and Aeneas extract the match as it is.
#[allow(clippy::manual_map)]
pub fn reduce_shape(xs: &[usize], axes: &[usize]) -> Option<Vec<usize>> {
    match mark_axes(xs.len(), axes, vec![false; xs.len()]) {
        Some(mask) => Some(unmarked_dims(xs, &mask)),
        None => None,
    }
}

/// `_transpose_shape_rule`: `perm` a permutation of the axes, dimension `i` of the result the
/// operand's `perm[i]`.
pub fn transpose_shape(xs: &[usize], perm: &[usize]) -> Option<Vec<usize>> {
    if perm.len() != xs.len() {
        return None;
    }
    match mark_axes(xs.len(), perm, vec![false; xs.len()]) {
        Some(_) => {
            let mut out = Vec::new();
            let mut i = 0;
            while i < perm.len() {
                out.push(xs[perm[i]]);
                i += 1;
            }
            Some(out)
        }
        None => None,
    }
}

/// Whether every axis in `dims` (each below `xs.len()`) has size one.
fn all_unit(xs: &[usize], dims: &[usize]) -> bool {
    let mut i = 0;
    while i < dims.len() && xs[dims[i]] == 1 {
        i += 1;
    }
    i == dims.len()
}

/// `_compute_squeeze_shape`: distinct in-range axes of size one, removed.
pub fn squeeze_shape(xs: &[usize], dims: &[usize]) -> Option<Vec<usize>> {
    match mark_axes(xs.len(), dims, vec![false; xs.len()]) {
        Some(mask) => {
            if all_unit(xs, dims) {
                Some(unmarked_dims(xs, &mask))
            } else {
                None
            }
        }
        None => None,
    }
}

/// Whether each operand dimension is `1` or the target dimension it maps to
/// (`dims[i] < target.len()`, `dims.len() == xs.len()`).
fn fits_target(xs: &[usize], target: &[usize], dims: &[usize]) -> bool {
    let mut i = 0;
    while i < xs.len() && (xs[i] == 1 || xs[i] == target[dims[i]]) {
        i += 1;
    }
    i == xs.len()
}

/// `_broadcast_in_dim_shape_rule`: one distinct target axis per operand axis, each operand
/// dimension `1` or the target's.
pub fn broadcast_in_dim_shape(
    xs: &[usize],
    target: &[usize],
    dims: &[usize],
) -> Option<Vec<usize>> {
    if dims.len() != xs.len() {
        return None;
    }
    match mark_axes(target.len(), dims, vec![false; target.len()]) {
        Some(_) => {
            if fits_target(xs, target, dims) {
                Some(copy_dims(target))
            } else {
                None
            }
        }
        None => None,
    }
}

/// Whether some dimension of `xs` is zero.
fn has_zero(xs: &[usize]) -> bool {
    let mut i = 0;
    while i < xs.len() && xs[i] != 0 {
        i += 1;
    }
    i < xs.len()
}

/// The element count of `xs`, where a `u128` holds it (every array memory can hold): zero where a
/// dimension is, and otherwise the product, whose every prefix is then no larger.
fn element_count(xs: &[usize]) -> Option<u128> {
    if has_zero(xs) {
        return Some(0);
    }
    let mut prod: Option<u128> = Some(1);
    let mut i = 0;
    while i < xs.len() {
        prod = match prod {
            Some(p) => p.checked_mul(xs[i] as u128),
            None => None,
        };
        i += 1;
    }
    prod
}

/// `reshape`: `dimensions`, where given, a permutation of the operand's axes applied first; the
/// element counts agree.
pub fn reshape_shape(xs: &[usize], dims: &[usize], perm: &[usize]) -> Option<Vec<usize>> {
    let permuted = perm.is_empty() || transpose_shape(xs, perm).is_some();
    match (element_count(xs), element_count(dims)) {
        (Some(a), Some(b)) => {
            if permuted && a == b {
                Some(copy_dims(dims))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// `dims` read at each of `axes` (each below `dims.len()`).
fn dims_at(dims: &[usize], axes: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < axes.len() {
        out.push(dims[axes[i]]);
        i += 1;
    }
    out
}

/// `_dot_general_shape_computation` with its rule's checks: the batch and contracted axes pair up
/// with equal dimensions, distinct and in range on each side, and the result is the batch
/// dimensions, then the lhs's free dimensions, then the rhs's.
pub fn dot_shape(
    l: &[usize],
    r: &[usize],
    lb: &[usize],
    rb: &[usize],
    lc: &[usize],
    rc: &[usize],
) -> Option<Vec<usize>> {
    if lb.len() != rb.len() || lc.len() != rc.len() {
        return None;
    }
    let lmask = match mark_axes(l.len(), lb, vec![false; l.len()]) {
        Some(m) => mark_axes(l.len(), lc, m),
        None => None,
    };
    let rmask = match mark_axes(r.len(), rb, vec![false; r.len()]) {
        Some(m) => mark_axes(r.len(), rc, m),
        None => None,
    };
    match (lmask, rmask) {
        (Some(lm), Some(rm)) => {
            let batch = dims_at(l, lb);
            if same_dims(&batch, &dims_at(r, rb)) && same_dims(&dims_at(l, lc), &dims_at(r, rc)) {
                let mut out = batch;
                let lfree = unmarked_dims(l, &lm);
                let rfree = unmarked_dims(r, &rm);
                let mut i = 0;
                while i < lfree.len() {
                    out.push(lfree[i]);
                    i += 1;
                }
                let mut j = 0;
                while j < rfree.len() {
                    out.push(rfree[j]);
                    j += 1;
                }
                Some(out)
            } else {
                None
            }
        }
        _ => None,
    }
}

// The typing pass: a proposed DAG against the contract frozen before saturation. Every node's
// abstract value is JAX's rule for its primitive applied to its children's (`lax.py`'s dtype and
// shape rules), every leaf, literal, state and parameter reads the frozen tables, and the root
// has the frozen roots' abstract values.

/// A dtype's kind, as JAX's dtype classes split them. No arithmetic takes an `Extended` dtype
/// (`dtypes.extended`: a PRNG key) or an `Opaque` one (`float0`, a void dtype, an effect token);
/// `eq` and `ne` take an extended one, never an opaque one; the shape primitives pass both through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtypeKind {
    Bool,
    Int,
    Uint,
    Float,
    Complex,
    Extended,
    Opaque,
}

/// One interned dtype: its kind, its width in bits (`itemsize_bits`), and a complex one's real
/// dtype (`abs`'s result).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtypeInfo {
    pub kind: DtypeKind,
    pub bits: u32,
    pub real: u32,
}

/// An array's abstract value: its dimensions and its interned dtype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aval {
    pub dims: Vec<usize>,
    pub dtype: u32,
}

/// `TermBinary`'s primitives: JAX's, and the contracted `fadd`/`fsub`/`fmul` (bound as `add`,
/// `sub`, `mul`) and the derived walk's `rescale` (bound as its exponential).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryPrim {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Atan2,
    Rem,
    Nextafter,
    Pow,
    And,
    Or,
    Xor,
    Fadd,
    Fsub,
    Fmul,
    Rescale,
}

/// `TermCompare`'s primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparePrim {
    Lt,
    Le,
    Eq,
    Ne,
    Ge,
    Gt,
}

/// `TermUnary`'s primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryPrim {
    Sign,
    IntegerPow,
    Square,
    ErfInv,
    IsFinite,
    OptimizationBarrier,
    BitcastConvertType,
    Neg,
    Abs,
    Exp,
    Exp2,
    Log,
    Log2,
    Log1p,
    Expm1,
    Sqrt,
    Rsqrt,
    Tanh,
    Logistic,
    Sin,
    Cos,
    Erf,
    Floor,
    Ceil,
    Round,
    Not,
}

/// `TermShaped`'s primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedPrim {
    BroadcastInDim,
    Reshape,
    Transpose,
    Squeeze,
}

/// `TermReduce`'s monoids (`reduce_sum`, `reduce_max`, `reduce_min`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReducePrim {
    Sum,
    Max,
    Min,
}

/// The primitive a parameter entry binds (`Region.params`): what lowering a node that names the
/// entry executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamPrim {
    Binary(BinaryPrim),
    Compare(ComparePrim),
    Unary(UnaryPrim),
    Shaped(ShapedPrim),
    Reduce(ReducePrim),
    Convert,
    Dot,
    /// `add_any` (`ad_util.add_jaxvals_p`), the sum of two tangents a `TermBinary(Add)` labels
    /// (and `Fadd`, once contracted): operands of one shape and dtype (`add_abstract`'s
    /// `typematch`, whose placement the producer keeps), never broadcast.
    AddAny,
}

/// `dot_general`'s dimension numbers and dtypes as its equation states them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotContract {
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_contracted: Vec<usize>,
    pub rhs_contracted: Vec<usize>,
    pub lhs_dtype: u32,
    pub rhs_dtype: u32,
    pub made_dtype: u32,
}

/// One parameter entry, frozen before saturation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamContract {
    pub prim: ParamPrim,
    /// `reduce_*`'s `axes`, `transpose`'s `permutation`, `squeeze`'s `dimensions`,
    /// `broadcast_in_dim`'s `broadcast_dimensions`, `reshape`'s `dimensions` (empty where none).
    pub axes: Vec<usize>,
    /// `broadcast_in_dim`'s `shape`, `reshape`'s `new_sizes`.
    pub dims: Vec<usize>,
    /// The result dtype the entry's equation fixes: `convert_element_type`'s and
    /// `bitcast_convert_type`'s `new_dtype`, `mul`'s `out_dtype`.
    pub out_dtype: Option<u32>,
    /// `integer_pow`'s `y`.
    pub exponent: i64,
    /// `dot_general`'s.
    pub dot: Option<DotContract>,
}

/// The sides of reduction state a value reads: the first (the running value) and the second (a
/// merge's other operand).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sides {
    pub first: bool,
    pub second: bool,
}

/// What a `Term` DAG is checked against, frozen before saturation: the interned dtypes (`bool_dtype`
/// the one comparisons make), each leaf's, literal's and reduction state's abstract value (dense
/// by index), the parameter entries, and the roots' abstract values; with `trailing_roots`, a
/// bundle may carry further roots after them (a derivation's helpers), each still typed. A
/// derivation also declares the exponentials its `rescale` binds (`rescaled`, none outside a
/// rescaled one), whether its markers (`TermHeld`, `TermStepped`, `TermMerged`, `TermFinished`)
/// may appear, and the sides of state each of its roots' phase reads (`root_sides`: a reduction
/// none, a step or a finish the first, a merge both).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermContract {
    pub dtypes: Vec<DtypeInfo>,
    pub bool_dtype: u32,
    pub leaves: Vec<Aval>,
    pub literals: Vec<Aval>,
    pub states: Vec<Aval>,
    pub params: Vec<ParamContract>,
    pub roots: Vec<Aval>,
    pub trailing_roots: bool,
    pub rescaled: Vec<UnaryPrim>,
    pub markers: bool,
    pub root_sides: Option<Vec<Sides>>,
}

/// Every extractable constructor of `Term`, `Token`/`Affine` and `Chunk`, with the atoms and
/// vectors: a closed set (no `FormOf`, which no extraction makes). An atom holds its value: an
/// integer, a float's bits verbatim, a string's index in the DAG's string table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckedOp {
    IntLit(i64),
    FloatLit(u64),
    StrLit(u32),
    VecEmpty,
    VecOf,
    TermLeaf,
    TermLiteral,
    TermBinary(BinaryPrim),
    TermCompare(ComparePrim),
    TermUnary(UnaryPrim),
    TermSelect,
    TermClamp,
    TermConvert,
    TermShaped(ShapedPrim),
    TermReduce(ReducePrim),
    TermDot,
    TermState,
    TermHeld,
    TermStepped,
    TermMerged,
    TermFinished,
    TermBundle,
    TokenState,
    TokenSecond,
    TokenPair,
    TokenValue,
    TokenLiteral,
    TokenZero,
    TokenScalar,
    TokenColumn,
    TokenRow,
    TokenTimes,
    TokenPlus,
    TokenRead,
    TokenApplied,
    TokenExp,
    TokenExp2,
    AffineDecayed,
    AffineDecayedAcross,
    AffineCorrected,
    AffineErasedBefore,
    AffineCorrectedBefore,
    AffineCoupled,
    AffineReadout,
    AffineApplied,
    ChunkToken,
    ChunkEntering,
    ChunkPrefix,
    ChunkDecay,
    ChunkAcrossPrefix,
    ChunkAcross,
    ChunkLoop,
    ChunkPlain,
    ChunkPair,
    ChunkOutputs,
    ChunkState,
    ChunkGram,
    ChunkRows,
    ChunkTimes,
    ChunkMatmul,
    ChunkPlus,
    ChunkMinus,
    ChunkSpread,
    ChunkWeighed,
    ChunkColumns,
    ChunkApplied,
    ChunkDecayed,
    ChunkWritten,
    ChunkSolve,
    ChunkDoubled,
    ChunkSubstituted,
}

/// A proposed DAG: node `i`'s children are `child_indices[child_indptr[i]..child_indptr[i + 1]]`,
/// string `s` is `str_bytes[str_indptr[s]..str_indptr[s + 1]]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedDag {
    pub ops: Vec<CheckedOp>,
    pub child_indptr: Vec<usize>,
    pub child_indices: Vec<usize>,
    pub str_bytes: Vec<u8>,
    pub str_indptr: Vec<usize>,
    pub root: usize,
}

/// A checked node's sort, with a term's abstract value and an integer's value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeType {
    Int(i64),
    Float,
    Str,
    Empty,
    Ints(Vec<i64>),
    Terms(Vec<Aval>),
    Term(Aval),
    Bundle(Vec<Aval>),
    Token,
    Affine,
    Chunk,
}

/// What a rejected node violates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// The child or string spans are malformed, or a child does not precede its node.
    Layout,
    /// There is no node, or the root is not one.
    Root,
    Arity,
    /// A child of the wrong sort, or an operator outside the checked language.
    Sort,
    /// A string atom outside the string table.
    Str,
    /// A leaf, literal or state index outside its table, or a side other than 0 or 1.
    Index,
    /// A parameter index outside the table, or an entry that binds another primitive.
    Param,
    /// A dtype JAX's rule rejects, or one the table does not hold.
    Dtype,
    /// Shapes JAX's rule rejects.
    Shape,
    /// The root's abstract values are not the frozen roots'.
    Roots,
    /// A derivation marker outside a derivation, or a root reading a side of state its phase
    /// does not.
    Phase,
}

/// The node a check rejects and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rejected {
    pub node: usize,
    pub fault: Fault,
}

/// Whether `indptr` starts at 0, never decreases, and ends at `len`.
pub(super) fn spans_ok(indptr: &[usize], len: usize) -> bool {
    if indptr.is_empty() || indptr[0] != 0 || indptr[indptr.len() - 1] != len {
        return false;
    }
    let mut k = 1;
    while k < indptr.len() && indptr[k - 1] <= indptr[k] {
        k += 1;
    }
    k == indptr.len()
}

/// Whether every entry of `indices[start..end]` (in range) is below `node`.
fn children_before(indices: &[usize], start: usize, end: usize, node: usize) -> bool {
    let mut k = start;
    while k < end && indices[k] < node {
        k += 1;
    }
    k >= end
}

/// The DAG's spans are well formed, its root is a node, and every child precedes its node, so the
/// nodes are in topological order and the DAG is acyclic.
pub fn check_layout(dag: &CheckedDag) -> Result<(), Rejected> {
    let n = dag.ops.len();
    if dag.root >= n {
        return Err(Rejected {
            node: dag.root,
            fault: Fault::Root,
        });
    }
    if !spans_ok(&dag.child_indptr, dag.child_indices.len()) || dag.child_indptr.len() - 1 != n {
        return Err(Rejected {
            node: 0,
            fault: Fault::Layout,
        });
    }
    if !spans_ok(&dag.str_indptr, dag.str_bytes.len()) {
        return Err(Rejected {
            node: 0,
            fault: Fault::Layout,
        });
    }
    let mut i = 0;
    while i < n
        && children_before(
            &dag.child_indices,
            dag.child_indptr[i],
            dag.child_indptr[i + 1],
            i,
        )
    {
        i += 1;
    }
    if i < n {
        return Err(Rejected {
            node: i,
            fault: Fault::Layout,
        });
    }
    Ok(())
}

fn arity(ch: &[usize], count: usize) -> Result<(), Fault> {
    if ch.len() == count {
        Ok(())
    } else {
        Err(Fault::Arity)
    }
}

fn int_at(types: &[NodeType], c: usize) -> Result<i64, Fault> {
    match &types[c] {
        NodeType::Int(v) => Ok(*v),
        _ => Err(Fault::Sort),
    }
}

fn term_at(types: &[NodeType], c: usize) -> Result<&Aval, Fault> {
    match &types[c] {
        NodeType::Term(a) => Ok(a),
        _ => Err(Fault::Sort),
    }
}

/// `v` as an index below `len`.
pub(crate) fn index_of(v: i64, len: usize) -> Option<usize> {
    if v >= 0 && (v as u64) < (len as u64) {
        Some(v as u64 as usize)
    } else {
        None
    }
}

/// A side of a reduction state: 0 or 1.
fn side_ok(side: i64) -> Result<(), Fault> {
    if side == 0 || side == 1 {
        Ok(())
    } else {
        Err(Fault::Index)
    }
}

fn info_of(c: &TermContract, dtype: u32) -> Result<DtypeInfo, Fault> {
    if (dtype as usize) < c.dtypes.len() {
        Ok(c.dtypes[dtype as usize])
    } else {
        Err(Fault::Dtype)
    }
}

fn kind_of(c: &TermContract, dtype: u32) -> Result<DtypeKind, Fault> {
    match info_of(c, dtype) {
        Ok(info) => Ok(info.kind),
        Err(f) => Err(f),
    }
}

/// The dtype comparisons and `is_finite` make.
fn bool_dtype(c: &TermContract) -> Result<u32, Fault> {
    match kind_of(c, c.bool_dtype) {
        Ok(DtypeKind::Bool) => Ok(c.bool_dtype),
        _ => Err(Fault::Dtype),
    }
}

/// `np.integer`.
fn is_int(k: DtypeKind) -> bool {
    matches!(k, DtypeKind::Int | DtypeKind::Uint)
}

/// `np.inexact`.
fn is_inexact(k: DtypeKind) -> bool {
    matches!(k, DtypeKind::Float | DtypeKind::Complex)
}

/// `_num`.
fn is_num(k: DtypeKind) -> bool {
    matches!(
        k,
        DtypeKind::Int | DtypeKind::Uint | DtypeKind::Float | DtypeKind::Complex
    )
}

/// `_any`: every kind but an opaque one.
fn is_any(k: DtypeKind) -> bool {
    !matches!(k, DtypeKind::Extended | DtypeKind::Opaque)
}

/// `_ordered`.
fn is_ordered(k: DtypeKind) -> bool {
    matches!(
        k,
        DtypeKind::Bool | DtypeKind::Int | DtypeKind::Uint | DtypeKind::Float
    )
}

/// `_bool_or_int`.
fn is_bool_or_int(k: DtypeKind) -> bool {
    matches!(k, DtypeKind::Bool | DtypeKind::Int | DtypeKind::Uint)
}

fn is_float(k: DtypeKind) -> bool {
    matches!(k, DtypeKind::Float)
}

pub(super) fn binary_code(p: BinaryPrim) -> u8 {
    match p {
        BinaryPrim::Add => 0,
        BinaryPrim::Sub => 1,
        BinaryPrim::Mul => 2,
        BinaryPrim::Div => 3,
        BinaryPrim::Max => 4,
        BinaryPrim::Min => 5,
        BinaryPrim::Atan2 => 6,
        BinaryPrim::Rem => 7,
        BinaryPrim::Nextafter => 8,
        BinaryPrim::Pow => 9,
        BinaryPrim::And => 10,
        BinaryPrim::Or => 11,
        BinaryPrim::Xor => 12,
        BinaryPrim::Fadd => 13,
        BinaryPrim::Fsub => 14,
        BinaryPrim::Fmul => 15,
        BinaryPrim::Rescale => 16,
    }
}

pub(super) fn compare_code(p: ComparePrim) -> u8 {
    match p {
        ComparePrim::Lt => 0,
        ComparePrim::Le => 1,
        ComparePrim::Eq => 2,
        ComparePrim::Ne => 3,
        ComparePrim::Ge => 4,
        ComparePrim::Gt => 5,
    }
}

pub(super) fn unary_code(p: UnaryPrim) -> u8 {
    match p {
        UnaryPrim::Sign => 0,
        UnaryPrim::IntegerPow => 1,
        UnaryPrim::Square => 2,
        UnaryPrim::ErfInv => 3,
        UnaryPrim::IsFinite => 4,
        UnaryPrim::OptimizationBarrier => 5,
        UnaryPrim::BitcastConvertType => 6,
        UnaryPrim::Neg => 7,
        UnaryPrim::Abs => 8,
        UnaryPrim::Exp => 9,
        UnaryPrim::Exp2 => 10,
        UnaryPrim::Log => 11,
        UnaryPrim::Log2 => 12,
        UnaryPrim::Log1p => 13,
        UnaryPrim::Expm1 => 14,
        UnaryPrim::Sqrt => 15,
        UnaryPrim::Rsqrt => 16,
        UnaryPrim::Tanh => 17,
        UnaryPrim::Logistic => 18,
        UnaryPrim::Sin => 19,
        UnaryPrim::Cos => 20,
        UnaryPrim::Erf => 21,
        UnaryPrim::Floor => 22,
        UnaryPrim::Ceil => 23,
        UnaryPrim::Round => 24,
        UnaryPrim::Not => 25,
    }
}

pub(super) fn shaped_code(p: ShapedPrim) -> u8 {
    match p {
        ShapedPrim::BroadcastInDim => 0,
        ShapedPrim::Reshape => 1,
        ShapedPrim::Transpose => 2,
        ShapedPrim::Squeeze => 3,
    }
}

pub(super) fn reduce_code(p: ReducePrim) -> u8 {
    match p {
        ReducePrim::Sum => 0,
        ReducePrim::Max => 1,
        ReducePrim::Min => 2,
    }
}

/// Whether a derivation declares `rescale` bound as the exponential `u`.
fn rescales(c: &TermContract, u: UnaryPrim) -> bool {
    let mut i = 0;
    while i < c.rescaled.len() && unary_code(c.rescaled[i]) != unary_code(u) {
        i += 1;
    }
    i < c.rescaled.len()
}

/// Whether a `TermBinary(prim)` node may name an entry binding `bound`: its own primitive, the
/// plain one a contracted primitive is bound as, `add_any` for `add` (or `fadd`), or the
/// exponential the derivation declares its `rescale` as.
fn binary_binds(c: &TermContract, prim: BinaryPrim, bound: ParamPrim) -> bool {
    match (prim, bound) {
        (BinaryPrim::Fadd, ParamPrim::Binary(q)) => binary_code(q) == binary_code(BinaryPrim::Add),
        (BinaryPrim::Fsub, ParamPrim::Binary(q)) => binary_code(q) == binary_code(BinaryPrim::Sub),
        (BinaryPrim::Fmul, ParamPrim::Binary(q)) => binary_code(q) == binary_code(BinaryPrim::Mul),
        (BinaryPrim::Add | BinaryPrim::Fadd, ParamPrim::AddAny) => true,
        (BinaryPrim::Rescale, ParamPrim::Unary(u)) => {
            (unary_code(u) == unary_code(UnaryPrim::Exp)
                || unary_code(u) == unary_code(UnaryPrim::Exp2))
                && rescales(c, u)
        }
        (BinaryPrim::Rescale, _) => false,
        (_, ParamPrim::Binary(q)) => binary_code(q) == binary_code(prim),
        _ => false,
    }
}

/// The kinds a binary primitive takes at each operand (`pow`'s second operand aside).
fn binary_accepts(prim: BinaryPrim, k: DtypeKind) -> bool {
    match prim {
        BinaryPrim::Add
        | BinaryPrim::Sub
        | BinaryPrim::Mul
        | BinaryPrim::Div
        | BinaryPrim::Fadd
        | BinaryPrim::Fsub
        | BinaryPrim::Fmul => is_num(k),
        BinaryPrim::Max | BinaryPrim::Min => is_any(k),
        BinaryPrim::Atan2 | BinaryPrim::Pow | BinaryPrim::Rescale => is_inexact(k),
        BinaryPrim::Rem => matches!(k, DtypeKind::Int | DtypeKind::Uint | DtypeKind::Float),
        BinaryPrim::Nextafter => is_float(k),
        BinaryPrim::And | BinaryPrim::Or | BinaryPrim::Xor => is_bool_or_int(k),
    }
}

/// Whether operands of kinds `lk` and `rk` fit `standard_naryop`'s dtype rule
/// (`naryop_dtype_rule`), or `pow`'s (`_pow_dtype_rule`); `same` where they pass its
/// `check_same_dtypes` (one dtype, or an entry fixing the result's).
fn binary_kinds_ok(prim: BinaryPrim, lk: DtypeKind, rk: DtypeKind, same: bool) -> bool {
    match prim {
        BinaryPrim::Pow => is_inexact(lk) && is_num(rk) && (is_int(rk) || same),
        _ => binary_accepts(prim, lk) && binary_accepts(prim, rk) && same,
    }
}

/// The result dtype a `mul` entry fixes (`out_dtype`), which only `mul` binds.
fn mul_out(p: &ParamContract) -> Option<u32> {
    match p.prim {
        ParamPrim::Binary(BinaryPrim::Mul) => p.out_dtype,
        _ => None,
    }
}

/// A binary node's dtype: the one its `mul` entry fixes (`out`, which exempts the operands from
/// sharing a dtype), else its first operand's (`input_dtype`, `_pow_dtype_rule`).
fn binary_dtype(
    c: &TermContract,
    prim: BinaryPrim,
    l: u32,
    r: u32,
    out: Option<u32>,
) -> Result<u32, Fault> {
    let lk = kind_of(c, l)?;
    let rk = kind_of(c, r)?;
    match out {
        Some(d) => {
            kind_of(c, d)?;
            if binary_kinds_ok(prim, lk, rk, true) {
                Ok(d)
            } else {
                Err(Fault::Dtype)
            }
        }
        None => {
            if binary_kinds_ok(prim, lk, rk, l == r) {
                Ok(l)
            } else {
                Err(Fault::Dtype)
            }
        }
    }
}

/// The kinds a comparison takes: `eq` and `ne` any or an extended one (`allow_extended_dtype`,
/// never an opaque one such as `float0`), the orderings `_ordered`.
fn compare_accepts(prim: ComparePrim, k: DtypeKind) -> bool {
    match prim {
        ComparePrim::Eq | ComparePrim::Ne => is_any(k) || matches!(k, DtypeKind::Extended),
        ComparePrim::Lt | ComparePrim::Le | ComparePrim::Ge | ComparePrim::Gt => is_ordered(k),
    }
}

/// Whether a comparison node may name an entry binding `bound`: its own primitive.
fn compare_binds(prim: ComparePrim, bound: ParamPrim) -> bool {
    match bound {
        ParamPrim::Compare(q) => compare_code(q) == compare_code(prim),
        _ => false,
    }
}

fn unary_binds(prim: UnaryPrim, bound: ParamPrim) -> bool {
    match bound {
        ParamPrim::Unary(q) => unary_code(q) == unary_code(prim),
        _ => false,
    }
}

fn shaped_binds(prim: ShapedPrim, bound: ParamPrim) -> bool {
    match bound {
        ParamPrim::Shaped(q) => shaped_code(q) == shaped_code(prim),
        _ => false,
    }
}

fn reduce_binds(prim: ReducePrim, bound: ParamPrim) -> bool {
    match bound {
        ParamPrim::Reduce(q) => reduce_code(q) == reduce_code(prim),
        _ => false,
    }
}

/// A `convert_element_type` entry's `new_dtype`.
fn convert_target(p: &ParamContract) -> Option<u32> {
    match (p.prim, p.out_dtype) {
        (ParamPrim::Convert, Some(d)) => Some(d),
        _ => None,
    }
}

/// A `dot_general` entry's dimension numbers and dtypes.
fn dot_of(p: &ParamContract) -> Option<&DotContract> {
    match (p.prim, &p.dot) {
        (ParamPrim::Dot, Some(d)) => Some(d),
        _ => None,
    }
}

/// The kinds a reduction takes: `reduce_sum` numbers (`_reduce_number_dtype_rule`), `reduce_max`
/// and `reduce_min` any (`input_dtype`).
fn reduce_accepts(prim: ReducePrim, k: DtypeKind) -> bool {
    match prim {
        ReducePrim::Sum => is_num(k),
        ReducePrim::Max | ReducePrim::Min => is_any(k),
    }
}

/// A bool or complex dtype, which `bitcast_convert_type` keeps.
fn is_fixed(k: DtypeKind) -> bool {
    matches!(k, DtypeKind::Bool | DtypeKind::Complex)
}

/// Whether `bitcast_convert_type` takes an operand of kind `old` to kind `new` (of the operand's
/// own dtype where `same`): neither opaque, and a bool or complex one only to its own dtype.
fn bitcast_kinds_ok(old: DtypeKind, new: DtypeKind, same: bool) -> bool {
    is_any(old) && is_any(new) && (same || !(is_fixed(old) || is_fixed(new)))
}

/// The kinds a unary primitive takes (`standard_unop`'s classes; `integer_pow` no integer at a
/// negative exponent; `abs` signed integers, floats and complexes).
fn unary_accepts(prim: UnaryPrim, k: DtypeKind, exponent: i64) -> bool {
    match prim {
        UnaryPrim::Sign | UnaryPrim::Neg | UnaryPrim::Square => is_num(k),
        UnaryPrim::IntegerPow => is_num(k) && !(exponent < 0 && is_int(k)),
        UnaryPrim::ErfInv
        | UnaryPrim::Erf
        | UnaryPrim::Floor
        | UnaryPrim::Ceil
        | UnaryPrim::Round
        | UnaryPrim::IsFinite => is_float(k),
        UnaryPrim::OptimizationBarrier | UnaryPrim::BitcastConvertType => true,
        UnaryPrim::Exp
        | UnaryPrim::Exp2
        | UnaryPrim::Log
        | UnaryPrim::Log2
        | UnaryPrim::Log1p
        | UnaryPrim::Expm1
        | UnaryPrim::Sqrt
        | UnaryPrim::Rsqrt
        | UnaryPrim::Tanh
        | UnaryPrim::Logistic
        | UnaryPrim::Sin
        | UnaryPrim::Cos => is_inexact(k),
        UnaryPrim::Abs => matches!(k, DtypeKind::Int | DtypeKind::Float | DtypeKind::Complex),
        UnaryPrim::Not => is_bool_or_int(k),
    }
}

fn param_at<'a>(
    c: &'a TermContract,
    types: &[NodeType],
    ch: usize,
) -> Result<&'a ParamContract, Fault> {
    match index_of(int_at(types, ch)?, c.params.len()) {
        Some(k) => Ok(&c.params[k]),
        None => Err(Fault::Param),
    }
}

fn copy_aval(a: &Aval) -> Aval {
    Aval {
        dims: copy_dims(&a.dims),
        dtype: a.dtype,
    }
}

fn copy_avals(avs: &[Aval]) -> Vec<Aval> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < avs.len() {
        out.push(copy_aval(&avs[i]));
        i += 1;
    }
    out
}

fn same_aval(a: &Aval, b: &Aval) -> bool {
    a.dtype == b.dtype && same_dims(&a.dims, &b.dims)
}

/// `add_any`'s operands, of one shape and dtype (`typematch`'s), and its result.
fn typematch(l: &Aval, r: &Aval) -> Result<NodeType, Fault> {
    if l.dtype != r.dtype {
        Err(Fault::Dtype)
    } else if same_dims(&l.dims, &r.dims) {
        Ok(NodeType::Term(copy_aval(l)))
    } else {
        Err(Fault::Shape)
    }
}

/// A derivation marker, which only a derivation's contract admits.
fn marked(c: &TermContract) -> Result<(), Fault> {
    if c.markers { Ok(()) } else { Err(Fault::Phase) }
}

fn term(dims: Option<Vec<usize>>, dtype: u32) -> Result<NodeType, Fault> {
    match dims {
        Some(dims) => Ok(NodeType::Term(Aval { dims, dtype })),
        None => Err(Fault::Shape),
    }
}

/// `bitcast_convert_type` (`_bitcast_convert_type_shape_rule`, `_bitcast_convert_type_dtype_rule`):
/// a bool or complex value only to its own dtype; equal widths keep the shape, a narrower result
/// gains a trailing axis of the ratio, a wider one consumes the trailing axis (1 at rank 0) whose
/// size times the operand's width is the result's.
fn bitcast(c: &TermContract, x: &Aval, new_dtype: Option<u32>) -> Result<NodeType, Fault> {
    let new = match new_dtype {
        Some(d) => d,
        None => return Err(Fault::Param),
    };
    let old_info = info_of(c, x.dtype)?;
    let new_info = info_of(c, new)?;
    if !bitcast_kinds_ok(old_info.kind, new_info.kind, x.dtype == new) {
        return Err(Fault::Dtype);
    }
    if old_info.bits == new_info.bits {
        return term(Some(copy_dims(&x.dims)), new);
    }
    if old_info.bits > new_info.bits {
        // The result holds one axis more: a shape of `usize::MAX` axes has no room for it.
        if x.dims.len() == usize::MAX {
            return Err(Fault::Shape);
        }
        return match old_info.bits.checked_div(new_info.bits) {
            Some(ratio) => {
                let mut dims = copy_dims(&x.dims);
                dims.push(ratio as usize);
                term(Some(dims), new)
            }
            None => Err(Fault::Dtype),
        };
    }
    let rank = x.dims.len();
    let last = if rank == 0 { 1 } else { x.dims[rank - 1] };
    if (last as u128) * (old_info.bits as u128) != new_info.bits as u128 {
        return Err(Fault::Shape);
    }
    let mut dims = Vec::new();
    let mut i = 0;
    while i + 1 < rank {
        dims.push(x.dims[i]);
        i += 1;
    }
    term(Some(dims), new)
}

/// A unary primitive's dtype and shape (`standard_unop`, `is_finite`, `abs`'s `_complex_basetype`,
/// `integer_pow`'s, `bitcast_convert_type`'s).
fn unary(
    c: &TermContract,
    prim: UnaryPrim,
    x: &Aval,
    p: &ParamContract,
) -> Result<NodeType, Fault> {
    let k = kind_of(c, x.dtype)?;
    let ok = unary_accepts(prim, k, p.exponent);
    if !ok {
        return Err(Fault::Dtype);
    }
    match prim {
        UnaryPrim::IsFinite => term(Some(copy_dims(&x.dims)), bool_dtype(c)?),
        UnaryPrim::Abs => match k {
            DtypeKind::Complex => {
                let real = info_of(c, x.dtype)?.real;
                match kind_of(c, real)? {
                    DtypeKind::Float => term(Some(copy_dims(&x.dims)), real),
                    _ => Err(Fault::Dtype),
                }
            }
            _ => term(Some(copy_dims(&x.dims)), x.dtype),
        },
        UnaryPrim::BitcastConvertType => bitcast(c, x, p.out_dtype),
        _ => term(Some(copy_dims(&x.dims)), x.dtype),
    }
}

/// A shape primitive's result shape from its entry's `dims` and `axes`.
fn shaped(prim: ShapedPrim, x: &[usize], p: &ParamContract) -> Option<Vec<usize>> {
    match prim {
        ShapedPrim::BroadcastInDim => broadcast_in_dim_shape(x, &p.dims, &p.axes),
        ShapedPrim::Reshape => reshape_shape(x, &p.dims, &p.axes),
        ShapedPrim::Transpose => transpose_shape(x, &p.axes),
        ShapedPrim::Squeeze => squeeze_shape(x, &p.axes),
    }
}

/// Whether a reduction's axes child (empty, or integers) is its entry's `axes`.
fn axes_match(axes: &NodeType, expected: &[usize]) -> bool {
    match axes {
        NodeType::Empty => expected.is_empty(),
        NodeType::Ints(vs) => {
            if vs.len() != expected.len() {
                return false;
            }
            let mut i = 0;
            while i < vs.len() && vs[i] >= 0 && vs[i] as u64 == expected[i] as u64 {
                i += 1;
            }
            i == vs.len()
        }
        _ => false,
    }
}

/// A vector's sort: every element an integer, or every element a term.
fn vec_of(types: &[NodeType], ch: &[usize]) -> Result<NodeType, Fault> {
    if ch.is_empty() {
        return Ok(NodeType::Empty);
    }
    match &types[ch[0]] {
        NodeType::Int(_) => {
            let mut vals = Vec::new();
            let mut ok = true;
            let mut i = 0;
            while ok && i < ch.len() {
                match &types[ch[i]] {
                    NodeType::Int(v) => vals.push(*v),
                    _ => ok = false,
                }
                i += 1;
            }
            if ok {
                Ok(NodeType::Ints(vals))
            } else {
                Err(Fault::Sort)
            }
        }
        NodeType::Term(_) => {
            let mut avs = Vec::new();
            let mut ok = true;
            let mut i = 0;
            while ok && i < ch.len() {
                match &types[ch[i]] {
                    NodeType::Term(a) => avs.push(copy_aval(a)),
                    _ => ok = false,
                }
                i += 1;
            }
            if ok {
                Ok(NodeType::Terms(avs))
            } else {
                Err(Fault::Sort)
            }
        }
        _ => Err(Fault::Sort),
    }
}

/// Whether `s` names one of the strings `str_indptr` lays out (laid out, so never empty).
pub(crate) fn names_str(str_indptr: &[usize], s: u32) -> bool {
    (s as usize) < str_indptr.len() - 1
}

/// A string atom: its index names one of the DAG's strings.
fn str_atom(dag: &CheckedDag, s: u32) -> Result<NodeType, Fault> {
    if names_str(&dag.str_indptr, s) {
        Ok(NodeType::Str)
    } else {
        Err(Fault::Str)
    }
}

/// One `Term`-language node's type from its children's (`types`, each child below `types.len()`).
pub(crate) fn term_node(
    dag: &CheckedDag,
    c: &TermContract,
    types: &[NodeType],
    op: CheckedOp,
    ch: &[usize],
) -> Result<NodeType, Fault> {
    match op {
        CheckedOp::IntLit(v) => {
            arity(ch, 0)?;
            Ok(NodeType::Int(v))
        }
        CheckedOp::FloatLit(_) => {
            arity(ch, 0)?;
            Ok(NodeType::Float)
        }
        CheckedOp::StrLit(s) => {
            arity(ch, 0)?;
            str_atom(dag, s)
        }
        CheckedOp::VecEmpty => {
            arity(ch, 0)?;
            Ok(NodeType::Empty)
        }
        CheckedOp::VecOf => vec_of(types, ch),
        CheckedOp::TermLeaf => {
            arity(ch, 1)?;
            match index_of(int_at(types, ch[0])?, c.leaves.len()) {
                Some(k) => Ok(NodeType::Term(copy_aval(&c.leaves[k]))),
                None => Err(Fault::Index),
            }
        }
        CheckedOp::TermLiteral => {
            arity(ch, 1)?;
            match index_of(int_at(types, ch[0])?, c.literals.len()) {
                Some(k) => Ok(NodeType::Term(copy_aval(&c.literals[k]))),
                None => Err(Fault::Index),
            }
        }
        CheckedOp::TermBinary(prim) => {
            arity(ch, 3)?;
            let l = term_at(types, ch[0])?;
            let r = term_at(types, ch[1])?;
            let p = param_at(c, types, ch[2])?;
            if !binary_binds(c, prim, p.prim) {
                return Err(Fault::Param);
            }
            match p.prim {
                ParamPrim::AddAny => typematch(l, r),
                _ => {
                    let dtype = binary_dtype(c, prim, l.dtype, r.dtype, mul_out(p))?;
                    term(broadcast2(&l.dims, &r.dims), dtype)
                }
            }
        }
        CheckedOp::TermCompare(prim) => {
            arity(ch, 3)?;
            let l = term_at(types, ch[0])?;
            let r = term_at(types, ch[1])?;
            let p = param_at(c, types, ch[2])?;
            if !compare_binds(prim, p.prim) {
                return Err(Fault::Param);
            }
            let lk = kind_of(c, l.dtype)?;
            let rk = kind_of(c, r.dtype)?;
            if !(compare_accepts(prim, lk) && compare_accepts(prim, rk) && l.dtype == r.dtype) {
                return Err(Fault::Dtype);
            }
            term(broadcast2(&l.dims, &r.dims), bool_dtype(c)?)
        }
        CheckedOp::TermUnary(prim) => {
            arity(ch, 2)?;
            let x = term_at(types, ch[0])?;
            let p = param_at(c, types, ch[1])?;
            if !unary_binds(prim, p.prim) {
                return Err(Fault::Param);
            }
            unary(c, prim, x, p)
        }
        CheckedOp::TermSelect => {
            arity(ch, 3)?;
            let w = term_at(types, ch[0])?;
            let f = term_at(types, ch[1])?;
            let t = term_at(types, ch[2])?;
            if !is_bool_or_int(kind_of(c, w.dtype)?) || f.dtype != t.dtype {
                return Err(Fault::Dtype);
            }
            term(select_shape(&w.dims, &f.dims, &t.dims), f.dtype)
        }
        CheckedOp::TermClamp => {
            arity(ch, 3)?;
            let lo = term_at(types, ch[0])?;
            let x = term_at(types, ch[1])?;
            let hi = term_at(types, ch[2])?;
            if !is_any(kind_of(c, x.dtype)?) || lo.dtype != x.dtype || hi.dtype != x.dtype {
                return Err(Fault::Dtype);
            }
            term(clamp_shape(&lo.dims, &x.dims, &hi.dims), x.dtype)
        }
        CheckedOp::TermConvert => {
            arity(ch, 2)?;
            let x = term_at(types, ch[0])?;
            let p = param_at(c, types, ch[1])?;
            let Some(new) = convert_target(p) else {
                return Err(Fault::Param);
            };
            if !is_any(kind_of(c, x.dtype)?) || !is_any(kind_of(c, new)?) {
                return Err(Fault::Dtype);
            }
            term(Some(copy_dims(&x.dims)), new)
        }
        CheckedOp::TermShaped(prim) => {
            arity(ch, 2)?;
            let x = term_at(types, ch[0])?;
            let p = param_at(c, types, ch[1])?;
            if !shaped_binds(prim, p.prim) {
                return Err(Fault::Param);
            }
            term(shaped(prim, &x.dims, p), x.dtype)
        }
        CheckedOp::TermReduce(prim) => {
            arity(ch, 3)?;
            let x = term_at(types, ch[0])?;
            let p = param_at(c, types, ch[2])?;
            if !reduce_binds(prim, p.prim) || !axes_match(&types[ch[1]], &p.axes) {
                return Err(Fault::Param);
            }
            if !reduce_accepts(prim, kind_of(c, x.dtype)?) {
                return Err(Fault::Dtype);
            }
            term(reduce_shape(&x.dims, &p.axes), x.dtype)
        }
        CheckedOp::TermDot => {
            arity(ch, 3)?;
            let l = term_at(types, ch[0])?;
            let r = term_at(types, ch[1])?;
            let p = param_at(c, types, ch[2])?;
            let Some(d) = dot_of(p) else {
                return Err(Fault::Param);
            };
            if l.dtype != d.lhs_dtype || r.dtype != d.rhs_dtype {
                return Err(Fault::Dtype);
            }
            // The result holds every free and batch axis of both operands: more than a `usize`
            // counts cannot be one shape.
            if l.dims.len() > usize::MAX - r.dims.len() {
                return Err(Fault::Shape);
            }
            let dims = dot_shape(
                &l.dims,
                &r.dims,
                &d.lhs_batch,
                &d.rhs_batch,
                &d.lhs_contracted,
                &d.rhs_contracted,
            );
            term(dims, d.made_dtype)
        }
        CheckedOp::TermState => {
            arity(ch, 2)?;
            let index = int_at(types, ch[0])?;
            side_ok(int_at(types, ch[1])?)?;
            match index_of(index, c.states.len()) {
                Some(k) => Ok(NodeType::Term(copy_aval(&c.states[k]))),
                None => Err(Fault::Index),
            }
        }
        CheckedOp::TermHeld => {
            arity(ch, 2)?;
            marked(c)?;
            let x = term_at(types, ch[0])?;
            side_ok(int_at(types, ch[1])?)?;
            Ok(NodeType::Term(copy_aval(x)))
        }
        CheckedOp::TermStepped | CheckedOp::TermMerged | CheckedOp::TermFinished => {
            arity(ch, 1)?;
            marked(c)?;
            Ok(NodeType::Term(copy_aval(term_at(types, ch[0])?)))
        }
        CheckedOp::TermBundle => {
            arity(ch, 1)?;
            match &types[ch[0]] {
                NodeType::Empty => Ok(NodeType::Bundle(Vec::new())),
                NodeType::Terms(avs) => Ok(NodeType::Bundle(copy_avals(avs))),
                _ => Err(Fault::Sort),
            }
        }
        _ => Err(Fault::Sort),
    }
}

/// Whether a bundle's abstract values are the frozen roots' (followed by any others where the
/// contract allows trailing roots).
fn roots_match(c: &TermContract, got: &[Aval]) -> bool {
    let n = c.roots.len();
    if got.len() < n || (!c.trailing_roots && got.len() != n) {
        return false;
    }
    let mut i = 0;
    while i < n && same_aval(&got[i], &c.roots[i]) {
        i += 1;
    }
    i == n
}

/// Whether the root's type is the frozen roots': a bundle of them, or a single term that is the
/// one root (or, with trailing roots allowed, no frozen root at all).
fn root_ok(c: &TermContract, root: &NodeType) -> bool {
    match root {
        NodeType::Bundle(avs) => roots_match(c, avs),
        NodeType::Term(a) => {
            (c.roots.is_empty() && c.trailing_roots)
                || (c.roots.len() == 1 && same_aval(a, &c.roots[0]))
        }
        _ => false,
    }
}

/// Every node's abstract value by JAX's rules, in node order, and the root's the frozen roots'.
fn type_nodes(dag: &CheckedDag, c: &TermContract) -> Result<Vec<NodeType>, Rejected> {
    check_layout(dag)?;
    let n = dag.ops.len();
    let mut types: Vec<NodeType> = Vec::new();
    let mut fault: Option<Fault> = None;
    let mut i = 0;
    while fault.is_none() && i < n {
        let ch = &dag.child_indices[dag.child_indptr[i]..dag.child_indptr[i + 1]];
        match term_node(dag, c, &types, dag.ops[i], ch) {
            Ok(t) => {
                types.push(t);
                i += 1;
            }
            Err(f) => fault = Some(f),
        }
    }
    match fault {
        Some(f) => Err(Rejected { node: i, fault: f }),
        None => {
            if root_ok(c, &types[dag.root]) {
                Ok(types)
            } else {
                Err(Rejected {
                    node: dag.root,
                    fault: Fault::Roots,
                })
            }
        }
    }
}

/// The side a `TermState` or `TermHeld` node reads, by its side atom.
fn own_sides(dag: &CheckedDag, op: CheckedOp, ch: &[usize]) -> Sides {
    let side = match op {
        CheckedOp::TermState | CheckedOp::TermHeld if ch.len() == 2 => match dag.ops[ch[1]] {
            CheckedOp::IntLit(v) => v,
            _ => -1,
        },
        _ => -1,
    };
    Sides {
        first: side == 0,
        second: side == 1,
    }
}

/// The sides either of two values reads.
fn joined(a: Sides, b: Sides) -> Sides {
    Sides {
        first: a.first || b.first,
        second: a.second || b.second,
    }
}

/// The sides of state every node reads, in node order: its own and its children's.
fn node_sides(dag: &CheckedDag) -> Vec<Sides> {
    let n = dag.ops.len();
    let mut reads: Vec<Sides> = Vec::new();
    let mut i = 0;
    while i < n {
        let ch = &dag.child_indices[dag.child_indptr[i]..dag.child_indptr[i + 1]];
        let mut r = own_sides(dag, dag.ops[i], ch);
        let mut k = 0;
        while k < ch.len() {
            r = joined(r, reads[ch[k]]);
            k += 1;
        }
        reads.push(r);
        i += 1;
    }
    reads
}

/// Whether reading `got` stays within the sides `allowed`.
fn within(got: Sides, allowed: Sides) -> bool {
    (!got.first || allowed.first) && (!got.second || allowed.second)
}

/// Whether each root `roots[j]` reads only the sides `allowed[j]`.
fn within_each(reads: &[Sides], roots: &[usize], allowed: &[Sides]) -> bool {
    if roots.len() != allowed.len() {
        return false;
    }
    let mut j = 0;
    while j < roots.len() && within(reads[roots[j]], allowed[j]) {
        j += 1;
    }
    j == roots.len()
}

/// Whether each root reads only the sides of state its phase allows: a bundle's elements (its
/// vector's children), or the root itself.
fn phases_ok(dag: &CheckedDag, allowed: &[Sides]) -> bool {
    let reads = node_sides(dag);
    let r = dag.root;
    match dag.ops[r] {
        CheckedOp::TermBundle => {
            let kids = &dag.child_indices[dag.child_indptr[r]..dag.child_indptr[r + 1]];
            if kids.is_empty() {
                allowed.is_empty()
            } else {
                let v = kids[0];
                let elems = &dag.child_indices[dag.child_indptr[v]..dag.child_indptr[v + 1]];
                within_each(&reads, elems, allowed)
            }
        }
        _ => allowed.len() == 1 && within(reads[r], allowed[0]),
    }
}

/// Types a `Term` DAG against its frozen contract: every node's abstract value by JAX's rules
/// (`Rime.Algebra.Typing` states them), in node order, the root's the frozen roots', and each
/// root reading only the sides of state its phase does.
pub fn type_term_dag(dag: &CheckedDag, c: &TermContract) -> Result<Vec<NodeType>, Rejected> {
    let types = type_nodes(dag, c)?;
    match &c.root_sides {
        Some(allowed) => {
            if phases_ok(dag, allowed) {
                Ok(types)
            } else {
                Err(Rejected {
                    node: dag.root,
                    fault: Fault::Phase,
                })
            }
        }
        None => Ok(types),
    }
}

/// A child sort a `Token`/`Affine` or `Chunk` constructor expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Want {
    Int,
    Float,
    Str,
    Token,
    Chunk,
}

fn wanted(want: Want, t: &NodeType) -> bool {
    matches!(
        (want, t),
        (Want::Int, NodeType::Int(_))
            | (Want::Float, NodeType::Float)
            | (Want::Str, NodeType::Str)
            | (Want::Token, NodeType::Token)
            | (Want::Chunk, NodeType::Chunk)
    )
}

/// Whether the children are exactly `wants` in number and sort.
fn sorts(types: &[NodeType], ch: &[usize], wants: &[Want]) -> Result<(), Fault> {
    if ch.len() != wants.len() {
        return Err(Fault::Arity);
    }
    let mut i = 0;
    while i < ch.len() && wanted(wants[i], &types[ch[i]]) {
        i += 1;
    }
    if i == ch.len() {
        Ok(())
    } else {
        Err(Fault::Sort)
    }
}

const NONE: [Want; 0] = [];
const INT: [Want; 1] = [Want::Int];
const FLOAT: [Want; 1] = [Want::Float];
const STR: [Want; 1] = [Want::Str];
const TOKEN: [Want; 1] = [Want::Token];
const TOKEN2: [Want; 2] = [Want::Token, Want::Token];
const DECAYED: [Want; 5] = [Want::Int, Want::Int, Want::Token, Want::Token, Want::Token];
const CORRECTED: [Want; 6] = [
    Want::Int,
    Want::Int,
    Want::Token,
    Want::Token,
    Want::Token,
    Want::Token,
];
const ERASED: [Want; 7] = [
    Want::Int,
    Want::Int,
    Want::Token,
    Want::Token,
    Want::Token,
    Want::Token,
    Want::Token,
];
const COUPLED: [Want; 7] = [
    Want::Int,
    Want::Token,
    Want::Token,
    Want::Token,
    Want::Token,
    Want::Token,
    Want::Token,
];
const CHUNK: [Want; 1] = [Want::Chunk];
const CHUNK2: [Want; 2] = [Want::Chunk, Want::Chunk];
const CHUNK3: [Want; 3] = [Want::Chunk, Want::Chunk, Want::Chunk];
const CHUNK4: [Want; 4] = [Want::Chunk, Want::Chunk, Want::Chunk, Want::Chunk];
const NAMED: [Want; 2] = [Want::Str, Want::Chunk];
const GRAM: [Want; 4] = [Want::Chunk, Want::Chunk, Want::Int, Want::Chunk];

/// The language a sort pass checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    /// `Token` and `Affine`, with integer and float atoms.
    Token,
    /// `Chunk`, with integer and string atoms.
    Chunk,
}

/// One `Token`/`Affine` or `Chunk` node's sort from its children's.
fn sort_node(
    dag: &CheckedDag,
    lang: Language,
    types: &[NodeType],
    op: CheckedOp,
    ch: &[usize],
) -> Result<NodeType, Fault> {
    match (lang, op) {
        (_, CheckedOp::IntLit(v)) => {
            arity(ch, 0)?;
            Ok(NodeType::Int(v))
        }
        (Language::Token, CheckedOp::FloatLit(_)) => {
            arity(ch, 0)?;
            Ok(NodeType::Float)
        }
        (Language::Chunk, CheckedOp::StrLit(s)) => {
            arity(ch, 0)?;
            str_atom(dag, s)
        }
        (
            Language::Token,
            CheckedOp::TokenState | CheckedOp::TokenSecond | CheckedOp::TokenZero,
        ) => {
            sorts(types, ch, &NONE)?;
            Ok(NodeType::Token)
        }
        (Language::Token, CheckedOp::TokenValue) => {
            sorts(types, ch, &INT)?;
            Ok(NodeType::Token)
        }
        (Language::Token, CheckedOp::TokenLiteral) => {
            sorts(types, ch, &FLOAT)?;
            Ok(NodeType::Token)
        }
        (
            Language::Token,
            CheckedOp::TokenScalar
            | CheckedOp::TokenColumn
            | CheckedOp::TokenRow
            | CheckedOp::TokenExp
            | CheckedOp::TokenExp2,
        ) => {
            sorts(types, ch, &TOKEN)?;
            Ok(NodeType::Token)
        }
        (
            Language::Token,
            CheckedOp::TokenPair
            | CheckedOp::TokenTimes
            | CheckedOp::TokenPlus
            | CheckedOp::TokenRead
            | CheckedOp::TokenApplied,
        ) => {
            sorts(types, ch, &TOKEN2)?;
            Ok(NodeType::Token)
        }
        (Language::Token, CheckedOp::AffineDecayed) => {
            sorts(types, ch, &DECAYED)?;
            Ok(NodeType::Affine)
        }
        (
            Language::Token,
            CheckedOp::AffineDecayedAcross
            | CheckedOp::AffineCorrected
            | CheckedOp::AffineCorrectedBefore,
        ) => {
            sorts(types, ch, &CORRECTED)?;
            Ok(NodeType::Affine)
        }
        (Language::Token, CheckedOp::AffineErasedBefore) => {
            sorts(types, ch, &ERASED)?;
            Ok(NodeType::Affine)
        }
        (Language::Token, CheckedOp::AffineCoupled) => {
            sorts(types, ch, &COUPLED)?;
            Ok(NodeType::Affine)
        }
        (Language::Token, CheckedOp::AffineReadout | CheckedOp::AffineApplied) => {
            sorts(types, ch, &TOKEN2)?;
            Ok(NodeType::Affine)
        }
        (
            Language::Chunk,
            CheckedOp::ChunkEntering | CheckedOp::ChunkPrefix | CheckedOp::ChunkAcrossPrefix,
        ) => {
            sorts(types, ch, &NONE)?;
            Ok(NodeType::Chunk)
        }
        (Language::Chunk, CheckedOp::ChunkToken) => {
            sorts(types, ch, &STR)?;
            Ok(NodeType::Chunk)
        }
        (Language::Chunk, CheckedOp::ChunkDecay | CheckedOp::ChunkAcross) => {
            sorts(types, ch, &NAMED)?;
            Ok(NodeType::Chunk)
        }
        (
            Language::Chunk,
            CheckedOp::ChunkLoop
            | CheckedOp::ChunkPlain
            | CheckedOp::ChunkOutputs
            | CheckedOp::ChunkState
            | CheckedOp::ChunkDoubled,
        ) => {
            sorts(types, ch, &CHUNK)?;
            Ok(NodeType::Chunk)
        }
        (
            Language::Chunk,
            CheckedOp::ChunkPair
            | CheckedOp::ChunkRows
            | CheckedOp::ChunkTimes
            | CheckedOp::ChunkMatmul
            | CheckedOp::ChunkPlus
            | CheckedOp::ChunkMinus
            | CheckedOp::ChunkColumns
            | CheckedOp::ChunkApplied
            | CheckedOp::ChunkDecayed
            | CheckedOp::ChunkSolve
            | CheckedOp::ChunkSubstituted,
        ) => {
            sorts(types, ch, &CHUNK2)?;
            Ok(NodeType::Chunk)
        }
        (Language::Chunk, CheckedOp::ChunkWeighed | CheckedOp::ChunkWritten) => {
            sorts(types, ch, &CHUNK3)?;
            Ok(NodeType::Chunk)
        }
        (Language::Chunk, CheckedOp::ChunkGram) => {
            sorts(types, ch, &GRAM)?;
            Ok(NodeType::Chunk)
        }
        (Language::Chunk, CheckedOp::ChunkSpread) => {
            sorts(types, ch, &CHUNK4)?;
            Ok(NodeType::Chunk)
        }
        _ => Err(Fault::Sort),
    }
}

/// Whether a root has its language's sort: a `Token` or `Affine`, or a `Chunk`.
fn root_sorted(lang: Language, root: &NodeType) -> bool {
    matches!(
        (lang, root),
        (Language::Token, NodeType::Token | NodeType::Affine) | (Language::Chunk, NodeType::Chunk)
    )
}

/// Sorts a `Token`/`Affine` or `Chunk` DAG, in node order: its root a `Token` or `Affine`, or a
/// `Chunk`.
pub fn sort_dag(dag: &CheckedDag, lang: Language) -> Result<Vec<NodeType>, Rejected> {
    check_layout(dag)?;
    let n = dag.ops.len();
    let mut types: Vec<NodeType> = Vec::new();
    let mut fault: Option<Fault> = None;
    let mut i = 0;
    while fault.is_none() && i < n {
        let ch = &dag.child_indices[dag.child_indptr[i]..dag.child_indptr[i + 1]];
        match sort_node(dag, lang, &types, dag.ops[i], ch) {
            Ok(t) => {
                types.push(t);
                i += 1;
            }
            Err(f) => fault = Some(f),
        }
    }
    match fault {
        Some(f) => Err(Rejected { node: i, fault: f }),
        None => {
            if root_sorted(lang, &types[dag.root]) {
                Ok(types)
            } else {
                Err(Rejected {
                    node: dag.root,
                    fault: Fault::Roots,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F32: u32 = 0;
    const BOOL: u32 = 1;
    const U16: u32 = 2;
    const F64: u32 = 3;
    const BF16: u32 = 4;
    const KEY: u32 = 5;
    const FLOAT0: u32 = 6;

    fn aval(dims: &[usize], dtype: u32) -> Aval {
        Aval {
            dims: dims.to_vec(),
            dtype,
        }
    }

    fn param(prim: ParamPrim) -> ParamContract {
        ParamContract {
            prim,
            axes: vec![],
            dims: vec![],
            out_dtype: None,
            exponent: 0,
            dot: None,
        }
    }

    fn contract(leaves: Vec<Aval>, params: Vec<ParamContract>, roots: Vec<Aval>) -> TermContract {
        TermContract {
            dtypes: vec![
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 32,
                    real: F32,
                },
                DtypeInfo {
                    kind: DtypeKind::Bool,
                    bits: 8,
                    real: BOOL,
                },
                DtypeInfo {
                    kind: DtypeKind::Uint,
                    bits: 16,
                    real: U16,
                },
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 64,
                    real: F64,
                },
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 16,
                    real: BF16,
                },
                DtypeInfo {
                    kind: DtypeKind::Extended,
                    bits: 64,
                    real: KEY,
                },
                DtypeInfo {
                    kind: DtypeKind::Opaque,
                    bits: 8,
                    real: FLOAT0,
                },
            ],
            bool_dtype: BOOL,
            leaves,
            literals: vec![],
            states: vec![],
            params,
            roots,
            trailing_roots: false,
            rescaled: vec![],
            markers: false,
            root_sides: None,
        }
    }

    /// A DAG of `(op, children)` in node order, rooted at its last node.
    fn dag(nodes: &[(CheckedOp, &[usize])]) -> CheckedDag {
        let mut d = CheckedDag {
            ops: vec![],
            child_indptr: vec![0],
            child_indices: vec![],
            str_bytes: vec![],
            str_indptr: vec![0],
            root: nodes.len() - 1,
        };
        for (op, ch) in nodes {
            d.ops.push(*op);
            d.child_indices.extend_from_slice(ch);
            d.child_indptr.push(d.child_indices.len());
        }
        d
    }

    /// `op` over leaves 0 and 1 (and parameter 0 where `op` takes one).
    fn over_two_leaves(op: CheckedOp, with_param: bool) -> CheckedDag {
        let children: &[usize] = if with_param { &[1, 3, 0] } else { &[1, 3] };
        dag(&[
            (CheckedOp::IntLit(0), &[]),
            (CheckedOp::TermLeaf, &[0]),
            (CheckedOp::IntLit(1), &[]),
            (CheckedOp::TermLeaf, &[2]),
            (op, children),
        ])
    }

    fn root_of(d: &CheckedDag, c: &TermContract) -> Result<NodeType, Rejected> {
        type_term_dag(d, c).map(|types| types[d.root].clone())
    }

    #[test]
    fn dot_general_types_by_its_dimension_numbers_against_the_frozen_root() {
        let mut p = param(ParamPrim::Dot);
        p.dot = Some(DotContract {
            lhs_batch: vec![0],
            rhs_batch: vec![0],
            lhs_contracted: vec![2],
            rhs_contracted: vec![1],
            lhs_dtype: F32,
            rhs_dtype: F32,
            made_dtype: F64,
        });
        let leaves = vec![aval(&[7, 2, 3], F32), aval(&[7, 3, 4], F32)];
        let d = over_two_leaves(CheckedOp::TermDot, true);
        let typed = contract(leaves.clone(), vec![p.clone()], vec![aval(&[7, 2, 4], F64)]);
        assert_eq!(
            root_of(&d, &typed),
            Ok(NodeType::Term(aval(&[7, 2, 4], F64)))
        );
        let other_root = contract(leaves, vec![p], vec![aval(&[7, 4, 2], F64)]);
        assert_eq!(
            root_of(&d, &other_root),
            Err(Rejected {
                node: 4,
                fault: Fault::Roots
            })
        );
    }

    #[test]
    fn select_takes_a_scalar_or_same_shaped_boolean_or_integer_predicate() {
        let select = |which: Aval| {
            let d = dag(&[
                (CheckedOp::IntLit(0), &[]),
                (CheckedOp::TermLeaf, &[0]),
                (CheckedOp::IntLit(1), &[]),
                (CheckedOp::TermLeaf, &[2]),
                (CheckedOp::TermSelect, &[1, 3, 3]),
            ]);
            root_of(
                &d,
                &contract(vec![which, aval(&[3], F32)], vec![], vec![aval(&[3], F32)]),
            )
        };
        assert_eq!(select(aval(&[], BOOL)), Ok(NodeType::Term(aval(&[3], F32))));
        assert_eq!(select(aval(&[3], U16)), Ok(NodeType::Term(aval(&[3], F32))));
        assert_eq!(
            select(aval(&[1], BOOL)),
            Err(Rejected {
                node: 4,
                fault: Fault::Shape
            })
        );
        assert_eq!(
            select(aval(&[], F32)),
            Err(Rejected {
                node: 4,
                fault: Fault::Dtype
            })
        );
    }

    #[test]
    fn bitcast_convert_type_follows_the_bit_widths() {
        let bitcast = |x: Aval, new: u32| {
            let mut p = param(ParamPrim::Unary(UnaryPrim::BitcastConvertType));
            p.out_dtype = Some(new);
            let d = dag(&[
                (CheckedOp::IntLit(0), &[]),
                (CheckedOp::TermLeaf, &[0]),
                (CheckedOp::TermUnary(UnaryPrim::BitcastConvertType), &[1, 0]),
            ]);
            let mut c = contract(vec![x], vec![p], vec![]);
            c.trailing_roots = true;
            root_of(&d, &c)
        };
        assert_eq!(
            bitcast(aval(&[4], F32), U16),
            Ok(NodeType::Term(aval(&[4, 2], U16)))
        );
        assert_eq!(
            bitcast(aval(&[4, 2], U16), F32),
            Ok(NodeType::Term(aval(&[4], F32)))
        );
        assert_eq!(
            bitcast(aval(&[], F32), F32),
            Ok(NodeType::Term(aval(&[], F32)))
        );
        assert_eq!(
            bitcast(aval(&[3], F32), F64),
            Err(Rejected {
                node: 2,
                fault: Fault::Shape
            })
        );
        assert_eq!(
            bitcast(aval(&[2], BOOL), U16),
            Err(Rejected {
                node: 2,
                fault: Fault::Dtype
            })
        );
    }

    #[test]
    fn a_node_names_an_entry_binding_its_primitive() {
        let leaves = vec![aval(&[2], F32), aval(&[2], F32)];
        let roots = vec![aval(&[2], F32)];
        let typed = |op: BinaryPrim, bound: ParamPrim| {
            let d = over_two_leaves(CheckedOp::TermBinary(op), true);
            let mut c = contract(leaves.clone(), vec![param(bound)], roots.clone());
            c.rescaled = vec![UnaryPrim::Exp2];
            root_of(&d, &c)
        };
        let added = Ok(NodeType::Term(aval(&[2], F32)));
        let unbound = Err(Rejected {
            node: 4,
            fault: Fault::Param,
        });
        assert_eq!(
            typed(BinaryPrim::Add, ParamPrim::Binary(BinaryPrim::Add)),
            added
        );
        assert_eq!(
            typed(BinaryPrim::Fadd, ParamPrim::Binary(BinaryPrim::Add)),
            added
        );
        assert_eq!(
            typed(BinaryPrim::Rescale, ParamPrim::Unary(UnaryPrim::Exp2)),
            added
        );
        assert_eq!(
            typed(BinaryPrim::Add, ParamPrim::Binary(BinaryPrim::Mul)),
            unbound
        );
        assert_eq!(
            typed(BinaryPrim::Rescale, ParamPrim::Binary(BinaryPrim::Mul)),
            unbound
        );
        assert_eq!(
            typed(BinaryPrim::Rescale, ParamPrim::Unary(UnaryPrim::Exp)),
            unbound
        );
        assert_eq!(typed(BinaryPrim::Fadd, ParamPrim::AddAny), added);
        assert_eq!(typed(BinaryPrim::Sub, ParamPrim::AddAny), unbound);
    }

    #[test]
    fn mul_out_dtype_fixes_the_result_of_operands_of_any_number_dtypes() {
        let typed = |l: Aval, r: Aval, out: Option<u32>| {
            let mut p = param(ParamPrim::Binary(BinaryPrim::Mul));
            p.out_dtype = out;
            let d = over_two_leaves(CheckedOp::TermBinary(BinaryPrim::Fmul), true);
            root_of(&d, &contract(vec![l, r], vec![p], vec![aval(&[8], F32)]))
        };
        let widened = Ok(NodeType::Term(aval(&[8], F32)));
        assert_eq!(
            typed(aval(&[8], BF16), aval(&[8], BF16), Some(F32)),
            widened
        );
        assert_eq!(typed(aval(&[8], BF16), aval(&[8], F32), Some(F32)), widened);
        assert_eq!(
            typed(aval(&[8], BF16), aval(&[8], F32), None),
            Err(Rejected {
                node: 4,
                fault: Fault::Dtype
            })
        );
        assert_eq!(
            typed(aval(&[8], BF16), aval(&[8], BOOL), Some(F32)),
            Err(Rejected {
                node: 4,
                fault: Fault::Dtype
            })
        );
    }

    #[test]
    fn add_any_takes_one_shape_and_dtype_where_add_broadcasts() {
        let typed = |bound: ParamPrim| {
            let d = over_two_leaves(CheckedOp::TermBinary(BinaryPrim::Fadd), true);
            let leaves = vec![aval(&[], F32), aval(&[8], F32)];
            root_of(
                &d,
                &contract(leaves, vec![param(bound)], vec![aval(&[8], F32)]),
            )
        };
        assert_eq!(
            typed(ParamPrim::Binary(BinaryPrim::Add)),
            Ok(NodeType::Term(aval(&[8], F32)))
        );
        assert_eq!(
            typed(ParamPrim::AddAny),
            Err(Rejected {
                node: 4,
                fault: Fault::Shape
            })
        );
        let tangents = over_two_leaves(CheckedOp::TermBinary(BinaryPrim::Add), true);
        let same = contract(
            vec![aval(&[8], FLOAT0), aval(&[8], FLOAT0)],
            vec![param(ParamPrim::AddAny)],
            vec![aval(&[8], FLOAT0)],
        );
        assert_eq!(
            root_of(&tangents, &same),
            Ok(NodeType::Term(aval(&[8], FLOAT0)))
        );
    }

    #[test]
    fn equality_takes_an_extended_dtype_but_never_an_opaque_one() {
        let compared = |prim: ComparePrim, dtype: u32| {
            let d = over_two_leaves(CheckedOp::TermCompare(prim), true);
            let leaves = vec![aval(&[4], dtype), aval(&[4], dtype)];
            let p = param(ParamPrim::Compare(prim));
            root_of(&d, &contract(leaves, vec![p], vec![aval(&[4], BOOL)]))
        };
        let rejected = Err(Rejected {
            node: 4,
            fault: Fault::Dtype,
        });
        assert_eq!(
            compared(ComparePrim::Eq, KEY),
            Ok(NodeType::Term(aval(&[4], BOOL)))
        );
        assert_eq!(compared(ComparePrim::Ne, FLOAT0), rejected);
        assert_eq!(compared(ComparePrim::Lt, KEY), rejected);
    }

    #[test]
    fn a_derivation_admits_only_the_markers_and_state_sides_it_declares() {
        // Root 0 `stepped(x + state(0, side 1))`, nested; root 1 `state(0, side 0)`.
        let d = dag(&[
            (CheckedOp::IntLit(0), &[]),
            (CheckedOp::TermLeaf, &[0]),
            (CheckedOp::IntLit(1), &[]),
            (CheckedOp::TermState, &[0, 2]),
            (CheckedOp::TermBinary(BinaryPrim::Add), &[1, 3, 0]),
            (CheckedOp::TermStepped, &[4]),
            (CheckedOp::TermState, &[0, 0]),
            (CheckedOp::VecOf, &[5, 6]),
            (CheckedOp::TermBundle, &[7]),
        ]);
        let first = Sides {
            first: true,
            second: false,
        };
        let both = Sides {
            first: true,
            second: true,
        };
        let checked = |markers: bool, root_sides: Option<Vec<Sides>>| {
            let mut c = contract(
                vec![aval(&[2], F32)],
                vec![param(ParamPrim::Binary(BinaryPrim::Add))],
                vec![aval(&[2], F32), aval(&[2], F32)],
            );
            c.states = vec![aval(&[2], F32)];
            c.markers = markers;
            c.root_sides = root_sides;
            type_term_dag(&d, &c).map(|_| ())
        };
        let phase = |node| {
            Err(Rejected {
                node,
                fault: Fault::Phase,
            })
        };
        assert_eq!(checked(false, None), phase(5));
        assert_eq!(checked(true, Some(vec![both, first])), Ok(()));
        assert_eq!(checked(true, Some(vec![first, both])), phase(8));
        assert_eq!(checked(true, Some(vec![both])), phase(8));
    }

    #[test]
    fn binary_operands_broadcast_by_jax_rule_and_share_a_dtype() {
        let typed = |l: Aval, r: Aval| {
            let d = over_two_leaves(CheckedOp::TermBinary(BinaryPrim::Mul), true);
            let mut c = contract(
                vec![l, r],
                vec![param(ParamPrim::Binary(BinaryPrim::Mul))],
                vec![],
            );
            c.trailing_roots = true;
            root_of(&d, &c)
        };
        assert_eq!(
            typed(aval(&[2, 1], F32), aval(&[1, 3], F32)),
            Ok(NodeType::Term(aval(&[2, 3], F32)))
        );
        assert_eq!(
            typed(aval(&[], F32), aval(&[4], F32)),
            Ok(NodeType::Term(aval(&[4], F32)))
        );
        assert_eq!(
            typed(aval(&[3], F32), aval(&[2, 3], F32)),
            Err(Rejected {
                node: 4,
                fault: Fault::Shape
            })
        );
        assert_eq!(
            typed(aval(&[2], F32), aval(&[2], F64)),
            Err(Rejected {
                node: 4,
                fault: Fault::Dtype
            })
        );
    }

    #[test]
    fn every_child_precedes_its_node() {
        let mut d = over_two_leaves(CheckedOp::TermStepped, false);
        d.child_indices[0] = 3;
        let c = contract(vec![aval(&[], F32)], vec![], vec![]);
        assert_eq!(
            type_term_dag(&d, &c),
            Err(Rejected {
                node: 1,
                fault: Fault::Layout
            })
        );
    }

    #[test]
    fn sort_passes_check_each_language_constructors_children() {
        let token = dag(&[
            (CheckedOp::FloatLit(0), &[]),
            (CheckedOp::TokenLiteral, &[0]),
        ]);
        assert_eq!(
            sort_dag(&token, Language::Token).map(|t| t[1].clone()),
            Ok(NodeType::Token)
        );
        assert_eq!(
            sort_dag(&token, Language::Chunk),
            Err(Rejected {
                node: 0,
                fault: Fault::Sort
            })
        );
        let integral = dag(&[(CheckedOp::IntLit(1), &[]), (CheckedOp::TokenLiteral, &[0])]);
        assert_eq!(
            sort_dag(&integral, Language::Token),
            Err(Rejected {
                node: 1,
                fault: Fault::Sort
            })
        );
        let value = dag(&[(CheckedOp::IntLit(1), &[]), (CheckedOp::TokenValue, &[0])]);
        assert_eq!(
            sort_dag(&value, Language::Token).map(|t| t[1].clone()),
            Ok(NodeType::Token)
        );
        let gram = dag(&[
            (CheckedOp::ChunkEntering, &[]),
            (CheckedOp::IntLit(2), &[]),
            (CheckedOp::ChunkGram, &[0, 0, 1, 0]),
            (CheckedOp::ChunkGram, &[0, 1, 0, 0]),
        ]);
        assert_eq!(
            sort_dag(&gram, Language::Chunk),
            Err(Rejected {
                node: 3,
                fault: Fault::Sort
            })
        );
    }
}
