//! Replay of an equational certificate: that each source term and the term an e-graph extracted
//! for it agree, by indexed steps the checker recomputes from the rows of one static rule table and
//! the certificate's named seed facts. Nothing in a certificate is trusted: every step's conclusion
//! is computed here from earlier steps, and the seeds are what the verdict holds under.

use super::kernel::{
    BinaryPrim, CheckedDag, CheckedOp, DtypeKind, Language, NodeType, TermContract, UnaryPrim,
    binary_code, check_layout, compare_code, index_of, names_str, reduce_code, shaped_code,
    sort_dag, spans_ok, type_term_dag, unary_code,
};

/// How closely two terms agree: bit for bit (`Exact`); as exact real values, their rounding
/// reordered within a policy's range-dominance guards (`Reorders`); through a rule set only an error
/// measurement admits (`Bounded`, as `RoundingClass::Bounded`), which the replay records as the
/// rewriting alone and never as a numerical bound, so a claim at this level stands only once the
/// final candidate's measured error admits it; or by the `Token`/`Affine` and `Chunk` languages'
/// own symbolic laws, subject to their numerical admission contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Exact,
    Reorders,
    Bounded,
    TokenSymbolic,
    ChunkAlgebraic,
}

/// A level's place in the order of looseness.
fn rank(l: Level) -> u8 {
    match l {
        Level::Exact => 0,
        Level::Reorders => 1,
        Level::Bounded => 2,
        Level::TokenSymbolic => 3,
        Level::ChunkAlgebraic => 4,
    }
}

/// The looser of two levels.
fn join(a: Level, b: Level) -> Level {
    if rank(a) < rank(b) { b } else { a }
}

/// Which way a union row is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dir {
    Fwd,
    Bwd,
}

/// A guard the checker evaluates itself, on integer and integer-vector atoms: egglog's `+`, `-`,
/// `max`, `<=`, `vec-length`, `vec-remove` and `vec-get`, each relating its arguments to its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimId {
    /// `(a, b, c)`: `c = a + b`.
    Add,
    /// `(a, b, c)`: `c = a - b`.
    Sub,
    /// `(a, b, c)`: `c = max(a, b)`.
    Max,
    /// `(a, b)`: `a <= b`.
    Le,
    /// `(v, n)`: `v` has `n` elements.
    VecLength,
    /// `(v, i, out)`: `out` is `v` without its element at `i`.
    VecRemove,
    /// `(v, i, out)`: `out` is `v`'s element at `i`.
    VecGet,
}

/// A rule row's pattern node: a variable, bound to any node, or an operator over pattern nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pat {
    Var,
    Op(CheckedOp),
}

/// A rule row's guard over pattern nodes: an equality (`(= p q)`, a premise step concluding it), a
/// fact of a kind (a premise step concluding it), or a primitive the checker evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    Eq,
    Fact(u16),
    Prim(PrimId),
}

/// What a rule row concludes: its two pattern nodes agree (at the row's level), or a fact of its
/// pattern nodes holds (whatever the row's level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    Union,
    Fact(u16),
}

/// The static rule table certificates cite by row. Row `r` holds at `levels[r]` and concludes
/// `heads[r]` of its pattern nodes `head_args[head_indptr[r]..head_indptr[r + 1]]` (a union its two
/// sides). Its pattern nodes, left side, right side and fact heads alike, are
/// `pats[pat_rows[r]..pat_rows[r + 1]]`, numbered from 0 within the row; pattern node `g`'s
/// children (row numbers) are `pat_children[pat_indptr[g]..pat_indptr[g + 1]]`. Its guards are
/// `guards[guard_rows[r]..guard_rows[r + 1]]`, guard `g`'s arguments (row numbers)
/// `guard_args[guard_indptr[g]..guard_indptr[g + 1]]`. Fact kind `k` survives agreement up to
/// `facts[k]` (a shape every rewrite, a value's sign only an exact one), holds only of terms whose
/// values are never zero where `nonzero[k]` (a positive radicand), and holds only of real terms
/// never `-0.0` where `no_neg_zero[k]` (e.g. real exponentials and sums of them, whose zeros are
/// always `+0.0`). A fact of a kind `pinned[k]`
/// reads its nodes themselves, not only their values (a walk's carried slot, a summed or peaked
/// role, a node's syntax), so it moves only to the identical node: a sum and a maximum over one
/// element agree bit for bit, yet each carries its own slot. A string atom in a
/// pattern indexes the table's own strings, `str_bytes[str_indptr[s]..str_indptr[s + 1]]`, and
/// matches a term's string of the same bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleTable {
    pub levels: Vec<Level>,
    pub heads: Vec<Head>,
    pub head_indptr: Vec<usize>,
    pub head_args: Vec<usize>,
    pub pat_rows: Vec<usize>,
    pub pats: Vec<Pat>,
    pub pat_indptr: Vec<usize>,
    pub pat_children: Vec<usize>,
    pub guard_rows: Vec<usize>,
    pub guards: Vec<Guard>,
    pub guard_indptr: Vec<usize>,
    pub guard_args: Vec<usize>,
    pub facts: Vec<Level>,
    pub nonzero: Vec<bool>,
    pub no_neg_zero: Vec<bool>,
    pub pinned: Vec<bool>,
    pub str_bytes: Vec<u8>,
    pub str_indptr: Vec<usize>,
}

/// One certificate step; its further arguments are `step_args[step_indptr[i]..step_indptr[i + 1]]`.
/// - `Refl(a)`: `a` agrees with itself.
/// - `Symm(s)`, `Trans(s, t)`: step `s`'s agreement reversed; steps `s` and `t` chained.
/// - `Cong(a, b)`: one step per child, child `j` of `a` agreeing with child `j` of `b`.
/// - `Rule(r, dir)`: the node each of row `r`'s pattern nodes is bound to, then one premise step
///   per equality guard (concluding its two nodes agree) or fact guard (concluding that fact of
///   its nodes), in guard order.
/// - `Seed(f)`: seed fact `f`.
/// - `FactCong(s)`: step `s`'s fact, one step per argument moving it to an agreeing node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertStep {
    Refl(usize),
    Symm(usize),
    Trans(usize, usize),
    Cong(usize, usize),
    Rule(usize, Dir),
    Seed(usize),
    FactCong(usize),
}

/// A seed the caller vouches for (its arguments `seed_args[seed_indptr[f]..seed_indptr[f + 1]]`): a
/// fact of a kind, or a union of its two terms at the level the caller vouches for (`Exact` only for
/// a bitwise premise; terms equal only in the reals at `Reorders`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seed {
    Fact(u16),
    Union(Level),
}

/// An agreement the caller expects: a source term and the output returned for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Claim {
    pub source: usize,
    pub extracted: usize,
}

/// How a statement's terms are typed: a `Term` arena by JAX's rules under its frozen job's contract,
/// or a `Token`/`Affine` or `Chunk` arena by its language's sorts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sorting {
    Term(TermContract),
    Lang(Language),
}

/// What the caller asks a certificate to prove, over the term arena the caller anchors to its frozen
/// job (typed as `sorting` says): the seeds it vouches for and, in order, the claims it expects. A
/// certificate supplies none of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Statement {
    pub terms: CheckedDag,
    pub sorting: Sorting,
    pub seeds: Vec<Seed>,
    pub seed_indptr: Vec<usize>,
    pub seed_args: Vec<usize>,
    pub claims: Vec<Claim>,
}

/// An equational certificate for a statement: steps over the statement's terms, and the step
/// proving each of its claims, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EquationalCert {
    pub steps: Vec<CertStep>,
    pub step_indptr: Vec<usize>,
    pub step_args: Vec<usize>,
    pub proofs: Vec<usize>,
}

/// Why a certificate is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertFault {
    /// The statement's terms, their types or seed spans, or the certificate's step spans, are
    /// malformed.
    Layout,
    /// The rule table is malformed: a span out of shape, a pattern string it does not hold, or a
    /// row's guard or head argument outside the row's pattern nodes.
    Table,
    /// A step, seed, term or claim index out of range, or a step citing a later one.
    Index,
    /// A step whose premise concludes the wrong kind of thing, or the wrong terms.
    Premise,
    /// A congruence over different operators or child counts.
    Cong,
    /// A rule step's arguments do not bind its row's pattern nodes.
    Binding,
    /// A primitive guard that does not hold.
    Prim,
    /// A fact moved across, or concluded through equality guards, looser than it survives; or a
    /// congruence over an operand agreeing only in the reals where its operator reads more of it.
    Level,
    /// A rule outside the table (a runtime rule, or a language whose rows are unproved).
    Uncertified,
    /// A claim its proof step does not conclude, or a proof step not given for every claim.
    Claim,
}

/// The step a certificate is rejected at (`steps.len()` for a claim, which `node` then names) and
/// why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertRejected {
    pub step: usize,
    pub fault: CertFault,
}

/// What a step concludes: two terms agree at a level, or a fact holds of the terms
/// `concl_args[start..end]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Concl {
    Eq(usize, usize, Level),
    Holds(u16, usize, usize),
}

/// The checker's state over a certificate: every step's conclusion so far, and the terms of the
/// facts concluded.
struct Replay {
    concls: Vec<Concl>,
    concl_args: Vec<usize>,
}

/// Node `n`'s children.
fn children(dag: &CheckedDag, n: usize) -> &[usize] {
    &dag.child_indices[dag.child_indptr[n]..dag.child_indptr[n + 1]]
}

/// Whether `a` and `b` hold the same nodes in order.
fn same(a: &[usize], b: &[usize]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut j = 0;
    while j < a.len() && a[j] == b[j] {
        j += 1;
    }
    j == a.len()
}

/// Step `i`'s arguments.
fn step_args(cert: &EquationalCert, i: usize) -> &[usize] {
    &cert.step_args[cert.step_indptr[i]..cert.step_indptr[i + 1]]
}

/// Earlier step `s`'s agreement, cited by step `i`.
fn agreement(replay: &Replay, i: usize, s: usize) -> Result<(usize, usize, Level), CertFault> {
    if s >= i {
        return Err(CertFault::Index);
    }
    match replay.concls[s] {
        Concl::Eq(a, b, l) => Ok((a, b, l)),
        Concl::Holds(..) => Err(CertFault::Premise),
    }
}

/// Whether operator `op`'s result keeps the real value it has when operand `j` changes for one
/// equal to it in the reals, given whether both operands are of a real dtype (`real`), whether the
/// operand's value is never zero (`nonzero`), whether both operands are real and never `-0.0`
/// (`no_neg_zero`, so any zero on either side is `+0.0` with identical sign), and whether `op` is
/// an `integer_pow` whose frozen exponent is nonnegative (`whole`, a polynomial in its base): only
/// where `op` is known to read no more of that operand than its real value. A zero's sign is read
/// by a divisor, `integer_pow`'s base under a negative exponent, `pow`'s base and `rsqrt`, unless
/// the operand is never zero or both sides are real and never `-0.0`; the side of a complex branch
/// cut (−1+0i against −1−0i) by `log`, `log2`, `log1p`, `sqrt`, `rsqrt` and `pow`'s base, unless
/// the operand is real; and always by `atan2`, a bitcast, a bitwise operator and anything not
/// listed. The contracted `fadd`, `fsub` and `fmul` read what `add`, `sub` and `mul` do, and a
/// derived walk's `rescale` (its exponential of the operands' difference) their real values. A
/// derivation's phase markers (held, stepped, merged, finished) are not listed: a step of a walk
/// reads the state carried across tiles and its operand's role (summed or peaked), not only the
/// operand's value.
fn respects_reals(
    op: CheckedOp,
    j: usize,
    real: bool,
    nonzero: bool,
    no_neg_zero: bool,
    whole: bool,
) -> bool {
    let zero_safe = nonzero || (real && no_neg_zero);
    match op {
        CheckedOp::TermBinary(p) => match p {
            BinaryPrim::Add
            | BinaryPrim::Sub
            | BinaryPrim::Mul
            | BinaryPrim::Max
            | BinaryPrim::Min
            | BinaryPrim::Fadd
            | BinaryPrim::Fsub
            | BinaryPrim::Fmul
            | BinaryPrim::Rescale => true,
            BinaryPrim::Div => j != 1 || zero_safe,
            BinaryPrim::Pow => j == 1 || (real && zero_safe),
            _ => false,
        },
        CheckedOp::TermUnary(p) => match p {
            UnaryPrim::Sign
            | UnaryPrim::Square
            | UnaryPrim::ErfInv
            | UnaryPrim::IsFinite
            | UnaryPrim::OptimizationBarrier
            | UnaryPrim::Neg
            | UnaryPrim::Abs
            | UnaryPrim::Exp
            | UnaryPrim::Exp2
            | UnaryPrim::Expm1
            | UnaryPrim::Tanh
            | UnaryPrim::Logistic
            | UnaryPrim::Sin
            | UnaryPrim::Cos
            | UnaryPrim::Erf
            | UnaryPrim::Floor
            | UnaryPrim::Ceil
            | UnaryPrim::Round => true,
            UnaryPrim::Log | UnaryPrim::Log2 | UnaryPrim::Log1p | UnaryPrim::Sqrt => real,
            UnaryPrim::Rsqrt => real && zero_safe,
            UnaryPrim::IntegerPow => zero_safe || (j == 0 && whole),
            _ => false,
        },
        CheckedOp::TermCompare(_)
        | CheckedOp::TermSelect
        | CheckedOp::TermClamp
        | CheckedOp::TermConvert
        | CheckedOp::TermShaped(_)
        | CheckedOp::TermReduce(_)
        | CheckedOp::TermDot => true,
        _ => false,
    }
}

/// Whether a checked node's type is a term of a real dtype (boolean, integer or float, not
/// complex).
fn real_ty(sorting: &Sorting, t: &NodeType) -> bool {
    match (sorting, t) {
        (Sorting::Term(c), NodeType::Term(a)) => {
            (a.dtype as usize) < c.dtypes.len()
                && matches!(
                    c.dtypes[a.dtype as usize].kind,
                    DtypeKind::Bool | DtypeKind::Int | DtypeKind::Uint | DtypeKind::Float
                )
        }
        _ => false,
    }
}

/// Which of the statement's nodes are terms of a real dtype, from their checked types.
fn real_nodes(sorting: &Sorting, types: &[NodeType]) -> Vec<bool> {
    let mut real = Vec::new();
    let mut n = 0;
    while n < types.len() {
        real.push(real_ty(sorting, &types[n]));
        n += 1;
    }
    real
}

/// Whether a step before `i` concluded a fact, of a kind the table marks never zero, of node `n`
/// alone.
fn nonzero_at(table: &RuleTable, replay: &Replay, i: usize, n: usize) -> bool {
    let mut found = false;
    let mut s = 0;
    while !found && s < i {
        if let Concl::Holds(kind, start, end) = replay.concls[s] {
            found = (kind as usize) < table.nonzero.len()
                && table.nonzero[kind as usize]
                && end - start == 1
                && replay.concl_args[start] == n;
        }
        s += 1;
    }
    found
}

/// Whether a step before `i` concluded a fact, of a kind the table marks never `-0.0`, of node `n`
/// alone.
fn no_neg_zero_at(table: &RuleTable, replay: &Replay, i: usize, n: usize) -> bool {
    let mut found = false;
    let mut s = 0;
    while !found && s < i {
        if let Concl::Holds(kind, start, end) = replay.concls[s] {
            found = (kind as usize) < table.no_neg_zero.len()
                && table.no_neg_zero[kind as usize]
                && end - start == 1
                && replay.concl_args[start] == n;
        }
        s += 1;
    }
    found
}

/// Whether node `n` is an `integer_pow` whose frozen exponent is nonnegative: a polynomial in its
/// base.
fn whole_pow(stmt: &Statement, n: usize) -> bool {
    match (&stmt.sorting, stmt.terms.ops[n]) {
        (Sorting::Term(c), CheckedOp::TermUnary(UnaryPrim::IntegerPow)) => {
            let ch = children(&stmt.terms, n);
            ch.len() == 2
                && match stmt.terms.ops[ch[1]] {
                    CheckedOp::IntLit(v) => match index_of(v, c.params.len()) {
                        Some(k) => c.params[k].exponent >= 0,
                        None => false,
                    },
                    _ => false,
                }
        }
        _ => false,
    }
}

/// Whether operand `j` of `op`, agreeing in the reals with its counterpart, lifts through `op` at
/// step `i`: for whether both are of a real dtype (`real`) and whether `op` is a polynomial
/// `integer_pow` (`whole`), and, only where `op` needs it, whether a step before `i` concluded
/// `left` never zero or concluded both `left` and `right` never `-0.0`.
#[allow(clippy::too_many_arguments)]
fn lifts(
    table: &RuleTable,
    replay: &Replay,
    i: usize,
    op: CheckedOp,
    j: usize,
    real: bool,
    whole: bool,
    left: usize,
    right: usize,
) -> bool {
    respects_reals(op, j, real, false, false, whole)
        || (respects_reals(op, j, real, true, false, whole) && nonzero_at(table, replay, i, left))
        || (respects_reals(op, j, real, false, true, whole)
            && no_neg_zero_at(table, replay, i, left)
            && no_neg_zero_at(table, replay, i, right))
}

/// The level joining the agreements of steps `args` cited by step `i`, child `j` of `a` agreeing
/// with child `j` of `b`, under operator `op`: an operand agreeing only in the reals where `op`
/// reads more of it than its real value, for the operands' dtypes (`real`, per node), whether `op`
/// is a polynomial `integer_pow` (`whole`) and the facts concluded of them, lifts to nothing.
/// Whether `op` is a walk's phase marker (held, stepped, merged, finished): its value reads the
/// state carried across tiles and its operand's role in the walk (summed or peaked), not only the
/// operand's value, so it is a congruence only over identical children, at every level.
pub(crate) fn phase_marker(op: CheckedOp) -> bool {
    matches!(
        op,
        CheckedOp::TermHeld
            | CheckedOp::TermStepped
            | CheckedOp::TermMerged
            | CheckedOp::TermFinished
    )
}

#[allow(clippy::too_many_arguments)]
fn cong_level(
    table: &RuleTable,
    real: &[bool],
    replay: &Replay,
    i: usize,
    op: CheckedOp,
    whole: bool,
    left: &[usize],
    right: &[usize],
    args: &[usize],
) -> Result<Level, CertFault> {
    let mut level = Level::Exact;
    let mut fault = None;
    let marker = phase_marker(op);
    let mut j = 0;
    while fault.is_none() && j < args.len() {
        match agreement(replay, i, args[j]) {
            Ok((x, y, l)) => {
                let unlike = marker && x != y;
                if x != left[j] || y != right[j] {
                    fault = Some(CertFault::Premise);
                } else if unlike
                    || (matches!(l, Level::Reorders)
                        && !lifts(
                            table,
                            replay,
                            i,
                            op,
                            j,
                            real[left[j]] && real[right[j]],
                            whole,
                            left[j],
                            right[j],
                        ))
                {
                    // A marker's children differ, or an agreement in the reals does not lift
                    // through `op`: the agreement does not lift through it.
                    fault = Some(CertFault::Level);
                } else {
                    level = join(level, l);
                    j += 1;
                }
            }
            Err(f) => fault = Some(f),
        }
    }
    match fault {
        Some(f) => Err(f),
        None => Ok(level),
    }
}

/// `Cong(a, b)` at step `i`.
#[allow(clippy::too_many_arguments)]
fn cong(
    stmt: &Statement,
    cert: &EquationalCert,
    table: &RuleTable,
    real: &[bool],
    replay: &Replay,
    i: usize,
    a: usize,
    b: usize,
) -> Result<Concl, CertFault> {
    let n = stmt.terms.ops.len();
    if a >= n || b >= n {
        return Err(CertFault::Index);
    }
    let left = children(&stmt.terms, a);
    let right = children(&stmt.terms, b);
    let args = step_args(cert, i);
    if !same_ops(stmt.terms.ops[a], stmt.terms.ops[b])
        || left.len() != right.len()
        || args.len() != left.len()
    {
        return Err(CertFault::Cong);
    }
    let whole = whole_pow(stmt, a);
    let level = cong_level(
        table,
        real,
        replay,
        i,
        stmt.terms.ops[a],
        whole,
        left,
        right,
        args,
    )?;
    Ok(Concl::Eq(a, b, level))
}

/// Whether the nodes `bound` bind every pattern node of row `r` (`base` its first): each an
/// existing node, each operator node's node that operator over the nodes its pattern children are
/// bound to.
fn binds(dag: &CheckedDag, table: &RuleTable, base: usize, bound: &[usize]) -> bool {
    let mut ok = true;
    let mut p = 0;
    while ok && p < bound.len() {
        ok = bound[p] < dag.ops.len() && pattern_node_binds(dag, table, base, p, bound);
        p += 1;
    }
    ok
}

/// Whether pattern node `p` of the row from `base` is bound to its operator over its pattern
/// children's bound nodes.
fn pattern_node_binds(
    dag: &CheckedDag,
    table: &RuleTable,
    base: usize,
    p: usize,
    bound: &[usize],
) -> bool {
    let g = base + p;
    match table.pats[g] {
        Pat::Var => true,
        Pat::Op(op) => {
            let m = bound[p];
            let kids = children(dag, m);
            let pats = &table.pat_children[table.pat_indptr[g]..table.pat_indptr[g + 1]];
            if !same_op(dag, table, dag.ops[m], op) || kids.len() != pats.len() {
                return false;
            }
            let mut j = 0;
            while j < kids.len() && pats[j] < bound.len() && kids[j] == bound[pats[j]] {
                j += 1;
            }
            j == kids.len()
        }
    }
}

/// An operator's constructor, numbered in declaration order.
fn op_code(op: CheckedOp) -> u8 {
    match op {
        CheckedOp::IntLit(_) => 0,
        CheckedOp::FloatLit(_) => 1,
        CheckedOp::StrLit(_) => 2,
        CheckedOp::VecEmpty => 3,
        CheckedOp::VecOf => 4,
        CheckedOp::TermLeaf => 5,
        CheckedOp::TermLiteral => 6,
        CheckedOp::TermBinary(_) => 7,
        CheckedOp::TermCompare(_) => 8,
        CheckedOp::TermUnary(_) => 9,
        CheckedOp::TermSelect => 10,
        CheckedOp::TermClamp => 11,
        CheckedOp::TermConvert => 12,
        CheckedOp::TermShaped(_) => 13,
        CheckedOp::TermReduce(_) => 14,
        CheckedOp::TermDot => 15,
        CheckedOp::TermState => 16,
        CheckedOp::TermHeld => 17,
        CheckedOp::TermStepped => 18,
        CheckedOp::TermMerged => 19,
        CheckedOp::TermFinished => 20,
        CheckedOp::TermBundle => 21,
        CheckedOp::TokenState => 22,
        CheckedOp::TokenSecond => 23,
        CheckedOp::TokenPair => 24,
        CheckedOp::TokenValue => 25,
        CheckedOp::TokenLiteral => 26,
        CheckedOp::TokenZero => 27,
        CheckedOp::TokenScalar => 28,
        CheckedOp::TokenColumn => 29,
        CheckedOp::TokenRow => 30,
        CheckedOp::TokenTimes => 31,
        CheckedOp::TokenPlus => 32,
        CheckedOp::TokenRead => 33,
        CheckedOp::TokenApplied => 34,
        CheckedOp::TokenExp => 35,
        CheckedOp::TokenExp2 => 36,
        CheckedOp::AffineDecayed => 37,
        CheckedOp::AffineDecayedAcross => 38,
        CheckedOp::AffineCorrected => 39,
        CheckedOp::AffineErasedBefore => 40,
        CheckedOp::AffineCorrectedBefore => 41,
        CheckedOp::AffineCoupled => 42,
        CheckedOp::AffineReadout => 43,
        CheckedOp::AffineApplied => 44,
        CheckedOp::ChunkToken => 45,
        CheckedOp::ChunkEntering => 46,
        CheckedOp::ChunkPrefix => 47,
        CheckedOp::ChunkDecay => 48,
        CheckedOp::ChunkAcrossPrefix => 49,
        CheckedOp::ChunkAcross => 50,
        CheckedOp::ChunkLoop => 51,
        CheckedOp::ChunkPlain => 52,
        CheckedOp::ChunkPair => 53,
        CheckedOp::ChunkOutputs => 54,
        CheckedOp::ChunkState => 55,
        CheckedOp::ChunkGram => 56,
        CheckedOp::ChunkRows => 57,
        CheckedOp::ChunkTimes => 58,
        CheckedOp::ChunkMatmul => 59,
        CheckedOp::ChunkPlus => 60,
        CheckedOp::ChunkMinus => 61,
        CheckedOp::ChunkSpread => 62,
        CheckedOp::ChunkWeighed => 63,
        CheckedOp::ChunkColumns => 64,
        CheckedOp::ChunkApplied => 65,
        CheckedOp::ChunkDecayed => 66,
        CheckedOp::ChunkWritten => 67,
        CheckedOp::ChunkSolve => 68,
        CheckedOp::ChunkDoubled => 69,
        CheckedOp::ChunkSubstituted => 70,
    }
}

/// A `Term` operator's primitive code (0 for an operator without one).
fn op_prim(op: CheckedOp) -> u8 {
    match op {
        CheckedOp::TermBinary(p) => binary_code(p),
        CheckedOp::TermCompare(p) => compare_code(p),
        CheckedOp::TermUnary(p) => unary_code(p),
        CheckedOp::TermShaped(p) => shaped_code(p),
        CheckedOp::TermReduce(p) => reduce_code(p),
        _ => 0,
    }
}

/// Whether two operators are one: two atoms of one value, or the same constructor over the same
/// primitive.
fn same_ops(a: CheckedOp, b: CheckedOp) -> bool {
    match (a, b) {
        (CheckedOp::IntLit(x), CheckedOp::IntLit(y)) => x == y,
        (CheckedOp::FloatLit(x), CheckedOp::FloatLit(y)) => x == y,
        (CheckedOp::StrLit(x), CheckedOp::StrLit(y)) => x == y,
        _ => op_code(a) == op_code(b) && op_prim(a) == op_prim(b),
    }
}

/// String `s` of a string table.
fn str_at<'a>(bytes: &'a [u8], indptr: &[usize], s: u32) -> &'a [u8] {
    &bytes[indptr[s as usize]..indptr[s as usize + 1]]
}

/// Whether two byte strings are one.
fn same_bytes(x: &[u8], y: &[u8]) -> bool {
    let mut j = 0;
    while j < x.len() && j < y.len() && x[j] == y[j] {
        j += 1;
    }
    j == x.len() && j == y.len()
}

/// Whether a term's operator `got` is a pattern's `want`: a string atom of the certificate's table
/// by its bytes against the rule table's, any other by its value.
fn same_op(dag: &CheckedDag, table: &RuleTable, got: CheckedOp, want: CheckedOp) -> bool {
    match (got, want) {
        (CheckedOp::StrLit(a), CheckedOp::StrLit(b)) => {
            names_str(&dag.str_indptr, a)
                && same_bytes(
                    str_at(&dag.str_bytes, &dag.str_indptr, a),
                    str_at(&table.str_bytes, &table.str_indptr, b),
                )
        }
        _ => same_ops(got, want),
    }
}

/// Node `m`'s integer, where it is an integer atom.
fn int_of(dag: &CheckedDag, m: usize) -> Option<i64> {
    match dag.ops[m] {
        CheckedOp::IntLit(v) => Some(v),
        _ => None,
    }
}

/// Node `m`'s integers, where it is a vector of integer atoms.
fn ints_of(dag: &CheckedDag, m: usize) -> Option<Vec<i64>> {
    match dag.ops[m] {
        CheckedOp::VecEmpty => Some(Vec::new()),
        CheckedOp::VecOf => {
            let kids = children(dag, m);
            let mut out = Vec::new();
            let mut ok = true;
            let mut j = 0;
            while ok && j < kids.len() {
                match int_of(dag, kids[j]) {
                    Some(v) => {
                        out.push(v);
                        j += 1;
                    }
                    None => ok = false,
                }
            }
            if ok { Some(out) } else { None }
        }
        _ => None,
    }
}

/// Whether `out` is `v` without its element at `i` (which indexes `v`).
fn removed(v: &[i64], i: i64, out: &[i64]) -> bool {
    if i < 0 || i as u64 >= v.len() as u64 || out.len() != v.len() - 1 {
        return false;
    }
    let at = i as usize;
    let mut j = 0;
    while j < out.len() && out[j] == v[if j < at { j } else { j + 1 }] {
        j += 1;
    }
    j == out.len()
}

/// Whether `out` is `v`'s element at `i`.
fn got(v: &[i64], i: i64, out: i64) -> bool {
    i >= 0 && (i as u64) < (v.len() as u64) && v[i as u64 as usize] == out
}

/// Whether primitive `prim` holds of the atoms at nodes `args`.
fn prim_holds(dag: &CheckedDag, prim: PrimId, args: &[usize]) -> bool {
    match prim {
        PrimId::Add | PrimId::Sub | PrimId::Max => {
            args.len() == 3
                && match (
                    int_of(dag, args[0]),
                    int_of(dag, args[1]),
                    int_of(dag, args[2]),
                ) {
                    (Some(a), Some(b), Some(c)) => match arith(prim, a, b) {
                        Some(v) => v == c,
                        None => false,
                    },
                    _ => false,
                }
        }
        PrimId::Le => {
            args.len() == 2
                && match (int_of(dag, args[0]), int_of(dag, args[1])) {
                    (Some(a), Some(b)) => a <= b,
                    _ => false,
                }
        }
        PrimId::VecLength => {
            args.len() == 2
                && match (ints_of(dag, args[0]), int_of(dag, args[1])) {
                    (Some(v), Some(n)) => n >= 0 && n as u64 == v.len() as u64,
                    _ => false,
                }
        }
        PrimId::VecRemove => {
            args.len() == 3
                && match (
                    ints_of(dag, args[0]),
                    int_of(dag, args[1]),
                    ints_of(dag, args[2]),
                ) {
                    (Some(v), Some(i), Some(out)) => removed(&v, i, &out),
                    _ => false,
                }
        }
        PrimId::VecGet => {
            args.len() == 3
                && match (
                    ints_of(dag, args[0]),
                    int_of(dag, args[1]),
                    int_of(dag, args[2]),
                ) {
                    (Some(v), Some(i), Some(out)) => got(&v, i, out),
                    _ => false,
                }
        }
    }
}

/// `a + b`, `a - b` or `max(a, b)`, where it fits an `i64` (egglog's `i64` arithmetic, which
/// never wraps silently in a sound derivation).
fn arith(prim: PrimId, a: i64, b: i64) -> Option<i64> {
    match prim {
        PrimId::Add => a.checked_add(b),
        PrimId::Sub => a.checked_sub(b),
        _ => Some(if a < b { b } else { a }),
    }
}

/// Whether the fact premise `s` (cited by step `i`) is fact `kind` of the nodes `want`.
fn fact_premise(
    replay: &Replay,
    i: usize,
    s: usize,
    kind: u16,
    want: &[usize],
) -> Result<Level, CertFault> {
    if s >= i {
        return Err(CertFault::Index);
    }
    match replay.concls[s] {
        Concl::Holds(k, start, end) => {
            if k == kind && same(&replay.concl_args[start..end], want) {
                Ok(Level::Exact)
            } else {
                Err(CertFault::Premise)
            }
        }
        Concl::Eq(..) => Err(CertFault::Premise),
    }
}

/// Whether a premise step discharges `guard`: an equality's or a fact's, not a primitive's.
fn cites(guard: Guard) -> bool {
    !matches!(guard, Guard::Prim(_))
}

/// The nodes guard `g`'s arguments are bound to.
fn guard_nodes(table: &RuleTable, g: usize, bound: &[usize]) -> Vec<usize> {
    let mut want: Vec<usize> = Vec::new();
    let mut k = table.guard_indptr[g];
    while k < table.guard_indptr[g + 1] {
        want.push(bound[table.guard_args[k]]);
        k += 1;
    }
    want
}

/// The level `guard` holds at over the nodes `want` its arguments are bound to: a primitive
/// evaluated, an equality or a fact discharged by premise step `premises[next]` (cited by step `i`).
fn guard_level(
    dag: &CheckedDag,
    replay: &Replay,
    i: usize,
    guard: Guard,
    want: &[usize],
    premises: &[usize],
    next: usize,
) -> Result<Level, CertFault> {
    match guard {
        Guard::Prim(prim) => {
            if prim_holds(dag, prim, want) {
                Ok(Level::Exact)
            } else {
                Err(CertFault::Prim)
            }
        }
        Guard::Eq => {
            let (x, y, l) = agreement(replay, i, premises[next])?;
            if want.len() == 2 && x == want[0] && y == want[1] {
                Ok(l)
            } else {
                Err(CertFault::Premise)
            }
        }
        Guard::Fact(kind) => fact_premise(replay, i, premises[next], kind, want),
    }
}

/// The level joining row `r`'s guards, discharged by the premise steps `premises` (cited by step
/// `i`, one per equality or fact guard, in order) over the bound nodes `bound`.
fn guards_level(
    dag: &CheckedDag,
    table: &RuleTable,
    replay: &Replay,
    i: usize,
    r: usize,
    bound: &[usize],
    premises: &[usize],
) -> Result<Level, CertFault> {
    let mut level = Level::Exact;
    let mut fault = None;
    let mut next = 0;
    let mut g = table.guard_rows[r];
    while fault.is_none() && g < table.guard_rows[r + 1] {
        let want = guard_nodes(table, g, bound);
        let got = guard_level(dag, replay, i, table.guards[g], &want, premises, next);
        match got {
            Ok(l) => {
                level = join(level, l);
                if cites(table.guards[g]) {
                    next += 1;
                }
                g += 1;
            }
            Err(f) => fault = Some(f),
        }
    }
    match fault {
        Some(f) => Err(f),
        None => Ok(level),
    }
}

/// The number of row `r`'s guards a step cites a premise step for.
fn premise_count(table: &RuleTable, r: usize) -> usize {
    let mut count = 0;
    let mut g = table.guard_rows[r];
    while g < table.guard_rows[r + 1] {
        if cites(table.guards[g]) {
            count += 1;
        }
        g += 1;
    }
    count
}

/// Whether a step reads its row backward.
fn backward(dir: Dir) -> bool {
    matches!(dir, Dir::Bwd)
}

/// Whether a fact of `kind` survives agreement at `level`.
fn survives(table: &RuleTable, kind: u16, level: Level) -> bool {
    let k = kind as usize;
    k < table.facts.len() && rank(level) <= rank(table.facts[k])
}

/// Whether a fact of `kind` moves only to the identical node (`RuleTable::pinned`).
fn pinned(table: &RuleTable, kind: u16) -> bool {
    let k = kind as usize;
    k < table.pinned.len() && table.pinned[k]
}

/// `Rule(r, dir)` at step `i`.
fn rule(
    stmt: &Statement,
    cert: &EquationalCert,
    table: &RuleTable,
    replay: &mut Replay,
    i: usize,
    r: usize,
    dir: Dir,
) -> Result<Concl, CertFault> {
    if r >= table.levels.len() {
        return Err(CertFault::Uncertified);
    }
    let args = step_args(cert, i);
    let base = table.pat_rows[r];
    let np = table.pat_rows[r + 1] - base;
    if args.len() < np || args.len() - np != premise_count(table, r) {
        return Err(CertFault::Binding);
    }
    let bound = &args[0..np];
    if !binds(&stmt.terms, table, base, bound) {
        return Err(CertFault::Binding);
    }
    let level = guards_level(
        &stmt.terms,
        table,
        replay,
        i,
        r,
        bound,
        &args[np..args.len()],
    )?;
    let heads = &table.head_args[table.head_indptr[r]..table.head_indptr[r + 1]];
    match table.heads[r] {
        Head::Union => {
            if heads.len() != 2 {
                return Err(CertFault::Binding);
            }
            let lhs = bound[heads[0]];
            let rhs = bound[heads[1]];
            let level = join(table.levels[r], level);
            match dir {
                Dir::Fwd => Ok(Concl::Eq(lhs, rhs, level)),
                Dir::Bwd => Ok(Concl::Eq(rhs, lhs, level)),
            }
        }
        Head::Fact(kind) => {
            if backward(dir) {
                return Err(CertFault::Binding);
            }
            if !survives(table, kind, level) {
                return Err(CertFault::Level);
            }
            let start = replay.concl_args.len();
            let mut k = 0;
            while k < heads.len() {
                replay.concl_args.push(bound[heads[k]]);
                k += 1;
            }
            Ok(Concl::Holds(kind, start, replay.concl_args.len()))
        }
    }
}

/// `Seed(f)`.
fn seed(stmt: &Statement, replay: &mut Replay, f: usize) -> Result<Concl, CertFault> {
    if f >= stmt.seeds.len() {
        return Err(CertFault::Index);
    }
    let args = &stmt.seed_args[stmt.seed_indptr[f]..stmt.seed_indptr[f + 1]];
    let n = stmt.terms.ops.len();
    let mut j = 0;
    while j < args.len() && args[j] < n {
        j += 1;
    }
    if j < args.len() {
        return Err(CertFault::Index);
    }
    match stmt.seeds[f] {
        Seed::Union(level) => {
            if args.len() == 2 {
                Ok(Concl::Eq(args[0], args[1], level))
            } else {
                Err(CertFault::Binding)
            }
        }
        Seed::Fact(kind) => {
            let start = replay.concl_args.len();
            let mut k = 0;
            while k < args.len() {
                replay.concl_args.push(args[k]);
                k += 1;
            }
            Ok(Concl::Holds(kind, start, replay.concl_args.len()))
        }
    }
}

/// `FactCong(s)` at step `i`.
fn fact_cong(
    cert: &EquationalCert,
    table: &RuleTable,
    replay: &mut Replay,
    i: usize,
    s: usize,
) -> Result<Concl, CertFault> {
    if s >= i {
        return Err(CertFault::Index);
    }
    let (kind, start, end) = match replay.concls[s] {
        Concl::Holds(k, a, b) => (k, a, b),
        Concl::Eq(..) => return Err(CertFault::Premise),
    };
    let args = step_args(cert, i);
    if args.len() != end - start {
        return Err(CertFault::Premise);
    }
    let out = replay.concl_args.len();
    let fixed = pinned(table, kind);
    let mut level = Level::Exact;
    let mut fault = None;
    let mut j = 0;
    while fault.is_none() && j < args.len() {
        match agreement(replay, i, args[j]) {
            Ok((x, y, l)) => {
                // A pinned fact reads its node, not only its value: it stays where it is.
                let moved = fixed && x != y;
                if x != replay.concl_args[start + j] {
                    fault = Some(CertFault::Premise);
                } else if moved {
                    fault = Some(CertFault::Level);
                } else {
                    replay.concl_args.push(y);
                    level = join(level, l);
                    j += 1;
                }
            }
            Err(f) => fault = Some(f),
        }
    }
    match fault {
        Some(f) => Err(f),
        None => {
            if survives(table, kind, level) {
                Ok(Concl::Holds(kind, out, replay.concl_args.len()))
            } else {
                Err(CertFault::Level)
            }
        }
    }
}

/// Step `i`'s conclusion.
fn step(
    stmt: &Statement,
    cert: &EquationalCert,
    table: &RuleTable,
    real: &[bool],
    replay: &mut Replay,
    i: usize,
) -> Result<Concl, CertFault> {
    match cert.steps[i] {
        CertStep::Refl(a) => {
            if a < stmt.terms.ops.len() {
                Ok(Concl::Eq(a, a, Level::Exact))
            } else {
                Err(CertFault::Index)
            }
        }
        CertStep::Symm(s) => {
            let (a, b, l) = agreement(replay, i, s)?;
            Ok(Concl::Eq(b, a, l))
        }
        CertStep::Trans(s, t) => {
            let (a, b, l) = agreement(replay, i, s)?;
            let (c, d, m) = agreement(replay, i, t)?;
            if b == c {
                Ok(Concl::Eq(a, d, join(l, m)))
            } else {
                Err(CertFault::Premise)
            }
        }
        CertStep::Cong(a, b) => cong(stmt, cert, table, real, replay, i, a, b),
        CertStep::Rule(r, dir) => rule(stmt, cert, table, replay, i, r, dir),
        CertStep::Seed(f) => seed(stmt, replay, f),
        CertStep::FactCong(s) => fact_cong(cert, table, replay, i, s),
    }
}

/// Whether every index in `xs` is below `n`.
pub(crate) fn all_below(xs: &[usize], n: usize) -> bool {
    let mut k = 0;
    while k < xs.len() && xs[k] < n {
        k += 1;
    }
    k == xs.len()
}

/// Whether every pattern string of the table is one of its strings.
fn pat_strs_named(t: &RuleTable) -> bool {
    let mut ok = true;
    let mut g = 0;
    while ok && g < t.pats.len() {
        if let Pat::Op(CheckedOp::StrLit(b)) = t.pats[g] {
            ok = names_str(&t.str_indptr, b);
        }
        g += 1;
    }
    ok
}

/// Whether row `r`'s guard and head arguments are all among its pattern nodes.
fn row_args_closed(t: &RuleTable, r: usize) -> bool {
    let np = t.pat_rows[r + 1] - t.pat_rows[r];
    let mut ok = true;
    let mut g = t.guard_rows[r];
    while ok && g < t.guard_rows[r + 1] {
        ok = all_below(&t.guard_args[t.guard_indptr[g]..t.guard_indptr[g + 1]], np);
        g += 1;
    }
    ok && all_below(&t.head_args[t.head_indptr[r]..t.head_indptr[r + 1]], np)
}

/// Whether the table is laid out: its pattern, guard and head spans well formed over its rows,
/// every pattern string one of its strings and each row's guard and head arguments among the row's
/// pattern nodes.
fn table_laid(t: &RuleTable) -> bool {
    let rows = t.levels.len();
    let mut ok = spans_ok(&t.pat_rows, t.pats.len())
        && t.pat_rows.len() - 1 == rows
        && spans_ok(&t.pat_indptr, t.pat_children.len())
        && t.pat_indptr.len() - 1 == t.pats.len()
        && spans_ok(&t.str_indptr, t.str_bytes.len())
        && spans_ok(&t.guard_rows, t.guards.len())
        && t.guard_rows.len() - 1 == rows
        && spans_ok(&t.guard_indptr, t.guard_args.len())
        && t.guard_indptr.len() - 1 == t.guards.len()
        && t.heads.len() == rows
        && spans_ok(&t.head_indptr, t.head_args.len())
        && t.head_indptr.len() - 1 == rows
        && t.nonzero.len() == t.facts.len()
        && t.no_neg_zero.len() == t.facts.len()
        && t.pinned.len() == t.facts.len()
        && pat_strs_named(t);
    let mut r = 0;
    while ok && r < rows {
        ok = row_args_closed(t, r);
        r += 1;
    }
    ok
}

/// The level each of the statement's claims holds at, under its seeds: every step's conclusion
/// recomputed from the steps before it and the table, each claim's proof step concluding that its
/// source agrees with its extracted term.
pub fn check_cert(
    stmt: &Statement,
    cert: &EquationalCert,
    table: &RuleTable,
) -> Result<Vec<Level>, CertRejected> {
    if !table_laid(table) {
        return Err(CertRejected {
            step: 0,
            fault: CertFault::Table,
        });
    }
    let laid_out = check_layout(&stmt.terms).is_ok()
        && spans_ok(&cert.step_indptr, cert.step_args.len())
        && cert.step_indptr.len() - 1 == cert.steps.len()
        && spans_ok(&stmt.seed_indptr, stmt.seed_args.len())
        && stmt.seed_indptr.len() - 1 == stmt.seeds.len();
    if !laid_out {
        return Err(CertRejected {
            step: 0,
            fault: CertFault::Layout,
        });
    }
    let types = match &stmt.sorting {
        Sorting::Term(c) => type_term_dag(&stmt.terms, c),
        Sorting::Lang(l) => sort_dag(&stmt.terms, *l),
    };
    let real = match types {
        Ok(t) => real_nodes(&stmt.sorting, &t),
        Err(_) => {
            return Err(CertRejected {
                step: 0,
                fault: CertFault::Layout,
            });
        }
    };
    let mut replay = Replay {
        concls: Vec::new(),
        concl_args: Vec::new(),
    };
    let mut fault = None;
    let mut i = 0;
    while fault.is_none() && i < cert.steps.len() {
        match step(stmt, cert, table, &real, &mut replay, i) {
            Ok(c) => {
                replay.concls.push(c);
                i += 1;
            }
            Err(f) => fault = Some(f),
        }
    }
    if let Some(f) = fault {
        return Err(CertRejected { step: i, fault: f });
    }
    claims(stmt, cert, &replay)
}

/// The level each of the statement's claims holds at, by the proof step the certificate gives it.
fn claims(
    stmt: &Statement,
    cert: &EquationalCert,
    replay: &Replay,
) -> Result<Vec<Level>, CertRejected> {
    let mut levels = Vec::new();
    let mut ok = cert.proofs.len() == stmt.claims.len();
    let mut c = 0;
    while ok && c < stmt.claims.len() {
        match claim_level(replay, stmt.claims[c], cert.proofs[c]) {
            Some(l) => {
                levels.push(l);
                c += 1;
            }
            None => ok = false,
        }
    }
    if ok {
        Ok(levels)
    } else {
        Err(CertRejected {
            step: cert.steps.len(),
            fault: CertFault::Claim,
        })
    }
}

/// The level step `proof` concludes `claim`'s source agrees with its extracted term at.
fn claim_level(replay: &Replay, claim: Claim, proof: usize) -> Option<Level> {
    if proof >= replay.concls.len() {
        return None;
    }
    match replay.concls[proof] {
        Concl::Eq(a, b, l) => {
            if a == claim.source && b == claim.extracted {
                Some(l)
            } else {
                None
            }
        }
        Concl::Holds(..) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::kernel::{Aval, DtypeInfo, ParamContract, ParamPrim, ReducePrim};

    const IS_ZERO: u16 = 0;
    const SHAPE: u16 = 1;
    const POSITIVE: u16 = 2;
    const SLOT: u16 = 3;
    const PEAKED: u16 = 4;
    const NO_NEG_ZERO: u16 = 5;
    const F32: u32 = 0;
    const BOOL: u32 = 1;
    const C64: u32 = 2;
    const ADD: Pat = Pat::Op(CheckedOp::TermBinary(BinaryPrim::Add));

    /// Row 0: `x + z = x` over integers where `z` is zero (a fact), exact. Row 1: `a + b = b + a`,
    /// reordered. Row 2: a walk's `finished(m)` is the state `s` slot `m` carries where `m` is
    /// peaked, exact. Kinds `SLOT` (`m` carries `s`) and `PEAKED` read their nodes: pinned.
    fn table() -> RuleTable {
        RuleTable {
            levels: vec![Level::Exact, Level::Reorders, Level::Exact],
            heads: vec![Head::Union, Head::Union, Head::Union],
            head_indptr: vec![0, 2, 4, 6],
            head_args: vec![3, 0, 3, 4, 2, 1],
            pat_rows: vec![0, 4, 9, 12],
            pats: vec![
                Pat::Var,
                Pat::Var,
                Pat::Var,
                ADD,
                Pat::Var,
                Pat::Var,
                Pat::Var,
                ADD,
                ADD,
                Pat::Var,
                Pat::Var,
                Pat::Op(CheckedOp::TermFinished),
            ],
            pat_indptr: vec![0, 0, 0, 0, 3, 3, 3, 3, 6, 9, 9, 9, 10],
            pat_children: vec![0, 1, 2, 0, 1, 2, 1, 0, 2, 0],
            guard_rows: vec![0, 1, 1, 3],
            guards: vec![Guard::Fact(IS_ZERO), Guard::Fact(SLOT), Guard::Fact(PEAKED)],
            guard_indptr: vec![0, 1, 3, 4],
            guard_args: vec![1, 0, 1, 0],
            facts: vec![
                Level::Exact,
                Level::Bounded,
                Level::Reorders,
                Level::Bounded,
                Level::Bounded,
                Level::Exact,
            ],
            nonzero: vec![false, false, true, false, false, false],
            no_neg_zero: vec![false, false, false, false, false, true],
            pinned: vec![false, false, false, true, true, false],
            str_bytes: vec![],
            str_indptr: vec![0],
        }
    }

    /// Terms, every one a scalar: 0-6 the integers `0`-`6`; 7 `x = leaf(0)`; 8 `z = literal(0)`;
    /// 9 `x + z`; 10 `z + x`; 11 `sign(x + z)`; 12 `sign(x)`; 13 `p = literal(1)` (+0); 14
    /// `n = literal(2)` (-0); 15 `x / p`; 16 `x / n`; 17 `p / x`; 18 `n / x`; 19 `q = literal(3)`
    /// (complex -1+0i); 20 `r = literal(4)` (complex -1-0i); 21 `q' = literal(3)`; 22 `log(q)`; 23
    /// `log(r)`; 24 `log(q')`; 25 `s = literal(5)` (a positive radicand); 26 `s' = literal(6)`; 27
    /// `rsqrt(s)`; 28 `rsqrt(s')`; 29 `sqrt(s)`; 30 `sqrt(s')`; 31 the integer `7`; 32 `p ** 2`; 33
    /// `n ** 2`; 34 `p ** -1`; 35 `n ** -1`; 36 the integer `8`; 37 `x ⊛ p`; 38 `x ⊛ n`; 39
    /// `stepped(p)`; 40 `stepped(n)`; 41 no axes; 42, 43 the integers `9`, `10`; 44 `sum(x)` and 45
    /// `max(x)` over no axes; 46 `stepped(sum(x))`; 47 `stepped(max(x))`; 48 `stepped(sum(x))`
    /// again; 49 `finished(max(x))`. Parameters: 0 `add`, 1 `sign`, 2 `div`, 3 `log`, 4
    /// `rsqrt`, 5 `sqrt`, 6 `integer_pow` `y = 2`, 7 `integer_pow` `y = -1`.
    fn terms() -> CheckedDag {
        let add = CheckedOp::TermBinary(BinaryPrim::Add);
        let div = CheckedOp::TermBinary(BinaryPrim::Div);
        let sign = CheckedOp::TermUnary(UnaryPrim::Sign);
        let log = CheckedOp::TermUnary(UnaryPrim::Log);
        let pow = CheckedOp::TermUnary(UnaryPrim::IntegerPow);
        let fmul = CheckedOp::TermBinary(BinaryPrim::Fmul);
        let nodes: [(CheckedOp, &[usize]); 50] = [
            (CheckedOp::IntLit(0), &[]),
            (CheckedOp::IntLit(1), &[]),
            (CheckedOp::IntLit(2), &[]),
            (CheckedOp::IntLit(3), &[]),
            (CheckedOp::IntLit(4), &[]),
            (CheckedOp::IntLit(5), &[]),
            (CheckedOp::IntLit(6), &[]),
            (CheckedOp::TermLeaf, &[0]),
            (CheckedOp::TermLiteral, &[0]),
            (add, &[7, 8, 0]),
            (add, &[8, 7, 0]),
            (sign, &[9, 1]),
            (sign, &[7, 1]),
            (CheckedOp::TermLiteral, &[1]),
            (CheckedOp::TermLiteral, &[2]),
            (div, &[7, 13, 2]),
            (div, &[7, 14, 2]),
            (div, &[13, 7, 2]),
            (div, &[14, 7, 2]),
            (CheckedOp::TermLiteral, &[3]),
            (CheckedOp::TermLiteral, &[4]),
            (CheckedOp::TermLiteral, &[3]),
            (log, &[19, 3]),
            (log, &[20, 3]),
            (log, &[21, 3]),
            (CheckedOp::TermLiteral, &[5]),
            (CheckedOp::TermLiteral, &[6]),
            (CheckedOp::TermUnary(UnaryPrim::Rsqrt), &[25, 4]),
            (CheckedOp::TermUnary(UnaryPrim::Rsqrt), &[26, 4]),
            (CheckedOp::TermUnary(UnaryPrim::Sqrt), &[25, 5]),
            (CheckedOp::TermUnary(UnaryPrim::Sqrt), &[26, 5]),
            (CheckedOp::IntLit(7), &[]),
            (pow, &[13, 6]),
            (pow, &[14, 6]),
            (pow, &[13, 31]),
            (pow, &[14, 31]),
            (CheckedOp::IntLit(8), &[]),
            (fmul, &[7, 13, 36]),
            (fmul, &[7, 14, 36]),
            (CheckedOp::TermStepped, &[13]),
            (CheckedOp::TermStepped, &[14]),
            (CheckedOp::VecEmpty, &[]),
            (CheckedOp::IntLit(9), &[]),
            (CheckedOp::IntLit(10), &[]),
            (CheckedOp::TermReduce(ReducePrim::Sum), &[7, 41, 42]),
            (CheckedOp::TermReduce(ReducePrim::Max), &[7, 41, 43]),
            (CheckedOp::TermStepped, &[44]),
            (CheckedOp::TermStepped, &[45]),
            (CheckedOp::TermStepped, &[44]),
            (CheckedOp::TermFinished, &[45]),
        ];
        let mut dag = CheckedDag {
            ops: Vec::new(),
            child_indptr: vec![0],
            child_indices: Vec::new(),
            str_bytes: vec![],
            str_indptr: vec![0],
            root: 30,
        };
        for (op, kids) in nodes {
            dag.ops.push(op);
            dag.child_indices.extend_from_slice(kids);
            dag.child_indptr.push(dag.child_indices.len());
        }
        dag
    }

    /// The frozen contract `terms()` is typed under: `x` and every literal an `f32` scalar but `q`
    /// and `r`, `complex64` ones; a derivation's markers admitted.
    fn contract() -> TermContract {
        let scalar = |dtype| Aval {
            dims: vec![],
            dtype,
        };
        let param = |prim| ParamContract {
            prim,
            axes: vec![],
            dims: vec![],
            out_dtype: None,
            exponent: 0,
            dot: None,
        };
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
                    kind: DtypeKind::Complex,
                    bits: 64,
                    real: F32,
                },
            ],
            bool_dtype: BOOL,
            leaves: vec![scalar(F32)],
            literals: vec![
                scalar(F32),
                scalar(F32),
                scalar(F32),
                scalar(C64),
                scalar(C64),
                scalar(F32),
                scalar(F32),
            ],
            states: vec![],
            params: vec![
                param(ParamPrim::Binary(BinaryPrim::Add)),
                param(ParamPrim::Unary(UnaryPrim::Sign)),
                param(ParamPrim::Binary(BinaryPrim::Div)),
                param(ParamPrim::Unary(UnaryPrim::Log)),
                param(ParamPrim::Unary(UnaryPrim::Rsqrt)),
                param(ParamPrim::Unary(UnaryPrim::Sqrt)),
                ParamContract {
                    exponent: 2,
                    ..param(ParamPrim::Unary(UnaryPrim::IntegerPow))
                },
                ParamContract {
                    exponent: -1,
                    ..param(ParamPrim::Unary(UnaryPrim::IntegerPow))
                },
                param(ParamPrim::Binary(BinaryPrim::Mul)),
                param(ParamPrim::Reduce(ReducePrim::Sum)),
                param(ParamPrim::Reduce(ReducePrim::Max)),
            ],
            roots: vec![],
            trailing_roots: true,
            rescaled: vec![],
            markers: true,
            root_sides: None,
        }
    }

    /// A statement over `terms()`, under its seeds, of each claim `(source, extracted, _)`; and a
    /// certificate of `steps` proving each claim by the step its third entry names.
    fn case(
        steps: Vec<(CertStep, Vec<usize>)>,
        claims: Vec<(usize, usize, usize)>,
    ) -> (Statement, EquationalCert) {
        let mut step_indptr = vec![0];
        let mut step_args = Vec::new();
        let mut kinds = Vec::new();
        for (st, args) in steps {
            kinds.push(st);
            step_args.extend(args);
            step_indptr.push(step_args.len());
        }
        // Seeds: 0 `z` is zero, 1 `x + z` has a shape, 2 `x + z` is zero, 3 `z + x` and `x + z`
        // equal in the reals, 4 `p` (+0) and `n` (-0) equal in the reals, 5 `q` (-1+0i) and `r`
        // (-1-0i) equal in the reals, 6 `q` and `q'` bit for bit (the same literal), 7 `s` and
        // `s'` equal in the reals, 8 `s` positive, 9 `sum(x)` and `max(x)` over no axes bit for
        // bit, 10 `sum(x)` carries `stepped(sum(x))`, 11 `max(x)` is peaked, 12 `max(x)` carries
        // `stepped(max(x))`, 13 `sum(x)` has a shape.
        let statement = Statement {
            terms: terms(),
            sorting: Sorting::Term(contract()),
            seeds: vec![
                Seed::Fact(IS_ZERO),
                Seed::Fact(SHAPE),
                Seed::Fact(IS_ZERO),
                Seed::Union(Level::Reorders),
                Seed::Union(Level::Reorders),
                Seed::Union(Level::Reorders),
                Seed::Union(Level::Exact),
                Seed::Union(Level::Reorders),
                Seed::Fact(POSITIVE),
                Seed::Union(Level::Exact),
                Seed::Fact(SLOT),
                Seed::Fact(PEAKED),
                Seed::Fact(SLOT),
                Seed::Fact(SHAPE),
            ],
            seed_indptr: vec![0, 1, 2, 3, 5, 7, 9, 11, 13, 14, 16, 18, 19, 21, 22],
            seed_args: vec![
                8, 9, 9, 10, 9, 13, 14, 19, 20, 19, 21, 25, 26, 25, 44, 45, 44, 46, 45, 45, 47, 44,
            ],
            claims: claims
                .iter()
                .map(|&(source, extracted, _)| Claim { source, extracted })
                .collect(),
        };
        let cert = EquationalCert {
            steps: kinds,
            step_indptr,
            step_args,
            proofs: claims.iter().map(|&(_, _, proof)| proof).collect(),
        };
        (statement, cert)
    }

    fn check((stmt, cert): &(Statement, EquationalCert)) -> Result<Vec<Level>, CertRejected> {
        check_cert(stmt, cert, &table())
    }

    #[test]
    fn replays_a_guarded_rule_under_its_seed() {
        let c = case(
            vec![
                (CertStep::Seed(0), vec![]),
                (CertStep::Rule(0, Dir::Fwd), vec![7, 8, 0, 9, 0]),
            ],
            vec![(9, 7, 1)],
        );
        assert_eq!(check(&c), Ok(vec![Level::Exact]));
    }

    #[test]
    fn congruence_and_chains_join_levels() {
        // 0: z is zero; 1: x + z = x; 2: x + z = z + x (reordered); 3: z + x = x;
        // 4: param = param; 5: sign(x + z) = sign(x).
        let c = case(
            vec![
                (CertStep::Seed(0), vec![]),
                (CertStep::Rule(0, Dir::Fwd), vec![7, 8, 0, 9, 0]),
                (CertStep::Rule(1, Dir::Fwd), vec![7, 8, 0, 9, 10]),
                (CertStep::Trans(2, 1), vec![]),
                (CertStep::Refl(1), vec![]),
                (CertStep::Cong(11, 12), vec![1, 4]),
            ],
            vec![(11, 12, 5), (10, 7, 3)],
        );
        // Step 3 chains `z + x = x + z` backwards: rejected, step 2's ends do not meet step 1's.
        assert_eq!(
            check(&c),
            Err(CertRejected {
                step: 3,
                fault: CertFault::Premise
            })
        );
        let c = case(
            vec![
                (CertStep::Seed(0), vec![]),
                (CertStep::Rule(0, Dir::Fwd), vec![7, 8, 0, 9, 0]),
                (CertStep::Rule(1, Dir::Bwd), vec![7, 8, 0, 9, 10]),
                (CertStep::Trans(2, 1), vec![]),
                (CertStep::Refl(1), vec![]),
                (CertStep::Cong(11, 12), vec![1, 4]),
            ],
            vec![(11, 12, 5), (10, 7, 3)],
        );
        assert_eq!(check(&c), Ok(vec![Level::Exact, Level::Reorders]));
    }

    #[test]
    fn a_union_seed_concludes_at_the_level_its_caller_states() {
        // Seed 3: `z + x` and `x + z` declared equal in the reals only.
        let c = case(
            vec![(CertStep::Seed(3), vec![]), (CertStep::Symm(0), vec![])],
            vec![(10, 9, 0), (9, 10, 1)],
        );
        assert_eq!(check(&c), Ok(vec![Level::Reorders, Level::Reorders]));
    }

    #[test]
    fn congruence_lifts_real_agreement_only_through_operands_read_for_their_value() {
        let rejected = |step| {
            Err(CertRejected {
                step,
                fault: CertFault::Level,
            })
        };
        // `x / p` and `x / n`: +0 and -0 agree in the reals, yet the quotients are opposite
        // infinities at x = 1. A divisor not known never zero lifts to nothing.
        let divisor = case(
            vec![
                (CertStep::Refl(7), vec![]),
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(2), vec![]),
                (CertStep::Cong(15, 16), vec![0, 1, 2]),
            ],
            vec![],
        );
        assert_eq!(check(&divisor), rejected(3));
        // `p / x` and `n / x`: the dividends agree in the reals, the divisor bit for bit.
        let dividend = case(
            vec![
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(7), vec![]),
                (CertStep::Refl(2), vec![]),
                (CertStep::Cong(17, 18), vec![0, 1, 2]),
            ],
            vec![(17, 18, 3)],
        );
        assert_eq!(check(&dividend), Ok(vec![Level::Reorders]));
        // `x ⊛ p` and `x ⊛ n` (a contracted multiply): it reads its operands' real values as `mul`
        // does, so the products agree in the reals.
        let contracted = case(
            vec![
                (CertStep::Refl(7), vec![]),
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(36), vec![]),
                (CertStep::Cong(37, 38), vec![0, 1, 2]),
            ],
            vec![(37, 38, 3)],
        );
        assert_eq!(check(&contracted), Ok(vec![Level::Reorders]));
        // `stepped(p)` and `stepped(n)`: a walk's step is no function of its operand's value. It
        // folds the operand into the state carried across tiles by the operand's role: on
        // singleton tiles `sum(x)` and `max(x)` agree for every input, yet after a tile of 2 a tile
        // of 3 steps the sum to 5 and the maximum to 3. Operands agreeing in the reals lift to
        // nothing.
        let marker = case(
            vec![
                (CertStep::Seed(4), vec![]),
                (CertStep::Cong(39, 40), vec![0]),
            ],
            vec![],
        );
        assert_eq!(check(&marker), rejected(1));
        // `stepped(sum(x))` and `stepped(max(x))` over no axes: the sum and the maximum agree bit
        // for bit for every `x`, yet a walk steps each by its role. A marker lifts no agreement,
        // at any level, but between identical children.
        let roles = case(
            vec![
                (CertStep::Seed(9), vec![]),
                (CertStep::Cong(46, 47), vec![0]),
            ],
            vec![],
        );
        assert_eq!(check(&roles), rejected(1));
        let one_role = case(
            vec![
                (CertStep::Refl(44), vec![]),
                (CertStep::Cong(46, 48), vec![0]),
            ],
            vec![(46, 48, 1)],
        );
        assert_eq!(check(&one_role), Ok(vec![Level::Exact]));
        // `log(q)` and `log(r)`: a complex logarithm takes -1+0i and -1-0i to opposite sides of
        // its branch cut (+πi against -πi).
        let branch = case(
            vec![
                (CertStep::Seed(5), vec![]),
                (CertStep::Refl(3), vec![]),
                (CertStep::Cong(22, 23), vec![0, 1]),
            ],
            vec![],
        );
        assert_eq!(check(&branch), rejected(2));
        // `log(q)` and `log(q')`: operands agreeing bit for bit lift.
        let same = case(
            vec![
                (CertStep::Seed(6), vec![]),
                (CertStep::Refl(3), vec![]),
                (CertStep::Cong(22, 24), vec![0, 1]),
            ],
            vec![(22, 24, 2)],
        );
        assert_eq!(check(&same), Ok(vec![Level::Exact]));
    }

    #[test]
    fn a_real_operand_known_never_zero_lifts_through_rsqrt() {
        // An RMSNorm radicand `s` reordered into `s'`: real, and positive by seed 8.
        let positive = case(
            vec![
                (CertStep::Seed(7), vec![]),
                (CertStep::Seed(8), vec![]),
                (CertStep::Refl(4), vec![]),
                (CertStep::Cong(27, 28), vec![0, 2]),
            ],
            vec![(27, 28, 3)],
        );
        assert_eq!(check(&positive), Ok(vec![Level::Reorders]));
        // Without the fact, -0 against +0 would reach `rsqrt` as opposite infinities.
        let unknown = case(
            vec![
                (CertStep::Seed(7), vec![]),
                (CertStep::Refl(4), vec![]),
                (CertStep::Cong(27, 28), vec![0, 1]),
            ],
            vec![],
        );
        assert_eq!(
            check(&unknown),
            Err(CertRejected {
                step: 2,
                fault: CertFault::Level
            })
        );
        // A real `sqrt` reads no sign of zero and has no branch cut: no fact needed.
        let root = case(
            vec![
                (CertStep::Seed(7), vec![]),
                (CertStep::Refl(5), vec![]),
                (CertStep::Cong(29, 30), vec![0, 1]),
            ],
            vec![(29, 30, 2)],
        );
        assert_eq!(check(&root), Ok(vec![Level::Reorders]));
    }

    #[test]
    fn an_integer_power_lifts_by_its_frozen_exponent() {
        // `x ** 2` is a polynomial: +0 and -0 squared are both +0, with no fact needed.
        let square = case(
            vec![
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(6), vec![]),
                (CertStep::Cong(32, 33), vec![0, 1]),
            ],
            vec![(32, 33, 2)],
        );
        assert_eq!(check(&square), Ok(vec![Level::Reorders]));
        // `x ** -1` reads the zero's sign: +inf against -inf.
        let reciprocal = case(
            vec![
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(31), vec![]),
                (CertStep::Cong(34, 35), vec![0, 1]),
            ],
            vec![],
        );
        assert_eq!(
            check(&reciprocal),
            Err(CertRejected {
                step: 2,
                fault: CertFault::Level
            })
        );
    }

    #[test]
    fn rejects_a_table_whose_rows_reach_outside_their_spans() {
        let c = case(vec![(CertStep::Refl(7), vec![])], vec![]);
        assert_eq!(check(&c), Ok(vec![]));
        let mut head_past_row = table();
        head_past_row.head_args[1] = 4;
        let mut guard_past_row = table();
        guard_past_row.guard_args[0] = 4;
        let mut unheld_string = table();
        unheld_string.pats[0] = Pat::Op(CheckedOp::StrLit(0));
        let mut row_without_head = table();
        row_without_head.heads.pop();
        for t in [
            head_past_row,
            guard_past_row,
            unheld_string,
            row_without_head,
        ] {
            assert_eq!(
                check_cert(&c.0, &c.1, &t),
                Err(CertRejected {
                    step: 0,
                    fault: CertFault::Table
                })
            );
        }
    }

    #[test]
    fn rejects_bindings_rules_and_claims_the_steps_do_not_support() {
        let bad_binding = case(
            vec![
                (CertStep::Seed(0), vec![]),
                (CertStep::Rule(0, Dir::Fwd), vec![7, 8, 0, 10, 0]),
            ],
            vec![],
        );
        assert_eq!(
            check(&bad_binding),
            Err(CertRejected {
                step: 1,
                fault: CertFault::Binding
            })
        );
        let missing_fact = case(
            vec![
                (CertStep::Seed(1), vec![]),
                (CertStep::Rule(0, Dir::Fwd), vec![7, 8, 0, 9, 0]),
            ],
            vec![],
        );
        assert_eq!(
            check(&missing_fact),
            Err(CertRejected {
                step: 1,
                fault: CertFault::Premise
            })
        );
        let runtime_rule = case(vec![(CertStep::Rule(3, Dir::Fwd), vec![])], vec![]);
        assert_eq!(
            check(&runtime_rule),
            Err(CertRejected {
                step: 0,
                fault: CertFault::Uncertified
            })
        );
        let forward = case(vec![(CertStep::Symm(0), vec![])], vec![]);
        assert_eq!(
            check(&forward),
            Err(CertRejected {
                step: 0,
                fault: CertFault::Index
            })
        );
        let swapped = case(
            vec![
                (CertStep::Seed(0), vec![]),
                (CertStep::Rule(0, Dir::Fwd), vec![7, 8, 0, 9, 0]),
            ],
            vec![(7, 9, 1)],
        );
        assert_eq!(
            check(&swapped),
            Err(CertRejected {
                step: 2,
                fault: CertFault::Claim
            })
        );
        let mut unproved = case(vec![(CertStep::Refl(7), vec![])], vec![(7, 7, 0)]);
        unproved.1.proofs.clear();
        assert_eq!(
            check(&unproved),
            Err(CertRejected {
                step: 1,
                fault: CertFault::Claim
            })
        );
    }

    #[test]
    fn a_fact_moves_only_across_agreements_it_survives() {
        // shape(x + z) moves to z + x across a reordering; is_zero(x + z) cannot cross one.
        let shape = case(
            vec![
                (CertStep::Seed(1), vec![]),
                (CertStep::Rule(1, Dir::Fwd), vec![7, 8, 0, 9, 10]),
                (CertStep::FactCong(0), vec![1]),
            ],
            vec![],
        );
        assert_eq!(check(&shape), Ok(vec![]));
        let zero = case(
            vec![
                (CertStep::Seed(2), vec![]),
                (CertStep::Rule(1, Dir::Fwd), vec![7, 8, 0, 9, 10]),
                (CertStep::FactCong(0), vec![1]),
            ],
            vec![],
        );
        assert_eq!(
            check(&zero),
            Err(CertRejected {
                step: 2,
                fault: CertFault::Level
            })
        );
    }

    /// A sum and a maximum over one element agree bit for bit, yet each carries its own slot: the
    /// sum's slot does not move to the maximum (`SLOT` is pinned), so the finished maximum cannot
    /// be shown to read the sum's state. The maximum's own slot finishes it; a pinned fact stays
    /// put across identity moves; the same agreement moves the sum's shape, a fact of its value.
    #[test]
    fn a_pinned_fact_moves_only_to_its_own_node() {
        let level = |step| {
            Err(CertRejected {
                step,
                fault: CertFault::Level,
            })
        };
        let borrowed = case(
            vec![
                (CertStep::Seed(10), vec![]),
                (CertStep::Seed(9), vec![]),
                (CertStep::Refl(46), vec![]),
                (CertStep::FactCong(0), vec![1, 2]),
                (CertStep::Seed(11), vec![]),
                (CertStep::Rule(2, Dir::Fwd), vec![45, 46, 49, 3, 4]),
            ],
            vec![(49, 46, 5)],
        );
        assert_eq!(check(&borrowed), level(3));
        let own = case(
            vec![
                (CertStep::Seed(12), vec![]),
                (CertStep::Seed(11), vec![]),
                (CertStep::Rule(2, Dir::Fwd), vec![45, 47, 49, 0, 1]),
            ],
            vec![(49, 47, 2)],
        );
        assert_eq!(check(&own), Ok(vec![Level::Exact]));
        let stays = case(
            vec![
                (CertStep::Seed(10), vec![]),
                (CertStep::Refl(44), vec![]),
                (CertStep::Refl(46), vec![]),
                (CertStep::FactCong(0), vec![1, 2]),
            ],
            vec![],
        );
        assert_eq!(check(&stays), Ok(vec![]));
        let shape = case(
            vec![
                (CertStep::Seed(13), vec![]),
                (CertStep::Seed(9), vec![]),
                (CertStep::FactCong(0), vec![1]),
            ],
            vec![],
        );
        assert_eq!(check(&shape), Ok(vec![]));
    }

    #[test]
    fn a_pattern_string_matches_a_term_string_of_its_bytes() {
        let mut t = table();
        t.str_bytes = b"float32add".to_vec();
        t.str_indptr = vec![0, 7, 10];
        let mut dag = terms();
        dag.str_bytes = b"add".to_vec();
        dag.str_indptr = vec![0, 3];
        assert!(same_op(
            &dag,
            &t,
            CheckedOp::StrLit(0),
            CheckedOp::StrLit(1)
        ));
        assert!(!same_op(
            &dag,
            &t,
            CheckedOp::StrLit(0),
            CheckedOp::StrLit(0)
        ));
        assert!(!same_op(
            &dag,
            &t,
            CheckedOp::StrLit(1),
            CheckedOp::StrLit(1)
        ));
    }

    #[test]
    fn no_neg_zero_lifts_real_division_only_when_both_sides_hold() {
        // Real `x / p` (15) vs `x / n` (16), where `p` (13) and `n` (14) agree at `Reorders`
        // (seed 4). Holding `NO_NEG_ZERO` on only `p` must still reject `Cong(15, 16)` because
        // `n` could be `-0.0`; holding it on BOTH `p` and `n` lifts real division cleanly.
        let (mut stmt_one, cert_one) = case(
            vec![
                (CertStep::Refl(7), vec![]),
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(2), vec![]),
                (CertStep::Seed(14), vec![]),
                (CertStep::Cong(15, 16), vec![0, 1, 2]),
            ],
            vec![(15, 16, 4)],
        );
        stmt_one.seeds.push(Seed::Fact(NO_NEG_ZERO));
        stmt_one.seed_args.push(13);
        stmt_one.seed_indptr.push(stmt_one.seed_args.len());
        assert_eq!(
            check(&(stmt_one, cert_one)),
            Err(CertRejected {
                step: 4,
                fault: CertFault::Level,
            })
        );

        let (mut stmt_both, cert_both) = case(
            vec![
                (CertStep::Refl(7), vec![]),
                (CertStep::Seed(4), vec![]),
                (CertStep::Refl(2), vec![]),
                (CertStep::Seed(14), vec![]),
                (CertStep::Seed(15), vec![]),
                (CertStep::Cong(15, 16), vec![0, 1, 2]),
            ],
            vec![(15, 16, 5)],
        );
        stmt_both.seeds.push(Seed::Fact(NO_NEG_ZERO));
        stmt_both.seed_args.push(13);
        stmt_both.seed_indptr.push(stmt_both.seed_args.len());
        stmt_both.seeds.push(Seed::Fact(NO_NEG_ZERO));
        stmt_both.seed_args.push(14);
        stmt_both.seed_indptr.push(stmt_both.seed_args.len());
        assert_eq!(check(&(stmt_both, cert_both)), Ok(vec![Level::Reorders]));

        // Complex operands (`q`=19, `r`=20, seed 5) must NOT lift via `no_neg_zero` even when
        // both sides carry `NO_NEG_ZERO` (complex zero has an imaginary sign bit).
        let (mut stmt_cplx, cert_cplx) = case(
            vec![
                (CertStep::Refl(19), vec![]),
                (CertStep::Seed(5), vec![]),
                (CertStep::Refl(2), vec![]),
                (CertStep::Seed(14), vec![]),
                (CertStep::Seed(15), vec![]),
                (CertStep::Cong(50, 51), vec![0, 1, 2]),
            ],
            vec![(50, 51, 5)],
        );
        // Append complex `q / q` (50) and `q / r` (51).
        stmt_cplx
            .terms
            .ops
            .push(CheckedOp::TermBinary(BinaryPrim::Div));
        stmt_cplx.terms.child_indices.extend_from_slice(&[19, 19, 2]);
        stmt_cplx
            .terms
            .child_indptr
            .push(stmt_cplx.terms.child_indices.len());
        stmt_cplx
            .terms
            .ops
            .push(CheckedOp::TermBinary(BinaryPrim::Div));
        stmt_cplx.terms.child_indices.extend_from_slice(&[19, 20, 2]);
        stmt_cplx
            .terms
            .child_indptr
            .push(stmt_cplx.terms.child_indices.len());
        stmt_cplx.seeds.push(Seed::Fact(NO_NEG_ZERO));
        stmt_cplx.seed_args.push(19);
        stmt_cplx.seed_indptr.push(stmt_cplx.seed_args.len());
        stmt_cplx.seeds.push(Seed::Fact(NO_NEG_ZERO));
        stmt_cplx.seed_args.push(20);
        stmt_cplx.seed_indptr.push(stmt_cplx.seed_args.len());
        assert_eq!(
            check(&(stmt_cplx, cert_cplx)),
            Err(CertRejected {
                step: 5,
                fault: CertFault::Level,
            })
        );
    }

    #[test]
    fn primitive_guards_read_the_atoms() {
        let dag = CheckedDag {
            ops: vec![
                CheckedOp::IntLit(4),
                CheckedOp::IntLit(5),
                CheckedOp::IntLit(6),
                CheckedOp::VecOf,
                CheckedOp::IntLit(1),
                CheckedOp::VecOf,
                CheckedOp::IntLit(2),
            ],
            child_indptr: vec![0, 0, 0, 0, 3, 3, 5, 5],
            child_indices: vec![0, 1, 2, 0, 2],
            str_bytes: vec![],
            str_indptr: vec![0],
            root: 6,
        };
        assert!(prim_holds(&dag, PrimId::VecRemove, &[3, 4, 5]));
        assert!(!prim_holds(&dag, PrimId::VecRemove, &[3, 6, 5]));
        assert!(prim_holds(&dag, PrimId::VecGet, &[3, 4, 1]));
        assert!(!prim_holds(&dag, PrimId::VecGet, &[3, 6, 1]));
        assert!(prim_holds(&dag, PrimId::VecLength, &[5, 6]));
        assert!(prim_holds(&dag, PrimId::Sub, &[1, 0, 4]));
        assert!(prim_holds(&dag, PrimId::Le, &[0, 0]) && !prim_holds(&dag, PrimId::Le, &[2, 0]));
    }
}
