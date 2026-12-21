//! Single-source derivation of the Lean-checked [`validate::replay::RuleTable`] directly from
//! compiled built-in rulesets (`builtin_term_rulesets` + `builtin_derive_rulesets`).
//!
//! No rule pattern, guard, head, or rounding class is restated manually: every `RuleTable` row
//! and its companion [`RowTemplate`] (recording how `egraph/proof.rs` binds each row-local
//! pattern node and discharges each citing guard from e-graph provenance pools) is compiled
//! straight from [`CompiledRule`]s produced by `egraph/compile.rs`.
//!
//! Token/Affine, Chunk, and runtime `experimental` rules intentionally receive no row in the
//! static `Term` table so `validate::replay::check_cert` reports [`CertFault::Uncertified`]
//! whenever a proof cites them.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::ast::RoundingClass;
use crate::egraph::compile::{
    BuildExpr, CompiledAction, CompiledRule, CompiledRuleset, ConstLit, PrimStep, Slot, TableAtom,
    TableRef, builtin_derive_rulesets, builtin_term_rulesets,
};
use crate::schema::{
    ALL_FUNCS, ALL_RELS, CtorId, FUNC_COUNT, FuncId, PrimId as SchemaPrimId, REL_COUNT, RelId, Sort,
};
use crate::validate::kernel::{
    BinaryPrim, CheckedOp, ComparePrim, ReducePrim, ShapedPrim, UnaryPrim,
};
use crate::validate::replay::{
    Guard, Head, Level, Pat, PrimId as ReplayPrimId, RuleTable, phase_marker,
};
use crate::validate::{
    binary_prim_str, compare_prim_str, reduce_prim_str, shaped_prim_str, unary_prim_str,
};

/// Total number of closed fact kinds (`51` functions `0..51`, then `65` relations `51..116`).
pub const FACT_KIND_COUNT: usize = FUNC_COUNT + REL_COUNT;

/// Closed fact kind ID for a `:merge old` function (`args ++ [out]`).
#[inline]
pub const fn func_fact_kind(func: FuncId) -> u16 {
    func as u16
}

/// Closed fact kind ID for a finite relation (`args`).
#[inline]
pub const fn rel_fact_kind(rel: RelId) -> u16 {
    (FUNC_COUNT + rel as usize) as u16
}

/// Maps a ruleset's [`RoundingClass`] onto the replay checker's [`Level`].
#[inline]
pub const fn rounding_to_level(rounding: RoundingClass) -> Level {
    match rounding {
        RoundingClass::Exact => Level::Exact,
        RoundingClass::Reorders => Level::Reorders,
        RoundingClass::Bounded => Level::Bounded,
    }
}

/// Loosest equivalence [`Level`] each function fact survives across `FactCong` / `Head::Fact`.
///
/// Structural/type/layout/parameter/derivation metadata survives all `Term` rewrites (`Bounded`);
/// real-valued floor predicates (`AtLeast`, `FloorOf`, consumed only by `rs_floored` at
/// `Reorders`) survive exact real equality (`Reorders`) and never `Bounded`; bit-level range bounds
/// (`Log2Bound`, `Log2Floor`) survive only `Exact` agreement.
pub const fn func_survival(func: FuncId) -> Level {
    match func {
        FuncId::Log2Bound | FuncId::Log2Floor => Level::Exact,
        FuncId::AtLeast | FuncId::FloorOf => Level::Reorders,
        FuncId::Shape
        | FuncId::Dtype
        | FuncId::ParamDtype
        | FuncId::MatrixProduct
        | FuncId::Lifted
        | FuncId::SummedExtent
        | FuncId::SummedAxes
        | FuncId::SummedSum
        | FuncId::SummedSpread
        | FuncId::SummedLaid
        | FuncId::SummedLaidExtent
        | FuncId::Stock
        | FuncId::Least
        | FuncId::Narrowed
        | FuncId::Reach
        | FuncId::Log2Of
        | FuncId::ModePower
        | FuncId::ContractedLength
        | FuncId::SumLength
        | FuncId::Reads
        | FuncId::PlainOf
        | FuncId::SwapOf
        | FuncId::RimeRoot
        | FuncId::Walked
        | FuncId::Anchored
        | FuncId::Lifts
        | FuncId::Retype
        | FuncId::LeastAnchor
        | FuncId::RescaledBy
        | FuncId::Weighed
        | FuncId::Weighted
        | FuncId::Summand
        | FuncId::MergeFactors
        | FuncId::MergeSecond
        | FuncId::SummedTerms
        | FuncId::Slot
        | FuncId::Lagging
        | FuncId::ZeroOf
        | FuncId::OneOf
        | FuncId::Filled
        | FuncId::Unreduced
        | FuncId::CompGt
        | FuncId::RimeTokenRoot
        | FuncId::RowsOf
        | FuncId::ColumnsOf
        | FuncId::Stateful
        | FuncId::RimeChunkRoot => Level::Bounded,
    }
}

/// Whether a function fact reads its node's walk/syntactic identity rather than only its value
/// (`RuleTable::pinned`), so `FactCong` moves arguments only to identical nodes.
pub const fn func_pinned(func: FuncId) -> bool {
    matches!(
        func,
        FuncId::Walked
            | FuncId::Anchored
            | FuncId::LeastAnchor
            | FuncId::RescaledBy
            | FuncId::Weighed
            | FuncId::Weighted
            | FuncId::Summand
            | FuncId::MergeFactors
            | FuncId::MergeSecond
            | FuncId::SummedTerms
            | FuncId::Slot
            | FuncId::Lagging
            | FuncId::Stock
            | FuncId::Least
            | FuncId::Narrowed
            | FuncId::ContractedLength
            | FuncId::SumLength
            | FuncId::Reads
            | FuncId::RimeRoot
            | FuncId::RimeTokenRoot
            | FuncId::RowsOf
            | FuncId::ColumnsOf
            | FuncId::Stateful
            | FuncId::RimeChunkRoot
    )
}

/// Loosest equivalence [`Level`] each relation fact survives across `FactCong` / `Head::Fact`.
///
/// Structural/parameter/walk-phase relations survive all `Term` rewrites (`Bounded`);
/// value-dependent predicates (positivity, zero, unit, int8/dyadic bounds, moments, scaling
/// identities) survive only `Exact` agreement.
pub const fn rel_survival(rel: RelId) -> Level {
    match rel {
        RelId::SameDtype
        | RelId::Along
        | RelId::Matrix
        | RelId::SummedDirect
        | RelId::Plain
        | RelId::Keeps
        | RelId::Lays
        | RelId::Reduces
        | RelId::LeftOf
        | RelId::RightOf
        | RelId::ContractsLeft
        | RelId::ContractsRight
        | RelId::Local
        | RelId::Unwalked
        | RelId::Summed
        | RelId::Peaked
        | RelId::Anchor
        | RelId::LocalOf
        | RelId::Prompt
        | RelId::IsSquare
        | RelId::InsertsAxis
        | RelId::IdentityBroadcast
        | RelId::Free => Level::Bounded,
        RelId::ExactInt8Product
        | RelId::Int8Values
        | RelId::ExactRoundtrip
        | RelId::DyadicScale
        | RelId::Unit
        | RelId::PositiveScale
        | RelId::NormalScale
        | RelId::CountingSum
        | RelId::Positive
        | RelId::Nonzero
        | RelId::UnsignedNonneg
        | RelId::Scales
        | RelId::Zero
        | RelId::UnitArray
        | RelId::Boolean
        | RelId::Nonnegative
        | RelId::PositiveGuard
        | RelId::Indicator
        | RelId::Counts
        | RelId::MaskedCounts
        | RelId::FirstSum
        | RelId::MaskedFirstSum
        | RelId::SafeCount
        | RelId::GuardedCount
        | RelId::CountLifted
        | RelId::SafeCountLifted
        | RelId::GuardedCountLifted
        | RelId::FirstLifted
        | RelId::MaskedFirstLifted
        | RelId::MeanOf
        | RelId::MaskedMeanOf
        | RelId::MeanLifted
        | RelId::MaskedMeanLifted
        | RelId::Centered
        | RelId::MaskedCentered
        | RelId::CenteredPair
        | RelId::MaskedCenteredPair
        | RelId::WeightedCentral
        | RelId::MaskedWeightedCentral
        | RelId::CentralMoment
        | RelId::MaskedCentralMoment
        | RelId::MomentSecondOf => Level::Exact,
    }
}

/// Whether a relation fact reads its node's walk/syntactic identity rather than only its value
/// (`RuleTable::pinned`), so `FactCong` moves arguments only to identical nodes.
pub const fn rel_pinned(rel: RelId) -> bool {
    matches!(
        rel,
        RelId::Local
            | RelId::Unwalked
            | RelId::Summed
            | RelId::Peaked
            | RelId::Anchor
            | RelId::LocalOf
            | RelId::Prompt
            | RelId::Matrix
            | RelId::Free
    )
}

/// Whether a unary `Term` relation guarantees its argument's value is never zero (allowing
/// `validate::replay::check_cert` to lift `Reorders` congruence through `div` divisor, `rsqrt`,
/// `pow` base, and negative-exponent `integer_pow`).
///
/// `PositiveGuard` is intentionally excluded: `rs_moments` propagates `positive_guard` through
/// arbitrary `convert(x, p)`, which can narrow a tiny positive float (e.g. `float32(2^-30)`) to
/// `+0.0` in `float16`.
pub const fn rel_nonzero(rel: RelId) -> bool {
    matches!(
        rel,
        RelId::Positive
            | RelId::Nonzero
            | RelId::PositiveScale
            | RelId::NormalScale
            | RelId::Unit
            | RelId::UnitArray
            | RelId::DyadicScale
    )
}

/// Unary `Term` relations that prove a term is never zero (checked by `proof.rs` before emitting
/// `Reorders` congruence on division/rsqrt/pow operands).
pub const NONZERO_RELS: [RelId; 7] = [
    RelId::Positive,
    RelId::Nonzero,
    RelId::PositiveScale,
    RelId::NormalScale,
    RelId::Unit,
    RelId::UnitArray,
    RelId::DyadicScale,
];

/// Whether a unary `Term` relation guarantees its argument is real and never `-0.0` (so two
/// real operands agreeing at `Reorders` that both satisfy it have identical `+0.0` whenever zero).
pub const fn rel_no_neg_zero(rel: RelId) -> bool {
    matches!(rel, RelId::UnsignedNonneg)
}

/// How `egraph/proof.rs` binds one row-local pattern node `0..np` from a rule firing's pools.
#[derive(Debug, Clone)]
pub enum PatSource {
    /// Concrete `OrigENode` recorded at `premise_pool[atom_slot]` (a premise `Ctor` atom).
    CtorAtomOut { atom_slot: u16 },
    /// Concrete child `arg_idx` (e-graph argument index) of `orig_enodes[premise_pool[atom_slot]]`.
    CtorAtomArg {
        atom_slot: u16,
        arg_idx: u8,
        sort: Sort,
    },
    /// Concrete substitution value `subst_pool[var]`.
    SubstVar { var: u16, sort: Sort },
    /// Compile-time constant literal (`Int`, `FloatBits`, `Str`, `EmptyVec`).
    Const(ConstLit),
    /// Synthesized `CheckedOp` node over already-bound pattern children `child_pats`.
    SynthOp {
        op: CheckedOp,
        ctor: Option<CtorId>,
        is_term_vec: bool,
        child_pats: Vec<usize>,
    },
    /// Concrete `orig_out` of apply-phase `BuildExpr::FuncLookup` witness at
    /// `premise_pool[atom_count + lookup_idx]`.
    ActionLookupOut { lookup_idx: u16, sort: Sort },
    /// Evaluated result of a pure partial primitive in an action `BuildExpr::Prim`.
    ActionPrimOut {
        prim: ReplayPrimId,
        arg_pats: Vec<usize>,
    },
}

/// How `egraph/proof.rs` discharges one citing guard (`Guard::Eq` or `Guard::Fact`) in guard order.
#[derive(Debug, Clone)]
pub enum GuardSource {
    /// Agreement between row-local pattern nodes `p_lhs` and `p_rhs`.
    Eq { p_lhs: usize, p_rhs: usize },
    /// Premise `Func`/`Rel` fact witness at `premise_pool[atom_slot]`, transported to `target_pats`.
    PremiseFact {
        atom_slot: u16,
        target_pats: Vec<usize>,
    },
    /// Apply-phase `BuildExpr::FuncLookup` witness at `premise_pool[atom_count + lookup_idx]`,
    /// transported to `target_pats`.
    ActionLookupFact {
        lookup_idx: u16,
        target_pats: Vec<usize>,
    },
}

/// Replay template for one `RuleTable` row.
#[derive(Debug, Clone)]
pub struct RowTemplate {
    pub row_id: usize,
    pub atom_count: u16,
    pub pat_sources: Vec<PatSource>,
    pub guard_sources: Vec<GuardSource>,
    pub head_pats: Vec<usize>,
}

///Lookup key for resolving a fired rule action `(rule_id, forward, action_idx)` to its row(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActionKey {
    pub rule_id: u32,
    pub forward: bool,
    pub action_idx: u16,
}

/// Row dispatch entry for one `(rule_id, forward, action_idx)`: either a single concrete row or
/// a primitive-variable expansion keyed by the concrete string values of `prim_vars`.
#[derive(Debug, Clone)]
pub enum ActionRowDispatch {
    Single(usize),
    ByPrims {
        prim_vars: Vec<u16>,
        rows: HashMap<Vec<String>, usize>,
    },
}

/// Direct index of compiled [`RuleTable`] rows concluding `RelId::UnsignedNonneg`, populated
/// strictly from `rs_unsigned_nonneg`'s compiled rows so `egraph/proof.rs` can synthesize
/// `no_neg_zero` derivations on concrete `CheckedDag` nodes without e-class conflation.
#[derive(Debug, Default)]
pub struct UnsignedNonnegRows {
    pub from_positive: Option<usize>,
    pub exp_by_dtype: HashMap<String, usize>,
    pub exp2_by_dtype: HashMap<String, usize>,
    pub convert_bool_by_dtype: HashMap<String, usize>,
    pub reduce_sum: Option<usize>,
    pub shaped_by_prim: Vec<(ShapedPrim, usize)>,
    pub finished: Option<usize>,
    pub add: Option<usize>,
    pub mul: Option<usize>,
    pub select: Option<usize>,
    pub state_local: [Option<usize>; 2],
    pub state_scales: [Option<usize>; 2],
}

impl UnsignedNonnegRows {
    pub fn shaped(&self, prim: ShapedPrim) -> Option<usize> {
        self.shaped_by_prim
            .iter()
            .find(|(p, _)| *p == prim)
            .map(|&(_, row)| row)
    }
}

/// Complete single-source compiled [`RuleTable`] + replay templates for all built-in `Term` and
/// `Derive` rulesets.
#[derive(Debug)]
pub struct CompiledReplayTable {
    pub table: RuleTable,
    pub templates: Vec<RowTemplate>,
    pub dispatch: HashMap<ActionKey, ActionRowDispatch>,
    pub unsigned_nonneg_rows: UnsignedNonnegRows,
}

impl CompiledReplayTable {
    /// Resolves a built-in rule firing to its [`RowTemplate`], returning `None` for uncertified
    /// rules (Token/Chunk/runtime `experimental` rules or unrecognized primitive names).
    pub fn lookup<'s, F>(
        &self,
        rule_id: u32,
        forward: bool,
        action_idx: u16,
        subst_strings: F,
    ) -> Option<&RowTemplate>
    where
        F: Fn(u16) -> Option<&'s str>, {
        let key = ActionKey {
            rule_id,
            forward,
            action_idx,
        };
        let row_id = match self.dispatch.get(&key)? {
            ActionRowDispatch::Single(id) => *id,
            ActionRowDispatch::ByPrims { prim_vars, rows } => {
                let mut prim_vals = Vec::with_capacity(prim_vars.len());
                for &v in prim_vars {
                    prim_vals.push(subst_strings(v)?.to_owned());
                }
                *rows.get(&prim_vals)?
            }
        };
        self.templates.get(row_id)
    }
}

/// Cached single-source [`CompiledReplayTable`] built once from `builtin_term_rulesets()` and
/// `builtin_derive_rulesets()`.
pub fn builtin_replay_table() -> &'static CompiledReplayTable {
    static CACHE: OnceLock<CompiledReplayTable> = OnceLock::new();
    CACHE.get_or_init(build_builtin_replay_table)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimFamily {
    Binary,
    Compare,
    Unary,
    Shaped,
    Reduce,
}

impl PrimFamily {
    fn from_ctor(ctor: CtorId) -> Option<Self> {
        match ctor {
            CtorId::TermBinary => Some(Self::Binary),
            CtorId::TermCompare => Some(Self::Compare),
            CtorId::TermUnary => Some(Self::Unary),
            CtorId::TermShaped => Some(Self::Shaped),
            CtorId::TermReduce => Some(Self::Reduce),
            _ => None,
        }
    }

    fn all_variants(self) -> &'static [(&'static str, CheckedOp)] {
        match self {
            Self::Binary => ALL_BINARY_VARIANTS,
            Self::Compare => ALL_COMPARE_VARIANTS,
            Self::Unary => ALL_UNARY_VARIANTS,
            Self::Shaped => ALL_SHAPED_VARIANTS,
            Self::Reduce => ALL_REDUCE_VARIANTS,
        }
    }
}

const ALL_BINARY_VARIANTS: &[(&str, CheckedOp)] = &[
    (binary_prim_str(BinaryPrim::Add), CheckedOp::TermBinary(BinaryPrim::Add)),
    (binary_prim_str(BinaryPrim::Sub), CheckedOp::TermBinary(BinaryPrim::Sub)),
    (binary_prim_str(BinaryPrim::Mul), CheckedOp::TermBinary(BinaryPrim::Mul)),
    (binary_prim_str(BinaryPrim::Div), CheckedOp::TermBinary(BinaryPrim::Div)),
    (binary_prim_str(BinaryPrim::Max), CheckedOp::TermBinary(BinaryPrim::Max)),
    (binary_prim_str(BinaryPrim::Min), CheckedOp::TermBinary(BinaryPrim::Min)),
    (binary_prim_str(BinaryPrim::Atan2), CheckedOp::TermBinary(BinaryPrim::Atan2)),
    (binary_prim_str(BinaryPrim::Rem), CheckedOp::TermBinary(BinaryPrim::Rem)),
    (
        binary_prim_str(BinaryPrim::Nextafter),
        CheckedOp::TermBinary(BinaryPrim::Nextafter),
    ),
    (binary_prim_str(BinaryPrim::Pow), CheckedOp::TermBinary(BinaryPrim::Pow)),
    (binary_prim_str(BinaryPrim::And), CheckedOp::TermBinary(BinaryPrim::And)),
    (binary_prim_str(BinaryPrim::Or), CheckedOp::TermBinary(BinaryPrim::Or)),
    (binary_prim_str(BinaryPrim::Xor), CheckedOp::TermBinary(BinaryPrim::Xor)),
    (binary_prim_str(BinaryPrim::Fadd), CheckedOp::TermBinary(BinaryPrim::Fadd)),
    (binary_prim_str(BinaryPrim::Fsub), CheckedOp::TermBinary(BinaryPrim::Fsub)),
    (binary_prim_str(BinaryPrim::Fmul), CheckedOp::TermBinary(BinaryPrim::Fmul)),
    (
        binary_prim_str(BinaryPrim::Rescale),
        CheckedOp::TermBinary(BinaryPrim::Rescale),
    ),
];

const ALL_COMPARE_VARIANTS: &[(&str, CheckedOp)] = &[
    (compare_prim_str(ComparePrim::Lt), CheckedOp::TermCompare(ComparePrim::Lt)),
    (compare_prim_str(ComparePrim::Le), CheckedOp::TermCompare(ComparePrim::Le)),
    (compare_prim_str(ComparePrim::Eq), CheckedOp::TermCompare(ComparePrim::Eq)),
    (compare_prim_str(ComparePrim::Ne), CheckedOp::TermCompare(ComparePrim::Ne)),
    (compare_prim_str(ComparePrim::Ge), CheckedOp::TermCompare(ComparePrim::Ge)),
    (compare_prim_str(ComparePrim::Gt), CheckedOp::TermCompare(ComparePrim::Gt)),
];

const ALL_UNARY_VARIANTS: &[(&str, CheckedOp)] = &[
    (unary_prim_str(UnaryPrim::Sign), CheckedOp::TermUnary(UnaryPrim::Sign)),
    (
        unary_prim_str(UnaryPrim::IntegerPow),
        CheckedOp::TermUnary(UnaryPrim::IntegerPow),
    ),
    (unary_prim_str(UnaryPrim::Square), CheckedOp::TermUnary(UnaryPrim::Square)),
    (unary_prim_str(UnaryPrim::ErfInv), CheckedOp::TermUnary(UnaryPrim::ErfInv)),
    (
        unary_prim_str(UnaryPrim::IsFinite),
        CheckedOp::TermUnary(UnaryPrim::IsFinite),
    ),
    (
        unary_prim_str(UnaryPrim::OptimizationBarrier),
        CheckedOp::TermUnary(UnaryPrim::OptimizationBarrier),
    ),
    (
        unary_prim_str(UnaryPrim::BitcastConvertType),
        CheckedOp::TermUnary(UnaryPrim::BitcastConvertType),
    ),
    (unary_prim_str(UnaryPrim::Neg), CheckedOp::TermUnary(UnaryPrim::Neg)),
    (unary_prim_str(UnaryPrim::Abs), CheckedOp::TermUnary(UnaryPrim::Abs)),
    (unary_prim_str(UnaryPrim::Exp), CheckedOp::TermUnary(UnaryPrim::Exp)),
    (unary_prim_str(UnaryPrim::Exp2), CheckedOp::TermUnary(UnaryPrim::Exp2)),
    (unary_prim_str(UnaryPrim::Log), CheckedOp::TermUnary(UnaryPrim::Log)),
    (unary_prim_str(UnaryPrim::Log2), CheckedOp::TermUnary(UnaryPrim::Log2)),
    (unary_prim_str(UnaryPrim::Log1p), CheckedOp::TermUnary(UnaryPrim::Log1p)),
    (unary_prim_str(UnaryPrim::Expm1), CheckedOp::TermUnary(UnaryPrim::Expm1)),
    (unary_prim_str(UnaryPrim::Sqrt), CheckedOp::TermUnary(UnaryPrim::Sqrt)),
    (unary_prim_str(UnaryPrim::Rsqrt), CheckedOp::TermUnary(UnaryPrim::Rsqrt)),
    (unary_prim_str(UnaryPrim::Tanh), CheckedOp::TermUnary(UnaryPrim::Tanh)),
    (
        unary_prim_str(UnaryPrim::Logistic),
        CheckedOp::TermUnary(UnaryPrim::Logistic),
    ),
    (unary_prim_str(UnaryPrim::Sin), CheckedOp::TermUnary(UnaryPrim::Sin)),
    (unary_prim_str(UnaryPrim::Cos), CheckedOp::TermUnary(UnaryPrim::Cos)),
    (unary_prim_str(UnaryPrim::Erf), CheckedOp::TermUnary(UnaryPrim::Erf)),
    (unary_prim_str(UnaryPrim::Floor), CheckedOp::TermUnary(UnaryPrim::Floor)),
    (unary_prim_str(UnaryPrim::Ceil), CheckedOp::TermUnary(UnaryPrim::Ceil)),
    (unary_prim_str(UnaryPrim::Round), CheckedOp::TermUnary(UnaryPrim::Round)),
    (unary_prim_str(UnaryPrim::Not), CheckedOp::TermUnary(UnaryPrim::Not)),
];

const ALL_SHAPED_VARIANTS: &[(&str, CheckedOp)] = &[
    (
        shaped_prim_str(ShapedPrim::BroadcastInDim),
        CheckedOp::TermShaped(ShapedPrim::BroadcastInDim),
    ),
    (
        shaped_prim_str(ShapedPrim::Reshape),
        CheckedOp::TermShaped(ShapedPrim::Reshape),
    ),
    (
        shaped_prim_str(ShapedPrim::Transpose),
        CheckedOp::TermShaped(ShapedPrim::Transpose),
    ),
    (
        shaped_prim_str(ShapedPrim::Squeeze),
        CheckedOp::TermShaped(ShapedPrim::Squeeze),
    ),
];

const ALL_REDUCE_VARIANTS: &[(&str, CheckedOp)] = &[
    (reduce_prim_str(ReducePrim::Sum), CheckedOp::TermReduce(ReducePrim::Sum)),
    (reduce_prim_str(ReducePrim::Max), CheckedOp::TermReduce(ReducePrim::Max)),
    (reduce_prim_str(ReducePrim::Min), CheckedOp::TermReduce(ReducePrim::Min)),
];

struct TableBuilder {
    table: RuleTable,
    str_intern: HashMap<String, u32>,
    templates: Vec<RowTemplate>,
    dispatch: HashMap<ActionKey, ActionRowDispatch>,
}

impl TableBuilder {
    fn new() -> Self {
        let mut facts = Vec::with_capacity(FACT_KIND_COUNT);
        let mut nonzero = Vec::with_capacity(FACT_KIND_COUNT);
        let mut no_neg_zero = Vec::with_capacity(FACT_KIND_COUNT);
        let mut pinned = Vec::with_capacity(FACT_KIND_COUNT);
        for &f in &ALL_FUNCS {
            facts.push(func_survival(f));
            nonzero.push(false);
            no_neg_zero.push(false);
            pinned.push(func_pinned(f));
        }
        for &r in &ALL_RELS {
            facts.push(rel_survival(r));
            nonzero.push(rel_nonzero(r));
            no_neg_zero.push(rel_no_neg_zero(r));
            pinned.push(rel_pinned(r));
        }
        Self {
            table: RuleTable {
                levels: Vec::new(),
                heads: Vec::new(),
                head_indptr: vec![0],
                head_args: Vec::new(),
                pat_rows: vec![0],
                pats: Vec::new(),
                pat_indptr: vec![0],
                pat_children: Vec::new(),
                guard_rows: vec![0],
                guards: Vec::new(),
                guard_indptr: vec![0],
                guard_args: Vec::new(),
                facts,
                nonzero,
                no_neg_zero,
                pinned,
                str_bytes: Vec::new(),
                str_indptr: vec![0],
            },
            str_intern: HashMap::new(),
            templates: Vec::new(),
            dispatch: HashMap::new(),
        }
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_intern.get(s) {
            return id;
        }
        let id = (self.table.str_indptr.len() - 1) as u32;
        self.table.str_bytes.extend_from_slice(s.as_bytes());
        self.table.str_indptr.push(self.table.str_bytes.len());
        self.str_intern.insert(s.to_owned(), id);
        id
    }

    fn add_ruleset(&mut self, rs: &CompiledRuleset) {
        let level = rounding_to_level(rs.rounding);
        for rule in &rs.rules {
            if rule.unsatisfiable || rule.experimental {
                continue;
            }
            for (act_i, action) in rule.actions.iter().enumerate() {
                if matches!(action, CompiledAction::BuildCtor { .. }) {
                    continue;
                }
                self.add_rule_action(level, rule, act_i as u16, action);
            }
        }
    }

    fn add_rule_action(
        &mut self,
        level: Level,
        rule: &CompiledRule,
        action_idx: u16,
        action: &CompiledAction,
    ) {
        let mut prim_vars: Vec<(u16, PrimFamily)> = Vec::new();
        collect_prim_vars_in_atoms(&rule.atoms, &mut prim_vars);
        collect_prim_vars_in_action(action, &mut prim_vars);

        let key = ActionKey {
            rule_id: rule.rule_id,
            forward: rule.forward,
            action_idx,
        };
        if prim_vars.is_empty() {
            let empty_map: HashMap<u16, &'static str> = HashMap::new();
            let row_id = self.emit_row(level, rule, action, &empty_map);
            let prev = self.dispatch.insert(key, ActionRowDispatch::Single(row_id));
            debug_assert!(prev.is_none(), "duplicate ActionKey {key:?}");
            return;
        }

        let var_ids: Vec<u16> = prim_vars.iter().map(|&(v, _)| v).collect();
        let mut combos: Vec<Vec<&'static str>> = vec![Vec::new()];
        for &(_, fam) in &prim_vars {
            let variants = fam.all_variants();
            let mut next = Vec::with_capacity(combos.len() * variants.len());
            for prefix in &combos {
                for &(name, _) in variants {
                    let mut entry = prefix.clone();
                    entry.push(name);
                    next.push(entry);
                }
            }
            combos = next;
        }

        let mut rows = HashMap::with_capacity(combos.len());
        for combo in combos {
            let mut binding: HashMap<u16, &'static str> = HashMap::with_capacity(var_ids.len());
            let mut lookup_key = Vec::with_capacity(var_ids.len());
            for (&v, &name) in var_ids.iter().zip(combo.iter()) {
                binding.insert(v, name);
                lookup_key.push(name.to_owned());
            }
            let row_id = self.emit_row(level, rule, action, &binding);
            rows.insert(lookup_key, row_id);
        }
        let prev = self.dispatch.insert(
            key,
            ActionRowDispatch::ByPrims {
                prim_vars: var_ids,
                rows,
            },
        );
        debug_assert!(prev.is_none(), "duplicate ActionKey {key:?}");
    }

    fn emit_row(
        &mut self,
        level: Level,
        rule: &CompiledRule,
        action: &CompiledAction,
        prim_subst: &HashMap<u16, &'static str>,
    ) -> usize {
        let mut rb = RowBuilder::new(self, rule, prim_subst);
        rb.lower_premises();
        let (head, head_args) = rb.lower_action(action);
        rb.finish(level, head, head_args)
    }
}

fn push_prim_var(prim_vars: &mut Vec<(u16, PrimFamily)>, var: u16, fam: PrimFamily) {
    if let Some((_, existing)) = prim_vars.iter().find(|&&(v, _)| v == var) {
        assert_eq!(
            *existing, fam,
            "variable {var} used as embedded primitive across incompatible families"
        );
    } else {
        prim_vars.push((var, fam));
    }
}

fn collect_prim_vars_in_atoms(atoms: &[TableAtom], prim_vars: &mut Vec<(u16, PrimFamily)>) {
    for atom in atoms {
        if let TableRef::Ctor(ctor) = atom.table
            && let Some(fam) = PrimFamily::from_ctor(ctor)
            && let Slot::Var(v) = atom.cols[1]
        {
            push_prim_var(prim_vars, v, fam);
        }
    }
}

fn collect_prim_vars_in_build_expr(expr: &BuildExpr, prim_vars: &mut Vec<(u16, PrimFamily)>) {
    match expr {
        BuildExpr::Var { .. } | BuildExpr::Const { .. } => {}
        BuildExpr::Ctor { ctor, args } => {
            if let Some(fam) = PrimFamily::from_ctor(*ctor)
                && let BuildExpr::Var { var, .. } = args[1]
            {
                push_prim_var(prim_vars, var, fam);
            }
            for a in args {
                collect_prim_vars_in_build_expr(a, prim_vars);
            }
        }
        BuildExpr::FuncLookup { args, .. } | BuildExpr::Prim { args, .. } => {
            for a in args {
                collect_prim_vars_in_build_expr(a, prim_vars);
            }
        }
    }
}

fn collect_prim_vars_in_action(action: &CompiledAction, prim_vars: &mut Vec<(u16, PrimFamily)>) {
    match action {
        CompiledAction::Union { lhs, rhs, .. } => {
            collect_prim_vars_in_build_expr(lhs, prim_vars);
            collect_prim_vars_in_build_expr(rhs, prim_vars);
        }
        CompiledAction::Set { args, rhs, .. } => {
            for a in args {
                collect_prim_vars_in_build_expr(a, prim_vars);
            }
            collect_prim_vars_in_build_expr(rhs, prim_vars);
        }
        CompiledAction::InsertRel { args, .. } => {
            for a in args {
                collect_prim_vars_in_build_expr(a, prim_vars);
            }
        }
        CompiledAction::BuildCtor { expr } => {
            collect_prim_vars_in_build_expr(expr, prim_vars);
        }
    }
}

fn sort_is_linearized(sort: Sort) -> bool {
    sort.is_eq_sort() || sort == Sort::TermVec
}

struct RowBuilder<'a> {
    tb: &'a mut TableBuilder,
    rule: &'a CompiledRule,
    prim_subst: &'a HashMap<u16, &'static str>,
    pats: Vec<Pat>,
    pat_children: Vec<Vec<usize>>,
    pat_sources: Vec<PatSource>,
    guards: Vec<(Guard, Vec<usize>)>,
    guard_sources: Vec<GuardSource>,
    var_anchor: Vec<Option<usize>>,
    next_lookup_idx: u16,
}

impl<'a> RowBuilder<'a> {
    fn new(
        tb: &'a mut TableBuilder,
        rule: &'a CompiledRule,
        prim_subst: &'a HashMap<u16, &'static str>,
    ) -> Self {
        Self {
            tb,
            rule,
            prim_subst,
            pats: Vec::new(),
            pat_children: Vec::new(),
            pat_sources: Vec::new(),
            guards: Vec::new(),
            guard_sources: Vec::new(),
            var_anchor: vec![None; rule.var_sorts.len()],
            next_lookup_idx: 0,
        }
    }

    fn push_pat(&mut self, pat: Pat, children: Vec<usize>, source: PatSource) -> usize {
        let id = self.pats.len();
        self.pats.push(pat);
        self.pat_children.push(children);
        self.pat_sources.push(source);
        id
    }

    fn push_const(&mut self, lit: &ConstLit) -> usize {
        let op = match lit {
            ConstLit::Int(v) => CheckedOp::IntLit(*v),
            ConstLit::FloatBits(bits) => CheckedOp::FloatLit(*bits),
            ConstLit::Str(s) => CheckedOp::StrLit(self.tb.intern_str(s)),
            ConstLit::EmptyVec(_) => CheckedOp::VecEmpty,
        };
        self.push_pat(Pat::Op(op), Vec::new(), PatSource::Const(lit.clone()))
    }

    fn push_eq_guard(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        self.guards.push((Guard::Eq, vec![a, b]));
        self.guard_sources.push(GuardSource::Eq { p_lhs: a, p_rhs: b });
    }

    /// Returns the anchored pattern node for `var` (creating a `SubstVar` pattern node on first use,
    /// or a concrete `StrLit` if `var` is substituted by `prim_subst`).
    fn anchor_var(&mut self, var: u16) -> usize {
        if let Some(&prim_str) = self.prim_subst.get(&var) {
            return self.push_const(&ConstLit::Str(prim_str.to_owned()));
        }
        if let Some(p) = self.var_anchor[var as usize] {
            return p;
        }
        let sort = self.rule.var_sorts[var as usize];
        let p = self.push_pat(Pat::Var, Vec::new(), PatSource::SubstVar { var, sort });
        self.var_anchor[var as usize] = Some(p);
        p
    }

    fn lower_anchored_slot(&mut self, slot: &Slot) -> usize {
        match slot {
            Slot::Var(v) => self.anchor_var(*v),
            Slot::Const(c) => self.push_const(c),
        }
    }

    fn resolve_ctor_op_from_slot(&self, ctor: CtorId, prim_slot: Option<&Slot>) -> CheckedOp {
        let prim_str: Option<&str> = match prim_slot {
            None => None,
            Some(Slot::Const(ConstLit::Str(s))) => Some(s.as_str()),
            Some(Slot::Var(v)) => self.prim_subst.get(v).copied(),
            Some(other) => panic!("non-string embedded prim slot {other:?} in {ctor:?}"),
        };
        ctor.to_checked_op_with_prim(prim_str)
            .unwrap_or_else(|| panic!("unsupported checked op for {ctor:?} prim {prim_str:?}"))
    }

    fn resolve_ctor_op_from_build(&self, ctor: CtorId, prim_expr: Option<&BuildExpr>) -> CheckedOp {
        let prim_str: Option<&str> = match prim_expr {
            None => None,
            Some(BuildExpr::Const {
                lit: ConstLit::Str(s),
                ..
            }) => Some(s.as_str()),
            Some(BuildExpr::Var { var, .. }) => self.prim_subst.get(var).copied(),
            Some(other) => panic!("non-string embedded prim build expr {other:?} in {ctor:?}"),
        };
        ctor.to_checked_op_with_prim(prim_str)
            .unwrap_or_else(|| panic!("unsupported checked op for {ctor:?} prim {prim_str:?}"))
    }

    /// Orders LHS constructor atoms so identity-sensitive phase-marker subtrees lower first in
    /// bottom-up dependency order (children before enclosing constructors) without `Guard::Eq`
    /// bridging, while non-marker constructors retain ordinary numerical congruence afterward.
    fn ordered_ctor_atoms(&self) -> Vec<(usize, CheckedOp, bool)> {
        let mut ctors: Vec<(usize, CtorId, CheckedOp)> = Vec::new();
        for (idx, atom) in self.rule.atoms.iter().enumerate() {
            let TableRef::Ctor(ctor) = atom.table else {
                continue;
            };
            let skip_prim = ctor.has_embedded_prim();
            let op = self.resolve_ctor_op_from_slot(
                ctor,
                if skip_prim { Some(&atom.cols[1]) } else { None },
            );
            ctors.push((idx, ctor, op));
        }

        // Fixed-point collect all variables inside the child subtree of any LHS phase marker.
        let mut marker_vars = vec![false; self.rule.var_sorts.len()];
        for &(idx, ctor, op) in &ctors {
            if !phase_marker(op) {
                continue;
            }
            let atom = &self.rule.atoms[idx];
            let skip_prim = ctor.has_embedded_prim();
            for (arg_i, slot) in atom.cols.iter().enumerate() {
                if skip_prim && arg_i == 1 {
                    continue;
                }
                if let Slot::Var(v) = slot {
                    marker_vars[*v as usize] = true;
                }
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &(idx, ctor, _) in &ctors {
                let atom = &self.rule.atoms[idx];
                let out_in_marker = matches!(atom.out, Some(Slot::Var(v)) if marker_vars[v as usize]);
                if !out_in_marker {
                    continue;
                }
                let skip_prim = ctor.has_embedded_prim();
                for (arg_i, slot) in atom.cols.iter().enumerate() {
                    if skip_prim && arg_i == 1 {
                        continue;
                    }
                    if let Slot::Var(v) = slot
                        && !marker_vars[*v as usize]
                    {
                        marker_vars[*v as usize] = true;
                        changed = true;
                    }
                }
            }
        }

        let mut in_marker_group = Vec::new();
        let mut out_marker_group = Vec::new();
        for &(idx, ctor, op) in &ctors {
            let atom = &self.rule.atoms[idx];
            let preserve = phase_marker(op)
                || matches!(atom.out, Some(Slot::Var(v)) if marker_vars[v as usize]);
            if preserve {
                in_marker_group.push((idx, ctor, op));
            } else {
                out_marker_group.push((idx, op, false));
            }
        }

        // Topologically sort marker-subtree atoms bottom-up so each child constructor anchors its
        // output var before the enclosing constructor / phase marker embeds that pattern node.
        let mut producer_by_var: HashMap<u16, usize> = HashMap::new();
        for (pos, &(idx, _, _)) in in_marker_group.iter().enumerate() {
            if let Some(Slot::Var(v)) = self.rule.atoms[idx].out {
                producer_by_var.entry(v).or_insert(pos);
            }
        }
        let mut state = vec![0u8; in_marker_group.len()]; // 0=unvisited, 1=visiting, 2=done
        let mut ordered = Vec::with_capacity(ctors.len());
        fn visit(
            pos: usize,
            group: &[(usize, CtorId, CheckedOp)],
            atoms: &[TableAtom],
            producer_by_var: &HashMap<u16, usize>,
            state: &mut [u8],
            ordered: &mut Vec<(usize, CheckedOp, bool)>,
        ) {
            if state[pos] != 0 {
                return;
            }
            state[pos] = 1;
            let (idx, ctor, op) = group[pos];
            let skip_prim = ctor.has_embedded_prim();
            for (arg_i, slot) in atoms[idx].cols.iter().enumerate() {
                if skip_prim && arg_i == 1 {
                    continue;
                }
                if let Slot::Var(v) = slot
                    && let Some(&dep_pos) = producer_by_var.get(v)
                {
                    visit(dep_pos, group, atoms, producer_by_var, state, ordered);
                }
            }
            state[pos] = 2;
            ordered.push((idx, op, true));
        }
        for pos in 0..in_marker_group.len() {
            visit(
                pos,
                &in_marker_group,
                &self.rule.atoms,
                &producer_by_var,
                &mut state,
                &mut ordered,
            );
        }
        ordered.extend(out_marker_group);
        ordered
    }

    fn lower_premises(&mut self) {
        // 1. Anchor constructor atoms first: marker-subtree atoms lower bottom-up preserving exact
        //    pattern-node identity (no extensional `Guard::Eq` bridging), then remaining
        //    constructor atoms retain linearized `Guard::Eq` bridges for numerical congruence.
        let ctor_order = self.ordered_ctor_atoms();
        for (atom_idx, op, preserve_identity) in ctor_order {
            let atom = &self.rule.atoms[atom_idx];
            let TableRef::Ctor(ctor) = atom.table else {
                unreachable!()
            };
            let skip_prim = ctor.has_embedded_prim();
            let sig = ctor.sig();
            let mut child_pats = Vec::with_capacity(sig.args.len());
            for (arg_i, slot) in atom.cols.iter().enumerate() {
                if skip_prim && arg_i == 1 {
                    continue;
                }
                let sort = sig.args[arg_i];
                let child_pat = match slot {
                    Slot::Const(c) => self.push_const(c),
                    Slot::Var(v) => {
                        if let Some(&prim_str) = self.prim_subst.get(v) {
                            self.push_const(&ConstLit::Str(prim_str.to_owned()))
                        } else if sort_is_linearized(sort) {
                            if preserve_identity {
                                if let Some(anchor) = self.var_anchor[*v as usize] {
                                    anchor
                                } else {
                                    let p = self.push_pat(
                                        Pat::Var,
                                        Vec::new(),
                                        PatSource::CtorAtomArg {
                                            atom_slot: atom.witness_slot,
                                            arg_idx: arg_i as u8,
                                            sort,
                                        },
                                    );
                                    self.var_anchor[*v as usize] = Some(p);
                                    p
                                }
                            } else {
                                let p = self.push_pat(
                                    Pat::Var,
                                    Vec::new(),
                                    PatSource::CtorAtomArg {
                                        atom_slot: atom.witness_slot,
                                        arg_idx: arg_i as u8,
                                        sort,
                                    },
                                );
                                if let Some(anchor) = self.var_anchor[*v as usize] {
                                    self.push_eq_guard(anchor, p);
                                } else {
                                    self.var_anchor[*v as usize] = Some(p);
                                }
                                p
                            }
                        } else {
                            self.anchor_var(*v)
                        }
                    }
                };
                child_pats.push(child_pat);
            }
            let ctor_pat = self.push_pat(
                Pat::Op(op),
                child_pats,
                PatSource::CtorAtomOut {
                    atom_slot: atom.witness_slot,
                },
            );
            if let Some(out_slot) = &atom.out {
                match out_slot {
                    Slot::Var(v) => {
                        if let Some(anchor) = self.var_anchor[*v as usize] {
                            self.push_eq_guard(anchor, ctor_pat);
                        } else {
                            self.var_anchor[*v as usize] = Some(ctor_pat);
                        }
                    }
                    Slot::Const(c) => {
                        let cp = self.push_const(c);
                        self.push_eq_guard(cp, ctor_pat);
                    }
                }
            }
        }

        // 2. Lower `Func` and `Rel` premise atoms against anchored pattern nodes (`FactCong` in
        //    `proof.rs` transports each witness to the anchored nodes respecting `table.facts`).
        for atom in &self.rule.atoms {
            match atom.table {
                TableRef::Ctor(_) => continue,
                TableRef::Func(func) => {
                    let mut target_pats = Vec::with_capacity(atom.cols.len() + 1);
                    for col in &atom.cols {
                        target_pats.push(self.lower_anchored_slot(col));
                    }
                    let out_slot = atom
                        .out
                        .as_ref()
                        .expect("Func TableAtom must have an output slot");
                    target_pats.push(self.lower_anchored_slot(out_slot));
                    self.guards
                        .push((Guard::Fact(func_fact_kind(func)), target_pats.clone()));
                    self.guard_sources.push(GuardSource::PremiseFact {
                        atom_slot: atom.witness_slot,
                        target_pats,
                    });
                }
                TableRef::Rel(rel) => {
                    let mut target_pats = Vec::with_capacity(atom.cols.len());
                    for col in &atom.cols {
                        target_pats.push(self.lower_anchored_slot(col));
                    }
                    self.guards
                        .push((Guard::Fact(rel_fact_kind(rel)), target_pats.clone()));
                    self.guard_sources.push(GuardSource::PremiseFact {
                        atom_slot: atom.witness_slot,
                        target_pats,
                    });
                }
            }
        }

        // 3. Lower pure partial primitive guards (and structural `VecOf` constraints).
        for prim in &self.rule.prims {
            match prim {
                PrimStep::AddI64 { a, b, out } => {
                    let args = vec![
                        self.lower_anchored_slot(a),
                        self.lower_anchored_slot(b),
                        self.lower_anchored_slot(out),
                    ];
                    self.guards.push((Guard::Prim(ReplayPrimId::Add), args));
                }
                PrimStep::SubI64 { a, b, out } => {
                    let args = vec![
                        self.lower_anchored_slot(a),
                        self.lower_anchored_slot(b),
                        self.lower_anchored_slot(out),
                    ];
                    self.guards.push((Guard::Prim(ReplayPrimId::Sub), args));
                }
                PrimStep::MaxI64 { a, b, out } => {
                    let args = vec![
                        self.lower_anchored_slot(a),
                        self.lower_anchored_slot(b),
                        self.lower_anchored_slot(out),
                    ];
                    self.guards.push((Guard::Prim(ReplayPrimId::Max), args));
                }
                PrimStep::LeI64 { a, b } => {
                    let args = vec![self.lower_anchored_slot(a), self.lower_anchored_slot(b)];
                    self.guards.push((Guard::Prim(ReplayPrimId::Le), args));
                }
                PrimStep::VecLength { vec, out, .. } => {
                    let args = vec![
                        self.lower_anchored_slot(vec),
                        self.lower_anchored_slot(out),
                    ];
                    self.guards
                        .push((Guard::Prim(ReplayPrimId::VecLength), args));
                }
                PrimStep::VecGet { vec, idx, out, .. } => {
                    let args = vec![
                        self.lower_anchored_slot(vec),
                        self.lower_anchored_slot(idx),
                        self.lower_anchored_slot(out),
                    ];
                    self.guards.push((Guard::Prim(ReplayPrimId::VecGet), args));
                }
                PrimStep::VecRemove { vec, idx, out, .. } => {
                    let args = vec![
                        self.lower_anchored_slot(vec),
                        self.lower_anchored_slot(idx),
                        self.lower_anchored_slot(out),
                    ];
                    self.guards
                        .push((Guard::Prim(ReplayPrimId::VecRemove), args));
                }
                PrimStep::VecOf { sort, elems, out } => {
                    let out_pat = self.lower_anchored_slot(out);
                    let vec_pat = if elems.is_empty() {
                        self.push_const(&ConstLit::EmptyVec(*sort))
                    } else {
                        let mut elem_pats = Vec::with_capacity(elems.len());
                        for e in elems {
                            elem_pats.push(self.lower_anchored_slot(e));
                        }
                        self.push_pat(
                            Pat::Op(CheckedOp::VecOf),
                            elem_pats.clone(),
                            PatSource::SynthOp {
                                op: CheckedOp::VecOf,
                                ctor: None,
                                is_term_vec: *sort == Sort::TermVec,
                                child_pats: elem_pats,
                            },
                        )
                    };
                    self.push_eq_guard(out_pat, vec_pat);
                }
            }
        }
    }

    fn lower_build_expr(
        &mut self,
        expr: &BuildExpr,
        inside_ctor: bool,
        inside_marker: bool,
    ) -> usize {
        match expr {
            BuildExpr::Var { var, sort } => {
                if let Some(&prim_str) = self.prim_subst.get(var) {
                    return self.push_const(&ConstLit::Str(prim_str.to_owned()));
                }
                if inside_ctor && !inside_marker && sort_is_linearized(*sort) {
                    let anchor = self.anchor_var(*var);
                    let p = self.push_pat(
                        Pat::Var,
                        Vec::new(),
                        PatSource::SubstVar {
                            var: *var,
                            sort: *sort,
                        },
                    );
                    self.push_eq_guard(anchor, p);
                    p
                } else {
                    self.anchor_var(*var)
                }
            }
            BuildExpr::Const { lit, .. } => self.push_const(lit),
            BuildExpr::Ctor { ctor, args } => {
                let skip_prim = ctor.has_embedded_prim();
                let op = self.resolve_ctor_op_from_build(
                    *ctor,
                    if skip_prim { Some(&args[1]) } else { None },
                );
                let child_inside_marker = inside_marker || phase_marker(op);
                let mut child_pats = Vec::with_capacity(args.len());
                for (arg_i, arg) in args.iter().enumerate() {
                    if skip_prim && arg_i == 1 {
                        continue;
                    }
                    child_pats.push(self.lower_build_expr(arg, true, child_inside_marker));
                }
                self.push_pat(
                    Pat::Op(op),
                    child_pats.clone(),
                    PatSource::SynthOp {
                        op,
                        ctor: Some(*ctor),
                        is_term_vec: false,
                        child_pats,
                    },
                )
            }
            BuildExpr::FuncLookup { func, args } => {
                let mut target_pats = Vec::with_capacity(args.len() + 1);
                for arg in args {
                    target_pats.push(self.lower_build_expr(arg, false, false));
                }
                let lookup_idx = self.next_lookup_idx;
                self.next_lookup_idx += 1;
                let res_pat = self.push_pat(
                    Pat::Var,
                    Vec::new(),
                    PatSource::ActionLookupOut {
                        lookup_idx,
                        sort: func.sig().ret,
                    },
                );
                target_pats.push(res_pat);
                self.guards
                    .push((Guard::Fact(func_fact_kind(*func)), target_pats.clone()));
                self.guard_sources.push(GuardSource::ActionLookupFact {
                    lookup_idx,
                    target_pats,
                });
                res_pat
            }
            BuildExpr::Prim { prim, sort, args } => match prim {
                SchemaPrimId::VecEmpty => self.push_const(&ConstLit::EmptyVec(*sort)),
                SchemaPrimId::VecOf => {
                    if args.is_empty() {
                        self.push_const(&ConstLit::EmptyVec(*sort))
                    } else {
                        let mut child_pats = Vec::with_capacity(args.len());
                        for a in args {
                            child_pats.push(self.lower_build_expr(a, true, inside_marker));
                        }
                        self.push_pat(
                            Pat::Op(CheckedOp::VecOf),
                            child_pats.clone(),
                            PatSource::SynthOp {
                                op: CheckedOp::VecOf,
                                ctor: None,
                                is_term_vec: *sort == Sort::TermVec,
                                child_pats,
                            },
                        )
                    }
                }
                SchemaPrimId::AddI64
                | SchemaPrimId::SubI64
                | SchemaPrimId::MaxI64
                | SchemaPrimId::VecLength
                | SchemaPrimId::VecGet
                | SchemaPrimId::VecRemove => {
                    let replay_prim = match prim {
                        SchemaPrimId::AddI64 => ReplayPrimId::Add,
                        SchemaPrimId::SubI64 => ReplayPrimId::Sub,
                        SchemaPrimId::MaxI64 => ReplayPrimId::Max,
                        SchemaPrimId::VecLength => ReplayPrimId::VecLength,
                        SchemaPrimId::VecGet => ReplayPrimId::VecGet,
                        SchemaPrimId::VecRemove => ReplayPrimId::VecRemove,
                        _ => unreachable!(),
                    };
                    let mut arg_pats = Vec::with_capacity(args.len());
                    for a in args {
                        arg_pats.push(self.lower_build_expr(a, false, false));
                    }
                    let res_pat = self.push_pat(
                        Pat::Var,
                        Vec::new(),
                        PatSource::ActionPrimOut {
                            prim: replay_prim,
                            arg_pats: arg_pats.clone(),
                        },
                    );
                    let mut guard_args = arg_pats;
                    guard_args.push(res_pat);
                    self.guards.push((Guard::Prim(replay_prim), guard_args));
                    res_pat
                }
                SchemaPrimId::LeI64 => panic!("predicate <= cannot appear in BuildExpr"),
            },
        }
    }

    fn lower_action(&mut self, action: &CompiledAction) -> (Head, Vec<usize>) {
        match action {
            CompiledAction::Union { lhs, rhs, .. } => {
                let lhs_pat = self.lower_build_expr(lhs, false, false);
                let rhs_pat = self.lower_build_expr(rhs, false, false);
                (Head::Union, vec![lhs_pat, rhs_pat])
            }
            CompiledAction::Set { func, args, rhs } => {
                let mut head_args = Vec::with_capacity(args.len() + 1);
                for a in args {
                    head_args.push(self.lower_build_expr(a, false, false));
                }
                head_args.push(self.lower_build_expr(rhs, false, false));
                (Head::Fact(func_fact_kind(*func)), head_args)
            }
            CompiledAction::InsertRel { rel, args } => {
                let mut head_args = Vec::with_capacity(args.len());
                for a in args {
                    head_args.push(self.lower_build_expr(a, false, false));
                }
                (Head::Fact(rel_fact_kind(*rel)), head_args)
            }
            CompiledAction::BuildCtor { .. } => {
                unreachable!("BuildCtor actions are filtered out before emit_row")
            }
        }
    }

    fn finish(self, level: Level, head: Head, head_args: Vec<usize>) -> usize {
        let row_id = self.tb.table.levels.len();
        self.tb.table.levels.push(level);
        self.tb.table.heads.push(head);
        self.tb.table.head_args.extend_from_slice(&head_args);
        self.tb.table.head_indptr.push(self.tb.table.head_args.len());

        for (pat, children) in self.pats.into_iter().zip(self.pat_children) {
            self.tb.table.pats.push(pat);
            self.tb.table.pat_children.extend_from_slice(&children);
            self.tb
                .table
                .pat_indptr
                .push(self.tb.table.pat_children.len());
        }
        self.tb.table.pat_rows.push(self.tb.table.pats.len());

        for (guard, args) in self.guards {
            self.tb.table.guards.push(guard);
            self.tb.table.guard_args.extend_from_slice(&args);
            self.tb
                .table
                .guard_indptr
                .push(self.tb.table.guard_args.len());
        }
        self.tb.table.guard_rows.push(self.tb.table.guards.len());

        self.tb.templates.push(RowTemplate {
            row_id,
            atom_count: self.rule.atom_count,
            pat_sources: self.pat_sources,
            guard_sources: self.guard_sources,
            head_pats: head_args,
        });
        row_id
    }
}

fn index_unsigned_nonneg_rows(table: &RuleTable) -> UnsignedNonnegRows {
    let mut rows = UnsignedNonnegRows::default();
    let unn_kind = rel_fact_kind(RelId::UnsignedNonneg);
    let pos_kind = rel_fact_kind(RelId::Positive);
    let dtype_kind = func_fact_kind(FuncId::Dtype);
    let local_kind = rel_fact_kind(RelId::LocalOf);
    let scales_kind = rel_fact_kind(RelId::Scales);

    for row_id in 0..table.heads.len() {
        if table.heads[row_id] != Head::Fact(unn_kind) {
            continue;
        }
        let head_slice = &table.head_args[table.head_indptr[row_id]..table.head_indptr[row_id + 1]];
        if head_slice.len() != 1 {
            continue;
        }
        let pat_base = table.pat_rows[row_id];
        let head_pat = table.pats[pat_base + head_slice[0]];
        let guard_slice = &table.guards[table.guard_rows[row_id]..table.guard_rows[row_id + 1]];
        match head_pat {
            Pat::Var => {
                if guard_slice == [Guard::Fact(pos_kind)] {
                    rows.from_positive = Some(row_id);
                }
            }
            Pat::Op(CheckedOp::TermUnary(prim @ (UnaryPrim::Exp | UnaryPrim::Exp2))) => {
                if let Some(g_off) = guard_slice.iter().position(|&g| g == Guard::Fact(dtype_kind))
                {
                    let g = table.guard_rows[row_id] + g_off;
                    let gargs = &table.guard_args[table.guard_indptr[g]..table.guard_indptr[g + 1]];
                    if gargs.len() == 2
                        && let Pat::Op(CheckedOp::StrLit(sid)) = table.pats[pat_base + gargs[1]]
                    {
                        let lo = table.str_indptr[sid as usize];
                        let hi = table.str_indptr[sid as usize + 1];
                        if let Ok(dt) = std::str::from_utf8(&table.str_bytes[lo..hi]) {
                            match prim {
                                UnaryPrim::Exp => {
                                    rows.exp_by_dtype.insert(dt.to_owned(), row_id);
                                }
                                UnaryPrim::Exp2 => {
                                    rows.exp2_by_dtype.insert(dt.to_owned(), row_id);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            Pat::Op(CheckedOp::TermConvert) => {
                let head_p = head_slice[0];
                let head_g = pat_base + head_p;
                let kids =
                    &table.pat_children[table.pat_indptr[head_g]..table.pat_indptr[head_g + 1]];
                if kids.len() == 2 {
                    let src_p = kids[0];
                    let mut src_is_bool = false;
                    let mut dst_dt: Option<String> = None;
                    for (g_off, &guard) in guard_slice.iter().enumerate() {
                        if guard != Guard::Fact(dtype_kind) {
                            continue;
                        }
                        let g = table.guard_rows[row_id] + g_off;
                        let gargs =
                            &table.guard_args[table.guard_indptr[g]..table.guard_indptr[g + 1]];
                        if gargs.len() == 2
                            && let Pat::Op(CheckedOp::StrLit(sid)) =
                                table.pats[pat_base + gargs[1]]
                        {
                            let lo = table.str_indptr[sid as usize];
                            let hi = table.str_indptr[sid as usize + 1];
                            if let Ok(dt) = std::str::from_utf8(&table.str_bytes[lo..hi]) {
                                if gargs[0] == src_p && dt == "bool" {
                                    src_is_bool = true;
                                } else if gargs[0] == head_p {
                                    dst_dt = Some(dt.to_owned());
                                }
                            }
                        }
                    }
                    if src_is_bool
                        && let Some(dt) = dst_dt
                    {
                        rows.convert_bool_by_dtype.insert(dt, row_id);
                    }
                }
            }
            Pat::Op(CheckedOp::TermReduce(ReducePrim::Sum)) => {
                rows.reduce_sum = Some(row_id);
            }
            Pat::Op(CheckedOp::TermShaped(prim)) => {
                if let Some(entry) = rows.shaped_by_prim.iter_mut().find(|(p, _)| *p == prim) {
                    entry.1 = row_id;
                } else {
                    rows.shaped_by_prim.push((prim, row_id));
                }
            }
            Pat::Op(CheckedOp::TermFinished) => {
                rows.finished = Some(row_id);
            }
            Pat::Op(CheckedOp::TermBinary(BinaryPrim::Add)) => {
                rows.add = Some(row_id);
            }
            Pat::Op(CheckedOp::TermBinary(BinaryPrim::Mul)) => {
                rows.mul = Some(row_id);
            }
            Pat::Op(CheckedOp::TermSelect) => {
                rows.select = Some(row_id);
            }
            Pat::Op(CheckedOp::TermState) => {
                let g = pat_base + head_slice[0];
                let kids = &table.pat_children[table.pat_indptr[g]..table.pat_indptr[g + 1]];
                if kids.len() == 2
                    && let Pat::Op(CheckedOp::IntLit(side)) = table.pats[pat_base + kids[1]]
                    && (side == 0 || side == 1)
                {
                    if guard_slice.contains(&Guard::Fact(local_kind)) {
                        rows.state_local[side as usize] = Some(row_id);
                    } else if guard_slice.contains(&Guard::Fact(scales_kind)) {
                        rows.state_scales[side as usize] = Some(row_id);
                    }
                }
            }
            _ => {}
        }
    }
    rows
}

fn build_builtin_replay_table() -> CompiledReplayTable {
    let mut tb = TableBuilder::new();
    let mut ordered_sets: Vec<&CompiledRuleset> = Vec::new();
    ordered_sets.extend(builtin_term_rulesets().values());
    ordered_sets.extend(builtin_derive_rulesets().values());
    ordered_sets.sort_by_key(|rs| (rs.rules.first().map_or(u32::MAX, |r| r.rule_id), rs.id.as_str()));
    for rs in ordered_sets {
        tb.add_ruleset(rs);
    }
    let unsigned_nonneg_rows = index_unsigned_nonneg_rows(&tb.table);
    CompiledReplayTable {
        table: tb.table,
        templates: tb.templates,
        dispatch: tb.dispatch,
        unsigned_nonneg_rows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::kernel::{
        Aval, CheckedDag, DtypeInfo, DtypeKind, ParamContract, ParamPrim, TermContract,
    };
    use crate::validate::replay::{
        CertFault, CertStep, Claim, Dir, EquationalCert, Seed, Sorting, Statement, check_cert,
    };

    #[test]
    fn builtin_replay_table_derives_all_term_and_derive_rules_and_passes_kernel_table_layout() {
        let compiled = builtin_replay_table();
        let table = &compiled.table;
        assert_eq!(table.facts.len(), FACT_KIND_COUNT);
        assert_eq!(table.nonzero.len(), FACT_KIND_COUNT);
        assert_eq!(table.no_neg_zero.len(), FACT_KIND_COUNT);
        assert_eq!(table.pinned.len(), FACT_KIND_COUNT);
        assert!(table.no_neg_zero[rel_fact_kind(RelId::UnsignedNonneg) as usize]);
        assert!(!table.nonzero[rel_fact_kind(RelId::UnsignedNonneg) as usize]);
        assert_eq!(
            table.facts[rel_fact_kind(RelId::UnsignedNonneg) as usize],
            Level::Exact
        );
        let unn = &compiled.unsigned_nonneg_rows;
        assert!(unn.from_positive.is_some());
        assert!(unn.exp_by_dtype.contains_key("float32"));
        assert!(unn.exp2_by_dtype.contains_key("float32"));
        assert!(unn.convert_bool_by_dtype.contains_key("float32"));
        assert!(unn.reduce_sum.is_some());
        assert_eq!(unn.shaped_by_prim.len(), ALL_SHAPED_VARIANTS.len());
        assert!(unn.finished.is_some());
        assert!(unn.add.is_some());
        assert!(unn.mul.is_some());
        assert!(unn.select.is_some());
        assert!(unn.state_local[0].is_some() && unn.state_local[1].is_some());
        assert!(unn.state_scales[0].is_some() && unn.state_scales[1].is_some());
        assert_eq!(table.levels.len(), compiled.templates.len());
        assert!(!table.levels.is_empty());

        // Verify every non-BuildCtor action of every satisfiable built-in Term/Derive rule has
        // a dispatch entry (zero dropped rules, zero second manual table).
        let mut expected_keys = 0usize;
        for rs in builtin_term_rulesets()
            .values()
            .chain(builtin_derive_rulesets().values())
        {
            for rule in &rs.rules {
                if rule.unsatisfiable || rule.experimental {
                    continue;
                }
                for (act_i, act) in rule.actions.iter().enumerate() {
                    if matches!(act, CompiledAction::BuildCtor { .. }) {
                        continue;
                    }
                    let key = ActionKey {
                        rule_id: rule.rule_id,
                        forward: rule.forward,
                        action_idx: act_i as u16,
                    };
                    assert!(
                        compiled.dispatch.contains_key(&key),
                        "missing replay table dispatch for {:?} in ruleset {}",
                        key,
                        rs.id
                    );
                    expected_keys += 1;
                }
            }
        }
        assert_eq!(compiled.dispatch.len(), expected_keys);

        // Verify `table_laid` inside Lean-proved `validate::replay::check_cert` accepts the table.
        let dag = CheckedDag {
            root: 1,
            ops: vec![CheckedOp::IntLit(0), CheckedOp::TermLeaf],
            child_indptr: vec![0, 0, 1],
            child_indices: vec![0],
            str_bytes: Vec::new(),
            str_indptr: vec![0],
        };
        let contract = TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: vec![Aval {
                dims: vec![4],
                dtype: 0,
            }],
            literals: Vec::new(),
            states: Vec::new(),
            params: Vec::new(),
            roots: vec![Aval {
                dims: vec![4],
                dtype: 0,
            }],
            trailing_roots: false,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let stmt = Statement {
            terms: dag,
            sorting: Sorting::Term(contract),
            seeds: Vec::new(),
            seed_indptr: vec![0],
            seed_args: Vec::new(),
            claims: vec![Claim {
                source: 1,
                extracted: 1,
            }],
        };
        let cert = EquationalCert {
            steps: vec![CertStep::Refl(1)],
            step_indptr: vec![0, 0],
            step_args: Vec::new(),
            proofs: vec![0],
        };
        let levels = check_cert(&stmt, &cert, table).expect("generated RuleTable must pass check_cert");
        assert_eq!(levels, vec![Level::Exact]);
    }

    #[test]
    fn fact_survival_and_nonzero_tables_enforce_value_vs_structural_split() {
        let table = &builtin_replay_table().table;
        assert_eq!(table.facts[func_fact_kind(FuncId::Shape) as usize], Level::Bounded);
        assert_eq!(table.facts[func_fact_kind(FuncId::Dtype) as usize], Level::Bounded);
        assert_eq!(table.facts[func_fact_kind(FuncId::Log2Bound) as usize], Level::Exact);
        assert_eq!(table.facts[func_fact_kind(FuncId::Log2Floor) as usize], Level::Exact);
        assert_eq!(table.facts[func_fact_kind(FuncId::AtLeast) as usize], Level::Reorders);
        assert_eq!(table.facts[func_fact_kind(FuncId::FloorOf) as usize], Level::Reorders);
        assert_eq!(table.facts[rel_fact_kind(RelId::Positive) as usize], Level::Exact);
        assert!(table.nonzero[rel_fact_kind(RelId::Positive) as usize]);
        assert!(table.nonzero[rel_fact_kind(RelId::Unit) as usize]);
        assert!(table.nonzero[rel_fact_kind(RelId::DyadicScale) as usize]);
        assert!(!table.nonzero[rel_fact_kind(RelId::Zero) as usize]);
        assert!(!table.nonzero[rel_fact_kind(RelId::Nonnegative) as usize]);
        assert!(table.pinned[func_fact_kind(FuncId::Slot) as usize]);
        assert!(table.pinned[func_fact_kind(FuncId::Walked) as usize]);
        assert!(table.pinned[func_fact_kind(FuncId::Narrowed) as usize]);
        assert!(table.pinned[rel_fact_kind(RelId::Summed) as usize]);
        assert!(table.pinned[rel_fact_kind(RelId::Peaked) as usize]);
        assert!(table.pinned[rel_fact_kind(RelId::Matrix) as usize]);
        assert!(table.pinned[rel_fact_kind(RelId::Free) as usize]);
        assert!(!table.pinned[func_fact_kind(FuncId::Shape) as usize]);
        assert!(!table.pinned[func_fact_kind(FuncId::Dtype) as usize]);
        assert!(!table.pinned[func_fact_kind(FuncId::AtLeast) as usize]);
        assert!(!table.pinned[rel_fact_kind(RelId::Positive) as usize]);
    }

    #[test]
    fn compiled_decoupled_unary_marker_row_rejects_distinct_role_substitution_on_either_side() {
        let compiled = builtin_replay_table();
        let table = &compiled.table;

        // Locate the actual compiled forward row for `stepped(neg(x, p)) -> neg(stepped(x), p)`.
        let mut found_row = None;
        for rs in builtin_derive_rulesets().values() {
            for rule in &rs.rules {
                if !rule.forward || rule.unsatisfiable || rule.experimental {
                    continue;
                }
                let has_stepped = rule
                    .atoms
                    .iter()
                    .any(|a| matches!(a.table, TableRef::Ctor(CtorId::TermStepped)));
                let has_unary = rule
                    .atoms
                    .iter()
                    .any(|a| matches!(a.table, TableRef::Ctor(CtorId::TermUnary)));
                if !(has_stepped && has_unary && rule.atoms.len() == 2) {
                    continue;
                }
                for (act_i, act) in rule.actions.iter().enumerate() {
                    if !matches!(act, CompiledAction::Union { .. }) {
                        continue;
                    }
                    if let Some(tpl) = compiled.lookup(rule.rule_id, true, act_i as u16, |_| Some("neg")) {
                        found_row = Some(tpl.row_id);
                    }
                }
            }
        }
        let row_id = found_row.expect("compiled decoupled stepped-unary row for neg must exist");
        let pat_start = table.pat_rows[row_id];
        let pat_end = table.pat_rows[row_id + 1];
        let guard_start = table.guard_rows[row_id];
        let guard_end = table.guard_rows[row_id + 1];
        assert_eq!(
            guard_end - guard_start,
            0,
            "compiled decoupled stepped-unary row must not bridge marker child via Guard::Eq"
        );
        let row_pats = &table.pats[pat_start..pat_end];

        // Build a well-typed singleton-tile DAG where `s = sum(leaf0)` and `m = max(leaf0)` agree
        // bit-for-bit (`Seed::Union(Level::Exact)`), plus `neg(s)`, `neg(m)`, `stepped(neg(s))`,
        // `stepped(neg(m))`, `neg(stepped(s))`, and `neg(stepped(m))`.
        let mut ops = Vec::new();
        let mut child_indptr = vec![0usize];
        let mut child_indices = Vec::new();
        let mut push_node = |op: CheckedOp, ch: &[usize]| -> usize {
            let id = ops.len();
            ops.push(op);
            child_indices.extend_from_slice(ch);
            child_indptr.push(child_indices.len());
            id
        };
        let n_zero = push_node(CheckedOp::IntLit(0), &[]);
        let n_one = push_node(CheckedOp::IntLit(1), &[]);
        let n_two = push_node(CheckedOp::IntLit(2), &[]);
        let n_leaf = push_node(CheckedOp::TermLeaf, &[n_zero]);
        let n_axes = push_node(CheckedOp::VecOf, &[n_zero]);
        let n_sum = push_node(CheckedOp::TermReduce(ReducePrim::Sum), &[n_leaf, n_axes, n_zero]);
        let n_max = push_node(CheckedOp::TermReduce(ReducePrim::Max), &[n_leaf, n_axes, n_one]);
        let n_neg_s = push_node(CheckedOp::TermUnary(UnaryPrim::Neg), &[n_sum, n_two]);
        let n_neg_m = push_node(CheckedOp::TermUnary(UnaryPrim::Neg), &[n_max, n_two]);
        let n_step_neg_s = push_node(CheckedOp::TermStepped, &[n_neg_s]);
        let n_step_neg_m = push_node(CheckedOp::TermStepped, &[n_neg_m]);
        let n_step_s = push_node(CheckedOp::TermStepped, &[n_sum]);
        let n_step_m = push_node(CheckedOp::TermStepped, &[n_max]);
        let n_neg_step_s = push_node(CheckedOp::TermUnary(UnaryPrim::Neg), &[n_step_s, n_two]);
        let n_neg_step_m = push_node(CheckedOp::TermUnary(UnaryPrim::Neg), &[n_step_m, n_two]);
        let n_vec_roots = push_node(CheckedOp::VecOf, &[n_step_neg_s, n_step_neg_m, n_neg_step_s, n_neg_step_m]);
        let n_bundle = push_node(CheckedOp::TermBundle, &[n_vec_roots]);

        let dag = CheckedDag {
            root: n_bundle,
            ops,
            child_indptr,
            child_indices,
            str_bytes: Vec::new(),
            str_indptr: vec![0],
        };
        let scalar_f32 = Aval {
            dims: Vec::new(),
            dtype: 0,
        };
        let contract = TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: vec![Aval {
                dims: vec![1],
                dtype: 0,
            }],
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![
                ParamContract {
                    prim: ParamPrim::Reduce(ReducePrim::Sum),
                    axes: vec![0],
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Reduce(ReducePrim::Max),
                    axes: vec![0],
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Unary(UnaryPrim::Neg),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: vec![
                scalar_f32.clone(),
                scalar_f32.clone(),
                scalar_f32.clone(),
                scalar_f32,
            ],
            trailing_roots: false,
            rescaled: Vec::new(),
            markers: true,
            root_sides: None,
        };

        // Map each row-local pattern slot to its concrete DAG node for a given binding triple.
        let bind_row = |x_node: usize,
                        neg_x_node: usize,
                        step_neg_node: usize,
                        step_rhs_node: usize,
                        neg_step_rhs_node: usize|
         -> Vec<usize> {
            let head_s = table.head_indptr[row_id];
            let head_lhs = table.head_args[head_s];
            let head_rhs = table.head_args[head_s + 1];
            let mut bound = vec![usize::MAX; row_pats.len()];
            bound[head_lhs] = step_neg_node;
            bound[head_rhs] = neg_step_rhs_node;
            let lhs_ch = &table.pat_children[table.pat_indptr[pat_start + head_lhs]..table.pat_indptr[pat_start + head_lhs + 1]];
            let p_neg = lhs_ch[0];
            bound[p_neg] = neg_x_node;
            let neg_ch = &table.pat_children[table.pat_indptr[pat_start + p_neg]..table.pat_indptr[pat_start + p_neg + 1]];
            bound[neg_ch[0]] = x_node;
            bound[neg_ch[1]] = n_two;
            let rhs_ch = &table.pat_children[table.pat_indptr[pat_start + head_rhs]..table.pat_indptr[pat_start + head_rhs + 1]];
            let p_step_rhs = rhs_ch[0];
            bound[p_step_rhs] = step_rhs_node;
            if bound[rhs_ch[1]] == usize::MAX {
                bound[rhs_ch[1]] = n_two;
            }
            assert!(bound.iter().all(|&n| n != usize::MAX), "incomplete row binding: {bound:?}");
            bound
        };

        let run_claim = |source: usize, extracted: usize, args: Vec<usize>| {
            let stmt = Statement {
                terms: dag.clone(),
                sorting: Sorting::Term(contract.clone()),
                seeds: vec![Seed::Union(Level::Exact)],
                seed_indptr: vec![0, 2],
                seed_args: vec![n_sum, n_max],
                claims: vec![Claim { source, extracted }],
            };
            let cert = EquationalCert {
                steps: vec![CertStep::Rule(row_id, Dir::Fwd)],
                step_indptr: vec![0, args.len()],
                step_args: args,
                proofs: vec![0],
            };
            check_cert(&stmt, &cert, table).map_err(|rej| rej.fault)
        };

        // (a) Same-origin binding: `stepped(neg(s)) -> neg(stepped(s))` MUST succeed at `Exact`
        //     (`rs_phase_distribute`).
        let ok = run_claim(
            n_step_neg_s,
            n_neg_step_s,
            bind_row(n_sum, n_neg_s, n_step_neg_s, n_step_s, n_neg_step_s),
        )
        .expect("same-origin stepped(neg(s)) -> neg(stepped(s)) must pass check_cert");
        assert_eq!(ok, vec![Level::Exact]);

        // (b) RHS distinct-role substitution: `stepped(neg(s)) -> neg(stepped(m))` MUST be rejected.
        assert_eq!(
            run_claim(
                n_step_neg_s,
                n_neg_step_m,
                bind_row(n_sum, n_neg_s, n_step_neg_s, n_step_m, n_neg_step_m),
            ),
            Err(CertFault::Binding),
            "compiled row must reject RHS substitution stepped(neg(s)) -> neg(stepped(m))"
        );

        // (c) LHS distinct-role substitution: `stepped(neg(m))` matched against anchored `neg(s)`
        //     to produce `neg(stepped(s))` MUST be rejected.
        assert_eq!(
            run_claim(
                n_step_neg_m,
                n_neg_step_s,
                bind_row(n_sum, n_neg_s, n_step_neg_m, n_step_s, n_neg_step_s),
            ),
            Err(CertFault::Binding),
            "compiled row must reject LHS substitution stepped(neg(m)) -> neg(stepped(s))"
        );
    }
}
