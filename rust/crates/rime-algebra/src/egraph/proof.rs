//! Concrete-term proof forest replay -> Lean-checked [`validate::replay::EquationalCert`]
//! (`egraph/proof.rs`).
//!
//! Emits `validate::replay::{Statement, EquationalCert, CertStep, Seed, Claim}` directly against
//! the single-source [`RuleTable`] derived in [`crate::egraph::cert_table`] and verifies every
//! certificate through the Aeneas -> Lean 4 proved [`validate::replay::check_cert`] kernel.
//!
//! Key soundness invariants:
//! - Every `OrigENode` and synthesized term is lowered into a single structurally interned
//!   `CheckedDag` (`Statement.terms`) whose `root` is the exact extracted DAG returned to callers.
//! - Caller-supplied `UnionReason::InputUnion` edges (`error.py` real-only `equal=`) are emitted
//!   explicitly as `Seed::Union(Level::Reorders)` assumptions — never `Exact`.
//! - Built-in `Term` and `Derive` rules cite their exact `RuleTable` row derived from
//!   `egraph/compile.rs`; runtime `experimental` rules and unproved Token/Chunk rules cite
//!   `usize::MAX` so `validate::replay::check_cert` returns [`CertFault::Uncertified`].
//! - Multi-root `TermBundle` extractions emit one `Claim` per bundle element (keeping
//!   `Statement.terms.root` as the full extracted `TermBundle` so `type_term_dag` checks every
//!   root's shape/dtype/phase contract without pushing `Reorders` through `TermBundle`/`VecOf`).

use std::collections::{BTreeMap, HashMap, HashSet};

use thiserror::Error;

use crate::egraph::bridge::NativeExtractBundle;
use crate::egraph::cert_table::{
    CompiledReplayTable, GuardSource, NONZERO_RELS, PatSource, RowTemplate, builtin_replay_table,
    func_fact_kind, func_pinned, rel_fact_kind,
};
use crate::egraph::compile::ConstLit;
use crate::egraph::session::FrozenPremises;
use crate::egraph::{
    FACT_WITNESS_TAG, FactWitness, MAX_ARITY, NativeEGraph, ProofEdge, TupleKey, UnionReason, Val,
};
use crate::schema::{ALL_FUNCS, ALL_RELS, CtorId, FuncId, RelId, Sort};
use crate::validate::kernel::{
    BinaryPrim, CheckedDag, CheckedOp, ReducePrim, TermContract, UnaryPrim,
};
use crate::validate::replay::{
    CertFault, CertRejected, CertStep, Claim, Dir, EquationalCert, Guard, Head, Level, Pat,
    PrimId as ReplayPrimId, Seed, Sorting, Statement, check_cert,
};
use crate::validate::checked_op_prim_str;

/// Error produced while emitting or Lean-checking an equational certificate.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CertError {
    #[error("proof emission failed: {0}")]
    Emit(String),
    #[error("Lean equational replay rejected certificate at step {}: {:?} ({detail})", .rejected.step, .rejected.fault)]
    Rejected {
        rejected: CertRejected,
        detail: String,
    },
}

fn describe_rejected(
    stmt: &Statement,
    cert: &EquationalCert,
    compiled: &CompiledReplayTable,
    rejected: CertRejected,
) -> String {
    let i = rejected.step;
    let Some(&step) = cert.steps.get(i) else {
        return format!("step index {i} out of bounds (len {})", cert.steps.len());
    };
    let args = if i + 1 < cert.step_indptr.len() {
        &cert.step_args[cert.step_indptr[i]..cert.step_indptr[i + 1]]
    } else {
        &[]
    };
    match step {
        CertStep::Cong(a, b) => {
            let op_a = stmt.terms.ops.get(a);
            let op_b = stmt.terms.ops.get(b);
            format!("Cong(a={a}:{op_a:?}, b={b}:{op_b:?}, child_steps={args:?})")
        }
        CertStep::Rule(r, dir) => {
            let head = compiled.table.heads.get(r);
            let lvl = compiled.table.levels.get(r);
            let fact_name = match head {
                Some(Head::Fact(k)) => format_fact_kind(*k),
                _ => String::new(),
            };
            format!("Rule(row={r}, dir={dir:?}, level={lvl:?}, head={head:?} {fact_name})")
        }
        CertStep::FactCong(s) => {
            let src = cert.steps.get(s);
            let kind_info = match src {
                Some(&CertStep::Seed(idx)) => stmt
                    .seeds
                    .get(idx)
                    .map(|s| match s {
                        Seed::Fact(k) => format!(" [{}]", format_fact_kind(*k)),
                        Seed::Union(lvl) => format!(" [Union({lvl:?})]"),
                    })
                    .unwrap_or_default(),
                Some(&CertStep::Rule(r, _)) => compiled
                    .table
                    .heads
                    .get(r)
                    .map(|h| match h {
                        Head::Fact(k) => format!(" [{}]", format_fact_kind(*k)),
                        _ => String::new(),
                    })
                    .unwrap_or_default(),
                _ => String::new(),
            };
            format!("FactCong(from_step={s}:{src:?}{kind_info}, eq_steps={args:?})")
        }
        other => format!("{other:?}, args={args:?}"),
    }
}

fn format_fact_kind(kind: u16) -> String {
    let k = kind as usize;
    if k < ALL_FUNCS.len() {
        format!("Func::{:?}", ALL_FUNCS[k])
    } else if k - ALL_FUNCS.len() < ALL_RELS.len() {
        format!("Rel::{:?}", ALL_RELS[k - ALL_FUNCS.len()])
    } else {
        format!("Unknown({kind})")
    }
}

struct BoundRow {
    bound_nodes: Vec<usize>,
    bound_origins: Vec<NodeOrigin>,
    premise_steps: Vec<usize>,
    guards_lvl: Level,
    dep_fact_lvl: Level,
}

/// Provenance for one element of an extracted `TermBundle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BundleElemSource {
    /// Pre-rewriting caller root `OrigENode` verified against `FrozenPremises`.
    FrozenRoot(u32),
    /// Post-saturation helper output derived by querying `func(caller_arg_enode)`, verified
    /// through its defining `FactWitness` (`witness_id`) back to `FrozenPremises`.
    DerivedHelper {
        func: FuncId,
        caller_arg_enode: u32,
        witness_id: u32,
    },
}

/// Source specification for [`certify_term_extraction_with_source`].
#[derive(Debug, Clone, Copy)]
pub enum SourceSpec<'a> {
    /// Single frozen pre-rewriting root `OrigENode` (scalar root or frozen `TermBundle`).
    FrozenRoot(u32),
    /// Per-element sources for a derivation `TermBundle` combining frozen primary caller roots
    /// and query-proven derived helper outputs.
    DeriveBundle(&'a [BundleElemSource]),
}

struct RuleFiring {
    u: u32,
    v: u32,
    rule_id: u32,
    action_idx: u16,
    forward: bool,
    experimental: bool,
    subst_start: u32,
    subst_len: u16,
    premise_start: u32,
    premise_len: u16,
}

/// Verified summary of a Lean-checked equational certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayVerdict {
    /// Loosest equivalence [`Level`] proven for each root claim (in root order).
    pub claim_levels: Vec<Level>,
    /// Loosest rule/premise [`Level`] proven across any defining helper `FactWitness` derivations
    /// (for `SourceSpec::DeriveBundle`; `None` for ordinary root extractions).
    pub fact_level: Option<Level>,
    /// Number of caller-vouched `Seed::Union` assumptions cited by the certificate.
    pub input_unions_used: usize,
    /// Number of caller-vouched `Seed::Fact` assumptions cited by the certificate.
    pub input_facts_used: usize,
    /// Total verified steps in the [`EquationalCert`].
    pub step_count: usize,
}

impl ReplayVerdict {
    /// Loosest proven level across all claims and derived helper fact proofs (`Level::Exact` if empty).
    pub fn max_level(&self) -> Level {
        let claims_max = self
            .claim_levels
            .iter()
            .copied()
            .fold(Level::Exact, join_level);
        match self.fact_level {
            Some(fl) => join_level(claims_max, fl),
            None => claims_max,
        }
    }
}

/// Rank order matching `validate::replay::rank`.
#[inline]
pub const fn level_rank(l: Level) -> u8 {
    match l {
        Level::Exact => 0,
        Level::Reorders => 1,
        Level::Bounded => 2,
        Level::TokenSymbolic => 3,
        Level::ChunkAlgebraic => 4,
    }
}

/// Looser of two equivalence levels.
#[inline]
pub const fn join_level(a: Level, b: Level) -> Level {
    if level_rank(a) < level_rank(b) { b } else { a }
}

/// Hashable key for structural interning of [`CheckedOp`] nodes in `Statement.terms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum OpKey {
    Int(i64),
    Float(u64),
    Str(u32),
    Ctor { tag: u8, prim: Option<&'static str> },
}

fn op_key(op: CheckedOp) -> OpKey {
    match op {
        CheckedOp::IntLit(v) => OpKey::Int(v),
        CheckedOp::FloatLit(b) => OpKey::Float(b),
        CheckedOp::StrLit(s) => OpKey::Str(s),
        CheckedOp::VecEmpty => OpKey::Ctor { tag: 3, prim: None },
        CheckedOp::VecOf => OpKey::Ctor { tag: 4, prim: None },
        CheckedOp::TermLeaf => OpKey::Ctor { tag: 5, prim: None },
        CheckedOp::TermLiteral => OpKey::Ctor { tag: 6, prim: None },
        CheckedOp::TermBinary(_) => OpKey::Ctor {
            tag: 7,
            prim: checked_op_prim_str(op),
        },
        CheckedOp::TermCompare(_) => OpKey::Ctor {
            tag: 8,
            prim: checked_op_prim_str(op),
        },
        CheckedOp::TermUnary(_) => OpKey::Ctor {
            tag: 9,
            prim: checked_op_prim_str(op),
        },
        CheckedOp::TermSelect => OpKey::Ctor { tag: 10, prim: None },
        CheckedOp::TermClamp => OpKey::Ctor { tag: 11, prim: None },
        CheckedOp::TermConvert => OpKey::Ctor { tag: 12, prim: None },
        CheckedOp::TermShaped(_) => OpKey::Ctor {
            tag: 13,
            prim: checked_op_prim_str(op),
        },
        CheckedOp::TermReduce(_) => OpKey::Ctor {
            tag: 14,
            prim: checked_op_prim_str(op),
        },
        CheckedOp::TermDot => OpKey::Ctor { tag: 15, prim: None },
        CheckedOp::TermState => OpKey::Ctor { tag: 16, prim: None },
        CheckedOp::TermHeld => OpKey::Ctor { tag: 17, prim: None },
        CheckedOp::TermStepped => OpKey::Ctor { tag: 18, prim: None },
        CheckedOp::TermMerged => OpKey::Ctor { tag: 19, prim: None },
        CheckedOp::TermFinished => OpKey::Ctor { tag: 20, prim: None },
        CheckedOp::TermBundle => OpKey::Ctor { tag: 21, prim: None },
        CheckedOp::TokenState => OpKey::Ctor { tag: 22, prim: None },
        CheckedOp::TokenSecond => OpKey::Ctor { tag: 23, prim: None },
        CheckedOp::TokenPair => OpKey::Ctor { tag: 24, prim: None },
        CheckedOp::TokenValue => OpKey::Ctor { tag: 25, prim: None },
        CheckedOp::TokenLiteral => OpKey::Ctor { tag: 26, prim: None },
        CheckedOp::TokenZero => OpKey::Ctor { tag: 27, prim: None },
        CheckedOp::TokenScalar => OpKey::Ctor { tag: 28, prim: None },
        CheckedOp::TokenColumn => OpKey::Ctor { tag: 29, prim: None },
        CheckedOp::TokenRow => OpKey::Ctor { tag: 30, prim: None },
        CheckedOp::TokenTimes => OpKey::Ctor { tag: 31, prim: None },
        CheckedOp::TokenPlus => OpKey::Ctor { tag: 32, prim: None },
        CheckedOp::TokenRead => OpKey::Ctor { tag: 33, prim: None },
        CheckedOp::TokenApplied => OpKey::Ctor { tag: 34, prim: None },
        CheckedOp::TokenExp => OpKey::Ctor { tag: 35, prim: None },
        CheckedOp::TokenExp2 => OpKey::Ctor { tag: 36, prim: None },
        CheckedOp::AffineDecayed => OpKey::Ctor { tag: 37, prim: None },
        CheckedOp::AffineDecayedAcross => OpKey::Ctor { tag: 38, prim: None },
        CheckedOp::AffineCorrected => OpKey::Ctor { tag: 39, prim: None },
        CheckedOp::AffineErasedBefore => OpKey::Ctor { tag: 40, prim: None },
        CheckedOp::AffineCorrectedBefore => OpKey::Ctor { tag: 41, prim: None },
        CheckedOp::AffineCoupled => OpKey::Ctor { tag: 42, prim: None },
        CheckedOp::AffineReadout => OpKey::Ctor { tag: 43, prim: None },
        CheckedOp::AffineApplied => OpKey::Ctor { tag: 44, prim: None },
        CheckedOp::ChunkToken => OpKey::Ctor { tag: 45, prim: None },
        CheckedOp::ChunkEntering => OpKey::Ctor { tag: 46, prim: None },
        CheckedOp::ChunkPrefix => OpKey::Ctor { tag: 47, prim: None },
        CheckedOp::ChunkDecay => OpKey::Ctor { tag: 48, prim: None },
        CheckedOp::ChunkAcrossPrefix => OpKey::Ctor { tag: 49, prim: None },
        CheckedOp::ChunkAcross => OpKey::Ctor { tag: 50, prim: None },
        CheckedOp::ChunkLoop => OpKey::Ctor { tag: 51, prim: None },
        CheckedOp::ChunkPlain => OpKey::Ctor { tag: 52, prim: None },
        CheckedOp::ChunkPair => OpKey::Ctor { tag: 53, prim: None },
        CheckedOp::ChunkOutputs => OpKey::Ctor { tag: 54, prim: None },
        CheckedOp::ChunkState => OpKey::Ctor { tag: 55, prim: None },
        CheckedOp::ChunkGram => OpKey::Ctor { tag: 56, prim: None },
        CheckedOp::ChunkRows => OpKey::Ctor { tag: 57, prim: None },
        CheckedOp::ChunkTimes => OpKey::Ctor { tag: 58, prim: None },
        CheckedOp::ChunkMatmul => OpKey::Ctor { tag: 59, prim: None },
        CheckedOp::ChunkPlus => OpKey::Ctor { tag: 60, prim: None },
        CheckedOp::ChunkMinus => OpKey::Ctor { tag: 61, prim: None },
        CheckedOp::ChunkSpread => OpKey::Ctor { tag: 62, prim: None },
        CheckedOp::ChunkWeighed => OpKey::Ctor { tag: 63, prim: None },
        CheckedOp::ChunkColumns => OpKey::Ctor { tag: 64, prim: None },
        CheckedOp::ChunkApplied => OpKey::Ctor { tag: 65, prim: None },
        CheckedOp::ChunkDecayed => OpKey::Ctor { tag: 66, prim: None },
        CheckedOp::ChunkWritten => OpKey::Ctor { tag: 67, prim: None },
        CheckedOp::ChunkSolve => OpKey::Ctor { tag: 68, prim: None },
        CheckedOp::ChunkDoubled => OpKey::Ctor { tag: 69, prim: None },
        CheckedOp::ChunkSubstituted => OpKey::Ctor { tag: 70, prim: None },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SeedKey {
    Fact(u16),
    Union(u8),
}

/// Concrete provenance behind a lowered `CheckedDag` node so `CertEmitter` can bridge
/// `OrigENode`s, `TermVec`s, and synthesized rule/action constructors via `Cong`.
#[derive(Debug, Clone)]
enum NodeOrigin {
    ENode(u32),
    TermVec(u32),
    SynthCtor {
        ctor: CtorId,
        op: CheckedOp,
        child_nodes: Vec<usize>,
        child_origins: Vec<NodeOrigin>,
    },
    SynthTermVec {
        elem_nodes: Vec<usize>,
        elem_origins: Vec<NodeOrigin>,
    },
    Value,
}

/// Stateful forward-pass emitter producing [`Statement`] and [`EquationalCert`] directly in the
/// Lean-proved `validate::replay` layout.
pub struct CertEmitter<'a> {
    egraph: &'a NativeEGraph,
    frozen: &'a FrozenPremises,
    compiled: &'a CompiledReplayTable,
    // Structurally interned `CheckedDag` arena (`Statement.terms`).
    ops: Vec<CheckedOp>,
    child_indptr: Vec<usize>,
    child_indices: Vec<usize>,
    str_bytes: Vec<u8>,
    str_indptr: Vec<usize>,
    str_intern: HashMap<String, u32>,
    node_intern: HashMap<(OpKey, Vec<usize>), usize>,
    // Caller-vouched `Statement.seeds`.
    seeds: Vec<Seed>,
    seed_indptr: Vec<usize>,
    seed_args: Vec<usize>,
    seed_intern: HashMap<(SeedKey, Vec<usize>), usize>,
    input_unions_used: usize,
    input_facts_used: usize,
    // Forward-pass `EquationalCert` steps.
    steps: Vec<CertStep>,
    step_indptr: Vec<usize>,
    step_args: Vec<usize>,
    step_levels: Vec<Option<Level>>,
    // Memoization tables.
    enode_to_node: HashMap<u32, usize>,
    node_to_enode: HashMap<usize, u32>,
    verified_frozen_enodes: HashSet<u32>,
    eq_cache: HashMap<(u32, u32), usize>,
    fact_cache: HashMap<u32, usize>,
    fact_levels: HashMap<u32, Level>,
    extracted_cache: HashMap<usize, (usize, u32, usize)>,
    extracted_node_origin: HashMap<usize, (u32, usize)>,
    nonzero_proved: HashSet<usize>,
    no_neg_zero_proved: HashMap<usize, usize>,
    has_uncertified: bool,
}

impl<'a> CertEmitter<'a> {
    pub fn new(
        egraph: &'a NativeEGraph,
        frozen: &'a FrozenPremises,
        compiled: &'a CompiledReplayTable,
    ) -> Self {
        Self {
            egraph,
            frozen,
            compiled,
            ops: Vec::new(),
            child_indptr: vec![0],
            child_indices: Vec::new(),
            str_bytes: Vec::new(),
            str_indptr: vec![0],
            str_intern: HashMap::new(),
            node_intern: HashMap::new(),
            seeds: Vec::new(),
            seed_indptr: vec![0],
            seed_args: Vec::new(),
            seed_intern: HashMap::new(),
            input_unions_used: 0,
            input_facts_used: 0,
            steps: Vec::new(),
            step_indptr: vec![0],
            step_args: Vec::new(),
            step_levels: Vec::new(),
            enode_to_node: HashMap::new(),
            node_to_enode: HashMap::new(),
            verified_frozen_enodes: HashSet::new(),
            eq_cache: HashMap::new(),
            fact_cache: HashMap::new(),
            fact_levels: HashMap::new(),
            extracted_cache: HashMap::new(),
            extracted_node_origin: HashMap::new(),
            nonzero_proved: HashSet::new(),
            no_neg_zero_proved: HashMap::new(),
            has_uncertified: false,
        }
    }

    fn verify_frozen_str(&self, str_id: u32) -> Result<(), String> {
        let expected = self.frozen.strings.get(&str_id).ok_or_else(|| {
            format!("string {str_id} is not present in frozen pre-rewriting premises")
        })?;
        let actual = self
            .egraph
            .strings
            .get(str_id as usize)
            .ok_or_else(|| format!("string {str_id} out of range of e-graph"))?;
        if actual != expected {
            return Err(format!(
                "string {str_id} diverged from frozen pre-rewriting snapshot"
            ));
        }
        Ok(())
    }

    fn verify_frozen_i64_vec(&self, vec_id: u32) -> Result<(), String> {
        let expected = self.frozen.i64_vecs.get(&vec_id).ok_or_else(|| {
            format!("I64Vec {vec_id} is not present in frozen pre-rewriting premises")
        })?;
        let actual = self
            .egraph
            .i64_vecs
            .get(vec_id as usize)
            .ok_or_else(|| format!("I64Vec {vec_id} out of range of e-graph"))?;
        if actual != expected {
            return Err(format!(
                "I64Vec {vec_id} diverged from frozen pre-rewriting snapshot"
            ));
        }
        Ok(())
    }

    /// Iteratively verifies that `start_enode` and all reachable EQ-sort / `TermVec` / `Str` /
    /// `I64Vec` payloads (including embedded primitive names) match the independent pre-rewriting
    /// `FrozenPremises` snapshot.
    fn verify_frozen_enode(&mut self, start_enode: u32) -> Result<(), String> {
        let mut stack = vec![start_enode];
        while let Some(enode_id) = stack.pop() {
            if self.verified_frozen_enodes.contains(&enode_id) {
                continue;
            }
            let expected = self.frozen.enodes.get(&enode_id).ok_or_else(|| {
                format!("enode {enode_id} is not present in frozen pre-rewriting premises")
            })?;
            let actual = self
                .egraph
                .orig_enodes
                .get(enode_id as usize)
                .ok_or_else(|| format!("enode {enode_id} out of range of e-graph"))?;
            if actual != expected {
                return Err(format!(
                    "enode {enode_id} diverged from frozen pre-rewriting snapshot"
                ));
            }
            let sig = expected.ctor.sig();
            for (i, &arg_sort) in sig.args.iter().enumerate() {
                let v = expected.orig_args.vals[i];
                if arg_sort.is_eq_sort() {
                    let ch = v as u32;
                    if !self.verified_frozen_enodes.contains(&ch) {
                        stack.push(ch);
                    }
                } else if arg_sort == Sort::TermVec {
                    let tv_id = v as u32;
                    let expected_tv = self.frozen.term_vecs.get(&tv_id).ok_or_else(|| {
                        format!("TermVec {tv_id} is not present in frozen pre-rewriting premises")
                    })?;
                    let actual_tv = self
                        .egraph
                        .term_vecs
                        .get(tv_id as usize)
                        .ok_or_else(|| format!("TermVec {tv_id} out of range of e-graph"))?;
                    if &actual_tv.orig_enodes != expected_tv {
                        return Err(format!(
                            "TermVec {tv_id} diverged from frozen pre-rewriting snapshot"
                        ));
                    }
                    for &elem_e in expected_tv {
                        if !self.verified_frozen_enodes.contains(&elem_e) {
                            stack.push(elem_e);
                        }
                    }
                } else if arg_sort == Sort::Str {
                    self.verify_frozen_str(v as u32)?;
                } else if arg_sort == Sort::I64Vec {
                    self.verify_frozen_i64_vec(v as u32)?;
                }
            }
            self.verified_frozen_enodes.insert(enode_id);
        }
        Ok(())
    }

    fn verify_frozen_val(&mut self, sort: Sort, orig_val: Val) -> Result<(), String> {
        if sort.is_eq_sort() {
            self.verify_frozen_enode(orig_val as u32)
        } else if sort == Sort::TermVec {
            let tv_id = orig_val as u32;
            let expected_tv = self
                .frozen
                .term_vecs
                .get(&tv_id)
                .ok_or_else(|| {
                    format!("TermVec {tv_id} is not present in frozen pre-rewriting premises")
                })?
                .clone();
            let actual_tv = self
                .egraph
                .term_vecs
                .get(tv_id as usize)
                .ok_or_else(|| format!("TermVec {tv_id} out of range of e-graph"))?;
            if actual_tv.orig_enodes != expected_tv {
                return Err(format!(
                    "TermVec {tv_id} diverged from frozen pre-rewriting snapshot"
                ));
            }
            for elem_e in expected_tv {
                self.verify_frozen_enode(elem_e)?;
            }
            Ok(())
        } else if sort == Sort::Str {
            self.verify_frozen_str(orig_val as u32)
        } else if sort == Sort::I64Vec {
            self.verify_frozen_i64_vec(orig_val as u32)
        } else {
            Ok(())
        }
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_intern.get(s) {
            return id;
        }
        let id = (self.str_indptr.len() - 1) as u32;
        self.str_bytes.extend_from_slice(s.as_bytes());
        self.str_indptr.push(self.str_bytes.len());
        self.str_intern.insert(s.to_owned(), id);
        id
    }

    fn intern_node(&mut self, op: CheckedOp, children: &[usize]) -> usize {
        let key = (op_key(op), children.to_vec());
        if let Some(&id) = self.node_intern.get(&key) {
            return id;
        }
        let id = self.ops.len();
        self.ops.push(op);
        self.child_indices.extend_from_slice(children);
        self.child_indptr.push(self.child_indices.len());
        self.node_intern.insert(key, id);
        id
    }

    fn dag_children(&self, node: usize) -> &[usize] {
        &self.child_indices[self.child_indptr[node]..self.child_indptr[node + 1]]
    }

    fn push_step(&mut self, step: CertStep, args: &[usize], level: Option<Level>) -> usize {
        let id = self.steps.len();
        self.steps.push(step);
        self.step_args.extend_from_slice(args);
        self.step_indptr.push(self.step_args.len());
        self.step_levels.push(level);
        id
    }

    fn emit_refl(&mut self, node: usize) -> usize {
        self.push_step(CertStep::Refl(node), &[], Some(Level::Exact))
    }

    fn emit_symm(&mut self, s: usize) -> usize {
        let lvl = self.step_levels[s];
        self.push_step(CertStep::Symm(s), &[], lvl)
    }

    fn emit_trans(&mut self, s1: usize, s2: usize) -> usize {
        let lvl = match (self.step_levels[s1], self.step_levels[s2]) {
            (Some(a), Some(b)) => Some(join_level(a, b)),
            _ => None,
        };
        self.push_step(CertStep::Trans(s1, s2), &[], lvl)
    }

    fn register_seed(&mut self, seed: Seed, args: &[usize]) -> usize {
        let sk = match seed {
            Seed::Fact(k) => SeedKey::Fact(k),
            Seed::Union(l) => SeedKey::Union(level_rank(l)),
        };
        let key = (sk, args.to_vec());
        if let Some(&id) = self.seed_intern.get(&key) {
            return id;
        }
        let id = self.seeds.len();
        self.seeds.push(seed);
        self.seed_args.extend_from_slice(args);
        self.seed_indptr.push(self.seed_args.len());
        self.seed_intern.insert(key, id);
        match seed {
            Seed::Union(_) => self.input_unions_used += 1,
            Seed::Fact(_) => self.input_facts_used += 1,
        }
        id
    }

    fn lower_const(&mut self, lit: &ConstLit) -> usize {
        match lit {
            ConstLit::Int(v) => self.intern_node(CheckedOp::IntLit(*v), &[]),
            ConstLit::FloatBits(bits) => self.intern_node(CheckedOp::FloatLit(*bits), &[]),
            ConstLit::Str(s) => {
                let sid = self.intern_str(s);
                self.intern_node(CheckedOp::StrLit(sid), &[])
            }
            ConstLit::EmptyVec(_) => self.intern_node(CheckedOp::VecEmpty, &[]),
        }
    }

    fn lower_i64_vec(&mut self, slice: &[i64]) -> usize {
        if slice.is_empty() {
            return self.intern_node(CheckedOp::VecEmpty, &[]);
        }
        let mut kids = Vec::with_capacity(slice.len());
        for &v in slice {
            kids.push(self.intern_node(CheckedOp::IntLit(v), &[]));
        }
        self.intern_node(CheckedOp::VecOf, &kids)
    }

    fn lower_val(&mut self, sort: Sort, val: Val) -> Result<(usize, NodeOrigin), String> {
        if sort.is_eq_sort() {
            let e = val as u32;
            let n = self.lower_enode(e)?;
            return Ok((n, NodeOrigin::ENode(e)));
        }
        match sort {
            Sort::I64 => Ok((
                self.intern_node(CheckedOp::IntLit(val as i64), &[]),
                NodeOrigin::Value,
            )),
            Sort::F64 => Ok((
                self.intern_node(CheckedOp::FloatLit(val), &[]),
                NodeOrigin::Value,
            )),
            Sort::Str => {
                let s = self
                    .egraph
                    .strings
                    .get(val as usize)
                    .ok_or_else(|| format!("invalid e-graph string ID {val}"))?;
                let sid = self.intern_str(s);
                Ok((self.intern_node(CheckedOp::StrLit(sid), &[]), NodeOrigin::Value))
            }
            Sort::I64Vec => {
                let slice = self
                    .egraph
                    .i64_vecs
                    .get(val as usize)
                    .ok_or_else(|| format!("invalid e-graph I64Vec ID {val}"))?;
                Ok((self.lower_i64_vec(slice), NodeOrigin::Value))
            }
            Sort::TermVec => {
                let tv_id = val as u32;
                let orig = &self
                    .egraph
                    .term_vecs
                    .get(tv_id as usize)
                    .ok_or_else(|| format!("invalid e-graph TermVec ID {tv_id}"))?
                    .orig_enodes;
                if orig.is_empty() {
                    Ok((
                        self.intern_node(CheckedOp::VecEmpty, &[]),
                        NodeOrigin::TermVec(tv_id),
                    ))
                } else {
                    let mut kids = Vec::with_capacity(orig.len());
                    for &e in orig {
                        kids.push(self.lower_enode(e)?);
                    }
                    Ok((
                        self.intern_node(CheckedOp::VecOf, &kids),
                        NodeOrigin::TermVec(tv_id),
                    ))
                }
            }
            _ => unreachable!(),
        }
    }

    /// Lowers an immutable `OrigENode` iteratively in postorder into the `CheckedDag` arena.
    pub fn lower_enode(&mut self, start_enode: u32) -> Result<usize, String> {
        if let Some(&id) = self.enode_to_node.get(&start_enode) {
            return Ok(id);
        }
        let mut stack: Vec<(u32, bool)> = vec![(start_enode, false)];
        while let Some((enode_id, ready)) = stack.pop() {
            if self.enode_to_node.contains_key(&enode_id) {
                continue;
            }
            let node = self
                .egraph
                .orig_enodes
                .get(enode_id as usize)
                .ok_or_else(|| format!("invalid OrigENode ID {enode_id}"))?;
            let sig = node.ctor.sig();
            let skip_prim = node.ctor.has_embedded_prim();
            if !ready {
                stack.push((enode_id, true));
                for (i, &arg_sort) in sig.args.iter().enumerate().rev() {
                    if skip_prim && i == 1 {
                        continue;
                    }
                    let v = node.orig_args.vals[i];
                    if arg_sort.is_eq_sort() {
                        let child_e = v as u32;
                        if !self.enode_to_node.contains_key(&child_e) {
                            stack.push((child_e, false));
                        }
                    } else if arg_sort == Sort::TermVec {
                        let orig = &self
                            .egraph
                            .term_vecs
                            .get(v as usize)
                            .ok_or_else(|| format!("invalid TermVec ID {v}"))?
                            .orig_enodes;
                        for &elem_e in orig.iter().rev() {
                            if !self.enode_to_node.contains_key(&elem_e) {
                                stack.push((elem_e, false));
                            }
                        }
                    }
                }
                continue;
            }

            let prim_str: Option<&str> = if skip_prim {
                let sid = node.orig_args.vals[1] as usize;
                let s = self
                    .egraph
                    .strings
                    .get(sid)
                    .ok_or_else(|| format!("invalid prim string ID {sid} on {enode_id}"))?;
                Some(s.as_str())
            } else {
                None
            };
            let op = node.ctor.to_checked_op_with_prim(prim_str).ok_or_else(|| {
                format!(
                    "cannot lower non-checked constructor {} (prim {:?}) into CheckedDag",
                    sig.name, prim_str
                )
            })?;
            let mut children = Vec::with_capacity(sig.args.len());
            for (i, &arg_sort) in sig.args.iter().enumerate() {
                if skip_prim && i == 1 {
                    continue;
                }
                let v = node.orig_args.vals[i];
                let child_id = if arg_sort.is_eq_sort() {
                    self.enode_to_node[&(v as u32)]
                } else {
                    self.lower_val(arg_sort, v)?.0
                };
                children.push(child_id);
            }
            let id = self.intern_node(op, &children);
            self.enode_to_node.insert(enode_id, id);
            self.node_to_enode.entry(id).or_insert(enode_id);
        }
        Ok(self.enode_to_node[&start_enode])
    }

    /// Checks whether concrete e-node `e` has constructor `ctor` AND (for prim-bearing ctors)
    /// matches `op`.
    fn enode_matches_synth(&self, e: u32, ctor: CtorId, op: CheckedOp) -> bool {
        let Some(node) = self.egraph.orig_enodes.get(e as usize) else {
            return false;
        };
        if node.ctor != ctor {
            return false;
        }
        if !ctor.has_embedded_prim() {
            return true;
        }
        let sid = node.orig_args.vals[1] as usize;
        let Some(prim_str) = self.egraph.strings.get(sid) else {
            return false;
        };
        ctor.to_checked_op_with_prim(Some(prim_str.as_str())) == Some(op)
    }

    /// Checks whether concrete e-node `e` has constructor `ctor` / `op` AND every non-primitive
    /// child of `e` is in the same canonical e-graph class/value as the corresponding child of
    /// `SynthCtor` (preventing false componentwise `Cong` between commuted or reassociated
    /// constructors such as `mul(a, b)` and `mul(b, a)` in the same e-class).
    fn enode_children_match_synth(
        &self,
        e: u32,
        ctor: CtorId,
        op: CheckedOp,
        child_nodes: &[usize],
        child_origins: &[NodeOrigin],
    ) -> bool {
        if !self.enode_matches_synth(e, ctor, op) {
            return false;
        }
        let Some(node) = self.egraph.orig_enodes.get(e as usize) else {
            return false;
        };
        let sig = ctor.sig();
        let skip_prim = ctor.has_embedded_prim();
        let mut child_i = 0usize;
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            if skip_prim && i == 1 {
                continue;
            }
            if child_i >= child_nodes.len() || child_i >= child_origins.len() {
                return false;
            }
            let Some(a_val) =
                self.origin_canon_val(arg_sort, child_nodes[child_i], &child_origins[child_i])
            else {
                return false;
            };
            let b_val = if let Some(si) = arg_sort.eq_sort_index() {
                let Some(ch_orig) = self
                    .egraph
                    .orig_enodes
                    .get(node.orig_args.vals[i] as usize)
                else {
                    return false;
                };
                self.egraph.uf[si].find_const(ch_orig.init_class) as Val
            } else {
                self.egraph
                    .canonical_val_const(arg_sort, node.orig_args.vals[i])
            };
            if a_val != b_val {
                return false;
            }
            child_i += 1;
        }
        child_i == child_nodes.len()
    }

    /// Checks whether two `SynthCtor` origins of the same `(ctor, op)` agree on every child's
    /// canonical e-graph class/value (so componentwise `Cong` never bridges commuted/reassociated
    /// siblings across distinct e-classes).
    fn synth_children_match(
        &self,
        ctor: CtorId,
        a_kids: &[usize],
        a_origs: &[NodeOrigin],
        b_kids: &[usize],
        b_origs: &[NodeOrigin],
    ) -> bool {
        if a_kids.len() != b_kids.len() || a_origs.len() != b_origs.len() {
            return false;
        }
        let sig = ctor.sig();
        let skip_prim = ctor.has_embedded_prim();
        let mut child_i = 0usize;
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            if skip_prim && i == 1 {
                continue;
            }
            if child_i >= a_kids.len() {
                return false;
            }
            let (Some(av), Some(bv)) = (
                self.origin_canon_val(arg_sort, a_kids[child_i], &a_origs[child_i]),
                self.origin_canon_val(arg_sort, b_kids[child_i], &b_origs[child_i]),
            ) else {
                return false;
            };
            if av != bv {
                return false;
            }
            child_i += 1;
        }
        child_i == a_kids.len()
    }

    /// Resolves a `NodeOrigin` + lowered `CheckedDag` node to its canonical e-graph `Val` so
    /// congruent-hit synthesized constructors can find their matching concrete `OrigENode` in
    /// `egraph.ctors[ctor].key_to_row`.
    fn origin_canon_val(&self, sort: Sort, node: usize, origin: &NodeOrigin) -> Option<Val> {
        match origin {
            NodeOrigin::ENode(e) => {
                let orig = self.egraph.orig_enodes.get(*e as usize)?;
                let idx = sort.eq_sort_index()?;
                Some(self.egraph.uf[idx].find_const(orig.init_class) as Val)
            }
            NodeOrigin::TermVec(tv) => {
                if sort != Sort::TermVec {
                    return None;
                }
                Some(self.egraph.term_vec_uf.find_const(*tv) as Val)
            }
            NodeOrigin::Value => match (sort, self.ops[node]) {
                (Sort::I64, CheckedOp::IntLit(v)) => Some(v as Val),
                (Sort::F64, CheckedOp::FloatLit(b)) => Some(b),
                (Sort::Str, CheckedOp::StrLit(sid)) => {
                    let lo = self.str_indptr[sid as usize];
                    let hi = self.str_indptr[sid as usize + 1];
                    let s = std::str::from_utf8(&self.str_bytes[lo..hi]).ok()?;
                    self.egraph.str_index.get(s).map(|&id| id as Val)
                }
                (Sort::I64Vec, CheckedOp::VecEmpty) => {
                    self.egraph.i64_vec_index.get(&Vec::new()).map(|&id| id as Val)
                }
                (Sort::I64Vec, CheckedOp::VecOf) => {
                    let mut vals = Vec::new();
                    for &k in self.dag_children(node) {
                        match self.ops[k] {
                            CheckedOp::IntLit(v) => vals.push(v),
                            _ => return None,
                        }
                    }
                    self.egraph.i64_vec_index.get(&vals).map(|&id| id as Val)
                }
                _ => None,
            },
            NodeOrigin::SynthCtor {
                ctor,
                op,
                child_nodes,
                child_origins,
            } => {
                let e_hit = self.find_enode_for_synth(*ctor, *op, child_nodes, child_origins)?;
                let idx = sort.eq_sort_index()?;
                Some(
                    self.egraph.uf[idx]
                        .find_const(self.egraph.orig_enodes[e_hit as usize].init_class)
                        as Val,
                )
            }
            NodeOrigin::SynthTermVec {
                elem_nodes,
                elem_origins,
            } => {
                if sort != Sort::TermVec {
                    return None;
                }
                let mut canon_classes = Vec::with_capacity(elem_nodes.len());
                for (&n, o) in elem_nodes.iter().zip(elem_origins.iter()) {
                    canon_classes.push(self.origin_canon_val(Sort::Term, n, o)? as u32);
                }
                self.egraph
                    .term_vec_index
                    .get(&canon_classes)
                    .map(|&id| self.egraph.term_vec_uf.find_const(id) as Val)
            }
        }
    }

    /// Looks up the concrete `OrigENode` in `egraph.ctors[ctor]` congruent to a synthesized
    /// constructor `SynthCtor { ctor, op, child_nodes, child_origins }`.
    fn find_enode_for_synth(
        &self,
        ctor: CtorId,
        op: CheckedOp,
        child_nodes: &[usize],
        child_origins: &[NodeOrigin],
    ) -> Option<u32> {
        let sig = ctor.sig();
        let skip_prim = ctor.has_embedded_prim();
        let prim_val = if skip_prim {
            let (_, prim_opt) = CtorId::from_checked_op(op)?;
            let prim_str = prim_opt?;
            Some(*self.egraph.str_index.get(prim_str)? as Val)
        } else {
            None
        };
        let mut vals = [0u64; MAX_ARITY];
        let mut child_i = 0usize;
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            if skip_prim && i == 1 {
                vals[i] = prim_val?;
                continue;
            }
            if child_i >= child_nodes.len() || child_i >= child_origins.len() {
                return None;
            }
            vals[i] =
                self.origin_canon_val(arg_sort, child_nodes[child_i], &child_origins[child_i])?;
            child_i += 1;
        }
        let key = TupleKey::from_slice(&vals[..sig.args.len()]);
        let tbl = &self.egraph.ctors[ctor as usize];
        let &row_idx = tbl.key_to_row.get(&key)?;
        let e_hit = tbl.rows[row_idx].witness_id;
        if self.enode_matches_synth(e_hit, ctor, op) {
            Some(e_hit)
        } else {
            None
        }
    }

    /// Finds `e_hit` congruent to `SynthCtor` inside `target_enode`'s canonical e-class.
    fn find_enode_for_synth_in_class(
        &self,
        ctor: CtorId,
        op: CheckedOp,
        child_nodes: &[usize],
        child_origins: &[NodeOrigin],
        target_enode: u32,
    ) -> Option<u32> {
        let e_hit = self.find_enode_for_synth(ctor, op, child_nodes, child_origins)?;
        let sort_idx = ctor.sig().ret.eq_sort_index()?;
        let hit_orig = self.egraph.orig_enodes.get(e_hit as usize)?;
        let target_orig = self.egraph.orig_enodes.get(target_enode as usize)?;
        if hit_orig.ctor.sig().ret != target_orig.ctor.sig().ret {
            return None;
        }
        if self.egraph.uf[sort_idx].find_const(hit_orig.init_class)
            == self.egraph.uf[sort_idx].find_const(target_orig.init_class)
        {
            Some(e_hit)
        } else {
            None
        }
    }

    /// Emits `CertStep::Rule(row_id, Dir::Fwd)` for one `rs_unsigned_nonneg` row by binding the
    /// head pattern to `head_node`, matching each `Guard::Fact` to its supplied `(kind, step,
    /// concl_args)` premise, and propagating downward through `Pat::Op` children.
    fn bind_unsigned_nonneg_row(
        &mut self,
        row_id: usize,
        head_node: usize,
        premises: &[(u16, usize, Vec<usize>)],
    ) -> Result<usize, String> {
        let table = &self.compiled.table;
        let base = table.pat_rows[row_id];
        let np = table.pat_rows[row_id + 1] - base;
        let head_slice = &table.head_args[table.head_indptr[row_id]..table.head_indptr[row_id + 1]];
        if head_slice.len() != 1 {
            return Err(format!("unsigned_nonneg row {row_id} unexpected head arity"));
        }
        let mut bound: Vec<Option<usize>> = vec![None; np];
        bound[head_slice[0]] = Some(head_node);

        let propagate_ops = |emitter: &CertEmitter<'_>, bound: &mut [Option<usize>]| -> Result<(), String> {
            let mut changed = true;
            while changed {
                changed = false;
                for p in 0..np {
                    let Some(node_id) = bound[p] else {
                        continue;
                    };
                    let g = base + p;
                    if let Pat::Op(_) = table.pats[g] {
                        let pat_kids = &table.pat_children[table.pat_indptr[g]..table.pat_indptr[g + 1]];
                        let dag_kids = emitter.dag_children(node_id);
                        if pat_kids.len() != dag_kids.len() {
                            return Err(format!(
                                "unsigned_nonneg row {row_id} pat {p} child arity mismatch"
                            ));
                        }
                        for (&kp, &kd) in pat_kids.iter().zip(dag_kids.iter()) {
                            match bound[kp] {
                                Some(prev) if prev != kd => {
                                    return Err(format!(
                                        "unsigned_nonneg row {row_id} pat {kp} binding conflict"
                                    ));
                                }
                                None => {
                                    bound[kp] = Some(kd);
                                    changed = true;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        propagate_ops(self, &mut bound)?;

        let guard_lo = table.guard_rows[row_id];
        let guard_hi = table.guard_rows[row_id + 1];
        let mut guard_steps: Vec<Option<usize>> = vec![None; guard_hi - guard_lo];

        // Match fact guards iteratively:
        // - Once every pattern arg of a guard is bound, any supplied premise with identical
        //   `(kind, bound_args)` discharges it (permitting one proved step to discharge repeated
        //   guards in `mul(x, x)`, `add(x, x)`, or `select(c, x, x)`).
        // - While some pattern args remain unbound (e.g. `Slot(t, i)` binding `t`), match when all
        //   compatible premises agree on one concrete argument tuple.
        let mut progress = true;
        while progress {
            progress = false;
            for (g_off, g_idx) in (guard_lo..guard_hi).enumerate() {
                if guard_steps[g_off].is_some() {
                    continue;
                }
                let Guard::Fact(kind) = table.guards[g_idx] else {
                    return Err(format!(
                        "unsigned_nonneg row {row_id} unexpected non-fact guard"
                    ));
                };
                let gargs =
                    &table.guard_args[table.guard_indptr[g_idx]..table.guard_indptr[g_idx + 1]];
                let all_bound = gargs.iter().all(|&gp| bound[gp].is_some());
                let matching: Vec<usize> = premises
                    .iter()
                    .enumerate()
                    .filter(|&(_, (pk, _, pargs))| {
                        *pk == kind
                            && pargs.len() == gargs.len()
                            && gargs
                                .iter()
                                .zip(pargs.iter())
                                .all(|(&gp, &pn)| bound[gp].is_none_or(|b| b == pn))
                    })
                    .map(|(pi, _)| pi)
                    .collect();
                let chosen = if all_bound {
                    matching.first().copied()
                } else if !matching.is_empty()
                    && matching
                        .iter()
                        .all(|&pi| premises[pi].2 == premises[matching[0]].2)
                {
                    Some(matching[0])
                } else {
                    None
                };
                if let Some(pi) = chosen {
                    guard_steps[g_off] = Some(premises[pi].1);
                    for (&gp, &pn) in gargs.iter().zip(premises[pi].2.iter()) {
                        bound[gp] = Some(pn);
                    }
                    propagate_ops(self, &mut bound)?;
                    progress = true;
                }
            }
        }

        let mut step_args = Vec::with_capacity(np + guard_steps.len());
        for (p, b) in bound.into_iter().enumerate() {
            let n = b.ok_or_else(|| {
                format!("unsigned_nonneg row {row_id} left pattern {p} unbound")
            })?;
            step_args.push(n);
        }
        for (g_off, gs) in guard_steps.into_iter().enumerate() {
            let s = gs.ok_or_else(|| {
                format!("unsigned_nonneg row {row_id} left guard {g_off} unmatched")
            })?;
            step_args.push(s);
        }
        Ok(self.push_step(CertStep::Rule(row_id, Dir::Fwd), &step_args, None))
    }

    fn resolve_enode_for_node(&self, node: usize, orig: Option<&NodeOrigin>) -> Option<u32> {
        match orig {
            Some(NodeOrigin::ENode(e)) => Some(*e),
            Some(NodeOrigin::SynthCtor {
                ctor,
                op,
                child_nodes,
                child_origins,
            }) => self
                .find_enode_for_synth(*ctor, *op, child_nodes, child_origins)
                .or_else(|| self.node_to_enode.get(&node).copied()),
            _ => self.node_to_enode.get(&node).copied(),
        }
    }

    fn child_origin_for(
        &self,
        orig: Option<&NodeOrigin>,
        child_idx: usize,
    ) -> Option<NodeOrigin> {
        match orig {
            Some(NodeOrigin::ENode(e)) => {
                let en = self.egraph.orig_enodes.get(*e as usize)?;
                let sig = en.ctor.sig();
                let skip_prim = en.ctor.has_embedded_prim();
                let mut k = 0usize;
                for (i, &arg_sort) in sig.args.iter().enumerate() {
                    if skip_prim && i == 1 {
                        continue;
                    }
                    if k == child_idx {
                        let v = en.orig_args.vals[i];
                        return Some(if arg_sort.is_eq_sort() {
                            NodeOrigin::ENode(v as u32)
                        } else if arg_sort == Sort::TermVec {
                            NodeOrigin::TermVec(v as u32)
                        } else {
                            NodeOrigin::Value
                        });
                    }
                    k += 1;
                }
                None
            }
            Some(NodeOrigin::SynthCtor { child_origins, .. }) => child_origins.get(child_idx).cloned(),
            _ => None,
        }
    }

    fn resolve_node_canon_class(&self, node: usize, orig: Option<&NodeOrigin>) -> Option<u32> {
        let e = self
            .resolve_enode_for_node(node, orig)
            .or_else(|| self.extracted_node_origin.get(&node).map(|&(e, _)| e))?;
        Some(self.egraph.uf[0].find_const(self.egraph.orig_enodes[e as usize].init_class))
    }

    /// Proves `w_node` (lowered from `e_w`) equal to `node` (with optional `orig`, falling back to
    /// `extracted_node_origin` for freshly synthesized extracted DAG nodes).
    fn prove_enode_to_node(
        &mut self,
        e_w: u32,
        w_node: usize,
        node: usize,
        orig: Option<&NodeOrigin>,
    ) -> Result<Option<usize>, String> {
        if w_node == node {
            return Ok(Some(self.emit_refl(node)));
        }
        if let Some(e) = self.resolve_enode_for_node(node, orig) {
            let eq_s = self.prove_origins_equal(
                w_node,
                &NodeOrigin::ENode(e_w),
                node,
                orig.unwrap_or(&NodeOrigin::ENode(e)),
            )?;
            return Ok(Some(eq_s));
        }
        if let Some(&(e_chosen, s_chosen_to_node)) = self.extracted_node_origin.get(&node) {
            let s_w_to_chosen = self.prove_enodes_equal(e_w, e_chosen)?;
            let chosen_node = self.lower_enode(e_chosen)?;
            let eq_s = if chosen_node == node {
                s_w_to_chosen
            } else {
                self.emit_trans(s_w_to_chosen, s_chosen_to_node)
            };
            return Ok(Some(eq_s));
        }
        Ok(None)
    }

    fn emit_dtype_witness_matching<T>(
        &mut self,
        node: usize,
        orig: Option<&NodeOrigin>,
        matcher: impl Fn(&str) -> Option<T>,
    ) -> Result<Option<(usize, usize, T)>, String> {
        let Some(canon) = self.resolve_node_canon_class(node, orig) else {
            return Ok(None);
        };
        let Some((out_val, wid)) = self
            .egraph
            .lookup_func_with_witness(FuncId::Dtype, &[canon as Val])
        else {
            return Ok(None);
        };
        let Some(dt_str) = self.egraph.strings.get(out_val as usize) else {
            return Ok(None);
        };
        let Some(payload) = matcher(dt_str.as_str()) else {
            return Ok(None);
        };
        let e_w = self.egraph.fact_witnesses[wid as usize].orig_args.vals[0] as u32;
        let mut dt_step = self.emit_fact_witness(wid)?;
        let w_node = self.lower_enode(e_w)?;
        let orig_out = self.egraph.fact_witnesses[wid as usize]
            .orig_out
            .ok_or("dtype witness missing output string")?;
        let dt_node = self.lower_val(Sort::Str, orig_out)?.0;
        if w_node != node {
            let Some(eq_s) = self.prove_enode_to_node(e_w, w_node, node, orig)? else {
                return Ok(None);
            };
            if !matches!(
                self.step_levels[eq_s],
                Some(Level::Exact | Level::Reorders | Level::Bounded)
            ) {
                return Ok(None);
            }
            let refl_dt = self.emit_refl(dt_node);
            dt_step = self.push_step(CertStep::FactCong(dt_step), &[eq_s, refl_dt], None);
        }
        Ok(Some((dt_step, dt_node, payload)))
    }

    fn try_no_neg_zero_from_positive(
        &mut self,
        node: usize,
        orig: Option<&NodeOrigin>,
    ) -> Result<Option<usize>, String> {
        let Some(pos_row) = self.compiled.unsigned_nonneg_rows.from_positive else {
            return Ok(None);
        };
        let Some(canon) = self.resolve_node_canon_class(node, orig) else {
            return Ok(None);
        };
        let pos_tbl = &self.egraph.rels[RelId::Positive as usize];
        let key = TupleKey::from_slice(&[canon as Val]);
        let Some(&row_idx) = pos_tbl.key_to_row.get(&key) else {
            return Ok(None);
        };
        let row = &pos_tbl.rows[row_idx];
        if !row.alive {
            return Ok(None);
        }
        let wid = row.witness_id;
        let e_w = self.egraph.fact_witnesses[wid as usize].orig_args.vals[0] as u32;
        let mut pos_step = self.emit_fact_witness(wid)?;
        let w_node = self.lower_enode(e_w)?;
        let mut exact_ok = w_node == node;
        if !exact_ok
            && let Some(eq_s) = self.prove_enode_to_node(e_w, w_node, node, orig)?
            && self.step_levels[eq_s] == Some(Level::Exact)
        {
            pos_step = self.push_step(CertStep::FactCong(pos_step), &[eq_s], None);
            exact_ok = true;
        }
        if !exact_ok {
            return Ok(None);
        }
        let step = self.bind_unsigned_nonneg_row(
            pos_row,
            node,
            &[(rel_fact_kind(RelId::Positive), pos_step, vec![node])],
        )?;
        Ok(Some(step))
    }

    fn try_no_neg_zero_exp(
        &mut self,
        node: usize,
        orig: Option<&NodeOrigin>,
        prim: UnaryPrim,
    ) -> Result<Option<usize>, String> {
        let unn = &self.compiled.unsigned_nonneg_rows;
        let Some((dt_step, dt_node, rule_row)) = self.emit_dtype_witness_matching(node, orig, |dt| {
            match prim {
                UnaryPrim::Exp => unn.exp_by_dtype.get(dt).copied(),
                UnaryPrim::Exp2 => unn.exp2_by_dtype.get(dt).copied(),
                _ => None,
            }
        })?
        else {
            return Ok(None);
        };
        let step = self.bind_unsigned_nonneg_row(
            rule_row,
            node,
            &[(func_fact_kind(FuncId::Dtype), dt_step, vec![node, dt_node])],
        )?;
        Ok(Some(step))
    }

    fn try_no_neg_zero_convert_bool(
        &mut self,
        node: usize,
        orig: Option<&NodeOrigin>,
        src_node: usize,
        src_orig: Option<&NodeOrigin>,
    ) -> Result<Option<usize>, String> {
        let unn = &self.compiled.unsigned_nonneg_rows;
        let Some((y_dt_step, y_dt_node, rule_row)) =
            self.emit_dtype_witness_matching(node, orig, |dt| {
                unn.convert_bool_by_dtype.get(dt).copied()
            })?
        else {
            return Ok(None);
        };
        let Some((x_dt_step, x_dt_node, ())) =
            self.emit_dtype_witness_matching(src_node, src_orig, |dt| (dt == "bool").then_some(()))?
        else {
            return Ok(None);
        };
        let dt_kind = func_fact_kind(FuncId::Dtype);
        let step = self.bind_unsigned_nonneg_row(
            rule_row,
            node,
            &[
                (dt_kind, x_dt_step, vec![src_node, x_dt_node]),
                (dt_kind, y_dt_step, vec![node, y_dt_node]),
            ],
        )?;
        Ok(Some(step))
    }

    /// Synthesizes a Lean-checked `RelId::UnsignedNonneg` proof step directly on concrete
    /// `CheckedDag` node `start_node` using an explicit heap-allocated postorder worklist
    /// (`O(1)` Rust call-stack depth; never conflates across `Reorders` e-classes).
    fn ensure_no_neg_zero(
        &mut self,
        start_node: usize,
        start_orig: Option<&NodeOrigin>,
    ) -> Result<Option<usize>, String> {
        if let Some(&step) = self.no_neg_zero_proved.get(&start_node) {
            return Ok(Some(step));
        }

        enum Frame {
            Visit {
                node: usize,
                orig: Option<NodeOrigin>,
            },
            FinishUnary {
                node: usize,
                rule_row: usize,
                child: usize,
            },
            FinishBinary {
                node: usize,
                rule_row: usize,
                child_a: usize,
                child_b: usize,
            },
            FinishState {
                node: usize,
                side_idx: usize,
                slot_kid: usize,
                candidates: Vec<(u32, u32, u32, usize, u32, usize)>,
            },
        }

        let unn_kind = rel_fact_kind(RelId::UnsignedNonneg);
        let mut active: HashSet<usize> = HashSet::new();
        let mut failed: HashSet<usize> = HashSet::new();
        let mut stack: Vec<Frame> = vec![Frame::Visit {
            node: start_node,
            orig: start_orig.cloned(),
        }];

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Visit { node, orig } => {
                    if self.no_neg_zero_proved.contains_key(&node)
                        || failed.contains(&node)
                        || !active.insert(node)
                    {
                        continue;
                    }
                    if let Some(step) = self.try_no_neg_zero_from_positive(node, orig.as_ref())? {
                        self.no_neg_zero_proved.insert(node, step);
                        active.remove(&node);
                        continue;
                    }
                    let op = self.ops[node];
                    match op {
                        CheckedOp::TermUnary(prim @ (UnaryPrim::Exp | UnaryPrim::Exp2)) => {
                            if let Some(step) =
                                self.try_no_neg_zero_exp(node, orig.as_ref(), prim)?
                            {
                                self.no_neg_zero_proved.insert(node, step);
                            } else {
                                failed.insert(node);
                            }
                            active.remove(&node);
                        }
                        CheckedOp::TermConvert => {
                            let src_node = self.dag_children(node)[0];
                            let src_orig = self.child_origin_for(orig.as_ref(), 0);
                            if let Some(step) = self.try_no_neg_zero_convert_bool(
                                node,
                                orig.as_ref(),
                                src_node,
                                src_orig.as_ref(),
                            )? {
                                self.no_neg_zero_proved.insert(node, step);
                            } else {
                                failed.insert(node);
                            }
                            active.remove(&node);
                        }
                        CheckedOp::TermReduce(ReducePrim::Sum) => {
                            let Some(rule_row) = self.compiled.unsigned_nonneg_rows.reduce_sum
                            else {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            };
                            let child = self.dag_children(node)[0];
                            let child_orig = self.child_origin_for(orig.as_ref(), 0);
                            stack.push(Frame::FinishUnary {
                                node,
                                rule_row,
                                child,
                            });
                            stack.push(Frame::Visit {
                                node: child,
                                orig: child_orig,
                            });
                        }
                        CheckedOp::TermShaped(prim) => {
                            let Some(rule_row) = self.compiled.unsigned_nonneg_rows.shaped(prim)
                            else {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            };
                            let child = self.dag_children(node)[0];
                            let child_orig = self.child_origin_for(orig.as_ref(), 0);
                            stack.push(Frame::FinishUnary {
                                node,
                                rule_row,
                                child,
                            });
                            stack.push(Frame::Visit {
                                node: child,
                                orig: child_orig,
                            });
                        }
                        CheckedOp::TermFinished => {
                            let Some(rule_row) = self.compiled.unsigned_nonneg_rows.finished
                            else {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            };
                            let child = self.dag_children(node)[0];
                            let child_orig = self.child_origin_for(orig.as_ref(), 0);
                            stack.push(Frame::FinishUnary {
                                node,
                                rule_row,
                                child,
                            });
                            stack.push(Frame::Visit {
                                node: child,
                                orig: child_orig,
                            });
                        }
                        CheckedOp::TermBinary(prim @ (BinaryPrim::Add | BinaryPrim::Mul)) => {
                            let rule_row = match prim {
                                BinaryPrim::Add => self.compiled.unsigned_nonneg_rows.add,
                                BinaryPrim::Mul => self.compiled.unsigned_nonneg_rows.mul,
                                _ => None,
                            };
                            let Some(rule_row) = rule_row else {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            };
                            let kids: Vec<usize> = self.dag_children(node).to_vec();
                            let orig_a = self.child_origin_for(orig.as_ref(), 0);
                            let orig_b = self.child_origin_for(orig.as_ref(), 1);
                            stack.push(Frame::FinishBinary {
                                node,
                                rule_row,
                                child_a: kids[0],
                                child_b: kids[1],
                            });
                            stack.push(Frame::Visit {
                                node: kids[1],
                                orig: orig_b,
                            });
                            stack.push(Frame::Visit {
                                node: kids[0],
                                orig: orig_a,
                            });
                        }
                        CheckedOp::TermSelect => {
                            let Some(rule_row) = self.compiled.unsigned_nonneg_rows.select else {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            };
                            let kids: Vec<usize> = self.dag_children(node).to_vec();
                            let orig_a = self.child_origin_for(orig.as_ref(), 1);
                            let orig_b = self.child_origin_for(orig.as_ref(), 2);
                            stack.push(Frame::FinishBinary {
                                node,
                                rule_row,
                                child_a: kids[1],
                                child_b: kids[2],
                            });
                            stack.push(Frame::Visit {
                                node: kids[2],
                                orig: orig_b,
                            });
                            stack.push(Frame::Visit {
                                node: kids[1],
                                orig: orig_a,
                            });
                        }
                        CheckedOp::TermState => {
                            let kids: Vec<usize> = self.dag_children(node).to_vec();
                            if kids.len() != 2 {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            }
                            let (CheckedOp::IntLit(slot_val), CheckedOp::IntLit(side_val)) =
                                (self.ops[kids[0]], self.ops[kids[1]])
                            else {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            };
                            if side_val != 0 && side_val != 1 {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            }
                            let slot_rows: Vec<(u32, u32)> = self.egraph.funcs[FuncId::Slot as usize]
                                .rows
                                .iter()
                                .filter(|r| r.alive && r.out == slot_val as Val)
                                .map(|r| {
                                    let wid = r.witness_id;
                                    let t_e =
                                        self.egraph.fact_witnesses[wid as usize].orig_args.vals[0]
                                            as u32;
                                    (wid, t_e)
                                })
                                .collect();
                            let mut candidates = Vec::new();
                            for (slot_fw, t_e) in slot_rows {
                                let t_orig = &self.egraph.orig_enodes[t_e as usize];
                                if t_orig.ctor != CtorId::TermReduce {
                                    continue;
                                }
                                let prim_sid = t_orig.orig_args.vals[1] as usize;
                                if self.egraph.strings.get(prim_sid).map(String::as_str)
                                    != Some("sum")
                                {
                                    continue;
                                }
                                let x_e = t_orig.orig_args.vals[0] as u32;
                                // `Summed` is pinned: require exact witness on `t_e`.
                                let Some(summed_fw) = self.egraph.rels[RelId::Summed as usize]
                                    .rows
                                    .iter()
                                    .find(|r| {
                                        r.alive
                                            && self.egraph.fact_witnesses[r.witness_id as usize]
                                                .orig_args
                                                .vals[0]
                                                as u32
                                                == t_e
                                    })
                                    .map(|r| r.witness_id)
                                else {
                                    continue;
                                };
                                let t_node = self.lower_enode(t_e)?;
                                let x_node = self.lower_enode(x_e)?;
                                candidates.push((slot_fw, t_e, summed_fw, t_node, x_e, x_node));
                            }
                            if candidates.is_empty() {
                                failed.insert(node);
                                active.remove(&node);
                                continue;
                            }
                            let visit_x: Vec<(usize, u32)> = candidates
                                .iter()
                                .map(|&(_, _, _, _, x_e, x_node)| (x_node, x_e))
                                .collect();
                            stack.push(Frame::FinishState {
                                node,
                                side_idx: side_val as usize,
                                slot_kid: kids[0],
                                candidates,
                            });
                            for (x_node, x_e) in visit_x.into_iter().rev() {
                                stack.push(Frame::Visit {
                                    node: x_node,
                                    orig: Some(NodeOrigin::ENode(x_e)),
                                });
                            }
                        }
                        _ => {
                            failed.insert(node);
                            active.remove(&node);
                        }
                    }
                }
                Frame::FinishUnary {
                    node,
                    rule_row,
                    child,
                } => {
                    active.remove(&node);
                    if let Some(&c_step) = self.no_neg_zero_proved.get(&child) {
                        let step = self.bind_unsigned_nonneg_row(
                            rule_row,
                            node,
                            &[(unn_kind, c_step, vec![child])],
                        )?;
                        self.no_neg_zero_proved.insert(node, step);
                    } else {
                        failed.insert(node);
                    }
                }
                Frame::FinishBinary {
                    node,
                    rule_row,
                    child_a,
                    child_b,
                } => {
                    active.remove(&node);
                    if let (Some(&sa), Some(&sb)) = (
                        self.no_neg_zero_proved.get(&child_a),
                        self.no_neg_zero_proved.get(&child_b),
                    ) {
                        let step = self.bind_unsigned_nonneg_row(
                            rule_row,
                            node,
                            &[
                                (unn_kind, sa, vec![child_a]),
                                (unn_kind, sb, vec![child_b]),
                            ],
                        )?;
                        self.no_neg_zero_proved.insert(node, step);
                    } else {
                        failed.insert(node);
                    }
                }
                Frame::FinishState {
                    node,
                    side_idx,
                    slot_kid,
                    candidates,
                } => {
                    active.remove(&node);
                    let mut proved_step = None;
                    for (slot_fw, t_e, summed_fw, t_node, x_e, x_node) in candidates {
                        let Some(&x_step) = self.no_neg_zero_proved.get(&x_node) else {
                            continue;
                        };
                        // Path A: plain local walked sum (`local_of(t)`).
                        if let (Some(rule_row), Some(local_fw)) = (
                            self.compiled.unsigned_nonneg_rows.state_local[side_idx],
                            self.egraph.rels[RelId::LocalOf as usize]
                                .rows
                                .iter()
                                .find(|r| {
                                    r.alive
                                        && self.egraph.fact_witnesses[r.witness_id as usize]
                                            .orig_args
                                            .vals[0]
                                            as u32
                                            == t_e
                                })
                                .map(|r| r.witness_id),
                        ) {
                            let slot_step = self.emit_fact_witness(slot_fw)?;
                            let summed_step = self.emit_fact_witness(summed_fw)?;
                            let local_step = self.emit_fact_witness(local_fw)?;
                            proved_step = Some(self.bind_unsigned_nonneg_row(
                                rule_row,
                                node,
                                &[
                                    (unn_kind, x_step, vec![x_node]),
                                    (rel_fact_kind(RelId::Summed), summed_step, vec![t_node]),
                                    (rel_fact_kind(RelId::LocalOf), local_step, vec![t_node]),
                                    (
                                        func_fact_kind(FuncId::Slot),
                                        slot_step,
                                        vec![t_node, slot_kid],
                                    ),
                                ],
                            )?);
                            break;
                        }
                        // Path B: rescaled/anchored walked sum (`scales(x, k, name, e, sp, at)`).
                        if let Some(rule_row) =
                            self.compiled.unsigned_nonneg_rows.state_scales[side_idx]
                        {
                            let x_canon = self.egraph.uf[0]
                                .find_const(self.egraph.orig_enodes[x_e as usize].init_class);
                            let scales_candidates: Vec<u32> = self.egraph.rels
                                [RelId::Scales as usize]
                                .rows
                                .iter()
                                .filter(|r| r.alive && r.cols.vals[0] == x_canon as Val)
                                .map(|r| r.witness_id)
                                .collect();
                            for scales_fw in scales_candidates {
                                let mut scales_step = self.emit_fact_witness(scales_fw)?;
                                let (_, mut scales_nodes, _) =
                                    self.fact_witness_orig_nodes_and_origins(scales_fw)?;
                                if scales_nodes.len() != 6 {
                                    continue;
                                }
                                if scales_nodes[0] != x_node {
                                    let sx_e = self.egraph.fact_witnesses[scales_fw as usize]
                                        .orig_args
                                        .vals[0]
                                        as u32;
                                    let eq_s = self.prove_enodes_equal(sx_e, x_e)?;
                                    if self.step_levels[eq_s] != Some(Level::Exact) {
                                        continue;
                                    }
                                    let mut fc_args = Vec::with_capacity(6);
                                    fc_args.push(eq_s);
                                    for &sn in &scales_nodes[1..] {
                                        fc_args.push(self.emit_refl(sn));
                                    }
                                    scales_step = self.push_step(
                                        CertStep::FactCong(scales_step),
                                        &fc_args,
                                        None,
                                    );
                                    scales_nodes[0] = x_node;
                                }
                                let slot_step = self.emit_fact_witness(slot_fw)?;
                                let summed_step = self.emit_fact_witness(summed_fw)?;
                                proved_step = Some(self.bind_unsigned_nonneg_row(
                                    rule_row,
                                    node,
                                    &[
                                        (unn_kind, x_step, vec![x_node]),
                                        (rel_fact_kind(RelId::Summed), summed_step, vec![t_node]),
                                        (rel_fact_kind(RelId::Scales), scales_step, scales_nodes),
                                        (
                                            func_fact_kind(FuncId::Slot),
                                            slot_step,
                                            vec![t_node, slot_kid],
                                        ),
                                    ],
                                )?);
                                break;
                            }
                            if proved_step.is_some() {
                                break;
                            }
                        }
                    }
                    if let Some(step) = proved_step {
                        self.no_neg_zero_proved.insert(node, step);
                    } else {
                        failed.insert(node);
                    }
                }
            }
        }
        Ok(self.no_neg_zero_proved.get(&start_node).copied())
    }

    /// Read-only lookup of a `NONZERO_RELS` witness in `canon`'s e-class (preferring one already
    /// anchored at `preferred_node`), returning `(witness_id, orig_enode)`.
    fn find_nonzero_witness_for_class(
        &self,
        canon: u32,
        preferred_node: usize,
    ) -> Option<(u32, u32)> {
        let mut fallback: Option<(u32, u32)> = None;
        for rel in NONZERO_RELS {
            let tbl = &self.egraph.rels[rel as usize];
            for row in &tbl.rows {
                if row.alive && row.cols.vals[0] == canon as Val {
                    let wid = row.witness_id;
                    let orig_e = self.egraph.fact_witnesses[wid as usize].orig_args.vals[0] as u32;
                    if self.enode_to_node.get(&orig_e) == Some(&preferred_node) {
                        return Some((wid, orig_e));
                    }
                    if fallback.is_none() {
                        fallback = Some((wid, orig_e));
                    }
                }
            }
        }
        fallback
    }

    /// Finds a `NONZERO_RELS` witness in `canon`'s e-class (preferring one already anchored at
    /// `preferred_node`), emits its base fact witness on its concrete node `w_node`, and returns
    /// `(fact_step, w_node, e_w)`.
    fn emit_nonzero_witness_for_class(
        &mut self,
        canon: u32,
        preferred_node: usize,
    ) -> Result<Option<(usize, usize, u32)>, String> {
        let Some((witness_id, _)) = self.find_nonzero_witness_for_class(canon, preferred_node)
        else {
            return Ok(None);
        };
        let fact_step = self.emit_fact_witness(witness_id)?;
        let (_, orig_nodes, orig_origins) =
            self.fact_witness_orig_nodes_and_origins(witness_id)?;
        if let (Some(&w_node), Some(NodeOrigin::ENode(e_w))) =
            (orig_nodes.first(), orig_origins.first())
        {
            self.nonzero_proved.insert(w_node);
            return Ok(Some((fact_step, w_node, *e_w)));
        }
        Ok(None)
    }

    fn needed_nonzero_child(op: CheckedOp) -> Option<usize> {
        match op {
            CheckedOp::TermBinary(BinaryPrim::Div) => Some(1),
            CheckedOp::TermBinary(BinaryPrim::Pow) => Some(0),
            CheckedOp::TermUnary(UnaryPrim::Rsqrt | UnaryPrim::IntegerPow) => Some(0),
            _ => None,
        }
    }

    fn emit_cong_step(
        &mut self,
        lhs_node: usize,
        rhs_node: usize,
        child_steps: &[usize],
        lhs_child_origins: &[NodeOrigin],
        rhs_child_origins: Option<&[NodeOrigin]>,
    ) -> Result<usize, String> {
        if lhs_node == rhs_node {
            return Ok(self.emit_refl(lhs_node));
        }
        let op = self.ops[lhs_node];
        let mut level = Level::Exact;
        for &s in child_steps {
            if let Some(l) = self.step_levels[s] {
                level = join_level(level, l);
            }
        }

        let needed_child = Self::needed_nonzero_child(op);
        if let Some(j) = needed_child
            && j < child_steps.len()
            && self.step_levels[child_steps[j]] == Some(Level::Reorders)
        {
            let left_children: Vec<usize> = self.dag_children(lhs_node).to_vec();
            let right_children: Vec<usize> = self.dag_children(rhs_node).to_vec();
            let left_child = left_children[j];
            let right_child = right_children[j];
            if !self.nonzero_proved.contains(&left_child) {
                let lhs_enode = match lhs_child_origins.get(j) {
                    Some(NodeOrigin::ENode(e)) => Some(*e),
                    _ => None,
                };
                let rhs_enode = rhs_child_origins.and_then(|origs| match origs.get(j) {
                    Some(NodeOrigin::ENode(e)) => Some(*e),
                    _ => None,
                });
                if let Some(anchor_e) = lhs_enode.or(rhs_enode) {
                    let canon = self.egraph.uf[0]
                        .find_const(self.egraph.orig_enodes[anchor_e as usize].init_class);
                    if let Some((fact_step, w_node, e_w)) =
                        self.emit_nonzero_witness_for_class(canon, left_child)?
                        && w_node != left_child
                    {
                        let (s_wl, s_wr) = if let Some(e_l) = lhs_enode {
                            let wl = self.prove_enodes_equal(e_w, e_l)?;
                            let wr = self.emit_trans(wl, child_steps[j]);
                            (wl, wr)
                        } else if let Some(e_r) = rhs_enode {
                            let wr = self.prove_enodes_equal(e_w, e_r)?;
                            let rev_j = self.emit_symm(child_steps[j]);
                            let wl = self.emit_trans(wr, rev_j);
                            (wl, wr)
                        } else {
                            unreachable!();
                        };
                        if self.step_levels[s_wl] == Some(Level::Exact) {
                            self.push_step(CertStep::FactCong(fact_step), &[s_wl], None);
                            self.nonzero_proved.insert(left_child);
                        } else if w_node == right_child
                            || self.step_levels[s_wr] == Some(Level::Exact)
                        {
                            if w_node != right_child {
                                self.push_step(CertStep::FactCong(fact_step), &[s_wr], None);
                                self.nonzero_proved.insert(right_child);
                            }
                            let rev_steps: Vec<usize> =
                                child_steps.iter().map(|&s| self.emit_symm(s)).collect();
                            let step_ba = self.push_step(
                                CertStep::Cong(rhs_node, lhs_node),
                                &rev_steps,
                                Some(level),
                            );
                            return Ok(self.emit_symm(step_ba));
                        } else if matches!(
                            self.step_levels[s_wl],
                            Some(Level::Exact | Level::Reorders)
                        ) && matches!(
                            self.step_levels[s_wr],
                            Some(Level::Exact | Level::Reorders)
                        ) {
                            // Bridge through `mid = op(left[..j], w_node, left[j+1..])` so both
                            // `Cong` steps hold `nonzero_at` directly on `w_node` without any
                            // illegal `Reorders` `FactCong`.
                            let mut mid_children = left_children.clone();
                            mid_children[j] = w_node;
                            let mid_node = self.intern_node(op, &mid_children);
                            let mut ma_steps = Vec::with_capacity(left_children.len());
                            let mut mb_steps = Vec::with_capacity(left_children.len());
                            for (k, &lc) in left_children.iter().enumerate() {
                                if k == j {
                                    ma_steps.push(s_wl);
                                    mb_steps.push(s_wr);
                                } else {
                                    ma_steps.push(self.emit_refl(lc));
                                    mb_steps.push(child_steps[k]);
                                }
                            }
                            let step_ma = self.push_step(
                                CertStep::Cong(mid_node, lhs_node),
                                &ma_steps,
                                Some(Level::Reorders),
                            );
                            let step_mb = self.push_step(
                                CertStep::Cong(mid_node, rhs_node),
                                &mb_steps,
                                Some(level),
                            );
                            let step_am = self.emit_symm(step_ma);
                            return Ok(self.emit_trans(step_am, step_mb));
                        }
                    }
                }
            }
            // Fallback when neither side is proven strictly nonzero: if both sides are real
            // `unsigned_nonneg` (`no_neg_zero`, never `-0.0`), synthesize direct `UnsignedNonneg`
            // proofs on both `left_child` and `right_child` for `validate::replay::lifts`.
            if !self.nonzero_proved.contains(&left_child)
                && self
                    .ensure_no_neg_zero(left_child, lhs_child_origins.get(j))?
                    .is_some()
            {
                let _ = self.ensure_no_neg_zero(
                    right_child,
                    rhs_child_origins.and_then(|o| o.get(j)),
                )?;
            }
        }
        Ok(self.push_step(CertStep::Cong(lhs_node, rhs_node), child_steps, Some(level)))
    }

    fn lca_hops(&self, a: u32, b: u32) -> Result<Vec<(u32, u32, u32)>, String> {
        let mut a_ancestors: HashMap<u32, usize> = HashMap::new();
        let mut a_path: Vec<(u32, u32, u32)> = Vec::new();
        let mut cur = a;
        a_ancestors.insert(cur, 0);
        while let Some((parent, edge_id)) = self.egraph.proof_parent[cur as usize] {
            a_path.push((cur, parent, edge_id));
            cur = parent;
            a_ancestors.insert(cur, a_path.len());
        }
        let mut b_path: Vec<(u32, u32, u32)> = Vec::new();
        let mut cur_b = b;
        let lca_a_len = loop {
            if let Some(&prefix_len) = a_ancestors.get(&cur_b) {
                break prefix_len;
            }
            let Some((parent, edge_id)) = self.egraph.proof_parent[cur_b as usize] else {
                return Err(format!("enodes {a} and {b} are disconnected in proof forest"));
            };
            b_path.push((cur_b, parent, edge_id));
            cur_b = parent;
        };

        let mut hops: Vec<(u32, u32, u32)> = Vec::with_capacity(lca_a_len + b_path.len());
        for &(u, v, eid) in &a_path[..lca_a_len] {
            hops.push((u, v, eid));
        }
        for &(u, v, eid) in b_path.iter().rev() {
            hops.push((v, u, eid));
        }
        Ok(hops)
    }

    /// Iteratively collects all uncached concrete `(ea, eb)` `OrigENode` pairs needed to prove
    /// two lowered `NodeOrigin` trees equal, without recursing on AST depth.
    fn collect_origin_eq_pairs(
        &self,
        start_a: &NodeOrigin,
        start_b: &NodeOrigin,
        out_eqs: &mut Vec<(u32, u32)>,
    ) {
        enum Pair<'b> {
            Borrowed(&'b NodeOrigin, &'b NodeOrigin),
            Owned(NodeOrigin, NodeOrigin),
        }
        let mut stack = vec![Pair::Borrowed(start_a, start_b)];
        while let Some(pair) = stack.pop() {
            let (a_ref, b_ref): (&NodeOrigin, &NodeOrigin) = match &pair {
                Pair::Borrowed(a, b) => (a, b),
                Pair::Owned(a, b) => (a, b),
            };
            match (a_ref, b_ref) {
                (NodeOrigin::ENode(ea), NodeOrigin::ENode(eb)) => {
                    if *ea != *eb && !self.eq_cache.contains_key(&(*ea, *eb)) {
                        out_eqs.push((*ea, *eb));
                    }
                }
                (NodeOrigin::TermVec(ta), NodeOrigin::TermVec(tb)) => {
                    if *ta != *tb
                        && let (Some(va), Some(vb)) = (
                            self.egraph.term_vecs.get(*ta as usize),
                            self.egraph.term_vecs.get(*tb as usize),
                        )
                    {
                        for (&ae, &be) in va.orig_enodes.iter().zip(vb.orig_enodes.iter()) {
                            if ae != be && !self.eq_cache.contains_key(&(ae, be)) {
                                out_eqs.push((ae, be));
                            }
                        }
                    }
                }
                (
                    NodeOrigin::SynthCtor {
                        ctor,
                        op,
                        child_nodes: a_kids,
                        child_origins: a_origs,
                    },
                    NodeOrigin::ENode(eb),
                ) => {
                    let target_e = if self
                        .enode_children_match_synth(*eb, *ctor, *op, a_kids, a_origs)
                    {
                        Some(*eb)
                    } else if let Some(e_hit) =
                        self.find_enode_for_synth_in_class(*ctor, *op, a_kids, a_origs, *eb)
                    {
                        if e_hit != *eb && !self.eq_cache.contains_key(&(e_hit, *eb)) {
                            out_eqs.push((e_hit, *eb));
                        }
                        Some(e_hit)
                    } else {
                        None
                    };
                    if let Some(te) = target_e
                        && let Some(node) = self.egraph.orig_enodes.get(te as usize)
                    {
                        let sig = node.ctor.sig();
                        let skip_prim = node.ctor.has_embedded_prim();
                        let mut b_origs = Vec::with_capacity(sig.args.len());
                        for (i, &arg_sort) in sig.args.iter().enumerate() {
                            if skip_prim && i == 1 {
                                continue;
                            }
                            let v = node.orig_args.vals[i];
                            let o = if arg_sort.is_eq_sort() {
                                NodeOrigin::ENode(v as u32)
                            } else if arg_sort == Sort::TermVec {
                                NodeOrigin::TermVec(v as u32)
                            } else {
                                NodeOrigin::Value
                            };
                            b_origs.push(o);
                        }
                        for (ao, bo) in a_origs.iter().cloned().zip(b_origs).rev() {
                            stack.push(Pair::Owned(ao, bo));
                        }
                    }
                }
                (NodeOrigin::ENode(_), NodeOrigin::SynthCtor { .. }) => {
                    stack.push(Pair::Owned(b_ref.clone(), a_ref.clone()));
                }
                (
                    NodeOrigin::SynthCtor {
                        ctor: ca,
                        op: opa,
                        child_nodes: a_kids,
                        child_origins: a_origs,
                    },
                    NodeOrigin::SynthCtor {
                        ctor: cb,
                        op: opb,
                        child_nodes: b_kids,
                        child_origins: b_origs,
                    },
                ) => {
                    if ca == cb
                        && opa == opb
                        && self.synth_children_match(*ca, a_kids, a_origs, b_kids, b_origs)
                    {
                        for (ao, bo) in a_origs.iter().cloned().zip(b_origs.iter().cloned()).rev() {
                            stack.push(Pair::Owned(ao, bo));
                        }
                    } else if let (Some(ea), Some(eb)) = (
                        self.find_enode_for_synth(*ca, *opa, a_kids, a_origs),
                        self.find_enode_for_synth(*cb, *opb, b_kids, b_origs),
                    ) {
                        if ea != eb && !self.eq_cache.contains_key(&(ea, eb)) {
                            out_eqs.push((ea, eb));
                        }
                        stack.push(Pair::Owned(a_ref.clone(), NodeOrigin::ENode(ea)));
                        stack.push(Pair::Owned(b_ref.clone(), NodeOrigin::ENode(eb)));
                    }
                }
                (
                    NodeOrigin::SynthTermVec {
                        elem_origins: a_origs,
                        ..
                    },
                    NodeOrigin::TermVec(tb),
                ) => {
                    if let Some(vb) = self.egraph.term_vecs.get(*tb as usize) {
                        for (ao, &be) in a_origs.iter().cloned().zip(vb.orig_enodes.iter()).rev() {
                            stack.push(Pair::Owned(ao, NodeOrigin::ENode(be)));
                        }
                    }
                }
                (NodeOrigin::TermVec(_), NodeOrigin::SynthTermVec { .. }) => {
                    stack.push(Pair::Owned(b_ref.clone(), a_ref.clone()));
                }
                (
                    NodeOrigin::SynthTermVec {
                        elem_origins: a_origs,
                        ..
                    },
                    NodeOrigin::SynthTermVec {
                        elem_origins: b_origs,
                        ..
                    },
                ) => {
                    for (ao, bo) in a_origs.iter().cloned().zip(b_origs.iter().cloned()).rev() {
                        stack.push(Pair::Owned(ao, bo));
                    }
                }
                _ => {}
            }
        }
    }

    /// Collects all uncached `FactWitness` IDs and `OrigENode` equality pairs required by
    /// `template.guard_sources` so the unified iterative work stack resolves them bottom-up.
    fn collect_template_deps(
        &mut self,
        template: &RowTemplate,
        premises: &[u32],
        bound_origins: &[NodeOrigin],
        out_facts: &mut Vec<u32>,
        out_eqs: &mut Vec<(u32, u32)>,
    ) -> Result<(), String> {
        for gs in &template.guard_sources {
            match gs {
                GuardSource::Eq { p_lhs, p_rhs } => {
                    self.collect_origin_eq_pairs(
                        &bound_origins[*p_lhs],
                        &bound_origins[*p_rhs],
                        out_eqs,
                    );
                }
                GuardSource::PremiseFact {
                    atom_slot,
                    target_pats,
                } => {
                    let w = *premises
                        .get(*atom_slot as usize)
                        .ok_or_else(|| format!("missing fact premise slot {atom_slot}"))?;
                    if (w & FACT_WITNESS_TAG) == 0 {
                        return Err(format!("expected FactWitness at premise slot {atom_slot}"));
                    }
                    let fw_dep = w & !FACT_WITNESS_TAG;
                    if !self.fact_cache.contains_key(&fw_dep) {
                        out_facts.push(fw_dep);
                    }
                    let (_, _, dep_orig_origins) =
                        self.fact_witness_orig_nodes_and_origins(fw_dep)?;
                    for (dep_o, &tp) in dep_orig_origins.iter().zip(target_pats.iter()) {
                        self.collect_origin_eq_pairs(dep_o, &bound_origins[tp], out_eqs);
                    }
                }
                GuardSource::ActionLookupFact {
                    lookup_idx,
                    target_pats,
                } => {
                    let idx = template.atom_count as usize + *lookup_idx as usize;
                    let w = *premises
                        .get(idx)
                        .ok_or_else(|| format!("missing action FuncLookup witness {lookup_idx}"))?;
                    if (w & FACT_WITNESS_TAG) == 0 {
                        return Err(format!("expected FactWitness at action lookup {lookup_idx}"));
                    }
                    let fw_dep = w & !FACT_WITNESS_TAG;
                    if !self.fact_cache.contains_key(&fw_dep) {
                        out_facts.push(fw_dep);
                    }
                    let (_, _, dep_orig_origins) =
                        self.fact_witness_orig_nodes_and_origins(fw_dep)?;
                    for (dep_o, &tp) in dep_orig_origins.iter().zip(target_pats.iter()) {
                        self.collect_origin_eq_pairs(dep_o, &bound_origins[tp], out_eqs);
                    }
                }
            }
        }
        Ok(())
    }

    /// Unified iterative bottom-up solver for both concrete `OrigENode` equalities (`eq_cache`)
    /// and derived `FactWitness` proofs (`fact_cache`), keeping Rust call-stack depth O(1) across
    /// arbitrarily deep congruence, rule-premise, and derived-fact chains.
    fn solve_work(&mut self, initial_eq: Option<(u32, u32)>, initial_fact: Option<u32>) -> Result<(), String> {
        enum WorkFrame<'b> {
            EqStart(u32, u32),
            EqFinish {
                a: u32,
                b: u32,
                hops: Vec<(u32, u32, u32)>,
            },
            FactStart(u32),
            FactFinish {
                fw_id: u32,
                template: &'b RowTemplate,
                premises: Vec<u32>,
                bound_nodes: Vec<usize>,
                bound_origins: Vec<NodeOrigin>,
                orig_nodes: Vec<usize>,
                orig_origins: Vec<NodeOrigin>,
            },
        }

        let mut stack: Vec<WorkFrame<'a>> = Vec::new();
        if let Some((a, b)) = initial_eq {
            stack.push(WorkFrame::EqStart(a, b));
        }
        if let Some(fw) = initial_fact {
            stack.push(WorkFrame::FactStart(fw));
        }
        let mut active_eqs: HashSet<(u32, u32)> = HashSet::new();
        let mut active_facts: HashSet<u32> = HashSet::new();

        while let Some(frame) = stack.pop() {
            match frame {
                WorkFrame::EqStart(a, b) => {
                    if self.eq_cache.contains_key(&(a, b)) {
                        continue;
                    }
                    let na = self.lower_enode(a)?;
                    let nb = self.lower_enode(b)?;
                    if a == b || na == nb {
                        let step = self.emit_refl(na);
                        self.eq_cache.insert((a, b), step);
                        continue;
                    }
                    if !active_eqs.insert((a, b)) {
                        return Err(format!(
                            "cyclic congruence proof between enodes {a} and {b}"
                        ));
                    }
                    let hops = self.lca_hops(a, b)?;
                    let mut dep_eqs: Vec<(u32, u32)> = Vec::new();
                    let mut dep_facts: Vec<u32> = Vec::new();
                    for &(_, _, edge_id) in &hops {
                        let edge = self.egraph.proof_edges[edge_id as usize].clone();
                        match edge.reason {
                            UnionReason::InputUnion { .. } => {}
                            UnionReason::Congruence => {
                                let nu = self.egraph.orig_enodes[edge.u_enode as usize].clone();
                                let nv = self.egraph.orig_enodes[edge.v_enode as usize].clone();
                                if nu.ctor != nv.ctor {
                                    continue;
                                }
                                let sig = nu.ctor.sig();
                                let skip_prim = nu.ctor.has_embedded_prim();
                                for (i, &arg_sort) in sig.args.iter().enumerate() {
                                    if skip_prim && i == 1 {
                                        continue;
                                    }
                                    let vu = nu.orig_args.vals[i];
                                    let vv = nv.orig_args.vals[i];
                                    if arg_sort.is_eq_sort() {
                                        let pair = (vu as u32, vv as u32);
                                        if pair.0 != pair.1 && !self.eq_cache.contains_key(&pair) {
                                            dep_eqs.push(pair);
                                        }
                                    } else if arg_sort == Sort::TermVec {
                                        let eu = &self.egraph.term_vecs[vu as usize].orig_enodes;
                                        let ev = &self.egraph.term_vecs[vv as usize].orig_enodes;
                                        for (&ae, &be) in eu.iter().zip(ev.iter()) {
                                            if ae != be && !self.eq_cache.contains_key(&(ae, be)) {
                                                dep_eqs.push((ae, be));
                                            }
                                        }
                                    }
                                }
                                // Pre-schedule any `NONZERO_RELS` fact chain that `emit_cong_step`
                                // may request on `Div`/`Pow`/`Rsqrt`/`IntegerPow`.
                                let lhs_dag = self.lower_enode(edge.u_enode)?;
                                if let Some(j) = Self::needed_nonzero_child(self.ops[lhs_dag]) {
                                    let left_children = self.dag_children(lhs_dag);
                                    if j < left_children.len() {
                                        let left_child = left_children[j];
                                        let mut child_idx = 0usize;
                                        let mut arg_pair: Option<(u32, u32)> = None;
                                        for (i, &arg_sort) in sig.args.iter().enumerate() {
                                            if skip_prim && i == 1 {
                                                continue;
                                            }
                                            if child_idx == j && arg_sort.is_eq_sort() {
                                                arg_pair = Some((
                                                    nu.orig_args.vals[i] as u32,
                                                    nv.orig_args.vals[i] as u32,
                                                ));
                                                break;
                                            }
                                            child_idx += 1;
                                        }
                                        if let Some((e_l, e_r)) = arg_pair {
                                            let canon = self.egraph.uf[0].find_const(
                                                self.egraph.orig_enodes[e_l as usize].init_class,
                                            );
                                            if let Some((wid, e_w)) =
                                                self.find_nonzero_witness_for_class(canon, left_child)
                                            {
                                                if !self.fact_cache.contains_key(&wid) {
                                                    dep_facts.push(wid);
                                                }
                                                if e_w != e_l && !self.eq_cache.contains_key(&(e_w, e_l)) {
                                                    dep_eqs.push((e_w, e_l));
                                                }
                                                if e_w != e_r && !self.eq_cache.contains_key(&(e_w, e_r)) {
                                                    dep_eqs.push((e_w, e_r));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            UnionReason::Rule {
                                rule_id,
                                action_idx,
                                forward,
                                experimental,
                                subst_start,
                                subst_len,
                                premise_start,
                                premise_len,
                            } => {
                                let s_lo = subst_start as usize;
                                let s_hi = s_lo + subst_len as usize;
                                let p_lo = premise_start as usize;
                                let p_hi = p_lo + premise_len as usize;
                                let subst = self.egraph.subst_pool[s_lo..s_hi].to_vec();
                                let premises = self.egraph.premise_pool[p_lo..p_hi].to_vec();
                                if let Some(template) = self.lookup_template(
                                    rule_id,
                                    forward,
                                    action_idx,
                                    experimental,
                                    &subst,
                                ) {
                                    let (_, bound_origins) =
                                        self.lower_row_patterns(template, &subst, &premises)?;
                                    self.collect_template_deps(
                                        template,
                                        &premises,
                                        &bound_origins,
                                        &mut dep_facts,
                                        &mut dep_eqs,
                                    )?;
                                    let head_lhs_p = template.head_pats[0];
                                    let head_rhs_p = template.head_pats[1];
                                    self.collect_origin_eq_pairs(
                                        &NodeOrigin::ENode(edge.u_enode),
                                        &bound_origins[head_lhs_p],
                                        &mut dep_eqs,
                                    );
                                    self.collect_origin_eq_pairs(
                                        &bound_origins[head_rhs_p],
                                        &NodeOrigin::ENode(edge.v_enode),
                                        &mut dep_eqs,
                                    );
                                }
                            }
                        }
                    }
                    stack.push(WorkFrame::EqFinish { a, b, hops });
                    for (cu, cv) in dep_eqs.into_iter().rev() {
                        stack.push(WorkFrame::EqStart(cu, cv));
                    }
                    for fw in dep_facts.into_iter().rev() {
                        stack.push(WorkFrame::FactStart(fw));
                    }
                }
                WorkFrame::EqFinish { a, b, hops } => {
                    active_eqs.remove(&(a, b));
                    if self.eq_cache.contains_key(&(a, b)) {
                        continue;
                    }
                    let mut acc_step: Option<usize> = None;
                    for (from, to, edge_id) in hops {
                        let hop_step = self.emit_edge(from, to, edge_id)?;
                        acc_step = Some(match acc_step {
                            None => hop_step,
                            Some(prev) => self.emit_trans(prev, hop_step),
                        });
                    }
                    let final_step = acc_step
                        .ok_or_else(|| "distinct enodes require at least one hop".to_owned())?;
                    self.eq_cache.insert((a, b), final_step);
                }
                WorkFrame::FactStart(fw_id) => {
                    if self.fact_cache.contains_key(&fw_id) {
                        continue;
                    }
                    if !active_facts.insert(fw_id) {
                        return Err(format!("cyclic fact derivation proof at witness {fw_id}"));
                    }
                    let rec = self.egraph.fact_witnesses[fw_id as usize].clone();
                    let (kind, orig_nodes, orig_origins) =
                        self.fact_witness_orig_nodes_and_origins(fw_id)?;
                    match rec.kind {
                        FactWitness::InputSeed { seed_idx } => {
                            let fs = self
                                .frozen
                                .seeds
                                .get(seed_idx as usize)
                                .ok_or_else(|| {
                                    format!(
                                        "InputSeed index {seed_idx} out of range of frozen premises (len={})",
                                        self.frozen.seeds.len()
                                    )
                                })?;
                            if fs.is_func != rec.is_func
                                || fs.table_id != rec.table_id
                                || fs.orig_args != rec.orig_args
                                || fs.orig_out != rec.orig_out
                            {
                                return Err(format!(
                                    "InputSeed[{seed_idx}] witness mismatch against frozen caller seed"
                                ));
                            }
                            let (arg_sorts, ret_sort): (&[Sort], Option<Sort>) = if rec.is_func {
                                let sig = ALL_FUNCS[rec.table_id as usize].sig();
                                (sig.args, Some(sig.ret))
                            } else {
                                (ALL_RELS[rec.table_id as usize].sig().args, None)
                            };
                            for (i, &s) in arg_sorts.iter().enumerate() {
                                self.verify_frozen_val(s, rec.orig_args.vals[i])?;
                            }
                            if let (Some(rs), Some(ov)) = (ret_sort, rec.orig_out) {
                                self.verify_frozen_val(rs, ov)?;
                            }
                            let sid = self.register_seed(Seed::Fact(kind), &orig_nodes);
                            let step = self.push_step(CertStep::Seed(sid), &[], None);
                            self.fact_cache.insert(fw_id, step);
                            self.fact_levels.insert(fw_id, Level::Exact);
                            active_facts.remove(&fw_id);
                        }
                        FactWitness::RuleDerived {
                            rule_id,
                            action_idx,
                            forward,
                            experimental,
                            subst_start,
                            subst_len,
                            premise_start,
                            premise_len,
                        } => {
                            let s_lo = subst_start as usize;
                            let s_hi = s_lo + subst_len as usize;
                            let p_lo = premise_start as usize;
                            let p_hi = p_lo + premise_len as usize;
                            let subst = self.egraph.subst_pool[s_lo..s_hi].to_vec();
                            let premises = self.egraph.premise_pool[p_lo..p_hi].to_vec();

                            let Some(template) = self.lookup_template(
                                rule_id,
                                forward,
                                action_idx,
                                experimental,
                                &subst,
                            ) else {
                                if experimental {
                                    self.has_uncertified = true;
                                    let s = self.push_step(
                                        CertStep::Rule(usize::MAX, Dir::Fwd),
                                        &[],
                                        None,
                                    );
                                    self.fact_cache.insert(fw_id, s);
                                    self.fact_levels.insert(fw_id, Level::Exact);
                                    active_facts.remove(&fw_id);
                                    continue;
                                }
                                return Err(format!(
                                    "missing builtin replay template for fact rule_id={rule_id} action={action_idx} forward={forward}"
                                ));
                            };

                            if self.compiled.table.heads.get(template.row_id).copied()
                                != Some(Head::Fact(kind))
                            {
                                return Err(format!(
                                    "rule row {} head {:?} does not match witness fact kind {kind}",
                                    template.row_id,
                                    self.compiled.table.heads.get(template.row_id)
                                ));
                            }
                            if template.head_pats.len() != orig_nodes.len() {
                                return Err(format!(
                                    "rule row {} head arity {} != fact witness arity {}",
                                    template.row_id,
                                    template.head_pats.len(),
                                    orig_nodes.len()
                                ));
                            }

                            let (bound_nodes, bound_origins) =
                                self.lower_row_patterns(template, &subst, &premises)?;
                            let mut dep_facts: Vec<u32> = Vec::new();
                            let mut dep_eqs: Vec<(u32, u32)> = Vec::new();
                            self.collect_template_deps(
                                template,
                                &premises,
                                &bound_origins,
                                &mut dep_facts,
                                &mut dep_eqs,
                            )?;
                            for j in 0..orig_nodes.len() {
                                let hp = template.head_pats[j];
                                if bound_nodes[hp] != orig_nodes[j] {
                                    self.collect_origin_eq_pairs(
                                        &bound_origins[hp],
                                        &orig_origins[j],
                                        &mut dep_eqs,
                                    );
                                }
                            }
                            stack.push(WorkFrame::FactFinish {
                                fw_id,
                                template,
                                premises,
                                bound_nodes,
                                bound_origins,
                                orig_nodes,
                                orig_origins,
                            });
                            for (cu, cv) in dep_eqs.into_iter().rev() {
                                stack.push(WorkFrame::EqStart(cu, cv));
                            }
                            for fw_dep in dep_facts.into_iter().rev() {
                                stack.push(WorkFrame::FactStart(fw_dep));
                            }
                        }
                    }
                }
                WorkFrame::FactFinish {
                    fw_id,
                    template,
                    premises,
                    bound_nodes,
                    bound_origins,
                    orig_nodes,
                    orig_origins,
                } => {
                    active_facts.remove(&fw_id);
                    if self.fact_cache.contains_key(&fw_id) {
                        continue;
                    }
                    let BoundRow {
                        bound_nodes,
                        bound_origins,
                        premise_steps,
                        guards_lvl,
                        dep_fact_lvl,
                    } = self.finish_bound_row(template, &premises, bound_nodes, bound_origins)?;
                    let mut step_args =
                        Vec::with_capacity(bound_nodes.len() + premise_steps.len());
                    step_args.extend_from_slice(&bound_nodes);
                    step_args.extend_from_slice(&premise_steps);

                    let rule_step = self.push_step(
                        CertStep::Rule(template.row_id, Dir::Fwd),
                        &step_args,
                        None,
                    );
                    let mut fact_lvl = join_level(
                        self.compiled.table.levels[template.row_id],
                        join_level(guards_lvl, dep_fact_lvl),
                    );

                    let head_nodes: Vec<usize> = template
                        .head_pats
                        .iter()
                        .map(|&p| bound_nodes[p])
                        .collect();
                    let step = if head_nodes == orig_nodes {
                        rule_step
                    } else {
                        let mut eq_steps = Vec::with_capacity(orig_nodes.len());
                        for j in 0..orig_nodes.len() {
                            let hp = template.head_pats[j];
                            let eq_s = self.prove_origins_equal(
                                bound_nodes[hp],
                                &bound_origins[hp],
                                orig_nodes[j],
                                &orig_origins[j],
                            )?;
                            if let Some(l) = self.step_levels[eq_s] {
                                fact_lvl = join_level(fact_lvl, l);
                            }
                            eq_steps.push(eq_s);
                        }
                        self.push_step(CertStep::FactCong(rule_step), &eq_steps, None)
                    };
                    self.fact_cache.insert(fw_id, step);
                    self.fact_levels.insert(fw_id, fact_lvl);
                }
            }
        }
        Ok(())
    }

    /// Proves two concrete `OrigENode`s equal by walking their LCA in `proof_parent`, solving
    /// reachable congruence, rule-premise, and derived-fact dependencies iteratively in O(1) Rust
    /// stack depth.
    pub fn prove_enodes_equal(&mut self, start_a: u32, start_b: u32) -> Result<usize, String> {
        if let Some(&step) = self.eq_cache.get(&(start_a, start_b)) {
            return Ok(step);
        }
        self.solve_work(Some((start_a, start_b)), None)?;
        Ok(self.eq_cache[&(start_a, start_b)])
    }

    fn emit_term_vec_congruence(&mut self, vu: u32, vv: u32) -> Result<usize, String> {
        let lhs = self.lower_val(Sort::TermVec, vu as Val)?.0;
        let rhs = self.lower_val(Sort::TermVec, vv as Val)?.0;
        if lhs == rhs {
            return Ok(self.emit_refl(lhs));
        }
        let eu = self.egraph.term_vecs[vu as usize].orig_enodes.clone();
        let ev = self.egraph.term_vecs[vv as usize].orig_enodes.clone();
        if eu.len() != ev.len() {
            return Err("TermVec congruence length mismatch".into());
        }
        let mut elem_steps = Vec::with_capacity(eu.len());
        let mut elem_origins = Vec::with_capacity(eu.len());
        for (&a_e, &b_e) in eu.iter().zip(ev.iter()) {
            elem_steps.push(self.prove_enodes_equal(a_e, b_e)?);
            elem_origins.push(NodeOrigin::ENode(a_e));
        }
        self.emit_cong_step(lhs, rhs, &elem_steps, &elem_origins, None)
    }

    fn enode_children_and_origins(&mut self, e: u32) -> Result<(Vec<usize>, Vec<NodeOrigin>), String> {
        let node = self.egraph.orig_enodes[e as usize].clone();
        let sig = node.ctor.sig();
        let skip_prim = node.ctor.has_embedded_prim();
        let mut nodes = Vec::with_capacity(sig.args.len());
        let mut origins = Vec::with_capacity(sig.args.len());
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            if skip_prim && i == 1 {
                continue;
            }
            let (n, o) = self.lower_val(arg_sort, node.orig_args.vals[i])?;
            nodes.push(n);
            origins.push(o);
        }
        Ok((nodes, origins))
    }

    fn prove_origins_equal(
        &mut self,
        a_node: usize,
        a_orig: &NodeOrigin,
        b_node: usize,
        b_orig: &NodeOrigin,
    ) -> Result<usize, String> {
        if a_node == b_node {
            return Ok(self.emit_refl(a_node));
        }
        match (a_orig, b_orig) {
            (NodeOrigin::ENode(ea), NodeOrigin::ENode(eb)) => self.prove_enodes_equal(*ea, *eb),
            (NodeOrigin::TermVec(ta), NodeOrigin::TermVec(tb)) => {
                self.emit_term_vec_congruence(*ta, *tb)
            }
            (
                NodeOrigin::SynthCtor {
                    ctor,
                    op,
                    child_nodes: a_kids,
                    child_origins: a_origs,
                },
                NodeOrigin::ENode(eb),
            ) => {
                if !self.enode_children_match_synth(*eb, *ctor, *op, a_kids, a_origs) {
                    let Some(e_hit) =
                        self.find_enode_for_synth_in_class(*ctor, *op, a_kids, a_origs, *eb)
                    else {
                        return Err(format!(
                            "congruent-hit constructor mismatch: expected {:?} ({:?}), got {:?}",
                            ctor, op, self.egraph.orig_enodes[*eb as usize].ctor
                        ));
                    };
                    let hit_node = self.lower_enode(e_hit)?;
                    let step_a_hit = self.prove_origins_equal(
                        a_node,
                        a_orig,
                        hit_node,
                        &NodeOrigin::ENode(e_hit),
                    )?;
                    let step_hit_b = self.prove_enodes_equal(e_hit, *eb)?;
                    return Ok(self.emit_trans(step_a_hit, step_hit_b));
                }
                let (b_kids, b_origs) = self.enode_children_and_origins(*eb)?;
                if a_kids.len() != b_kids.len() {
                    return Err("synthesized constructor child arity mismatch".into());
                }
                let mut child_steps = Vec::with_capacity(a_kids.len());
                for i in 0..a_kids.len() {
                    child_steps.push(self.prove_origins_equal(
                        a_kids[i],
                        &a_origs[i],
                        b_kids[i],
                        &b_origs[i],
                    )?);
                }
                self.emit_cong_step(a_node, b_node, &child_steps, a_origs, Some(&b_origs))
            }
            (NodeOrigin::ENode(_), NodeOrigin::SynthCtor { .. }) => {
                let rev = self.prove_origins_equal(b_node, b_orig, a_node, a_orig)?;
                Ok(self.emit_symm(rev))
            }
            (
                NodeOrigin::SynthCtor {
                    ctor: ca,
                    op: opa,
                    child_nodes: a_kids,
                    child_origins: a_origs,
                },
                NodeOrigin::SynthCtor {
                    ctor: cb,
                    op: opb,
                    child_nodes: b_kids,
                    child_origins: b_origs,
                },
            ) => {
                if ca != cb
                    || opa != opb
                    || !self.synth_children_match(*ca, a_kids, a_origs, b_kids, b_origs)
                {
                    let (Some(ea), Some(eb)) = (
                        self.find_enode_for_synth(*ca, *opa, a_kids, a_origs),
                        self.find_enode_for_synth(*cb, *opb, b_kids, b_origs),
                    ) else {
                        return Err("synthesized constructor mismatch".into());
                    };
                    let na = self.lower_enode(ea)?;
                    let nb = self.lower_enode(eb)?;
                    let s1 = self.prove_origins_equal(a_node, a_orig, na, &NodeOrigin::ENode(ea))?;
                    let s2 = self.prove_enodes_equal(ea, eb)?;
                    let s3 = self.prove_origins_equal(nb, &NodeOrigin::ENode(eb), b_node, b_orig)?;
                    let s12 = self.emit_trans(s1, s2);
                    return Ok(self.emit_trans(s12, s3));
                }
                if a_kids.len() != b_kids.len() {
                    return Err("synthesized constructor mismatch".into());
                }
                let mut child_steps = Vec::with_capacity(a_kids.len());
                for i in 0..a_kids.len() {
                    child_steps.push(self.prove_origins_equal(
                        a_kids[i],
                        &a_origs[i],
                        b_kids[i],
                        &b_origs[i],
                    )?);
                }
                self.emit_cong_step(a_node, b_node, &child_steps, a_origs, Some(b_origs))
            }
            (
                NodeOrigin::SynthTermVec {
                    elem_nodes: a_elems,
                    elem_origins: a_origs,
                },
                NodeOrigin::TermVec(tb),
            ) => {
                let eb = self.egraph.term_vecs[*tb as usize].orig_enodes.clone();
                if a_elems.len() != eb.len() {
                    return Err("TermVec bridge length mismatch".into());
                }
                let mut child_steps = Vec::with_capacity(eb.len());
                for i in 0..eb.len() {
                    let bn = self.lower_enode(eb[i])?;
                    child_steps.push(self.prove_origins_equal(
                        a_elems[i],
                        &a_origs[i],
                        bn,
                        &NodeOrigin::ENode(eb[i]),
                    )?);
                }
                self.emit_cong_step(a_node, b_node, &child_steps, a_origs, None)
            }
            (NodeOrigin::TermVec(_), NodeOrigin::SynthTermVec { .. }) => {
                let rev = self.prove_origins_equal(b_node, b_orig, a_node, a_orig)?;
                Ok(self.emit_symm(rev))
            }
            (
                NodeOrigin::SynthTermVec {
                    elem_nodes: a_elems,
                    elem_origins: a_origs,
                },
                NodeOrigin::SynthTermVec {
                    elem_nodes: b_elems,
                    elem_origins: b_origs,
                },
            ) => {
                if a_elems.len() != b_elems.len() {
                    return Err("synthesized TermVec length mismatch".into());
                }
                let mut child_steps = Vec::with_capacity(a_elems.len());
                for i in 0..a_elems.len() {
                    child_steps.push(self.prove_origins_equal(
                        a_elems[i],
                        &a_origs[i],
                        b_elems[i],
                        &b_origs[i],
                    )?);
                }
                self.emit_cong_step(a_node, b_node, &child_steps, a_origs, None)
            }
            _ => Err(format!(
                "cannot bridge distinct non-congruent nodes {a_node} ({a_orig:?}) and {b_node} ({b_orig:?})"
            )),
        }
    }

    fn emit_edge(&mut self, from: u32, to: u32, edge_id: u32) -> Result<usize, String> {
        let edge: ProofEdge = self.egraph.proof_edges[edge_id as usize].clone();
        let direct = edge.u_enode == from && edge.v_enode == to;
        debug_assert!(direct || (edge.u_enode == to && edge.v_enode == from));
        let (u, v) = (edge.u_enode, edge.v_enode);

        let raw_step = match edge.reason {
            UnionReason::InputUnion { union_idx } => {
                let &(f_sort, f_u, f_v) = self
                    .frozen
                    .unions
                    .get(union_idx as usize)
                    .ok_or_else(|| {
                        format!(
                            "InputUnion index {union_idx} out of range of frozen premises (len={})",
                            self.frozen.unions.len()
                        )
                    })?;
                if u != f_u || v != f_v {
                    return Err(format!(
                        "InputUnion[{union_idx}] enode mismatch: edge ({u}, {v}) != frozen ({f_u}, {f_v})"
                    ));
                }
                self.verify_frozen_enode(u)?;
                self.verify_frozen_enode(v)?;
                if self.egraph.orig_enodes[u as usize].ctor.sig().ret != f_sort
                    || self.egraph.orig_enodes[v as usize].ctor.sig().ret != f_sort
                {
                    return Err(format!(
                        "InputUnion[{union_idx}] sort mismatch (expected {f_sort:?})"
                    ));
                }
                let lhs = self.lower_enode(u)?;
                let rhs = self.lower_enode(v)?;
                let sid = self.register_seed(Seed::Union(Level::Reorders), &[lhs, rhs]);
                self.push_step(CertStep::Seed(sid), &[], Some(Level::Reorders))
            }
            UnionReason::Congruence => self.emit_congruence(u, v)?,
            UnionReason::Rule {
                rule_id,
                action_idx,
                forward,
                experimental,
                subst_start,
                subst_len,
                premise_start,
                premise_len,
            } => self.emit_rule_union(RuleFiring {
                u,
                v,
                rule_id,
                action_idx,
                forward,
                experimental,
                subst_start,
                subst_len,
                premise_start,
                premise_len,
            })?,
        };

        if direct {
            Ok(raw_step)
        } else {
            Ok(self.emit_symm(raw_step))
        }
    }

    fn emit_congruence(&mut self, u: u32, v: u32) -> Result<usize, String> {
        let nu = self.egraph.orig_enodes[u as usize].clone();
        let nv = self.egraph.orig_enodes[v as usize].clone();
        if nu.ctor != nv.ctor {
            return Err(format!("congruence mismatch: {:?} vs {:?}", nu.ctor, nv.ctor));
        }
        let skip_prim = nu.ctor.has_embedded_prim();
        if skip_prim && nu.orig_args.vals[1] != nv.orig_args.vals[1] {
            return Err("congruence embedded primitive mismatch".into());
        }
        let lhs = self.lower_enode(u)?;
        let rhs = self.lower_enode(v)?;
        if lhs == rhs {
            return Ok(self.emit_refl(lhs));
        }
        let sig = nu.ctor.sig();
        let mut child_steps = Vec::with_capacity(sig.args.len());
        let mut lhs_origins = Vec::with_capacity(sig.args.len());
        let mut rhs_origins = Vec::with_capacity(sig.args.len());
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            if skip_prim && i == 1 {
                continue;
            }
            let vu = nu.orig_args.vals[i];
            let vv = nv.orig_args.vals[i];
            if arg_sort.is_eq_sort() {
                child_steps.push(self.prove_enodes_equal(vu as u32, vv as u32)?);
                lhs_origins.push(NodeOrigin::ENode(vu as u32));
                rhs_origins.push(NodeOrigin::ENode(vv as u32));
            } else if arg_sort == Sort::TermVec {
                child_steps.push(self.emit_term_vec_congruence(vu as u32, vv as u32)?);
                lhs_origins.push(NodeOrigin::TermVec(vu as u32));
                rhs_origins.push(NodeOrigin::TermVec(vv as u32));
            } else {
                if vu != vv {
                    return Err(format!("congruence value mismatch at arg {i}"));
                }
                let (n, o) = self.lower_val(arg_sort, vu)?;
                child_steps.push(self.emit_refl(n));
                lhs_origins.push(o.clone());
                rhs_origins.push(o);
            }
        }
        self.emit_cong_step(lhs, rhs, &child_steps, &lhs_origins, Some(&rhs_origins))
    }

    fn eval_action_prim(
        &mut self,
        prim: ReplayPrimId,
        arg_nodes: &[usize],
    ) -> Result<usize, String> {
        let int_of = |n: usize| -> Result<i64, String> {
            match self.ops[n] {
                CheckedOp::IntLit(v) => Ok(v),
                other => Err(format!("expected IntLit for {prim:?}, got {other:?}")),
            }
        };
        let ints_of = |n: usize| -> Result<Vec<i64>, String> {
            match self.ops[n] {
                CheckedOp::VecEmpty => Ok(Vec::new()),
                CheckedOp::VecOf => {
                    let kids = self.dag_children(n);
                    let mut out = Vec::with_capacity(kids.len());
                    for &k in kids {
                        out.push(int_of(k)?);
                    }
                    Ok(out)
                }
                other => Err(format!("expected I64Vec for {prim:?}, got {other:?}")),
            }
        };
        match prim {
            ReplayPrimId::Add => {
                let c = int_of(arg_nodes[0])?
                    .checked_add(int_of(arg_nodes[1])?)
                    .ok_or_else(|| "i64 overflow in action Add".to_owned())?;
                Ok(self.intern_node(CheckedOp::IntLit(c), &[]))
            }
            ReplayPrimId::Sub => {
                let c = int_of(arg_nodes[0])?
                    .checked_sub(int_of(arg_nodes[1])?)
                    .ok_or_else(|| "i64 overflow in action Sub".to_owned())?;
                Ok(self.intern_node(CheckedOp::IntLit(c), &[]))
            }
            ReplayPrimId::Max => {
                let c = int_of(arg_nodes[0])?.max(int_of(arg_nodes[1])?);
                Ok(self.intern_node(CheckedOp::IntLit(c), &[]))
            }
            ReplayPrimId::VecLength => {
                let v = ints_of(arg_nodes[0])?;
                Ok(self.intern_node(CheckedOp::IntLit(v.len() as i64), &[]))
            }
            ReplayPrimId::VecGet => {
                let v = ints_of(arg_nodes[0])?;
                let idx = usize::try_from(int_of(arg_nodes[1])?)
                    .map_err(|_| "negative index in action VecGet".to_owned())?;
                let elem = *v
                    .get(idx)
                    .ok_or_else(|| "out-of-bounds index in action VecGet".to_owned())?;
                Ok(self.intern_node(CheckedOp::IntLit(elem), &[]))
            }
            ReplayPrimId::VecRemove => {
                let mut v = ints_of(arg_nodes[0])?;
                let idx = usize::try_from(int_of(arg_nodes[1])?)
                    .map_err(|_| "negative index in action VecRemove".to_owned())?;
                if idx >= v.len() {
                    return Err("out-of-bounds index in action VecRemove".into());
                }
                v.remove(idx);
                Ok(self.lower_i64_vec(&v))
            }
            ReplayPrimId::Le => Err("Le predicate cannot produce an action value".into()),
        }
    }

    fn lower_row_patterns(
        &mut self,
        template: &RowTemplate,
        subst: &[(Sort, Val)],
        premises: &[u32],
    ) -> Result<(Vec<usize>, Vec<NodeOrigin>), String> {
        let mut bound_nodes = Vec::with_capacity(template.pat_sources.len());
        let mut bound_origins: Vec<NodeOrigin> = Vec::with_capacity(template.pat_sources.len());

        for src in &template.pat_sources {
            let (node, origin) = match src {
                PatSource::CtorAtomOut { atom_slot } => {
                    let w = *premises
                        .get(*atom_slot as usize)
                        .ok_or_else(|| format!("missing Ctor premise slot {atom_slot}"))?;
                    if (w & FACT_WITNESS_TAG) != 0 {
                        return Err(format!("expected Ctor OrigENode at slot {atom_slot}"));
                    }
                    let n = self.lower_enode(w)?;
                    (n, NodeOrigin::ENode(w))
                }
                PatSource::CtorAtomArg {
                    atom_slot,
                    arg_idx,
                    sort,
                } => {
                    let w = *premises
                        .get(*atom_slot as usize)
                        .ok_or_else(|| format!("missing Ctor premise slot {atom_slot}"))?;
                    let orig_val =
                        self.egraph.orig_enodes[w as usize].orig_args.vals[*arg_idx as usize];
                    self.lower_val(*sort, orig_val)?
                }
                PatSource::SubstVar { var, sort } => {
                    let &(sv_sort, sv_val) = subst
                        .get(*var as usize)
                        .ok_or_else(|| format!("missing subst var {var}"))?;
                    debug_assert_eq!(sv_sort, *sort);
                    self.lower_val(*sort, sv_val)?
                }
                PatSource::Const(lit) => (self.lower_const(lit), NodeOrigin::Value),
                PatSource::SynthOp {
                    op,
                    ctor,
                    is_term_vec,
                    child_pats,
                } => {
                    let mut child_nodes = Vec::with_capacity(child_pats.len());
                    let mut child_origins = Vec::with_capacity(child_pats.len());
                    for &cp in child_pats {
                        child_nodes.push(bound_nodes[cp]);
                        child_origins.push(bound_origins[cp].clone());
                    }
                    let n = self.intern_node(*op, &child_nodes);
                    let origin = if let Some(c) = ctor {
                        NodeOrigin::SynthCtor {
                            ctor: *c,
                            op: *op,
                            child_nodes,
                            child_origins,
                        }
                    } else if *is_term_vec {
                        NodeOrigin::SynthTermVec {
                            elem_nodes: child_nodes,
                            elem_origins: child_origins,
                        }
                    } else {
                        NodeOrigin::Value
                    };
                    (n, origin)
                }
                PatSource::ActionLookupOut { lookup_idx, sort } => {
                    let idx = template.atom_count as usize + *lookup_idx as usize;
                    let w = *premises
                        .get(idx)
                        .ok_or_else(|| format!("missing action FuncLookup witness {lookup_idx}"))?;
                    if (w & FACT_WITNESS_TAG) == 0 {
                        return Err(format!("expected FactWitness at action lookup {lookup_idx}"));
                    }
                    let fw_id = w & !FACT_WITNESS_TAG;
                    let orig_out = self.egraph.fact_witnesses[fw_id as usize]
                        .orig_out
                        .ok_or_else(|| format!("FuncLookup witness {fw_id} missing orig_out"))?;
                    self.lower_val(*sort, orig_out)?
                }
                PatSource::ActionPrimOut { prim, arg_pats } => {
                    let mut arg_nodes = Vec::with_capacity(arg_pats.len());
                    for &ap in arg_pats {
                        arg_nodes.push(bound_nodes[ap]);
                    }
                    let n = self.eval_action_prim(*prim, &arg_nodes)?;
                    (n, NodeOrigin::Value)
                }
            };
            bound_nodes.push(node);
            bound_origins.push(origin);
        }
        Ok((bound_nodes, bound_origins))
    }

    fn finish_bound_row(
        &mut self,
        template: &RowTemplate,
        premises: &[u32],
        bound_nodes: Vec<usize>,
        bound_origins: Vec<NodeOrigin>,
    ) -> Result<BoundRow, String> {
        let mut premise_steps = Vec::with_capacity(template.guard_sources.len());
        let mut guards_lvl = Level::Exact;
        let mut dep_fact_lvl = Level::Exact;
        for gs in &template.guard_sources {
            match gs {
                GuardSource::Eq { p_lhs, p_rhs } => {
                    let s = self.prove_origins_equal(
                        bound_nodes[*p_lhs],
                        &bound_origins[*p_lhs],
                        bound_nodes[*p_rhs],
                        &bound_origins[*p_rhs],
                    )?;
                    if let Some(l) = self.step_levels[s] {
                        guards_lvl = join_level(guards_lvl, l);
                    }
                    premise_steps.push(s);
                }
                GuardSource::PremiseFact {
                    atom_slot,
                    target_pats,
                } => {
                    let w = *premises
                        .get(*atom_slot as usize)
                        .ok_or_else(|| format!("missing fact premise slot {atom_slot}"))?;
                    if (w & FACT_WITNESS_TAG) == 0 {
                        return Err(format!("expected FactWitness at premise slot {atom_slot}"));
                    }
                    let fw_id = w & !FACT_WITNESS_TAG;
                    let target_nodes: Vec<usize> =
                        target_pats.iter().map(|&p| bound_nodes[p]).collect();
                    let target_origins: Vec<NodeOrigin> =
                        target_pats.iter().map(|&p| bound_origins[p].clone()).collect();
                    let (s, fl) =
                        self.emit_fact_for_targets_with_level(fw_id, &target_nodes, &target_origins)?;
                    dep_fact_lvl = join_level(dep_fact_lvl, fl);
                    premise_steps.push(s);
                }
                GuardSource::ActionLookupFact {
                    lookup_idx,
                    target_pats,
                } => {
                    let idx = template.atom_count as usize + *lookup_idx as usize;
                    let w = *premises
                        .get(idx)
                        .ok_or_else(|| format!("missing action FuncLookup witness {lookup_idx}"))?;
                    if (w & FACT_WITNESS_TAG) == 0 {
                        return Err(format!("expected FactWitness at action lookup {lookup_idx}"));
                    }
                    let fw_id = w & !FACT_WITNESS_TAG;
                    let target_nodes: Vec<usize> =
                        target_pats.iter().map(|&p| bound_nodes[p]).collect();
                    let target_origins: Vec<NodeOrigin> =
                        target_pats.iter().map(|&p| bound_origins[p].clone()).collect();
                    let (s, fl) =
                        self.emit_fact_for_targets_with_level(fw_id, &target_nodes, &target_origins)?;
                    dep_fact_lvl = join_level(dep_fact_lvl, fl);
                    premise_steps.push(s);
                }
            }
        }

        Ok(BoundRow {
            bound_nodes,
            bound_origins,
            premise_steps,
            guards_lvl,
            dep_fact_lvl,
        })
    }

    fn bind_row_template(
        &mut self,
        template: &RowTemplate,
        subst: &[(Sort, Val)],
        premises: &[u32],
    ) -> Result<BoundRow, String> {
        let (bound_nodes, bound_origins) = self.lower_row_patterns(template, subst, premises)?;
        self.finish_bound_row(template, premises, bound_nodes, bound_origins)
    }

    fn lookup_template(
        &self,
        rule_id: u32,
        forward: bool,
        action_idx: u16,
        experimental: bool,
        subst: &[(Sort, Val)],
    ) -> Option<&'a RowTemplate> {
        if experimental {
            return None;
        }
        let strings = &self.egraph.strings;
        self.compiled.lookup(rule_id, forward, action_idx, |var| {
            let &(sort, val) = subst.get(var as usize)?;
            if sort != Sort::Str {
                return None;
            }
            strings.get(val as usize).map(String::as_str)
        })
    }

    fn emit_rule_union(&mut self, firing: RuleFiring) -> Result<usize, String> {
        let s_lo = firing.subst_start as usize;
        let s_hi = s_lo + firing.subst_len as usize;
        let p_lo = firing.premise_start as usize;
        let p_hi = p_lo + firing.premise_len as usize;
        let subst = self.egraph.subst_pool[s_lo..s_hi].to_vec();
        let premises = self.egraph.premise_pool[p_lo..p_hi].to_vec();

        let Some(template) = self.lookup_template(
            firing.rule_id,
            firing.forward,
            firing.action_idx,
            firing.experimental,
            &subst,
        ) else {
            if firing.experimental {
                self.has_uncertified = true;
                return Ok(self.push_step(CertStep::Rule(usize::MAX, Dir::Fwd), &[], None));
            }
            return Err(format!(
                "missing builtin replay template for union rule_id={} action={} forward={}",
                firing.rule_id, firing.action_idx, firing.forward
            ));
        };

        let BoundRow {
            bound_nodes,
            bound_origins,
            premise_steps,
            guards_lvl,
            ..
        } = self.bind_row_template(template, &subst, &premises)?;
        let mut step_args = Vec::with_capacity(bound_nodes.len() + premise_steps.len());
        step_args.extend_from_slice(&bound_nodes);
        step_args.extend_from_slice(&premise_steps);

        let row_lvl = self.compiled.table.levels[template.row_id];
        let concl_lvl = join_level(row_lvl, guards_lvl);
        debug_assert!(matches!(self.compiled.table.heads[template.row_id], Head::Union));
        let rule_step = self.push_step(
            CertStep::Rule(template.row_id, Dir::Fwd),
            &step_args,
            Some(concl_lvl),
        );

        let head_lhs_p = template.head_pats[0];
        let head_rhs_p = template.head_pats[1];
        let u_node = self.lower_enode(firing.u)?;
        let v_node = self.lower_enode(firing.v)?;

        let mut acc = if u_node == bound_nodes[head_lhs_p] {
            rule_step
        } else {
            let bridge_l = self.prove_origins_equal(
                u_node,
                &NodeOrigin::ENode(firing.u),
                bound_nodes[head_lhs_p],
                &bound_origins[head_lhs_p],
            )?;
            self.emit_trans(bridge_l, rule_step)
        };
        if bound_nodes[head_rhs_p] != v_node {
            let bridge_r = self.prove_origins_equal(
                bound_nodes[head_rhs_p],
                &bound_origins[head_rhs_p],
                v_node,
                &NodeOrigin::ENode(firing.v),
            )?;
            acc = self.emit_trans(acc, bridge_r);
        }
        Ok(acc)
    }

    fn fact_witness_orig_nodes_and_origins(
        &mut self,
        fw_id: u32,
    ) -> Result<(u16, Vec<usize>, Vec<NodeOrigin>), String> {
        let rec = self.egraph.fact_witnesses[fw_id as usize].clone();
        let (kind, arg_sorts, ret_sort): (u16, &[Sort], Option<Sort>) = if rec.is_func {
            let func = ALL_FUNCS[rec.table_id as usize];
            let sig = func.sig();
            (func_fact_kind(func), sig.args, Some(sig.ret))
        } else {
            let rel = ALL_RELS[rec.table_id as usize];
            (rel_fact_kind(rel), rel.sig().args, None)
        };
        let cap = arg_sorts.len() + usize::from(ret_sort.is_some());
        let mut nodes = Vec::with_capacity(cap);
        let mut origins = Vec::with_capacity(cap);
        for (i, &s) in arg_sorts.iter().enumerate() {
            let (n, o) = self.lower_val(s, rec.orig_args.vals[i])?;
            nodes.push(n);
            origins.push(o);
        }
        if let (Some(rs), Some(ov)) = (ret_sort, rec.orig_out) {
            let (n, o) = self.lower_val(rs, ov)?;
            nodes.push(n);
            origins.push(o);
        }
        Ok((kind, nodes, origins))
    }

    fn emit_fact_witness(&mut self, fw_id: u32) -> Result<usize, String> {
        if let Some(&step) = self.fact_cache.get(&fw_id) {
            return Ok(step);
        }
        self.solve_work(None, Some(fw_id))?;
        Ok(self.fact_cache[&fw_id])
    }

    fn emit_fact_for_targets_with_level(
        &mut self,
        fw_id: u32,
        target_nodes: &[usize],
        target_origins: &[NodeOrigin],
    ) -> Result<(usize, Level), String> {
        let base_step = self.emit_fact_witness(fw_id)?;
        let mut lvl = self.fact_levels.get(&fw_id).copied().unwrap_or(Level::Exact);
        if self.has_uncertified {
            return Ok((base_step, lvl));
        }
        let (_, orig_nodes, orig_origins) = self.fact_witness_orig_nodes_and_origins(fw_id)?;
        if orig_nodes.len() != target_nodes.len() {
            return Err("fact congruence arity mismatch".into());
        }
        if orig_nodes == target_nodes {
            return Ok((base_step, lvl));
        }
        let mut eq_steps = Vec::with_capacity(target_nodes.len());
        for j in 0..target_nodes.len() {
            let eq_s = self.prove_origins_equal(
                orig_nodes[j],
                &orig_origins[j],
                target_nodes[j],
                &target_origins[j],
            )?;
            if let Some(l) = self.step_levels[eq_s] {
                lvl = join_level(lvl, l);
            }
            eq_steps.push(eq_s);
        }
        Ok((self.push_step(CertStep::FactCong(base_step), &eq_steps, None), lvl))
    }

    /// Reconstructs the exact extracted DAG for `start_cls` inside `Statement.terms` iteratively
    /// in postorder (O(1) Rust stack depth on arbitrarily deep DAGs) and proves
    /// `node(chosen_orig_enode) ≈ extracted_node` via congruence.
    fn emit_extracted_class(
        &mut self,
        bundle: &NativeExtractBundle,
        chosen_by_class: &BTreeMap<usize, usize>,
        start_cls: usize,
    ) -> Result<(usize, u32, usize), String> {
        if let Some(&cached) = self.extracted_cache.get(&start_cls) {
            return Ok(cached);
        }
        let mut stack: Vec<(usize, bool)> = vec![(start_cls, false)];
        let mut in_progress: HashSet<usize> = HashSet::new();

        while let Some((cls, ready)) = stack.pop() {
            if self.extracted_cache.contains_key(&cls) {
                continue;
            }
            let &nid = chosen_by_class
                .get(&cls)
                .ok_or_else(|| format!("missing extracted choice for class {cls}"))?;
            let nref = *bundle
                .node_refs
                .get(nid)
                .ok_or_else(|| format!("missing ExtractNodeRef for node {nid}"))?;
            let e_chosen = nref.orig_enode;
            let orig = self.egraph.orig_enodes[e_chosen as usize].clone();
            let row = self.egraph.ctors[nref.ctor as usize].rows[nref.row_idx].clone();
            let sig = nref.ctor.sig();
            let skip_prim = nref.ctor.has_embedded_prim();

            if !ready {
                if !in_progress.insert(cls) {
                    return Err(format!("cycle detected while certifying class {cls}"));
                }
                stack.push((cls, true));
                for (arg_i, &arg_sort) in sig.args.iter().enumerate().rev() {
                    if skip_prim && arg_i == 1 {
                        continue;
                    }
                    let raw_val = row.cols.vals[arg_i];
                    if let Some(si) = arg_sort.eq_sort_index() {
                        let ch_ec = self.egraph.uf[si].find_const(raw_val as u32);
                        let ch_cls = bundle.eclass_to_class[si]
                            .get(ch_ec as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| format!("unresolved {arg_sort:?} child eclass {ch_ec}"))?;
                        if in_progress.contains(&ch_cls) {
                            return Err(format!("cycle detected while certifying class {ch_cls}"));
                        }
                        if !self.extracted_cache.contains_key(&ch_cls) {
                            stack.push((ch_cls, false));
                        }
                    } else if arg_sort == Sort::TermVec {
                        let tv_id = self.egraph.term_vec_uf.find_const(raw_val as u32) as usize;
                        let canon_classes = &self
                            .egraph
                            .term_vecs
                            .get(tv_id)
                            .ok_or_else(|| format!("invalid TermVec ID {tv_id}"))?
                            .canon_classes;
                        for &raw_ec in canon_classes.iter().rev() {
                            let ch_ec = self.egraph.uf[0].find_const(raw_ec);
                            let ch_cls = bundle.eclass_to_class[0]
                                .get(ch_ec as usize)
                                .copied()
                                .flatten()
                                .ok_or_else(|| {
                                    format!("unresolved TermVec child eclass {ch_ec}")
                                })?;
                            if in_progress.contains(&ch_cls) {
                                return Err(format!(
                                    "cycle detected while certifying class {ch_cls}"
                                ));
                            }
                            if !self.extracted_cache.contains_key(&ch_cls) {
                                stack.push((ch_cls, false));
                            }
                        }
                    }
                }
                continue;
            }

            in_progress.remove(&cls);

            let prim_str: Option<&str> = if skip_prim {
                let sid = row.cols.vals[1] as usize;
                let s = self
                    .egraph
                    .strings
                    .get(sid)
                    .ok_or_else(|| format!("invalid prim string ID {sid}"))?;
                Some(s.as_str())
            } else {
                None
            };
            let op = nref.ctor.to_checked_op_with_prim(prim_str).ok_or_else(|| {
                format!(
                    "non-checked constructor {} (prim {:?}) in extracted DAG",
                    sig.name, prim_str
                )
            })?;

            let mut ext_children = Vec::with_capacity(sig.args.len());
            let mut child_steps = Vec::with_capacity(sig.args.len());
            let mut orig_child_origins = Vec::with_capacity(sig.args.len());

            for (arg_i, &arg_sort) in sig.args.iter().enumerate() {
                if skip_prim && arg_i == 1 {
                    continue;
                }
                let raw_val = row.cols.vals[arg_i];
                let orig_val = orig.orig_args.vals[arg_i];
                if let Some(si) = arg_sort.eq_sort_index() {
                    let ch_ec = self.egraph.uf[si].find_const(raw_val as u32);
                    let ch_cls = bundle.eclass_to_class[si]
                        .get(ch_ec as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(|| format!("unresolved {arg_sort:?} child eclass {ch_ec}"))?;
                    let (ext_ch, ch_chosen_e, ch_step) = self.extracted_cache[&ch_cls];
                    let orig_ch_e = orig_val as u32;
                    let s_orig_to_chosen = self.prove_enodes_equal(orig_ch_e, ch_chosen_e)?;
                    let s_total = if self.lower_enode(ch_chosen_e)? == ext_ch {
                        s_orig_to_chosen
                    } else {
                        self.emit_trans(s_orig_to_chosen, ch_step)
                    };
                    ext_children.push(ext_ch);
                    child_steps.push(s_total);
                    orig_child_origins.push(NodeOrigin::ENode(orig_ch_e));
                } else if arg_sort == Sort::TermVec {
                    let tv_id = self.egraph.term_vec_uf.find_const(raw_val as u32) as usize;
                    let canon_classes = self.egraph.term_vecs[tv_id].canon_classes.clone();
                    let orig_elems = self.egraph.term_vecs[orig_val as usize].orig_enodes.clone();
                    if canon_classes.len() != orig_elems.len() {
                        return Err("extracted TermVec arity mismatch".into());
                    }
                    let mut elem_ext_nodes = Vec::with_capacity(canon_classes.len());
                    let mut elem_steps = Vec::with_capacity(canon_classes.len());
                    let mut elem_origins = Vec::with_capacity(canon_classes.len());
                    for (&raw_ec, &orig_e) in canon_classes.iter().zip(orig_elems.iter()) {
                        let ch_ec = self.egraph.uf[0].find_const(raw_ec);
                        let ch_cls = bundle.eclass_to_class[0]
                            .get(ch_ec as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| format!("unresolved TermVec child eclass {ch_ec}"))?;
                        let (ext_e, ch_chosen_e, ch_step) = self.extracted_cache[&ch_cls];
                        let s_orig_to_chosen = self.prove_enodes_equal(orig_e, ch_chosen_e)?;
                        let s_total = if self.lower_enode(ch_chosen_e)? == ext_e {
                            s_orig_to_chosen
                        } else {
                            self.emit_trans(s_orig_to_chosen, ch_step)
                        };
                        elem_ext_nodes.push(ext_e);
                        elem_steps.push(s_total);
                        elem_origins.push(NodeOrigin::ENode(orig_e));
                    }
                    let ext_vec = if elem_ext_nodes.is_empty() {
                        self.intern_node(CheckedOp::VecEmpty, &[])
                    } else {
                        self.intern_node(CheckedOp::VecOf, &elem_ext_nodes)
                    };
                    let orig_vec = self.lower_val(Sort::TermVec, orig_val)?.0;
                    let vec_step =
                        self.emit_cong_step(orig_vec, ext_vec, &elem_steps, &elem_origins, None)?;
                    ext_children.push(ext_vec);
                    child_steps.push(vec_step);
                    orig_child_origins.push(NodeOrigin::TermVec(orig_val as u32));
                } else {
                    let (n, o) = self.lower_val(arg_sort, raw_val)?;
                    ext_children.push(n);
                    child_steps.push(self.emit_refl(n));
                    orig_child_origins.push(o);
                }
            }

            let orig_node = self.lower_enode(e_chosen)?;
            let ext_node = self.intern_node(op, &ext_children);
            let step =
                self.emit_cong_step(orig_node, ext_node, &child_steps, &orig_child_origins, None)?;
            self.extracted_cache.insert(cls, (ext_node, e_chosen, step));
            self.extracted_node_origin
                .entry(ext_node)
                .or_insert((e_chosen, step));
        }

        Ok(self.extracted_cache[&start_cls])
    }

    /// Verifies that an emitted fact proof step (`Rule`, `Seed`, or `FactCong` chain) actually
    /// concludes `Holds(want_kind, want_args)` in the replay table, enforcing `pinned` identity
    /// when a helper fact depends on node identity rather than value alone.
    fn assert_fact_step_conclusion(
        &self,
        fact_step: usize,
        want_kind: u16,
        want_args: &[usize],
    ) -> Result<(), String> {
        let mut cur = fact_step;
        let mut cong_chain: Vec<usize> = Vec::new();
        let (base_kind, mut cur_args) = loop {
            let step = self
                .steps
                .get(cur)
                .copied()
                .ok_or_else(|| format!("fact step index {cur} out of range"))?;
            let sargs = &self.step_args[self.step_indptr[cur]..self.step_indptr[cur + 1]];
            match step {
                CertStep::FactCong(inner) => {
                    cong_chain.push(cur);
                    cur = inner;
                }
                CertStep::Seed(sid) => {
                    let seed = self
                        .seeds
                        .get(sid)
                        .copied()
                        .ok_or_else(|| format!("seed index {sid} out of range"))?;
                    let Seed::Fact(kind) = seed else {
                        return Err(format!("expected Seed::Fact at step {cur}, got {seed:?}"));
                    };
                    let args = self.seed_args[self.seed_indptr[sid]..self.seed_indptr[sid + 1]]
                        .to_vec();
                    break (kind, args);
                }
                CertStep::Rule(r, Dir::Fwd) => {
                    let head = self
                        .compiled
                        .table
                        .heads
                        .get(r)
                        .copied()
                        .ok_or_else(|| format!("rule row {r} out of range"))?;
                    let Head::Fact(kind) = head else {
                        return Err(format!("expected Head::Fact at rule row {r}, got {head:?}"));
                    };
                    let np = self.compiled.table.pat_rows[r + 1] - self.compiled.table.pat_rows[r];
                    if sargs.len() < np {
                        return Err(format!("rule row {r} missing bound pattern args"));
                    }
                    let hp = &self.compiled.table.head_args
                        [self.compiled.table.head_indptr[r]..self.compiled.table.head_indptr[r + 1]];
                    let args = hp.iter().map(|&p| sargs[p]).collect();
                    break (kind, args);
                }
                other => {
                    return Err(format!(
                        "step {cur} ({other:?}) does not conclude a helper fact"
                    ));
                }
            }
        };
        if base_kind != want_kind {
            return Err(format!(
                "helper proof concludes fact kind {base_kind}, expected {want_kind}"
            ));
        }
        let is_pinned = self
            .compiled
            .table
            .pinned
            .get(want_kind as usize)
            .copied()
            .unwrap_or(false);
        for cong_step in cong_chain.into_iter().rev() {
            let eq_steps =
                &self.step_args[self.step_indptr[cong_step]..self.step_indptr[cong_step + 1]];
            if eq_steps.len() != cur_args.len() {
                return Err(format!("FactCong step {cong_step} arity mismatch"));
            }
            let mut next_args = Vec::with_capacity(cur_args.len());
            for (j, &eq_s) in eq_steps.iter().enumerate() {
                let (x, y) = match self.steps.get(eq_s).copied() {
                    Some(CertStep::Refl(a)) => (a, a),
                    _ => {
                        return Err(format!(
                            "FactCong step {cong_step} arg {j} requires verified identity equality"
                        ));
                    }
                };
                if x != cur_args[j] || (is_pinned && x != y) {
                    return Err(format!(
                        "FactCong step {cong_step} moved pinned helper arg {j}"
                    ));
                }
                next_args.push(y);
            }
            cur_args = next_args;
        }
        if cur_args.as_slice() != want_args {
            return Err(format!(
                "helper proof concludes args {cur_args:?}, expected {want_args:?}"
            ));
        }
        Ok(())
    }

    /// Builds the finished `(Statement, EquationalCert)` pair with `Statement.terms.root = root`.
    pub fn finish(
        self,
        root: usize,
        sorting: Sorting,
        claims: Vec<Claim>,
        proofs: Vec<usize>,
    ) -> (Statement, EquationalCert, usize, usize) {
        let stmt = Statement {
            terms: CheckedDag {
                root,
                ops: self.ops,
                child_indptr: self.child_indptr,
                child_indices: self.child_indices,
                str_bytes: self.str_bytes,
                str_indptr: self.str_indptr,
            },
            sorting,
            seeds: self.seeds,
            seed_indptr: self.seed_indptr,
            seed_args: self.seed_args,
            claims,
        };
        let cert = EquationalCert {
            steps: self.steps,
            step_indptr: self.step_indptr,
            step_args: self.step_args,
            proofs,
        };
        (stmt, cert, self.input_unions_used, self.input_facts_used)
    }
}

/// Emits and verifies a complete Lean-checked equational certificate proving every root of the
/// extracted `Term` DAG equals its corresponding frozen input root in `egraph`, strictly through
/// [`validate::replay::check_cert`].
pub fn certify_term_extraction(
    egraph: &NativeEGraph,
    frozen: &FrozenPremises,
    bundle: &NativeExtractBundle,
    root_class: usize,
    chosen_by_class: &BTreeMap<usize, usize>,
    input_root_enode: u32,
    contract: TermContract,
) -> Result<(Statement, EquationalCert, ReplayVerdict), CertError> {
    certify_term_extraction_with_source(
        egraph,
        frozen,
        bundle,
        root_class,
        chosen_by_class,
        SourceSpec::FrozenRoot(input_root_enode),
        contract,
    )
}

/// Emits and verifies a Lean-checked equational certificate for an extracted `Term` DAG against
/// either a single frozen pre-rewriting root (`SourceSpec::FrozenRoot`) or a derivation bundle
/// combining frozen primary caller roots with query-proven derived helper outputs
/// (`SourceSpec::DeriveBundle`).
pub fn certify_term_extraction_with_source(
    egraph: &NativeEGraph,
    frozen: &FrozenPremises,
    bundle: &NativeExtractBundle,
    root_class: usize,
    chosen_by_class: &BTreeMap<usize, usize>,
    source: SourceSpec<'_>,
    contract: TermContract,
) -> Result<(Statement, EquationalCert, ReplayVerdict), CertError> {
    let compiled = builtin_replay_table();
    let mut emitter = CertEmitter::new(egraph, frozen, compiled);

    let root_nid = *chosen_by_class
        .get(&root_class)
        .ok_or_else(|| CertError::Emit(format!("missing extracted root class {root_class}")))?;
    let root_nref = *bundle
        .node_refs
        .get(root_nid)
        .ok_or_else(|| CertError::Emit(format!("missing root ExtractNodeRef {root_nid}")))?;
    let chosen_is_bundle = root_nref.ctor == CtorId::TermBundle;

    let mut helper_fact_level: Option<Level> = None;

    let (dag_root, claims, proofs) = match source {
        SourceSpec::DeriveBundle(sources) => {
            if !chosen_is_bundle {
                return Err(CertError::Emit(
                    "DeriveBundle certification requires an extracted TermBundle root".into(),
                ));
            }
            let row = &egraph.ctors[CtorId::TermBundle as usize].rows[root_nref.row_idx];
            let out_tv_id = egraph.term_vec_uf.find_const(row.cols.vals[0] as u32) as usize;
            let out_classes = egraph.term_vecs[out_tv_id].canon_classes.clone();
            if sources.len() != out_classes.len() {
                return Err(CertError::Emit(format!(
                    "derive bundle source arity {} != extracted bundle arity {}",
                    sources.len(),
                    out_classes.len()
                )));
            }
            let mut ext_elem_nodes = Vec::with_capacity(sources.len());
            let mut claims = Vec::with_capacity(sources.len());
            let mut proofs = Vec::with_capacity(sources.len());
            for (&src_spec, &raw_ec) in sources.iter().zip(out_classes.iter()) {
                let ch_ec = egraph.uf[0].find_const(raw_ec);
                let ch_cls = bundle.eclass_to_class[0]
                    .get(ch_ec as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        CertError::Emit(format!("unresolved bundle element eclass {ch_ec}"))
                    })?;
                let (ext_node, e_chosen, step_chosen_to_ext) = emitter
                    .emit_extracted_class(bundle, chosen_by_class, ch_cls)
                    .map_err(CertError::Emit)?;
                let chosen_node = emitter.lower_enode(e_chosen).map_err(CertError::Emit)?;
                match src_spec {
                    BundleElemSource::FrozenRoot(in_e) => {
                        emitter
                            .verify_frozen_enode(in_e)
                            .map_err(CertError::Emit)?;
                        let src_node = emitter.lower_enode(in_e).map_err(CertError::Emit)?;
                        let s_in_to_chosen = emitter
                            .prove_enodes_equal(in_e, e_chosen)
                            .map_err(CertError::Emit)?;
                        let proof_step = if chosen_node == ext_node {
                            s_in_to_chosen
                        } else {
                            emitter.emit_trans(s_in_to_chosen, step_chosen_to_ext)
                        };
                        claims.push(Claim {
                            source: src_node,
                            extracted: ext_node,
                        });
                        proofs.push(proof_step);
                    }
                    BundleElemSource::DerivedHelper {
                        func,
                        caller_arg_enode,
                        witness_id,
                    } => {
                        emitter
                            .verify_frozen_enode(caller_arg_enode)
                            .map_err(CertError::Emit)?;
                        let rec = egraph.fact_witnesses.get(witness_id as usize).ok_or_else(
                            || {
                                CertError::Emit(format!(
                                    "derived helper witness {witness_id} out of range"
                                ))
                            },
                        )?;
                        if !rec.is_func || rec.table_id != func as u8 || rec.orig_args.len != 1 {
                            return Err(CertError::Emit(format!(
                                "derived helper witness {witness_id} does not define {func:?}"
                            )));
                        }
                        let witness_arg_enode = rec.orig_args.vals[0] as u32;
                        let witness_out_enode = rec.orig_out.ok_or_else(|| {
                            CertError::Emit(format!(
                                "derived helper witness {witness_id} missing output enode"
                            ))
                        })? as u32;
                        if func_pinned(func) && witness_arg_enode != caller_arg_enode {
                            return Err(CertError::Emit(format!(
                                "pinned helper {func:?} witness arg {witness_arg_enode} != caller arg {caller_arg_enode}"
                            )));
                        }
                        let fact_step = emitter
                            .emit_fact_witness(witness_id)
                            .map_err(CertError::Emit)?;
                        let fl = emitter
                            .fact_levels
                            .get(&witness_id)
                            .copied()
                            .unwrap_or(Level::Exact);
                        helper_fact_level = Some(match helper_fact_level {
                            Some(prev) => join_level(prev, fl),
                            None => fl,
                        });
                        let caller_arg_node = emitter
                            .lower_enode(caller_arg_enode)
                            .map_err(CertError::Emit)?;
                        let witness_arg_node = emitter
                            .lower_enode(witness_arg_enode)
                            .map_err(CertError::Emit)?;
                        let witness_out_node = emitter
                            .lower_enode(witness_out_enode)
                            .map_err(CertError::Emit)?;
                        emitter
                            .assert_fact_step_conclusion(
                                fact_step,
                                func_fact_kind(func),
                                &[witness_arg_node, witness_out_node],
                            )
                            .map_err(CertError::Emit)?;
                        if func_pinned(func) && caller_arg_node != witness_arg_node {
                            return Err(CertError::Emit(format!(
                                "pinned helper {func:?} argument node {witness_arg_node} != caller node {caller_arg_node}"
                            )));
                        }
                        if caller_arg_node != witness_arg_node {
                            let arg_step = emitter
                                .prove_enodes_equal(caller_arg_enode, witness_arg_enode)
                                .map_err(CertError::Emit)?;
                            claims.push(Claim {
                                source: caller_arg_node,
                                extracted: witness_arg_node,
                            });
                            proofs.push(arg_step);
                        }
                        let s_out_to_chosen = emitter
                            .prove_enodes_equal(witness_out_enode, e_chosen)
                            .map_err(CertError::Emit)?;
                        let proof_step = if chosen_node == ext_node {
                            s_out_to_chosen
                        } else {
                            emitter.emit_trans(s_out_to_chosen, step_chosen_to_ext)
                        };
                        claims.push(Claim {
                            source: witness_out_node,
                            extracted: ext_node,
                        });
                        proofs.push(proof_step);
                    }
                }
                ext_elem_nodes.push(ext_node);
            }
            let ext_vec = if ext_elem_nodes.is_empty() {
                emitter.intern_node(CheckedOp::VecEmpty, &[])
            } else {
                emitter.intern_node(CheckedOp::VecOf, &ext_elem_nodes)
            };
            let ext_bundle = emitter.intern_node(CheckedOp::TermBundle, &[ext_vec]);
            (ext_bundle, claims, proofs)
        }
        SourceSpec::FrozenRoot(input_root_enode) => {
            emitter
                .verify_frozen_enode(input_root_enode)
                .map_err(CertError::Emit)?;

            let input_is_bundle = egraph
                .orig_enodes
                .get(input_root_enode as usize)
                .is_some_and(|n| n.ctor == CtorId::TermBundle);

            if input_is_bundle && chosen_is_bundle {
                let in_tv_id =
                    egraph.orig_enodes[input_root_enode as usize].orig_args.vals[0] as usize;
                let in_elems = egraph.term_vecs[in_tv_id].orig_enodes.clone();
                let row = &egraph.ctors[CtorId::TermBundle as usize].rows[root_nref.row_idx];
                let out_tv_id = egraph.term_vec_uf.find_const(row.cols.vals[0] as u32) as usize;
                let out_classes = egraph.term_vecs[out_tv_id].canon_classes.clone();
                if in_elems.len() != out_classes.len() {
                    return Err(CertError::Emit(format!(
                        "input bundle arity {} != extracted bundle arity {}",
                        in_elems.len(),
                        out_classes.len()
                    )));
                }
                let mut ext_elem_nodes = Vec::with_capacity(in_elems.len());
                let mut claims = Vec::with_capacity(in_elems.len());
                let mut proofs = Vec::with_capacity(in_elems.len());
                for (&in_e, &raw_ec) in in_elems.iter().zip(out_classes.iter()) {
                    let ch_ec = egraph.uf[0].find_const(raw_ec);
                    let ch_cls = bundle.eclass_to_class[0]
                        .get(ch_ec as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            CertError::Emit(format!("unresolved bundle element eclass {ch_ec}"))
                        })?;
                    let (ext_node, e_chosen, step_chosen_to_ext) = emitter
                        .emit_extracted_class(bundle, chosen_by_class, ch_cls)
                        .map_err(CertError::Emit)?;
                    let src_node = emitter.lower_enode(in_e).map_err(CertError::Emit)?;
                    let s_in_to_chosen = emitter
                        .prove_enodes_equal(in_e, e_chosen)
                        .map_err(CertError::Emit)?;
                    let chosen_node = emitter.lower_enode(e_chosen).map_err(CertError::Emit)?;
                    let proof_step = if chosen_node == ext_node {
                        s_in_to_chosen
                    } else {
                        emitter.emit_trans(s_in_to_chosen, step_chosen_to_ext)
                    };
                    ext_elem_nodes.push(ext_node);
                    claims.push(Claim {
                        source: src_node,
                        extracted: ext_node,
                    });
                    proofs.push(proof_step);
                }
                let ext_vec = if ext_elem_nodes.is_empty() {
                    emitter.intern_node(CheckedOp::VecEmpty, &[])
                } else {
                    emitter.intern_node(CheckedOp::VecOf, &ext_elem_nodes)
                };
                let ext_bundle = emitter.intern_node(CheckedOp::TermBundle, &[ext_vec]);
                (ext_bundle, claims, proofs)
            } else {
                let (ext_node, e_chosen, step_chosen_to_ext) = emitter
                    .emit_extracted_class(bundle, chosen_by_class, root_class)
                    .map_err(CertError::Emit)?;
                let src_node = emitter
                    .lower_enode(input_root_enode)
                    .map_err(CertError::Emit)?;
                let s_in_to_chosen = emitter
                    .prove_enodes_equal(input_root_enode, e_chosen)
                    .map_err(CertError::Emit)?;
                let chosen_node = emitter.lower_enode(e_chosen).map_err(CertError::Emit)?;
                let proof_step = if chosen_node == ext_node {
                    s_in_to_chosen
                } else {
                    emitter.emit_trans(s_in_to_chosen, step_chosen_to_ext)
                };
                (
                    ext_node,
                    vec![Claim {
                        source: src_node,
                        extracted: ext_node,
                    }],
                    vec![proof_step],
                )
            }
        }
    };

    let (stmt, cert, input_unions_used, input_facts_used) =
        emitter.finish(dag_root, Sorting::Term(contract), claims, proofs);
    let step_count = cert.steps.len();
    let claim_levels = check_cert(&stmt, &cert, &compiled.table).map_err(|rejected| {
        let detail = describe_rejected(&stmt, &cert, compiled, rejected);
        CertError::Rejected { rejected, detail }
    })?;
    Ok((
        stmt,
        cert,
        ReplayVerdict {
            claim_levels,
            fact_level: helper_fact_level,
            input_unions_used,
            input_facts_used,
            step_count,
        },
    ))
}

/// Emits and verifies a Lean-checked equational certificate proving two concrete `Term` e-nodes
/// are equivalent under the frozen `TermContract` (verifying `lhs_enode` against `frozen`, and
/// optionally `rhs_enode` when both endpoints are pre-rewriting named inputs).
pub fn certify_enode_pair(
    egraph: &NativeEGraph,
    frozen: &FrozenPremises,
    lhs_enode: u32,
    rhs_enode: u32,
    contract: TermContract,
    verify_rhs_frozen: bool,
) -> Result<(Statement, EquationalCert, ReplayVerdict), CertError> {
    let compiled = builtin_replay_table();
    let mut emitter = CertEmitter::new(egraph, frozen, compiled);
    emitter
        .verify_frozen_enode(lhs_enode)
        .map_err(CertError::Emit)?;
    if verify_rhs_frozen {
        emitter
            .verify_frozen_enode(rhs_enode)
            .map_err(CertError::Emit)?;
    }
    let lhs_node = emitter.lower_enode(lhs_enode).map_err(CertError::Emit)?;
    let rhs_node = emitter.lower_enode(rhs_enode).map_err(CertError::Emit)?;
    let step = emitter
        .prove_enodes_equal(lhs_enode, rhs_enode)
        .map_err(CertError::Emit)?;
    let (stmt, cert, input_unions_used, input_facts_used) = emitter.finish(
        rhs_node,
        Sorting::Term(contract),
        vec![Claim {
            source: lhs_node,
            extracted: rhs_node,
        }],
        vec![step],
    );
    let step_count = cert.steps.len();
    let claim_levels = check_cert(&stmt, &cert, &compiled.table).map_err(|rejected| {
        let detail = describe_rejected(&stmt, &cert, compiled, rejected);
        CertError::Rejected { rejected, detail }
    })?;
    Ok((
        stmt,
        cert,
        ReplayVerdict {
            claim_levels,
            fact_level: None,
            input_unions_used,
            input_facts_used,
            step_count,
        },
    ))
}

/// Returns whether a [`CertError`] represents an explicitly uncertified rule (runtime
/// `rules.register` or Token/Chunk language) rather than a soundness/typing violation.
#[inline]
pub fn is_uncertified(err: &CertError) -> bool {
    matches!(
        err,
        CertError::Rejected {
            rejected: CertRejected {
                fault: CertFault::Uncertified,
                ..
            },
            ..
        }
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::ast::{Expr, RuleSpec};
    use crate::egraph::compile::compile_runtime_native_ruleset;
    use crate::egraph::session::{NativeSession, TypedArg};
    use crate::engine::DEFAULT_SATURATION;
    use crate::validate::kernel::{Aval, DtypeInfo, DtypeKind, ParamContract, ParamPrim};

    fn f32_add_contract(num_leaves: usize) -> TermContract {
        TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: (0..num_leaves)
                .map(|_| Aval {
                    dims: vec![16],
                    dtype: 0,
                })
                .collect(),
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![ParamContract {
                prim: ParamPrim::Binary(BinaryPrim::Add),
                axes: Vec::new(),
                dims: Vec::new(),
                out_dtype: None,
                exponent: 0,
                dot: None,
            }],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        }
    }

    #[test]
    fn lean_replay_verifies_input_union_as_reorders_and_rejects_tampered_cert() {
        let mut sess = NativeSession::new();
        let (a, _ae) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (b, _be) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (ab, abe) = sess
            .intern_node(
                CtorId::TermBinary,
                &[TypedArg::Term(a), TypedArg::Str("add".into()), TypedArg::Term(b), TypedArg::Int(0)],
            )
            .unwrap();
        let (ba, bae) = sess
            .intern_node(
                CtorId::TermBinary,
                &[TypedArg::Term(b), TypedArg::Str("add".into()), TypedArg::Term(a), TypedArg::Int(0)],
            )
            .unwrap();
        assert!(sess.union_premise(Sort::Term, a, b).unwrap());
        let _ = (ab, ba);

        let (stmt, mut cert, verdict) =
            certify_enode_pair(&sess.egraph, &sess.frozen, abe, bae, f32_add_contract(2), true)
                .expect("Lean replay must verify InputUnion-backed congruence");
        assert_eq!(verdict.claim_levels, vec![Level::Reorders]);
        assert_eq!(verdict.input_unions_used, 1);

        // Tampering with the final proof step's target must be rejected by Lean `check_cert`.
        cert.proofs[0] = 0;
        let rej = check_cert(&stmt, &cert, &builtin_replay_table().table)
            .expect_err("tampered proof step must fail Lean check_cert");
        assert_eq!(rej.fault, CertFault::Claim);

        // Tampering with a witness's InputUnion index or operand against frozen premises must be
        // rejected before Statement.seeds admits it.
        let saved_reason = std::mem::replace(
            &mut sess.egraph.proof_edges[0].reason,
            UnionReason::InputUnion { union_idx: 99 },
        );
        let bad_idx_res =
            certify_enode_pair(&sess.egraph, &sess.frozen, abe, bae, f32_add_contract(2), true);
        sess.egraph.proof_edges[0].reason = saved_reason;
        assert!(
            bad_idx_res.is_err(),
            "out-of-range InputUnion index must be rejected against frozen premises"
        );
        let mut bad_frozen = sess.frozen.clone();
        bad_frozen.unions[0].2 = abe;
        assert!(
            certify_enode_pair(&sess.egraph, &bad_frozen, abe, bae, f32_add_contract(2), true)
                .is_err(),
            "mismatched InputUnion operand must be rejected against frozen premises"
        );
    }

    #[test]
    fn lean_replay_reports_uncertified_for_runtime_experimental_rules() {
        let mut sess = NativeSession::new();
        let (a, ae) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (b, be) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (_, _) = (a, b);
        let spec = RuleSpec::rewrite(
            Expr::call("TermLeaf", vec![Expr::int(0)]),
            Expr::call("TermLeaf", vec![Expr::int(1)]),
            vec![],
        );
        let runtime_rs =
            compile_runtime_native_ruleset("rs_runtime_test", &[(spec, BTreeMap::new())])
                .expect("compile runtime rule");
        let _ = sess
            .saturate_term_region(&[], &[("runtime", &runtime_rs)], 2, 1, DEFAULT_SATURATION)
            .expect("saturate runtime rule");
        assert_eq!(
            sess.egraph.uf[0].find_const(a),
            sess.egraph.uf[0].find_const(b)
        );
        let err = certify_enode_pair(&sess.egraph, &sess.frozen, ae, be, f32_add_contract(2), true)
            .expect_err("runtime rule must not be accepted as certified");
        assert!(
            is_uncertified(&err),
            "expected CertFault::Uncertified, got {err:?}"
        );
    }

    #[test]
    fn lean_replay_rejects_reorders_through_narrowing_converted_positive_guard_divisor() {
        // Real replay witness for narrowing conversion underflow:
        // float32(2^-30) is seeded positive_guard; rs_moments propagates positive_guard across
        // convert(float32 -> float16), which underflows to +0.0. PositiveGuard must NOT serve as
        // nonzero evidence for Reorders congruence through div's divisor.
        let mut sess = NativeSession::new();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (lit0, _) = sess.intern_node(CtorId::TermLiteral, &[TypedArg::Int(0)]).unwrap();
        let (lit1, _) = sess.intern_node(CtorId::TermLiteral, &[TypedArg::Int(1)]).unwrap();
        // Param 0 = convert to float16, Param 1 = div.
        let (c0, _) = sess
            .intern_node(CtorId::TermConvert, &[TypedArg::Term(lit0), TypedArg::Int(0)])
            .unwrap();
        let (c1, _) = sess
            .intern_node(CtorId::TermConvert, &[TypedArg::Term(lit1), TypedArg::Int(0)])
            .unwrap();
        let (_, d0_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[TypedArg::Term(x), TypedArg::Str("div".into()), TypedArg::Term(c0), TypedArg::Int(1)],
            )
            .unwrap();
        let (_, d1_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[TypedArg::Term(x), TypedArg::Str("div".into()), TypedArg::Term(c1), TypedArg::Int(1)],
            )
            .unwrap();
        sess.add_rel(crate::schema::RelId::PositiveGuard, &[TypedArg::Term(lit0)])
            .unwrap();
        let derive_sets = crate::egraph::compile::builtin_derive_rulesets();
        let _ = sess
            .saturate_rulesets(
                &[],
                &[("rs_moment_walking", &derive_sets["rs_moment_walking"])],
                8,
                4,
                DEFAULT_SATURATION,
            )
            .unwrap();
        assert!(
            sess.check_rel(crate::schema::RelId::PositiveGuard, &[TypedArg::Term(c0)])
                .unwrap(),
            "rs_moments propagates positive_guard through convert"
        );
        assert!(sess.union_premise(Sort::Term, c0, c1).unwrap());

        let contract = TermContract {
            dtypes: vec![
                DtypeInfo { kind: DtypeKind::Float, bits: 32, real: 0 },
                DtypeInfo { kind: DtypeKind::Float, bits: 16, real: 1 },
            ],
            bool_dtype: 0,
            leaves: vec![Aval { dims: vec![16], dtype: 1 }],
            literals: vec![
                Aval { dims: vec![16], dtype: 0 },
                Aval { dims: vec![16], dtype: 0 },
            ],
            states: Vec::new(),
            params: vec![
                ParamContract {
                    prim: ParamPrim::Convert,
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: Some(1),
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Div),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let err = certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, contract, true)
            .expect_err("narrowing converted positive_guard must not justify Reorders div divisor");
        assert!(
            matches!(
                err,
                CertError::Rejected {
                    rejected: CertRejected {
                        fault: CertFault::Level,
                        ..
                    },
                    ..
                }
            ),
            "expected CertFault::Level on narrowing positive_guard divisor, got {err:?}"
        );
    }

    #[test]
    fn lean_replay_rejects_tampered_input_seed_index_and_operand() {
        let mut sess = NativeSession::new();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (y, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (z, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let (_, d0_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[TypedArg::Term(x), TypedArg::Str("div".into()), TypedArg::Term(y), TypedArg::Int(0)],
            )
            .unwrap();
        let (_, d1_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[TypedArg::Term(x), TypedArg::Str("div".into()), TypedArg::Term(z), TypedArg::Int(0)],
            )
            .unwrap();
        sess.add_rel(crate::schema::RelId::Positive, &[TypedArg::Term(y)])
            .unwrap();
        assert!(sess.union_premise(Sort::Term, y, z).unwrap());

        let div_contract = || TermContract {
            dtypes: vec![DtypeInfo { kind: DtypeKind::Float, bits: 32, real: 0 }],
            bool_dtype: 0,
            leaves: (0..3).map(|_| Aval { dims: vec![16], dtype: 0 }).collect(),
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![ParamContract {
                prim: ParamPrim::Binary(BinaryPrim::Div),
                axes: Vec::new(),
                dims: Vec::new(),
                out_dtype: None,
                exponent: 0,
                dot: None,
            }],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let (_, _, ok_v) =
            certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, div_contract(), true)
                .expect("valid positive seed must justify Reorders div divisor");
        assert_eq!(ok_v.claim_levels, vec![Level::Reorders]);
        assert_eq!(ok_v.input_facts_used, 1);

        // Changing seed_idx or seed operand in the witness must fail frozen-premise validation.
        let saved_kind = std::mem::replace(
            &mut sess.egraph.fact_witnesses[0].kind,
            FactWitness::InputSeed { seed_idx: 42 },
        );
        let bad_seed_res =
            certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, div_contract(), true);
        sess.egraph.fact_witnesses[0].kind = saved_kind;
        assert!(bad_seed_res.is_err());
        let mut bad_frozen_operand = sess.frozen.clone();
        bad_frozen_operand.seeds[0].orig_args.vals[0] = d0_e as Val;
        assert!(
            certify_enode_pair(&sess.egraph, &bad_frozen_operand, d0_e, d1_e, div_contract(), true)
                .is_err()
        );
    }

    #[test]
    fn lean_replay_rejects_same_id_mutated_scalar_pool_payloads() {
        let mut sess = NativeSession::new();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (y, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (z, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let (_, d0_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(x),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(y),
                    TypedArg::Int(0),
                ],
            )
            .unwrap();
        let (_, d1_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(x),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(z),
                    TypedArg::Int(0),
                ],
            )
            .unwrap();
        sess.add_rel(crate::schema::RelId::Positive, &[TypedArg::Term(y)])
            .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(y)],
            &TypedArg::IntVec(vec![16]),
        )
        .unwrap();
        assert!(sess.union_premise(Sort::Term, y, z).unwrap());

        let div_contract = || TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: (0..3).map(|_| Aval { dims: vec![16], dtype: 0 }).collect(),
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![ParamContract {
                prim: ParamPrim::Binary(BinaryPrim::Div),
                axes: Vec::new(),
                dims: Vec::new(),
                out_dtype: None,
                exponent: 0,
                dot: None,
            }],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        assert!(
            certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, div_contract(), true)
                .is_ok()
        );

        // 1. Mutating an embedded primitive string under the same interned ID must fail.
        let prim_sid = sess.egraph.orig_enodes[d0_e as usize].orig_args.vals[1] as usize;
        let saved_prim = std::mem::replace(&mut sess.egraph.strings[prim_sid], "add".into());
        let bad_prim =
            certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, div_contract(), true);
        sess.egraph.strings[prim_sid] = saved_prim;
        assert!(
            bad_prim.is_err(),
            "mutated embedded primitive string under same ID must be rejected"
        );

        // 2. Mutating an I64Vec shape seed payload under the same interned ID must fail.
        let shape_fw = sess
            .egraph
            .lookup_func_with_witness(FuncId::Shape, &[y as Val])
            .expect("shape seed must exist")
            .1;
        let shape_vid = sess.egraph.fact_witnesses[shape_fw as usize]
            .orig_out
            .expect("shape witness orig_out") as usize;
        let saved_vec = std::mem::replace(&mut sess.egraph.i64_vecs[shape_vid], vec![999]);
        let compiled = builtin_replay_table();
        let mut emitter = CertEmitter::new(&sess.egraph, &sess.frozen, compiled);
        let bad_shape = emitter.emit_fact_witness(shape_fw);
        sess.egraph.i64_vecs[shape_vid] = saved_vec;
        assert!(
            bad_shape.is_err(),
            "mutated I64Vec shape payload under same ID must be rejected"
        );
    }

    #[test]
    fn deep_derived_nonzero_fact_chain_runs_iteratively_on_small_stack() {
        // 800-deep `TermShaped` chain propagating `Nonzero` via `rs_derived_shapes` and used as a
        // `div` divisor under a `Reorders` InputUnion, certified on a tight 512 KiB thread stack.
        // Exercises derived-fact dependency resolution iteratively (no recursion per fact depth).
        const DEPTH: usize = 800;
        let _ = builtin_replay_table();
        let _ = crate::egraph::compile::builtin_derive_rulesets();
        let handle = std::thread::Builder::new()
            .name("deep-derived-nonzero".into())
            .stack_size(512 * 1024)
            .spawn(move || {
                let mut sess = NativeSession::new();
                let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
                let (y, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
                let (z, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
                sess.add_rel(crate::schema::RelId::Nonzero, &[TypedArg::Term(y)])
                    .unwrap();
                let mut cur = y;
                for _ in 0..DEPTH {
                    let (next, _) = sess
                        .intern_node(
                            CtorId::TermShaped,
                            &[
                                TypedArg::Term(cur),
                                TypedArg::Str("broadcast_in_dim".into()),
                                TypedArg::Int(1),
                            ],
                        )
                        .unwrap();
                    cur = next;
                }
                let derive_sets = crate::egraph::compile::builtin_derive_rulesets();
                let mut cursor = 0u32;
                let mut buf = crate::egraph::ematch::MatchBuffer::default();
                let _ = crate::egraph::ematch::saturate_ruleset(
                    &mut sess.egraph,
                    &derive_sets["rs_derived_shapes"],
                    &mut cursor,
                    usize::MAX,
                    usize::MAX,
                    &mut buf,
                );
                assert!(
                    sess.check_rel(crate::schema::RelId::Nonzero, &[TypedArg::Term(cur)])
                        .unwrap(),
                    "Nonzero must propagate through all {DEPTH} TermShaped steps"
                );
                let (_, d0_e) = sess
                    .intern_node(
                        CtorId::TermBinary,
                        &[
                            TypedArg::Term(x),
                            TypedArg::Str("div".into()),
                            TypedArg::Term(cur),
                            TypedArg::Int(0),
                        ],
                    )
                    .unwrap();
                let (_, d1_e) = sess
                    .intern_node(
                        CtorId::TermBinary,
                        &[
                            TypedArg::Term(x),
                            TypedArg::Str("div".into()),
                            TypedArg::Term(z),
                            TypedArg::Int(0),
                        ],
                    )
                    .unwrap();
                assert!(sess.union_premise(Sort::Term, cur, z).unwrap());

                let contract = TermContract {
                    dtypes: vec![DtypeInfo {
                        kind: DtypeKind::Float,
                        bits: 32,
                        real: 0,
                    }],
                    bool_dtype: 0,
                    leaves: (0..3).map(|_| Aval { dims: vec![16], dtype: 0 }).collect(),
                    literals: Vec::new(),
                    states: Vec::new(),
                    params: vec![
                        ParamContract {
                            prim: ParamPrim::Binary(BinaryPrim::Div),
                            axes: Vec::new(),
                            dims: Vec::new(),
                            out_dtype: None,
                            exponent: 0,
                            dot: None,
                        },
                        ParamContract {
                            prim: ParamPrim::Shaped(
                                crate::validate::kernel::ShapedPrim::BroadcastInDim,
                            ),
                            axes: vec![0],
                            dims: vec![16],
                            out_dtype: None,
                            exponent: 0,
                            dot: None,
                        },
                    ],
                    roots: Vec::new(),
                    trailing_roots: true,
                    rescaled: Vec::new(),
                    markers: false,
                    root_sides: None,
                };
                let (_, _, verdict) =
                    certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, contract, true)
                        .expect("800-deep derived Nonzero chain must certify iteratively on 512 KiB stack");
                assert_eq!(verdict.claim_levels, vec![Level::Reorders]);
                assert_eq!(verdict.input_facts_used, 1);
                assert_eq!(verdict.input_unions_used, 1);
                assert!(verdict.step_count >= DEPTH);
            })
            .expect("spawn deep-derived-nonzero thread");
        handle.join().expect("deep-derived-nonzero thread panicked");
    }

    #[test]
    fn phase_distribute_over_boolean_and_stays_exact_in_lean_replay() {
        use crate::egraph::compile::builtin_derive_rulesets;
        use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
        use crate::validate::kernel::{Aval, DtypeInfo, DtypeKind, ParamContract};

        let mut sess = NativeSession::new();
        let (a, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (b, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (and_ab, and_ab_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(a),
                    TypedArg::Str("and".into()),
                    TypedArg::Term(b),
                    TypedArg::Int(0),
                ],
            )
            .unwrap();
        let (_, stepped_and_e) = sess
            .intern_node(CtorId::TermStepped, &[TypedArg::Term(and_ab)])
            .unwrap();
        let derive = builtin_derive_rulesets();
        let mut cur = 0u32;
        let mut buf = MatchBuffer::default();
        let _ = saturate_ruleset(
            &mut sess.egraph,
            &derive["rs_phase_distribute"],
            &mut cur,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );
        let contract = TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Bool,
                bits: 1,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: (0..2).map(|_| Aval { dims: vec![4], dtype: 0 }).collect(),
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![ParamContract {
                prim: ParamPrim::Binary(BinaryPrim::And),
                axes: Vec::new(),
                dims: Vec::new(),
                out_dtype: None,
                exponent: 0,
                dot: None,
            }],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: true,
            root_sides: None,
        };
        let (_, _, verdict) =
            certify_enode_pair(&sess.egraph, &sess.frozen, stepped_and_e, and_ab_e, contract, true)
                .expect("exact phase distribution over boolean And must certify in Lean replay");
        assert_eq!(verdict.claim_levels, vec![Level::Exact]);
    }

    #[test]
    fn congruent_hit_synth_stepped_leaf_bridges_cleanly() {
        use crate::egraph::compile::builtin_derive_rulesets;
        use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
        use crate::validate::kernel::{Aval, DtypeInfo, DtypeKind, ParamContract};

        // Pre-saturate `stepped(leaf(0)) == leaf(0)` so `leaf(0)` is the representative of the
        // class containing `stepped(leaf(0))`, then distribute `stepped(select(leaf(0), leaf(1),
        // leaf(2))) -> select(stepped(leaf(0)), stepped(leaf(1)), stepped(leaf(2)))` so the RHS
        // hits the already-existing congruent `select(leaf(0), leaf(1), leaf(2))` whose child is
        // `TermLeaf` rather than `TermStepped`.
        let mut sess = NativeSession::new();
        let (c, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (y, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let _ = sess
            .intern_node(CtorId::TermStepped, &[TypedArg::Term(c)])
            .unwrap();
        let _ = sess
            .intern_node(CtorId::TermStepped, &[TypedArg::Term(x)])
            .unwrap();
        let _ = sess
            .intern_node(CtorId::TermStepped, &[TypedArg::Term(y)])
            .unwrap();
        let derive = builtin_derive_rulesets();
        let mut cur = 0u32;
        let mut buf = MatchBuffer::default();
        let _ = saturate_ruleset(
            &mut sess.egraph,
            &derive["rs_phase_distribute"],
            &mut cur,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );
        let (sel, sel_e) = sess
            .intern_node(
                CtorId::TermSelect,
                &[TypedArg::Term(c), TypedArg::Term(x), TypedArg::Term(y)],
            )
            .unwrap();
        let (_, stepped_sel_e) = sess
            .intern_node(CtorId::TermStepped, &[TypedArg::Term(sel)])
            .unwrap();
        let mut cur2 = 0u32;
        let _ = saturate_ruleset(
            &mut sess.egraph,
            &derive["rs_phase_distribute"],
            &mut cur2,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );
        let contract = TermContract {
            dtypes: vec![
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 32,
                    real: 0,
                },
                DtypeInfo {
                    kind: DtypeKind::Bool,
                    bits: 1,
                    real: 1,
                },
            ],
            bool_dtype: 1,
            leaves: vec![
                Aval { dims: vec![4], dtype: 1 },
                Aval { dims: vec![4], dtype: 0 },
                Aval { dims: vec![4], dtype: 0 },
            ],
            literals: Vec::new(),
            states: Vec::new(),
            params: Vec::<ParamContract>::new(),
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: true,
            root_sides: None,
        };
        let (_, _, verdict) =
            certify_enode_pair(&sess.egraph, &sess.frozen, stepped_sel_e, sel_e, contract, true)
                .expect("congruent-hit SynthCtor(TermStepped) vs ENode(TermLeaf) must certify");
        assert_eq!(verdict.claim_levels, vec![Level::Exact]);
    }

    #[test]
    fn unguarded_softmax_div_certifies_via_unsigned_nonneg_on_both_sides() {
        use crate::egraph::compile::builtin_derive_rulesets;
        use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
        use crate::validate::kernel::{
            Aval, DtypeInfo, DtypeKind, ParamContract, ParamPrim, ReducePrim, ShapedPrim,
            UnaryPrim,
        };

        // End-to-end replay witness matching unguarded floored/unfloored softmax finish:
        //   finished(summed / broadcast(sum(exp(x)))) == state(0, 0) / broadcast(state(1, 0))
        // Neither divisor carries `nonzero` (all -inf rows yield +0.0 when floored), yet both
        // sides are real `unsigned_nonneg` (`no_neg_zero`), so Lean `check_cert` accepts `Div`.
        let mut sess = NativeSession::new();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (num_src, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (exp_x, _) = sess
            .intern_node(
                CtorId::TermUnary,
                &[TypedArg::Term(x), TypedArg::Str("exp".into()), TypedArg::Int(0)],
            )
            .unwrap();
        let (total, _) = sess
            .intern_node(
                CtorId::TermReduce,
                &[
                    TypedArg::Term(exp_x),
                    TypedArg::Str("sum".into()),
                    TypedArg::IntVec(vec![1]),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();
        let (bcast_total, _) = sess
            .intern_node(
                CtorId::TermShaped,
                &[
                    TypedArg::Term(total),
                    TypedArg::Str("broadcast_in_dim".into()),
                    TypedArg::Int(2),
                ],
            )
            .unwrap();
        let (div_term, _) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(num_src),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(bcast_total),
                    TypedArg::Int(3),
                ],
            )
            .unwrap();
        let (_, finished_div_e) = sess
            .intern_node(CtorId::TermFinished, &[TypedArg::Term(div_term)])
            .unwrap();

        // Seed dtype("float32") on exp_x and local walked sum facts for `num_src` (slot 0) and
        // `total` (slot 1), plus `state(0, 0) / broadcast(state(1, 0))`.
        sess.set_fact(
            FuncId::Dtype,
            &[TypedArg::Term(exp_x)],
            &TypedArg::Str("float32".into()),
        )
        .unwrap();
        sess.add_rel(RelId::Summed, &[TypedArg::Term(num_src)])
            .unwrap();
        sess.add_rel(RelId::LocalOf, &[TypedArg::Term(num_src)])
            .unwrap();
        sess.set_fact(FuncId::Slot, &[TypedArg::Term(num_src)], &TypedArg::Int(0))
            .unwrap();
        sess.add_rel(RelId::Summed, &[TypedArg::Term(total)])
            .unwrap();
        sess.add_rel(RelId::LocalOf, &[TypedArg::Term(total)])
            .unwrap();
        sess.set_fact(FuncId::Slot, &[TypedArg::Term(total)], &TypedArg::Int(1))
            .unwrap();

        let (st0, _) = sess
            .intern_node(CtorId::TermState, &[TypedArg::Int(0), TypedArg::Int(0)])
            .unwrap();
        let (st1, _) = sess
            .intern_node(CtorId::TermState, &[TypedArg::Int(1), TypedArg::Int(0)])
            .unwrap();
        let (bcast_st1, _) = sess
            .intern_node(
                CtorId::TermShaped,
                &[
                    TypedArg::Term(st1),
                    TypedArg::Str("broadcast_in_dim".into()),
                    TypedArg::Int(2),
                ],
            )
            .unwrap();
        let (_, target_div_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(st0),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(bcast_st1),
                    TypedArg::Int(3),
                ],
            )
            .unwrap();

        let derive = builtin_derive_rulesets();
        let mut c_p = 0u32;
        let mut c_d = 0u32;
        let mut buf = MatchBuffer::default();
        for _ in 0..8 {
            let r1 = saturate_ruleset(
                &mut sess.egraph,
                &derive["rs_phase_distribute"],
                &mut c_p,
                usize::MAX,
                usize::MAX,
                &mut buf,
            );
            let r2 = saturate_ruleset(
                &mut sess.egraph,
                &derive["rs_decoupled"],
                &mut c_d,
                usize::MAX,
                usize::MAX,
                &mut buf,
            );
            if !r1.changed && !r2.changed {
                break;
            }
        }

        let contract = TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: vec![
                Aval { dims: vec![4, 8], dtype: 0 },
                Aval { dims: vec![4, 2], dtype: 0 },
            ],
            literals: Vec::new(),
            states: vec![
                Aval { dims: vec![4, 2], dtype: 0 },
                Aval { dims: vec![4], dtype: 0 },
            ],
            params: vec![
                ParamContract {
                    prim: ParamPrim::Unary(UnaryPrim::Exp),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Reduce(ReducePrim::Sum),
                    axes: vec![1],
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Shaped(ShapedPrim::BroadcastInDim),
                    axes: vec![0],
                    dims: vec![4, 2],
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Div),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: true,
            root_sides: None,
        };
        let (_, _, verdict) = certify_enode_pair(
            &sess.egraph,
            &sess.frozen,
            finished_div_e,
            target_div_e,
            contract,
            true,
        )
        .expect("unguarded softmax division must certify via unsigned_nonneg on both sides");
        assert_eq!(verdict.claim_levels, vec![Level::Reorders]);
    }

    #[test]
    fn unsigned_nonneg_handles_repeated_child_mul_and_deep_chain_on_small_stack() {
        use crate::egraph::compile::builtin_derive_rulesets;
        use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
        use crate::validate::kernel::{
            Aval, DtypeInfo, DtypeKind, ParamContract, ParamPrim, ReducePrim, ShapedPrim,
            UnaryPrim,
        };

        // 1. Repeated-child `sum(mul(exp(x), exp(x)))` exercises duplicate bound `UnsignedNonneg`
        //    guards discharged by the same cached proof step.
        let mut sess = NativeSession::new();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (num_src, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (exp_x, _) = sess
            .intern_node(
                CtorId::TermUnary,
                &[TypedArg::Term(x), TypedArg::Str("exp".into()), TypedArg::Int(0)],
            )
            .unwrap();
        let (mul_sq, _) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(exp_x),
                    TypedArg::Str("mul".into()),
                    TypedArg::Term(exp_x),
                    TypedArg::Int(4),
                ],
            )
            .unwrap();
        let (total, _) = sess
            .intern_node(
                CtorId::TermReduce,
                &[
                    TypedArg::Term(mul_sq),
                    TypedArg::Str("sum".into()),
                    TypedArg::IntVec(vec![1]),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();
        let (bcast_total, _) = sess
            .intern_node(
                CtorId::TermShaped,
                &[
                    TypedArg::Term(total),
                    TypedArg::Str("broadcast_in_dim".into()),
                    TypedArg::Int(2),
                ],
            )
            .unwrap();
        let (div_term, _) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(num_src),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(bcast_total),
                    TypedArg::Int(3),
                ],
            )
            .unwrap();
        let (_, finished_div_e) = sess
            .intern_node(CtorId::TermFinished, &[TypedArg::Term(div_term)])
            .unwrap();
        sess.set_fact(FuncId::Dtype, &[TypedArg::Term(exp_x)], &TypedArg::Str("float32".into()))
            .unwrap();
        sess.add_rel(RelId::Summed, &[TypedArg::Term(num_src)]).unwrap();
        sess.add_rel(RelId::LocalOf, &[TypedArg::Term(num_src)]).unwrap();
        sess.set_fact(FuncId::Slot, &[TypedArg::Term(num_src)], &TypedArg::Int(0)).unwrap();
        sess.add_rel(RelId::Summed, &[TypedArg::Term(total)]).unwrap();
        sess.add_rel(RelId::LocalOf, &[TypedArg::Term(total)]).unwrap();
        sess.set_fact(FuncId::Slot, &[TypedArg::Term(total)], &TypedArg::Int(1)).unwrap();

        let (st0, _) = sess
            .intern_node(CtorId::TermState, &[TypedArg::Int(0), TypedArg::Int(0)])
            .unwrap();
        let (st1, _) = sess
            .intern_node(CtorId::TermState, &[TypedArg::Int(1), TypedArg::Int(0)])
            .unwrap();
        let (bcast_st1, _) = sess
            .intern_node(
                CtorId::TermShaped,
                &[
                    TypedArg::Term(st1),
                    TypedArg::Str("broadcast_in_dim".into()),
                    TypedArg::Int(2),
                ],
            )
            .unwrap();
        let (_, target_div_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(st0),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(bcast_st1),
                    TypedArg::Int(3),
                ],
            )
            .unwrap();
        let derive = builtin_derive_rulesets();
        let mut c_p = 0u32;
        let mut c_d = 0u32;
        let mut buf = MatchBuffer::default();
        for _ in 0..8 {
            let r1 = saturate_ruleset(
                &mut sess.egraph,
                &derive["rs_phase_distribute"],
                &mut c_p,
                usize::MAX,
                usize::MAX,
                &mut buf,
            );
            let r2 = saturate_ruleset(
                &mut sess.egraph,
                &derive["rs_decoupled"],
                &mut c_d,
                usize::MAX,
                usize::MAX,
                &mut buf,
            );
            if !r1.changed && !r2.changed {
                break;
            }
        }
        let contract = TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: vec![
                Aval { dims: vec![4, 8], dtype: 0 },
                Aval { dims: vec![4, 2], dtype: 0 },
            ],
            literals: Vec::new(),
            states: vec![
                Aval { dims: vec![4, 2], dtype: 0 },
                Aval { dims: vec![4], dtype: 0 },
            ],
            params: vec![
                ParamContract {
                    prim: ParamPrim::Unary(UnaryPrim::Exp),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Reduce(ReducePrim::Sum),
                    axes: vec![1],
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Shaped(ShapedPrim::BroadcastInDim),
                    axes: vec![0],
                    dims: vec![4, 2],
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Div),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Mul),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: true,
            root_sides: None,
        };
        let (_, _, verdict) = certify_enode_pair(
            &sess.egraph,
            &sess.frozen,
            finished_div_e,
            target_div_e,
            contract,
            true,
        )
        .expect("repeated-child mul(exp_x, exp_x) must discharge both unsigned_nonneg guards");
        assert_eq!(verdict.claim_levels, vec![Level::Reorders]);

        // 2. 800-deep `broadcast(broadcast(...exp(y)...))` on a 512 KiB stack must certify
        //    iteratively with zero Nonzero seed.
        let handle = std::thread::Builder::new()
            .name("deep-unsigned-nonneg".into())
            .stack_size(512 * 1024)
            .spawn(|| {
                const DEPTH: usize = 800;
                let mut sess = NativeSession::new();
                let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
                let (y, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
                let (exp_y, _) = sess
                    .intern_node(
                        CtorId::TermUnary,
                        &[TypedArg::Term(y), TypedArg::Str("exp".into()), TypedArg::Int(2)],
                    )
                    .unwrap();
                sess.set_fact(
                    FuncId::Dtype,
                    &[TypedArg::Term(exp_y)],
                    &TypedArg::Str("float32".into()),
                )
                .unwrap();
                let mut cur = exp_y;
                for _ in 0..DEPTH {
                    let (next, _) = sess
                        .intern_node(
                            CtorId::TermShaped,
                            &[
                                TypedArg::Term(cur),
                                TypedArg::Str("broadcast_in_dim".into()),
                                TypedArg::Int(1),
                            ],
                        )
                        .unwrap();
                    cur = next;
                }
                let (_, d0_e) = sess
                    .intern_node(
                        CtorId::TermBinary,
                        &[
                            TypedArg::Term(x),
                            TypedArg::Str("div".into()),
                            TypedArg::Term(cur),
                            TypedArg::Int(0),
                        ],
                    )
                    .unwrap();
                let (_, d1_e) = sess
                    .intern_node(
                        CtorId::TermBinary,
                        &[
                            TypedArg::Term(x),
                            TypedArg::Str("div".into()),
                            TypedArg::Term(exp_y),
                            TypedArg::Int(0),
                        ],
                    )
                    .unwrap();
                assert!(sess.union_premise(Sort::Term, cur, exp_y).unwrap());

                let contract = TermContract {
                    dtypes: vec![DtypeInfo {
                        kind: DtypeKind::Float,
                        bits: 32,
                        real: 0,
                    }],
                    bool_dtype: 0,
                    leaves: (0..2).map(|_| Aval { dims: vec![16], dtype: 0 }).collect(),
                    literals: Vec::new(),
                    states: Vec::new(),
                    params: vec![
                        ParamContract {
                            prim: ParamPrim::Binary(BinaryPrim::Div),
                            axes: Vec::new(),
                            dims: Vec::new(),
                            out_dtype: None,
                            exponent: 0,
                            dot: None,
                        },
                        ParamContract {
                            prim: ParamPrim::Shaped(ShapedPrim::BroadcastInDim),
                            axes: vec![0],
                            dims: vec![16],
                            out_dtype: None,
                            exponent: 0,
                            dot: None,
                        },
                        ParamContract {
                            prim: ParamPrim::Unary(UnaryPrim::Exp),
                            axes: Vec::new(),
                            dims: Vec::new(),
                            out_dtype: None,
                            exponent: 0,
                            dot: None,
                        },
                    ],
                    roots: Vec::new(),
                    trailing_roots: true,
                    rescaled: Vec::new(),
                    markers: false,
                    root_sides: None,
                };
                let (_, _, verdict) =
                    certify_enode_pair(&sess.egraph, &sess.frozen, d0_e, d1_e, contract, true)
                        .expect("800-deep unsigned_nonneg chain must certify iteratively on 512 KiB stack");
                assert_eq!(verdict.claim_levels, vec![Level::Reorders]);
                assert!(verdict.step_count >= DEPTH);
            })
            .expect("spawn deep-unsigned-nonneg thread");
        handle.join().expect("deep-unsigned-nonneg thread panicked");
    }

    #[test]
    fn convert_bool_sum_denominator_certifies_extracted_reorders_div() {
        use crate::egraph::bridge::{NativePricingFacts, build_native_priced_term_graph};
        use crate::egraph::compile::builtin_term_rulesets;
        use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
        use crate::pricing::{
            LeafPriceInfo, ParamPriceInfo, PriceSchedule, RegionPriceSpec, ShapedParamKind,
        };
        use crate::validate::kernel::{
            Aval, DtypeInfo, DtypeKind, ParamContract, ParamPrim, ReducePrim, ShapedPrim,
            UnaryPrim,
        };
        use rime_facts::catalog::target_by_generation;
        use rime_facts::op_work::FormsTable;
        use rime_facts::work::PricedTarget;

        // 1. Positive witness: tie-count denominator `div(num, sum(convert(eq(abs(x), reshape(m_in)), f32)))`
        //    under `InputUnion(max(abs(x)), m_in)` where extraction substitutes `max(abs(x))` for
        //    `m_in`, synthesizing a fresh extracted `convert(eq(...))` node that was never an OrigENode.
        let mut sess = NativeSession::new();
        let (x, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (num, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (m_in, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let (abs_x, _) = sess
            .intern_node(
                CtorId::TermUnary,
                &[TypedArg::Term(x), TypedArg::Str("abs".into()), TypedArg::Int(0)],
            )
            .unwrap();
        let (max_abs, max_abs_e) = sess
            .intern_node(
                CtorId::TermReduce,
                &[
                    TypedArg::Term(abs_x),
                    TypedArg::Str("max".into()),
                    TypedArg::IntVec(vec![1]),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();
        let (m_reshaped, _) = sess
            .intern_node(
                CtorId::TermShaped,
                &[
                    TypedArg::Term(m_in),
                    TypedArg::Str("reshape".into()),
                    TypedArg::Int(2),
                ],
            )
            .unwrap();
        let (eq_mask, _) = sess
            .intern_node(
                CtorId::TermCompare,
                &[
                    TypedArg::Term(abs_x),
                    TypedArg::Str("eq".into()),
                    TypedArg::Term(m_reshaped),
                    TypedArg::Int(3),
                ],
            )
            .unwrap();
        let (mask_f32, _) = sess
            .intern_node(CtorId::TermConvert, &[TypedArg::Term(eq_mask), TypedArg::Int(4)])
            .unwrap();
        let (denom, _) = sess
            .intern_node(
                CtorId::TermReduce,
                &[
                    TypedArg::Term(mask_f32),
                    TypedArg::Str("sum".into()),
                    TypedArg::IntVec(vec![1]),
                    TypedArg::Int(5),
                ],
            )
            .unwrap();
        let (out_div, out_div_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(num),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(denom),
                    TypedArg::Int(6),
                ],
            )
            .unwrap();
        sess.set_fact(FuncId::Dtype, &[TypedArg::Term(eq_mask)], &TypedArg::Str("bool".into()))
            .unwrap();
        sess.set_fact(
            FuncId::Dtype,
            &[TypedArg::Term(mask_f32)],
            &TypedArg::Str("float32".into()),
        )
        .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(x)],
            &TypedArg::IntVec(vec![64, 48]),
        )
        .unwrap();
        sess.set_fact(FuncId::Shape, &[TypedArg::Term(num)], &TypedArg::IntVec(vec![64]))
            .unwrap();
        sess.set_fact(FuncId::Shape, &[TypedArg::Term(m_in)], &TypedArg::IntVec(vec![64]))
            .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(abs_x)],
            &TypedArg::IntVec(vec![64, 48]),
        )
        .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(max_abs)],
            &TypedArg::IntVec(vec![64]),
        )
        .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(m_reshaped)],
            &TypedArg::IntVec(vec![64, 1]),
        )
        .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(eq_mask)],
            &TypedArg::IntVec(vec![64, 48]),
        )
        .unwrap();
        sess.set_fact(
            FuncId::Shape,
            &[TypedArg::Term(mask_f32)],
            &TypedArg::IntVec(vec![64, 48]),
        )
        .unwrap();
        sess.set_fact(FuncId::Shape, &[TypedArg::Term(denom)], &TypedArg::IntVec(vec![64]))
            .unwrap();
        sess.set_fact(FuncId::Shape, &[TypedArg::Term(out_div)], &TypedArg::IntVec(vec![64]))
            .unwrap();
        sess.bind_named_root_enode(FuncId::RimeRoot, "main", Sort::Term, out_div, out_div_e)
            .unwrap();
        assert!(sess.union_premise(Sort::Term, max_abs, m_in).unwrap());

        let term_rs = builtin_term_rulesets();
        let mut cur = 0u32;
        let mut buf = MatchBuffer::default();
        let _ = saturate_ruleset(
            &mut sess.egraph,
            &term_rs["rs_facts"],
            &mut cur,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );

        let target = PricedTarget::new(target_by_generation("sm90").expect("sm90 target"))
            .expect("valid sm90 target");
        let leaves = BTreeMap::from([
            (
                0,
                LeafPriceInfo {
                    shape: vec![64, 48],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            ),
            (
                1,
                LeafPriceInfo {
                    shape: vec![64],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            ),
            (
                2,
                LeafPriceInfo {
                    shape: vec![64],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            ),
        ]);
        let mk_param = |name: &str,
                        reg: Option<(&str, &str)>,
                        axes: Vec<usize>,
                        cast: Option<&str>,
                        shaped_kind: ShapedParamKind,
                        shaped_dims: Vec<usize>| ParamPriceInfo {
            prim_name: name.into(),
            registered_op: reg.map(|(k, s)| (k.into(), s.into())),
            op_checked: reg.is_some(),
            reduce_axes: axes,
            convert_new_dtype: cast.map(str::to_owned),
            reduce_precision_bits: None,
            int_pow_exponent: None,
            product: None,
            shaped_kind,
            shaped_dims,
            shaped_axes: Vec::new(),
        };
        let price_spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves,
            params: vec![
                mk_param("abs", Some(("unary", "abs")), vec![], None, ShapedParamKind::Other, vec![]),
                mk_param("reduce_max", Some(("reduction", "max")), vec![1], None, ShapedParamKind::Other, vec![]),
                mk_param("reshape", None, vec![], None, ShapedParamKind::Reshape, vec![64, 1]),
                mk_param("eq", Some(("comparison", "eq")), vec![], None, ShapedParamKind::Other, vec![]),
                mk_param("convert_element_type", None, vec![], Some("float32"), ShapedParamKind::Other, vec![]),
                mk_param("reduce_sum", Some(("reduction", "sum")), vec![1], None, ShapedParamKind::Other, vec![]),
                mk_param("div", Some(("binary", "div")), vec![], None, ShapedParamKind::Other, vec![]),
            ],
            literals: Some(Vec::new()),
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let facts = NativePricingFacts::from_egraph(&sess.egraph);
        let bundle =
            build_native_priced_term_graph(&sess.egraph, &facts, &price_spec, Some("main"))
                .expect("build extract bundle");
        let root_cls = bundle.root_class.expect("main root class");
        let max_ec = sess.egraph.uf[0].find_const(max_abs);
        let max_cls = bundle.eclass_to_class[0][max_ec as usize].expect("max class");
        let mut chosen = BTreeMap::new();
        for cls in 0..bundle.graph.class_nodes().len() {
            let nids = &bundle.graph.class_nodes()[cls];
            let pick = if cls == max_cls {
                *nids
                    .iter()
                    .find(|&&nid| bundle.node_refs[nid].orig_enode == max_abs_e)
                    .expect("max_abs node in merged class")
            } else {
                nids[0]
            };
            chosen.insert(cls, pick);
        }
        let contract = TermContract {
            dtypes: vec![
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 32,
                    real: 0,
                },
                DtypeInfo {
                    kind: DtypeKind::Bool,
                    bits: 1,
                    real: 1,
                },
            ],
            bool_dtype: 1,
            leaves: vec![
                Aval { dims: vec![64, 48], dtype: 0 },
                Aval { dims: vec![64], dtype: 0 },
                Aval { dims: vec![64], dtype: 0 },
            ],
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![
                ParamContract {
                    prim: ParamPrim::Unary(UnaryPrim::Abs),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Reduce(ReducePrim::Max),
                    axes: vec![1],
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Shaped(ShapedPrim::Reshape),
                    axes: Vec::new(),
                    dims: vec![64, 1],
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Compare(crate::validate::kernel::ComparePrim::Eq),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Convert,
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: Some(0),
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Reduce(ReducePrim::Sum),
                    axes: vec![1],
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Div),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let (_, _, verdict) = certify_term_extraction(
            &sess.egraph,
            &sess.frozen,
            &bundle,
            root_cls,
            &chosen,
            out_div_e,
            contract,
        )
        .expect("bool->float32 convert sum denominator must certify under Reorders Div");
        assert_eq!(verdict.claim_levels, vec![Level::Reorders]);

        // 2. Negative witness: non-bool float32->float16 convert MUST NOT satisfy unsigned_nonneg.
        let mut neg_sess = NativeSession::new();
        let (a, _) = neg_sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (b, _) = neg_sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (num_n, _) = neg_sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let (ca, _) = neg_sess
            .intern_node(CtorId::TermConvert, &[TypedArg::Term(a), TypedArg::Int(0)])
            .unwrap();
        let (cb, _) = neg_sess
            .intern_node(CtorId::TermConvert, &[TypedArg::Term(b), TypedArg::Int(0)])
            .unwrap();
        let (_, da_e) = neg_sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(num_n),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(ca),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();
        let (_, db_e) = neg_sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(num_n),
                    TypedArg::Str("div".into()),
                    TypedArg::Term(cb),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();
        neg_sess
            .set_fact(FuncId::Dtype, &[TypedArg::Term(a)], &TypedArg::Str("float32".into()))
            .unwrap();
        neg_sess
            .set_fact(FuncId::Dtype, &[TypedArg::Term(b)], &TypedArg::Str("float32".into()))
            .unwrap();
        neg_sess
            .set_fact(FuncId::Dtype, &[TypedArg::Term(ca)], &TypedArg::Str("float16".into()))
            .unwrap();
        neg_sess
            .set_fact(FuncId::Dtype, &[TypedArg::Term(cb)], &TypedArg::Str("float16".into()))
            .unwrap();
        assert!(neg_sess.union_premise(Sort::Term, a, b).unwrap());
        let neg_contract = TermContract {
            dtypes: vec![
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 32,
                    real: 0,
                },
                DtypeInfo {
                    kind: DtypeKind::Float,
                    bits: 16,
                    real: 1,
                },
            ],
            bool_dtype: 0,
            leaves: vec![
                Aval { dims: vec![4], dtype: 0 },
                Aval { dims: vec![4], dtype: 0 },
                Aval { dims: vec![4], dtype: 1 },
            ],
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![
                ParamContract {
                    prim: ParamPrim::Convert,
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: Some(1),
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Div),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let err = certify_enode_pair(
            &neg_sess.egraph,
            &neg_sess.frozen,
            da_e,
            db_e,
            neg_contract,
            true,
        )
        .expect_err("non-bool float convert must remain rejected under Reorders Div");
        assert!(
            matches!(
                err,
                CertError::Rejected {
                    rejected: CertRejected {
                        fault: CertFault::Level,
                        ..
                    },
                    ..
                }
            ),
            "expected CertFault::Level, got {err}"
        );
    }

    #[test]
    fn commuted_nested_synth_ctor_bridges_without_comparing_disconnected_children() {
        use crate::egraph::compile::builtin_term_rulesets;
        use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
        use crate::validate::kernel::{Aval, DtypeInfo, DtypeKind, ParamContract, ParamPrim};

        // Reproduces the exact nested congruent-hit failure mode (`chunked_covariance`):
        // 1. Pre-insert `target = mul(a, add(c, b))` and saturate `rs_identities` so `add(b, c)`
        //    merges into `add(c, b)` while `b` and `c` remain in disconnected e-classes and
        //    `target_e` (`mul(a, add(c, b))`) owns the canonical `(Mul, [a, class(add(c, b))])`
        //    constructor row.
        // 2. Insert `root = add(mul(a, b), mul(a, c))` and run `rs_facts` + `rs_linear` (without
        //    `rs_identities`) so the SINGLE factoring rule `(a*b)+(a*c) -> a*(b+c)` synthesizes
        //    the 2-level nested `SynthCtor(Mul, [a, SynthCtor(Add, [b, c])])` and hits `target_e`
        //    directly on a single `UnionReason::Rule` edge.
        // 3. Bridging `SynthCtor(Mul, [a, SynthCtor(Add, [b, c])])` against `ENode(mul(a, add(c, b)))`
        //    recurses to child 1 (`SynthCtor(Add, [b, c])` vs `ENode(add(c, b))`): verifying child
        //    canonical classes must route through `find_enode_for_synth_in_class` (`add(b, c)`) +
        //    commutativity edge rather than invoking `prove_enodes_equal(b, c)` across disconnected
        //    classes.
        let mut sess = NativeSession::new();
        let (a, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (b, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (c, _) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let (c_plus_b, _) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(c),
                    TypedArg::Str("add".into()),
                    TypedArg::Term(b),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();
        let (target, target_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(a),
                    TypedArg::Str("mul".into()),
                    TypedArg::Term(c_plus_b),
                    TypedArg::Int(0),
                ],
            )
            .unwrap();

        let term_rs = builtin_term_rulesets();
        let mut c_id = 0u32;
        let mut buf = MatchBuffer::default();
        let _ = saturate_ruleset(
            &mut sess.egraph,
            &term_rs["rs_identities"],
            &mut c_id,
            1,
            usize::MAX,
            &mut buf,
        );

        let (ab, _) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(a),
                    TypedArg::Str("mul".into()),
                    TypedArg::Term(b),
                    TypedArg::Int(0),
                ],
            )
            .unwrap();
        let (ac, _) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(a),
                    TypedArg::Str("mul".into()),
                    TypedArg::Term(c),
                    TypedArg::Int(0),
                ],
            )
            .unwrap();
        let (root, root_e) = sess
            .intern_node(
                CtorId::TermBinary,
                &[
                    TypedArg::Term(ab),
                    TypedArg::Str("add".into()),
                    TypedArg::Term(ac),
                    TypedArg::Int(1),
                ],
            )
            .unwrap();

        sess.set_fact(FuncId::Reach, &[], &TypedArg::Int(126)).unwrap();
        sess.add_rel(RelId::Plain, &[TypedArg::Int(0)]).unwrap();
        sess.add_rel(RelId::Plain, &[TypedArg::Int(1)]).unwrap();
        for cls in [a, b, c, c_plus_b, target, ab, ac, root] {
            sess.set_fact(
                FuncId::Shape,
                &[TypedArg::Term(cls)],
                &TypedArg::IntVec(vec![64, 64]),
            )
            .unwrap();
            sess.set_fact(
                FuncId::Dtype,
                &[TypedArg::Term(cls)],
                &TypedArg::Str("float32".into()),
            )
            .unwrap();
            sess.set_fact(
                FuncId::Log2Bound,
                &[TypedArg::Term(cls)],
                &TypedArg::Int(4),
            )
            .unwrap();
        }

        let mut c_facts = 0u32;
        let mut c_lin = 0u32;
        for _ in 0..4 {
            let r1 = saturate_ruleset(
                &mut sess.egraph,
                &term_rs["rs_facts"],
                &mut c_facts,
                usize::MAX,
                usize::MAX,
                &mut buf,
            );
            let r2 = saturate_ruleset(
                &mut sess.egraph,
                &term_rs["rs_linear"],
                &mut c_lin,
                1,
                usize::MAX,
                &mut buf,
            );
            if !r1.changed && !r2.changed {
                break;
            }
        }
        assert_eq!(
            sess.egraph.uf[0].find_const(root),
            sess.egraph.uf[0].find_const(target),
            "rs_linear factoring must merge (a*b)+(a*c) directly into pre-existing a*(c+b)"
        );
        assert_ne!(
            sess.egraph.uf[0].find_const(b),
            sess.egraph.uf[0].find_const(c),
            "b and c must stay in disconnected e-classes"
        );
        assert!(
            sess.egraph.proof_edges.iter().any(|e| {
                matches!(e.reason, UnionReason::Rule { .. })
                    && ((e.u_enode == root_e && e.v_enode == target_e)
                        || (e.u_enode == target_e && e.v_enode == root_e))
            }),
            "factoring must attach root directly to pre-existing commuted target_e on one Rule edge"
        );

        let contract = TermContract {
            dtypes: vec![DtypeInfo {
                kind: DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: vec![
                Aval { dims: vec![64, 64], dtype: 0 },
                Aval { dims: vec![64, 64], dtype: 0 },
                Aval { dims: vec![64, 64], dtype: 0 },
            ],
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Mul),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
                ParamContract {
                    prim: ParamPrim::Binary(BinaryPrim::Add),
                    axes: Vec::new(),
                    dims: Vec::new(),
                    out_dtype: None,
                    exponent: 0,
                    dot: None,
                },
            ],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let (_, _, verdict) = certify_enode_pair(
            &sess.egraph,
            &sess.frozen,
            root_e,
            target_e,
            contract,
            true,
        )
        .expect("single-action nested SynthCtor(mul(a, add(b, c))) bridged to commuted ENode(mul(a, add(c, b))) must certify");
        assert_eq!(verdict.claim_levels, vec![Level::Reorders]);
    }
}
