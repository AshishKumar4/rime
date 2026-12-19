//! Typed zero-s-expression interactive and batch session over [`NativeEGraph`] (`egraph/session.rs`).
//!
//! Replaces string-formatted s-expression programs, `"t17"` handles, and string queries with
//! dense `u32` e-class handles and typed `(CtorId, FuncId, RelId, Sort)` operations checked
//! against [`crate::schema`] before insertion.

use std::collections::{BTreeMap, HashMap};

use crate::egraph::compile::{CompiledRuleset, builtin_term_rulesets};
use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
use crate::egraph::{
    CANON_QNAN_BITS, FactWitness, MAX_ARITY, NativeEGraph, OrigENode, TupleKey, UnionReason, Val,
};
use crate::engine::{AlgebraError, Saturation, SaturationReport};
use crate::schema::{CtorId, FuncId, RelId, Sort};

/// Typed scalar, vector, or equivalence-class handle passed across the session boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedArg {
    Term(u32),
    Token(u32),
    Affine(u32),
    Chunk(u32),
    Int(i64),
    /// Verbatim IEEE-754 binary64 bits (`-0.0` distinct from `+0.0`; NaN canonicalized on intern).
    Float(u64),
    Str(String),
    IntVec(Vec<i64>),
    TermVec(Vec<u32>),
}

impl TypedArg {
    pub const fn sort(&self) -> Sort {
        match self {
            Self::Term(_) => Sort::Term,
            Self::Token(_) => Sort::Token,
            Self::Affine(_) => Sort::Affine,
            Self::Chunk(_) => Sort::Chunk,
            Self::Int(_) => Sort::I64,
            Self::Float(_) => Sort::F64,
            Self::Str(_) => Sort::Str,
            Self::IntVec(_) => Sort::I64Vec,
            Self::TermVec(_) => Sort::TermVec,
        }
    }
}

/// One typed fact, relation, or explicit caller-union seed referencing dense indices into
/// `job.nodes` (or `NativeSession::node_table` for incremental `ingest_delta`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedSeed {
    Set {
        func: FuncId,
        args: Vec<usize>,
        val: usize,
    },
    Fact {
        rel: RelId,
        args: Vec<usize>,
    },
    /// Explicit caller-injected equality (recorded as [`UnionReason::InputUnion`] in the proof
    /// forest so downstream proof checking treats it as an explicit premise, never unconditional).
    Union {
        lhs: usize,
        rhs: usize,
    },
}

/// One postorder DAG node inside a [`TypedRegionJob`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedNodeDef {
    Int(i64),
    Float(u64),
    Str(String),
    IntVec(Vec<i64>),
    TermVec(Vec<usize>),
    Ctor {
        ctor: CtorId,
        children: Vec<usize>,
    },
}

/// Complete typed region batch submitted without s-expressions.
#[derive(Debug, Clone)]
pub struct TypedRegionJob {
    pub nodes: Vec<TypedNodeDef>,
    pub roots: Vec<(String, usize)>,
    pub seeds: Vec<TypedSeed>,
    pub equations: usize,
    pub depth: usize,
    pub admitted_rulesets: Vec<String>,
    pub saturation: Saturation,
}

/// One caller-supplied fact/function seed tuple frozen before saturation/rewriting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenSeed {
    pub is_func: bool,
    pub table_id: u8,
    pub orig_args: TupleKey,
    pub orig_out: Option<Val>,
}

/// Independent pre-rewriting ledger of caller-supplied assumptions (`InputSeed`, `InputUnion`),
/// named source root e-nodes, and frozen pre-rewriting `OrigENode`/`TermVec`/`Str`/`I64Vec`
/// payloads.
///
/// Checked by `egraph/proof.rs` before admitting any `Seed::Fact` or `Seed::Union` into
/// `Statement.seeds` and before certifying any source endpoint, so a corrupted witness, mutated
/// scalar pool payload, or post-union representative substitution can never fabricate its own
/// premise or self-proof.
#[derive(Debug, Clone, Default)]
pub struct FrozenPremises {
    pub seeds: Vec<FrozenSeed>,
    pub unions: Vec<(Sort, u32, u32)>,
    pub named_roots: BTreeMap<(FuncId, String), u32>,
    pub input_bundle_enodes: Vec<u32>,
    pub enodes: HashMap<u32, OrigENode>,
    pub term_vecs: HashMap<u32, Vec<u32>>,
    pub strings: HashMap<u32, String>,
    pub i64_vecs: HashMap<u32, Vec<i64>>,
}

impl FrozenPremises {
    pub fn snapshot_str(&mut self, egraph: &NativeEGraph, str_id: u32) {
        if !self.strings.contains_key(&str_id)
            && let Some(s) = egraph.strings.get(str_id as usize)
        {
            self.strings.insert(str_id, s.clone());
        }
    }

    pub fn snapshot_i64_vec(&mut self, egraph: &NativeEGraph, vec_id: u32) {
        if !self.i64_vecs.contains_key(&vec_id)
            && let Some(v) = egraph.i64_vecs.get(vec_id as usize)
        {
            self.i64_vecs.insert(vec_id, v.clone());
        }
    }

    /// Iteratively snapshots `start_enode` and all reachable EQ-sort / `TermVec` / `Str` /
    /// `I64Vec` payloads (including embedded primitive names) from `egraph` into this frozen
    /// ledger without recursing on DAG depth.
    pub fn snapshot_enode_tree(&mut self, egraph: &NativeEGraph, start_enode: u32) {
        let mut stack = vec![start_enode];
        while let Some(enode_id) = stack.pop() {
            if self.enodes.contains_key(&enode_id) {
                continue;
            }
            let Some(orig) = egraph.orig_enodes.get(enode_id as usize) else {
                continue;
            };
            let sig = orig.ctor.sig();
            for (i, &arg_sort) in sig.args.iter().enumerate() {
                let v = orig.orig_args.vals[i];
                if arg_sort.is_eq_sort() {
                    let ch = v as u32;
                    if !self.enodes.contains_key(&ch) {
                        stack.push(ch);
                    }
                } else if arg_sort == Sort::TermVec {
                    let tv_id = v as u32;
                    if let Some(tv) = egraph.term_vecs.get(tv_id as usize) {
                        self.term_vecs
                            .entry(tv_id)
                            .or_insert_with(|| tv.orig_enodes.clone());
                        for &elem_e in &tv.orig_enodes {
                            if !self.enodes.contains_key(&elem_e) {
                                stack.push(elem_e);
                            }
                        }
                    }
                } else if arg_sort == Sort::Str {
                    self.snapshot_str(egraph, v as u32);
                } else if arg_sort == Sort::I64Vec {
                    self.snapshot_i64_vec(egraph, v as u32);
                }
            }
            self.enodes.insert(enode_id, orig.clone());
        }
    }

    /// Snapshots one `TermVec` entry and all of its element e-node trees.
    pub fn snapshot_term_vec(&mut self, egraph: &NativeEGraph, tv_id: u32) {
        let Some(tv) = egraph.term_vecs.get(tv_id as usize) else {
            return;
        };
        self.term_vecs
            .entry(tv_id)
            .or_insert_with(|| tv.orig_enodes.clone());
        let elems = tv.orig_enodes.clone();
        for elem_e in elems {
            self.snapshot_enode_tree(egraph, elem_e);
        }
    }

    fn snapshot_val(&mut self, egraph: &NativeEGraph, sort: Sort, orig_val: Val) {
        if sort.is_eq_sort() {
            self.snapshot_enode_tree(egraph, orig_val as u32);
        } else if sort == Sort::TermVec {
            self.snapshot_term_vec(egraph, orig_val as u32);
        } else if sort == Sort::Str {
            self.snapshot_str(egraph, orig_val as u32);
        } else if sort == Sort::I64Vec {
            self.snapshot_i64_vec(egraph, orig_val as u32);
        }
    }

    /// Test-only helper for unit tests that construct a raw [`NativeEGraph`] without
    /// [`NativeSession`]: snapshots every existing `OrigENode`, `TermVec`, `Str`, `I64Vec`,
    /// `InputSeed`, and `InputUnion` currently present in `egraph`.
    #[cfg(test)]
    pub fn from_egraph_snapshot(egraph: &NativeEGraph) -> Self {
        let mut out = Self::default();
        for idx in 0..egraph.strings.len() {
            out.snapshot_str(egraph, idx as u32);
        }
        for idx in 0..egraph.i64_vecs.len() {
            out.snapshot_i64_vec(egraph, idx as u32);
        }
        for idx in 0..egraph.orig_enodes.len() {
            out.snapshot_enode_tree(egraph, idx as u32);
        }
        for idx in 0..egraph.term_vecs.len() {
            out.snapshot_term_vec(egraph, idx as u32);
        }
        for rec in &egraph.fact_witnesses {
            if let FactWitness::InputSeed { seed_idx } = rec.kind {
                let idx = seed_idx as usize;
                if out.seeds.len() <= idx {
                    out.seeds.resize(
                        idx + 1,
                        FrozenSeed {
                            is_func: false,
                            table_id: 0,
                            orig_args: TupleKey::from_slice(&[]),
                            orig_out: None,
                        },
                    );
                }
                out.seeds[idx] = FrozenSeed {
                    is_func: rec.is_func,
                    table_id: rec.table_id,
                    orig_args: rec.orig_args,
                    orig_out: rec.orig_out,
                };
            }
        }
        for edge in &egraph.proof_edges {
            if let UnionReason::InputUnion { union_idx } = edge.reason {
                let idx = union_idx as usize;
                let sort = egraph.orig_enodes[edge.u_enode as usize].ctor.sig().ret;
                if out.unions.len() <= idx {
                    out.unions.resize(idx + 1, (Sort::Term, 0, 0));
                }
                out.unions[idx] = (sort, edge.u_enode, edge.v_enode);
            }
        }
        out
    }
}

/// Interactive and batch native e-graph session with sequential seed/union provenance tracking,
/// independent frozen pre-rewriting assumptions, and persistent postorder `node_table`.
#[derive(Debug, Default)]
pub struct NativeSession {
    pub egraph: NativeEGraph,
    pub frozen: FrozenPremises,
    node_table: Vec<(Sort, Val, Val)>,
    next_seed_idx: u32,
    next_union_idx: u32,
    buf: MatchBuffer,
}

impl NativeSession {
    pub fn new() -> Self {
        Self {
            egraph: NativeEGraph::new(),
            frozen: FrozenPremises::default(),
            node_table: Vec::new(),
            next_seed_idx: 0,
            next_union_idx: 0,
            buf: MatchBuffer::default(),
        }
    }

    fn canonical_float_bits(bits: u64) -> u64 {
        if f64::from_bits(bits).is_nan() {
            CANON_QNAN_BITS
        } else {
            bits
        }
    }

    fn check_eq_class(&self, sort: Sort, cls: u32) -> Result<u32, String> {
        let si = sort
            .eq_sort_index()
            .ok_or_else(|| format!("expected equivalence sort, got {sort:?}"))?;
        if (cls as usize) >= self.egraph.uf[si].len() {
            return Err(format!(
                "{sort:?} class handle {cls} out of bounds (len={})",
                self.egraph.uf[si].len()
            ));
        }
        Ok(self.egraph.uf[si].find_const(cls))
    }

    fn encode_arg_mut(&mut self, expected: Sort, arg: &TypedArg) -> Result<(Val, Val), String> {
        let got = arg.sort();
        if got != expected {
            return Err(format!("argument sort mismatch: expected {expected:?}, got {got:?}"));
        }
        match arg {
            TypedArg::Term(c)
            | TypedArg::Token(c)
            | TypedArg::Affine(c)
            | TypedArg::Chunk(c) => {
                let canon = self.check_eq_class(expected, *c)?;
                let orig = self.egraph.class_orig_enode(expected, *c);
                Ok((canon as Val, orig as Val))
            }
            TypedArg::Int(v) => Ok((*v as Val, *v as Val)),
            TypedArg::Float(bits) => {
                let b = Self::canonical_float_bits(*bits);
                Ok((b, b))
            }
            TypedArg::Str(s) => {
                let id = self.egraph.intern_str(s) as Val;
                Ok((id, id))
            }
            TypedArg::IntVec(xs) => {
                let id = self.egraph.intern_i64_vec(xs.clone()) as Val;
                Ok((id, id))
            }
            TypedArg::TermVec(elems) => {
                let mut orig_enodes = Vec::with_capacity(elems.len());
                for &cls in elems {
                    let _ = self.check_eq_class(Sort::Term, cls)?;
                    orig_enodes.push(self.egraph.class_orig_enode(Sort::Term, cls));
                }
                let (canon_id, orig_id) = self
                    .egraph
                    .intern_term_vec_preserving_origin(elems.clone(), orig_enodes);
                Ok((canon_id as Val, orig_id as Val))
            }
        }
    }

    fn encode_arg_readonly(&self, expected: Sort, arg: &TypedArg) -> Result<Option<Val>, String> {
        let got = arg.sort();
        if got != expected {
            return Err(format!("argument sort mismatch: expected {expected:?}, got {got:?}"));
        }
        match arg {
            TypedArg::Term(c)
            | TypedArg::Token(c)
            | TypedArg::Affine(c)
            | TypedArg::Chunk(c) => Ok(Some(self.check_eq_class(expected, *c)? as Val)),
            TypedArg::Int(v) => Ok(Some(*v as Val)),
            TypedArg::Float(bits) => Ok(Some(Self::canonical_float_bits(*bits))),
            TypedArg::Str(s) => Ok(self.egraph.str_index.get(s).map(|&id| id as Val)),
            TypedArg::IntVec(xs) => Ok(self.egraph.i64_vec_index.get(xs).map(|&id| id as Val)),
            TypedArg::TermVec(elems) => {
                let mut canon = Vec::with_capacity(elems.len());
                for &cls in elems {
                    canon.push(self.check_eq_class(Sort::Term, cls)?);
                }
                Ok(self
                    .egraph
                    .term_vec_index
                    .get(&canon)
                    .map(|&id| self.egraph.term_vec_uf.find_const(id) as Val))
            }
        }
    }

    /// Interns one typed constructor e-node, returning `(canon_class, orig_enode_id)`.
    pub fn intern_node(&mut self, ctor: CtorId, args: &[TypedArg]) -> Result<(u32, u32), String> {
        let sig = ctor.sig();
        if args.len() != sig.args.len() {
            return Err(format!(
                "constructor {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        let mut orig = [0u64; MAX_ARITY];
        for (i, (&expected, arg)) in sig.args.iter().zip(args.iter()).enumerate() {
            let (r, o) = self.encode_arg_mut(expected, arg)?;
            raw[i] = r;
            orig[i] = o;
        }
        let n = sig.args.len();
        let (cls, enode, _) = self
            .egraph
            .add_ctor_preserving_origin(ctor, &raw[..n], &orig[..n]);
        self.frozen.snapshot_enode_tree(&self.egraph, enode);
        if ctor == CtorId::TermBundle {
            self.frozen.input_bundle_enodes.push(enode);
        }
        Ok((cls, enode))
    }

    /// Interns a `TermVec` from concrete `OrigENode` handles, preserving exact caller origins even
    /// when elements share e-classes with previously ingested nodes after a `Reorders` union.
    pub fn intern_term_vec_from_enodes(&mut self, elem_enodes: &[u32]) -> Result<(u32, u32), String> {
        let mut raw_cls = Vec::with_capacity(elem_enodes.len());
        for &e in elem_enodes {
            let orig = self
                .egraph
                .orig_enodes
                .get(e as usize)
                .ok_or_else(|| format!("TermVec element enode {e} out of bounds"))?;
            if orig.ctor.sig().ret != Sort::Term {
                return Err(format!("TermVec element enode {e} is not Sort::Term"));
            }
            raw_cls.push(self.egraph.uf[0].find_const(orig.init_class));
        }
        let (canon_tv, orig_tv) = self
            .egraph
            .intern_term_vec_preserving_origin(raw_cls, elem_enodes.to_vec());
        self.frozen.snapshot_term_vec(&self.egraph, orig_tv);
        Ok((canon_tv, orig_tv))
    }

    /// Interns a constructor e-node directly from concrete original argument values (`OrigENode`
    /// IDs for EQ-sorts, `orig_tv` for `TermVec`), preserving exact caller origin provenance even
    /// after canonical merges.
    pub fn intern_node_from_origins(
        &mut self,
        ctor: CtorId,
        orig_args: &[Val],
    ) -> Result<(u32, u32), String> {
        let sig = ctor.sig();
        if orig_args.len() != sig.args.len() {
            return Err(format!(
                "constructor {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                orig_args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        let mut clean_orig = [0u64; MAX_ARITY];
        for (i, (&arg_sort, &ov)) in sig.args.iter().zip(orig_args.iter()).enumerate() {
            match arg_sort {
                Sort::Term | Sort::Token | Sort::Affine | Sort::Chunk => {
                    let si = match arg_sort {
                        Sort::Term => 0,
                        Sort::Token => 1,
                        Sort::Affine => 2,
                        Sort::Chunk => 3,
                        _ => unreachable!(),
                    };
                    let enode_id = u32::try_from(ov)
                        .map_err(|_| format!("arg {i} enode handle {ov} exceeds u32"))?;
                    let node = self
                        .egraph
                        .orig_enodes
                        .get(enode_id as usize)
                        .ok_or_else(|| format!("arg {i} enode {enode_id} out of bounds"))?;
                    if node.ctor.sig().ret != arg_sort {
                        return Err(format!("arg {i} enode {enode_id} sort mismatch"));
                    }
                    raw[i] = self.egraph.uf[si].find_const(node.init_class) as Val;
                    clean_orig[i] = Val::from(enode_id);
                }
                Sort::TermVec => {
                    let tv_id = u32::try_from(ov)
                        .map_err(|_| format!("arg {i} TermVec handle {ov} exceeds u32"))?;
                    if (tv_id as usize) >= self.egraph.term_vecs.len() {
                        return Err(format!("arg {i} TermVec {tv_id} out of bounds"));
                    }
                    raw[i] = self.egraph.term_vec_uf.find_const(tv_id) as Val;
                    clean_orig[i] = Val::from(tv_id);
                }
                Sort::Str => {
                    let str_id = u32::try_from(ov)
                        .map_err(|_| format!("arg {i} Str handle {ov} exceeds u32"))?;
                    if (str_id as usize) >= self.egraph.strings.len() {
                        return Err(format!("arg {i} Str {str_id} out of bounds"));
                    }
                    raw[i] = Val::from(str_id);
                    clean_orig[i] = Val::from(str_id);
                }
                Sort::I64Vec => {
                    let vec_id = u32::try_from(ov)
                        .map_err(|_| format!("arg {i} I64Vec handle {ov} exceeds u32"))?;
                    if (vec_id as usize) >= self.egraph.i64_vecs.len() {
                        return Err(format!("arg {i} I64Vec {vec_id} out of bounds"));
                    }
                    raw[i] = Val::from(vec_id);
                    clean_orig[i] = Val::from(vec_id);
                }
                Sort::F64 => {
                    let canon = Self::canonical_float_bits(ov);
                    raw[i] = canon;
                    clean_orig[i] = canon;
                }
                Sort::I64 => {
                    raw[i] = ov;
                    clean_orig[i] = ov;
                }
            }
        }
        let n = sig.args.len();
        let (cls, enode, _) = self
            .egraph
            .add_ctor_preserving_origin(ctor, &raw[..n], &clean_orig[..n]);
        self.frozen.snapshot_enode_tree(&self.egraph, enode);
        if ctor == CtorId::TermBundle {
            self.frozen.input_bundle_enodes.push(enode);
        }
        Ok((cls, enode))
    }

    /// Binds a named root function (`RimeRoot`, `RimeTokenRoot`, `RimeChunkRoot`) directly to
    /// exact input `orig_enode` (never substituting a post-union representative) and records both
    /// the root mapping and its `InputSeed` in `self.frozen`.
    pub fn bind_named_root_enode(
        &mut self,
        root_func: FuncId,
        name: &str,
        sort: Sort,
        raw_cls: u32,
        orig_enode: u32,
    ) -> Result<u32, String> {
        let name_id = self.egraph.intern_str(name) as Val;
        let canon_rv = self.egraph.canonical_val_const(sort, raw_cls as Val) as u32;
        self.frozen.snapshot_str(&self.egraph, name_id as u32);
        self.frozen.snapshot_enode_tree(&self.egraph, orig_enode);
        let seed_idx = self.next_seed_idx;
        self.next_seed_idx += 1;
        debug_assert_eq!(self.frozen.seeds.len(), seed_idx as usize);
        self.frozen.seeds.push(FrozenSeed {
            is_func: true,
            table_id: root_func as u8,
            orig_args: TupleKey::from_slice(&[name_id]),
            orig_out: Some(orig_enode as Val),
        });
        self.frozen
            .named_roots
            .insert((root_func, name.to_owned()), orig_enode);
        self.egraph.set_func(
            root_func,
            &[name_id],
            &[name_id],
            canon_rv as Val,
            orig_enode as Val,
            FactWitness::InputSeed { seed_idx },
        );
        Ok(canon_rv)
    }

    /// Installs one `:merge old` function fact seed with sequential input provenance.
    pub fn set_fact(
        &mut self,
        func: FuncId,
        args: &[TypedArg],
        val: &TypedArg,
    ) -> Result<bool, String> {
        let sig = func.sig();
        if args.len() != sig.args.len() {
            return Err(format!(
                "function {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        let mut orig = [0u64; MAX_ARITY];
        for (i, (&expected, arg)) in sig.args.iter().zip(args.iter()).enumerate() {
            let (r, o) = self.encode_arg_mut(expected, arg)?;
            raw[i] = r;
            orig[i] = o;
            self.frozen.snapshot_val(&self.egraph, expected, o);
        }
        let (out, orig_out) = self.encode_arg_mut(sig.ret, val)?;
        self.frozen.snapshot_val(&self.egraph, sig.ret, orig_out);
        let seed_idx = self.next_seed_idx;
        self.next_seed_idx += 1;
        debug_assert_eq!(self.frozen.seeds.len(), seed_idx as usize);
        self.frozen.seeds.push(FrozenSeed {
            is_func: true,
            table_id: func as u8,
            orig_args: TupleKey::from_slice(&orig[..sig.args.len()]),
            orig_out: Some(orig_out),
        });
        if matches!(
            func,
            FuncId::RimeRoot | FuncId::RimeTokenRoot | FuncId::RimeChunkRoot
        ) && let Some(TypedArg::Str(name)) = args.first()
        {
            self.frozen
                .named_roots
                .insert((func, name.clone()), orig_out as u32);
        }
        Ok(self.egraph.set_func(
            func,
            &raw[..sig.args.len()],
            &orig[..sig.args.len()],
            out,
            orig_out,
            FactWitness::InputSeed { seed_idx },
        ))
    }

    /// Installs one finite relation fact seed with sequential input provenance.
    pub fn add_rel(&mut self, rel: RelId, args: &[TypedArg]) -> Result<bool, String> {
        let sig = rel.sig();
        if args.len() != sig.args.len() {
            return Err(format!(
                "relation {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        let mut orig = [0u64; MAX_ARITY];
        for (i, (&expected, arg)) in sig.args.iter().zip(args.iter()).enumerate() {
            let (r, o) = self.encode_arg_mut(expected, arg)?;
            raw[i] = r;
            orig[i] = o;
            self.frozen.snapshot_val(&self.egraph, expected, o);
        }
        let seed_idx = self.next_seed_idx;
        self.next_seed_idx += 1;
        debug_assert_eq!(self.frozen.seeds.len(), seed_idx as usize);
        self.frozen.seeds.push(FrozenSeed {
            is_func: false,
            table_id: rel as u8,
            orig_args: TupleKey::from_slice(&orig[..sig.args.len()]),
            orig_out: None,
        });
        Ok(self.egraph.insert_rel(
            rel,
            &raw[..sig.args.len()],
            &orig[..sig.args.len()],
            FactWitness::InputSeed { seed_idx },
        ))
    }

    /// Unions two equivalence classes as an explicit input premise (and restores congruence).
    pub fn union_premise(&mut self, sort: Sort, a: u32, b: u32) -> Result<bool, String> {
        let ca = self.check_eq_class(sort, a)?;
        let cb = self.check_eq_class(sort, b)?;
        if ca == cb {
            return Ok(false);
        }
        let ua = self.egraph.rep_enode(sort, ca);
        let ub = self.egraph.rep_enode(sort, cb);
        self.frozen.snapshot_enode_tree(&self.egraph, ua);
        self.frozen.snapshot_enode_tree(&self.egraph, ub);
        let union_idx = self.next_union_idx;
        self.next_union_idx += 1;
        debug_assert_eq!(self.frozen.unions.len(), union_idx as usize);
        self.frozen.unions.push((sort, ua, ub));
        let merged = self.egraph.union_classes_with_proof(
            sort,
            ca,
            cb,
            ua,
            ub,
            UnionReason::InputUnion { union_idx },
        );
        if merged {
            self.egraph.epoch += 1;
            self.egraph.rebuild();
        }
        Ok(merged)
    }

    /// O(1) relation membership check.
    pub fn check_rel(&self, rel: RelId, args: &[TypedArg]) -> Result<bool, String> {
        let sig = rel.sig();
        if args.len() != sig.args.len() {
            return Err(format!(
                "relation {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        for (i, (&expected, arg)) in sig.args.iter().zip(args.iter()).enumerate() {
            let Some(v) = self.encode_arg_readonly(expected, arg)? else {
                return Ok(false);
            };
            raw[i] = v;
        }
        Ok(self.egraph.has_rel(rel, &raw[..sig.args.len()]))
    }

    /// O(1) function presence check.
    pub fn has_func(&self, func: FuncId, args: &[TypedArg]) -> Result<bool, String> {
        Ok(self.lookup_func_raw(func, args)?.is_some())
    }

    fn lookup_func_raw(&self, func: FuncId, args: &[TypedArg]) -> Result<Option<Val>, String> {
        Ok(self.lookup_func_with_witness(func, args)?.map(|(v, _)| v))
    }

    fn lookup_func_with_witness(
        &self,
        func: FuncId,
        args: &[TypedArg],
    ) -> Result<Option<(Val, u32)>, String> {
        let sig = func.sig();
        if args.len() != sig.args.len() {
            return Err(format!(
                "function {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        for (i, (&expected, arg)) in sig.args.iter().zip(args.iter()).enumerate() {
            let Some(v) = self.encode_arg_readonly(expected, arg)? else {
                return Ok(None);
            };
            raw[i] = v;
        }
        Ok(self
            .egraph
            .lookup_func_with_witness(func, &raw[..sig.args.len()]))
    }

    pub fn lookup_i64(&self, func: FuncId, args: &[TypedArg]) -> Result<Option<i64>, String> {
        if func.sig().ret != Sort::I64 {
            return Err(format!("function {} does not return I64", func.sig().name));
        }
        Ok(self.lookup_func_raw(func, args)?.map(|v| v as i64))
    }

    pub fn lookup_str(&self, func: FuncId, args: &[TypedArg]) -> Result<Option<&str>, String> {
        if func.sig().ret != Sort::Str {
            return Err(format!("function {} does not return Str", func.sig().name));
        }
        Ok(self
            .lookup_func_raw(func, args)?
            .map(|v| self.egraph.strings[v as usize].as_str()))
    }

    pub fn lookup_eq_class(&self, func: FuncId, args: &[TypedArg]) -> Result<Option<u32>, String> {
        Ok(self
            .lookup_eq_class_with_witness(func, args)?
            .map(|(cls, _)| cls))
    }

    /// Looks up a canonical EQ-sort function output together with its defining `FactWitnessId`.
    pub fn lookup_eq_class_with_witness(
        &self,
        func: FuncId,
        args: &[TypedArg],
    ) -> Result<Option<(u32, u32)>, String> {
        if func.sig().ret.eq_sort_index().is_none() {
            return Err(format!(
                "function {} does not return an equivalence sort",
                func.sig().name
            ));
        }
        Ok(self
            .lookup_func_with_witness(func, args)?
            .map(|(v, wid)| (v as u32, wid)))
    }

    /// Resolves `(canonical_eclass, original_ingested_enode)` for an ingested `node_table` index.
    pub fn node_class_and_enode(&self, node_idx: usize) -> Result<(u32, u32), String> {
        let (sort, rv, ov) = *self
            .node_table
            .get(node_idx)
            .ok_or_else(|| format!("node index {node_idx} out of bounds"))?;
        let si = sort
            .eq_sort_index()
            .ok_or_else(|| format!("node {node_idx} has non-EQ sort {sort:?}"))?;
        Ok((self.egraph.uf[si].find_const(rv as u32), ov as u32))
    }

    /// Resolves `(canonical_term_eclass, original_ingested_enode)` for a `Sort::Term`
    /// `node_table` index, rejecting non-`Term` handles before any `uf[0]` access.
    pub fn term_node_class_and_enode(&self, node_idx: usize) -> Result<(u32, u32), String> {
        let (sort, rv, ov) = *self
            .node_table
            .get(node_idx)
            .ok_or_else(|| format!("node index {node_idx} out of bounds"))?;
        if sort != Sort::Term {
            return Err(format!(
                "node {node_idx} has sort {sort:?}, expected Sort::Term"
            ));
        }
        Ok((self.egraph.uf[0].find_const(rv as u32), ov as u32))
    }

    /// Resolves the canonical EQ-sort e-class handle for an ingested `node_table` index.
    pub fn node_eclass(&self, node_idx: usize) -> Result<u32, String> {
        Ok(self.node_class_and_enode(node_idx)?.0)
    }

    /// O(1) relation membership check using ingested `node_table` indices.
    pub fn check_rel_nodes(&self, rel: RelId, node_args: &[usize]) -> Result<bool, String> {
        let sig = rel.sig();
        if node_args.len() != sig.args.len() {
            return Err(format!(
                "relation {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                node_args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        for (i, (&expected, &nidx)) in sig.args.iter().zip(node_args.iter()).enumerate() {
            let (s, rv, _) = *self
                .node_table
                .get(nidx)
                .ok_or_else(|| format!("relation {} arg {i} node {nidx} out of range", sig.name))?;
            if s != expected {
                return Err(format!(
                    "relation {} arg {i} has sort {s:?}, expected {expected:?}",
                    sig.name
                ));
            }
            raw[i] = self.egraph.canonical_val_const(expected, rv);
        }
        Ok(self.egraph.has_rel(rel, &raw[..sig.args.len()]))
    }

    /// O(1) function lookup using ingested `node_table` indices.
    fn lookup_func_nodes_raw(
        &self,
        func: FuncId,
        node_args: &[usize],
    ) -> Result<Option<Val>, String> {
        let sig = func.sig();
        if node_args.len() != sig.args.len() {
            return Err(format!(
                "function {} expects {} args, got {}",
                sig.name,
                sig.args.len(),
                node_args.len()
            ));
        }
        let mut raw = [0u64; MAX_ARITY];
        for (i, (&expected, &nidx)) in sig.args.iter().zip(node_args.iter()).enumerate() {
            let (s, rv, _) = *self
                .node_table
                .get(nidx)
                .ok_or_else(|| format!("function {} arg {i} node {nidx} out of range", sig.name))?;
            if s != expected {
                return Err(format!(
                    "function {} arg {i} has sort {s:?}, expected {expected:?}",
                    sig.name
                ));
            }
            raw[i] = self.egraph.canonical_val_const(expected, rv);
        }
        Ok(self.egraph.lookup_func(func, &raw[..sig.args.len()]))
    }

    pub fn has_func_nodes(&self, func: FuncId, node_args: &[usize]) -> Result<bool, String> {
        Ok(self.lookup_func_nodes_raw(func, node_args)?.is_some())
    }

    pub fn lookup_i64_nodes(
        &self,
        func: FuncId,
        node_args: &[usize],
    ) -> Result<Option<i64>, String> {
        if func.sig().ret != Sort::I64 {
            return Err(format!("function {} does not return I64", func.sig().name));
        }
        Ok(self.lookup_func_nodes_raw(func, node_args)?.map(|v| v as i64))
    }

    pub fn lookup_str_nodes(
        &self,
        func: FuncId,
        node_args: &[usize],
    ) -> Result<Option<&str>, String> {
        if func.sig().ret != Sort::Str {
            return Err(format!("function {} does not return Str", func.sig().name));
        }
        Ok(self
            .lookup_func_nodes_raw(func, node_args)?
            .map(|v| self.egraph.strings[v as usize].as_str()))
    }

    pub fn lookup_i64_vec_nodes(
        &self,
        func: FuncId,
        node_args: &[usize],
    ) -> Result<Option<&[i64]>, String> {
        if func.sig().ret != Sort::I64Vec {
            return Err(format!(
                "function {} does not return I64Vec",
                func.sig().name
            ));
        }
        Ok(self
            .lookup_func_nodes_raw(func, node_args)?
            .map(|v| self.egraph.i64_vecs[v as usize].as_slice()))
    }

    /// Incrementally ingests postorder `new_nodes`, `new_seeds`, and `new_roots` into
    /// `self.node_table` and `self.egraph` without formatting or parsing s-expressions.
    pub fn ingest_delta(
        &mut self,
        new_nodes: &[TypedNodeDef],
        new_seeds: &[TypedSeed],
        new_roots: &[(String, usize)],
    ) -> Result<BTreeMap<String, (u32, u32)>, String> {
        if (!new_nodes.is_empty() || !new_seeds.is_empty())
            && (self.egraph.epoch > 1 || self.egraph.total_rows() > 0)
        {
            self.egraph.epoch += 1;
        }
        self.node_table.reserve(new_nodes.len());
        for def in new_nodes {
            let idx = self.node_table.len();
            let entry = match def {
                TypedNodeDef::Int(v) => (Sort::I64, *v as Val, *v as Val),
                TypedNodeDef::Float(bits) => {
                    let b = Self::canonical_float_bits(*bits);
                    (Sort::F64, b, b)
                }
                TypedNodeDef::Str(s) => {
                    let id = self.egraph.intern_str(s) as Val;
                    (Sort::Str, id, id)
                }
                TypedNodeDef::IntVec(xs) => {
                    let id = self.egraph.intern_i64_vec(xs.clone()) as Val;
                    (Sort::I64Vec, id, id)
                }
                TypedNodeDef::TermVec(indices) => {
                    let mut raw_cls = Vec::with_capacity(indices.len());
                    let mut orig_enodes = Vec::with_capacity(indices.len());
                    for &child_idx in indices {
                        let (s, rv, ov) = *self.node_table.get(child_idx).ok_or_else(|| {
                            format!("TermVec node {idx} references forward/invalid child {child_idx}")
                        })?;
                        if s != Sort::Term {
                            return Err(format!(
                                "TermVec node {idx} child {child_idx} has sort {s:?}, expected Term"
                            ));
                        }
                        raw_cls.push(rv as u32);
                        orig_enodes.push(ov as u32);
                    }
                    let (canon_tv, orig_tv) = self
                        .egraph
                        .intern_term_vec_preserving_origin(raw_cls, orig_enodes);
                    self.frozen.snapshot_term_vec(&self.egraph, orig_tv);
                    (Sort::TermVec, canon_tv as Val, orig_tv as Val)
                }
                TypedNodeDef::Ctor { ctor, children } => {
                    let sig = ctor.sig();
                    if children.len() != sig.args.len() {
                        return Err(format!(
                            "node {idx} ({}) expects {} children, got {}",
                            sig.name,
                            sig.args.len(),
                            children.len()
                        ));
                    }
                    let mut raw = [0u64; MAX_ARITY];
                    let mut orig = [0u64; MAX_ARITY];
                    for (ci, (&expected, &child_idx)) in
                        sig.args.iter().zip(children.iter()).enumerate()
                    {
                        let (s, rv, ov) = *self.node_table.get(child_idx).ok_or_else(|| {
                            format!(
                                "node {idx} ({}) references forward/invalid child {child_idx}",
                                sig.name
                            )
                        })?;
                        if s != expected {
                            return Err(format!(
                                "node {idx} ({}) arg {ci} has sort {s:?}, expected {expected:?}",
                                sig.name
                            ));
                        }
                        raw[ci] = rv;
                        orig[ci] = ov;
                    }
                    let n = sig.args.len();
                    let (cls, enode, _) = self
                        .egraph
                        .add_ctor_preserving_origin(*ctor, &raw[..n], &orig[..n]);
                    self.frozen.snapshot_enode_tree(&self.egraph, enode);
                    if *ctor == CtorId::TermBundle {
                        self.frozen.input_bundle_enodes.push(enode);
                    }
                    (sig.ret, cls as Val, enode as Val)
                }
            };
            self.node_table.push(entry);
        }

        let mut any_union = false;
        for seed in new_seeds {
            match seed {
                TypedSeed::Set { func, args, val } => {
                    let sig = func.sig();
                    if args.len() != sig.args.len() {
                        return Err(format!(
                            "function {} expects {} args, got {}",
                            sig.name,
                            sig.args.len(),
                            args.len()
                        ));
                    }
                    let mut raw = [0u64; MAX_ARITY];
                    let mut orig = [0u64; MAX_ARITY];
                    for (ci, (&expected, &nidx)) in sig.args.iter().zip(args.iter()).enumerate() {
                        let (s, rv, ov) = *self.node_table.get(nidx).ok_or_else(|| {
                            format!("set {} arg {ci} index {nidx} out of range", sig.name)
                        })?;
                        if s != expected {
                            return Err(format!(
                                "set {} arg {ci} has sort {s:?}, expected {expected:?}",
                                sig.name
                            ));
                        }
                        raw[ci] = rv;
                        orig[ci] = ov;
                    }
                    let (vs, vrv, vov) = *self.node_table.get(*val).ok_or_else(|| {
                        format!("set {} value index {val} out of range", sig.name)
                    })?;
                    if vs != sig.ret {
                        return Err(format!(
                            "set {} value has sort {vs:?}, expected {:?}",
                            sig.name, sig.ret
                        ));
                    }
                    let seed_idx = self.next_seed_idx;
                    self.next_seed_idx += 1;
                    for (ci, &expected) in sig.args.iter().enumerate() {
                        self.frozen.snapshot_val(&self.egraph, expected, orig[ci]);
                    }
                    self.frozen.snapshot_val(&self.egraph, sig.ret, vov);
                    debug_assert_eq!(self.frozen.seeds.len(), seed_idx as usize);
                    self.frozen.seeds.push(FrozenSeed {
                        is_func: true,
                        table_id: *func as u8,
                        orig_args: TupleKey::from_slice(&orig[..sig.args.len()]),
                        orig_out: Some(vov),
                    });
                    self.egraph.set_func(
                        *func,
                        &raw[..sig.args.len()],
                        &orig[..sig.args.len()],
                        vrv,
                        vov,
                        FactWitness::InputSeed { seed_idx },
                    );
                }
                TypedSeed::Fact { rel, args } => {
                    let sig = rel.sig();
                    if args.len() != sig.args.len() {
                        return Err(format!(
                            "relation {} expects {} args, got {}",
                            sig.name,
                            sig.args.len(),
                            args.len()
                        ));
                    }
                    let mut raw = [0u64; MAX_ARITY];
                    let mut orig = [0u64; MAX_ARITY];
                    for (ci, (&expected, &nidx)) in sig.args.iter().zip(args.iter()).enumerate() {
                        let (s, rv, ov) = *self.node_table.get(nidx).ok_or_else(|| {
                            format!("fact {} arg {ci} index {nidx} out of range", sig.name)
                        })?;
                        if s != expected {
                            return Err(format!(
                                "fact {} arg {ci} has sort {s:?}, expected {expected:?}",
                                sig.name
                            ));
                        }
                        raw[ci] = rv;
                        orig[ci] = ov;
                    }
                    let seed_idx = self.next_seed_idx;
                    self.next_seed_idx += 1;
                    for (ci, &expected) in sig.args.iter().enumerate() {
                        self.frozen.snapshot_val(&self.egraph, expected, orig[ci]);
                    }
                    debug_assert_eq!(self.frozen.seeds.len(), seed_idx as usize);
                    self.frozen.seeds.push(FrozenSeed {
                        is_func: false,
                        table_id: *rel as u8,
                        orig_args: TupleKey::from_slice(&orig[..sig.args.len()]),
                        orig_out: None,
                    });
                    self.egraph.insert_rel(
                        *rel,
                        &raw[..sig.args.len()],
                        &orig[..sig.args.len()],
                        FactWitness::InputSeed { seed_idx },
                    );
                }
                TypedSeed::Union { lhs, rhs } => {
                    let (ls, lrv, lov) = *self
                        .node_table
                        .get(*lhs)
                        .ok_or_else(|| format!("union lhs index {lhs} out of range"))?;
                    let (rs, rrv, rov) = *self
                        .node_table
                        .get(*rhs)
                        .ok_or_else(|| format!("union rhs index {rhs} out of range"))?;
                    if ls != rs || ls.eq_sort_index().is_none() {
                        return Err(format!(
                            "union sort mismatch or non-EQ sort: lhs={ls:?}, rhs={rs:?}"
                        ));
                    }
                    self.frozen.snapshot_enode_tree(&self.egraph, lov as u32);
                    self.frozen.snapshot_enode_tree(&self.egraph, rov as u32);
                    let union_idx = self.next_union_idx;
                    self.next_union_idx += 1;
                    debug_assert_eq!(self.frozen.unions.len(), union_idx as usize);
                    self.frozen.unions.push((ls, lov as u32, rov as u32));
                    if self.egraph.union_classes_with_proof(
                        ls,
                        lrv as u32,
                        rrv as u32,
                        lov as u32,
                        rov as u32,
                        UnionReason::InputUnion { union_idx },
                    ) {
                        any_union = true;
                    }
                }
            }
        }
        if any_union {
            self.egraph.epoch += 1;
            self.egraph.rebuild();
        }

        let mut root_map = BTreeMap::new();
        for (name, root_idx) in new_roots {
            let (s, rv, ov) = *self
                .node_table
                .get(*root_idx)
                .ok_or_else(|| format!("root {name:?} index {root_idx} out of range"))?;
            let root_func = match s {
                Sort::Term => FuncId::RimeRoot,
                Sort::Affine => FuncId::RimeTokenRoot,
                Sort::Chunk => FuncId::RimeChunkRoot,
                _ => {
                    return Err(format!(
                        "root {name:?} has unsupported root sort {s:?}"
                    ));
                }
            };
            let canon_rv =
                self.bind_named_root_enode(root_func, name, s, rv as u32, ov as u32)?;
            root_map.insert(name.clone(), (canon_rv, ov as u32));
        }
        Ok(root_map)
    }

    /// Ingests one complete postorder [`TypedRegionJob`] directly into `self.egraph` without
    /// formatting or parsing s-expressions, returning `root_name -> (canon_class, input_orig_enode)`.
    pub fn ingest_region_job(
        &mut self,
        job: &TypedRegionJob,
    ) -> Result<BTreeMap<String, (u32, u32)>, String> {
        self.ingest_delta(&job.nodes, &job.seeds, &job.roots)
    }

    /// Runs the standard saturation schedule (`fact_rulesets` saturated before each step ruleset
    /// and once at completion, up to derived `(node_limit, iter_limit)`).
    pub fn saturate_rulesets(
        &mut self,
        fact_rulesets: &[&CompiledRuleset],
        step_rulesets: &[(&str, &CompiledRuleset)],
        equations: usize,
        depth: usize,
        saturation: Saturation,
    ) -> Result<SaturationReport, AlgebraError> {
        let (node_limit, iter_limit) = saturation.checked_limits(equations, depth)?;
        let mut fact_cursors = vec![0u32; fact_rulesets.len()];
        let mut step_cursors = vec![0u32; step_rulesets.len()];
        let mut fired: BTreeMap<String, usize> = BTreeMap::new();
        for &(name, _) in step_rulesets {
            fired.insert(name.to_owned(), 0);
        }

        let run_facts = |eg: &mut NativeEGraph,
                         buf: &mut MatchBuffer,
                         cursors: &mut [u32]| {
            if fact_rulesets.is_empty() {
                return;
            }
            loop {
                let mut any = false;
                for (i, rs) in fact_rulesets.iter().enumerate() {
                    let res = saturate_ruleset(eg, rs, &mut cursors[i], usize::MAX, usize::MAX, buf);
                    any |= res.changed;
                }
                if !any {
                    break;
                }
            }
        };

        // Initial fact closure before first rewrite iteration.
        run_facts(&mut self.egraph, &mut self.buf, &mut fact_cursors);

        let mut iterations = 0usize;
        let mut limited = false;
        let mut facts_settled = true;

        if !step_rulesets.is_empty() {
            loop {
                if iterations == iter_limit || self.egraph.total_rows() > node_limit {
                    limited = true;
                    break;
                }
                let mut updated = false;
                for (si, &(name, rs)) in step_rulesets.iter().enumerate() {
                    if !facts_settled {
                        run_facts(&mut self.egraph, &mut self.buf, &mut fact_cursors);
                    }
                    let res = saturate_ruleset(
                        &mut self.egraph,
                        rs,
                        &mut step_cursors[si],
                        1,
                        usize::MAX,
                        &mut self.buf,
                    );
                    if let Some(cnt) = fired.get_mut(name) {
                        *cnt += res.rules_fired;
                    }
                    updated |= res.changed;
                    facts_settled = !res.changed;
                }
                iterations += 1;
                if !updated {
                    break;
                }
            }
            if !facts_settled {
                run_facts(&mut self.egraph, &mut self.buf, &mut fact_cursors);
            }
        }

        Ok(SaturationReport {
            equations,
            admitted: step_rulesets.iter().map(|&(n, _)| n.to_owned()).collect(),
            fired,
            node_limit,
            iter_limit,
            iterations,
            nodes: self.egraph.total_rows(),
            limited,
        })
    }

    /// Resolves built-in `Term` rulesets by display name or egglog ID (plus any type-checked
    /// runtime `extra_rulesets`) and saturates with `rs_facts` as the fact closure ruleset.
    pub fn saturate_term_region(
        &mut self,
        admitted_names: &[String],
        extra_rulesets: &[(&str, &CompiledRuleset)],
        equations: usize,
        depth: usize,
        saturation: Saturation,
    ) -> Result<SaturationReport, AlgebraError> {
        let builtins = builtin_term_rulesets();
        let rs_facts = &builtins["rs_facts"];
        let mut steps: Vec<(&str, &CompiledRuleset)> =
            Vec::with_capacity(admitted_names.len() + extra_rulesets.len());
        for name in admitted_names {
            let key = resolve_builtin_term_ruleset_key(name)?;
            steps.push((name.as_str(), &builtins[key]));
        }
        for &(name, rs) in extra_rulesets {
            steps.push((name, rs));
        }
        self.saturate_rulesets(&[rs_facts], &steps, equations, depth, saturation)
    }
}

pub(crate) fn resolve_builtin_term_ruleset_key(name: &str) -> Result<&'static str, AlgebraError> {
    match name {
        "facts" | "rs_facts" => Ok("rs_facts"),
        "identities" | "rs_identities" => Ok("rs_identities"),
        "contracted" | "rs_contracted" => Ok("rs_contracted"),
        "stable" | "rs_stable" => Ok("rs_stable"),
        "linear" | "rs_linear" => Ok("rs_linear"),
        "reuse" | "rs_reuse" => Ok("rs_reuse"),
        "joined" | "rs_joined" => Ok("rs_joined"),
        "undifferentiated extrema" | "rs_undifferentiated_extrema" => {
            Ok("rs_undifferentiated_extrema")
        }
        "carrying" | "rs_carrying" => Ok("rs_carrying"),
        "carried" | "rs_carried" => Ok("rs_carried"),
        "summed" | "rs_summed" => Ok("rs_summed"),
        other => Err(AlgebraError::UnknownRuleset(other.to_owned())),
    }
}
