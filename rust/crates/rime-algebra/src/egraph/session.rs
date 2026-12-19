//! Typed zero-s-expression interactive and batch session over [`NativeEGraph`] (`egraph/session.rs`).
//!
//! Replaces string-formatted s-expression programs, `"t17"` handles, and string queries with
//! dense `u32` e-class handles and typed `(CtorId, FuncId, RelId, Sort)` operations checked
//! against [`crate::schema`] before insertion.

use std::collections::BTreeMap;

use crate::egraph::compile::{CompiledRuleset, builtin_term_rulesets};
use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
use crate::egraph::{CANON_QNAN_BITS, FactWitness, MAX_ARITY, NativeEGraph, UnionReason, Val};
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

/// Interactive and batch native e-graph session with sequential seed/union provenance tracking
/// and persistent postorder `node_table` for zero-s-expression incremental ingestion.
#[derive(Debug, Default)]
pub struct NativeSession {
    pub egraph: NativeEGraph,
    node_table: Vec<(Sort, Val, Val)>,
    next_seed_idx: u32,
    next_union_idx: u32,
    buf: MatchBuffer,
}

impl NativeSession {
    pub fn new() -> Self {
        Self {
            egraph: NativeEGraph::new(),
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
                let rep = self.egraph.rep_enode(expected, canon);
                Ok((canon as Val, rep as Val))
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
                    let canon = self.check_eq_class(Sort::Term, cls)?;
                    orig_enodes.push(self.egraph.rep_enode(Sort::Term, canon));
                }
                let id = self.egraph.intern_term_vec(elems.clone(), orig_enodes) as Val;
                Ok((id, id))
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
        let (cls, enode, _) = self.egraph.add_ctor(ctor, &raw[..n], &orig[..n]);
        Ok((cls, enode))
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
        }
        let (out, orig_out) = self.encode_arg_mut(sig.ret, val)?;
        let seed_idx = self.next_seed_idx;
        self.next_seed_idx += 1;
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
        }
        let seed_idx = self.next_seed_idx;
        self.next_seed_idx += 1;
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
        let union_idx = self.next_union_idx;
        self.next_union_idx += 1;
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
        Ok(self.egraph.lookup_func(func, &raw[..sig.args.len()]))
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
        if func.sig().ret.eq_sort_index().is_none() {
            return Err(format!(
                "function {} does not return an equivalence sort",
                func.sig().name
            ));
        }
        Ok(self.lookup_func_raw(func, args)?.map(|v| v as u32))
    }

    /// Resolves the canonical EQ-sort e-class handle for an ingested `node_table` index.
    pub fn node_eclass(&self, node_idx: usize) -> Result<u32, String> {
        let (sort, rv, _) = *self
            .node_table
            .get(node_idx)
            .ok_or_else(|| format!("node index {node_idx} out of bounds"))?;
        let si = sort
            .eq_sort_index()
            .ok_or_else(|| format!("node {node_idx} has non-EQ sort {sort:?}"))?;
        Ok(self.egraph.uf[si].find_const(rv as u32))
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
                    let id = self.egraph.intern_term_vec(raw_cls, orig_enodes) as Val;
                    (Sort::TermVec, id, id)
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
                    let (cls, enode, _) = self.egraph.add_ctor(*ctor, &raw[..n], &orig[..n]);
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
                    let union_idx = self.next_union_idx;
                    self.next_union_idx += 1;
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
            let val_arg = match s {
                Sort::Term => TypedArg::Term(rv as u32),
                Sort::Affine => TypedArg::Affine(rv as u32),
                Sort::Chunk => TypedArg::Chunk(rv as u32),
                _ => unreachable!(),
            };
            self.set_fact(root_func, &[TypedArg::Str(name.clone())], &val_arg)?;
            let canon_rv = self.egraph.canonical_val_const(s, rv) as u32;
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
