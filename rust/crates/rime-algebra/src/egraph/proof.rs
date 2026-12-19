//! Concrete-term proof forest replay -> forward-pass CSR `EquationalCert` (`egraph/proof.rs`).
//!
//! Equational certificate invariants:
//! - Walks the uncompressed Nieuwenhuis-Oliveras `proof_parent` forest between two concrete
//!   `OrigENode` endpoints (`input_root_enode` and `extracted_root_enode`).
//! - Emits a single forward-pass CSR array of `CertStep`s where EVERY referenced step index
//!   satisfies `ref_step < cur_step` (matching `CheckedDag` Aeneas/Lean proof discipline).
//! - Expands every `UnionReason::Congruence` edge recursively over child `OrigENode`s (and
//!   element-by-element over immutable `TermVecEntry::orig_enodes` for `TermBundle`).
//! - Expands every `UnionReason::Rule` edge with concrete `subst` terms, child-bridge `Cong`/`Trans`
//!   chains, and recursively emitted `FactInput` / `FactCong` / `FactRule` premise witnesses.
//! - Tags `UnionReason::InputUnion` (`equal=`) and `experimental` runtime rules explicitly so the
//!   Lean checker NEVER mistakes an explicit premise or unproved dynamic rule for an unconditional
//!   theorem.
//! - Never exposes union-find equality as certified FP equality; `Token` recognition carries a
//!   separate symbolic judgment (`JudgmentKind::TokenSymbolic`, NOT `Exact`).

use std::collections::HashMap;

use crate::egraph::{FACT_WITNESS_TAG, FactWitness, NativeEGraph, ProofEdge, UnionReason, Val};
use crate::schema::{ALL_FUNCS, ALL_RELS, CtorId, Sort};

/// Soundness judgment class attached to a certificate (Token != Exact!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgmentKind {
    /// Bit-preserving / same-rounding `Term` equivalence (accurate mode).
    TermExact,
    /// Range-guarded `Term` reordering (default mode, explicit range hypotheses).
    TermReorders,
    /// Candidate-specific bounded accuracy (not transitive equality).
    TermBounded,
    /// Symbolic `Token`/`Affine` recognition (includes FP-nonassociative reassociation).
    TokenSymbolic,
    /// `Chunk` algebraic derivation (WY / doubling / substitution).
    ChunkAlgebraic,
}

/// One node in the certificate's concrete-term pool (flat CSR, including proof-only `FormOf`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertTermOp {
    Ctor(CtorId),
    IntLit(i64),
    FloatLit(u64),
    StrLit(u32),
    I64VecLit { start: usize, len: usize },
    TermVec,
}

/// Flat CSR concrete-term table referenced by `CertStep`s (Aeneas-extractable, zero `String`).
#[derive(Debug, Clone, Default)]
pub struct CertTermPool {
    pub ops: Vec<CertTermOp>,
    pub child_indptr: Vec<usize>,
    pub child_indices: Vec<usize>,
    pub str_bytes: Vec<u8>,
    pub str_indptr: Vec<usize>,
    pub i64_vec_words: Vec<i64>,
    pub i64_vec_indptr: Vec<usize>,
}

/// One step in a forward-pass equational + fact derivation (`ref_step < cur_step` everywhere).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertStep {
    /// `t == t`
    Refl { term: usize },
    /// `b == a` from step `s: a == b`
    Symm { prev: usize },
    /// `a == c` from `s1: a == b` and `s2: b == c`
    Trans { left: usize, right: usize },
    /// `C(a_0, ..., a_{k-1}) == C(b_0, ..., b_{k-1})` from child equality steps `child_eqs`
    /// stored in `cert.ref_steps[ref_start..ref_start + ref_len]`.
    Cong {
        lhs: usize,
        rhs: usize,
        ref_start: usize,
        ref_len: usize,
    },
    /// Explicit caller-supplied union (`error.py:110-113`), kept as a named hypothesis.
    InputUnion {
        union_idx: u32,
        lhs: usize,
        rhs: usize,
    },
    /// Rule equality `inst(lhs, subst) == inst(rhs, subst)` from premise steps
    /// `cert.ref_steps[premise_start..premise_start + premise_len]`.
    Rule {
        rule_id: u32,
        forward: bool,
        experimental: bool,
        lhs: usize,
        rhs: usize,
        subst_start: usize,
        subst_len: usize,
        premise_start: usize,
        premise_len: usize,
    },
    /// Input seed fact (relation or function row) verified against frozen input contract.
    FactInput {
        seed_idx: u32,
        is_func: bool,
        table_id: u8,
        arg_start: usize,
        arg_len: usize,
        out_term: Option<usize>,
    },
    /// Transport a fact across congruent concrete argument/output terms using earlier eq steps.
    FactCong {
        base_fact_step: usize,
        arg_start: usize,
        arg_len: usize,
        out_term: Option<usize>,
        ref_start: usize,
        ref_len: usize,
    },
    /// Fact (relation or function row) derived by a rule from earlier premise steps.
    FactRule {
        rule_id: u32,
        experimental: bool,
        is_func: bool,
        table_id: u8,
        arg_start: usize,
        arg_len: usize,
        out_term: Option<usize>,
        subst_start: usize,
        subst_len: usize,
        premise_start: usize,
        premise_len: usize,
    },
}

/// Complete forward-pass equational certificate proving `input_root == extracted_root`.
#[derive(Debug, Clone)]
pub struct EquationalCert {
    pub judgment: JudgmentKind,
    pub pool: CertTermPool,
    pub steps: Vec<CertStep>,
    /// Flat CSR pool of earlier step indices referenced by `Cong`, `Rule`, `FactCong`, `FactRule`.
    pub ref_steps: Vec<usize>,
    /// Flat CSR pool of concrete term IDs referenced by rule substitutions and fact arguments.
    pub term_args: Vec<usize>,
    pub input_root_term: usize,
    pub extracted_root_term: usize,
    /// Final step proving `input_root_term == extracted_root_term`.
    pub final_step: usize,
}

/// Stateful proof emitter caching already-emitted `(u_enode, v_enode) -> step_idx` and
/// `fact_witness_id -> step_idx` so shared DAG sub-proofs stay linear in certificate size.
pub struct CertEmitter<'a> {
    egraph: &'a NativeEGraph,
    pool: CertTermPool,
    steps: Vec<CertStep>,
    ref_steps: Vec<usize>,
    term_args: Vec<usize>,
    enode_to_term: HashMap<u32, usize>,
    eq_cache: HashMap<(u32, u32), usize>,
    fact_cache: HashMap<u32, usize>,
}

impl<'a> CertEmitter<'a> {
    pub fn new(egraph: &'a NativeEGraph) -> Self {
        let mut pool = CertTermPool::default();
        pool.child_indptr.push(0);
        pool.str_indptr.push(0);
        pool.i64_vec_indptr.push(0);
        // Copy interned strings once as flat byte CSR (`Vec<u8>` + `Vec<usize>`).
        for s in &egraph.strings {
            pool.str_bytes.extend_from_slice(s.as_bytes());
            pool.str_indptr.push(pool.str_bytes.len());
        }
        Self {
            egraph,
            pool,
            steps: Vec::new(),
            ref_steps: Vec::new(),
            term_args: Vec::new(),
            enode_to_term: HashMap::new(),
            eq_cache: HashMap::new(),
            fact_cache: HashMap::new(),
        }
    }

    /// Lowers an immutable `OrigENode` iteratively in postorder into `self.pool` (memoized, O(1) stack).
    pub fn lower_enode(&mut self, start_enode: u32) -> usize {
        if let Some(&tid) = self.enode_to_term.get(&start_enode) {
            return tid;
        }
        let mut stack: Vec<(u32, bool)> = vec![(start_enode, false)];
        while let Some((enode_id, ready)) = stack.pop() {
            if self.enode_to_term.contains_key(&enode_id) {
                continue;
            }
            let node = &self.egraph.orig_enodes[enode_id as usize];
            let sig = node.ctor.sig();
            if !ready {
                stack.push((enode_id, true));
                for (i, &arg_sort) in sig.args.iter().enumerate().rev() {
                    let v = node.orig_args.vals[i];
                    if arg_sort.is_eq_sort() {
                        let child_e = v as u32;
                        if !self.enode_to_term.contains_key(&child_e) {
                            stack.push((child_e, false));
                        }
                    } else if arg_sort == Sort::TermVec {
                        for &elem_e in self.egraph.term_vecs[v as usize].orig_enodes.iter().rev() {
                            if !self.enode_to_term.contains_key(&elem_e) {
                                stack.push((elem_e, false));
                            }
                        }
                    }
                }
                continue;
            }
            let mut children = Vec::with_capacity(sig.args.len());
            for (i, &arg_sort) in sig.args.iter().enumerate() {
                let v = node.orig_args.vals[i];
                let child_tid = if arg_sort.is_eq_sort() {
                    self.enode_to_term[&(v as u32)]
                } else {
                    self.lower_val(arg_sort, v)
                };
                children.push(child_tid);
            }
            let tid = self.push_term(CertTermOp::Ctor(node.ctor), &children);
            self.enode_to_term.insert(enode_id, tid);
        }
        self.enode_to_term[&start_enode]
    }

    fn lower_val(&mut self, sort: Sort, val: Val) -> usize {
        if sort.is_eq_sort() {
            return self.lower_enode(val as u32);
        }
        match sort {
            Sort::I64 => self.push_term(CertTermOp::IntLit(val as i64), &[]),
            Sort::F64 => self.push_term(CertTermOp::FloatLit(val), &[]),
            Sort::Str => self.push_term(CertTermOp::StrLit(val as u32), &[]),
            Sort::I64Vec => {
                let slice = &self.egraph.i64_vecs[val as usize];
                let start = self.pool.i64_vec_words.len();
                self.pool.i64_vec_words.extend_from_slice(slice);
                self.pool.i64_vec_indptr.push(self.pool.i64_vec_words.len());
                self.push_term(
                    CertTermOp::I64VecLit {
                        start,
                        len: slice.len(),
                    },
                    &[],
                )
            }
            Sort::TermVec => {
                let orig = &self.egraph.term_vecs[val as usize].orig_enodes;
                let mut elems = Vec::with_capacity(orig.len());
                for &elem_enode in orig {
                    elems.push(self.lower_enode(elem_enode));
                }
                self.push_term(CertTermOp::TermVec, &elems)
            }
            _ => unreachable!(),
        }
    }

    fn push_term(&mut self, op: CertTermOp, children: &[usize]) -> usize {
        let tid = self.pool.ops.len();
        self.pool.ops.push(op);
        self.pool.child_indices.extend_from_slice(children);
        self.pool.child_indptr.push(self.pool.child_indices.len());
        tid
    }

    /// Emits a forward-pass proof step establishing `lower_enode(a) == lower_enode(b)` by
    /// finding their lowest common ancestor in the uncompressed `proof_parent` forest.
    pub fn prove_enodes_equal(&mut self, a: u32, b: u32) -> Result<usize, String> {
        if let Some(&step) = self.eq_cache.get(&(a, b)) {
            return Ok(step);
        }
        if a == b {
            let t = self.lower_enode(a);
            let step = self.steps.len();
            self.steps.push(CertStep::Refl { term: t });
            self.eq_cache.insert((a, b), step);
            return Ok(step);
        }
        // Collect ancestor chain of `a` up to its proof-tree root.
        let mut a_ancestors: HashMap<u32, usize> = HashMap::new();
        let mut a_path: Vec<(u32, u32, u32)> = Vec::new(); // (from, to, edge_id)
        let mut cur = a;
        a_ancestors.insert(cur, 0);
        while let Some((parent, edge_id)) = self.egraph.proof_parent[cur as usize] {
            a_path.push((cur, parent, edge_id));
            cur = parent;
            a_ancestors.insert(cur, a_path.len());
        }
        // Walk up from `b` until meeting an ancestor of `a` (LCA).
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

        // Compose `a -> ... -> lca` followed by reversed `lca -> ... -> b`.
        let mut hops: Vec<(u32, u32, u32)> = Vec::with_capacity(lca_a_len + b_path.len());
        for &(u, v, eid) in &a_path[..lca_a_len] {
            hops.push((u, v, eid));
        }
        for &(u, v, eid) in b_path.iter().rev() {
            hops.push((v, u, eid));
        }

        let mut acc_step: Option<usize> = None;
        for (from, to, edge_id) in hops {
            let hop_step = self.emit_edge(from, to, edge_id)?;
            acc_step = Some(match acc_step {
                None => hop_step,
                Some(prev) => {
                    let s = self.steps.len();
                    self.steps.push(CertStep::Trans {
                        left: prev,
                        right: hop_step,
                    });
                    s
                }
            });
        }
        let final_step = acc_step.expect("distinct enodes require at least one hop");
        self.eq_cache.insert((a, b), final_step);
        Ok(final_step)
    }

    fn emit_edge(&mut self, from: u32, to: u32, edge_id: u32) -> Result<usize, String> {
        let edge: &ProofEdge = &self.egraph.proof_edges[edge_id as usize];
        let direct = edge.u_enode == from && edge.v_enode == to;
        debug_assert!(direct || (edge.u_enode == to && edge.v_enode == from));
        let (u, v) = (edge.u_enode, edge.v_enode);

        let raw_step = match &edge.reason {
            UnionReason::InputUnion { union_idx } => {
                let lhs = self.lower_enode(u);
                let rhs = self.lower_enode(v);
                let s = self.steps.len();
                self.steps.push(CertStep::InputUnion {
                    union_idx: *union_idx,
                    lhs,
                    rhs,
                });
                s
            }
            UnionReason::Congruence => self.emit_congruence(u, v)?,
            UnionReason::Rule {
                rule_id,
                forward,
                experimental,
                subst_start,
                subst_len,
                premise_start,
                premise_len,
            } => {
                let lhs = self.lower_enode(u);
                let rhs = self.lower_enode(v);
                // Emit every premise fact witness BEFORE this rule step (`ref_step < cur_step`).
                let mut prem_steps = Vec::with_capacity(*premise_len as usize);
                let p_lo = *premise_start as usize;
                let p_hi = p_lo + *premise_len as usize;
                for &sub_w in &self.egraph.premise_pool[p_lo..p_hi] {
                    if (sub_w & FACT_WITNESS_TAG) != 0 {
                        prem_steps.push(self.emit_fact_witness(sub_w & !FACT_WITNESS_TAG)?);
                    }
                }
                let p_start = self.ref_steps.len();
                self.ref_steps.extend_from_slice(&prem_steps);
                // Lower concrete typed substitution values into `term_args`.
                let s_start = self.term_args.len();
                let s_lo = *subst_start as usize;
                let s_hi = s_lo + *subst_len as usize;
                let mut lowered_subst = Vec::with_capacity(*subst_len as usize);
                for &(sort, val) in &self.egraph.subst_pool[s_lo..s_hi] {
                    lowered_subst.push(self.lower_val(sort, val));
                }
                self.term_args.extend_from_slice(&lowered_subst);
                let s_len = self.term_args.len() - s_start;
                let s = self.steps.len();
                self.steps.push(CertStep::Rule {
                    rule_id: *rule_id,
                    forward: *forward,
                    experimental: *experimental,
                    lhs,
                    rhs,
                    subst_start: s_start,
                    subst_len: s_len,
                    premise_start: p_start,
                    premise_len: prem_steps.len(),
                });
                s
            }
        };

        if direct {
            Ok(raw_step)
        } else {
            let s = self.steps.len();
            self.steps.push(CertStep::Symm { prev: raw_step });
            Ok(s)
        }
    }

    fn emit_term_vec_congruence(&mut self, vu: Val, vv: Val) -> Result<usize, String> {
        let eu = &self.egraph.term_vecs[vu as usize].orig_enodes;
        let ev = &self.egraph.term_vecs[vv as usize].orig_enodes;
        if eu.len() != ev.len() {
            return Err("TermVec congruence length mismatch".into());
        }
        let mut elem_steps = Vec::with_capacity(eu.len());
        for (&a_e, &b_e) in eu.iter().zip(ev.iter()) {
            elem_steps.push(self.prove_enodes_equal(a_e, b_e)?);
        }
        let lhs_tv = self.lower_val(Sort::TermVec, vu);
        let rhs_tv = self.lower_val(Sort::TermVec, vv);
        let r_start = self.ref_steps.len();
        self.ref_steps.extend_from_slice(&elem_steps);
        let tv_step = self.steps.len();
        self.steps.push(CertStep::Cong {
            lhs: lhs_tv,
            rhs: rhs_tv,
            ref_start: r_start,
            ref_len: elem_steps.len(),
        });
        Ok(tv_step)
    }

    fn emit_congruence(&mut self, u: u32, v: u32) -> Result<usize, String> {
        let nu = &self.egraph.orig_enodes[u as usize];
        let nv = &self.egraph.orig_enodes[v as usize];
        if nu.ctor != nv.ctor {
            return Err(format!(
                "congruence mismatch: {:?} vs {:?}",
                nu.ctor, nv.ctor
            ));
        }
        let sig = nu.ctor.sig();
        let mut child_eq_steps = Vec::with_capacity(sig.args.len());
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            let vu = nu.orig_args.vals[i];
            let vv = nv.orig_args.vals[i];
            if arg_sort.is_eq_sort() {
                child_eq_steps.push(self.prove_enodes_equal(vu as u32, vv as u32)?);
            } else if arg_sort == Sort::TermVec {
                child_eq_steps.push(self.emit_term_vec_congruence(vu, vv)?);
            } else {
                if vu != vv {
                    return Err(format!("congruence value mismatch at arg {i}"));
                }
                let t = self.lower_val(arg_sort, vu);
                let r = self.steps.len();
                self.steps.push(CertStep::Refl { term: t });
                child_eq_steps.push(r);
            }
        }
        let lhs = self.lower_enode(u);
        let rhs = self.lower_enode(v);
        let ref_start = self.ref_steps.len();
        self.ref_steps.extend_from_slice(&child_eq_steps);
        let s = self.steps.len();
        self.steps.push(CertStep::Cong {
            lhs,
            rhs,
            ref_start,
            ref_len: child_eq_steps.len(),
        });
        Ok(s)
    }

    fn emit_fact_witness(&mut self, fw_id: u32) -> Result<usize, String> {
        if let Some(&step) = self.fact_cache.get(&fw_id) {
            return Ok(step);
        }
        let rec = self.egraph.fact_witnesses[fw_id as usize].clone();
        let (arg_sorts, ret_sort): (&[Sort], Option<Sort>) = if rec.is_func {
            let sig = ALL_FUNCS[rec.table_id as usize].sig();
            (sig.args, Some(sig.ret))
        } else {
            (ALL_RELS[rec.table_id as usize].sig().args, None)
        };
        let mut lowered_args = Vec::with_capacity(arg_sorts.len());
        for (i, &s) in arg_sorts.iter().enumerate() {
            lowered_args.push(self.lower_val(s, rec.orig_args.vals[i]));
        }
        let out_term = match (ret_sort, rec.orig_out) {
            (Some(rs), Some(ov)) => Some(self.lower_val(rs, ov)),
            _ => None,
        };
        let step = match rec.kind {
            FactWitness::InputSeed { seed_idx } => {
                let arg_start = self.term_args.len();
                self.term_args.extend_from_slice(&lowered_args);
                let s = self.steps.len();
                self.steps.push(CertStep::FactInput {
                    seed_idx,
                    is_func: rec.is_func,
                    table_id: rec.table_id,
                    arg_start,
                    arg_len: lowered_args.len(),
                    out_term,
                });
                s
            }
            FactWitness::RuleDerived {
                rule_id,
                experimental,
                subst_start,
                subst_len,
                premise_start,
                premise_len,
            } => {
                let p_lo = premise_start as usize;
                let p_hi = p_lo + premise_len as usize;
                let mut prem_steps = Vec::with_capacity(premise_len as usize);
                for &sub_w in &self.egraph.premise_pool[p_lo..p_hi] {
                    if (sub_w & FACT_WITNESS_TAG) != 0 {
                        prem_steps.push(self.emit_fact_witness(sub_w & !FACT_WITNESS_TAG)?);
                    }
                }
                let s_lo = subst_start as usize;
                let s_hi = s_lo + subst_len as usize;
                let mut lowered_subst = Vec::with_capacity(subst_len as usize);
                for &(sort, val) in &self.egraph.subst_pool[s_lo..s_hi] {
                    lowered_subst.push(self.lower_val(sort, val));
                }
                let arg_start = self.term_args.len();
                self.term_args.extend_from_slice(&lowered_args);
                let subst_term_start = self.term_args.len();
                self.term_args.extend_from_slice(&lowered_subst);
                let p_start = self.ref_steps.len();
                self.ref_steps.extend_from_slice(&prem_steps);
                let s = self.steps.len();
                self.steps.push(CertStep::FactRule {
                    rule_id,
                    experimental,
                    is_func: rec.is_func,
                    table_id: rec.table_id,
                    arg_start,
                    arg_len: lowered_args.len(),
                    out_term,
                    subst_start: subst_term_start,
                    subst_len: lowered_subst.len(),
                    premise_start: p_start,
                    premise_len: prem_steps.len(),
                });
                s
            }
        };
        self.fact_cache.insert(fw_id, step);
        Ok(step)
    }

    /// Proves that fact witness `fw_id` holds at concrete `(target_args, target_out)`, wrapping
    /// the base fact step in `CertStep::FactCong` with concrete argument/output equality chains
    /// whenever any EQ-sort or `TermVec` argument differs from the witness's original e-nodes.
    pub fn prove_fact_for_args(
        &mut self,
        fw_id: u32,
        target_args: &[Val],
        target_out: Option<Val>,
    ) -> Result<usize, String> {
        let base_step = self.emit_fact_witness(fw_id)?;
        let rec = self.egraph.fact_witnesses[fw_id as usize].clone();
        let (arg_sorts, ret_sort): (&[Sort], Option<Sort>) = if rec.is_func {
            let sig = ALL_FUNCS[rec.table_id as usize].sig();
            (sig.args, Some(sig.ret))
        } else {
            (ALL_RELS[rec.table_id as usize].sig().args, None)
        };
        if target_args.len() != arg_sorts.len() {
            return Err("prove_fact_for_args arity mismatch".into());
        }
        let mut any_diff = false;
        let mut eq_steps = Vec::with_capacity(arg_sorts.len() + usize::from(ret_sort.is_some()));
        let mut lowered_targets = Vec::with_capacity(arg_sorts.len());
        for (i, &s) in arg_sorts.iter().enumerate() {
            let orig_v = rec.orig_args.vals[i];
            let tgt_v = target_args[i];
            lowered_targets.push(self.lower_val(s, tgt_v));
            if orig_v != tgt_v {
                any_diff = true;
            }
            if s.is_eq_sort() {
                eq_steps.push(self.prove_enodes_equal(orig_v as u32, tgt_v as u32)?);
            } else if s == Sort::TermVec {
                eq_steps.push(self.emit_term_vec_congruence(orig_v, tgt_v)?);
            } else {
                if orig_v != tgt_v {
                    return Err(format!("non-EQ fact congruence mismatch at arg {i}"));
                }
                let t = self.lower_val(s, tgt_v);
                let r = self.steps.len();
                self.steps.push(CertStep::Refl { term: t });
                eq_steps.push(r);
            }
        }
        let lowered_out = match (ret_sort, rec.orig_out, target_out) {
            (Some(rs), Some(ov), Some(tv)) => {
                let lt = self.lower_val(rs, tv);
                if ov != tv {
                    any_diff = true;
                }
                if rs.is_eq_sort() {
                    eq_steps.push(self.prove_enodes_equal(ov as u32, tv as u32)?);
                } else if rs == Sort::TermVec {
                    eq_steps.push(self.emit_term_vec_congruence(ov, tv)?);
                } else {
                    if ov != tv {
                        return Err("non-EQ fact congruence output mismatch".into());
                    }
                    let r = self.steps.len();
                    self.steps.push(CertStep::Refl { term: lt });
                    eq_steps.push(r);
                }
                Some(lt)
            }
            _ => None,
        };
        if !any_diff {
            return Ok(base_step);
        }
        let arg_start = self.term_args.len();
        self.term_args.extend_from_slice(&lowered_targets);
        let ref_start = self.ref_steps.len();
        self.ref_steps.extend_from_slice(&eq_steps);
        let s = self.steps.len();
        self.steps.push(CertStep::FactCong {
            base_fact_step: base_step,
            arg_start,
            arg_len: lowered_targets.len(),
            out_term: lowered_out,
            ref_start,
            ref_len: eq_steps.len(),
        });
        Ok(s)
    }

    pub fn finish(
        self,
        judgment: JudgmentKind,
        input_root_term: usize,
        extracted_root_term: usize,
        final_step: usize,
    ) -> EquationalCert {
        EquationalCert {
            judgment,
            pool: self.pool,
            steps: self.steps,
            ref_steps: self.ref_steps,
            term_args: self.term_args,
            input_root_term,
            extracted_root_term,
            final_step,
        }
    }
}

impl EquationalCert {
    /// Checks strict forward-pass acyclicity (`ref_step < cur_step` for every step and ref).
    pub fn check_forward_pass(&self) -> bool {
        if self.final_step >= self.steps.len() {
            return false;
        }
        for (i, step) in self.steps.iter().enumerate() {
            let ok = match step {
                CertStep::Refl { .. } | CertStep::InputUnion { .. } | CertStep::FactInput { .. } => {
                    true
                }
                CertStep::Symm { prev } => *prev < i,
                CertStep::Trans { left, right } => *left < i && *right < i,
                CertStep::Cong {
                    ref_start, ref_len, ..
                } => {
                    *ref_start + *ref_len <= self.ref_steps.len()
                        && self.ref_steps[*ref_start..*ref_start + *ref_len]
                            .iter()
                            .all(|&r| r < i)
                }
                CertStep::Rule {
                    premise_start,
                    premise_len,
                    ..
                }
                | CertStep::FactRule {
                    premise_start,
                    premise_len,
                    ..
                } => {
                    *premise_start + *premise_len <= self.ref_steps.len()
                        && self.ref_steps[*premise_start..*premise_start + *premise_len]
                            .iter()
                            .all(|&r| r < i)
                }
                CertStep::FactCong {
                    base_fact_step,
                    ref_start,
                    ref_len,
                    ..
                } => {
                    *base_fact_step < i
                        && *ref_start + *ref_len <= self.ref_steps.len()
                        && self.ref_steps[*ref_start..*ref_start + *ref_len]
                            .iter()
                            .all(|&r| r < i)
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }
}
