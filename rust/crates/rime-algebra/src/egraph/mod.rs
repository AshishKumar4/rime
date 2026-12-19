//! Core typed relational e-graph (`egraph/mod.rs`).
//!
//! Core invariants:
//! - `#![forbid(unsafe_code)]`, dense `u32` arenas, sort-typed deterministic union-finds.
//! - Immutable original e-nodes (`OrigENode`) + uncompressed proof forest (`ProofEdge`) recorded
//!   at every `union` and congruence merge; facts/relations record `FactWitness` provenance.
//! - Merge-only-join `rebuild()` recanonicalizes constructors, `TermVec`s, relations, and function
//!   keys AND results; resolves `:merge old` deterministically by earliest insertion WITHOUT
//!   equating old and discarded outputs; bumps `epoch` on any changed surviving row so affected
//!   rules re-match merge-enabled joins on the next iteration.
//! - Visible canonical row count (`total_rows()`) tracks ONLY live canonical rows across Ctor,
//!   Func, and Rel tables (excluding interned atoms, dead rows, handles, and proof history).

use std::collections::HashMap;

pub mod bridge;
pub mod cert_table;
pub mod compile;
pub mod driver;
pub mod ematch;
pub mod proof;
pub mod session;

use crate::egraph::compile::{ConstLit, TableRef};
use crate::schema::{CTOR_COUNT, CtorId, FUNC_COUNT, FuncId, REL_COUNT, RelId, Sort};

/// Canonical quiet-NaN bit pattern matching Lean's binary64 model.
pub const CANON_QNAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// Bit flag distinguishing `Func`/`Rel` `FactWitnessId`s from `Ctor` `OrigENode` IDs in premise pools.
pub const FACT_WITNESS_TAG: u32 = 1u32 << 31;

/// Uniform 64-bit typed value payload:
/// - EQ-sorts (`Term`, `Token`, `Affine`, `Chunk`): `u32` e-class ID in low 32 bits.
/// - `I64`: two's-complement `i64 as u64`.
/// - `F64`: verbatim IEEE-754 binary64 bits (`-0.0` distinct from `+0.0`).
/// - `Str`: `u32` interned string ID.
/// - `I64Vec`: `u32` interned integer-vector ID (`0` = empty `I64Vec`).
/// - `TermVec`: `u32` congruent `TermVec` class ID (`0` = empty `TermVec`).
pub type Val = u64;

/// Maximum arity of any constructor, function, or relation in `schema.rs`
/// (`masked_weighted_central` / `masked_central_moment` have arity 10).
pub const MAX_ARITY: usize = 10;

/// Compact stack-stored tuple of up to `MAX_ARITY` typed values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TupleKey {
    pub len: u8,
    pub vals: [Val; MAX_ARITY],
}

impl TupleKey {
    #[inline]
    pub fn from_slice(slice: &[Val]) -> Self {
        debug_assert!(slice.len() <= MAX_ARITY);
        let mut vals = [0u64; MAX_ARITY];
        let len = slice.len();
        vals[..len].copy_from_slice(slice);
        Self {
            len: len as u8,
            vals,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[Val] {
        &self.vals[..self.len as usize]
    }
}

/// Deterministic minimum-representative dense `u32` union-find for one equivalence sort.
#[derive(Debug, Clone, Default)]
pub struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    #[inline]
    pub fn make_class(&mut self) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    #[inline]
    pub fn find_const(&self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            x = self.parent[x as usize];
        }
        x
    }

    #[inline]
    pub fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    /// Unions `a` and `b` deterministically toward the smaller class ID; returns `Some((winner, loser))`
    /// iff they were previously distinct.
    #[inline]
    pub fn union(&mut self, a: u32, b: u32) -> Option<(u32, u32)> {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return None;
        }
        if ra < rb {
            self.parent[rb as usize] = ra;
            Some((ra, rb))
        } else {
            self.parent[ra as usize] = rb;
            Some((rb, ra))
        }
    }
}

/// Immutable original concrete e-node created at ingress or rule action time (never mutated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrigENode {
    pub ctor: CtorId,
    /// Concrete argument values: for EQ-sort args, stores the concrete child `ENodeId` (u32);
    /// for `TermVec` args, stores the concrete original `TermVec` entry index (u32);
    /// for value args (`I64`, `F64`, `Str`, `I64Vec`), stores the concrete `Val`.
    pub orig_args: TupleKey,
    /// Initial e-class assigned at creation (current class is `uf.find(init_class)`).
    pub init_class: u32,
}

/// Proof justification for one union edge between two concrete e-nodes .
#[derive(Debug, Clone)]
pub enum UnionReason {
    /// Explicit caller union (`error.py:110-113`), tagged as an explicit premise (never unconditional).
    InputUnion { union_idx: u32 },
    /// Rule rewrite/union step: concrete rule ID, direction, concrete substitution values, and
    /// earlier fact/relation witness IDs for every guard premise.
    Rule {
        rule_id: u32,
        action_idx: u16,
        forward: bool,
        experimental: bool,
        subst_start: u32,
        subst_len: u16,
        premise_start: u32,
        premise_len: u16,
    },
    /// Congruence closure merge of two concrete constructor applications whose children merged.
    Congruence,
}

/// Proof provenance for one relation tuple or winning function row.
#[derive(Debug, Clone)]
pub enum FactWitness {
    /// Seeded before saturation (checked against frozen input contract during replay).
    InputSeed { seed_idx: u32 },
    /// Derived by a rule action from earlier premise witnesses + concrete substitution.
    RuleDerived {
        rule_id: u32,
        action_idx: u16,
        forward: bool,
        experimental: bool,
        subst_start: u32,
        subst_len: u16,
        premise_start: u32,
        premise_len: u16,
    },
}

/// Complete immutable provenance record for one inserted relation tuple or function row,
/// carrying concrete original argument/output e-nodes so `proof.rs` can emit `FactCong`.
#[derive(Debug, Clone)]
pub struct FactWitnessRecord {
    pub is_func: bool,
    pub table_id: u8,
    pub orig_args: TupleKey,
    pub orig_out: Option<Val>,
    pub kind: FactWitness,
}

/// Uncompressed explanation-forest edge connecting two concrete e-nodes `u_enode` and `v_enode`.
#[derive(Debug, Clone)]
pub struct ProofEdge {
    pub u_enode: u32,
    pub v_enode: u32,
    pub reason: UnionReason,
}

/// Single live/dead canonical row inside a `CtorTable`, `FuncTable`, or `RelTable`.
#[derive(Debug, Clone)]
pub struct TableRow {
    pub cols: TupleKey,
    /// For `CtorTable`: canonical output e-class. For `FuncTable`: canonical output `Val`.
    /// For `RelTable`: unused (0).
    pub out: Val,
    /// Concrete `ENodeId` (for `CtorTable`) or `FactWitnessId` (for `FuncTable`/`RelTable`).
    pub witness_id: u32,
    /// Last epoch in which this row was inserted OR had its canonical key/out changed by `rebuild`.
    pub epoch: u32,
    pub alive: bool,
}

/// Column-subset bitmask for compiled join-prefix indices (index actual join prefixes!).
pub type ColMask = u16;

/// Prefix hash index over a table's live canonical rows for one bound-column mask.
#[derive(Debug, Clone, Default)]
pub struct PrefixIndex {
    pub mask: ColMask,
    pub buckets: HashMap<TupleKey, Vec<usize>>,
}

impl PrefixIndex {
    pub fn new(mask: ColMask) -> Self {
        Self {
            mask,
            buckets: HashMap::new(),
        }
    }

    #[inline]
    pub fn extract_key(cols: &[Val], out: Option<Val>, mask: ColMask) -> TupleKey {
        let mut vals = [0u64; MAX_ARITY];
        let mut len = 0usize;
        let mut bit = 0usize;
        while bit < cols.len() {
            if (mask & (1u16 << bit)) != 0 {
                vals[len] = cols[bit];
                len += 1;
            }
            bit += 1;
        }
        if let Some(o) = out
            && (mask & (1u16 << cols.len())) != 0
        {
            vals[len] = o;
            len += 1;
        }
        TupleKey {
            len: len as u8,
            vals,
        }
    }

    pub fn insert(&mut self, cols: &[Val], out: Option<Val>, row_idx: usize) {
        let key = Self::extract_key(cols, out, self.mask);
        self.buckets.entry(key).or_default().push(row_idx);
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
    }
}

/// Generic canonical table shared by constructors, `:merge old` functions, and finite relations.
#[derive(Debug, Clone, Default)]
pub struct RelationTable {
    pub rows: Vec<TableRow>,
    pub key_to_row: HashMap<TupleKey, usize>,
    pub alive_count: usize,
    pub prefix_indices: Vec<PrefixIndex>,
    pub indices_dirty: bool,
    /// Monotone `(epoch, row_idx)` log enabling `O(log n + |delta|)` semi-naive delta scans.
    /// A log entry `(ep, idx)` is live iff `rows[idx].alive && rows[idx].epoch == ep`.
    pub epoch_log: Vec<(u32, usize)>,
    pub max_epoch: u32,
}

impl RelationTable {
    #[inline]
    pub fn record_epoch(&mut self, row_idx: usize, epoch: u32) {
        let row = &mut self.rows[row_idx];
        if row.epoch != epoch {
            row.epoch = epoch;
            self.epoch_log.push((epoch, row_idx));
            if epoch > self.max_epoch {
                self.max_epoch = epoch;
            }
        }
    }

    /// Returns slice of `(epoch, row_idx)` entries strictly newer than `after_epoch`.
    #[inline]
    pub fn delta_entries(&self, after_epoch: u32) -> &[(u32, usize)] {
        if self.max_epoch <= after_epoch {
            return &[];
        }
        let start = self.epoch_log.partition_point(|&(ep, _)| ep <= after_epoch);
        &self.epoch_log[start..]
    }

    #[inline]
    pub fn lookup_prefix(&self, mask: ColMask, key: &TupleKey) -> Option<&[usize]> {
        let idx = self.prefix_indices.iter().find(|p| p.mask == mask)?;
        idx.buckets.get(key).map(|v| v.as_slice())
    }

    pub fn insert_row_into_prefix_indices(&mut self, row_idx: usize, include_out: bool) {
        if self.prefix_indices.is_empty() || self.indices_dirty {
            return;
        }
        let row = &self.rows[row_idx];
        let out = if include_out { Some(row.out) } else { None };
        for idx in &mut self.prefix_indices {
            idx.insert(row.cols.as_slice(), out, row_idx);
        }
    }

    pub fn ensure_prefix_index(&mut self, mask: ColMask, include_out: bool) -> usize {
        if let Some(pos) = self.prefix_indices.iter().position(|p| p.mask == mask) {
            return pos;
        }
        let mut idx = PrefixIndex::new(mask);
        for (row_idx, row) in self.rows.iter().enumerate() {
            if row.alive {
                let out = if include_out { Some(row.out) } else { None };
                idx.insert(row.cols.as_slice(), out, row_idx);
            }
        }
        self.prefix_indices.push(idx);
        self.prefix_indices.len() - 1
    }

    pub fn rebuild_prefix_indices(&mut self, include_out: bool) {
        if !self.indices_dirty {
            return;
        }
        for idx in &mut self.prefix_indices {
            idx.clear();
        }
        for (row_idx, row) in self.rows.iter().enumerate() {
            if row.alive {
                let out = if include_out { Some(row.out) } else { None };
                for idx in &mut self.prefix_indices {
                    idx.insert(row.cols.as_slice(), out, row_idx);
                }
            }
        }
        self.indices_dirty = false;
    }
}

/// Congruent `TermVec` arena preserving ordered repeated members .
#[derive(Debug, Clone)]
pub struct TermVecEntry {
    /// Immutable concrete child `ENodeId`s at creation (for element-by-element proof witnesses).
    pub orig_enodes: Vec<u32>,
    /// Canonical `Term` e-class IDs updated in `rebuild`.
    pub canon_classes: Vec<u32>,
    pub alive: bool,
}

/// Native `#![forbid(unsafe_code)]` typed relational e-graph.
#[derive(Debug)]
pub struct NativeEGraph {
    /// 4 per-EQ-sort union-finds: `[Term, Token, Affine, Chunk]`.
    pub uf: [UnionFind; 4],
    /// Canonical concrete `ENodeId` representative for each e-class (used as concrete proof endpoint).
    pub class_rep_enode: [Vec<u32>; 4],
    /// Interned strings (`StrId(u32)`).
    pub strings: Vec<String>,
    pub str_index: HashMap<String, u32>,
    /// Interned `I64Vec` (`I64VecId(u32)`, index `0` = empty `I64Vec`).
    pub i64_vecs: Vec<Vec<i64>>,
    pub i64_vec_index: HashMap<Vec<i64>, u32>,
    /// Congruent `TermVec` arena (`TermVecId(u32)`, index `0` = empty `TermVec`).
    pub term_vec_uf: UnionFind,
    pub term_vecs: Vec<TermVecEntry>,
    pub term_vec_index: HashMap<Vec<u32>, u32>,
    /// Closed tables: 67 constructors, 51 `:merge old` functions, 63 finite relations.
    pub ctors: Vec<RelationTable>,
    pub funcs: Vec<RelationTable>,
    pub rels: Vec<RelationTable>,
    /// Immutable original e-nodes + proof forest + fact witnesses .
    pub orig_enodes: Vec<OrigENode>,
    pub proof_edges: Vec<ProofEdge>,
    pub proof_parent: Vec<Option<(u32, u32)>>,
    pub fact_witnesses: Vec<FactWitnessRecord>,
    pub subst_pool: Vec<(Sort, Val)>,
    pub premise_pool: Vec<u32>,
    /// Monotone epoch incremented after every search/apply + rebuild cycle.
    pub epoch: u32,
    /// Per-EQ-sort dirty flags set whenever `uf[si]` merges two classes since last `rebuild()`.
    pub dirty_sorts: [bool; 4],
}

impl Default for NativeEGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeEGraph {
    pub fn new() -> Self {
        let mut i64_vec_index = HashMap::new();
        i64_vec_index.insert(Vec::new(), 0);
        let mut term_vec_uf = UnionFind::default();
        let empty_tv = term_vec_uf.make_class();
        debug_assert_eq!(empty_tv, 0);
        let mut term_vec_index = HashMap::new();
        term_vec_index.insert(Vec::new(), 0);
        Self {
            uf: [
                UnionFind::default(),
                UnionFind::default(),
                UnionFind::default(),
                UnionFind::default(),
            ],
            class_rep_enode: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            strings: Vec::new(),
            str_index: HashMap::new(),
            i64_vecs: vec![Vec::new()],
            i64_vec_index,
            term_vec_uf,
            term_vecs: vec![TermVecEntry {
                orig_enodes: Vec::new(),
                canon_classes: Vec::new(),
                alive: true,
            }],
            term_vec_index,
            ctors: vec![RelationTable::default(); CTOR_COUNT],
            funcs: vec![RelationTable::default(); FUNC_COUNT],
            rels: vec![RelationTable::default(); REL_COUNT],
            orig_enodes: Vec::new(),
            proof_edges: Vec::new(),
            proof_parent: Vec::new(),
            fact_witnesses: Vec::new(),
            subst_pool: Vec::new(),
            premise_pool: Vec::new(),
            epoch: 1,
            dirty_sorts: [false; 4],
        }
    }

    /// Exact visible canonical table rows across all active constructors, functions, and relations
    /// (excludes interned atoms, dead rows, handles, and proof history).
    pub fn total_rows(&self) -> usize {
        let c: usize = self.ctors.iter().map(|t| t.alive_count).sum();
        let f: usize = self.funcs.iter().map(|t| t.alive_count).sum();
        let r: usize = self.rels.iter().map(|t| t.alive_count).sum();
        c + f + r
    }

    #[inline]
    pub fn canonicalize_val(&mut self, sort: Sort, val: Val) -> Val {
        if let Some(si) = sort.eq_sort_index() {
            self.uf[si].find(val as u32) as Val
        } else if sort == Sort::TermVec {
            self.term_vec_uf.find(val as u32) as Val
        } else {
            val
        }
    }

    #[inline]
    fn sort_is_dirty(sort: Sort, dirty: &[bool; 4]) -> bool {
        if let Some(si) = sort.eq_sort_index() {
            dirty[si]
        } else {
            sort == Sort::TermVec && dirty[0]
        }
    }

    /// Restores full congruence closure across `TermVec`, constructors, `:merge old` functions
    /// (keys AND results, resolving collisions deterministically WITHOUT equating discarded values),
    /// and relations, bumping `epoch` on every surviving row whose canonical columns or result
    /// changed so merge-only joins fire on the next iteration .
    pub fn rebuild(&mut self) -> bool {
        if !self.dirty_sorts.iter().any(|&d| d) {
            return false;
        }
        let mut any_merged = false;
        loop {
            let dirty = self.dirty_sorts;
            self.dirty_sorts = [false; 4];
            if !dirty.iter().any(|&d| d) {
                break;
            }
            let mut round_merged = false;

            // 1. Recanonicalize `TermVec` entries (preserving ordered repeated elements).
            //    Only needed when `Sort::Term` (`dirty[0]`) merged and non-empty `TermVec`s exist.
            let tv_changed = if dirty[0] && self.term_vecs.len() > 1 {
                self.term_vec_index.clear();
                let mut changed_flags = vec![false; self.term_vecs.len()];
                for tv_id in 0..self.term_vecs.len() {
                    if !self.term_vecs[tv_id].alive {
                        continue;
                    }
                    let mut changed = false;
                    for cls in &mut self.term_vecs[tv_id].canon_classes {
                        let canon = self.uf[0].find(*cls);
                        if canon != *cls {
                            *cls = canon;
                            changed = true;
                        }
                    }
                    let key = self.term_vecs[tv_id].canon_classes.clone();
                    if let Some(&existing) = self.term_vec_index.get(&key) {
                        if let Some((winner, loser)) = self.term_vec_uf.union(existing, tv_id as u32) {
                            round_merged = true;
                            self.term_vecs[loser as usize].alive = false;
                            self.term_vec_index.insert(key, winner);
                        } else {
                            self.term_vecs[tv_id].alive = false;
                        }
                    } else {
                        self.term_vec_index.insert(key, tv_id as u32);
                        if changed {
                            changed_flags[tv_id] = true;
                        }
                    }
                }
                changed_flags
            } else {
                Vec::new()
            };

            // 2. Recanonicalize live constructor tables touching any dirty sort; queue congruence unions.
            let mut pending_cong: Vec<(Sort, u32, u32, u32, u32)> = Vec::new();
            for ctor_idx in 0..CTOR_COUNT {
                if self.ctors[ctor_idx].alive_count == 0 {
                    continue;
                }
                let sig = crate::schema::ALL_CTORS[ctor_idx].sig();
                if !Self::sort_is_dirty(sig.ret, &dirty)
                    && !sig.args.iter().any(|&s| Self::sort_is_dirty(s, &dirty))
                {
                    continue;
                }
                let ret_si = sig.ret.eq_sort_index().expect("constructor returns EQ-sort");
                let mut table_dirty = false;
                let row_count = self.ctors[ctor_idx].rows.len();
                self.ctors[ctor_idx].key_to_row.clear();
                for row_idx in 0..row_count {
                    if !self.ctors[ctor_idx].rows[row_idx].alive {
                        continue;
                    }
                    let old_cols = self.ctors[ctor_idx].rows[row_idx].cols;
                    let old_out = self.ctors[ctor_idx].rows[row_idx].out;
                    let mut new_cols = old_cols;
                    let mut tv_mutated = false;
                    for (col_i, &arg_sort) in sig.args.iter().enumerate() {
                        let new_v = self.canonicalize_val(arg_sort, old_cols.vals[col_i]);
                        new_cols.vals[col_i] = new_v;
                        if arg_sort == Sort::TermVec
                            && !tv_changed.is_empty()
                            && tv_changed[new_v as usize]
                        {
                            tv_mutated = true;
                        }
                    }
                    let new_out = self.uf[ret_si].find(old_out as u32) as Val;
                    let changed = new_cols != old_cols || new_out != old_out || tv_mutated;
                    if let Some(&winner_idx) = self.ctors[ctor_idx].key_to_row.get(&new_cols) {
                        let winner_out = self.ctors[ctor_idx].rows[winner_idx].out as u32;
                        let winner_enode = self.ctors[ctor_idx].rows[winner_idx].witness_id;
                        let loser_enode = self.ctors[ctor_idx].rows[row_idx].witness_id;
                        if winner_out != new_out as u32 {
                            pending_cong.push((
                                sig.ret,
                                winner_out,
                                new_out as u32,
                                winner_enode,
                                loser_enode,
                            ));
                        }
                        self.ctors[ctor_idx].rows[row_idx].alive = false;
                        self.ctors[ctor_idx].alive_count -= 1;
                        table_dirty = true;
                    } else {
                        {
                            let row = &mut self.ctors[ctor_idx].rows[row_idx];
                            row.cols = new_cols;
                            row.out = new_out;
                        }
                        if changed {
                            let ep = self.epoch;
                            self.ctors[ctor_idx].record_epoch(row_idx, ep);
                            table_dirty = true;
                        }
                        self.ctors[ctor_idx].key_to_row.insert(new_cols, row_idx);
                    }
                }
                if table_dirty {
                    self.ctors[ctor_idx].indices_dirty = true;
                }
            }

            for (sort, c_a, c_b, u_enode, v_enode) in pending_cong {
                if self.union_classes_with_proof(sort, c_a, c_b, u_enode, v_enode, UnionReason::Congruence) {
                    round_merged = true;
                }
            }

            // 3. Recanonicalize live `:merge old` function tables touching any dirty sort.
            for func_idx in 0..FUNC_COUNT {
                if self.funcs[func_idx].alive_count == 0 {
                    continue;
                }
                let sig = crate::schema::ALL_FUNCS[func_idx].sig();
                if !Self::sort_is_dirty(sig.ret, &dirty)
                    && !sig.args.iter().any(|&s| Self::sort_is_dirty(s, &dirty))
                {
                    continue;
                }
                let mut table_dirty = false;
                let row_count = self.funcs[func_idx].rows.len();
                self.funcs[func_idx].key_to_row.clear();
                for row_idx in 0..row_count {
                    if !self.funcs[func_idx].rows[row_idx].alive {
                        continue;
                    }
                    let old_cols = self.funcs[func_idx].rows[row_idx].cols;
                    let old_out = self.funcs[func_idx].rows[row_idx].out;
                    let mut new_cols = old_cols;
                    let mut tv_mutated = false;
                    for (col_i, &arg_sort) in sig.args.iter().enumerate() {
                        let new_v = self.canonicalize_val(arg_sort, old_cols.vals[col_i]);
                        new_cols.vals[col_i] = new_v;
                        if arg_sort == Sort::TermVec
                            && !tv_changed.is_empty()
                            && tv_changed[new_v as usize]
                        {
                            tv_mutated = true;
                        }
                    }
                    let new_out = self.canonicalize_val(sig.ret, old_out);
                    if sig.ret == Sort::TermVec
                        && !tv_changed.is_empty()
                        && tv_changed[new_out as usize]
                    {
                        tv_mutated = true;
                    }
                    let changed = new_cols != old_cols || new_out != old_out || tv_mutated;
                    if self.funcs[func_idx].key_to_row.contains_key(&new_cols) {
                        // `:merge old` deterministic collision: earliest row wins; discarded row
                        // dies WITHOUT equating outputs!
                        self.funcs[func_idx].rows[row_idx].alive = false;
                        self.funcs[func_idx].alive_count -= 1;
                        table_dirty = true;
                    } else {
                        {
                            let row = &mut self.funcs[func_idx].rows[row_idx];
                            row.cols = new_cols;
                            row.out = new_out;
                        }
                        if changed {
                            let ep = self.epoch;
                            self.funcs[func_idx].record_epoch(row_idx, ep);
                            table_dirty = true;
                        }
                        self.funcs[func_idx].key_to_row.insert(new_cols, row_idx);
                    }
                }
                if table_dirty {
                    self.funcs[func_idx].indices_dirty = true;
                }
            }

            // 4. Recanonicalize live finite relation tables touching any dirty sort.
            for rel_idx in 0..REL_COUNT {
                if self.rels[rel_idx].alive_count == 0 {
                    continue;
                }
                let sig = crate::schema::ALL_RELS[rel_idx].sig();
                if !sig.args.iter().any(|&s| Self::sort_is_dirty(s, &dirty)) {
                    continue;
                }
                let mut table_dirty = false;
                let row_count = self.rels[rel_idx].rows.len();
                self.rels[rel_idx].key_to_row.clear();
                for row_idx in 0..row_count {
                    if !self.rels[rel_idx].rows[row_idx].alive {
                        continue;
                    }
                    let old_cols = self.rels[rel_idx].rows[row_idx].cols;
                    let mut new_cols = old_cols;
                    let mut tv_mutated = false;
                    for (col_i, &arg_sort) in sig.args.iter().enumerate() {
                        let new_v = self.canonicalize_val(arg_sort, old_cols.vals[col_i]);
                        new_cols.vals[col_i] = new_v;
                        if arg_sort == Sort::TermVec
                            && !tv_changed.is_empty()
                            && tv_changed[new_v as usize]
                        {
                            tv_mutated = true;
                        }
                    }
                    let changed = new_cols != old_cols || tv_mutated;
                    if self.rels[rel_idx].key_to_row.contains_key(&new_cols) {
                        self.rels[rel_idx].rows[row_idx].alive = false;
                        self.rels[rel_idx].alive_count -= 1;
                        table_dirty = true;
                    } else {
                        self.rels[rel_idx].rows[row_idx].cols = new_cols;
                        if changed {
                            let ep = self.epoch;
                            self.rels[rel_idx].record_epoch(row_idx, ep);
                            table_dirty = true;
                        }
                        self.rels[rel_idx].key_to_row.insert(new_cols, row_idx);
                    }
                }
                if table_dirty {
                    self.rels[rel_idx].indices_dirty = true;
                }
            }

            if !round_merged {
                break;
            }
            any_merged = true;
        }

        // Refresh any dirty prefix indices once congruence closure reaches fixpoint.
        for t in &mut self.ctors {
            t.rebuild_prefix_indices(true);
        }
        for t in &mut self.funcs {
            t.rebuild_prefix_indices(true);
        }
        for t in &mut self.rels {
            t.rebuild_prefix_indices(false);
        }
        any_merged
    }

    /// Unions two e-classes and records an uncompressed proof-forest edge between concrete e-nodes
    /// `u_enode` and `v_enode`.
    pub fn union_classes_with_proof(
        &mut self,
        sort: Sort,
        c_a: u32,
        c_b: u32,
        u_enode: u32,
        v_enode: u32,
        reason: UnionReason,
    ) -> bool {
        let Some(si) = sort.eq_sort_index() else {
            return false;
        };
        if self.uf[si].union(c_a, c_b).is_none() {
            return false;
        }
        self.dirty_sorts[si] = true;
        let edge_id = self.proof_edges.len() as u32;
        self.proof_edges.push(ProofEdge {
            u_enode,
            v_enode,
            reason,
        });
        // Re-root `v_enode`'s proof tree and attach it to `u_enode` (Nieuwenhuis-Oliveras).
        self.reroot_proof_tree(v_enode);
        self.proof_parent[v_enode as usize] = Some((u_enode, edge_id));
        true
    }

    fn reroot_proof_tree(&mut self, node: u32) {
        let mut path: Vec<(u32, u32)> = Vec::new();
        let mut cur = node;
        while let Some((parent, edge_id)) = self.proof_parent[cur as usize] {
            path.push((parent, edge_id));
            cur = parent;
        }
        self.proof_parent[node as usize] = None;
        let mut prev = node;
        for (next, edge_id) in path {
            self.proof_parent[next as usize] = Some((prev, edge_id));
            prev = next;
        }
    }

    #[inline]
    pub fn table_ref(&self, table: TableRef) -> &RelationTable {
        match table {
            TableRef::Ctor(c) => &self.ctors[c as usize],
            TableRef::Func(f) => &self.funcs[f as usize],
            TableRef::Rel(r) => &self.rels[r as usize],
        }
    }

    pub fn ensure_table_prefix_index(&mut self, table: TableRef, mask: ColMask) {
        match table {
            TableRef::Ctor(c) => {
                self.ctors[c as usize].ensure_prefix_index(mask, true);
            }
            TableRef::Func(f) => {
                self.funcs[f as usize].ensure_prefix_index(mask, true);
            }
            TableRef::Rel(r) => {
                self.rels[r as usize].ensure_prefix_index(mask, false);
            }
        }
    }

    #[inline]
    pub fn try_lookup_const(&self, lit: &ConstLit) -> Option<Val> {
        match lit {
            ConstLit::Int(v) => Some(*v as Val),
            ConstLit::FloatBits(bits) => Some(*bits),
            ConstLit::Str(s) => self.str_index.get(s).map(|&id| id as Val),
            ConstLit::EmptyVec(_) => Some(0),
        }
    }

    #[inline]
    pub fn intern_const(&mut self, lit: &ConstLit) -> Val {
        match lit {
            ConstLit::Int(v) => *v as Val,
            ConstLit::FloatBits(bits) => *bits,
            ConstLit::Str(s) => self.intern_str(s) as Val,
            ConstLit::EmptyVec(_) => 0,
        }
    }

    #[inline]
    pub fn canonical_val_const(&self, sort: Sort, val: Val) -> Val {
        if let Some(si) = sort.eq_sort_index() {
            self.uf[si].find_const(val as u32) as Val
        } else if sort == Sort::TermVec {
            self.term_vec_uf.find_const(val as u32) as Val
        } else {
            val
        }
    }

    #[inline]
    pub fn rep_enode(&self, sort: Sort, class_id: u32) -> u32 {
        let si = sort.eq_sort_index().expect("rep_enode requires EQ-sort");
        let canon = self.uf[si].find_const(class_id);
        self.class_rep_enode[si][canon as usize]
    }

    /// Returns the immutable original concrete `OrigENode` created when `class_id` was first
    /// allocated (before any subsequent `union` merged it into another canonical representative).
    #[inline]
    pub fn class_orig_enode(&self, sort: Sort, class_id: u32) -> u32 {
        let si = sort
            .eq_sort_index()
            .expect("class_orig_enode requires EQ-sort");
        self.class_rep_enode[si][class_id as usize]
    }

    pub fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_index.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_owned());
        self.str_index.insert(s.to_owned(), id);
        id
    }

    pub fn intern_i64_vec(&mut self, elems: Vec<i64>) -> u32 {
        if let Some(&id) = self.i64_vec_index.get(&elems) {
            return id;
        }
        let id = self.i64_vecs.len() as u32;
        self.i64_vec_index.insert(elems.clone(), id);
        self.i64_vecs.push(elems);
        id
    }

    /// Interns a `TermVec`, returning `(canon_tv_id, orig_tv_id)`. When `orig_enodes` differs
    /// from the existing canonical representative's concrete elements, allocates a distinct
    /// non-alive `orig_tv_id` united into `existing_canon` so caller-origin provenance is never
    /// conflated with an earlier congruent vector.
    pub fn intern_term_vec_preserving_origin(
        &mut self,
        raw_classes: Vec<u32>,
        orig_enodes: Vec<u32>,
    ) -> (u32, u32) {
        let mut canon = Vec::with_capacity(raw_classes.len());
        for cls in raw_classes {
            canon.push(self.uf[0].find(cls));
        }
        if let Some(&existing) = self.term_vec_index.get(&canon) {
            let existing_canon = self.term_vec_uf.find(existing);
            if self.term_vecs[existing_canon as usize].orig_enodes == orig_enodes {
                return (existing_canon, existing_canon);
            }
            let orig_id = self.term_vec_uf.make_class();
            debug_assert_eq!(orig_id as usize, self.term_vecs.len());
            self.term_vecs.push(TermVecEntry {
                orig_enodes,
                canon_classes: canon,
                alive: false,
            });
            let merged = self.term_vec_uf.union(existing_canon, orig_id);
            debug_assert_eq!(merged, Some((existing_canon, orig_id)));
            return (existing_canon, orig_id);
        }
        let id = self.term_vec_uf.make_class();
        debug_assert_eq!(id as usize, self.term_vecs.len());
        self.term_vec_index.insert(canon.clone(), id);
        self.term_vecs.push(TermVecEntry {
            orig_enodes,
            canon_classes: canon,
            alive: true,
        });
        (id, id)
    }

    pub fn intern_term_vec(&mut self, raw_classes: Vec<u32>, orig_enodes: Vec<u32>) -> u32 {
        let mut canon = Vec::with_capacity(raw_classes.len());
        for cls in raw_classes {
            canon.push(self.uf[0].find(cls));
        }
        if let Some(&existing) = self.term_vec_index.get(&canon) {
            return self.term_vec_uf.find(existing);
        }
        let id = self.term_vec_uf.make_class();
        debug_assert_eq!(id as usize, self.term_vecs.len());
        self.term_vec_index.insert(canon.clone(), id);
        self.term_vecs.push(TermVecEntry {
            orig_enodes,
            canon_classes: canon,
            alive: true,
        });
        id
    }

    /// Inserts or looks up a constructor e-node for caller ingestion, preserving distinct
    /// concrete `orig_args` when a canonical hit already exists under a different concrete origin
    /// by allocating a fresh `OrigENode` linked to the canonical witness via `Congruence`.
    pub fn add_ctor_preserving_origin(
        &mut self,
        ctor: CtorId,
        raw_args: &[Val],
        orig_args: &[Val],
    ) -> (u32, u32, bool) {
        let sig = ctor.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        debug_assert_eq!(orig_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonicalize_val(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        if let Some(&row_idx) = self.ctors[ctor as usize].key_to_row.get(&key) {
            let row = &self.ctors[ctor as usize].rows[row_idx];
            let ret_si = sig.ret.eq_sort_index().expect("ctor returns EQ-sort");
            let cls = self.uf[ret_si].find(row.out as u32);
            let existing_enode = row.witness_id;
            let want_orig = TupleKey::from_slice(orig_args);
            if self.orig_enodes[existing_enode as usize].orig_args == want_orig {
                return (cls, existing_enode, false);
            }
            let enode_id = self.orig_enodes.len() as u32;
            self.orig_enodes.push(OrigENode {
                ctor,
                orig_args: want_orig,
                init_class: cls,
            });
            let edge_id = self.proof_edges.len() as u32;
            self.proof_edges.push(ProofEdge {
                u_enode: enode_id,
                v_enode: existing_enode,
                reason: UnionReason::Congruence,
            });
            self.proof_parent.push(Some((existing_enode, edge_id)));
            return (cls, enode_id, false);
        }
        self.add_ctor(ctor, raw_args, orig_args)
    }

    /// Inserts or looks up a constructor e-node, returning `(canon_class, orig_enode, added)`.
    pub fn add_ctor(&mut self, ctor: CtorId, raw_args: &[Val], orig_args: &[Val]) -> (u32, u32, bool) {
        let sig = ctor.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        debug_assert_eq!(orig_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonicalize_val(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        if let Some(&row_idx) = self.ctors[ctor as usize].key_to_row.get(&key) {
            let row = &self.ctors[ctor as usize].rows[row_idx];
            let ret_si = sig.ret.eq_sort_index().expect("ctor returns EQ-sort");
            let cls = self.uf[ret_si].find(row.out as u32);
            return (cls, row.witness_id, false);
        }
        let ret_si = sig.ret.eq_sort_index().expect("ctor returns EQ-sort");
        let cls = self.uf[ret_si].make_class();
        let enode_id = self.orig_enodes.len() as u32;
        self.orig_enodes.push(OrigENode {
            ctor,
            orig_args: TupleKey::from_slice(orig_args),
            init_class: cls,
        });
        self.proof_parent.push(None);
        debug_assert_eq!(cls as usize, self.class_rep_enode[ret_si].len());
        self.class_rep_enode[ret_si].push(enode_id);

        let ep = self.epoch;
        let tbl = &mut self.ctors[ctor as usize];
        let row_idx = tbl.rows.len();
        tbl.rows.push(TableRow {
            cols: key,
            out: cls as Val,
            witness_id: enode_id,
            epoch: 0,
            alive: true,
        });
        tbl.key_to_row.insert(key, row_idx);
        tbl.alive_count += 1;
        tbl.record_epoch(row_idx, ep);
        tbl.insert_row_into_prefix_indices(row_idx, true);
        (cls, enode_id, true)
    }

    /// Inserts a `:merge old` function row if no canonical row exists for `raw_args`.
    /// Returns `true` iff a new row was inserted (never mutates or equates on collision).
    pub fn set_func(
        &mut self,
        func: FuncId,
        raw_args: &[Val],
        orig_args: &[Val],
        raw_out: Val,
        orig_out: Val,
        witness: FactWitness,
    ) -> bool {
        let sig = func.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        debug_assert_eq!(orig_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonicalize_val(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        if self.funcs[func as usize].key_to_row.contains_key(&key) {
            return false;
        }
        let canon_out = self.canonicalize_val(sig.ret, raw_out);
        let witness_id = self.fact_witnesses.len() as u32;
        self.fact_witnesses.push(FactWitnessRecord {
            is_func: true,
            table_id: func as u8,
            orig_args: TupleKey::from_slice(orig_args),
            orig_out: Some(orig_out),
            kind: witness,
        });
        let ep = self.epoch;
        let tbl = &mut self.funcs[func as usize];
        let row_idx = tbl.rows.len();
        tbl.rows.push(TableRow {
            cols: key,
            out: canon_out,
            witness_id,
            epoch: 0,
            alive: true,
        });
        tbl.key_to_row.insert(key, row_idx);
        tbl.alive_count += 1;
        tbl.record_epoch(row_idx, ep);
        tbl.insert_row_into_prefix_indices(row_idx, true);
        true
    }

    /// Inserts a finite relation tuple if not already present canonically.
    pub fn insert_rel(
        &mut self,
        rel: RelId,
        raw_args: &[Val],
        orig_args: &[Val],
        witness: FactWitness,
    ) -> bool {
        let sig = rel.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        debug_assert_eq!(orig_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonicalize_val(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        if self.rels[rel as usize].key_to_row.contains_key(&key) {
            return false;
        }
        let witness_id = self.fact_witnesses.len() as u32;
        self.fact_witnesses.push(FactWitnessRecord {
            is_func: false,
            table_id: rel as u8,
            orig_args: TupleKey::from_slice(orig_args),
            orig_out: None,
            kind: witness,
        });
        let ep = self.epoch;
        let tbl = &mut self.rels[rel as usize];
        let row_idx = tbl.rows.len();
        tbl.rows.push(TableRow {
            cols: key,
            out: 0,
            witness_id,
            epoch: 0,
            alive: true,
        });
        tbl.key_to_row.insert(key, row_idx);
        tbl.alive_count += 1;
        tbl.record_epoch(row_idx, ep);
        tbl.insert_row_into_prefix_indices(row_idx, false);
        true
    }

    pub fn lookup_func(&self, func: FuncId, raw_args: &[Val]) -> Option<Val> {
        self.lookup_func_with_witness(func, raw_args).map(|(v, _)| v)
    }

    /// Looks up a canonical function row, returning `(canonical_out, fact_witness_id)`.
    pub fn lookup_func_with_witness(&self, func: FuncId, raw_args: &[Val]) -> Option<(Val, u32)> {
        let sig = func.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonical_val_const(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        let &row_idx = self.funcs[func as usize].key_to_row.get(&key)?;
        let row = &self.funcs[func as usize].rows[row_idx];
        if !row.alive {
            return None;
        }
        Some((self.canonical_val_const(sig.ret, row.out), row.witness_id))
    }

    /// Looks up a function entry by canonical args first, falling back to un-canonicalized
    /// pre-rebuild `raw_args` when `dirty_sorts` is non-empty mid-apply. Returns `(canonical_val,
    /// fact_witness_id)` so apply-phase `FuncLookup` reads record exact proof provenance.
    pub fn lookup_func_mid_apply(
        &self,
        func: FuncId,
        canon_args: &[Val],
        raw_args: &[Val],
    ) -> Option<(Val, u32)> {
        let sig = func.sig();
        let key = TupleKey::from_slice(canon_args);
        if let Some(&row_idx) = self.funcs[func as usize].key_to_row.get(&key) {
            let row = &self.funcs[func as usize].rows[row_idx];
            if row.alive {
                return Some((self.canonical_val_const(sig.ret, row.out), row.witness_id));
            }
        }
        if self.dirty_sorts.iter().any(|&d| d) && raw_args != canon_args {
            let raw_key = TupleKey::from_slice(raw_args);
            if let Some(&row_idx) = self.funcs[func as usize].key_to_row.get(&raw_key) {
                let row = &self.funcs[func as usize].rows[row_idx];
                if row.alive {
                    return Some((self.canonical_val_const(sig.ret, row.out), row.witness_id));
                }
            }
        }
        None
    }

    pub fn has_func_key(&self, func: FuncId, raw_args: &[Val]) -> bool {
        let sig = func.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonical_val_const(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        match self.funcs[func as usize].key_to_row.get(&key) {
            Some(&row_idx) => self.funcs[func as usize].rows[row_idx].alive,
            None => false,
        }
    }

    pub fn has_rel(&self, rel: RelId, raw_args: &[Val]) -> bool {
        let sig = rel.sig();
        debug_assert_eq!(raw_args.len(), sig.args.len());
        let mut canon_vals = [0u64; MAX_ARITY];
        for (i, &arg_sort) in sig.args.iter().enumerate() {
            canon_vals[i] = self.canonical_val_const(arg_sort, raw_args[i]);
        }
        let key = TupleKey::from_slice(&canon_vals[..sig.args.len()]);
        match self.rels[rel as usize].key_to_row.get(&key) {
            Some(&row_idx) => self.rels[rel as usize].rows[row_idx].alive,
            None => false,
        }
    }
}
