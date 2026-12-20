//! Rule compiler (`egraph/compile.rs`) and semi-naive differential e-matching engine
//! (`egraph/ematch.rs`).
//!
//! Compiler and matcher invariants:
//! - Static `OnceLock` plans for built-in rulesets, `ChunkSpec`-keyed cache for chunk rulesets,
//!   and ephemeral plans for runtime `rules.register` rulesets.
//! - Full sort type-checking + bound-variable checking across both `birewrite` directions and
//!   all actions; rejects unknown symbols, arity mismatches, sort mismatches, `<=` in value
//!   positions, non-finite floats at ingress, and unbound action variables.
//! - Partial checked `+`/`-`, bounds-checked `vec-get`/`vec-remove` (out-of-range fails match),
//!   predicate-only `<=`, forward AND inverse-destructuring `vec-of`, distinct empty `I64Vec` vs
//!   `TermVec`.
//! - Exact once-per-match semi-naive differential plans (`< delta_idx` old, `== delta_idx` new,
//!   `> delta_idx` all) with `O(log n + |delta|)` `epoch_log` delta scans and compiled multi-column
//!   `PrefixIndex` probes.
//! - Strict Search/Apply barrier with per-ruleset epoch cursors and concrete-term proof recording.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use thiserror::Error;

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleSpec, RulesetSpec};
use crate::egraph::{CANON_QNAN_BITS, ColMask};
use crate::scan_rules::ChunkSpec;
use crate::schema::{CtorId, FuncId, PrimId, RelId, Sort, Symbol};

/// Compile-time error when lowering a `RuleSpec` against the closed schema.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CompileError {
    #[error("unknown symbol {0:?}")]
    UnknownSymbol(String),
    #[error("arity mismatch for {symbol:?}: expected {expected}, got {got}")]
    ArityMismatch {
        symbol: String,
        expected: usize,
        got: usize,
    },
    #[error("sort mismatch in {context}: expected {expected:?}, got {got:?}")]
    SortMismatch {
        context: String,
        expected: Sort,
        got: Sort,
    },
    #[error("ambiguous sort for {0}")]
    AmbiguousSort(String),
    #[error("predicate {0:?} used in value position")]
    PredicateInValuePosition(String),
    #[error("non-predicate expression {0:?} used as standalone fact")]
    NonPredicateFact(String),
    #[error("cannot union non-equivalence sort {0:?}")]
    UnionNonEqSort(Sort),
    #[error("invalid action expression: {0}")]
    InvalidActionExpr(String),
    #[error("unbound premise variable {0:?}")]
    UnboundPremiseVar(String),
    #[error("unbound action variable {0:?}")]
    UnboundActionVar(String),
    #[error("non-finite float literal in rule")]
    NonFiniteFloat,
    #[error("rule variable count {0} exceeds maximum")]
    TooManyVariables(usize),
}

/// Identifies one of the 181 closed tables (`67` Ctor + `51` Func + `63` Rel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TableRef {
    Ctor(CtorId),
    Func(FuncId),
    Rel(RelId),
}

impl TableRef {
    #[inline]
    pub const fn has_out(self) -> bool {
        matches!(self, Self::Ctor(_) | Self::Func(_))
    }

    #[inline]
    pub const fn arity(self) -> usize {
        match self {
            Self::Ctor(c) => c.sig().args.len(),
            Self::Func(f) => f.sig().args.len(),
            Self::Rel(r) => r.sig().args.len(),
        }
    }

    #[inline]
    pub const fn col_sort(self, col_idx: usize) -> Sort {
        match self {
            Self::Ctor(c) => {
                let sig = c.sig();
                if col_idx == sig.args.len() {
                    sig.ret
                } else {
                    sig.args[col_idx]
                }
            }
            Self::Func(f) => {
                let sig = f.sig();
                if col_idx == sig.args.len() {
                    sig.ret
                } else {
                    sig.args[col_idx]
                }
            }
            Self::Rel(r) => r.sig().args[col_idx],
        }
    }
}

/// Compile-time constant value (strings/vecs interned into `NativeEGraph` at bind time).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConstLit {
    Int(i64),
    FloatBits(u64),
    Str(String),
    EmptyVec(Sort), // Sort::I64Vec or Sort::TermVec
}

/// Operand slot inside a compiled pattern atom or primitive step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Slot {
    Var(u16),
    Const(ConstLit),
}

/// One relational table atom in a flattened rule premise.
#[derive(Debug, Clone)]
pub struct TableAtom {
    pub table: TableRef,
    pub cols: Vec<Slot>,
    pub out: Option<Slot>,
    /// Index of this atom in the rule's premise witness array.
    pub witness_slot: u16,
}

/// One pure partial primitive constraint / evaluation / destructuring step.
#[derive(Debug, Clone)]
pub enum PrimStep {
    AddI64 { a: Slot, b: Slot, out: Slot },
    SubI64 { a: Slot, b: Slot, out: Slot },
    MaxI64 { a: Slot, b: Slot, out: Slot },
    LeI64 { a: Slot, b: Slot },
    VecLength { sort: Sort, vec: Slot, out: Slot },
    VecGet { sort: Sort, vec: Slot, idx: Slot, out: Slot },
    VecRemove { sort: Sort, vec: Slot, idx: Slot, out: Slot },
    VecOf { sort: Sort, elems: Vec<Slot>, out: Slot },
}

/// Epoch filter for exact once-per-match semi-naive differential joins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochFilter {
    /// Only rows with `row.epoch > cursor` (delta atom).
    NewOnly,
    /// Only rows with `row.epoch <= cursor` (atoms before `delta_idx`).
    OldOnly,
    /// All live rows (atoms after `delta_idx`, or initial full pass when `cursor == 0`).
    All,
}

/// One step in a compiled differential join sub-plan.
#[derive(Debug, Clone)]
pub enum PlanStep {
    /// Scan delta rows of the seed atom (`EpochFilter::NewOnly` when `cursor > 0`, else `All`).
    ScanDelta {
        atom_idx: u16,
        table: TableRef,
        /// Constant column checks `(col_idx_or_arity_for_out, ConstLit)`.
        const_checks: Vec<(u8, ConstLit)>,
        /// Intra-atom repeated-variable checks `(col_a, col_b)`.
        self_eqs: Vec<(u8, u8)>,
        /// New variables bound by this atom `(col_idx_or_arity_for_out, var_id)`.
        binds: Vec<(u8, u16)>,
        witness_slot: u16,
    },
    /// Probe an indexed join atom using its compiled bound+const prefix mask.
    ProbeAtom {
        atom_idx: u16,
        table: TableRef,
        epoch_filter: EpochFilter,
        /// Exact bitmask over `0..arity` (+ bit `arity` for `out` if `has_out`).
        prefix_mask: ColMask,
        /// Bit `i` is set iff `prefix_slots[i]` probes a vector-sorted column (`I64Vec`/`TermVec`).
        prefix_vec_mask: ColMask,
        /// Ordered slots corresponding to set bits in `prefix_mask` (low bit to high bit).
        prefix_slots: Vec<Slot>,
        /// Any intra-atom repeated-variable checks among unbound columns.
        self_eqs: Vec<(u8, u8)>,
        /// Unbound variables bound by this probe `(col_idx_or_arity_for_out, var_id)`.
        binds: Vec<(u8, u16)>,
        witness_slot: u16,
    },
    /// Execute a partial primitive in forward mode (all inputs bound) or `VecOf` inverse mode.
    EvalPrim {
        step: PrimStep,
        inverse_vec_of: bool,
        /// For forward mode: whether `out` slot is already bound (check eq vs bind).
        out_already_bound: bool,
        /// For `inverse_vec_of`: `elem_already_bound[i]` is true iff `elems[i]` was bound before
        /// element `i` is matched (pre-bound or earlier occurrence in the same `VecOf`).
        elem_already_bound: Vec<bool>,
    },
}

/// Bottom-up action expression DAG evaluated during the Apply phase.
#[derive(Debug, Clone)]
pub enum BuildExpr {
    Var { var: u16, sort: Sort },
    Const { lit: ConstLit, sort: Sort },
    Ctor { ctor: CtorId, args: Vec<BuildExpr> },
    FuncLookup { func: FuncId, args: Vec<BuildExpr> },
    Prim { prim: PrimId, sort: Sort, args: Vec<BuildExpr> },
}

/// Compiled rule action.
#[derive(Debug, Clone)]
pub enum CompiledAction {
    Union {
        sort: Sort,
        lhs: BuildExpr,
        rhs: BuildExpr,
    },
    Set {
        func: FuncId,
        args: Vec<BuildExpr>,
        rhs: BuildExpr,
    },
    InsertRel {
        rel: RelId,
        args: Vec<BuildExpr>,
    },
    BuildCtor {
        expr: BuildExpr,
    },
}

/// Fully compiled, sort-checked, prefix-indexed directed rule.
#[derive(Debug, Clone)]
pub struct CompiledRule {
    pub rule_id: u32,
    pub forward: bool,
    pub experimental: bool,
    pub var_sorts: Vec<Sort>,
    pub var_names: Vec<String>,
    /// Canonical flattened premise table atoms (single source shared with `cert_table`).
    pub atoms: Vec<TableAtom>,
    /// Canonical flattened premise primitive constraints (single source shared with `cert_table`).
    pub prims: Vec<PrimStep>,
    pub atom_count: u16,
    /// `K` differential sub-plans (one per `TableAtom`), or empty if `table_atoms == 0` / unsat.
    pub subplans: Vec<Vec<PlanStep>>,
    /// Scheduled primitive steps for valid 0-atom constant-premise rules.
    pub zero_atom_steps: Vec<PlanStep>,
    pub unsatisfiable: bool,
    pub actions: Vec<CompiledAction>,
    /// Required `(TableRef, ColMask)` prefix indices across all `ProbeAtom` steps.
    pub required_indices: Vec<(TableRef, ColMask)>,
}

/// Immutable compiled ruleset (cached in `OnceLock`, `ChunkSpec` cache, or ephemeral per call).
#[derive(Debug, Clone)]
pub struct CompiledRuleset {
    pub id: String,
    pub rounding: RoundingClass,
    pub rules: Vec<CompiledRule>,
    pub required_indices: Vec<(TableRef, ColMask)>,
}

/// Internal sort-unifying variable builder used during rule lowering.
struct LowerCtx {
    var_names: Vec<String>,
    var_by_name: HashMap<String, u16>,
    var_parent: Vec<u16>,
    var_sort: Vec<Option<Sort>>,
    var_const: Vec<Option<ConstLit>>,
    /// Deferred vector-element sort links `(vec_var, elem_var)` for polymorphic `vec-*`.
    vec_elem_links: Vec<(u16, u16)>,
    atoms: Vec<TableAtom>,
    prims: Vec<PrimStep>,
    unsatisfiable: bool,
    reject_nonfinite_floats: bool,
}

impl LowerCtx {
    fn new(declared_sorts: &BTreeMap<String, Sort>, reject_nonfinite_floats: bool) -> Self {
        let mut ctx = Self {
            var_names: Vec::new(),
            var_by_name: HashMap::new(),
            var_parent: Vec::new(),
            var_sort: Vec::new(),
            var_const: Vec::new(),
            vec_elem_links: Vec::new(),
            atoms: Vec::new(),
            prims: Vec::new(),
            unsatisfiable: false,
            reject_nonfinite_floats,
        };
        for (name, &sort) in declared_sorts {
            let v = ctx.intern_named_var(name);
            ctx.var_sort[v as usize] = Some(sort);
        }
        ctx
    }

    fn intern_named_var(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.var_by_name.get(name) {
            return id;
        }
        let id = self.var_names.len() as u16;
        self.var_names.push(name.to_owned());
        self.var_by_name.insert(name.to_owned(), id);
        self.var_parent.push(id);
        self.var_sort.push(None);
        self.var_const.push(None);
        id
    }

    fn fresh_temp(&mut self) -> u16 {
        let id = self.var_names.len() as u16;
        self.var_names.push(format!("__t{id}"));
        self.var_parent.push(id);
        self.var_sort.push(None);
        self.var_const.push(None);
        id
    }

    fn find_var(&mut self, mut v: u16) -> u16 {
        while self.var_parent[v as usize] != v {
            v = self.var_parent[v as usize];
        }
        v
    }

    fn constrain_sort(&mut self, v: u16, sort: Sort, context: &str) -> Result<(), CompileError> {
        let r = self.find_var(v);
        if let Some(existing) = self.var_sort[r as usize] {
            if existing != sort {
                return Err(CompileError::SortMismatch {
                    context: context.to_owned(),
                    expected: existing,
                    got: sort,
                });
            }
        } else {
            self.var_sort[r as usize] = Some(sort);
        }
        Ok(())
    }

    fn unify_vars(&mut self, a: u16, b: u16, context: &str) -> Result<(), CompileError> {
        let ra = self.find_var(a);
        let rb = self.find_var(b);
        if ra == rb {
            return Ok(());
        }
        let (win, lose) = if ra < rb { (ra, rb) } else { (rb, ra) };
        if let Some(sb) = self.var_sort[lose as usize] {
            self.constrain_sort(win, sb, context)?;
        }
        if let Some(cb) = self.var_const[lose as usize].clone() {
            if let Some(ca) = self.var_const[win as usize].clone() {
                if ca != cb {
                    self.unsatisfiable = true;
                }
            } else {
                self.var_const[win as usize] = Some(cb);
            }
        }
        self.var_parent[lose as usize] = win;
        Ok(())
    }

    fn unify_var_const(&mut self, v: u16, lit: ConstLit, context: &str) -> Result<(), CompileError> {
        let r = self.find_var(v);
        let sort = const_sort(&lit);
        self.constrain_sort(r, sort, context)?;
        if let Some(existing) = &self.var_const[r as usize] {
            if existing != &lit {
                self.unsatisfiable = true;
            }
        } else {
            self.var_const[r as usize] = Some(lit);
        }
        Ok(())
    }

    fn unify_slots(&mut self, a: Slot, b: Slot, context: &str) -> Result<(), CompileError> {
        match (a, b) {
            (Slot::Var(va), Slot::Var(vb)) => self.unify_vars(va, vb, context),
            (Slot::Var(va), Slot::Const(c)) | (Slot::Const(c), Slot::Var(va)) => {
                self.unify_var_const(va, c, context)
            }
            (Slot::Const(ca), Slot::Const(cb)) => {
                let sa = const_sort(&ca);
                let sb = const_sort(&cb);
                if sa != sb {
                    return Err(CompileError::SortMismatch {
                        context: context.to_owned(),
                        expected: sa,
                        got: sb,
                    });
                }
                if ca != cb {
                    self.unsatisfiable = true;
                }
                Ok(())
            }
        }
    }

    fn constrain_slot_sort(&mut self, s: &Slot, sort: Sort, context: &str) -> Result<(), CompileError> {
        match s {
            Slot::Var(v) => self.constrain_sort(*v, sort, context),
            Slot::Const(c) => {
                let cs = const_sort(c);
                if cs != sort {
                    return Err(CompileError::SortMismatch {
                        context: context.to_owned(),
                        expected: sort,
                        got: cs,
                    });
                }
                Ok(())
            }
        }
    }

    /// Lowers a premise expression into a value `Slot`, emitting nested atoms/prims.
    fn lower_premise_expr(&mut self, expr: &Expr, expected_sort: Option<Sort>) -> Result<Slot, CompileError> {
        match expr {
            Expr::Var(name) => {
                let v = self.intern_named_var(name);
                if let Some(s) = expected_sort {
                    self.constrain_sort(v, s, name)?;
                }
                Ok(Slot::Var(v))
            }
            Expr::Int(i) => {
                if let Some(s) = expected_sort && s != Sort::I64 {
                    return Err(CompileError::SortMismatch {
                        context: format!("int literal {i}"),
                        expected: s,
                        got: Sort::I64,
                    });
                }
                Ok(Slot::Const(ConstLit::Int(*i)))
            }
            Expr::Float(f) => {
                if self.reject_nonfinite_floats && !f.is_finite() {
                    return Err(CompileError::NonFiniteFloat);
                }
                if let Some(s) = expected_sort && s != Sort::F64 {
                    return Err(CompileError::SortMismatch {
                        context: format!("float literal {f}"),
                        expected: s,
                        got: Sort::F64,
                    });
                }
                let bits = if f.is_nan() { CANON_QNAN_BITS } else { f.to_bits() };
                Ok(Slot::Const(ConstLit::FloatBits(bits)))
            }
            Expr::Str(s) => {
                if let Some(es) = expected_sort && es != Sort::Str {
                    return Err(CompileError::SortMismatch {
                        context: format!("string literal {s:?}"),
                        expected: es,
                        got: Sort::Str,
                    });
                }
                Ok(Slot::Const(ConstLit::Str(s.clone())))
            }
            Expr::Call { op, args } => {
                let sym = Symbol::from_name(op)
                    .ok_or_else(|| CompileError::UnknownSymbol(op.clone()))?;
                match sym {
                    Symbol::Ctor(c) => {
                        let sig = c.sig();
                        if args.len() != sig.args.len() {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: sig.args.len(),
                                got: args.len(),
                            });
                        }
                        if let Some(es) = expected_sort && es != sig.ret {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: es,
                                got: sig.ret,
                            });
                        }
                        let mut col_slots = Vec::with_capacity(args.len());
                        for (arg, &arg_sort) in args.iter().zip(sig.args.iter()) {
                            col_slots.push(self.lower_premise_expr(arg, Some(arg_sort))?);
                        }
                        let out_v = self.fresh_temp();
                        self.constrain_sort(out_v, sig.ret, op)?;
                        let witness_slot = self.atoms.len() as u16;
                        self.atoms.push(TableAtom {
                            table: TableRef::Ctor(c),
                            cols: col_slots,
                            out: Some(Slot::Var(out_v)),
                            witness_slot,
                        });
                        Ok(Slot::Var(out_v))
                    }
                    Symbol::Func(f) => {
                        let sig = f.sig();
                        if args.len() != sig.args.len() {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: sig.args.len(),
                                got: args.len(),
                            });
                        }
                        if let Some(es) = expected_sort && es != sig.ret {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: es,
                                got: sig.ret,
                            });
                        }
                        let mut col_slots = Vec::with_capacity(args.len());
                        for (arg, &arg_sort) in args.iter().zip(sig.args.iter()) {
                            col_slots.push(self.lower_premise_expr(arg, Some(arg_sort))?);
                        }
                        let out_v = self.fresh_temp();
                        self.constrain_sort(out_v, sig.ret, op)?;
                        let witness_slot = self.atoms.len() as u16;
                        self.atoms.push(TableAtom {
                            table: TableRef::Func(f),
                            cols: col_slots,
                            out: Some(Slot::Var(out_v)),
                            witness_slot,
                        });
                        Ok(Slot::Var(out_v))
                    }
                    Symbol::Rel(_) => Err(CompileError::PredicateInValuePosition(op.clone())),
                    Symbol::Prim(p) => self.lower_premise_prim(p, op, args, expected_sort),
                }
            }
        }
    }

    fn lower_premise_prim(
        &mut self,
        prim: PrimId,
        op: &str,
        args: &[Expr],
        expected_sort: Option<Sort>,
    ) -> Result<Slot, CompileError> {
        match prim {
            PrimId::LeI64 => Err(CompileError::PredicateInValuePosition(op.to_owned())),
            PrimId::AddI64 | PrimId::SubI64 | PrimId::MaxI64 => {
                if args.len() != 2 {
                    return Err(CompileError::ArityMismatch {
                        symbol: op.to_owned(),
                        expected: 2,
                        got: args.len(),
                    });
                }
                let a = self.lower_premise_expr(&args[0], Some(Sort::I64))?;
                let b = self.lower_premise_expr(&args[1], Some(Sort::I64))?;
                let out_v = self.fresh_temp();
                self.constrain_sort(out_v, Sort::I64, op)?;
                if let Some(es) = expected_sort {
                    self.constrain_sort(out_v, es, op)?;
                }
                let out = Slot::Var(out_v);
                let step = match prim {
                    PrimId::AddI64 => PrimStep::AddI64 { a, b, out: out.clone() },
                    PrimId::SubI64 => PrimStep::SubI64 { a, b, out: out.clone() },
                    PrimId::MaxI64 => PrimStep::MaxI64 { a, b, out: out.clone() },
                    _ => unreachable!(),
                };
                self.prims.push(step);
                Ok(out)
            }
            PrimId::VecEmpty => {
                if !args.is_empty() {
                    return Err(CompileError::ArityMismatch {
                        symbol: op.to_owned(),
                        expected: 0,
                        got: args.len(),
                    });
                }
                // `vec-empty` is polymorphic over `I64Vec | TermVec`; resolve via `expected_sort`
                // or a temp variable whose sort is fixed during propagation.
                if let Some(es) = expected_sort {
                    if es != Sort::I64Vec && es != Sort::TermVec {
                        return Err(CompileError::SortMismatch {
                            context: op.to_owned(),
                            expected: es,
                            got: Sort::I64Vec,
                        });
                    }
                    return Ok(Slot::Const(ConstLit::EmptyVec(es)));
                }
                let out_v = self.fresh_temp();
                self.prims.push(PrimStep::VecOf {
                    sort: Sort::I64Vec, // patched after sort propagation!
                    elems: Vec::new(),
                    out: Slot::Var(out_v),
                });
                Ok(Slot::Var(out_v))
            }
            PrimId::VecOf => {
                let elem_expected = expected_sort.and_then(vec_elem_sort);
                let out_v = self.fresh_temp();
                if let Some(es) = expected_sort {
                    if es != Sort::I64Vec && es != Sort::TermVec {
                        return Err(CompileError::SortMismatch {
                            context: op.to_owned(),
                            expected: es,
                            got: Sort::I64Vec,
                        });
                    }
                    self.constrain_sort(out_v, es, op)?;
                }
                let mut elems = Vec::with_capacity(args.len());
                for arg in args {
                    let slot = self.lower_premise_expr(arg, elem_expected)?;
                    if let Slot::Var(ev) = slot {
                        self.vec_elem_links.push((out_v, ev));
                    } else if let Slot::Const(ref c) = slot {
                        let vs = elem_to_vec_sort(const_sort(c)).ok_or_else(|| {
                            CompileError::SortMismatch {
                                context: op.to_owned(),
                                expected: Sort::I64,
                                got: const_sort(c),
                            }
                        })?;
                        self.constrain_sort(out_v, vs, op)?;
                    }
                    elems.push(slot);
                }
                self.prims.push(PrimStep::VecOf {
                    sort: Sort::I64Vec, // patched after sort propagation!
                    elems,
                    out: Slot::Var(out_v),
                });
                Ok(Slot::Var(out_v))
            }
            PrimId::VecLength => {
                if args.len() != 1 {
                    return Err(CompileError::ArityMismatch {
                        symbol: op.to_owned(),
                        expected: 1,
                        got: args.len(),
                    });
                }
                let vec = self.lower_premise_expr(&args[0], None)?;
                let out_v = self.fresh_temp();
                self.constrain_sort(out_v, Sort::I64, op)?;
                if let Some(es) = expected_sort {
                    self.constrain_sort(out_v, es, op)?;
                }
                self.prims.push(PrimStep::VecLength {
                    sort: Sort::I64Vec, // patched after sort propagation!
                    vec,
                    out: Slot::Var(out_v),
                });
                Ok(Slot::Var(out_v))
            }
            PrimId::VecGet => {
                if args.len() != 2 {
                    return Err(CompileError::ArityMismatch {
                        symbol: op.to_owned(),
                        expected: 2,
                        got: args.len(),
                    });
                }
                let vec_expected = expected_sort.and_then(elem_to_vec_sort);
                let vec = self.lower_premise_expr(&args[0], vec_expected)?;
                let idx = self.lower_premise_expr(&args[1], Some(Sort::I64))?;
                let out_v = self.fresh_temp();
                if let Some(es) = expected_sort {
                    self.constrain_sort(out_v, es, op)?;
                }
                if let Slot::Var(vv) = vec {
                    self.vec_elem_links.push((vv, out_v));
                }
                self.prims.push(PrimStep::VecGet {
                    sort: Sort::I64Vec, // patched after sort propagation!
                    vec,
                    idx,
                    out: Slot::Var(out_v),
                });
                Ok(Slot::Var(out_v))
            }
            PrimId::VecRemove => {
                if args.len() != 2 {
                    return Err(CompileError::ArityMismatch {
                        symbol: op.to_owned(),
                        expected: 2,
                        got: args.len(),
                    });
                }
                let vec = self.lower_premise_expr(&args[0], expected_sort)?;
                let idx = self.lower_premise_expr(&args[1], Some(Sort::I64))?;
                let out_v = self.fresh_temp();
                if let Some(es) = expected_sort {
                    self.constrain_sort(out_v, es, op)?;
                }
                // Link input vec sort and output vec sort through an element link or direct sort propagation.
                self.prims.push(PrimStep::VecRemove {
                    sort: Sort::I64Vec, // patched after sort propagation!
                    vec,
                    idx,
                    out: Slot::Var(out_v),
                });
                Ok(Slot::Var(out_v))
            }
        }
    }

    fn lower_fact(&mut self, fact: &Fact) -> Result<(), CompileError> {
        match fact {
            Fact::Eq(lhs, rhs) => {
                let sl = self.lower_premise_expr(lhs, None)?;
                let sr = self.lower_premise_expr(rhs, None)?;
                self.unify_slots(sl, sr, "fact equality")
            }
            Fact::Expr(expr) => {
                let Expr::Call { op, args } = expr else {
                    return Err(CompileError::NonPredicateFact(format!("{expr:?}")));
                };
                let sym = Symbol::from_name(op)
                    .ok_or_else(|| CompileError::UnknownSymbol(op.clone()))?;
                match sym {
                    Symbol::Rel(r) => {
                        let sig = r.sig();
                        if args.len() != sig.args.len() {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: sig.args.len(),
                                got: args.len(),
                            });
                        }
                        let mut cols = Vec::with_capacity(args.len());
                        for (arg, &arg_sort) in args.iter().zip(sig.args.iter()) {
                            cols.push(self.lower_premise_expr(arg, Some(arg_sort))?);
                        }
                        let witness_slot = self.atoms.len() as u16;
                        self.atoms.push(TableAtom {
                            table: TableRef::Rel(r),
                            cols,
                            out: None,
                            witness_slot,
                        });
                        Ok(())
                    }
                    Symbol::Prim(PrimId::LeI64) => {
                        if args.len() != 2 {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: 2,
                                got: args.len(),
                            });
                        }
                        let a = self.lower_premise_expr(&args[0], Some(Sort::I64))?;
                        let b = self.lower_premise_expr(&args[1], Some(Sort::I64))?;
                        self.prims.push(PrimStep::LeI64 { a, b });
                        Ok(())
                    }
                    Symbol::Ctor(_) | Symbol::Func(_) => {
                        let _ = self.lower_premise_expr(expr, None)?;
                        Ok(())
                    }
                    Symbol::Prim(_) => Err(CompileError::NonPredicateFact(op.clone())),
                }
            }
        }
    }

    /// Runs fixed-point sort propagation over `vec_elem_links` and `VecRemove` steps,
    /// then patches every polymorphic `PrimStep`'s concrete `sort` (`I64Vec` or `TermVec`).
    fn resolve_all_sorts(&mut self) -> Result<(), CompileError> {
        loop {
            let mut progress = false;
            for i in 0..self.vec_elem_links.len() {
                let (vv, ev) = self.vec_elem_links[i];
                let rv = self.find_var(vv);
                let re = self.find_var(ev);
                match (self.var_sort[rv as usize], self.var_sort[re as usize]) {
                    (Some(vs), None) => {
                        let es = vec_elem_sort(vs).ok_or_else(|| CompileError::SortMismatch {
                            context: "vec element link".to_owned(),
                            expected: Sort::I64Vec,
                            got: vs,
                        })?;
                        self.var_sort[re as usize] = Some(es);
                        progress = true;
                    }
                    (None, Some(es)) => {
                        let vs = elem_to_vec_sort(es).ok_or_else(|| CompileError::SortMismatch {
                            context: "vec element link".to_owned(),
                            expected: Sort::I64,
                            got: es,
                        })?;
                        self.var_sort[rv as usize] = Some(vs);
                        progress = true;
                    }
                    (Some(vs), Some(es)) => {
                        let expected_es = vec_elem_sort(vs).ok_or_else(|| CompileError::SortMismatch {
                            context: "vec element link".to_owned(),
                            expected: Sort::I64Vec,
                            got: vs,
                        })?;
                        if expected_es != es {
                            return Err(CompileError::SortMismatch {
                                context: "vec element sort".to_owned(),
                                expected: expected_es,
                                got: es,
                            });
                        }
                    }
                    (None, None) => {}
                }
            }
            for i in 0..self.prims.len() {
                if let PrimStep::VecRemove { vec, out, .. } = self.prims[i].clone() {
                    let s_in = self.slot_sort(&vec);
                    let s_out = self.slot_sort(&out);
                    match (s_in, s_out) {
                        (Some(s), None) => {
                            self.constrain_slot_sort(&out, s, "vec-remove")?;
                            progress = true;
                        }
                        (None, Some(s)) => {
                            self.constrain_slot_sort(&vec, s, "vec-remove")?;
                            progress = true;
                        }
                        (Some(a), Some(b)) if a != b => {
                            return Err(CompileError::SortMismatch {
                                context: "vec-remove".to_owned(),
                                expected: a,
                                got: b,
                            });
                        }
                        _ => {}
                    }
                }
            }
            if !progress {
                break;
            }
        }
        // Patch concrete vector sorts on all polymorphic `PrimStep`s.
        let prim_count = self.prims.len();
        for i in 0..prim_count {
            let patched = match self.prims[i].clone() {
                PrimStep::VecLength { vec, out, .. } => {
                    let s = self
                        .slot_sort(&vec)
                        .ok_or_else(|| CompileError::AmbiguousSort("vec-length".into()))?;
                    if s != Sort::I64Vec && s != Sort::TermVec {
                        return Err(CompileError::SortMismatch {
                            context: "vec-length".into(),
                            expected: Sort::I64Vec,
                            got: s,
                        });
                    }
                    PrimStep::VecLength { sort: s, vec, out }
                }
                PrimStep::VecGet { vec, idx, out, .. } => {
                    let s = self
                        .slot_sort(&vec)
                        .ok_or_else(|| CompileError::AmbiguousSort("vec-get".into()))?;
                    if s != Sort::I64Vec && s != Sort::TermVec {
                        return Err(CompileError::SortMismatch {
                            context: "vec-get".into(),
                            expected: Sort::I64Vec,
                            got: s,
                        });
                    }
                    PrimStep::VecGet { sort: s, vec, idx, out }
                }
                PrimStep::VecRemove { vec, idx, out, .. } => {
                    let s = self
                        .slot_sort(&vec)
                        .ok_or_else(|| CompileError::AmbiguousSort("vec-remove".into()))?;
                    if s != Sort::I64Vec && s != Sort::TermVec {
                        return Err(CompileError::SortMismatch {
                            context: "vec-remove".into(),
                            expected: Sort::I64Vec,
                            got: s,
                        });
                    }
                    PrimStep::VecRemove { sort: s, vec, idx, out }
                }
                PrimStep::VecOf { elems, out, .. } => {
                    let s = self
                        .slot_sort(&out)
                        .ok_or_else(|| CompileError::AmbiguousSort("vec-of".into()))?;
                    if s != Sort::I64Vec && s != Sort::TermVec {
                        return Err(CompileError::SortMismatch {
                            context: "vec-of".into(),
                            expected: Sort::I64Vec,
                            got: s,
                        });
                    }
                    PrimStep::VecOf { sort: s, elems, out }
                }
                other => other,
            };
            self.prims[i] = patched;
        }
        Ok(())
    }

    fn slot_sort(&mut self, slot: &Slot) -> Option<Sort> {
        match slot {
            Slot::Var(v) => {
                let r = self.find_var(*v);
                self.var_sort[r as usize]
            }
            Slot::Const(c) => Some(const_sort(c)),
        }
    }
}

#[inline]
const fn const_sort(lit: &ConstLit) -> Sort {
    match lit {
        ConstLit::Int(_) => Sort::I64,
        ConstLit::FloatBits(_) => Sort::F64,
        ConstLit::Str(_) => Sort::Str,
        ConstLit::EmptyVec(s) => *s,
    }
}

#[inline]
const fn vec_elem_sort(vs: Sort) -> Option<Sort> {
    match vs {
        Sort::I64Vec => Some(Sort::I64),
        Sort::TermVec => Some(Sort::Term),
        _ => None,
    }
}

#[inline]
const fn elem_to_vec_sort(es: Sort) -> Option<Sort> {
    match es {
        Sort::I64 => Some(Sort::I64Vec),
        Sort::Term => Some(Sort::TermVec),
        _ => None,
    }
}

/// Lowers one `Action` into a `CompiledAction`, verifying all symbols, arities, sorts, and that
/// every variable used in the action is bound by the premise (`bound_vars`).
fn lower_action(
    ctx: &mut LowerCtx,
    action: &Action,
    bound_vars: &[bool],
    var_remap: &[u16],
) -> Result<CompiledAction, CompileError> {
    match action {
        Action::Union(lhs, rhs) => {
            let (l_expr, l_sort) = lower_build_expr(ctx, lhs, None, bound_vars, var_remap)?;
            let (r_expr, r_sort) = lower_build_expr(ctx, rhs, Some(l_sort), bound_vars, var_remap)?;
            if !l_sort.is_eq_sort() {
                return Err(CompileError::UnionNonEqSort(l_sort));
            }
            if l_sort != r_sort {
                return Err(CompileError::SortMismatch {
                    context: "union".into(),
                    expected: l_sort,
                    got: r_sort,
                });
            }
            Ok(CompiledAction::Union {
                sort: l_sort,
                lhs: l_expr,
                rhs: r_expr,
            })
        }
        Action::Set { func, args, rhs } => {
            let f = FuncId::from_name(func)
                .ok_or_else(|| CompileError::UnknownSymbol(func.clone()))?;
            let sig = f.sig();
            if args.len() != sig.args.len() {
                return Err(CompileError::ArityMismatch {
                    symbol: func.clone(),
                    expected: sig.args.len(),
                    got: args.len(),
                });
            }
            let mut built_args = Vec::with_capacity(args.len());
            for (arg, &arg_sort) in args.iter().zip(sig.args.iter()) {
                let (e, _) = lower_build_expr(ctx, arg, Some(arg_sort), bound_vars, var_remap)?;
                built_args.push(e);
            }
            let (built_rhs, _) = lower_build_expr(ctx, rhs, Some(sig.ret), bound_vars, var_remap)?;
            Ok(CompiledAction::Set {
                func: f,
                args: built_args,
                rhs: built_rhs,
            })
        }
        Action::Expr(expr) => {
            let Expr::Call { op, args } = expr else {
                return Err(CompileError::InvalidActionExpr(format!("{expr:?}")));
            };
            let sym = Symbol::from_name(op)
                .ok_or_else(|| CompileError::UnknownSymbol(op.clone()))?;
            match sym {
                Symbol::Rel(r) => {
                    let sig = r.sig();
                    if args.len() != sig.args.len() {
                        return Err(CompileError::ArityMismatch {
                            symbol: op.clone(),
                            expected: sig.args.len(),
                            got: args.len(),
                        });
                    }
                    let mut built_args = Vec::with_capacity(args.len());
                    for (arg, &arg_sort) in args.iter().zip(sig.args.iter()) {
                        let (e, _) =
                            lower_build_expr(ctx, arg, Some(arg_sort), bound_vars, var_remap)?;
                        built_args.push(e);
                    }
                    Ok(CompiledAction::InsertRel {
                        rel: r,
                        args: built_args,
                    })
                }
                Symbol::Ctor(_) => {
                    let (built, _) = lower_build_expr(ctx, expr, None, bound_vars, var_remap)?;
                    Ok(CompiledAction::BuildCtor { expr: built })
                }
                _ => Err(CompileError::InvalidActionExpr(op.clone())),
            }
        }
    }
}

fn lower_build_expr(
    ctx: &mut LowerCtx,
    expr: &Expr,
    expected_sort: Option<Sort>,
    bound_vars: &[bool],
    var_remap: &[u16],
) -> Result<(BuildExpr, Sort), CompileError> {
    match expr {
        Expr::Var(name) => {
            let Some(&raw_v) = ctx.var_by_name.get(name) else {
                return Err(CompileError::UnboundActionVar(name.clone()));
            };
            let root = ctx.find_var(raw_v);
            if let Some(c) = ctx.var_const[root as usize].clone() {
                let s = const_sort(&c);
                if let Some(es) = expected_sort && es != s {
                    return Err(CompileError::SortMismatch {
                        context: name.clone(),
                        expected: es,
                        got: s,
                    });
                }
                return Ok((BuildExpr::Const { lit: c, sort: s }, s));
            }
            let compact = var_remap[root as usize];
            if !bound_vars[compact as usize] {
                return Err(CompileError::UnboundActionVar(name.clone()));
            }
            let s = ctx.var_sort[root as usize]
                .ok_or_else(|| CompileError::AmbiguousSort(name.clone()))?;
            if let Some(es) = expected_sort && es != s {
                return Err(CompileError::SortMismatch {
                    context: name.clone(),
                    expected: es,
                    got: s,
                });
            }
            Ok((BuildExpr::Var { var: compact, sort: s }, s))
        }
        Expr::Int(i) => {
            if let Some(es) = expected_sort && es != Sort::I64 {
                return Err(CompileError::SortMismatch {
                    context: format!("int {i}"),
                    expected: es,
                    got: Sort::I64,
                });
            }
            Ok((
                BuildExpr::Const {
                    lit: ConstLit::Int(*i),
                    sort: Sort::I64,
                },
                Sort::I64,
            ))
        }
        Expr::Float(f) => {
            if ctx.reject_nonfinite_floats && !f.is_finite() {
                return Err(CompileError::NonFiniteFloat);
            }
            if let Some(es) = expected_sort && es != Sort::F64 {
                return Err(CompileError::SortMismatch {
                    context: format!("float {f}"),
                    expected: es,
                    got: Sort::F64,
                });
            }
            let bits = if f.is_nan() { CANON_QNAN_BITS } else { f.to_bits() };
            Ok((
                BuildExpr::Const {
                    lit: ConstLit::FloatBits(bits),
                    sort: Sort::F64,
                },
                Sort::F64,
            ))
        }
        Expr::Str(s) => {
            if let Some(es) = expected_sort && es != Sort::Str {
                return Err(CompileError::SortMismatch {
                    context: format!("str {s:?}"),
                    expected: es,
                    got: Sort::Str,
                });
            }
            Ok((
                BuildExpr::Const {
                    lit: ConstLit::Str(s.clone()),
                    sort: Sort::Str,
                },
                Sort::Str,
            ))
        }
        Expr::Call { op, args } => {
            let sym = Symbol::from_name(op)
                .ok_or_else(|| CompileError::UnknownSymbol(op.clone()))?;
            match sym {
                Symbol::Ctor(c) => {
                    let sig = c.sig();
                    if args.len() != sig.args.len() {
                        return Err(CompileError::ArityMismatch {
                            symbol: op.clone(),
                            expected: sig.args.len(),
                            got: args.len(),
                        });
                    }
                    if let Some(es) = expected_sort && es != sig.ret {
                        return Err(CompileError::SortMismatch {
                            context: op.clone(),
                            expected: es,
                            got: sig.ret,
                        });
                    }
                    let mut built = Vec::with_capacity(args.len());
                    for (a, &asort) in args.iter().zip(sig.args.iter()) {
                        let (e, _) = lower_build_expr(ctx, a, Some(asort), bound_vars, var_remap)?;
                        built.push(e);
                    }
                    Ok((BuildExpr::Ctor { ctor: c, args: built }, sig.ret))
                }
                Symbol::Func(f) => {
                    let sig = f.sig();
                    if args.len() != sig.args.len() {
                        return Err(CompileError::ArityMismatch {
                            symbol: op.clone(),
                            expected: sig.args.len(),
                            got: args.len(),
                        });
                    }
                    if let Some(es) = expected_sort && es != sig.ret {
                        return Err(CompileError::SortMismatch {
                            context: op.clone(),
                            expected: es,
                            got: sig.ret,
                        });
                    }
                    let mut built = Vec::with_capacity(args.len());
                    for (a, &asort) in args.iter().zip(sig.args.iter()) {
                        let (e, _) = lower_build_expr(ctx, a, Some(asort), bound_vars, var_remap)?;
                        built.push(e);
                    }
                    Ok((BuildExpr::FuncLookup { func: f, args: built }, sig.ret))
                }
                Symbol::Rel(_) => Err(CompileError::PredicateInValuePosition(op.clone())),
                Symbol::Prim(p) => match p {
                    PrimId::LeI64 => Err(CompileError::PredicateInValuePosition(op.clone())),
                    PrimId::AddI64 | PrimId::SubI64 | PrimId::MaxI64 => {
                        if args.len() != 2 {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: 2,
                                got: args.len(),
                            });
                        }
                        if let Some(es) = expected_sort && es != Sort::I64 {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: es,
                                got: Sort::I64,
                            });
                        }
                        let (a, _) = lower_build_expr(ctx, &args[0], Some(Sort::I64), bound_vars, var_remap)?;
                        let (b, _) = lower_build_expr(ctx, &args[1], Some(Sort::I64), bound_vars, var_remap)?;
                        Ok((
                            BuildExpr::Prim {
                                prim: p,
                                sort: Sort::I64,
                                args: vec![a, b],
                            },
                            Sort::I64,
                        ))
                    }
                    PrimId::VecEmpty => {
                        if !args.is_empty() {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: 0,
                                got: args.len(),
                            });
                        }
                        let vs = expected_sort.ok_or_else(|| CompileError::AmbiguousSort(op.clone()))?;
                        if vs != Sort::I64Vec && vs != Sort::TermVec {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: vs,
                                got: Sort::I64Vec,
                            });
                        }
                        Ok((
                            BuildExpr::Const {
                                lit: ConstLit::EmptyVec(vs),
                                sort: vs,
                            },
                            vs,
                        ))
                    }
                    PrimId::VecOf => {
                        let mut elem_sort = expected_sort.and_then(vec_elem_sort);
                        let mut built = Vec::with_capacity(args.len());
                        for a in args {
                            let (e, s) = lower_build_expr(ctx, a, elem_sort, bound_vars, var_remap)?;
                            elem_sort = Some(s);
                            built.push(e);
                        }
                        let vs = match (expected_sort, elem_sort) {
                            (Some(vs), _) => vs,
                            (None, Some(es)) => elem_to_vec_sort(es).ok_or_else(|| {
                                CompileError::SortMismatch {
                                    context: op.clone(),
                                    expected: Sort::I64,
                                    got: es,
                                }
                            })?,
                            (None, None) => return Err(CompileError::AmbiguousSort(op.clone())),
                        };
                        Ok((
                            BuildExpr::Prim {
                                prim: p,
                                sort: vs,
                                args: built,
                            },
                            vs,
                        ))
                    }
                    PrimId::VecLength => {
                        if args.len() != 1 {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: 1,
                                got: args.len(),
                            });
                        }
                        if let Some(es) = expected_sort && es != Sort::I64 {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: es,
                                got: Sort::I64,
                            });
                        }
                        let (v, vs) = lower_build_expr(ctx, &args[0], None, bound_vars, var_remap)?;
                        if vs != Sort::I64Vec && vs != Sort::TermVec {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: Sort::I64Vec,
                                got: vs,
                            });
                        }
                        Ok((
                            BuildExpr::Prim {
                                prim: p,
                                sort: vs,
                                args: vec![v],
                            },
                            Sort::I64,
                        ))
                    }
                    PrimId::VecGet => {
                        if args.len() != 2 {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: 2,
                                got: args.len(),
                            });
                        }
                        let vec_hint = expected_sort.and_then(elem_to_vec_sort);
                        let (v, vs) = lower_build_expr(ctx, &args[0], vec_hint, bound_vars, var_remap)?;
                        let es = vec_elem_sort(vs).ok_or_else(|| CompileError::SortMismatch {
                            context: op.clone(),
                            expected: Sort::I64Vec,
                            got: vs,
                        })?;
                        let (idx, _) = lower_build_expr(ctx, &args[1], Some(Sort::I64), bound_vars, var_remap)?;
                        Ok((
                            BuildExpr::Prim {
                                prim: p,
                                sort: vs,
                                args: vec![v, idx],
                            },
                            es,
                        ))
                    }
                    PrimId::VecRemove => {
                        if args.len() != 2 {
                            return Err(CompileError::ArityMismatch {
                                symbol: op.clone(),
                                expected: 2,
                                got: args.len(),
                            });
                        }
                        let (v, vs) = lower_build_expr(ctx, &args[0], expected_sort, bound_vars, var_remap)?;
                        if vs != Sort::I64Vec && vs != Sort::TermVec {
                            return Err(CompileError::SortMismatch {
                                context: op.clone(),
                                expected: Sort::I64Vec,
                                got: vs,
                            });
                        }
                        let (idx, _) = lower_build_expr(ctx, &args[1], Some(Sort::I64), bound_vars, var_remap)?;
                        Ok((
                            BuildExpr::Prim {
                                prim: p,
                                sort: vs,
                                args: vec![v, idx],
                            },
                            vs,
                        ))
                    }
                },
            }
        }
    }
}

/// Compiles a `RuleSpec` into 1 (or 2 for `BiRewrite`) fully sort-checked, prefix-indexed
/// `CompiledRule`s ready for `saturate_ruleset`.
pub fn compile_rule_spec(
    rule_id: u32,
    spec: &RuleSpec,
    declared_sorts: &BTreeMap<String, Sort>,
    experimental: bool,
    reject_nonfinite_floats: bool,
) -> Result<Vec<CompiledRule>, CompileError> {
    match spec {
        RuleSpec::Rewrite { lhs, rhs, when } => {
            let root = Expr::var("__rime_root");
            let mut facts = Vec::with_capacity(when.len() + 1);
            facts.push(Fact::eq(root.clone(), lhs.clone()));
            facts.extend(when.iter().cloned());
            let actions = vec![Action::union(root, rhs.clone())];
            Ok(vec![compile_directed_rule(
                rule_id,
                true,
                experimental,
                &facts,
                &actions,
                declared_sorts,
                reject_nonfinite_floats,
            )?])
        }
        RuleSpec::BiRewrite { lhs, rhs, when } => {
            let root = Expr::var("__rime_root");
            let mut fwd_facts = Vec::with_capacity(when.len() + 1);
            fwd_facts.push(Fact::eq(root.clone(), lhs.clone()));
            fwd_facts.extend(when.iter().cloned());
            let fwd_actions = vec![Action::union(root.clone(), rhs.clone())];

            let mut bwd_facts = Vec::with_capacity(when.len() + 1);
            bwd_facts.push(Fact::eq(root.clone(), rhs.clone()));
            bwd_facts.extend(when.iter().cloned());
            let bwd_actions = vec![Action::union(root, lhs.clone())];

            Ok(vec![
                compile_directed_rule(
                    rule_id,
                    true,
                    experimental,
                    &fwd_facts,
                    &fwd_actions,
                    declared_sorts,
                    reject_nonfinite_floats,
                )?,
                compile_directed_rule(
                    rule_id,
                    false,
                    experimental,
                    &bwd_facts,
                    &bwd_actions,
                    declared_sorts,
                    reject_nonfinite_floats,
                )?,
            ])
        }
        RuleSpec::Rule { facts, actions } => Ok(vec![compile_directed_rule(
            rule_id,
            true,
            experimental,
            facts,
            actions,
            declared_sorts,
            reject_nonfinite_floats,
        )?]),
    }
}

fn compile_directed_rule(
    rule_id: u32,
    forward: bool,
    experimental: bool,
    facts: &[Fact],
    actions: &[Action],
    declared_sorts: &BTreeMap<String, Sort>,
    reject_nonfinite_floats: bool,
) -> Result<CompiledRule, CompileError> {
    let mut ctx = LowerCtx::new(declared_sorts, reject_nonfinite_floats);
    for fact in facts {
        ctx.lower_fact(fact)?;
    }
    ctx.resolve_all_sorts()?;

    // Compact live non-constant variable equivalence classes into dense `0..num_vars`.
    let raw_count = ctx.var_names.len();
    let mut var_remap = vec![u16::MAX; raw_count];
    let mut var_sorts: Vec<Sort> = Vec::new();
    let mut var_names: Vec<String> = Vec::new();
    for raw in 0..raw_count {
        let root = ctx.find_var(raw as u16) as usize;
        if ctx.var_const[root].is_some() {
            continue;
        }
        if var_remap[root] == u16::MAX {
            let Some(sort) = ctx.var_sort[root] else {
                // Unused declared variable not referenced in any atom; check if action uses it later.
                continue;
            };
            let compact = var_sorts.len();
            if compact >= u16::MAX as usize {
                return Err(CompileError::TooManyVariables(compact));
            }
            var_remap[root] = compact as u16;
            var_sorts.push(sort);
            var_names.push(ctx.var_names[root].clone());
        }
        var_remap[raw] = var_remap[root];
    }

    let rewrite_slot = |ctx: &mut LowerCtx, slot: &Slot| -> Slot {
        match slot {
            Slot::Const(c) => Slot::Const(c.clone()),
            Slot::Var(v) => {
                let root = ctx.find_var(*v) as usize;
                if let Some(c) = &ctx.var_const[root] {
                    Slot::Const(c.clone())
                } else {
                    Slot::Var(var_remap[root])
                }
            }
        }
    };

    let atoms: Vec<TableAtom> = ctx
        .atoms
        .clone()
        .into_iter()
        .map(|a| TableAtom {
            table: a.table,
            cols: a.cols.iter().map(|s| rewrite_slot(&mut ctx, s)).collect(),
            out: a.out.as_ref().map(|s| rewrite_slot(&mut ctx, s)),
            witness_slot: a.witness_slot,
        })
        .collect();

    let prims: Vec<PrimStep> = ctx
        .prims
        .clone()
        .into_iter()
        .map(|p| match p {
            PrimStep::AddI64 { a, b, out } => PrimStep::AddI64 {
                a: rewrite_slot(&mut ctx, &a),
                b: rewrite_slot(&mut ctx, &b),
                out: rewrite_slot(&mut ctx, &out),
            },
            PrimStep::SubI64 { a, b, out } => PrimStep::SubI64 {
                a: rewrite_slot(&mut ctx, &a),
                b: rewrite_slot(&mut ctx, &b),
                out: rewrite_slot(&mut ctx, &out),
            },
            PrimStep::MaxI64 { a, b, out } => PrimStep::MaxI64 {
                a: rewrite_slot(&mut ctx, &a),
                b: rewrite_slot(&mut ctx, &b),
                out: rewrite_slot(&mut ctx, &out),
            },
            PrimStep::LeI64 { a, b } => PrimStep::LeI64 {
                a: rewrite_slot(&mut ctx, &a),
                b: rewrite_slot(&mut ctx, &b),
            },
            PrimStep::VecLength { sort, vec, out } => PrimStep::VecLength {
                sort,
                vec: rewrite_slot(&mut ctx, &vec),
                out: rewrite_slot(&mut ctx, &out),
            },
            PrimStep::VecGet { sort, vec, idx, out } => PrimStep::VecGet {
                sort,
                vec: rewrite_slot(&mut ctx, &vec),
                idx: rewrite_slot(&mut ctx, &idx),
                out: rewrite_slot(&mut ctx, &out),
            },
            PrimStep::VecRemove { sort, vec, idx, out } => PrimStep::VecRemove {
                sort,
                vec: rewrite_slot(&mut ctx, &vec),
                idx: rewrite_slot(&mut ctx, &idx),
                out: rewrite_slot(&mut ctx, &out),
            },
            PrimStep::VecOf { sort, elems, out } => PrimStep::VecOf {
                sort,
                elems: elems.iter().map(|s| rewrite_slot(&mut ctx, s)).collect(),
                out: rewrite_slot(&mut ctx, &out),
            },
        })
        .collect();

    let mut bound_vars = vec![false; var_sorts.len()];
    let mut required_indices: Vec<(TableRef, ColMask)> = Vec::new();
    let mut subplans: Vec<Vec<PlanStep>> = Vec::new();
    let mut zero_atom_steps: Vec<PlanStep> = Vec::new();

    if atoms.is_empty() {
        let mut prim_done = vec![false; prims.len()];
        schedule_ready_prims(&prims, &mut prim_done, &mut bound_vars, &mut zero_atom_steps)?;
        if let Some(missing) = prim_done.iter().position(|&d| !d) {
            return Err(CompileError::UnboundPremiseVar(format!(
                "unschedulable primitive step #{missing}: {:?}",
                prims[missing]
            )));
        }
    } else {
        for delta_idx in 0..atoms.len() {
            let (plan, plan_bound) = plan_one_subplan(
                &atoms,
                &prims,
                delta_idx,
                var_sorts.len(),
                &mut required_indices,
            )?;
            if delta_idx == 0 {
                bound_vars = plan_bound;
            }
            subplans.push(plan);
        }
    }

    // Lower actions while checking every variable is bound in `bound_vars` .
    let mut compiled_actions = Vec::with_capacity(actions.len());
    for action in actions {
        compiled_actions.push(lower_action(&mut ctx, action, &bound_vars, &var_remap)?);
    }

    required_indices.sort_unstable();
    required_indices.dedup();

    let atom_count = atoms.len() as u16;
    Ok(CompiledRule {
        rule_id,
        forward,
        experimental,
        var_sorts,
        var_names,
        atoms,
        prims,
        atom_count,
        subplans,
        zero_atom_steps,
        unsatisfiable: ctx.unsatisfiable,
        actions: compiled_actions,
        required_indices,
    })
}

/// Plans one differential join sub-plan seeded at `atoms[delta_idx]` with greedy selectivity
/// ordering, eager partial-primitive scheduling, and exact multi-column `PrefixIndex` masks.
fn plan_one_subplan(
    atoms: &[TableAtom],
    prims: &[PrimStep],
    delta_idx: usize,
    var_count: usize,
    required_indices: &mut Vec<(TableRef, ColMask)>,
) -> Result<(Vec<PlanStep>, Vec<bool>), CompileError> {
    let mut steps: Vec<PlanStep> = Vec::new();
    let mut bound = vec![false; var_count];
    let mut atom_done = vec![false; atoms.len()];
    let mut prim_done = vec![false; prims.len()];

    // Step 0: seed from `atoms[delta_idx]` (`ScanDelta`).
    let seed = &atoms[delta_idx];
    let mut const_checks = Vec::new();
    let mut self_eqs = Vec::new();
    let mut binds = Vec::new();
    let mut first_col_for_var: HashMap<u16, u8> = HashMap::new();
    let all_slots = atom_slots(seed);
    for (col_idx, slot) in all_slots.iter().enumerate() {
        let c = col_idx as u8;
        match slot {
            Slot::Const(lit) => const_checks.push((c, lit.clone())),
            Slot::Var(v) => {
                if let Some(&prev_c) = first_col_for_var.get(v) {
                    self_eqs.push((prev_c, c));
                } else {
                    first_col_for_var.insert(*v, c);
                    binds.push((c, *v));
                }
            }
        }
    }
    for &(_, v) in &binds {
        bound[v as usize] = true;
    }
    steps.push(PlanStep::ScanDelta {
        atom_idx: delta_idx as u16,
        table: seed.table,
        const_checks,
        self_eqs,
        binds,
        witness_slot: seed.witness_slot,
    });
    atom_done[delta_idx] = true;
    schedule_ready_prims(prims, &mut prim_done, &mut bound, &mut steps)?;

    // Remaining atoms: pick the highest-selectivity unscheduled atom at each step.
    for _ in 1..atoms.len() {
        let mut best_idx = None;
        let mut best_score = (0usize, 0usize, 0usize, usize::MAX);
        for (idx, atom) in atoms.iter().enumerate() {
            if atom_done[idx] {
                continue;
            }
            let slots = atom_slots(atom);
            let total = slots.len().max(1);
            let known = slots
                .iter()
                .filter(|s| match s {
                    Slot::Const(_) => true,
                    Slot::Var(v) => bound[*v as usize],
                })
                .count();
            let all_known = usize::from(known == slots.len());
            let arity = atom.table.arity();
            let key_known = atom
                .cols
                .iter()
                .all(|s| match s {
                    Slot::Const(_) => true,
                    Slot::Var(v) => bound[*v as usize],
                });
            let unique_key_probe = usize::from(key_known && (arity > 0 || atom.table.has_out()));
            // Prioritize: (1) pure filter/membership probe (all slots known), (2) O(1) unique
            // key_to_row lookup (fanout <= 1, binds `out` for eager prim pruning), (3) highest
            // known-column fraction, (4) deterministic lowest atom index.
            let candidate = (all_known, unique_key_probe, known * 100 / total, usize::MAX - idx);
            if best_idx.is_none() || candidate > best_score {
                best_idx = Some(idx);
                best_score = candidate;
            }
        }
        let next_idx = best_idx.expect("unscheduled atom must exist");
        let atom = &atoms[next_idx];
        let slots = atom_slots(atom);
        let mut prefix_mask: ColMask = 0;
        let mut prefix_vec_mask: ColMask = 0;
        let mut prefix_slots: Vec<Slot> = Vec::new();
        let mut self_eqs: Vec<(u8, u8)> = Vec::new();
        let mut binds: Vec<(u8, u16)> = Vec::new();
        let mut new_var_first_col: HashMap<u16, u8> = HashMap::new();

        // Classify every column strictly against bindings known *before* this atom so repeated
        // fresh variables in the same atom emit intra-row `self_eqs` instead of probing stale env.
        for (col_idx, slot) in slots.iter().enumerate() {
            let c = col_idx as u8;
            let is_known = match slot {
                Slot::Const(_) => true,
                Slot::Var(v) => bound[*v as usize],
            };
            if is_known {
                let pos = prefix_slots.len();
                if atom.table.col_sort(col_idx).is_vec_sort() {
                    prefix_vec_mask |= 1u16 << pos;
                }
                prefix_mask |= 1u16 << c;
                prefix_slots.push(slot.clone());
            } else if let Slot::Var(v) = slot {
                if let Some(&prev_c) = new_var_first_col.get(v) {
                    self_eqs.push((prev_c, c));
                } else {
                    new_var_first_col.insert(*v, c);
                    binds.push((c, *v));
                }
            }
        }
        for &(_, v) in &binds {
            bound[v as usize] = true;
        }
        let arity = atom.table.arity();
        let full_key_mask: ColMask = if arity == 0 {
            0
        } else {
            (1u16 << arity) - 1
        };
        let full_with_out_mask: ColMask = if atom.table.has_out() {
            full_key_mask | (1u16 << arity)
        } else {
            full_key_mask
        };
        if prefix_mask != 0
            && prefix_mask != full_key_mask
            && prefix_mask != full_with_out_mask
        {
            required_indices.push((atom.table, prefix_mask));
        }
        let epoch_filter = if next_idx < delta_idx {
            EpochFilter::OldOnly
        } else {
            EpochFilter::All
        };
        steps.push(PlanStep::ProbeAtom {
            atom_idx: next_idx as u16,
            table: atom.table,
            epoch_filter,
            prefix_mask,
            prefix_vec_mask,
            prefix_slots,
            self_eqs,
            binds,
            witness_slot: atom.witness_slot,
        });
        atom_done[next_idx] = true;
        schedule_ready_prims(prims, &mut prim_done, &mut bound, &mut steps)?;
    }

    if let Some(missing) = prim_done.iter().position(|&d| !d) {
        return Err(CompileError::UnboundPremiseVar(format!(
            "unschedulable primitive step #{missing}: {:?}",
            prims[missing]
        )));
    }
    Ok((steps, bound))
}

fn atom_slots(atom: &TableAtom) -> Vec<Slot> {
    let mut out = atom.cols.clone();
    if let Some(o) = &atom.out {
        out.push(o.clone());
    }
    out
}

fn slot_is_bound(slot: &Slot, bound: &[bool]) -> bool {
    match slot {
        Slot::Const(_) => true,
        Slot::Var(v) => bound[*v as usize],
    }
}

fn bind_slot(slot: &Slot, bound: &mut [bool]) {
    if let Slot::Var(v) = slot {
        bound[*v as usize] = true;
    }
}

/// Eagerly schedules all `PrimStep`s whose inputs (or `VecOf` output for inverse destructuring)
/// are currently bound, iterating to fixpoint.
fn schedule_ready_prims(
    prims: &[PrimStep],
    prim_done: &mut [bool],
    bound: &mut [bool],
    steps: &mut Vec<PlanStep>,
) -> Result<(), CompileError> {
    loop {
        let mut progress = false;
        for (i, prim) in prims.iter().enumerate() {
            if prim_done[i] {
                continue;
            }
            match prim {
                PrimStep::AddI64 { a, b, out }
                | PrimStep::SubI64 { a, b, out }
                | PrimStep::MaxI64 { a, b, out } => {
                    if slot_is_bound(a, bound) && slot_is_bound(b, bound) {
                        let out_bound = slot_is_bound(out, bound);
                        bind_slot(out, bound);
                        steps.push(PlanStep::EvalPrim {
                            step: prim.clone(),
                            inverse_vec_of: false,
                            out_already_bound: out_bound,
                            elem_already_bound: Vec::new(),
                        });
                        prim_done[i] = true;
                        progress = true;
                    }
                }
                PrimStep::LeI64 { a, b } => {
                    if slot_is_bound(a, bound) && slot_is_bound(b, bound) {
                        steps.push(PlanStep::EvalPrim {
                            step: prim.clone(),
                            inverse_vec_of: false,
                            out_already_bound: true,
                            elem_already_bound: Vec::new(),
                        });
                        prim_done[i] = true;
                        progress = true;
                    }
                }
                PrimStep::VecLength { vec, out, .. } => {
                    if slot_is_bound(vec, bound) {
                        let out_bound = slot_is_bound(out, bound);
                        bind_slot(out, bound);
                        steps.push(PlanStep::EvalPrim {
                            step: prim.clone(),
                            inverse_vec_of: false,
                            out_already_bound: out_bound,
                            elem_already_bound: Vec::new(),
                        });
                        prim_done[i] = true;
                        progress = true;
                    }
                }
                PrimStep::VecGet { vec, idx, out, .. }
                | PrimStep::VecRemove { vec, idx, out, .. } => {
                    if slot_is_bound(vec, bound) && slot_is_bound(idx, bound) {
                        let out_bound = slot_is_bound(out, bound);
                        bind_slot(out, bound);
                        steps.push(PlanStep::EvalPrim {
                            step: prim.clone(),
                            inverse_vec_of: false,
                            out_already_bound: out_bound,
                            elem_already_bound: Vec::new(),
                        });
                        prim_done[i] = true;
                        progress = true;
                    }
                }
                PrimStep::VecOf { elems, out, .. } => {
                    let all_elems = elems.iter().all(|e| slot_is_bound(e, bound));
                    if all_elems {
                        let out_bound = slot_is_bound(out, bound);
                        bind_slot(out, bound);
                        steps.push(PlanStep::EvalPrim {
                            step: prim.clone(),
                            inverse_vec_of: false,
                            out_already_bound: out_bound,
                            elem_already_bound: Vec::new(),
                        });
                        prim_done[i] = true;
                        progress = true;
                    } else if slot_is_bound(out, bound) {
                        let mut elem_already_bound = Vec::with_capacity(elems.len());
                        for e in elems {
                            elem_already_bound.push(slot_is_bound(e, bound));
                            bind_slot(e, bound);
                        }
                        steps.push(PlanStep::EvalPrim {
                            step: prim.clone(),
                            inverse_vec_of: true,
                            out_already_bound: true,
                            elem_already_bound,
                        });
                        prim_done[i] = true;
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }
    Ok(())
}


/// Compiles a complete `RulesetSpec` into an immutable `CompiledRuleset`, deduplicating all
/// required `(TableRef, ColMask)` join-prefix indices across all compiled rules.
pub fn compile_ruleset_spec(
    base_rule_id: u32,
    spec: &RulesetSpec,
    declared_sorts: &BTreeMap<String, Sort>,
    experimental: bool,
) -> Result<CompiledRuleset, CompileError> {
    let mut rules = Vec::new();
    let mut idx_set: BTreeSet<(TableRef, ColMask)> = BTreeSet::new();
    let mut next_id = base_rule_id;
    for family in &spec.families {
        for rule_spec in &family.rules {
            let compiled =
                compile_rule_spec(next_id, rule_spec, declared_sorts, experimental, false)?;
            for r in compiled {
                for &req in &r.required_indices {
                    idx_set.insert(req);
                }
                rules.push(r);
            }
            next_id += 1;
        }
    }
    Ok(CompiledRuleset {
        id: spec.egglog_id.to_owned(),
        rounding: spec.rounding,
        rules,
        required_indices: idx_set.into_iter().collect(),
    })
}

/// Statically type-checks and compiles an ephemeral runtime-registered ruleset (`rules.register`)
/// against the closed schema. Every compiled rule carries `experimental = true` and
/// `rule_id = u32::MAX` so proof checking treats dynamic rules explicitly as uncertified premises.
pub fn compile_runtime_native_ruleset(
    id: &str,
    specs: &[(RuleSpec, BTreeMap<String, Sort>)],
) -> Result<CompiledRuleset, (usize, CompileError)> {
    let mut rules = Vec::new();
    let mut idx_set: BTreeSet<(TableRef, ColMask)> = BTreeSet::new();
    for (idx, (spec, declared_sorts)) in specs.iter().enumerate() {
        let compiled = compile_rule_spec(u32::MAX, spec, declared_sorts, true, true)
            .map_err(|err| (idx, err))?;
        for r in compiled {
            for &req in &r.required_indices {
                idx_set.insert(req);
            }
            rules.push(r);
        }
    }
    Ok(CompiledRuleset {
        id: id.to_owned(),
        rounding: RoundingClass::Bounded,
        rules,
        required_indices: idx_set.into_iter().collect(),
    })
}

/// Static compiled plan registry for every built-in `Term` ruleset (compiled once via `OnceLock`).
/// Rule IDs follow one deterministic traversal: `sourced_rulesets`, `carry_rulesets`, `facts_ruleset`.
pub fn builtin_term_rulesets() -> &'static BTreeMap<String, CompiledRuleset> {
    static CACHE: OnceLock<BTreeMap<String, CompiledRuleset>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let empty = BTreeMap::new();
        let mut map = BTreeMap::new();
        let mut next_rule_id = 0u32;

        for rs in crate::rules::sourced_rulesets() {
            let compiled = compile_ruleset_spec(next_rule_id, &rs, &empty, false)
                .unwrap_or_else(|e| panic!("built-in ruleset {} failed to compile: {e:?}", rs.egglog_id));
            next_rule_id += rs.families.iter().map(|f| f.rules.len()).sum::<usize>() as u32;
            map.insert(rs.egglog_id.to_owned(), compiled);
        }

        let (carrying, carried) = crate::rules::carry_rulesets();
        for rs in [carrying, carried] {
            let compiled = compile_ruleset_spec(next_rule_id, &rs, &empty, false)
                .unwrap_or_else(|e| panic!("built-in carry ruleset {} failed to compile: {e:?}", rs.egglog_id));
            next_rule_id += rs.families.iter().map(|f| f.rules.len()).sum::<usize>() as u32;
            map.insert(rs.egglog_id.to_owned(), compiled);
        }

        let facts_spec = crate::rules::facts_ruleset();
        let facts_compiled = compile_ruleset_spec(next_rule_id, &facts_spec, &empty, false)
            .unwrap_or_else(|e| panic!("built-in facts ruleset failed to compile: {e:?}"));
        map.insert(facts_spec.egglog_id.to_owned(), facts_compiled);
        map
    })
}

/// Static compiled plan registry for all built-in derivation rulesets (compiled once via `OnceLock`).
pub fn builtin_derive_rulesets() -> &'static BTreeMap<String, CompiledRuleset> {
    static CACHE: OnceLock<BTreeMap<String, CompiledRuleset>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let empty = BTreeMap::new();
        let mut map = BTreeMap::new();
        let mut next_rule_id = 10_000u32;
        let (plain_rs, floored_rs) = crate::derive_rules::plain_and_floored_rulesets();
        let (m1, m2, m3) = crate::derive_rules::moment_rulesets();
        let specs = [
            crate::derive_rules::walking_ruleset(false),
            crate::derive_rules::walking_ruleset(true),
            crate::derive_rules::derived_shapes_ruleset(),
            crate::derive_rules::unsigned_nonneg_ruleset(),
            plain_rs,
            floored_rs,
            crate::derive_rules::phase_distribute_ruleset(),
            crate::derive_rules::decoupled_ruleset(false),
            crate::derive_rules::decoupled_ruleset(true),
            m1,
            m2,
            m3,
        ];
        for rs in specs {
            let compiled = compile_ruleset_spec(next_rule_id, &rs, &empty, false)
                .unwrap_or_else(|e| panic!("built-in derive ruleset {} failed to compile: {e:?}", rs.egglog_id));
            next_rule_id += rs.families.iter().map(|f| f.rules.len()).sum::<usize>() as u32;
            map.insert(rs.egglog_id.to_owned(), compiled);
        }
        map
    })
}

/// Static compiled plan registry for built-in scan token & chunk-stateful rulesets.
pub fn builtin_scan_static_rulesets() -> &'static BTreeMap<String, CompiledRuleset> {
    static CACHE: OnceLock<BTreeMap<String, CompiledRuleset>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let empty = BTreeMap::new();
        let mut map = BTreeMap::new();
        let mut next_rule_id = 20_000u32;
        let specs = [
            crate::scan_rules::token_affine_ruleset(false),
            crate::scan_rules::token_affine_ruleset(true),
            crate::scan_rules::chunk_stateful_ruleset(),
        ];
        for rs in specs {
            let compiled = compile_ruleset_spec(next_rule_id, &rs, &empty, false)
                .unwrap_or_else(|e| panic!("built-in scan ruleset {} failed to compile: {e:?}", rs.egglog_id));
            next_rule_id += rs.families.iter().map(|f| f.rules.len()).sum::<usize>() as u32;
            map.insert(rs.egglog_id.to_owned(), compiled);
        }
        map
    })
}

type ChunkRulesetPair = Arc<(CompiledRuleset, CompiledRuleset)>;
type ChunkRulesetCache = Mutex<HashMap<ChunkSpec, ChunkRulesetPair>>;

/// Cached compiled chunk rulesets keyed by exact `ChunkSpec`.
pub fn cached_chunk_rulesets(spec: ChunkSpec) -> Result<ChunkRulesetPair, String> {
    static CACHE: OnceLock<ChunkRulesetCache> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = mutex.lock()
        && let Some(hit) = guard.get(&spec)
    {
        return Ok(Arc::clone(hit));
    }
    let (id_rs, sh_rs) = crate::scan_rules::chunk_rulesets(spec).map_err(|e| e.to_owned())?;
    let empty = BTreeMap::new();
    let c_ids = compile_ruleset_spec(30_000, &id_rs, &empty, false)
        .map_err(|e| format!("chunk identities compile error: {e:?}"))?;
    let c_shapes = compile_ruleset_spec(31_000, &sh_rs, &empty, false)
        .map_err(|e| format!("chunk shapes compile error: {e:?}"))?;
    let pair = Arc::new((c_ids, c_shapes));
    if let Ok(mut guard) = mutex.lock() {
        guard.entry(spec).or_insert_with(|| Arc::clone(&pair));
    }
    Ok(pair)
}
