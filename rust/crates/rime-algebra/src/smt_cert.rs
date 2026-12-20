//! Single-source-of-truth SMT-LIB2 equivalence certificate generator & audit for `rime-algebra`.
//!
//! Consumes the exact same `RulesetSpec` / `RuleFamilySpec` / `RuleSpec` AST (`crate::ast`) that
//! emits egglog rules and accounts for **100% of every `Action::Union` across all rulesets**:
//! - Real-arithmetic equivalences whose domain preconditions (including nonzero divisors) are
//!   discharged strictly by the rule's own `when` / `facts` and whose lowered `lhs_smt != rhs_smt`
//!   become standalone `QF_NRA` SMT-LIB2 refutation obligations (`(check-sat)` -> `unsat`).
//! - Every remaining `Action::Union` is explicitly classified in `SmtAuditReport.classified_non_smt`
//!   with its exact `NonSmtReason` (zero silently dropped actions, zero reflexivity `E = E`
//!   tautologies, zero unbacked divisor guards invented outside the rule's preconditions).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleSpec, RulesetSpec};
use crate::derive_rules;
use crate::rules::{self, bound_as};
use crate::scan_rules::{self, ChunkSpec};

/// Explicit classification for any `Action::Union` that is NOT lowered into a `QF_NRA` obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonSmtReason {
    /// Lowering through `bound_as` erases codegen markers (e.g. FMA `mul_contracted`/`add_contracted`)
    /// so both sides denote the syntactically identical real expression (`E = E`). Verified against
    /// lowering/evaluator semantics, never counted as an SMT refutation obligation.
    MarkerErasureIdentity,
    /// Rule contains real division whose denominator is NOT proven nonzero by the rule's own
    /// `when` / `facts` (e.g. IEEE-754 float identities covering `±0.0`/`±inf`/`NaN`). Never given
    /// an unbacked `(not (= denom 0.0))` guard; certified on IEEE-754 floats by rule soundness tests.
    UnprovenDivisorDomain,
    /// Rule operates on structural/tensor constructors (`TermDot`, `TermReduce`, `TermShaped`,
    /// `TermConvert`, `TermSelect`, `TermClamp`, etc.) outside scalar `QF_NRA`.
    StructuralOrTensorTerm,
    /// Rule uses transcendental or non-`QF_NRA` scalar operators (`exp`, `log`, `sqrt`, `rsqrt`,
    /// `tanh`, `erf`, `integer_pow`, `max`, `min`, etc.).
    NonAlgebraicOrTranscendentalOp,
    /// Rule uses a symbolic operator variable or unsupported literal form.
    SymbolicOperatorOrLiteral,
}

impl NonSmtReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MarkerErasureIdentity => "marker_erasure_identity",
            Self::UnprovenDivisorDomain => "unproven_divisor_domain",
            Self::StructuralOrTensorTerm => "structural_or_tensor_term",
            Self::NonAlgebraicOrTranscendentalOp => "non_algebraic_or_transcendental_op",
            Self::SymbolicOperatorOrLiteral => "symbolic_operator_or_literal",
        }
    }
}

/// One generated non-reflexive SMT-LIB2 proof obligation whose preconditions come strictly from
/// the rule's own `when` / `facts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtObligation {
    pub ruleset: String,
    pub family: String,
    pub rule_index: usize,
    pub action_index: usize,
    pub lhs_smt: String,
    pub rhs_smt: String,
    pub discharged_facts: Vec<String>,
    pub smtlib2: String,
}

/// One accounted non-SMT union action in `SmtAuditReport`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonSmtAuditEntry {
    pub ruleset: String,
    pub family: String,
    pub rule_index: usize,
    pub action_index: usize,
    pub reason: NonSmtReason,
    pub detail: String,
}

/// Audit of a set of rulesets: the label of each ruleset audited, and one disposition, an
/// obligation or a classification, per `Action::Union`, each naming its ruleset, family, rule and
/// action.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SmtAuditReport {
    pub rulesets_audited: Vec<String>,
    pub obligations: Vec<SmtObligation>,
    pub classified_non_smt: Vec<NonSmtAuditEntry>,
}

impl SmtAuditReport {
    /// Disposes of every `Action::Union` of `rules`, family `family` of ruleset `ruleset`.
    fn audit_family(&mut self, ruleset: &str, family: &str, rules: &[RuleSpec]) {
        for (rule_index, rule) in rules.iter().enumerate() {
            for (action_index, lhs, rhs, facts) in extract_equivalences(rule) {
                match lower_equivalence_to_smt(
                    ruleset,
                    family,
                    rule_index,
                    action_index,
                    &lhs,
                    &rhs,
                    facts,
                ) {
                    SmtLowering::Obligation(ob) => self.obligations.push(ob),
                    SmtLowering::NonSmt(reason, detail) => {
                        self.classified_non_smt.push(NonSmtAuditEntry {
                            ruleset: ruleset.to_string(),
                            family: family.to_string(),
                            rule_index,
                            action_index,
                            reason,
                            detail: detail.to_string(),
                        });
                    }
                }
            }
        }
    }

    /// Disposes of every `Action::Union` of `rs`, audited under `label`.
    fn audit_ruleset(&mut self, label: &str, rs: &RulesetSpec) {
        self.rulesets_audited.push(label.to_string());
        for fam in &rs.families {
            self.audit_family(label, fam.name, &fam.rules);
        }
    }
}

/// Exhaustively enumerates all 104 legal structural flag combinations of `ChunkSpec` passing
/// `scan_rules::chunk_rulesets` (`corrects`, `scalar`, `values_read`, `apart ∈ {0, 1, 2}`, `across`,
/// `before`, `erased`, `readout_stride ∈ {1, 4}` at representative sizes `tokens=keys=values=64`).
///
/// Including `apart = 2` covers the grouped-apart `ChunkGram(..., 2, ...)` third shape rule emitted
/// when `apart > 1` (`scan_rules::chunk_rulesets`). The remaining 280 of the 384 structural
/// combinations violate `scan_rules::chunk_rulesets` preconditions (`readout_stride > 1` beside
/// `values_read`/`across`/`apart != 0`, `values_read` beside `apart != 0`, or `across` beside
/// `corrects`/`values_read`).
pub fn legal_chunk_audit_specs() -> Vec<(String, String, ChunkSpec)> {
    let mut out = Vec::with_capacity(104);
    for corrects in [false, true] {
        for scalar in [false, true] {
            for values_read in [false, true] {
                for apart in [0i64, 1i64, 2i64] {
                    for across in [false, true] {
                        for before in [false, true] {
                            for erased in [false, true] {
                                for readout_stride in [1i64, 4i64] {
                                    if readout_stride > 1 && (values_read || across || apart != 0) {
                                        continue;
                                    }
                                    if values_read && apart != 0 {
                                        continue;
                                    }
                                    if across && (corrects || values_read) {
                                        continue;
                                    }
                                    let tag = format!(
                                        "[c={},s={},vr={},ap={},ac={},bf={},er={},st={}]",
                                        u8::from(corrects),
                                        u8::from(scalar),
                                        u8::from(values_read),
                                        apart,
                                        u8::from(across),
                                        u8::from(before),
                                        u8::from(erased),
                                        readout_stride
                                    );
                                    out.push((
                                        format!("a scan's chunk {tag}"),
                                        format!("chunk shapes {tag}"),
                                        ChunkSpec {
                                            corrects,
                                            scalar,
                                            values_read,
                                            apart,
                                            across,
                                            before,
                                            erased,
                                            tokens: 64,
                                            keys: 64,
                                            values: 64,
                                            readout_stride,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Collects EVERY built-in compiler ruleset across `rules`, `carry`, `derive_rules` (including
/// moments), and `scan_rules` (token + ALL 104 legal structural flag combinations of `ChunkSpec`
/// including grouped-apart `apart = 2`, 232 labeled rulesets total). Fails hard on any construction
/// error instead of silently dropping rulesets via `if let Ok`.
pub fn all_compiler_rulesets_labeled() -> Result<Vec<(String, RulesetSpec)>, &'static str> {
    let mut all: Vec<(String, RulesetSpec)> = Vec::with_capacity(232);
    let mut push_named = |rs: RulesetSpec| {
        let label = rs.name.to_string();
        all.push((label, rs));
    };
    push_named(rules::facts_ruleset());
    for rs in rules::sourced_rulesets() {
        push_named(rs);
    }
    let (carrying, carried) = rules::carry_rulesets();
    push_named(carrying);
    push_named(carried);

    push_named(derive_rules::walking_ruleset(true));
    push_named(derive_rules::walking_ruleset(false));
    push_named(derive_rules::derived_shapes_ruleset());
    push_named(derive_rules::unsigned_nonneg_ruleset());
    let (plain, floored) = derive_rules::plain_and_floored_rulesets();
    push_named(plain);
    push_named(floored);
    push_named(derive_rules::phase_distribute_ruleset());
    push_named(derive_rules::decoupled_ruleset(true));
    push_named(derive_rules::decoupled_ruleset(false));
    let (m1, m2, m3) = derive_rules::moment_rulesets();
    push_named(m1);
    push_named(m2);
    push_named(m3);

    push_named(scan_rules::token_affine_ruleset(true));
    push_named(scan_rules::token_affine_ruleset(false));
    push_named(scan_rules::chunk_stateful_ruleset());
    for (id_label, sh_label, spec) in legal_chunk_audit_specs() {
        let (c_id, c_sh) = scan_rules::chunk_rulesets(spec)?;
        all.push((id_label, c_id));
        all.push((sh_label, c_sh));
    }
    Ok(all)
}

/// Collects all built-in compiler `RulesetSpec`s across `rules`, `carry`, `derive_rules`, and
/// `scan_rules` (including all 104 legal structural `ChunkSpec` flag combinations with `apart = 2`).
pub fn all_compiler_rulesets() -> Result<Vec<RulesetSpec>, &'static str> {
    Ok(all_compiler_rulesets_labeled()?
        .into_iter()
        .map(|(_, rs)| rs)
        .collect())
}

/// Outcome of attempting to lower a single equivalence into `QF_NRA` SMT-LIB2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmtLowering {
    Obligation(SmtObligation),
    NonSmt(NonSmtReason, &'static str),
}

fn collect_real_vars(
    expr: &Expr,
    vars: &mut BTreeSet<String>,
) -> Result<(), (NonSmtReason, &'static str)> {
    match expr {
        Expr::Var(name) => {
            vars.insert(name.clone());
            Ok(())
        }
        Expr::Int(_) | Expr::Float(_) => Ok(()),
        Expr::Str(_) => Err((NonSmtReason::SymbolicOperatorOrLiteral, "bare string literal")),
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" => {
                if args.len() != 4 {
                    return Err((
                        NonSmtReason::StructuralOrTensorTerm,
                        "unexpected TermBinary arity",
                    ));
                }
                let Expr::Str(op_name) = &args[1] else {
                    return Err((
                        NonSmtReason::SymbolicOperatorOrLiteral,
                        "symbolic binary op",
                    ));
                };
                match bound_as(op_name.as_str()) {
                    "add" | "sub" | "mul" | "div" => {
                        collect_real_vars(&args[0], vars)?;
                        collect_real_vars(&args[2], vars)
                    }
                    _ => Err((
                        NonSmtReason::NonAlgebraicOrTranscendentalOp,
                        "non-algebraic binary op",
                    )),
                }
            }
            "TermUnary" => {
                if args.len() != 3 {
                    return Err((
                        NonSmtReason::StructuralOrTensorTerm,
                        "unexpected TermUnary arity",
                    ));
                }
                let Expr::Str(op_name) = &args[1] else {
                    return Err((NonSmtReason::SymbolicOperatorOrLiteral, "symbolic unary op"));
                };
                match op_name.as_str() {
                    "neg" | "abs" | "square" => collect_real_vars(&args[0], vars),
                    _ => Err((
                        NonSmtReason::NonAlgebraicOrTranscendentalOp,
                        "transcendental or non-QF_NRA unary op",
                    )),
                }
            }
            _ => Err((
                NonSmtReason::StructuralOrTensorTerm,
                "structural or tensor term constructor",
            )),
        },
    }
}

/// Derives real-arithmetic assumptions AND proven-nonzero variables STRICTLY from the rule's own
/// `when` / `facts` clauses (never inventing unbacked assumptions).
fn extract_discharged_facts(
    facts: &[Fact],
    vars: &BTreeSet<String>,
) -> (Vec<String>, BTreeSet<String>) {
    let mut guards = Vec::new();
    let mut proven_nonzero = BTreeSet::new();
    let mut floor_var_to_term: BTreeMap<String, String> = BTreeMap::new();

    // Pass 1: record `(= floor (log2_floor v))` bindings — existence of `log2_floor(v)` in Dew's
    // proof system means `|v| >= 2^floor > 0`, which directly discharges `(not (= v 0.0))`.
    for fact in facts {
        if let Fact::Eq(lhs, rhs) = fact {
            let pair = match (lhs, rhs) {
                (Expr::Var(fv), Expr::Call { op, args })
                    if op == "log2_floor" && args.len() == 1 =>
                {
                    if let Expr::Var(tv) = &args[0] {
                        Some((fv, tv))
                    } else {
                        None
                    }
                }
                (Expr::Call { op, args }, Expr::Var(fv))
                    if op == "log2_floor" && args.len() == 1 =>
                {
                    if let Expr::Var(tv) = &args[0] {
                        Some((fv, tv))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((fv, tv)) = pair
                && vars.contains(tv)
            {
                floor_var_to_term.insert(fv.clone(), tv.clone());
                proven_nonzero.insert(tv.clone());
                guards.push(format!("(not (= {tv} 0.0))"));
            }
        }
    }

    // Pass 2: record `(<= 0 floor)` bounds -> `|v| >= 2^0 = 1.0`, distinguishing `reuse`
    // dividend guards faithfully in SMT-LIB2.
    for fact in facts {
        if let Fact::Expr(Expr::Call { op, args }) = fact
            && op == "<="
            && args.len() == 2
            && matches!(args[0], Expr::Int(0))
            && let Expr::Var(fv) = &args[1]
            && let Some(tv) = floor_var_to_term.get(fv)
        {
            guards.push(format!("(or (>= {tv} 1.0) (<= {tv} (- 1.0)))"));
        }
    }

    // Pass 3: unary algebraic facts on real variables.
    for fact in facts {
        if let Fact::Expr(Expr::Call { op, args }) = fact
            && args.len() == 1
            && let Expr::Var(v) = &args[0]
            && vars.contains(v)
        {
            match op.as_str() {
                "positive" | "positive_scale" | "normal_scale" => {
                    proven_nonzero.insert(v.clone());
                    guards.push(format!("(> {v} 0.0)"));
                }
                "nonzero" => {
                    proven_nonzero.insert(v.clone());
                    guards.push(format!("(distinct {v} 0.0)"));
                }
                "nonnegative" => guards.push(format!("(>= {v} 0.0)")),
                "unit" | "is_one" => {
                    proven_nonzero.insert(v.clone());
                    guards.push(format!("(= {v} 1.0)"));
                }
                "zero" | "is_zero" => guards.push(format!("(= {v} 0.0)")),
                _ => {}
            }
        }
    }

    guards.sort();
    guards.dedup();
    (guards, proven_nonzero)
}

/// Returns `true` ONLY when `expr` is proven nonzero strictly from `proven_nonzero` and nonzero
/// numeric literals.
fn expr_proven_nonzero(expr: &Expr, proven_nonzero: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Var(v) => proven_nonzero.contains(v),
        Expr::Int(k) => *k != 0,
        Expr::Float(f) => f.is_finite() && *f != 0.0,
        Expr::Str(_) => false,
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" if args.len() == 4 => {
                if let Expr::Str(op_name) = &args[1]
                    && bound_as(op_name.as_str()) == "mul"
                {
                    expr_proven_nonzero(&args[0], proven_nonzero)
                        && expr_proven_nonzero(&args[2], proven_nonzero)
                } else {
                    false
                }
            }
            "TermUnary" if args.len() == 3 => {
                if let Expr::Str(op_name) = &args[1]
                    && matches!(op_name.as_str(), "neg" | "abs" | "square")
                {
                    expr_proven_nonzero(&args[0], proven_nonzero)
                } else {
                    false
                }
            }
            _ => false,
        },
    }
}

fn emit_real_expr(
    expr: &Expr,
    proven_nonzero: &BTreeSet<String>,
    out: &mut String,
) -> Result<(), (NonSmtReason, &'static str)> {
    match expr {
        Expr::Var(name) => {
            out.push_str(name);
            Ok(())
        }
        Expr::Int(v) => {
            if *v < 0 {
                let _ = write!(out, "(- {}.0)", v.unsigned_abs());
            } else {
                let _ = write!(out, "{v}.0");
            }
            Ok(())
        }
        Expr::Float(v) => {
            if !v.is_finite() {
                return Err((
                    NonSmtReason::SymbolicOperatorOrLiteral,
                    "non-finite float literal",
                ));
            }
            let mag = v.abs();
            let text = format!("{mag}");
            if text.contains('e') || text.contains('E') {
                return Err((
                    NonSmtReason::SymbolicOperatorOrLiteral,
                    "scientific-notation float literal",
                ));
            }
            let dec = if text.contains('.') {
                text
            } else {
                format!("{text}.0")
            };
            if v.is_sign_negative() && mag != 0.0 {
                let _ = write!(out, "(- {dec})");
            } else {
                out.push_str(&dec);
            }
            Ok(())
        }
        Expr::Str(_) => Err((NonSmtReason::SymbolicOperatorOrLiteral, "bare string literal")),
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" => {
                let Expr::Str(op_name) = &args[1] else {
                    return Err((
                        NonSmtReason::SymbolicOperatorOrLiteral,
                        "symbolic binary op",
                    ));
                };
                let canon = bound_as(op_name.as_str());
                let smt_op = match canon {
                    "add" => "+",
                    "sub" => "-",
                    "mul" => "*",
                    "div" => {
                        if !expr_proven_nonzero(&args[2], proven_nonzero) {
                            return Err((
                                NonSmtReason::UnprovenDivisorDomain,
                                "divisor not proven nonzero by rule preconditions",
                            ));
                        }
                        "/"
                    }
                    _ => {
                        return Err((
                            NonSmtReason::NonAlgebraicOrTranscendentalOp,
                            "non-algebraic binary op",
                        ));
                    }
                };
                out.push('(');
                out.push_str(smt_op);
                out.push(' ');
                emit_real_expr(&args[0], proven_nonzero, out)?;
                out.push(' ');
                emit_real_expr(&args[2], proven_nonzero, out)?;
                out.push(')');
                Ok(())
            }
            "TermUnary" => {
                let Expr::Str(op_name) = &args[1] else {
                    return Err((NonSmtReason::SymbolicOperatorOrLiteral, "symbolic unary op"));
                };
                match op_name.as_str() {
                    "neg" => {
                        out.push_str("(- ");
                        emit_real_expr(&args[0], proven_nonzero, out)?;
                        out.push(')');
                        Ok(())
                    }
                    "abs" => {
                        let mut inner = String::new();
                        emit_real_expr(&args[0], proven_nonzero, &mut inner)?;
                        let _ = write!(out, "(ite (>= {inner} 0.0) {inner} (- {inner}))");
                        Ok(())
                    }
                    "square" => {
                        let mut inner = String::new();
                        emit_real_expr(&args[0], proven_nonzero, &mut inner)?;
                        let _ = write!(out, "(* {inner} {inner})");
                        Ok(())
                    }
                    _ => Err((
                        NonSmtReason::NonAlgebraicOrTranscendentalOp,
                        "transcendental or non-QF_NRA unary op",
                    )),
                }
            }
            _ => Err((
                NonSmtReason::StructuralOrTensorTerm,
                "structural or tensor term constructor",
            )),
        },
    }
}

/// Substitutes `Fact::Eq(Var(v), expr)` bindings (e.g. `eq(t).to(TermBinary(...))`) up to
/// a bounded depth so `RuleSpec::Rule` equivalences expand to their algebraic term trees.
fn expand_term_bindings(expr: &Expr, bindings: &BTreeMap<String, &Expr>, depth: usize) -> Expr {
    if depth == 0 {
        return expr.clone();
    }
    match expr {
        Expr::Var(name) => {
            if let Some(&bound) = bindings.get(name) {
                expand_term_bindings(bound, bindings, depth - 1)
            } else {
                expr.clone()
            }
        }
        Expr::Call { op, args } => Expr::Call {
            op: op.clone(),
            args: args
                .iter()
                .map(|a| expand_term_bindings(a, bindings, depth - 1))
                .collect(),
        },
        _ => expr.clone(),
    }
}

fn is_term_call(expr: &Expr) -> bool {
    matches!(expr, Expr::Call { op, .. } if op.starts_with("Term"))
}

fn extract_equivalences(rule: &RuleSpec) -> Vec<(usize, Expr, Expr, &[Fact])> {
    match rule {
        RuleSpec::Rewrite { lhs, rhs, when } | RuleSpec::BiRewrite { lhs, rhs, when } => {
            vec![(0, lhs.clone(), rhs.clone(), when.as_slice())]
        }
        RuleSpec::Rule { facts, actions } => {
            let mut bindings: BTreeMap<String, &Expr> = BTreeMap::new();
            for fact in facts {
                if let Fact::Eq(a, b) = fact {
                    if let Expr::Var(v) = a
                        && is_term_call(b)
                    {
                        bindings.entry(v.clone()).or_insert(b);
                    } else if let Expr::Var(v) = b
                        && is_term_call(a)
                    {
                        bindings.entry(v.clone()).or_insert(a);
                    }
                }
            }
            actions
                .iter()
                .enumerate()
                .filter_map(|(act_idx, act)| match act {
                    Action::Union(raw_lhs, raw_rhs) => Some((
                        act_idx,
                        expand_term_bindings(raw_lhs, &bindings, 8),
                        expand_term_bindings(raw_rhs, &bindings, 8),
                        facts.as_slice(),
                    )),
                    _ => None,
                })
                .collect()
        }
    }
}

fn lower_equivalence_to_smt(
    ruleset: &str,
    family: &str,
    rule_index: usize,
    action_index: usize,
    lhs: &Expr,
    rhs: &Expr,
    facts: &[Fact],
) -> SmtLowering {
    let mut vars = BTreeSet::new();
    if let Err((reason, detail)) = collect_real_vars(lhs, &mut vars) {
        return SmtLowering::NonSmt(reason, detail);
    }
    if let Err((reason, detail)) = collect_real_vars(rhs, &mut vars) {
        return SmtLowering::NonSmt(reason, detail);
    }

    let (discharged_facts, proven_nonzero) = extract_discharged_facts(facts, &vars);

    let mut lhs_smt = String::new();
    let mut rhs_smt = String::new();
    if let Err((reason, detail)) = emit_real_expr(lhs, &proven_nonzero, &mut lhs_smt) {
        return SmtLowering::NonSmt(reason, detail);
    }
    if let Err((reason, detail)) = emit_real_expr(rhs, &proven_nonzero, &mut rhs_smt) {
        return SmtLowering::NonSmt(reason, detail);
    }

    // Never emit a vacuous syntactic reflexivity obligation `(assert (not (= E E)))`.
    if lhs_smt == rhs_smt {
        return SmtLowering::NonSmt(
            NonSmtReason::MarkerErasureIdentity,
            "identical real expression after marker erasure",
        );
    }

    let mut smt = String::new();
    let _ = writeln!(smt, "; Rule: {ruleset}::{family}[{rule_index}]#{action_index}");
    let _ = writeln!(smt, "(set-logic QF_NRA)");
    for v in &vars {
        let _ = writeln!(smt, "(declare-const {v} Real)");
    }
    for g in &discharged_facts {
        let _ = writeln!(smt, "(assert {g})");
    }
    let _ = writeln!(smt, "(assert (not (= {lhs_smt} {rhs_smt})))");
    let _ = writeln!(smt, "(check-sat)");

    SmtLowering::Obligation(SmtObligation {
        ruleset: ruleset.to_string(),
        family: family.to_string(),
        rule_index,
        action_index,
        lhs_smt,
        rhs_smt,
        discharged_facts,
        smtlib2: smt,
    })
}

/// Audits every `Action::Union` across labeled `(label, RulesetSpec)` entries with zero
/// reflexivity tautologies and zero unbacked divisor guards.
pub fn audit_rulesets_labeled(rulesets: &[(String, RulesetSpec)]) -> SmtAuditReport {
    let mut report = SmtAuditReport::default();
    for (label, rs) in rulesets {
        report.audit_ruleset(label, rs);
    }
    report
}

/// Audits all built-in compiler rulesets (24 fixed compiler rulesets + all 104 legal structural
/// `ChunkSpec` flag combinations × 2 = 232 labeled rulesets).
pub fn audit_all_compiler_rulesets() -> Result<SmtAuditReport, &'static str> {
    let sets = all_compiler_rulesets_labeled()?;
    Ok(audit_rulesets_labeled(&sets))
}

/// Audits every `Action::Union` across `rulesets`, each under its own name.
pub fn audit_rulesets(rulesets: &[RulesetSpec]) -> SmtAuditReport {
    let mut report = SmtAuditReport::default();
    for rs in rulesets {
        report.audit_ruleset(rs.name, rs);
    }
    report
}

/// Checks one runtime-declared ruleset `(ruleset_name, [(family_name, rules)])` through the
/// exact same SMT-LIB2 lowering and non-SMT accounting pipeline as built-in compiler rulesets.
pub fn check_runtime_ruleset(
    ruleset_name: &str,
    families: &[(String, Vec<RuleSpec>)],
) -> SmtAuditReport {
    let mut report = SmtAuditReport {
        rulesets_audited: vec![ruleset_name.to_string()],
        ..SmtAuditReport::default()
    };
    for (family, rules) in families {
        report.audit_family(ruleset_name, family, rules);
    }
    report
}

/// Lowers every `Action::Union` equivalence in `rule` independently into SMT-LIB2 `QF_NRA`
/// refutation obligations or explicit non-SMT classifications, one per union action (none for a
/// fact-only rule).
pub fn lower_rule_actions_to_smt(
    ruleset: &str,
    family: &str,
    rule_index: usize,
    rule: &RuleSpec,
) -> Vec<SmtLowering> {
    extract_equivalences(rule)
        .iter()
        .map(|(act_idx, lhs, rhs, facts)| {
            lower_equivalence_to_smt(ruleset, family, rule_index, *act_idx, lhs, rhs, facts)
        })
        .collect()
}

/// Generates SMT-LIB2 verification obligations for every `RoundingClass::Exact` ruleset.
pub fn exact_rule_obligations(rulesets: &[RulesetSpec]) -> Vec<SmtObligation> {
    let exact_sets: Vec<RulesetSpec> = rulesets
        .iter()
        .filter(|rs| rs.rounding == RoundingClass::Exact)
        .cloned()
        .collect();
    audit_rulesets(&exact_sets).obligations
}

/// Generates SMT-LIB2 real-arithmetic verification obligations across all rulesets.
pub fn all_algebraic_obligations(rulesets: &[RulesetSpec]) -> Vec<SmtObligation> {
    audit_rulesets(rulesets).obligations
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk_spec(apart: i64) -> ChunkSpec {
        ChunkSpec {
            corrects: false,
            scalar: false,
            values_read: false,
            apart,
            across: false,
            before: false,
            erased: false,
            tokens: 64,
            keys: 64,
            values: 64,
            readout_stride: 1,
        }
    }

    /// Every chunk configuration `chunk_rulesets` accepts over the whole structural flag space.
    fn accepted_chunk_specs() -> Vec<ChunkSpec> {
        let mut accepted = Vec::new();
        for corrects in [false, true] {
            for scalar in [false, true] {
                for values_read in [false, true] {
                    for apart in [0i64, 1, 2] {
                        for across in [false, true] {
                            for before in [false, true] {
                                for erased in [false, true] {
                                    for readout_stride in [1i64, 4] {
                                        let spec = ChunkSpec {
                                            corrects,
                                            scalar,
                                            values_read,
                                            apart,
                                            across,
                                            before,
                                            erased,
                                            readout_stride,
                                            ..chunk_spec(0)
                                        };
                                        if scan_rules::chunk_rulesets(spec).is_ok() {
                                            accepted.push(spec);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        accepted
    }

    /// The rulesets the compiler builds, from its own constructors: the sourced and carry rulesets
    /// and the facts the term language runs, every derive ruleset, the token rulesets, and both
    /// rulesets of every accepted chunk configuration beside the stateful one.
    fn compiler_rulesets() -> Vec<RulesetSpec> {
        let mut sets = rules::sourced_rulesets();
        let (carrying, carried) = rules::carry_rulesets();
        sets.extend([rules::facts_ruleset(), carrying, carried]);
        for flag in [false, true] {
            sets.push(derive_rules::walking_ruleset(flag));
            sets.push(derive_rules::decoupled_ruleset(flag));
            sets.push(scan_rules::token_affine_ruleset(flag));
        }
        let (plain, floored) = derive_rules::plain_and_floored_rulesets();
        let (m1, m2, m3) = derive_rules::moment_rulesets();
        sets.extend([
            derive_rules::derived_shapes_ruleset(),
            derive_rules::unsigned_nonneg_ruleset(),
            derive_rules::phase_distribute_ruleset(),
            plain,
            floored,
            m1,
            m2,
            m3,
        ]);
        sets.push(scan_rules::chunk_stateful_ruleset());
        for spec in accepted_chunk_specs() {
            let (identities, shapes) = scan_rules::chunk_rulesets(spec).unwrap();
            sets.extend([identities, shapes]);
        }
        sets
    }

    /// Every union action of `rs` as (family, rule, action): a rewrite is its rule's one action.
    fn union_actions(rs: &RulesetSpec) -> Vec<(String, usize, usize)> {
        let mut out = Vec::new();
        for fam in &rs.families {
            for (rule_index, rule) in fam.rules.iter().enumerate() {
                match rule {
                    RuleSpec::Rewrite { .. } | RuleSpec::BiRewrite { .. } => {
                        out.push((fam.name.to_string(), rule_index, 0));
                    }
                    RuleSpec::Rule { actions, .. } => {
                        for (action_index, action) in actions.iter().enumerate() {
                            if matches!(action, Action::Union(..)) {
                                out.push((fam.name.to_string(), rule_index, action_index));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_audit_disposes_of_every_union_action_the_compiler_builds_once() {
        // A ruleset's identity is its whole content (two chunk configurations can share a name,
        // families and counts and differ only in their expressions), so each ruleset and each
        // action is keyed by its ruleset's rendering. The built-in report names rulesets by label;
        // the catalogue it audited resolves each label to the ruleset behind it.
        let identity = |rs: &RulesetSpec| format!("{rs:?}");
        let built = compiler_rulesets();
        let mut sets: Vec<_> = built.iter().map(identity).collect();
        sets.sort();
        let mut actions: Vec<_> = built
            .iter()
            .flat_map(|rs| {
                let id = identity(rs);
                union_actions(rs).into_iter().map(move |(f, r, a)| (id.clone(), f, r, a))
            })
            .collect();
        actions.sort();

        let catalogue: BTreeMap<String, String> = all_compiler_rulesets_labeled()
            .unwrap()
            .iter()
            .map(|(label, rs)| (label.clone(), identity(rs)))
            .collect();
        let report = audit_all_compiler_rulesets().unwrap();
        assert_eq!(catalogue.len(), report.rulesets_audited.len(), "labels name one ruleset each");
        let mut audited: Vec<_> = report
            .rulesets_audited
            .iter()
            .map(|label| catalogue[label].clone())
            .collect();
        audited.sort();
        assert_eq!(audited, sets);
        let mut disposed: Vec<_> = report
            .obligations
            .iter()
            .map(|ob| {
                (catalogue[&ob.ruleset].clone(), ob.family.clone(), ob.rule_index, ob.action_index)
            })
            .chain(report.classified_non_smt.iter().map(|e| {
                (catalogue[&e.ruleset].clone(), e.family.clone(), e.rule_index, e.action_index)
            }))
            .collect();
        disposed.sort();
        assert_eq!(disposed, actions);

        // Grouped apart (`apart = 2`) emits the extra `ChunkGram(..., 2, ...)` shape rule.
        let rules = |apart| -> usize {
            let (_, shapes) = scan_rules::chunk_rulesets(chunk_spec(apart)).unwrap();
            shapes.families.iter().map(|f| f.rules.len()).sum()
        };
        assert_eq!(rules(2), rules(1) + 1);
    }

    #[test]
    fn a_multi_action_rule_disposes_of_each_union_on_its_own() {
        let x = Expr::var("x");
        let p = Expr::var("p");
        let multi_action_rule = RuleSpec::Rule {
            facts: vec![],
            actions: vec![
                Action::Union(
                    x.clone()
                        .term_unary(Expr::str_lit("neg"), p.clone())
                        .term_unary(Expr::str_lit("neg"), p.clone()),
                    x.clone(),
                ),
                Action::Union(
                    x.clone()
                        .term_binary(Expr::str_lit("add"), x.clone(), p.clone()),
                    x.clone()
                        .term_binary(Expr::str_lit("add"), x.clone(), p),
                ),
            ],
        };
        let lowered_multi = lower_rule_actions_to_smt("rt_multi", "f", 0, &multi_action_rule);
        assert_eq!(lowered_multi.len(), 2);
        assert!(matches!(lowered_multi[0], SmtLowering::Obligation(_)));
        assert!(matches!(
            lowered_multi[1],
            SmtLowering::NonSmt(NonSmtReason::MarkerErasureIdentity, _)
        ));
    }
}
