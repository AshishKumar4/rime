//! Single-source-of-truth typed AST for Rime's e-graph terms, facts, actions, and rewrite rules.
//!
//! Every algebra rule across `Term`, `Token`/`Affine`, and `Chunk` is constructed ONCE as a typed
//! `RuleSpec` value. From that single representation Rime:
//! 1. Compiles directly into native integer-indexed relational e-graph join plans (`egraph::compile`),
//! 2. Mechanically derives window head patterns (`head_pattern`) for `rules.heads` / `head_primitives`,
//! 3. Exports structured ASTs to Python and Z3/SymPy verifiers so symbolic and numerical soundness
//!    proofs test the exact live Rust rules with zero parallel rule copies.

use std::collections::BTreeMap;

/// Rounding soundness class of a rule set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoundingClass {
    /// Bit-preserving or same-rounding equivalence (admitted under accurate and default numerics).
    Exact,
    /// Reorders floating-point rounding under range-dominance guards (default numerics only).
    Reorders,
    /// Dev-time accuracy candidate requiring float64 error measurement (`error.choose`).
    Bounded,
}

impl RoundingClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Reorders => "reorders",
            Self::Bounded => "bounded",
        }
    }
}

/// Typed expression node in a rule pattern, condition, or action.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Unbound pattern variable (e.g. `x`, `params`).
    Var(String),
    /// 64-bit signed integer literal.
    Int(i64),
    /// 64-bit IEEE float literal.
    Float(f64),
    /// String literal.
    Str(String),
    /// Constructor / function / method call `(op arg0 arg1 ...)`.
    Call { op: String, args: Vec<Expr> },
}

impl Expr {
    pub fn var(name: &str) -> Self {
        Self::Var(name.to_owned())
    }

    pub fn int(value: i64) -> Self {
        Self::Int(value)
    }

    pub fn float(value: f64) -> Self {
        Self::Float(value)
    }

    pub fn str_lit(value: &str) -> Self {
        Self::Str(value.to_owned())
    }

    pub fn call(op: &str, args: Vec<Expr>) -> Self {
        Self::Call {
            op: op.to_owned(),
            args,
        }
    }

    // ---- Term constructors ----

    pub fn term_leaf(index: Expr) -> Self {
        Self::call("TermLeaf", vec![index])
    }

    pub fn term_literal(index: Expr) -> Self {
        Self::call("TermLiteral", vec![index])
    }

    pub fn term_bundle(roots: Expr) -> Self {
        Self::call("TermBundle", vec![roots])
    }

    pub fn term_binary(self, name: Expr, other: Expr, params: Expr) -> Self {
        Self::call("TermBinary", vec![self, name, other, params])
    }

    pub fn term_compare(self, name: Expr, other: Expr, params: Expr) -> Self {
        Self::call("TermCompare", vec![self, name, other, params])
    }

    pub fn term_unary(self, name: Expr, params: Expr) -> Self {
        Self::call("TermUnary", vec![self, name, params])
    }

    pub fn term_select(self, false_val: Expr, true_val: Expr) -> Self {
        Self::call("TermSelect", vec![self, false_val, true_val])
    }

    pub fn term_clamp(self, operand: Expr, upper: Expr) -> Self {
        Self::call("TermClamp", vec![self, operand, upper])
    }

    pub fn term_convert(self, params: Expr) -> Self {
        Self::call("TermConvert", vec![self, params])
    }

    pub fn term_shaped(self, name: Expr, params: Expr) -> Self {
        Self::call("TermShaped", vec![self, name, params])
    }

    pub fn term_reduce(self, monoid: Expr, axes: Expr, params: Expr) -> Self {
        Self::call("TermReduce", vec![self, monoid, axes, params])
    }

    pub fn term_dot(self, other: Expr, params: Expr) -> Self {
        Self::call("TermDot", vec![self, other, params])
    }

    pub fn term_state(index: Expr, side: Expr) -> Self {
        Self::call("TermState", vec![index, side])
    }

    pub fn term_held(self, side: Expr) -> Self {
        Self::call("TermHeld", vec![self, side])
    }

    pub fn term_stepped(self) -> Self {
        Self::call("TermStepped", vec![self])
    }

    pub fn term_merged(self) -> Self {
        Self::call("TermMerged", vec![self])
    }

    pub fn term_finished(self) -> Self {
        Self::call("TermFinished", vec![self])
    }

    // ---- Builtin vector & integer helpers ----

    pub fn vec_empty() -> Self {
        Self::call("vec-empty", vec![])
    }

    pub fn vec_of(items: Vec<Expr>) -> Self {
        if items.is_empty() {
            Self::vec_empty()
        } else {
            Self::call("vec-of", items)
        }
    }

    pub fn vec_len(v: Expr) -> Self {
        Self::call("vec-length", vec![v])
    }

    pub fn vec_get(v: Expr, idx: Expr) -> Self {
        Self::call("vec-get", vec![v, idx])
    }

    pub fn vec_remove(v: Expr, idx: Expr) -> Self {
        Self::call("vec-remove", vec![v, idx])
    }

    pub fn add_i64(a: Expr, b: Expr) -> Self {
        Self::call("+", vec![a, b])
    }

    pub fn sub_i64(a: Expr, b: Expr) -> Self {
        Self::call("-", vec![a, b])
    }

    pub fn max_i64(a: Expr, b: Expr) -> Self {
        Self::call("max", vec![a, b])
    }

    pub fn le_i64(a: Expr, b: Expr) -> Self {
        Self::call("<=", vec![a, b])
    }

    /// Maps a `Term` constructor expression to its language operation symbol for head matching.
    pub fn spoken_symbol(&self) -> Option<&'static str> {
        let Self::Call { op, args } = self else {
            return None;
        };
        match op.as_str() {
            "TermBinary" | "TermCompare" | "TermUnary" | "TermShaped" => {
                if let Some(Self::Str(name)) = args.get(1) {
                    canonical_operation_symbol(op, Some(name.as_str()))
                } else {
                    None
                }
            }
            "TermReduce" => {
                if let Some(Self::Str(monoid)) = args.get(1) {
                    canonical_operation_symbol(op, Some(monoid.as_str()))
                } else {
                    None
                }
            }
            "TermConvert" | "TermSelect" | "TermClamp" | "TermDot" => {
                canonical_operation_symbol(op, None)
            }
            _ => None,
        }
    }
}

/// Maps `(Term constructor, literal symbol/monoid)` to the canonical JAX primitive symbol name.
pub fn canonical_operation_symbol(constructor: &str, name: Option<&str>) -> Option<&'static str> {
    match (constructor, name) {
        ("TermBinary", Some("add")) => Some("add"),
        ("TermBinary", Some("sub")) => Some("sub"),
        ("TermBinary", Some("mul")) => Some("mul"),
        ("TermBinary", Some("div")) => Some("div"),
        ("TermBinary", Some("max")) => Some("max"),
        ("TermBinary", Some("min")) => Some("min"),
        ("TermBinary", Some("atan2")) => Some("atan2"),
        ("TermBinary", Some("rem")) => Some("rem"),
        ("TermBinary", Some("nextafter")) => Some("nextafter"),
        ("TermBinary", Some("pow")) => Some("pow"),
        ("TermBinary", Some("and")) => Some("and"),
        ("TermBinary", Some("or")) => Some("or"),
        ("TermBinary", Some("xor")) => Some("xor"),
        ("TermCompare", Some("lt")) => Some("lt"),
        ("TermCompare", Some("le")) => Some("le"),
        ("TermCompare", Some("eq")) => Some("eq"),
        ("TermCompare", Some("ne")) => Some("ne"),
        ("TermCompare", Some("ge")) => Some("ge"),
        ("TermCompare", Some("gt")) => Some("gt"),
        ("TermUnary", Some("sign")) => Some("sign"),
        ("TermUnary", Some("integer_pow")) => Some("integer_pow"),
        ("TermUnary", Some("square")) => Some("square"),
        ("TermUnary", Some("erf_inv")) => Some("erf_inv"),
        ("TermUnary", Some("is_finite")) => Some("is_finite"),
        ("TermUnary", Some("optimization_barrier")) => Some("optimization_barrier"),
        ("TermUnary", Some("bitcast_convert_type")) => Some("bitcast_convert_type"),
        ("TermUnary", Some("neg")) => Some("neg"),
        ("TermUnary", Some("abs")) => Some("abs"),
        ("TermUnary", Some("exp")) => Some("exp"),
        ("TermUnary", Some("exp2")) => Some("exp2"),
        ("TermUnary", Some("log")) => Some("log"),
        ("TermUnary", Some("log2")) => Some("log2"),
        ("TermUnary", Some("log1p")) => Some("log1p"),
        ("TermUnary", Some("expm1")) => Some("expm1"),
        ("TermUnary", Some("sqrt")) => Some("sqrt"),
        ("TermUnary", Some("rsqrt")) => Some("rsqrt"),
        ("TermUnary", Some("tanh")) => Some("tanh"),
        ("TermUnary", Some("logistic")) => Some("logistic"),
        ("TermUnary", Some("sin")) => Some("sin"),
        ("TermUnary", Some("cos")) => Some("cos"),
        ("TermUnary", Some("erf")) => Some("erf"),
        ("TermUnary", Some("floor")) => Some("floor"),
        ("TermUnary", Some("ceil")) => Some("ceil"),
        ("TermUnary", Some("round")) => Some("round"),
        ("TermUnary", Some("not")) => Some("not"),
        ("TermShaped", Some("broadcast_in_dim")) => Some("broadcast_in_dim"),
        ("TermShaped", Some("reshape")) => Some("reshape"),
        ("TermShaped", Some("transpose")) => Some("transpose"),
        ("TermShaped", Some("squeeze")) => Some("squeeze"),
        ("TermReduce", Some("sum")) => Some("reduce_sum"),
        ("TermReduce", Some("max")) => Some("reduce_max"),
        ("TermReduce", Some("min")) => Some("reduce_min"),
        ("TermConvert", None) => Some("convert_element_type"),
        ("TermSelect", None) => Some("select_n"),
        ("TermClamp", None) => Some("clamp"),
        ("TermDot", None) => Some("dot_general"),
        _ => None,
    }
}

/// Condition (premise) in a rule body.
#[derive(Debug, Clone, PartialEq)]
pub enum Fact {
    /// Equality `(= lhs rhs)`.
    Eq(Expr, Expr),
    /// Predicate / relation / comparison fact (e.g. `(plain p)`, `(<= a b)`).
    Expr(Expr),
}

impl Fact {
    pub fn eq(lhs: Expr, rhs: Expr) -> Self {
        Self::Eq(lhs, rhs)
    }

    pub fn expr(e: Expr) -> Self {
        Self::Expr(e)
    }
}

/// Action in a rule head.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// `(union lhs rhs)`
    Union(Expr, Expr),
    /// `(set (func args...) rhs)`
    Set {
        func: String,
        args: Vec<Expr>,
        rhs: Expr,
    },
    /// Bare expression / relation insertion `(rel args...)`
    Expr(Expr),
}

impl Action {
    pub fn union(lhs: Expr, rhs: Expr) -> Self {
        Self::Union(lhs, rhs)
    }

    pub fn set(func: &str, args: Vec<Expr>, rhs: Expr) -> Self {
        Self::Set {
            func: func.to_owned(),
            args,
            rhs,
        }
    }

    pub fn expr(e: Expr) -> Self {
        Self::Expr(e)
    }
}

/// One typed rule inside a ruleset.
#[derive(Debug, Clone, PartialEq)]
pub enum RuleSpec {
    Rewrite {
        lhs: Expr,
        rhs: Expr,
        when: Vec<Fact>,
    },
    BiRewrite {
        lhs: Expr,
        rhs: Expr,
        when: Vec<Fact>,
    },
    Rule {
        facts: Vec<Fact>,
        actions: Vec<Action>,
    },
}

/// Window head pattern derived mechanically from a rule's left side:
/// `(root_symbol, sorted_required_operand_counts)`.
pub type HeadPattern = (&'static str, Vec<(&'static str, usize)>);

impl RuleSpec {
    pub fn rewrite(lhs: Expr, rhs: Expr, when: Vec<Fact>) -> Self {
        Self::Rewrite { lhs, rhs, when }
    }

    pub fn birewrite(lhs: Expr, rhs: Expr, when: Vec<Fact>) -> Self {
        Self::BiRewrite { lhs, rhs, when }
    }

    pub fn rule(facts: Vec<Fact>, actions: Vec<Action>) -> Self {
        Self::Rule { facts, actions }
    }

    /// Extracts the rule's matched left-hand side expression (matching `rules._left_side`).
    pub fn left_side(&self) -> Option<&Expr> {
        match self {
            Self::Rewrite { lhs, .. } | Self::BiRewrite { lhs, .. } => Some(lhs),
            Self::Rule { facts, actions } => {
                let target = actions.iter().find_map(|a| match a {
                    Action::Union(lhs, _) => Some(lhs),
                    _ => None,
                })?;
                if matches!(target, Expr::Call { .. }) {
                    return Some(target);
                }
                for fact in facts {
                    if let Fact::Eq(l, r) = fact {
                        if l == target {
                            return Some(r);
                        }
                        if r == target {
                            return Some(l);
                        }
                    }
                }
                None
            }
        }
    }

    /// Mechanically derives the window-opening head pattern `(root_op, required_operand_multiset)`.
    pub fn head_pattern(&self) -> Option<HeadPattern> {
        let lhs = self.left_side()?;
        let root = lhs.spoken_symbol()?;
        let Expr::Call { args, .. } = lhs else {
            return None;
        };
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for arg in args {
            if let Some(sym) = arg.spoken_symbol() {
                *counts.entry(sym).or_insert(0) += 1;
            }
        }
        Some((root, counts.into_iter().collect()))
    }

    /// Deepest nesting depth of language operations in this rule's LHS (`rules._depth`).
    pub fn lhs_depth(&self) -> usize {
        fn expr_depth(expr: &Expr) -> usize {
            match expr {
                Expr::Call { op, args } if op.starts_with("Term") && op != "TermLeaf" && op != "TermLiteral" => {
                    1 + args.iter().map(expr_depth).max().unwrap_or(0)
                }
                _ => 0,
            }
        }
        self.left_side().map_or(0, expr_depth)
    }
}

/// Named group of related rules sharing one mathematical rewrite law.
#[derive(Debug, Clone)]
pub struct RuleFamilySpec {
    pub name: &'static str,
    pub rules: Vec<RuleSpec>,
}

/// Complete registered rule set metadata + typed rules.
#[derive(Debug, Clone)]
pub struct RulesetSpec {
    pub name: &'static str,
    /// Egglog ruleset identifier (no spaces).
    pub egglog_id: &'static str,
    pub rounding: RoundingClass,
    pub dev: bool,
    pub aid: bool,
    pub families: Vec<RuleFamilySpec>,
}

impl RulesetSpec {
    /// Collects all unique head patterns across all rules in this ruleset.
    pub fn head_patterns(&self) -> BTreeMap<&'static str, Vec<Vec<(&'static str, usize)>>> {
        let mut out: BTreeMap<&'static str, Vec<Vec<(&'static str, usize)>>> = BTreeMap::new();
        for family in &self.families {
            for rule in &family.rules {
                if let Some((root, pattern)) = rule.head_pattern() {
                    let entry = out.entry(root).or_default();
                    if !entry.contains(&pattern) {
                        entry.push(pattern);
                    }
                }
            }
        }
        for patterns in out.values_mut() {
            patterns.sort();
        }
        out
    }

    /// Deepest LHS operation depth across all rules in this ruleset (`rules._DEPTHS`).
    pub fn max_lhs_depth(&self) -> usize {
        self.families
            .iter()
            .flat_map(|f| f.rules.iter())
            .map(RuleSpec::lhs_depth)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Root primitives headed by any rule in this ruleset (`rules._ROOTS`).
    pub fn root_primitives(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = self
            .families
            .iter()
            .flat_map(|f| f.rules.iter())
            .filter_map(|r| r.head_pattern().map(|(root, _)| root))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Output of compiling a runtime-registered ruleset through the exact same `RuleSpec` pipeline as
/// built-in rulesets (zero duplicate Python rule compiler or head-pattern indexer).
#[derive(Debug, Clone)]
pub struct CompiledRuntimeRuleset {
    pub head_patterns: BTreeMap<&'static str, Vec<Vec<(&'static str, usize)>>>,
    pub root_primitives: Vec<&'static str>,
    pub max_lhs_depth: usize,
    pub headless_rule_indices: Vec<usize>,
}

/// Compiles runtime-declared `RuleSpec` rules through the single canonical `ast.rs` pipeline:
/// derives window-opening head patterns, root primitives, max LHS depth, and reports any headless
/// rules (`rules.register`).
pub fn compile_runtime_ruleset(rules: &[RuleSpec]) -> CompiledRuntimeRuleset {
    let mut head_patterns: BTreeMap<&'static str, Vec<Vec<(&'static str, usize)>>> =
        BTreeMap::new();
    let mut root_primitives: Vec<&'static str> = Vec::new();
    let mut max_lhs_depth: usize = 1;
    let mut headless_rule_indices = Vec::new();

    for (idx, rule) in rules.iter().enumerate() {
        max_lhs_depth = max_lhs_depth.max(rule.lhs_depth());
        if let Some((root, pattern)) = rule.head_pattern() {
            root_primitives.push(root);
            let entry = head_patterns.entry(root).or_default();
            if !entry.contains(&pattern) {
                entry.push(pattern);
            }
        } else {
            headless_rule_indices.push(idx);
        }
    }
    for patterns in head_patterns.values_mut() {
        patterns.sort();
    }
    root_primitives.sort_unstable();
    root_primitives.dedup();

    CompiledRuntimeRuleset {
        head_patterns,
        root_primitives,
        max_lhs_depth,
        headless_rule_indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_pattern_derives_distributivity_and_dot_factoring() {
        let a = Expr::var("a");
        let x = Expr::var("x");
        let y = Expr::var("y");
        let t = Expr::var("t");
        let m = Expr::var("multiplied");
        let add = Expr::var("added");
        let lhs = a
            .clone()
            .term_binary(Expr::str_lit("mul"), x.clone(), m.clone())
            .term_binary(
                Expr::str_lit("add"),
                a.clone()
                    .term_binary(Expr::str_lit("mul"), y.clone(), m.clone()),
                add.clone(),
            );
        let r = RuleSpec::rule(
            vec![Fact::eq(t.clone(), lhs)],
            vec![Action::union(
                t,
                a.term_binary(Expr::str_lit("mul"), x.term_binary(Expr::str_lit("add"), y, add), m),
            )],
        );
        assert_eq!(r.head_pattern(), Some(("add", vec![("mul", 2)])));
    }
}
