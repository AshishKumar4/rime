//! Single-source-of-truth Rust rule definitions for Rime's e-graph optimizer (`Term` language).
//!
//! Declares the `Term` datatype, all fact functions/relations, every registered rewrite ruleset
//! (`facts`, `identities`, `contracted`, `stable`, `linear`, `reuse`, `joined`,
//! `undifferentiated extrema`), and the carried-state split rulesets (`carrying`, `carried`) once
//! in typed Rust AST (`crate::ast`), deriving both `egglog` programs and mechanical window head
//! patterns (`HeadRegistry`) from the exact same definitions.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleFamilySpec, RuleSpec, RulesetSpec};

/// Contracted FMA binary operator names matching `dew.algebra.rules.CONTRACTED`.
pub const CONTRACTED_MUL: &str = "fmul";
pub const CONTRACTED_ADD: &str = "fadd";
pub const CONTRACTED_SUB: &str = "fsub";

/// Maps a contracted FMA operator name back to its underlying arithmetic symbol (`rules.BOUND_AS`).
pub fn bound_as(op_name: &str) -> &str {
    match op_name {
        CONTRACTED_MUL => "mul",
        CONTRACTED_ADD => "add",
        CONTRACTED_SUB => "sub",
        other => other,
    }
}

fn shape_of(t: Expr) -> Expr {
    Expr::call("shape", vec![t])
}

fn dtype_of(t: Expr) -> Expr {
    Expr::call("dtype", vec![t])
}

fn param_dtype_of(p: Expr) -> Expr {
    Expr::call("param_dtype", vec![p])
}

fn same_dtype(p: Expr) -> Fact {
    Fact::expr(Expr::call("same_dtype", vec![p]))
}

fn along(p: Expr, axis: Expr) -> Fact {
    Fact::expr(Expr::call("along", vec![p, axis]))
}

fn matrix_product(p: Expr) -> Expr {
    Expr::call("matrix_product", vec![p])
}

fn matrix(t: Expr) -> Expr {
    Expr::call("matrix", vec![t])
}

fn lifted(extent: Expr, axis: Expr) -> Expr {
    Expr::call("lifted", vec![extent, axis])
}

fn plain(p: Expr) -> Fact {
    Fact::expr(Expr::call("plain", vec![p]))
}

fn stock(name: &str) -> Expr {
    Expr::call("stock", vec![Expr::str_lit(name)])
}

fn unit(t: Expr) -> Fact {
    Fact::expr(Expr::call("unit", vec![t]))
}

fn normal_scale(t: Expr) -> Fact {
    Fact::expr(Expr::call("normal_scale", vec![t]))
}

fn counting_sum(t: Expr) -> Fact {
    Fact::expr(Expr::call("counting_sum", vec![t]))
}

fn log2_bound(t: Expr) -> Expr {
    Expr::call("log2_bound", vec![t])
}

fn log2_floor(t: Expr) -> Expr {
    Expr::call("log2_floor", vec![t])
}

fn positive(t: Expr) -> Fact {
    Fact::expr(Expr::call("positive", vec![t]))
}

fn least() -> Expr {
    Expr::call("least", vec![])
}

fn narrowed(t: Expr) -> Expr {
    Expr::call("narrowed", vec![t])
}

fn reach() -> Expr {
    Expr::call("reach", vec![])
}

fn log2_of(size: Expr) -> Expr {
    Expr::call("log2_of", vec![size])
}

fn mode_power(p: Expr) -> Expr {
    Expr::call("mode_power", vec![p])
}

fn contracted_length(t: Expr) -> Expr {
    Expr::call("contracted_length", vec![t])
}

fn sum_length(t: Expr) -> Expr {
    Expr::call("sum_length", vec![t])
}

fn reads_of(t: Expr) -> Expr {
    Expr::call("reads", vec![t])
}

fn plain_of(p: Expr) -> Expr {
    Expr::call("plain_of", vec![p])
}

fn swap_of(p: Expr) -> Expr {
    Expr::call("swap_of", vec![p])
}

fn magnitude(term: Expr, name: &str) -> (Vec<Fact>, Expr) {
    let power = Expr::var(&format!("{name}_log2"));
    (vec![Fact::eq(power.clone(), log2_bound(term))], power)
}

fn dominated(power: Expr, name: &str) -> Vec<Fact> {
    let reached = Expr::var(&format!("{name}_reach"));
    vec![
        Fact::eq(reached.clone(), reach()),
        Fact::expr(Expr::le_i64(power, reached)),
    ]
}

fn made(term: Expr, power: Expr) -> Action {
    Action::set("log2_bound", vec![term], power)
}

fn summed_magnitude(left: (Vec<Fact>, Expr), right: (Vec<Fact>, Expr)) -> (Vec<Fact>, Expr) {
    let mut facts = left.0;
    facts.extend(right.0);
    let power = Expr::add_i64(Expr::max_i64(left.1, right.1), Expr::int(1));
    (facts, power)
}

fn product_magnitude(
    left: (Vec<Fact>, Expr),
    right: (Vec<Fact>, Expr),
    length: Expr,
) -> (Vec<Fact>, Expr) {
    let mut facts = left.0;
    facts.extend(right.0);
    let power = Expr::add_i64(Expr::add_i64(left.1, right.1), length);
    (facts, power)
}

/// Shared factoring law (`rules.shared_factored`):
/// `x @ shared (+|-) y @ shared -> (x (+|-) y) @ shared` (right) or `shared @ (x (+|-) y)` (left).
#[allow(clippy::too_many_arguments)]
fn shared_factored(
    t: Expr,
    x: Expr,
    y: Expr,
    shared: Expr,
    params: Expr,
    summed: Expr,
    combined: &str,
    right_side: bool,
    length_facts: Vec<Fact>,
    length_var: Expr,
) -> (Vec<Fact>, Vec<Action>) {
    let product = |operand: Expr| {
        if right_side {
            operand.term_dot(shared.clone(), params.clone())
        } else {
            shared.clone().term_dot(operand, params.clone())
        }
    };
    let (sum_facts, power) = summed_magnitude(magnitude(x.clone(), "x"), magnitude(y.clone(), "y"));
    let new_sum = x
        .clone()
        .term_binary(Expr::str_lit(combined), y.clone(), summed.clone());
    let (prod_facts, contracted) = product_magnitude(
        (vec![], power.clone()),
        magnitude(shared.clone(), "shared"),
        length_var,
    );

    let mut facts = vec![
        Fact::eq(
            t.clone(),
            product(x.clone()).term_binary(Expr::str_lit(combined), product(y.clone()), summed),
        ),
        Fact::eq(shape_of(x), shape_of(y)),
    ];
    facts.extend(sum_facts);
    facts.extend(dominated(power.clone(), "new"));
    facts.extend(length_facts);
    facts.extend(prod_facts);
    facts.extend(dominated(contracted, "factored"));

    let actions = vec![
        Action::union(t, product(new_sum.clone())),
        made(new_sum, power),
    ];
    (facts, actions)
}

/// Shape, matrix-rank, and dtype propagation ruleset (`rules.FACTS`).
pub fn facts_ruleset() -> RulesetSpec {
    let term = Expr::var("term");
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let shaped = Expr::var("shaped");
    let axes = Expr::var("axes");
    let left = Expr::var("left");
    let right = Expr::var("right");
    let name = Expr::var("name");
    let dt = Expr::var("dt");
    let params = Expr::var("params");
    let kept = Expr::var("kept");
    let scalar = Expr::vec_empty();

    let rules = vec![
        // Shape propagation
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_binary(name.clone(), y.clone(), params.clone())),
                Fact::eq(shaped.clone(), shape_of(x.clone())),
                Fact::eq(shape_of(y.clone()), shaped.clone()),
            ],
            vec![Action::set("shape", vec![term.clone()], shaped.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_binary(name.clone(), y.clone(), params.clone())),
                Fact::eq(shaped.clone(), shape_of(x.clone())),
                Fact::eq(shape_of(y.clone()), scalar.clone()),
            ],
            vec![Action::set("shape", vec![term.clone()], shaped.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_binary(name.clone(), y.clone(), params.clone())),
                Fact::eq(shape_of(x.clone()), scalar),
                Fact::eq(shaped.clone(), shape_of(y.clone())),
            ],
            vec![Action::set("shape", vec![term.clone()], shaped.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_unary(name.clone(), params.clone())),
                Fact::eq(shaped.clone(), shape_of(x.clone())),
            ],
            vec![Action::set("shape", vec![term.clone()], shaped.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_convert(params.clone())),
                Fact::eq(shaped.clone(), shape_of(x.clone())),
            ],
            vec![Action::set("shape", vec![term.clone()], shaped.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_reduce(name.clone(), axes.clone(), params.clone())),
                Fact::eq(shaped.clone(), shape_of(x.clone())),
                Fact::eq(Expr::vec_len(axes.clone()), Expr::int(1)),
            ],
            vec![Action::set(
                "shape",
                vec![term.clone()],
                Expr::vec_remove(shaped.clone(), Expr::vec_get(axes.clone(), Expr::int(0))),
            )],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_shaped(Expr::str_lit("transpose"), params.clone())),
                Fact::eq(left.clone(), shape_of(x.clone())),
                Fact::eq(Expr::vec_len(left.clone()), Expr::int(2)),
            ],
            vec![Action::set(
                "shape",
                vec![term.clone()],
                Expr::vec_of(vec![
                    Expr::vec_get(left.clone(), Expr::int(1)),
                    Expr::vec_get(left.clone(), Expr::int(0)),
                ]),
            )],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_dot(y.clone(), params.clone())),
                Fact::eq(kept.clone(), matrix_product(params.clone())),
                Fact::eq(left.clone(), shape_of(x.clone())),
                Fact::eq(right.clone(), shape_of(y.clone())),
                Fact::eq(Expr::vec_len(left.clone()), Expr::int(2)),
                Fact::eq(Expr::vec_len(right.clone()), Expr::int(2)),
            ],
            vec![Action::set(
                "shape",
                vec![term.clone()],
                Expr::vec_of(vec![
                    Expr::vec_get(left, Expr::int(0)),
                    Expr::vec_get(right, kept),
                ]),
            )],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(shaped.clone(), shape_of(term.clone())),
                Fact::eq(Expr::vec_len(shaped), Expr::int(2)),
            ],
            vec![Action::expr(matrix(term.clone()))],
        ),
        // Dtype propagation
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_binary(name.clone(), y.clone(), params.clone())),
                same_dtype(params.clone()),
                Fact::eq(dt.clone(), dtype_of(x.clone())),
                Fact::eq(dtype_of(y.clone()), dt.clone()),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_binary(name.clone(), y.clone(), params.clone())),
                Fact::eq(dt.clone(), param_dtype_of(params.clone())),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![Fact::eq(
                term.clone(),
                x.clone().term_compare(name.clone(), y.clone(), params.clone()),
            )],
            vec![Action::set("dtype", vec![term.clone()], Expr::str_lit("bool"))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_unary(name.clone(), params.clone())),
                same_dtype(params.clone()),
                Fact::eq(dt.clone(), dtype_of(x.clone())),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_unary(name.clone(), params.clone())),
                Fact::eq(dt.clone(), param_dtype_of(params.clone())),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_convert(params.clone())),
                Fact::eq(dt.clone(), param_dtype_of(params.clone())),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_shaped(name.clone(), params.clone())),
                Fact::eq(dt.clone(), dtype_of(x.clone())),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_reduce(name, axes, params.clone())),
                Fact::eq(dt.clone(), dtype_of(x.clone())),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), x.clone().term_dot(y.clone(), params.clone())),
                Fact::eq(dt.clone(), param_dtype_of(params)),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), z.clone().term_select(x.clone(), y.clone())),
                Fact::eq(dt.clone(), dtype_of(x.clone())),
                Fact::eq(dtype_of(y), dt.clone()),
            ],
            vec![Action::set("dtype", vec![term.clone()], dt.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(term.clone(), z.term_clamp(x.clone(), Expr::var("u"))),
                Fact::eq(dt.clone(), dtype_of(x)),
            ],
            vec![Action::set("dtype", vec![term], dt)],
        ),
    ];

    RulesetSpec {
        name: "facts",
        egglog_id: "rs_facts",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "shape and dtype propagation",
            rules,
        }],
    }
}

/// Exact identities aid ruleset (`identities`).
pub fn identities_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let one = Expr::var("one");
    let params = Expr::var("params");
    let wide = Expr::var("wide");
    let narrow = Expr::var("narrow");

    RulesetSpec {
        name: "identities",
        egglog_id: "rs_identities",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![
            RuleFamilySpec {
                name: "addition's commutativity",
                rules: vec![RuleSpec::birewrite(
                    x.clone().term_binary(Expr::str_lit("add"), y.clone(), params.clone()),
                    y.clone().term_binary(Expr::str_lit("add"), x.clone(), params.clone()),
                    vec![],
                )],
            },
            RuleFamilySpec {
                name: "multiplication's commutativity",
                rules: vec![RuleSpec::birewrite(
                    x.clone().term_binary(Expr::str_lit("mul"), y.clone(), params.clone()),
                    y.clone().term_binary(Expr::str_lit("mul"), x.clone(), params.clone()),
                    vec![],
                )],
            },
            RuleFamilySpec {
                name: "a product by one",
                rules: vec![
                    RuleSpec::rule(
                        vec![
                            Fact::eq(
                                y.clone(),
                                x.clone().term_binary(Expr::str_lit("mul"), one.clone(), params.clone()),
                            ),
                            unit(one.clone()),
                            plain(params.clone()),
                            Fact::eq(shape_of(y.clone()), shape_of(x.clone())),
                        ],
                        vec![Action::union(y.clone(), x.clone())],
                    ),
                    RuleSpec::rule(
                        vec![
                            Fact::eq(
                                y.clone(),
                                x.clone().term_binary(
                                    Expr::str_lit("mul"),
                                    one.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), wide.clone()),
                                    params.clone(),
                                ),
                            ),
                            unit(one),
                            plain(params.clone()),
                            Fact::eq(shape_of(y.clone()), shape_of(x.clone())),
                        ],
                        vec![Action::union(y.clone(), x.clone())],
                    ),
                ],
            },
            RuleFamilySpec {
                name: "two float32 negations",
                rules: vec![RuleSpec::rule(
                    vec![
                        Fact::eq(
                            y.clone(),
                            x.clone()
                                .term_unary(Expr::str_lit("neg"), params.clone())
                                .term_unary(Expr::str_lit("neg"), params),
                        ),
                        Fact::eq(dtype_of(x.clone()), Expr::str_lit("float32")),
                    ],
                    vec![Action::union(y.clone(), x.clone())],
                )],
            },
            RuleFamilySpec {
                name: "an exact widening round trip",
                rules: vec![RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), x.clone().term_convert(wide).term_convert(narrow)),
                        Fact::expr(Expr::call("exact_roundtrip", vec![y.clone(), x.clone()])),
                    ],
                    vec![Action::union(y, x)],
                )],
            },
        ],
    }
}

/// FMA contraction aid ruleset (`contracted`).
pub fn contracted_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let multiplied = Expr::var("multiplied");
    let added = Expr::var("added");
    let fused = x
        .clone()
        .term_binary(Expr::str_lit(CONTRACTED_MUL), y.clone(), multiplied.clone());

    RulesetSpec {
        name: "contracted",
        egglog_id: "rs_contracted",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![
            RuleFamilySpec {
                name: "a multiply an add reads",
                rules: vec![
                    RuleSpec::rewrite(
                        x.clone()
                            .term_binary(Expr::str_lit("mul"), y.clone(), multiplied.clone())
                            .term_binary(Expr::str_lit("add"), z.clone(), added.clone()),
                        fused
                            .clone()
                            .term_binary(Expr::str_lit(CONTRACTED_ADD), z.clone(), added.clone()),
                        vec![],
                    ),
                    RuleSpec::rewrite(
                        z.clone().term_binary(
                            Expr::str_lit("add"),
                            x.clone()
                                .term_binary(Expr::str_lit("mul"), y.clone(), multiplied.clone()),
                            added.clone(),
                        ),
                        fused
                            .clone()
                            .term_binary(Expr::str_lit(CONTRACTED_ADD), z.clone(), added.clone()),
                        vec![],
                    ),
                ],
            },
            RuleFamilySpec {
                name: "a multiply a subtract reads",
                rules: vec![RuleSpec::rewrite(
                    x.term_binary(Expr::str_lit("mul"), y, multiplied)
                        .term_binary(Expr::str_lit("sub"), z.clone(), added.clone()),
                    fused.term_binary(Expr::str_lit(CONTRACTED_SUB), z, added),
                    vec![],
                )],
            },
        ],
    }
}

/// Bounded dev-time numerical stability ruleset (`stable`).
pub fn stable_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let m = Expr::var("m");
    let t = Expr::var("t");
    let one = Expr::var("one");
    let subbed = Expr::var("subbed");
    let added = Expr::var("added");
    let logged = Expr::var("logged");
    let exped = Expr::var("exped");
    let divided = Expr::var("divided");
    let plus_one = Expr::var("plus_one");
    let minus_one = Expr::var("minus_one");
    let negated = Expr::var("negated");

    let mut families = vec![
        RuleFamilySpec {
            name: "a sum's logarithm out of the exponent",
            rules: vec![RuleSpec::rewrite(
                x.clone()
                    .term_binary(
                        Expr::str_lit("sub"),
                        m.clone().term_binary(
                            Expr::str_lit("add"),
                            t.clone().term_unary(Expr::str_lit("log"), logged.clone()),
                            added.clone(),
                        ),
                        subbed.clone(),
                    )
                    .term_unary(Expr::str_lit("exp"), exped.clone()),
                x.clone()
                    .term_binary(Expr::str_lit("sub"), m.clone(), subbed.clone())
                    .term_unary(Expr::str_lit("exp"), exped.clone())
                    .term_binary(Expr::str_lit("div"), t.clone(), divided.clone()),
                vec![
                    Fact::eq(shape_of(m), shape_of(x.clone())),
                    Fact::eq(shape_of(t.clone()), shape_of(x.clone())),
                    plain(subbed.clone()),
                    plain(added.clone()),
                    Fact::eq(divided, stock("div")),
                ],
            )],
        },
        RuleFamilySpec {
            name: "the logarithm of one more",
            rules: vec![
                RuleSpec::rewrite(
                    one.clone()
                        .term_binary(Expr::str_lit("add"), x.clone(), added.clone())
                        .term_unary(Expr::str_lit("log"), logged.clone()),
                    x.clone().term_unary(Expr::str_lit("log1p"), plus_one.clone()),
                    vec![
                        unit(one.clone()),
                        plain(added.clone()),
                        Fact::eq(plus_one.clone(), stock("log1p")),
                    ],
                ),
                RuleSpec::rewrite(
                    x.clone()
                        .term_binary(Expr::str_lit("add"), one.clone(), added.clone())
                        .term_unary(Expr::str_lit("log"), logged.clone()),
                    x.clone().term_unary(Expr::str_lit("log1p"), plus_one),
                    vec![
                        unit(one.clone()),
                        plain(added.clone()),
                        Fact::eq(Expr::var("plus_one"), stock("log1p")),
                    ],
                ),
            ],
        },
        RuleFamilySpec {
            name: "the logistic's complement",
            rules: vec![RuleSpec::rewrite(
                one.clone().term_binary(
                    Expr::str_lit("sub"),
                    x.clone().term_unary(Expr::str_lit("logistic"), logged.clone()),
                    subbed.clone(),
                ),
                x.clone()
                    .term_unary(Expr::str_lit("neg"), negated.clone())
                    .term_unary(Expr::str_lit("logistic"), logged.clone()),
                vec![
                    unit(one.clone()),
                    plain(subbed.clone()),
                    Fact::eq(negated, stock("neg")),
                ],
            )],
        },
        RuleFamilySpec {
            name: "one less than the exponential",
            rules: vec![RuleSpec::rewrite(
                x.clone()
                    .term_unary(Expr::str_lit("exp"), exped.clone())
                    .term_binary(Expr::str_lit("sub"), one.clone(), subbed.clone()),
                x.clone().term_unary(Expr::str_lit("expm1"), minus_one.clone()),
                vec![unit(one), plain(subbed), Fact::eq(minus_one, stock("expm1"))],
            )],
        },
    ];

    // _log_space
    let a = Expr::var("a");
    let b = Expr::var("b");
    let other_e = Expr::var("other");
    let joined = Expr::var("joined");
    let written_p = Expr::var("written");
    families.push(RuleFamilySpec {
        name: "a logarithm of an exponential",
        rules: vec![RuleSpec::rewrite(
            a.clone()
                .term_unary(Expr::str_lit("exp"), exped.clone())
                .term_unary(Expr::str_lit("log"), logged.clone()),
            a.clone(),
            vec![],
        )],
    });
    for (fname, between, made_op) in [
        ("a logarithm of a quotient of exponentials", "div", "sub"),
        ("a logarithm of a product of exponentials", "mul", "add"),
    ] {
        families.push(RuleFamilySpec {
            name: fname,
            rules: vec![RuleSpec::rewrite(
                a.clone()
                    .term_unary(Expr::str_lit("exp"), exped.clone())
                    .term_binary(
                        Expr::str_lit(between),
                        b.clone().term_unary(Expr::str_lit("exp"), other_e.clone()),
                        joined.clone(),
                    )
                    .term_unary(Expr::str_lit("log"), logged.clone()),
                a.clone()
                    .term_binary(Expr::str_lit(made_op), b.clone(), written_p.clone()),
                vec![
                    plain(joined.clone()),
                    Fact::eq(shape_of(a.clone()), shape_of(b.clone())),
                    Fact::eq(written_p.clone(), stock(made_op)),
                ],
            )],
        });
    }

    // _cancelled
    let other_a = Expr::var("other");
    let subbed_c = Expr::var("subbed");
    families.push(RuleFamilySpec {
        name: "a difference of sums sharing a term",
        rules: vec![RuleSpec::rewrite(
            x.clone()
                .term_binary(Expr::str_lit("add"), y.clone(), added.clone())
                .term_binary(
                    Expr::str_lit("sub"),
                    x.clone().term_binary(Expr::str_lit("add"), z.clone(), other_a.clone()),
                    subbed_c.clone(),
                ),
            y.clone().term_binary(Expr::str_lit("sub"), z.clone(), subbed_c.clone()),
            vec![
                plain(added.clone()),
                plain(other_a),
                plain(subbed_c.clone()),
                Fact::eq(shape_of(x.clone()), shape_of(y.clone())),
                Fact::eq(shape_of(x.clone()), shape_of(z.clone())),
            ],
        )],
    });
    families.push(RuleFamilySpec {
        name: "a sum less its own term",
        rules: vec![RuleSpec::rewrite(
            x.clone()
                .term_binary(Expr::str_lit("add"), y.clone(), added.clone())
                .term_binary(Expr::str_lit("sub"), x.clone(), subbed_c.clone()),
            y.clone(),
            vec![
                plain(added),
                plain(subbed_c),
                Fact::eq(shape_of(x.clone()), shape_of(y.clone())),
            ],
        )],
    });

    // _ranged
    let c = Expr::var("c");
    let multiplied = Expr::var("multiplied");
    let div_r = Expr::var("divided");
    families.push(RuleFamilySpec {
        name: "a product's quotient as a product of a quotient",
        rules: vec![RuleSpec::rewrite(
            a.clone()
                .term_binary(Expr::str_lit("mul"), b.clone(), multiplied.clone())
                .term_binary(Expr::str_lit("div"), c.clone(), div_r.clone()),
            a.clone().term_binary(
                Expr::str_lit("mul"),
                b.clone().term_binary(Expr::str_lit("div"), c.clone(), div_r.clone()),
                multiplied.clone(),
            ),
            vec![
                plain(multiplied.clone()),
                plain(div_r.clone()),
                Fact::eq(shape_of(a.clone()), shape_of(b.clone())),
                Fact::eq(shape_of(a.clone()), shape_of(c.clone())),
            ],
        )],
    });
    families.push(RuleFamilySpec {
        name: "a quotient by a product as two quotients",
        rules: vec![RuleSpec::rewrite(
            a.clone().term_binary(
                Expr::str_lit("div"),
                b.clone().term_binary(Expr::str_lit("mul"), c.clone(), multiplied.clone()),
                div_r.clone(),
            ),
            a.clone()
                .term_binary(Expr::str_lit("div"), b.clone(), div_r.clone())
                .term_binary(Expr::str_lit("div"), c.clone(), div_r.clone()),
            vec![
                plain(multiplied),
                plain(div_r),
                Fact::eq(shape_of(a.clone()), shape_of(b.clone())),
                Fact::eq(shape_of(a), shape_of(c.clone())),
            ],
        )],
    });

    // _moved_scales
    let s = Expr::var("s");
    let params = Expr::var("params");
    let laid = Expr::var("laid");
    let scaled = Expr::var("scaled");
    let spread = Expr::var("spread");
    let extent = Expr::var("extent");
    for (op, fname) in [
        ("mul", "a scale along a contraction moved to the other operand"),
        ("div", "a divisor along a contraction moved to the other operand"),
    ] {
        let mut moved = Vec::new();
        for on_left in [true, false] {
            let (src, dst, axis_idx) = if on_left {
                (x.clone(), y.clone(), 0i64)
            } else {
                (y.clone(), x.clone(), 1i64)
            };
            let before = src.term_binary(
                Expr::str_lit(op),
                s.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone()),
                scaled.clone(),
            );
            let after = dst.clone().term_binary(
                Expr::str_lit(op),
                s.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), spread.clone()),
                scaled.clone(),
            );
            let (written, made_term) = if on_left {
                (
                    before.term_dot(y.clone(), params.clone()),
                    x.clone().term_dot(after, params.clone()),
                )
            } else {
                (
                    x.clone().term_dot(before, params.clone()),
                    after.term_dot(y.clone(), params.clone()),
                )
            };
            moved.push(RuleSpec::rule(
                vec![
                    Fact::eq(t.clone(), written),
                    Fact::eq(matrix_product(params.clone()), Expr::int(1)),
                    plain(scaled.clone()),
                    Fact::expr(matrix(x.clone())),
                    Fact::expr(matrix(y.clone())),
                    along(laid.clone(), Expr::int(axis_idx)),
                    Fact::eq(extent.clone(), shape_of(dst)),
                    Fact::eq(spread.clone(), lifted(extent.clone(), Expr::int(axis_idx))),
                ],
                vec![
                    Action::union(t.clone(), made_term),
                    Action::set(
                        "shape",
                        vec![s
                            .clone()
                            .term_shaped(Expr::str_lit("broadcast_in_dim"), spread.clone())],
                        extent.clone(),
                    ),
                ],
            ));
        }
        families.push(RuleFamilySpec {
            name: fname,
            rules: moved,
        });
    }

    // _widened
    let axes = Expr::var("axes");
    let wide = Expr::var("wide");
    let back = Expr::var("back");
    families.push(RuleFamilySpec {
        name: "a narrow float's sum added in float32",
        rules: vec![RuleSpec::rewrite(
            x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), params.clone()),
            x.clone()
                .term_convert(wide.clone())
                .term_reduce(Expr::str_lit("sum"), axes, params)
                .term_convert(back.clone()),
            vec![
                Fact::eq(back, narrowed(x.clone())),
                Fact::eq(wide, stock("convert_float32")),
            ],
        )],
    });

    // _scalar_regrouped
    let inner = Expr::var("inner");
    let outer = Expr::var("outer");
    let groupings = [
        x.clone()
            .term_binary(Expr::str_lit("mul"), y.clone(), inner.clone())
            .term_binary(Expr::str_lit("mul"), c.clone(), outer.clone()),
        x.clone()
            .term_binary(Expr::str_lit("mul"), c.clone(), inner.clone())
            .term_binary(Expr::str_lit("mul"), y.clone(), outer.clone()),
        x.clone().term_binary(
            Expr::str_lit("mul"),
            y.clone().term_binary(Expr::str_lit("mul"), c.clone(), inner.clone()),
            outer.clone(),
        ),
    ];
    let intermediates = [
        x.clone().term_binary(Expr::str_lit("mul"), y.clone(), inner.clone()),
        x.clone().term_binary(Expr::str_lit("mul"), c.clone(), inner.clone()),
        y.clone().term_binary(Expr::str_lit("mul"), c.clone(), inner.clone()),
    ];
    let mut regrouped = Vec::new();
    for (at, written) in groupings.iter().enumerate() {
        let mut actions = Vec::new();
        for (other_idx, grouping) in groupings.iter().enumerate() {
            if other_idx != at {
                actions.push(Action::union(t.clone(), grouping.clone()));
            }
        }
        for inter in &intermediates {
            actions.push(Action::set("shape", vec![inter.clone()], extent.clone()));
        }
        regrouped.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), written.clone()),
                Fact::eq(shape_of(c.clone()), Expr::vec_empty()),
                Fact::eq(extent.clone(), shape_of(t.clone())),
                Fact::eq(shape_of(x.clone()), extent.clone()),
                Fact::eq(shape_of(y.clone()), extent.clone()),
                plain(inner.clone()),
                plain(outer.clone()),
            ],
            actions,
        ));
    }
    families.push(RuleFamilySpec {
        name: "a scalar factor regrouped within a product",
        rules: regrouped,
    });

    RulesetSpec {
        name: "stable",
        egglog_id: "rs_stable",
        rounding: RoundingClass::Bounded,
        dev: true,
        aid: false,
        families,
    }
}

/// Linear algebra + scale lifting ruleset (`linear`).
pub fn linear_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let a = Expr::var("a");
    let t = Expr::var("t");
    let axes = Expr::var("axes");
    let extent = Expr::var("extent");
    let laid = Expr::var("laid");
    let axis = Expr::var("axis");
    let added = Expr::var("added");
    let multiplied = Expr::var("multiplied");
    let summed = Expr::var("summed");

    // Distributivity
    let (sum_facts, power) = summed_magnitude(magnitude(x.clone(), "x"), magnitude(y.clone(), "y"));
    let new_sum = x.clone().term_binary(Expr::str_lit("add"), y.clone(), added.clone());
    let (prod_facts, factored) =
        product_magnitude(magnitude(a.clone(), "a"), (vec![], power.clone()), Expr::int(0));
    let mut dist_facts = vec![
        Fact::eq(
            t.clone(),
            a.clone()
                .term_binary(Expr::str_lit("mul"), x.clone(), multiplied.clone())
                .term_binary(
                    Expr::str_lit("add"),
                    a.clone().term_binary(Expr::str_lit("mul"), y.clone(), multiplied.clone()),
                    added.clone(),
                ),
        ),
        Fact::eq(shape_of(x.clone()), shape_of(y.clone())),
        plain(multiplied.clone()),
        plain(added.clone()),
    ];
    dist_facts.extend(sum_facts);
    dist_facts.extend(dominated(power.clone(), "new"));
    dist_facts.extend(prod_facts);
    dist_facts.extend(dominated(factored.clone(), "factored"));
    let factored_term = a
        .clone()
        .term_binary(Expr::str_lit("mul"), new_sum.clone(), multiplied.clone());

    let mut families = vec![RuleFamilySpec {
        name: "distributivity",
        rules: vec![RuleSpec::rule(
            dist_facts,
            vec![
                Action::union(t.clone(), factored_term.clone()),
                made(new_sum, power),
                made(factored_term, factored),
            ],
        )],
    }];

    // Shared left/right operand factored out of two contractions
    let shared_length = Expr::var("shared_length");
    for (right_side, fname, replaced) in [
        (
            false,
            "a shared left operand out of two products",
            a.clone().term_dot(x.clone(), multiplied.clone()),
        ),
        (
            true,
            "a shared right operand out of two products",
            x.clone().term_dot(a.clone(), multiplied.clone()),
        ),
    ] {
        let (mut conds, actions) = shared_factored(
            t.clone(),
            x.clone(),
            y.clone(),
            a.clone(),
            multiplied.clone(),
            added.clone(),
            "add",
            right_side,
            vec![Fact::eq(shared_length.clone(), contracted_length(replaced))],
            shared_length.clone(),
        );
        conds.push(plain(multiplied.clone()));
        conds.push(plain(added.clone()));
        families.push(RuleFamilySpec {
            name: fname,
            rules: vec![RuleSpec::rule(conds, actions)],
        });
    }

    // Row scalar out of a sum
    let (x_facts, x_pow) = magnitude(x.clone(), "x");
    let length = Expr::var("length");
    let sum_of = x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), summed.clone());
    let sum_pow = Expr::add_i64(x_pow, length.clone());
    let (a_facts, scaled_pow) =
        product_magnitude(magnitude(a.clone(), "a"), (vec![], sum_pow.clone()), Expr::int(0));
    let bcast_a = a.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
    let scaled_x = bcast_a.term_binary(Expr::str_lit("mul"), x.clone(), multiplied.clone());
    let mut row_facts = vec![
        Fact::eq(
            t.clone(),
            scaled_x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), summed),
        ),
        along(laid.clone(), axis.clone()),
        plain(multiplied.clone()),
        Fact::eq(axes, Expr::vec_of(vec![axis.clone()])),
        Fact::eq(shape_of(x.clone()), extent.clone()),
        Fact::eq(shape_of(scaled_x), extent.clone()),
        Fact::eq(length, log2_of(Expr::vec_get(extent, axis))),
    ];
    row_facts.extend(x_facts);
    row_facts.extend(dominated(sum_pow.clone(), "new"));
    row_facts.extend(a_facts);
    row_facts.extend(dominated(scaled_pow.clone(), "scaled"));
    let scaled_sum = a.term_binary(Expr::str_lit("mul"), sum_of.clone(), multiplied.clone());
    families.push(RuleFamilySpec {
        name: "a row scalar out of a sum",
        rules: vec![RuleSpec::rule(
            row_facts,
            vec![
                Action::union(t.clone(), scaled_sum.clone()),
                made(sum_of, sum_pow),
                made(scaled_sum, scaled_pow),
            ],
        )],
    });

    // _scale_lifts (row and column scale out of a matrix product)
    let s = Expr::var("s");
    let params = Expr::var("params");
    let product_extent = Expr::var("product_extent");
    let length2 = Expr::var("length2");
    let row_lift = Expr::var("row_lift");
    let column_lift = Expr::var("column_lift");
    let left = Expr::var("left");
    let contracted = vec![
        Fact::eq(left.clone(), shape_of(x.clone())),
        Fact::eq(
            length2.clone(),
            Expr::add_i64(log2_of(Expr::vec_get(left, Expr::int(1))), mode_power(params.clone())),
        ),
    ];
    let (prod_m_facts, prod_pow) =
        product_magnitude(magnitude(x.clone(), "x"), magnitude(y.clone(), "y"), length2);
    let product = x.clone().term_dot(y.clone(), params.clone());
    let (s_facts, s_pow) =
        product_magnitude(magnitude(s.clone(), "s"), (vec![], prod_pow.clone()), Expr::int(0));
    let mut lifted_by: [Vec<RuleSpec>; 2] = [Vec::new(), Vec::new()];
    for kept_axis in [1i64, 0i64] {
        let proof: Vec<Fact> = if kept_axis == 1 {
            vec![]
        } else {
            vec![
                Fact::expr(Expr::call("exact_int8_product", vec![t.clone()])),
                Fact::expr(Expr::call("int8_values", vec![x.clone()])),
                Fact::expr(Expr::call("int8_values", vec![y.clone()])),
                Fact::expr(Expr::call("dyadic_scale", vec![s.clone()])),
            ]
        };
        for (lift_axis, laid_axis, lift_var) in [
            (0usize, 1i64, row_lift.clone()),
            (1usize, 1 - kept_axis, column_lift.clone()),
        ] {
            let side = s.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
            let operand = if lift_axis == 0 { x.clone() } else { y.clone() };
            for scaled_operand in [
                operand.clone().term_binary(Expr::str_lit("mul"), side.clone(), multiplied.clone()),
                side.term_binary(Expr::str_lit("mul"), operand.clone(), multiplied.clone()),
            ] {
                let written = if lift_axis == 0 {
                    scaled_operand.clone().term_dot(y.clone(), params.clone())
                } else {
                    x.clone().term_dot(scaled_operand.clone(), params.clone())
                };
                let lifted_s = s
                    .clone()
                    .term_shaped(Expr::str_lit("broadcast_in_dim"), lift_var.clone());
                let mut conds = vec![
                    Fact::eq(t.clone(), written),
                    Fact::eq(matrix_product(params.clone()), Expr::int(kept_axis)),
                ];
                conds.extend(proof.clone());
                conds.extend([
                    plain(multiplied.clone()),
                    Fact::expr(matrix(x.clone())),
                    Fact::expr(matrix(y.clone())),
                    along(laid.clone(), Expr::int(laid_axis)),
                    Fact::eq(shape_of(scaled_operand), shape_of(operand.clone())),
                    Fact::eq(product_extent.clone(), shape_of(t.clone())),
                    Fact::eq(
                        lift_var.clone(),
                        lifted(product_extent.clone(), Expr::int(lift_axis as i64)),
                    ),
                ]);
                conds.extend(contracted.clone());
                conds.extend(prod_m_facts.clone());
                conds.extend(dominated(prod_pow.clone(), "new"));
                conds.extend(s_facts.clone());
                conds.extend(dominated(s_pow.clone(), "scaled"));
                lifted_by[lift_axis].push(RuleSpec::rule(
                    conds,
                    vec![
                        Action::union(
                            t.clone(),
                            lifted_s.clone().term_binary(
                                Expr::str_lit("mul"),
                                product.clone(),
                                multiplied.clone(),
                            ),
                        ),
                        Action::set("shape", vec![lifted_s], product_extent.clone()),
                        made(product.clone(), prod_pow.clone()),
                    ],
                ));
            }
        }
    }
    let [row_rules, col_rules] = lifted_by;
    families.push(RuleFamilySpec {
        name: "a row scale out of a product",
        rules: row_rules,
    });
    families.push(RuleFamilySpec {
        name: "a column scale out of a product",
        rules: col_rules,
    });

    RulesetSpec {
        name: "linear",
        egglog_id: "rs_linear",
        rounding: RoundingClass::Reorders,
        dev: false,
        aid: false,
        families,
    }
}

/// Guarded reciprocal & reciprocal-root reuse ruleset (`reuse`, dev-only).
pub fn reuse_ruleset() -> RulesetSpec {
    let a = Expr::var("a");
    let y = Expr::var("y");
    let v = Expr::var("v");
    let one = Expr::var("one");
    let t = Expr::var("t");
    let r = Expr::var("r");
    let extent = Expr::var("extent");
    let divided = Expr::var("divided");
    let inverted = Expr::var("inverted");
    let rooted = Expr::var("rooted");
    let reciprocal = Expr::var("reciprocal");
    let multiplied = Expr::var("multiplied");
    let laid = Expr::var("laid");
    let inv = Expr::var("inv");
    let floor = Expr::var("floor");
    let bound = Expr::var("bound");
    let held = Expr::var("held");
    let reached = Expr::var("reached");
    let lowest = Expr::var("lowest");

    let common = vec![
        Fact::eq(reached.clone(), reach()),
        Fact::eq(lowest.clone(), least()),
        Fact::eq(multiplied.clone(), stock("mul")),
        plain(divided.clone()),
        Fact::eq(shape_of(a.clone()), shape_of(t.clone())),
    ];
    let normal = vec![
        Fact::expr(Expr::le_i64(Expr::sub_i64(Expr::int(0), floor.clone()), reached.clone())),
        Fact::expr(Expr::le_i64(
            lowest,
            Expr::sub_i64(Expr::sub_i64(Expr::int(0), bound.clone()), Expr::int(1)),
        )),
    ];
    let divisor = vec![
        Fact::eq(floor.clone(), log2_floor(y.clone())),
        Fact::eq(bound.clone(), log2_bound(y.clone())),
    ];
    let held_forms = [
        vec![
            Fact::eq(
                r.clone(),
                one.clone().term_binary(Expr::str_lit("div"), y.clone(), inverted.clone()),
            ),
            unit(one),
            plain(inverted),
        ],
        vec![
            Fact::eq(inv.clone(), stock("reciprocal")),
            Fact::eq(
                r.clone(),
                y.clone().term_unary(Expr::str_lit("integer_pow"), inv.clone()),
            ),
        ],
    ];
    let r_laid = r.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
    let dividend_guards = [
        vec![
            Fact::eq(held.clone(), log2_bound(a.clone())),
            Fact::expr(Expr::le_i64(Expr::sub_i64(held.clone(), floor.clone()), reached.clone())),
        ],
        vec![Fact::expr(Expr::le_i64(Expr::int(0), floor.clone()))],
    ];

    let mut reciprocals = Vec::new();
    for observed in &held_forms {
        for guard in &dividend_guards {
            let mut c1 = vec![Fact::eq(
                t.clone(),
                a.clone().term_binary(Expr::str_lit("div"), y.clone(), divided.clone()),
            )];
            c1.extend(observed.clone());
            c1.push(Fact::eq(shape_of(r.clone()), shape_of(t.clone())));
            c1.extend(divisor.clone());
            c1.extend(common.clone());
            c1.extend(normal.clone());
            c1.extend(guard.clone());
            reciprocals.push(RuleSpec::rule(
                c1,
                vec![Action::union(
                    t.clone(),
                    a.clone().term_binary(Expr::str_lit("mul"), r.clone(), multiplied.clone()),
                )],
            ));

            let y_bcast = y.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
            let mut c2 = vec![Fact::eq(
                t.clone(),
                a.clone().term_binary(Expr::str_lit("div"), y_bcast.clone(), divided.clone()),
            )];
            c2.extend(observed.clone());
            c2.push(Fact::eq(shape_of(r.clone()), shape_of(y.clone())));
            c2.push(Fact::eq(extent.clone(), shape_of(y_bcast)));
            c2.extend(divisor.clone());
            c2.extend(common.clone());
            c2.extend(normal.clone());
            c2.extend(guard.clone());
            reciprocals.push(RuleSpec::rule(
                c2,
                vec![
                    Action::union(
                        t.clone(),
                        a.clone().term_binary(Expr::str_lit("mul"), r_laid.clone(), multiplied.clone()),
                    ),
                    Action::set("shape", vec![r_laid.clone()], extent.clone()),
                ],
            ));
        }
    }

    let inv_v = v.clone().term_unary(Expr::str_lit("integer_pow"), inv.clone());
    let inv_laid = inv_v.term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
    let mut hoisted = Vec::new();
    for guard in &dividend_guards {
        let v_bcast = v.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
        let mut c = vec![
            Fact::eq(
                t.clone(),
                a.clone().term_binary(Expr::str_lit("div"), v_bcast.clone(), divided.clone()),
            ),
            Fact::eq(inv.clone(), stock("reciprocal")),
            Fact::eq(extent.clone(), shape_of(v_bcast)),
            Fact::eq(floor.clone(), log2_floor(v.clone())),
            Fact::eq(bound.clone(), log2_bound(v.clone())),
        ];
        c.extend(common.clone());
        c.extend(normal.clone());
        c.extend(guard.clone());
        hoisted.push(RuleSpec::rule(
            c,
            vec![
                Action::union(
                    t.clone(),
                    a.clone().term_binary(Expr::str_lit("mul"), inv_laid.clone(), multiplied.clone()),
                ),
                Action::set("shape", vec![inv_laid.clone()], extent.clone()),
            ],
        ));
    }

    let rsq = v.clone().term_unary(Expr::str_lit("rsqrt"), reciprocal.clone());
    let rsq_laid = rsq.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
    let root_guards = [
        vec![
            Fact::eq(held.clone(), log2_bound(a.clone())),
            Fact::expr(Expr::le_i64(
                Expr::add_i64(
                    held,
                    Expr::max_i64(Expr::sub_i64(Expr::int(0), floor.clone()), Expr::int(0)),
                ),
                reached,
            )),
        ],
        vec![Fact::expr(Expr::le_i64(Expr::int(0), floor.clone()))],
    ];
    let mut roots = Vec::new();
    for guard in &root_guards {
        let mut c1 = vec![
            Fact::eq(
                t.clone(),
                a.clone().term_binary(
                    Expr::str_lit("div"),
                    v.clone().term_unary(Expr::str_lit("sqrt"), rooted.clone()),
                    divided.clone(),
                ),
            ),
            Fact::eq(reciprocal.clone(), stock("rsqrt")),
            positive(v.clone()),
            Fact::eq(floor.clone(), log2_floor(v.clone())),
            Fact::eq(bound.clone(), log2_bound(v.clone())),
        ];
        c1.extend(common.clone());
        c1.extend(normal.clone());
        c1.extend(guard.clone());
        roots.push(RuleSpec::rule(
            c1,
            vec![Action::union(
                t.clone(),
                a.clone().term_binary(Expr::str_lit("mul"), rsq.clone(), multiplied.clone()),
            )],
        ));

        let sqrt_bcast = v
            .clone()
            .term_unary(Expr::str_lit("sqrt"), rooted.clone())
            .term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
        let mut c2 = vec![
            Fact::eq(
                t.clone(),
                a.clone().term_binary(Expr::str_lit("div"), sqrt_bcast.clone(), divided.clone()),
            ),
            Fact::eq(reciprocal.clone(), stock("rsqrt")),
            positive(v.clone()),
            Fact::eq(extent.clone(), shape_of(sqrt_bcast)),
            Fact::eq(floor.clone(), log2_floor(v.clone())),
            Fact::eq(bound.clone(), log2_bound(v.clone())),
        ];
        c2.extend(common.clone());
        c2.extend(normal.clone());
        c2.extend(guard.clone());
        roots.push(RuleSpec::rule(
            c2,
            vec![
                Action::union(
                    t.clone(),
                    a.clone().term_binary(Expr::str_lit("mul"), rsq_laid.clone(), multiplied.clone()),
                ),
                Action::set("shape", vec![rsq_laid.clone()], extent.clone()),
            ],
        ));

        let bcast_sqrt = v
            .clone()
            .term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone())
            .term_unary(Expr::str_lit("sqrt"), rooted.clone());
        let mut c3 = vec![
            Fact::eq(
                t.clone(),
                a.clone().term_binary(Expr::str_lit("div"), bcast_sqrt, divided.clone()),
            ),
            Fact::eq(reciprocal.clone(), stock("rsqrt")),
            positive(v.clone()),
            Fact::eq(
                extent.clone(),
                shape_of(v.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone())),
            ),
            Fact::eq(floor.clone(), log2_floor(v.clone())),
            Fact::eq(bound.clone(), log2_bound(v.clone())),
        ];
        c3.extend(common.clone());
        c3.extend(normal.clone());
        c3.extend(guard.clone());
        roots.push(RuleSpec::rule(
            c3,
            vec![
                Action::union(
                    t.clone(),
                    a.clone().term_binary(Expr::str_lit("mul"), rsq_laid.clone(), multiplied.clone()),
                ),
                Action::set("shape", vec![rsq_laid.clone()], extent.clone()),
            ],
        ));
    }

    RulesetSpec {
        name: "reuse",
        egglog_id: "rs_reuse",
        rounding: RoundingClass::Reorders,
        dev: true,
        aid: false,
        families: vec![
            RuleFamilySpec {
                name: "a quotient by a value whose reciprocal the program holds",
                rules: reciprocals,
            },
            RuleFamilySpec {
                name: "a quotient by a broadcast divisor hoisted to a reciprocal product",
                rules: hoisted,
            },
            RuleFamilySpec {
                name: "a quotient by a root as a reciprocal root product",
                rules: roots,
            },
        ],
    }
}

/// Counting sum joining ruleset (`joined`).
pub fn joined_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let t = Expr::var("t");
    let axes = Expr::var("axes");
    let params = Expr::var("params");
    let added = Expr::var("added");
    let length = Expr::var("length");
    let new_sum = x.clone().term_binary(Expr::str_lit("add"), y.clone(), added.clone());
    let reduced = new_sum
        .clone()
        .term_reduce(Expr::str_lit("sum"), axes.clone(), params.clone());
    let left = x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), params.clone());
    let right = y.clone().term_reduce(Expr::str_lit("sum"), axes, params);

    RulesetSpec {
        name: "joined",
        egglog_id: "rs_joined",
        rounding: RoundingClass::Reorders,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "two counts along an axis",
            rules: vec![RuleSpec::rule(
                vec![
                    Fact::eq(t.clone(), left.clone().term_binary(Expr::str_lit("add"), right.clone(), added.clone())),
                    Fact::eq(shape_of(x), shape_of(y)),
                    plain(added),
                    counting_sum(left.clone()),
                    counting_sum(right),
                    Fact::eq(length.clone(), sum_length(left)),
                ],
                vec![
                    Action::union(t, reduced.clone()),
                    made(new_sum, Expr::int(1)),
                    made(reduced, Expr::add_i64(Expr::int(1), length)),
                ],
            )],
        }],
    }
}

/// Undifferentiated positive-scale-out-of-extrema ruleset (`undifferentiated extrema`).
pub fn undifferentiated_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let a = Expr::var("a");
    let t = Expr::var("t");
    let axes = Expr::var("axes");
    let laid = Expr::var("laid");
    let multiplied = Expr::var("multiplied");
    let summed = Expr::var("summed");
    let scalar = Expr::vec_empty();

    let mut families = Vec::new();
    for (reduced, fname) in [
        ("max", "a positive scale out of a maximum"),
        ("min", "a positive scale out of a minimum"),
    ] {
        let mut rules = Vec::new();
        for right_scale in [true, false] {
            let scale_fn = |c: Expr| {
                if right_scale {
                    x.clone().term_binary(Expr::str_lit("mul"), c, multiplied.clone())
                } else {
                    c.term_binary(Expr::str_lit("mul"), x.clone(), multiplied.clone())
                }
            };
            let result = x
                .clone()
                .term_reduce(Expr::str_lit(reduced), axes.clone(), summed.clone())
                .term_binary(Expr::str_lit("mul"), a.clone(), multiplied.clone());
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(
                        t.clone(),
                        scale_fn(a.clone()).term_reduce(
                            Expr::str_lit(reduced),
                            axes.clone(),
                            summed.clone(),
                        ),
                    ),
                    normal_scale(a.clone()),
                    plain(multiplied.clone()),
                    Fact::eq(shape_of(a.clone()), scalar.clone()),
                ],
                vec![Action::union(t.clone(), result.clone())],
            ));
            let a_bcast = a.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), laid.clone());
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(
                        t.clone(),
                        scale_fn(a_bcast.clone()).term_reduce(
                            Expr::str_lit(reduced),
                            axes.clone(),
                            summed.clone(),
                        ),
                    ),
                    normal_scale(a.clone()),
                    plain(multiplied.clone()),
                    Fact::eq(shape_of(a.clone()), scalar.clone()),
                    Fact::eq(shape_of(x.clone()), shape_of(a_bcast)),
                ],
                vec![Action::union(t.clone(), result)],
            ));
        }
        families.push(RuleFamilySpec { name: fname, rules });
    }

    RulesetSpec {
        name: "undifferentiated extrema",
        egglog_id: "rs_undifferentiated_extrema",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: false,
        families,
    }
}

/// Carried-state propagation (`carrying`) and linear-algebra carry split (`carried`, `carry.py`).
pub fn carry_rulesets() -> (RulesetSpec, RulesetSpec) {
    let t = Expr::var("t");
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let c = Expr::var("c");
    let p = Expr::var("p");
    let m = Expr::var("m");
    let s = Expr::var("s");
    let q = Expr::var("q");
    let name = Expr::var("name");
    let axes = Expr::var("axes");

    // CARRYING: propagate `reads(term) = 1` across every Term constructor
    let mut prop = Vec::new();
    for (pat, arg) in [
        (x.clone().term_binary(name.clone(), y.clone(), p.clone()), x.clone()),
        (x.clone().term_binary(name.clone(), y.clone(), p.clone()), y.clone()),
        (x.clone().term_compare(name.clone(), y.clone(), p.clone()), x.clone()),
        (x.clone().term_compare(name.clone(), y.clone(), p.clone()), y.clone()),
        (x.clone().term_unary(name.clone(), p.clone()), x.clone()),
        (z.clone().term_select(x.clone(), y.clone()), z.clone()),
        (z.clone().term_select(x.clone(), y.clone()), x.clone()),
        (z.clone().term_select(x.clone(), y.clone()), y.clone()),
        (z.clone().term_clamp(x.clone(), y.clone()), z.clone()),
        (z.clone().term_clamp(x.clone(), y.clone()), x.clone()),
        (z.clone().term_clamp(x.clone(), y.clone()), y.clone()),
        (x.clone().term_convert(p.clone()), x.clone()),
        (x.clone().term_shaped(name.clone(), p.clone()), x.clone()),
        (x.clone().term_reduce(name, axes, p.clone()), x.clone()),
        (x.clone().term_dot(y.clone(), p.clone()), x.clone()),
        (x.clone().term_dot(y.clone(), p.clone()), y.clone()),
        (x.clone().term_held(p.clone()), x.clone()),
        (x.clone().term_stepped(), x.clone()),
        (x.clone().term_merged(), x.clone()),
        (x.clone().term_finished(), x.clone()),
    ] {
        prop.push(RuleSpec::rule(
            vec![Fact::eq(t.clone(), pat), Fact::eq(c.clone(), reads_of(arg))],
            vec![Action::set("reads", vec![t.clone()], c.clone())],
        ));
    }
    let carrying = RulesetSpec {
        name: "carrying",
        egglog_id: "rs_carrying",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "state reads propagation",
            rules: prop,
        }],
    };

    // CARRIED rules (`carry._carried`)
    let left = Expr::var("left");
    let length = Expr::var("length");
    let one = Expr::int(1);
    let contracted = vec![
        Fact::eq(left.clone(), shape_of(x.clone())),
        Fact::eq(
            length.clone(),
            Expr::add_i64(log2_of(Expr::vec_get(left, Expr::int(1))), mode_power(m.clone())),
        ),
    ];
    let transposed = x.clone().term_shaped(Expr::str_lit("transpose"), s.clone());
    let power_v = Expr::var("power");
    let mut carried_rules = vec![
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(m.clone(), plain_of(p.clone())),
                Fact::eq(s.clone(), swap_of(p)),
                Fact::expr(matrix(x.clone())),
                Fact::expr(matrix(y.clone())),
                Fact::eq(reads_of(y.clone()), one.clone()),
            ],
            vec![Action::union(t.clone(), transposed.term_dot(y.clone(), m.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_shaped(Expr::str_lit("transpose"), s)),
                Fact::eq(power_v.clone(), log2_bound(x.clone())),
            ],
            vec![made(t.clone(), power_v)],
        ),
    ];

    // x @ (y @ z) -> (x @ y) @ z
    let (xy_facts, xy_pow) =
        product_magnitude(magnitude(x.clone(), "x"), magnitude(y.clone(), "y"), length.clone());
    let inner = Expr::var("inner");
    let outer_length = Expr::var("outer_length");
    let (out_facts, out_pow) = product_magnitude(
        (vec![], xy_pow.clone()),
        magnitude(z.clone(), "z"),
        outer_length.clone(),
    );
    let mut assoc_facts = vec![
        Fact::eq(
            t.clone(),
            x.clone().term_dot(y.clone().term_dot(z.clone(), m.clone()), m.clone()),
        ),
        Fact::eq(matrix_product(m.clone()), one.clone()),
        Fact::expr(matrix(x.clone())),
        Fact::expr(matrix(y.clone())),
        Fact::expr(matrix(z.clone())),
        Fact::eq(reads_of(z.clone()), one.clone()),
    ];
    assoc_facts.extend(contracted.clone());
    assoc_facts.extend(xy_facts);
    assoc_facts.extend(dominated(xy_pow.clone(), "new"));
    assoc_facts.push(Fact::eq(inner.clone(), shape_of(y.clone())));
    assoc_facts.push(Fact::eq(
        outer_length,
        Expr::add_i64(log2_of(Expr::vec_get(inner, Expr::int(1))), mode_power(m.clone())),
    ));
    assoc_facts.extend(out_facts);
    assoc_facts.extend(dominated(out_pow, "outer"));
    let xy_dot = x.clone().term_dot(y.clone(), m.clone());
    carried_rules.push(RuleSpec::rule(
        assoc_facts,
        vec![
            Action::union(t.clone(), xy_dot.clone().term_dot(z.clone(), m.clone())),
            made(xy_dot, xy_pow),
        ],
    ));

    for combined in ["add", "sub"] {
        let plain_mats = vec![
            Fact::eq(matrix_product(m.clone()), one.clone()),
            plain(q.clone()),
            Fact::expr(matrix(x.clone())),
            Fact::expr(matrix(y.clone())),
            Fact::expr(matrix(z.clone())),
        ];
        let (wy_facts, wy_pow) =
            product_magnitude(magnitude(x.clone(), "x"), magnitude(y.clone(), "y"), length.clone());
        let (wz_facts, wz_pow) = product_magnitude(
            magnitude(x.clone(), "x2"),
            magnitude(z.clone(), "z"),
            length.clone(),
        );
        let y_comb_z = y.clone().term_binary(Expr::str_lit(combined), z.clone(), q.clone());
        let mut d_facts = vec![Fact::eq(
            t.clone(),
            x.clone().term_dot(y_comb_z.clone(), m.clone()),
        )];
        d_facts.extend(plain_mats.clone());
        d_facts.push(Fact::eq(shape_of(y.clone()), shape_of(z.clone())));
        d_facts.push(Fact::eq(reads_of(y_comb_z), one.clone()));
        d_facts.extend(contracted.clone());
        d_facts.extend(wy_facts);
        d_facts.extend(wz_facts);
        d_facts.extend(dominated(wy_pow.clone(), "y"));
        d_facts.extend(dominated(wz_pow.clone(), "z"));
        let x_dot_y = x.clone().term_dot(y.clone(), m.clone());
        let x_dot_z = x.clone().term_dot(z.clone(), m.clone());
        carried_rules.push(RuleSpec::rule(
            d_facts,
            vec![
                Action::union(
                    t.clone(),
                    x_dot_y.clone().term_binary(Expr::str_lit(combined), x_dot_z.clone(), q.clone()),
                ),
                made(x_dot_y, wy_pow),
                made(x_dot_z, wz_pow),
            ],
        ));

        let (mut f_conds, f_actions) = shared_factored(
            t.clone(),
            x.clone(),
            y.clone(),
            z.clone(),
            m.clone(),
            q.clone(),
            combined,
            true,
            contracted.clone(),
            length.clone(),
        );
        f_conds.extend(plain_mats);
        f_conds.push(Fact::eq(reads_of(z.clone()), one.clone()));
        carried_rules.push(RuleSpec::rule(f_conds, f_actions));
    }

    let carried = RulesetSpec {
        name: "carried",
        egglog_id: "rs_carried",
        rounding: RoundingClass::Reorders,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "carried linear algebra",
            rules: carried_rules,
        }],
    };
    (carrying, carried)
}

/// `summed` exact ruleset (`rules._summed`): narrow-float contraction as float32 sums
/// when cuBLAS padding (`cost._cublas`) prices the dot dearer than a fused broadcast+mul+reduce_sum.
pub fn summed_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let t = Expr::var("t");
    let params = Expr::var("params");
    let reduced = Expr::var("reduced");
    let multiplied = Expr::var("multiplied");
    let wide = Expr::var("wide");
    let back = Expr::var("back");
    let left = Expr::var("left");
    let right = Expr::var("right");
    let extent = Expr::var("extent");
    let axes = Expr::var("axes");
    let made = Expr::var("made");
    let spreads = [Expr::var("left_spread"), Expr::var("right_spread")];
    let lays = [Expr::var("left_lay"), Expr::var("right_lay")];
    let laid_extents = [Expr::var("left_laid"), Expr::var("right_laid")];

    let mut rules_vec = Vec::with_capacity(2);
    for laid in [false, true] {
        let mut facts = vec![
            Fact::eq(t.clone(), x.clone().term_dot(y.clone(), params.clone())),
            Fact::eq(left.clone(), shape_of(x.clone())),
            Fact::eq(right.clone(), shape_of(y.clone())),
            Fact::eq(made.clone(), shape_of(t.clone())),
            Fact::eq(
                extent.clone(),
                Expr::call(
                    "summed_extent",
                    vec![params.clone(), left.clone(), right.clone()],
                ),
            ),
            Fact::eq(
                axes.clone(),
                Expr::call(
                    "summed_axes",
                    vec![params.clone(), left.clone(), right.clone()],
                ),
            ),
            Fact::eq(
                reduced.clone(),
                Expr::call(
                    "summed_sum",
                    vec![params.clone(), left.clone(), right.clone()],
                ),
            ),
            Fact::eq(multiplied.clone(), stock("mul")),
            Fact::eq(wide.clone(), stock("convert_float32")),
            Fact::eq(back.clone(), narrowed(t.clone())),
        ];
        if !laid {
            facts.push(Fact::expr(Expr::call(
                "summed_direct",
                vec![params.clone(), left.clone(), right.clone()],
            )));
        }
        let mut actions = Vec::new();
        let mut spread_terms = Vec::with_capacity(2);
        for (side, operand) in [(0i64, x.clone()), (1i64, y.clone())] {
            let side_idx = side as usize;
            facts.push(Fact::eq(
                spreads[side_idx].clone(),
                Expr::call(
                    "summed_spread",
                    vec![params.clone(), left.clone(), right.clone(), Expr::int(side)],
                ),
            ));
            let mut val = operand.term_convert(wide.clone());
            if laid {
                facts.push(Fact::eq(
                    lays[side_idx].clone(),
                    Expr::call(
                        "summed_laid",
                        vec![params.clone(), left.clone(), right.clone(), Expr::int(side)],
                    ),
                ));
                facts.push(Fact::eq(
                    laid_extents[side_idx].clone(),
                    Expr::call(
                        "summed_laid_extent",
                        vec![params.clone(), left.clone(), right.clone(), Expr::int(side)],
                    ),
                ));
                val = val.term_shaped(Expr::str_lit("transpose"), lays[side_idx].clone());
                actions.push(Action::set(
                    "shape",
                    vec![val.clone()],
                    laid_extents[side_idx].clone(),
                ));
            }
            val = val.term_shaped(Expr::str_lit("broadcast_in_dim"), spreads[side_idx].clone());
            actions.push(Action::set("shape", vec![val.clone()], extent.clone()));
            spread_terms.push(val);
        }
        let product = spread_terms[0].clone().term_binary(
            Expr::str_lit("mul"),
            spread_terms[1].clone(),
            multiplied.clone(),
        );
        let summed = product.clone().term_reduce(
            Expr::str_lit("sum"),
            axes.clone(),
            reduced.clone(),
        );
        let mut all_actions = vec![Action::union(t.clone(), summed.clone().term_convert(back.clone()))];
        all_actions.extend(actions);
        all_actions.push(Action::set("shape", vec![product], extent.clone()));
        all_actions.push(Action::set("shape", vec![summed], made.clone()));
        rules_vec.push(RuleSpec::rule(facts, all_actions));
    }

    RulesetSpec {
        name: "summed",
        egglog_id: "rs_summed",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "a product of narrow floats as its float32 sums",
            rules: rules_vec,
        }],
    }
}

/// All registered program-pass rulesets in exact registration order (matching `rules.py`).
pub fn registered_rulesets() -> Vec<RulesetSpec> {
    vec![
        identities_ruleset(),
        contracted_ruleset(),
        stable_ruleset(),
        linear_ruleset(),
        reuse_ruleset(),
        joined_ruleset(),
        summed_ruleset(),
    ]
}

/// All sourced rulesets (registered program-pass sets + `undifferentiated extrema`).
pub fn sourced_rulesets() -> Vec<RulesetSpec> {
    let mut all = registered_rulesets();
    all.push(undifferentiated_ruleset());
    all
}

type HeadPatternMap = BTreeMap<&'static str, Vec<Vec<(&'static str, usize)>>>;

/// Window-head pattern registry mechanically derived from `registered_rulesets()`.
#[derive(Debug, Clone)]
pub struct HeadRegistry {
    active: HeadPatternMap,
    dev: BTreeMap<&'static str, HeadPatternMap>,
}

impl HeadRegistry {
    pub fn from_registered() -> Self {
        let mut active: HeadPatternMap = BTreeMap::new();
        let mut dev: BTreeMap<&'static str, HeadPatternMap> = BTreeMap::new();
        for set in registered_rulesets() {
            if !set.aid && !set.dev {
                for (root, patterns) in set.head_patterns() {
                    let entry = active.entry(root).or_default();
                    for pat in patterns {
                        if !entry.contains(&pat) {
                            entry.push(pat);
                        }
                    }
                    entry.sort();
                }
            }
            if set.dev {
                dev.insert(set.name, set.head_patterns());
            }
        }
        Self { active, dev }
    }

    pub fn head_primitives(&self, post_ad: bool, dev_enabled: &[&str]) -> BTreeSet<&'static str> {
        let mut out: BTreeSet<&'static str> = self.active.keys().copied().collect();
        if post_ad {
            for &name in dev_enabled {
                if let Some(table) = self.dev.get(name) {
                    out.extend(table.keys().copied());
                }
            }
        }
        out
    }

    pub fn matches_head(
        &self,
        primitive: &str,
        operands: &[Option<&str>],
        post_ad: bool,
        dev_enabled: &[&str],
        held_reciprocal: bool,
    ) -> bool {
        if let Some(patterns) = self.active.get(primitive)
            && Self::matches_any(patterns, operands, true)
        {
            return true;
        }
        if !post_ad {
            return false;
        }
        for &name in dev_enabled {
            if let Some(patterns) = self.dev.get(name).and_then(|t| t.get(primitive)) {
                let bare = name != "reuse" || primitive != "div" || held_reciprocal;
                if Self::matches_any(patterns, operands, bare) {
                    return true;
                }
            }
        }
        false
    }

    fn matches_any(
        patterns: &[Vec<(&'static str, usize)>],
        operands: &[Option<&str>],
        bare: bool,
    ) -> bool {
        for needed in patterns {
            if needed.is_empty() && !bare {
                continue;
            }
            let ok = needed.iter().all(|&(sym, count)| {
                operands
                    .iter()
                    .filter(|op| op.is_some_and(|s| s == sym))
                    .count()
                    >= count
            });
            if ok {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_non_aid_non_dev_rulesets_have_non_empty_heads() {
        for set in sourced_rulesets() {
            if !set.aid && !set.dev {
                for fam in &set.families {
                    for rule in &fam.rules {
                        assert!(
                            rule.head_pattern().is_some(),
                            "rule in {}::{} has no head pattern",
                            set.name,
                            fam.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn head_registry_matches_expected_program_heads() {
        let reg = HeadRegistry::from_registered();
        let prims = reg.head_primitives(false, &[]);
        assert!(prims.contains("add"));
        assert!(prims.contains("reduce_sum"));
        assert!(prims.contains("dot_general"));
        assert!(!prims.contains("div"));

        assert!(reg.matches_head("add", &[Some("mul"), Some("mul")], false, &[], false));
        assert!(reg.matches_head("add", &[Some("dot_general"), Some("dot_general")], false, &[], false));
        assert!(reg.matches_head("add", &[Some("reduce_sum"), Some("reduce_sum")], false, &[], false));
        assert!(!reg.matches_head("add", &[None, None], false, &[], false));

        // Dev-only `reuse` only opens bare `div` when `held_reciprocal` is true.
        assert!(!reg.matches_head("div", &[None, None], true, &["reuse"], false));
        assert!(reg.matches_head("div", &[None, None], true, &["reuse"], true));
        assert!(reg.matches_head("div", &[None, Some("sqrt")], true, &["reuse"], false));
    }
}
