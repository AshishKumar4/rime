//! Single-source-of-truth Rust rule definitions for online walk derivation (`derive.py`)
//! and Chan-Golub-LeVeque central second-moment derivation (`derive_moments.py`), compiled directly
//! into Rime's native relational e-graph (`crate::egraph::compile`).

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleFamilySpec, RuleSpec, RulesetSpec};

fn rel(name: &str, args: Vec<Expr>) -> Fact {
    Fact::expr(Expr::call(name, args))
}

fn act_rel(name: &str, args: Vec<Expr>) -> Action {
    Action::expr(Expr::call(name, args))
}

fn walked(t: Expr) -> Expr {
    Expr::call("walked", vec![t])
}

fn shape(t: Expr) -> Expr {
    Expr::call("shape", vec![t])
}

fn stock(name: &str) -> Expr {
    Expr::call("stock", vec![Expr::str_lit(name)])
}

fn scales_call(t: Expr, k: Expr, name: Expr, e: Expr, s: Expr, at: Expr) -> Expr {
    Expr::call("scales", vec![t, k, name, e, s, at])
}

/// Exponentials scaling as `exp(-k)` (or `exp(-c k)` when `scaled = true`).
fn exponential_rules(scaled: bool) -> Vec<RuleSpec> {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let k = Expr::var("k");
    let t = Expr::var("t");
    let base = Expr::var("base");
    let c_lit = Expr::var("c_");
    let name = Expr::var("name");
    let p = Expr::var("p");
    let q = Expr::var("q");
    let c = Expr::var("c");
    let d = Expr::var("d");
    let e = Expr::var("e");
    let s = Expr::var("s");
    let f = Expr::var("f");
    let axes = Expr::var("axes");

    let mut out = Vec::new();
    for power in ["exp", "exp2"] {
        let diff = x.clone().term_binary(Expr::str_lit("sub"), base.clone(), s.clone());
        let held = x
            .clone()
            .term_compare(Expr::str_lit("lt"), base.clone(), d.clone())
            .term_select(y.clone(), diff.clone());
        let broadcast = vec![
            rel("local", vec![x.clone()]),
            Fact::eq(
                base.clone(),
                k.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), q.clone()),
            ),
            rel("anchor", vec![k.clone()]),
            Fact::eq(name.clone(), Expr::str_lit(power)),
        ];
        let x_max = x
            .clone()
            .term_reduce(Expr::str_lit("max"), axes.clone(), p.clone());
        let bounds = [
            Fact::eq(k.clone(), x_max.clone()),
            Fact::eq(
                k.clone(),
                x_max.clone().term_binary(Expr::str_lit("max"), z.clone(), f.clone()),
            ),
            Fact::eq(
                k.clone(),
                z.clone().term_binary(Expr::str_lit("max"), x_max, f.clone()),
            ),
        ];

        let mut forms: Vec<(Expr, Vec<Fact>)> = Vec::new();
        if scaled {
            for product in [
                diff.clone().term_binary(Expr::str_lit("mul"), c_lit.clone(), d.clone()),
                c_lit.clone().term_binary(Expr::str_lit("mul"), diff, d.clone()),
            ] {
                forms.push((
                    product.term_unary(name.clone(), e.clone()),
                    vec![
                        rel("positive_scale", vec![c_lit.clone()]),
                        Fact::eq(c_lit.clone(), Expr::term_literal(f.clone())),
                    ],
                ));
            }
        } else {
            forms.push((diff.term_unary(name.clone(), e.clone()), vec![]));
            for b in bounds {
                forms.push((
                    held.clone().term_unary(name.clone(), e.clone()),
                    vec![rel("zero", vec![y.clone()]), b],
                ));
            }
        }

        for (exp_term, conds) in forms {
            let mut f1 = vec![Fact::eq(t.clone(), exp_term.clone())];
            f1.extend(broadcast.clone());
            f1.extend(conds.clone());
            f1.push(rel("lays", vec![q.clone(), Expr::int(0), c.clone()]));
            out.push(RuleSpec::rule(
                f1,
                vec![Action::expr(scales_call(
                    t.clone(),
                    k.clone(),
                    name.clone(),
                    e.clone(),
                    s.clone(),
                    c.clone(),
                ))],
            ));

            let mut f2 = vec![Fact::eq(t.clone(), exp_term)];
            f2.extend(broadcast.clone());
            f2.extend(conds);
            f2.push(Fact::eq(shape(k.clone()), Expr::vec_empty()));
            out.push(RuleSpec::rule(
                f2,
                vec![Action::expr(scales_call(
                    t.clone(),
                    k.clone(),
                    name.clone(),
                    e.clone(),
                    s.clone(),
                    Expr::int(-1),
                ))],
            ));
        }
    }
    out
}

/// Walking-axis & anchor-scaling analysis ruleset (`derive._walking`).
pub fn walking_ruleset(scaled: bool) -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let k = Expr::var("k");
    let t = Expr::var("t");
    let name = Expr::var("name");
    let layout = Expr::var("layout");
    let p = Expr::var("p");
    let q = Expr::var("q");
    let a = Expr::var("a");
    let b = Expr::var("b");
    let c = Expr::var("c");
    let d = Expr::var("d");
    let e = Expr::var("e");
    let s = Expr::var("s");
    let axes = Expr::var("axes");

    let mut rules = Vec::new();
    for is_compare in [false, true] {
        let made = if is_compare {
            x.clone().term_compare(name.clone(), y.clone(), p.clone())
        } else {
            x.clone().term_binary(name.clone(), y.clone(), p.clone())
        };
        rules.extend([
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made.clone()), Fact::eq(walked(x.clone()), a.clone()), rel("keeps", vec![p.clone()])],
                vec![Action::set("walked", vec![t.clone()], a.clone())],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made.clone()), Fact::eq(walked(y.clone()), a.clone()), rel("keeps", vec![p.clone()])],
                vec![Action::set("walked", vec![t.clone()], a.clone())],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made.clone()), rel("local", vec![x.clone()]), rel("local", vec![y.clone()])],
                vec![act_rel("local", vec![t.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made.clone()), rel("unwalked", vec![x.clone()]), rel("unwalked", vec![y.clone()])],
                vec![act_rel("unwalked", vec![t.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made.clone()), rel("anchor", vec![x.clone()]), rel("anchor", vec![y.clone()])],
                vec![act_rel("anchor", vec![t.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made.clone()), rel("anchor", vec![x.clone()]), rel("local", vec![y.clone()])],
                vec![act_rel("anchor", vec![t.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), made), rel("local", vec![x.clone()]), rel("anchor", vec![y.clone()])],
                vec![act_rel("anchor", vec![t.clone()])],
            ),
        ]);
    }

    for single in [
        x.clone().term_unary(name.clone(), p.clone()),
        x.clone().term_convert(p.clone()),
        x.clone().term_shaped(name.clone(), p.clone()),
    ] {
        rules.extend([
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), single.clone()), rel("local", vec![x.clone()])],
                vec![act_rel("local", vec![t.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), single.clone()), rel("unwalked", vec![x.clone()])],
                vec![act_rel("unwalked", vec![t.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), single), rel("anchor", vec![x.clone()])],
                vec![act_rel("anchor", vec![t.clone()])],
            ),
        ]);
    }

    rules.extend([
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), x.clone().term_unary(name.clone(), p.clone())), Fact::eq(walked(x.clone()), a.clone())],
            vec![Action::set("walked", vec![t.clone()], a.clone())],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), x.clone().term_convert(p.clone())), Fact::eq(walked(x.clone()), a.clone())],
            vec![Action::set("walked", vec![t.clone()], a.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_shaped(name.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("lays", vec![p.clone(), a.clone(), b.clone()]),
            ],
            vec![Action::set("walked", vec![t.clone()], b.clone())],
        ),
    ]);

    // Ternary select & clamp
    for tern in [
        x.clone().term_select(y.clone(), z.clone()),
        x.clone().term_clamp(y.clone(), z.clone()),
    ] {
        for held in [&x, &y, &z] {
            rules.push(RuleSpec::rule(
                vec![Fact::eq(t.clone(), tern.clone()), Fact::eq(walked(held.clone()), a.clone())],
                vec![Action::set("walked", vec![t.clone()], a.clone())],
            ));
        }
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), tern.clone()),
                rel("local", vec![x.clone()]),
                rel("local", vec![y.clone()]),
                rel("local", vec![z.clone()]),
            ],
            vec![act_rel("local", vec![t.clone()])],
        ));
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), tern.clone()),
                rel("unwalked", vec![x.clone()]),
                rel("unwalked", vec![y.clone()]),
                rel("unwalked", vec![z.clone()]),
            ],
            vec![act_rel("unwalked", vec![t.clone()])],
        ));
        for mask in 1u8..8u8 {
            let kx = if (mask & 1) != 0 { "anchor" } else { "local" };
            let ky = if (mask & 2) != 0 { "anchor" } else { "local" };
            let kz = if (mask & 4) != 0 { "anchor" } else { "local" };
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(t.clone(), tern.clone()),
                    rel(kx, vec![x.clone()]),
                    rel(ky, vec![y.clone()]),
                    rel(kz, vec![z.clone()]),
                ],
                vec![act_rel("anchor", vec![t.clone()])],
            ));
        }
    }

    // Reductions, products, zeros
    rules.extend([
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(name.clone(), axes.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("reduces", vec![p.clone(), a.clone(), b.clone()]),
            ],
            vec![Action::set("walked", vec![t.clone()], b.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(name.clone(), axes.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("reduces", vec![p.clone(), a.clone(), b.clone()]),
                rel("local", vec![x.clone()]),
            ],
            vec![act_rel("local", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(name.clone(), axes.clone(), p.clone())),
                rel("unwalked", vec![x.clone()]),
            ],
            vec![act_rel("unwalked", vec![t.clone()]), act_rel("local", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()])),
                rel("local", vec![x.clone()]),
            ],
            vec![act_rel("summed", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(Expr::str_lit("max"), axes.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()])),
                rel("local", vec![x.clone()]),
            ],
            vec![act_rel("peaked", vec![t.clone()]), act_rel("anchor", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("left_of", vec![p.clone(), a.clone(), b.clone()]),
            ],
            vec![Action::set("walked", vec![t.clone()], b.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(y.clone()), a.clone()),
                rel("right_of", vec![p.clone(), a.clone(), b.clone()]),
            ],
            vec![Action::set("walked", vec![t.clone()], b.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                rel("unwalked", vec![x.clone()]),
                rel("unwalked", vec![y.clone()]),
            ],
            vec![act_rel("unwalked", vec![t.clone()]), act_rel("local", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("left_of", vec![p.clone(), a.clone(), b.clone()]),
                rel("local", vec![x.clone()]),
                rel("unwalked", vec![y.clone()]),
            ],
            vec![act_rel("local", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(y.clone()), a.clone()),
                rel("right_of", vec![p.clone(), a.clone(), b.clone()]),
                rel("local", vec![y.clone()]),
                rel("unwalked", vec![x.clone()]),
            ],
            vec![act_rel("local", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("left_of", vec![p.clone(), a.clone(), b.clone()]),
                Fact::eq(walked(y.clone()), q.clone()),
                rel("right_of", vec![p.clone(), q.clone(), b.clone()]),
                rel("local", vec![x.clone()]),
                rel("local", vec![y.clone()]),
            ],
            vec![act_rel("local", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("contracts_left", vec![p.clone(), a.clone()]),
                rel("local", vec![x.clone()]),
                rel("local", vec![y.clone()]),
            ],
            vec![act_rel("summed", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(y.clone()), a.clone()),
                rel("contracts_right", vec![p.clone(), a.clone()]),
                rel("local", vec![x.clone()]),
                rel("local", vec![y.clone()]),
            ],
            vec![act_rel("summed", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), x.clone().term_shaped(name.clone(), p.clone())), rel("zero", vec![x.clone()])],
            vec![act_rel("zero", vec![t.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), x.clone().term_convert(p.clone())), rel("zero", vec![x.clone()])],
            vec![act_rel("zero", vec![t.clone()])],
        ),
    ]);

    rules.extend(exponential_rules(false));
    if scaled {
        rules.extend(exponential_rules(true));
    }

    for left_scaled in [true, false] {
        let mul_expr = if left_scaled {
            x.clone().term_binary(Expr::str_lit("mul"), y.clone(), p.clone())
        } else {
            y.clone().term_binary(Expr::str_lit("mul"), x.clone(), p.clone())
        };
        let dot_expr = if left_scaled {
            x.clone().term_dot(y.clone(), p.clone())
        } else {
            y.clone().term_dot(x.clone(), p.clone())
        };
        let moved = if left_scaled {
            rel("left_of", vec![p.clone(), c.clone(), d.clone()])
        } else {
            rel("right_of", vec![p.clone(), c.clone(), d.clone()])
        };
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), mul_expr),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("local", vec![y.clone()]),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone()))],
        ));
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), dot_expr),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("local", vec![y.clone()]),
                moved,
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), d.clone()))],
        ));
    }

    rules.extend([
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_binary(Expr::str_lit("div"), y.clone(), p.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("local", vec![y.clone()]),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_binary(Expr::str_lit("add"), y.clone(), p.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                Fact::expr(scales_call(y.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), z.clone().term_select(y.clone(), x.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("zero", vec![y.clone()]),
                rel("local", vec![z.clone()]),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), z.clone().term_select(x.clone(), y.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("zero", vec![y.clone()]),
                rel("local", vec![z.clone()]),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_convert(p.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_shaped(layout, p.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("lays", vec![p.clone(), c.clone(), d.clone()]),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), d.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("reduces", vec![p.clone(), a.clone(), b]),
                rel("reduces", vec![p.clone(), c.clone(), d.clone()]),
            ],
            vec![Action::expr(scales_call(t.clone(), k.clone(), name.clone(), e.clone(), s.clone(), d.clone()))],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                Fact::eq(axes, Expr::vec_of(vec![a.clone()])),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("reduces", vec![p.clone(), c.clone(), d.clone()]),
            ],
            vec![act_rel("summed", vec![t.clone()]), Action::set("anchored", vec![t.clone()], d.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(x.clone()), a.clone()),
                rel("contracts_left", vec![p.clone(), a.clone()]),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), s.clone(), c.clone())),
                rel("local", vec![y.clone()]),
                rel("left_of", vec![p.clone(), c.clone(), d.clone()]),
            ],
            vec![act_rel("summed", vec![t.clone()]), Action::set("anchored", vec![t.clone()], d.clone())],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                Fact::eq(walked(y.clone()), a.clone()),
                rel("contracts_right", vec![p.clone(), a]),
                Fact::expr(scales_call(y, k, name, e, s, c.clone())),
                rel("local", vec![x]),
                rel("right_of", vec![p, c, d.clone()]),
            ],
            vec![act_rel("summed", vec![t.clone()]), Action::set("anchored", vec![t], d)],
        ),
    ]);

    RulesetSpec {
        name: if scaled { "walking scaled" } else { "walking" },
        egglog_id: if scaled { "rs_walking_scaled" } else { "rs_walking" },
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "walked axis and scaling propagation",
            rules,
        }],
    }
}

/// Shape propagation for derived state/step/merge/finish terms (`derive._shapes`).
pub fn derived_shapes_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let w = Expr::var("w");
    let name = Expr::var("name");
    let side = Expr::var("side");
    let at = Expr::var("at");
    let p = Expr::var("p");
    let extent = Expr::var("extent");
    let given = Expr::var("given");
    let to = Expr::var("to");

    RulesetSpec {
        name: "derived shapes",
        egglog_id: "rs_derived_shapes",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "derived shape propagation",
            rules: vec![
                RuleSpec::rule(
                    vec![Fact::eq(extent.clone(), shape(x.clone())), Fact::eq(y.clone(), x.clone().term_held(side))],
                    vec![Action::set("shape", vec![y.clone()], extent.clone())],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(extent.clone(), shape(x.clone())), Fact::eq(y.clone(), x.clone().term_stepped())],
                    vec![Action::set("shape", vec![y.clone()], extent.clone())],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(extent.clone(), shape(x.clone())), Fact::eq(y.clone(), x.clone().term_merged())],
                    vec![Action::set("shape", vec![y.clone()], extent.clone())],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(extent.clone(), shape(x.clone())), Fact::eq(y.clone(), x.clone().term_finished())],
                    vec![Action::set("shape", vec![y.clone()], extent.clone())],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(w.clone(), x.clone().term_compare(name.clone(), y.clone(), p.clone())),
                        Fact::eq(extent.clone(), shape(x.clone())),
                        Fact::eq(shape(y.clone()), extent.clone()),
                    ],
                    vec![Action::set("shape", vec![w.clone()], extent.clone())],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(extent.clone(), shape(y.clone())), Fact::eq(w.clone(), x.clone().term_select(y.clone(), z.clone()))],
                    vec![Action::set("shape", vec![w.clone()], extent.clone())],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(extent.clone(), shape(y.clone())), Fact::eq(w.clone(), x.clone().term_clamp(y.clone(), z.clone()))],
                    vec![Action::set("shape", vec![w.clone()], extent)],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(
                        y.clone(),
                        x.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), Expr::call("lifts", vec![given, to.clone(), at])),
                    )],
                    vec![Action::set("shape", vec![y.clone()], to)],
                ),
                // Exact strict-positivity and never-zero propagation for guarded divisors and
                // final walk values. Never propagates through narrowing `convert(x, p)`.
                RuleSpec::rule(vec![rel("positive_scale", vec![x.clone()])], vec![act_rel("positive", vec![x.clone()])]),
                RuleSpec::rule(vec![rel("unit", vec![x.clone()])], vec![act_rel("positive", vec![x.clone()])]),
                RuleSpec::rule(vec![rel("unit_array", vec![x.clone()])], vec![act_rel("positive", vec![x.clone()])]),
                RuleSpec::rule(vec![rel("positive", vec![x.clone()])], vec![act_rel("nonzero", vec![x.clone()])]),
                RuleSpec::rule(
                    vec![rel("positive", vec![x.clone()]), Fact::eq(y.clone(), x.clone().term_shaped(name.clone(), p.clone()))],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![rel("positive", vec![x.clone()]), Fact::eq(y.clone(), x.clone().term_finished())],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![rel("nonzero", vec![x.clone()]), Fact::eq(y.clone(), x.clone().term_shaped(name, p.clone()))],
                    vec![act_rel("nonzero", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![rel("nonzero", vec![x.clone()]), Fact::eq(y.clone(), x.clone().term_finished())],
                    vec![act_rel("nonzero", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), x.clone().term_compare(Expr::str_lit("gt"), z.clone(), p.clone()).term_select(w.clone(), x.clone())),
                        rel("zero", vec![z.clone()]),
                        rel("positive", vec![w.clone()]),
                    ],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), z.clone().term_compare(Expr::str_lit("lt"), x.clone(), p.clone()).term_select(w.clone(), x.clone())),
                        rel("zero", vec![z.clone()]),
                        rel("positive", vec![w.clone()]),
                    ],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), x.clone().term_compare(Expr::str_lit("ne"), z.clone(), p.clone()).term_select(w.clone(), x.clone())),
                        rel("zero", vec![z.clone()]),
                        rel("nonzero", vec![w.clone()]),
                    ],
                    vec![act_rel("nonzero", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), z.clone().term_compare(Expr::str_lit("ne"), x.clone(), p.clone()).term_select(w.clone(), x.clone())),
                        rel("zero", vec![z.clone()]),
                        rel("nonzero", vec![w.clone()]),
                    ],
                    vec![act_rel("nonzero", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), x.clone().term_compare(Expr::str_lit("eq"), z.clone(), p.clone()).term_select(x.clone(), w.clone())),
                        rel("zero", vec![z.clone()]),
                        rel("nonzero", vec![w.clone()]),
                    ],
                    vec![act_rel("nonzero", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), z.clone().term_compare(Expr::str_lit("eq"), x.clone(), p.clone()).term_select(x.clone(), w.clone())),
                        rel("zero", vec![z.clone()]),
                        rel("nonzero", vec![w.clone()]),
                    ],
                    vec![act_rel("nonzero", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), x.clone().term_compare(Expr::str_lit("ne"), z.clone(), p.clone()).term_select(w.clone(), x.clone())),
                        rel("nonnegative", vec![x.clone()]),
                        rel("zero", vec![z.clone()]),
                        rel("positive", vec![w.clone()]),
                    ],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), z.clone().term_compare(Expr::str_lit("ne"), x.clone(), p.clone()).term_select(w.clone(), x.clone())),
                        rel("nonnegative", vec![x.clone()]),
                        rel("zero", vec![z.clone()]),
                        rel("positive", vec![w.clone()]),
                    ],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), x.clone().term_compare(Expr::str_lit("eq"), z.clone(), p.clone()).term_select(x.clone(), w.clone())),
                        rel("nonnegative", vec![x.clone()]),
                        rel("zero", vec![z.clone()]),
                        rel("positive", vec![w.clone()]),
                    ],
                    vec![act_rel("positive", vec![y.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(y.clone(), z.clone().term_compare(Expr::str_lit("eq"), x.clone(), p).term_select(x.clone(), w.clone())),
                        rel("nonnegative", vec![x]),
                        rel("zero", vec![z]),
                        rel("positive", vec![w]),
                    ],
                    vec![act_rel("positive", vec![y])],
                ),
            ],
        }],
    }
}

/// Plain local walked-reduction recognition (`derive._plain`) and floored-maximum absorption (`derive._floored`).
pub fn plain_and_floored_rulesets() -> (RulesetSpec, RulesetSpec) {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let t = Expr::var("t");
    let name = Expr::var("name");
    let p = Expr::var("p");
    let a = Expr::var("a");
    let c = Expr::var("c");
    let axes = Expr::var("axes");

    let plain = RulesetSpec {
        name: "plain walked",
        egglog_id: "rs_plain_walked",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "local walked reductions",
            rules: vec![
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), x.clone().term_reduce(name, axes.clone(), p.clone())),
                        rel("local", vec![x.clone()]),
                        Fact::eq(walked(x.clone()), a.clone()),
                        Fact::eq(axes, Expr::vec_of(vec![a])),
                    ],
                    vec![act_rel("local_of", vec![t.clone()])],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
                        rel("local", vec![x.clone()]),
                        rel("local", vec![y.clone()]),
                        rel("summed", vec![t.clone()]),
                    ],
                    vec![act_rel("local_of", vec![t.clone()])],
                ),
            ],
        }],
    };

    let floored = RulesetSpec {
        name: "floored",
        egglog_id: "rs_floored",
        rounding: RoundingClass::Reorders,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "floored maximum absorption",
            rules: vec![
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), x.clone().term_binary(Expr::str_lit("max"), y.clone(), p.clone())),
                        Fact::eq(Expr::call("at_least", vec![x.clone()]), c.clone()),
                    ],
                    vec![Action::set("at_least", vec![t.clone()], c.clone())],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), y.clone().term_binary(Expr::str_lit("max"), x.clone(), p.clone())),
                        Fact::eq(Expr::call("at_least", vec![x.clone()]), c.clone()),
                    ],
                    vec![Action::set("at_least", vec![t.clone()], c.clone())],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), x.clone().term_binary(Expr::str_lit("max"), y.clone(), p.clone())),
                        Fact::eq(Expr::call("at_least", vec![x.clone()]), c.clone()),
                        Fact::eq(Expr::call("floor_of", vec![y.clone()]), c.clone()),
                    ],
                    vec![Action::union(t.clone(), x.clone())],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), y.clone().term_binary(Expr::str_lit("max"), x.clone(), p)),
                        Fact::eq(Expr::call("at_least", vec![x.clone()]), c.clone()),
                        Fact::eq(Expr::call("floor_of", vec![y]), c),
                    ],
                    vec![Action::union(t, x)],
                ),
            ],
        }],
    };
    (plain, floored)
}

/// Pure bit-exact structural phase-marker distribution (`stepped`/`merged`/`finished`/`held`
/// distributing through pointwise ops, layout ops, and non-walked reductions/contractions).
/// Separated from `decoupled_ruleset` (`RoundingClass::Reorders`) because structural distribution
/// introduces zero floating-point reordering and must stay `Level::Exact` so non-real-lifting ops
/// such as boolean `And` pass Lean equational replay.
pub fn phase_distribute_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let name = Expr::var("name");
    let p = Expr::var("p");
    let e = Expr::var("e");
    let side = Expr::var("side");
    let a = Expr::var("a");
    let b = Expr::var("b");
    let axes = Expr::var("axes");

    let mut rules = Vec::new();
    for mode in 0u8..4u8 {
        let read = |term: Expr| match mode {
            0 => term.term_stepped(),
            1 => term.term_merged(),
            2 => term.term_finished(),
            _ => term.term_held(side.clone()),
        };
        rules.extend([
            RuleSpec::rewrite(read(Expr::term_leaf(p.clone())), Expr::term_leaf(p.clone()), vec![]),
            RuleSpec::rewrite(read(Expr::term_literal(p.clone())), Expr::term_literal(p.clone()), vec![]),
            RuleSpec::rewrite(
                read(x.clone().term_binary(name.clone(), y.clone(), p.clone())),
                read(x.clone()).term_binary(name.clone(), read(y.clone()), p.clone()),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_compare(name.clone(), y.clone(), p.clone())),
                read(x.clone()).term_compare(name.clone(), read(y.clone()), p.clone()),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_unary(name.clone(), p.clone())),
                read(x.clone()).term_unary(name.clone(), p.clone()),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_convert(p.clone())),
                read(x.clone()).term_convert(p.clone()),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_shaped(name.clone(), p.clone())),
                read(x.clone()).term_shaped(name.clone(), p.clone()),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_select(y.clone(), z.clone())),
                read(x.clone()).term_select(read(y.clone()), read(z.clone())),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_clamp(y.clone(), z.clone())),
                read(x.clone()).term_clamp(read(y.clone()), read(z.clone())),
                vec![],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_reduce(name.clone(), axes.clone(), p.clone())),
                read(x.clone()).term_reduce(name.clone(), axes.clone(), p.clone()),
                vec![Fact::eq(walked(x.clone()), a.clone()), rel("reduces", vec![p.clone(), a.clone(), b.clone()])],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_reduce(name.clone(), axes.clone(), p.clone())),
                read(x.clone()).term_reduce(name.clone(), axes.clone(), p.clone()),
                vec![rel("unwalked", vec![x.clone()])],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_dot(y.clone(), p.clone())),
                read(x.clone()).term_dot(read(y.clone()), p.clone()),
                vec![rel("unwalked", vec![x.clone()]), rel("unwalked", vec![y.clone()])],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_dot(y.clone(), p.clone())),
                read(x.clone()).term_dot(read(y.clone()), p.clone()),
                vec![
                    Fact::eq(walked(x.clone()), a.clone()),
                    rel("left_of", vec![p.clone(), a.clone(), b.clone()]),
                    rel("unwalked", vec![y.clone()]),
                ],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_dot(y.clone(), p.clone())),
                read(x.clone()).term_dot(read(y.clone()), p.clone()),
                vec![
                    Fact::eq(walked(y.clone()), a.clone()),
                    rel("right_of", vec![p.clone(), a.clone(), b.clone()]),
                    rel("unwalked", vec![x.clone()]),
                ],
            ),
            RuleSpec::rewrite(
                read(x.clone().term_dot(y.clone(), p.clone())),
                read(x.clone()).term_dot(read(y.clone()), p.clone()),
                vec![
                    Fact::eq(walked(x.clone()), a.clone()),
                    rel("left_of", vec![p.clone(), a.clone(), b.clone()]),
                    Fact::eq(walked(y.clone()), e.clone()),
                    rel("right_of", vec![p.clone(), e.clone(), b.clone()]),
                ],
            ),
        ]);
    }

    RulesetSpec {
        name: "phase distribute",
        egglog_id: "rs_phase_distribute",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "structural phase marker distribution",
            rules,
        }],
    }
}

/// Exact rules proving `unsigned_nonneg(t)` (IEEE-754 real values in `{+0.0} ∪ (0, +∞] ∪ {NaN}`,
/// never negative and never `-0.0`). Used by the Lean-verified certificate emitter on demand to
/// justify `Reorders` congruence through real division/rsqrt/pow when both sides are never `-0.0`
/// (including unguarded floored/unfloored softmax denominators `sum(exp/exp2(...))` and tie-count
/// denominators `sum(convert(bool_mask, float))`).
/// Never propagates through arbitrary `convert` so complex-to-real or signed casts cannot leak
/// negative values or `-0.0`; only `dtype(x) == "bool"` converted to a real float dtype (`{false,
/// true} -> {+0.0, +1.0}`) is admitted.
pub fn unsigned_nonneg_ruleset() -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let c = Expr::var("c");
    let t = Expr::var("t");
    let s = Expr::var("s");
    let k = Expr::var("k");
    let e = Expr::var("e");
    let sp = Expr::var("sp");
    let at = Expr::var("at");
    let i = Expr::var("i");
    let name = Expr::var("name");
    let p = Expr::var("p");
    let axes = Expr::var("axes");

    let mut rules = vec![
        RuleSpec::rule(
            vec![rel("positive", vec![x.clone()])],
            vec![act_rel("unsigned_nonneg", vec![x.clone()])],
        ),
    ];
    const REAL_FLOAT_DTYPES: [&str; 6] = [
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "float8_e4m3fn",
        "float8_e5m2",
    ];
    for op in ["exp", "exp2"] {
        for dt in REAL_FLOAT_DTYPES {
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(y.clone(), x.clone().term_unary(Expr::str_lit(op), p.clone())),
                    Fact::eq(Expr::call("dtype", vec![y.clone()]), Expr::str_lit(dt)),
                ],
                vec![act_rel("unsigned_nonneg", vec![y.clone()])],
            ));
        }
    }
    for dt in REAL_FLOAT_DTYPES {
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), x.clone().term_convert(p.clone())),
                Fact::eq(Expr::call("dtype", vec![x.clone()]), Expr::str_lit("bool")),
                Fact::eq(Expr::call("dtype", vec![y.clone()]), Expr::str_lit(dt)),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ));
    }
    rules.extend([
        RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), x.clone().term_shaped(name.clone(), p.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), x.clone().term_finished()),
                rel("unsigned_nonneg", vec![x.clone()]),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), x.clone().term_binary(Expr::str_lit("add"), z.clone(), p.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
                rel("unsigned_nonneg", vec![z.clone()]),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), x.clone().term_binary(Expr::str_lit("mul"), z.clone(), p.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
                rel("unsigned_nonneg", vec![z.clone()]),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ),
        RuleSpec::rule(
            vec![
                Fact::eq(y.clone(), c.term_select(x.clone(), z.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
                rel("unsigned_nonneg", vec![z.clone()]),
            ],
            vec![act_rel("unsigned_nonneg", vec![y.clone()])],
        ),
    ]);
    for side in [0i64, 1i64] {
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
                rel("summed", vec![t.clone()]),
                rel("local_of", vec![t.clone()]),
                Fact::eq(i.clone(), Expr::call("slot", vec![t.clone()])),
                Fact::eq(s.clone(), Expr::term_state(i.clone(), Expr::int(side))),
            ],
            vec![act_rel("unsigned_nonneg", vec![s.clone()])],
        ));
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
                rel("unsigned_nonneg", vec![x.clone()]),
                rel("summed", vec![t.clone()]),
                Fact::expr(scales_call(x.clone(), k.clone(), name.clone(), e.clone(), sp.clone(), at.clone())),
                Fact::eq(i.clone(), Expr::call("slot", vec![t.clone()])),
                Fact::eq(s.clone(), Expr::term_state(i.clone(), Expr::int(side))),
            ],
            vec![act_rel("unsigned_nonneg", vec![s.clone()])],
        ));
    }

    RulesetSpec {
        name: "unsigned nonneg",
        egglog_id: "rs_unsigned_nonneg",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "unsigned nonnegative zero-sign preservation",
            rules,
        }],
    }
}

/// Online walk decoupling ruleset (`derive._decoupled(rescaling)`).
pub fn decoupled_ruleset(rescaling: bool) -> RulesetSpec {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let k = Expr::var("k");
    let t = Expr::var("t");
    let stepped = Expr::var("stepped");
    let merged = Expr::var("merged");
    let name = Expr::var("name");
    let p = Expr::var("p");
    let e = Expr::var("e");
    let s = Expr::var("s");
    let side = Expr::var("side");
    let at = Expr::var("at");
    let along = Expr::var("along");
    let lift = Expr::var("lift");
    let added = Expr::var("added");
    let multiplied = Expr::var("multiplied");
    let largest = Expr::var("largest");
    let i = Expr::var("i");
    let floor = Expr::var("floor");
    let typed = Expr::var("typed");
    let axes = Expr::var("axes");
    let given = Expr::var("given");
    let to = Expr::var("to");

    let mut rules = Vec::new();

    let slotted = Fact::eq(i.clone(), Expr::call("slot", vec![t.clone()]));
    rules.push(RuleSpec::rule(
        vec![
            Fact::eq(stepped.clone(), t.clone().term_stepped()),
            Fact::eq(t.clone(), x.clone().term_dot(y.clone(), p.clone())),
            rel("summed", vec![t.clone()]),
            rel("local_of", vec![t.clone()]),
            slotted.clone(),
        ],
        vec![
            Action::set("weighed", vec![stepped.clone()], x.clone().term_stepped()),
            Action::set("weighted", vec![stepped.clone()], y.clone().term_stepped()),
        ],
    ));

    for (combined, which, idx_var, require_prompt) in [
        ("max", "peaked", largest.clone(), true),
        ("add", "summed", added.clone(), false),
    ] {
        let mut step_when = vec![
            rel(which, vec![t.clone()]),
            rel("local_of", vec![t.clone()]),
            Fact::eq(idx_var.clone(), stock(combined)),
            slotted.clone(),
        ];
        if require_prompt {
            step_when.push(rel("prompt", vec![t.clone()]));
        }
        rules.push(RuleSpec::rewrite(
            t.clone().term_stepped(),
            Expr::term_state(i.clone(), Expr::int(0)).term_binary(
                Expr::str_lit(combined),
                t.clone(),
                idx_var.clone(),
            ),
            step_when,
        ));
        rules.push(RuleSpec::rewrite(
            t.clone().term_merged(),
            Expr::term_state(i.clone(), Expr::int(0)).term_binary(
                Expr::str_lit(combined),
                Expr::term_state(i.clone(), Expr::int(1)),
                idx_var,
            ),
            vec![
                rel(which, vec![t.clone()]),
                rel("local_of", vec![t.clone()]),
                Fact::eq(
                    if combined == "max" { largest.clone() } else { added.clone() },
                    stock(combined),
                ),
                slotted.clone(),
            ],
        ));
    }

    // Lagging maximum (`Reduction.lag`)
    let lag = Expr::var("lag");
    let greater = Expr::var("greater");
    let carried = Expr::term_state(i.clone(), Expr::int(0));
    rules.push(RuleSpec::rewrite(
        t.clone().term_stepped(),
        t.clone()
            .term_compare(
                Expr::str_lit("gt"),
                carried.clone().term_binary(
                    Expr::str_lit("add"),
                    Expr::term_literal(lag.clone()),
                    added.clone(),
                ),
                greater.clone(),
            )
            .term_select(
                carried.clone(),
                carried.term_binary(Expr::str_lit("max"), t.clone(), largest.clone()),
            ),
        vec![
            rel("peaked", vec![t.clone()]),
            rel("local_of", vec![t.clone()]),
            Fact::eq(lag, Expr::call("lagging", vec![t.clone()])),
            Fact::eq(greater, stock("gt")),
            Fact::eq(added.clone(), stock("add")),
            Fact::eq(largest.clone(), stock("max")),
            slotted.clone(),
        ],
    ));

    rules.extend([
        RuleSpec::rewrite(
            t.clone().term_finished(),
            Expr::term_state(i.clone(), Expr::int(0)),
            vec![rel("peaked", vec![t.clone()]), slotted.clone()],
        ),
        RuleSpec::rewrite(
            t.clone().term_finished(),
            Expr::term_state(i.clone(), Expr::int(0)),
            vec![rel("summed", vec![t.clone()]), rel("local_of", vec![t.clone()]), slotted.clone()],
        ),
        RuleSpec::rewrite(
            t.clone().term_held(side.clone()),
            Expr::term_state(i.clone(), side.clone()),
            vec![rel("peaked", vec![t.clone()]), slotted.clone()],
        ),
        RuleSpec::rewrite(
            t.clone().term_held(side.clone()),
            Expr::term_state(i.clone(), side),
            vec![rel("summed", vec![t.clone()]), rel("local_of", vec![t.clone()]), slotted.clone()],
        ),
    ]);

    // Rescaled anchored sums (FlashAttention / online softmax / log-sum-exp)
    let correction = |carried_side: i64, now: Expr| {
        let shifted = now.term_binary(
            Expr::str_lit("max"),
            Expr::term_literal(floor.clone()),
            largest.clone(),
        );
        if rescaling {
            k.clone()
                .term_held(Expr::int(carried_side))
                .term_binary(Expr::str_lit("rescale"), shifted, e.clone())
                .term_convert(typed.clone())
        } else {
            k.clone()
                .term_held(Expr::int(carried_side))
                .term_binary(Expr::str_lit("sub"), shifted, s.clone())
                .term_unary(name.clone(), e.clone())
                .term_convert(typed.clone())
        }
    };
    let rescaled = |carried_side: i64, now: Expr| {
        let lifted_corr = correction(carried_side, now)
            .term_shaped(Expr::str_lit("broadcast_in_dim"), lift.clone());
        Expr::term_state(i.clone(), Expr::int(carried_side)).term_binary(
            Expr::str_lit("mul"),
            lifted_corr,
            multiplied.clone(),
        )
    };
    let lifted_facts = vec![
        Fact::eq(given.clone(), shape(k.clone())),
        Fact::eq(to.clone(), shape(t.clone())),
        Fact::eq(along.clone(), Expr::call("anchored", vec![t.clone()])),
        Fact::eq(lift.clone(), Expr::call("lifts", vec![given, to, along])),
        Fact::eq(added.clone(), stock("add")),
        Fact::eq(multiplied.clone(), stock("mul")),
        Fact::eq(largest.clone(), stock("max")),
        Fact::eq(floor.clone(), Expr::call("least_anchor", vec![k.clone()])),
        Fact::eq(typed.clone(), Expr::call("retype", vec![i.clone()])),
        slotted,
    ];

    type SteppedForm = (Expr, Expr, Option<(Expr, Expr)>);
    let forms: [SteppedForm; 3] = [
        (
            x.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone()),
            x.clone()
                .term_stepped()
                .term_reduce(Expr::str_lit("sum"), axes, p.clone()),
            None,
        ),
        (
            x.clone().term_dot(y.clone(), p.clone()),
            x.clone().term_stepped().term_dot(y.clone().term_stepped(), p.clone()),
            Some((x.clone().term_stepped(), y.clone().term_stepped())),
        ),
        (
            y.clone().term_dot(x.clone(), p.clone()),
            y.clone().term_stepped().term_dot(x.clone().term_stepped(), p),
            Some((y.term_stepped(), x.clone().term_stepped())),
        ),
    ];

    for (summed_term, tile, prod_parts) in forms {
        let mut conds = vec![
            Fact::eq(t.clone(), summed_term),
            rel("summed", vec![t.clone()]),
            Fact::expr(scales_call(
                x.clone(),
                k.clone(),
                name.clone(),
                e.clone(),
                s.clone(),
                at.clone(),
            )),
        ];
        conds.extend(lifted_facts.clone());

        let mut step_facts = vec![Fact::eq(stepped.clone(), t.clone().term_stepped())];
        step_facts.extend(conds.clone());
        let mut step_actions = vec![
            Action::union(
                stepped.clone(),
                rescaled(0, k.clone().term_stepped()).term_binary(
                    Expr::str_lit("add"),
                    tile.clone(),
                    added.clone(),
                ),
            ),
            Action::set("rescaled_by", vec![stepped.clone()], correction(0, k.clone().term_stepped())),
        ];
        match prod_parts {
            None => {
                step_actions.push(Action::set("summand", vec![stepped.clone()], tile));
                step_actions.push(Action::set(
                    "summed_terms",
                    vec![stepped.clone()],
                    x.clone().term_stepped(),
                ));
            }
            Some((w_lhs, w_rhs)) => {
                step_actions.push(Action::set("weighed", vec![stepped.clone()], w_lhs));
                step_actions.push(Action::set("weighted", vec![stepped.clone()], w_rhs));
            }
        }
        rules.push(RuleSpec::rule(step_facts, step_actions));

        let mut merge_facts = vec![Fact::eq(merged.clone(), t.clone().term_merged())];
        merge_facts.extend(conds.clone());
        rules.push(RuleSpec::rule(
            merge_facts,
            vec![
                Action::union(
                    merged.clone(),
                    rescaled(0, k.clone().term_merged()).term_binary(
                        Expr::str_lit("add"),
                        rescaled(1, k.clone().term_merged()),
                        added.clone(),
                    ),
                ),
                Action::set("merge_factors", vec![merged.clone()], correction(0, k.clone().term_merged())),
                Action::set("merge_second", vec![merged.clone()], correction(1, k.clone().term_merged())),
            ],
        ));

        rules.push(RuleSpec::rewrite(
            t.clone().term_finished(),
            Expr::term_state(i.clone(), Expr::int(0)),
            conds,
        ));
    }

    RulesetSpec {
        name: if rescaling { "decoupled rescaled" } else { "decoupled" },
        egglog_id: if rescaling { "rs_decoupled_rescaled" } else { "rs_decoupled" },
        rounding: RoundingClass::Reorders,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "online walk decoupling",
            rules,
        }],
    }
}

/// Chan-Golub-LeVeque central second-moment rulesets (`derive_moments.py`).
pub fn moment_rulesets() -> (RulesetSpec, RulesetSpec, RulesetSpec) {
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let w = Expr::var("w");
    let mask = Expr::var("mask");
    let ind = Expr::var("ind");
    let t = Expr::var("t");
    let u = Expr::var("u");
    let n = Expr::var("n");
    let s = Expr::var("s");
    let sx = Expr::var("sx");
    let sy = Expr::var("sy");
    let d = Expr::var("d");
    let c = Expr::var("c");
    let mu = Expr::var("mu");
    let dx = Expr::var("dx");
    let dy = Expr::var("dy");
    let pair = Expr::var("pair");
    let m = Expr::var("m");
    let layout = Expr::var("layout");
    let p = Expr::var("p");
    let q = Expr::var("q");
    let a = Expr::var("a");
    let sign = Expr::var("sign");
    let axes = Expr::var("axes");

    let zero_guarded = |kept: Expr, cnt: Expr, zv: Expr, cv: Expr, pv: Expr| -> [Expr; 5] {
        [
            cnt.clone().term_compare(Expr::str_lit("gt"), zv.clone(), pv.clone()).term_select(cv.clone(), kept.clone()),
            zv.clone().term_compare(Expr::str_lit("lt"), cnt.clone(), pv.clone()).term_select(cv.clone(), kept.clone()),
            cnt.clone().term_compare(Expr::str_lit("ne"), zv.clone(), pv.clone()).term_select(cv.clone(), kept.clone()),
            cnt.clone().term_compare(Expr::str_lit("eq"), zv.clone(), pv.clone()).term_select(kept.clone(), cv.clone()),
            zv.term_compare(Expr::str_lit("eq"), cnt, pv).term_select(kept, cv),
        ]
    };

    let mut mw = vec![
        RuleSpec::rule(vec![Fact::eq(t.clone(), x.clone().term_shaped(layout.clone(), p.clone())), rel("unit_array", vec![x.clone()])], vec![act_rel("unit_array", vec![t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), x.clone().term_convert(p.clone())), rel("unit_array", vec![x.clone()])], vec![act_rel("unit_array", vec![t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), x.clone().term_shaped(layout.clone(), p.clone())), rel("positive_guard", vec![x.clone()])], vec![act_rel("positive_guard", vec![t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), x.clone().term_convert(p.clone())), rel("positive_guard", vec![x.clone()])], vec![act_rel("positive_guard", vec![t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), x.clone().term_shaped(layout.clone(), p.clone())), rel("boolean", vec![x.clone()])], vec![act_rel("boolean", vec![t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), mask.clone().term_convert(p.clone())), rel("boolean", vec![mask.clone()])], vec![act_rel("indicator", vec![t.clone(), mask.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), mask.clone().term_select(z.clone(), x.clone())), rel("boolean", vec![mask.clone()]), rel("zero", vec![z.clone()]), rel("unit_array", vec![x.clone()])], vec![act_rel("indicator", vec![t.clone(), mask.clone()])]),
        RuleSpec::rule(
            vec![Fact::eq(n.clone(), w.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), rel("local", vec![w.clone()]), rel("nonnegative", vec![w.clone()]), Fact::eq(walked(w.clone()), a.clone()), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()]))],
            vec![act_rel("counts", vec![n.clone(), w.clone(), a.clone()]), act_rel("safe_count", vec![n.clone(), n.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(n.clone(), ind.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), rel("indicator", vec![ind, mask.clone()]), rel("local", vec![mask.clone()]), Fact::eq(walked(mask.clone()), a.clone()), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()]))],
            vec![act_rel("masked_counts", vec![n.clone(), mask.clone(), a.clone()]), act_rel("safe_count", vec![n.clone(), n.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(s.clone(), w.clone().term_binary(Expr::str_lit("mul"), x.clone(), q.clone()).term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), rel("local", vec![x.clone()]), rel("local", vec![w.clone()]), Fact::eq(walked(x.clone()), a.clone()), Fact::eq(walked(w.clone()), a.clone()), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()]))],
            vec![act_rel("first_sum", vec![s.clone(), x.clone(), w.clone(), a.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(s.clone(), x.clone().term_binary(Expr::str_lit("mul"), w.clone(), q.clone()).term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), rel("local", vec![x.clone()]), rel("local", vec![w.clone()]), Fact::eq(walked(x.clone()), a.clone()), Fact::eq(walked(w.clone()), a.clone()), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()]))],
            vec![act_rel("first_sum", vec![s.clone(), x.clone(), w.clone(), a.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(s.clone(), mask.clone().term_select(z.clone(), x.clone()).term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), rel("boolean", vec![mask.clone()]), rel("zero", vec![z.clone()]), rel("local", vec![x.clone()]), rel("local", vec![mask.clone()]), Fact::eq(walked(x.clone()), a.clone()), Fact::eq(walked(mask.clone()), a.clone()), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()]))],
            vec![act_rel("masked_first_sum", vec![s.clone(), x.clone(), mask.clone(), a.clone()])],
        ),
        RuleSpec::rule(vec![Fact::eq(t.clone(), n.clone().term_shaped(layout.clone(), p.clone())), rel("counts", vec![n.clone(), w.clone(), a.clone()]), rel("inserts_axis", vec![p.clone(), a.clone()])], vec![act_rel("count_lifted", vec![t.clone(), n.clone(), a.clone()]), act_rel("safe_count", vec![t.clone(), t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), n.clone().term_shaped(layout.clone(), p.clone())), rel("masked_counts", vec![n.clone(), mask.clone(), a.clone()]), rel("inserts_axis", vec![p.clone(), a.clone()])], vec![act_rel("count_lifted", vec![t.clone(), n.clone(), a.clone()]), act_rel("safe_count", vec![t.clone(), t.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), d.clone().term_shaped(layout.clone(), p.clone())), rel("safe_count", vec![d.clone(), n.clone()]), rel("inserts_axis", vec![p.clone(), a.clone()])], vec![act_rel("safe_count_lifted", vec![t.clone(), n.clone(), a.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), d.clone().term_shaped(layout.clone(), p.clone())), rel("guarded_count", vec![d.clone(), n.clone()]), rel("inserts_axis", vec![p.clone(), a.clone()])], vec![act_rel("guarded_count_lifted", vec![t.clone(), n.clone(), a.clone()])]),
        RuleSpec::rule(vec![rel("count_lifted", vec![c.clone(), n.clone(), a.clone()]), rel("safe_count", vec![d.clone(), c.clone()])], vec![act_rel("safe_count_lifted", vec![d.clone(), n.clone(), a.clone()])]),
        RuleSpec::rule(vec![rel("count_lifted", vec![c.clone(), n.clone(), a.clone()]), rel("guarded_count", vec![d.clone(), c.clone()])], vec![act_rel("guarded_count_lifted", vec![d.clone(), n.clone(), a.clone()])]),
        RuleSpec::rule(vec![Fact::eq(d.clone(), c.clone().term_shaped(Expr::str_lit("squeeze"), p.clone())), rel("count_lifted", vec![c.clone(), n.clone(), a.clone()]), Fact::eq(shape(d.clone()), shape(n.clone()))], vec![act_rel("safe_count", vec![d.clone(), n.clone()])]),
        RuleSpec::rule(vec![Fact::eq(d.clone(), c.clone().term_shaped(Expr::str_lit("squeeze"), p.clone())), rel("guarded_count_lifted", vec![c.clone(), n.clone(), a.clone()]), Fact::eq(shape(d.clone()), shape(n.clone()))], vec![act_rel("guarded_count", vec![d.clone(), n.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), s.clone().term_shaped(layout.clone(), p.clone())), rel("first_sum", vec![s.clone(), x.clone(), w.clone(), a.clone()]), rel("inserts_axis", vec![p.clone(), a.clone()])], vec![act_rel("first_lifted", vec![t.clone(), s.clone(), x.clone(), w.clone(), a.clone()])]),
        RuleSpec::rule(vec![Fact::eq(t.clone(), s.clone().term_shaped(layout.clone(), p.clone())), rel("masked_first_sum", vec![s.clone(), x.clone(), mask.clone(), a.clone()]), rel("inserts_axis", vec![p.clone(), a.clone()])], vec![act_rel("masked_first_lifted", vec![t.clone(), s.clone(), x.clone(), mask.clone(), a.clone()])]),
    ];

    for guard in zero_guarded(n.clone(), n.clone(), z.clone(), c.clone(), p.clone()) {
        mw.push(RuleSpec::rule(
            vec![Fact::eq(d.clone(), guard.clone()), rel("safe_count", vec![n.clone(), n.clone()]), rel("zero", vec![z.clone()])],
            vec![act_rel("safe_count", vec![d.clone(), n.clone()])],
        ));
        mw.push(RuleSpec::rule(
            vec![Fact::eq(d.clone(), guard), rel("safe_count", vec![n.clone(), n.clone()]), rel("zero", vec![z.clone()]), rel("positive_guard", vec![c.clone()])],
            vec![act_rel("guarded_count", vec![d.clone(), n.clone()])],
        ));
    }

    // Means (weighted + masked)
    for (ref_v, cnt_r, fst_r, lft_r, mean_r, m_lft_r) in [
        (&w, "counts", "first_sum", "first_lifted", "mean_of", "mean_lifted"),
        (&mask, "masked_counts", "masked_first_sum", "masked_first_lifted", "masked_mean_of", "masked_mean_lifted"),
    ] {
        let given_f = rel(mean_r, vec![mu.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()]);
        let bcast_f = rel(m_lft_r, vec![mu.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()]);
        let placed_a = act_rel(m_lft_r, vec![t.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()]);
        let same = Fact::eq(shape(s.clone()), shape(n.clone()));
        mw.extend([
            RuleSpec::rule(
                vec![Fact::eq(mu.clone(), s.clone().term_binary(Expr::str_lit("div"), d.clone(), p.clone())), rel(fst_r, vec![s.clone(), x.clone(), ref_v.clone(), a.clone()]), rel(cnt_r, vec![n.clone(), ref_v.clone(), a.clone()]), rel("safe_count", vec![d.clone(), n.clone()]), same.clone()],
                vec![act_rel(mean_r, vec![mu.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()])],
            ),
            RuleSpec::rule(
                vec![given_f.clone(), Fact::eq(shape(mu.clone()), Expr::vec_empty())],
                vec![act_rel(m_lft_r, vec![mu.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), mu.clone().term_shaped(layout.clone(), p.clone())), given_f.clone(), rel("inserts_axis", vec![p.clone(), a.clone()])],
                vec![placed_a.clone()],
            ),
            RuleSpec::rule(
                vec![Fact::eq(mu.clone(), c.clone().term_binary(Expr::str_lit("div"), d.clone(), p.clone())), rel(lft_r, vec![c.clone(), s.clone(), x.clone(), ref_v.clone(), a.clone()]), rel("safe_count_lifted", vec![d.clone(), n.clone(), a.clone()]), rel(cnt_r, vec![n.clone(), ref_v.clone(), a.clone()]), same],
                vec![act_rel(m_lft_r, vec![mu.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()])],
            ),
            RuleSpec::rule(
                vec![Fact::eq(t.clone(), mu.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), p.clone())), bcast_f, rel("identity_broadcast", vec![p.clone()]), Fact::eq(shape(t.clone()), shape(x.clone()))],
                vec![placed_a],
            ),
        ]);
        for guard in zero_guarded(mu.clone(), n.clone(), z.clone(), c.clone(), p.clone()) {
            mw.push(RuleSpec::rule(
                vec![Fact::eq(t.clone(), guard), given_f.clone(), rel("zero", vec![z.clone()]), rel("zero", vec![c.clone()])],
                vec![act_rel(mean_r, vec![t.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()])],
            ));
        }
    }

    // Centered differences, squares/products, weighted terms, central second sums
    mw.push(RuleSpec::rule(
        vec![
            Fact::eq(t.clone(), mask.clone().term_select(z.clone(), dx.clone())),
            Fact::eq(pair.clone(), t.clone().term_unary(Expr::str_lit("square"), p.clone())),
            rel("boolean", vec![mask.clone()]),
            rel("zero", vec![z.clone()]),
            rel("masked_centered", vec![dx.clone(), x.clone(), sx.clone(), n.clone(), mask.clone(), a.clone(), sign.clone()]),
        ],
        vec![act_rel("masked_weighted_central", vec![pair.clone(), sx.clone(), sx.clone(), n.clone(), x.clone(), x.clone(), mask.clone(), z.clone(), a.clone(), Expr::int(1)])],
    ));

    for (m_lft_r, ctr_r, pair_r, ref_v) in [
        ("mean_lifted", "centered", "centered_pair", &w),
        ("masked_mean_lifted", "masked_centered", "masked_centered_pair", &mask),
    ] {
        for (diff_expr, sgn) in [
            (x.clone().term_binary(Expr::str_lit("sub"), mu.clone(), p.clone()), 1i64),
            (mu.clone().term_binary(Expr::str_lit("sub"), x.clone(), p.clone()), -1i64),
        ] {
            mw.push(RuleSpec::rule(
                vec![
                    Fact::eq(dx.clone(), diff_expr),
                    rel(m_lft_r, vec![mu.clone(), s.clone(), n.clone(), x.clone(), ref_v.clone(), a.clone()]),
                    Fact::eq(shape(dx.clone()), shape(x.clone())),
                ],
                vec![act_rel(ctr_r, vec![dx.clone(), x.clone(), s.clone(), n.clone(), ref_v.clone(), a.clone(), Expr::int(sgn)])],
            ));
        }
        for (sq_expr, need_sq) in [
            (dx.clone().term_unary(Expr::str_lit("square"), p.clone()), false),
            (dx.clone().term_unary(Expr::str_lit("integer_pow"), p.clone()), true),
        ] {
            let mut cf = vec![Fact::eq(pair.clone(), sq_expr)];
            if need_sq {
                cf.push(rel("is_square", vec![p.clone()]));
            }
            cf.push(rel(ctr_r, vec![dx.clone(), x.clone(), sx.clone(), n.clone(), ref_v.clone(), a.clone(), sign.clone()]));
            mw.push(RuleSpec::rule(
                cf,
                vec![act_rel(pair_r, vec![pair.clone(), sx.clone(), sx.clone(), n.clone(), x.clone(), x.clone(), ref_v.clone(), a.clone(), Expr::int(1)])],
            ));
        }
        for s1 in [1i64, -1i64] {
            for s2 in [1i64, -1i64] {
                mw.push(RuleSpec::rule(
                    vec![
                        Fact::eq(pair.clone(), dx.clone().term_binary(Expr::str_lit("mul"), dy.clone(), p.clone())),
                        rel(ctr_r, vec![dx.clone(), x.clone(), sx.clone(), n.clone(), ref_v.clone(), a.clone(), Expr::int(s1)]),
                        rel(ctr_r, vec![dy.clone(), y.clone(), sy.clone(), n.clone(), ref_v.clone(), a.clone(), Expr::int(s2)]),
                    ],
                    vec![act_rel(pair_r, vec![pair.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), ref_v.clone(), a.clone(), Expr::int(s1 * s2)])],
                ));
            }
        }
    }

    let mul_e = |l: Expr, r: Expr, pv: Expr| l.term_binary(Expr::str_lit("mul"), r, pv);
    for s1 in [1i64, -1i64] {
        for s2 in [1i64, -1i64] {
            for prod in [
                mul_e(mul_e(w.clone(), dx.clone(), q.clone()), dy.clone(), p.clone()),
                mul_e(mul_e(dx.clone(), w.clone(), q.clone()), dy.clone(), p.clone()),
                mul_e(dx.clone(), mul_e(w.clone(), dy.clone(), q.clone()), p.clone()),
                mul_e(dx.clone(), mul_e(dy.clone(), w.clone(), q.clone()), p.clone()),
            ] {
                mw.push(RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), prod),
                        rel("centered", vec![dx.clone(), x.clone(), sx.clone(), n.clone(), w.clone(), a.clone(), Expr::int(s1)]),
                        rel("centered", vec![dy.clone(), y.clone(), sy.clone(), n.clone(), w.clone(), a.clone(), Expr::int(s2)]),
                    ],
                    vec![act_rel("weighted_central", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), Expr::int(s1 * s2)])],
                ));
            }
        }
    }

    mw.extend([
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), mul_e(w.clone(), pair.clone(), p.clone())), rel("centered_pair", vec![pair.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()])],
            vec![act_rel("weighted_central", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), mul_e(pair.clone(), w.clone(), p.clone())), rel("centered_pair", vec![pair.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()])],
            vec![act_rel("weighted_central", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), mask.clone().term_select(z.clone(), pair.clone())), rel("boolean", vec![mask.clone()]), rel("zero", vec![z.clone()]), rel("masked_centered_pair", vec![pair, sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), mask.clone(), a.clone(), sign.clone()])],
            vec![act_rel("masked_weighted_central", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), mask.clone(), z.clone(), a.clone(), sign.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(m.clone(), t.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()])), rel("weighted_central", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()])],
            vec![act_rel("summed", vec![m.clone()]), act_rel("central_moment", vec![m.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()])],
        ),
        RuleSpec::rule(
            vec![Fact::eq(m.clone(), t.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())), Fact::eq(axes.clone(), Expr::vec_of(vec![a.clone()])), rel("masked_weighted_central", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), mask.clone(), z.clone(), a.clone(), sign.clone()])],
            vec![act_rel("summed", vec![m.clone()]), act_rel("masked_central_moment", vec![m.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), mask.clone(), z.clone(), a.clone(), sign.clone()])],
        ),
        RuleSpec::rule(
            vec![rel("central_moment", vec![m.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), sign.clone()]), Fact::eq(shape(w.clone()), shape(x.clone())), Fact::eq(shape(y.clone()), shape(x.clone()))],
            vec![act_rel("moment_second_of", vec![m.clone(), sx.clone(), sy.clone(), n.clone(), a.clone(), sign.clone()])],
        ),
        RuleSpec::rule(
            vec![rel("masked_central_moment", vec![m.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), mask.clone(), z.clone(), a.clone(), sign.clone()]), Fact::eq(shape(mask.clone()), shape(x.clone())), Fact::eq(shape(y.clone()), shape(x.clone()))],
            vec![act_rel("moment_second_of", vec![m, sx.clone(), sy.clone(), n.clone(), a.clone(), sign.clone()])],
        ),
    ]);

    let moment_walking = RulesetSpec {
        name: "moment walking",
        egglog_id: "rs_moment_walking",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "central moment recognition",
            rules: mw,
        }],
    };

    let to = Expr::var("to");
    let at = Expr::var("at");
    let moment_shapes = RulesetSpec {
        name: "moment shapes",
        egglog_id: "rs_moment_shapes",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "moment broadcast shapes",
            rules: vec![
                RuleSpec::rule(
                    vec![Fact::eq(y.clone(), x.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), Expr::call("filled", vec![to.clone()])))],
                    vec![Action::set("shape", vec![y.clone()], to.clone())],
                ),
                RuleSpec::rule(
                    vec![Fact::eq(y.clone(), x.clone().term_shaped(Expr::str_lit("broadcast_in_dim"), Expr::call("unreduced", vec![to.clone(), at])))],
                    vec![Action::set("shape", vec![y.clone()], to)],
                ),
            ],
        }],
    };

    // moment_decoupled (Chan-Golub-LeVeque join)
    let to_x = Expr::var("to_x");
    let to_n = Expr::var("to_n");
    let i = Expr::var("i");
    let i_n = Expr::var("i_n");
    let i_sx = Expr::var("i_sx");
    let i_sy = Expr::var("i_sy");
    let z_n = Expr::var("z_n");
    let o_n = Expr::var("o_n");
    let fill_n = Expr::var("fill_n");
    let lift_x = Expr::var("lift_x");
    let added = Expr::var("added");
    let subtracted = Expr::var("subtracted");
    let multiplied = Expr::var("multiplied");
    let divided = Expr::var("divided");
    let greater = Expr::var("greater");

    let zero_n = Expr::term_literal(z_n.clone()).term_shaped(Expr::str_lit("broadcast_in_dim"), fill_n.clone());
    let one_n = Expr::term_literal(o_n.clone()).term_shaped(Expr::str_lit("broadcast_in_dim"), fill_n.clone());
    let slots = vec![
        Fact::eq(i.clone(), Expr::call("slot", vec![t.clone()])),
        Fact::eq(i_n.clone(), Expr::call("slot", vec![n.clone()])),
        Fact::eq(i_sx.clone(), Expr::call("slot", vec![sx.clone()])),
        Fact::eq(i_sy.clone(), Expr::call("slot", vec![sy.clone()])),
        Fact::eq(z_n, Expr::call("zero_of", vec![n.clone()])),
        Fact::eq(o_n, Expr::call("one_of", vec![n.clone()])),
        Fact::eq(to_n.clone(), shape(n.clone())),
        Fact::eq(fill_n, Expr::call("filled", vec![to_n])),
        Fact::eq(added.clone(), stock("add")),
        Fact::eq(subtracted.clone(), stock("sub")),
        Fact::eq(multiplied.clone(), stock("mul")),
        Fact::eq(divided.clone(), stock("div")),
        Fact::eq(greater.clone(), Expr::call("comp_gt", vec![])),
    ];

    let plus = |l: Expr, r: Expr| l.term_binary(Expr::str_lit("add"), r, added.clone());
    let minus = |l: Expr, r: Expr| l.term_binary(Expr::str_lit("sub"), r, subtracted.clone());
    let times = |l: Expr, r: Expr| l.term_binary(Expr::str_lit("mul"), r, multiplied.clone());
    let mean = |tot: Expr, cnt: Expr| {
        let held = cnt
            .clone()
            .term_compare(Expr::str_lit("gt"), zero_n.clone(), greater.clone())
            .term_select(one_n.clone(), cnt);
        tot.term_binary(Expr::str_lit("div"), held, divided.clone())
    };
    let state4 = |side_i: i64| -> [Expr; 4] {
        [
            Expr::term_state(i.clone(), Expr::int(side_i)),
            Expr::term_state(i_n.clone(), Expr::int(side_i)),
            Expr::term_state(i_sx.clone(), Expr::int(side_i)),
            Expr::term_state(i_sy.clone(), Expr::int(side_i)),
        ]
    };
    let join_cgl = |first: [Expr; 4], second: [Expr; 4], sgn: i64| {
        let [t0, n0, x0, y0] = first;
        let [t1, n1, x1, y1] = second;
        let dx_m = minus(mean(x1, n1.clone()), mean(x0, n0.clone()));
        let dy_m = minus(mean(y1, n1.clone()), mean(y0, n0.clone()));
        let cross = times(times(dx_m, dy_m), times(mean(n0.clone(), plus(n0, n1.clone())), n1));
        let both = plus(t0, t1);
        if sgn == 1 {
            plus(both, cross)
        } else {
            minus(both, cross)
        }
    };
    let lifted_mean = |tot: Expr| mean(tot, n.clone()).term_shaped(Expr::str_lit("broadcast_in_dim"), lift_x.clone());

    let mut md = vec![RuleSpec::rewrite(
        t.clone().term_finished(),
        Expr::term_state(i.clone(), Expr::int(0)),
        vec![
            rel("moment_second_of", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), a.clone(), sign]),
            Fact::eq(i.clone(), Expr::call("slot", vec![t.clone()])),
        ],
    )];

    for sgn in [1i64, -1i64] {
        let mut shared = vec![rel(
            "moment_second_of",
            vec![t.clone(), sx.clone(), sy.clone(), n.clone(), a.clone(), Expr::int(sgn)],
        )];
        shared.extend(slots.clone());
        let mut tiled = vec![
            Fact::eq(t.clone(), u.clone().term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone())),
            Fact::eq(to_x.clone(), shape(x.clone())),
            Fact::eq(shape(y.clone()), to_x.clone()),
            Fact::eq(lift_x.clone(), Expr::call("unreduced", vec![to_x.clone(), a.clone()])),
        ];
        tiled.extend(shared.clone());

        let dx_t = minus(x.clone(), lifted_mean(sx.clone()));
        let dy_t = if sgn == 1 {
            minus(y.clone(), lifted_mean(sy.clone()))
        } else {
            minus(lifted_mean(sy.clone()), y.clone())
        };
        let tile_specs = [
            (
                times(times(w.clone(), dx_t.clone()), dy_t.clone()),
                rel("central_moment", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), w.clone(), a.clone(), Expr::int(sgn)]),
                Fact::eq(shape(w.clone()), to_x.clone()),
            ),
            (
                times(mask.clone().term_select(z.clone(), dx_t), mask.clone().term_select(z.clone(), dy_t)),
                rel("masked_central_moment", vec![t.clone(), sx.clone(), sy.clone(), n.clone(), x.clone(), y.clone(), mask.clone(), z.clone(), a.clone(), Expr::int(sgn)]),
                Fact::eq(shape(mask.clone()), to_x.clone()),
            ),
        ];
        for (summand_e, fact_e, placed_e) in tile_specs {
            let tile = [
                summand_e.term_reduce(Expr::str_lit("sum"), axes.clone(), p.clone()),
                n.clone(),
                sx.clone(),
                sy.clone(),
            ];
            let mut when = vec![fact_e, placed_e];
            when.extend(tiled.clone());
            md.push(RuleSpec::rewrite(
                t.clone().term_stepped(),
                join_cgl(state4(0), tile, sgn),
                when,
            ));
        }
        md.push(RuleSpec::rewrite(
            t.clone().term_merged(),
            join_cgl(state4(0), state4(1), sgn),
            shared,
        ));
    }

    let moment_decoupled = RulesetSpec {
        name: "moment decoupled",
        egglog_id: "rs_moment_decoupled",
        rounding: RoundingClass::Reorders,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "Chan-Golub-LeVeque central second-moment decoupling",
            rules: md,
        }],
    };
    (moment_walking, moment_shapes, moment_decoupled)
}
