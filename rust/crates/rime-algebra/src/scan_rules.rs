//! Single-source-of-truth Rust rule definitions for linear-recurrence / chunked-scan derivation
//! (`linear_scan.py`: `Token`, `Affine`, and `Chunk` languages + WY/substitution/doubling laws).

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleFamilySpec, RuleSpec, RulesetSpec};

fn tok_times(a: Expr, b: Expr) -> Expr {
    Expr::call("TokenTimes", vec![a, b])
}

fn tok_plus(a: Expr, b: Expr) -> Expr {
    Expr::call("TokenPlus", vec![a, b])
}

fn tok_scalar(a: Expr) -> Expr {
    Expr::call("TokenScalar", vec![a])
}

fn tok_col(a: Expr) -> Expr {
    Expr::call("TokenColumn", vec![a])
}

fn tok_row(a: Expr) -> Expr {
    Expr::call("TokenRow", vec![a])
}

fn tok_read(v: Expr, m: Expr) -> Expr {
    Expr::call("TokenRead", vec![v, m])
}

fn tok_applied(m: Expr, v: Expr) -> Expr {
    Expr::call("TokenApplied", vec![m, v])
}

fn tok_free(t: Expr) -> Fact {
    Fact::expr(Expr::call("free", vec![t]))
}

/// Token affine recognition ruleset (`linear_scan._token_rules` / `_coupled_rules`).
pub fn token_affine_ruleset(coupled: bool) -> RulesetSpec {
    let a = Expr::var("a");
    let b = Expr::var("b");
    let c = Expr::var("c");
    let e = Expr::var("e");
    let m = Expr::var("m");
    let x = Expr::var("x");
    let y = Expr::var("y");
    let z = Expr::var("z");
    let lam = Expr::var("lam");
    let s = Expr::var("s");
    let t = Expr::var("t");
    let index = Expr::var("index");
    let number = Expr::var("number");
    let h = Expr::call("TokenState", vec![]);
    let second_state = Expr::call("TokenSecond", vec![]);
    let zero = Expr::call("TokenZero", vec![]);

    let mut rules = vec![
        RuleSpec::birewrite(tok_times(a.clone(), b.clone()), tok_times(b.clone(), a.clone()), vec![]),
        RuleSpec::birewrite(
            tok_times(tok_times(a.clone(), b.clone()), c.clone()),
            tok_times(a.clone(), tok_times(b.clone(), c.clone())),
            vec![],
        ),
        RuleSpec::birewrite(tok_plus(a.clone(), b.clone()), tok_plus(b.clone(), a.clone()), vec![]),
        RuleSpec::birewrite(
            tok_plus(tok_plus(a.clone(), b.clone()), c.clone()),
            tok_plus(a.clone(), tok_plus(b.clone(), c.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_times(a.clone(), tok_plus(b.clone(), c.clone())),
            tok_plus(tok_times(a.clone(), b.clone()), tok_times(a.clone(), c.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_read(c.clone(), tok_plus(a.clone(), b.clone())),
            tok_plus(tok_read(c.clone(), a.clone()), tok_read(c.clone(), b.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_read(tok_plus(a.clone(), b.clone()), m.clone()),
            tok_plus(tok_read(a.clone(), m.clone()), tok_read(b.clone(), m.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_read(c.clone(), tok_times(tok_scalar(x.clone()), m.clone())),
            tok_times(tok_scalar(x.clone()), tok_read(c.clone(), m.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_read(tok_times(tok_scalar(x.clone()), c.clone()), m.clone()),
            tok_times(tok_scalar(x.clone()), tok_read(c.clone(), m.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_read(c.clone(), tok_times(tok_col(a.clone()), m.clone())),
            tok_read(tok_times(c.clone(), a.clone()), m.clone()),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_read(c.clone(), tok_times(tok_row(a.clone()), m.clone())),
            tok_times(a.clone(), tok_read(c.clone(), m.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_applied(tok_times(tok_scalar(x.clone()), m.clone()), c.clone()),
            tok_times(tok_scalar(x.clone()), tok_applied(m.clone(), c.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_applied(m.clone(), tok_times(tok_scalar(x.clone()), c.clone())),
            tok_times(tok_scalar(x.clone()), tok_applied(m.clone(), c.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_applied(tok_times(tok_row(a.clone()), m.clone()), c.clone()),
            tok_applied(m.clone(), tok_times(c.clone(), a.clone())),
            vec![],
        ),
        RuleSpec::birewrite(
            tok_applied(tok_times(tok_col(a.clone()), m.clone()), c.clone()),
            tok_times(a.clone(), tok_applied(m.clone(), c.clone())),
            vec![],
        ),
    ];

    for wrap_op in ["TokenScalar", "TokenColumn", "TokenRow"] {
        let w = |v: Expr| Expr::call(wrap_op, vec![v]);
        rules.extend([
            RuleSpec::birewrite(w(tok_times(a.clone(), b.clone())), tok_times(w(a.clone()), w(b.clone())), vec![]),
            RuleSpec::birewrite(w(tok_plus(a.clone(), b.clone())), tok_plus(w(a.clone()), w(b.clone())), vec![]),
            RuleSpec::birewrite(Expr::call("TokenExp", vec![w(a.clone())]), w(Expr::call("TokenExp", vec![a.clone()])), vec![]),
            RuleSpec::birewrite(Expr::call("TokenExp2", vec![w(a.clone())]), w(Expr::call("TokenExp2", vec![a.clone()])), vec![]),
        ]);
    }
    rules.push(RuleSpec::birewrite(tok_col(tok_scalar(x.clone())), tok_scalar(x.clone()), vec![]));
    rules.push(RuleSpec::birewrite(tok_row(tok_scalar(x.clone())), tok_scalar(x.clone()), vec![]));

    // Freeness propagation
    for leaf in [
        Expr::call("TokenValue", vec![index]),
        Expr::call("TokenLiteral", vec![number]),
        zero.clone(),
    ] {
        rules.push(RuleSpec::rule(
            vec![Fact::eq(t.clone(), leaf)],
            vec![Action::expr(Expr::call("free", vec![t.clone()]))],
        ));
    }
    for unary_op in ["TokenScalar", "TokenColumn", "TokenRow", "TokenExp", "TokenExp2"] {
        rules.push(RuleSpec::rule(
            vec![Fact::eq(t.clone(), Expr::call(unary_op, vec![a.clone()])), tok_free(a.clone())],
            vec![Action::expr(Expr::call("free", vec![t.clone()]))],
        ));
    }
    for bin_expr in [
        tok_times(a.clone(), b.clone()),
        tok_plus(a.clone(), b.clone()),
        tok_read(a.clone(), b.clone()),
        tok_applied(a.clone(), b.clone()),
    ] {
        rules.push(RuleSpec::rule(
            vec![Fact::eq(t.clone(), bin_expr), tok_free(a.clone()), tok_free(b.clone())],
            vec![Action::expr(Expr::call("free", vec![t.clone()]))],
        ));
    }

    // Affine forms
    for (base2, exp_op) in [(0i64, "TokenExp"), (1i64, "TokenExp2")] {
        let pow = |v: Expr| Expr::call(exp_op, vec![v]);
        for (per_key, wrap_op) in [(0i64, "TokenScalar"), (1i64, "TokenColumn")] {
            let decayed = tok_times(Expr::call(wrap_op, vec![pow(z.clone())]), h.clone());
            let rank1 = tok_times(tok_col(a.clone()), tok_row(b.clone()));
            rules.extend([
                RuleSpec::rule(
                    vec![Fact::eq(t.clone(), tok_plus(decayed.clone(), rank1.clone())), tok_free(z.clone()), tok_free(a.clone()), tok_free(b.clone())],
                    vec![Action::union(
                        Expr::call("form_of", vec![t.clone()]),
                        Expr::call("AffineDecayed", vec![Expr::int(base2), Expr::int(per_key), z.clone(), a.clone(), b.clone()]),
                    )],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), tok_plus(tok_times(decayed.clone(), tok_row(pow(x.clone()))), rank1.clone())),
                        tok_free(z.clone()), tok_free(x.clone()), tok_free(a.clone()), tok_free(b.clone()),
                    ],
                    vec![Action::union(
                        Expr::call("form_of", vec![t.clone()]),
                        Expr::call("AffineDecayedAcross", vec![Expr::int(base2), Expr::int(per_key), z.clone(), x.clone(), a.clone(), b.clone()]),
                    )],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), tok_plus(decayed.clone(), tok_times(tok_col(a.clone()), tok_row(tok_plus(b.clone(), tok_read(c.clone(), decayed.clone())))))),
                        tok_free(z.clone()), tok_free(a.clone()), tok_free(b.clone()), tok_free(c.clone()),
                    ],
                    vec![Action::union(
                        Expr::call("form_of", vec![t.clone()]),
                        Expr::call("AffineCorrected", vec![Expr::int(base2), Expr::int(per_key), z.clone(), a.clone(), b.clone(), c.clone()]),
                    )],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), tok_plus(decayed.clone(), tok_times(tok_col(a.clone()), tok_row(tok_plus(b.clone(), tok_read(c.clone(), h.clone())))))),
                        tok_free(z.clone()), tok_free(a.clone()), tok_free(b.clone()), tok_free(c.clone()),
                    ],
                    vec![Action::union(
                        Expr::call("form_of", vec![t.clone()]),
                        Expr::call("AffineCorrectedBefore", vec![Expr::int(base2), Expr::int(per_key), z.clone(), a.clone(), b.clone(), c.clone()]),
                    )],
                ),
                RuleSpec::rule(
                    vec![
                        Fact::eq(t.clone(), tok_plus(tok_plus(decayed, tok_times(tok_col(e.clone()), tok_row(tok_read(c.clone(), h.clone())))), rank1)),
                        tok_free(z.clone()), tok_free(a.clone()), tok_free(b.clone()), tok_free(c.clone()), tok_free(e.clone()),
                    ],
                    vec![Action::union(
                        Expr::call("form_of", vec![t.clone()]),
                        Expr::call("AffineErasedBefore", vec![Expr::int(base2), Expr::int(per_key), z.clone(), e.clone(), c.clone(), a.clone(), b.clone()]),
                    )],
                ),
            ]);
        }
        if coupled {
            let written = tok_times(tok_col(a.clone()), tok_row(tok_plus(b.clone(), tok_read(c.clone(), h.clone()))));
            let second_expr = tok_plus(tok_times(tok_scalar(pow(z.clone())), second_state.clone()), written);
            let first_expr = tok_plus(tok_times(tok_scalar(pow(y.clone())), h.clone()), tok_times(tok_scalar(lam.clone()), s.clone()));
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(t.clone(), Expr::call("TokenPair", vec![first_expr, s.clone()])),
                    Fact::eq(s.clone(), second_expr),
                    tok_free(y.clone()), tok_free(z.clone()), tok_free(lam.clone()),
                    tok_free(a.clone()), tok_free(b.clone()), tok_free(c.clone()),
                ],
                vec![Action::union(
                    Expr::call("form_of", vec![t.clone()]),
                    Expr::call("AffineCoupled", vec![Expr::int(base2), y.clone(), lam.clone(), z.clone(), a.clone(), b.clone(), c.clone()]),
                )],
            ));
        }
    }

    rules.extend([
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), tok_read(a.clone(), h.clone())), tok_free(a.clone())],
            vec![Action::union(Expr::call("form_of", vec![t.clone()]), Expr::call("AffineReadout", vec![a.clone(), zero.clone()]))],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), tok_plus(tok_read(a.clone(), h.clone()), b.clone())), tok_free(a.clone()), tok_free(b.clone())],
            vec![Action::union(Expr::call("form_of", vec![t.clone()]), Expr::call("AffineReadout", vec![a.clone(), b.clone()]))],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), tok_applied(h.clone(), a.clone())), tok_free(a.clone())],
            vec![Action::union(Expr::call("form_of", vec![t.clone()]), Expr::call("AffineApplied", vec![a.clone(), zero]))],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), tok_plus(tok_applied(h, a.clone()), b.clone())), tok_free(a.clone()), tok_free(b.clone())],
            vec![Action::union(Expr::call("form_of", vec![t]), Expr::call("AffineApplied", vec![a, b]))],
        ),
    ]);

    RulesetSpec {
        name: if coupled { "token_affine_coupled" } else { "token_affine" },
        egglog_id: if coupled { "rs_token_affine_coupled" } else { "rs_token_affine" },
        rounding: RoundingClass::Exact,
        dev: false,
        aid: false,
        families: vec![RuleFamilySpec {
            name: "token affine recognition",
            rules,
        }],
    }
}

/// Parameters governing chunked-scan derivation (`linear_scan.Extents`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkSpec {
    pub corrects: bool,
    pub scalar: bool,
    pub values_read: bool,
    pub apart: i64,
    pub across: bool,
    pub before: bool,
    pub erased: bool,
    pub tokens: i64,
    pub keys: i64,
    pub values: i64,
    pub readout_stride: i64,
}

fn c_tok(name: &str) -> Expr {
    Expr::call("ChunkToken", vec![Expr::str_lit(name)])
}

fn c_decay(part: &str) -> Expr {
    Expr::call("ChunkDecay", vec![Expr::str_lit(part), Expr::call("ChunkPrefix", vec![])])
}

fn c_shifted(part: &str) -> Expr {
    Expr::call("ChunkDecay", vec![Expr::str_lit(&format!("{part}_before")), c_decay(part)])
}

fn c_readout_decay(part: &str, stride: i64) -> Expr {
    if stride == 1 {
        c_decay(part)
    } else {
        Expr::call("ChunkDecay", vec![Expr::str_lit(&format!("{part}_readout")), c_decay(part)])
    }
}

fn c_across(part: &str) -> Expr {
    Expr::call("ChunkAcross", vec![Expr::str_lit(part), Expr::call("ChunkAcrossPrefix", vec![])])
}

/// Chunked linear-scan identities and shape-propagation rulesets (`linear_scan._identities`, `_shapes`).
pub fn chunk_rulesets(spec: ChunkSpec) -> Result<(RulesetSpec, RulesetSpec), &'static str> {
    if spec.readout_stride < 1 {
        return Err("readout_stride must be at least 1");
    }
    if spec.readout_stride > 1 && (spec.values_read || spec.across || spec.apart != 0) {
        return Err("readout_stride > 1 beside values_read, across, or apart has no chunk form");
    }
    if spec.values_read && spec.apart != 0 {
        return Err("values_read beside apart has no chunk form");
    }
    if spec.across && (spec.corrects || spec.values_read) {
        return Err("across beside corrections or values_read has no chunk form");
    }

    let values = c_tok("U");
    let queries = c_tok("Q");
    let h = Expr::call("ChunkEntering", vec![]);
    let given = Expr::var("given");
    let other = Expr::var("other");
    let lower = Expr::var("lower");
    let left = Expr::var("left");
    let right = Expr::var("right");

    let entering = c_decay("entering");
    let between = c_decay("between");
    let r_ent = c_readout_decay("entering", spec.readout_stride);
    let r_btw = c_readout_decay("between", spec.readout_stride);

    let mut memory = if spec.values_read {
        Expr::call("ChunkTimes", vec![Expr::call("ChunkApplied", vec![h.clone(), queries.clone()]), r_ent])
    } else if spec.scalar {
        Expr::call("ChunkTimes", vec![Expr::call("ChunkMatmul", vec![queries.clone(), h.clone()]), r_ent])
    } else {
        Expr::call("ChunkMatmul", vec![Expr::call("ChunkTimes", vec![queries.clone(), r_ent]), h.clone()])
    };

    let mut id_rules = Vec::new();
    if spec.corrects && !spec.erased {
        let (rd, thr) = if spec.before {
            (c_shifted("entering"), c_shifted("between"))
        } else {
            (entering, between)
        };
        let system = Expr::call(
            "ChunkRows",
            vec![
                Expr::call("ChunkGram", vec![c_tok("C"), c_tok("B"), Expr::int(1), thr]),
                c_tok("s"),
            ],
        );
        let corrected = Expr::call(
            "ChunkSolve",
            vec![
                system,
                Expr::call(
                    "ChunkMinus",
                    vec![
                        values.clone(),
                        Expr::call(
                            "ChunkMatmul",
                            vec![
                                Expr::call("ChunkRows", vec![Expr::call("ChunkTimes", vec![c_tok("C"), rd]), c_tok("s")]),
                                h.clone(),
                            ],
                        ),
                    ],
                ),
            ],
        );
        id_rules.push(RuleSpec::rewrite(
            Expr::call("ChunkLoop", vec![values.clone()]),
            Expr::call("ChunkPlain", vec![corrected]),
            vec![],
        ));
    }

    let scores = Expr::call("ChunkGram", vec![queries.clone(), c_tok("B"), Expr::int(spec.apart), r_btw.clone()]);
    let (local, carried, written) = if spec.across {
        memory = Expr::call("ChunkTimes", vec![memory, c_across("entering")]);
        (
            Expr::call("ChunkWeighed", vec![scores.clone(), given.clone(), c_across("between")]),
            Expr::call("ChunkColumns", vec![Expr::call("ChunkDecayed", vec![h.clone(), c_decay("whole")]), c_across("whole")]),
            Expr::call("ChunkTimes", vec![given.clone(), c_across("to_last")]),
        )
    } else {
        let loc = if spec.values_read {
            Expr::call("ChunkSpread", vec![queries.clone(), given.clone(), c_tok("B"), r_btw.clone()])
        } else {
            Expr::call("ChunkMatmul", vec![scores.clone(), given.clone()])
        };
        (loc, Expr::call("ChunkDecayed", vec![h.clone(), c_decay("whole")]), given.clone())
    };

    if spec.erased {
        let erase = c_tok("A");
        let strength = c_tok("s");
        let thr = c_shifted("between");
        let system = Expr::call(
            "ChunkRows",
            vec![Expr::call("ChunkGram", vec![c_tok("C"), erase.clone(), Expr::int(1), thr.clone()]), strength.clone()],
        );
        let erased_vals = Expr::call(
            "ChunkSolve",
            vec![
                system,
                Expr::call(
                    "ChunkPlus",
                    vec![
                        Expr::call(
                            "ChunkMatmul",
                            vec![
                                Expr::call("ChunkRows", vec![Expr::call("ChunkTimes", vec![c_tok("C"), c_shifted("entering")]), strength.clone()]),
                                h.clone(),
                            ],
                        ),
                        Expr::call(
                            "ChunkMatmul",
                            vec![
                                Expr::call("ChunkRows", vec![Expr::call("ChunkGram", vec![c_tok("C"), c_tok("B"), Expr::int(1), thr]), strength]),
                                values.clone(),
                            ],
                        ),
                    ],
                ),
            ],
        );
        id_rules.push(RuleSpec::rewrite(
            Expr::call("ChunkLoop", vec![values.clone()]),
            Expr::call(
                "ChunkPair",
                vec![
                    Expr::call(
                        "ChunkPlus",
                        vec![
                            Expr::call(
                                "ChunkMinus",
                                vec![
                                    Expr::call("ChunkPlus", vec![memory.clone(), Expr::call("ChunkMatmul", vec![scores, values.clone()])]),
                                    Expr::call(
                                        "ChunkMatmul",
                                        vec![
                                            Expr::call("ChunkGram", vec![queries, erase.clone(), Expr::int(spec.apart), r_btw]),
                                            erased_vals.clone(),
                                        ],
                                    ),
                                ],
                            ),
                            c_tok("R"),
                        ],
                    ),
                    Expr::call(
                        "ChunkMinus",
                        vec![
                            Expr::call("ChunkPlus", vec![carried.clone(), Expr::call("ChunkWritten", vec![c_tok("B"), values, c_decay("to_last")])]),
                            Expr::call("ChunkWritten", vec![erase, erased_vals, c_decay("to_last")]),
                        ],
                    ),
                ],
            ),
            vec![],
        ));
        id_rules.push(RuleSpec::rewrite(
            Expr::call("ChunkSolve", vec![lower.clone(), Expr::call("ChunkPlus", vec![Expr::call("ChunkMatmul", vec![other.clone(), h.clone()]), given.clone()])]),
            Expr::call(
                "ChunkPlus",
                vec![
                    Expr::call("ChunkMatmul", vec![Expr::call("ChunkSolve", vec![lower.clone(), other.clone()]), h.clone()]),
                    Expr::call("ChunkSolve", vec![lower.clone(), given.clone()]),
                ],
            ),
            vec![],
        ));
    }

    id_rules.extend([
        RuleSpec::rewrite(
            Expr::call("ChunkPlain", vec![given.clone()]),
            Expr::call(
                "ChunkPair",
                vec![
                    Expr::call("ChunkPlus", vec![Expr::call("ChunkPlus", vec![memory, local]), c_tok("R")]),
                    Expr::call("ChunkPlus", vec![carried, Expr::call("ChunkWritten", vec![c_tok("B"), written, c_decay("to_last")])]),
                ],
            ),
            vec![],
        ),
        RuleSpec::rewrite(Expr::call("ChunkOutputs", vec![Expr::call("ChunkPair", vec![left.clone(), right.clone()])]), left.clone(), vec![]),
        RuleSpec::rewrite(Expr::call("ChunkState", vec![Expr::call("ChunkPair", vec![left, right.clone()])]), right, vec![]),
        RuleSpec::rewrite(
            Expr::call("ChunkSolve", vec![lower.clone(), given.clone()]),
            Expr::call("ChunkPlus", vec![given.clone(), Expr::call("ChunkMatmul", vec![Expr::call("ChunkDoubled", vec![lower.clone()]), given.clone()])]),
            vec![],
        ),
        RuleSpec::rewrite(
            Expr::call("ChunkSolve", vec![lower.clone(), given.clone()]),
            Expr::call("ChunkSubstituted", vec![lower.clone(), given.clone()]),
            vec![],
        ),
        RuleSpec::rewrite(
            Expr::call("ChunkSolve", vec![lower.clone(), Expr::call("ChunkMinus", vec![given.clone(), Expr::call("ChunkMatmul", vec![other.clone(), h.clone()])])]),
            Expr::call(
                "ChunkMinus",
                vec![
                    Expr::call("ChunkSolve", vec![lower.clone(), given]),
                    Expr::call("ChunkMatmul", vec![Expr::call("ChunkSolve", vec![lower, other]), h]),
                ],
            ),
            vec![],
        ),
    ]);

    // chunk_shapes
    let a = Expr::var("a");
    let b = Expr::var("b");
    let t = Expr::var("t");
    let d = Expr::var("d");
    let e = Expr::var("e");
    let r = Expr::var("r");
    let c = Expr::var("c");
    let readouts = spec.tokens / spec.readout_stride;
    let fixed = |made: Expr, rows: i64, cols: i64| {
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), made)],
            vec![
                Action::set("rows_of", vec![t.clone()], Expr::int(rows)),
                Action::set("columns_of", vec![t.clone()], Expr::int(cols)),
            ],
        )
    };
    let decay = if spec.scalar { 1 } else { spec.keys };
    let (read, output) = if spec.values_read {
        (spec.values, spec.keys)
    } else {
        (spec.keys, spec.values)
    };
    // These shapes follow from the same chunk axes that instantiate the
    // identities. Caller-supplied shape facts are checked against them.
    let mut sh_rules = vec![
        fixed(Expr::call("ChunkEntering", vec![]), spec.keys, spec.values),
        fixed(c_tok("B"), spec.tokens, spec.keys),
        fixed(c_tok("C"), spec.tokens, spec.keys),
        fixed(c_tok("A"), spec.tokens, spec.keys),
        fixed(c_tok("Q"), readouts, read),
        fixed(c_tok("U"), spec.tokens, spec.values),
        fixed(c_tok("R"), readouts, output),
        fixed(c_tok("s"), spec.tokens, 1),
        fixed(c_tok("E"), spec.tokens, spec.values),
        fixed(Expr::call("ChunkPrefix", vec![]), spec.tokens, decay),
        fixed(Expr::call("ChunkAcrossPrefix", vec![]), spec.tokens, spec.values),
        fixed(c_shifted("entering"), spec.tokens, decay),
        fixed(c_shifted("between"), spec.tokens, spec.tokens),
        RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), Expr::call("ChunkMatmul", vec![a.clone(), b.clone()])),
                Fact::eq(r.clone(), Expr::call("rows_of", vec![a.clone()])),
                Fact::eq(c.clone(), Expr::call("columns_of", vec![b.clone()])),
            ],
            vec![
                Action::set("rows_of", vec![t.clone()], r.clone()),
                Action::set("columns_of", vec![t.clone()], c.clone()),
            ],
        ),
    ];
    for (decay_form, width) in [(c_decay as fn(&str) -> Expr, decay), (c_across, spec.values)] {
        for (part, rows, cols) in [
            ("entering", spec.tokens, width),
            ("to_last", spec.tokens, width),
            ("whole", width, 1),
            ("between", spec.tokens, spec.tokens),
        ] {
            sh_rules.push(fixed(decay_form(part), rows, cols));
        }
    }
    if spec.readout_stride > 1 {
        for (part, cols) in [("entering", decay), ("between", spec.tokens)] {
            sh_rules.push(fixed(c_readout_decay(part, spec.readout_stride), readouts, cols));
        }
    }
    for keep_a in [
        Expr::call("ChunkRows", vec![a.clone(), b.clone()]),
        Expr::call("ChunkTimes", vec![a.clone(), b.clone()]),
        Expr::call("ChunkPlus", vec![a.clone(), b.clone()]),
        Expr::call("ChunkMinus", vec![a.clone(), b.clone()]),
        Expr::call("ChunkSolve", vec![b.clone(), a.clone()]),
        Expr::call("ChunkSubstituted", vec![b.clone(), a.clone()]),
    ] {
        sh_rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), keep_a),
                Fact::eq(r.clone(), Expr::call("rows_of", vec![a.clone()])),
                Fact::eq(c.clone(), Expr::call("columns_of", vec![a.clone()])),
            ],
            vec![
                Action::set("rows_of", vec![t.clone()], r.clone()),
                Action::set("columns_of", vec![t.clone()], c.clone()),
            ],
        ));
    }
    let mut parts = vec![0i64, 1i64];
    if !parts.contains(&spec.apart) {
        parts.push(spec.apart);
    }
    for part in parts {
        sh_rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), Expr::call("ChunkGram", vec![a.clone(), b.clone(), Expr::int(part), d.clone()])),
                Fact::eq(r.clone(), Expr::call("rows_of", vec![a.clone()])),
                Fact::eq(c.clone(), Expr::call("rows_of", vec![b.clone()])),
            ],
            vec![
                Action::set("rows_of", vec![t.clone()], r.clone()),
                Action::set("columns_of", vec![t.clone()], c.clone()),
            ],
        ));
    }
    sh_rules.push(fixed(Expr::call("ChunkDoubled", vec![a.clone()]), spec.tokens, spec.tokens));
    for st_form in [
        Expr::call("ChunkDecayed", vec![a.clone(), d.clone()]),
        Expr::call("ChunkWritten", vec![a.clone(), b.clone(), d.clone()]),
        Expr::call("ChunkState", vec![a.clone()]),
        Expr::call("ChunkColumns", vec![a.clone(), d.clone()]),
    ] {
        sh_rules.push(fixed(st_form, spec.keys, spec.values));
    }
    for rk_form in [
        Expr::call("ChunkSpread", vec![a.clone(), b.clone(), e, d.clone()]),
        Expr::call("ChunkApplied", vec![a.clone(), b.clone()]),
    ] {
        sh_rules.push(fixed(rk_form, readouts, spec.keys));
    }
    sh_rules.push(fixed(Expr::call("ChunkWeighed", vec![a.clone(), b, d]), readouts, spec.values));
    sh_rules.push(fixed(
        Expr::call("ChunkOutputs", vec![a]),
        readouts,
        output,
    ));

    Ok((
        RulesetSpec {
            name: "linear_scan",
            egglog_id: "rs_linear_scan",
            rounding: RoundingClass::Reorders,
            dev: false,
            aid: false,
            families: vec![RuleFamilySpec {
                name: "chunked linear scan identities",
                rules: id_rules,
            }],
        },
        RulesetSpec {
            name: "chunk_shapes",
            egglog_id: "rs_chunk_shapes",
            rounding: RoundingClass::Exact,
            dev: false,
            aid: true,
            families: vec![RuleFamilySpec {
                name: "chunk shape propagation",
                rules: sh_rules,
            }],
        },
    ))
}

/// Propagates `stateful` (`1`) from `ChunkEntering` / `ChunkLoop` / `ChunkPlain` across every
/// `Chunk` constructor (`linear_scan._stateful`). Run after saturation so extraction forbids
/// stateful `ChunkSubstituted` nodes without counting stateful rows against saturation limits.
pub fn chunk_stateful_ruleset() -> RulesetSpec {
    let t = Expr::var("t");
    let a = Expr::var("a");
    let b = Expr::var("b");
    let c = Expr::var("c");
    let d = Expr::var("d");
    let s = Expr::var("s");
    let k = Expr::var("k");
    let one = Expr::int(1);
    let mut rules = vec![
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), Expr::call("ChunkEntering", vec![]))],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), Expr::call("ChunkLoop", vec![a.clone()]))],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ),
        RuleSpec::rule(
            vec![Fact::eq(t.clone(), Expr::call("ChunkPlain", vec![a.clone()]))],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ),
    ];

    // Constructors taking (Chunk) -> propagate from arg 0
    for ctor in [
        "ChunkOutputs",
        "ChunkState",
        "ChunkDoubled",
    ] {
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), Expr::call(ctor, vec![a.clone()])),
                Fact::eq(Expr::call("stateful", vec![a.clone()]), one.clone()),
            ],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ));
    }

    // Constructors taking (String, Chunk) -> propagate from arg 1
    for ctor in ["ChunkDecay", "ChunkAcross"] {
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(t.clone(), Expr::call(ctor, vec![s.clone(), a.clone()])),
                Fact::eq(Expr::call("stateful", vec![a.clone()]), one.clone()),
            ],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ));
    }

    // Constructors taking (Chunk, Chunk) -> propagate from either arg
    for ctor in [
        "ChunkPair",
        "ChunkRows",
        "ChunkTimes",
        "ChunkMatmul",
        "ChunkPlus",
        "ChunkMinus",
        "ChunkColumns",
        "ChunkApplied",
        "ChunkDecayed",
        "ChunkSolve",
        "ChunkSubstituted",
    ] {
        for arg_idx in 0..2 {
            let watched = if arg_idx == 0 { a.clone() } else { b.clone() };
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(t.clone(), Expr::call(ctor, vec![a.clone(), b.clone()])),
                    Fact::eq(Expr::call("stateful", vec![watched]), one.clone()),
                ],
                vec![Action::set("stateful", vec![t.clone()], one.clone())],
            ));
        }
    }

    // Constructors taking (Chunk, Chunk, Chunk) -> propagate from any arg
    for ctor in ["ChunkWeighed", "ChunkWritten"] {
        for arg_idx in 0..3 {
            let watched = match arg_idx {
                0 => a.clone(),
                1 => b.clone(),
                _ => c.clone(),
            };
            rules.push(RuleSpec::rule(
                vec![
                    Fact::eq(
                        t.clone(),
                        Expr::call(ctor, vec![a.clone(), b.clone(), c.clone()]),
                    ),
                    Fact::eq(Expr::call("stateful", vec![watched]), one.clone()),
                ],
                vec![Action::set("stateful", vec![t.clone()], one.clone())],
            ));
        }
    }

    // ChunkGram(Chunk, Chunk, i64, Chunk) -> propagate from args 0, 1, 3
    for watched in [a.clone(), b.clone(), d.clone()] {
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(
                    t.clone(),
                    Expr::call(
                        "ChunkGram",
                        vec![a.clone(), b.clone(), k.clone(), d.clone()],
                    ),
                ),
                Fact::eq(Expr::call("stateful", vec![watched]), one.clone()),
            ],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ));
    }

    // ChunkSpread(Chunk, Chunk, Chunk, Chunk) -> propagate from args 0..4
    for watched in [a.clone(), b.clone(), c.clone(), d.clone()] {
        rules.push(RuleSpec::rule(
            vec![
                Fact::eq(
                    t.clone(),
                    Expr::call(
                        "ChunkSpread",
                        vec![a.clone(), b.clone(), c.clone(), d.clone()],
                    ),
                ),
                Fact::eq(Expr::call("stateful", vec![watched]), one.clone()),
            ],
            vec![Action::set("stateful", vec![t.clone()], one.clone())],
        ));
    }

    RulesetSpec {
        name: "chunk_stateful",
        egglog_id: "rs_chunk_stateful",
        rounding: RoundingClass::Exact,
        dev: false,
        aid: true,
        families: vec![RuleFamilySpec {
            name: "chunk stateful propagation",
            rules,
        }],
    }
}
