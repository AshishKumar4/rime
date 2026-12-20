"""Z3 SMT verification of every real-arithmetic algebraic rewrite obligation emitted by Rime.

Ported from Dew's compiler-only rewrite audit (row 18825) so Rime owns and verifies its own
compiler rulesets and runtime SMT obligation checker on every CI run.
"""

from __future__ import annotations

import pytest
import rime
import z3


def _z3_answer(script: str) -> z3.CheckSatResult:
    solver = z3.Solver()
    solver.from_string(script)
    return solver.check()


def _divisors(rule: dict) -> dict[str, bool]:
    """Each divisor a rule's facts bind through `log2_floor` (its existence means `|y| >= 2^floor`,
    so `y != 0`), and whether a fact `0 <= floor` also bounds it to `|y| >= 1`."""
    facts = rule.get("facts", rule.get("when", []))
    floors: dict[str, str] = {}
    for fact in facts:
        if fact["kind"] == "eq":
            for floor, call in ((fact["lhs"], fact["rhs"]), (fact["rhs"], fact["lhs"])):
                if (
                    floor["kind"] == "var"
                    and call["kind"] == "call"
                    and call["op"] == "log2_floor"
                    and call["args"][0]["kind"] == "var"
                ):
                    floors[floor["name"]] = call["args"][0]["name"]
    zero_le = {
        args[1]["name"]
        for fact in facts
        if fact["kind"] == "expr"
        and fact["expr"]["kind"] == "call"
        and fact["expr"]["op"] == "<="
        and len(args := fact["expr"]["args"]) == 2
        and args[0] == {"kind": "int", "value": 0}
        and args[1]["kind"] == "var"
    }
    return {divisor: floor in zero_le for floor, divisor in floors.items()}


def _consts(expr: z3.ExprRef, out: dict[str, z3.ExprRef]) -> dict[str, z3.ExprRef]:
    if z3.is_const(expr) and expr.decl().kind() == z3.Z3_OP_UNINTERPRETED:
        out[str(expr)] = expr
    for child in expr.children():
        _consts(child, out)
    return out


def _conjunction(exprs: list[z3.ExprRef]) -> z3.ExprRef:
    return z3.And(*exprs) if exprs else z3.BoolVal(True)


def _assert_z3_equiv(lhs: z3.ExprRef, rhs: z3.ExprRef, label: str) -> None:
    solver = z3.Solver()
    solver.add(z3.Xor(lhs, rhs))
    assert solver.check() == z3.unsat, label


def _check_divisors(ob: dict, rule: dict) -> set[bool]:
    """Verifies with Z3 that:
    1. The actual `smtlib2` script assertions equal `(script_assumptions, not(lhs == rhs))`.
    2. The actual `script_assumptions` are Z3-equivalent to `ob["discharged_facts"]` (catching
       strengthened or mismatched assumptions hidden in `smtlib2`).
    3. For every rule-stated divisor, the actual script assumptions on that divisor are
       Z3-equivalent to the exact domain stated by the rule (`y != 0` or `|y| >= 1`)."""
    assertions = list(z3.parse_smt2_string(ob["smtlib2"]))
    assert assertions, f"empty SMT-LIB2 script in {ob['ruleset']}/{ob['family']}[{ob['rule_index']}]"
    names: dict[str, z3.ExprRef] = {}
    for assertion in assertions:
        _consts(assertion, names)

    expected_goal = z3.parse_smt2_string(
        f"(assert (not (= {ob['lhs_smt']} {ob['rhs_smt']})))",
        decls=names,
    )[0]
    _assert_z3_equiv(
        assertions[-1],
        expected_goal,
        f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}] goal mismatch",
    )

    script_assumptions = assertions[:-1]
    meta_guards = [
        z3.parse_smt2_string(f"(assert {fact})", decls=names)[0]
        for fact in ob["discharged_facts"]
    ]
    _assert_z3_equiv(
        _conjunction(script_assumptions),
        _conjunction(meta_guards),
        f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}] script/metadata guard mismatch",
    )

    checked: set[bool] = set()
    for divisor, at_least_one in _divisors(rule).items():
        if divisor not in names:
            continue
        y = names[divisor]
        own = [guard for guard in script_assumptions if set(_consts(guard, {})) == {divisor}]
        stated = z3.Or(y >= 1, y <= -1) if at_least_one else y != 0
        _assert_z3_equiv(
            _conjunction(own),
            stated,
            f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}] on {divisor}",
        )
        checked.add(at_least_one)
    return checked


def _var(name: str, sort: str | None = None) -> dict:
    d: dict = {"kind": "var", "name": name}
    if sort is not None:
        d["sort"] = sort
    return d


def _call(op: str, *args: dict) -> dict:
    return {"kind": "call", "op": op, "args": list(args)}


def _str(value: str) -> dict:
    return {"kind": "str", "value": value}


def _int(value: int) -> dict:
    return {"kind": "int", "value": value}


def _unary(operand: dict, op: str, params: dict) -> dict:
    return _call("TermUnary", operand, _str(op), params)


def _binary(lhs: dict, op: str, rhs: dict, params: dict) -> dict:
    return _call("TermBinary", lhs, _str(op), rhs, params)


def _rewrite(lhs: dict, rhs: dict, *when: dict) -> dict:
    return {"kind": "rewrite", "lhs": lhs, "rhs": rhs, "when": list(when)}


def test_z3_proves_every_audited_rewrite_and_admits_each_divisor_its_rule_states() -> None:
    """Z3 proves every real-arithmetic obligation emitted from Rime's built-in rulesets and
    runtime rules, finds a countermodel for an unsound rewrite through the same pipeline, and
    verifies that the actual SMT-LIB2 script assumptions match both `discharged_facts` and the
    exact divisor domains stated by each rule (`y != 0` vs `|y| >= 1`)."""
    audit = rime.algebra_smt_audit()
    assert audit["obligations"], "expected non-empty compiled SMT audit obligations"

    x, y, z = _var("x"), _var("y"), _var("z")
    p, floor = _var("p", "i64"), _var("floor", "i64")
    quotient = _binary(_binary(x, "mul", y, p), "div", z, p)
    regrouped = _binary(x, "mul", _binary(y, "div", z, p), p)
    divisor_eq = {"kind": "eq", "lhs": floor, "rhs": _call("log2_floor", z)}
    floor_nonneg = {"kind": "expr", "expr": _call("<=", _int(0), floor)}

    asts = [
        _rewrite(_unary(_unary(x, "neg", p), "neg", p), x),
        _rewrite(_unary(x, "neg", p), x),
        _rewrite(
            _binary(_binary(x, "fmul", y, p), "fadd", z, p),
            _binary(_binary(x, "mul", y, p), "add", z, p),
        ),
        _rewrite(quotient, regrouped),
        _rewrite(quotient, regrouped, divisor_eq),
        _rewrite(quotient, regrouped, divisor_eq, floor_nonneg),
    ]
    runtime = rime.algebra_smt_audit_runtime("runtime", [{"name": "witnesses", "rules": asts}])
    held = {ob["rule_index"]: ob for ob in runtime["obligations"]}
    classified = {entry["rule_index"]: entry["reason"] for entry in runtime["classified_non_smt"]}
    assert set(held) == {0, 1, 4, 5}
    assert classified == {2: "marker_erasure_identity", 3: "unproven_divisor_domain"}
    assert _z3_answer(held[1]["smtlib2"]) == z3.sat

    for ob in [*audit["obligations"], held[0], held[4], held[5]]:
        assert ob["lhs_smt"] != ob["rhs_smt"], f"vacuous reflexivity in {ob}"
        assert _z3_answer(ob["smtlib2"]) == z3.unsat, (
            f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}]"
        )

    compiled = {
        (rs["name"], family["name"], index): rule
        for rs in rime.algebra_rulesets_ast()
        for family in rs["families"]
        for index, rule in enumerate(family["rules"])
    }
    stated = {
        at_least_one
        for rule in compiled.values()
        for at_least_one in _divisors(rule).values()
    }
    proven: set[bool] = set()
    for ob in audit["obligations"]:
        if (rule := compiled.get((ob["ruleset"], ob["family"], ob["rule_index"]))) is not None:
            proven |= _check_divisors(ob, rule)
    assert proven == stated
    assert _check_divisors(held[4], asts[4]) == {False}
    assert _check_divisors(held[5], asts[5]) == {True}

    # Tamper witness: strengthening `(not (= z 0.0))` to `(> z 0.0)` inside `smtlib2` while
    # leaving `discharged_facts` untouched (or updating both together) still yields `unsat`, yet
    # MUST be caught by `_check_divisors` comparing parsed script assumptions against both
    # `discharged_facts` and the rule's exact divisor domain.
    tampered_script = held[4]["smtlib2"].replace("(assert (not (= z 0.0)))", "(assert (> z 0.0))")
    assert tampered_script != held[4]["smtlib2"]
    assert _z3_answer(tampered_script) == z3.unsat
    with pytest.raises(AssertionError, match="script/metadata guard mismatch"):
        _check_divisors(dict(held[4], smtlib2=tampered_script), asts[4])
    with pytest.raises(AssertionError, match="on z"):
        _check_divisors(
            dict(held[4], smtlib2=tampered_script, discharged_facts=["(> z 0.0)"]),
            asts[4],
        )
