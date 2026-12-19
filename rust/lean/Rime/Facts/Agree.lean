import RimeFacts.Funs
import Rime.Float.Agree

/-!
# Every extracted function agrees under strict and exact division

For each definition the extraction makes that takes the division interpretation (`[Division]`), each
after those it calls, `agree_extraction` states and proves
`<f>.agree : ∀ args, Agree (f (strict) args) (f (exact) args)`: wherever a strict run of `f` returns,
the exact run, Rust's, returns the same value. Each proof walks the definition's body with the
combinator lemmas of `Rime.Float.Agree` and the agreements already proved of its callees, so a
definition is covered only if its whole body is the extraction's bind/branch/loop fragment; any other
shape fails the build. A completion theorem that holds for every lawful division holds for the strict
one, and its function's `agree` then rules every zero divisor out of the exact run.
-/

open Lean Meta Elab Command Term Tactic
open Aeneas Aeneas.Std Rime.Strict

namespace Rime.Facts

/-- The two runs of a goal `Agree s e`. -/
def agreeRuns? (goal : Expr) : MetaM (Option (Expr × Expr)) := do
  let goal ← instantiateMVars goal
  return if goal.isAppOfArity ``Agree 3 then some (goal.getArg! 1, goal.getArg! 2) else none

/-- One step of walking two runs of one extracted body (`Agree s e`): the step the head of `s`
names. Code that does not depend on the division (`s` and `e` the same term) agrees with itself; a
bind, a branch, a loop and a division by their combinator lemmas; a call by its callee's agreement,
proved before; a `match` by cases on its discriminant. Any other shape fails. -/
elab "agree_step" : tactic => do
  let goal ← getMainTarget
  if goal.isForall then
    evalTactic (← `(tactic| intro _))
    return
  let some (s, e) ← agreeRuns? goal | throwError "agree_step: not an agreement:{indentExpr goal}"
  if s == e then
    evalTactic (← `(tactic| exact agree_refl _))
    return
  let s := s.headBeta
  let fn := s.getAppFn
  if s.isLet || s.isAppOf ``letFun then
    evalTactic (← `(tactic| dsimp only))
  else if s.isAppOfArity ``Bind.bind 6 then
    evalTactic (← `(tactic| apply agree_bind_tc))
  else if s.isAppOfArity ``Aeneas.Std.bind 4 then
    evalTactic (← `(tactic| apply agree_bind))
  else if s.isAppOf ``ite then
    evalTactic (← `(tactic| apply agree_ite))
  else if s.isAppOf ``Division.quot then
    evalTactic (← `(tactic| apply agree_quot))
  else if s.isAppOf ``Aeneas.Std.loop then
    evalTactic (← `(tactic| apply agree_loop))
  else if s.isAppOfArity ``Aeneas.Std.uncurry 5 then
    evalTactic (← `(tactic| apply agree_uncurry))
  else if ← isMatcherApp s then
    evalTactic (← `(tactic| (split <;> try dsimp only)))
  else if let .const f _ := fn then
    let agreement := f ++ `agree
    unless (← getEnv).contains agreement do
      throwError "agree_step: {f} has no agreement:{indentExpr s}"
    evalTactic (← `(tactic| apply $(mkIdent agreement)))
  else if fn.isLambda then
    evalTactic (← `(tactic| beta_reduce))
  else
    throwError "agree_step: no step for{indentExpr s}"

/-- Walks two runs of one extracted body to the end. -/
macro "agree" : tactic => `(tactic| repeat' agree_step)

/-- The extracted definitions that take the division interpretation, in declaration order. -/
def divisionDefs (env : Environment) : Array Name := Id.run do
  let some idx := env.getModuleIdx? `RimeFacts.Funs | return #[]
  let data := env.header.moduleData[idx.toNat]!
  data.constNames.filter fun n =>
    match env.find? n with
    | some (.defnInfo d) => !n.isInternal && d.type.getUsedConstants.contains ``Division
    | _ => false

/-- `defs` ordered so that each comes after the definitions among them it calls. -/
def calleesFirst (env : Environment) (defs : Array Name) : Array Name := Id.run do
  let inSet := defs.foldl (·.insert ·) ({} : NameSet)
  let mut done : NameSet := {}
  let mut order : Array Name := #[]
  let mut stack : List (Name × Bool) := defs.toList.map (·, false)
  for _ in [0:4 * defs.size * defs.size + 1] do
    match stack with
    | [] => break
    | (n, expanded) :: rest =>
      stack := rest
      if done.contains n then continue
      if expanded then
        done := done.insert n
        order := order.push n
      else
        stack := (n, true) :: stack
        if let some (.defnInfo d) := env.find? n then
          for c in d.value.getUsedConstants do
            if inSet.contains c && !done.contains c && c != n then
              stack := (c, false) :: stack
  return order

/-- `∀ args, Agree (f strict args) (f exact args)` for the definition `f`. -/
def agreeStatement (f : Name) : MetaM Expr := do
  let ci ← getConstInfo f
  forallTelescopeReducing ci.type fun xs _ => do
    let some i ← xs.findIdxM? fun x => return (← inferType x).isConstOf ``Division
      | throwError "{f} takes no division"
    let call (d : Expr) := mkAppN (mkConst f (ci.levelParams.map mkLevelParam)) (xs.set! i d)
    let body ← mkAppM ``Agree #[call (mkConst ``Division.strict), call (mkConst ``Division.exact)]
    mkForallFVars (xs.eraseIdx! i) body

/-- States and proves `<f>.agree` for every definition the extraction makes that takes the division
interpretation. -/
elab "agree_extraction" : command => do
  let env ← getEnv
  for f in calleesFirst env (divisionDefs env) do
    liftTermElabM do
      let ci ← getConstInfo f
      let type ← agreeStatement f
      let goal ← mkFreshExprMVar type
      let fId := mkIdent f
      let remaining ← try
          Tactic.run goal.mvarId! (evalTactic (← `(tactic| (intros; unfold $fId; agree))))
        catch err => throwError "{f}: {err.toMessageData}"
      if let some g := remaining.head? then
        -- The step the walk stopped at, and why.
        let _ ← try Tactic.run g (evalTactic (← `(tactic| agree_step)))
          catch err => throwError "{f}: its agreement stops at{indentD (MessageData.ofGoal g)}\n{err.toMessageData}"
        throwError "{f}: its agreement is not proved:{indentD (MessageData.ofGoal g)}"
      let value ← instantiateMVars goal
      let decl : TheoremVal := ⟨⟨f ++ `agree, ci.levelParams, type⟩, value, [f ++ `agree]⟩
      addDecl (.thmDecl decl)

agree_extraction

end Rime.Facts
