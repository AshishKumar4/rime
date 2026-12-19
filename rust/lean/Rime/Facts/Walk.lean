import Aeneas
import RimeFacts.Funs

/-!
# Walking extracted code

The tactics the pricing proofs walk the extraction with: each call by its spec, each branch, each
`ok` binding, the library functions the extraction models as `ok` of a value, and each `?` (a
`core::result::Result` the code branches on).
-/

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

-- A `?` is split on its result (`split_try`), not stepped through Aeneas's spec of `branch`, whose
-- postcondition the walk does not read.
attribute [-step] core.result.Result.Insts.CoreOpsTry.branch.step_spec

/-- `P` of a returned `Ok`; an `Err` is an explicit error, of which nothing is claimed. -/
def OkThen {α E : Type} (P : α → Prop) : core.result.Result α E → Prop
  | .Ok v => P v
  | .Err _ => True

@[simp] theorem okThen_ok {α E : Type} (P : α → Prop) (v : α) :
    OkThen (E := E) P (.Ok v) ↔ P v := Iff.rfl

@[simp] theorem okThen_err {α E : Type} (P : α → Prop) (e : E) :
    OkThen (α := α) P (.Err e) ↔ True := Iff.rfl

/-- Closes `e ⦃ _ => True ⦄` for code built of `ok` steps, branches and tuple bindings, which
returns on every path. -/
macro "returns" : tactic => `(tactic|
  (repeat' (first
     | (guard_target =ₛ True; exact True.intro)
     | (dsimp (config := { failIfUnchanged := false }) only
        simp only [lift, bind_tc_ok, bind_ok, WP.spec_ok])
     | split
     | simp [WP.spec_ok])))

open Lean Meta Elab Tactic in
/-- The program of a goal `m ⦃ p ⦄`. -/
def specProgram? (goal : Expr) : MetaM (Option Expr) := do
  let goal := (← instantiateMVars goal).cleanupAnnotations
  return if goal.isAppOfArity ``Aeneas.Std.WP.spec 3 then some (goal.getArg! 1) else none

open Lean Meta in
/-- Whether a program branches at its head: an `if` or a `match`. -/
def branches (e : Expr) : MetaM Bool := do
  return e.isAppOf ``ite || e.isAppOf ``dite || (← isMatcherApp e)

open Lean Meta Elab Tactic in
/-- Splits a goal whose program branches at its head. -/
elab "split_head" : tactic => withMainContext do
  let some e ← specProgram? (← getMainTarget) | throwError "split_head: not a program's spec"
  unless ← branches e do throwError "split_head: the program does not branch"
  if e.isAppOf ``ite || e.isAppOf ``dite then
    -- Cases on the condition, simplifying the branch away: the condition and its `Decidable`
    -- instance can name one function two ways (`Option::is_some` and `Option.isSome`), which
    -- neither `split` nor `rw` sees through.
    let c ← Term.exprToSyntax (e.getArg! 1)
    evalTactic (← `(tactic|
      by_cases hc : $c <;> simp only [hc, ↓reduceIte, ↓reduceDIte, Bool.false_eq_true]))
  else
    evalTactic (← `(tactic| split))

open Lean Meta Elab Tactic in
/-- Fails unless the goal's program binds a branch's result: `let x ← (if .. | match ..); k x`. -/
elab "guard_bound_branch" : tactic => do
  let some e ← specProgram? (← getMainTarget) | throwError "not a program's spec"
  let bound? := if e.isAppOfArity ``Aeneas.Std.bind 4 then some (e.getArg! 2)
    else if e.isAppOfArity ``Bind.bind 6 then some (e.getArg! 4) else none
  let some m := bound? | throwError "the program does not bind"
  unless ← branches m do throwError "the program does not bind a branch"

/-- `?` on an `Ok` continues with its value. -/
theorem branch_ok {T E : Type} (v : T) :
    core.result.Result.Insts.CoreOpsTry.branch (E := E) (.Ok v) = ok (.Continue v) := rfl

/-- `?` on an `Err` breaks with it. -/
theorem branch_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry.branch (T := T) (.Err e) = ok (.Break (.Err e)) := rfl

/-- `?`'s break returns the error, converted by the identity. -/
theorem from_residual_err {T E : Type} (e : E) :
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual T
      (core.convert.FromSame E) (.Err e) = ok (.Err e) := by
  simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    core.convert.FromSame.from]

open Lean Meta Elab Tactic in
/-- Splits on the `core::result::Result` a `?` branches on (`let cf ← branch r; ..`): its `Ok`
continues with the value (`val`), its `Err` returns it (`err`). -/
elab "split_try" : tactic => withMainContext do
  let some e ← specProgram? (← getMainTarget) | throwError "split_try: not a program's spec"
  let bound? := if e.isAppOfArity ``Aeneas.Std.bind 4 then some (e.getArg! 2)
    else if e.isAppOfArity ``Bind.bind 6 then some (e.getArg! 4) else none
  let some m := bound? | throwError "split_try: the program does not bind"
  unless m.isAppOf ``core.result.Result.Insts.CoreOpsTry.branch do
    throwError "split_try: the program does not branch on a result"
  let r := m.appArg!
  let rs ← Term.exprToSyntax r
  evalTactic (← `(tactic|
    (rcases h : $rs:term with $(mkIdent `val):ident | $(mkIdent `err):ident <;>
      simp only [h, branch_ok, branch_err, bind_ok, bind_tc_ok, okThen_ok, okThen_err] at * <;>
      try simp only [from_residual_err, bind_ok, bind_tc_ok, WP.spec_ok, okThen_err])))

open Lean Meta Elab Tactic in
/-- Fails on a program's spec: what follows only closes the facts a walk leaves. -/
elab "guard_fact" : tactic => withMainContext do
  if (← specProgram? (← getMainTarget)).isSome then throwError "guard_fact: a program's spec"

/-- Closes a fact a walk leaves (not a program's spec) from the hypotheses; later modules extend it
with what they define (`macro_rules`). -/
syntax "close_fact" : tactic

macro_rules | `(tactic| close_fact) => `(tactic| (guard_fact; simp_all; done))

/-- Unfolds the library functions the extraction models as `ok` of a value
(`Generated/RimeFacts/FunsExternal.lean`), and the binds and tuple destructurings they leave. -/
macro "models" : tactic => `(tactic|
  simp only [lift, bind_ok, uncurry, core.num.nonzero.NonZero.get,
    core.num.nonzero.NonZeroU32NonZeroU32Inner.MIN, I64.Insts.CoreConvertFromU32.from,
    core.mem.size_of, alloc.string.ToString.Blanket.to_string, Str.Insts.CoreCmpPartialEqStr.eq,
    F64.Insts.CoreConvertFromU32.from, core.f64.F64.INFINITY, core.f64.F64.NEG_INFINITY, core.option.Option.or,
    F64.Insts.CoreDefaultDefault.default, core.num.nonzero.NonZeroU64NonZeroU64Inner.MIN,
    core.num.nonzero.NonZeroU64NonZeroU64Inner.Insts.CoreConvertFromNonZeroU32NonZeroU32Inner.from])

/-- Walks code that returns on every path: each call by its spec, each `?`, each branch, each `ok`
binding, and the library functions modelled as `ok` of a value. -/
macro "walk" : tactic => `(tactic|
  (repeat' (first
     | (guard_target =ₛ True; exact True.intro)
     | assumption
     | close_fact
     | split_try
     | step
     | models
     | split_head
     | split
     | simp [WP.spec_ok])))

/-- `walk` for long code whose every step returns whatever the steps before it returned: a branch
bound to a name (or names) is walked on its own, and what follows it once, for any value, rather
than once a path. -/
macro "flow" : tactic => `(tactic|
  (repeat' (first
     | (guard_target =ₛ True; exact True.intro)
     | assumption
     | close_fact
     | (guard_bound_branch
        refine WP.spec_bind (Pₘ := fun _ => True) ?_ ?_
        · walk
        intro _ _
        beta_reduce)
     | split_try
     | step
     | split_head
     | models
     | simp only [WP.spec_ok])))


end Rime.Facts
