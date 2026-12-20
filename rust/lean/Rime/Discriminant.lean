module
public import Lean
public meta import Aeneas.Std.Scalar.Core
public import Aeneas.Std.Scalar.Notations
public meta import Aeneas.Data.Discriminant
public section

/-!
# Namespace-qualified `@[rime_discriminant]` attribute

Upstream Aeneas's `@[discriminant]` attribute generates an unnamed `instance`, which Lean names
`instDiscriminant<ShortName><ScalarTy>` at the root namespace and therefore collides whenever two
extracted crates declare enums with the same short name and representation (for example `TargetSm`
across `RimeFacts`, `RimePtx`, and `RimeXla`, or `SwizzleMode` across `RimePtx` and `RimeSchedule`).

`@[rime_discriminant]` reuses `Aeneas.Discriminant.generateReadDiscriminantCmds` verbatim for the
`<Type>.read_discriminant` definition and qualifies only the generated `instance` command as
`<Type>.instDiscriminant`.
-/

namespace Rime.Discriminant

open Lean Elab Term Command
open Aeneas.Discriminant

meta def qualifyDiscriminantInst (declName : Name) (instStx : Syntax) : TermElabM Syntax := do
  let instName := mkIdent (Name.mkStr declName "instDiscriminant")
  match instStx with
  | `(@[expose] public instance $binders:bracketedBinder* : $instTy where
        read_discriminant := $rhs:term) =>
    `(@[expose] public instance $instName:ident $binders:bracketedBinder* : $instTy where
        read_discriminant := $rhs:term)
  | _ =>
    throwError "unexpected instance syntax from Aeneas.Discriminant.generateReadDiscriminantCmds: {instStx}"

meta def generateReadDiscriminant (declName : Name) (ty : ScalarTy)
    (discrValues : Option (List Nat)) : CommandElabM Unit := do
  let cmds ← liftTermElabM do
    match ← Aeneas.Discriminant.generateReadDiscriminantCmds declName ty discrValues with
    | [defStx, instStx] => pure [defStx, ← qualifyDiscriminantInst declName instStx]
    | other =>
      throwError "expected 2 commands from Aeneas.Discriminant.generateReadDiscriminantCmds, got {other.length}"
  cmds.forM elabCommand

syntax (name := rimeReadDiscriminant) "rime_discriminant" ident ("["num,*"]")? : attr

meta def elabRimeReadDiscriminantAttribute (stx : Syntax) : AttrM (ScalarTy × Option (List Nat)) :=
  withRef stx do
    match stx with
    | `(attr| rime_discriminant $ty) => pure (← elabTypeToken ty, none)
    | `(attr| rime_discriminant $ty [$x,*]) =>
      pure (← elabTypeToken ty, some ((x.getElems.toList.map Syntax.isNatLit?).map Option.get!))
    | _ => throwUnsupportedSyntax

public meta initialize rimeDiscriminantAttribute : AttributeImpl ← do
  let attrImpl : AttributeImpl := {
    name := `rimeReadDiscriminant
    descr := "Generates a namespace-qualified `Std.Discriminant` instance for the given inductive"
    add := fun declName stx _ => do
      let (ty, values) ← elabRimeReadDiscriminantAttribute stx
      liftCommandElabM (generateReadDiscriminant declName ty values)
  }
  registerBuiltinAttribute attrImpl
  pure attrImpl

end Rime.Discriminant
