import Rime
open Lean

/-- Every constant `start` refers to, through types and proofs, and those themselves. -/
partial def reached (env : Environment) (start : Array Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut stack := start.toList
  while true do
    match stack with
    | [] => break
    | n :: rest =>
      stack := rest
      if seen.contains n then continue
      seen := seen.insert n
      if let some ci := env.find? n then
        let proof := match ci with
          | .thmInfo info => info.value.getUsedConstants
          | .defnInfo info => info.value.getUsedConstants
          | .opaqueInfo info => info.value.getUsedConstants
          | _ => #[]
        let refs := ci.type.getUsedConstants ++ proof
        for c in refs do
          unless seen.contains c do stack := c :: stack
  return seen

def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Rime }] {} (trustLevel := 1024)
  let wanted ← IO.FS.lines args[0]!
  let wanted : Std.HashSet (Name × String) := wanted.foldl (init := {}) fun acc line =>
    match line.splitOn " " with
    | [m, n] => acc.insert (m.toName, n)
    | _ => acc
  let mut candidates : Array (Name × Name × String) := #[]
  let mut kept : Array Name := #[]
  for (n, ci) in env.constants.toList do
    let .thmInfo _ := ci | continue
    let some idx := env.getModuleIdxFor? n | continue
    let m := env.header.moduleNames[idx.toNat]!
    unless (`Rime).isPrefixOf m do continue
    let short := match n.components.getLast? with
      | some (.str _ s) => s
      | _ => ""
    if wanted.contains (m, short) then candidates := candidates.push (n, m, short) else kept := kept.push n
  -- What is generated of a candidate (its `.mvcgen_spec`, equation lemmas, auxiliary proofs) is no root of its own,
  -- though a kept theorem may still reach it.
  let names : NameSet := candidates.foldl (init := {}) fun acc (n, _, _) => acc.insert n
  let rec within (n : Name) : Bool := match n with
    | .anonymous => false
    | .str p _ => names.contains n || within p
    | .num p _ => names.contains n || within p
  kept := kept.filter fun n => !within n
  let used := reached env kept
  let mut free := 0
  -- Who among the kept theorems refers to each candidate directly.
  let mut users : Std.HashMap Name (Array Name) := {}
  for k in kept do
    if let some ci := env.find? k then
      if let .thmInfo info := ci then
        for c in info.value.getUsedConstants ++ ci.type.getUsedConstants do
          users := users.insert c ((users.getD c #[]).push k)
  for (n, m, short) in candidates do
    if used.contains n then IO.println s!"USED {m} {short} by {(users.getD n #[]).toList.take 3}" else
      free := free + 1
      IO.println s!"FREE {m} {short}"
  IO.println s!"candidates {candidates.size} free {free} kept-theorems {kept.size}"
  -- Of each extracted module, how many of its constants a kept theorem reaches.
  let mut reachedBy : Std.HashMap Name (Nat × Nat) := {}
  for (n, _) in env.constants.toList do
    let some idx := env.getModuleIdxFor? n | continue
    let m := env.header.moduleNames[idx.toNat]!
    unless m.components.getLast? == some `Funs || m.components.getLast? == some `Types do continue
    let (hit, all) := reachedBy.getD m (0, 0)
    reachedBy := reachedBy.insert m (hit + (if used.contains n then 1 else 0), all + 1)
  for (m, (hit, all)) in reachedBy.toList do
    IO.println s!"MODULE {m} reached {hit} of {all}"
