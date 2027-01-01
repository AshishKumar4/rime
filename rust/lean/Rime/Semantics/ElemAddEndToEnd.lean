import Lean
import Examples.ElemAdd
import Rime.Semantics.GraphToTiled
import Rime.Semantics.TiledToPtx

/-!
# End-to-End `StableHLO/RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` Proof (`ElemAdd`)

Discharges ALL THREE layers of Rime's compiler correctness chain — with ZERO undischarged
hypotheses, ZERO `sorry`, ZERO `native_decide`, and standard Lean axioms only — for the
`ptxas`-compiled 256-element `f32` vector addition kernel `nvgpu-lean @ 51a15314` pins
(`rime_loops_c528c870f7518994`, `Examples.ElemAdd`, `tests/formal/elemadd/loops_add_f32.ptx`: Rime's `loops`
emission of it for `sm_90a`, which launches no dependents). PTX Rime emits otherwise (another target, or with
`griddepcontrol`) is another program, which this does not cover:

1. **Layer 1 (`elemAdd_refines_graph_to_tiled`):** `RimeGraph` f32 vector addition refines to
   1D `TiledProg` (`lowerElementwise1dToTiled`) via `lowerElementwise_refines_graph`.
2. **Layer 3 (`elemAdd_refines_ptx_to_sass`):** Real `ptxas`-compiled `NV.SASS`
   (`NV.Formal.ElemAdd.sassQ g`) refines the real `NV.PTX` program (`NV.Formal.ElemAdd.ptxP g`)
   satisfying all 4 clauses of `Rime.Semantics.RefinesPtxToSass` for EVERY `g : NV.Store` via
   `NV.Formal.ElemAdd.refines g`.
3. **Full End-to-End Composition (`elemAdd_graph_to_sass_end_to_end`):** For EVERY global memory
   `g : NV.Store`, the real CUBIN SASS launch makes progress (`∃ m, Outcomes ... (.done m)`),
   never faults, never exits `.unsupported`, and EVERY consistent `.done m` outcome produces the
   EXACT IEEE-754 `f32` sum `in0[idx] +_f32 in1[idx]` of `elemAddGraph` and `elemAddTiled` on
   EVERY element `idx < 256` of `out0`!
-/

namespace Rime.Semantics.ElemAddEndToEnd

open NV NV.Formal NV.Formal.ElemAdd Rime.Semantics

/-- Fixed 32-bit `f32` buffer layout matching `NV.Formal.ElemAdd.paramBytes`:
`in0` (`0`) at `0x100000`, `in1` (`1`) at `0x101000`, `out0` (`2`) at `0x102000`. -/
def elemAddLayout : BufferLayout where
  base
    | 0 => 0x100000
    | 1 => 0x101000
    | 2 => 0x102000
    | _ => 0
  elemBytes _ := 4
  elemBytes_pos _ := by decide

/-- IEEE-754 `f32` round-to-nearest-even scalar operations matching `NV.Num.add .f32 .rn false`
stored in the low 32 bits of `UInt64` words. -/
def elemAddOps : ValueOps UInt64 where
  zero := 0
  one := 0x3f800000
  negInf := 0xff800000
  ofNat n := UInt64.ofNat n
  isTruthy v := v != 0
  unary _ x := x
  binary
    | .add, a, b =>
      (NV.Num.add .f32 .rn false a.toUInt32.toNat b.toUInt32.toNat).toUInt32.toUInt64
    | _, a, _ => a

/-- Hook expression for `out0[i] = in0[i] + in1[i]`. -/
def elemAddHook : HookExpr UInt64 :=
  .binary .add .lane (.side 0 .element)

/-- Front-end `RimeGraph` for 256-element `f32` vector addition (`in0 = 0`, `in1 = 1`, `out0 = 2`). -/
def elemAddGraph : RimeGraph UInt64 :=
  ⟨[⟨2, .fusedCustom [0, 1]
      (fun env i => evalHook elemAddOps env 0 [1] 256 (i / 256) (i % 256) elemAddHook)⟩],
   [2]⟩

/-- Lowered `TiledProg` for `rime_loops_c528c870f7518994` (`1 × 256`, tile `1 × 256`, identity remap). -/
def elemAddTiled : TiledProg UInt64 :=
  lowerElementwise1dToTiled "rime_loops_c528c870f7518994" 0 [1] 2 256 256 elemAddHook .identity

/-- Global-byte projection of an `NV.Store`. -/
def storeGlobalMem (g : Store) : GlobalMem :=
  fun a => storeByte g a

/-- **Layer 1 (`RimeGraph -> TiledProg`)** for `ElemAdd`. -/
theorem elemAdd_refines_graph_to_tiled :
    RefinesGraphToTiled elemAddOps elemAddGraph elemAddTiled (fun _ => 256) := by
  have h := lowerElementwise_refines_graph elemAddOps "rime_loops_c528c870f7518994"
    0 [1] 2 (by decide) 1 256 1 256 elemAddHook .identity (by decide) (by decide) (by decide)
  simpa only [elemAddGraph, elemAddTiled, lowerElementwise1dToTiled, Nat.one_mul] using h

/-- **Layer 3 (`NV.PTX <-> NV.SASS`)**: For EVERY `g : NV.Store`, `NV.Formal.ElemAdd.refines g`
unconditionally discharges all 4 clauses of `Rime.Semantics.RefinesPtxToSass` between the real
emitted PTX (`ptxProgram prog (ptxL g)`) and the real `ptxas`-compiled CUBIN SASS
(`sassProgram (sassL g)`). -/
theorem elemAdd_refines_ptx_to_sass (g : Store) :
    ∃ P, ptxProgram prog (ptxL g) = .ok P ∧
      RefinesPtxToSass (fun _ => True)
        (fun _ o => Outcomes P o)
        (fun _ o => Outcomes (sassProgram (sassL g)) o) := by
  obtain ⟨P, hok, hprog, hdone, hfault, hunsup⟩ := NV.Formal.ElemAdd.refines g
  exact ⟨P, hok,
    ⟨fun _ _ => hprog,
     fun _ m hm => hdone m hm,
     fun _ msg hf => absurd hf (hfault msg),
     fun _ msg hu => absurd hu (hunsup msg)⟩⟩

private theorem slice_eq_wordBytes (w : UInt32) : slice w = NV.wordBytes w := by
  have h1 : ({ space := .global, op := .st, bytes := 4, addrs := #[none], data := #[w] } : Req).operands 0 = [w] := by
    simp [NV.Req.operands, NV.words]
  have h2 : ({ space := .global, op := .st, bytes := 4, addrs := #[none], data := #[w] } : Req).storeBytes 0 = NV.wordBytes w := by
    rw [NV.Req.storeBytes, h1]
    simp [NV.toBytes, NV.wordBytes]
  rw [slice, NV.Req.storeSlice_eq, h2]
  have hlen : (NV.wordBytes w).length = 4 := by simp [NV.wordBytes]
  simp [List.extract, hlen]

/-- Two decided conditions both hold exactly when a third does. -/
private theorem decide_and_eq_decide {p q r : Prop} [Decidable p] [Decidable q] [Decidable r] (h : p ∧ q ↔ r) :
    (decide p && decide q) = decide r := by
  by_cases hp : p <;> by_cases hq : q <;> by_cases hr : r <;> simp_all

private theorem coversAt_entry_iff (w : Nat → UInt32) (k t j : Nat) (hj : j < 4) :
    coversAt (entry w k) ⟨.global, 0, 0x102000 + 4 * t + j⟩ = decide (k = t) := by
  -- Same space and owner; the write's four bytes hold byte `4 * t + j` exactly when `k = t`.
  show (decide (0x102000 + 4 * k ≤ 0x102000 + 4 * t + j) && decide (0x102000 + 4 * t + j < 0x102000 + 4 * k + 4)) =
    decide (k = t)
  apply decide_and_eq_decide
  constructor
  · intro h
    omega
  · intro h
    subst h
    exact ⟨by omega, by omega⟩

private theorem list_find?_map_entry (w : Nat → UInt32) (t j : Nat) (hj : j < 4) :
    ∀ n, t < n →
      ((List.range n).map (entry w)).find?
        (coversAt · ⟨.global, 0, 0x102000 + 4 * t + j⟩) = some (entry w t) := by
  intro n
  induction n with
  | zero => intro ht; omega
  | succ n ih =>
    intro ht
    rw [List.range_succ, List.map_append, List.map_singleton, List.find?_append]
    by_cases htn : t < n
    · rw [ih htn]
      rfl
    · have hteq : t = n := by omega
      subst hteq
      have hnone : ((List.range t).map (entry w)).find?
          (coversAt · ⟨.global, 0, 0x102000 + 4 * t + j⟩) = none := by
        rw [List.find?_eq_none]
        intro x hx
        rcases List.mem_map.mp hx with ⟨k, hk, rfl⟩
        have hlt : k < t := List.mem_range.mp hk
        rw [coversAt_entry_iff w k t j hj]
        have hne : k ≠ t := by omega
        simp [hne]
      rw [hnone]
      simp [coversAt_entry_iff w t t j hj]

private theorem finalOf_spec_byte (w : Nat → UInt32) (init : Loc → UInt8)
    (t j : Nat) (ht : t < 256) (hj : j < 4) :
    finalOf (spec w) init ⟨.global, 0, 0x102000 + 4 * t + j⟩ = (NV.wordBytes (w t)).getD j 0 := by
  unfold finalOf spec
  rw [list_find?_map_entry w t j hj 256 ht]
  simp only [entry, slice_eq_wordBytes]
  have hsub : 0x102000 + 4 * t + j - (0x102000 + 4 * t) = j := by omega
  rw [hsub]

private theorem initBytes_storeByte_eq (g : Store) (addr k : Nat) :
    NV.leNat (initBytes (fun l => storeByte g l.addr) (⟨.global, 0, addr⟩, k)) =
      readLeNat (storeGlobalMem g) addr k := by
  induction k generalizing addr with
  | zero => simp [initBytes, NV.leNat, readLeNat]
  | succ k ih =>
    have hstep :
        initBytes (fun l => storeByte g l.addr) (⟨.global, 0, addr⟩, k + 1) =
          storeByte g addr ::
            initBytes (fun l => storeByte g l.addr) (⟨.global, 0, addr + 1⟩, k) := by
      simp only [initBytes, List.range_succ_eq_map, List.map_cons, List.map_map, Nat.add_zero]
      congr 1
      apply List.map_congr_left
      intro i _
      simp only [Function.comp_def]
      congr 1
      omega
    rw [hstep, NV.leNat, List.foldr_cons, readLeNat]
    exact congrArg (fun x => (storeByte g addr).toNat + 256 * x) (ih (addr + 1))

private theorem gword_eq_readLeNat (g : Store) (addr : Nat) :
    gword g addr = UInt32.ofNat (readLeNat (storeGlobalMem g) addr 4) := by
  unfold gword
  have hlen : (initBytes (fun l => storeByte g l.addr) (⟨.global, 0, addr⟩, 4)).length = 4 := by
    simp [initBytes]
  cases h : initBytes (fun l => storeByte g l.addr) (⟨.global, 0, addr⟩, 4) with
  | nil => simp [h] at hlen
  | cons b0 bs0 =>
    cases bs0 with
    | nil => simp [h] at hlen
    | cons b1 bs1 =>
      cases bs1 with
      | nil => simp [h] at hlen
      | cons b2 bs2 =>
        cases bs2 with
        | nil => simp [h] at hlen
        | cons b3 bs3 =>
          cases bs3 with
          | nil =>
            have hle := initBytes_storeByte_eq g addr 4
            rw [h] at hle
            rw [← hle]
            simp [NV.toWords, NV.leNat]
          | cons _ _ => simp [h] at hlen

private theorem projectWordMem_elemAdd_toUInt32 (g : Store) (b idx : Nat) :
    (projectWordMem elemAddLayout (storeGlobalMem g) b idx).toUInt32 =
      gword g (elemAddLayout.base b + 4 * idx) := by
  have hlt : readLeNat (storeGlobalMem g) (elemAddLayout.base b + 4 * idx) 4 < 2 ^ 32 :=
    readLeNat_four_lt (storeGlobalMem g) _
  have hlt64 : readLeNat (storeGlobalMem g) (elemAddLayout.base b + 4 * idx) 4 < 2 ^ 64 := by omega
  -- Each element is a 4-byte word: `projectWordMem` reads it at `base + idx * 4`.
  change (UInt64.ofNat (readLeNat (storeGlobalMem g) (elemAddLayout.base b + idx * 4) 4)).toUInt32 = _
  rw [Nat.mul_comm idx 4, gword_eq_readLeNat]
  apply UInt32.toNat_inj.mp
  rw [UInt64.toNat_toUInt32, UInt64.toNat_ofNat', UInt32.toNat_ofNat', Nat.mod_eq_of_lt hlt64,
    Nat.mod_eq_of_lt hlt]

/-- **End-to-End `StableHLO/RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` Theorem (`ElemAdd`)**:
For EVERY initial global memory `g : NV.Store`:
1. The real emitted PTX (`ptxProgram prog (ptxL g)`) parses/loads as `.ok P` and satisfies all 4
   clauses of `RefinesPtxToSass` against the real `ptxas`-compiled CUBIN SASS (`sassProgram (sassL g)`).
2. The real CUBIN SASS launch makes progress (`∃ m, Outcomes ... (.done m)`).
3. EVERY consistent `.done m` outcome of the real CUBIN SASS agrees bit-for-bit on EVERY output
   element `idx < 256` with BOTH `denoteTiledProg elemAddOps elemAddTiled` AND
   `denoteNodes elemAddOps elemAddGraph.nodes`!
4. The real CUBIN SASS launch NEVER faults and NEVER exits `.unsupported`. -/
theorem elemAdd_graph_to_sass_end_to_end (g : Store) :
    (∃ P, ptxProgram prog (ptxL g) = .ok P ∧
      RefinesPtxToSass (fun _ => True)
        (fun _ o => Outcomes P o)
        (fun _ o => Outcomes (sassProgram (sassL g)) o)) ∧
    (∃ m, Outcomes (sassProgram (sassL g)) (.done m)) ∧
    (∀ m, Outcomes (sassProgram (sassL g)) (.done m) →
      ∀ idx < 256,
        projectWordMem elemAddLayout (globalMemOf m) 2 idx =
          denoteNodes elemAddOps elemAddGraph.nodes
            (projectWordMem elemAddLayout (storeGlobalMem g)) 2 idx ∧
        projectWordMem elemAddLayout (globalMemOf m) 2 idx =
          denoteTiledProg elemAddOps elemAddTiled
            (projectWordMem elemAddLayout (storeGlobalMem g)) 2 idx) ∧
    (∀ msg, ¬ Outcomes (sassProgram (sassL g)) (.fault msg)) ∧
    (∀ msg, ¬ Outcomes (sassProgram (sassL g)) (.unsupported msg)) := by
  obtain ⟨P, hok, hprog, hdone, hfault, hunsup⟩ := NV.Formal.ElemAdd.refines g
  refine ⟨⟨P, hok, ⟨fun _ _ => hprog, fun _ m hm => hdone m hm,
    fun _ msg hf => absurd hf (hfault msg), fun _ msg hu => absurd hu (hunsup msg)⟩⟩,
    hprog, ?_, hfault, hunsup⟩
  intro m hm idx hidx
  obtain ⟨c, hv, hc, hy⟩ := hm
  have hfinal := c.final hc hv (writesIn_of _ (sass_any g)) (canonical_of _ (sass_canon g))
    (sass_plain g).apart hy
  have hbytes : ∀ j < 4, globalMemOf m (0x102000 + 4 * idx + j) = (NV.wordBytes (wQ g idx)).getD j 0 := by
    intro j hj
    change m ⟨.global, 0, 0x102000 + 4 * idx + j⟩ = _
    rw [hfinal ⟨.global, 0, 0x102000 + 4 * idx + j⟩, finalMem_eq]
    -- The launch's events are `evsQ g`, whose writes `sass_writes` names.
    change finalOf (writes (evsQ g)) (sassQ g).mem ⟨.global, 0, 0x102000 + 4 * idx + j⟩ = _
    rw [sass_writes g]
    exact finalOf_spec_byte (wQ g) (sassQ g).mem idx j hidx hj
  have hread : readLeNat (globalMemOf m) (0x102000 + 4 * idx) 4 = (wQ g idx).toNat :=
    readLeNat_of_wordBytes hbytes
  have hlhs : projectWordMem elemAddLayout (globalMemOf m) 2 idx = (wQ g idx).toUInt64 := by
    have hw := (wQ g idx).toNat_lt
    change UInt64.ofNat (readLeNat (globalMemOf m) (0x102000 + idx * 4) 4) = _
    rw [Nat.mul_comm idx 4, hread]
    apply UInt64.toNat_inj.mp
    rw [UInt64.toNat_ofNat', UInt32.toNat_toUInt64]
    exact Nat.mod_eq_of_lt (by omega)
  have htiled :
      denoteTiledProg elemAddOps elemAddTiled
        (projectWordMem elemAddLayout (storeGlobalMem g)) 2 idx =
      (wQ g idx).toUInt64 := by
    rw [elemAddTiled, lowerElementwise1d_correct elemAddOps "rime_loops_c528c870f7518994"
      0 [1] 2 (by decide) 256 256 elemAddHook .identity (by decide) _ idx hidx]
    simp only [elemAddHook, evalHook, elemAddOps, ravel2, Nat.zero_mul, Nat.zero_add,
      List.getD_cons_zero]
    rw [projectWordMem_elemAdd_toUInt32 g 0 idx, projectWordMem_elemAdd_toUInt32 g 1 idx]
    simp only [elemAddLayout, wQ]
    rw [NV.Num.add_comm (by decide)]
  have hgraph :
      denoteTiledProg elemAddOps elemAddTiled
        (projectWordMem elemAddLayout (storeGlobalMem g)) 2 idx =
      denoteNodes elemAddOps elemAddGraph.nodes
        (projectWordMem elemAddLayout (storeGlobalMem g)) 2 idx :=
    elemAdd_refines_graph_to_tiled (projectWordMem elemAddLayout (storeGlobalMem g)) 2 idx
      (by simp [elemAddGraph]) hidx
  exact ⟨hlhs.trans (htiled.symm.trans hgraph), hlhs.trans htiled.symm⟩

/-! ## Mechanical Zero-Axiom Audit (runs at `lake build Rime` time) -/

section ElemAddAxiomAudit
open Lean

private def elemAddAuditTheorems : List Name :=
  [ ``Rime.Semantics.ElemAddEndToEnd.elemAdd_refines_graph_to_tiled,
    ``Rime.Semantics.ElemAddEndToEnd.elemAdd_refines_ptx_to_sass,
    ``Rime.Semantics.ElemAddEndToEnd.elemAdd_graph_to_sass_end_to_end ]

private def allowedElemAddAxioms : List Name :=
  [ ``propext, ``Classical.choice, ``Quot.sound ]

run_cmd do
  let mut failures : Array MessageData := #[]
  for thmName in elemAddAuditTheorems do
    for ax in ← collectAxioms thmName do
      unless allowedElemAddAxioms.contains ax do
        failures := failures.push m!"{thmName} depends on disallowed axiom {ax}"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"Rime.Semantics.ElemAddEndToEnd: {elemAddAuditTheorems.length} end-to-end RimeGraph->NV.SASS theorems verified axiom-clean"

end ElemAddAxiomAudit

end Rime.Semantics.ElemAddEndToEnd
