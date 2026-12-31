import Lean
import Rime.Graph.Order
import Rime.Semantics.GraphToTiled

/-!
# Formal Soundness Model for Monolithic Pruned & PDL CUDA Graphs (Row 21578 + Row 21536)

Proves unbounded semantic equivalence, wait-order preservation, and race-freedom over a flat
`AtomicOp` operational model (`fill`, `copy`, `kernel` with explicit `Reads`/`Writes`/`WellBehaved`
locality) mirroring `rime-runtime` + `rime-graph`, plus a compositional interface into
`Rime.Semantics.end_to_end_pipeline_equivalence`:
1. **Wait-Frontier Splicing (`splice_preserves_before`)**: removing any pruned node `v` by
   forwarding every predecessor of `v` directly to every successor of `v` preserves exact
   `Rime.Graph.Before` reachability between all surviving nodes under `Forward n W`.
2. **Atomic Post-Placement Pruning (`prune_zero_fill_sound`, `prune_zero_copy_sound`,
   `prune_identity_copy_sound`, `prune_overwritten_fill_sound`, `prune_dead_private_write_sound`)**:
   eliminating zero-byte fills/copies, identity copies, overwritten fills, and dead private writes
   in `execGraph` preserves exact `GlobalMem` on every observable byte.
3. **PDL Split-Phase Commutation (`atomic_commute`, `pdl_split_preserves_mem`)**:
   when a consumer's prologue (before `griddepcontrol.wait`) is data-independent of the producer,
   executing `prologue` ahead of `prod` yields bit-exact final `GlobalMem` on every byte.
4. **Native `IF`/`SWITCH` Conditional Model (`if_else_eq_guarded_arms`,
   `switch_eq_disjoint_flags`)**: single `size = 2` `IF` and `size = N` `SWITCH` dispatches over
   `AtomicOp` lists match sequential mutually-exclusive flag-guarded dispatches identically.
5. **Compositional End-to-End Interface (`pruned_monolithic_graph_preserves_e2e`)**: composes
   any `RefinesPrunedGraph` refinement hypothesis over pinned `NV.Formal.Outcome` with
   `Rime.Semantics.end_to_end_pipeline_equivalence` (discharging `RefinesPrunedGraph` for the
   concrete Rust pruner remains an explicit obligation).

Zero `sorry`, zero custom axioms (mechanically checked at build time by the `run_cmd` audit).
-/

namespace Rime.Semantics.GraphPruning

open scoped Classical
open Rime.Graph (Before Forward)

/-! ## 1. Wait-Frontier Splicing (`rime-runtime/src/graph.rs` `Builder::add`) -/

/-- Wait relation obtained by pruning node `v` and wiring every predecessor of `v` directly to
every successor of `v` (matching `Builder::add` frontier forwarding). -/
def spliceWait (W : Nat → Nat → Prop) (v a b : Nat) : Prop :=
  a ≠ v ∧ b ≠ v ∧ (W a b ∨ (W a v ∧ W v b))

theorem spliceWait_forward {n : Nat} {W : Nat → Nat → Prop} (hW : Forward n W) (v : Nat) :
    Forward n (spliceWait W v) := by
  intro a b h
  rcases h.2.2 with h1 | ⟨h1, h2⟩
  · exact hW a b h1
  · exact ⟨lt_trans (hW a v h1).1 (hW v b h2).1, (hW v b h2).2⟩

private theorem splice_forward {W : Nat → Nat → Prop} {v a b : Nat}
    (h : Before (spliceWait W v) a b) : Before W a b := by
  induction h with
  | single hs =>
    rcases hs.2.2 with h1 | ⟨h1, h2⟩
    · exact Relation.TransGen.single h1
    · exact Relation.TransGen.tail (Relation.TransGen.single h1) h2
  | tail _ hs ih =>
    rcases hs.2.2 with h1 | ⟨h1, h2⟩
    · exact ih.tail h1
    · exact (ih.tail h1).tail h2

private theorem splice_backward_aux {n : Nat} {W : Nat → Nat → Prop} (hW : Forward n W)
    (v : Nat) {a b : Nat} (h : Before W a b) :
    (a ≠ v → b ≠ v → Before (spliceWait W v) a b) ∧
    (a ≠ v → b = v → ∃ u, u ≠ v ∧ (a = u ∨ Before (spliceWait W v) a u) ∧ W u v) := by
  induction h with
  | @single y hay =>
    refine ⟨?_, ?_⟩
    · intro hav hyv
      exact Relation.TransGen.single ⟨hav, hyv, Or.inl hay⟩
    · intro hav hyv
      subst hyv
      exact ⟨a, hav, Or.inl rfl, hay⟩
  | @tail y z _ hyz ih =>
    refine ⟨?_, ?_⟩
    · intro hav hzv
      by_cases hyv : y = v
      · rcases ih.2 hav hyv with ⟨u, huv, hau, huvW⟩
        have hs : spliceWait W v u z := ⟨huv, hzv, Or.inr ⟨huvW, hyv ▸ hyz⟩⟩
        rcases hau with rfl | hbef
        · exact Relation.TransGen.single hs
        · exact hbef.tail hs
      · exact (ih.1 hav hyv).tail ⟨hyv, hzv, Or.inl hyz⟩
    · intro hav hzv
      subst hzv
      by_cases hyv : y = v
      · subst hyv
        have hlt := (hW y y hyz).1
        omega
      · exact ⟨y, hyv, Or.inr (ih.1 hav hyv), hyz⟩

/-- **Wait-Frontier Splicing Theorem**: Under `Forward n W` (satisfied by every valid `rime-graph`
plan via `Valid.forward`), splicing out any pruned node `v` by forwarding predecessors to
successors preserves exact `Before` reachability between ALL surviving nodes. -/
theorem splice_preserves_before {n : Nat} {W : Nat → Nat → Prop} (hW : Forward n W)
    {v a b : Nat} (ha : a ≠ v) (hb : b ≠ v) :
    Before (spliceWait W v) a b ↔ Before W a b :=
  ⟨splice_forward, fun h => (splice_backward_aux hW v h).1 ha hb⟩

/-! ## 2. Placed CUDA Graph Operational Model over `GlobalMem` -/

/-- Byte range `[base, base + len)`. -/
def inRange (base len a : Nat) : Prop :=
  base ≤ a ∧ a < base + len

/-- Decodes a little-endian `U32` word at `addr` from flat global byte memory `m`. -/
def readU32 (m : GlobalMem) (addr : Nat) : Nat :=
  (m addr).toNat + (m (addr + 1)).toNat * 256 +
  (m (addr + 2)).toNat * 65536 + (m (addr + 3)).toNat * 16777216

/-- Atomic placed CUDA graph operations (`fill`, `copy`, `kernel`). -/
inductive AtomicOp where
  | fill (dst len : Nat) (val : UInt8)
  | copy (src dst len : Nat)
  | kernel (readSet writeSet : Nat → Prop) (exec : GlobalMem → GlobalMem)

/-- Byte read footprint of an `AtomicOp`. -/
def AtomicOp.Reads : AtomicOp → Nat → Prop
  | .fill _ _ _, _ => False
  | .copy src _ len, a => inRange src len a
  | .kernel R _ _, a => R a

/-- Byte write footprint of an `AtomicOp`. -/
def AtomicOp.Writes : AtomicOp → Nat → Prop
  | .fill dst len _, a => inRange dst len a
  | .copy _ dst len, a => inRange dst len a
  | .kernel _ W _, a => W a

/-- Locality contract satisfied by every well-formed CUDA graph node:
- bytes inside `Writes` depend ONLY on bytes inside `Reads`,
- bytes outside `Writes` are left strictly unchanged. -/
def AtomicOp.WellBehaved : AtomicOp → Prop
  | .fill _ _ _ => True
  | .copy _ _ _ => True
  | .kernel R W f =>
    (∀ m1 m2, (∀ a, R a → m1 a = m2 a) → ∀ a, W a → f m1 a = f m2 a) ∧
    (∀ m a, ¬ W a → f m a = m a)

/-- Denotational execution of one `AtomicOp` on flat `GlobalMem`. -/
noncomputable def execAtomic (op : AtomicOp) (m : GlobalMem) : GlobalMem :=
  match op with
  | .fill dst len val =>
    fun a => if inRange dst len a then val else m a
  | .copy src dst len =>
    fun a => if inRange dst len a then m (src + (a - dst)) else m a
  | .kernel _ _ f => f m

/-- Sequential execution of a placed CUDA graph segment on `GlobalMem`. -/
noncomputable def execGraph (ops : List AtomicOp) (m : GlobalMem) : GlobalMem :=
  ops.foldl (fun cur op => execAtomic op cur) m

theorem execGraph_nil (m : GlobalMem) : execGraph [] m = m := rfl

theorem execGraph_cons (op : AtomicOp) (rest : List AtomicOp) (m : GlobalMem) :
    execGraph (op :: rest) m = execGraph rest (execAtomic op m) := rfl

theorem execGraph_append (xs ys : List AtomicOp) (m : GlobalMem) :
    execGraph (xs ++ ys) m = execGraph ys (execGraph xs m) := by
  simp only [execGraph, List.foldl_append]

/-- Every `WellBehaved` `AtomicOp` leaves bytes outside its `Writes` untouched. -/
theorem execAtomic_frame {op : AtomicOp} (hw : op.WellBehaved) (m : GlobalMem) {a : Nat}
    (hnot : ¬ op.Writes a) : execAtomic op m a = m a := by
  cases op with
  | fill dst len val =>
    simp only [AtomicOp.Writes] at hnot
    simp only [execAtomic, hnot, ↓reduceIte]
  | copy src dst len =>
    simp only [AtomicOp.Writes] at hnot
    simp only [execAtomic, hnot, ↓reduceIte]
  | kernel R W f =>
    exact hw.2 m a hnot

/-- Every `WellBehaved` `AtomicOp` writes values depending ONLY on `Reads`. -/
theorem execAtomic_writes_congr {op : AtomicOp} (hw : op.WellBehaved) {m1 m2 : GlobalMem}
    (hreads : ∀ a, op.Reads a → m1 a = m2 a) {a : Nat} (hwrite : op.Writes a) :
    execAtomic op m1 a = execAtomic op m2 a := by
  cases op with
  | fill dst len val =>
    simp only [AtomicOp.Writes] at hwrite
    simp only [execAtomic, hwrite, ↓reduceIte]
  | copy src dst len =>
    simp only [AtomicOp.Writes, inRange] at hwrite
    simp only [execAtomic, inRange, hwrite.1, hwrite.2, and_self, ↓reduceIte]
    apply hreads
    simp only [AtomicOp.Reads, inRange]
    omega
  | kernel R W f =>
    exact hw.1 m1 m2 hreads a hwrite

/-- If two memories agree outside `Bad` and `op` reads nothing in `Bad`, their post-states agree
outside `Bad` (and also at every byte `op` writes). -/
theorem execAtomic_agrees_outside {op : AtomicOp} (hw : op.WellBehaved) {Bad : Nat → Prop}
    (hnoRead : ∀ a, Bad a → ¬ op.Reads a) {m1 m2 : GlobalMem}
    (hag : ∀ a, ¬ Bad a → m1 a = m2 a) :
    ∀ a, (¬ Bad a ∨ op.Writes a) → execAtomic op m1 a = execAtomic op m2 a := by
  have hr : ∀ a, op.Reads a → m1 a = m2 a := fun a hra =>
    hag a (fun hba => hnoRead a hba hra)
  intro a h
  by_cases hwa : op.Writes a
  · exact execAtomic_writes_congr hw hr hwa
  · rcases h with hnb | hwa'
    · rw [execAtomic_frame hw m1 hwa, execAtomic_frame hw m2 hwa, hag a hnb]
    · exact absurd hwa' hwa

/-- Inductive graph-segment congruence outside an unread region `Bad`. -/
theorem execGraph_agrees_outside {ops : List AtomicOp} {Bad : Nat → Prop}
    (hw : ∀ op ∈ ops, op.WellBehaved)
    (hnoRead : ∀ op ∈ ops, ∀ a, Bad a → ¬ op.Reads a)
    {m1 m2 : GlobalMem} (hag : ∀ a, ¬ Bad a → m1 a = m2 a) :
    ∀ a, ¬ Bad a → execGraph ops m1 a = execGraph ops m2 a := by
  induction ops generalizing m1 m2 with
  | nil => exact hag
  | cons op rest ih =>
    intro a hnb
    have hw_op : op.WellBehaved := hw op (List.mem_cons_self)
    have hr_op : ∀ x, Bad x → ¬ op.Reads x := hnoRead op (List.mem_cons_self)
    have hag' : ∀ x, ¬ Bad x → execAtomic op m1 x = execAtomic op m2 x :=
      fun x hnx => execAtomic_agrees_outside hw_op hr_op hag x (Or.inl hnx)
    exact ih (fun o ho => hw o (List.mem_cons_of_mem op ho))
      (fun o ho => hnoRead o (List.mem_cons_of_mem op ho)) hag' a hnb

/-! ## 3. Post-Placement Graph Pruning Soundness (`rime-runtime/src/graph.rs`) -/

/-- **Zero-byte fill pruning**: a zero-length memset is an exact no-op. -/
theorem prune_zero_fill_sound (dst : Nat) (val : UInt8) (m : GlobalMem) :
    execAtomic (.fill dst 0 val) m = m := by
  funext a
  have h : ¬ inRange dst 0 a := by simp only [inRange]; omega
  simp only [execAtomic, h, ↓reduceIte]

/-- **Zero-byte copy pruning**: a zero-length memcpy is an exact no-op. -/
theorem prune_zero_copy_sound (src dst : Nat) (m : GlobalMem) :
    execAtomic (.copy src dst 0) m = m := by
  funext a
  have h : ¬ inRange dst 0 a := by simp only [inRange]; omega
  simp only [execAtomic, h, ↓reduceIte]

/-- **Identity copy pruning**: copying a byte range onto itself is an exact no-op. -/
theorem prune_identity_copy_sound (addr len : Nat) (m : GlobalMem) :
    execAtomic (.copy addr addr len) m = m := by
  funext a
  by_cases h : inRange addr len a
  · simp only [execAtomic, h, ↓reduceIte]
    have hidx : addr + (a - addr) = a := by
      rcases h with ⟨hle, _⟩
      omega
    rw [hidx]
  · simp only [execAtomic, h, ↓reduceIte]

/-- **Overwritten fill pruning**: if no op in `mid` reads `[dst, dst + len)` and `op2`
unconditionally overwrites all of `[dst, dst + len)` without reading it, then removing the
earlier `fill dst len val` preserves final `GlobalMem` on EVERY byte `a : Nat`. -/
theorem prune_overwritten_fill_sound (dst len : Nat) (val : UInt8)
    (mid : List AtomicOp) (op2 : AtomicOp)
    (hw_mid : ∀ op ∈ mid, op.WellBehaved)
    (hnoRead_mid : ∀ op ∈ mid, ∀ a, inRange dst len a → ¬ op.Reads a)
    (hw_op2 : op2.WellBehaved)
    (hnoRead_op2 : ∀ a, inRange dst len a → ¬ op2.Reads a)
    (hoverwrite : ∀ a, inRange dst len a → op2.Writes a)
    (m : GlobalMem) :
    execGraph (.fill dst len val :: (mid ++ [op2])) m =
      execGraph (mid ++ [op2]) m := by
  funext a
  rw [execGraph_cons, execGraph_append, execGraph_append]
  have hag0 : ∀ x, ¬ inRange dst len x → execAtomic (.fill dst len val) m x = m x := by
    intro x hx
    simp only [execAtomic, hx, ↓reduceIte]
  have hag_mid : ∀ x, ¬ inRange dst len x →
      execGraph mid (execAtomic (.fill dst len val) m) x = execGraph mid m x :=
    execGraph_agrees_outside hw_mid hnoRead_mid hag0
  simp only [execGraph, List.foldl_cons, List.foldl_nil]
  by_cases h : inRange dst len a
  · exact execAtomic_agrees_outside hw_op2 hnoRead_op2 hag_mid a (Or.inr (hoverwrite a h))
  · exact execAtomic_agrees_outside hw_op2 hnoRead_op2 hag_mid a (Or.inl h)

/-- **Dead private write pruning**: eliminating ANY `WellBehaved` op (fill, copy, or kernel)
whose entire write footprint lies inside a private region `Priv` disjoint from `Observable` and
never read by `rest` preserves final `GlobalMem` on EVERY observable byte! -/
theorem prune_dead_private_write_sound (op : AtomicOp) (rest : List AtomicOp)
    (Priv Observable : Nat → Prop)
    (hw_op : op.WellBehaved)
    (hpriv : ∀ a, op.Writes a → Priv a)
    (hdisj : ∀ a, Observable a → ¬ Priv a)
    (hw_rest : ∀ o ∈ rest, o.WellBehaved)
    (hnoRead : ∀ o ∈ rest, ∀ a, Priv a → ¬ o.Reads a)
    (m : GlobalMem) :
    ∀ a, Observable a → execGraph (op :: rest) m a = execGraph rest m a := by
  intro a hobs
  rw [execGraph_cons]
  have hag0 : ∀ x, ¬ Priv x → execAtomic op m x = m x :=
    fun x hnp => execAtomic_frame hw_op m (fun hwx => hnp (hpriv x hwx))
  exact execGraph_agrees_outside hw_rest hnoRead hag0 a (hdisj a hobs)

/-! ## 4. PDL Programmatic Edge Soundness (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`) -/

/-- Two `WellBehaved` `AtomicOp`s with disjoint read/write and write/write footprints commute
bit-for-bit on EVERY byte of `GlobalMem`. -/
theorem atomic_commute {op1 op2 : AtomicOp} (hw1 : op1.WellBehaved) (hw2 : op2.WellBehaved)
    (h12 : ∀ a, op1.Writes a → ¬ op2.Reads a)
    (h21 : ∀ a, op2.Writes a → ¬ op1.Reads a)
    (hww : ∀ a, op1.Writes a → ¬ op2.Writes a)
    (m : GlobalMem) :
    execAtomic op2 (execAtomic op1 m) = execAtomic op1 (execAtomic op2 m) := by
  funext a
  by_cases hw1a : op1.Writes a
  · have hnw2a : ¬ op2.Writes a := hww a hw1a
    rw [execAtomic_frame hw2 (execAtomic op1 m) hnw2a]
    apply execAtomic_writes_congr hw1
    · intro x hrx
      have hnw2x : ¬ op2.Writes x := fun hw2x => h21 x hw2x hrx
      exact (execAtomic_frame hw2 m hnw2x).symm
    · exact hw1a
  · by_cases hw2a : op2.Writes a
    · rw [execAtomic_frame hw1 (execAtomic op2 m) hw1a]
      apply execAtomic_writes_congr hw2
      · intro x hrx
        have hnw1x : ¬ op1.Writes x := fun hw1x => h12 x hw1x hrx
        exact execAtomic_frame hw1 m hnw1x
      · exact hw2a
    · rw [execAtomic_frame hw2 (execAtomic op1 m) hw2a, execAtomic_frame hw1 m hw1a,
        execAtomic_frame hw1 (execAtomic op2 m) hw1a, execAtomic_frame hw2 m hw2a]

/-- **PDL Split-Phase Equivalence**: When consumer kernel `prologue ++ [body]` places
`griddepcontrol.wait` between `prologue` and `body`, and `prologue` is data-independent of
producer `prod` (reads only outside `prod.Writes` and writes only outside `prod.Reads ∪ prod.Writes`),
launching `prologue` ahead of `prod`'s completion via `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`
yields the EXACT SAME final `GlobalMem` on EVERY byte as sequential full-edge execution! -/
theorem pdl_split_preserves_mem {prod prologue body : AtomicOp}
    (hwP : prod.WellBehaved) (hwPre : prologue.WellBehaved)
    (h12 : ∀ a, prod.Writes a → ¬ prologue.Reads a)
    (h21 : ∀ a, prologue.Writes a → ¬ prod.Reads a)
    (hww : ∀ a, prod.Writes a → ¬ prologue.Writes a)
    (m : GlobalMem) :
    execAtomic body (execAtomic prod (execAtomic prologue m)) =
      execAtomic body (execAtomic prologue (execAtomic prod m)) := by
  rw [atomic_commute hwPre hwP h21 h12 (fun a h1 h2 => hww a h2 h1) m]

/-! ## 5. Native Device-Side `IF` / `SWITCH` Conditional Node Equivalence -/

/-- Native `CU_GRAPH_COND_TYPE_IF` (`size = 2`): runs `thenOps` when `readU32 m flagAddr ≠ 0`,
otherwise `elseOps`. -/
noncomputable def execCondIf (flagAddr : Nat) (thenOps elseOps : List AtomicOp)
    (m : GlobalMem) : GlobalMem :=
  if readU32 m flagAddr ≠ 0 then execGraph thenOps m else execGraph elseOps m

/-- Guarded single-branch execution (`OnceIf`). -/
noncomputable def execGuarded (pred : GlobalMem → Bool) (ops : List AtomicOp)
    (m : GlobalMem) : GlobalMem :=
  if pred m then execGraph ops m else m

private theorem readU32_congr {m1 m2 : GlobalMem} {addr : Nat}
    (h : ∀ a, inRange addr 4 a → m1 a = m2 a) :
    readU32 m1 addr = readU32 m2 addr := by
  have h0 : m1 addr = m2 addr := h addr ⟨le_refl _, by omega⟩
  have h1 : m1 (addr + 1) = m2 (addr + 1) := h (addr + 1) ⟨by omega, by omega⟩
  have h2 : m1 (addr + 2) = m2 (addr + 2) := h (addr + 2) ⟨by omega, by omega⟩
  have h3 : m1 (addr + 3) = m2 (addr + 3) := h (addr + 3) ⟨by omega, by omega⟩
  simp only [readU32, h0, h1, h2, h3]

private theorem execGraph_preserves_range {ops : List AtomicOp} {addr len : Nat}
    (hw : ∀ op ∈ ops, op.WellBehaved)
    (hnoWrite : ∀ op ∈ ops, ∀ a, inRange addr len a → ¬ op.Writes a)
    (m : GlobalMem) :
    ∀ a, inRange addr len a → execGraph ops m a = m a := by
  induction ops generalizing m with
  | nil => intro _ _; rfl
  | cons op rest ih =>
    intro a ha
    rw [execGraph_cons]
    have hw_op := hw op List.mem_cons_self
    have hnw := hnoWrite op List.mem_cons_self a ha
    rw [ih (fun o ho => hw o (List.mem_cons_of_mem op ho))
      (fun o ho => hnoWrite o (List.mem_cons_of_mem op ho)) (execAtomic op m) a ha]
    exact execAtomic_frame hw_op m hnw

/-- **Native `CU_GRAPH_COND_TYPE_IF` Equivalence**: A single `size = 2` `IF` conditional node on
`flagAddr` equals sequential mutually-exclusive `OnceIf(flag ≠ 0)` + `OnceIf(flag = 0)` arms
whenever `thenOps` preserves the 4-byte flag word. -/
theorem if_else_eq_guarded_arms (flagAddr : Nat) (thenOps elseOps : List AtomicOp)
    (hw_then : ∀ op ∈ thenOps, op.WellBehaved)
    (hpres : ∀ op ∈ thenOps, ∀ a, inRange flagAddr 4 a → ¬ op.Writes a)
    (m : GlobalMem) :
    execCondIf flagAddr thenOps elseOps m =
      execGuarded (fun m' => decide (readU32 m' flagAddr = 0)) elseOps
        (execGuarded (fun m' => decide (readU32 m' flagAddr ≠ 0)) thenOps m) := by
  by_cases hf : readU32 m flagAddr = 0
  · simp only [execCondIf, execGuarded, hf, ne_eq, not_true_eq_false, ↓reduceIte,
      decide_false, decide_true, Bool.false_eq_true]
  · have hpres_u32 : readU32 (execGraph thenOps m) flagAddr = readU32 m flagAddr :=
      readU32_congr (execGraph_preserves_range hw_then hpres m)
    have hf' : readU32 (execGraph thenOps m) flagAddr ≠ 0 := by rw [hpres_u32]; exact hf
    simp only [execCondIf, execGuarded, hf, hf', ne_eq, not_false_eq_true, ↓reduceIte,
      decide_true, decide_false, Bool.false_eq_true]

/-- Native `CU_GRAPH_COND_TYPE_SWITCH` (`size = arms.length`): runs `arms[sel]` if `sel < arms.length`,
otherwise no-op. -/
noncomputable def execCondSwitch (selAddr : Nat) (arms : List (List AtomicOp))
    (m : GlobalMem) : GlobalMem :=
  match arms[readU32 m selAddr]? with
  | some arm => execGraph arm m
  | none => m

/-- Sequential one-hot guarded dispatch over `arms` starting at selector index `base`. -/
noncomputable def execSwitchGuarded (selAddr : Nat) (arms : List (List AtomicOp))
    (base : Nat) (m : GlobalMem) : GlobalMem :=
  match arms with
  | [] => m
  | arm :: rest =>
    let m1 := execGuarded (fun cur => decide (readU32 cur selAddr = base)) arm m
    execSwitchGuarded selAddr rest (base + 1) m1

private theorem execSwitchGuarded_noop (selAddr : Nat) (arms : List (List AtomicOp))
    (base : Nat) (m : GlobalMem) (hlt : readU32 m selAddr < base) :
    execSwitchGuarded selAddr arms base m = m := by
  induction arms generalizing base with
  | nil => rfl
  | cons arm rest ih =>
    have hne : readU32 m selAddr ≠ base := by omega
    simp only [execSwitchGuarded, execGuarded, hne, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact ih (base + 1) (by omega)

private theorem switch_eq_disjoint_flags_aux (selAddr : Nat) (arms : List (List AtomicOp))
    (base : Nat)
    (hw : ∀ arm ∈ arms, ∀ op ∈ arm, op.WellBehaved)
    (hpres : ∀ arm ∈ arms, ∀ op ∈ arm, ∀ a, inRange selAddr 4 a → ¬ op.Writes a)
    (m : GlobalMem) (hge : base ≤ readU32 m selAddr) :
    (match arms[readU32 m selAddr - base]? with
     | some arm => execGraph arm m
     | none => m) =
      execSwitchGuarded selAddr arms base m := by
  induction arms generalizing base with
  | nil =>
    simp only [List.getElem?_nil, execSwitchGuarded]
  | cons arm rest ih =>
    by_cases heq : readU32 m selAddr = base
    · have hsub : readU32 m selAddr - base = 0 := by omega
      simp only [hsub, List.getElem?_cons_zero, execSwitchGuarded, execGuarded, heq,
        decide_true, ↓reduceIte]
      have hsel : readU32 (execGraph arm m) selAddr = base := by
        rw [readU32_congr (execGraph_preserves_range
          (hw arm List.mem_cons_self) (hpres arm List.mem_cons_self) m), heq]
      exact (execSwitchGuarded_noop selAddr rest (base + 1) (execGraph arm m) (by omega)).symm
    · have hgt : base < readU32 m selAddr := by omega
      have hsub : readU32 m selAddr - base = (readU32 m selAddr - (base + 1)) + 1 := by omega
      simp only [hsub, List.getElem?_cons_succ, execSwitchGuarded, execGuarded, heq,
        decide_false, Bool.false_eq_true, ↓reduceIte]
      exact ih (base + 1)
        (fun a ha => hw a (List.mem_cons_of_mem arm ha))
        (fun a ha => hpres a (List.mem_cons_of_mem arm ha))
        (by omega)

/-- **Native `CU_GRAPH_COND_TYPE_SWITCH` Equivalence**: A single `SWITCH` conditional node over
`arms` matches sequential disjoint selector-guarded branches identically whenever no arm mutates
the 4-byte selector word. -/
theorem switch_eq_disjoint_flags (selAddr : Nat) (arms : List (List AtomicOp))
    (hw : ∀ arm ∈ arms, ∀ op ∈ arm, op.WellBehaved)
    (hpres : ∀ arm ∈ arms, ∀ op ∈ arm, ∀ a, inRange selAddr 4 a → ¬ op.Writes a)
    (m : GlobalMem) :
    execCondSwitch selAddr arms m = execSwitchGuarded selAddr arms 0 m := by
  simpa only [execCondSwitch, Nat.sub_zero] using
    switch_eq_disjoint_flags_aux selAddr arms 0 hw hpres m (Nat.zero_le _)

/-! ## 6. Composition into End-to-End `21536` Pipeline (`NV.Formal.Outcome`) -/

/-- Refinement of a pruned / PDL-optimized monolithic CUDA graph (`optOutcomes`) against its
unpruned `NV.SASS` graph (`sassOutcomes`) over pinned `NV.Formal.Outcome` on all bytes covered
by `Observable`. -/
def RefinesPrunedGraph (Observable : Nat → Prop) (validInit : GlobalMem → Prop)
    (sassOutcomes optOutcomes : GlobalMem → NV.Formal.Outcome → Prop) : Prop :=
  (∀ initG, validInit initG → ∃ m, optOutcomes initG (.done m)) ∧
  (∀ initG m, optOutcomes initG (.done m) →
    ∃ m', sassOutcomes initG (.done m') ∧ ∀ a, Observable a → m ⟨.global, 0, a⟩ = m' ⟨.global, 0, a⟩) ∧
  (∀ initG msg, optOutcomes initG (.fault msg) → sassOutcomes initG (.fault msg)) ∧
  (∀ initG msg, optOutcomes initG (.unsupported msg) → sassOutcomes initG (.unsupported msg))

private theorem readLeNat_congr_on {m1 m2 : GlobalMem} {Observable : Nat → Prop}
    (h : ∀ a, Observable a → m1 a = m2 a) :
    ∀ addr n, (∀ k < n, Observable (addr + k)) → readLeNat m1 addr n = readLeNat m2 addr n
  | _, 0, _ => rfl
  | addr, k + 1, hcov => by
    have h0 : m1 addr = m2 addr :=
      h addr (by simpa only [Nat.add_zero] using hcov 0 (Nat.zero_lt_succ k))
    have hrest : readLeNat m1 (addr + 1) k = readLeNat m2 (addr + 1) k :=
      readLeNat_congr_on h (addr + 1) k (fun j hj => by
        have h1 := hcov (j + 1) (Nat.succ_lt_succ hj)
        have heq : addr + 1 + j = addr + (j + 1) := by omega
        rw [heq]
        exact h1)
    simp only [readLeNat, h0, hrest]

private theorem projectWordMem_congr_on (layout : BufferLayout) {m1 m2 : GlobalMem}
    {Observable : Nat → Prop} (h : ∀ a, Observable a → m1 a = m2 a)
    {b idx : Nat}
    (hcov : ∀ k < layout.elemBytes b, Observable (layout.base b + idx * layout.elemBytes b + k)) :
    projectWordMem layout m1 b idx = projectWordMem layout m2 b idx := by
  simp only [projectWordMem]
  congr 1
  exact readLeNat_congr_on h (layout.base b + idx * layout.elemBytes b) (layout.elemBytes b) hcov

/-- **End-to-End Pruned + PDL Monolithic CUDA Graph Equivalence**:
Composes `RefinesPrunedGraph` with `Rime.Semantics.end_to_end_pipeline_equivalence`: on every
valid initial memory, the pruned & PDL-optimized monolithic `CUgraphExec` makes progress, never
faults or exits `.unsupported`, and agrees on EVERY output buffer element with `denoteNodes ops g.nodes`! -/
theorem pruned_monolithic_graph_preserves_e2e
    (ops : ValueOps UInt64) (layout : BufferLayout)
    (g : RimeGraph UInt64) (tp : TiledProg UInt64)
    (outSize : BufferId → Nat) (Observable : Nat → Prop) (validInit : GlobalMem → Prop)
    (ptxOutcomes sassOutcomes optOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (houts : ∀ b, b ∈ g.outputs → b ∈ tp.outputBuffers)
    (hobs : ∀ b idx k, b ∈ g.outputs → idx < outSize b → k < layout.elemBytes b →
      Observable (layout.base b + idx * layout.elemBytes b + k))
    (h1 : RefinesGraphToTiled ops g tp outSize)
    (h2 : RefinesTiledToPtx ops layout tp outSize validInit ptxOutcomes)
    (h3 : RefinesPtxToSass validInit ptxOutcomes sassOutcomes)
    (h4 : RefinesPrunedGraph Observable validInit sassOutcomes optOutcomes) :
    (∀ initG, validInit initG → ∃ m, optOutcomes initG (.done m)) ∧
    (∀ initG m, validInit initG → optOutcomes initG (.done m) →
      ∀ b idx, b ∈ g.outputs → idx < outSize b →
        projectWordMem layout (globalMemOf m) b idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) b idx) ∧
    (∀ initG msg, validInit initG → ¬ optOutcomes initG (.fault msg)) ∧
    (∀ initG msg, validInit initG → ¬ optOutcomes initG (.unsupported msg)) := by
  have he2e := end_to_end_pipeline_equivalence ops layout g tp outSize validInit
    ptxOutcomes sassOutcomes houts h1 h2 h3
  refine ⟨h4.1, ?_, ?_, ?_⟩
  · intro initG m hval hopt b idx hb hidx
    rcases h4.2.1 initG m hopt with ⟨ms, hsass, hbytes⟩
    rw [projectWordMem_congr_on layout (m1 := globalMemOf m) (m2 := globalMemOf ms) hbytes
      (fun k hk => hobs b idx k hb hidx hk)]
    exact he2e.2.1 initG ms hval hsass b idx hb hidx
  · intro initG msg hval hfault
    exact he2e.2.2.1 initG msg hval (h4.2.2.1 initG msg hfault)
  · intro initG msg hval hunsup
    exact he2e.2.2.2 initG msg hval (h4.2.2.2 initG msg hunsup)

/-! ## Mechanical Zero-Axiom Audit (runs at `lake build Rime` time) -/

section AxiomAudit
open Lean

private def graphPruningAuditTheorems : List Name :=
  [ ``Rime.Semantics.GraphPruning.spliceWait_forward,
    ``Rime.Semantics.GraphPruning.splice_preserves_before,
    ``Rime.Semantics.GraphPruning.prune_zero_fill_sound,
    ``Rime.Semantics.GraphPruning.prune_zero_copy_sound,
    ``Rime.Semantics.GraphPruning.prune_identity_copy_sound,
    ``Rime.Semantics.GraphPruning.prune_overwritten_fill_sound,
    ``Rime.Semantics.GraphPruning.prune_dead_private_write_sound,
    ``Rime.Semantics.GraphPruning.atomic_commute,
    ``Rime.Semantics.GraphPruning.pdl_split_preserves_mem,
    ``Rime.Semantics.GraphPruning.if_else_eq_guarded_arms,
    ``Rime.Semantics.GraphPruning.switch_eq_disjoint_flags,
    ``Rime.Semantics.GraphPruning.pruned_monolithic_graph_preserves_e2e ]

private def allowedPruningAxioms : List Name :=
  [ ``propext, ``Classical.choice, ``Quot.sound ]

run_cmd do
  let mut failures : Array MessageData := #[]
  for thmName in graphPruningAuditTheorems do
    for ax in ← collectAxioms thmName do
      unless allowedPruningAxioms.contains ax do
        failures := failures.push m!"{thmName} depends on disallowed axiom {ax}"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"Rime.Semantics.GraphPruning: {graphPruningAuditTheorems.length} monolithic CUDA graph theorems verified axiom-clean"

end AxiomAudit

end Rime.Semantics.GraphPruning
