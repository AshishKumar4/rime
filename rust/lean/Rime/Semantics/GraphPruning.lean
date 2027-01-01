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
   `Rime.Semantics.end_to_end_pipeline_equivalence`.
6. **Constructive Sequential Pruner Soundness (`pruneTrivial_sound`, `pruneRedundantFills_sound`,
   `pruneGraph_sound`, `pruneGraph_refines_outcome`)**: executable trivial-noop + conservative
   forward redundant-fill pruner `pruneGraph` (clearing fill facts at opaque `.kernel` nodes;
   dead private writes are proved separately in Section 3) proved sound on every byte, with a
   `RefinesPrunedGraph` discharge for the deterministic sequential `atomicGraphOutcome` model.
7. **Overlap Scheduling & Multi-Stream Race-Freedom (`execGraph_pull_front`,
   `valid_schedule_preserves_mem`, `concurrent_frontier_race_free`,
   `wait_respecting_schedule_preserves_mem`, `captured_subgraph_wellBehaved`,
   `captured_external_subgraph_equiv`)**: any conflict-preserving schedule reordering or
   compute/NCCL multi-stream interleaving respecting a wait-complete graph preserves exact
   `GlobalMem`, unordered well-behaved compute/NCCL ops are independent and commute bit-for-bit,
   and captured multi-op subgraphs satisfy `WellBehaved` locality and exact inline equivalence.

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
      by_cases hyv : y = v
      · have hlt := (hW _ _ hyz).1
        omega
      · exact ⟨y, hyv, Or.inr (ih.1 hav hyv), hzv ▸ hyz⟩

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

/-- Decodes a little-endian `U32` word at `addr` from flat global byte memory `m`,
reusing `Rime.Semantics.readLeNat`. -/
def readU32 (m : GlobalMem) (addr : Nat) : Nat :=
  readLeNat m addr 4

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

private theorem readU32_congr {m1 m2 : GlobalMem} {addr : Nat}
    (h : ∀ a, inRange addr 4 a → m1 a = m2 a) :
    readU32 m1 addr = readU32 m2 addr :=
  readLeNat_congr_on h addr 4 (fun k hk => ⟨Nat.le_add_right addr k, Nat.add_lt_add_left hk addr⟩)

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
    have hne : readU32 m selAddr ≠ base := Nat.ne_of_lt hlt
    simp only [execSwitchGuarded, execGuarded, hne, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact ih (base + 1) (Nat.lt_succ_of_lt hlt)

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
    · have hsub : readU32 m selAddr - base = 0 := by rw [heq, Nat.sub_self]
      rw [hsub]
      simp only [List.getElem?_cons_zero, execSwitchGuarded, execGuarded, heq,
        decide_true, ↓reduceIte]
      have hsel : readU32 (execGraph arm m) selAddr = base := by
        rw [readU32_congr (execGraph_preserves_range
          (hw arm List.mem_cons_self) (hpres arm List.mem_cons_self) m), heq]
      have hsel_lt : readU32 (execGraph arm m) selAddr < base + 1 := by
        rw [hsel]
        exact Nat.lt_succ_self base
      exact (execSwitchGuarded_noop selAddr rest (base + 1) (execGraph arm m) hsel_lt).symm
    · have hgt : base < readU32 m selAddr := Nat.lt_of_le_of_ne hge (Ne.symm heq)
      have hsub : readU32 m selAddr - base = (readU32 m selAddr - (base + 1)) + 1 := by
        generalize readU32 m selAddr = s at hgt ⊢
        omega
      rw [hsub]
      simp only [List.getElem?_cons_succ, execSwitchGuarded, execGuarded, heq,
        decide_false, Bool.false_eq_true, ↓reduceIte]
      exact ih (base + 1)
        (fun a ha => hw a (List.mem_cons_of_mem arm ha))
        (fun a ha => hpres a (List.mem_cons_of_mem arm ha))
        (Nat.succ_le_of_lt hgt)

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

/-! ## 7. Constructive Executable Graph Pruner Soundness (`pruneGraph`) -/

/-- Decidable byte-range overlap check for `[b1, b1 + l1)` and `[b2, b2 + l2)`. -/
def rangesOverlap (b1 l1 b2 l2 : Nat) : Bool :=
  decide (0 < l1 ∧ 0 < l2 ∧ b1 < b2 + l2 ∧ b2 < b1 + l1)

private theorem not_inRange_of_not_rangesOverlap {b1 l1 b2 l2 a : Nat}
    (hno : rangesOverlap b1 l1 b2 l2 = false) (h1 : inRange b1 l1 a) :
    ¬ inRange b2 l2 a := by
  intro h2
  have hover : rangesOverlap b1 l1 b2 l2 = true := by
    simp only [rangesOverlap, decide_eq_true_eq]
    rcases h1 with ⟨_, _⟩
    rcases h2 with ⟨_, _⟩
    omega
  rw [hover] at hno
  cases hno

/-- Decidable predicate for zero-length fills/copies and self-copies. -/
def isTrivialNoop : AtomicOp → Bool
  | .fill _ len _ => len == 0
  | .copy src dst len => (len == 0) || (src == dst)
  | .kernel _ _ _ => false

/-- Executable pass removing zero-byte fills/copies and identity copies. -/
def pruneTrivial : List AtomicOp → List AtomicOp
  | [] => []
  | op :: rest => if isTrivialNoop op then pruneTrivial rest else op :: pruneTrivial rest

private theorem execAtomic_of_isTrivialNoop {op : AtomicOp} (h : isTrivialNoop op = true)
    (m : GlobalMem) : execAtomic op m = m := by
  cases op with
  | fill dst len val =>
    simp only [isTrivialNoop, beq_iff_eq] at h
    rw [h]
    exact prune_zero_fill_sound dst val m
  | copy src dst len =>
    simp only [isTrivialNoop, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with hlen | hsd
    · rw [hlen]
      exact prune_zero_copy_sound src dst m
    · rw [hsd]
      exact prune_identity_copy_sound dst len m
  | kernel _ _ _ =>
    simp only [isTrivialNoop] at h
    cases h

/-- **Constructive Trivial-Noop Pruner Soundness**: `pruneTrivial` preserves exact `GlobalMem`
on every byte for every op list. -/
theorem pruneTrivial_sound (ops : List AtomicOp) (m : GlobalMem) :
    execGraph (pruneTrivial ops) m = execGraph ops m := by
  induction ops generalizing m with
  | nil => rfl
  | cons op rest ih =>
    by_cases h : isTrivialNoop op = true
    · simp only [pruneTrivial, h, ↓reduceIte, execGraph_cons]
      rw [execAtomic_of_isTrivialNoop h m]
      exact ih m
    · have hf : isTrivialNoop op = false := Bool.eq_false_iff.mpr h
      simp only [pruneTrivial, hf, Bool.false_eq_true, ↓reduceIte, execGraph_cons]
      exact ih (execAtomic op m)

/-- Known active constant-byte fill interval `[base, base + len)` tracked by the forward pruner. -/
structure FillFact where
  base : Nat
  len : Nat
  val : UInt8

/-- Whether `f` already fills every byte of `[dst, dst + len)` with `val`. -/
def fillFactCovers (f : FillFact) (dst len : Nat) (val : UInt8) : Bool :=
  decide (f.base ≤ dst ∧ dst + len ≤ f.base + f.len ∧ f.val = val)

/-- Whether `f` is disjoint from `[dst, dst + len)`. -/
def fillFactDisjoint (f : FillFact) (dst len : Nat) : Bool :=
  !(rangesOverlap f.base f.len dst len)

/-- Conservative executable forward pass eliminating redundant same-byte fills (models the
forward fill-tracking subset of `compute_pruned_nodes` in `rime-runtime/src/graph.rs`, clearing
fill facts at opaque `.kernel` nodes; disjoint kernel preservation and dead private-write pruning
are proved separately in Section 3). -/
def pruneRedundantFillsAux (known : List FillFact) : List AtomicOp → List AtomicOp
  | [] => []
  | op :: rest =>
    match op with
    | .fill dst len val =>
      if known.any (fun f => fillFactCovers f dst len val) then
        pruneRedundantFillsAux known rest
      else
        let nextKnown := ⟨dst, len, val⟩ :: known.filter (fun f => fillFactDisjoint f dst len)
        op :: pruneRedundantFillsAux nextKnown rest
    | .copy _ dst len =>
      let nextKnown := known.filter (fun f => fillFactDisjoint f dst len)
      op :: pruneRedundantFillsAux nextKnown rest
    | .kernel _ _ _ =>
      op :: pruneRedundantFillsAux [] rest

/-- Forward redundant-fill pruning starting from empty fill knowledge. -/
def pruneRedundantFills (ops : List AtomicOp) : List AtomicOp :=
  pruneRedundantFillsAux [] ops

/-- Composed executable graph pruner (`pruneTrivial` followed by `pruneRedundantFills`). -/
def pruneGraph (ops : List AtomicOp) : List AtomicOp :=
  pruneRedundantFills (pruneTrivial ops)

/-- Invariant: every `FillFact` in `known` currently holds on `m`. -/
def FillsHold (known : List FillFact) (m : GlobalMem) : Prop :=
  ∀ f ∈ known, ∀ a, inRange f.base f.len a → m a = f.val

private theorem pruneRedundantFillsAux_sound (known : List FillFact) (ops : List AtomicOp)
    (m : GlobalMem) (hh : FillsHold known m) :
    execGraph (pruneRedundantFillsAux known ops) m = execGraph ops m := by
  induction ops generalizing known m with
  | nil => rfl
  | cons op rest ih =>
    cases op with
    | fill dst len val =>
      by_cases hcov : known.any (fun f => fillFactCovers f dst len val) = true
      · rcases List.any_eq_true.mp hcov with ⟨f, hfmem, hf⟩
        simp only [fillFactCovers, decide_eq_true_eq] at hf
        have hnoop : execAtomic (.fill dst len val) m = m := by
          funext a
          by_cases ha : inRange dst len a
          · have hfa : inRange f.base f.len a := by
              rcases ha with ⟨_, _⟩
              exact ⟨by omega, by omega⟩
            have hma : m a = val := by
              rw [hh f hfmem a hfa, hf.2.2]
            simp only [execAtomic, ha, ↓reduceIte, hma]
          · simp only [execAtomic, ha, ↓reduceIte]
        simp only [pruneRedundantFillsAux, hcov, ↓reduceIte, execGraph_cons, hnoop]
        exact ih known m hh
      · have hcovf : known.any (fun f => fillFactCovers f dst len val) = false :=
          Bool.eq_false_iff.mpr hcov
        simp only [pruneRedundantFillsAux, hcovf, Bool.false_eq_true, ↓reduceIte, execGraph_cons]
        have hh' : FillsHold (⟨dst, len, val⟩ :: known.filter (fun f => fillFactDisjoint f dst len))
            (execAtomic (.fill dst len val) m) := by
          intro f hf a ha
          rcases List.mem_cons.mp hf with hfeq | hf'
          · rw [hfeq] at ha ⊢
            simp only [execAtomic, ha, ↓reduceIte]
          · rcases List.mem_filter.mp hf' with ⟨hfmem, hdisj⟩
            have hov : rangesOverlap f.base f.len dst len = false := by
              cases hr : rangesOverlap f.base f.len dst len <;> simp_all [fillFactDisjoint]
            have hnot : ¬ inRange dst len a := not_inRange_of_not_rangesOverlap hov ha
            simp only [execAtomic, hnot, ↓reduceIte]
            exact hh f hfmem a ha
        exact ih _ _ hh'
    | copy src dst len =>
      simp only [pruneRedundantFillsAux, execGraph_cons]
      have hh' : FillsHold (known.filter (fun f => fillFactDisjoint f dst len))
          (execAtomic (.copy src dst len) m) := by
        intro f hf a ha
        rcases List.mem_filter.mp hf with ⟨hfmem, hdisj⟩
        have hov : rangesOverlap f.base f.len dst len = false := by
          cases hr : rangesOverlap f.base f.len dst len <;> simp_all [fillFactDisjoint]
        have hnot : ¬ inRange dst len a := not_inRange_of_not_rangesOverlap hov ha
        simp only [execAtomic, hnot, ↓reduceIte]
        exact hh f hfmem a ha
      exact ih _ _ hh'
    | kernel R W f =>
      simp only [pruneRedundantFillsAux, execGraph_cons]
      exact ih [] _ (fun _ h => by cases h)

/-- **Constructive Redundant-Fill Pruner Soundness**: `pruneRedundantFills` preserves exact
`GlobalMem` on every byte for every op list. -/
theorem pruneRedundantFills_sound (ops : List AtomicOp) (m : GlobalMem) :
    execGraph (pruneRedundantFills ops) m = execGraph ops m :=
  pruneRedundantFillsAux_sound [] ops m (fun _ h => by cases h)

/-- **Constructive Full Executable Pruner Soundness**: `pruneGraph` preserves exact `GlobalMem`
on every byte for every op list with zero assumptions. -/
theorem pruneGraph_sound (ops : List AtomicOp) (m : GlobalMem) :
    execGraph (pruneGraph ops) m = execGraph ops m := by
  simp only [pruneGraph]
  rw [pruneRedundantFills_sound, pruneTrivial_sound]

/-- Deterministic, total, fault-free sequential `NV.Formal.Outcome` denotation induced by
executing an `AtomicOp` list (constrains only the global byte projection `⟨.global, 0, a⟩`). -/
def atomicGraphOutcome (ops : List AtomicOp) (initG : GlobalMem) (o : NV.Formal.Outcome) : Prop :=
  ∃ m : NV.Loc → UInt8, o = .done m ∧ ∀ a, m ⟨.global, 0, a⟩ = execGraph ops initG a

/-- **Sequential-Model `RefinesPrunedGraph` Discharge**: `pruneGraph` satisfies
`RefinesPrunedGraph` for the deterministic sequential `atomicGraphOutcome` model (non-sequential
SASS/runtime faults remain governed by the `RefinesPrunedGraph` obligation on actual outcomes). -/
theorem pruneGraph_refines_outcome (ops : List AtomicOp) (Observable : Nat → Prop)
    (validInit : GlobalMem → Prop) :
    RefinesPrunedGraph Observable validInit
      (atomicGraphOutcome ops) (atomicGraphOutcome (pruneGraph ops)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro initG _
    exact ⟨fun ⟨_, _, a⟩ => execGraph (pruneGraph ops) initG a,
      ⟨fun ⟨_, _, a⟩ => execGraph (pruneGraph ops) initG a, rfl, fun _ => rfl⟩⟩
  · intro initG m ⟨m0, hdone, hm0⟩
    injection hdone with hmeq
    rw [← hmeq] at hm0
    refine ⟨m, ⟨m, rfl, ?_⟩, fun _ _ => rfl⟩
    intro a
    rw [hm0 a, pruneGraph_sound ops initG]
  · intro _ _ ⟨_, hdone, _⟩
    cases hdone
  · intro _ _ ⟨_, hdone, _⟩
    cases hdone

/-! ## 8. Overlap Scheduling Equivalence & Multi-Stream Race-Freedom -/

/-- Two `AtomicOp`s are independent (conflict-free) when neither writes any byte read or written
by the other. -/
def Indep (op1 op2 : AtomicOp) : Prop :=
  (∀ a, op1.Writes a → ¬ op2.Reads a) ∧
  (∀ a, op2.Writes a → ¬ op1.Reads a) ∧
  (∀ a, op1.Writes a → ¬ op2.Writes a)

theorem Indep.symm {op1 op2 : AtomicOp} (h : Indep op1 op2) : Indep op2 op1 :=
  ⟨h.2.1, h.1, fun a h2 h1 => h.2.2 a h1 h2⟩

/-- Pulling an operation `x` that is independent of every operation in `pre` to the front of
`pre ++ x :: post` preserves exact final `GlobalMem`. -/
theorem execGraph_pull_front (pre post : List AtomicOp) (x : AtomicOp)
    (hw_pre : ∀ y ∈ pre, y.WellBehaved) (hw_x : x.WellBehaved)
    (hind : ∀ y ∈ pre, Indep y x) (m : GlobalMem) :
    execGraph (x :: (pre ++ post)) m = execGraph (pre ++ x :: post) m := by
  induction pre generalizing m with
  | nil => rfl
  | cons y rest ih =>
    have hw_y : y.WellBehaved := hw_pre y List.mem_cons_self
    have hind_yx : Indep y x := hind y List.mem_cons_self
    have hcomm : execAtomic y (execAtomic x m) = execAtomic x (execAtomic y m) :=
      (atomic_commute hw_y hw_x hind_yx.1 hind_yx.2.1 hind_yx.2.2 m).symm
    simp only [List.cons_append, execGraph_cons]
    rw [hcomm]
    have hih := ih
      (fun z hz => hw_pre z (List.mem_cons_of_mem y hz))
      (fun z hz => hind z (List.mem_cons_of_mem y hz))
      (execAtomic y m)
    simpa only [execGraph_cons] using hih

private theorem list_split_mem {α : Type} {x : α} {xs : List α} (h : x ∈ xs) :
    ∃ pre post, xs = pre ++ x :: post := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with hxy | hy
    · rw [hxy]
      exact ⟨[], ys, rfl⟩
    · rcases ih hy with ⟨pre, post, hys⟩
      exact ⟨y :: pre, post, by simp [hys]⟩

/-- `a` occurs strictly before `b` in `xs`. -/
def ListBefore {α : Type} (xs : List α) (a b : α) : Prop :=
  ∃ pre mid post, xs = pre ++ a :: mid ++ b :: post

private theorem listBefore_cons_right {α : Type} {a b : α} {rest : List α} (hb : b ∈ rest) :
    ListBefore (a :: rest) a b := by
  rcases list_split_mem hb with ⟨mid, post, hrest⟩
  exact ⟨[], mid, post, by simp [hrest]⟩

private theorem listBefore_of_split {α : Type} {pre post : List α} {x y : α} (hy : y ∈ pre) :
    ListBefore (pre ++ x :: post) y x := by
  rcases list_split_mem hy with ⟨p1, p2, hpre⟩
  exact ⟨p1, p2, post, by simp [hpre, List.append_assoc]⟩

private theorem listBefore_insert {α : Type} {pre post : List α} {x a b : α}
    (h : ListBefore (pre ++ post) a b) : ListBefore (pre ++ x :: post) a b := by
  rcases h with ⟨p1, mid, p2, heq⟩
  induction pre generalizing p1 with
  | nil =>
    simp only [List.nil_append] at heq ⊢
    exact ⟨x :: p1, mid, p2, by simp [heq]⟩
  | cons h t ih =>
    cases p1 with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
      rcases heq with ⟨ha, ht⟩
      have hb : b ∈ t ++ post := by
        rw [ht]
        exact List.mem_append_right _ List.mem_cons_self
      have hb' : b ∈ t ++ x :: post := by
        rcases List.mem_append.mp hb with hbt | hbp
        · exact List.mem_append_left _ hbt
        · exact List.mem_append_right _ (List.mem_cons_of_mem x hbp)
      rcases list_split_mem hb' with ⟨mid', p2', hsplit⟩
      exact ⟨[], mid', p2', by simp [ha, hsplit]⟩
    | cons h' p1' =>
      simp only [List.cons_append, List.cons.injEq] at heq
      rcases heq with ⟨_, ht⟩
      rcases ih p1' ht with ⟨q1, q2, q3, hq⟩
      exact ⟨h :: q1, q2, q3, by simp [hq]⟩

private theorem listBefore_cons_tail {α : Type} {x a b : α} {rest : List α}
    (h : ListBefore (x :: rest) a b) (hne : a ≠ x) : ListBefore rest a b := by
  rcases h with ⟨pre, mid, post, heq⟩
  cases pre with
  | nil =>
    simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
    exact absurd heq.1.symm hne
  | cons _ pre' =>
    simp only [List.cons_append, List.cons.injEq] at heq
    exact ⟨pre', mid, post, heq.2⟩

private theorem list_total_order_of_mem_ne {α : Type} {xs : List α} {a b : α}
    (ha : a ∈ xs) (hb : b ∈ xs) (hne : a ≠ b) :
    ListBefore xs a b ∨ ListBefore xs b a := by
  induction xs with
  | nil => cases ha
  | cons h t ih =>
    rcases List.mem_cons.mp ha with hah | hat
    · rcases List.mem_cons.mp hb with hbh | hbt
      · exact absurd (hah.trans hbh.symm) hne
      · rw [← hah]
        exact Or.inl (listBefore_cons_right hbt)
    · rcases List.mem_cons.mp hb with hbh | hbt
      · rw [← hbh]
        exact Or.inr (listBefore_cons_right hat)
      · rcases ih hat hbt with ⟨p1, m, p2, h1⟩ | ⟨p1, m, p2, h2⟩
        · exact Or.inl ⟨h :: p1, m, p2, by simp [h1]⟩
        · exact Or.inr ⟨h :: p1, m, p2, by simp [h2]⟩

/-- Every indexed step in `xs` carries a distinct step ID. -/
def DistinctIds (xs : List (Nat × AtomicOp)) : Prop :=
  xs.Pairwise (fun a b => a.1 ≠ b.1)

/-- `sched` is a valid conflict-preserving reordering of `ref` (covering memory-minimizing
reordering, EDF collective ordering, compute/NCCL overlap scheduling, and every valid
multi-stream interleaving). -/
structure ValidSchedule (ref sched : List (Nat × AtomicOp)) : Prop where
  ref_distinct : DistinctIds ref
  sched_distinct : DistinctIds sched
  same_mem : ∀ e, e ∈ sched ↔ e ∈ ref
  preserves_conflicts : ∀ a b, ListBefore ref a b → ¬ Indep a.2 b.2 → ListBefore sched a b

/-- **Unbounded Overlap-Scheduling Equivalence Theorem**: ANY conflict-preserving schedule
`sched` of well-behaved operations `ref` produces bit-exact final `GlobalMem` on EVERY byte. -/
theorem valid_schedule_preserves_mem {ref sched : List (Nat × AtomicOp)}
    (hval : ValidSchedule ref sched)
    (hw : ∀ e ∈ ref, e.2.WellBehaved)
    (m : GlobalMem) :
    execGraph (sched.map Prod.snd) m = execGraph (ref.map Prod.snd) m := by
  induction sched generalizing ref m with
  | nil =>
    cases ref with
    | nil => rfl
    | cons r _ =>
      have hmem : r ∈ ([] : List (Nat × AtomicOp)) := (hval.same_mem r).mpr List.mem_cons_self
      cases hmem
  | cons x rest ih =>
    have hx_ref : x ∈ ref := (hval.same_mem x).mp List.mem_cons_self
    rcases list_split_mem hx_ref with ⟨pre, post, href_eq⟩
    have hx_not_rest : ∀ e ∈ rest, x.1 ≠ e.1 := (List.pairwise_cons.mp hval.sched_distinct).1
    have hrest_dist : DistinctIds rest := (List.pairwise_cons.mp hval.sched_distinct).2
    have href_dist_split : DistinctIds (pre ++ x :: post) := href_eq ▸ hval.ref_distinct
    have hpw_app := List.pairwise_append.mp href_dist_split
    have hpw_xpost := List.pairwise_cons.mp hpw_app.2.1
    have hpre_ne_x : ∀ e ∈ pre, e.1 ≠ x.1 := fun e he => hpw_app.2.2 e he x List.mem_cons_self
    have hx_ne_post : ∀ e ∈ post, x.1 ≠ e.1 := hpw_xpost.1
    have hpp_dist : DistinctIds (pre ++ post) :=
      List.pairwise_append.mpr ⟨hpw_app.1, hpw_xpost.2, fun a ha b hb =>
        hpw_app.2.2 a ha b (List.mem_cons_of_mem x hb)⟩
    have hind_pre : ∀ y ∈ pre, Indep y.2 x.2 := by
      intro y hy
      by_contra hconf
      have hbef_ref : ListBefore ref y x := by
        rw [href_eq]
        exact listBefore_of_split hy
      have hbef_sched : ListBefore (x :: rest) y x := hval.preserves_conflicts y x hbef_ref hconf
      rcases hbef_sched with ⟨s1, _, _, hs⟩
      cases s1 with
      | nil =>
        simp only [List.nil_append, List.cons_append, List.cons.injEq] at hs
        exact hpre_ne_x y hy (congrArg Prod.fst hs.1.symm)
      | cons _ s1' =>
        simp only [List.cons_append, List.cons.injEq] at hs
        have hx_in_rest : x ∈ rest := by
          rw [hs.2]
          exact List.mem_append_right _ List.mem_cons_self
        exact hx_not_rest x hx_in_rest rfl
    have hval_sub : ValidSchedule (pre ++ post) rest := by
      refine ⟨hpp_dist, hrest_dist, ?_, ?_⟩
      · intro e
        constructor
        · intro he
          have he_ref : e ∈ pre ++ x :: post :=
            href_eq ▸ (hval.same_mem e).mp (List.mem_cons_of_mem x he)
          rcases List.mem_append.mp he_ref with h1 | h2
          · exact List.mem_append_left _ h1
          · rcases List.mem_cons.mp h2 with hex | h3
            · exact absurd (congrArg Prod.fst hex).symm (hx_not_rest e he)
            · exact List.mem_append_right _ h3
        · intro he
          have he_ref : e ∈ ref := by
            rw [href_eq]
            rcases List.mem_append.mp he with h1 | h2
            · exact List.mem_append_left _ h1
            · exact List.mem_append_right _ (List.mem_cons_of_mem x h2)
          have he_sched : e ∈ x :: rest := (hval.same_mem e).mpr he_ref
          rcases List.mem_cons.mp he_sched with hex | hrest
          · rcases List.mem_append.mp he with h1 | h2
            · exact absurd (congrArg Prod.fst hex) (hpre_ne_x e h1)
            · exact absurd (congrArg Prod.fst hex).symm (hx_ne_post e h2)
          · exact hrest
      · intro a b hab hconf
        have hab_ref : ListBefore ref a b := by
          rw [href_eq]
          exact listBefore_insert hab
        have hab_sched : ListBefore (x :: rest) a b := hval.preserves_conflicts a b hab_ref hconf
        have ha_in_pp : a ∈ pre ++ post := by
          rcases hab with ⟨_, _, _, hp⟩
          rw [hp]
          exact List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self)
        have ha_ne_x : a ≠ x := by
          intro hax
          rcases List.mem_append.mp ha_in_pp with h1 | h2
          · exact hpre_ne_x a h1 (congrArg Prod.fst hax)
          · exact hx_ne_post a h2 (congrArg Prod.fst hax).symm
        exact listBefore_cons_tail hab_sched ha_ne_x
    have hw_pp : ∀ e ∈ pre ++ post, e.2.WellBehaved := fun e he => by
      apply hw e
      rw [href_eq]
      rcases List.mem_append.mp he with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem x h2)
    have hw_pre : ∀ op ∈ pre.map Prod.snd, op.WellBehaved := by
      intro op hop
      rcases List.mem_map.mp hop with ⟨e, he, hsnd⟩
      rw [← hsnd]
      exact hw e (href_eq ▸ List.mem_append_left _ he)
    have hw_x : x.2.WellBehaved := hw x hx_ref
    have hind_map : ∀ op ∈ pre.map Prod.snd, Indep op x.2 := by
      intro op hop
      rcases List.mem_map.mp hop with ⟨e, he, hsnd⟩
      rw [← hsnd]
      exact hind_pre e he
    rw [List.map_cons, execGraph_cons, ih hval_sub hw_pp (execAtomic x.2 m)]
    rw [List.map_append, ← execGraph_cons, href_eq, List.map_append, List.map_cons]
    exact execGraph_pull_front (pre.map Prod.snd) (post.map Prod.snd) x.2 hw_pre hw_x hind_map m

/-- A wait relation `W` over step IDs is conflict-complete for `ref` when every data-conflicting
pair `(a, b)` ordered in `ref` is ordered by `W`. -/
def WaitComplete (W : Nat → Nat → Prop) (ref : List (Nat × AtomicOp)) : Prop :=
  ∀ a b, ListBefore ref a b → ¬ Indep a.2 b.2 → W a.1 b.1

/-- **Concurrent Compute/NCCL Race-Freedom & Commutation Theorem**: Under any wait-complete
graph `W`, any two distinct well-behaved operations `a, b ∈ ref` with neither `W a.1 b.1` nor
`W b.1 a.1` (so they may execute concurrently on compute SMs and the NCCL/collective link inside
a monolithic `CUgraphExec`) have disjoint conflicting footprints (`Indep a.2 b.2`) AND commute
bit-for-bit on EVERY `GlobalMem`. -/
theorem concurrent_frontier_race_free {W : Nat → Nat → Prop} {ref : List (Nat × AtomicOp)}
    (hcomp : WaitComplete W ref) (hw : ∀ e ∈ ref, e.2.WellBehaved) {a b : Nat × AtomicOp}
    (ha : a ∈ ref) (hb : b ∈ ref) (hne : a ≠ b)
    (hnab : ¬ W a.1 b.1) (hnba : ¬ W b.1 a.1) :
    Indep a.2 b.2 ∧ ∀ m, execAtomic b.2 (execAtomic a.2 m) = execAtomic a.2 (execAtomic b.2 m) := by
  have hind : Indep a.2 b.2 := by
    rcases list_total_order_of_mem_ne ha hb hne with hab | hba
    · by_contra hconf
      exact hnab (hcomp a b hab hconf)
    · by_contra hconf
      exact hnba (hcomp b a hba (fun hi => hconf hi.symm))
  exact ⟨hind, fun m => atomic_commute (hw a ha) (hw b hb) hind.1 hind.2.1 hind.2.2 m⟩

/-- **Wait-Respecting Schedule & Multi-Stream Interleaving Equivalence**: ANY permutation `sched`
of `ref` respecting a wait-complete graph `W` (including arbitrary compute/NCCL 2-stream
interleavings) yields bit-exact final `GlobalMem` on EVERY byte. -/
theorem wait_respecting_schedule_preserves_mem {W : Nat → Nat → Prop}
    {ref sched : List (Nat × AtomicOp)}
    (hcomp : WaitComplete W ref)
    (href_dist : DistinctIds ref)
    (hsched_dist : DistinctIds sched)
    (hsame : ∀ e, e ∈ sched ↔ e ∈ ref)
    (hresp : ∀ a b, a ∈ ref → b ∈ ref → W a.1 b.1 → ListBefore sched a b)
    (hw : ∀ e ∈ ref, e.2.WellBehaved)
    (m : GlobalMem) :
    execGraph (sched.map Prod.snd) m = execGraph (ref.map Prod.snd) m := by
  apply valid_schedule_preserves_mem _ hw m
  refine ⟨href_dist, hsched_dist, hsame, ?_⟩
  intro a b hab hconf
  have ha : a ∈ ref := by
    rcases hab with ⟨_, _, _, heq⟩
    rw [heq]
    exact List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self)
  have hb : b ∈ ref := by
    rcases hab with ⟨_, _, _, heq⟩
    rw [heq]
    exact List.mem_append_right _ List.mem_cons_self
  exact hresp a b ha hb (hcomp a b hab hconf)

/-- Exact union write footprint of a multi-op captured child subgraph `subOps`. -/
def subgraphWrites (subOps : List AtomicOp) (a : Nat) : Prop :=
  ∃ op ∈ subOps, op.Writes a

/-- Inductive read-locality bound for a captured child subgraph: each operation reads only bytes
already in `Good` (declared external inputs `R` plus bytes written by earlier ops in the subgraph). -/
def SubgraphReadsBound (Good : Nat → Prop) : List AtomicOp → Prop
  | [] => True
  | op :: rest =>
    (∀ a, op.Reads a → Good a) ∧
    SubgraphReadsBound (fun a => Good a ∨ op.Writes a) rest

private theorem execGraph_congr_of_readsBound {ops : List AtomicOp} {Good : Nat → Prop}
    (hw : ∀ op ∈ ops, op.WellBehaved)
    (hrb : SubgraphReadsBound Good ops)
    {m1 m2 : GlobalMem} (hag : ∀ a, Good a → m1 a = m2 a) :
    ∀ a, (Good a ∨ subgraphWrites ops a) → execGraph ops m1 a = execGraph ops m2 a := by
  induction ops generalizing Good m1 m2 with
  | nil =>
    intro a h
    rcases h with hg | ⟨_, hmem, _⟩
    · exact hag a hg
    · cases hmem
  | cons op rest ih =>
    have hw_op : op.WellBehaved := hw op List.mem_cons_self
    have hreads_op : ∀ x, op.Reads x → m1 x = m2 x := fun x hx => hag x (hrb.1 x hx)
    have hag' : ∀ x, (Good x ∨ op.Writes x) → execAtomic op m1 x = execAtomic op m2 x := by
      intro x hx
      by_cases hwx : op.Writes x
      · exact execAtomic_writes_congr hw_op hreads_op hwx
      · rcases hx with hgx | hwx'
        · rw [execAtomic_frame hw_op m1 hwx, execAtomic_frame hw_op m2 hwx, hag x hgx]
        · exact absurd hwx' hwx
    intro a ha
    rw [execGraph_cons, execGraph_cons]
    apply ih (fun o ho => hw o (List.mem_cons_of_mem op ho)) hrb.2 hag' a
    rcases ha with hga | ⟨o, ho, hwo⟩
    · exact Or.inl (Or.inl hga)
    · rcases List.mem_cons.mp ho with hoeq | horest
      · rw [hoeq] at hwo
        exact Or.inl (Or.inr hwo)
      · exact Or.inr ⟨o, horest, hwo⟩

private theorem execGraph_frame_of_not_subgraphWrites {ops : List AtomicOp}
    (hw : ∀ op ∈ ops, op.WellBehaved) (m : GlobalMem) {a : Nat}
    (hnw : ¬ subgraphWrites ops a) : execGraph ops m a = m a := by
  induction ops generalizing m with
  | nil => rfl
  | cons op rest ih =>
    have hnw_op : ¬ op.Writes a := fun h => hnw ⟨op, List.mem_cons_self, h⟩
    have hnw_rest : ¬ subgraphWrites rest a := fun ⟨o, ho, h⟩ => hnw ⟨o, List.mem_cons_of_mem op ho, h⟩
    rw [execGraph_cons, ih (fun o ho => hw o (List.mem_cons_of_mem op ho)) (execAtomic op m) hnw_rest]
    exact execAtomic_frame (hw op List.mem_cons_self) m hnw_op

/-- **Captured Subgraph Locality Theorem**: Any sequence `subOps` of `WellBehaved` device ops
whose reads stay within `R` plus prior subgraph writes forms a `WellBehaved` composite kernel
over `(R, subgraphWrites subOps)`, so surrounding graph passes may legally commute/schedule
around the captured child graph. -/
theorem captured_subgraph_wellBehaved (R : Nat → Prop) (subOps : List AtomicOp)
    (hw : ∀ op ∈ subOps, op.WellBehaved)
    (hrb : SubgraphReadsBound R subOps) :
    (AtomicOp.kernel R (subgraphWrites subOps) (execGraph subOps)).WellBehaved := by
  refine ⟨?_, ?_⟩
  · intro m1 m2 hreads a hwrite
    exact execGraph_congr_of_readsBound hw hrb hreads a (Or.inr hwrite)
  · intro m a hnw
    exact execGraph_frame_of_not_subgraphWrites hw m hnw

/-- **Captured External Child-Graph Sequential Inlining**: Replacing any external op `ext` whose
execution equals `execGraph subOps` with its inline captured child graph `subOps` preserves exact
final `GlobalMem` on every byte. -/
theorem captured_external_subgraph_equiv (pre subOps post : List AtomicOp)
    (ext : AtomicOp) (hext : ∀ cur, execAtomic ext cur = execGraph subOps cur) (m : GlobalMem) :
    execGraph (pre ++ [ext] ++ post) m = execGraph (pre ++ subOps ++ post) m := by
  simp only [execGraph_append, execGraph_cons, execGraph_nil, hext]

/-! ## 9. Stage 6 Clamped `IF`/`SWITCH` & `captured_external_call` End-to-End Contracts -/

/-- Exact StableHLO `Op::Case` / Stage 6 `frames::selector` index clamping: in-range
`0 ≤ idx < count - 1` selects `idx.toNat`, while negative or `≥ count - 1` selects the last arm
`count - 1` (matching `rime-pjrt/src/frames.rs:996-1026`). -/
def stage6CaseIndex (count : Nat) (idx : Int) : Nat :=
  if 0 ≤ idx ∧ idx < ((count - 1 : Nat) : Int) then idx.toNat else count - 1

/-- Exact 2-arm `frames::selector` flag encoding (`index == 0 -> 1`, else `0`) passed to
`Step::if_else(selector, arm0, arm1)` (`rime-pjrt/src/frames.rs:998-1003`,
`rime-pjrt-cuda/src/device.rs:1299-1305`). -/
def stage6CaseIfSel (idx : Int) : Nat :=
  if idx = 0 then 1 else 0

theorem stage6CaseIndex_lt {count : Nat} (hc : 0 < count) (idx : Int) :
    stage6CaseIndex count idx < count := by
  unfold stage6CaseIndex
  split_ifs with h
  · rcases h with ⟨h0, hlt⟩
    have hto : idx.toNat < count - 1 := by
      have : (idx.toNat : Int) = idx := Int.toNat_of_nonneg h0
      omega
    omega
  · omega

/-- **Stage 6 2-Arm `Op::Case` -> `Step::if_else` Equivalence**: lowering a 2-arm `Op::Case`
with `frames::selector` (`idx == 0 -> 1`, else `0`) onto a single `CU_GRAPH_COND_TYPE_IF`
(`size = 2`) node matches StableHLO `Op::Case` clamped arm selection for ALL signed `idx : Int`. -/
theorem stage6_case_if_else_sound (flagAddr : Nat) (arm0 arm1 : List AtomicOp)
    (idx : Int) (m : GlobalMem) (hflag : readU32 m flagAddr = stage6CaseIfSel idx) :
    execCondIf flagAddr arm0 arm1 m =
      match [arm0, arm1][stage6CaseIndex 2 idx]? with
      | some arm => execGraph arm m
      | none => m := by
  unfold execCondIf stage6CaseIfSel stage6CaseIndex at *
  rw [hflag]
  by_cases h0 : idx = 0
  · subst h0
    simp
  · have hnot : ¬ (0 ≤ idx ∧ idx < ((2 - 1 : Nat) : Int)) := by
      intro ⟨hge, hlt⟩
      have : idx < 1 := by simpa using hlt
      omega
    simp only [h0, hnot, ↓reduceIte]
    rfl

/-- **Stage 6 Multi-Arm `Op::Case` -> `Step::switch_exhaustive` Equivalence**: lowering an
`N`-arm `Op::Case` (`N > 0`) with clamped `frames::selector` onto `CU_GRAPH_COND_TYPE_SWITCH`
always hits a valid arm `< N` (never the out-of-range fallback) and matches both the active arm
and sequential disjoint flag-guarded execution for ALL signed `idx : Int`. -/
theorem stage6_case_switch_exhaustive_sound (selAddr : Nat) (arms : List (List AtomicOp))
    (hne : 0 < arms.length) (idx : Int)
    (hw : ∀ arm ∈ arms, ∀ op ∈ arm, op.WellBehaved)
    (hpres : ∀ arm ∈ arms, ∀ op ∈ arm, ∀ a, inRange selAddr 4 a → ¬ op.Writes a)
    (m : GlobalMem) (hsel : readU32 m selAddr = stage6CaseIndex arms.length idx) :
    let k := stage6CaseIndex arms.length idx
    execCondSwitch selAddr arms m = execGraph (arms[k]'(stage6CaseIndex_lt hne idx)) m ∧
    execCondSwitch selAddr arms m = execSwitchGuarded selAddr arms 0 m := by
  have hk : stage6CaseIndex arms.length idx < arms.length := stage6CaseIndex_lt hne idx
  refine ⟨?_, switch_eq_disjoint_flags selAddr arms hw hpres m⟩
  simp only [execCondSwitch, hsel, List.getElem?_eq_getElem hk]

/-- **Shared Arm Workspace Envelope Soundness**: when all arms of a Stage 6 `IF`/`SWITCH` share
one private arm workspace `ArmPriv` disjoint from `Observable` and unread by `post`, replacing
any arm with a functionally equivalent arm agreeing outside `ArmPriv` (e.g. sharing/pruning
arm-local scratch) preserves final `GlobalMem` on EVERY `Observable` byte. -/
theorem stage6_switch_shared_arm_workspace_sound (selAddr : Nat)
    (arms1 arms2 : List (List AtomicOp)) (post : List AtomicOp)
    (ArmPriv Observable : Nat → Prop)
    (hlen : arms1.length = arms2.length)
    (hdisj : ∀ a, Observable a → ¬ ArmPriv a)
    (hw_post : ∀ op ∈ post, op.WellBehaved)
    (hnoRead_post : ∀ op ∈ post, ∀ a, ArmPriv a → ¬ op.Reads a)
    (harms : ∀ i (h1 : i < arms1.length) (h2 : i < arms2.length) (m : GlobalMem) (a : Nat),
      ¬ ArmPriv a → execGraph (arms1[i]'h1) m a = execGraph (arms2[i]'h2) m a)
    (m : GlobalMem) :
    ∀ a, Observable a →
      execGraph post (execCondSwitch selAddr arms1 m) a =
        execGraph post (execCondSwitch selAddr arms2 m) a := by
  intro a hobs
  apply execGraph_agrees_outside hw_post hnoRead_post _ a (hdisj a hobs)
  intro x hnx
  simp only [execCondSwitch]
  set s := readU32 m selAddr
  by_cases hs : s < arms1.length
  · have hs2 : s < arms2.length := hlen ▸ hs
    rw [List.getElem?_eq_getElem hs, List.getElem?_eq_getElem hs2]
    exact harms s hs hs2 m x hnx
  · have hs2 : ¬ s < arms2.length := hlen ▸ hs
    rw [List.getElem?_eq_none (Nat.le_of_not_lt hs), List.getElem?_eq_none (Nat.le_of_not_lt hs2)]

/-- Contract for a Stage 6 `Step::captured_external_call` (`COMMAND_BUFFER_COMPATIBLE` GPU FFI
captured into a monolithic child graph with private `CapturedScratch` disjoint from observable
memory). -/
structure CapturedExternalContract (R W Scratch : Nat → Prop) where
  subOps : List AtomicOp
  wellBehaved : ∀ op ∈ subOps, op.WellBehaved
  readsBound : SubgraphReadsBound R subOps
  writesBound : ∀ op ∈ subOps, ∀ a, op.Writes a → W a ∨ Scratch a

/-- Atomic kernel node representing a `Step::captured_external_call` child graph with exact
captured write footprint `subgraphWrites c.subOps` (bounded inside `W ∪ Scratch`). -/
noncomputable def CapturedExternalContract.asKernel {R W Scratch : Nat → Prop}
    (c : CapturedExternalContract R W Scratch) : AtomicOp :=
  AtomicOp.kernel R (subgraphWrites c.subOps) (execGraph c.subOps)

/-- **Captured External Call Locality Theorem**: every `Step::captured_external_call` satisfying
`CapturedExternalContract` is `WellBehaved` over `(R, subgraphWrites c.subOps)`. -/
theorem captured_external_call_wellBehaved {R W Scratch : Nat → Prop}
    (c : CapturedExternalContract R W Scratch) :
    c.asKernel.WellBehaved :=
  captured_subgraph_wellBehaved R c.subOps c.wellBehaved c.readsBound

/-- Every byte written by `c.asKernel` lies inside its declared `W ∪ Scratch` envelope. -/
theorem captured_external_call_writes_subset {R W Scratch : Nat → Prop}
    (c : CapturedExternalContract R W Scratch) {a : Nat}
    (hw : c.asKernel.Writes a) : W a ∨ Scratch a := by
  rcases hw with ⟨op, hop, hwa⟩
  exact c.writesBound op hop a hwa

/-- **Captured External Call Overlap Commutation**: ANY `WellBehaved` compute or NCCL operation
`other` whose footprints are disjoint from the captured external call's declared `(R, W ∪ Scratch)`
contract commutes bit-for-bit with `c.asKernel` on EVERY `GlobalMem`. -/
theorem captured_external_call_commutes_indep {R W Scratch : Nat → Prop}
    (c : CapturedExternalContract R W Scratch) {other : AtomicOp} (hw_other : other.WellBehaved)
    (hwr : ∀ a, W a ∨ Scratch a → ¬ other.Reads a)
    (hrw : ∀ a, other.Writes a → ¬ R a)
    (hww : ∀ a, W a ∨ Scratch a → ¬ other.Writes a)
    (m : GlobalMem) :
    execAtomic other (execAtomic c.asKernel m) = execAtomic c.asKernel (execAtomic other m) :=
  atomic_commute (captured_external_call_wellBehaved c) hw_other
    (fun a hw => hwr a (captured_external_call_writes_subset c hw))
    hrw
    (fun a hw => hww a (captured_external_call_writes_subset c hw))
    m

/-- **Captured External `CapturedScratch` Unobservability**: if two `CapturedExternalContract`
implementations agree on every byte outside `Scratch` (e.g. differing private `CapturedScratch`
layouts or dead scratch writes) and `post` never reads `Scratch`, then executing `post` after
either yields the EXACT SAME `GlobalMem` on EVERY `Observable` byte. -/
theorem captured_external_call_scratch_sound {R W Scratch Observable : Nat → Prop}
    (c1 c2 : CapturedExternalContract R W Scratch) (post : List AtomicOp)
    (hdisj : ∀ a, Observable a → ¬ Scratch a)
    (hw_post : ∀ op ∈ post, op.WellBehaved)
    (hnoRead_post : ∀ op ∈ post, ∀ a, Scratch a → ¬ op.Reads a)
    (heq_non_scratch : ∀ m a, ¬ Scratch a → execGraph c1.subOps m a = execGraph c2.subOps m a)
    (m : GlobalMem) :
    ∀ a, Observable a →
      execGraph (c1.asKernel :: post) m a = execGraph (c2.asKernel :: post) m a := by
  intro a hobs
  rw [execGraph_cons, execGraph_cons]
  exact execGraph_agrees_outside hw_post hnoRead_post (heq_non_scratch m) a (hdisj a hobs)

/-- **End-to-End Captured External + Pruned + Overlap-Scheduled Graph Refinement**:
Inlining a `CapturedExternalContract` child graph, applying `pruneGraph`, and executing under ANY
conflict-preserving overlap schedule `sched` satisfies `RefinesPrunedGraph` against the uncaptured
graph `pre ++ [ext] ++ post` over `atomicGraphOutcome` (composing directly into
`pruned_monolithic_graph_preserves_e2e`). -/
theorem stage6_captured_pruned_scheduled_refines_outcome
    {R W Scratch : Nat → Prop}
    (c : CapturedExternalContract R W Scratch)
    (pre post : List AtomicOp) (ext : AtomicOp)
    (hext : ∀ cur, execAtomic ext cur = execGraph c.subOps cur)
    (ref sched : List (Nat × AtomicOp))
    (href : ref.map Prod.snd = pruneGraph (pre ++ c.subOps ++ post))
    (hval : ValidSchedule ref sched)
    (hw_ref : ∀ e ∈ ref, e.2.WellBehaved)
    (Observable : Nat → Prop) (validInit : GlobalMem → Prop) :
    RefinesPrunedGraph Observable validInit
      (atomicGraphOutcome (pre ++ [ext] ++ post))
      (atomicGraphOutcome (sched.map Prod.snd)) := by
  have heq : ∀ m, execGraph (sched.map Prod.snd) m = execGraph (pre ++ [ext] ++ post) m := by
    intro m
    rw [valid_schedule_preserves_mem hval hw_ref m, href, pruneGraph_sound,
      ← captured_external_subgraph_equiv pre c.subOps post ext hext m]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro initG _
    exact ⟨fun ⟨_, _, a⟩ => execGraph (sched.map Prod.snd) initG a,
      ⟨fun ⟨_, _, a⟩ => execGraph (sched.map Prod.snd) initG a, rfl, fun _ => rfl⟩⟩
  · intro initG m ⟨m0, hdone, hm0⟩
    injection hdone with hmeq
    rw [← hmeq] at hm0
    refine ⟨m, ⟨m, rfl, ?_⟩, fun _ _ => rfl⟩
    intro a
    rw [hm0 a, heq initG]
  · intro _ _ ⟨_, hdone, _⟩
    cases hdone
  · intro _ _ ⟨_, hdone, _⟩
    cases hdone

/-! ## 10. Physical-Interval Relaxation, Counted Flattening & Dynamic Work -/

private theorem listBefore_mem_right {α : Type} {xs : List α} {a b : α} (h : ListBefore xs a b) : b ∈ xs := by
  rcases h with ⟨pre, mid, post, rfl⟩
  simp

private theorem listBefore_cons_iff {α : Type} {x a b : α} {rest : List α} :
    ListBefore (x :: rest) a b ↔ (a = x ∧ b ∈ rest) ∨ ListBefore rest a b := by
  constructor
  · rintro ⟨pre, mid, post, heq⟩
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
      obtain ⟨rfl, rfl⟩ := heq
      exact Or.inl ⟨rfl, by simp⟩
    | cons p pre =>
      simp only [List.cons_append, List.cons.injEq] at heq
      obtain ⟨-, rfl⟩ := heq
      exact Or.inr ⟨pre, mid, post, rfl⟩
  · rintro (⟨rfl, hb⟩ | ⟨pre, mid, post, rfl⟩)
    · exact listBefore_cons_right hb
    · exact ⟨x :: pre, mid, post, by simp⟩

/-- In a list without repeats, coming before is transitive. -/
private theorem listBefore_trans {α : Type} {xs : List α} {a b c : α} (hnd : xs.Nodup)
    (h1 : ListBefore xs a b) (h2 : ListBefore xs b c) : ListBefore xs a c := by
  induction xs with
  | nil =>
    rcases h1 with ⟨pre, mid, post, heq⟩
    simp at heq
  | cons x rest ih =>
    have hx : x ∉ rest := (List.nodup_cons.mp hnd).1
    rw [listBefore_cons_iff] at h1 h2 ⊢
    rcases h1 with ⟨rfl, hb⟩ | h1
    · rcases h2 with ⟨rfl, _⟩ | h2
      · exact absurd hb hx
      · exact Or.inl ⟨rfl, listBefore_mem_right h2⟩
    · rcases h2 with ⟨rfl, _⟩ | h2
      · exact absurd (listBefore_mem_right h1) hx
      · exact Or.inr (ih (List.nodup_cons.mp hnd).2 h1 h2)

/-- The edges `E` a graph has between operations of `ref`, by their IDs. -/
def EmittedIn (E : Nat → Nat → Prop) (ref : List (Nat × AtomicOp)) (i j : Nat) : Prop :=
  E i j ∧ (∃ a ∈ ref, a.1 = i) ∧ (∃ b ∈ ref, b.1 = j)

/-- A schedule that keeps each emitted edge keeps every path of them. -/
theorem respects_emitted_paths {E : Nat → Nat → Prop} {ref sched : List (Nat × AtomicOp)}
    (hsched_dist : DistinctIds sched)
    (hresp : ∀ a b, a ∈ ref → b ∈ ref → E a.1 b.1 → ListBefore sched a b) :
    ∀ a b, a ∈ ref → b ∈ ref → Relation.TransGen (EmittedIn E ref) a.1 b.1 → ListBefore sched a b := by
  have hnd : sched.Nodup := hsched_dist.imp fun h hab => h (congrArg Prod.fst hab)
  have key : ∀ i j, Relation.TransGen (EmittedIn E ref) i j →
      ∀ a b, a ∈ ref → b ∈ ref → a.1 = i → b.1 = j → ListBefore sched a b := by
    intro i j h
    induction h with
    | single hij =>
      intro a b ha hb hai hbj
      exact hresp a b ha hb (by rw [hai, hbj]; exact hij.1)
    | tail _ hjk ih =>
      intro a c ha hc hai hck
      obtain ⟨hE, ⟨b, hb, hbj⟩, -⟩ := hjk
      exact listBefore_trans hnd (ih a b ha hb hai hbj) (hresp b c hb hc (by rw [hbj, hck]; exact hE))
  exact fun a b ha hb h => key _ _ h a b ha hb rfl rfl

/-- **Physical-Interval Token Relaxation Soundness** (`rime-runtime/src/graph.rs::compute_physical_waits`,
`Step::serial_placement`): `E` is the edges the graph has, each operation waiting for the last writer of each byte
it touches and, where it writes, for every reader since. Those alone do not order every conflicting pair (three
writes to one byte are the edges `0 → 1` and `1 → 2`, not `0 → 2`); their paths do. When every conflicting pair of
`ref` is joined by a path of them, ANY schedule keeping each edge leaves the bit-exact final `GlobalMem` of `ref`,
and any two distinct operations no path joins are race-free and commute bit-for-bit. That the runtime's edges have
such paths is its obligation (tested on the stand-in driver's journalled edges), not proved here. -/
theorem physical_waits_relaxes_synthetic_token {E : Nat → Nat → Prop}
    {ref sched : List (Nat × AtomicOp)}
    (hcomp : WaitComplete (Relation.TransGen (EmittedIn E ref)) ref)
    (href_dist : DistinctIds ref)
    (hsched_dist : DistinctIds sched)
    (hsame : ∀ e, e ∈ sched ↔ e ∈ ref)
    (hresp : ∀ a b, a ∈ ref → b ∈ ref → E a.1 b.1 → ListBefore sched a b)
    (hw : ∀ e ∈ ref, e.2.WellBehaved) :
    (∀ m, execGraph (sched.map Prod.snd) m = execGraph (ref.map Prod.snd) m) ∧
    (∀ a b, a ∈ ref → b ∈ ref → a ≠ b →
      ¬ Relation.TransGen (EmittedIn E ref) a.1 b.1 → ¬ Relation.TransGen (EmittedIn E ref) b.1 a.1 →
      Indep a.2 b.2 ∧ ∀ m, execAtomic b.2 (execAtomic a.2 m) = execAtomic a.2 (execAtomic b.2 m)) :=
  ⟨fun m => wait_respecting_schedule_preserves_mem hcomp href_dist hsched_dist hsame
      (respects_emitted_paths hsched_dist hresp) hw m,
   fun _ _ ha hb hne hnab hnba => concurrent_frontier_race_free hcomp hw ha hb hne hnab hnba⟩

/-- Iterated sequential execution of a loop body for `n` turns. -/
noncomputable def execIter : Nat → List AtomicOp → GlobalMem → GlobalMem
  | 0, _, m => m
  | n + 1, body, m => execIter n body (execGraph body m)

/-- Flattened unrolling of a counted loop `n` times into straight-line graph ops
(`Step::flatten_counted_loops`). -/
def flattenIter : Nat → List AtomicOp → List AtomicOp
  | 0, _ => []
  | n + 1, body => body ++ flattenIter n body

/-- **Counted-Loop Flattening Soundness** (`Step::flatten_counted_loops` / `Control::Written`):
Flattening an `n`-turn counted loop into `flattenIter n body` directly in the parent `CUgraph`
preserves exact final `GlobalMem` on EVERY byte for ALL `n : Nat`. -/
theorem counted_loop_flatten_sound (n : Nat) (body : List AtomicOp) (m : GlobalMem) :
    execGraph (flattenIter n body) m = execIter n body m := by
  induction n generalizing m with
  | zero => rfl
  | succ n ih =>
    simp only [flattenIter, execIter, execGraph_append]
    exact ih (execGraph body m)

/-- **Dead Counter-Seed Pruning Under Flattened Counted Loops**: when a counted loop's counter
fill writes only into frame-private `CounterPriv` disjoint from `Observable` and unread by `body`
and `post`, pruning the counter fill + flattening `n` turns preserves EVERY `Observable` byte. -/
theorem counted_loop_flatten_prunes_counter_sound (n : Nat)
    (counterSeed : AtomicOp) (body post : List AtomicOp)
    (CounterPriv Observable : Nat → Prop)
    (hdisj : ∀ a, Observable a → ¬ CounterPriv a)
    (hw_seed : counterSeed.WellBehaved)
    (hseed_priv : ∀ a, counterSeed.Writes a → CounterPriv a)
    (hw_body : ∀ op ∈ body, op.WellBehaved)
    (hnoRead_body : ∀ op ∈ body, ∀ a, CounterPriv a → ¬ op.Reads a)
    (hw_post : ∀ op ∈ post, op.WellBehaved)
    (hnoRead_post : ∀ op ∈ post, ∀ a, CounterPriv a → ¬ op.Reads a)
    (m : GlobalMem) :
    ∀ a, Observable a →
      execGraph post (execIter n body (execAtomic counterSeed m)) a =
        execGraph (flattenIter n body ++ post) m a := by
  intro a hobs
  rw [execGraph_append, counted_loop_flatten_sound]
  have hag0 : ∀ x, ¬ CounterPriv x → execAtomic counterSeed m x = m x := fun x hnx =>
    execAtomic_frame hw_seed m (fun hw => hnx (hseed_priv x hw))
  have hag_iter : ∀ k (m1 m2 : GlobalMem),
      (∀ x, ¬ CounterPriv x → m1 x = m2 x) →
      ∀ x, ¬ CounterPriv x → execIter k body m1 x = execIter k body m2 x := by
    intro k
    induction k with
    | zero => intro _ _ h; exact h
    | succ k ih =>
      intro m1 m2 h
      exact ih (execGraph body m1) (execGraph body m2)
        (execGraph_agrees_outside hw_body hnoRead_body h)
  exact execGraph_agrees_outside hw_post hnoRead_post
    (hag_iter n (execAtomic counterSeed m) m hag0) a (hdisj a hobs)

/-- A segment leaves every byte none of its ops writes as it was. -/
theorem execGraph_frame {ops : List AtomicOp} (hw : ∀ op ∈ ops, op.WellBehaved) {a : Nat}
    (hnot : ∀ op ∈ ops, ¬ op.Writes a) (m : GlobalMem) : execGraph ops m a = m a := by
  induction ops generalizing m with
  | nil => rfl
  | cons op rest ih =>
    rw [execGraph_cons, ih (fun o ho => hw o (List.mem_cons_of_mem op ho))
      (fun o ho => hnot o (List.mem_cons_of_mem op ho)) (execAtomic op m)]
    exact execAtomic_frame (hw op List.mem_cons_self) m (hnot op List.mem_cons_self)

/-- Two memories that agree on `k` bytes from `addr` read the same little-endian number there. -/
theorem readLeNat_congr {m1 m2 : GlobalMem} : ∀ (k addr : Nat),
    (∀ i < k, m1 (addr + i) = m2 (addr + i)) → readLeNat m1 addr k = readLeNat m2 addr k
  | 0, _, _ => rfl
  | k + 1, addr, h => by
    have h0 : m1 addr = m2 addr := by simpa using h 0 (by omega)
    have hrest := readLeNat_congr (m1 := m1) (m2 := m2) k (addr + 1) fun i hi => by
      have hi' := h (i + 1) (by omega)
      rwa [show addr + (i + 1) = addr + 1 + i by omega] at hi'
    simp only [readLeNat, h0, hrest]

/-- A `U32` word no op of a segment writes reads the same after it. -/
theorem readU32_of_unwritten {ops : List AtomicOp} (hw : ∀ op ∈ ops, op.WellBehaved) {addr : Nat}
    (hnot : ∀ op ∈ ops, ∀ i < 4, ¬ op.Writes (addr + i)) (m : GlobalMem) :
    readU32 (execGraph ops m) addr = readU32 m addr := by
  unfold readU32
  exact readLeNat_congr 4 addr fun i hi => execGraph_frame hw (fun op hop => hnot op hop i hi) m

/-- The device-side dynamic-count loop (`Step::repeat_dynamic_count`: one `CU_GRAPH_COND_TYPE_WHILE`
node whose condition `rime_dyn_count` in `conditions.ptx` sets): before turn `i` it reads the live
`limit` and `earlyExit` words again from memory (the mapped `DynamicWorkHeader` the host patched before
the replay), and runs `body` while `i < limit` and `earlyExit = 0`. `fuel` bounds the unfolding. -/
noncomputable def execDynWhile (limitAddr earlyAddr : Nat) (body : List AtomicOp) :
    Nat → Nat → GlobalMem → GlobalMem
  | 0, _, m => m
  | fuel + 1, i, m =>
    if i < readU32 m limitAddr ∧ readU32 m earlyAddr = 0 then
      execDynWhile limitAddr earlyAddr body fuel (i + 1) (execGraph body m)
    else m

/-- While `body` writes neither header word, the device loop from turn `i` runs exactly the turns
`limit - i` the header held when it began, or none when `earlyExit` was set. -/
theorem execDynWhile_eq (limitAddr earlyAddr : Nat) (body : List AtomicOp)
    (hw : ∀ op ∈ body, op.WellBehaved)
    (hlim : ∀ op ∈ body, ∀ i < 4, ¬ op.Writes (limitAddr + i))
    (hearly : ∀ op ∈ body, ∀ i < 4, ¬ op.Writes (earlyAddr + i)) :
    ∀ (fuel i : Nat) (m : GlobalMem), readU32 m limitAddr ≤ i + fuel →
      execDynWhile limitAddr earlyAddr body fuel i m =
        if readU32 m earlyAddr = 0 then execIter (readU32 m limitAddr - i) body m else m := by
  intro fuel
  induction fuel with
  | zero =>
    intro i m hle
    have h0 : readU32 m limitAddr - i = 0 := by omega
    simp only [execDynWhile, h0, execIter, ite_self]
  | succ fuel ih =>
    intro i m hle
    have hL := readU32_of_unwritten hw hlim m
    have hE := readU32_of_unwritten hw hearly m
    simp only [execDynWhile]
    by_cases hz : readU32 m earlyAddr = 0
    · by_cases hi : i < readU32 m limitAddr
      · have hc : i < readU32 m limitAddr ∧ readU32 m earlyAddr = 0 := And.intro hi hz
        have hle' : readU32 (execGraph body m) limitAddr ≤ i + 1 + fuel := by omega
        rw [ite_eq_left hc, ih (i + 1) (execGraph body m) hle', hL, hE, ite_eq_left hz, ite_eq_left hz]
        have hstep : readU32 m limitAddr - i = (readU32 m limitAddr - (i + 1)) + 1 := by omega
        rw [hstep]
        rfl
      · have hc : ¬ (i < readU32 m limitAddr ∧ readU32 m earlyAddr = 0) := fun h => hi h.1
        have h0 : readU32 m limitAddr - i = 0 := by omega
        rw [ite_eq_right hc, ite_eq_left hz, h0]
        rfl
    · have hc : ¬ (i < readU32 m limitAddr ∧ readU32 m earlyAddr = 0) := fun h => hz h.2
      rw [ite_eq_right hc, ite_eq_right hz]

/-- A turn that sets the early-exit word ends the device loop there: whatever it leaves is the loop's memory, the
`limit` still ahead notwithstanding (`rime_dyn_count` reads the word again before every turn). -/
theorem execDynWhile_stops_after_early_exit (limitAddr earlyAddr : Nat) (body : List AtomicOp) (fuel i : Nat)
    (m : GlobalMem) (hturn : i < readU32 m limitAddr ∧ readU32 m earlyAddr = 0)
    (hexit : readU32 (execGraph body m) earlyAddr ≠ 0) :
    execDynWhile limitAddr earlyAddr body (fuel + 1) i m = execGraph body m := by
  rw [execDynWhile, ite_eq_left hturn]
  cases fuel with
  | zero => rfl
  | succ fuel =>
    rw [execDynWhile, ite_eq_right fun h => hexit h.2]

/-- **Shape-Polymorphic `DynamicWorkHeader` In-Place Replay Soundness**: one compiled monolithic
graph whose dynamic loop reads its trip count and early exit from the header the host patched before
the replay leaves exactly the memory of the graph specialized to that shape, its `limit` turns written
out (`flattenIter`, one graph per shape), or of no turn when `earlyExit` is set: no per-shape graph
is needed, whatever `limit` the header holds. This is of a body that writes neither word; one whose turn
sets the early exit stops after it (`execDynWhile_stops_after_early_exit`). -/
theorem dynamic_work_header_replay_sound (limitAddr earlyAddr : Nat) (body : List AtomicOp)
    (hw : ∀ op ∈ body, op.WellBehaved)
    (hlim : ∀ op ∈ body, ∀ i < 4, ¬ op.Writes (limitAddr + i))
    (hearly : ∀ op ∈ body, ∀ i < 4, ¬ op.Writes (earlyAddr + i)) (m : GlobalMem) :
    execDynWhile limitAddr earlyAddr body (readU32 m limitAddr) 0 m =
      if readU32 m earlyAddr = 0 then execGraph (flattenIter (readU32 m limitAddr) body) m else m := by
  rw [execDynWhile_eq limitAddr earlyAddr body hw hlim hearly (readU32 m limitAddr) 0 m (by omega),
    Nat.sub_zero, counted_loop_flatten_sound]

/-- **Copy-of-Known-Fill Pruning Soundness** (`rime-runtime/src/graph.rs::compute_pruned_nodes`):
when source `[src, src + len)` and destination `[dst, dst + len)` both hold the same known constant
byte `val`, pruning `Action::Copy(src, dst, len)` preserves `GlobalMem` bit-for-bit on every byte. -/
theorem prune_copy_known_fill_sound (src dst len : Nat) (val : UInt8) (m : GlobalMem)
    (hsrc : ∀ a, inRange src len a → m a = val)
    (hdst : ∀ a, inRange dst len a → m a = val) :
    execAtomic (.copy src dst len) m = m := by
  funext a
  by_cases h : inRange dst len a
  · simp only [execAtomic, h, ↓reduceIte]
    have hsrc_in : inRange src len (src + (a - dst)) := by
      rcases h with ⟨h1, h2⟩
      exact ⟨Nat.le_add_right _ _, by omega⟩
    rw [hsrc _ hsrc_in, hdst a h]
  · simp only [execAtomic, h, ↓reduceIte]

/-- **Known-Fill Propagation Through Copy** (`rime-runtime/src/graph.rs::compute_pruned_nodes`):
copying a region filled with constant byte `val` produces a destination filled with `val`. -/
theorem copy_propagates_known_fill_sound (src dst len : Nat) (val : UInt8) (m : GlobalMem)
    (hsrc : ∀ a, inRange src len a → m a = val) :
    ∀ a, inRange dst len a → execAtomic (.copy src dst len) m a = val := by
  intro a h
  simp only [execAtomic, h, ↓reduceIte]
  have hsrc_in : inRange src len (src + (a - dst)) := by
    rcases h with ⟨h1, h2⟩
    exact ⟨Nat.le_add_right _ _, by omega⟩
  exact hsrc _ hsrc_in

/-- Sequential execution of CTAs `0..n` of a grid (`DynamicWorkGate` CTA-gated launch model). -/
noncomputable def execCtas (ctaOp : Nat → AtomicOp) : Nat → GlobalMem → GlobalMem
  | 0, m => m
  | n + 1, m => execAtomic (ctaOp n) (execCtas ctaOp n m)

private theorem execCtas_preserves_unwritten (ctaOp : Nat → AtomicOp)
    (hw : ∀ c, (ctaOp c).WellBehaved) {lo hi a : Nat} (hle : lo ≤ hi)
    (hno : ∀ c, lo ≤ c → c < hi → ¬ (ctaOp c).Writes a) (m : GlobalMem) :
    execCtas ctaOp hi m a = execCtas ctaOp lo m a := by
  induction hi with
  | zero =>
    have : lo = 0 := by omega
    subst this
    rfl
  | succ k ih =>
    by_cases hlt : lo ≤ k
    · rw [execCtas, execAtomic_frame (hw k) _ (hno k hlt (Nat.lt_succ_self k))]
      exact ih hlt (fun c h1 h2 => hno c h1 (Nat.lt_succ_of_lt h2))
    · have : lo = k + 1 := by omega
      subst this
      rfl

/-- **Dynamic-Work CTA-Gated Prefix Soundness** (`rime-ptx/src/codegen/loops` `DynamicWorkGate` +
`LinearDim0Gate`): gating CTAs `ctaid.x >= activeCtas` to exit early (`ret;`) preserves bit-exact
output bytes across the entire active prefix `[outBase, outBase + activeBytes)` whenever every CTA
`c` writes within its tile `[outBase + c * tileBytes, outBase + (c + 1) * tileBytes)` and
`activeBytes ≤ activeCtas * tileBytes` with `activeCtas ≤ maxGrid`. -/
theorem dynamic_cta_gated_prefix_sound (ctaOp : Nat → AtomicOp)
    (outBase tileBytes activeBytes activeCtas maxGrid : Nat)
    (hw : ∀ c, (ctaOp c).WellBehaved)
    (hdisj : ∀ c a, (ctaOp c).Writes a → inRange (outBase + c * tileBytes) tileBytes a)
    (hle : activeCtas ≤ maxGrid)
    (hcov : activeBytes ≤ activeCtas * tileBytes)
    (m : GlobalMem) :
    ∀ a, inRange outBase activeBytes a →
      execCtas ctaOp activeCtas m a = execCtas ctaOp maxGrid m a := by
  intro a ha
  symm
  apply execCtas_preserves_unwritten ctaOp hw hle
  intro c hc _ hwrite
  have htile := hdisj c a hwrite
  rcases ha with ⟨_, ha_hi⟩
  rcases htile with ⟨ht_lo, _⟩
  have hmul : activeCtas * tileBytes ≤ c * tileBytes := Nat.mul_le_mul_right tileBytes hc
  omega

/-- Left-fold over elements `0..n` for a binary combiner `f`. -/
def foldPrefix {α : Type} (f : α → α → α) (elem : Nat → α) : Nat → α → α
  | 0, acc => acc
  | n + 1, acc => f (foldPrefix f elem n acc) (elem n)

private theorem foldPrefix_congr {α : Type} (f : α → α → α) {e1 e2 : Nat → α} :
    ∀ n, (∀ i < n, e1 i = e2 i) → ∀ init, foldPrefix f e1 n init = foldPrefix f e2 n init
  | 0, _, _ => rfl
  | n + 1, h, init => by
    simp only [foldPrefix]
    rw [foldPrefix_congr f n (fun i hi => h i (Nat.lt_succ_of_lt hi)) init,
      h n (Nat.lt_succ_self n)]

/-- **Masked Bounded-Dynamic Reduction Soundness** (`rime-pjrt/src/program.rs::mask_dynamic_axes`):
masking padding indices `i ≥ actual` to a right-neutral identity `neutral` before reducing over
the static padded bound `0..bound` equals the exact reduction over `0..actual` for all
`actual ≤ bound`. -/
theorem masked_bounded_dynamic_reduce_sound {α : Type} (f : α → α → α)
    (neutral : α) (hneutral : ∀ x, f x neutral = x)
    (elem : Nat → α) (actual bound : Nat) (hle : actual ≤ bound) (init : α) :
    foldPrefix f (fun i => if i < actual then elem i else neutral) bound init =
      foldPrefix f elem actual init := by
  induction bound with
  | zero =>
    have : actual = 0 := by omega
    subst this
    rfl
  | succ k ih =>
    by_cases hlt : actual ≤ k
    · simp only [foldPrefix]
      have hnot : ¬ (k < actual) := by omega
      simp only [hnot, ↓reduceIte, hneutral]
      exact ih hlt
    · have heq : actual = k + 1 := by omega
      subst heq
      exact foldPrefix_congr f (k + 1) (fun i hi => by simp [hi]) init

/-! ## 12. Phase 2 Cross-Fence Fusion, Compute/Collective Overlap & Bounded-Dynamic Ops -/

/-- Helper: an independent trailing atomic op commutes past a list of intervening ops. -/
private theorem execGraph_commute_tail (mid : List AtomicOp) (opB : AtomicOp)
    (hwM : ∀ op ∈ mid, op.WellBehaved) (hwB : opB.WellBehaved)
    (h12 : ∀ op ∈ mid, ∀ a, op.Writes a → ¬ opB.Reads a)
    (h21 : ∀ op ∈ mid, ∀ a, opB.Writes a → ¬ op.Reads a)
    (hww : ∀ op ∈ mid, ∀ a, op.Writes a → ¬ opB.Writes a)
    (m : GlobalMem) :
    execAtomic opB (execGraph mid m) = execGraph mid (execAtomic opB m) := by
  induction mid generalizing m with
  | nil => rfl
  | cons op rest ih =>
    simp only [execGraph_cons]
    have hw_op := hwM op List.mem_cons_self
    have h12_op := h12 op List.mem_cons_self
    have h21_op := h21 op List.mem_cons_self
    have hww_op := hww op List.mem_cons_self
    rw [ih (fun o ho => hwM o (List.mem_cons_of_mem op ho))
      (fun o ho => h12 o (List.mem_cons_of_mem op ho))
      (fun o ho => h21 o (List.mem_cons_of_mem op ho))
      (fun o ho => hww o (List.mem_cons_of_mem op ho)) (execAtomic op m)]
    rw [atomic_commute hw_op hwB h12_op h21_op hww_op m]

/-- **Cross-Fence Horizontal Fusion Soundness** (`rime-pjrt/src/fuse.rs::beside`): hoisting an
independent shared-read loop `opB` across an intervening soft-fence segment `mid` to merge with an
earlier loop `opA` preserves final `GlobalMem` on every byte whenever `opB` has no RAW/WAR/WAW
conflict with any op in `mid`. -/
theorem cross_fence_fusion_preserves_mem (opA : AtomicOp) (mid : List AtomicOp) (opB : AtomicOp)
    (hwM : ∀ op ∈ mid, op.WellBehaved) (hwB : opB.WellBehaved)
    (h12 : ∀ op ∈ mid, ∀ a, op.Writes a → ¬ opB.Reads a)
    (h21 : ∀ op ∈ mid, ∀ a, opB.Writes a → ¬ op.Reads a)
    (hww : ∀ op ∈ mid, ∀ a, op.Writes a → ¬ opB.Writes a)
    (m : GlobalMem) :
    execGraph (([opA] ++ mid) ++ [opB]) m = execGraph ([opA, opB] ++ mid) m := by
  rw [execGraph_append, execGraph_append, execGraph_append, execGraph_cons, execGraph_nil,
    execGraph_cons, execGraph_nil, execGraph_cons, execGraph_cons, execGraph_nil]
  exact execGraph_commute_tail mid opB hwM hwB h12 h21 hww (execAtomic opA m)

/-- **Compute/Collective Overlap Equivalence**: running an independent network collective `coll`
concurrently with / ahead of a sequence of compute ops `compOps` yields the exact same final
`GlobalMem` on every byte as executing `compOps` then `coll`. -/
theorem overlap_compute_collective_preserves_mem (compOps : List AtomicOp) (coll : AtomicOp)
    (hwC : ∀ op ∈ compOps, op.WellBehaved) (hwN : coll.WellBehaved)
    (h12 : ∀ op ∈ compOps, ∀ a, op.Writes a → ¬ coll.Reads a)
    (h21 : ∀ op ∈ compOps, ∀ a, coll.Writes a → ¬ op.Reads a)
    (hww : ∀ op ∈ compOps, ∀ a, op.Writes a → ¬ coll.Writes a)
    (m : GlobalMem) :
    execGraph (compOps ++ [coll]) m = execGraph (coll :: compOps) m := by
  rw [execGraph_append, execGraph_cons, execGraph_nil, execGraph_cons]
  exact execGraph_commute_tail compOps coll hwC hwN h12 h21 hww m

/-- Clamped dynamic concatenation model matching `rime-pjrt/src/program.rs` `Op::Concatenate`. -/
def dynConcat {α : Type} (a b : Nat → α) (n1 b1 b2 i : Nat) : α :=
  if i < n1 then a (min i (b1 - 1)) else b (min (i - n1) (b2 - 1))

/-- **Bounded-Dynamic Concatenate Soundness**: prefix-sum `Select` + clamped `Gather` over
two bounded arrays (`n1 ≤ b1`, `n2 ≤ b2`) reproduces the exact logical concatenation across
`0 .. n1 + n2` with zero out-of-bounds or padding reads. -/
theorem bounded_dynamic_concat_sound {α : Type} (a b : Nat → α)
    (n1 b1 n2 b2 : Nat) (h1 : n1 ≤ b1) (h2 : n2 ≤ b2) :
    ∀ i < n1 + n2, dynConcat a b n1 b1 b2 i = if i < n1 then a i else b (i - n1) := by
  intro i hi
  unfold dynConcat
  split
  · next hlt =>
    have hle : i ≤ b1 - 1 := by omega
    rw [Nat.min_eq_left hle]
  · next hge =>
    have hle : i - n1 ≤ b2 - 1 := by omega
    rw [Nat.min_eq_left hle]

/-- Clamped dynamic reverse model matching `rime-pjrt/src/program.rs` `Op::Reverse`. -/
def dynReverse {α : Type} (a : Nat → α) (n b i : Nat) : α :=
  a (min (n - 1 - i) (b - 1))

/-- **Bounded-Dynamic Reverse Soundness**: clamped `n - 1 - i` index gather over a bounded array
(`n ≤ b`) equals the exact logical reversal `a (n - 1 - i)` for every `i < n`. -/
theorem bounded_dynamic_reverse_sound {α : Type} (a : Nat → α) (n b : Nat) (hle : n ≤ b) :
    ∀ i < n, dynReverse a n b i = a (n - 1 - i) := by
  intro i hi
  unfold dynReverse
  have hbound : n - 1 - i ≤ b - 1 := by omega
  rw [Nat.min_eq_left hbound]

/-- Parallel-tree-safe `Pred`-guarded reduction combiner (`rime-pjrt/src/program.rs` `Op::Reduce`
for arbitrary multi-operand reducers such as `argmax`/`argmin`). -/
def guardedStep {α : Type} (f : α → α → α) (acc elem : Bool × α) : Bool × α :=
  (acc.1 || elem.1, if elem.1 then (if acc.1 then f acc.2 elem.2 else elem.2) else acc.2)

/-- **Guarded Combiner Associativity**: whenever `f` is associative, `guardedStep f` is
associative over `Bool × α` (proving parallel GPU warp/block tree reductions yield identical
results regardless of where padding lanes fall in the reduction tree). -/
theorem guardedStep_assoc {α : Type} (f : α → α → α)
    (hassoc : ∀ x y z, f (f x y) z = f x (f y z)) (a b c : Bool × α) :
    guardedStep f (guardedStep f a b) c = guardedStep f a (guardedStep f b c) := by
  rcases a with ⟨va, xa⟩
  rcases b with ⟨vb, xb⟩
  rcases c with ⟨vc, xc⟩
  cases va <;> cases vb <;> cases vc <;> simp [guardedStep, hassoc]

/-- `(false, dummy)` is a left identity of `guardedStep f` on valid elements and preserves
invalidity when combined with another invalid element (`finalizeGuarded` ignores invalid payloads). -/
theorem guardedStep_left_id {α : Type} (f : α → α → α) (dummy x : α) :
    guardedStep f (false, dummy) (true, x) = (true, x) ∧
    (guardedStep f (false, dummy) (false, x)).1 = false := by
  exact ⟨rfl, rfl⟩

/-- `(false, dummy)` is a true right identity of `guardedStep f`. -/
theorem guardedStep_right_id {α : Type} (f : α → α → α) (a : Bool × α) (dummy : α) :
    guardedStep f a (false, dummy) = a := by
  rcases a with ⟨va, xa⟩
  cases va <;> rfl

/-- Post-reduce single application of `init`: if `valid` is true, applies `f init val` once;
otherwise returns `init` (handles `actual = 0`). -/
def finalizeGuarded {α : Type} (f : α → α → α) (init : α) (res : Bool × α) : α :=
  if res.1 then f init res.2 else init

/-- **Guarded Bounded-Dynamic Reduction Soundness (Two-Sided Identity + Single Post-Init)**:
folding `guardedStep f` over padded bound `0..bound` starting from the true monoid identity
`(false, init)` and applying `finalizeGuarded f init` once at the end equals
`foldPrefix f elem actual init` for any associative combiner `f` and all `actual ≤ bound`
(including `actual = 0` and non-neutral `init`, safe across arbitrary parallel tree splits). -/
theorem guarded_reduce_arbitrary_combiner_sound {α : Type} (f : α → α → α)
    (hassoc : ∀ x y z, f (f x y) z = f x (f y z))
    (elem : Nat → α) (actual bound : Nat) (hle : actual ≤ bound) (init : α) :
    finalizeGuarded f init
        (foldPrefix (guardedStep f) (fun i => (decide (i < actual), elem i)) bound (false, init)) =
      foldPrefix f elem actual init := by
  have haux : ∀ k, k ≤ bound →
      foldPrefix (guardedStep f) (fun i => (decide (i < actual), elem i)) k (false, init) =
        let m := min k actual
        if hm : m = 0 then (false, init)
        else (true, foldPrefix f (fun j => elem (j + 1)) (m - 1) (elem 0)) := by
    intro k
    induction k with
    | zero =>
      intro _
      simp [foldPrefix]
    | succ k ih =>
      intro hk
      have hk' : k ≤ bound := by omega
      simp only [foldPrefix]
      rw [ih hk']
      by_cases hlt : k < actual
      · have hmink : min k actual = k := Nat.min_eq_left (by omega)
        have hminsk : min (k + 1) actual = k + 1 := Nat.min_eq_left (by omega)
        simp only [hmink, hminsk, hlt, decide_true]
        cases k with
        | zero =>
          simp [guardedStep, foldPrefix]
        | succ m =>
          simp [guardedStep, foldPrefix]
      · have hmink : min k actual = actual := Nat.min_eq_right (by omega)
        have hminsk : min (k + 1) actual = actual := Nat.min_eq_right (by omega)
        simp only [hmink, hminsk, hlt, decide_false]
        split <;> simp [guardedStep]
  have hfold_shift : ∀ n (a : α),
      f a (foldPrefix f (fun j => elem (j + 1)) n (elem 0)) =
        foldPrefix f elem (n + 1) a := by
    intro n
    induction n with
    | zero =>
      intro a
      simp [foldPrefix]
    | succ m ih =>
      intro a
      change f a (f (foldPrefix f (fun j => elem (j + 1)) m (elem 0)) (elem (m + 1))) =
        f (foldPrefix f elem (m + 1) a) (elem (m + 1))
      rw [← hassoc, ih a]
  rw [haux bound (Nat.le_refl bound)]
  have hmin : min bound actual = actual := Nat.min_eq_right hle
  simp only [hmin]
  cases actual with
  | zero =>
    simp [finalizeGuarded, foldPrefix]
  | succ m =>
    simp only [Nat.succ_ne_zero, ↓reduceDIte, Nat.add_sub_cancel, finalizeGuarded]
    exact hfold_shift m init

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
    ``Rime.Semantics.GraphPruning.pruned_monolithic_graph_preserves_e2e,
    ``Rime.Semantics.GraphPruning.pruneTrivial_sound,
    ``Rime.Semantics.GraphPruning.pruneRedundantFills_sound,
    ``Rime.Semantics.GraphPruning.pruneGraph_sound,
    ``Rime.Semantics.GraphPruning.pruneGraph_refines_outcome,
    ``Rime.Semantics.GraphPruning.execGraph_pull_front,
    ``Rime.Semantics.GraphPruning.valid_schedule_preserves_mem,
    ``Rime.Semantics.GraphPruning.concurrent_frontier_race_free,
    ``Rime.Semantics.GraphPruning.wait_respecting_schedule_preserves_mem,
    ``Rime.Semantics.GraphPruning.captured_subgraph_wellBehaved,
    ``Rime.Semantics.GraphPruning.captured_external_subgraph_equiv,
    ``Rime.Semantics.GraphPruning.stage6CaseIndex_lt,
    ``Rime.Semantics.GraphPruning.stage6_case_if_else_sound,
    ``Rime.Semantics.GraphPruning.stage6_case_switch_exhaustive_sound,
    ``Rime.Semantics.GraphPruning.stage6_switch_shared_arm_workspace_sound,
    ``Rime.Semantics.GraphPruning.captured_external_call_wellBehaved,
    ``Rime.Semantics.GraphPruning.captured_external_call_writes_subset,
    ``Rime.Semantics.GraphPruning.captured_external_call_commutes_indep,
    ``Rime.Semantics.GraphPruning.captured_external_call_scratch_sound,
    ``Rime.Semantics.GraphPruning.stage6_captured_pruned_scheduled_refines_outcome,
    ``Rime.Semantics.GraphPruning.respects_emitted_paths,
    ``Rime.Semantics.GraphPruning.physical_waits_relaxes_synthetic_token,
    ``Rime.Semantics.GraphPruning.counted_loop_flatten_sound,
    ``Rime.Semantics.GraphPruning.counted_loop_flatten_prunes_counter_sound,
    ``Rime.Semantics.GraphPruning.execGraph_frame,
    ``Rime.Semantics.GraphPruning.readU32_of_unwritten,
    ``Rime.Semantics.GraphPruning.execDynWhile_eq,
    ``Rime.Semantics.GraphPruning.execDynWhile_stops_after_early_exit,
    ``Rime.Semantics.GraphPruning.dynamic_work_header_replay_sound,
    ``Rime.Semantics.GraphPruning.prune_copy_known_fill_sound,
    ``Rime.Semantics.GraphPruning.copy_propagates_known_fill_sound,
    ``Rime.Semantics.GraphPruning.dynamic_cta_gated_prefix_sound,
    ``Rime.Semantics.GraphPruning.masked_bounded_dynamic_reduce_sound,
    ``Rime.Semantics.GraphPruning.cross_fence_fusion_preserves_mem,
    ``Rime.Semantics.GraphPruning.overlap_compute_collective_preserves_mem,
    ``Rime.Semantics.GraphPruning.bounded_dynamic_concat_sound,
    ``Rime.Semantics.GraphPruning.bounded_dynamic_reverse_sound,
    ``Rime.Semantics.GraphPruning.guardedStep_assoc,
    ``Rime.Semantics.GraphPruning.guardedStep_left_id,
    ``Rime.Semantics.GraphPruning.guardedStep_right_id,
    ``Rime.Semantics.GraphPruning.guarded_reduce_arbitrary_combiner_sound ]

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
