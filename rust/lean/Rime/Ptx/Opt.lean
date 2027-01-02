import Rime.Ptx.Semantics
import Rime.Cute.Swizzle
import Lean

/-!
# PTX optimization invariants

`analysis.rs` and `coalesce.rs` use the reads and writes supplied by `map_regs`.
The CFG below is instruction-indexed. `choose` consumes the original inputs before
publishing any outputs, including for tuples and in-place updates. A guard is an
input and a failed guard produces no writes. Events include memory addresses,
store data and protocol operands. The theorem quantifies over the step functions,
so each can also close over the machine's response at that step.
-/
namespace Rime.Ptx.Opt

abbrev File := Nat → UInt64
abbrev Writes := List (Nat × UInt64)

structure Effect where
  next : Nat
  writes : Writes
  event : List UInt64

structure Point where
  reads : List Nat
  choose : List UInt64 → Effect

/-- A tuple writes distinct names. Lookup is in original register order. -/
def written (color : Nat → Nat) (r : Nat) : Writes → Option UInt64
  | [] => none
  | (dst, v) :: ws => if color dst = r then some v else written color r ws

def commit (color : Nat → Nat) (rf : File) (ws : Writes) : File :=
  fun r => (written color r ws).getD (rf r)

def evaluate (p : Point) (color : Nat → Nat) (rf : File) : Effect :=
  p.choose (p.reads.map (fun r => rf (color r)))

def trace (cfg : Nat → Point) (color : Nat → Nat) : Nat → Nat → File → List (Nat × List UInt64)
  | 0, _, _ => []
  | n + 1, pc, rf =>
    let e := evaluate (cfg pc) color rf
    (e.next, e.event) :: trace cfg color n e.next (commit color rf e.writes)

/-- The two facts supplied by live-out and the interval allocator. A value
needed across an edge must either be generated or already live. No write can
alias a different live value. For guarded writes both edges must qualify. -/
structure Allocation (cfg : Nat → Point) (live : Nat → Nat → Prop) (color : Nat → Nat) : Prop where
  readsLive : ∀ pc r, r ∈ (cfg pc).reads → live pc r
  liveThrough : ∀ pc args r, live ((cfg pc).choose args).next r →
    written id r ((cfg pc).choose args).writes = none → live pc r
  separate : ∀ pc args r, live ((cfg pc).choose args).next r →
    ∀ d v, (d, v) ∈ ((cfg pc).choose args).writes → color d = color r → d = r

/-- Closed intervals, as in the allocator. A source and a destination at
the same instruction overlap, even if that is the source's final use.
Nonlocal names keep their own color, so only local intervals need bounds. -/
structure Intervals (color : Nat → Nat) where
  first : Nat → Nat
  last : Nat → Nat
  reuse : ∀ a b, a ≠ b → color a = color b → last a < first b ∨ last b < first a

/-- The backward transfer `reads ∪ (liveOut \\ definiteWrites)` and strict
interval expiry imply the three obligations of the execution theorem.
A guard which may be false cannot contribute a definite write. -/
theorem interval_allocation (cfg : Nat → Point) (live : Nat → Nat → Prop)
    (color : Nat → Nat) (ranges : Intervals color) (kill : Nat → Nat → Prop)
    (gen : ∀ pc r, r ∈ (cfg pc).reads → live pc r)
    (propagate : ∀ pc args r, live ((cfg pc).choose args).next r → ¬ kill pc r → live pc r)
    (definite : ∀ pc r, kill pc r → ∀ args, written id r ((cfg pc).choose args).writes ≠ none)
    (bounds : ∀ pc args r, live ((cfg pc).choose args).next r ∨
      (∃ v, (r, v) ∈ ((cfg pc).choose args).writes) →
      ranges.first r ≤ pc ∧ pc ≤ ranges.last r) : Allocation cfg live color := by
  refine ⟨gen, ?_, ?_⟩
  · intro pc args r h hnone
    exact propagate pc args r h (fun hk => definite pc r hk args hnone)
  · intro pc args r h d v hd he
    have hr := bounds pc args r (.inl h)
    have hw := bounds pc args d (.inr ⟨v, hd⟩)
    by_contra ne
    have := ranges.reuse d r ne he
    omega

theorem read_after_write (color : Nat → Nat) (ws : Writes) (r : Nat)
    (sep : ∀ d v, (d, v) ∈ ws → color d = color r → d = r) :
    written color (color r) ws = written id r ws := by
  induction ws with
  | nil => rfl
  | cons hd tl ih =>
    obtain ⟨d, v⟩ := hd
    have h : color d = color r ↔ d = r :=
      ⟨sep d v (List.mem_cons_self ..), fun e => congrArg color e⟩
    have ht := ih (fun x y hy => sep x y (List.mem_cons_of_mem _ hy))
    simp only [written, h, id_eq, ht]

/-- Equality of the entire dynamic path and its observable operands, through
arbitrary joins and arbitrarily many iterations, for non-injective colors. -/
theorem allocation_trace (cfg : Nat → Point) (live : Nat → Nat → Prop) (color : Nat → Nat)
    (ok : Allocation cfg live color) (fuel pc : Nat) (src dst : File)
    (agree : ∀ r, live pc r → dst (color r) = src r) :
    trace cfg color fuel pc dst = trace cfg id fuel pc src := by
  induction fuel generalizing pc src dst with
  | zero => rfl
  | succ n ih =>
    have same : evaluate (cfg pc) color dst = evaluate (cfg pc) id src := by
      unfold evaluate
      apply congrArg (cfg pc).choose
      apply List.map_congr_left
      exact fun r hr => agree r (ok.readsLive pc r hr)
    rw [trace, trace, same]
    apply congrArg (List.cons _)
    apply ih
    intro r hr
    unfold commit
    rw [read_after_write color (evaluate (cfg pc) id src).writes r (ok.separate pc _ r hr)]
    cases h : written id r (evaluate (cfg pc) id src).writes with
    | some => rfl
    | none => exact agree r (ok.liveThrough pc _ r hr h)

/-- Dead-code elimination's local step. Skipping a pure instruction whose
outputs are all dead leaves every live-in of every successor unchanged. -/
theorem dead_transfer (live : Nat → Prop) (ws : Writes) (rf : File)
    (dead : ∀ d v, (d, v) ∈ ws → ¬ live d) (r : Nat) (hr : live r) :
    commit id rf ws r = rf r := by
  have empty : written id r ws = none := by
    induction ws with
    | nil => rfl
    | cons hd tl ih =>
      obtain ⟨d, v⟩ := hd
      have ne : d ≠ r := fun e => dead d v (List.mem_cons_self ..) (e.symm ▸ hr)
      simp only [written, id_eq, ite_eq_right ne]
      exact ih (fun x y hy => dead x y (List.mem_cons_of_mem _ hy))
  simp [commit, empty]

/-- The straight-line prefix shared by the two unique-predecessor arms.
The outputs of every load and every pure operation are read before the
next instruction. The branch itself has no memory or register effects. -/
def execute : List Point → File → File × List (List UInt64)
  | [], rf => (rf, [])
  | p :: ps, rf =>
    let e := evaluate p id rf
    let rest := execute ps (commit id rf e.writes)
    (rest.1, e.event :: rest.2)

theorem guard_survives (xs : List Point) (rf : File) (g : Nat)
    (untouched : ∀ p ∈ xs, ∀ args v, (g, v) ∉ (p.choose args).writes) :
    (execute xs rf).1 g = rf g := by
  induction xs generalizing rf with
  | nil => rfl
  | cons p ps ih =>
    change (execute ps (commit id rf (evaluate p id rf).writes)).1 g = rf g
    rw [ih _ (fun q h => untouched q (List.mem_cons_of_mem _ h))]
    apply dead_transfer (fun r => r = g) _ _ _ g rfl
    intro d v hd he
    subst d
    exact untouched p (List.mem_cons_self ..) _ v hd

/-- The selected successor and the prefix's event stream agree after
hoisting. Each arm sees exactly the register state it previously saw. -/
theorem hoist_common_prefix (xs : List Point) (rf : File) (g : Nat) (choose : UInt64 → Nat)
    (untouched : ∀ p ∈ xs, ∀ args v, (g, v) ∉ (p.choose args).writes) :
    (choose ((execute xs rf).1 g), execute xs rf) = (choose (rf g), execute xs rf) := by
  rw [guard_survives xs rf g untouched]

/-- Version numbers count *all* writes, including may-writes. When an
expression's operand stamps survive a suffix, its inputs still agree at
re-evaluation, even if other names are overwritten arbitrarily often. -/
def stamps (r : Nat) (ws : Writes) : Nat := ws.countP (fun x => x.1 == r)

theorem available (rf : File) (ws : Writes) (inputs : List Nat) (f : List UInt64 → UInt64)
    (current : ∀ r ∈ inputs, stamps r ws = 0) :
    f (inputs.map (commit id rf ws)) = f (inputs.map rf) := by
  apply congrArg f
  apply List.map_congr_left
  intro r hr
  apply dead_transfer (fun d => d = r) ws rf _ r rfl
  intro d v hd e
  subst d
  have hz := current r hr
  have hp : 0 < stamps r ws := List.countP_pos_iff.mpr ⟨(r, v), hd, by simp⟩
  omega

/-! `idle_barriers` carries a single bit through a block. `busy` means a
communication has occurred since the last full cut. Compare the cut before
*each* communicating event, including its payload, and the outgoing bit.
The latter is needed to compose with the next block or next loop iteration. -/
inductive Action where
  | quiet
  | sync
  | retained
  | communicate (payload : Nat)

def prune : Bool → List Action → List Action
  | _, [] => []
  | busy, .quiet :: xs => .quiet :: prune busy xs
  | busy, .sync :: xs => if busy then .sync :: prune false xs else prune false xs
  | _, .retained :: xs => .retained :: prune false xs
  | _, .communicate a :: xs => .communicate a :: prune true xs

def cuts : Bool → List Action → List (Bool × Nat) × Bool
  | busy, [] => ([], busy)
  | busy, .quiet :: xs => cuts busy xs
  | _, .sync :: xs => cuts false xs
  | _, .retained :: xs => cuts false xs
  | busy, .communicate a :: xs =>
    let tail := cuts true xs
    ((!busy, a) :: tail.1, tail.2)

theorem preserve_cuts (block rest : List Action) (busy : Bool) :
    cuts busy (prune busy block ++ rest) = cuts busy (block ++ rest) := by
  induction block generalizing busy with
  | nil => rfl
  | cons a xs ih => cases a <;> cases busy <;> simp [prune, cuts, ih]

/-! Arithmetic on the Aeneas-extracted PTX operations used by the optimizer. -/
open Aeneas Aeneas.Std Result rime_ptx

theorem thread_part_last (w : Std.U32) (base lane offset : Std.U64) (hw : w.val ≤ 64) :
    (do let t ← codegen.semantics.int_add w base offset
        codegen.semantics.int_add w t lane) ⦃ r =>
        r.val = (base.val + lane.val + offset.val) % 2 ^ w.val ⦄ := by
  apply WP.spec_bind (Semantics.int_add_spec w base offset hw)
  intro t ht
  apply WP.spec_mono (Semantics.int_add_spec w t lane hw)
  intro r hr
  rw [hr, ← Nat.add_mod, ht, ← Nat.add_mod, Nat.mod_add_mod, Nat.add_right_comm]

/-- A loop-carried address product, advanced once per back edge. -/
def stride (w iv step scale : Nat) : Nat → Nat
  | 0 => iv * scale % 2 ^ w
  | n + 1 => (stride w iv step scale n + step * scale % 2 ^ w) % 2 ^ w

theorem stride_reduced (w iv step scale n : Nat) :
    stride w iv step scale n = (iv + n * step) * scale % 2 ^ w := by
  induction n with
  | zero => simp [stride]
  | succ n ih =>
    rw [stride, ih, Nat.mod_add_mod, Nat.add_mod_mod]
    congr 1
    ring

theorem stride_delta (w : Std.U32) (step scale : Std.U64) (hw : w.val ≤ 64) :
    codegen.semantics.mul_lo w step scale ⦃ r => r.val = step.val * scale.val % 2 ^ w.val ⦄ := by
  apply WP.spec_mono (Semantics.mul_lo_spec w step scale hw)
  intro r hr
  rw [hr, ← Nat.mul_mod]

theorem remainder_from_quotient (x y : Nat) : x - x / y * y = x % y := by
  have h := Nat.div_add_mod x y
  rw [Nat.mul_comm] at h
  omega

theorem reshape_index (x k : Nat) :
    (x &&& (2 ^ k - 1), x >>> k) = (x % 2 ^ k, x / 2 ^ k) := by
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]

theorem cancel_swizzle (s : rime_cute.swizzle.Swizzle) (x : Std.U32)
    (ok : Rime.Cute.SwizzleOk s) (fit : s.base.val + s.bits.val ≤ 32) :
    (do let t ← rime_cute.swizzle.Swizzle.apply s x
        rime_cute.swizzle.Swizzle.apply s t) ⦃ r => r.val = x.val ⦄ := by
  apply WP.spec_bind (Rime.Cute.swizzle_apply_u32_spec s ok x)
  intro t ht
  apply WP.spec_mono (Rime.Cute.swizzle_apply_u32_spec s ok t)
  intro r hr
  exact (hr.2 fit).1.trans (ht.2 fit).2

#print axioms interval_allocation
#print axioms allocation_trace
#print axioms dead_transfer
#print axioms hoist_common_prefix
#print axioms available
#print axioms preserve_cuts
#print axioms thread_part_last
#print axioms stride_reduced
#print axioms stride_delta
#print axioms remainder_from_quotient
#print axioms reshape_index
#print axioms cancel_swizzle

end Rime.Ptx.Opt
