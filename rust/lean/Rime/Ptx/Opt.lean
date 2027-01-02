import Rime.Ptx.Semantics
import RimePtx.Funs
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

/-- `test_ahead` moves the sole definition of the second predicate.
There are two executions on the bypass edge: originally only the first
branch, afterwards a pure comparison and that branch. Its result is dead
on that edge. On the other edge both executions take the same second
branch and deliver the same state to its continuation. -/
def testChain (early : Bool) (outer inner : Nat) (cmp : File → UInt64)
    (branch : UInt64 → Bool) (target : UInt64 → Nat) (bypass : Nat)
    (rf : File) : Nat × File :=
  let afterCmp := commit id rf [(inner, cmp rf)]
  let before := if early then afterCmp else rf
  if branch (before outer) then (target (afterCmp inner), afterCmp) else (bypass, before)

theorem test_ahead (outer inner : Nat) (cmp : File → UInt64)
    (branch : UInt64 → Bool) (target : UInt64 → Nat) (bypass : Nat)
    (rf : File) (disjoint : outer ≠ inner) (live : Nat → Nat → Prop)
    (privatePred : ¬ live bypass inner) :
    let old := testChain false outer inner cmp branch target bypass rf
    let new := testChain true outer inner cmp branch target bypass rf
    old.1 = new.1 ∧ ∀ r, live old.1 r → old.2 r = new.2 r := by
  have keep (r : Nat) (ne : inner ≠ r) :
      commit id rf [(inner, cmp rf)] r = rf r := by
    simp [commit, written, ne]
  cases h : branch (rf outer) with
  | true => simp [testChain, keep outer (Ne.symm disjoint), h]
  | false =>
    simp [testChain, keep outer (Ne.symm disjoint), h]
    intro r hr
    exact (keep r (fun e => privatePred (e.symm ▸ hr))).symm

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

/-! Scalar loads and forwarding. Fix the space, width and displacement in
the cache key. A memory image maps the remaining address word to the exact
bit pattern a scalar load of this type returns. An effect carries an
arbitrary replacement image, so no disjointness is assumed between bases. -/
abbrev Image := UInt64 → UInt64

structure Machine where
  rf : File
  memory : Image

def put (s : Machine) (dst : Nat) (word : UInt64) : Machine :=
  { s with rf := commit id s.rf [(dst, word)] }

def load (s : Machine) (base dst : Nat) : Machine :=
  put s dst (s.memory (s.rf base))

def store (s : Machine) (base src : Nat) : Machine :=
  { s with memory := fun addr => if addr = s.rf base then s.rf src else s.memory addr }

inductive Between where
  | write (dst : Nat) (word : UInt64)
  | effect (memory : Image)

def runBetween : List Between → Machine → Machine
  | [], s => s
  | .write d w :: xs, s => runBetween xs (put s d w)
  | .effect m :: xs, s => runBetween xs { s with memory := m }

/-- A cache hit requires both original versions. A predicated definition
also changes its version (the written word may be its previous value).
Every store, fence, collective, async op or control boundary clears it. -/
def hit (base src : Nat) : List Between → Bool
  | [] => true
  | .write d _ :: xs => d != base && d != src && hit base src xs
  | .effect _ :: _ => false

def readOrReuse (base src dst : Nat) (xs : List Between) (s : Machine) : Machine :=
  let atUse := runBetween xs s
  if hit base src xs then put atUse dst (atUse.rf src) else load atUse base dst

theorem load_transfer (base src dst : Nat) (xs : List Between) (s : Machine)
    (known : s.memory (s.rf base) = s.rf src) :
    readOrReuse base src dst xs s = load (runBetween xs s) base dst := by
  induction xs generalizing s with
  | nil => simp [readOrReuse, runBetween, hit, load, known]
  | cons hd tl ih =>
    cases hd with
    | effect m => simp [readOrReuse, hit]
    | write d word =>
      by_cases db : d = base
      · simp [readOrReuse, hit, db]
      by_cases ds : d = src
      · simp [readOrReuse, hit, ds]
      have still : (put s d word).memory ((put s d word).rf base) = (put s d word).rf src := by
        simp [put, commit, written, db, ds, known]
      simpa [readOrReuse, hit, db, ds, runBetween] using ih (put s d word) still

theorem load_reuse (base src dst : Nat) (xs : List Between) (s : Machine) :
    let first := load s base src
    (if src = base then load (runBetween xs first) base dst else readOrReuse base src dst xs first) =
      load (runBetween xs first) base dst := by
  by_cases h : src = base
  · simp [h]
  · simp only [ite_eq_right h]
    apply load_transfer
    simp [load, put, commit, written, h]

/-- A full-width store followed by a load of the same type. A narrower
store is not entered in this cache, since it truncates its source. -/
theorem store_forward (base src dst : Nat) (xs : List Between) (s : Machine) :
    readOrReuse base src dst xs (store s base src) =
      load (runBetween xs (store s base src)) base dst := by
  apply load_transfer
  simp [store]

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

/-- The optimizer executes the extracted decision at each candidate
barrier. A loop-entry edge retains the final cut even when idle. -/
theorem retain_cut_spec (busy last enters : Bool) :
    codegen.opt.memory.retain_cut busy last enters ⦃ keep =>
      keep = (busy || (last && enters)) ⦄ := by
  cases busy <;> cases last <;> cases enters <;> simp [codegen.opt.memory.retain_cut, WP.spec_ok]

theorem retain_cut_trace (busy last enters : Bool) (rest : List Action) :
    codegen.opt.memory.retain_cut busy last enters ⦃ keep =>
      cuts busy (if keep then .sync :: rest else rest) = cuts busy (.sync :: rest) ⦄ := by
  apply WP.spec_mono (retain_cut_spec busy last enters)
  intro keep h
  subst keep
  cases busy <;> cases last <;> cases enters <;> rfl

theorem thread_part_last (w : Std.U32) (base lane offset : Std.U64) (hw : w.val ≤ 64) :
    (do let t ← codegen.semantics.int_add w base offset
        codegen.semantics.int_add w t lane) ⦃ r =>
        r.val = (base.val + lane.val + offset.val) % 2 ^ w.val ⦄ := by
  apply WP.spec_bind (Semantics.int_add_spec w base offset hw)
  intro t ht
  apply WP.spec_mono (Semantics.int_add_spec w t lane hw)
  intro r hr
  rw [hr, ← Nat.add_mod, ht, ← Nat.add_mod, Nat.mod_add_mod, Nat.add_right_comm]

/-! The header reads the product before the only update of the induction
variable. The body may use it in deciding whether to exit and in any
register or memory updates. On an exit the fresh temporary is unobservable.
Fuel counts visits, so a preheader multiply and a latch add require no
matching instruction on the original edge. -/
abbrev Body := Machine → Nat → Nat → Bool × Machine

def productLoop (w step scale : Nat) (body : Body) : Nat → Nat → Machine → Machine
  | 0, _, s => s
  | fuel + 1, i, s =>
    let e := body s i (i * scale % 2 ^ w)
    if e.1 then productLoop w step scale body fuel ((i + step) % 2 ^ w) e.2 else e.2

def carriedLoop (w step delta : Nat) (body : Body) : Nat → Nat → Nat → Machine → Machine
  | 0, _, _, s => s
  | fuel + 1, i, acc, s =>
    let e := body s i acc
    if e.1 then carriedLoop w step delta body fuel ((i + step) % 2 ^ w) ((acc + delta) % 2 ^ w) e.2 else e.2

theorem stride_reduced (w step scale : Nat) (body : Body) (fuel i : Nat) (s : Machine) :
    carriedLoop w step (step * scale % 2 ^ w) body fuel i (i * scale % 2 ^ w) s =
      productLoop w step scale body fuel i s := by
  induction fuel generalizing i s with
  | zero => rfl
  | succ n ih =>
    have update :
        (i * scale % 2 ^ w + step * scale % 2 ^ w) % 2 ^ w =
          ((i + step) % 2 ^ w * scale) % 2 ^ w := by
      rw [← Nat.add_mod, ← Nat.add_mul]
      conv_lhs => rw [Nat.mul_mod]
      conv_rhs => rw [Nat.mul_mod, Nat.mod_mod]
    rw [carriedLoop, productLoop, update, ih]

/-- Hoisting a pure header definition `dst := f(args)`. The preheader is
the only external entry, the body does not write dst, and its inputs have
the same value at each backedge. The initial value of dst is not read
before the definition. The body observes the full state, including dst. -/
def headerLoop (init : Machine → Machine) (body : Machine → Bool × Machine) :
    Nat → Machine → Machine
  | 0, s => s
  | n + 1, s =>
    let step := body (init s)
    if step.1 then headerLoop init body n step.2 else step.2

theorem hoist_invariant (dst : Nat) (f : Machine → UInt64) (body : Machine → Bool × Machine)
    (stable : ∀ s, (body (put s dst (f s))).1 = true →
      f (body (put s dst (f s))).2 = f s)
    (preserved : ∀ s, (body (put s dst (f s))).1 = true →
      (body (put s dst (f s))).2.rf dst = f s)
    (fuel : Nat) (s : Machine) :
    headerLoop id body (fuel + 1) (put s dst (f s)) =
      headerLoop (fun state => put state dst (f state)) body (fuel + 1) s := by
  induction fuel generalizing s with
  | zero => simp [headerLoop]
  | succ n ih =>
    let e := body (put s dst (f s))
    change (if e.1 then headerLoop id body (n + 1) e.2 else e.2) =
      (if e.1 then headerLoop (fun state => put state dst (f state)) body (n + 1) e.2 else e.2)
    split
    · rename_i h
      let t := e.2
      have same : put t dst (f t) = t := by
        have v : f t = t.rf dst := (stable s h).trans (preserved s h).symm
        have unchanged : commit id t.rf [(dst, t.rf dst)] = t.rf := by
          funext r
          by_cases e : dst = r
          · subst r; simp [commit, written]
          · simp [commit, written, e]
        rw [v]
        unfold put
        rw [unchanged]
      have equal := ih t
      rw [same] at equal
      exact equal
    · rfl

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
#print axioms test_ahead
#print axioms available
#print axioms load_transfer
#print axioms load_reuse
#print axioms store_forward
#print axioms preserve_cuts
#print axioms retain_cut_trace
#print axioms thread_part_last
#print axioms stride_reduced
#print axioms hoist_invariant
#print axioms stride_delta
#print axioms remainder_from_quotient
#print axioms reshape_index
#print axioms cancel_swizzle

end Rime.Ptx.Opt
