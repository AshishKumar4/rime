import Rime.Graph.Order
import RimeGraph.Types

/-!
# What a right plan is, and what it guarantees

`Valid p plan` says in the program's own terms what `rime_graph::check` decides (`Rime.Graph.Check`): the
plan's waits imply the orders the program needs and no others, none of them twice; every workspace tensor is
written whole before it is read, and lies inside the workspace; two that share a byte are apart in time; and
the bound is the size of tensors no two of which can share memory. Of a valid plan,

* starting each operation once its waits are over starts it as early as any correct order does, whatever the
  operations take (`Valid.optimal`);
* a tensor's memory holds nothing else from the start of its first use to the end of its last, whenever the
  operations start (`Valid.undisturbed`), and what is read of it was written (`Valid.written_before`);
* no valid plan of the same program has a smaller workspace than its bound (`Valid.bound_least`), so a plan
  as small as its bound is the smallest there is (`Valid.smallest`).
-/

namespace Rime.Graph

open Aeneas Aeneas.Std rime_graph
open Rime.Schedule.Pipeline (Times)

/-! ## The program -/

/-- What operation `j` touches. -/
def touches (p : Program) (j : ℕ) : List Access := (p.ops.val[j]?.map (·.val)).getD []

def memory (p : Program) (t : ℕ) : Memory := p.tensors.val[t]?.getD .Elsewhere

def reads (x : Access) : Bool :=
  match x.kind with
  | .Read => true
  | .Write reads _ => reads

def writes (x : Access) : Bool :=
  match x.kind with
  | .Read => false
  | .Write _ _ => true

/-- `x` surely writes the whole tensor. -/
def writesAll (x : Access) : Bool :=
  match x.kind with
  | .Read => false
  | .Write _ all => all

/-- Tensors `a` and `b` have a byte in common wherever a plan puts the workspace. -/
def SameBytes (p : Program) (a b : ℕ) : Prop :=
  a = b ∨ ∃ start bytes start' bytes', memory p a = .At start bytes ∧ memory p b = .At start' bytes' ∧
    Share (start.val, bytes.val) (start'.val, bytes'.val)

/-- Operations `i` and `j` touch the same bytes and one of them writes. -/
def Conflict (p : Program) (i j : ℕ) : Prop :=
  ∃ x ∈ touches p i, ∃ y ∈ touches p j, (writes x = true ∨ writes y = true) ∧
    SameBytes p x.tensor.val y.tensor.val

/-- The later operation `j` must find the earlier `i` over. -/
def Needs (p : Program) (i j : ℕ) : Prop := i < j ∧ j < p.ops.val.length ∧ Conflict p i j

/-- Operation `j` uses tensor `t`. -/
def Uses (p : Program) (t j : ℕ) : Prop := ∃ x ∈ touches p j, x.tensor.val = t

/-- Tensor `t` is workspace of `bytes` bytes that some operation uses. -/
def Held (p : Program) (t bytes least : ℕ) : Prop :=
  (∃ b l, memory p t = .Workspace b l ∧ b.val = bytes ∧ l.val = least) ∧ ∃ j, Uses p t j

/-! ## The plan -/

/-- What operation `j` waits for. -/
def waitsOn (plan : Plan) (j : ℕ) : List ℕ := ((plan.waits.val[j]?.map (·.val)).getD []).map (·.val)

/-- Operation `j` waits for `i`. -/
def Waits (plan : Plan) (i j : ℕ) : Prop := i ∈ waitsOn plan j

def offset (plan : Plan) (t : ℕ) : ℕ := (plan.offsets.val[t]?.map (·.val)).getD 0

/-- Every use of `a` is over before any of `b` starts. -/
def Over (p : Program) (plan : Plan) (a b : ℕ) : Prop :=
  ∀ i j, Uses p a i → Uses p b j → Before (Waits plan) i j

/-- What a bound's tensors take at the least, in whole blocks. -/
def leastOf (p : Program) (unit t : ℕ) : ℕ :=
  match memory p t with
  | .Workspace _ least => blocks unit least.val
  | _ => 0

/-- `bound` is the size of tensors in use, no two of which can share memory. -/
structure Bounds (p : Program) (plan : Plan) (unit : ℕ) : Prop where
  rising : (plan.bound.tensors.val.map (·.val)).Pairwise (· < ·)
  held : ∀ t ∈ plan.bound.tensors.val.map (·.val), ∃ b l, Held p t b l
  together : ∀ a ∈ plan.bound.tensors.val.map (·.val), ∀ b ∈ plan.bound.tensors.val.map (·.val),
    a < b → ¬ Over p plan a b ∧ ¬ Over p plan b a
  bytes : plan.bound.bytes.val = ((plan.bound.tensors.val.map (·.val)).map (leastOf p unit)).sum
  le : plan.bound.bytes.val ≤ plan.bytes.val

/-- What `rime_graph::check` decides. -/
structure Valid (p : Program) (plan : Plan) (unit : ℕ := 256) : Prop where
  ops : plan.waits.val.length = p.ops.val.length
  tensors : plan.offsets.val.length = p.tensors.val.length
  named : ∀ j, ∀ x ∈ touches p j, x.tensor.val < p.tensors.val.length
  earlier : ∀ i j, Waits plan i j → i < j
  rising : ∀ j, (waitsOn plan j).Pairwise (· < ·)
  order : ∀ i j, Before (Needs p) i j ↔ Before (Waits plan) i j
  once : ∀ i j k, Waits plan i j → Waits plan k j → ¬ Before (Waits plan) i k
  written : ∀ j, ∀ x ∈ touches p j, reads x = true → (∃ b l, memory p x.tensor.val = .Workspace b l) →
    ∃ i < j, ∃ y ∈ touches p i, y.tensor = x.tensor ∧ writesAll y = true
  whole : plan.bytes.val % unit = 0
  least : ∀ t b l, memory p t = .Workspace b l → l.val ≤ b.val
  placed : ∀ t b l, Held p t b l → offset plan t % unit = 0 ∧ offset plan t + b ≤ plan.bytes.val
  apart : ∀ a b m l m' l', a < b → Held p a m l → Held p b m' l' →
    Share (offset plan a, m) (offset plan b, m') → Over p plan a b ∨ Over p plan b a
  bound : Bounds p plan unit

/-! ## What a valid plan guarantees -/

theorem touches_lt {p : Program} {j : ℕ} {x : Access} (h : x ∈ touches p j) :
    j < p.ops.val.length := by
  by_contra h1
  rw [touches, List.getElem?_eq_none (by omega)] at h
  exact absurd h List.not_mem_nil

theorem waits_lt {plan : Plan} {i j : ℕ} (h : Waits plan i j) : j < plan.waits.val.length := by
  by_contra h1
  rw [Waits, waitsOn, List.getElem?_eq_none (by omega)] at h
  exact absurd h List.not_mem_nil

theorem needs_forward (p : Program) : Forward p.ops.val.length (Needs p) :=
  fun _ _ h => ⟨h.1, h.2.1⟩

variable {p : Program} {plan plan' : Plan} {unit : ℕ}

theorem Valid.forward (h : Valid p plan unit) : Forward p.ops.val.length (Waits plan) :=
  fun i j h1 => ⟨h.earlier i j h1, h.ops ▸ waits_lt h1⟩

/-- **No plan starts any operation earlier.** Each operation started as soon as its waits are over, every
order the program needs is respected, and whatever start times respect them start no operation earlier,
however long the operations take. -/
theorem Valid.optimal (h : Valid p plan unit) (t : Times) :
    Respects t (Needs p) (soonest p.ops.val.length (Waits plan) t) ∧
      ∀ s, Respects t (Needs p) s → ∀ j, soonest p.ops.val.length (Waits plan) t j ≤ s j :=
  starts_optimal (needs_forward p) h.forward h.order t

/-- **No wait can be left out**: the others would not keep its order. -/
theorem Valid.no_wait_spare (h : Valid p plan unit) {i j : ℕ} (hw : Waits plan i j) :
    Before (Needs p) i j ∧ ¬ Before (fun a b => Waits plan a b ∧ ¬ (a = i ∧ b = j)) i j :=
  ⟨(h.order i j).mpr (.single hw), needed_wait fun k hk => h.once i j k hw hk⟩

/-- **Memory two tensors share is free of one before the other is used**, whenever the operations start:
all uses of one are over by the start of any of the other. -/
theorem Valid.undisturbed (h : Valid p plan unit) {t : Times} {s : ℕ → ℕ}
    (hs : Respects t (Waits plan) s) {a b m l m' l' : ℕ} (hab : a ≠ b) (ha : Held p a m l)
    (hb : Held p b m' l') (hshare : Share (offset plan a, m) (offset plan b, m')) :
    (∀ i j, Uses p a i → Uses p b j → s i + t.done i ≤ s j) ∨
      ∀ i j, Uses p a i → Uses p b j → s j + t.done j ≤ s i := by
  have hover : Over p plan a b ∨ Over p plan b a := by
    rcases Nat.lt_or_gt_of_ne hab with h1 | h1
    · exact h.apart a b m l m' l' h1 ha hb hshare
    · exact (h.apart b a m' l' m l h1 hb ha
        ⟨hshare.2.1, hshare.1, hshare.2.2.2, hshare.2.2.1⟩).symm
  rcases hover with h1 | h1
  · exact .inl fun i j hi hj => (h1 i j hi hj).over hs
  · exact .inr fun i j hi hj => (h1 j i hj hi).over hs

theorem writes_of_all {x : Access} (h : writesAll x = true) : writes x = true := by
  rcases x with ⟨t, k⟩
  cases k with
  | Read => exact Bool.noConfusion h
  | Write _ _ => rfl

/-- What is read of a workspace tensor was written: an operation that writes all of it is over first. -/
theorem Valid.written_before (h : Valid p plan unit) {t : Times} {s : ℕ → ℕ}
    (hs : Respects t (Waits plan) s) {j : ℕ} {x : Access} (hx : x ∈ touches p j)
    (hr : reads x = true) (hw : ∃ b l, memory p x.tensor.val = .Workspace b l) :
    ∃ i, ∃ y ∈ touches p i, y.tensor = x.tensor ∧ writesAll y = true ∧ s i + t.done i ≤ s j := by
  obtain ⟨i, hij, y, hy, hyt, hya⟩ := h.written j x hx hr hw
  have h1 := writes_of_all hya
  have h2 : Needs p i j := ⟨hij, touches_lt hx, y, hy, x, hx, .inl h1, .inl (by rw [hyt])⟩
  exact ⟨i, y, hy, hyt, hya, ((h.order i j).mp (.single h2)).over hs⟩

/-- Valid plans of one program keep the same order. -/
theorem Valid.over_iff (h : Valid p plan unit) (h' : Valid p plan' unit) (a b : ℕ) :
    Over p plan a b ↔ Over p plan' a b := by
  constructor <;> intro h1 i j hi hj
  · exact (h'.order i j).mp ((h.order i j).mpr (h1 i j hi hj))
  · exact (h.order i j).mp ((h'.order i j).mpr (h1 i j hi hj))

/-- **No valid plan has a smaller workspace than the bound of any other.** -/
theorem Valid.bound_least (h : Valid p plan unit) (h' : Valid p plan' unit) :
    plan.bound.bytes.val ≤ plan'.bytes.val := by
  obtain ⟨hrising, hheld, htogether, hbytes, -⟩ := h.bound
  rw [hbytes]
  generalize plan.bound.tensors.val.map (·.val) = T at hrising hheld htogether
  have hsum : (T.map (leastOf p unit)) = (T.map fun t => (offset plan' t, leastOf p unit t)).map Prod.snd := by
    rw [List.map_map]
    rfl
  -- what a tensor in use takes, and where
  have hroom : ∀ t ∈ T, ∃ b l : ℕ, Held p t b l ∧ l ≤ b ∧ leastOf p unit t = blocks unit l := by
    intro t ht
    obtain ⟨b, l, h1⟩ := hheld t ht
    obtain ⟨⟨b', l', h2, h3, h4⟩, -⟩ := id h1
    refine ⟨b, l, h1, ?_, ?_⟩
    · rw [← h3, ← h4]
      exact h.least t b' l' h2
    · rw [leastOf, h2, ← h4]
  rw [hsum]
  apply sum_le_of_apart
  · rw [List.pairwise_map]
    refine hrising.imp_of_mem fun {a b} ha hb hab => ?_
    obtain ⟨m, l, h1, h2, h3⟩ := hroom a ha
    obtain ⟨m', l', h4, h5, h6⟩ := hroom b hb
    rw [h3, h6]
    refine blocks_apart (a := (offset plan' a, m)) (b := (offset plan' b, m')) (h'.placed a m l h1).1
      (h'.placed b m' l' h4).1 (fun hshare => ?_) h2 h5
    have h7 := htogether a ha b hb hab
    rcases h'.apart a b m l m' l' hab h1 h4 hshare with h8 | h8
    · exact h7.1 ((h.over_iff h' a b).mpr h8)
    · exact h7.2 ((h.over_iff h' b a).mpr h8)
  · intro x hx
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
    obtain ⟨m, l, h1, h2, h3⟩ := hroom t ht
    have h4 := h'.placed t m l h1
    have h5 := h'.whole
    show offset plan' t + leastOf p unit t ≤ plan'.bytes.val
    rw [h3]
    exact blocks_fit h4.1 h5 (by omega)

/-- **A plan as small as its bound is the smallest there is.** -/
theorem Valid.smallest (h : Valid p plan unit) (hb : plan.bytes = plan.bound.bytes) (h' : Valid p plan' unit) :
    plan.bytes.val ≤ plan'.bytes.val := by
  rw [hb]
  exact h.bound_least h'

end Rime.Graph
