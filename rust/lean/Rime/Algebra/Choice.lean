import Rime.Algebra.Replay
import Rime.Facts.Exact

/-!
# A solver's extraction choice, checked feasible and priced exactly

The caller states an extraction problem — the classes, each node's class and the classes it reads,
the roots, the no-good cuts already added and every node's price — and an untrusted solver answers
with the node chosen for each class and a rank per class. `check_choice_sound`: a choice
`check_choice` accepts takes every root and, for every class it takes, a node of that class, priced
at nothing below zero nor NaN, whose read classes it takes too at a lower rank, so that it has no
cycle (`feasible_acyclic`); it takes no class but a root or one a chosen node reads, so that it
takes exactly the classes its chosen nodes reach from the roots (`feasible_rooted`); it takes no cut
whole; and its price is each summed value's exact sum over the chosen nodes rounded once
(`exactResult`) and each max the largest of `+0` and theirs.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (exactResult finiteCount nonFinite limbsVal limbsMod count exact_add_spec
  exact_new_spec exact_finish_of finiteCount_append nonFinite_append)

namespace Rime.Algebra

open validate.kernel validate.replay validate.choice

/-! ## What a choice means -/

/-- The classes node `m` reads. -/
def kidsOf (p : ChoiceProblem) (m : ℕ) : List ℕ :=
  (spanOf p.child_indptr p.child_classes.val m).map (·.val)

/-- The node chosen for class `k`, if any. -/
def chosenAt (c : Choice) (k : ℕ) : Option ℕ := (c.chosen.val[k]!).map (·.val)

/-- Class `k`'s rank. -/
def rankAt (c : Choice) (k : ℕ) : ℕ := (c.rank.val[k]!).val

/-- No value of node `m`'s price is below zero or a NaN. -/
def PricedOk (p : ChoiceProblem) (m : ℕ) : Prop :=
  (∀ x ∈ (p.sums.val[m]!).val, F64.ofBits 0#64 ≤ x) ∧
    ∀ x ∈ (p.maxes.val[m]!).val, F64.ofBits 0#64 ≤ x

/-- Class `k` may take node `m`: `m` its own, priced at nothing below zero nor NaN, and every class
`m` reads taken and ranked below `k`. -/
def NodeOk (p : ChoiceProblem) (c : Choice) (k m : ℕ) : Prop :=
  m < p.node_owner.length ∧ (p.node_owner.val[m]!).val = k ∧ PricedOk p m ∧
    ∀ d ∈ kidsOf p m, (chosenAt c d).isSome ∧ rankAt c d < rankAt c k

/-- Class `k`'s chosen node reads class `d`. -/
def Reads (p : ChoiceProblem) (c : Choice) (k d : ℕ) : Prop :=
  ∃ m, chosenAt c k = some m ∧ d ∈ kidsOf p m

/-- Class `k` is asked for: a root, or read by a chosen node. -/
def Asked (p : ChoiceProblem) (c : Choice) (k : ℕ) : Prop :=
  (∃ r ∈ p.roots.val, r.val = k) ∨ ∃ q, Reads p c q k

/-- The choice is feasible for the problem: every taken class's node allowed, every root taken,
every taken class asked for, and no cut taken whole. -/
def Feasible (p : ChoiceProblem) (c : Choice) : Prop :=
  (∀ k m, chosenAt c k = some m → NodeOk p c k m) ∧
  (∀ r ∈ p.roots.val, (chosenAt c r.val).isSome) ∧
  (∀ k, (chosenAt c k).isSome → Asked p c k) ∧
  ∀ q, q + 1 < p.cut_indptr.length →
    ∃ m ∈ spanOf p.cut_indptr p.cut_nodes.val q,
      chosenAt c (p.node_owner.val[m.val]!).val ≠ some m.val

/-- The nodes chosen for the first `i` classes, in class order. -/
def chosenUpTo (c : Choice) (i : ℕ) : List ℕ := (c.chosen.val.take i).filterMap (·.map (·.val))

/-- Summed value `k` of the nodes chosen for the first `i` classes, in class order. -/
def sumsUpTo (p : ChoiceProblem) (c : Choice) (k i : ℕ) : List F64 :=
  (chosenUpTo c i).map fun m => (p.sums.val[m]!).val[k]!

/-- Max value `k` of the nodes chosen for the first `i` classes, in class order. -/
def maxesUpTo (p : ChoiceProblem) (c : Choice) (k i : ℕ) : List F64 :=
  (chosenUpTo c i).map fun m => (p.maxes.val[m]!).val[k]!

/-- The larger of `b` and `x` as the checker keeps it: `x` only where `b < x`. -/
def keepMax (b x : F64) : F64 := if b < x then x else b

/-- A choice's price: each summed value's exact sum over the chosen nodes rounded once, each max
the largest of `+0` and theirs. -/
def sumOf (p : ChoiceProblem) (c : Choice) (k : ℕ) : F64 :=
  exactResult (sumsUpTo p c k c.chosen.length)

def maxOf (p : ChoiceProblem) (c : Choice) (k : ℕ) : F64 :=
  (maxesUpTo p c k c.chosen.length).foldl keepMax (F64.ofBits 0#64)

/-- A feasible choice has no cycle: no class reaches itself through the classes its chosen nodes
read. -/
theorem feasible_acyclic {p : ChoiceProblem} {c : Choice} (h : Feasible p c) (k : ℕ) :
    ¬ Relation.TransGen (Reads p c) k k := by
  have hdesc : ∀ a b, Relation.TransGen (Reads p c) a b → rankAt c b < rankAt c a := by
    intro a b hab
    induction hab with
    | single hr =>
      obtain ⟨m, hm, hd⟩ := hr
      exact ((h.1 _ m hm).2.2.2 _ hd).2
    | tail _ hr ih =>
      obtain ⟨m, hm, hd⟩ := hr
      exact lt_trans ((h.1 _ m hm).2.2.2 _ hd).2 ih
  intro hk
  exact lt_irrefl _ (hdesc k k hk)

/-- A feasible choice takes exactly the classes its chosen nodes reach from the roots: each taken
class is reached (ranks rise along the nodes that ask for it, to a root), and each reached class is
taken (roots taken, every class a chosen node reads taken). So its price is the price of the
extraction from the roots, and of nothing else. -/
theorem feasible_rooted {p : ChoiceProblem} {c : Choice} (h : Feasible p c) (k : ℕ) :
    (chosenAt c k).isSome ↔ ∃ r ∈ p.roots.val, Relation.ReflTransGen (Reads p c) r.val k := by
  constructor
  · have hK : ∀ q, rankAt c q ≤ (c.rank.val.map (·.val)).sum := by
      intro q
      unfold rankAt
      by_cases hq : q < c.rank.val.length
      · rw [getElem!_pos c.rank.val q hq]
        exact List.le_sum_of_mem (List.mem_map_of_mem (List.getElem_mem hq))
      · rw [getElem!_neg c.rank.val q hq]
        exact Nat.zero_le _
    suffices H : ∀ n k, (c.rank.val.map (·.val)).sum - rankAt c k = n → (chosenAt c k).isSome →
        ∃ r ∈ p.roots.val, Relation.ReflTransGen (Reads p c) r.val k from H _ k rfl
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro k hn hk
      rcases h.2.2.1 k hk with ⟨r, hr, hrk⟩ | ⟨q, m, hm, hd⟩
      · exact ⟨r, hr, hrk ▸ .refl⟩
      · have hlt := ((h.1 q m hm).2.2.2 k hd).2
        obtain ⟨r, hr, hrq⟩ := ih _ (by have := hK q; omega) q rfl (by rw [hm]; rfl)
        exact ⟨r, hr, hrq.tail ⟨m, hm, hd⟩⟩
  · rintro ⟨r, hr, hrk⟩
    induction hrk with
    | refl => exact h.2.1 r hr
    | tail _ hd _ =>
      obtain ⟨m, hm, hdm⟩ := hd
      exact ((h.1 _ m hm).2.2.2 _ hdm).1

/-- How the checker lays the problem and the choice out. -/
def Laid (p : ChoiceProblem) (c : Choice) : Prop :=
  c.chosen.length = p.num_classes.val ∧ c.rank.length = p.num_classes.val ∧
  (∀ x ∈ p.node_owner.val, x.val < p.num_classes.val) ∧
  SpansOk (vdims p.child_indptr) p.child_classes.length ∧
  p.child_indptr.length = p.node_owner.length + 1 ∧
  (∀ x ∈ p.child_classes.val, x.val < p.num_classes.val) ∧
  (∀ x ∈ p.roots.val, x.val < p.num_classes.val) ∧
  SpansOk (vdims p.cut_indptr) p.cut_nodes.length ∧
  (∀ x ∈ p.cut_nodes.val, x.val < p.node_owner.length) ∧
  p.sums.length = p.node_owner.length ∧ (∀ r ∈ p.sums.val, r.length = p.sum_width.val) ∧
  p.maxes.length = p.node_owner.length ∧ (∀ r ∈ p.maxes.val, r.length = p.max_width.val)

/-! ## The checker's small functions -/

theorem rows_of_spec (rows : Slice (alloc.vec.Vec F64)) (width : Std.Usize) :
    rows_of rows width ⦃ b => b = true → ∀ r ∈ rows.val, r.length = width.val ⦄ := by
  unfold rows_of
  have hrl : rows.length = rows.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (k : Std.Usize) => k.val ≤ rows.length ∧
    ∀ j < k.val, (rows.val[j]!).length = width.val)
  · unfold rows_of_loop
    apply loop.spec_decr_nat (fun (k : Std.Usize) => rows.length - k.val)
      (fun (k : Std.Usize) => k.val ≤ rows.length ∧
        ∀ j < k.val, (rows.val[j]!).length = width.val)
    · rintro k ⟨hk, hall⟩
      unfold rows_of_loop.body
      by_cases hlt : k.val < rows.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hva : rows.val[k.val]! = v := by rw [getElem!_pos rows.val k.val (by omega), hv]
        by_cases hw : alloc.vec.Vec.len v = width
        · rw [if_pos' hw]
          step as ⟨k1, hk1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          by_cases hjk : j = k.val
          · rw [hjk, hva]
            have := congrArg UScalar.val hw
            rwa [alloc.vec.Vec.len_val] at this
          · exact hall j (by omega)
        · rw [if_neg' hw]
          simp only [WP.spec_ok]
          exact ⟨hk, hall⟩
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨hk, hall⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro k ⟨hk, hall⟩
    simp only [WP.spec_ok, decide_eq_true_iff]
    intro hkl r hr
    rw [usize_eq_iff, Slice.len_val] at hkl
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hr
    have := hall j (by omega)
    rwa [getElem!_pos rows.val j hj] at this

theorem nonneg_spec (xs : Slice F64) :
    nonneg xs ⦃ b => b = true → ∀ x ∈ xs.val, F64.ofBits 0#64 ≤ x ⦄ := by
  unfold nonneg
  have hxl : xs.length = xs.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (k : Std.Usize) => k.val ≤ xs.length ∧
    ∀ j < k.val, F64.ofBits 0#64 ≤ xs.val[j]!)
  · unfold nonneg_loop
    apply loop.spec_decr_nat (fun (k : Std.Usize) => xs.length - k.val)
      (fun (k : Std.Usize) => k.val ≤ xs.length ∧ ∀ j < k.val, F64.ofBits 0#64 ≤ xs.val[j]!)
    · rintro k ⟨hk, hall⟩
      unfold nonneg_loop.body
      by_cases hlt : k.val < xs.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxa : xs.val[k.val]! = x := by rw [getElem!_pos xs.val k.val (by omega), hx]
        by_cases hge : F64.ofBits 0#64 ≤ x
        · rw [if_pos' hge]
          step as ⟨k1, hk1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          by_cases hjk : j = k.val
          · rw [hjk, hxa]; exact hge
          · exact hall j (by omega)
        · rw [if_neg' hge]
          simp only [WP.spec_ok]
          exact ⟨hk, hall⟩
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨hk, hall⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro k ⟨hk, hall⟩
    simp only [WP.spec_ok, decide_eq_true_iff]
    intro hkl x hx
    rw [usize_eq_iff, Slice.len_val] at hkl
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hx
    have := hall j (by omega)
    rwa [getElem!_pos xs.val j hj] at this

/-- A bound every index of a vector meets, from `all_below` over its slice. -/
theorem below_of {v : alloc.vec.Vec Std.Usize} {n : Std.Usize} {b : Bool}
    (hb : b = true → ∀ a ∈ (alloc.vec.Vec.deref v).val, a.val < n.val) (h : b = true) :
    ∀ a ∈ v.val, a.val < n.val := by
  intro a ha
  exact hb h a (by rw [slice_val_deref]; exact ha)

/-- Rows every one of `width` values, from `rows_of` over a vector's slice. -/
theorem rows_of_ok {v : alloc.vec.Vec (alloc.vec.Vec F64)} {w : Std.Usize} {b : Bool}
    (hb : b = true → ∀ r ∈ (alloc.vec.Vec.deref v).val, r.length = w.val) (h : b = true) :
    ∀ r ∈ v.val, r.length = w.val := by
  intro r hr
  exact hb h r (by rw [slice_val_deref]; exact hr)

theorem laid_out_spec (p : ChoiceProblem) (c : Choice) :
    laid_out p c ⦃ b => b = true → Laid p c ⦄ := by
  unfold laid_out
  dsimp only
  by_cases h0 : alloc.vec.Vec.len c.chosen = p.num_classes
  swap
  · rw [if_neg' h0]; simp
  rw [if_pos' h0]
  by_cases h1 : alloc.vec.Vec.len c.rank = p.num_classes
  swap
  · rw [if_neg' h1]; simp
  rw [if_pos' h1]
  have hcl : c.chosen.length = p.num_classes.val := by
    have := congrArg UScalar.val h0; rwa [alloc.vec.Vec.len_val] at this
  have hrl : c.rank.length = p.num_classes.val := by
    have := congrArg UScalar.val h1; rwa [alloc.vec.Vec.len_val] at this
  step with all_below_spec as ⟨b, hb⟩
  by_cases hbt : b = true
  swap
  · rw [if_neg' hbt]; simp
  rw [if_pos' hbt]
  have hown := below_of hb hbt
  step with spans_ok_spec as ⟨b1, hb1⟩
  by_cases hb1t : b1 = true
  swap
  · rw [if_neg' hb1t]; simp
  rw [if_pos' hb1t]
  have hcsp := spans_of_ok hb1 hb1t
  have hcl1 := spans_nonempty hcsp
  step with Usize.sub_spec as ⟨i4, hi4⟩
  by_cases h4 : i4 = alloc.vec.Vec.len p.node_owner
  swap
  · rw [if_neg' h4]; simp
  rw [if_pos' h4]
  have hcil : p.child_indptr.length = p.node_owner.length + 1 := by
    have h1 : i4.val = p.node_owner.length := by rw [h4, alloc.vec.Vec.len_val]
    have h3 := alloc.vec.Vec.len_val p.child_indptr
    clear * - hi4 h1 h3 hcl1
    scalar_tac
  step with all_below_spec as ⟨b2, hb2⟩
  by_cases hb2t : b2 = true
  swap
  · rw [if_neg' hb2t]; simp
  rw [if_pos' hb2t]
  have hkids := below_of hb2 hb2t
  step with all_below_spec as ⟨b3, hb3⟩
  by_cases hb3t : b3 = true
  swap
  · rw [if_neg' hb3t]; simp
  rw [if_pos' hb3t]
  have hroots := below_of hb3 hb3t
  step with spans_ok_spec as ⟨b4, hb4⟩
  by_cases hb4t : b4 = true
  swap
  · rw [if_neg' hb4t]; simp
  rw [if_pos' hb4t]
  have hqsp := spans_of_ok hb4 hb4t
  step with all_below_spec as ⟨b5, hb5⟩
  by_cases hb5t : b5 = true
  swap
  · rw [if_neg' hb5t]; simp
  rw [if_pos' hb5t]
  have hcuts : ∀ a ∈ p.cut_nodes.val, a.val < p.node_owner.length := by
    intro a ha
    have := below_of hb5 hb5t a ha
    rwa [alloc.vec.Vec.len_val] at this
  by_cases h6 : alloc.vec.Vec.len p.sums = alloc.vec.Vec.len p.node_owner
  swap
  · rw [if_neg' h6]; simp
  rw [if_pos' h6]
  have hsl : p.sums.length = p.node_owner.length := by
    have := congrArg UScalar.val h6; rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
  step with rows_of_spec as ⟨b6, hb6⟩
  by_cases hb6t : b6 = true
  swap
  · rw [if_neg' hb6t]; simp
  rw [if_pos' hb6t]
  have hsrows := rows_of_ok hb6 hb6t
  by_cases h7 : alloc.vec.Vec.len p.maxes = alloc.vec.Vec.len p.node_owner
  swap
  · rw [if_neg' h7]; simp
  rw [if_pos' h7]
  have hml : p.maxes.length = p.node_owner.length := by
    have := congrArg UScalar.val h7; rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
  apply WP.spec_mono (rows_of_spec _ _)
  intro b7 hb7 hb7t
  exact ⟨hcl, hrl, hown, hcsp, hcil, hkids, hroots, hqsp, hcuts, hsl, hsrows, hml,
    rows_of_ok hb7 hb7t⟩


/-- An entry of a list within its length is a member. -/
theorem get_mem {α : Type} [Inhabited α] (l : List α) (i : ℕ) (h : i < l.length) : l[i]! ∈ l := by
  rw [getElem!_pos l i h]; exact List.getElem_mem h

/-! ## A taken class's node -/

theorem chosen_fault_loop_spec (p : ChoiceProblem) (c : Choice) (k : Std.Usize)
    (kids : Slice Std.Usize) (hl : Laid p c) (hk : k.val < p.num_classes.val)
    (hkids : ∀ d ∈ kids.val, d.val < p.num_classes.val) :
    chosen_fault_loop c k kids 0#usize ⦃ r => r.1 = c ∧ r.2.val ≤ kids.length ∧
      (∀ j < r.2.val, (chosenAt c (kids.val[j]!).val).isSome ∧
        rankAt c (kids.val[j]!).val < rankAt c k.val) ∧
      (r.2.val < kids.length → ¬ ((chosenAt c (kids.val[r.2.val]!).val).isSome ∧
        rankAt c (kids.val[r.2.val]!).val < rankAt c k.val)) ⦄ := by
  obtain ⟨hcl, hrl, -⟩ := hl
  have hkl : kids.length = kids.val.length := rfl
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  have hrvl : c.rank.length = c.rank.val.length := rfl
  unfold chosen_fault_loop
  apply loop.spec_decr_nat (fun (j : Std.Usize) => kids.length - j.val)
    (fun (j : Std.Usize) => j.val ≤ kids.length ∧ ∀ j' < j.val,
      (chosenAt c (kids.val[j']!).val).isSome ∧ rankAt c (kids.val[j']!).val < rankAt c k.val)
  · rintro j ⟨hj, hall⟩
    unfold chosen_fault_loop.body
    by_cases hlt : j.val < kids.length
    swap
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
      exact ⟨by trivial, hj, hall, fun h => absurd h hlt⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
    step with Slice.index_usize_spec as ⟨d, hd⟩
    have hdk : kids.val[j.val]! = d := by rw [getElem!_pos kids.val j.val (by omega), hd]
    have hdb : d.val < p.num_classes.val := hkids d (by rw [← hdk]; exact get_mem _ _ hlt)
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hoc : (o.map (·.val)) = chosenAt c d.val := by
      unfold chosenAt; rw [getElem!_pos c.chosen.val d.val (by omega), ho]
    by_cases hs : o.isSome = true
    · simp only [hs, ↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨rd, hrd⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨rk, hrk⟩
      have hrdv : rd.val = rankAt c d.val := by
        unfold rankAt; rw [getElem!_pos c.rank.val d.val (by omega), hrd]
      have hrkv : rk.val = rankAt c k.val := by
        unfold rankAt; rw [getElem!_pos c.rank.val k.val (by omega), hrk]
      have hsome : (chosenAt c d.val).isSome := by rw [← hoc]; simpa using hs
      by_cases hr : rd < rk
      · rw [if_pos' hr]
        step as ⟨j1, hj1⟩
        refine ⟨by omega, fun j' hj' => ?_, by omega⟩
        by_cases hjj : j' = j.val
        · rw [hjj, hdk]
          exact ⟨hsome, by rw [← hrdv, ← hrkv]; exact (UScalar.lt_equiv _ _).mp hr⟩
        · exact hall j' (by omega)
      · rw [if_neg' hr, WP.spec_ok]
        refine ⟨by trivial, hj, hall, fun _ h => hr ?_⟩
        rw [hdk] at h
        exact (UScalar.lt_equiv _ _).mpr (by rw [hrdv, hrkv]; exact h.2)
    · simp only [Bool.not_eq_true] at hs
      simp only [hs, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      refine ⟨by trivial, hj, hall, fun _ h => ?_⟩
      rw [hdk, ← hoc] at h
      simp [hs] at h
  · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩

theorem chosen_fault_spec (p : ChoiceProblem) (c : Choice) (k m : Std.Usize) (hl : Laid p c)
    (hk : k.val < p.num_classes.val) :
    chosen_fault p c k m ⦃ o => o = none → NodeOk p c k.val m.val ⦄ := by
  have hl' := hl
  obtain ⟨hcl, hrl, hown, hcsp, hcil, hkidsb, -, -, -, hsl, -, hml, -⟩ := hl'
  unfold chosen_fault
  dsimp only
  by_cases hm : m.val < p.node_owner.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; omega))]
    simp
  rw [if_neg' (fun h => by
    have := (UScalar.le_equiv _ _).mp h; rw [alloc.vec.Vec.len_val] at this; omega)]
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
  by_cases hok : o = k
  swap
  · rw [if_pos' (by simpa using hok)]; simp
  rw [if_neg' (by simp [hok])]
  have howner : (p.node_owner.val[m.val]!).val = k.val := by
    rw [getElem!_pos p.node_owner.val m.val (by omega), ← ho, hok]
  have hsl' : p.sums.length = p.sums.val.length := rfl
  have hml' : p.maxes.length = p.maxes.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨sv, hsv⟩
  step with nonneg_spec as ⟨b, hb⟩
  by_cases hbt : b = true
  swap
  · rw [if_neg' hbt]; simp
  rw [if_pos' hbt]
  step with alloc.vec.Vec.index_usize_spec as ⟨mv, hmv⟩
  step with nonneg_spec as ⟨b1, hb1⟩
  by_cases hb1t : b1 = true
  swap
  · rw [if_neg' hb1t]; simp
  rw [if_pos' hb1t]
  have hpriced : PricedOk p m.val := by
    refine ⟨fun x hx => hb hbt x ?_, fun x hx => hb1 hb1t x ?_⟩
    · rw [slice_val_deref, hsv, ← getElem!_pos p.sums.val m.val (by omega)]; exact hx
    · rw [slice_val_deref, hmv, ← getElem!_pos p.maxes.val m.val (by omega)]; exact hx
  have hipl : p.child_indptr.length = p.child_indptr.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
  step as ⟨m1, hm1⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
  have hk0v : k0.val = (vdims p.child_indptr)[m.val]! := by
    rw [← vdims_get p.child_indptr m.val (by omega),
      getElem!_pos p.child_indptr.val m.val (by omega), hk0]
  have hk1v : k1.val = (vdims p.child_indptr)[m.val + 1]! := by
    rw [← hm1, ← vdims_get p.child_indptr m1.val (by omega),
      getElem!_pos p.child_indptr.val m1.val (by omega), hk1]
  have hcv : (vdims p.child_indptr).length = p.child_indptr.length := by simp [vdims]
  have hk01 : k0.val ≤ k1.val := by rw [hk0v, hk1v]; exact spans_mono hcsp _ (by omega)
  have hk1le : k1.val ≤ p.child_classes.length := by
    rw [hk1v]; exact spans_le_last hcsp _ (by omega)
  step with alloc.vec.Vec.index_Range_spec as ⟨kids, hkids, _⟩
  have hspan : spanOf p.child_indptr p.child_classes.val m.val = kids.val := by
    rw [hkids, spanOf_eq _ _ _ (by omega), hk0v, hk1v]
  have hkb : ∀ d ∈ kids.val, d.val < p.num_classes.val := by
    intro d hd
    exact hkidsb d (by rw [← hspan] at hd; exact List.mem_of_mem_drop (List.mem_of_mem_take hd))
  step with chosen_fault_loop_spec p c k kids hl hk hkb as ⟨c1, j, hc1, hj, hall, hstop⟩
  cases hc1
  by_cases hjl : j = Slice.len kids
  · rw [if_pos' hjl, WP.spec_ok]
    intro _
    have hjv : j.val = kids.length := by rw [hjl, Slice.len_val]
    refine ⟨hm, howner, hpriced, fun d hd => ?_⟩
    unfold kidsOf at hd
    rw [hspan] at hd
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hd
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    have := hall i (by have : kids.length = kids.val.length := rfl; omega)
    rwa [getElem!_pos kids.val i hi] at this
  · rw [if_neg' hjl]
    have hjlt : j.val < kids.length := by
      have : j.val ≠ kids.length := fun h =>
        hjl (scalar_eq_of_val (by rw [Slice.len_val]; exact h))
      omega
    step with Slice.index_usize_spec as ⟨d, hd⟩
    have hdb : d.val < c.chosen.length := by
      rw [hcl]; exact hkb d (by rw [hd]; exact List.getElem_mem _)
    have hcvl : c.chosen.length = c.chosen.val.length := rfl
    step with alloc.vec.Vec.index_usize_spec as ⟨o1, _⟩
    cases o1 <;> simp

/-! ## Cuts -/

theorem takes_spec (p : ChoiceProblem) (c : Choice) (m : Std.Usize) (hl : Laid p c)
    (hm : m.val < p.node_owner.length) :
    takes p c m ⦃ b => b = true ↔ chosenAt c (p.node_owner.val[m.val]!).val = some m.val ⦄ := by
  obtain ⟨hcl, -, hown, -⟩ := hl
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  unfold takes
  step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
  have hov : o = p.node_owner.val[m.val]! := by rw [getElem!_pos p.node_owner.val m.val hm, ho]
  have hob : o.val < p.num_classes.val := hown o (by rw [hov]; exact get_mem _ _ hm)
  step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
  have hxc : x.map (·.val) = chosenAt c (p.node_owner.val[m.val]!).val := by
    unfold chosenAt; rw [← hov, getElem!_pos c.chosen.val o.val (by omega), hx]
  rw [← hxc]
  cases x with
  | none => simp
  | some y =>
    simp only [WP.spec_ok, decide_eq_true_eq, Option.map_some]
    constructor
    · intro h; rw [h]
    · intro h; exact scalar_eq_of_val (Option.some.inj h)

theorem takes_cut_spec (p : ChoiceProblem) (c : Choice) (q : Std.Usize) (hl : Laid p c)
    (hq : q.val + 1 < p.cut_indptr.length) :
    takes_cut p c q ⦃ b => b = false → ∃ m ∈ spanOf p.cut_indptr p.cut_nodes.val q.val,
      chosenAt c (p.node_owner.val[m.val]!).val ≠ some m.val ⦄ := by
  have hl' := hl
  obtain ⟨-, -, -, -, -, -, -, hqsp, hcuts, -⟩ := hl'
  have hipl : p.cut_indptr.length = p.cut_indptr.val.length := rfl
  have hcv : (vdims p.cut_indptr).length = p.cut_indptr.length := by simp [vdims]
  unfold takes_cut
  step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
  step as ⟨q1, hq1⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
  have hk0v : k0.val = (vdims p.cut_indptr)[q.val]! := by
    rw [← vdims_get p.cut_indptr q.val (by omega),
      getElem!_pos p.cut_indptr.val q.val (by omega), hk0]
  have hk1v : k1.val = (vdims p.cut_indptr)[q.val + 1]! := by
    rw [← hq1, ← vdims_get p.cut_indptr q1.val (by omega),
      getElem!_pos p.cut_indptr.val q1.val (by omega), hk1]
  have hk01 : k0.val ≤ k1.val := by rw [hk0v, hk1v]; exact spans_mono hqsp _ (by omega)
  have hk1le : k1.val ≤ p.cut_nodes.length := by
    rw [hk1v]; exact spans_le_last hqsp _ (by omega)
  step with alloc.vec.Vec.index_Range_spec as ⟨nodes, hnodes, _⟩
  have hspan : spanOf p.cut_indptr p.cut_nodes.val q.val = nodes.val := by
    rw [hnodes, spanOf_eq _ _ _ (by omega), hk0v, hk1v]
  have hnb : ∀ m ∈ nodes.val, m.val < p.node_owner.length := by
    intro m hm
    rw [← hspan] at hm
    exact hcuts m (List.mem_of_mem_drop (List.mem_of_mem_take hm))
  have hnl : nodes.length = nodes.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => j.val ≤ nodes.length ∧
    (j.val < nodes.length → chosenAt c (p.node_owner.val[(nodes.val[j.val]!).val]!).val ≠
      some (nodes.val[j.val]!).val))
  · unfold takes_cut_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => nodes.length - j.val)
      (fun (j : Std.Usize) => j.val ≤ nodes.length)
    · intro j hj
      unfold takes_cut_loop.body
      by_cases hlt : j.val < nodes.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨hj, fun h => absurd h hlt⟩
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨m, hm⟩
      have hmn : nodes.val[j.val]! = m := by rw [getElem!_pos nodes.val j.val (by omega), hm]
      have hmb : m.val < p.node_owner.length := hnb m (by rw [← hmn]; exact get_mem _ _ hlt)
      step with takes_spec p c m hl hmb as ⟨b, hb⟩
      by_cases hbt : b = true
      · rw [if_pos' hbt]
        step as ⟨j1, hj1⟩
        exact ⟨by omega, by omega⟩
      · rw [if_neg' hbt, WP.spec_ok]
        refine ⟨hj, fun _ h => ?_⟩
        rw [hmn] at h
        exact hbt (hb.mpr h)
    · simp
  · rintro j ⟨hj, hstop⟩
    simp only [WP.spec_ok, decide_eq_false_iff_not]
    intro hjl
    have hjv : j.val < nodes.length := by
      rcases Nat.lt_or_ge j.val nodes.length with h | h
      · exact h
      · exact absurd (scalar_eq_of_val (by rw [Slice.len_val]; omega)) hjl
    refine ⟨nodes.val[j.val]!, by rw [hspan]; exact get_mem _ _ hjv, hstop hjv⟩

/-! ## Every class, root and cut -/

theorem chosenAt_lt {c : Choice} {k m : ℕ} (h : chosenAt c k = some m) : k < c.chosen.length := by
  by_contra hk
  have hcl : c.chosen.length = c.chosen.val.length := rfl
  unfold chosenAt at h
  rw [getElem!_neg c.chosen.val k (by omega)] at h
  cases h

theorem class_fault_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) :
    class_fault p c ⦃ r => r.1 = none → ∀ k m, chosenAt c k = some m → NodeOk p c k m ⦄ := by
  have hl' := hl
  obtain ⟨hcl, -⟩ := hl'
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  have hcap : c.chosen.val.length ≤ Usize.max := c.chosen.property
  unfold class_fault
  · unfold class_fault_loop
    apply loop.spec_decr_nat
      (fun (st : Option ChoiceFault × Std.Usize) =>
        (if st.1.isNone then 1 else 0) + (p.num_classes.val - st.2.val))
      (fun st => st.2.val ≤ p.num_classes.val ∧ (st.1 = none →
        ∀ k < st.2.val, ∀ m, chosenAt c k = some m → NodeOk p c k m))
    · rintro ⟨fault, k⟩ ⟨hk, hall⟩
      dsimp only at hk hall
      unfold class_fault_loop.body
      cases fault with
      | some f => simp [core.option.Option.is_none]
      | none =>
        have hall := hall rfl
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        by_cases hlt : k.val < p.num_classes.val
        swap
        · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
          intro _ k' m hm
          exact hall k' (by have := chosenAt_lt hm; omega) m hm
        rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
        step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
        have hoc : o.map (·.val) = chosenAt c k.val := by
          unfold chosenAt; rw [getElem!_pos c.chosen.val k.val (by omega), ho]
        cases o with
        | none =>
          simp only
          step as ⟨k1, hk1⟩
          refine ⟨by omega, fun _ k' hk' m hm => ?_, by simp; omega⟩
          by_cases hkk : k' = k.val
          · rw [hkk, ← hoc] at hm; cases hm
          · exact hall k' (by omega) m hm
        | some m =>
          simp only
          step with chosen_fault_spec p c k m hl hlt as ⟨o1, ho1⟩
          cases o1 with
          | none =>
            simp only
            step as ⟨k1, hk1⟩
            refine ⟨by omega, fun _ k' hk' m' hm' => ?_, by simp; omega⟩
            by_cases hkk : k' = k.val
            · rw [hkk, ← hoc] at hm'
              simp only [Option.map_some] at hm'
              cases hm'
              rw [hkk]
              exact ho1 rfl
            · exact hall k' (by omega) m' hm'
          | some f =>
            rw [WP.spec_ok]
            refine ⟨?_, ?_⟩
            all_goals first
              | exact hk
              | simp
    · exact ⟨by simp, fun _ k hk => absurd hk (by simp)⟩

theorem untaken_root_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) :
    untaken_root p c ⦃ r => r.val ≤ p.roots.length ∧
      (∀ r' < r.val, (chosenAt c (p.roots.val[r']!).val).isSome) ∧
      (r.val < p.roots.length → (chosenAt c (p.roots.val[r.val]!).val).isNone) ⦄ := by
  obtain ⟨hcl, -, -, -, -, -, hroots, -⟩ := hl
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  have hrl : p.roots.length = p.roots.val.length := rfl
  unfold untaken_root untaken_root_loop
  apply loop.spec_decr_nat (fun (r : Std.Usize) => p.roots.length - r.val)
    (fun (r : Std.Usize) => r.val ≤ p.roots.length ∧
      ∀ r' < r.val, (chosenAt c (p.roots.val[r']!).val).isSome)
  · rintro r ⟨hr, hall⟩
    unfold untaken_root_loop.body
    by_cases hlt : r.val < p.roots.length
    swap
    · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      exact ⟨hr, hall, fun h => absurd h hlt⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
    have hxr : p.roots.val[r.val]! = x := by rw [getElem!_pos p.roots.val r.val (by omega), hx]
    have hxb : x.val < p.num_classes.val := hroots x (by rw [← hxr]; exact get_mem _ _ hlt)
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hoc : o.map (·.val) = chosenAt c x.val := by
      unfold chosenAt; rw [getElem!_pos c.chosen.val x.val (by omega), ho]
    by_cases hs : o.isSome = true
    · simp only [hs, ↓reduceIte]
      step as ⟨r1, hr1⟩
      refine ⟨by omega, fun r' hr' => ?_, by omega⟩
      by_cases hrr : r' = r.val
      · rw [hrr, hxr, ← hoc]; simpa using hs
      · exact hall r' (by omega)
    · simp only [Bool.not_eq_true] at hs
      simp only [hs, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      refine ⟨hr, hall, fun _ => ?_⟩
      rw [hxr, ← hoc]
      simpa using hs
  · exact ⟨by simp, fun r hr => absurd hr (by simp)⟩

theorem whole_cut_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) :
    whole_cut p c ⦃ q => q.val ≤ p.cut_indptr.length - 1 ∧
      ∀ q' < q.val, ∃ m ∈ spanOf p.cut_indptr p.cut_nodes.val q',
        chosenAt c (p.node_owner.val[m.val]!).val ≠ some m.val ⦄ := by
  have hl' := hl
  obtain ⟨-, -, -, -, -, -, -, hqsp, -⟩ := hl'
  have hq1 := spans_nonempty hqsp
  rw [alloc.vec.Vec.len_val] at hq1
  unfold whole_cut
  dsimp only
  step with Usize.sub_spec as ⟨cuts, hcuts⟩
  have hcv : cuts.val = p.cut_indptr.length - 1 := by
    have h3 := alloc.vec.Vec.len_val p.cut_indptr
    clear * - hcuts h3
    scalar_tac
  unfold whole_cut_loop
  apply loop.spec_decr_nat (fun (q : Std.Usize) => cuts.val - q.val)
    (fun (q : Std.Usize) => q.val ≤ cuts.val ∧ ∀ q' < q.val,
      ∃ m ∈ spanOf p.cut_indptr p.cut_nodes.val q',
        chosenAt c (p.node_owner.val[m.val]!).val ≠ some m.val)
  · rintro q ⟨hq, hall⟩
    unfold whole_cut_loop.body
    by_cases hlt : q.val < cuts.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨by omega, hall⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    step with takes_cut_spec p c q hl (by omega) as ⟨b, hb⟩
    by_cases hbt : b = true
    · rw [if_pos' hbt, WP.spec_ok]
      exact ⟨by omega, hall⟩
    · rw [if_neg' hbt]
      step as ⟨q1, hq1'⟩
      refine ⟨by omega, fun q' hq' => ?_, by omega⟩
      by_cases hqq : q' = q.val
      · rw [hqq]; exact hb (by simpa using hbt)
      · exact hall q' (by omega)
  · exact ⟨by simp, fun q hq => absurd hq (by simp)⟩

/-! ## Every taken class asked for -/

/-- Marking class `i`, itself asked for, keeps every marked class asked for. -/
theorem asked_set {p : ChoiceProblem} {c : Choice} {w : alloc.vec.Vec Bool} {i : Std.Usize}
    (hw : ∀ d, w.val[d]! = true → Asked p c d) (hi : Asked p c i.val) :
    ∀ d, (w.set i true).val[d]! = true → Asked p c d := by
  intro d hd
  rw [alloc.vec.Vec.set_val_eq] at hd
  by_cases hdi : d = i.val
  · rw [hdi]; exact hi
  by_cases hdl : d < w.val.length
  · rw [getElem!_pos _ d (by simpa using hdl), List.getElem_set_ne (Ne.symm hdi)] at hd
    exact hw d (by rw [getElem!_pos _ d hdl]; exact hd)
  · rw [getElem!_neg _ d (by simpa using hdl)] at hd
    exact absurd hd (by decide)

/-- An entry within span `r` is one of the span's. -/
theorem mem_spanOf {α : Type} [Inhabited α] (ip : alloc.vec.Vec Std.Usize) (xs : List α)
    (r j : ℕ) (hlo : ip.val[r]!.val ≤ j) (hhi : j < ip.val[r + 1]!.val) (hj : j < xs.length) :
    xs[j]! ∈ spanOf ip xs r := by
  unfold spanOf
  rw [getElem!_pos xs j hj]
  apply List.mem_iff_getElem.mpr
  refine ⟨j - ip.val[r]!.val, by simp only [List.length_take, List.length_drop]; omega, ?_⟩
  simp only [List.getElem_take, List.getElem_drop, Nat.add_sub_cancel' hlo]

theorem wanted_loop0_spec (p : ChoiceProblem) :
    wanted_loop0 p (alloc.vec.Vec.new Bool) 0#usize ⦃ r => r.1 = p.num_classes ∧
      r.2.1 = p.child_indptr ∧ r.2.2.1 = p.child_classes ∧ r.2.2.2.1 = p.roots ∧
      r.2.2.2.2.length = p.num_classes.val ∧ ∀ x ∈ r.2.2.2.2.val, x = false ⦄ := by
  unfold wanted_loop0
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Bool × Std.Usize) => p.num_classes.val - st.2.val)
    (fun st => st.2.val ≤ p.num_classes.val ∧ st.1.length = st.2.val ∧ ∀ x ∈ st.1.val, x = false)
  · rintro ⟨w, k⟩ ⟨hk, hwl, hw⟩
    dsimp only at hk hwl hw ⊢
    unfold wanted_loop0.body
    by_cases hlt : k.val < p.num_classes.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨rfl, rfl, rfl, rfl, by dsimp only; omega, hw⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    have hpush : w.val.length < Usize.max := by
      have h1 : w.length = w.val.length := rfl
      clear * - hlt hwl h1
      scalar_tac
    step with alloc.vec.Vec.push_spec as ⟨w1, hw1⟩
    step as ⟨k1, hk1⟩
    refine ⟨by omega, ?_, ?_, by omega⟩
    · show w1.val.length = k1.val
      rw [hw1, List.length_append, List.length_singleton]
      have : w.length = w.val.length := rfl
      omega
    · intro x hx
      rw [hw1, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | hx
      · exact hw x hx
      · exact hx
  · exact ⟨by simp, by simp, by simp⟩

theorem wanted_loop1_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (w : alloc.vec.Vec Bool) (hwl : w.length = p.num_classes.val)
    (hw : ∀ d, w.val[d]! = true → Asked p c d) :
    wanted_loop1 p.roots w 0#usize ⦃ w' => w'.length = p.num_classes.val ∧
      ∀ d, w'.val[d]! = true → Asked p c d ⦄ := by
  obtain ⟨-, -, -, -, -, -, hroots, -⟩ := hl
  have hrl : p.roots.length = p.roots.val.length := rfl
  unfold wanted_loop1
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Bool × Std.Usize) => p.roots.length - st.2.val)
    (fun st => st.2.val ≤ p.roots.length ∧ st.1.length = p.num_classes.val ∧
      ∀ d, st.1.val[d]! = true → Asked p c d)
  · rintro ⟨w, r⟩ ⟨hr, hwl, hw⟩
    dsimp only at hr hwl hw ⊢
    unfold wanted_loop1.body
    by_cases hlt : r.val < p.roots.length
    swap
    · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      exact ⟨hwl, hw⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
    have hxm : x ∈ p.roots.val := by rw [hx]; exact List.getElem_mem _
    have hxb : x.val < w.length := by rw [hwl]; exact hroots x hxm
    step with alloc.vec.Vec.index_mut_usize_spec w x hxb as ⟨_y, back, _hy, hback⟩
    step as ⟨r1, hr1⟩
    refine ⟨by omega, ?_, ?_, by omega⟩
    · show (back true).length = p.num_classes.val
      rw [hback]; simp only [alloc.vec.Vec.set_length]; exact hwl
    · rw [hback]
      exact asked_set hw (Or.inl ⟨x, hxm, rfl⟩)
  · exact ⟨by simp, hwl, hw⟩

theorem wanted_loop2_loop0_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (k m : Std.Usize) (hm : m.val < p.node_owner.length) (hkm : chosenAt c k.val = some m.val)
    (w : alloc.vec.Vec Bool) (hwl : w.length = p.num_classes.val)
    (hw : ∀ d, w.val[d]! = true → Asked p c d) (j : Std.Usize)
    (hj : (p.child_indptr.val[m.val]!).val ≤ j.val) :
    wanted_loop2_loop0 p.child_indptr p.child_classes w m j ⦃ w' =>
      w'.length = p.num_classes.val ∧ ∀ d, w'.val[d]! = true → Asked p c d ⦄ := by
  obtain ⟨-, -, -, hcsp, hcil, hkids, -⟩ := hl
  have hipl : p.child_indptr.length = p.child_indptr.val.length := rfl
  have hccl : p.child_classes.length = p.child_classes.val.length := rfl
  have hm1 : m.val + 1 < p.child_indptr.length := by omega
  have hhi : (p.child_indptr.val[m.val + 1]!).val ≤ p.child_classes.length := by
    have := spans_le_last hcsp (m.val + 1) (by simp [vdims]; omega)
    rwa [getElem!_map_val (by omega)] at this
  unfold wanted_loop2_loop0
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Bool × Std.Usize) => (p.child_indptr.val[m.val + 1]!).val - st.2.val)
    (fun st => (p.child_indptr.val[m.val]!).val ≤ st.2.val ∧ st.1.length = p.num_classes.val ∧
      ∀ d, st.1.val[d]! = true → Asked p c d)
  · rintro ⟨w, j⟩ ⟨hj, hwl, hw⟩
    dsimp only at hj hwl hw ⊢
    unfold wanted_loop2_loop0.body
    step as ⟨i, hi⟩
    step with alloc.vec.Vec.index_usize_spec p.child_indptr i (by omega) as ⟨hiv, hhiv⟩
    have hhiv' : hiv.val = (p.child_indptr.val[m.val + 1]!).val := by
      rw [getElem!_pos p.child_indptr.val (m.val + 1) (by omega), hhiv]
      simp only [hi]
    by_cases hlt : j.val < hiv.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨hwl, hw⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec p.child_classes j (by omega) as ⟨d, hd⟩
    have hdm' : d ∈ spanOf p.child_indptr p.child_classes.val m.val := by
      have := mem_spanOf p.child_indptr p.child_classes.val m.val j.val hj (by omega) (by omega)
      rwa [getElem!_pos p.child_classes.val j.val (by omega), ← hd] at this
    have hdm := hdm'
    have hdb : d.val < w.length := by
      unfold spanOf at hdm
      rw [hwl]; exact hkids d (List.mem_of_mem_drop (List.mem_of_mem_take hdm))
    step with alloc.vec.Vec.index_mut_usize_spec w d hdb as ⟨_y, back, _hy, hback⟩
    step as ⟨j1, hj1⟩
    refine ⟨by omega, ?_, ?_, by omega⟩
    · show (back true).length = p.num_classes.val
      rw [hback]; simp only [alloc.vec.Vec.set_length]; exact hwl
    · rw [hback]
      exact asked_set hw (Or.inr ⟨k.val, m.val, hkm, List.mem_map_of_mem hdm'⟩)
  · exact ⟨hj, hwl, hw⟩

theorem wanted_loop2_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length)
    (w : alloc.vec.Vec Bool) (hwl : w.length = p.num_classes.val)
    (hw : ∀ d, w.val[d]! = true → Asked p c d) :
    wanted_loop2 p.num_classes p.child_indptr p.child_classes c w 0#usize ⦃ w' =>
      w'.length = p.num_classes.val ∧ ∀ d, w'.val[d]! = true → Asked p c d ⦄ := by
  have hl' := hl
  obtain ⟨hcl, -, -, -, hcil, -⟩ := hl'
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  have hipl : p.child_indptr.length = p.child_indptr.val.length := rfl
  unfold wanted_loop2
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Bool × Std.Usize) => p.num_classes.val - st.2.val)
    (fun st => st.2.val ≤ p.num_classes.val ∧ st.1.length = p.num_classes.val ∧
      ∀ d, st.1.val[d]! = true → Asked p c d)
  · rintro ⟨w, k⟩ ⟨hk, hwl, hw⟩
    dsimp only at hk hwl hw ⊢
    unfold wanted_loop2.body
    by_cases hlt : k.val < p.num_classes.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨hwl, hw⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hoc : o.map (·.val) = chosenAt c k.val := by
      unfold chosenAt; rw [getElem!_pos c.chosen.val k.val (by omega), ho]
    cases o with
    | none =>
      simp only
      step as ⟨k1, hk1⟩
      exact ⟨by omega, hwl, hw, by omega⟩
    | some m =>
      simp only
      have hkm : chosenAt c k.val = some m.val := by rw [← hoc]; rfl
      have hm := hch k.val m.val hkm
      step with alloc.vec.Vec.index_usize_spec p.child_indptr m (by omega) as ⟨j, hj⟩
      step with wanted_loop2_loop0_spec p c hl k m hm hkm w hwl hw j
        (le_of_eq (by rw [hj, getElem!_pos p.child_indptr.val m.val (by omega)]))
        as ⟨w1, hw1l, hw1⟩
      step as ⟨k1, hk1⟩
      exact ⟨by omega, hw1l, hw1, by omega⟩
  · exact ⟨by simp, hwl, hw⟩

/-- `wanted(p, c)`: every class it marks is asked for, one mark per class. -/
theorem wanted_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length) :
    wanted p c ⦃ w => w.length = p.num_classes.val ∧ ∀ d, w.val[d]! = true → Asked p c d ⦄ := by
  unfold validate.choice.wanted
  step with wanted_loop0_spec p as ⟨i, v, v1, v2, w, hi, hv, hv1, hv2, hwl, hw⟩
  subst hi hv hv1 hv2
  have hw0 : ∀ d, w.val[d]! = true → Asked p c d := by
    intro d hd
    by_cases hdl : d < w.val.length
    · rw [getElem!_pos _ d hdl, hw _ (List.getElem_mem hdl)] at hd; cases hd
    · rw [getElem!_neg _ d hdl] at hd; exact absurd hd (by decide)
  step with wanted_loop1_spec p c hl w hwl hw0 as ⟨w1, hw1l, hw1⟩
  exact wanted_loop2_spec p c hl hch w1 hw1l hw1

/-- `unwanted(p, c)`: the classes before it are not taken or asked for; it is the first class taken
unasked, or the class count. -/
theorem unwanted_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length) :
    unwanted p c ⦃ u => u.val ≤ p.num_classes.val ∧
      ∀ k < u.val, (chosenAt c k).isSome → Asked p c k ⦄ := by
  have hl' := hl
  obtain ⟨hcl, -⟩ := hl'
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  unfold unwanted
  step with wanted_spec p c hl hch as ⟨w, hwl, hw⟩
  unfold unwanted_loop
  apply loop.spec_decr_nat (fun (k : Std.Usize) => p.num_classes.val - k.val)
    (fun (k : Std.Usize) => k.val ≤ p.num_classes.val ∧
      ∀ k' < k.val, (chosenAt c k').isSome → Asked p c k')
  · rintro k ⟨hk, hall⟩
    unfold unwanted_loop.body
    by_cases hlt : k.val < p.num_classes.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨hk, hall⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hoc : o.map (·.val) = chosenAt c k.val := by
      unfold chosenAt; rw [getElem!_pos c.chosen.val k.val (by omega), ho]
    have hstep : ∀ (hk' : (chosenAt c k.val).isSome → Asked p c k.val),
        ∀ k' < k.val + 1, (chosenAt c k').isSome → Asked p c k' := by
      intro hk' k' hk'' hs
      by_cases hkk : k' = k.val
      · rw [hkk] at hs ⊢; exact hk' hs
      · exact hall k' (by omega) hs
    cases o with
    | none =>
      simp only [Option.isNone_none, ↓reduceIte]
      step as ⟨k1, hk1⟩
      refine ⟨by omega, fun k' hk' => hstep (fun hs => ?_) k' (by omega), by omega⟩
      rw [← hoc] at hs; simp at hs
    | some m =>
      simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
      have hwvl : w.length = w.val.length := rfl
      step with alloc.vec.Vec.index_usize_spec w k (by omega) as ⟨b, hb⟩
      by_cases hbt : b = true
      · rw [if_pos' hbt]
        step as ⟨k1, hk1⟩
        refine ⟨by omega, fun k' hk' => hstep (fun _ => hw k.val ?_) k' (by omega), by omega⟩
        rw [getElem!_pos w.val k.val (by omega), ← hb]; exact hbt
      · rw [if_neg' hbt, WP.spec_ok]
        exact ⟨hk, hall⟩
  · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩

/-! ## The price -/

theorem chosenUpTo_succ (c : Choice) (i : ℕ) (hi : i < c.chosen.val.length) :
    chosenUpTo c (i + 1) = chosenUpTo c i ++ ((c.chosen.val[i]!).map (·.val)).toList := by
  unfold chosenUpTo
  rw [List.take_add_one, List.filterMap_append, List.getElem?_eq_getElem hi,
    getElem!_pos c.chosen.val i hi]
  cases c.chosen.val[i] <;> simp

theorem sumsUpTo_succ (p : ChoiceProblem) (c : Choice) (k i : ℕ) (hi : i < c.chosen.val.length) :
    sumsUpTo p c k (i + 1) = sumsUpTo p c k i ++
      (((c.chosen.val[i]!).map (·.val)).toList.map fun m => (p.sums.val[m]!).val[k]!) := by
  unfold sumsUpTo
  rw [chosenUpTo_succ c i hi, List.map_append]

theorem maxesUpTo_succ (p : ChoiceProblem) (c : Choice) (k i : ℕ)
    (hi : i < c.chosen.val.length) :
    maxesUpTo p c k (i + 1) = maxesUpTo p c k i ++
      (((c.chosen.val[i]!).map (·.val)).toList.map fun m => (p.maxes.val[m]!).val[k]!) := by
  unfold maxesUpTo
  rw [chosenUpTo_succ c i hi, List.map_append]

theorem chosenUpTo_length (c : Choice) (i : ℕ) : (chosenUpTo c i).length ≤ i := by
  unfold chosenUpTo
  exact le_trans (List.length_filterMap_le _ _) (List.length_take_le _ _)

theorem summed_spec (p : ChoiceProblem) (c : Choice) (k : Std.Usize) (hl : Laid p c)
    (hk : k.val < p.sum_width.val)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length) :
    summed p c k ⦃ v => v = sumOf p c k.val ⦄ := by
  obtain ⟨-, -, -, -, -, -, -, -, -, hsl, hsrows, -⟩ := hl
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  have hcap : c.chosen.val.length ≤ Usize.max := c.chosen.property
  have hsl' : p.sums.length = p.sums.val.length := rfl
  unfold summed
  step with exact_new_spec as ⟨s0, h0, hz⟩
  apply WP.spec_bind (Pₘ := fun (acc : rime_facts.exact.ExactSum) =>
    (limbsVal acc.limbs.val : ℤ) = finiteCount (sumsUpTo p c k.val c.chosen.length) % limbsMod ∧
    acc.non_finite = nonFinite (IEEEFloat.zero false) (sumsUpTo p c k.val c.chosen.length))
  · unfold summed_loop
    apply loop.spec_decr_nat
      (fun (st : ChoiceProblem × rime_facts.exact.ExactSum × Std.Usize) =>
        c.chosen.length - st.2.2.val)
      (fun st => st.1 = p ∧ st.2.2.val ≤ c.chosen.length ∧
        (limbsVal st.2.1.limbs.val : ℤ) = finiteCount (sumsUpTo p c k.val st.2.2.val) % limbsMod ∧
        st.2.1.non_finite = nonFinite (IEEEFloat.zero false) (sumsUpTo p c k.val st.2.2.val))
    · rintro ⟨p1, acc, i⟩ ⟨hp1, hi, hlimbs, hnf⟩
      dsimp only at hp1 hi hlimbs hnf
      subst p1
      unfold summed_loop.body
      dsimp only
      by_cases hlt : i.val < c.chosen.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        have hie : i.val = c.chosen.length := by omega
        rw [hie] at hlimbs hnf
        exact ⟨hlimbs, hnf⟩
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
      have hoi : c.chosen.val[i.val]! = o := by rw [getElem!_pos c.chosen.val i.val (by omega), ho]
      have hsucc := sumsUpTo_succ p c k.val i.val (by omega)
      rw [hoi] at hsucc
      cases o with
      | none =>
        step as ⟨i2, hi2⟩
        simp only [Option.map_none, Option.toList_none, List.map_nil, List.append_nil] at hsucc
        refine ⟨by omega, ?_, ?_, by omega⟩
        · rw [hi2, hsucc]; exact hlimbs
        · rw [hi2, hsucc]; exact hnf
      | some m =>
        have hm : m.val < p.node_owner.length :=
          hch i.val m.val (by unfold chosenAt; rw [hoi]; rfl)
        simp only
        step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
        have hrowl : row.length = p.sum_width.val :=
          hsrows row (by rw [hrow]; exact List.getElem_mem _)
        have hrl : row.length = row.val.length := rfl
        step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
        have hxv : (p.sums.val[m.val]!).val[k.val]! = x := by
          rw [getElem!_pos p.sums.val m.val (by omega), ← hrow,
            getElem!_pos row.val k.val (by omega), hx]
        simp only [Option.map_some, Option.toList_some, List.map_cons, List.map_nil, hxv]
          at hsucc
        step with exact_add_spec acc x as ⟨acc2, hadd⟩
        step as ⟨i2, hi2⟩
        refine ⟨by omega, ?_, ?_, by omega⟩
        · rw [hi2, hsucc, finiteCount_append]
          by_cases hf : x.isFinite = true
          · rw [if_pos' hf] at hadd
            rw [hadd.2, hlimbs, Int.emod_add_emod]
            simp [finiteCount, hf]
          · rw [if_neg' hf] at hadd
            rw [hadd.1, hlimbs]
            simp [finiteCount, hf]
        · rw [hi2, hsucc, nonFinite_append]
          by_cases hf : x.isFinite = true
          · rw [if_pos' hf] at hadd
            rw [hadd.1, hnf]
            simp [nonFinite, hf]
          · rw [if_neg' hf] at hadd
            rw [hadd.2, hnf]
            simp [nonFinite, hf]
    · refine ⟨rfl, by simp, ?_, ?_⟩
      · simp [sumsUpTo, chosenUpTo, finiteCount, h0]
      · simp [sumsUpTo, chosenUpTo, nonFinite, hz]
  · intro acc ⟨hlimbs, hnf⟩
    have hn : (sumsUpTo p c k.val c.chosen.length).length < 2 ^ 77 := by
      have h1 : (sumsUpTo p c k.val c.chosen.length).length ≤ c.chosen.length := by
        unfold sumsUpTo; rw [List.length_map]; exact chosenUpTo_length c _
      have h2 : Usize.max < 2 ^ 77 := by rcases Usize.bounds_eq with e | e <;> scalar_tac
      omega
    exact exact_finish_of acc _ hn hlimbs hnf

theorem largest_spec (p : ChoiceProblem) (c : Choice) (k : Std.Usize) (hl : Laid p c)
    (hk : k.val < p.max_width.val)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length) :
    largest p c k ⦃ v => v = maxOf p c k.val ⦄ := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, hml, hmrows⟩ := hl
  have hcvl : c.chosen.length = c.chosen.val.length := rfl
  have hcap : c.chosen.val.length ≤ Usize.max := c.chosen.property
  have hml' : p.maxes.length = p.maxes.val.length := rfl
  unfold largest largest_loop
  apply loop.spec_decr_nat
    (fun (st : ChoiceProblem × F64 × Std.Usize) => c.chosen.length - st.2.2.val)
    (fun st => st.1 = p ∧ st.2.2.val ≤ c.chosen.length ∧
      st.2.1 = (maxesUpTo p c k.val st.2.2.val).foldl keepMax (F64.ofBits 0#64))
  · rintro ⟨p1, best, i⟩ ⟨hp1, hi, hbest⟩
    dsimp only at hp1 hi hbest
    subst p1
    unfold largest_loop.body
    dsimp only
    by_cases hlt : i.val < c.chosen.length
    swap
    · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hie : i.val = c.chosen.length := by omega
      rw [hbest, hie]
      rfl
    rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hoi : c.chosen.val[i.val]! = o := by rw [getElem!_pos c.chosen.val i.val (by omega), ho]
    have hsucc := maxesUpTo_succ p c k.val i.val (by omega)
    rw [hoi] at hsucc
    cases o with
    | none =>
      step as ⟨i2, hi2⟩
      simp only [Option.map_none, Option.toList_none, List.map_nil, List.append_nil] at hsucc
      refine ⟨by omega, ?_, by omega⟩
      rw [hi2, hsucc]; exact hbest
    | some m =>
      have hm : m.val < p.node_owner.length :=
        hch i.val m.val (by unfold chosenAt; rw [hoi]; rfl)
      simp only
      step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
      have hrowl : row.length = p.max_width.val :=
        hmrows row (by rw [hrow]; exact List.getElem_mem _)
      have hrl : row.length = row.val.length := rfl
      step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
      have hxv : (p.maxes.val[m.val]!).val[k.val]! = x := by
        rw [getElem!_pos p.maxes.val m.val (by omega), ← hrow,
          getElem!_pos row.val k.val (by omega), hx]
      simp only [Option.map_some, Option.toList_some, List.map_cons, List.map_nil, hxv]
        at hsucc
      apply WP.spec_bind (Pₘ := fun (b : F64) => b = keepMax best x)
      · by_cases hgt : best < x
        · rw [if_pos' hgt, WP.spec_ok, keepMax, if_pos' hgt]
        · rw [if_neg' hgt, WP.spec_ok, keepMax, if_neg' hgt]
      intro b hb
      step as ⟨i2, hi2⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hi2, hsucc, List.foldl_append, ← hbest, hb]
      rfl
  · exact ⟨rfl, by simp, by simp [maxesUpTo, chosenUpTo]⟩

theorem sums_of_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length) :
    sums_of p c ⦃ v => v.length = p.sum_width.val ∧
      ∀ k < p.sum_width.val, v.val[k]! = sumOf p c k ⦄ := by
  unfold sums_of sums_of_loop
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec F64 × Std.Usize) => p.sum_width.val - st.2.val)
    (fun st => st.2.val ≤ p.sum_width.val ∧ st.1.length = st.2.val ∧
      ∀ j < st.2.val, st.1.val[j]! = sumOf p c j)
  · rintro ⟨v, k⟩ ⟨hk, hvl, hall⟩
    dsimp only at hk hvl hall
    unfold sums_of_loop.body
    dsimp only
    by_cases hlt : k.val < p.sum_width.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨by omega, fun j hj => hall j (by omega)⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    step with summed_spec p c k hl hlt hch as ⟨x, hx⟩
    have hvl' : v.val.length = k.val := hvl
    have hpush : v.val.length < Usize.max := by
      have : p.sum_width.val ≤ Usize.max := by scalar_tac
      omega
    step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
    step as ⟨k1, hk1⟩
    refine ⟨by omega, ?_, fun j hj => ?_, by omega⟩
    · show v1.val.length = k1.val
      rw [hv1, List.length_append, hvl']; simp; omega
    · show v1.val[j]! = sumOf p c j
      rw [hv1]
      by_cases hjk : j = k.val
      · rw [hjk, List.getElem!_append_right _ _ _ (by omega), hvl', Nat.sub_self,
          List.getElem!_cons_zero, hx]
      · rw [List.getElem!_append_left _ _ _ (by omega)]
        exact hall j (by omega)
  · exact ⟨by simp, by simp, fun j hj => absurd hj (by simp)⟩

theorem maxes_of_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length) :
    maxes_of p c ⦃ v => v.length = p.max_width.val ∧
      ∀ k < p.max_width.val, v.val[k]! = maxOf p c k ⦄ := by
  unfold maxes_of maxes_of_loop
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec F64 × Std.Usize) => p.max_width.val - st.2.val)
    (fun st => st.2.val ≤ p.max_width.val ∧ st.1.length = st.2.val ∧
      ∀ j < st.2.val, st.1.val[j]! = maxOf p c j)
  · rintro ⟨v, k⟩ ⟨hk, hvl, hall⟩
    dsimp only at hk hvl hall
    unfold maxes_of_loop.body
    dsimp only
    by_cases hlt : k.val < p.max_width.val
    swap
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      exact ⟨by omega, fun j hj => hall j (by omega)⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
    step with largest_spec p c k hl hlt hch as ⟨x, hx⟩
    have hvl' : v.val.length = k.val := hvl
    have hpush : v.val.length < Usize.max := by
      have : p.max_width.val ≤ Usize.max := by scalar_tac
      omega
    step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
    step as ⟨k1, hk1⟩
    refine ⟨by omega, ?_, fun j hj => ?_, by omega⟩
    · show v1.val.length = k1.val
      rw [hv1, List.length_append, hvl']; simp; omega
    · show v1.val[j]! = maxOf p c j
      rw [hv1]
      by_cases hjk : j = k.val
      · rw [hjk, List.getElem!_append_right _ _ _ (by omega), hvl', Nat.sub_self,
          List.getElem!_cons_zero, hx]
      · rw [List.getElem!_append_left _ _ _ (by omega)]
        exact hall j (by omega)
  · exact ⟨by simp, by simp, fun j hj => absurd hj (by simp)⟩

/-! ## The checker -/

/-- A choice the checker accepts is laid out over its problem and feasible (so it takes exactly the
classes reached from the roots, `feasible_rooted`), and its price is the exact one: each sum the
exact sum over the chosen nodes rounded once, each max the largest of `+0` and theirs. -/
theorem check_choice_sound (p : ChoiceProblem) (c : Choice) :
    check_choice p c ⦃ r => ∀ price, r = .Ok price → Laid p c ∧ Feasible p c ∧
      price.sums.length = p.sum_width.val ∧ price.maxes.length = p.max_width.val ∧
      (∀ k < p.sum_width.val, price.sums.val[k]! = sumOf p c k) ∧
      ∀ k < p.max_width.val, price.maxes.val[k]! = maxOf p c k ⦄ := by
  unfold check_choice
  step with laid_out_spec as ⟨b, hb⟩
  by_cases hbt : b = true
  swap
  · rw [if_neg' hbt]; simp
  rw [if_pos' hbt]
  have hl := hb hbt
  have hl' := hl
  obtain ⟨hcl, -, -, -, -, -, hroots, -⟩ := hl'
  step with class_fault_spec p c hl as ⟨o, k0, ho⟩
  cases o with
  | some f => simp
  | none =>
    have hnodes := ho rfl
    simp only
    step with untaken_root_spec p c hl as ⟨r, hr, hrall, _⟩
    by_cases hrl : r.val < p.roots.length
    · rw [if_pos' ((vlt_len_iff _ _).mpr hrl)]
      step with alloc.vec.Vec.index_usize_spec as ⟨x, _⟩
      simp
    rw [if_neg' (fun h => hrl ((vlt_len_iff _ _).mp h))]
    have hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length :=
      fun i m h => (hnodes i m h).1
    step with unwanted_spec p c hl hch as ⟨u, hu, huall⟩
    by_cases hul : u.val < p.num_classes.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hul)]; simp
    rw [if_neg' (fun h => hul ((UScalar.lt_equiv _ _).mp h))]
    have hasked : ∀ k, (chosenAt c k).isSome → Asked p c k := by
      intro k hk
      obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hk
      have := chosenAt_lt hm
      exact huall k (by omega) hk
    step with whole_cut_spec p c hl as ⟨q, hq, hqall⟩
    have hq1 := spans_nonempty hl.2.2.2.2.2.2.2.1
    rw [alloc.vec.Vec.len_val] at hq1
    step with Usize.sub_spec as ⟨cuts, hcuts⟩
    have hcv : cuts.val = p.cut_indptr.length - 1 := by
      have h3 := alloc.vec.Vec.len_val p.cut_indptr
      clear * - hcuts h3
      scalar_tac
    by_cases hql : q.val < cuts.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hql)]; simp
    rw [if_neg' (fun h => hql ((UScalar.lt_equiv _ _).mp h))]
    step with sums_of_spec p c hl hch as ⟨sums, hsl, hsums⟩
    step with maxes_of_spec p c hl hch as ⟨maxes, hml, hmaxes⟩
    intro price hprice
    cases hprice
    refine ⟨hl, ⟨hnodes, fun x hx => ?_, hasked, fun q' hq' => ?_⟩, hsl, hml, hsums, hmaxes⟩
    · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
      have := hrall i (by have : p.roots.length = p.roots.val.length := rfl; omega)
      rwa [getElem!_pos p.roots.val i hi] at this
    · exact hqall q' (by omega)

end Rime.Algebra
