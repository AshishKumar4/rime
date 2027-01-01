import Rime.Graph.Check
import Rime.Graph.Ranks

/-!
# What `rime_graph::ranks::agree` checks of each rank alone

`scheduleOf` is the schedule of a rank in the model of `Rime.Graph.Ranks`. `loops_of_spec`: where `loops_of` accepts
a rank, its groups make sense, and it has found the loop of every event, nested as the model asks (`Through.nested`).
-/

namespace Rime.Graph.Ranks

open Aeneas Aeneas.Std Result rime_graph
open Rime.Canon Rime.Algebra

/-! ## The schedules, as the model has them -/

/-- All that tells one collective from another. `gets` is whom each of the group gets from, of a permutation. -/
structure What where
  kind : rime_graph.ranks.Kind
  gets : List ℕ
  group : ℕ
  ranks : List ℕ
  element : ℕ
  count : ℕ
  joined : Bool

/-- An all-reduce leaves the same words on all its ranks. -/
def AllReduces (d : What) : Prop := ∃ r, d.kind = .AllReduce r

def turnsOf : rime_graph.ranks.Turns → Turns
  | .Count n => .count n.val
  | .If first => .if_ first.val
  | .Case first arm => .case_ first.val arm.val
  | .DynamicCount limit => .dynamicCount limit.val
  | .DynamicWhile limit first again => .dynamicWhile limit.val first.val again.val
  | .While first again => .while_ first.val again.val

/-- The name and the ranks of a rank's `g`th group. -/
def groupOf (s : rime_graph.ranks.Schedule) (g : ℕ) : ℕ × List ℕ :=
  match s.groups.val[g]? with
  | some g => (g.name.val, g.ranks.val.map (·.val))
  | none => (0, [])

/-- The kind of a collective and, of a permutation, whom each gets from: its number is the rank's own. -/
def kindOf (s : rime_graph.ranks.Schedule) : rime_graph.ranks.Kind → rime_graph.ranks.Kind × List ℕ
  | .Permute p => (.Permute 0#usize, (s.permutations.val[p.val]?.map fun v => v.val.map (·.val)).getD [])
  | k => (k, [])

def whatOf (s : rime_graph.ranks.Schedule) (c : rime_graph.ranks.Collective) : What :=
  ⟨(kindOf s c.kind).1, (kindOf s c.kind).2, (groupOf s c.group.val).1, (groupOf s c.group.val).2,
    c.element.val, c.count.val, c.joined⟩

def eventOf (s : rime_graph.ranks.Schedule) : rime_graph.ranks.Event → Event What
  | .Collective c => .collective (whatOf s c)
  | .Begin t => .start (turnsOf t)
  | .End => .stop

def eventsOf (s : rime_graph.ranks.Schedule) : List (Event What) := s.events.val.map (eventOf s)

/-- The schedule of rank `r`. -/
def scheduleOf (S : List rime_graph.ranks.Schedule) (r : ℕ) : List (Event What) :=
  (S[r]?.map eventsOf).getD []

theorem scheduleOf_eq {S : List rime_graph.ranks.Schedule} {r : ℕ} (h : r < S.length) :
    scheduleOf S r = eventsOf S[r] := by
  rw [scheduleOf, List.getElem?_eq_getElem h]
  rfl

theorem eventsOf_length (s : rime_graph.ranks.Schedule) : (eventsOf s).length = s.events.val.length :=
  List.length_map _

theorem eventsOf_get (s : rime_graph.ranks.Schedule) (e : ℕ) :
    (eventsOf s)[e]? = s.events.val[e]?.map (eventOf s) := List.getElem?_map

theorem eventsOf_at {s : rime_graph.ranks.Schedule} {e : ℕ} (h : e < s.events.val.length) :
    (eventsOf s)[e]? = some (eventOf s s.events.val[e]) := by
  rw [eventsOf_get, List.getElem?_eq_getElem h]
  rfl

/-! ## Lists -/

theorem set_get {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (v : α) (hi : i < l.length) :
    (l.set i v)[j]! = if j = i then v else l[j]! := by
  by_cases hj : j < l.length
  · rw [getElem!_pos (l.set i v) j (by rw [List.length_set]; exact hj), getElem!_pos l j hj,
      List.getElem_set]
    by_cases h : i = j
    · rw [if_pos' h, if_pos' h.symm]
    · rw [if_neg' h, if_neg' (fun h1 => h h1.symm)]
  · have h : j ≠ i := by omega
    rw [getElem!_neg (l.set i v) j (by rw [List.length_set]; exact hj), getElem!_neg l j hj, if_neg' h]

/-- The numbers `f` below `n`, added up. -/
def total (f : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => total f n + f n

theorem total_le {f g : ℕ → ℕ} : ∀ n : ℕ, (∀ r < n, f r ≤ g r) → total f n ≤ total g n
  | 0, _ => le_refl _
  | n + 1, h => Nat.add_le_add (total_le n fun r hr => h r (Nat.lt_succ_of_lt hr)) (h n (Nat.lt_succ_self n))

theorem total_lt {f g : ℕ → ℕ} : ∀ n : ℕ, (∀ r < n, f r ≤ g r) → (∃ r < n, f r < g r) →
    total f n < total g n
  | 0, _, ⟨_, h, _⟩ => absurd h (Nat.not_lt_zero _)
  | n + 1, h, ⟨r, hr, hlt⟩ => by
    have h1 := total_le n fun r hr => h r (Nat.lt_succ_of_lt hr)
    have h2 := h n (Nat.lt_succ_self n)
    show total f n + f n < total g n + g n
    rcases Nat.lt_succ_iff_lt_or_eq.mp hr with h3 | rfl
    · have h4 := total_lt n (fun r hr => h r (Nat.lt_succ_of_lt hr)) ⟨r, h3, hlt⟩
      omega
    · omega

/-- The entry `r` of a vector of numbers, 0 where there is none. -/
def entry (v : alloc.vec.Vec Std.Usize) (r : ℕ) : ℕ := (v.val[r]?.map (·.val)).getD 0

theorem entry_eq {v : alloc.vec.Vec Std.Usize} {r : ℕ} (h : r < v.val.length) :
    entry v r = v.val[r].val := by
  rw [entry, List.getElem?_eq_getElem h]
  rfl

theorem entry_out {v : alloc.vec.Vec Std.Usize} {r : ℕ} (h : v.val.length ≤ r) : entry v r = 0 := by
  rw [entry, List.getElem?_eq_none h]
  rfl

/-- The entry `e` of row `r`. -/
def cell (v : alloc.vec.Vec (alloc.vec.Vec Std.Usize)) (r e : ℕ) : ℕ :=
  (v.val[r]?.map fun row => entry row e).getD 0

theorem cell_eq {v : alloc.vec.Vec (alloc.vec.Vec Std.Usize)} {r : ℕ} (h : r < v.val.length) (e : ℕ) :
    cell v r e = entry v.val[r] e := by
  rw [cell, List.getElem?_eq_getElem h]
  rfl

/-- As `Goes`, where stopping early says only that the answer is not `good`. -/
abbrev GoesIf {β : Type} (i : ℕ) (Q : Prop) (good : β → Prop) (r : ControlFlow Std.Usize β) : Prop :=
  match r with
  | ControlFlow.cont i' => i'.val = i + 1 ∧ Q
  | ControlFlow.done y => ¬ good y

abbrev EndsAny {β : Type} (r : ControlFlow Std.Usize β) : Prop :=
  match r with
  | ControlFlow.cont _ => False
  | ControlFlow.done _ => True

/-- Where a loop's answer is `good`, `Q` holds of all indices. -/
theorem scan_if {β : Type} {body : Std.Usize → Result (ControlFlow Std.Usize β)} (n : ℕ) (Q : ℕ → Prop)
    (good : β → Prop)
    (hin : ∀ i : Std.Usize, i.val < n → body i ⦃ r => GoesIf i.val (Q i.val) good r ⦄)
    (hout : ∀ i : Std.Usize, i.val = n → body i ⦃ r => EndsAny r ⦄) :
    loop body 0#usize ⦃ y => good y → ∀ k < n, Q k ⦄ := by
  apply loop.spec_decr_nat (fun (i : Std.Usize) => n - i.val)
    (fun (i : Std.Usize) => i.val ≤ n ∧ ∀ k < i.val, Q k)
  · rintro i ⟨h2, h3⟩
    rcases Nat.lt_or_ge i.val n with h4 | h4
    · apply WP.spec_mono (hin i h4)
      intro r hr
      cases r with
      | cont i' =>
        obtain ⟨h5, h6⟩ := hr
        have h7 : ∀ k < i'.val, Q k := by
          intro k hk
          rcases Nat.lt_or_ge k i.val with h8 | h8
          · exact h3 k h8
          · rw [show k = i.val by omega]
            exact h6
        have h8 : n - i'.val < n - i.val := by omega
        exact ⟨⟨by omega, h7⟩, h8⟩
      | done y => exact fun h => absurd h hr
    · apply WP.spec_mono (hout i (by omega))
      intro r hr
      cases r with
      | cont i' => exact hr.elim
      | done y => exact fun _ k hk => h3 k (by omega)
  · exact ⟨Nat.zero_le _, fun k hk => absurd hk (Nat.not_lt_zero _)⟩

theorem next_if {β : Type} {Q : Prop} {good : β → Prop} (i : Std.Usize) (h : i.val < Usize.max) (hQ : Q) :
    (do
      let j ← i + 1#usize
      ok (ControlFlow.cont j) : Result (ControlFlow Std.Usize β)) ⦃ r => GoesIf i.val Q good r ⦄ := by
  refine WP.spec_bind (succ_spec i h) fun j hj => ?_
  rw [WP.spec_ok]
  exact ⟨hj, hQ⟩

/-! ## Groups -/

/-- A group of rank `r`: it is in it, and all in it are ranks there are, each once. -/
def GroupOk (n r : ℕ) (g : List ℕ) : Prop := (∀ q ∈ g, q < n) ∧ g.Nodup ∧ r ∈ g

theorem group_makes_sense_spec (n r : Std.Usize) (g : Slice Std.Usize) :
    rime_graph.ranks.group_makes_sense n r g ⦃ b => b = true → GroupOk n.val r.val (dims g) ⦄ := by
  have hlen : (dims g).length = g.val.length := List.length_map _
  unfold rime_graph.ranks.group_makes_sense
  refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl) ?_
  rintro l0 ⟨hl0, -⟩
  unfold rime_graph.ranks.group_makes_sense_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Bool × Std.Usize) => g.val.length - s.2.val)
    (fun (s : alloc.vec.Vec Bool × Std.Usize) => s.2.val ≤ g.val.length ∧ s.1.val.length = n.val ∧
      (∀ q ∈ (dims g).take s.2.val, q < n.val) ∧ ((dims g).take s.2.val).Nodup ∧
      ∀ q < n.val, (s.1.val[q]! = true ↔ q ∈ (dims g).take s.2.val))
  · rintro ⟨l, i⟩ ⟨h1, h2, h3, h4, h5⟩
    simp only at h1 h2 h3 h4 h5
    unfold rime_graph.ranks.group_makes_sense_loop.body
    simp only
    by_cases hi : i.val < g.val.length
    · rw [if_pos' (len_lt.mpr hi)]
      refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun q hq => ?_
      by_cases hqn : n.val ≤ q.val
      · rw [if_pos' ((UScalar.le_equiv _ _).mpr hqn), WP.spec_ok]
        exact fun h => absurd h (by simp)
      rw [if_neg' (fun h => hqn ((UScalar.le_equiv _ _).mp h))]
      have hql : q.val < l.val.length := by omega
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec l q hql) fun b hb => ?_
      have hbv : l.val[q.val]! = b := by rw [getElem!_pos l.val q.val hql, hb]
      have hstep : (dims g).take (i.val + 1) = (dims g).take i.val ++ [q.val] := by
        rw [take_succ_of_lt _ _ (by omega), List.getElem_map, hq]
      cases b with
      | true =>
        simp only [↓reduceIte, WP.spec_ok]
        exact fun h => absurd h (by simp)
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        have hnew : q.val ∉ (dims g).take i.val := fun h => by
          rw [← h5 q.val (by omega), hbv] at h
          exact absurd h (by decide)
        step with alloc.vec.Vec.index_mut_usize_spec l q hql as ⟨old, back, hold, hback⟩
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun i1 hi1 => ?_
        rw [WP.spec_ok]
        have hdecr : g.val.length - i1.val < g.val.length - i.val := by omega
        refine ⟨by show i1.val ≤ _; omega, ?_, ?_, ?_, ?_, hdecr⟩
        · show (back true).val.length = _
          rw [hback, alloc.vec.Vec.set_val_eq, List.length_set]
          exact h2
        · show ∀ p ∈ (dims g).take i1.val, _
          rw [hi1, hstep]
          intro p hp
          rcases List.mem_append.mp hp with h | h
          · exact h3 p h
          · rw [List.mem_singleton.mp h]
            omega
        · show ((dims g).take i1.val).Nodup
          rw [hi1, hstep]
          refine List.nodup_append.mpr ⟨h4, by simp, ?_⟩
          intro a ha b hb hab
          rw [List.mem_singleton.mp hb] at hab
          exact hnew (hab ▸ ha)
        · intro p hp
          show (back true).val[p]! = true ↔ p ∈ (dims g).take i1.val
          rw [hback, alloc.vec.Vec.set_val_eq, set_get _ _ _ _ hql, hi1, hstep, List.mem_append,
            List.mem_singleton]
          by_cases h : p = q.val
          · rw [if_pos' h]
            exact ⟨fun _ => .inr h, fun _ => rfl⟩
          · rw [if_neg' h, h5 p hp]
            exact ⟨.inl, fun h6 => h6.resolve_right h⟩
    · rw [if_neg' (fun h => hi (len_lt.mp h))]
      have hall : (dims g).take i.val = dims g := List.take_of_length_le (by omega)
      rw [hall] at h3 h4 h5
      by_cases hr : r.val < n.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hr)]
        have hrl : r.val < l.val.length := by omega
        refine WP.spec_bind (alloc.vec.Vec.index_usize_spec l r hrl) fun b hb => ?_
        rw [WP.spec_ok]
        intro hbt
        refine ⟨h3, h4, (h5 r.val hr).mp ?_⟩
        rw [getElem!_pos l.val r.val hrl, ← hb]
        exact hbt
      · rw [if_neg' (fun h => hr ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
        exact fun h => absurd h (by simp)
  · refine ⟨Nat.zero_le _, by rw [hl0, List.length_replicate], fun q hq => ?_, ?_, fun q hq => ?_⟩
    · exact absurd hq List.not_mem_nil
    · exact List.nodup_nil
    · show l0.val[q]! = true ↔ q ∈ (dims g).take 0
      rw [hl0, getElem!_pos (List.replicate n.val false) q (by rw [List.length_replicate]; exact hq),
        List.getElem_replicate]
      exact ⟨fun h => absurd h (by decide), fun h => absurd h List.not_mem_nil⟩

theorem groups_make_sense_spec (n r : Std.Usize) (gs : Slice rime_graph.ranks.Group) :
    rime_graph.ranks.groups_make_sense n r gs ⦃ b =>
      b = true → ∀ g ∈ gs.val, GroupOk n.val r.val (g.ranks.val.map (·.val)) ⦄ := by
  unfold rime_graph.ranks.groups_make_sense rime_graph.ranks.groups_make_sense_loop
  refine WP.spec_mono (scan_if gs.val.length
    (fun k => ∀ g, gs.val[k]? = some g → GroupOk n.val r.val (g.ranks.val.map (·.val)))
    (· = true) ?_ ?_) fun b hb hbt => forall_at.mp (hb hbt)
  · intro i hi
    unfold rime_graph.ranks.groups_make_sense_loop.body
    rw [if_pos' (len_lt.mpr hi)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun g hg => ?_
    refine WP.spec_bind (group_makes_sense_spec n r (alloc.vec.Vec.deref g.ranks)) fun b hb => ?_
    cases b with
    | true =>
      simp only [↓reduceIte]
      refine next_if _ (by scalar_tac) fun g' hg' => ?_
      rw [at_eq hi hg hg']
      have h1 := hb rfl
      rw [dims, deref_val] at h1
      exact h1
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp
  · intro i hi
    unfold rime_graph.ranks.groups_make_sense_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]
    trivial

/-! ## Loops -/

/-- One more than a place, or 0 for none, as the checker keeps it. -/
def placeOf : ℕ → Option ℕ
  | 0 => none
  | x + 1 => some x

/-- The permutation that a kind names is there. -/
def KindKnown (s : rime_graph.ranks.Schedule) (k : rime_graph.ranks.Kind) : Prop :=
  ∀ p, k = .Permute p → p.val < s.permutations.val.length

def againEventOf : rime_graph.ranks.Turns → Option Std.Usize
  | .While _ again => some again
  | .DynamicWhile _ _ again => some again
  | _ => none

/-- What is asked of event `e`, where `I` gives the loop each event is in. -/
def Sense (s : rime_graph.ranks.Schedule) (I : ℕ → ℕ) (e : ℕ) : Prop :=
  match s.events.val[e]? with
  | some (.Collective c) => c.group.val < s.groups.val.length ∧ KindKnown s c.kind
  | some (.Begin (.If first))
  | some (.Begin (.Case first _))
  | some (.Begin (.DynamicCount first))
  | some (.Begin (.While first _)) => first.val < e ∧ I first.val = I e ∧
      ∃ c, s.events.val[first.val]? = some (.Collective c) ∧ AllReduces (whatOf s c)
  | some (.Begin (.DynamicWhile limit first _)) =>
      (limit.val < e ∧ I limit.val = I e ∧
        ∃ c, s.events.val[limit.val]? = some (.Collective c) ∧ AllReduces (whatOf s c)) ∧
      (first.val < e ∧ I first.val = I e ∧
        ∃ c, s.events.val[first.val]? = some (.Collective c) ∧ AllReduces (whatOf s c))
  | some (.Begin (.Count _)) => True
  | some .End => I e ≠ 0 ∧ ∀ t again, s.events.val[I e - 1]? = some (.Begin t) →
      againEventOf t = some again →
      again.val < e ∧ I again.val = I e ∧
        ∃ c, s.events.val[again.val]? = some (.Collective c) ∧ AllReduces (whatOf s c)
  | none => False

theorem all_reduces_spec (s : rime_graph.ranks.Schedule) (e : Std.Usize) (he : e.val < s.events.val.length) :
    rime_graph.ranks.all_reduces s e ⦃ b => b = true →
      ∃ c, s.events.val[e.val]? = some (.Collective c) ∧ AllReduces (whatOf s c) ⦄ := by
  unfold rime_graph.ranks.all_reduces
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ he) fun v hv => ?_
  have hat : s.events.val[e.val]? = some v := by rw [List.getElem?_eq_getElem he, hv]
  cases v with
  | Collective c =>
    simp only
    cases hk : c.kind with
    | AllReduce r =>
      simp only [WP.spec_ok]
      exact fun _ => ⟨c, hat, r, by show (kindOf s c.kind).1 = _; rw [hk]; rfl⟩
    | _ => simp [WP.spec_ok]
  | _ => simp [WP.spec_ok]

theorem joins_spec (s : rime_graph.ranks.Schedule) (c : rime_graph.ranks.Collective) (e : Std.Usize)
    (he : e.val < s.events.val.length) : rime_graph.ranks.joins s c e ⦃ _ => True ⦄ := by
  unfold rime_graph.ranks.joins
  by_cases h : e.val = 0
  · rw [if_pos' (usize_eq_iff.mpr h), WP.spec_ok]
    trivial
  · rw [if_neg' (fun h1 => h (usize_eq_iff.mp h1))]
    step with Usize.sub_spec as ⟨i, hi⟩
    have hil : i.val < s.events.val.length := by omega
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ i hil) fun v _ => ?_
    cases v <;> simp [WP.spec_ok]

/-- `permutes` ends, whatever it is given. -/
theorem permutes_spec (g : Slice Std.Usize) (n : Std.Usize) :
    rime_graph.ranks.permutes g n ⦃ _ => True ⦄ := by
  unfold rime_graph.ranks.permutes
  by_cases h : (Slice.len g != n) = true
  · rw [if_pos' h, WP.spec_ok]
    trivial
  rw [if_neg' h]
  refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl) ?_
  rintro l0 ⟨hl0, -⟩
  unfold rime_graph.ranks.permutes_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Bool × Std.Usize) => g.val.length - s.2.val)
    (fun (s : alloc.vec.Vec Bool × Std.Usize) => s.1.val.length = n.val)
  · rintro ⟨l, i⟩ h1
    simp only at h1
    unfold rime_graph.ranks.permutes_loop.body
    simp only
    by_cases hi : i.val < g.val.length
    swap
    · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
      trivial
    rw [if_pos' (len_lt.mpr hi)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun q _ => ?_
    by_cases hmany : n.val < q.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hmany), WP.spec_ok]
      trivial
    rw [if_neg' (fun h => hmany ((UScalar.lt_equiv _ _).mp h))]
    by_cases hq : q.val < n.val
    · have hql : q.val < l.val.length := by omega
      rw [if_pos' ((UScalar.lt_equiv _ _).mpr hq)]
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec l q hql) fun b _ => ?_
      cases b with
      | true =>
        simp only [↓reduceIte, WP.spec_ok]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine WP.spec_bind (Pₘ := fun m : alloc.vec.Vec Bool => m.val.length = n.val) ?_ fun m hm => ?_
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hq)]
          step with alloc.vec.Vec.index_mut_usize_spec l q hql as ⟨old, back, hold, hback⟩
          show (back true).val.length = _
          rw [hback, alloc.vec.Vec.set_val_eq, List.length_set]
          exact h1
        · refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
          rw [WP.spec_ok]
          have hdecr : g.val.length - j.val < g.val.length - i.val := by omega
          exact ⟨hm, hdecr⟩
    · rw [if_neg' (fun h => hq ((UScalar.lt_equiv _ _).mp h))]
      refine WP.spec_bind (Pₘ := fun m : alloc.vec.Vec Bool => m.val.length = n.val) ?_ fun m hm => ?_
      · rw [if_neg' (fun h => hq ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
        exact h1
      · refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
        rw [WP.spec_ok]
        have hdecr : g.val.length - j.val < g.val.length - i.val := by omega
        exact ⟨hm, hdecr⟩
  · show l0.val.length = _
    rw [hl0, List.length_replicate]

theorem kind_makes_sense_spec (s : rime_graph.ranks.Schedule) (c : rime_graph.ranks.Collective)
    (hc : c.group.val < s.groups.val.length) :
    rime_graph.ranks.kind_makes_sense s c ⦃ b => b = true → KindKnown s c.kind ⦄ := by
  unfold rime_graph.ranks.kind_makes_sense
  cases c.kind with
  | Permute p =>
    simp only
    by_cases hp : p.val < s.permutations.val.length
    · rw [if_pos' (vec_len_lt.mpr hp)]
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hp) fun v _ => ?_
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hc) fun g _ => ?_
      refine WP.spec_mono (permutes_spec _ _) fun _ _ _ p' h => ?_
      cases h
      exact hp
    · rw [if_neg' (fun h => hp (vec_len_lt.mp h)), WP.spec_ok]
      simp
  | _ =>
    simp only [WP.spec_ok]
    exact fun _ _ h => by cases h

theorem makes_sense_spec (s : rime_graph.ranks.Schedule) (I : Slice Std.Usize) (e : Std.Usize)
    (he : e.val < s.events.val.length) (hI : I.val.length = e.val + 1) (hle : at! I e.val ≤ e.val) :
    rime_graph.ranks.makes_sense s I e ⦃ b => b = true → Sense s (fun k => at! I k) e.val ⦄ := by
  unfold rime_graph.ranks.makes_sense
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ he) fun v hv => ?_
  have hat : s.events.val[e.val]? = some v := by rw [List.getElem?_eq_getElem he, hv]
  have hIe : e.val < I.val.length := by omega
  unfold Sense
  rw [hat]
  cases v with
  | Collective c =>
    simp only
    by_cases h : c.group.val < s.groups.val.length
    · rw [if_pos' (vec_len_lt.mpr h)]
      cases c.joined with
      | true =>
        simp only [↓reduceIte]
        refine WP.spec_bind (joins_spec s c e he) fun b _ => ?_
        cases b with
        | true =>
          simp only [↓reduceIte]
          exact WP.spec_mono (kind_makes_sense_spec s c h) fun _ hb hbt => ⟨h, hb hbt⟩
        | false => simp [WP.spec_ok]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact WP.spec_mono (kind_makes_sense_spec s c h) fun _ hb hbt => ⟨h, hb hbt⟩
    · rw [if_neg' (fun h1 => h (vec_len_lt.mp h1)), WP.spec_ok]
      simp
  | Begin t =>
    cases t with
    | Count n => simp [WP.spec_ok]
    | If first =>
      simp only
      by_cases h : first.val < e.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr h)]
        have hfl : first.val < I.val.length := by omega
        refine WP.spec_bind (Slice.index_usize_spec _ first hfl) fun a ha => ?_
        refine WP.spec_bind (Slice.index_usize_spec _ e hIe) fun b hb => ?_
        have hav : a.val = at! I first.val := by
          rw [ha]
          exact at!_eq I first.val hfl
        have hbv : b.val = at! I e.val := by
          rw [hb]
          exact at!_eq I e.val hIe
        by_cases h1 : a.val = b.val
        · rw [if_pos' (usize_eq_iff.mpr h1)]
          exact WP.spec_mono (all_reduces_spec s first (h.trans he)) fun b hb hbt =>
            ⟨h, by rw [← hav, ← hbv]; exact h1, hb hbt⟩
        · rw [if_neg' (fun h2 => h1 (usize_eq_iff.mp h2)), WP.spec_ok]
          simp
      · rw [if_neg' (fun h1 => h ((UScalar.lt_equiv _ _).mp h1)), WP.spec_ok]
        simp
    | Case first _ =>
      simp only
      by_cases h : first.val < e.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr h)]
        have hfl : first.val < I.val.length := by omega
        refine WP.spec_bind (Slice.index_usize_spec _ first hfl) fun a ha => ?_
        refine WP.spec_bind (Slice.index_usize_spec _ e hIe) fun b hb => ?_
        have hav : a.val = at! I first.val := by
          rw [ha]
          exact at!_eq I first.val hfl
        have hbv : b.val = at! I e.val := by
          rw [hb]
          exact at!_eq I e.val hIe
        by_cases h1 : a.val = b.val
        · rw [if_pos' (usize_eq_iff.mpr h1)]
          exact WP.spec_mono (all_reduces_spec s first (h.trans he)) fun b hb hbt =>
            ⟨h, by rw [← hav, ← hbv]; exact h1, hb hbt⟩
        · rw [if_neg' (fun h2 => h1 (usize_eq_iff.mp h2)), WP.spec_ok]
          simp
      · rw [if_neg' (fun h1 => h ((UScalar.lt_equiv _ _).mp h1)), WP.spec_ok]
        simp
    | DynamicCount limit =>
      simp only
      by_cases h : limit.val < e.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr h)]
        have hfl : limit.val < I.val.length := by omega
        refine WP.spec_bind (Slice.index_usize_spec _ limit hfl) fun a ha => ?_
        refine WP.spec_bind (Slice.index_usize_spec _ e hIe) fun b hb => ?_
        have hav : a.val = at! I limit.val := by
          rw [ha]
          exact at!_eq I limit.val hfl
        have hbv : b.val = at! I e.val := by
          rw [hb]
          exact at!_eq I e.val hIe
        by_cases h1 : a.val = b.val
        · rw [if_pos' (usize_eq_iff.mpr h1)]
          exact WP.spec_mono (all_reduces_spec s limit (h.trans he)) fun b hb hbt =>
            ⟨h, by rw [← hav, ← hbv]; exact h1, hb hbt⟩
        · rw [if_neg' (fun h2 => h1 (usize_eq_iff.mp h2)), WP.spec_ok]
          simp
      · rw [if_neg' (fun h1 => h ((UScalar.lt_equiv _ _).mp h1)), WP.spec_ok]
        simp
    | DynamicWhile limit first _ =>
      simp only
      by_cases hl : limit.val < e.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hl)]
        have hll : limit.val < I.val.length := by omega
        refine WP.spec_bind (Slice.index_usize_spec _ limit hll) fun al hal => ?_
        refine WP.spec_bind (Slice.index_usize_spec _ e hIe) fun bl hbl => ?_
        have halv : al.val = at! I limit.val := by rw [hal]; exact at!_eq I limit.val hll
        have hblv : bl.val = at! I e.val := by rw [hbl]; exact at!_eq I e.val hIe
        by_cases hl1 : al.val = bl.val
        · rw [if_pos' (usize_eq_iff.mpr hl1)]
          refine WP.spec_bind (all_reduces_spec s limit (hl.trans he)) fun rl hrl => ?_
          cases rl with
          | false => simp [WP.spec_ok]
          | true =>
            simp only [↓reduceIte]
            by_cases hf : first.val < e.val
            · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hf)]
              have hfl : first.val < I.val.length := by omega
              refine WP.spec_bind (Slice.index_usize_spec _ first hfl) fun af haf => ?_
              have hafv : af.val = at! I first.val := by rw [haf]; exact at!_eq I first.val hfl
              by_cases hf1 : af.val = bl.val
              · rw [if_pos' (usize_eq_iff.mpr hf1)]
                exact WP.spec_mono (all_reduces_spec s first (hf.trans he)) fun rf hrf hrft =>
                  ⟨⟨hl, by rw [← halv, ← hblv]; exact hl1, hrl rfl⟩,
                    ⟨hf, by rw [← hafv, ← hblv]; exact hf1, hrf hrft⟩⟩
              · rw [if_neg' (fun h2 => hf1 (usize_eq_iff.mp h2)), WP.spec_ok]
                simp
            · rw [if_neg' (fun h1 => hf ((UScalar.lt_equiv _ _).mp h1)), WP.spec_ok]
              simp
        · rw [if_neg' (fun h2 => hl1 (usize_eq_iff.mp h2)), WP.spec_ok]
          simp
      · rw [if_neg' (fun h1 => hl ((UScalar.lt_equiv _ _).mp h1)), WP.spec_ok]
        simp
    | While first again =>
      simp only
      by_cases h : first.val < e.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr h)]
        have hfl : first.val < I.val.length := by omega
        refine WP.spec_bind (Slice.index_usize_spec _ first hfl) fun a ha => ?_
        refine WP.spec_bind (Slice.index_usize_spec _ e hIe) fun b hb => ?_
        have hav : a.val = at! I first.val := by
          rw [ha]
          exact at!_eq I first.val hfl
        have hbv : b.val = at! I e.val := by
          rw [hb]
          exact at!_eq I e.val hIe
        by_cases h1 : a.val = b.val
        · rw [if_pos' (usize_eq_iff.mpr h1)]
          exact WP.spec_mono (all_reduces_spec s first (h.trans he)) fun b hb hbt =>
            ⟨h, by rw [← hav, ← hbv]; exact h1, hb hbt⟩
        · rw [if_neg' (fun h2 => h1 (usize_eq_iff.mp h2)), WP.spec_ok]
          simp
      · rw [if_neg' (fun h1 => h ((UScalar.lt_equiv _ _).mp h1)), WP.spec_ok]
        simp
  | End =>
    simp only
    refine WP.spec_bind (Slice.index_usize_spec _ e hIe) fun b hb => ?_
    have hbv : b.val = at! I e.val := by
      rw [hb]
      exact at!_eq I e.val hIe
    by_cases h : b.val = 0
    · rw [if_pos' (usize_eq_iff.mpr h), WP.spec_ok]
      simp
    rw [if_neg' (fun h1 => h (usize_eq_iff.mp h1))]
    step with Usize.sub_spec as ⟨i, hi⟩
    have hiv : i.val = at! I e.val - 1 := by omega
    have hil : i.val < s.events.val.length := by omega
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ i hil) fun v' hv' => ?_
    have hat' : s.events.val[at! I e.val - 1]? = some v' := by
      rw [← hiv, List.getElem?_eq_getElem hil, hv']
    rw [hat']
    have hne : at! I e.val ≠ 0 := by omega
    cases v' with
    | Collective c =>
      simp only [WP.spec_ok]
      exact fun _ => ⟨hne, fun _ _ h1 _ => by cases h1⟩
    | End =>
      simp only [WP.spec_ok]
      exact fun _ => ⟨hne, fun _ _ h1 _ => by cases h1⟩
    | Begin t =>
      cases t with
      | Count n =>
        simp only [WP.spec_ok]
        exact fun _ => ⟨hne, fun _ _ h1 h2 => by cases h1; cases h2⟩
      | If _ =>
        simp only [WP.spec_ok]
        exact fun _ => ⟨hne, fun _ _ h1 h2 => by cases h1; cases h2⟩
      | Case _ _ =>
        simp only [WP.spec_ok]
        exact fun _ => ⟨hne, fun _ _ h1 h2 => by cases h1; cases h2⟩
      | DynamicCount _ =>
        simp only [WP.spec_ok]
        exact fun _ => ⟨hne, fun _ _ h1 h2 => by cases h1; cases h2⟩
      | DynamicWhile limit first again =>
        simp only
        by_cases h1 : again.val < e.val
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr h1)]
          have hgl : again.val < I.val.length := by omega
          refine WP.spec_bind (Slice.index_usize_spec _ again hgl) fun a ha => ?_
          have hav : a.val = at! I again.val := by
            rw [ha]
            exact at!_eq I again.val hgl
          by_cases h2 : a.val = b.val
          · rw [if_pos' (usize_eq_iff.mpr h2)]
            refine WP.spec_mono (all_reduces_spec s again (h1.trans he)) fun w hw hwt => ⟨hne, ?_⟩
            intro t' ag h3 h4
            cases h3
            cases h4
            exact ⟨h1, by rw [← hav, ← hbv]; exact h2, hw hwt⟩
          · rw [if_neg' (fun h3 => h2 (usize_eq_iff.mp h3)), WP.spec_ok]
            simp
        · rw [if_neg' (fun h2 => h1 ((UScalar.lt_equiv _ _).mp h2)), WP.spec_ok]
          simp
      | While first again =>
        simp only
        by_cases h1 : again.val < e.val
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr h1)]
          have hgl : again.val < I.val.length := by omega
          refine WP.spec_bind (Slice.index_usize_spec _ again hgl) fun a ha => ?_
          have hav : a.val = at! I again.val := by
            rw [ha]
            exact at!_eq I again.val hgl
          by_cases h2 : a.val = b.val
          · rw [if_pos' (usize_eq_iff.mpr h2)]
            refine WP.spec_mono (all_reduces_spec s again (h1.trans he)) fun w hw hwt => ⟨hne, ?_⟩
            intro t' ag h3 h4
            cases h3
            cases h4
            exact ⟨h1, by rw [← hav, ← hbv]; exact h2, hw hwt⟩
          · rw [if_neg' (fun h3 => h2 (usize_eq_iff.mp h3)), WP.spec_ok]
            simp
        · rw [if_neg' (fun h2 => h1 ((UScalar.lt_equiv _ _).mp h2)), WP.spec_ok]
          simp

/-- The loop event `e` is in, one more than its start: as listed in `v`, and `o` for the next event. -/
def loopAt (v : alloc.vec.Vec Std.Usize) (o e : ℕ) : ℕ := (v.val[e]?.map (·.val)).getD o

theorem loopAt_push {v w : alloc.vec.Vec Std.Usize} {o : Std.Usize} (hw : w.val = v.val ++ [o]) (o' : ℕ)
    {e : ℕ} (he : e ≤ v.val.length) : loopAt w o' e = loopAt v o.val e := by
  unfold loopAt
  rw [hw]
  rcases Nat.lt_or_ge e v.val.length with h | h
  · rw [List.getElem?_append_left h, List.getElem?_eq_getElem h]
    rfl
  · have h1 : e = v.val.length := by omega
    subst h1
    simp

theorem loopAt_len (v : alloc.vec.Vec Std.Usize) (o : ℕ) {e : ℕ} (he : v.val.length ≤ e) :
    loopAt v o e = o := by
  rw [loopAt, List.getElem?_eq_none he]
  rfl

/-- The loops of a schedule's first `k` events, as gone through. -/
structure Through (s : rime_graph.ranks.Schedule) (I : ℕ → ℕ) (k : ℕ) : Prop where
  first : I 0 = 0
  le : ∀ e ≤ k, I e ≤ e
  sense : ∀ e < k, Sense s I e
  next : ∀ e < k, I (e + 1) = match s.events.val[e]? with
    | some (.Collective _) => I e
    | some (.Begin _) => e + 1
    | _ => I (I e - 1)

theorem Sense.congr {s : rime_graph.ranks.Schedule} {I J : ℕ → ℕ} {e : ℕ} (h : Sense s I e)
    (hIJ : ∀ k ≤ e, J k = I k) : Sense s J e := by
  unfold Sense at *
  rw [hIJ e (le_refl _)]
  split at h
  · exact h
  · obtain ⟨h1, h2, h3⟩ := h
    exact ⟨h1, by rw [hIJ _ h1.le]; exact h2, h3⟩
  · obtain ⟨h1, h2, h3⟩ := h
    exact ⟨h1, by rw [hIJ _ h1.le]; exact h2, h3⟩
  · obtain ⟨h1, h2, h3⟩ := h
    exact ⟨h1, by rw [hIJ _ h1.le]; exact h2, h3⟩
  · obtain ⟨h1, h2, h3⟩ := h
    exact ⟨h1, by rw [hIJ _ h1.le]; exact h2, h3⟩
  · obtain ⟨⟨hl1, hl2, hl3⟩, ⟨hf1, hf2, hf3⟩⟩ := h
    exact ⟨⟨hl1, by rw [hIJ _ hl1.le]; exact hl2, hl3⟩,
      ⟨hf1, by rw [hIJ _ hf1.le]; exact hf2, hf3⟩⟩
  · trivial
  · obtain ⟨h1, h2⟩ := h
    refine ⟨h1, fun t ag h3 h4 => ?_⟩
    obtain ⟨h5, h6, h7⟩ := h2 t ag h3 h4
    exact ⟨h5, by rw [hIJ _ h5.le]; exact h6, h7⟩
  · exact h

/-- The checker's loops are the model's. -/
theorem Through.nested {s : rime_graph.ranks.Schedule} {I : ℕ → ℕ}
    (h : Through s I s.events.val.length) (hlast : I s.events.val.length = 0) :
    WellNested AllReduces (eventsOf s) fun e => placeOf (I e) := by
  have hget : ∀ e v, (eventsOf s)[e]? = some v →
      e < s.events.val.length ∧ ∃ w, s.events.val[e]? = some w ∧ eventOf s w = v := by
    intro e v hv
    have h1 := lt_length hv
    rw [eventsOf_length] at h1
    refine ⟨h1, s.events.val[e], List.getElem?_eq_getElem h1, ?_⟩
    rw [eventsOf_at h1] at hv
    exact Option.some.inj hv
  constructor
  · show placeOf (I 0) = none
    rw [h.first]
    rfl
  · intro e d hd
    obtain ⟨h1, w, h2, h3⟩ := hget e _ hd
    have h4 := h.next e h1
    cases w with
    | Collective c =>
      rw [h2] at h4
      show placeOf (I (e + 1)) = _
      rw [h4]
    | Begin t => cases h3
    | End => cases h3
  · intro e t ht
    obtain ⟨h1, w, h2, h3⟩ := hget e _ ht
    have h4 := h.next e h1
    cases w with
    | Collective c => cases h3
    | Begin t' =>
      rw [h2] at h4
      show placeOf (I (e + 1)) = _
      rw [h4]
      rfl
    | End => cases h3
  · intro e he
    obtain ⟨h1, w, h2, h3⟩ := hget e _ he
    have h4 := h.next e h1
    have h5 := h.sense e h1
    cases w with
    | Collective c => cases h3
    | Begin t => cases h3
    | End =>
      unfold Sense at h5
      rw [h2] at h4 h5
      refine ⟨I e - 1, ?_, ?_⟩
      · show placeOf (I e) = _
        obtain ⟨x, hx⟩ := Nat.exists_eq_succ_of_ne_zero h5.1
        rw [hx]
        rfl
      · show placeOf (I (e + 1)) = _
        rw [h4]
  · show placeOf (I (eventsOf s).length) = none
    rw [eventsOf_length, hlast]
    rfl
  · intro b f g hb
    obtain ⟨h1, w, h2, h3⟩ := hget b _ hb
    have h5 := h.sense b h1
    cases w with
    | Collective c => cases h3
    | End => cases h3
    | Begin t =>
      cases t with
      | While first again =>
        cases h3
        unfold Sense at h5
        rw [h2] at h5
        obtain ⟨h6, h7, c, h8, h9⟩ := h5
        refine ⟨h6, congrArg placeOf h7, whatOf s c, ?_, h9⟩
        rw [eventsOf_get, h8]
        rfl
      | _ => cases h3
  · intro b f hb
    obtain ⟨h1, w, h2, h3⟩ := hget b _ hb
    have h5 := h.sense b h1
    cases w with
    | Collective c => cases h3
    | End => cases h3
    | Begin t =>
      cases t with
      | If first =>
        cases h3
        unfold Sense at h5
        rw [h2] at h5
        obtain ⟨h6, h7, c, h8, h9⟩ := h5
        refine ⟨h6, congrArg placeOf h7, whatOf s c, ?_, h9⟩
        rw [eventsOf_get, h8]
        rfl
      | _ => cases h3
  · intro b f a hb
    obtain ⟨h1, w, h2, h3⟩ := hget b _ hb
    have h5 := h.sense b h1
    cases w with
    | Collective c => cases h3
    | End => cases h3
    | Begin t =>
      cases t with
      | Case first arm =>
        cases h3
        unfold Sense at h5
        rw [h2] at h5
        obtain ⟨h6, h7, c, h8, h9⟩ := h5
        refine ⟨h6, congrArg placeOf h7, whatOf s c, ?_, h9⟩
        rw [eventsOf_get, h8]
        rfl
      | _ => cases h3
  · intro b l hb
    obtain ⟨h1, w, h2, h3⟩ := hget b _ hb
    have h5 := h.sense b h1
    cases w with
    | Collective c => cases h3
    | End => cases h3
    | Begin t =>
      cases t with
      | DynamicCount limit =>
        cases h3
        unfold Sense at h5
        rw [h2] at h5
        obtain ⟨h6, h7, c, h8, h9⟩ := h5
        refine ⟨h6, congrArg placeOf h7, whatOf s c, ?_, h9⟩
        rw [eventsOf_get, h8]
        rfl
      | _ => cases h3
  · intro b l f g hb
    obtain ⟨h1, w, h2, h3⟩ := hget b _ hb
    have h5 := h.sense b h1
    cases w with
    | Collective c => cases h3
    | End => cases h3
    | Begin t =>
      cases t with
      | DynamicWhile limit first again =>
        cases h3
        unfold Sense at h5
        rw [h2] at h5
        obtain ⟨⟨hl1, hl2, cl, hl3, hl4⟩, ⟨hf1, hf2, cf, hf3, hf4⟩⟩ := h5
        exact ⟨⟨hl1, congrArg placeOf hl2, whatOf s cl, by rw [eventsOf_get, hl3]; rfl, hl4⟩,
          ⟨hf1, congrArg placeOf hf2, whatOf s cf, by rw [eventsOf_get, hf3]; rfl, hf4⟩⟩
      | _ => cases h3
  · intro e b f g he hb hbs
    obtain ⟨h1, w, h2, h3⟩ := hget e _ he
    have h5 := h.sense e h1
    cases w with
    | Collective c => cases h3
    | Begin t => cases h3
    | End =>
      unfold Sense at h5
      rw [h2] at h5
      obtain ⟨h6, h7⟩ := h5
      have h8 : I e = b + 1 := by
        have h9 : placeOf (I e) = some b := hb
        cases hI : I e with
        | zero => exact absurd hI h6
        | succ x =>
          rw [hI] at h9
          cases h9
          rfl
      obtain ⟨h9, w', h10, h11⟩ := hget b _ hbs
      cases w' with
      | Collective c => cases h11
      | End => cases h11
      | Begin t =>
        cases t with
        | While first again =>
          cases h11
          obtain ⟨h12, h13, c, h14, h15⟩ := h7 (.While first again) again (by rw [h8]; exact h10) rfl
          refine ⟨h12, ?_, whatOf s c, ?_, h15⟩
          · show placeOf (I again.val) = _
            rw [h13, h8]
            rfl
          · rw [eventsOf_get, h14]
            rfl
        | _ => cases h11
  · intro e b l f g he hb hbs
    obtain ⟨h1, w, h2, h3⟩ := hget e _ he
    have h5 := h.sense e h1
    cases w with
    | Collective c => cases h3
    | Begin t => cases h3
    | End =>
      unfold Sense at h5
      rw [h2] at h5
      obtain ⟨h6, h7⟩ := h5
      have h8 : I e = b + 1 := by
        have h9 : placeOf (I e) = some b := hb
        cases hI : I e with
        | zero => exact absurd hI h6
        | succ x =>
          rw [hI] at h9
          cases h9
          rfl
      obtain ⟨h9, w', h10, h11⟩ := hget b _ hbs
      cases w' with
      | Collective c => cases h11
      | End => cases h11
      | Begin t =>
        cases t with
        | DynamicWhile limit first again =>
          cases h11
          obtain ⟨h12, h13, c, h14, h15⟩ :=
            h7 (.DynamicWhile limit first again) again (by rw [h8]; exact h10) rfl
          refine ⟨h12, ?_, whatOf s c, ?_, h15⟩
          · show placeOf (I again.val) = _
            rw [h13, h8]
            rfl
          · rw [eventsOf_get, h14]
            rfl
        | _ => cases h11

/-- `loops_of`: where it accepts a rank's schedule, its groups make sense, and it gives the loops of its events. -/
theorem loops_of_spec (S : Slice rime_graph.ranks.Schedule) (r : Std.Usize) (hr : r.val < S.val.length) :
    rime_graph.ranks.loops_of S r ⦃ o => ∀ v, o = .Ok v →
      (∀ g ∈ S.val[r.val].groups.val, GroupOk S.val.length r.val (g.ranks.val.map (·.val))) ∧
      v.val.length = S.val[r.val].events.val.length ∧
      Through S.val[r.val] (loopAt v 0) S.val[r.val].events.val.length ⦄ := by
  unfold rime_graph.ranks.loops_of
  refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
  subst hs
  refine WP.spec_bind (groups_make_sense_spec _ _ _) fun b hb => ?_
  cases b with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact fun v h => by cases h
  | true =>
  simp only [↓reduceIte]
  have hgroups := hb rfl
  rw [deref_val, Slice.len_val] at hgroups
  generalize S.val[r.val] = s at hgroups ⊢
  unfold rime_graph.ranks.loops_of_loop
  apply loop.spec_decr_nat (fun (x : alloc.vec.Vec Std.Usize × Std.Usize × Std.Usize) =>
      s.events.val.length - x.2.2.val)
    (fun (x : alloc.vec.Vec Std.Usize × Std.Usize × Std.Usize) =>
      x.2.2.val ≤ s.events.val.length ∧ x.1.val.length = x.2.2.val ∧
        Through s (loopAt x.1 x.2.1.val) x.2.2.val)
  · rintro ⟨v, o, e⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold rime_graph.ranks.loops_of_loop.body
    simp only
    by_cases he : e.val < s.events.val.length
    · rw [if_pos' (vec_len_lt.mpr he)]
      have hroom : v.val.length < Usize.max := by scalar_tac
      refine WP.spec_bind (alloc.vec.Vec.push_spec v o hroom) fun v1 hv1 => ?_
      have hlen1 : v1.val.length = e.val + 1 := by rw [hv1, List.length_append, h2]; rfl
      have hI : ∀ k ≤ e.val, at! (alloc.vec.Vec.deref v1) k = loopAt v o.val k := by
        intro k hk
        rw [← loopAt_push hv1 0 (by omega)]
        have h4 : k < v1.val.length := by omega
        rw [at!, deref_val, getElem!_pos v1.val k h4, loopAt, List.getElem?_eq_getElem h4]
        rfl
      have hoe : loopAt v o.val e.val = o.val := loopAt_len v o.val (by omega)
      have hsv : (⟨s.groups, s.permutations, s.events⟩ : rime_graph.ranks.Schedule) = s := rfl
      refine WP.spec_bind (makes_sense_spec ⟨s.groups, s.permutations, s.events⟩ (alloc.vec.Vec.deref v1) e he
        (by rw [deref_val]; exact hlen1) (by rw [hI _ (le_refl _)]; exact h3.le _ (le_refl _)))
        fun b hb => ?_
      rw [hsv] at hb
      cases b with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact fun w hw => by cases hw
      | true =>
      simp only [↓reduceIte]
      have hsense : Sense s (loopAt v o.val) e.val := (hb rfl).congr fun k hk => (hI k hk).symm
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ he) fun w hw => ?_
      have hat : s.events.val[e.val]? = some w := by rw [List.getElem?_eq_getElem he, hw]
      -- the loop the next event is in
      refine WP.spec_bind (Pₘ := fun o1 : Std.Usize => o1.val = match s.events.val[e.val]? with
        | some (.Collective _) => loopAt v o.val e.val
        | some (.Begin _) => e.val + 1
        | _ => loopAt v o.val (loopAt v o.val e.val - 1)) ?_ ?_
      · rw [hat]
        cases w with
        | Collective c =>
          rw [WP.spec_ok]
          exact hoe.symm
        | Begin t => exact succ_spec e (by scalar_tac)
        | End =>
          unfold Sense at hsense
          rw [hat] at hsense
          have h4 := hsense.1
          have h5 := h3.le _ (le_refl _)
          rw [hoe] at h4 h5
          simp only
          step with Usize.sub_spec as ⟨i, hi⟩
          have hiv : i.val = o.val - 1 := by omega
          have hil : i.val < v1.val.length := by omega
          apply WP.spec_mono (alloc.vec.Vec.index_usize_spec v1 i hil)
          intro x hx
          rw [hoe, ← hiv, ← hI i.val (by omega), at!, deref_val, getElem!_pos v1.val i.val hil, hx]
      intro o1 ho1
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun e1 he1 => ?_
      rw [WP.spec_ok]
      have hdecr : s.events.val.length - e1.val < s.events.val.length - e.val := by omega
      have hsame : ∀ k ≤ e.val, loopAt v1 o1.val k = loopAt v o.val k := fun k hk =>
        loopAt_push hv1 _ (by omega)
      have hlast : loopAt v1 o1.val (e.val + 1) = o1.val := loopAt_len _ _ (by omega)
      have hthrough : Through s (loopAt v1 o1.val) e1.val := by
        rw [he1]
        constructor
        · rw [hsame 0 (Nat.zero_le _)]
          exact h3.first
        · intro k hk
          rcases Nat.eq_or_lt_of_le hk with rfl | h4
          · rw [hlast, ho1, hat]
            cases w with
            | Collective c => exact (h3.le _ (le_refl _)).trans (Nat.le_succ _)
            | Begin t => exact le_refl _
            | End =>
              have h5 := h3.le _ (le_refl _)
              have h6 := h3.le (loopAt v o.val e.val - 1) (by omega)
              show loopAt v o.val (loopAt v o.val e.val - 1) ≤ _
              omega
          · rw [hsame k (by omega)]
            exact h3.le k (by omega)
        · intro k hk
          rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hk) with rfl | h4
          · exact hsense.congr hsame
          · exact (h3.sense k h4).congr fun j hj => hsame j (by omega)
        · intro k hk
          rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hk) with rfl | h4
          · rw [hlast, hsame _ (le_refl _)]
            refine ho1.trans ?_
            rw [hat]
            cases w with
            | Collective c => rfl
            | Begin t => rfl
            | End =>
              have h5 := h3.le _ (le_refl _)
              show loopAt v o.val (loopAt v o.val e.val - 1) = loopAt v1 o1.val (loopAt v o.val e.val - 1)
              exact (hsame _ (by omega)).symm
          · have h5 := h3.le k (by omega)
            rw [hsame (k + 1) (by omega), h3.next k h4, hsame k (by omega), hsame _ (by omega)]
      exact ⟨⟨by show e1.val ≤ _; omega, by show v1.val.length = e1.val; omega, hthrough⟩, hdecr⟩
    · rw [if_neg' (fun h => he (vec_len_lt.mp h))]
      have h4 : e.val = s.events.val.length := by omega
      by_cases ho : o.val = 0
      · rw [if_pos' (usize_eq_iff.mpr ho), WP.spec_ok]
        intro w hw
        cases hw
        rw [h4, ho] at h3
        exact ⟨hgroups, by omega, h3⟩
      · rw [if_neg' (fun h => ho (usize_eq_iff.mp h))]
        step with Usize.sub_spec as ⟨i, hi⟩
        exact fun w hw => by cases hw
  · refine ⟨Nat.zero_le _, rfl, ?_⟩
    have h0 : ∀ k, loopAt (alloc.vec.Vec.new Std.Usize) (0#usize : Std.Usize).val k = 0 := fun k =>
      loopAt_len _ _ (Nat.zero_le _)
    exact ⟨h0 0, fun e _ => by rw [h0]; exact Nat.zero_le _, fun e he => absurd he (Nat.not_lt_zero _),
      fun e he => absurd he (Nat.not_lt_zero _)⟩

end Rime.Graph.Ranks
