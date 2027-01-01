import Rime.Graph.Schedules

/-!
# The meetings `rime_graph::ranks::agree` numbers

Events that meet are of one signature (`Sig`): the same collective, or loops of as many turns, with every event they
refer to given by its own meeting. `same_event_spec`: ranks that `same_event` accepts are at such events. `Met` is
what is so of the state after every meeting; `Met.go_on` and `Met.meetings_of` in `Rime.Graph.Agree` use it.
-/

namespace Rime.Graph.Ranks

open Aeneas Aeneas.Std Result rime_graph
open Rime.Canon Rime.Algebra

instance : Inhabited rime_graph.ranks.Schedule := ⟨⟨alloc.vec.Vec.new _, alloc.vec.Vec.new _, alloc.vec.Vec.new _⟩⟩

/-- How many events rank `r` has. -/
abbrev events (S : List rime_graph.ranks.Schedule) (r : ℕ) : ℕ := S[r]!.events.val.length

theorem scheduleOf_get {S : List rime_graph.ranks.Schedule} {r : ℕ} (h : r < S.length) :
    scheduleOf S r = eventsOf S[r]! := by
  rw [scheduleOf_eq h, getElem!_pos S r h]

/-! ## Reading tables -/

theorem entry_read {v : alloc.vec.Vec Std.Usize} {e : ℕ} (h : e < v.val.length) {x : Std.Usize}
    (hx : x = v.val[e]) : x.val = entry v e := by rw [entry_eq h, hx]

theorem cell_read {v : alloc.vec.Vec (alloc.vec.Vec Std.Usize)} {a e : ℕ} (h : a < v.val.length)
    {row : alloc.vec.Vec Std.Usize} (hrow : row = v.val[a]) (he : e < row.val.length) {x : Std.Usize}
    (hx : x = row.val[e]) : x.val = cell v a e := by
  rw [cell_eq h, ← hrow, entry_eq he, hx]

theorem row_len {v : alloc.vec.Vec (alloc.vec.Vec Std.Usize)} {a : ℕ} (h : a < v.val.length)
    {row : alloc.vec.Vec Std.Usize} (hrow : row = v.val[a]) : row.val.length = v.val[a]!.val.length := by
  rw [getElem!_pos v.val a h, hrow]

/-! ## Numbers of groups -/

/-- A group's name and ranks. -/
def groupIs (g : rime_graph.ranks.Group) : ℕ × List ℕ := (g.name.val, g.ranks.val.map (·.val))

theorem groupOf_eq {s : rime_graph.ranks.Schedule} {g : ℕ} (h : g < s.groups.val.length) :
    groupOf s g = groupIs s.groups.val[g] := by
  unfold groupOf
  rw [List.getElem?_eq_getElem h]
  rfl

theorem same_list_spec (a b : Slice Std.Usize) :
    rime_graph.ranks.same_list a b ⦃ r => r = true → dims a = dims b ⦄ := by
  unfold rime_graph.ranks.same_list
  by_cases h : a.val.length = b.val.length
  swap
  · rw [if_pos' ((len_bne_iff a b).mpr h), WP.spec_ok]
    simp
  rw [if_neg' (fun h1 => (len_bne_iff a b).mp h1 h)]
  unfold rime_graph.ranks.same_list_loop
  refine WP.spec_mono (scan_if a.val.length (fun k => at! a k = at! b k) (· = true) ?_ ?_)
    fun r hr hrt => ?_
  · intro i hi
    have hib : i.val < b.val.length := by omega
    unfold rime_graph.ranks.same_list_loop.body
    rw [if_pos' (len_lt.mpr hi)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun x hx => ?_
    refine WP.spec_bind (Slice.index_usize_spec _ _ hib) fun y hy => ?_
    have hxv : x.val = at! a i.val := by
      rw [hx]
      exact at!_eq a i.val hi
    have hyv : y.val = at! b i.val := by
      rw [hy]
      exact at!_eq b i.val hib
    by_cases h1 : x.val = y.val
    · rw [if_neg' (by rw [bne_iff_ne, ne_eq, not_not, usize_eq_iff]; exact h1)]
      exact next_if _ (by scalar_tac) (by rw [← hxv, ← hyv]; exact h1)
    · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff]; exact h1), WP.spec_ok]
      simp
  · intro i hi
    unfold rime_graph.ranks.same_list_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]
    trivial
  · apply List.ext_getElem
    · rw [List.length_map, List.length_map]
      exact h
    · intro k h1 h2
      have h3 : k < a.val.length := by simpa using h1
      rw [List.getElem_map, List.getElem_map, at!_eq a k h3, at!_eq b k (by show k < b.val.length; omega)]
      exact hr hrt k h3

theorem same_group_spec (a b : rime_graph.ranks.Group) :
    rime_graph.ranks.same_group a b ⦃ r => r = true → groupIs a = groupIs b ⦄ := by
  unfold rime_graph.ranks.same_group
  by_cases h : a.name = b.name
  · rw [if_pos' h]
    apply WP.spec_mono (same_list_spec _ _)
    intro r hr hrt
    have h1 := hr hrt
    simp only [dims, deref_val] at h1
    unfold groupIs
    rw [h, h1]
  · rw [if_neg' h, WP.spec_ok]
    simp

/-- The group at a place there is. -/
def Known (S : List rime_graph.ranks.Schedule) (p : rime_graph.ranks.Place) (g : ℕ × List ℕ) : Prop :=
  p.rank.val < S.length ∧ p.group.val < S[p.rank.val]!.groups.val.length ∧
    groupOf S[p.rank.val]! p.group.val = g

theorem number_of_spec (S : Slice rime_graph.ranks.Schedule) (g : rime_graph.ranks.Group)
    (known : Slice rime_graph.ranks.Place) (hk : ∀ p ∈ known.val, ∃ g, Known S.val p g) :
    rime_graph.ranks.number_of S g known ⦃ i => i.val ≤ known.val.length ∧
      ∀ p, known.val[i.val]? = some p → Known S.val p (groupIs g) ⦄ := by
  unfold rime_graph.ranks.number_of rime_graph.ranks.number_of_loop
  apply loop.spec_decr_nat (fun (i : Std.Usize) => known.val.length - i.val)
    (fun (i : Std.Usize) => i.val ≤ known.val.length)
  · intro i hi
    unfold rime_graph.ranks.number_of_loop.body
    by_cases h : i.val < known.val.length
    · rw [if_pos' (len_lt.mpr h)]
      refine WP.spec_bind (Slice.index_usize_spec _ _ h) fun p hp => ?_
      obtain ⟨g', h1, h2, h3⟩ := hk p (by rw [hp]; exact List.getElem_mem _)
      refine WP.spec_bind (Slice.index_usize_spec _ _ h1) fun s hs => ?_
      have hsv : S.val[p.rank.val]! = s := by rw [getElem!_pos S.val p.rank.val h1, hs]
      rw [hsv] at h2 h3
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ h2) fun a ha => ?_
      refine WP.spec_bind (same_group_spec a g) fun b hb => ?_
      cases b with
      | true =>
        simp only [↓reduceIte, WP.spec_ok]
        refine ⟨hi, fun q hq => ?_⟩
        rw [at_eq h hp hq]
        refine ⟨h1, by rw [hsv]; exact h2, ?_⟩
        rw [hsv, groupOf_eq h2, ← ha]
        exact hb rfl
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
        rw [WP.spec_ok]
        have hdecr : known.val.length - j.val < known.val.length - i.val := by omega
        exact ⟨by show j.val ≤ _; omega, hdecr⟩
    · rw [if_neg' (fun h1 => h (len_lt.mp h1)), WP.spec_ok]
      refine ⟨hi, fun p hp => ?_⟩
      rw [List.getElem?_eq_none (by omega)] at hp
      cases hp
  · exact Nat.zero_le _

theorem number_in_spec (S : Slice rime_graph.ranks.Schedule) (place : rime_graph.ranks.Place)
    (known : alloc.vec.Vec rime_graph.ranks.Place) (hk : ∀ p ∈ known.val, ∃ g, Known S.val p g)
    {g : ℕ × List ℕ} (hp : Known S.val place g) (hroom : known.val.length < Usize.max) :
    rime_graph.ranks.number_in S place known ⦃ i known' =>
      (∃ l, known'.val = known.val ++ l ∧ l.length ≤ 1) ∧ (∀ p ∈ known'.val, ∃ g, Known S.val p g) ∧
        ∃ p, known'.val[i.val]? = some p ∧ Known S.val p g ⦄ := by
  obtain ⟨h1, h2, h3⟩ := id hp
  unfold rime_graph.ranks.number_in
  refine WP.spec_bind (Slice.index_usize_spec _ _ h1) fun s hs => ?_
  have hsv : S.val[place.rank.val]! = s := by rw [getElem!_pos S.val place.rank.val h1, hs]
  rw [hsv] at h2 h3
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ h2) fun a ha => ?_
  have hga : groupIs a = g := by rw [← h3, groupOf_eq h2, ha]
  refine WP.spec_bind (number_of_spec S a _ (by rw [deref_val]; exact hk)) fun i hi => ?_
  rw [deref_val, hga] at hi
  obtain ⟨h4, h5⟩ := hi
  by_cases h : i.val < known.val.length
  · rw [if_pos' (vec_len_lt.mpr h), WP.spec_ok]
    exact ⟨⟨[], (List.append_nil _).symm, Nat.zero_le _⟩, hk, known.val[i.val],
      List.getElem?_eq_getElem h, h5 _ (List.getElem?_eq_getElem h)⟩
  · rw [if_neg' (fun h6 => h (vec_len_lt.mp h6))]
    refine WP.spec_bind (alloc.vec.Vec.push_spec known place hroom) fun k hk' => ?_
    rw [WP.spec_ok]
    refine ⟨⟨[place], hk', le_refl _⟩, fun p hp1 => ?_, place, ?_, hp⟩
    · rw [hk'] at hp1
      rcases List.mem_append.mp hp1 with h6 | h6
      · exact hk p h6
      · rw [List.mem_singleton.mp h6]
        exact ⟨g, hp⟩
    · have h6 : i.val = known.val.length := by omega
      rw [hk', h6]
      simp

/-- How many groups rank `r` has. -/
abbrev groups (S : List rime_graph.ranks.Schedule) (r : ℕ) : ℕ := S[r]!.groups.val.length

theorem numbers_of_spec (S : Slice rime_graph.ranks.Schedule) (r : Std.Usize) (hr : r.val < S.val.length)
    (known : alloc.vec.Vec rime_graph.ranks.Place) (hk : ∀ p ∈ known.val, ∃ g, Known S.val p g)
    (hroom : known.val.length + groups S.val r.val < Usize.max) :
    rime_graph.ranks.numbers_of S r known ⦃ ns known' =>
      (∃ l, known'.val = known.val ++ l ∧ l.length ≤ groups S.val r.val) ∧
        (∀ p ∈ known'.val, ∃ g, Known S.val p g) ∧ ns.val.length = groups S.val r.val ∧
        ∀ g < groups S.val r.val, ∃ p, known'.val[entry ns g]? = some p ∧
          Known S.val p (groupOf S.val[r.val]! g) ⦄ := by
  unfold rime_graph.ranks.numbers_of rime_graph.ranks.numbers_of_loop
  apply loop.spec_decr_nat
    (fun (x : alloc.vec.Vec rime_graph.ranks.Place × alloc.vec.Vec Std.Usize × Std.Usize) =>
      groups S.val r.val - x.2.2.val)
    (fun (x : alloc.vec.Vec rime_graph.ranks.Place × alloc.vec.Vec Std.Usize × Std.Usize) =>
      x.2.2.val ≤ groups S.val r.val ∧ (∃ l, x.1.val = known.val ++ l ∧ l.length ≤ x.2.2.val) ∧
        (∀ p ∈ x.1.val, ∃ g, Known S.val p g) ∧ x.2.1.val.length = x.2.2.val ∧
        ∀ g < x.2.2.val, ∃ p, x.1.val[entry x.2.1 g]? = some p ∧ Known S.val p (groupOf S.val[r.val]! g))
  · rintro ⟨k, ns, i⟩ ⟨h1, ⟨l, h2, h3⟩, h4, h5, h6⟩
    simp only at h1 h2 h3 h4 h5 h6
    unfold rime_graph.ranks.numbers_of_loop.body
    simp only
    refine WP.spec_bind (Slice.index_usize_spec _ _ hr) fun s hs => ?_
    have hsv : S.val[r.val]! = s := by rw [getElem!_pos S.val r.val hr, hs]
    have hgs : groups S.val r.val = s.groups.val.length := by rw [groups, hsv]
    by_cases hi : i.val < groups S.val r.val
    · rw [if_pos' (vec_len_lt.mpr (by omega))]
      have hlk : k.val.length ≤ known.val.length + i.val := by rw [h2, List.length_append]; omega
      refine WP.spec_bind (number_in_spec S ⟨r, i⟩ k h4 (g := groupOf S.val[r.val]! i.val)
        ⟨hr, hi, rfl⟩ (by omega)) ?_
      rintro ⟨m, k'⟩ ⟨⟨l', h7, h8⟩, h9, p, h10, h11⟩
      have hnroom : ns.val.length < Usize.max := by omega
      refine WP.spec_bind (alloc.vec.Vec.push_spec ns m hnroom) fun ns' hns => ?_
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : groups S.val r.val - j.val < groups S.val r.val - i.val := by omega
      refine ⟨⟨by show j.val ≤ _; omega, ⟨l ++ l', ?_, ?_⟩, h9, ?_, ?_⟩, hdecr⟩
      · show k'.val = _
        rw [h7, h2, List.append_assoc]
      · show _ ≤ j.val
        rw [List.length_append]
        omega
      · show ns'.val.length = j.val
        rw [hns, List.length_append, h5, hj]
        rfl
      · intro g hg
        show ∃ p, k'.val[entry ns' g]? = some p ∧ _
        have hg' : g < i.val + 1 := by rw [← hj]; exact hg
        rcases Nat.lt_or_ge g i.val with h12 | h12
        · obtain ⟨p', h13, h14⟩ := h6 g h12
          have h15 : entry ns' g = entry ns g := by
            unfold entry
            rw [hns, List.getElem?_append_left (by omega)]
          refine ⟨p', ?_, h14⟩
          rw [h15, h7, List.getElem?_append_left (by
            by_contra h16
            rw [List.getElem?_eq_none (by omega)] at h13
            cases h13)]
          exact h13
        · have h13 : g = i.val := by omega
          subst h13
          have h14 : entry ns' i.val = m.val := by
            unfold entry
            rw [hns, ← h5]
            simp
          exact ⟨p, by rw [h14]; exact h10, h11⟩
    · rw [if_neg' (fun h => hi (by have := vec_len_lt.mp h; omega)), WP.spec_ok]
      have h7 : i.val = groups S.val r.val := by omega
      exact ⟨⟨l, h2, by omega⟩, h4, by omega, fun g hg => h6 g (by omega)⟩
  · exact ⟨Nat.zero_le _, ⟨[], (List.append_nil _).symm, le_refl _⟩, hk, rfl, fun g hg =>
      absurd hg (Nat.not_lt_zero _)⟩

theorem rows_get (v : alloc.vec.Vec (alloc.vec.Vec Std.Usize)) (r : ℕ) :
    v.val[r]!.val.length = (v.val[r]?.map fun row => row.val.length).getD 0 := by
  rcases Nat.lt_or_ge r v.val.length with h | h
  · rw [getElem!_pos v.val r h, List.getElem?_eq_getElem h]
    rfl
  · rw [getElem!_neg v.val r (by omega), List.getElem?_eq_none h]
    rfl

/-- `numbered`: groups of one number are the same group. -/
theorem numbered_spec (S : Slice rime_graph.ranks.Schedule)
    (hfit : total (groups S.val) S.val.length < Usize.max) :
    rime_graph.ranks.numbered S ⦃ ns => ns.val.length = S.val.length ∧
      (∀ r < S.val.length, ns.val[r]!.val.length = groups S.val r) ∧
      ∀ r < S.val.length, ∀ q < S.val.length, ∀ g < groups S.val r, ∀ g' < groups S.val q,
        cell ns r g = cell ns q g' → groupOf S.val[r]! g = groupOf S.val[q]! g' ⦄ := by
  unfold rime_graph.ranks.numbered rime_graph.ranks.numbered_loop
  apply loop.spec_decr_nat (fun (x : alloc.vec.Vec rime_graph.ranks.Place ×
      alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) => S.val.length - x.2.2.val)
    (fun (x : alloc.vec.Vec rime_graph.ranks.Place × alloc.vec.Vec (alloc.vec.Vec Std.Usize) ×
        Std.Usize) =>
      x.2.2.val ≤ S.val.length ∧ x.1.val.length ≤ total (groups S.val) x.2.2.val ∧
        (∀ p ∈ x.1.val, ∃ g, Known S.val p g) ∧ x.2.1.val.length = x.2.2.val ∧
        (∀ r < x.2.2.val, x.2.1.val[r]!.val.length = groups S.val r) ∧
        ∀ r < x.2.2.val, ∀ g < groups S.val r, ∃ p, x.1.val[cell x.2.1 r g]? = some p ∧
          Known S.val p (groupOf S.val[r]! g))
  · rintro ⟨k, ns, i⟩ ⟨h1, h2, h3, h4, h5, h6⟩
    simp only at h1 h2 h3 h4 h5 h6
    unfold rime_graph.ranks.numbered_loop.body
    simp only
    by_cases hi : i.val < S.val.length
    · rw [if_pos' (len_lt.mpr hi)]
      have hmono : total (groups S.val) (i.val + 1) ≤ total (groups S.val) S.val.length := by
        have h7 : ∀ m, i.val + 1 + m ≤ S.val.length →
            total (groups S.val) (i.val + 1) ≤ total (groups S.val) (i.val + 1 + m) := by
          intro m
          induction m with
          | zero => exact fun _ => le_refl _
          | succ m ih => exact fun h => (ih (by omega)).trans (Nat.le_add_right _ _)
        have h8 := h7 (S.val.length - (i.val + 1)) (by omega)
        rwa [show i.val + 1 + (S.val.length - (i.val + 1)) = S.val.length by omega] at h8
      have hstep : total (groups S.val) (i.val + 1) = total (groups S.val) i.val + groups S.val i.val := rfl
      refine WP.spec_bind (numbers_of_spec S i hi k h3 (by omega)) ?_
      rintro ⟨v, k'⟩ ⟨⟨l, h7, h8⟩, h9, h10, h11⟩
      have hroom : ns.val.length < Usize.max := by scalar_tac
      refine WP.spec_bind (alloc.vec.Vec.push_spec ns v hroom) fun ns' hns => ?_
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun j hj => ?_
      rw [WP.spec_ok]
      have hdecr : S.val.length - j.val < S.val.length - i.val := by omega
      have hold : ∀ r < i.val, ns'.val[r]? = ns.val[r]? := fun r hr => by
        rw [hns, List.getElem?_append_left (by omega)]
      have hnew : ns'.val[i.val]? = some v := by
        rw [hns, ← h4]
        simp
      refine ⟨⟨by show j.val ≤ _; omega, ?_, h9, ?_, ?_, ?_⟩, hdecr⟩
      · show k'.val.length ≤ total (groups S.val) j.val
        rw [hj, hstep, h7, List.length_append]
        omega
      · show ns'.val.length = j.val
        rw [hns, List.length_append, h4, hj]
        rfl
      · intro r hr
        have hr' : r < i.val + 1 := by rw [← hj]; exact hr
        show ns'.val[r]!.val.length = _
        rw [rows_get]
        rcases Nat.lt_or_ge r i.val with h12 | h12
        · rw [hold r h12, ← rows_get]
          exact h5 r h12
        · rw [show r = i.val by omega, hnew]
          exact h10
      · intro r hr g hg
        have hr' : r < i.val + 1 := by rw [← hj]; exact hr
        show ∃ p, k'.val[cell ns' r g]? = some p ∧ _
        rcases Nat.lt_or_ge r i.val with h12 | h12
        · obtain ⟨p, h13, h14⟩ := h6 r h12 g hg
          have h15 : cell ns' r g = cell ns r g := by
            unfold cell
            rw [hold r h12]
          refine ⟨p, ?_, h14⟩
          rw [h15, h7, List.getElem?_append_left (by
            by_contra h16
            rw [List.getElem?_eq_none (by omega)] at h13
            cases h13)]
          exact h13
        · have h13 : r = i.val := by omega
          subst h13
          obtain ⟨p, h14, h15⟩ := h11 g hg
          have h16 : cell ns' i.val g = entry v g := by
            unfold cell
            rw [hnew]
            rfl
          exact ⟨p, by rw [h16]; exact h14, h15⟩
    · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
      have h7 : i.val = S.val.length := by omega
      rw [h7] at h4 h5 h6
      refine ⟨h4, h5, fun r hr q hq g hg g' hg' h8 => ?_⟩
      obtain ⟨p, h9, -, -, h10⟩ := h6 r hr g hg
      obtain ⟨p', h11, -, -, h12⟩ := h6 q hq g' hg'
      rw [h8, h11] at h9
      cases h9
      exact h10.symm.trans h12
  · exact ⟨Nat.zero_le _, Nat.zero_le _, fun p hp => absurd hp List.not_mem_nil, rfl, fun r hr =>
      absurd hr (Nat.not_lt_zero _), fun r hr => absurd hr (Nat.not_lt_zero _)⟩
/-! ## Signatures -/

/-- What an event is to those that meet at it, all it refers to given by the meetings they happened at; 0 is no
loop, or no word. -/
inductive Sig
  | collective (d : What) (level : ℕ)
  | count (n level : ℕ)
  | if_ (first level : ℕ)
  | case_ (first arm level : ℕ)
  | dynamicCount (limit level : ℕ)
  | dynamicWhile (limit first level : ℕ)
  | while_ (first level : ℕ)
  | stop (again level : ℕ)

/-- The meeting where the loop that an event is in started. `N` says which that is, one more than its place. -/
def levelOf (N met : ℕ → ℕ → ℕ) (r e : ℕ) : ℕ := if N r e = 0 then 0 else met r (N r e - 1)

/-- The meeting where the word was left that a stop looks at. -/
def againOf (S : List rime_graph.ranks.Schedule) (N met : ℕ → ℕ → ℕ) (r e : ℕ) : ℕ :=
  match S[r]!.events.val[N r e - 1]? with
  | some (.Begin (.While _ again)) => met r again.val
  | some (.Begin (.DynamicWhile _ _ again)) => met r again.val
  | _ => 0

def sigOf (S : List rime_graph.ranks.Schedule) (N met : ℕ → ℕ → ℕ) (r e : ℕ) : Option Sig :=
  match S[r]!.events.val[e]? with
  | some (.Collective c) => some (.collective (whatOf S[r]! c) (levelOf N met r e))
  | some (.Begin (.Count n)) => some (.count n.val (levelOf N met r e))
  | some (.Begin (.If first)) => some (.if_ (met r first.val) (levelOf N met r e))
  | some (.Begin (.Case first arm)) => some (.case_ (met r first.val) arm.val (levelOf N met r e))
  | some (.Begin (.DynamicCount limit)) => some (.dynamicCount (met r limit.val) (levelOf N met r e))
  | some (.Begin (.DynamicWhile limit first _)) =>
      some (.dynamicWhile (met r limit.val) (met r first.val) (levelOf N met r e))
  | some (.Begin (.While first _)) => some (.while_ (met r first.val) (levelOf N met r e))
  | some .End => some (.stop (againOf S N met r e) (levelOf N met r e))
  | none => none

theorem kind_eq_spec (a b : rime_graph.ranks.Kind) :
    rime_graph.ranks.Kind.Insts.CoreCmpPartialEqKind.eq a b ⦃ r => r = true → a = b ⦄ := by
  rcases a with r | _ | r | _ | p <;> rcases b with q | _ | q | _ | p' <;> (try cases r) <;> (try cases q) <;>
    simp [rime_graph.ranks.Kind.Insts.CoreCmpPartialEqKind.eq,
      rime_graph.ranks.Reduction.Insts.CoreCmpPartialEqReduction.eq,
      rime_graph.ranks.Kind.read_discriminant, rime_graph.ranks.Reduction.read_discriminant, lift, WP.spec_ok]

/-- Kinds that `same_kind` calls the same are, by whom each gets from where they are permutations. -/
theorem same_kind_spec (sa sb : rime_graph.ranks.Schedule) (a b : rime_graph.ranks.Kind)
    (ha : KindKnown sa a) (hb : KindKnown sb b) :
    rime_graph.ranks.same_kind sa a sb b ⦃ r => r = true → kindOf sa a = kindOf sb b ⦄ := by
  unfold rime_graph.ranks.same_kind
  cases a with
  | Permute p =>
    cases b with
    | Permute p' =>
      have hp := ha p rfl
      have hp' := hb p' rfl
      simp only
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hp) fun v hv => ?_
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hp') fun w hw => ?_
      apply WP.spec_mono (same_list_spec _ _)
      intro x hx hxt
      have h := hx hxt
      simp only [dims, deref_val] at h
      show (rime_graph.ranks.Kind.Permute 0#usize,
          (sa.permutations.val[p.val]?.map fun v => v.val.map (·.val)).getD []) =
        (rime_graph.ranks.Kind.Permute 0#usize,
          (sb.permutations.val[p'.val]?.map fun v => v.val.map (·.val)).getD [])
      rw [List.getElem?_eq_getElem hp, List.getElem?_eq_getElem hp', ← hv, ← hw]
      show (_, v.val.map (·.val)) = (_, w.val.map (·.val))
      rw [h]
    | _ =>
      apply WP.spec_mono (kind_eq_spec _ _)
      intro x hx hxt
      cases hx hxt
  | _ =>
    apply WP.spec_mono (kind_eq_spec _ _)
    intro x hx hxt
    rw [← hx hxt]
    rfl

/-! ## The state -/

/-- What is worked out before the ranks set off is right. -/
structure Ready (S : List rime_graph.ranks.Schedule) (rk : rime_graph.ranks.Ranks) : Prop where
  loops : rk.loops.val.length = S.length
  rows : ∀ r < S.length, rk.loops.val[r]!.val.length = events S r
  through : ∀ r < S.length, Through S[r]! (cell rk.loops r) (events S r)
  ends : ∀ r < S.length, cell rk.loops r (events S r) = 0
  group : ∀ r < S.length, ∀ g ∈ S[r]!.groups.val, GroupOk S.length r (g.ranks.val.map (·.val))
  numbers : rk.groups.val.length = S.length
  counts : ∀ r < S.length, rk.groups.val[r]!.val.length = groups S r
  same : ∀ r < S.length, ∀ q < S.length, ∀ g < groups S r, ∀ g' < groups S q,
    cell rk.groups r g = cell rk.groups q g' → groupOf S[r]! g = groupOf S[q]! g'

/-- What is so after every meeting. -/
structure Met (S : List rime_graph.ranks.Schedule) (rk : rime_graph.ranks.Ranks)
    (st : rime_graph.ranks.State) : Prop where
  ats : st.at.val.length = S.length
  mets : st.met.val.length = S.length
  rows : ∀ r < S.length, st.met.val[r]!.val.length = events S r
  here : ∀ r < S.length, entry st.at r ≤ events S r
  number : ∀ r < S.length, ∀ e < entry st.at r,
    1 ≤ cell st.met r e ∧ cell st.met r e ≤ st.meetings.val.length
  rises : ∀ r < S.length, ∀ e e', e < e' → e' < entry st.at r → cell st.met r e < cell st.met r e'
  who : ∀ k < st.meetings.val.length, ∀ q, q ∈ st.meetings.val[k]!.val.map (·.val) ↔
    q < S.length ∧ ∃ e < entry st.at q, cell st.met q e = k + 1
  once : ∀ k < st.meetings.val.length, (st.meetings.val[k]!.val.map (·.val)).Nodup
  same : ∀ r < S.length, ∀ q < S.length, ∀ e < entry st.at r, ∀ e' < entry st.at q,
    cell st.met r e = cell st.met q e' →
      sigOf S (cell rk.loops) (cell st.met) r e = sigOf S (cell rk.loops) (cell st.met) q e'
  all : ∀ r < S.length, ∀ e < entry st.at r, ∀ c, S[r]!.events.val[e]? = some (.Collective c) →
    ∀ q ∈ (whatOf S[r]! c).ranks, q < S.length ∧ ∃ e' < entry st.at q, cell st.met q e' = cell st.met r e
  ended : ∀ r < S.length, ∀ e < entry st.at r, S[r]!.events.val[e]? = some .End →
    ∀ q < S.length, ∀ b < entry st.at q, cell st.met q b = levelOf (cell rk.loops) (cell st.met) r e →
      ∃ e' < entry st.at q, cell st.met q e' = cell st.met r e
  few : st.meetings.val.length ≤ total (entry st.at) S.length

section Checks

variable {S : Slice rime_graph.ranks.Schedule} {rk : rime_graph.ranks.Ranks} {st : rime_graph.ranks.State}

theorem Ready.level_le (hR : Ready S.val rk) {r e : ℕ} (hr : r < S.val.length) (he : e ≤ events S.val r) :
    cell rk.loops r e ≤ e := (hR.through r hr).le e he

/-- `same_meeting`: whether two events, each given as one more than its place, happened at one meeting. -/
theorem same_meeting_spec (a ea b eb : Std.Usize)
    (ha : ea.val ≠ 0 → a.val < st.met.val.length ∧ ea.val - 1 < st.met.val[a.val]!.val.length)
    (hb : eb.val ≠ 0 → b.val < st.met.val.length ∧ eb.val - 1 < st.met.val[b.val]!.val.length) :
    rime_graph.ranks.same_meeting st a ea b eb ⦃ r => r = true →
      (ea.val = 0 ↔ eb.val = 0) ∧
        (ea.val ≠ 0 → cell st.met a.val (ea.val - 1) = cell st.met b.val (eb.val - 1)) ⦄ := by
  unfold rime_graph.ranks.same_meeting
  by_cases h1 : ea.val = 0
  · rw [if_pos' (usize_eq_iff.mpr h1), WP.spec_ok]
    intro h
    have h2 := usize_eq_iff.mp (decide_eq_true_iff.mp h)
    exact ⟨by omega, fun h3 => absurd h1 h3⟩
  rw [if_neg' (fun h => h1 (usize_eq_iff.mp h))]
  by_cases h2 : eb.val = 0
  · rw [if_pos' (usize_eq_iff.mpr h2), WP.spec_ok]
    intro h
    have h3 := usize_eq_iff.mp (decide_eq_true_iff.mp h)
    omega
  rw [if_neg' (fun h => h2 (usize_eq_iff.mp h))]
  obtain ⟨h3, h4⟩ := ha h1
  obtain ⟨h5, h6⟩ := hb h2
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ h3) fun ra hra => ?_
  step with Usize.sub_spec as ⟨i, hi⟩
  have hiv : i.val = ea.val - 1 := by omega
  rw [← hiv, ← row_len h3 hra] at h4
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec ra i h4) fun x hx => ?_
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ h5) fun rb hrb => ?_
  step with Usize.sub_spec as ⟨j, hj⟩
  have hjv : j.val = eb.val - 1 := by omega
  rw [← hjv, ← row_len h5 hrb] at h6
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec rb j h6) fun y hy => ?_
  rw [WP.spec_ok]
  intro h
  have h7 := usize_eq_iff.mp (decide_eq_true_iff.mp h)
  refine ⟨by omega, fun _ => ?_⟩
  rw [← hiv, ← hjv, ← cell_read h3 hra h4 hx, ← cell_read h5 hrb h6 hy]
  exact h7

/-- `same_event`: ranks at events it calls the same are at events of one signature. -/
theorem same_event_spec (hR : Ready S.val rk) (hM : Met S.val rk st) (a b : Std.Usize)
    (ha : a.val < S.val.length) (hb : b.val < S.val.length) (hat : entry st.at a.val < events S.val a.val) :
    rime_graph.ranks.same_event S rk st a b ⦃ r => r = true →
      entry st.at b.val < events S.val b.val ∧
        sigOf S.val (cell rk.loops) (cell st.met) a.val (entry st.at a.val) =
          sigOf S.val (cell rk.loops) (cell st.met) b.val (entry st.at b.val) ⦄ := by
  unfold rime_graph.ranks.same_event
  have ha1 : a.val < st.at.val.length := by rw [hM.ats]; exact ha
  have hb1 : b.val < st.at.val.length := by rw [hM.ats]; exact hb
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ ha1) fun ea hea => ?_
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hb1) fun eb heb => ?_
  rw [← entry_read ha1 hea] at hat ⊢
  rw [← entry_read hb1 heb]
  have hea' := entry_read ha1 hea
  have heb' := entry_read hb1 heb
  refine WP.spec_bind (Slice.index_usize_spec _ _ ha) fun sa hsa => ?_
  refine WP.spec_bind (Slice.index_usize_spec _ _ hb) fun sb hsb => ?_
  have hsav : S.val[a.val]! = sa := by rw [getElem!_pos S.val a.val ha, hsa]
  have hsbv : S.val[b.val]! = sb := by rw [getElem!_pos S.val b.val hb, hsb]
  have hat' : ea.val < sa.events.val.length := by rw [← hsav]; exact hat
  by_cases hbt : eb.val < sb.events.val.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; show sb.events.val.length ≤ _; omega)),
      WP.spec_ok]
    simp
  rw [if_neg' (fun h => by
    have h1 := (UScalar.le_equiv _ _).mp h
    rw [alloc.vec.Vec.len_val] at h1
    exact absurd hbt (Nat.not_lt.mpr h1))]
  have hbt' : eb.val < events S.val b.val := by rw [events, hsbv]; exact hbt
  -- the loops the two are in
  have hla : a.val < rk.loops.val.length := by rw [hR.loops]; exact ha
  have hlb : b.val < rk.loops.val.length := by rw [hR.loops]; exact hb
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hla) fun ra hra => ?_
  have hra1 : ea.val < ra.val.length := by rw [row_len hla hra, hR.rows _ ha]; exact hat
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hra1) fun la hla' => ?_
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hlb) fun rb hrb => ?_
  have hrb1 : eb.val < rb.val.length := by rw [row_len hlb hrb, hR.rows _ hb]; exact hbt'
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hrb1) fun lb hlb' => ?_
  have hNa : la.val = cell rk.loops a.val ea.val := cell_read hla hra hra1 hla'
  have hNb : lb.val = cell rk.loops b.val eb.val := cell_read hlb hrb hrb1 hlb'
  have hlea := hR.level_le ha hat.le
  have hleb := hR.level_le hb hbt'.le
  rw [← hNa] at hlea
  rw [← hNb] at hleb
  have hma : a.val < st.met.val.length := by rw [hM.mets]; exact ha
  have hmb : b.val < st.met.val.length := by rw [hM.mets]; exact hb
  have hmet : ∀ (r : Std.Usize) (e : ℕ), r.val < S.val.length → e < events S.val r.val →
      r.val < st.met.val.length ∧ e < st.met.val[r.val]!.val.length := fun r e hr he =>
    ⟨by rw [hM.mets]; exact hr, by rw [hM.rows _ hr]; exact he⟩
  refine WP.spec_bind (same_meeting_spec a la b lb (fun _ => hmet a _ ha (by omega))
    (fun _ => hmet b _ hb (by omega))) fun same hsame => ?_
  cases same with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    simp
  | true =>
  simp only [↓reduceIte]
  obtain ⟨hz, hlev⟩ := hsame rfl
  have hlevel : levelOf (cell rk.loops) (cell st.met) a.val ea.val =
      levelOf (cell rk.loops) (cell st.met) b.val eb.val := by
    unfold levelOf
    rw [← hNa, ← hNb]
    by_cases h : la.val = 0
    · rw [if_pos' h, if_pos' (hz.mp h)]
    · rw [if_neg' h, if_neg' (fun h1 => h (hz.mpr h1))]
      exact hlev h
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hat') fun va hva => ?_
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hbt) fun vb hvb => ?_
  have hga : S.val[a.val]!.events.val[ea.val]? = some va := by
    rw [hsav, List.getElem?_eq_getElem hat', hva]
  have hgb : S.val[b.val]!.events.val[eb.val]? = some vb := by
    rw [hsbv, List.getElem?_eq_getElem hbt, hvb]
  have hsa' := (hR.through _ ha).sense ea.val hat
  have hsb' := (hR.through _ hb).sense eb.val hbt'
  unfold Sense at hsa' hsb'
  rw [hga] at hsa'
  rw [hgb] at hsb'
  unfold sigOf
  rw [hga, hgb]
  cases va with
  | Collective ca =>
    cases vb with
    | Begin _ => simp [WP.spec_ok]
    | End => simp [WP.spec_ok]
    | Collective cb =>
    simp only at hsa' hsb' ⊢
    have hgla : a.val < rk.groups.val.length := by rw [hR.numbers]; exact ha
    have hglb : b.val < rk.groups.val.length := by rw [hR.numbers]; exact hb
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hgla) fun ga hga' => ?_
    have hga1 : ca.group.val < ga.val.length := by rw [row_len hgla hga', hR.counts _ ha]; exact hsa'.1
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hga1) fun na hna => ?_
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hglb) fun gb hgb' => ?_
    have hgb1 : cb.group.val < gb.val.length := by rw [row_len hglb hgb', hR.counts _ hb]; exact hsb'.1
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hgb1) fun nb hnb => ?_
    have hnav := cell_read hgla hga' hga1 hna
    have hnbv := cell_read hglb hgb' hgb1 hnb
    by_cases h1 : na.val = nb.val
    swap
    · rw [if_neg' (fun h => h1 (usize_eq_iff.mp h)), WP.spec_ok]
      simp
    rw [if_pos' (usize_eq_iff.mpr h1)]
    have hgroup := hR.same _ ha _ hb _ hsa'.1 _ hsb'.1 (by rw [← hnav, ← hnbv]; exact h1)
    refine WP.spec_bind (same_kind_spec sa sb ca.kind cb.kind (by rw [← hsav]; exact hsa'.2)
      (by rw [← hsbv]; exact hsb'.2)) fun k hk => ?_
    cases k with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp
    | true =>
    simp only [↓reduceIte]
    by_cases h2 : ca.element = cb.element
    swap
    · rw [if_neg' h2, WP.spec_ok]
      simp
    rw [if_pos' h2]
    by_cases h3 : ca.count = cb.count
    swap
    · rw [if_neg' h3, WP.spec_ok]
      simp
    rw [if_pos' h3, WP.spec_ok]
    intro h4
    refine ⟨hbt', ?_⟩
    have h5 : ca.joined = cb.joined := by simpa using h4
    have h6 := hk rfl
    rw [← hsav, ← hsbv] at h6
    simp only [whatOf, h6, h2, h3, h5, hgroup, hlevel]
  | Begin ta =>
    cases vb with
    | Collective _ => simp [WP.spec_ok]
    | End => simp [WP.spec_ok]
    | Begin tb =>
    cases ta with
    | Count na =>
      cases tb with
      | Count nb =>
        simp only [WP.spec_ok]
        intro h
        refine ⟨hbt', ?_⟩
        rw [decide_eq_true_iff.mp h, hlevel]
      | _ => simp [WP.spec_ok]
    | If fa =>
      cases tb with
      | If fb =>
        simp only at hsa' hsb' ⊢
        have h1 := hsa'.1
        have h2 := hsb'.1
        refine WP.spec_bind (succ_spec fa (by scalar_tac)) fun i hi => ?_
        refine WP.spec_bind (succ_spec fb (by scalar_tac)) fun j hj => ?_
        apply WP.spec_mono (same_meeting_spec a i b j (fun _ => hmet a _ ha (by omega))
          (fun _ => hmet b _ hb (by omega)))
        intro r hr hrt
        have h3 := (hr hrt).2 (by omega)
        rw [hi, hj, Nat.add_sub_cancel, Nat.add_sub_cancel] at h3
        refine ⟨hbt', ?_⟩
        rw [h3, hlevel]
      | _ => simp [WP.spec_ok]
    | Case fa aa =>
      cases tb with
      | Case fb ab =>
        simp only at hsa' hsb' ⊢
        by_cases haa : aa = ab
        · subst haa
          rw [if_pos' rfl]
          have h1 := hsa'.1
          have h2 := hsb'.1
          refine WP.spec_bind (succ_spec fa (by scalar_tac)) fun i hi => ?_
          refine WP.spec_bind (succ_spec fb (by scalar_tac)) fun j hj => ?_
          apply WP.spec_mono (same_meeting_spec a i b j (fun _ => hmet a _ ha (by omega))
            (fun _ => hmet b _ hb (by omega)))
          intro r hr hrt
          have h3 := (hr hrt).2 (by omega)
          rw [hi, hj, Nat.add_sub_cancel, Nat.add_sub_cancel] at h3
          refine ⟨hbt', ?_⟩
          rw [h3, hlevel]
        · rw [if_neg' haa, WP.spec_ok]
          simp
      | _ => simp [WP.spec_ok]
    | DynamicCount la =>
      cases tb with
      | DynamicCount lb =>
        simp only at hsa' hsb' ⊢
        have h1 := hsa'.1
        have h2 := hsb'.1
        refine WP.spec_bind (succ_spec la (by scalar_tac)) fun i hi => ?_
        refine WP.spec_bind (succ_spec lb (by scalar_tac)) fun j hj => ?_
        apply WP.spec_mono (same_meeting_spec a i b j (fun _ => hmet a _ ha (by omega))
          (fun _ => hmet b _ hb (by omega)))
        intro r hr hrt
        have h3 := (hr hrt).2 (by omega)
        rw [hi, hj, Nat.add_sub_cancel, Nat.add_sub_cancel] at h3
        refine ⟨hbt', ?_⟩
        rw [h3, hlevel]
      | _ => simp [WP.spec_ok]
    | DynamicWhile la fa ga =>
      cases tb with
      | DynamicWhile lb fb gb =>
        simp only at hsa' hsb' ⊢
        have hl1 := hsa'.1.1
        have hl2 := hsb'.1.1
        have hf1 := hsa'.2.1
        have hf2 := hsb'.2.1
        refine WP.spec_bind (succ_spec la (by scalar_tac)) fun il hil => ?_
        refine WP.spec_bind (succ_spec lb (by scalar_tac)) fun jl hjl => ?_
        refine WP.spec_bind (same_meeting_spec a il b jl (fun _ => hmet a _ ha (by omega))
          (fun _ => hmet b _ hb (by omega))) fun rl hrl => ?_
        cases rl with
        | false => simp [WP.spec_ok]
        | true =>
          simp only [↓reduceIte]
          have h3 := (hrl rfl).2 (by omega)
          rw [hil, hjl, Nat.add_sub_cancel, Nat.add_sub_cancel] at h3
          refine WP.spec_bind (succ_spec fa (by scalar_tac)) fun i hi => ?_
          refine WP.spec_bind (succ_spec fb (by scalar_tac)) fun j hj => ?_
          apply WP.spec_mono (same_meeting_spec a i b j (fun _ => hmet a _ ha (by omega))
            (fun _ => hmet b _ hb (by omega)))
          intro rf hrf hrft
          have h4 := (hrf hrft).2 (by omega)
          rw [hi, hj, Nat.add_sub_cancel, Nat.add_sub_cancel] at h4
          refine ⟨hbt', ?_⟩
          rw [h3, h4, hlevel]
      | _ => simp [WP.spec_ok]
    | While fa ga =>
      cases tb with
      | While fb gb =>
        simp only at hsa' hsb' ⊢
        have h1 := hsa'.1
        have h2 := hsb'.1
        refine WP.spec_bind (succ_spec fa (by scalar_tac)) fun i hi => ?_
        refine WP.spec_bind (succ_spec fb (by scalar_tac)) fun j hj => ?_
        apply WP.spec_mono (same_meeting_spec a i b j (fun _ => hmet a _ ha (by omega))
          (fun _ => hmet b _ hb (by omega)))
        intro r hr hrt
        have h3 := (hr hrt).2 (by omega)
        rw [hi, hj, Nat.add_sub_cancel, Nat.add_sub_cancel] at h3
        refine ⟨hbt', ?_⟩
        rw [h3, hlevel]
      | _ => simp [WP.spec_ok]
  | End =>
    cases vb with
    | Collective _ => simp [WP.spec_ok]
    | Begin _ => simp [WP.spec_ok]
    | End =>
    simp only at hsa' hsb' ⊢
    obtain ⟨h1, h2⟩ := hsa'
    obtain ⟨h3, h4⟩ := hsb'
    rw [← hNa] at h1 h2
    rw [← hNb] at h3 h4
    step with Usize.sub_spec as ⟨i, hi⟩
    have hiv : i.val = la.val - 1 := by omega
    have hil : i.val < sa.events.val.length := by omega
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hil) fun wa hwa => ?_
    step with Usize.sub_spec as ⟨j, hj⟩
    have hjv : j.val = lb.val - 1 := by omega
    have hjl : j.val < sb.events.val.length := by omega
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hjl) fun wb hwb => ?_
    have hwa' : S.val[a.val]!.events.val[la.val - 1]? = some wa := by
      rw [hsav, ← hiv, List.getElem?_eq_getElem hil, hwa]
    have hwb' : S.val[b.val]!.events.val[lb.val - 1]? = some wb := by
      rw [hsbv, ← hjv, List.getElem?_eq_getElem hjl, hwb]
    -- the loops' starts met, so they are alike
    have hstart := hM.same _ ha _ hb (la.val - 1) (by omega) (lb.val - 1) (by omega) (hlev h1)
    unfold sigOf at hstart
    rw [hwa', hwb'] at hstart
    have hagain : ∀ {ma mb : ℕ}, againOf S.val (cell rk.loops) (cell st.met) a.val ea.val = ma →
        againOf S.val (cell rk.loops) (cell st.met) b.val eb.val = mb → ma = mb →
          (some (Sig.stop (againOf S.val (cell rk.loops) (cell st.met) a.val ea.val)
            (levelOf (cell rk.loops) (cell st.met) a.val ea.val))) =
          some (Sig.stop (againOf S.val (cell rk.loops) (cell st.met) b.val eb.val)
            (levelOf (cell rk.loops) (cell st.met) b.val eb.val)) := by
      intro ma mb h5 h6 h7
      rw [h5, h6, h7, hlevel]
    unfold againOf at hagain
    rw [← hNa, ← hNb, hwa', hwb'] at hagain
    unfold againOf
    rw [← hNa, ← hNb, hwa', hwb']
    rcases wa with ca | (na | fa | ⟨fa, aa⟩ | la | ⟨la, fa, ga⟩ | ⟨fa, ga⟩) | _ <;>
      rcases wb with cb | (nb | fb | ⟨fb, ab⟩ | lb | ⟨lb, fb, gb⟩ | ⟨fb, gb⟩) | _ <;>
      simp only at hstart hagain ⊢
    case Begin.While.Begin.While =>
      obtain ⟨h5, -, -⟩ := h2 (.While fa ga) ga hwa' rfl
      obtain ⟨h6, -, -⟩ := h4 (.While fb gb) gb hwb' rfl
      refine WP.spec_bind (succ_spec ga (by scalar_tac)) fun x hx => ?_
      refine WP.spec_bind (succ_spec gb (by scalar_tac)) fun y hy => ?_
      apply WP.spec_mono (same_meeting_spec a x b y (fun _ => hmet a _ ha (by omega))
        (fun _ => hmet b _ hb (by omega)))
      intro r hr hrt
      have h7 := (hr hrt).2 (by omega)
      rw [hx, hy, Nat.add_sub_cancel, Nat.add_sub_cancel] at h7
      exact ⟨hbt', hagain rfl rfl h7⟩
    case Begin.DynamicWhile.Begin.DynamicWhile =>
      obtain ⟨h5, -, -⟩ := h2 (.DynamicWhile la fa ga) ga hwa' rfl
      obtain ⟨h6, -, -⟩ := h4 (.DynamicWhile lb fb gb) gb hwb' rfl
      refine WP.spec_bind (succ_spec ga (by scalar_tac)) fun x hx => ?_
      refine WP.spec_bind (succ_spec gb (by scalar_tac)) fun y hy => ?_
      apply WP.spec_mono (same_meeting_spec a x b y (fun _ => hmet a _ ha (by omega))
        (fun _ => hmet b _ hb (by omega)))
      intro r hr hrt
      have h7 := (hr hrt).2 (by omega)
      rw [hx, hy, Nat.add_sub_cancel, Nat.add_sub_cancel] at h7
      exact ⟨hbt', hagain rfl rfl h7⟩
    all_goals first
      | (exfalso; simp at hstart; done)
      | (rw [WP.spec_ok]; exact fun _ => ⟨hbt', hagain rfl rfl rfl⟩)

end Checks

end Rime.Graph.Ranks
