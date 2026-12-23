import Mathlib.Data.Nat.Find
import Mathlib.Data.List.Nodup

/-!
# Ticket-ordered turns are free of deadlock

The deterministic dQ of attention's backward (`rime-ptx` `attention/bwd.rs`: `emit_ticket`, `emit_turn_wait`,
`emit_turn_end`) adds its partials of each query tile in a fixed order across CTAs. A CTA draws a ticket
(`atom.add` on a zeroed global counter), so tickets are in the order CTAs start, and takes its place in the grid from it.
On each tile it reaches it waits until the tile's counter equals its rank there, adds, and releases the next rank. Every
lower rank on a tile belongs to a lower ticket.

Here the CTAs are numbered by their tickets. What is proved, for every launch and trip count: in every state the turns
can reach, while a CTA has turns left, the lowest such CTA can take its next one. So no state of the launch is stuck.

Assumed, not proved:
- the emitted code is this protocol: the turn's `ld.acquire` spin, the adds, and the `st.release` of rank + 1, printed
  from the kernel's statements, with every coordinate a CTA uses taken from its ticket;
- the ticket and the tiles' counters are distinct words, zero at launch, as every caller passes them, and neither a
  ticket, a counter nor an address computed from them wraps;
- the draw's atomic add hands out distinct consecutive tickets, and a released counter becomes visible to the spin
  that acquires it;
- the GPU's scheduling: a CTA that has started keeps being scheduled until it exits, its warps passing every barrier
  they all reach. A ticket below another belongs to a CTA that has started, so the lowest CTA with turns left runs.
-/

namespace Rime.Sync.Tickets

/-- A launch of ticket-ordered turns: `n` CTAs, numbered by their tickets. -/
structure Turns where
  n : Nat
  /-- The turns CTA `t` takes, in order: each a tile and its rank on the tile. -/
  turns : Nat → List (Nat × Nat)
  /-- On each tile, whose turn each rank is. -/
  owner : Nat → Nat → Nat
  /-- A CTA takes each of its turns once. -/
  nodup : ∀ t, (turns t).Nodup
  /-- Every turn a CTA takes is its own. -/
  own : ∀ t < n, ∀ p ∈ turns t, owner p.1 p.2 = t
  /-- Every lower rank on a tile is a lower ticket's turn, and it takes it. -/
  lower : ∀ t < n, ∀ p ∈ turns t, ∀ r < p.2, owner p.1 r < t ∧ (p.1, r) ∈ turns (owner p.1 r)

/-- A state of the launch: how many of its turns each CTA has taken, and each tile's counter. -/
structure State where
  taken : Nat → Nat
  turn : Nat → Nat

variable (T : Turns)

/-- Whether CTA `t` has taken its turn of rank `r` on tile `i` in `s`. -/
def Taken (s : State) (t i r : Nat) : Prop := (i, r) ∈ (T.turns t).take (s.taken t)

/-- What a reachable state holds: a CTA has taken no more turns than it has, and on each tile the ranks taken are
exactly those below its counter. -/
def Inv (s : State) : Prop :=
  (∀ t, s.taken t ≤ (T.turns t).length) ∧ ∀ i r, r < s.turn i ↔ Taken T s (T.owner i r) i r

/-- CTA `t` may take its next turn: it has one, and the tile's counter is its rank. -/
def Enabled (s : State) (t : Nat) : Prop :=
  ∃ p, (T.turns t)[s.taken t]? = some p ∧ s.turn p.1 = p.2

/-- The state after CTA `t` takes its next turn `p`: one more turn taken, and the tile's counter at the next rank. -/
def step (s : State) (t : Nat) (p : Nat × Nat) : State :=
  { taken := fun u => if u = t then s.taken t + 1 else s.taken u
    turn := fun i => if i = p.1 then p.2 + 1 else s.turn i }

/-- The states the launch reaches from zeroed counters, each step taken by a CTA that may. -/
inductive Reach : State → Prop
  | start : Reach ⟨fun _ => 0, fun _ => 0⟩
  | next {s t p} : Reach s → t < T.n → (T.turns t)[s.taken t]? = some p → s.turn p.1 = p.2 →
      Reach (step s t p)

theorem inv_start : Inv T ⟨fun _ => 0, fun _ => 0⟩ := by
  refine ⟨fun _ => Nat.zero_le _, fun i r => ?_⟩
  simp [Taken]

theorem take_succ_of_get {xs : List (Nat × Nat)} {k : Nat} {p : Nat × Nat} (h : xs[k]? = some p) :
    xs.take (k + 1) = xs.take k ++ [p] := by
  rw [List.take_add_one, h]
  rfl

theorem inv_step {s : State} {t : Nat} {p : Nat × Nat} (ht : t < T.n) (hp : (T.turns t)[s.taken t]? = some p)
    (hturn : s.turn p.1 = p.2) (hs : Inv T s) : Inv T (step s t p) := by
  obtain ⟨hlen, hrank⟩ := hs
  have hmem : p ∈ T.turns t := List.mem_of_getElem? hp
  have howner : T.owner p.1 p.2 = t := T.own t ht p hmem
  have hlt : s.taken t < (T.turns t).length := by
    rcases (List.getElem?_eq_some_iff.mp hp) with ⟨h, _⟩
    exact h
  have takenT : (step s t p).taken t = s.taken t + 1 := by simp [step]
  have takenU : ∀ u, u ≠ t → (step s t p).taken u = s.taken u := fun u hu => by simp [step, hu]
  refine ⟨fun u => ?_, fun i r => ?_⟩
  · by_cases hu : u = t
    · subst hu; rw [takenT]; omega
    · rw [takenU u hu]; exact hlen u
  · -- What `t` has taken grows by `p` alone.
    have grow : ∀ u q, (q ∈ (T.turns u).take ((step s t p).taken u)) ↔
        (q ∈ (T.turns u).take (s.taken u) ∨ (u = t ∧ q = p)) := by
      intro u q
      by_cases hu : u = t
      · subst hu
        rw [takenT, take_succ_of_get hp, List.mem_append, List.mem_singleton]
        simp
      · rw [takenU u hu]
        simp [hu]
    unfold Taken
    rw [grow]
    by_cases hi : i = p.1
    · subst hi
      have hturnP : (step s t p).turn p.1 = p.2 + 1 := by simp [step]
      rw [hturnP]
      by_cases hr : r = p.2
      · subst hr
        constructor
        · intro _; exact Or.inr ⟨howner, rfl⟩
        · intro _; omega
      · constructor
        · intro h
          have : r < p.2 := by omega
          have := (hrank p.1 r).mp (by omega)
          exact Or.inl this
        · intro h
          rcases h with h | ⟨_, h⟩
          · have := (hrank p.1 r).mpr h; omega
          · exact absurd (congrArg Prod.snd h) hr
    · have hturn' : (step s t p).turn i = s.turn i := by simp [step, hi]
      rw [hturn']
      constructor
      · intro h; exact Or.inl ((hrank i r).mp h)
      · intro h
        rcases h with h | ⟨_, h⟩
        · exact (hrank i r).mpr h
        · exact absurd (congrArg Prod.fst h) hi

theorem inv_of_reach {s : State} (h : Reach T s) : Inv T s := by
  induction h with
  | start => exact inv_start T
  | next _ ht hp hturn ih => exact inv_step T ht hp hturn ih

/-- In a state that holds the invariant, where every CTA below `t` has taken all its turns, `t` may take its next one. -/
theorem enabled_of_lower_done {s : State} {t : Nat} (hs : Inv T s) (ht : t < T.n)
    (hleft : s.taken t < (T.turns t).length)
    (hdone : ∀ u < t, s.taken u = (T.turns u).length) : Enabled T s t := by
  obtain ⟨_, hrank⟩ := hs
  obtain ⟨p, hp⟩ : ∃ p, (T.turns t)[s.taken t]? = some p := ⟨_, List.getElem?_eq_getElem hleft⟩
  refine ⟨p, hp, ?_⟩
  have hmem : p ∈ T.turns t := List.mem_of_getElem? hp
  have howner : T.owner p.1 p.2 = t := T.own t ht p hmem
  -- Every lower rank is taken: its CTA is lower, so done.
  have below : ∀ r < p.2, r < s.turn p.1 := by
    intro r hr
    obtain ⟨hlow, hin⟩ := T.lower t ht p hmem r hr
    apply (hrank p.1 r).mpr
    unfold Taken
    rw [hdone _ hlow, List.take_length]
    exact hin
  -- The own rank is not taken yet: it is the next of `t`'s turns, which are all apart.
  have notyet : ¬ p.2 < s.turn p.1 := by
    intro h
    have htaken := (hrank p.1 p.2).mp h
    unfold Taken at htaken
    rw [howner] at htaken
    have hnd := T.nodup t
    have hnot : p ∉ (T.turns t).take (s.taken t) := by
      intro hin
      obtain ⟨j, hj, hjeq⟩ := List.mem_take_iff_getElem.mp hin
      obtain ⟨_, hk⟩ := List.getElem?_eq_some_iff.mp hp
      have hjk : j = s.taken t := (List.Nodup.getElem_inj_iff hnd).mp (hjeq.trans hk.symm)
      omega
    exact hnot htaken
  rcases Nat.lt_or_ge p.2 (s.turn p.1) with h | h
  · exact absurd h notyet
  · rcases Nat.eq_zero_or_pos p.2 with h0 | h0
    · omega
    · have := below (p.2 - 1) (by omega); omega

/-- No reachable state is stuck: while a CTA has turns left, the lowest such CTA may take its next one. -/
theorem deadlock_free {s : State} (h : Reach T s) (hleft : ∃ t < T.n, s.taken t < (T.turns t).length) :
    ∃ t < T.n, Enabled T s t := by
  have hs := inv_of_reach T h
  classical
  let P := fun t => t < T.n ∧ s.taken t < (T.turns t).length
  have hex : ∃ t, P t := let ⟨t, ht, hl⟩ := hleft; ⟨t, ht, hl⟩
  let t := Nat.find hex
  have ht : P t := Nat.find_spec hex
  refine ⟨t, ht.1, enabled_of_lower_done T hs ht.1 ht.2 fun u hu => ?_⟩
  have hnot : ¬ P u := Nat.find_min hex hu
  have hlen := hs.1 u
  have : u < T.n := Nat.lt_trans hu ht.1
  simp only [P, not_and, not_lt] at hnot
  exact Nat.le_antisymm hlen (hnot this)

end Rime.Sync.Tickets
