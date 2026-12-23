import Rime.Sync.Tickets

/-!
# The attention backward's deterministic dQ takes ticket-ordered turns

A deterministic-dQ backward launches `nx` key tiles times `groups` rows of CTAs. A CTA takes its key tile and group
from its ticket, `t % nx` and `t / nx`; it visits, in order, every query tile its key tile reaches (tile `i` is reached
by the key tiles `lo i ..= hi i`, its static causal, window or full bounds), and takes its turn there at rank
`key - lo i`. So the turn of rank `r` on tile `i` of a group is the CTA of key tile `lo i + r` in that group.

What is proved: these turns are a launch of ticket-ordered turns (`Rime.Sync.Tickets.Turns`) for every grid and every
bounds whose key tiles stay in the grid, so no state the launch reaches is stuck (`deadlock_free`). Trusted: what
`Rime.Sync.Tickets` states it trusts, and that the emitted walk is this one: every reached tile visited, none skipped
(the walk's count is the static bounds alone while the CTA takes turns).
-/

namespace Rime.Sync.AttentionTurns

open Rime.Sync.Tickets

/-- A deterministic-dQ grid: `nx` key tiles, `groups` rows, `nq` query tiles, and the key tiles `lo i ..= hi i` that
reach query tile `i`. -/
structure Grid where
  nx : Nat
  groups : Nat
  nq : Nat
  lo : Nat → Nat
  hi : Nat → Nat
  /-- The key tiles that reach a query tile are in the grid. -/
  hi_lt : ∀ i, hi i < nx

variable (G : Grid)

/-- The key tile a CTA takes from its ticket. -/
def key (t : Nat) : Nat := t % G.nx

/-- The group a CTA takes from its ticket. -/
def group (t : Nat) : Nat := t / G.nx

/-- CTA `t`'s turn on query tile `i`, where its key tile reaches it. -/
def turnAt (t i : Nat) : Option (Nat × Nat) :=
  if G.lo i ≤ key G t ∧ key G t ≤ G.hi i then some (group G t * G.nq + i, key G t - G.lo i) else none

/-- The turns of CTA `t`: on each query tile its key tile reaches, in order, its rank there. -/
def turns (t : Nat) : List (Nat × Nat) := (List.range G.nq).filterMap (turnAt G t)

/-- Whose turn rank `r` of a tile is: the CTA of key tile `lo i + r` in the tile's group. -/
def owner (tile r : Nat) : Nat := (G.lo (tile % G.nq) + r) + G.nx * (tile / G.nq)

theorem mem_turns {t : Nat} {p : Nat × Nat} :
    p ∈ turns G t ↔ ∃ i < G.nq, G.lo i ≤ key G t ∧ key G t ≤ G.hi i ∧
      p = (group G t * G.nq + i, key G t - G.lo i) := by
  unfold turns turnAt
  simp only [List.mem_filterMap, List.mem_range]
  constructor
  · rintro ⟨i, hi, h⟩
    split at h
    · rename_i hc
      exact ⟨i, hi, hc.1, hc.2, (Option.some.inj h).symm⟩
    · exact absurd h (by simp)
  · rintro ⟨i, hi, h1, h2, rfl⟩
    exact ⟨i, hi, by simp [h1, h2]⟩

theorem tile_mod {g i : Nat} (hi : i < G.nq) : (g * G.nq + i) % G.nq = i := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]

theorem tile_div {g i : Nat} (hi : i < G.nq) : (g * G.nq + i) / G.nq = g := by
  have hpos : 0 < G.nq := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hi, Nat.zero_add]

/-- The turns of a deterministic-dQ grid are a launch of ticket-ordered turns. -/
def toTurns : Turns where
  n := G.nx * G.groups
  turns := turns G
  owner := owner G
  nodup := by
    intro t
    apply List.Nodup.filterMap _ List.nodup_range
    intro a a' b ha ha'
    unfold turnAt at ha ha'
    split at ha <;> split at ha'
    · simp only [Option.mem_def, Option.some.injEq] at ha ha'
      have := congrArg Prod.fst (ha.trans ha'.symm)
      simp at this
      exact this
    all_goals simp at ha ha'
  own := by
    intro t _ p hp
    obtain ⟨i, hi, h1, _, rfl⟩ := (mem_turns G).mp hp
    simp only [owner, tile_mod G hi, tile_div G hi]
    unfold key at h1
    unfold key group
    have := Nat.mod_add_div t G.nx
    omega
  lower := by
    intro t _ p hp r hr
    obtain ⟨i, hi, h1, h2, rfl⟩ := (mem_turns G).mp hp
    simp only [owner, tile_mod G hi, tile_div G hi] at hr ⊢
    have hx := G.hi_lt i
    have hkey : key G t < G.nx := Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) hx)
    have hdiv := Nat.mod_add_div t G.nx
    unfold key group at *
    refine ⟨by omega, ?_⟩
    -- The CTA of key tile `lo i + r` in the same group visits tile `i` at rank `r`.
    apply (mem_turns G).mpr
    have hnx : 0 < G.nx := Nat.lt_of_le_of_lt (Nat.zero_le _) hx
    have hk : (G.lo i + r + G.nx * (t / G.nx)) % G.nx = G.lo i + r := by
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    have hg : (G.lo i + r + G.nx * (t / G.nx)) / G.nx = t / G.nx := by
      rw [Nat.add_mul_div_left _ _ hnx, Nat.div_eq_of_lt (by omega), Nat.zero_add]
    refine ⟨i, hi, ?_, ?_, ?_⟩
    · unfold key; rw [hk]; omega
    · unfold key; rw [hk]; omega
    · unfold key group; rw [hk, hg]; simp

/-- No state a deterministic-dQ launch reaches is stuck: while a CTA has turns left, the lowest such CTA may take its
next one. -/
theorem deadlock_free {s : State} (h : Reach (toTurns G) s)
    (hleft : ∃ t < G.nx * G.groups, s.taken t < (turns G t).length) :
    ∃ t < G.nx * G.groups, Enabled (toTurns G) s t :=
  Rime.Sync.Tickets.deadlock_free (toTurns G) h hleft

end Rime.Sync.AttentionTurns
