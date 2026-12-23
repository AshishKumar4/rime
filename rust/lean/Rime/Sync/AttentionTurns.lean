import Rime.Sync.Tickets

/-!
# The attention backward's deterministic dQ takes ticket-ordered turns

A deterministic-dQ backward launches `groups` rows of `nx` CTAs, `stride` to a key tile: one, or two where a key
tile's `dK` and `dV` are CTAs apart (`dK`'s first). A CTA takes its place in its row and its row from its ticket,
`x = t % nx` and `t / nx`; the first CTA of a key tile (`x % stride = 0`) takes key tile `x / stride` and the turns,
the others none. It visits, in order, every query tile its key tile reaches (tile `i` is reached by the key tiles
`lo i ..= hi i`, its static causal, window or full bounds), and takes its turn there at rank `key - lo i`. So the turn
of rank `r` on tile `i` of a row is the first CTA of key tile `lo i + r` in that row. Where a row's counters span several
query heads (a kv head's group), `nq` counts the tiles of all of them, numbered in the order every CTA visits them.

The emitter numbers a row's counters its own way: in a BSHD layout, row `y + ny * z` of the tickets is kv row
`y * Hkv + z`, and its tile `(head, tq)` is counter `(kv_row * gqa + head) * Sq + tq`. That is a renaming of the rows
and tiles here, one to one while no index wraps, so the protocol and what is proved of it are the same.

What is proved: these turns are a launch of ticket-ordered turns (`Rime.Sync.Tickets.Turns`) for every grid and every
bounds whose key tiles stay in the grid, so no state the launch reaches is stuck (`deadlock_free`). Assumed: what
`Rime.Sync.Tickets` assumes, and that the emitted walk is this one: every reached tile visited, none skipped (the
walk's count is the static bounds alone while the CTA takes turns). This is the protocol's design; the emitter that
prints it is not yet on main, and it has to take every coordinate from its ticket.
-/

namespace Rime.Sync.AttentionTurns

open Rime.Sync.Tickets

/-- A deterministic-dQ grid: rows of `nx` CTAs, `stride` to a key tile, `groups` rows, `nq` query tiles, and the key
tiles `lo i ..= hi i` that reach query tile `i`. -/
structure Grid where
  nx : Nat
  stride : Nat
  groups : Nat
  nq : Nat
  lo : Nat → Nat
  hi : Nat → Nat
  stride_pos : 0 < stride
  /-- The key tiles that reach a query tile are in the row. -/
  hi_lt : ∀ i, stride * hi i < nx

variable (G : Grid)

/-- The key tile a CTA takes from its ticket. -/
def key (t : Nat) : Nat := t % G.nx / G.stride

/-- The group a CTA takes from its ticket. -/
def group (t : Nat) : Nat := t / G.nx

/-- CTA `t`'s turn on query tile `i`, where it is its key tile's first CTA and its key tile reaches the query tile. -/
def turnAt (t i : Nat) : Option (Nat × Nat) :=
  if t % G.nx % G.stride = 0 ∧ G.lo i ≤ key G t ∧ key G t ≤ G.hi i then
    some (group G t * G.nq + i, key G t - G.lo i)
  else none

/-- The turns of CTA `t`: on each query tile its key tile reaches, in order, its rank there. -/
def turns (t : Nat) : List (Nat × Nat) := (List.range G.nq).filterMap (turnAt G t)

/-- Whose turn rank `r` of a tile is: the first CTA of key tile `lo i + r` in the tile's row. -/
def owner (tile r : Nat) : Nat := G.stride * (G.lo (tile % G.nq) + r) + G.nx * (tile / G.nq)

theorem mem_turns {t : Nat} {p : Nat × Nat} :
    p ∈ turns G t ↔ ∃ i < G.nq, t % G.nx % G.stride = 0 ∧ G.lo i ≤ key G t ∧ key G t ≤ G.hi i ∧
      p = (group G t * G.nq + i, key G t - G.lo i) := by
  unfold turns turnAt
  simp only [List.mem_filterMap, List.mem_range]
  constructor
  · rintro ⟨i, hi, h⟩
    split at h
    · rename_i hc
      exact ⟨i, hi, hc.1, hc.2.1, hc.2.2, (Option.some.inj h).symm⟩
    · exact absurd h (by simp)
  · rintro ⟨i, hi, h0, h1, h2, rfl⟩
    exact ⟨i, hi, by simp [h0, h1, h2]⟩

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
    obtain ⟨i, hi, h0, h1, _, rfl⟩ := (mem_turns G).mp hp
    simp only [owner, tile_mod G hi, tile_div G hi]
    rw [Nat.add_sub_of_le h1]
    unfold key group
    rw [Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h0)]
    exact Nat.mod_add_div t G.nx
  lower := by
    intro t _ p hp r hr
    obtain ⟨i, hi, h0, h1, h2, rfl⟩ := (mem_turns G).mp hp
    simp only [owner, tile_mod G hi, tile_div G hi] at hr ⊢
    unfold key group at *
    have hs := G.stride_pos
    have hx := G.hi_lt i
    have hsx : G.stride * (t % G.nx / G.stride) = t % G.nx := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h0)
    have hlt : G.stride * (G.lo i + r) < G.stride * (t % G.nx / G.stride) :=
      Nat.mul_lt_mul_of_pos_left (by omega) hs
    have hle : G.stride * (G.lo i + r) ≤ G.stride * G.hi i := Nat.mul_le_mul_left _ (by omega)
    have hdiv := Nat.mod_add_div t G.nx
    refine ⟨by omega, ?_⟩
    -- The first CTA of key tile `lo i + r` in the same row visits tile `i` at rank `r`.
    apply (mem_turns G).mpr
    have hnx : 0 < G.nx := by omega
    have hk : (G.stride * (G.lo i + r) + G.nx * (t / G.nx)) % G.nx = G.stride * (G.lo i + r) := by
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    have hg : (G.stride * (G.lo i + r) + G.nx * (t / G.nx)) / G.nx = t / G.nx := by
      rw [Nat.add_mul_div_left _ _ hnx, Nat.div_eq_of_lt (by omega), Nat.zero_add]
    have hq : G.stride * (G.lo i + r) / G.stride = G.lo i + r := Nat.mul_div_cancel_left _ hs
    refine ⟨i, hi, ?_, ?_, ?_, ?_⟩
    · rw [hk]; exact Nat.mul_mod_right _ _
    · unfold key; rw [hk, hq]; omega
    · unfold key; rw [hk, hq]; omega
    · unfold key group; rw [hk, hg, hq]; simp

/-- No state a deterministic-dQ launch reaches is stuck: while a CTA has turns left, the lowest such CTA may take its
next one. -/
theorem deadlock_free {s : State} (h : Reach (toTurns G) s)
    (hleft : ∃ t < G.nx * G.groups, s.taken t < (turns G t).length) :
    ∃ t < G.nx * G.groups, Enabled (toTurns G) s t :=
  Rime.Sync.Tickets.deadlock_free (toTurns G) h hleft

end Rime.Sync.AttentionTurns
