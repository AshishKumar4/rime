module
public import Mathlib.Data.List.Induction
public import Mathlib.Order.Interval.Finset.Nat
public import Mathlib.Logic.Function.Basic
import Mathlib.Tactic.ByContra
import Mathlib.Tactic.Push
@[expose] public section

/-!
# Ranks that run their schedules together

The model (`Step`): each rank goes through its own schedule, a list of collectives and of loops around them.
A collective happens once every rank of its group is at it, and nothing else makes a rank wait. A loop takes
a number of turns, or goes on while a word is not zero, which the last collective at a place left there. Any
rank may go first, and a collective leaves any words, but some leave the same one on all their ranks.

`never_stuck`: where the events of all ranks can be numbered so that the numbers rise along each rank, every
rank of a collective's group has an event of its number, and events of one number are the same event, in loops
that started at events of one number (`Meetings`), no state the ranks can come to is stuck: all are done, or one
can go on.

A collective that happens is named by its loops, each the number of its start and the turn it is in, and its own
number. By that name ranks go through theirs in one order, and take the same turns (`Meetings.transfer`), as they
look at the same words. So of all the ranks that wait, one whose collective is first has its group there.
-/

namespace Rime.Graph.Ranks

/-! ## The model -/

/-- How many turns a loop takes. -/
inductive Turns
  /-- So many. -/
  | count (n : ℕ)
  /-- At most one turn, entered if the word at `first` before it is not zero. -/
  | if_ (first : ℕ)
  /-- At most one turn, entered if the word at `first` before it equals `arm`. -/
  | case_ (first arm : ℕ)
  /-- As many turns as the word at `limit` before it (invariant across turns). -/
  | dynamicCount (limit : ℕ)
  /-- Up to the word at `limit` before it turns while the early-exit word stays zero:
  `first` before turn 0, `again` after each turn. -/
  | dynamicWhile (limit first again : ℕ)
  /-- As long as the word at an event is not zero: at `first` before the first turn, at `again` after each. -/
  | while_ (first again : ℕ)

/-- An event of a rank's schedule, `D` being all that tells one collective from another. -/
inductive Event (D : Type)
  | collective (d : D)
  | start (t : Turns)
  | stop

/-- How far a rank has come. -/
structure Rank where
  /-- The event it is at. -/
  at_ : ℕ
  /-- The loops it is in, the innermost first: where each starts, and the turns before this one. -/
  loops : List (ℕ × ℕ)
  /-- What each event left when it last happened. -/
  words : ℕ → ℕ

/-- The event after the stop of a loop, from event `i` on, `o` loops being open. -/
def close {D : Type} : List (Event D) → ℕ → ℕ → ℕ
  | [], _, i => i
  | .start _ :: l, o, i => close l (o + 1) (i + 1)
  | .stop :: l, o, i => if o ≤ 1 then i + 1 else close l (o - 1) (i + 1)
  | .collective _ :: l, o, i => close l o (i + 1)

/-- Whether a loop takes another turn after `k`. -/
def takes (words : ℕ → ℕ) (k : ℕ) : Turns → Bool
  | .count n => decide (k < n)
  | .if_ first => decide (k = 0) && (words first != 0)
  | .case_ first arm => decide (k = 0) && decide (words first = arm)
  | .dynamicCount limit => decide (k < words limit)
  | .dynamicWhile limit first again =>
      decide (k < words limit) && decide (words (if k = 0 then first else again) = 0)
  | .while_ first again => words (if k = 0 then first else again) != 0

/-- What a rank does by itself: it goes into a loop or past it, or to the loop's next turn or out of it. -/
def next {D : Type} (s : List (Event D)) (x : Rank) : Option Rank :=
  match s[x.at_]? with
  | some (.start t) =>
    if takes x.words 0 t then some ⟨x.at_ + 1, (x.at_, 0) :: x.loops, x.words⟩
    else some ⟨close (s.drop x.at_) 0 x.at_, x.loops, x.words⟩
  | some .stop =>
    match x.loops with
    | (b, k) :: rest =>
      match s[b]? with
      | some (.start t) =>
        if takes x.words (k + 1) t then some ⟨b + 1, (b, k + 1) :: rest, x.words⟩
        else some ⟨x.at_ + 1, rest, x.words⟩
      | _ => none
    | [] => none
  | _ => none

section Model

variable {D : Type} (ranks : D → List ℕ) (agrees : D → Prop) (n : ℕ) (S : ℕ → List (Event D))

/-- One rank goes on by itself, or a collective happens, and leaves a word on each of its ranks: the same on all
of them where it `agrees`. -/
inductive Step : (ℕ → Rank) → (ℕ → Rank) → Prop
  | alone {s : ℕ → Rank} {r : ℕ} {x : Rank} : r < n → next (S r) (s r) = some x →
      Step s (Function.update s r x)
  | meet {s : ℕ → Rank} (d : D) (w : ℕ → ℕ) : ranks d ≠ [] →
      (∀ r ∈ ranks d, r < n ∧ (S r)[(s r).at_]? = some (.collective d)) →
      (agrees d → ∀ r ∈ ranks d, ∀ q ∈ ranks d, w r = w q) →
      Step s fun r => if r ∈ ranks d then
        ⟨(s r).at_ + 1, (s r).loops, Function.update (s r).words (s r).at_ (w r)⟩ else s r

/-- The states the ranks can come to, whatever words are there at first. -/
inductive Reachable : (ℕ → Rank) → Prop
  | start {s : ℕ → Rank} : (∀ r, (s r).at_ = 0 ∧ (s r).loops = []) → Reachable s
  | step {s s' : ℕ → Rank} : Reachable s → Step ranks agrees n S s s' → Reachable s'

/-- A posted rank can be waiting on its stream (including a flag read). A
rank with no pending event can submit independently even if all other launchers
wait. Local work and callbacks are assumed to return. Device progress clears
the pending events of precisely the advancing ranks. -/
inductive Hosted : (ℕ → Rank) → (ℕ → Prop) → (ℕ → Rank) → (ℕ → Prop) → Prop
  | submit {s : ℕ → Rank} {posted : ℕ → Prop} (r : ℕ) :
      r < n → (s r).at_ ≠ (S r).length → ¬ posted r →
      Hosted s posted s (fun q => posted q ∨ q = r)
  | finish {s s' : ℕ → Rank} {posted : ℕ → Prop} :
      Step ranks agrees n S s s' →
      (∀ r < n, s r ≠ s' r → posted r) →
      Hosted s posted s' (fun r => posted r ∧ s r = s' r)

/-- A host transition preserves reachability of the underlying rank state. -/
theorem hosted_reachable {s s' : ℕ → Rank} {p p' : ℕ → Prop}
    (hs : Reachable ranks agrees n S s) (go : Hosted ranks agrees n S s p s' p') :
    Reachable ranks agrees n S s' := by
  cases go with
  | submit => exact hs
  | finish step _ => exact .step hs step

/-- Any device step can either run or has an independently runnable submitter. -/
theorem hosted_progress {s s' : ℕ → Rank} (posted : ℕ → Prop)
    (go : Step ranks agrees n S s s') :
    ∃ nextRank nextPosted, Hosted ranks agrees n S s posted nextRank nextPosted := by
  by_cases ready : ∀ r < n, s r ≠ s' r → posted r
  · exact ⟨_, _, .finish go ready⟩
  push Not at ready
  obtain ⟨r, hr, changes, missing⟩ := ready
  refine ⟨_, _, .submit r hr ?_ missing⟩
  intro done
  have endOfRank : (S r)[(s r).at_]? = none := by simp [done]
  cases go with
  | @alone q x _ step =>
    by_cases h : r = q
    · subst q
      simp [next, endOfRank] at step
    · exact changes (by simp [h])
  | meet d _ _ members _ =>
    by_cases h : r ∈ ranks d
    · have atEvent := (members r h).2
      rw [endOfRank] at atEvent
      contradiction
    · exact changes (by simp [h])

end Model

/-! ## What numbers the events must have -/

/-- `inside e` is the start of the innermost loop that event `e` is in: a start is not in its loop, a stop is. -/
structure WellNested {D : Type} (agrees : D → Prop) (s : List (Event D)) (inside : ℕ → Option ℕ) :
    Prop where
  first : inside 0 = none
  collective : ∀ e d, s[e]? = some (.collective d) → inside (e + 1) = inside e
  start : ∀ e t, s[e]? = some (.start t) → inside (e + 1) = some e
  stop : ∀ e, s[e]? = some .stop → ∃ b, inside e = some b ∧ inside (e + 1) = inside b
  last : inside s.length = none
  /-- The word a loop looks at first was left right before it, by a collective that agrees. -/
  word : ∀ b f g, s[b]? = some (.start (.while_ f g)) →
    f < b ∧ inside f = inside b ∧ ∃ d, s[f]? = some (Event.collective d) ∧ agrees d
  /-- The word a one-shot conditional looks at was left right before it, by a collective that agrees. -/
  if_word : ∀ b f, s[b]? = some (.start (.if_ f)) →
    f < b ∧ inside f = inside b ∧ ∃ d, s[f]? = some (Event.collective d) ∧ agrees d
  /-- The word a switch/else arm looks at was left right before it, by a collective that agrees. -/
  case_word : ∀ b f a, s[b]? = some (.start (.case_ f a)) →
    f < b ∧ inside f = inside b ∧ ∃ d, s[f]? = some (Event.collective d) ∧ agrees d
  /-- The count word of a dynamic-count loop was left right before it, by a collective that agrees. -/
  dyn_count_word : ∀ b l, s[b]? = some (.start (.dynamicCount l)) →
    l < b ∧ inside l = inside b ∧ ∃ d, s[l]? = some (Event.collective d) ∧ agrees d
  /-- The limit and initial early-exit words of a dynamic-while loop were left right before it. -/
  dyn_while_word : ∀ b l f g, s[b]? = some (.start (.dynamicWhile l f g)) →
    (l < b ∧ inside l = inside b ∧ ∃ d, s[l]? = some (Event.collective d) ∧ agrees d) ∧
    (f < b ∧ inside f = inside b ∧ ∃ d, s[f]? = some (Event.collective d) ∧ agrees d)
  /-- The word it looks at again was left right in it. -/
  again : ∀ e b f g, s[e]? = some .stop → inside e = some b → s[b]? = some (.start (.while_ f g)) →
    g < e ∧ inside g = some b ∧ ∃ d, s[g]? = some (Event.collective d) ∧ agrees d
  /-- The early-exit word a dynamic-while loop looks at again was left right in it. -/
  dyn_while_again : ∀ e b l f g, s[e]? = some .stop → inside e = some b →
    s[b]? = some (.start (.dynamicWhile l f g)) →
    g < e ∧ inside g = some b ∧ ∃ d, s[g]? = some (Event.collective d) ∧ agrees d

/-- Loops of as many turns: of one count, or that look at words left at events of one number. -/
def SameTurns (m m' : ℕ → ℕ) : Turns → Turns → Prop
  | .count k, .count k' => k = k'
  | .if_ f, .if_ f' => m f = m' f'
  | .case_ f a, .case_ f' a' => a = a' ∧ m f = m' f'
  | .dynamicCount l, .dynamicCount l' => m l = m' l'
  | .dynamicWhile l f g, .dynamicWhile l' f' g' => m l = m' l' ∧ m f = m' f' ∧ m g = m' g'
  | .while_ f g, .while_ f' g' => m f = m' f' ∧ m g = m' g'
  | _, _ => False

/-- A numbering of all ranks' events by which they meet. The number after a rank's last event is above its
others. -/
structure Meetings {D : Type} (ranks : D → List ℕ) (n : ℕ) (S : ℕ → List (Event D))
    (inside : ℕ → ℕ → Option ℕ) (met : ℕ → ℕ → ℕ) : Prop where
  rises : ∀ r < n, ∀ e e', e < e' → e' ≤ (S r).length → met r e < met r e'
  mine : ∀ r < n, ∀ (e : ℕ) (d : D), (S r)[e]? = some (Event.collective d) → r ∈ ranks d
  all : ∀ r < n, ∀ (e : ℕ) (d : D), (S r)[e]? = some (Event.collective d) → ∀ q ∈ ranks d,
    q < n ∧ ∃ e' < (S q).length, met q e' = met r e
  collective : ∀ r < n, ∀ q < n, ∀ e < (S r).length, ∀ e' < (S q).length, met r e = met q e' →
    ∀ d, (S r)[e]? = some (.collective d) → (S q)[e']? = some (.collective d)
  start : ∀ r < n, ∀ q < n, ∀ e < (S r).length, ∀ e' < (S q).length, met r e = met q e' →
    ∀ t, (S r)[e]? = some (.start t) →
      ∃ t', (S q)[e']? = some (.start t') ∧ SameTurns (met r) (met q) t t'
  outside : ∀ r < n, ∀ q < n, ∀ e < (S r).length, ∀ e' < (S q).length, met r e = met q e' →
    inside r e = none → inside q e' = none
  inside : ∀ r < n, ∀ q < n, ∀ e < (S r).length, ∀ e' < (S q).length, met r e = met q e' →
    ∀ b, inside r e = some b → ∃ b', inside q e' = some b' ∧ met r b = met q b'

/-! ## An order of names -/

/-- Lists by their first difference, a list before those that go on from it. -/
def Less : List ℕ → List ℕ → Prop
  | _, [] => False
  | [], _ :: _ => True
  | a :: l, b :: r => a < b ∨ a = b ∧ Less l r

theorem not_less_nil (l : List ℕ) : ¬ Less l [] := by cases l <;> exact id

theorem less_irrefl : ∀ l : List ℕ, ¬ Less l l
  | [] => id
  | a :: l => by
    rintro (h | ⟨-, h⟩)
    · exact lt_irrefl _ h
    · exact less_irrefl l h

theorem less_trans : ∀ {a b c : List ℕ}, Less a b → Less b c → Less a c
  | a, [], _, h, _ => absurd h (not_less_nil a)
  | _, b :: l, [], _, h => absurd h (not_less_nil (b :: l))
  | [], _ :: _, _ :: _, _, _ => trivial
  | x :: a, y :: b, z :: c, h, h' => by
    rcases h with h | ⟨rfl, h⟩ <;> rcases h' with h' | ⟨rfl, h'⟩
    · exact .inl (lt_trans h h')
    · exact .inl h
    · exact .inl h'
    · exact .inr ⟨rfl, less_trans h h'⟩

theorem less_total : ∀ a b : List ℕ, Less a b ∨ a = b ∨ Less b a
  | [], [] => .inr (.inl rfl)
  | [], _ :: _ => .inl trivial
  | _ :: _, [] => .inr (.inr trivial)
  | x :: a, y :: b => by
    rcases lt_trichotomy x y with h | rfl | h
    · exact .inl (.inl h)
    · rcases less_total a b with h | rfl | h
      · exact .inl (.inr ⟨rfl, h⟩)
      · exact .inr (.inl rfl)
      · exact .inr (.inr (.inr ⟨rfl, h⟩))
    · exact .inr (.inr (.inl h))

theorem less_append (p : List ℕ) {a b : List ℕ} : Less (p ++ a) (p ++ b) ↔ Less a b := by
  induction p with
  | nil => exact Iff.rfl
  | cons x p ih =>
    show (x < x ∨ x = x ∧ Less (p ++ a) (p ++ b)) ↔ _
    rw [ih]
    exact ⟨fun h => h.elim (fun h => absurd h (lt_irrefl _)) fun h => h.2, fun h => .inr ⟨rfl, h⟩⟩

/-- Of finitely many, one that none is before. -/
theorem exists_least (p : ℕ → Prop) (key : ℕ → List ℕ) : ∀ n : ℕ, (∃ r < n, p r) →
    ∃ r < n, p r ∧ ∀ q < n, p q → ¬ Less (key q) (key r)
  | 0, ⟨_, h, _⟩ => absurd h (Nat.not_lt_zero _)
  | n + 1, ⟨r, hr, hp⟩ => by
    by_cases h : ∃ r < n, p r
    · obtain ⟨a, ha, hpa, hmin⟩ := exists_least p key n h
      by_cases hn : p n ∧ Less (key n) (key a)
      · refine ⟨n, Nat.lt_succ_self n, hn.1, fun q hq hpq hless => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hq with h1 | rfl
        · exact hmin q h1 hpq (less_trans hless hn.2)
        · exact less_irrefl _ hless
      · refine ⟨a, Nat.lt_succ_of_lt ha, hpa, fun q hq hpq hless => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.mp hq with h1 | rfl
        · exact hmin q h1 hpq hless
        · exact hn ⟨hpq, hless⟩
    · have h1 : r = n := by
        rcases Nat.lt_succ_iff_lt_or_eq.mp hr with h1 | h1
        · exact absurd ⟨r, h1, hp⟩ h
        · exact h1
      subst h1
      refine ⟨r, hr, hp, fun q hq hpq hless => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hq with h1 | rfl
      · exact h ⟨q, h1, hpq⟩
      · exact less_irrefl _ hless

/-! ## Loops of one rank -/

section Nest

variable {D : Type} {agrees : D → Prop} {s : List (Event D)} {inside : ℕ → Option ℕ}

theorem lt_length {e : ℕ} {v : Event D} (h : s[e]? = some v) : e < s.length := by
  by_contra h1
  rw [List.getElem?_eq_none (by omega)] at h
  cases h

theorem exists_event {e : ℕ} (h : e < s.length) : ∃ v, s[e]? = some v :=
  ⟨_, List.getElem?_eq_getElem h⟩

/-- What an event is in starts before it, and is a loop. -/
theorem WellNested.starts (h : WellNested agrees s inside) : ∀ e ≤ s.length, ∀ b, inside e = some b →
    b < e ∧ ∃ t, s[b]? = some (.start t) := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
    intro he b hb
    rcases e with _ | e
    · rw [h.first] at hb
      cases hb
    obtain ⟨v, hv⟩ := exists_event (s := s) (e := e) (by omega)
    cases v with
    | collective d =>
      rw [h.collective e d hv] at hb
      obtain ⟨h1, h2⟩ := ih e (by omega) (by omega) b hb
      exact ⟨by omega, h2⟩
    | start t =>
      rw [h.start e t hv] at hb
      cases hb
      exact ⟨by omega, t, hv⟩
    | stop =>
      obtain ⟨c, h1, h2⟩ := h.stop e hv
      rw [h2] at hb
      obtain ⟨h3, -⟩ := ih e (by omega) (by omega) c h1
      obtain ⟨h4, h5⟩ := ih c (by omega) (by omega) b hb
      exact ⟨by omega, h5⟩

/-- After a loop's stop, events are in loops that start later still, or before it. -/
theorem WellNested.after (h : WellNested agrees s inside) {g b : ℕ} (hg : s[g]? = some .stop)
    (hb : inside g = some b) : ∀ e, g < e → e ≤ s.length → ∀ y, inside e = some y → g < y ∨ y < b := by
  have hgl := lt_length hg
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
    intro hge he y hy
    rcases e with _ | e
    · omega
    obtain ⟨v, hv⟩ := exists_event (s := s) (e := e) (by omega)
    rcases Nat.lt_or_ge g e with h1 | h1
    · cases v with
      | collective d =>
        rw [h.collective e d hv] at hy
        exact ih e (by omega) h1 (by omega) y hy
      | start t =>
        rw [h.start e t hv] at hy
        cases hy
        exact .inl h1
      | stop =>
        obtain ⟨c, h2, h3⟩ := h.stop e hv
        rw [h3] at hy
        have h4 := h.starts e (by omega) c h2
        rcases ih e (by omega) h1 (by omega) c h2 with h5 | h5
        · exact ih c (by omega) h5 (by omega) y hy
        · have h6 := h.starts c (by omega) y hy
          exact .inr (by omega)
    · have h2 : e = g := by omega
      subst h2
      obtain ⟨c, h3, h4⟩ := h.stop e hg
      rw [hb] at h3
      cases h3
      rw [h4] at hy
      have h5 := h.starts b (by have := h.starts e (by omega) b hb; omega) y hy
      exact .inr h5.1

/-- Between a loop's start and an event right in it, all events are in it or in loops in it. -/
theorem WellNested.between (h : WellNested agrees s inside) {e b : ℕ} (he : e ≤ s.length)
    (hb : inside e = some b) : ∀ g, b < g → g ≤ e → ∃ y, inside g = some y ∧ b ≤ y := by
  obtain ⟨hbe, t, ht⟩ := h.starts e he b hb
  intro g
  induction g using Nat.strong_induction_on with
  | _ g ih =>
    intro hbg hge
    rcases g with _ | g
    · omega
    rcases Nat.lt_or_ge b g with h1 | h1
    · obtain ⟨y, h2, h3⟩ := ih g (by omega) h1 (by omega)
      obtain ⟨v, hv⟩ := exists_event (s := s) (e := g) (by omega)
      cases v with
      | collective d => exact ⟨y, by rw [h.collective g d hv]; exact h2, h3⟩
      | start t => exact ⟨g, h.start g t hv, by omega⟩
      | stop =>
        obtain ⟨c, h4, h5⟩ := h.stop g hv
        rw [h2] at h4
        cases h4
        rcases Nat.eq_or_lt_of_le h3 with h6 | h6
        · -- the loop itself stopped here, so nothing later is right in it
          subst h6
          rcases h.after hv h2 e (by omega) he b hb with h7 | h7 <;> omega
        · have h7 := h.starts g (by omega) y h2
          rw [h5]
          exact ih y (by omega) h6 (by omega)
    · have h2 : g = b := by omega
      subst h2
      exact ⟨g, h.start g t ht, le_refl _⟩

/-- No event between a loop's start and one right in it is where the start is. -/
theorem WellNested.gap (h : WellNested agrees s inside) {e b : ℕ} (he : e ≤ s.length)
    (hb : inside e = some b) {g : ℕ} (h1 : b < g) (h2 : g ≤ e) : inside g ≠ inside b := by
  obtain ⟨y, h3, h4⟩ := h.between he hb g h1 h2
  intro h5
  rw [h3] at h5
  have h6 := h.starts b (by have := h.starts e he b hb; omega) y h5.symm
  omega

/-- Nothing right in a loop is after its stop. -/
theorem WellNested.stop_last (h : WellNested agrees s inside) {e b g : ℕ} (he : s[e]? = some .stop)
    (hb : inside e = some b) (hg : g ≤ s.length) (hgb : inside g = some b) : g ≤ e := by
  by_contra h1
  have h2 := h.starts e (by have := lt_length he; omega) b hb
  rcases h.after he hb g (by omega) hg b hgb with h3 | h3 <;> omega

/-- `o` loops are open at event `i`, from that which starts at `b` on. -/
inductive Open (inside : ℕ → Option ℕ) (b : ℕ) : ℕ → ℕ → Prop
  | one {i : ℕ} : inside i = some b → Open inside b i 1
  | more {i y o : ℕ} : inside i = some y → Open inside b y o → Open inside b i (o + 1)

theorem Open.congr {b i j o : ℕ} (h : Open inside b i o) (hij : inside j = inside i) :
    Open inside b j o := by
  cases h with
  | one h => exact .one (hij.trans h)
  | more h h' => exact .more (hij.trans h) h'

theorem Open.pos {b i o : ℕ} (h : Open inside b i o) : 0 < o := by
  cases h <;> omega

theorem drop_cons {i : ℕ} {v : Event D} {l : List (Event D)} (h : s.drop i = v :: l) :
    s[i]? = some v ∧ s.drop (i + 1) = l := by
  constructor
  · have h1 := congrArg (fun l => l[0]?) h
    simpa [List.getElem?_drop] using h1
  · have h1 : s.drop (i + 1) = (s.drop i).drop 1 := by rw [List.drop_drop]
    rw [h1, h]
    rfl

theorem WellNested.closes (h : WellNested agrees s inside) {b : ℕ} : ∀ (l : List (Event D)) (i o : ℕ),
    s.drop i = l → i ≤ s.length → Open inside b i o →
      ∃ e, close l o i = e + 1 ∧ s[e]? = some .stop ∧ inside e = some b
  | [], i, o, hl, hi, ho => by
    have h1 : i = s.length := by
      have := List.drop_eq_nil_iff.mp hl
      omega
    subst h1
    have h2 := h.last
    cases ho with
    | one h3 =>
      rw [h2] at h3
      cases h3
    | more h3 _ =>
      rw [h2] at h3
      cases h3
  | v :: l, i, o, hl, hi, ho => by
    obtain ⟨hv, hl'⟩ := drop_cons hl
    have hi' := lt_length hv
    cases v with
    | collective d => exact h.closes l (i + 1) o hl' hi' (ho.congr (h.collective i d hv))
    | start t => exact h.closes l (i + 1) (o + 1) hl' hi' (.more (h.start i t hv) ho)
    | stop =>
      cases ho with
      | one h1 => exact ⟨i, by simp [close], hv, h1⟩
      | @more _ y o h1 h2 =>
        obtain ⟨c, h3, h4⟩ := h.stop i hv
        rw [h1] at h3
        cases h3
        have h5 := h2.pos
        have h6 := h.closes l (i + 1) o hl' hi' (h2.congr h4)
        rw [close, ite_eq_right (by omega), Nat.add_sub_cancel]
        exact h6

/-- Past a loop is past its stop. -/
theorem WellNested.past (h : WellNested agrees s inside) {b : ℕ} {t : Turns}
    (hb : s[b]? = some (.start t)) :
    ∃ e, close (s.drop b) 0 b = e + 1 ∧ s[e]? = some .stop ∧ inside e = some b := by
  have h1 := lt_length hb
  have h2 : s.drop b = .start t :: s.drop (b + 1) := by
    rw [List.drop_eq_getElem_cons h1]
    rw [List.getElem?_eq_getElem h1] at hb
    rw [Option.some.inj hb]
  rw [h2]
  exact h.closes _ (b + 1) 1 rfl h1 (.one (h.start b t hb))

/-! ## The names of what a rank does -/

/-- The loops around, the outermost first: where each starts, and its turn. -/
abbrev Around := List (ℕ × ℕ)

/-- The innermost of `c`, or else what is around it all. -/
def innermost (p : Option ℕ) : Around → Option ℕ
  | [] => p
  | (b, _) :: c => innermost (some b) c

theorem innermost_append (p : Option ℕ) (c c' : Around) :
    innermost p (c ++ c') = innermost (innermost p c) c' := by
  induction c generalizing p with
  | nil => rfl
  | cons x c ih => exact ih (some x.1)

/-- A turn's name by numbers `m`. -/
def name (m : ℕ → ℕ) : Around → List ℕ
  | [] => []
  | (b, k) :: c => m b :: k :: name m c

theorem name_append (m : ℕ → ℕ) (c c' : Around) : name m (c ++ c') = name m c ++ name m c' := by
  induction c with
  | nil => rfl
  | cons x c ih =>
    show m x.1 :: x.2 :: name m (c ++ c') = m x.1 :: x.2 :: (name m c ++ name m c')
    rw [ih]

variable (s inside) (W : List ℕ → ℕ) (m : ℕ → ℕ)

/-- Whether a loop that starts at `b`, in turns named `P`, takes turn `k`, where `W` says what word each
collective leaves. -/
def Takes (P : List ℕ) (b k : ℕ) : Turns → Prop
  | .count n => k < n
  | .if_ f => k = 0 ∧ W (P ++ [m f]) ≠ 0
  | .case_ f a => k = 0 ∧ W (P ++ [m f]) = a
  | .dynamicCount l => k < W (P ++ [m l])
  | .dynamicWhile l f g =>
      k < W (P ++ [m l]) ∧ W (P ++ [m f]) = 0 ∧ ∀ j < k, W (P ++ [m b, j, m g]) = 0
  | .while_ f g => W (P ++ [m f]) ≠ 0 ∧ ∀ j < k, W (P ++ [m b, j, m g]) ≠ 0

/-- The rank gets to the turns `c`, from right in loop `p` in turns named `P`. -/
def Runs (p : Option ℕ) (P : List ℕ) : Around → Prop
  | [] => True
  | (b, k) :: c => inside b = p ∧ (∃ t, s[b]? = some (.start t) ∧ Takes W m P b k t) ∧
      Runs (some b) (P ++ [m b, k]) c

variable {s inside W m}

theorem Takes.of_le {P : List ℕ} {b j k : ℕ} {t : Turns} (h : Takes W m P b k t) (hj : j ≤ k) :
    Takes W m P b j t := by
  cases t with
  | count n => exact lt_of_le_of_lt hj h
  | if_ f => exact ⟨Nat.le_zero.mp (h.1 ▸ hj), h.2⟩
  | case_ f a => exact ⟨Nat.le_zero.mp (h.1 ▸ hj), h.2⟩
  | dynamicCount l => exact lt_of_le_of_lt hj h
  | dynamicWhile l f g => exact ⟨lt_of_le_of_lt hj h.1, h.2.1, fun i hi => h.2.2 i (lt_of_lt_of_le hi hj)⟩
  | while_ f g => exact ⟨h.1, fun i hi => h.2 i (lt_of_lt_of_le hi hj)⟩

theorem runs_append {p : Option ℕ} {P : List ℕ} {c c' : Around} :
    Runs s inside W m p P (c ++ c') ↔
      Runs s inside W m p P c ∧ Runs s inside W m (innermost p c) (P ++ name m c) c' := by
  induction c generalizing p P with
  | nil =>
    show _ ↔ True ∧ Runs s inside W m p (P ++ []) c'
    rw [List.append_nil, true_and]
    rfl
  | cons x c ih =>
    show (_ ∧ _ ∧ Runs s inside W m (some x.1) (P ++ [m x.1, x.2]) (c ++ c')) ↔
      (_ ∧ _ ∧ Runs s inside W m (some x.1) (P ++ [m x.1, x.2]) c) ∧
        Runs s inside W m (innermost (some x.1) c) (P ++ m x.1 :: x.2 :: name m c) c'
    rw [ih, List.append_assoc]
    exact ⟨fun ⟨h1, h2, h3, h4⟩ => ⟨⟨h1, h2, h3⟩, h4⟩, fun ⟨⟨h1, h2, h3⟩, h4⟩ => ⟨h1, h2, h3, h4⟩⟩

/-- Numbers that rise along the schedule. -/
def Rises (s : List (Event D)) (m : ℕ → ℕ) : Prop := ∀ e e', e < e' → e' ≤ s.length → m e < m e'

theorem Rises.lt_iff (h : Rises s m) {e e' : ℕ} (he : e ≤ s.length) (he' : e' ≤ s.length) :
    m e < m e' ↔ e < e' := by
  constructor
  · intro h1
    by_contra h2
    rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp h2) with rfl | h3
    · exact lt_irrefl _ h1
    · exact lt_asymm h1 (h _ _ h3 he)
  · exact fun h1 => h _ _ h1 he'

theorem Rises.inj (h : Rises s m) {e e' : ℕ} (he : e ≤ s.length) (he' : e' ≤ s.length)
    (h1 : m e = m e') : e = e' := by
  rcases lt_trichotomy e e' with h2 | h2 | h2
  · exact absurd h1 (Nat.ne_of_lt (h _ _ h2 he'))
  · exact h2
  · exact absurd h1.symm (Nat.ne_of_lt (h _ _ h2 he))

/-- What the rank does in turns named otherwise than `c` is before all of those or after all. -/
theorem in_or_apart (hm : Rises s m) : ∀ (c c' : Around) (p : Option ℕ) (P : List ℕ) (f : ℕ),
    Runs s inside W m p P c → Runs s inside W m p P c' → (∃ c2, c' = c ++ c2) ∨
      ∀ u v, u ≠ [] → v ≠ [] → (Less (name m c' ++ [f]) (name m c ++ u) ↔
        Less (name m c' ++ [f]) (name m c ++ v))
  | [], c', _, _, _, _, _ => .inl ⟨c', rfl⟩
  | (b, k) :: c, [], _, _, f, _, _ => .inr fun u v _ _ => by simp [name, Less]
  | (b, k) :: c, (b', k') :: c', p, P, f, h, h' => by
    obtain ⟨-, ⟨t, ht, -⟩, h1⟩ := h
    obtain ⟨-, ⟨t', ht', -⟩, h1'⟩ := h'
    by_cases hb : m b' = m b
    · have h2 := hm.inj (lt_length ht').le (lt_length ht).le hb
      subst h2
      by_cases hk : k' = k
      · subst hk
        rcases in_or_apart hm c c' (some b') _ f h1 h1' with ⟨c2, rfl⟩ | h3
        · exact .inl ⟨c2, rfl⟩
        · right
          intro u v hu hv
          have h4 := h3 u v hu hv
          simp only [name, List.cons_append, Less, lt_irrefl, false_or, true_and]
          exact h4
      · right
        intro u v _ _
        simp only [name, List.cons_append, Less, lt_irrefl, false_or, true_and, hk, false_and, or_false]
    · right
      intro u v _ _
      simp only [name, List.cons_append, Less, hb, false_and, or_false]

/-- What a collective in turns `c` from loop `p` starts its name with: an event right in `p`, itself or a loop's
start. -/
theorem head_event {p : Option ℕ} {P : List ℕ} {c : Around} {f : ℕ} {d : D}
    (h : Runs s inside W m p P c) (hf : s[f]? = some (.collective d)) (hin : inside f = innermost p c) :
    ∃ g l, name m c ++ [m f] = m g :: l ∧ inside g = p ∧ g < s.length ∧ s[g]? ≠ some .stop := by
  cases c with
  | nil => exact ⟨f, [], rfl, hin, lt_length hf, by rw [hf]; simp⟩
  | cons x c =>
    obtain ⟨h1, ⟨t, ht, -⟩, -⟩ := h
    exact ⟨x.1, x.2 :: (name m c ++ [m f]), rfl, h1, lt_length ht, by rw [ht]; simp⟩

/-! ## What is so of a rank wherever it is -/

/-- The event that bounds what has happened right in some turns: where the rank is, or the start of the next loop
it is in. -/
def bound (here : ℕ) : Around → ℕ
  | [] => here
  | (b, _) :: _ => b

variable (agrees s inside W m)

/-- The rank `x` got where it is by the words of `W`, has them, and has done just those collectives whose names are
before that of where it is. -/
structure Inv (fired : List ℕ → Prop) (x : Rank) : Prop where
  runs : Runs s inside W m none [] x.loops.reverse
  here : x.at_ ≤ s.length
  level : inside x.at_ = innermost none x.loops.reverse
  words : ∀ c c', x.loops.reverse = c ++ c' → ∀ f d, s[f]? = some (.collective d) → agrees d →
    inside f = innermost none c → f < bound x.at_ c' → x.words f = W (name m c ++ [m f])
  passed : ∀ c f d, Runs s inside W m none [] c → s[f]? = some (.collective d) →
    inside f = innermost none c →
      (fired (name m c ++ [m f]) ↔ Less (name m c ++ [m f]) (name m x.loops.reverse ++ [m x.at_]))

variable {agrees s inside W m}

/-- To compare what a rank did with two places in the same turns, it is enough to look at those turns. -/
theorem compare (hm : Rises s m) {c : Around} {u v : List ℕ} (hc : Runs s inside W m none [] c)
    (hu : u ≠ []) (hv : v ≠ [])
    (h : ∀ c2 f d, Runs s inside W m (innermost none c) (name m c) c2 → s[f]? = some (.collective d) →
      inside f = innermost (innermost none c) c2 →
        (Less (name m c2 ++ [m f]) u ↔ Less (name m c2 ++ [m f]) v)) :
    ∀ c' f d, Runs s inside W m none [] c' → s[f]? = some (.collective d) →
      inside f = innermost none c' →
        (Less (name m c' ++ [m f]) (name m c ++ u) ↔ Less (name m c' ++ [m f]) (name m c ++ v)) := by
  intro c' f d hc' hf hin
  rcases in_or_apart hm c c' none [] (m f) hc hc' with ⟨c2, rfl⟩ | h1
  · rw [name_append, List.append_assoc, less_append, less_append]
    have h2 := (runs_append.mp hc').2
    rw [List.nil_append] at h2
    exact h c2 f d h2 hf (by rw [← innermost_append]; exact hin)
  · exact h1 u v hu hv

theorem not_less_single {a b : ℕ} {l : List ℕ} (h : b ≤ a) : ¬ Less (a :: l) [b] := by
  rintro (h1 | ⟨-, h1⟩)
  · omega
  · cases l <;> exact h1

theorem Inv.next (hs : WellNested agrees s inside) (hm : Rises s m) {fired : List ℕ → Prop}
    {x x' : Rank} (h : Inv agrees s inside W m fired x) (hx : next s x = some x') :
    Inv agrees s inside W m fired x' := by
  obtain ⟨e, loops, words⟩ := x
  obtain ⟨hruns, hhere, hlevel, hwords, hpassed⟩ := h
  simp only at hruns hhere hlevel hwords hpassed
  -- the words of a loop's look are those `W` says
  have hlook : ∀ c b k t, s[b]? = some (.start t) → inside b = innermost none c →
      (∀ f, t = .if_ f → k = 0 → words f = W (name m c ++ [m f])) →
      (∀ f a, t = .case_ f a → k = 0 → words f = W (name m c ++ [m f])) →
      (∀ l, t = .dynamicCount l → words l = W (name m c ++ [m l])) →
      (∀ l f g, t = .dynamicWhile l f g → words l = W (name m c ++ [m l]) ∧
        (k = 0 → words f = W (name m c ++ [m f])) ∧
        (k ≠ 0 → words g = W (name m c ++ [m b, k - 1, m g]) ∧
          W (name m c ++ [m f]) = 0 ∧ ∀ j < k - 1, W (name m c ++ [m b, j, m g]) = 0)) →
      (∀ f g, t = .while_ f g → (k = 0 → words f = W (name m c ++ [m f])) ∧
        (k ≠ 0 → words g = W (name m c ++ [m b, k - 1, m g]) ∧
          W (name m c ++ [m f]) ≠ 0 ∧ ∀ j < k - 1, W (name m c ++ [m b, j, m g]) ≠ 0)) →
      (takes words k t = true ↔ Takes W m (name m c) b k t) := by
    intro c b k t _ _ hif hcase hdync hdynw h1
    cases t with
    | count n => exact decide_eq_true_iff
    | if_ f =>
      show ((decide (k = 0) && (words f != 0)) = true) ↔ (k = 0 ∧ W (name m c ++ [m f]) ≠ 0)
      rw [Bool.and_eq_true, decide_eq_true_iff, bne_iff_ne]
      exact ⟨fun ⟨hk, hw⟩ => ⟨hk, (hif f rfl hk) ▸ hw⟩, fun ⟨hk, hw⟩ => ⟨hk, (hif f rfl hk).symm ▸ hw⟩⟩
    | case_ f a =>
      show ((decide (k = 0) && decide (words f = a)) = true) ↔ (k = 0 ∧ W (name m c ++ [m f]) = a)
      rw [Bool.and_eq_true, decide_eq_true_iff, decide_eq_true_iff]
      exact ⟨fun ⟨hk, hw⟩ => ⟨hk, (hcase f a rfl hk) ▸ hw⟩, fun ⟨hk, hw⟩ => ⟨hk, (hcase f a rfl hk).symm ▸ hw⟩⟩
    | dynamicCount l =>
      show (decide (k < words l) = true) ↔ k < W (name m c ++ [m l])
      rw [decide_eq_true_iff, hdync l rfl]
    | dynamicWhile l f g =>
      obtain ⟨hlw, h2, h3⟩ := hdynw l f g rfl
      show ((decide (k < words l) && decide (words (if k = 0 then f else g) = 0)) = true) ↔ _
      rw [Bool.and_eq_true, decide_eq_true_iff, decide_eq_true_iff, hlw]
      by_cases hk : k = 0
      · subst hk
        rw [ite_eq_left rfl, h2 rfl]
        exact ⟨fun ⟨hlt, hf⟩ => ⟨hlt, hf, fun j hj => absurd hj (Nat.not_lt_zero _)⟩,
          fun ⟨hlt, hf, _⟩ => ⟨hlt, hf⟩⟩
      · obtain ⟨h4, h5, h6⟩ := h3 hk
        rw [ite_eq_right hk, h4]
        constructor
        · intro ⟨hlt, h7⟩
          refine ⟨hlt, h5, fun j hj => ?_⟩
          rcases Nat.lt_or_ge j (k - 1) with h8 | h8
          · exact h6 j h8
          · rw [show j = k - 1 by omega]
            exact h7
        · exact fun ⟨hlt, _, h7⟩ => ⟨hlt, h7 (k - 1) (by omega)⟩
    | while_ f g =>
      obtain ⟨h2, h3⟩ := h1 f g rfl
      show ((words (if k = 0 then f else g) != 0) = true) ↔ _
      rw [bne_iff_ne]
      by_cases hk : k = 0
      · subst hk
        rw [ite_eq_left rfl, h2 rfl]
        exact ⟨fun h4 => ⟨h4, fun j hj => absurd hj (Nat.not_lt_zero _)⟩, fun h4 => h4.1⟩
      · obtain ⟨h4, h5, h6⟩ := h3 hk
        rw [ite_eq_right hk, h4]
        constructor
        · intro h7
          refine ⟨h5, fun j hj => ?_⟩
          rcases Nat.lt_or_ge j (k - 1) with h8 | h8
          · exact h6 j h8
          · rw [show j = k - 1 by omega]
            exact h7
        · exact fun h7 => h7.2 (k - 1) (by omega)
  unfold Ranks.next at hx
  simp only at hx
  split at hx
  · -- a loop's start
    rename_i t ht
    have hel := lt_length ht
    have htakes := hlook loops.reverse e 0 t ht hlevel
      (fun f h1 _ => by
        subst h1
        obtain ⟨h2, h3, d, h4, h5⟩ := hs.if_word e f ht
        exact hwords loops.reverse [] (List.append_nil _).symm f d h4 h5 (h3.trans hlevel) h2)
      (fun f a h1 _ => by
        subst h1
        obtain ⟨h2, h3, d, h4, h5⟩ := hs.case_word e f a ht
        exact hwords loops.reverse [] (List.append_nil _).symm f d h4 h5 (h3.trans hlevel) h2)
      (fun l h1 => by
        subst h1
        obtain ⟨h2, h3, d, h4, h5⟩ := hs.dyn_count_word e l ht
        exact hwords loops.reverse [] (List.append_nil _).symm l d h4 h5 (h3.trans hlevel) h2)
      (fun l f g h1 => by
        subst h1
        obtain ⟨⟨hl1, hl2, dl, hl3, hl4⟩, ⟨hf1, hf2, df, hf3, hf4⟩⟩ := hs.dyn_while_word e l f g ht
        exact ⟨hwords loops.reverse [] (List.append_nil _).symm l dl hl3 hl4 (hl2.trans hlevel) hl1,
          fun _ => hwords loops.reverse [] (List.append_nil _).symm f df hf3 hf4 (hf2.trans hlevel) hf1,
          fun h2 => absurd rfl h2⟩)
      (fun f g h1 => ⟨fun _ => by
        subst h1
        obtain ⟨h2, h3, d, h4, h5⟩ := hs.word e f g ht
        exact hwords loops.reverse [] (List.append_nil _).symm f d h4 h5 (h3.trans hlevel) h2,
        fun h1 => absurd rfl h1⟩)
    split at hx
    · -- into it
      rename_i h1
      cases hx
      have hrev : ((e, 0) :: loops).reverse = loops.reverse ++ [(e, 0)] := List.reverse_cons
      have hnext : inside (e + 1) = some e := hs.start e t ht
      constructor
      · rw [hrev, runs_append, List.nil_append]
        exact ⟨hruns, hlevel, ⟨t, ht, htakes.mp h1⟩, trivial⟩
      · exact hel
      · rw [hrev, innermost_append]
        exact hnext
      · intro c c' hc f d hf hd hin hlt
        rw [hrev] at hc
        rcases List.eq_nil_or_concat c' with rfl | ⟨c2, y, rfl⟩
        · -- nothing has happened in the new turn
          rw [List.append_nil] at hc
          rw [← hc, innermost_append] at hin
          have h2 := (hs.starts f (lt_length hf).le e hin).1
          have h3 : f < e + 1 := hlt
          omega
        · rw [List.concat_eq_append, ← List.append_assoc] at hc
          obtain ⟨h2, h3⟩ := List.append_inj' hc rfl
          cases h3
          refine hwords c c2 h2 f d hf hd hin ?_
          rw [List.concat_eq_append] at hlt
          cases c2 with
          | nil => exact hlt
          | cons z c2 => exact hlt
      · intro c f d hc hf hin
        rw [hpassed c f d hc hf hin, hrev, name_append, List.append_assoc]
        refine compare hm hruns (by simp) (by simp) (fun c2 f d hc2 hf hin => ?_) c f d hc hf hin
        cases c2 with
        | nil =>
          have h2 : f ≠ e := fun h2 => by rw [h2, ht] at hf; cases hf
          have h3 : m f ≠ m e := fun h3 => h2 (hm.inj (lt_length hf).le hhere h3)
          simp [name, Less, h3]
        | cons y c2 =>
          obtain ⟨b, k⟩ := y
          obtain ⟨-, -, h2⟩ := hc2
          obtain ⟨g, l, h3, h4, h5, -⟩ := head_event h2 hf hin
          simp only [name, List.cons_append, h3]
          by_cases h6 : m b = m e
          · have h7 : b = e := by
              obtain ⟨h7, -⟩ := hs.starts g h5.le b h4
              exact hm.inj (by omega) hhere h6
            subst h7
            obtain ⟨h7, -⟩ := hs.starts g h5.le b h4
            have h8 : m (b + 1) ≤ m g := by
              rcases Nat.eq_or_lt_of_le (Nat.succ_le_of_lt h7) with h8 | h8
              · rw [← h8]
              · exact (hm _ _ h8 h5.le).le
            have h9 := not_less_single (l := l) h8
            simp only [List.nil_append, Less, lt_irrefl, false_or, true_and,
              Nat.not_lt_zero, false_iff]
            exact fun h10 => h9 (by simpa [Less] using h10.2)
          · simp [Less, h6]
    · -- past it
      rename_i h1
      cases hx
      obtain ⟨g, h2, h3, h4⟩ := hs.past ht
      have hgl := lt_length h3
      have hnext : inside (g + 1) = inside e := by
        obtain ⟨b, h5, h6⟩ := hs.stop g h3
        rw [h4] at h5
        cases h5
        exact h6
      have hge := (hs.starts g hgl.le e h4).1
      -- right where the loop is, nothing is between its start and its end
      have hskip : ∀ f, f ≤ s.length → inside f = inside e → f ≠ e → (f < g + 1 ↔ f < e) := by
        intro f _ h5 h6
        constructor
        · intro h7
          by_contra h8
          exact hs.gap hgl.le h4 (show e < f by omega) (by omega) h5
        · omega
      rw [h2]
      refine ⟨hruns, hgl, hnext.trans hlevel, ?_, ?_⟩
      · intro c c' hc f d hf hd hin hlt
        refine hwords c c' hc f d hf hd hin ?_
        cases c' with
        | nil =>
          rw [List.append_nil] at hc
          have h5 : f ≠ e := fun h5 => by rw [h5, ht] at hf; cases hf
          rw [← hc] at hin
          exact (hskip f (lt_length hf).le (hin.trans hlevel.symm) h5).mp hlt
        | cons y c' => exact hlt
      · intro c f d hc hf hin
        rw [hpassed c f d hc hf hin]
        refine compare hm hruns (by simp) (by simp) (fun c2 f d hc2 hf hin => ?_) c f d hc hf hin
        cases c2 with
        | nil =>
          have h5 : f ≠ e := fun h5 => by rw [h5, ht] at hf; cases hf
          have h6 := hskip f (lt_length hf).le (hin.trans hlevel.symm) h5
          have h7 := lt_length hf
          show (m f < m e ∨ m f = m e ∧ False) ↔ (m f < m (g + 1) ∨ m f = m (g + 1) ∧ False)
          rw [and_false, and_false, or_false, or_false, hm.lt_iff h7.le hhere, hm.lt_iff h7.le hgl, h6]
        | cons y c2 =>
          obtain ⟨b, k⟩ := y
          obtain ⟨h5, ⟨t', h6, h7⟩, -⟩ := hc2
          have h8 : b ≠ e := by
            rintro rfl
            rw [ht] at h6
            cases h6
            exact h1 (htakes.mpr (h7.of_le (Nat.zero_le _)))
          have h9 := lt_length h6
          have h10 := hskip b h9.le (h5.trans hlevel.symm) h8
          show (m b < m e ∨ m b = m e ∧ False) ↔ (m b < m (g + 1) ∨ m b = m (g + 1) ∧ False)
          rw [and_false, and_false, or_false, or_false, hm.lt_iff h9.le hhere, hm.lt_iff h9.le hgl, h10]
  · -- a loop's stop
    rename_i ht
    have hel := lt_length ht
    split at hx
    swap
    · cases hx
    rename_i b k rest
    split at hx
    swap
    · cases hx
    rename_i t hb
    have hrev : ((b, k) :: rest).reverse = rest.reverse ++ [(b, k)] := List.reverse_cons
    rw [hrev] at hruns hlevel hwords hpassed
    rw [innermost_append] at hlevel
    have hin_b : inside e = some b := hlevel
    obtain ⟨hrest, hb_level, ⟨t', hb', hk⟩, -⟩ := runs_append.mp hruns
    rw [hb] at hb'
    cases hb'
    rw [List.nil_append] at hk
    have hbe := (hs.starts e hel.le b hin_b).1
    have hbl := lt_length hb
    have hpast : inside (e + 1) = inside b := by
      obtain ⟨c, h1, h2⟩ := hs.stop e ht
      rw [hin_b] at h1
      cases h1
      exact h2
    have htakes := hlook rest.reverse b (k + 1) t hb hb_level
      (fun _ _ h2 => by omega)
      (fun _ _ _ h2 => by omega)
      (fun l h1 => by
        subst h1
        obtain ⟨h2, h3, d, h4, h5⟩ := hs.dyn_count_word b l hb
        exact hwords rest.reverse [(b, k)] rfl l d h4 h5 (h3.trans hb_level) h2)
      (fun l f g h1 => by
        subst h1
        obtain ⟨⟨hl1, hl2, dl, hl3, hl4⟩, _⟩ := hs.dyn_while_word b l f g hb
        refine ⟨hwords rest.reverse [(b, k)] rfl l dl hl3 hl4 (hl2.trans hb_level) hl1,
          fun h2 => by omega,
          fun _ => by
            obtain ⟨h2, h3, d, h4, h5⟩ := hs.dyn_while_again e b l f g ht hin_b hb
            have h6 := hwords (rest.reverse ++ [(b, k)]) [] (List.append_nil _).symm g d h4 h5
              (by rw [innermost_append]; exact h3) h2
            rw [name_append, List.append_assoc] at h6
            exact ⟨h6, hk.2.1, hk.2.2⟩⟩)
      (fun f g h1 => ⟨fun h2 => by omega,
        fun _ => by
          subst h1
          obtain ⟨h2, h3, d, h4, h5⟩ := hs.again e b f g ht hin_b hb
          have h6 := hwords (rest.reverse ++ [(b, k)]) [] (List.append_nil _).symm g d h4 h5
            (by rw [innermost_append]; exact h3) h2
          rw [name_append, List.append_assoc] at h6
          exact ⟨h6, hk.1, hk.2⟩⟩)
    -- what is right in this turn is before its stop
    have hturn : ∀ {c2 : Around} {f : ℕ} {d : D} {P : List ℕ}, Runs s inside W m (some b) P c2 →
        s[f]? = some (.collective d) → inside f = innermost (some b) c2 →
        ∃ g l, name m c2 ++ [m f] = m g :: l ∧ b < g ∧ g < e ∧ g < s.length := by
      intro c2 f d P h1 h2 h3
      obtain ⟨g, l, h4, h5, h6, h7⟩ := head_event h1 h2 h3
      have h8 := hs.stop_last ht hin_b h6.le h5
      have h9 : g ≠ e := fun h9 => h7 (h9 ▸ ht)
      exact ⟨g, l, h4, (hs.starts g h6.le b h5).1, by omega, h6⟩
    split at hx
    · -- to its next turn
      rename_i h1
      cases hx
      have hrev' : ((b, k + 1) :: rest).reverse = rest.reverse ++ [(b, k + 1)] := List.reverse_cons
      constructor
      · rw [hrev', runs_append, List.nil_append]
        exact ⟨hrest, hb_level, ⟨t, hb, htakes.mp h1⟩, trivial⟩
      · exact hbl
      · rw [hrev', innermost_append]
        exact hs.start b t hb
      · intro c c' hc f d hf hd hin hlt
        rw [hrev'] at hc
        rcases List.eq_nil_or_concat c' with rfl | ⟨c2, y, rfl⟩
        · rw [List.append_nil] at hc
          rw [← hc, innermost_append] at hin
          have h2 := (hs.starts f (lt_length hf).le b hin).1
          have h3 : f < b + 1 := hlt
          omega
        · rw [List.concat_eq_append, ← List.append_assoc] at hc
          obtain ⟨h2, h3⟩ := List.append_inj' hc rfl
          cases h3
          refine hwords c (c2 ++ [(b, k)]) (by rw [h2, List.append_assoc]) f d hf hd hin ?_
          rw [List.concat_eq_append] at hlt
          cases c2 with
          | nil => exact hlt
          | cons z c2 => exact hlt
      · intro c f d hc hf hin
        rw [hpassed c f d hc hf hin, hrev', name_append, name_append, List.append_assoc,
          List.append_assoc]
        refine compare hm hrest (by simp [name]) (by simp [name]) (fun c2 f d hc2 hf hin => ?_)
          c f d hc hf hin
        cases c2 with
        | nil =>
          have h2 : m f ≠ m b := fun h2 => by
            rw [hm.inj (lt_length hf).le hbl.le h2, hb] at hf
            cases hf
          simp [name, Less, h2]
        | cons y c2 =>
          obtain ⟨b', k'⟩ := y
          obtain ⟨-, ⟨t', h2, -⟩, h3⟩ := hc2
          by_cases h4 : m b' = m b
          · have h5 := hm.inj (lt_length h2).le hbl.le h4
            subst h5
            obtain ⟨g, l, h6, h7, h8, h9⟩ := hturn h3 hf hin
            have h10 : Less (m g :: l) [m e] := .inl (hm _ _ h8 hel.le)
            have h11 : ¬ Less (m g :: l) [m (b' + 1)] := by
              apply not_less_single
              rcases Nat.eq_or_lt_of_le (Nat.succ_le_of_lt h7) with h11 | h11
              · rw [← h11]
              · exact (hm _ _ h11 h9.le).le
            simp only [name, List.cons_append, List.nil_append, h6, Less, lt_irrefl, false_or, true_and]
            constructor
            · rintro (h12 | ⟨h12, -⟩)
              · exact .inl (by omega)
              · exact .inl (by omega)
            · rintro (h12 | ⟨-, h12⟩)
              · rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ h12) with h13 | h13
                · exact .inr ⟨h13, by simpa [Less] using h10⟩
                · exact .inl h13
              · exact absurd (by simpa [Less] using h12) h11
          · simp [name, Less, h4]
    · -- out of it
      rename_i h1
      cases hx
      have hskip : ∀ f, f ≤ s.length → inside f = inside b → f ≠ b → (f < e + 1 ↔ f < b) := by
        intro f _ h5 h6
        constructor
        · intro h7
          by_contra h8
          exact hs.gap hel.le hin_b (show b < f by omega) (by omega) h5
        · omega
      refine ⟨hrest, hel, hpast.trans hb_level, ?_, ?_⟩
      · intro c c' hc f d hf hd hin hlt
        refine hwords c (c' ++ [(b, k)]) (by rw [hc, List.append_assoc]) f d hf hd hin ?_
        cases c' with
        | nil =>
          rw [List.append_nil] at hc
          have h5 : f ≠ b := fun h5 => by rw [h5, hb] at hf; cases hf
          rw [← hc] at hin
          exact (hskip f (lt_length hf).le (hin.trans hb_level.symm) h5).mp hlt
        | cons y c' => exact hlt
      · intro c f d hc hf hin
        rw [hpassed c f d hc hf hin, name_append, List.append_assoc]
        refine compare hm hrest (by simp [name]) (by simp) (fun c2 f d hc2 hf hin => ?_) c f d hc hf hin
        cases c2 with
        | nil =>
          have h5 : f ≠ b := fun h5 => by rw [h5, hb] at hf; cases hf
          have h6 := hskip f (lt_length hf).le (hin.trans hb_level.symm) h5
          have h7 := lt_length hf
          have h8 : m f ≠ m b := fun h8 => h5 (hm.inj h7.le hbl.le h8)
          show (m f < m b ∨ m f = m b ∧ _) ↔ (m f < m (e + 1) ∨ m f = m (e + 1) ∧ False)
          rw [and_false, or_false, hm.lt_iff h7.le hel, h6, hm.lt_iff h7.le hbl.le]
          exact ⟨fun h9 => h9.resolve_right fun h10 => h8 h10.1, .inl⟩
        | cons y c2 =>
          obtain ⟨b', k'⟩ := y
          obtain ⟨h2, ⟨t', h3, h4⟩, h5⟩ := hc2
          have h6 := lt_length h3
          by_cases h7 : b' = b
          · subst h7
            rw [hb] at h3
            cases h3
            -- a turn the loop did take, so no later than this one
            have h8 : k' ≤ k := by
              by_contra h8
              exact h1 (htakes.mpr (h4.of_le (by omega)))
            obtain ⟨g, l, h9, -, h10, -⟩ := hturn h5 hf hin
            have h11 : Less (m g :: l) [m e] := .inl (hm _ _ h10 hel.le)
            have h12 : m b' < m (e + 1) := hm _ _ (by omega) hel
            simp only [name, List.cons_append, List.nil_append, h9, Less, lt_irrefl, false_or, true_and,
              h12, true_or, iff_true]
            rcases Nat.eq_or_lt_of_le h8 with h13 | h13
            · exact .inr ⟨h13, by simpa [Less] using h11⟩
            · exact .inl h13
          · have h8 := hskip b' h6.le (h2.trans hb_level.symm) h7
            have h9 : m b' ≠ m b := fun h9 => h7 (hm.inj h6.le hbl.le h9)
            show (m b' < m b ∨ m b' = m b ∧ _) ↔ (m b' < m (e + 1) ∨ m b' = m (e + 1) ∧ False)
            rw [and_false, or_false, hm.lt_iff h6.le hel, h8, hm.lt_iff h6.le hbl.le]
            exact ⟨fun h10 => h10.resolve_right fun h11 => h9 h11.1, .inl⟩
  · cases hx

/-- A rank past the collective it was at, which left it the word `W` says, where that is one all have. -/
theorem Inv.meet (hs : WellNested agrees s inside) (hm : Rises s m) {fired : List ℕ → Prop} {x : Rank}
    (h : Inv agrees s inside W m fired x) {d : D} (hd : s[x.at_]? = some (.collective d)) {w : ℕ}
    (hw : agrees d → w = W (name m x.loops.reverse ++ [m x.at_])) :
    Inv agrees s inside W m
      (fun y => fired y ∨ y = name m x.loops.reverse ++ [m x.at_])
      ⟨x.at_ + 1, x.loops, Function.update x.words x.at_ w⟩ := by
  obtain ⟨hruns, hhere, hlevel, hwords, hpassed⟩ := h
  have hel := lt_length hd
  have hnext := hs.collective _ _ hd
  refine ⟨hruns, hel, hnext.trans hlevel, ?_, ?_⟩
  · intro c c' hc f d' hf hd' hin hlt
    show Function.update x.words x.at_ w f = _
    by_cases h1 : f = x.at_
    · subst h1
      rw [Function.update_self]
      rw [hd] at hf
      cases hf
      rw [hw hd']
      -- it is right in these turns, not further out
      cases c' with
      | nil =>
        rw [List.append_nil] at hc
        rw [hc]
      | cons y c' =>
        exfalso
        have h2 : x.at_ < y.1 := hlt
        -- the rank is in the loop that starts at `y`
        have h3 : ∀ (c : Around) (p : Option ℕ) (P : List ℕ) (e : ℕ), e ≤ s.length →
            Runs s inside W m p P c → inside e = innermost p c → ∀ b, p = some b → b < e := by
          intro c
          induction c with
          | nil =>
            intro p P e he _ h4 b hb
            exact (hs.starts e he b (h4.trans hb)).1
          | cons z c ih =>
            intro p P e he h4 h5 b hb
            obtain ⟨h6, ⟨t, h7, -⟩, h8⟩ := h4
            have h9 := ih (some z.1) _ e he h8 h5 z.1 rfl
            have h10 := (hs.starts z.1 (lt_length h7).le b (h6.trans hb)).1
            omega
        rw [hc] at hruns hlevel
        rw [innermost_append] at hlevel
        obtain ⟨-, -, -, h4⟩ := runs_append.mp hruns
        have h5 := h3 c' (some y.1) _ x.at_ hhere h4 hlevel y.1 rfl
        omega
    · rw [Function.update_of_ne h1]
      refine hwords c c' hc f d' hf hd' hin ?_
      cases c' with
      | nil =>
        have h2 : f < x.at_ + 1 := hlt
        show f < x.at_
        omega
      | cons y c' => exact hlt
  · intro c f d' hc hf hin
    show (_ ∨ _) ↔ Less _ (name m x.loops.reverse ++ [m (x.at_ + 1)])
    rw [hpassed c f d' hc hf hin]
    have hinj := in_or_apart hm x.loops.reverse c none [] (m f) hruns hc
    rcases hinj with ⟨c2, rfl⟩ | h1
    · have h2 := (runs_append.mp hc).2
      rw [List.nil_append] at h2
      rw [innermost_append] at hin
      obtain ⟨g, l, h3, h4, h5, -⟩ := head_event h2 hf hin
      rw [name_append, List.append_assoc, less_append, less_append, List.append_cancel_left_eq, h3]
      show (m g < m x.at_ ∨ m g = m x.at_ ∧ Less l []) ∨ m g :: l = [m x.at_] ↔
        (m g < m (x.at_ + 1) ∨ m g = m (x.at_ + 1) ∧ Less l [])
      have h6 : ¬ Less l [] := by cases l <;> exact id
      simp only [h6, and_false, or_false]
      rw [hm.lt_iff h5.le hhere, hm.lt_iff h5.le hel]
      constructor
      · rintro (h7 | h7)
        · omega
        · have h8 := hm.inj h5.le hhere (List.cons.inj h7).1
          omega
      · intro h7
        rcases Nat.lt_or_ge g x.at_ with h8 | h8
        · exact .inl h8
        · right
          have h9 : g = x.at_ := by omega
          subst h9
          -- a collective is no loop's start, so nothing is named after it
          cases c2 with
          | nil =>
            simp only [name, List.nil_append, List.cons.injEq] at h3
            rw [← h3.2]
          | cons y c2 =>
            exfalso
            obtain ⟨-, ⟨t, h10, -⟩, -⟩ := h2
            simp only [name, List.cons_append, List.cons.injEq] at h3
            rw [hm.inj (lt_length h10).le hhere h3.1, hd] at h10
            cases h10
    · have h2 := h1 [m x.at_] [m (x.at_ + 1)] (by simp) (by simp)
      rw [← h2]
      refine ⟨fun h3 => h3.resolve_right fun h4 => ?_, .inl⟩
      -- it would be named as where the rank is, which one other comparison denies
      have h5 := (h1 [m x.at_] [m x.at_, 0] (by simp) (by simp)).mpr (by
        rw [h4, less_append]
        exact .inr ⟨rfl, trivial⟩)
      rw [h4] at h5
      exact less_irrefl _ h5

/-- A collective that is none of the rank's changes nothing for it. -/
theorem Inv.other {fired : List ℕ → Prop} {x : Rank} (h : Inv agrees s inside W m fired x) {y : List ℕ}
    (hy : ∀ c f d, s[f]? = some (.collective d) → name m c ++ [m f] ≠ y) :
    Inv agrees s inside W m (fun z => fired z ∨ z = y) x :=
  ⟨h.runs, h.here, h.level, h.words, fun c f d hc hf hin =>
    ⟨fun h1 => (h.passed c f d hc hf hin).mp (h1.resolve_right (hy c f d hf)), fun h1 =>
      .inl ((h.passed c f d hc hf hin).mpr h1)⟩⟩

theorem Inv.congr {fired fired' : List ℕ → Prop} {x : Rank} (h : Inv agrees s inside W m fired x)
    (hf : ∀ y, fired y ↔ fired' y) : Inv agrees s inside W m fired' x := by
  have h1 : fired = fired' := funext fun y => propext (hf y)
  exact h1 ▸ h

/-- A rank that is not done and cannot go on by itself is at a collective. -/
theorem Inv.waits (hs : WellNested agrees s inside) {fired : List ℕ → Prop} {x : Rank}
    (h : Inv agrees s inside W m fired x) (hx : x.at_ < s.length) (hn : Ranks.next s x = none) :
    ∃ d, s[x.at_]? = some (.collective d) := by
  obtain ⟨v, hv⟩ := exists_event hx
  cases v with
  | collective d => exact ⟨d, hv⟩
  | start t =>
    exfalso
    unfold Ranks.next at hn
    rw [hv] at hn
    simp only at hn
    split at hn <;> cases hn
  | stop =>
    exfalso
    obtain ⟨b, h1, -⟩ := hs.stop _ hv
    obtain ⟨-, t, h2⟩ := hs.starts _ h.here b h1
    have h3 := h.level
    unfold Ranks.next at hn
    rw [hv] at hn
    simp only at hn
    cases hl : x.loops with
    | nil =>
      rw [hl, h1] at h3
      cases h3
    | cons y rest =>
      rw [hl, List.reverse_cons, innermost_append, h1] at h3
      cases h3
      rw [hl] at hn
      simp only [h2] at hn
      split at hn <;> cases hn

end Nest

/-! ## All ranks -/

section All

variable {D : Type} {ranks : D → List ℕ} {agrees : D → Prop} {n : ℕ} {S : ℕ → List (Event D)}
  {inside : ℕ → ℕ → Option ℕ} {met : ℕ → ℕ → ℕ}

/-- **Ranks that met at a loop's start take the same turns in it.** So what one rank does, each rank of its group
does too, by the same name. -/
theorem Meetings.transfer (hM : Meetings ranks n S inside met)
    (hS : ∀ r < n, WellNested agrees (S r) (inside r)) {W : List ℕ → ℕ} {r q : ℕ} (hr : r < n) (hq : q < n) :
    ∀ (c : Around) (e e' : ℕ), Runs (S r) (inside r) W (met r) none [] c → e < (S r).length →
      e' < (S q).length → met r e = met q e' → inside r e = innermost none c →
        ∃ c', Runs (S q) (inside q) W (met q) none [] c' ∧ inside q e' = innermost none c' ∧
          name (met q) c' = name (met r) c := by
  intro c
  induction c using List.reverseRecOn with
  | nil =>
    intro e e' _ he he' hm hin
    exact ⟨[], trivial, hM.outside r hr q hq e he e' he' hm hin, rfl⟩
  | append_singleton c y ih =>
    obtain ⟨b, k⟩ := y
    intro e e' hc he he' hm hin
    rw [innermost_append] at hin
    obtain ⟨b', h1, h2⟩ := hM.inside r hr q hq e he e' he' hm b hin
    obtain ⟨h3, h4, ⟨t, h5, h6⟩, -⟩ := runs_append.mp hc
    have h7 := lt_length h5
    have h8 : b' < (S q).length := by
      have := ((hS q hq).starts e' he'.le b' h1).1
      omega
    obtain ⟨c', h9, h10, h11⟩ := ih b b' h3 h7 h8 h2 h4
    obtain ⟨t', h12, h13⟩ := hM.start r hr q hq b h7 b' h8 h2 t h5
    refine ⟨c' ++ [(b', k)], ?_, ?_, ?_⟩
    · rw [runs_append, List.nil_append]
      refine ⟨h9, h10, ⟨t', h12, ?_⟩, trivial⟩
      rw [List.nil_append] at h6
      rw [h11]
      cases t with
      | count a =>
        cases t' with
        | count a' =>
          cases h13
          exact h6
        | _ => exact h13.elim
      | if_ f =>
        cases t' with
        | if_ f' =>
          exact ⟨h6.1, by rw [← h13]; exact h6.2⟩
        | _ => exact h13.elim
      | case_ f a =>
        cases t' with
        | case_ f' a' =>
          obtain ⟨ha, hf⟩ := h13
          exact ⟨h6.1, by rw [← hf, ← ha]; exact h6.2⟩
        | _ => exact h13.elim
      | dynamicCount l =>
        cases t' with
        | dynamicCount l' =>
          change k < W (name (met r) c ++ [met q l'])
          rw [← h13]
          exact h6
        | _ => exact h13.elim
      | dynamicWhile l f g =>
        cases t' with
        | dynamicWhile l' f' g' =>
          obtain ⟨hl, hf, hg⟩ := h13
          refine ⟨by rw [← hl]; exact h6.1, by rw [← hf]; exact h6.2.1, fun j hj => ?_⟩
          rw [← h2, ← hg]
          exact h6.2.2 j hj
        | _ => exact h13.elim
      | while_ f g =>
        cases t' with
        | while_ f' g' =>
          obtain ⟨h14, h15⟩ := h13
          refine ⟨by rw [← h14]; exact h6.1, fun j hj => ?_⟩
          rw [← h2, ← h15]
          exact h6.2 j hj
        | _ => exact h13.elim
    · rw [innermost_append]
      exact h1
    · rw [name_append, name_append, h11]
      show _ ++ [met q b', k] = _ ++ [met r b, k]
      rw [h2]

/-- What is so of all ranks, wherever they are, `log` saying which collectives have happened, by name, and the
word each left, where all its ranks have one: whatever the words of those to come. -/
def Good (agrees : D → Prop) (n : ℕ) (S : ℕ → List (Event D)) (inside : ℕ → ℕ → Option ℕ) (met : ℕ → ℕ → ℕ)
    (log : List ℕ → Option ℕ) (s : ℕ → Rank) : Prop :=
  ∀ W : List ℕ → ℕ, (∀ y w, log y = some w → W y = w) → ∀ r < n,
    Inv agrees (S r) (inside r) W (met r) (fun y => (log y).isSome) (s r)

/-- The name of what a rank is at. -/
def here (met : ℕ → ℕ → ℕ) (s : ℕ → Rank) (r : ℕ) : List ℕ :=
  name (met r) (s r).loops.reverse ++ [met r (s r).at_]

/-- A rank of the group of the collective that `r` is at is not past it, and has it to do. -/
theorem group_behind (hM : Meetings ranks n S inside met)
    (hS : ∀ r < n, WellNested agrees (S r) (inside r)) {log : List ℕ → Option ℕ} {s : ℕ → Rank}
    (h : Good agrees n S inside met log s) {r : ℕ} (hr : r < n) {d : D}
    (hd : (S r)[(s r).at_]? = some (.collective d)) {q : ℕ} (hq : q ∈ ranks d) :
    q < n ∧ ¬ Less (here met s r) (here met s q) ∧
      (here met s q = here met s r → (S q)[(s q).at_]? = some (.collective d)) := by
  obtain ⟨hqn, e', he', hm⟩ := hM.all r hr _ d hd q hq
  have hlt := lt_length hd
  let W : List ℕ → ℕ := fun y => (log y).getD 0
  have hW : ∀ y w, log y = some w → W y = w := fun y w h1 => by simp [W, h1]
  have hr' := h W hW r hr
  have hq' := h W hW q hqn
  have hd' := hM.collective r hr q hqn _ hlt e' he' hm.symm d hd
  obtain ⟨c', h1, h2, h3⟩ := hM.transfer hS hr hqn _ _ e' hr'.runs hlt he' hm.symm hr'.level
  have h4 : name (met q) c' ++ [met q e'] = here met s r := by rw [h3, hm]; rfl
  refine ⟨hqn, fun h5 => ?_, fun h5 => ?_⟩
  · -- it would have happened, and then `r` is past it too
    have h6 := (hq'.passed c' e' d h1 hd' h2).mpr (by rw [h4]; exact h5)
    rw [h4] at h6
    exact less_irrefl _ ((hr'.passed _ _ d hr'.runs hd hr'.level).mp h6)
  · have h6 : met q (s q).at_ = met q e' := by
      have h7 := congrArg List.getLast? (h5.trans h4.symm)
      simpa [here] using h7
    have hrises : Rises (S q) (met q) := hM.rises q hqn
    rw [hrises.inj hq'.here he'.le h6]
    exact hd'

theorem Good.step (hM : Meetings ranks n S inside met)
    (hS : ∀ r < n, WellNested agrees (S r) (inside r)) {log : List ℕ → Option ℕ} {s s' : ℕ → Rank}
    (h : Good agrees n S inside met log s) (hstep : Step ranks agrees n S s s') :
    ∃ log', Good agrees n S inside met log' s' := by
  have hrises : ∀ r < n, Rises (S r) (met r) := hM.rises
  cases hstep with
  | @alone r x hr hx =>
    refine ⟨log, fun W hW q hq => ?_⟩
    by_cases h1 : q = r
    · subst h1
      rw [Function.update_self]
      exact (h W hW q hq).next (hS q hq) (hrises q hq) hx
    · rw [Function.update_of_ne h1]
      exact h W hW q hq
  | meet d w hne hall hsame =>
    obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil _ hne
    obtain ⟨hrn, hrd⟩ := hall r hr
    -- all its ranks are at one and the same
    have hone : ∀ q ∈ ranks d, here met s q = here met s r := by
      intro q hq
      obtain ⟨hqn, hqd⟩ := hall q hq
      have h1 := (group_behind hM hS h hrn hrd hq).2.1
      have h2 := (group_behind hM hS h hqn hqd hr).2.1
      rcases less_total (here met s q) (here met s r) with h3 | h3 | h3
      · exact absurd h3 h2
      · exact h3
      · exact absurd h3 h1
    have hnew : log (here met s r) = none := by
      let W : List ℕ → ℕ := fun y => (log y).getD 0
      have hW : ∀ y w, log y = some w → W y = w := fun y w h1 => by simp [W, h1]
      have h1 := h W hW r hrn
      by_contra h2
      exact less_irrefl _ ((h1.passed _ _ d h1.runs hrd h1.level).mp
        (Option.isSome_iff_ne_none.mpr h2))
    refine ⟨Function.update log (here met s r) (some (w r)), fun W hW q hq => ?_⟩
    have hold : ∀ y v, log y = some v → W y = v := by
      intro y v h1
      apply hW
      rw [Function.update_of_ne (fun h2 => by rw [h2, hnew] at h1; cases h1)]
      exact h1
    have hword : W (here met s r) = w r := hW _ _ (Function.update_self _ _ _)
    have hfired : ∀ y, ((log y).isSome ∨ y = here met s r) ↔
        (Function.update log (here met s r) (some (w r)) y).isSome := by
      intro y
      by_cases h1 : y = here met s r
      · rw [h1, Function.update_self]
        exact ⟨fun _ => rfl, fun _ => .inr rfl⟩
      · rw [Function.update_of_ne h1]
        exact ⟨fun h2 => h2.resolve_right h1, .inl⟩
    have hq' := h W hold q hq
    by_cases h1 : q ∈ ranks d
    · simp only [h1, ite_true]
      have h2 := hone q h1
      refine (hq'.meet (hS q hq) (hrises q hq) (hall q h1).2 (w := w q) fun h3 => ?_).congr fun y => ?_
      · have h4 : W (here met s q) = w r := by rw [h2]; exact hword
        exact (hsame h3 q h1 r hr).trans h4.symm
      · rw [← hfired y, ← h2]
        rfl
    · simp only [h1, ite_false]
      refine (hq'.other (y := here met s r) fun c f d' hf h2 => h1 ?_).congr hfired
      -- an event of the same number would be the same collective, and `q` in its group
      have h3 : met q f = met r (s r).at_ := by
        have h4 := congrArg List.getLast? h2
        simpa [here] using h4
      exact hM.mine q hq f d
        (hM.collective r hrn q hq _ (lt_length hrd) f (lt_length hf) h3.symm d hrd)

theorem Good.start (hM : Meetings ranks n S inside met)
    (hS : ∀ r < n, WellNested agrees (S r) (inside r)) {s : ℕ → Rank}
    (h : ∀ r, (s r).at_ = 0 ∧ (s r).loops = []) : Good agrees n S inside met (fun _ => none) s := by
  intro W _ r hr
  obtain ⟨h1, h2⟩ := h r
  have hrises : Rises (S r) (met r) := hM.rises r hr
  constructor
  · rw [h2]
    trivial
  · rw [h1]
    exact Nat.zero_le _
  · rw [h1, h2]
    exact (hS r hr).first
  · intro c c' hc f d _ _ _ hlt
    rw [h2] at hc
    obtain ⟨-, rfl⟩ := List.append_eq_nil_iff.mp hc.symm
    rw [h1] at hlt
    exact absurd hlt (Nat.not_lt_zero _)
  · intro c f d hc hf hin
    rw [h1, h2]
    obtain ⟨g, l, h3, -, h4, -⟩ := head_event hc hf hin
    refine ⟨fun h5 => absurd h5 (by simp), fun h5 => ?_⟩
    rw [h3] at h5
    refine absurd h5 (not_less_single ?_)
    rcases Nat.eq_zero_or_pos g with rfl | h6
    · exact le_refl _
    · exact (hrises _ _ h6 h4.le).le

/-- **No state is stuck**: whatever order the ranks go in and whatever words the collectives leave, all ranks are
done, or some step can be taken. -/
theorem never_stuck (hM : Meetings ranks n S inside met)
    (hS : ∀ r < n, WellNested agrees (S r) (inside r)) {s : ℕ → Rank}
    (h : Reachable ranks agrees n S s) :
    (∀ r < n, (s r).at_ = (S r).length) ∨ ∃ s', Step ranks agrees n S s s' := by
  have hgood : ∃ log, Good agrees n S inside met log s := by
    induction h with
    | start h => exact ⟨_, Good.start hM hS h⟩
    | step _ hstep ih =>
      obtain ⟨log, h1⟩ := ih
      exact h1.step hM hS hstep
  obtain ⟨log, hgood⟩ := hgood
  let W : List ℕ → ℕ := fun y => (log y).getD 0
  have hW : ∀ y w, log y = some w → W y = w := fun y w h1 => by simp [W, h1]
  have hinv := hgood W hW
  by_cases hdone : ∀ r < n, (s r).at_ = (S r).length
  · exact .inl hdone
  right
  by_cases halone : ∃ r < n, ∃ x, next (S r) (s r) = some x
  · obtain ⟨r, hr, x, hx⟩ := halone
    exact ⟨_, .alone hr hx⟩
  -- so every rank that is not done is at a collective: take the first of those by name
  have hwait : ∀ r < n, (s r).at_ < (S r).length → ∃ d, (S r)[(s r).at_]? = some (.collective d) := by
    intro r hr h1
    refine (hinv r hr).waits (hS r hr) h1 ?_
    cases h2 : next (S r) (s r) with
    | none => rfl
    | some x => exact absurd ⟨r, hr, x, h2⟩ halone
  have hsome : ∃ r < n, (s r).at_ < (S r).length := by
    by_contra h1
    refine hdone fun r hr => ?_
    have h2 := (hinv r hr).here
    by_contra h3
    exact h1 ⟨r, hr, by omega⟩
  obtain ⟨r, hr, h1, hleast⟩ := exists_least (fun r => (s r).at_ < (S r).length) (here met s) n hsome
  obtain ⟨d, hd⟩ := hwait r hr h1
  refine ⟨_, .meet d (fun _ => 0) (List.ne_nil_of_mem (hM.mine r hr _ d hd)) (fun q hq => ?_)
    fun _ _ _ _ _ => rfl⟩
  obtain ⟨hqn, h2, h3⟩ := group_behind hM hS hgood hr hd hq
  refine ⟨hqn, h3 ?_⟩
  -- it is not past `r`'s collective, so it is not done, and it is not before
  have h4 : (s q).at_ < (S q).length := by
    by_contra h5
    have h6 := (hinv q hqn).here
    have h7 : (s q).at_ = (S q).length := by omega
    have h8 := (hinv q hqn).level
    rw [h7, (hS q hqn).last] at h8
    -- done, it is in no loop, and after all its events
    have h9 : (s q).loops.reverse = [] := by
      cases hl : (s q).loops with
      | nil => rfl
      | cons y rest =>
        rw [hl, List.reverse_cons, innermost_append] at h8
        cases h8
    obtain ⟨-, e', he', hm⟩ := hM.all r hr _ d hd q hq
    obtain ⟨c', h10, h11, h12⟩ := hM.transfer hS hr hqn _ _ e' (hinv r hr).runs h1 he' hm.symm
      (hinv r hr).level
    obtain ⟨g, l, h13, -, h14, -⟩ := head_event h10
      (hM.collective r hr q hqn _ h1 e' he' hm.symm d hd) h11
    apply h2
    show Less (name (met r) (s r).loops.reverse ++ [met r (s r).at_]) (here met s q)
    rw [← h12, ← hm, h13]
    unfold here
    rw [h9, h7]
    exact .inl (hM.rises q hqn g _ h14 (le_refl _))
  rcases less_total (here met s q) (here met s r) with h5 | h5 | h5
  · exact absurd h5 (hleast q hqn h4)
  · exact h5
  · exact absurd h5 h2

end All

end Rime.Graph.Ranks
