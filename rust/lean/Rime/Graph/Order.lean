module
public import Rime.Schedule.Pipeline
public import Mathlib.Logic.Relation
public import Mathlib.Order.Interval.Finset.Nat
@[expose] public section

/-!
# Orders of operations, and what they allow in time and in memory

An order is what a relation between operations implies: `Relation.TransGen`. Where the waits of a plan
imply the orders its program needs and no others,

* starting each operation once its waits are over starts it as early as any correct order does
  (`starts_optimal`, by `no_extra_waits_optimal`);
* memory two tensors share is free of one before the other is used, whenever the operations start
  (`Before.over`);
* tensors of which no two are in order lie apart in every such plan, so together they are no larger
  than its workspace (`sum_le_of_apart`).
-/

namespace Rime.Graph

open Rime.Schedule.Pipeline

/-- `R` implies that the first is before the second. -/
abbrev Before (R : ℕ → ℕ → Prop) : ℕ → ℕ → Prop := Relation.TransGen R

/-- `R` holds only of an operation and a later one of `n`. -/
def Forward (n : ℕ) (R : ℕ → ℕ → Prop) : Prop := ∀ i j, R i j → i < j ∧ j < n

theorem Before.forward {n : ℕ} {R : ℕ → ℕ → Prop} (hR : Forward n R) : Forward n (Before R) := by
  intro i j h
  induction h with
  | single h => exact hR _ _ h
  | tail _ h ih => exact ⟨lt_trans ih.1 (hR _ _ h).1, (hR _ _ h).2⟩

/-- What is before `j` is a wait of its own, or before one. -/
theorem before_iff {R : ℕ → ℕ → Prop} {i j : ℕ} :
    Before R i j ↔ ∃ w, R w j ∧ (i = w ∨ Before R i w) := by
  constructor
  · intro h
    cases h with
    | single h => exact ⟨i, h, .inl rfl⟩
    | tail h1 h2 => exact ⟨_, h2, .inr h1⟩
  · rintro ⟨w, h, rfl | h1⟩
    · exact .single h
    · exact h1.tail h

/-! ## In time -/

open Classical in
/-- `R` as waits of a kernel, each operation for the results of those `R` puts before it. -/
noncomputable def waitsOf (n : ℕ) (R : ℕ → ℕ → Prop) : List Wait :=
  (List.range n).flatMap fun j => ((List.range n).filter fun i => decide (R i j)).map fun i =>
    ⟨i, j, .result⟩

theorem mem_waitsOf {n : ℕ} {R : ℕ → ℕ → Prop} (hR : Forward n R) {w : Wait} :
    w ∈ waitsOf n R ↔ w.on = .result ∧ R w.first w.next := by
  simp only [waitsOf, List.mem_flatMap, List.mem_map, List.mem_filter, List.mem_range,
    decide_eq_true_eq]
  constructor
  · rintro ⟨j, -, i, ⟨-, h⟩, rfl⟩
    exact ⟨rfl, h⟩
  · rintro ⟨h1, h2⟩
    have h3 := hR _ _ h2
    refine ⟨w.next, h3.2, w.first, ⟨lt_trans h3.1 h3.2, h2⟩, ?_⟩
    rw [← h1]

theorem leads_iff {n : ℕ} {R : ℕ → ℕ → Prop} (hR : Forward n R) {i j : ℕ} :
    Leads (waitsOf n R) .result i j ↔ Before R i j := by
  constructor
  · intro h
    induction h with
    | wait hw _ => exact .single ((mem_waitsOf hR).mp hw).2
    | step _ hw ih => exact ih.tail ((mem_waitsOf hR).mp hw).2
  · intro h
    induction h with
    | @single b h =>
      exact Leads.wait (w := ⟨i, b, .result⟩) ((mem_waitsOf hR).mpr ⟨rfl, h⟩) fun _ => rfl
    | @tail b c _ h ih =>
      exact Leads.step (w := ⟨b, c, .result⟩) ih ((mem_waitsOf hR).mpr ⟨rfl, h⟩)

/-- Start times by which each operation starts once those `R` puts before it are over. -/
def Respects (t : Times) (R : ℕ → ℕ → Prop) (s : ℕ → ℕ) : Prop :=
  ∀ i j, R i j → s i + t.done i ≤ s j

theorem respects_iff {n : ℕ} {R : ℕ → ℕ → Prop} (hR : Forward n R) {t : Times} {s : ℕ → ℕ} :
    Starts t (waitsOf n R) s ↔ Respects t R s := by
  constructor
  · intro h i j hij
    exact h ⟨i, j, .result⟩ ((mem_waitsOf hR).mpr ⟨rfl, hij⟩)
  · intro h w hw
    obtain ⟨h1, h2⟩ := (mem_waitsOf hR).mp hw
    simp only [Times.gap, h1]
    exact h _ _ h2

/-- What is before another is over when it starts. -/
theorem Before.over {R : ℕ → ℕ → Prop} {t : Times} {s : ℕ → ℕ} (hs : Respects t R s) {i j : ℕ}
    (h : Before R i j) : s i + t.done i ≤ s j := by
  induction h with
  | single h => exact hs _ _ h
  | tail _ h ih => exact le_trans ih (le_trans (Nat.le_add_right _ _) (hs _ _ h))

/-- Each operation as soon as those `R` puts before it are over. -/
noncomputable def soonest (n : ℕ) (R : ℕ → ℕ → Prop) (t : Times) : ℕ → ℕ := asap t (waitsOf n R)

/-- **Waits that imply the needed orders and no others lose no time.** Each operation started as soon as
its waits are over, every needed order is respected, and no start times that respect them start any
operation earlier, however long the operations take. -/
theorem starts_optimal {n : ℕ} {need waits : ℕ → ℕ → Prop} (hn : Forward n need)
    (hw : Forward n waits) (h : ∀ i j, Before need i j ↔ Before waits i j) (t : Times) :
    Respects t need (soonest n waits t) ∧
      ∀ s, Respects t need s → ∀ v, soonest n waits t v ≤ s v := by
  have h1 := no_extra_waits_optimal (need := waitsOf n need) (ws := waitsOf n waits)
    (fun w h2 => (hw _ _ ((mem_waitsOf hw).mp h2).2).1)
    (fun w h2 => by
      obtain ⟨h3, h4⟩ := (mem_waitsOf hn).mp h2
      rw [h3]
      exact (leads_iff hw).mpr ((h _ _).mp (.single h4)))
    (fun w h2 => by
      obtain ⟨h3, h4⟩ := (mem_waitsOf hw).mp h2
      rw [h3]
      exact (leads_iff hn).mpr ((h _ _).mpr (.single h4))) t
  exact ⟨(respects_iff hn).mp h1.1, fun s hs => h1.2 s ((respects_iff hn).mpr hs)⟩

/-- A wait on `i` that no other wait of `j` implies cannot be left out. -/
theorem needed_wait {R : ℕ → ℕ → Prop} {i j : ℕ}
    (h : ∀ k, R k j → ¬ Before R i k) :
    ¬ Before (fun a b => R a b ∧ ¬ (a = i ∧ b = j)) i j := by
  intro h1
  have hup : ∀ {a b}, Before (fun a b => R a b ∧ ¬ (a = i ∧ b = j)) a b → Before R a b :=
    fun h2 => by
      induction h2 with
      | single h3 => exact .single h3.1
      | tail _ h3 ih => exact ih.tail h3.1
  cases h1 with
  | single h2 => exact h2.2 ⟨rfl, rfl⟩
  | tail h2 h3 => exact h _ h3.1 (hup h2)

/-! ## In memory -/

/-- The bytes `a.2` long from `a.1`. -/
def bytesOf (a : ℕ × ℕ) : Finset ℕ := Finset.Ico a.1 (a.1 + a.2)

def cover (l : List (ℕ × ℕ)) : Finset ℕ := l.foldr (fun a U => bytesOf a ∪ U) ∅

theorem mem_cover {x : ℕ} : ∀ {l : List (ℕ × ℕ)}, x ∈ cover l ↔ ∃ a ∈ l, x ∈ bytesOf a
  | [] => by simp [cover]
  | a :: l => by
    have h : cover (a :: l) = bytesOf a ∪ cover l := rfl
    rw [h, Finset.mem_union, mem_cover (l := l)]
    simp only [List.mem_cons, exists_eq_or_imp]

theorem card_cover : ∀ {l : List (ℕ × ℕ)},
    l.Pairwise (fun a b => Disjoint (bytesOf a) (bytesOf b)) →
      (cover l).card = (l.map Prod.snd).sum
  | [], _ => rfl
  | a :: l, h => by
    obtain ⟨h1, h2⟩ := List.pairwise_cons.mp h
    have h3 : Disjoint (bytesOf a) (cover l) := by
      rw [Finset.disjoint_left]
      intro x hx hy
      obtain ⟨b, hb, hxb⟩ := mem_cover.mp hy
      exact Finset.disjoint_left.mp (h1 b hb) hx hxb
    have h4 : cover (a :: l) = bytesOf a ∪ cover l := rfl
    rw [h4, Finset.card_union_of_disjoint h3, card_cover h2, List.map_cons, List.sum_cons]
    simp [bytesOf]

/-- What lies apart within `size` bytes takes no more than them together. -/
theorem sum_le_of_apart {size : ℕ} {l : List (ℕ × ℕ)}
    (h : l.Pairwise fun a b => Disjoint (bytesOf a) (bytesOf b))
    (hin : ∀ a ∈ l, a.1 + a.2 ≤ size) : (l.map Prod.snd).sum ≤ size := by
  rw [← card_cover h, ← Finset.card_range size]
  apply Finset.card_le_card
  intro x hx
  obtain ⟨a, ha, h1⟩ := mem_cover.mp hx
  have h2 := hin a ha
  rw [bytesOf, Finset.mem_Ico] at h1
  rw [Finset.mem_range]
  omega

/-- Round the requested byte count to an arena's allocation units. -/
def blocks (unit bytes : ℕ) : ℕ :=
  if bytes % unit = 0 then bytes else bytes + (unit - bytes % unit)

/-- Rounding cannot pass a later aligned address. A positive remainder
plus the distance to that address is at least one allocation unit. -/
theorem blocks_fit {unit start bytes stop : ℕ} (hs : start % unit = 0)
    (he : stop % unit = 0) (hle : start + bytes ≤ stop) :
    start + blocks unit bytes ≤ stop := by
  unfold blocks
  split
  · exact hle
  · rename_i hr
    have hd : unit ∣ bytes % unit + (stop - (start + bytes)) := by
      apply Nat.dvd_of_mod_eq_zero
      rw [Nat.mod_add_mod, show bytes + (stop - (start + bytes)) = stop - start by omega]
      have he' : (start + (stop - start)) % unit = 0 := by rwa [Nat.add_sub_of_le (by omega : start ≤ stop)]
      rw [Nat.add_mod, hs, Nat.zero_add, Nat.mod_mod] at he'
      exact he'
    have := Nat.le_of_dvd (by omega) hd
    omega

/-- Whether two stretches of memory, each a start and a length, have a byte in common. -/
def Share (a b : ℕ × ℕ) : Prop := 0 < a.2 ∧ 0 < b.2 ∧ a.1 < b.1 + b.2 ∧ b.1 < a.1 + a.2

theorem share_iff {a b : ℕ × ℕ} : Share a b ↔ ∃ x, x ∈ bytesOf a ∧ x ∈ bytesOf b := by
  simp only [bytesOf, Finset.mem_Ico, Share]
  constructor
  · rintro ⟨h1, h2, h3, h4⟩
    exact ⟨max a.1 b.1, by omega, by omega⟩
  · rintro ⟨x, h1, h2⟩
    omega

/-- Stretches that start at whole blocks and share no byte share no block. -/
theorem blocks_apart {unit : ℕ} {a b : ℕ × ℕ} {a' b' : ℕ} (ha : a.1 % unit = 0) (hb : b.1 % unit = 0)
    (h : ¬ Share a b) (ha' : a' ≤ a.2) (hb' : b' ≤ b.2) :
    Disjoint (bytesOf (a.1, blocks unit a')) (bytesOf (b.1, blocks unit b')) := by
  rw [Finset.disjoint_left]
  intro x hx hy
  simp only [bytesOf, Finset.mem_Ico] at hx hy
  have hz : blocks unit 0 = 0 := by simp [blocks]
  have ha0 : 0 < a.2 := by
    by_contra hn
    rw [show a' = 0 by omega, hz] at hx
    omega
  have hb0 : 0 < b.2 := by
    by_contra hn
    rw [show b' = 0 by omega, hz] at hy
    omega
  apply h
  refine ⟨ha0, hb0, ?_, ?_⟩
  · by_contra hn
    have := blocks_fit hb ha (show b.1 + b' ≤ a.1 by omega)
    omega
  · by_contra hn
    have := blocks_fit ha hb (show a.1 + a' ≤ b.1 by omega)
    omega

end Rime.Graph
