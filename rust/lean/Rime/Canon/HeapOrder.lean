import Rime.Canon.Slices

/-!
# Binary heaps, apart from the algorithm

What the heapsort's proof (`Rime.Canon.Heap`) is about, over arrays read as functions: a strict weak
order given as a comparison, a heap whose nodes from `lo` on are no smaller than their children, one
whose node `r` may be (a sift-down in progress), and the swaps that move entries about.
-/

open Aeneas Aeneas.Std

namespace Rime.Canon

/-- `lt` is a strict weak order: nothing is below what is below it, and "not below" is transitive. -/
structure WeakOrder {K : Type} (lt : K → K → Bool) : Prop where
  asymm : ∀ a b, lt a b = true → lt b a = false
  trans : ∀ a b c, lt b a = false → lt c b = false → lt c a = false

theorem WeakOrder.irrefl {K : Type} {lt : K → K → Bool} (ho : WeakOrder lt) (a : K) :
    lt a a = false := by
  cases h : lt a a with
  | false => rfl
  | true => exact (ho.asymm a a h).symm.trans h |>.symm

theorem WeakOrder.lt_trans {K : Type} {lt : K → K → Bool} (ho : WeakOrder lt) {a b c : K}
    (h1 : lt a b = true) (h2 : lt b c = true) : lt a c = true := by
  cases h : lt a c with
  | true => rfl
  | false =>
    have := ho.trans b c a (ho.asymm b c h2) h
    rw [h1] at this
    exact this.symm

/-- The order a function into a weakly ordered type induces. -/
theorem WeakOrder.comap {K L : Type} {lt : L → L → Bool} (ho : WeakOrder lt) (f : K → L) :
    WeakOrder fun a b => lt (f a) (f b) :=
  ⟨fun a b => ho.asymm (f a) (f b), fun a b c => ho.trans (f a) (f b) (f c)⟩

/-- `c` is a child of node `i`. -/
def Child (i c : ℕ) : Prop := c = 2 * i + 1 ∨ c = 2 * i + 2

/-- Below `hi`, no node from `lo` on is below its children. -/
def HeapOn {K : Type} (lt : K → K → Bool) (A : ℕ → K) (lo hi : ℕ) : Prop :=
  ∀ i, lo ≤ i → ∀ c, Child i c → c < hi → lt (A i) (A c) = false

/-- As `HeapOn`, but node `r` may be below its children, which are not above its parent. -/
def Sifts {K : Type} (lt : K → K → Bool) (A : ℕ → K) (lo hi r : ℕ) : Prop :=
  (∀ i, lo ≤ i → i ≠ r → ∀ c, Child i c → c < hi → lt (A i) (A c) = false) ∧
  ∀ p, lo ≤ p → Child p r → ∀ c, Child r c → c < hi → lt (A p) (A c) = false

theorem sifts_start {K : Type} {lt : K → K → Bool} {A : ℕ → K} {lo hi : ℕ}
    (h : HeapOn lt A (lo + 1) hi) : Sifts lt A lo hi lo :=
  ⟨fun i hi1 hne => h i (by omega), fun p hp hc => by unfold Child at hc; omega⟩

theorem sifts_done {K : Type} {lt : K → K → Bool} {A : ℕ → K} {lo hi r : ℕ}
    (h : Sifts lt A lo hi r) (hr : ∀ c, Child r c → c < hi → lt (A r) (A c) = false) :
    HeapOn lt A lo hi := by
  intro i hi1 c hc hch
  by_cases hir : i = r
  · subst hir; exact hr c hc hch
  · exact h.1 i hi1 hir c hc hch

/-- Swapping node `r` with its largest child moves the sift there. -/
theorem sifts_swap {K : Type} {lt : K → K → Bool} (ho : WeakOrder lt) {A B : ℕ → K}
    {lo hi r g : ℕ} (h : Sifts lt A lo hi r) (hr : lo ≤ r) (hg : Child r g) (hgh : g < hi)
    (hlt : lt (A r) (A g) = true) (hmax : ∀ c, Child r c → c < hi → lt (A g) (A c) = false)
    (h1 : B r = A g) (h2 : B g = A r) (h3 : ∀ i, i ≠ r → i ≠ g → B i = A i) :
    Sifts lt B lo hi g := by
  have hrg : r < g := by unfold Child at hg; omega
  constructor
  · intro i hi1 hig c hc hch
    have hic : i < c := by unfold Child at hc; omega
    by_cases hir : i = r
    · subst hir
      rw [h1]
      by_cases hcg : c = g
      · subst hcg; rw [h2]; exact ho.asymm _ _ hlt
      · rw [h3 c (by omega) hcg]; exact hmax c hc hch
    · rw [h3 i hir hig]
      by_cases hcg : c = g
      · exfalso; subst hcg; unfold Child at hc hg; omega
      · by_cases hcr : c = r
        · subst hcr; rw [h1]; exact h.2 i hi1 hc g hg hgh
        · rw [h3 c hcr hcg]; exact h.1 i hi1 hir c hc hch
  · intro p hp hpg c hc hch
    have hpr : p = r := by unfold Child at hpg hg; omega
    have hgc : g < c := by unfold Child at hc; omega
    subst hpr
    rw [h1, h3 c (by omega) (by omega)]
    exact h.1 g (by omega) (by omega) c hc hch

/-- A heap's root is no smaller than any of its nodes. -/
theorem heapOn_root {K : Type} {lt : K → K → Bool} (ho : WeakOrder lt) {A : ℕ → K} {hi : ℕ}
    (h : HeapOn lt A 0 hi) : ∀ i < hi, lt (A 0) (A i) = false := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    intro hi1
    by_cases h0 : i = 0
    · subst h0; exact ho.irrefl _
    · have hp := ih ((i - 1) / 2) (by omega) (by omega)
      have hc := h ((i - 1) / 2) (Nat.zero_le _) i (by unfold Child; omega) hi1
      exact ho.trans _ _ _ hc hp

/-- Two entries of a list exchanged, the rest kept: a permutation of it. -/
theorem perm_swap {α : Type} [Inhabited α] {l l' : List α} {a b : ℕ} (ha : a < l.length)
    (hb : b < l.length) (hl : l'.length = l.length) (h1 : l'[a]! = l[b]!) (h2 : l'[b]! = l[a]!)
    (h3 : ∀ i, i ≠ a → i ≠ b → l'[i]! = l[i]!) : l'.Perm l := by
  have : l' = (l.set a l[b]).set b l[a] := by
    apply List.ext_getElem (by simp [hl])
    intro i hi1 hi2
    have hi : i < l.length := by omega
    rw [List.getElem_set, List.getElem_set, ← getElem!_pos l' i hi1]
    by_cases hbi : b = i
    · subst hbi; rw [if_pos' rfl, h2, getElem!_pos l a ha]
    · by_cases hai : a = i
      · subst hai; rw [if_neg' hbi, if_pos' rfl, h1, getElem!_pos l b hb]
      · rw [if_neg' hbi, if_neg' hai, h3 i (Ne.symm hai) (Ne.symm hbi), getElem!_pos l i hi]
  rw [this]
  exact List.set_set_perm ha hb

/-- `s` is `t` with its entries below `fin` moved among themselves. -/
def Moved {α : Type} [Inhabited α] (fin : ℕ) (s t : Slice α) : Prop :=
  s.val.Perm t.val ∧ (∀ i, fin ≤ i → get! s i = get! t i) ∧
  ∀ i < fin, ∃ k < fin, get! s i = get! t k

theorem Moved.refl {α : Type} [Inhabited α] (fin : ℕ) (s : Slice α) : Moved fin s s :=
  ⟨List.Perm.refl _, fun _ _ => rfl, fun i hi => ⟨i, hi, rfl⟩⟩

theorem Moved.trans {α : Type} [Inhabited α] {fin : ℕ} {s t u : Slice α} (h1 : Moved fin s t)
    (h2 : Moved fin t u) : Moved fin s u := by
  refine ⟨h1.1.trans h2.1, fun i hi => (h1.2.1 i hi).trans (h2.2.1 i hi), fun i hi => ?_⟩
  obtain ⟨j, hj, hij⟩ := h1.2.2 i hi
  obtain ⟨k, hk, hjk⟩ := h2.2.2 j hj
  exact ⟨k, hk, hij.trans hjk⟩

theorem moved_swap {α : Type} [Inhabited α] {fin a b : ℕ} {s s' : Slice α} (ha : a < fin)
    (hb : b < fin) (hf : fin ≤ s.length) (hl : s'.length = s.length)
    (h1 : s'.val[a]! = s.val[b]!) (h2 : s'.val[b]! = s.val[a]!)
    (h3 : ∀ i, i ≠ a → i ≠ b → s'.val[i]! = s.val[i]!) : Moved fin s' s := by
  refine ⟨perm_swap (show a < s.val.length by simp only [Slice.length] at hf; omega)
    (show b < s.val.length by simp only [Slice.length] at hf; omega) hl h1 h2 h3,
    fun i hi => h3 i (by omega) (by omega), fun i hi => ?_⟩
  by_cases hia : i = a
  · subst hia; exact ⟨b, hb, h1⟩
  by_cases hib : i = b
  · subst hib; exact ⟨a, ha, h2⟩
  exact ⟨i, hi, h3 i hia hib⟩

/-- A permutation's entries are the list's. -/
theorem entriesOf_of_perm {α : Type} [Inhabited α] {s t : Slice α} (h : s.val.Perm t.val) :
    EntriesOf s t := by
  intro i hi
  have hi' : i < s.val.length := hi
  have hm : s.val[i] ∈ t.val := h.subset (List.getElem_mem hi')
  obtain ⟨j, hj, hij⟩ := List.getElem_of_mem hm
  refine ⟨j, hj, ?_⟩
  show s.val[i]! = t.val[j]!
  rw [getElem!_pos s.val i hi', getElem!_pos t.val j hj, hij]

/-- Two lists no entry of which is below an earlier one, one a permutation of the other, hold the
same keys in the same order, for any key the order is of. -/
theorem sorted_keys_unique {K L : Type} {lt : L → L → Bool}
    (htie : ∀ a b, lt a b = false → lt b a = false → a = b) {f : K → L} {g : K → L}
    {l l' : List K} (hl : (l.map f).Pairwise fun a b => lt b a = false)
    (hl' : (l'.map g).Pairwise fun a b => lt b a = false) (hp : (l.map f).Perm (l'.map g)) :
    l.map f = l'.map g :=
  List.Perm.eq_of_pairwise (le := fun a b => lt b a = false)
    (fun a b _ _ h1 h2 => htie a b h2 h1) hl hl' hp

end Rime.Canon
