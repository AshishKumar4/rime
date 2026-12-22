import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Frame
import Rime.Canon.HeapOrder

/-!
# The heapsort (`rime_canon::cert::heapsort`)

`heapsort` sorts any slice of sort keys whose comparison computes a strict weak order and counts one:
it returns a permutation of the slice in which no entry is below an earlier one, never reading past
the slice and making at most `heapCost d` comparisons on `d` keys: each sift-down walks from a node
to a child at least twice as deep, at most `log₂ end` steps of two comparisons.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- A sort key's comparison computes `lt`, counting one comparison. -/
def Compares {K : Type} (inst : cert.SortKey K) (lt : K → K → Bool) : Prop :=
  ∀ a b (c : Std.Usize), c.val + 1 ≤ Usize.max →
    inst.less a b c ⦃ r => r.1 = lt a b ∧ r.2.val = c.val + 1 ⦄

/-- The comparisons a sift-down below `fin` makes, at most. -/
def siftCost (fin : ℕ) : ℕ := 2 * Nat.log 2 fin + 2

/-- The comparisons a heapsort of `d` keys makes, at most. -/
def heapCost (d : ℕ) : ℕ := (d / 2 + d) * siftCost d

theorem log_step {r l : ℕ} (h : 2 * r + 1 ≤ l) : Nat.log 2 (r + 1) + 1 ≤ Nat.log 2 (l + 1) := by
  have h1 : Nat.log 2 ((r + 1) * 2) = Nat.log 2 (r + 1) + 1 :=
    Nat.log_mul_base (by norm_num) (by omega)
  have h2 : Nat.log 2 ((r + 1) * 2) ≤ Nat.log 2 (l + 1) := Nat.log_mono_right (by omega)
  omega

/-- What a sift-down of node `start` below `fin` makes of `a0`, once done or while node `root` may be
below its children: `a0`'s entries below `fin` moved, and a heap from `start` on where `a0` was one
from the node after. -/
def Sifted {K : Type} [Inhabited K] (lt : K → K → Bool) (a0 arr : Slice K) (start fin : ℕ)
    (sifting : Option ℕ) : Prop :=
  Moved fin arr a0 ∧ (HeapOn lt (get! a0) (start + 1) fin → match sifting with
    | some root => Sifts lt (get! arr) start fin root
    | none => HeapOn lt (get! arr) start fin)

/-- `sift_down`'s loop: while sifting, the comparisons so far at most two a level descended; once
done, two more. -/
def Sifting {K : Type} [Inhabited K] (lt : K → K → Bool) (a0 : Slice K) (fin start : Std.Usize)
    (c0 : Std.Usize) : Slice K × Std.Usize × Std.Usize × Bool → Prop
  | (arr, c, root, more) => arr.length = a0.length ∧ start.val ≤ root.val ∧ root.val < fin.val ∧
    c.val + 2 * Nat.log 2 (start.val + 1) ≤
      c0.val + 2 * Nat.log 2 (root.val + 1) + (if more then 0 else 2) ∧
    Sifted lt a0 arr start.val fin.val (if more then some root.val else none)

/-- The larger child, or the node itself where neither child is above it, from the two comparisons
that choose it. -/
theorem largest_child {K : Type} {lt : K → K → Bool} (ho : WeakOrder lt) {A : ℕ → K}
    {hi r l lg lg1 : ℕ} (hl : l = 2 * r + 1)
    (h1 : (lg = l ∧ lt (A r) (A l) = true) ∨ (lg = r ∧ lt (A r) (A l) = false))
    (h2 : (lg1 = lg ∧ (l + 1 < hi → lt (A lg) (A (l + 1)) = false)) ∨
      (lg1 = l + 1 ∧ lt (A lg) (A (l + 1)) = true)) :
    (lg1 = r ∨ (Child r lg1 ∧ lt (A r) (A lg1) = true)) ∧
      ∀ c, Child r c → c < hi → lt (A lg1) (A c) = false := by
  subst hl
  rcases h1 with ⟨rfl, h1⟩ | ⟨rfl, h1⟩ <;> rcases h2 with ⟨rfl, h2⟩ | ⟨rfl, h2⟩
  · refine ⟨Or.inr ⟨Or.inl rfl, h1⟩, ?_⟩
    rintro c (rfl | rfl) hc
    · exact ho.irrefl _
    · exact h2 hc
  · refine ⟨Or.inr ⟨Or.inr rfl, ho.lt_trans h1 h2⟩, ?_⟩
    rintro c (rfl | rfl) hc
    · exact ho.asymm _ _ h2
    · exact ho.irrefl _
  · refine ⟨Or.inl rfl, ?_⟩
    rintro c (rfl | rfl) hc
    · exact h1
    · exact h2 hc
  · refine ⟨Or.inr ⟨Or.inr rfl, h2⟩, ?_⟩
    rintro c (rfl | rfl) hc
    · exact ho.trans _ _ _ h1 (ho.asymm _ _ h2)
    · exact ho.irrefl _

set_option linter.unusedTactic false in
/-- `sift_down(arr, start, fin, c)`: at most `siftCost fin` comparisons, the entries below `fin`
moved among themselves, and a heap from `start` on where there was one from the node after. -/
@[step]
theorem sift_down_spec {K : Type} [Inhabited K] (inst : cert.SortKey K) (lt : K → K → Bool)
    (hk : Compares inst lt) (ho : WeakOrder lt) (arr : Slice K) (start fin c : Std.Usize)
    (hs : start.val < fin.val) (hf : fin.val ≤ arr.length)
    (hc : c.val + siftCost fin.val ≤ Usize.max) :
    cert.sift_down inst arr start fin c ⦃ r =>
      r.1.length = arr.length ∧ r.2.val ≤ c.val + siftCost fin.val ∧
      Sifted lt arr r.1 start.val fin.val none ⦄ := by
  unfold cert.sift_down cert.sift_down_loop
  have hlog : ∀ x, x < fin.val → Nat.log 2 (x + 1) ≤ Nat.log 2 fin.val :=
    fun x hx => Nat.log_mono_right (by omega)
  apply loop.spec_decr_nat
    (fun (s : Slice K × Std.Usize × Std.Usize × Bool) =>
      2 * (fin.val - s.2.2.1.val) + (if s.2.2.2 then 1 else 0))
    (Sifting lt arr fin start c)
  · rintro ⟨a, cc, root, more⟩ ⟨hal, hsr, hrf, hcc, hmv, hheap⟩
    dsimp only at hal hsr hrf hcc hmv hheap ⊢
    unfold cert.sift_down_loop.body
    have hlr := hlog root.val hrf
    rcases more with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      simp only [Bool.false_eq_true, ↓reduceIte] at hcc hheap
      refine ⟨by omega, ?_, hmv, hheap⟩
      simp only [siftCost]
      have := hlog start.val hs
      omega
    simp only [↓reduceIte] at hcc hheap ⊢
    step as ⟨half, hhalf⟩
    split
    · rename_i hlt
      have hlt' : root.val < fin.val / 2 := by scalar_tac
      step as ⟨i1, hi1⟩
      step as ⟨left, hleft⟩
      step as ⟨t, ht⟩
      step as ⟨t1, ht1⟩
      have hleft' : left.val = 2 * root.val + 1 := by omega
      have htA : t = get! a root.val := by rw [ht, get!_eq _ _ (by omega)]
      have ht1A : t1 = get! a left.val := by rw [ht1, get!_eq _ _ (by omega)]
      have hc1 : cc.val + 1 ≤ Usize.max := by
        have := hlog start.val hs
        simp only [siftCost] at hc
        omega
      apply WP.spec_bind (hk t t1 cc hc1)
      rintro ⟨b, cc1⟩ ⟨hbv, hcc1⟩
      dsimp only at hbv hcc1
      simp only [Std.uncurry_apply_pair]
      have hl1 : (if b = true then ok left else ok root : Result Std.Usize) =
          ok (if b = true then left else root) := by split <;> rfl
      rw [hl1, bind_ok]
      -- the first comparison's choice
      have hlg : ((if b = true then left else root).val = left.val ∧
            lt (get! a root.val) (get! a left.val) = true) ∨
          ((if b = true then left else root).val = root.val ∧
            lt (get! a root.val) (get! a left.val) = false) := by
        rw [← htA, ← ht1A, ← hbv]
        cases b <;> simp
      generalize hg : (if b = true then left else root) = lg at hlg ⊢
      have hlgf : lg.val < fin.val := by omega
      step as ⟨right, hright⟩
      apply WP.spec_bind (Pₘ := fun (p : Std.Usize × Std.Usize) => p.1.val ≤ cc1.val + 1 ∧
        ((p.2.val = lg.val ∧ (left.val + 1 < fin.val →
            lt (get! a lg.val) (get! a (left.val + 1)) = false)) ∨
          (p.2.val = left.val + 1 ∧ lt (get! a lg.val) (get! a (left.val + 1)) = true)) ∧
        p.2.val < fin.val)
      · split
        · rename_i hrf'
          have hrf'' : right.val < fin.val := by scalar_tac
          step as ⟨t2, ht2⟩
          step as ⟨t3, ht3⟩
          have ht2A : t2 = get! a lg.val := by rw [ht2, get!_eq _ _ (by omega)]
          have ht3A : t3 = get! a (left.val + 1) := by
            rw [ht3, get!_eq _ _ (by omega), hright]
          have hc2 : cc1.val + 1 ≤ Usize.max := by
            have := hlog start.val hs
            simp only [siftCost] at hc
            omega
          apply WP.spec_bind (hk t2 t3 cc1 hc2)
          rintro ⟨b1, cc3⟩ ⟨hb1v, hcc3⟩
          dsimp only at hb1v hcc3
          simp only [Std.uncurry_apply_pair]
          have hl2 : (if b1 = true then ok right else ok lg : Result Std.Usize) =
              ok (if b1 = true then right else lg) := by split <;> rfl
          rw [hl2, bind_ok, WP.spec_ok]
          rw [ht2A, ht3A] at hb1v
          refine ⟨by first | omega | (dsimp only; omega), ?_, ?_⟩
          · cases b1
            · left; exact ⟨by simp, fun _ => hb1v.symm⟩
            · right; exact ⟨by simpa using hright, hb1v.symm⟩
          · cases b1
            · simpa using hlgf
            · simpa using hrf''
        · rename_i hrf'
          have hrf'' : ¬ right.val < fin.val := by scalar_tac
          simp only [WP.spec_ok]
          exact ⟨by omega, Or.inl ⟨rfl, fun h => absurd h (by omega)⟩, hlgf⟩
      rintro ⟨cc2, lg1⟩ ⟨hcc2, hlg1, hlg1f⟩
      dsimp only at hcc2 hlg1 hlg1f
      simp only [Std.uncurry_apply_pair]
      obtain ⟨hchild, hmax⟩ := largest_child ho (A := get! a) hleft' hlg hlg1
      split
      · rename_i heq
        have heq' : lg1.val = root.val := by rw [heq]
        simp only [WP.spec_ok]
        refine ⟨⟨hal, hsr, hrf, ?_, hmv, ?_⟩, by simp⟩
        · simp only [Bool.false_eq_true, ↓reduceIte]
          omega
        · simp only [Bool.false_eq_true, ↓reduceIte]
          intro h0
          rw [heq'] at hmax
          exact sifts_done (hheap h0) hmax
      · rename_i hne
        have hne' : lg1.val ≠ root.val := fun h => hne (scalar_eq_of_val h)
        obtain ⟨hch, habove⟩ := hchild.resolve_left hne'
        have hdeep : 2 * root.val + 1 ≤ lg1.val := by unfold Child at hch; omega
        have hls := log_step hdeep
        step as ⟨a1, ha1, ha2, ha3, ha4⟩
        refine ⟨⟨by omega, by omega, hlg1f, ?_,
          (moved_swap (by omega) hlg1f (by omega) ha1 ha2 ha3 ha4).trans hmv, ?_⟩,
          by simp; omega⟩
        · simp only [↓reduceIte]
          omega
        · simp only [↓reduceIte]
          intro h0
          exact sifts_swap ho (hheap h0) hsr hch hlg1f habove hmax ha2 ha3 ha4
    · rename_i hge
      have hge' : fin.val / 2 ≤ root.val := by scalar_tac
      simp only [WP.spec_ok]
      refine ⟨by omega, ?_, hmv, fun h0 => sifts_done (hheap h0) fun c hch hcf => ?_⟩
      · simp only [siftCost]
        have := hlog start.val hs
        omega
      · unfold Child at hch; omega
  · refine ⟨rfl, le_refl _, hs, ?_, Moved.refl _ _, ?_⟩
    · simp
    · simp only [↓reduceIte]
      exact sifts_start

theorem siftCost_mono {a b : ℕ} (h : a ≤ b) : siftCost a ≤ siftCost b := by
  have := Nat.log_mono_right (b := 2) h
  simp only [siftCost]
  omega

/-- The heap-building loop: the sift-downs from `len / 2` down to `s.2.2` done. -/
def Building {K : Type} [Inhabited K] (lt : K → K → Bool) (a0 : Slice K) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize → Prop
  | (arr, c, start) => arr.length = a0.length ∧ start.val ≤ a0.length / 2 ∧
    c.val ≤ c0.val + (a0.length / 2 - start.val) * siftCost a0.length ∧ arr.val.Perm a0.val ∧
    HeapOn lt (get! arr) start.val a0.length

/-- The sorting loop: the sift-downs below `len` down to `s.2.2` done, a heap before it, and nothing
from it on below what comes before. -/
def Sorting {K : Type} [Inhabited K] (lt : K → K → Bool) (a0 : Slice K) (c0 : Std.Usize) :
    Slice K × Std.Usize × Std.Usize → Prop
  | (arr, c, fin) => arr.length = a0.length ∧ 1 ≤ fin.val ∧ fin.val ≤ a0.length ∧
    c.val ≤ c0.val + (a0.length - fin.val) * siftCost a0.length ∧ arr.val.Perm a0.val ∧
    HeapOn lt (get! arr) 0 fin.val ∧
    ∀ i j, i < j → fin.val ≤ j → j < a0.length → lt (get! arr j) (get! arr i) = false

/-- `heapsort(arr, c)`: a permutation of the slice in which no entry is below an earlier one, at most
`heapCost` comparisons. -/
@[step]
theorem heapsort_spec {K : Type} [Inhabited K] (inst : cert.SortKey K) (lt : K → K → Bool)
    (hk : Compares inst lt) (ho : WeakOrder lt) (arr : Slice K) (c : Std.Usize)
    (hc : c.val + heapCost arr.length ≤ Usize.max) :
    cert.heapsort inst arr c ⦃ r =>
      r.1.length = arr.length ∧ r.2.val ≤ c.val + heapCost arr.length ∧ r.1.val.Perm arr.val ∧
      r.1.val.Pairwise fun a b => lt b a = false ⦄ := by
  have hsl : (Slice.len arr).val = arr.length := by simp [Slice.len, Slice.length]
  unfold cert.heapsort
  dsimp only
  split
  · rename_i h2
    simp only [WP.spec_ok]
    refine ⟨by simp, by simp, List.Perm.refl _, ?_⟩
    have hlen : arr.val.length < 2 := by
      have : (Slice.len arr).val < 2 := by scalar_tac
      rw [hsl] at this; exact this
    rw [List.pairwise_iff_getElem]
    intro i j _ hj hij
    omega
  rename_i h2
  have hlen : 2 ≤ arr.length := by rw [← hsl]; scalar_tac
  -- the comparisons the sift-downs make, `S` each at most
  have hsplit : ∀ a b : ℕ, a + b ≤ arr.length / 2 + arr.length →
      a * siftCost arr.length + b * siftCost arr.length ≤ heapCost arr.length := by
    intro a b hab
    rw [← Nat.add_mul]
    exact Nat.mul_le_mul_right _ hab
  step as ⟨start, hstart⟩
  have hstart' : start.val = arr.length / 2 := by rw [hstart, hsl]
  unfold cert.heapsort_loop0
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Slice K × Std.Usize × Std.Usize) => s.2.2.val)
    (Building lt arr c)
    (fun (r : Slice K × Std.Usize) => r.1.length = arr.length ∧
      r.2.val ≤ c.val + (arr.length / 2) * siftCost arr.length ∧ r.1.val.Perm arr.val ∧
      HeapOn lt (get! r.1) 0 arr.length)
    _ _ ?_ ?_)
  · rintro ⟨a1, c1⟩ ⟨ha1, hc1, hperm1, hheap1⟩
    dsimp only at ha1 hc1 hperm1 hheap1 ⊢
    unfold cert.heapsort_loop1
    have hfin : (arr.length / 2) * siftCost arr.length + (arr.length - 1) * siftCost arr.length ≤
        heapCost arr.length := hsplit _ _ (by omega)
    apply WP.spec_mono (loop.spec_decr_nat
      (fun (s : Slice K × Std.Usize × Std.Usize) => s.2.2.val)
      (Sorting lt arr c1)
      (fun (r : Slice K × Std.Usize) => r.1.length = arr.length ∧
        r.2.val ≤ c1.val + (arr.length - 1) * siftCost arr.length ∧ r.1.val.Perm arr.val ∧
        ∀ i j, i < j → j < arr.length → lt (get! r.1 j) (get! r.1 i) = false)
      _ _ ?_ ?_)
    · rintro ⟨a2, c2⟩ ⟨ha2, hc2, hperm2, hord2⟩
      dsimp only at ha2 hc2 hperm2 hord2
      refine ⟨ha2, ?_, hperm2, ?_⟩
      · calc c2.val ≤ c1.val + (arr.length - 1) * siftCost arr.length := hc2
          _ ≤ c.val + arr.length / 2 * siftCost arr.length +
              (arr.length - 1) * siftCost arr.length := Nat.add_le_add_right hc1 _
          _ ≤ c.val + heapCost arr.length := by
            rw [Nat.add_assoc]; exact Nat.add_le_add_left hfin _
      · rw [List.pairwise_iff_getElem]
        intro i j hi hj hij
        have := hord2 i j hij (by rw [← ha2]; exact hj)
        rwa [get!, get!, getElem!_pos a2.val j hj, getElem!_pos a2.val i hi] at this
    · rintro ⟨a, cc, fin⟩ ⟨hal, hf1, hfl, hcc, hperm, hheap, hord⟩
      dsimp only at hal hf1 hfl hcc hperm hheap hord ⊢
      unfold cert.heapsort_loop1.body
      split
      · rename_i hgt
        have hgt' : 1 < fin.val := by scalar_tac
        step as ⟨fin1, hfin1⟩
        have hal' : a.val.length = arr.length := hal
        have h0 : (0#usize : Std.Usize).val = 0 := by simp
        step as ⟨a1, hs1, hs2, hs3, hs4⟩
        rw [h0] at hs2 hs3 hs4
        have hmvS : Moved fin.val a1 a :=
          moved_swap (a := 0) (b := fin1.val) (by omega) (by omega) (by omega) hs1 hs2 hs3 hs4
        have hS := siftCost_mono (show fin1.val ≤ arr.length by omega)
        have hstep : (arr.length - fin1.val) * siftCost arr.length =
            (arr.length - fin.val) * siftCost arr.length + siftCost arr.length := by
          rw [show arr.length - fin1.val = (arr.length - fin.val) + 1 by omega, Nat.succ_mul]
        have hbound := hsplit (arr.length / 2) (arr.length - fin1.val) (by omega)
        rw [hstep] at hbound
        have hpre : cc.val + siftCost fin1.val ≤ Usize.max := by
          generalize (arr.length / 2) * siftCost arr.length = A at hbound hc1
          generalize (arr.length - fin.val) * siftCost arr.length = B at hbound hcc
          omega
        apply WP.spec_bind (sift_down_spec inst lt hk ho a1 0#usize fin1 cc (by simp; omega)
          (by omega) hpre)
        rintro ⟨a2, cc2⟩ ⟨ha2l, hcc2, hmv2, hheap2⟩
        dsimp only at ha2l hcc2 hmv2 hheap2
        simp only [Std.uncurry_apply_pair, WP.spec_ok]
        rw [h0] at hheap2
        refine ⟨⟨by omega, by omega, by omega, ?_, (hmv2.1.trans hmvS.1).trans hperm, ?_, ?_⟩,
          by omega⟩
        · rw [hstep]
          generalize (arr.length - fin.val) * siftCost arr.length = B at hcc ⊢
          omega
        · -- past the root, the swapped heap is the old one
          refine hheap2 fun i hi1 ch hch hchf => ?_
          have hic : i < ch := by unfold Child at hch; omega
          rw [show get! a1 i = get! a i from hs4 i (by omega) (by omega),
            show get! a1 ch = get! a ch from hs4 ch (by omega) (by omega)]
          exact hheap i (Nat.zero_le _) ch hch (by omega)
        · intro i j hij hfj hjl
          -- entry `i` was before `fin`, or is where it was
          have hroot := heapOn_root ho hheap
          have hbelow : ∀ k < fin1.val, ∃ m < fin.val, get! a2 k = get! a m := by
            intro k hk1
            obtain ⟨m, hm, hkm⟩ := hmv2.2.2 k hk1
            obtain ⟨m', hm', hmm⟩ := hmvS.2.2 m (by omega)
            exact ⟨m', hm', hkm.trans hmm⟩
          have hlast : get! a2 fin1.val = get! a 0 :=
            (hmv2.2.1 _ (le_refl _)).trans hs3
          have hpast : ∀ k, fin.val ≤ k → get! a2 k = get! a k := fun k hk1 =>
            (hmv2.2.1 k (by omega)).trans (hmvS.2.1 k hk1)
          by_cases hj : j = fin1.val
          · subst hj
            rw [hlast]
            obtain ⟨m, hm, him⟩ := hbelow i hij
            rw [him]; exact hroot m hm
          · rw [hpast j (by omega)]
            rcases Nat.lt_trichotomy i fin1.val with hi1 | hi1 | hi1
            · obtain ⟨m, hm, him⟩ := hbelow i hi1
              rw [him]; exact hord m j (by omega) (by omega) hjl
            · rw [hi1, hlast]; exact hord 0 j (by omega) (by omega) hjl
            · rw [hpast i (by omega)]; exact hord i j hij (by omega) hjl
      · rename_i hle
        have hfin1 : fin.val = 1 := by scalar_tac
        simp only [WP.spec_ok]
        refine ⟨hal, ?_, hperm, fun i j hij hjl => hord i j hij (by omega) hjl⟩
        rw [hfin1] at hcc
        exact hcc
    · refine ⟨ha1, by rw [hsl]; omega, by rw [hsl], by rw [hsl]; simp, hperm1,
        by rw [hsl]; exact hheap1, fun i j _ hj hjl => ?_⟩
      rw [hsl] at hj; omega
  · rintro ⟨a, cc, st⟩ ⟨hal, hst, hcc, hperm, hheap⟩
    dsimp only at hal hst hcc hperm hheap ⊢
    unfold cert.heapsort_loop0.body
    split
    · rename_i hgt
      have hgt' : 0 < st.val := by scalar_tac
      step as ⟨st1, hst1⟩
      have hstep : (arr.length / 2 - st1.val) * siftCost arr.length =
          (arr.length / 2 - st.val) * siftCost arr.length + siftCost arr.length := by
        rw [show arr.length / 2 - st1.val = (arr.length / 2 - st.val) + 1 by omega, Nat.succ_mul]
      have hbound := hsplit (arr.length / 2 - st1.val) 0 (by omega)
      rw [hstep] at hbound
      have hpre : cc.val + siftCost arr.length ≤ Usize.max := by
        simp only [Nat.zero_mul, Nat.add_zero] at hbound
        generalize (arr.length / 2 - st.val) * siftCost arr.length = X at hbound hcc
        omega
      apply WP.spec_bind (sift_down_spec inst lt hk ho a st1 (Slice.len arr) cc
        (by rw [hsl]; omega) (by rw [hsl, hal]) (by rw [hsl]; exact hpre))
      rintro ⟨a1, cc1⟩ ⟨ha1l, hcc1, hmv1, hheap1⟩
      dsimp only at ha1l hcc1 hmv1 hheap1
      rw [hsl] at hcc1 hheap1
      simp only [Std.uncurry_apply_pair, WP.spec_ok]
      refine ⟨⟨by omega, by omega, ?_, hmv1.1.trans hperm,
        hheap1 (by rw [show st1.val + 1 = st.val by omega]; exact hheap)⟩, by omega⟩
      rw [hstep]
      generalize (arr.length / 2 - st.val) * siftCost arr.length = X at hcc ⊢
      omega
    · rename_i hle
      have hst0 : st.val = 0 := by scalar_tac
      simp only [WP.spec_ok]
      rw [hst0] at hcc hheap
      exact ⟨hal, by simpa using hcc, hperm, hheap⟩
  · refine ⟨rfl, by omega, by rw [hstart']; simp, List.Perm.refl _, fun i hi1 ch hch hchl => ?_⟩
    unfold Child at hch
    omega

/-! ## The two sort keys -/

/-- The lexicographic order of two lists of numbers, a proper prefix first. -/
def lexLt : List ℕ → List ℕ → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | x :: xs, y :: ys => decide (x < y) || (decide (x = y) && lexLt xs ys)

/-- Two lists of numbers in three-way order: `-1` below, `0` equal, `1` above. -/
def ord3 (xs ys : List ℕ) : Std.I8 := if lexLt xs ys then (-1)#i8 else if xs = ys then 0#i8 else 1#i8

theorem u64_eq_val {a b : Std.U64} : a = b ↔ a.val = b.val :=
  ⟨fun h => by rw [h], fun h => Rime.Canon.scalar_eq_of_val h⟩

theorem u32_eq_val {a b : Std.U32} : a = b ↔ a.val = b.val :=
  ⟨fun h => by rw [h], fun h => Rime.Canon.scalar_eq_of_val h⟩

/-- One word of a four-word comparison decides, or passes the comparison on. -/
theorem ord3_cons (x y : ℕ) (xs ys : List ℕ) :
    ord3 (x :: xs) (y :: ys) = if x < y then (-1)#i8 else if x = y then ord3 xs ys else 1#i8 := by
  unfold ord3
  by_cases h1 : x < y
  · simp [lexLt, h1]
  by_cases h2 : x = y
  · subst h2
    simp [lexLt]
  · have h3 : ¬ (x :: xs = y :: ys) := fun e => h2 (List.cons.inj e).1
    simp [lexLt, h1, h2, h3]

@[step]
theorem words4_cmp_spec (a0 a1 a2 a3 b0 b1 b2 b3 : Std.U64) :
    cert.words4_cmp a0 a1 a2 a3 b0 b1 b2 b3 ⦃ r =>
      r = ord3 [a0.val, a1.val, a2.val, a3.val] [b0.val, b1.val, b2.val, b3.val] ⦄ := by
  unfold cert.words4_cmp
  rw [ord3_cons, ord3_cons, ord3_cons, ord3_cons]
  have hnil : ord3 [] [] = 0#i8 := by simp [ord3, lexLt]
  rw [hnil]
  simp only [bne_iff_ne, ne_eq, u64_eq_val, UScalar.lt_equiv]
  split_ifs <;> simp_all

theorem lexLt_irrefl (xs : List ℕ) : lexLt xs xs = false := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [lexLt, ih]

/-- Lists compare by their first parts of one length, then by the rest. -/
theorem lexLt_append (xs ys us vs : List ℕ) (h : xs.length = us.length) :
    lexLt (xs ++ ys) (us ++ vs) = (lexLt xs us || (decide (xs = us) && lexLt ys vs)) := by
  induction xs generalizing us with
  | nil =>
    cases us with
    | nil => simp [lexLt]
    | cons u us => simp at h
  | cons x xs ih =>
    cases us with
    | nil => simp at h
    | cons u us =>
      simp only [List.cons_append, lexLt, ih us (by simpa using h), List.cons.injEq]
      by_cases hlt : x < u
      · simp [hlt]
      by_cases hxu : x = u
      · subst hxu
        simp
      · simp [hlt, hxu]

theorem ord3_zero_iff (xs ys : List ℕ) : ord3 xs ys = 0#i8 ↔ xs = ys := by
  unfold ord3
  by_cases h : xs = ys
  · subst h
    simp [lexLt_irrefl]
  · by_cases hl : lexLt xs ys <;> simp [hl, h]

/-- Of two different lists, the first is below exactly where the three-way order is negative. -/
theorem ord3_neg (xs ys : List ℕ) (h : xs ≠ ys) : decide (ord3 xs ys < 0#i8) = lexLt xs ys := by
  unfold ord3
  by_cases hl : lexLt xs ys <;> simp [hl, h]

/-! ## The lexicographic order is one -/

theorem lexLt_cons (x y : ℕ) (xs ys : List ℕ) :
    lexLt (x :: xs) (y :: ys) = true ↔ x < y ∨ x = y ∧ lexLt xs ys = true := by
  simp [lexLt]

theorem lexLt_cons_false (x y : ℕ) (xs ys : List ℕ) :
    lexLt (x :: xs) (y :: ys) = false ↔ ¬ x < y ∧ (x = y → lexLt xs ys = false) := by
  rw [← Bool.not_eq_true, lexLt_cons, not_or, not_and, Bool.not_eq_true]

theorem lexLt_asymm : ∀ xs ys : List ℕ, lexLt xs ys = true → lexLt ys xs = false
  | [], [] => fun h => by simp [lexLt] at h
  | [], _ :: _ => fun _ => by simp [lexLt]
  | _ :: _, [] => fun h => by simp [lexLt] at h
  | x :: xs, y :: ys => fun h => by
    rw [lexLt_cons] at h
    rw [lexLt_cons_false]
    rcases h with h | ⟨rfl, h⟩
    · exact ⟨by omega, fun he => by omega⟩
    · exact ⟨lt_irrefl _, fun _ => lexLt_asymm xs ys h⟩

theorem lexLt_le_trans : ∀ xs ys zs : List ℕ, lexLt ys xs = false → lexLt zs ys = false →
    lexLt zs xs = false
  | [], _, [], _, _ => by simp [lexLt]
  | [], _, _ :: _, _, _ => by simp [lexLt]
  | _ :: _, [], _, h, _ => by simp [lexLt] at h
  | _ :: _, _ :: _, [], _, h => by simp [lexLt] at h
  | x :: xs, y :: ys, z :: zs, h1, h2 => by
    rw [lexLt_cons_false] at h1 h2 ⊢
    refine ⟨by omega, fun he => ?_⟩
    have hyx : y = x := by omega
    have hzy : z = y := by omega
    exact lexLt_le_trans xs ys zs (h1.2 hyx) (h2.2 hzy)

/-- Lists neither below the other are equal. -/
theorem lexLt_tie : ∀ xs ys : List ℕ, lexLt xs ys = false → lexLt ys xs = false → xs = ys
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => by simp [lexLt] at h
  | _ :: _, [], _, h => by simp [lexLt] at h
  | x :: xs, y :: ys, h1, h2 => by
    rw [lexLt_cons_false] at h1 h2
    have hxy : x = y := by omega
    rw [hxy, lexLt_tie xs ys (h1.2 hxy) (h2.2 hxy.symm)]

theorem lexLt_order : WeakOrder lexLt := ⟨lexLt_asymm, lexLt_le_trans⟩

/-! ## A digest as four big-endian words -/

/-- The number big-endian bytes spell. -/
def beNat (bs : List ℕ) : ℕ := unle bs.reverse

theorem fromLEBytes_toNat : ∀ l : List (BitVec 8),
    (BitVec.fromLEBytes l).toNat = unle (l.map BitVec.toNat)
  | [] => by simp [BitVec.fromLEBytes, unle]
  | b :: l => by
    have ih := fromLEBytes_toNat l
    have hlt := (BitVec.fromLEBytes l).isLt
    have hb := b.isLt
    have hp : 2 ^ (8 * (l.length + 1)) = 2 ^ (8 * l.length) * 256 := by
      rw [show 8 * (l.length + 1) = 8 * l.length + 8 by omega, pow_add]
    have hp1 : 0 < 2 ^ (8 * l.length) := by positivity
    rw [List.map_cons, unle, ← ih]
    generalize hv : (BitVec.fromLEBytes l).toNat = v at hlt ⊢
    simp only [BitVec.fromLEBytes, BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
      List.length_cons, hv]
    have h1 : b.toNat % 2 ^ (8 * (l.length + 1)) = b.toNat := Nat.mod_eq_of_lt (by rw [hp]; nlinarith)
    have h2 : v % 2 ^ (8 * (l.length + 1)) = v := Nat.mod_eq_of_lt (by rw [hp]; nlinarith)
    have h3 : v <<< 8 % 2 ^ (8 * (l.length + 1)) = v <<< 8 := by
      apply Nat.mod_eq_of_lt
      rw [hp, Nat.shiftLeft_eq]
      exact Nat.mul_lt_mul_of_pos_right hlt (by norm_num)
    rw [h1, h2, h3, Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt (by simpa using hb),
      Nat.shiftLeft_eq]
    omega

theorem from_be_bytes_val (x : Std.Array Std.U8 8#usize) :
    (core.num.U64.from_be_bytes x).val = beNat (x.val.map (·.val)) := by
  show ((core.num.U64.from_be_bytes x).bv).toNat = _
  simp only [core.num.U64.from_be_bytes, BitVec.fromBEBytes, BitVec.toNat_cast, beNat]
  rw [fromLEBytes_toNat, List.map_reverse, List.map_map]
  rfl

/-- A digest's four 8-byte words, as the numbers their big-endian bytes spell. -/
def digestWords (a : Std.Array Std.U8 32#usize) : List ℕ :=
  (List.range 4).map fun k => beNat (((a.val.map (·.val)).drop (8 * k)).take 8)

/-- `bytes32_to_be_words(a)`: the digest's four words. -/
@[step]
theorem bytes32_to_be_words_spec (a : Std.Array Std.U8 32#usize) :
    cert.bytes32_to_be_words a ⦃ r =>
      [r.1.val, r.2.1.val, r.2.2.1.val, r.2.2.2.val] = digestWords a ⦄ := by
  have hl : a.val.length = 32 := by have := a.property; simpa using this
  have hi : ∀ k : Std.Usize, k.val < 32 → Std.Array.index_usize a k = ok (a.val[k.val]!) := by
    intro k hk
    have h := Std.Array.index_usize_spec a k (by simpa using hk)
    unfold Std.Array.index_usize at h ⊢
    cases hv : a[k]? with
    | none => rw [hv] at h; simp at h
    | some x =>
      rw [hv] at h
      simp only [WP.spec_ok] at h
      rw [h, getElem!_pos a.val k.val (by omega)]
  unfold cert.bytes32_to_be_words
  simp (discharger := decide) only [hi, bind_ok, lift, WP.spec_ok, from_be_bytes_val,
    Std.Array.make_val, List.map_cons, List.map_nil]
  -- a list of 32 is its entries
  have hw : ∀ k < 4, ((a.val.map (·.val)).drop (8 * k)).take 8 =
      (List.range 8).map fun j => (a.val[8 * k + j]!).val := by
    intro k hk
    apply List.ext_getElem (by simp [hl]; omega)
    intro j hj1 hj2
    have hj : j < 8 := by simpa using hj2
    rw [List.getElem_take, List.getElem_drop, List.getElem_map, List.getElem_map,
      List.getElem_range, getElem!_pos a.val (8 * k + j) (by omega)]
  have hwords : digestWords a = [beNat ((List.range 8).map fun j => (a.val[8 * 0 + j]!).val),
      beNat ((List.range 8).map fun j => (a.val[8 * 1 + j]!).val),
      beNat ((List.range 8).map fun j => (a.val[8 * 2 + j]!).val),
      beNat ((List.range 8).map fun j => (a.val[8 * 3 + j]!).val)] := by
    simp only [digestWords, show List.range 4 = [0, 1, 2, 3] from rfl, List.map_cons, List.map_nil,
      hw 0 (by norm_num), hw 1 (by norm_num), hw 2 (by norm_num), hw 3 (by norm_num)]
  rw [hwords]
  simp [show List.range 8 = [0, 1, 2, 3, 4, 5, 6, 7] from rfl]

theorem unle_injective : ∀ {l l' : List ℕ}, l.length = l'.length → (∀ b ∈ l, b < 256) →
    (∀ b ∈ l', b < 256) → unle l = unle l' → l = l'
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, h, _, _, _ => by simp at h
  | _ :: _, [], h, _, _, _ => by simp at h
  | b :: l, b' :: l', h, h1, h2, he => by
    have hb := h1 b (by simp)
    have hb' := h2 b' (by simp)
    simp only [unle] at he
    have h3 : b = b' := by omega
    have h4 : unle l = unle l' := by omega
    rw [h3, unle_injective (by simpa using h) (fun x hx => h1 x (by simp [hx]))
      (fun x hx => h2 x (by simp [hx])) h4]

/-- A digest is its words. -/
theorem digestWords_injective {a b : Std.Array Std.U8 32#usize} (h : digestWords a = digestWords b) :
    a = b := by
  have hla : (a.val.map (·.val)).length = 32 := by
    have := a.property; simp only [List.length_map]; simpa using this
  have hlb : (b.val.map (·.val)).length = 32 := by
    have := b.property; simp only [List.length_map]; simpa using this
  have hbytes : ∀ (c : Std.Array Std.U8 32#usize) (k : ℕ),
      ∀ x ∈ ((c.val.map (·.val)).drop (8 * k)).take 8, x < 256 := by
    intro c k x hx
    obtain ⟨y, -, rfl⟩ := List.mem_map.mp (List.mem_of_mem_drop (List.mem_of_mem_take hx))
    scalar_tac
  have hw : ∀ k < 4, ((a.val.map (·.val)).drop (8 * k)).take 8 =
      ((b.val.map (·.val)).drop (8 * k)).take 8 := by
    intro k hk
    have hk' := congrArg (fun l => l[k]?) h
    simp only [digestWords, List.getElem?_map, List.getElem?_range hk, Option.map_some,
      Option.some.injEq, beNat] at hk'
    have := unle_injective (by simp [hla, hlb]) (fun x hx => hbytes a k x (by simpa using hx))
      (fun x hx => hbytes b k x (by simpa using hx)) hk'
    simpa using congrArg List.reverse this
  have hall : a.val.map (·.val) = b.val.map (·.val) := by
    apply List.ext_getElem (by rw [hla, hlb])
    intro i hi1 hi2
    have hk := congrArg (fun l => l[i % 8]?) (hw (i / 8) (by omega))
    simp only [List.getElem?_take, show i % 8 < 8 by omega, ↓reduceIte, List.getElem?_drop,
      show 8 * (i / 8) + i % 8 = i by omega] at hk
    rwa [List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2, Option.some.injEq] at hk
  rw [Array.eq_iff]
  exact List.map_injective_iff.mpr (fun x y hxy => scalar_eq_of_val hxy) hall

/-- Digests, by their words. -/
def digestLt (a b : Std.Array Std.U8 32#usize) : Bool := lexLt (digestWords a) (digestWords b)

theorem digestLt_order : WeakOrder digestLt := lexLt_order.comap digestWords

theorem digestWords_eq (a : Std.Array Std.U8 32#usize) : ∃ w0 w1 w2 w3, digestWords a =
    [w0, w1, w2, w3] := ⟨_, _, _, _, rfl⟩

@[step]
theorem bytes32_cmp_spec (a b : Std.Array Std.U8 32#usize) :
    cert.bytes32_cmp a b ⦃ r => r = ord3 (digestWords a) (digestWords b) ⦄ := by
  unfold cert.bytes32_cmp
  apply WP.spec_bind (bytes32_to_be_words_spec a)
  rintro ⟨a0, a1, a2, a3⟩ ha
  apply WP.spec_bind (bytes32_to_be_words_spec b)
  rintro ⟨b0, b1, b2, b3⟩ hb
  dsimp only at ha hb
  simp only [Std.uncurry_apply_pair]
  rw [← ha, ← hb]
  exact words4_cmp_spec a0 a1 a2 a3 b0 b1 b2 b3

/-- Digests compare by their words, one comparison counted. -/
theorem digest_compares : Compares ArrayU832.Insts.Rime_canonCertSortKey digestLt := by
  intro a b c hc
  simp only [ArrayU832.Insts.Rime_canonCertSortKey.less]
  step as ⟨c1, hc1⟩
  step as ⟨i, hi⟩
  refine ⟨?_, hc1⟩
  rw [hi, digestLt]
  by_cases h : digestWords a = digestWords b
  · rw [(ord3_zero_iff _ _).mpr h, h, lexLt_irrefl]; decide
  · exact ord3_neg _ _ h

/-- A sort key's fields in the order its comparison reads them: rank, primary digest, secondary
digest, extra degree, own digest, then original position. -/
def edgeKey (k : cert.EdgeSortKey) : List ℕ :=
  [k.sort_rank.val, k.p0.val, k.p1.val, k.p2.val, k.p3.val, k.s0.val, k.s1.val, k.s2.val, k.s3.val,
    k.extra_deg.val, k.o0.val, k.o1.val, k.o2.val, k.o3.val, k.orig_pos.val]

/-- `edge_key_less(a, b)`: whether `a`'s fields come lexicographically before `b`'s, one comparison
counted. -/
theorem edge_key_less_spec (a b : cert.EdgeSortKey) (c : Std.Usize) (hc : c.val + 1 ≤ Usize.max) :
    cert.edge_key_less a b c ⦃ r => r.1 = lexLt (edgeKey a) (edgeKey b) ∧ r.2.val = c.val + 1 ⦄ := by
  unfold cert.edge_key_less
  step as ⟨c1, hc1⟩
  have hk : ∀ k : cert.EdgeSortKey, edgeKey k = k.sort_rank.val ::
      ([k.p0.val, k.p1.val, k.p2.val, k.p3.val] ++ ([k.s0.val, k.s1.val, k.s2.val, k.s3.val] ++
        (k.extra_deg.val :: ([k.o0.val, k.o1.val, k.o2.val, k.o3.val] ++ [k.orig_pos.val])))) :=
    fun _ => rfl
  rw [hk a, hk b]
  simp only [lexLt]
  by_cases hr : a.sort_rank = b.sort_rank
  swap
  · rw [if_pos' (bne_iff_ne.mpr hr)]
    have hr' : ¬ a.sort_rank.val = b.sort_rank.val := fun e => hr (u32_eq_val.mpr e)
    simp only [WP.spec_ok, hc1, and_true, hr', decide_false, Bool.false_and, Bool.or_false,
      UScalar.lt_equiv]
  rw [if_neg' (by simp [hr])]
  have hr' : a.sort_rank.val = b.sort_rank.val := u32_eq_val.mp hr
  simp only [hr', lt_irrefl, decide_false, decide_true, Bool.false_or, Bool.true_and]
  rw [lexLt_append _ _ _ _ (by simp)]
  step with words4_cmp_spec as ⟨k1, hk1⟩
  by_cases hp : [a.p0.val, a.p1.val, a.p2.val, a.p3.val] = [b.p0.val, b.p1.val, b.p2.val, b.p3.val]
  swap
  · rw [if_pos' (by rw [hk1, bne_iff_ne, ne_eq, ord3_zero_iff]; exact hp)]
    simp only [WP.spec_ok, hc1, and_true, hk1, ord3_neg _ _ hp, hp, decide_false,
      Bool.false_and, Bool.or_false]
  rw [if_neg' (by rw [hk1, bne_iff_ne, ne_eq, not_not, ord3_zero_iff]; exact hp)]
  simp only [hp, lexLt_irrefl, decide_true, Bool.true_and, Bool.false_or]
  rw [lexLt_append _ _ _ _ (by simp)]
  step with words4_cmp_spec as ⟨k2, hk2⟩
  by_cases hs : [a.s0.val, a.s1.val, a.s2.val, a.s3.val] = [b.s0.val, b.s1.val, b.s2.val, b.s3.val]
  swap
  · rw [if_pos' (by rw [hk2, bne_iff_ne, ne_eq, ord3_zero_iff]; exact hs)]
    simp only [WP.spec_ok, hc1, and_true, hk2, ord3_neg _ _ hs, hs, decide_false,
      Bool.false_and, Bool.or_false]
  rw [if_neg' (by rw [hk2, bne_iff_ne, ne_eq, not_not, ord3_zero_iff]; exact hs)]
  simp only [hs, lexLt_irrefl, decide_true, Bool.true_and, Bool.false_or]
  by_cases hd : a.extra_deg = b.extra_deg
  swap
  · rw [if_pos' (bne_iff_ne.mpr hd)]
    have hd' : ¬ a.extra_deg.val = b.extra_deg.val := fun e => hd (u32_eq_val.mpr e)
    simp only [WP.spec_ok, hc1, and_true, lexLt, hd', decide_false, Bool.false_and,
      Bool.or_false, UScalar.lt_equiv]
  rw [if_neg' (by simp [hd])]
  have hd' : a.extra_deg.val = b.extra_deg.val := u32_eq_val.mp hd
  simp only [lexLt, hd', lt_irrefl, decide_false, decide_true, Bool.false_or, Bool.true_and]
  rw [lexLt_append _ _ _ _ (by simp)]
  step with words4_cmp_spec as ⟨k3, hk3⟩
  by_cases ho : [a.o0.val, a.o1.val, a.o2.val, a.o3.val] = [b.o0.val, b.o1.val, b.o2.val, b.o3.val]
  swap
  · rw [if_pos' (by rw [hk3, bne_iff_ne, ne_eq, ord3_zero_iff]; exact ho)]
    simp only [WP.spec_ok, hc1, and_true, hk3, ord3_neg _ _ ho, ho, decide_false,
      Bool.false_and, Bool.or_false]
  rw [if_neg' (by rw [hk3, bne_iff_ne, ne_eq, not_not, ord3_zero_iff]; exact ho)]
  rw [ho, lexLt_irrefl]
  simp only [decide_true, Bool.true_and, Bool.false_or, WP.spec_ok, hc1, and_true, lexLt,
    Bool.and_false, Bool.or_false, UScalar.lt_equiv]

/-- Edge sort keys, by their fields. -/
def edgeKeyLt (a b : cert.EdgeSortKey) : Bool := lexLt (edgeKey a) (edgeKey b)

theorem edgeKeyLt_order : WeakOrder edgeKeyLt := lexLt_order.comap edgeKey

/-- Sort keys compare by `edge_key_less`, one comparison counted. -/
theorem edge_key_compares : Compares cert.EdgeSortKey.Insts.Rime_canonCertSortKey edgeKeyLt := by
  intro a b c hc
  simp only [cert.EdgeSortKey.Insts.Rime_canonCertSortKey.less]
  exact edge_key_less_spec a b c hc

end Rime.Canon
