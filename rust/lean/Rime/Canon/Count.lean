import Rime.Canon.Sum

/-!
# Counting by components

The members of Tarjan's components, laid out segment by segment, are the nodes it reached, each
once: counting members by a property of their component counts the reached nodes by it, and a
sum of the segments' lengths over the components with that property is that count.
-/

namespace Rime.Canon

/-- A run of equal terms. -/
theorem sumUpTo_segment {f : ℕ → ℕ} {a b c : ℕ} (hab : a ≤ b)
    (h : ∀ j, a ≤ j → j < b → f j = c) : sumUpTo f b = sumUpTo f a + c * (b - a) := by
  induction b, hab using Nat.le_induction with
  | base => simp
  | succ b hab ih =>
    rw [sumUpTo_succ, ih (fun j h1 h2 => h j h1 (by omega)), h b hab (by omega),
      show b + 1 - a = (b - a) + 1 by omega, Nat.mul_succ]
    omega

/-- Summing over the segments `[off i, off (i + 1))` of the first `k` components, a term constant on
each segment. -/
theorem sumUpTo_segments {f off seg : ℕ → ℕ} {count : ℕ} (h0 : off 0 = 0)
    (hle : ∀ i < count, off i ≤ off (i + 1))
    (hseg : ∀ i < count, ∀ j, off i ≤ j → j < off (i + 1) → f j = seg i) :
    ∀ k ≤ count, sumUpTo f (off k) = sumUpTo (fun i => seg i * (off (i + 1) - off i)) k := by
  intro k hk
  induction k with
  | zero => simp [h0]
  | succ k ih =>
    rw [sumUpTo_segment (hle k (by omega)) (hseg k (by omega)), ih (by omega), sumUpTo_succ]

theorem countUpTo_eq_card (p : ℕ → Prop) [DecidablePred p] (n : ℕ) :
    countUpTo p n = ((Finset.range n).filter p).card := by
  induction n with
  | zero => simp [countUpTo]
  | succ n ih =>
    rw [countUpTo, sumUpTo_succ, ← countUpTo, ih, Finset.range_add_one, Finset.filter_insert]
    split
    · rw [Finset.card_insert_of_notMem (by simp)]
    · simp

/-- Counting through a bijection. -/
theorem countUpTo_bij {p q : ℕ → Prop} [DecidablePred p] [DecidablePred q] {M n : ℕ}
    (e : ℕ → ℕ) (hmap : ∀ j < M, p j → e j < n ∧ q (e j))
    (hinj : ∀ j < M, ∀ j' < M, e j = e j' → j = j')
    (hsurj : ∀ v < n, q v → ∃ j < M, p j ∧ e j = v) : countUpTo p M = countUpTo q n := by
  rw [countUpTo_eq_card, countUpTo_eq_card]
  apply Finset.card_nbij e
  · intro j hj
    simp at hj ⊢
    exact hmap j hj.1 hj.2
  · intro j hj j' hj' h
    simp at hj hj'
    exact hinj j hj.1 j' hj'.1 h
  · intro v hv
    simp at hv
    obtain ⟨j, hj, hpj, hjv⟩ := hsurj v hv.1 hv.2
    exact ⟨j, by simp [hj, hpj], hjv⟩

theorem countUpTo_mono {p q : ℕ → Prop} [DecidablePred p] [DecidablePred q] {n : ℕ}
    (h : ∀ v < n, p v → q v) : countUpTo p n ≤ countUpTo q n :=
  sumUpTo_mono n fun v hv => by
    by_cases hp : p v
    · simp [hp, h v hv hp]
    · simp only [hp, ↓reduceIte]; omega

theorem sumUpTo_eq_sum (f : ℕ → ℕ) (n : ℕ) : sumUpTo f n = ∑ v ∈ Finset.range n, f v := by
  induction n with
  | zero => simp
  | succ n ih => rw [sumUpTo_succ, ih, Finset.sum_range_succ]

/-- A cost summed over distinct nodes is at most the cost summed over them all. -/
theorem sumUpTo_comp_le {f e : ℕ → ℕ} {L n : ℕ} (hlt : ∀ k < L, e k < n)
    (hinj : ∀ k < L, ∀ k' < L, e k = e k' → k = k') :
    sumUpTo (fun k => f (e k)) L ≤ sumUpTo f n := by
  rw [sumUpTo_eq_sum, sumUpTo_eq_sum, ← Finset.sum_image (f := f) (s := Finset.range L) (g := e)
    (fun x hx y hy h => hinj x (by simpa using hx) y (by simpa using hy) h)]
  apply Finset.sum_le_sum_of_subset
  intro v hv
  simp only [Finset.mem_image, Finset.mem_range] at hv ⊢
  obtain ⟨k, hk, rfl⟩ := hv
  exact hlt k hk

/-- One more node satisfying `q` but not `p`, where `p` implies `q`: strictly fewer satisfy `p`. -/
theorem countUpTo_lt_of {p q : ℕ → Prop} [DecidablePred p] [DecidablePred q] {n v : ℕ}
    (h : ∀ w < n, p w → q w) (hv : v < n) (hq : q v) (hp : ¬ p v) :
    countUpTo p n < countUpTo q n := by
  have h1 := sumUpTo_update (f := fun w => if p w then 1 else 0)
    (g := fun w => if p w ∨ w = v then 1 else 0) (d := 1) hv (by simp [hp])
    (fun w _ hw => by simp [hw])
  have h2 : sumUpTo (fun w => if p w ∨ w = v then 1 else 0) n ≤ countUpTo q n :=
    sumUpTo_mono n fun w hw => by
      by_cases hw' : w = v
      · subst hw'; simp [hq]
      · by_cases hpw : p w
        · simp [hpw, h w hw hpw]
        · simp [hpw, hw']
  unfold countUpTo at h2 ⊢
  omega

end Rime.Canon
