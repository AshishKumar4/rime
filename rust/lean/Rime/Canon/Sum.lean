import Aeneas

/-!
# Sums over the first `n` nodes

What the canonicalization counts (edge positions, payload bytes, visited nodes) are sums of a
per-node quantity over the first `n` nodes; a buffer update changes one node's term.
-/

open Aeneas Aeneas.Std

namespace Rime.Canon

/-- `f 0 + … + f (n - 1)`. -/
def sumUpTo (f : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => sumUpTo f n + f n

@[simp] theorem sumUpTo_zero (f : ℕ → ℕ) : sumUpTo f 0 = 0 := rfl

theorem sumUpTo_succ (f : ℕ → ℕ) (n : ℕ) : sumUpTo f (n + 1) = sumUpTo f n + f n := rfl

@[simp] theorem sumUpTo_one (f : ℕ → ℕ) : sumUpTo f 1 = f 0 := by simp [sumUpTo]

theorem sumUpTo_mono_right (f : ℕ → ℕ) {m n : ℕ} (h : m ≤ n) : sumUpTo f m ≤ sumUpTo f n := by
  induction h with
  | refl => exact le_refl _
  | step _ ih => exact le_trans ih (Nat.le_add_right _ _)

theorem sumUpTo_ge (f : ℕ → ℕ) {n k : ℕ} (hk : k < n) : f k ≤ sumUpTo f n := by
  have := sumUpTo_mono_right f (show k + 1 ≤ n by omega)
  rw [sumUpTo_succ] at this
  omega

theorem sumUpTo_mono {f g : ℕ → ℕ} (n : ℕ) (h : ∀ v < n, f v ≤ g v) : sumUpTo f n ≤ sumUpTo g n := by
  induction n with
  | zero => exact le_refl _
  | succ n ih =>
    simp only [sumUpTo_succ]
    exact Nat.add_le_add (ih fun v hv => h v (by omega)) (h n (by omega))

theorem sumUpTo_congr {f g : ℕ → ℕ} (n : ℕ) (h : ∀ v < n, f v = g v) : sumUpTo f n = sumUpTo g n :=
  le_antisymm (sumUpTo_mono n fun v hv => (h v hv).le) (sumUpTo_mono n fun v hv => (h v hv).ge)

/-- Raising one node's term by `d` raises the sum by `d`. -/
theorem sumUpTo_update {f g : ℕ → ℕ} {n v d : ℕ} (hv : v < n) (hg : g v = f v + d)
    (h : ∀ w < n, w ≠ v → g w = f w) : sumUpTo g n = sumUpTo f n + d := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumUpTo_succ]
    by_cases hn : v = n
    · subst hn
      rw [sumUpTo_congr v fun w hw => h w (by omega) (by omega), hg]
      omega
    · rw [ih (by omega) (fun w hw hwv => h w (by omega) hwv), h n (by omega) (Ne.symm hn)]
      omega

theorem sumUpTo_le_mul {f : ℕ → ℕ} {n b : ℕ} (h : ∀ v < n, f v ≤ b) : sumUpTo f n ≤ n * b := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [sumUpTo_succ, Nat.succ_mul]
    exact Nat.add_le_add (ih fun v hv => h v (by omega)) (h n (by omega))

/-- The count of the first `n` nodes satisfying `p`. -/
def countUpTo (p : ℕ → Prop) [DecidablePred p] (n : ℕ) : ℕ := sumUpTo (fun v => if p v then 1 else 0) n

theorem countUpTo_le (p : ℕ → Prop) [DecidablePred p] (n : ℕ) : countUpTo p n ≤ n := by
  have := sumUpTo_le_mul (f := fun v => if p v then 1 else 0) (n := n) (b := 1)
    (fun v _ => by split <;> omega)
  simpa [countUpTo] using this

/-- Where one more node satisfies `p`, the count is one more; and short of `n` where one does not. -/
theorem countUpTo_update {p q : ℕ → Prop} [DecidablePred p] [DecidablePred q] {n v : ℕ}
    (hv : v < n) (hp : ¬ p v) (hq : q v) (h : ∀ w < n, w ≠ v → (q w ↔ p w)) :
    countUpTo q n = countUpTo p n + 1 :=
  sumUpTo_update hv (by simp [hp, hq]) fun w hw hwv => by simp [h w hw hwv]

theorem countUpTo_lt {p : ℕ → Prop} [DecidablePred p] {n v : ℕ} (hv : v < n) (hp : ¬ p v) :
    countUpTo p n < n := by
  have h1 := sumUpTo_update (f := fun w => if p w ∧ w ≠ v then 1 else 0)
    (g := fun w => if p w ∨ w = v then 1 else 0) (d := 1) hv (by simp [hp])
    (fun w _ hw => by simp [hw])
  have h2 := sumUpTo_le_mul (f := fun w => if p w ∨ w = v then 1 else 0) (n := n) (b := 1)
    (fun w _ => by split <;> omega)
  have h3 : countUpTo p n ≤ sumUpTo (fun w => if p w ∧ w ≠ v then 1 else 0) n :=
    sumUpTo_mono n fun w _ => by
      by_cases hw : w = v
      · subst hw; simp [hp]
      · simp [hw]
  omega

theorem sumUpTo_add (f g : ℕ → ℕ) (n : ℕ) :
    sumUpTo (fun v => f v + g v) n = sumUpTo f n + sumUpTo g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumUpTo_succ, ih]; omega

theorem sumUpTo_mul (c : ℕ) (f : ℕ → ℕ) (n : ℕ) :
    sumUpTo (fun v => c * f v) n = c * sumUpTo f n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumUpTo_succ, ih, Nat.mul_add]

theorem sumUpTo_const (c n : ℕ) : sumUpTo (fun _ => c) n = c * n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumUpTo_succ, ih, Nat.mul_succ]

end Rime.Canon
