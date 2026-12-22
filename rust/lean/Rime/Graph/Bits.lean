import Rime.Canon.Slices
import Rime.Algebra.Kernel
import RimeGraph.Funs

/-!
# The matrix of bits that `rime_graph::order::Order` keeps an order in

One row an operation, a bit for each other: `bit o i j` says `i` is before `j`. Of a matrix that has
room for `n` operations (`Room`), `new` holds no order, `has` reads one bit, and `put` puts an operation
and all before it before another, changing nothing else.
-/

namespace Rime.Graph

open Aeneas Aeneas.Std Result rime_graph
open Rime.Canon Rime.Algebra

/-- Whether the matrix has `i` before `j`. -/
def bit (o : order.Order) (i j : ℕ) : Bool :=
  (o.bits.val[j * o.words.val + i / 64]!).val.testBit (i % 64)

/-- The matrix has a row of `n` bits or more for each of `n` operations. -/
structure Room (o : order.Order) (n : ℕ) : Prop where
  wide : n ≤ 64 * o.words.val
  size : o.bits.val.length = o.words.val * n

theorem Room.word {o : order.Order} {n : ℕ} (h : Room o n) {i : ℕ} (hi : i < n) :
    i / 64 < o.words.val := by
  have := h.wide
  omega

theorem cell_lt {w x j n : ℕ} (hx : x < w) (hj : j < n) : j * w + x < w * n := by
  have h1 : (j + 1) * w ≤ n * w := Nat.mul_le_mul_right w hj
  rw [Nat.succ_mul] at h1
  rw [Nat.mul_comm w n]
  omega

theorem cell_inj {w a b x y : ℕ} (hx : x < w) (hy : y < w) (h : a * w + x = b * w + y) :
    a = b ∧ x = y := by
  rcases Nat.lt_trichotomy a b with h1 | h1 | h1
  · have h2 : (a + 1) * w ≤ b * w := Nat.mul_le_mul_right w h1
    rw [Nat.succ_mul] at h2
    omega
  · subst h1
    exact ⟨rfl, by omega⟩
  · have h2 : (b + 1) * w ≤ a * w := Nat.mul_le_mul_right w h1
    rw [Nat.succ_mul] at h2
    omega

theorem bits_fit (v : alloc.vec.Vec Std.U64) : v.val.length ≤ Usize.max := v.property

/-- One more, where there is one. -/
theorem succ_spec (i : Std.Usize) (h : i.val < Usize.max) :
    (i + 1#usize : Result Std.Usize) ⦃ j => j.val = i.val + 1 ⦄ := by
  step as ⟨j, hj⟩
  exact hj

/-- `kept.has(i, j)` reads the bit. -/
theorem has_spec {o : order.Order} {n : ℕ} (h : Room o n) (i j : Std.Usize) (hi : i.val < n)
    (hj : j.val < n) : order.Order.has o i j ⦃ b => b = bit o i.val j.val ⦄ := by
  have h1 := cell_lt (h.word hi) hj
  have h2 := h.size
  have h3 := bits_fit o.bits
  have h4 : o.bits.length = o.bits.val.length := rfl
  unfold order.Order.has
  step as ⟨a, ha⟩
  step as ⟨b, hb⟩
  step as ⟨c, hc⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
  step as ⟨d, hd⟩
  step as ⟨e, he⟩
  step as ⟨f, hf⟩
  have hcv : c.val = j.val * o.words.val + i.val / 64 := by omega
  have hxv : o.bits.val[j.val * o.words.val + i.val / 64]! = x := by
    rw [← hcv, getElem!_pos _ _ (by omega), hx]
  have hfv : f.val = x.val >>> (i.val % 64) % 2 := by
    rw [hf, UScalar.val_and, he, hd, show (1#u64 : Std.U64).val = 1 from rfl, Nat.and_one_is_mod]
  rw [bit, hxv, Nat.testBit_eq_decide_div_mod_eq, ← Nat.shiftRight_eq_div_pow, ← hfv]
  by_cases h5 : f.val = 1
  · rw [decide_eq_true h5, decide_eq_true ((UScalar.eq_equiv _ _).mpr h5)]
  · rw [decide_eq_false h5, decide_eq_false (fun h6 => h5 ((UScalar.eq_equiv _ _).mp h6))]

/-- `Order::new(n)`: room for `n` operations, none before another. -/
theorem new_spec (n : Std.Usize) (hn : (n.val + 63) / 64 * n.val ≤ Usize.max) :
    order.Order.new n ⦃ o => Room o n.val ∧ ∀ i j, bit o i j = false ⦄ := by
  unfold order.Order.new
  step as ⟨w, hw⟩
  have hwv : w.val = (n.val + 63) / 64 := by
    exact hw.trans ((Nat.ceilDiv_eq_add_pred_div _ _).trans (by omega))
  rw [← hwv] at hn
  step as ⟨s, hs⟩
  step with alloc.vec.from_elem_global_spec as ⟨v, hv, hvl⟩
  refine ⟨⟨by show n.val ≤ 64 * w.val; omega, by rw [← hs, ← hvl]⟩, fun i j => ?_⟩
  show ((v.val[j * w.val + i / 64]!).val.testBit (i % 64)) = false
  rw [hv]
  rcases Nat.lt_or_ge (j * w.val + i / 64) s.val with h | h
  · rw [getElem!_pos _ _ (by rw [List.length_replicate]; exact h), List.getElem_replicate]
    exact Nat.zero_testBit _
  · rw [getElem!_neg _ _ (by rw [List.length_replicate]; omega)]
    exact Nat.zero_testBit _

/-- The words of row `first` before `k` added to those of row `next`. -/
theorem put_loop_spec {o : order.Order} {n : ℕ} (h : Room o n) (first next : Std.Usize)
    (hf : first.val < n) (hn : next.val < n) (_hne : first.val ≠ next.val) :
    order.Order.put_loop o first next 0#usize ⦃ w v => w = o.words ∧
      v.val.length = o.bits.val.length ∧
      ∀ j < n, ∀ x < o.words.val, (v.val[j * o.words.val + x]!).val =
        if j = next.val then
          (o.bits.val[j * o.words.val + x]!).val |||
            (o.bits.val[first.val * o.words.val + x]!).val
        else (o.bits.val[j * o.words.val + x]!).val ⦄ := by
  have h2 := h.size
  unfold order.Order.put_loop
  apply loop.spec_decr_nat (fun (s : order.Order × Std.Usize) => o.words.val - s.2.val)
    (fun (s : order.Order × Std.Usize) => s.1.words = o.words ∧ s.2.val ≤ o.words.val ∧
      s.1.bits.val.length = o.bits.val.length ∧
      ∀ j < n, ∀ x < o.words.val, (s.1.bits.val[j * o.words.val + x]!).val =
        if j = next.val ∧ x < s.2.val then
          (o.bits.val[j * o.words.val + x]!).val |||
            (o.bits.val[first.val * o.words.val + x]!).val
        else (o.bits.val[j * o.words.val + x]!).val)
  · rintro ⟨⟨words, v⟩, k⟩ ⟨h3, h4, h5, h6⟩
    simp only at h3 h4 h5 h6
    subst h3
    unfold order.Order.put_loop.body
    have h7 := bits_fit v
    have h8 : v.length = v.val.length := rfl
    by_cases hk : k.val < o.words.val
    · have h9 := cell_lt hk hf
      have h10 := cell_lt hk hn
      simp only
      rw [if_pos' ((UScalar.lt_equiv _ _).mpr hk)]
      step as ⟨a, ha⟩
      step as ⟨b, hb⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨old, hold⟩
      step as ⟨c, hc⟩
      step as ⟨d, hd⟩
      step with alloc.vec.Vec.index_mut_usize_spec as ⟨mine, back, hmine, hback⟩
      step as ⟨e, he⟩
      refine WP.spec_bind (succ_spec k (by scalar_tac)) fun k1 hk1 => ?_
      rw [WP.spec_ok]
      dsimp only
      have hbv : b.val = first.val * o.words.val + k.val := by omega
      have hdv : d.val = next.val * o.words.val + k.val := by omega
      have holdv : old.val = (o.bits.val[first.val * o.words.val + k.val]!).val := by
        have h11 := h6 first.val hf k.val hk
        rw [if_neg' (by omega), ← hbv, getElem!_pos _ _ (by omega)] at h11
        rw [hold, h11, hbv]
      have hminev : mine.val = (o.bits.val[next.val * o.words.val + k.val]!).val := by
        have h11 := h6 next.val hn k.val hk
        rw [if_neg' (by omega), ← hdv, getElem!_pos _ _ (by omega)] at h11
        rw [hmine, h11, hdv]
      have hdecr : o.words.val - k1.val < o.words.val - k.val := by omega
      refine ⟨rfl, by omega, ?_, ?_, hdecr⟩
      · rw [hback, alloc.vec.Vec.set_val_eq, List.length_set]
        exact h5
      · intro j hj x hx
        have hcell := cell_lt hx hj
        rw [hback, alloc.vec.Vec.set_val_eq]
        by_cases h12 : j = next.val ∧ x = k.val
        · obtain ⟨rfl, rfl⟩ := h12
          rw [← hdv, getElem!_pos _ _ (by rw [List.length_set]; omega), List.getElem_set_self,
            if_pos' ⟨rfl, by omega⟩, he, UScalar.val_or, hminev, holdv, hdv]
        · have h13 : d.val ≠ j * o.words.val + x := by
            intro h14
            rw [hdv] at h14
            have h15 := cell_inj hk hx h14
            exact h12 ⟨h15.1.symm, h15.2.symm⟩
          rw [getElem!_pos _ _ (by rw [List.length_set]; omega), List.getElem_set_ne h13,
            ← getElem!_pos v.val _ (by omega), h6 j hj x hx]
          by_cases h14 : j = next.val
          · by_cases h15 : x < k.val
            · rw [if_pos' ⟨h14, h15⟩, if_pos' ⟨h14, by omega⟩]
            · rw [if_neg' (fun h => h15 h.2), if_neg' (fun h => h12 ⟨h14, by omega⟩)]
          · rw [if_neg' (fun h => h14 h.1), if_neg' (fun h => h14 h.1)]
    · simp only
      rw [if_neg' (fun h => hk ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      refine ⟨rfl, h5, fun j hj x hx => ?_⟩
      rw [h6 j hj x hx]
      by_cases h9 : j = next.val
      · rw [if_pos' ⟨h9, by omega⟩, if_pos' h9]
      · rw [if_neg' (fun h => h9 h.1), if_neg' h9]
  · refine ⟨rfl, Nat.zero_le _, rfl, fun j _ x _ => ?_⟩
    rw [if_neg' (fun h => absurd h.2 (Nat.not_lt_zero _))]

/-- `kept.put(first, next)`: `first`, and all before it, is before `next`; nothing else changes. -/
theorem put_spec {o : order.Order} {n : ℕ} (h : Room o n) (first next : Std.Usize)
    (hf : first.val < n) (hn : next.val < n) (hne : first.val ≠ next.val) :
    order.Order.put o first next ⦃ o' => Room o' n ∧ ∀ i < n, ∀ j < n,
      (bit o' i j = true ↔ bit o i j = true ∨
        j = next.val ∧ (i = first.val ∨ bit o i first.val = true)) ⦄ := by
  have h2 := h.size
  have h3 := cell_lt (h.word hf) hn
  unfold order.Order.put
  step with put_loop_spec h first next hf hn hne as ⟨w, v, hw, hvl, hv⟩
  subst hw
  have h4 := bits_fit v
  have h5 : v.length = v.val.length := rfl
  step as ⟨a, ha⟩
  step as ⟨m, hm⟩
  step as ⟨c, hc⟩
  step as ⟨d, hd⟩
  step as ⟨e, he⟩
  step with alloc.vec.Vec.index_mut_usize_spec as ⟨mine, back, hmine, hback⟩
  step as ⟨f, hf2⟩
  have hev : e.val = next.val * o.words.val + first.val / 64 := by omega
  have hmv : m.val = 2 ^ (first.val % 64) := by
    rw [hm, ha, Nat.shiftLeft_eq, Nat.one_mul, show U64.size = 2 ^ 64 by
      rw [U64.size_def, U64.numBits_def, UScalarTy.U64_numBits_eq]]
    apply Nat.mod_eq_of_lt
    exact Nat.pow_lt_pow_right (by omega) (Nat.mod_lt _ (by omega))
  refine ⟨⟨h.wide, ?_⟩, fun i hi j hj => ?_⟩
  · show (back f).val.length = _
    rw [hback, alloc.vec.Vec.set_val_eq, List.length_set, hvl]
    exact h2
  have hx := h.word hi
  have hcell := cell_lt hx hj
  have hvj := hv j hj _ hx
  show (((back f).val[j * o.words.val + i / 64]!).val.testBit (i % 64) = true) ↔ _
  rw [hback, alloc.vec.Vec.set_val_eq]
  by_cases h6 : e.val = j * o.words.val + i / 64
  · obtain ⟨h7, h8⟩ := cell_inj (h.word hf) hx (hev.symm.trans h6)
    subst h7
    have h9 : mine.val = (v.val[next.val * o.words.val + i / 64]!).val := by
      rw [← h6, getElem!_pos _ _ (by omega), hmine]
    rw [← h6, getElem!_pos _ _ (by rw [List.length_set]; omega), List.getElem_set_self, hf2,
      UScalar.val_or, Nat.testBit_or, h9, hvj, if_pos' rfl, Nat.testBit_or, hmv, Nat.testBit_two_pow]
    simp only [bit, Bool.or_eq_true, decide_eq_true_eq, true_and]
    have h10 : first.val % 64 = i % 64 ↔ i = first.val := by omega
    rw [h10]
    tauto
  · rw [getElem!_pos _ _ (by rw [List.length_set]; omega), List.getElem_set_ne h6,
      ← getElem!_pos v.val _ (by omega), hvj]
    by_cases h7 : j = next.val
    · subst h7
      have h8 : i ≠ first.val := fun h9 => h6 (by rw [hev, h9])
      rw [if_pos' rfl, Nat.testBit_or]
      simp only [bit, Bool.or_eq_true, true_and, h8, false_or]
    · rw [if_neg' h7]
      simp only [bit, h7, false_and, or_false]

end Rime.Graph
