import Rime.Facts.Walk
import Rime.Graph.Bits
import Rime.Graph.Plan

/-!
# `rime_graph::check` on the plan's waits

`kept_order` accepts waits on earlier operations, listed in order, and then holds what they imply;
`need` adds to a matrix what the program needs before one more operation; so `check_waits` accepts exactly
where the two orders are one and no wait is implied by another.
-/

namespace Rime.Graph

open Aeneas Aeneas.Std Result rime_graph
open Rime.Canon Rime.Algebra
open Rime.Facts (branch_ok branch_err from_residual_err)

/-! ## Loops that try every index -/

/-- A loop's body at index `i` goes on to the next where `Q` holds, and stops with `no` where not. -/
abbrev Goes {β : Type} (i : ℕ) (Q : Prop) (no : β → Prop) (r : ControlFlow Std.Usize β) : Prop :=
  match r with
  | ControlFlow.cont i' => i'.val = i + 1 ∧ Q
  | ControlFlow.done y => no y ∧ ¬ Q

/-- A loop's body past its last index stops with `yes`. -/
abbrev Ends {β : Type} (yes : β → Prop) (r : ControlFlow Std.Usize β) : Prop :=
  match r with
  | ControlFlow.cont _ => False
  | ControlFlow.done y => yes y

/-- A loop that stops at the first index where `Q` fails. -/
theorem scan {β : Type} {body : Std.Usize → Result (ControlFlow Std.Usize β)} (n : ℕ)
    (Q : ℕ → Prop) (yes no : β → Prop) (i0 : Std.Usize) (h0 : i0.val ≤ n)
    (hin : ∀ i : Std.Usize, i0.val ≤ i.val → i.val < n → body i ⦃ r => Goes i.val (Q i.val) no r ⦄)
    (hout : ∀ i : Std.Usize, i.val = n → body i ⦃ r => Ends yes r ⦄) :
    loop body i0 ⦃ y => (yes y ∧ ∀ k, i0.val ≤ k → k < n → Q k) ∨
      (no y ∧ ¬ ∀ k, i0.val ≤ k → k < n → Q k) ⦄ := by
  apply loop.spec_decr_nat (fun (i : Std.Usize) => n - i.val)
    (fun (i : Std.Usize) => i0.val ≤ i.val ∧ i.val ≤ n ∧ ∀ k, i0.val ≤ k → k < i.val → Q k)
  · rintro i ⟨h1, h2, h3⟩
    rcases Nat.lt_or_ge i.val n with h4 | h4
    · apply WP.spec_mono (hin i h1 h4)
      intro r hr
      cases r with
      | cont i' =>
        obtain ⟨h5, h6⟩ := hr
        have h7 : ∀ k, i0.val ≤ k → k < i'.val → Q k := by
          intro k hk1 hk2
          rcases Nat.lt_or_ge k i.val with h8 | h8
          · exact h3 k hk1 h8
          · rw [show k = i.val by omega]
            exact h6
        have h8 : n - i'.val < n - i.val := by omega
        exact ⟨⟨by omega, by omega, h7⟩, h8⟩
      | done y => exact .inr ⟨hr.1, fun h => hr.2 (h _ h1 h4)⟩
    · apply WP.spec_mono (hout i (by omega))
      intro r hr
      cases r with
      | cont i' => exact hr.elim
      | done y => exact .inl ⟨hr, fun k hk1 hk2 => h3 k hk1 (by omega)⟩
  · exact ⟨le_refl _, h0, fun k h1 h2 => absurd h2 (by omega)⟩

theorem scan0 {β : Type} {body : Std.Usize → Result (ControlFlow Std.Usize β)} (n : ℕ)
    (Q : ℕ → Prop) (yes no : β → Prop)
    (hin : ∀ i : Std.Usize, i.val < n → body i ⦃ r => Goes i.val (Q i.val) no r ⦄)
    (hout : ∀ i : Std.Usize, i.val = n → body i ⦃ r => Ends yes r ⦄) :
    loop body 0#usize ⦃ y => (yes y ∧ ∀ k < n, Q k) ∨ (no y ∧ ¬ ∀ k < n, Q k) ⦄ := by
  apply WP.spec_mono (scan n Q yes no 0#usize (Nat.zero_le _) (fun i _ h => hin i h) hout)
  intro y hy
  have h0 : (∀ k, (0#usize : Std.Usize).val ≤ k → k < n → Q k) ↔ ∀ k < n, Q k :=
    ⟨fun h k hk => h k (Nat.zero_le _) hk, fun h k _ hk => h k hk⟩
  rw [h0] at hy
  exact hy

/-- The last steps of a loop that goes on: one more, and what held at this index. -/
theorem next_spec {β : Type} {Q : Prop} {no : β → Prop} (i : Std.Usize) (h : i.val < Usize.max)
    (hQ : Q) : (do
      let j ← i + 1#usize
      ok (ControlFlow.cont j) : Result (ControlFlow Std.Usize β)) ⦃ r => Goes i.val Q no r ⦄ := by
  refine WP.spec_bind (succ_spec i h) fun j hj => ?_
  rw [WP.spec_ok]
  exact ⟨hj, hQ⟩

theorem bool_iff {b : Bool} {C : Prop} (h : (b = true ∧ C) ∨ (b = false ∧ ¬ C)) :
    b = true ↔ C := by
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact ⟨fun _ => h2, fun _ => h1⟩
  · exact ⟨fun h3 => absurd (h1.symm.trans h3) (by decide), fun h3 => absurd h3 h2⟩

theorem bool_iff_not {b : Bool} {C : Prop} (h : (b = false ∧ C) ∨ (b = true ∧ ¬ C)) :
    b = true ↔ ¬ C := by
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact ⟨fun h3 => absurd (h1.symm.trans h3) (by decide), fun h3 => absurd h2 h3⟩
  · exact ⟨fun _ => h2, fun _ => h1⟩

/-- What the checks return. -/
abbrev Verdict : Type := core.result.Result Unit check.Violation

abbrev Accepted (r : Verdict) : Prop := r = core.result.Result.Ok ()

abbrev Refused (r : Verdict) : Prop := ∃ e, r = core.result.Result.Err e

/-- Accepted where `C` holds, and refused where it does not. -/
def Decides (r : Verdict) (C : Prop) : Prop := (Accepted r ∧ C) ∨ (Refused r ∧ ¬ C)

theorem Decides.congr {r : Verdict} {C D : Prop} (h : Decides r C)
    (hcd : C ↔ D) : Decides r D := by
  unfold Decides at *
  rwa [← hcd]

/-- A loop that refuses at the first index where `Q` fails, and accepts past the last. -/
theorem scan_decides
    {body : Std.Usize → Result (ControlFlow Std.Usize (core.result.Result Unit check.Violation))}
    {C : Prop} (n : ℕ) (Q : ℕ → Prop)
    (hin : ∀ i : Std.Usize, i.val < n → body i ⦃ r => Goes i.val (Q i.val) Refused r ⦄)
    (hout : ∀ i : Std.Usize, i.val = n → body i ⦃ r => Ends Accepted r ⦄)
    (hC : (∀ k < n, Q k) ↔ C) : loop body 0#usize ⦃ r => Decides r C ⦄ := by
  apply WP.spec_mono (scan0 n Q Accepted Refused hin hout)
  intro r hr
  exact Decides.congr (C := ∀ k < n, Q k) hr hC

theorem u64_pos {x : Std.U64} : x > 0#u64 ↔ 0 < x.val := by
  rw [gt_iff_lt, UScalar.lt_equiv]
  exact Iff.rfl

theorem usize_pos {x : Std.Usize} : x > 0#usize ↔ 0 < x.val := by
  rw [gt_iff_lt, UScalar.lt_equiv]
  exact Iff.rfl

/-! ## Lists by index -/

theorem forall_at {α : Type} {xs : List α} {R : α → Prop} :
    (∀ k < xs.length, ∀ x, xs[k]? = some x → R x) ↔ ∀ x ∈ xs, R x := by
  constructor
  · intro h x hx
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hx
    exact h k hk _ (List.getElem?_eq_getElem hk)
  · intro h k hk x hx
    rw [List.getElem?_eq_getElem hk] at hx
    cases hx
    exact h _ (List.getElem_mem _)

theorem at_eq {α : Type} {xs : List α} {k : ℕ} (hk : k < xs.length) {x y : α} (hx : x = xs[k])
    (hy : xs[k]? = some y) : y = x := by
  rw [List.getElem?_eq_getElem hk] at hy
  cases hy
  exact hx.symm

theorem deref_val {α : Type} (v : alloc.vec.Vec α) : (alloc.vec.Vec.deref v).val = v.val := by
  rw [alloc.vec.Vec.deref, Slice.from_val]

theorem mem_dims {s : Slice Std.Usize} {w : ℕ} :
    w ∈ dims s ↔ ∃ k < s.val.length, at! s k = w := by
  constructor
  · intro h
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem h
    have hk' : k < s.val.length := by simpa using hk
    refine ⟨k, hk', ?_⟩
    rw [List.getElem_map]
    exact (at!_eq s k hk').symm
  · rintro ⟨k, hk, rfl⟩
    rw [← at!_eq s k hk]
    exact List.mem_map.mpr ⟨_, List.getElem_mem _, rfl⟩

theorem dims_at {s : Slice Std.Usize} {k : ℕ} (hk : k < s.val.length) : (dims s)[k]! = at! s k := by
  rw [getElem!_pos _ _ (by simpa using hk), List.getElem_map]
  exact at!_eq s k hk

/-- A list rises where each entry is above the one before it. -/
theorem rises_iff (l : List ℕ) :
    l.Pairwise (· < ·) ↔ ∀ i < l.length, i = 0 ∨ l[i - 1]! < l[i]! := by
  rw [List.pairwise_iff_getElem]
  constructor
  · intro h i hi
    rcases Nat.eq_zero_or_pos i with h0 | h0
    · exact .inl h0
    · right
      rw [getElem!_pos l i hi, getElem!_pos l (i - 1) (by omega)]
      exact h (i - 1) i (by omega) hi (by omega)
  · intro h i j hi hj hij
    have key : ∀ d, i + d + 1 < l.length → l[i]! < l[i + d + 1]! := by
      intro d
      induction d with
      | zero =>
        intro h1
        have h2 := (h (i + 1) h1).resolve_left (by omega)
        rwa [Nat.add_sub_cancel] at h2
      | succ d ih =>
        intro h1
        have h2 := (h (i + d + 1 + 1) (by omega)).resolve_left (by omega)
        rw [Nat.add_sub_cancel] at h2
        exact lt_trans (ih (by omega)) h2
    have h3 := key (j - i - 1) (by omega)
    rw [show i + (j - i - 1) + 1 = j by omega, getElem!_pos l i hi, getElem!_pos l j hj] at h3
    exact h3

/-! ## The program and the plan, as the checker reads them -/

theorem reads_eq (x : Access) : Access.reads x = ok (reads x) := by
  rcases x with ⟨t, k⟩
  cases k <;> rfl

theorem writes_eq (x : Access) : Access.writes x = ok (writes x) := by
  rcases x with ⟨t, k⟩
  cases k <;> rfl

theorem writes_all_eq (x : Access) : Access.writes_all x = ok (writesAll x) := by
  rcases x with ⟨t, k⟩
  cases k <;> rfl

theorem touches_eq {p : Program} {j : ℕ} (h : j < p.ops.val.length) :
    touches p j = p.ops.val[j].val := by
  rw [touches, List.getElem?_eq_getElem h]
  rfl

theorem waitsOn_eq {plan : Plan} {j : ℕ} (h : j < plan.waits.val.length) :
    waitsOn plan j = plan.waits.val[j].val.map (·.val) := by
  rw [waitsOn, List.getElem?_eq_getElem h]
  rfl

theorem memory_eq {p : Program} {t : ℕ} (h : t < p.tensors.val.length) :
    memory p t = p.tensors.val[t] := by
  rw [memory, List.getElem?_eq_getElem h]
  rfl

theorem offset_eq {plan : Plan} {t : ℕ} (h : t < plan.offsets.val.length) :
    offset plan t = plan.offsets.val[t].val := by
  rw [offset, List.getElem?_eq_getElem h]
  rfl

/-- Every access names a tensor of the program. -/
def Named (p : Program) : Prop := ∀ j, ∀ x ∈ touches p j, x.tensor.val < p.tensors.val.length

/-! ## Shape -/

theorem names_tensors_spec (s : Slice Access) (n : Std.Usize) :
    check.names_tensors s n ⦃ b => b = true ↔ ∀ x ∈ s.val, x.tensor.val < n.val ⦄ := by
  unfold check.names_tensors check.names_tensors_loop
  refine WP.spec_mono (scan0 s.val.length (fun k => ∀ x, s.val[k]? = some x → x.tensor.val < n.val)
    (· = true) (· = false) ?_ ?_) fun b hb => (bool_iff hb).trans forall_at
  · intro i hi
    unfold check.names_tensors_loop.body
    rw [if_pos' (len_lt.mpr hi)]
    step with Slice.index_usize_spec as ⟨x, hx⟩
    by_cases h : n.val ≤ x.tensor.val
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr h), WP.spec_ok]
      refine ⟨rfl, fun h1 => ?_⟩
      have h2 := h1 x (by rw [List.getElem?_eq_getElem hi, hx])
      omega
    · rw [if_neg' (fun h1 => h ((UScalar.le_equiv _ _).mp h1))]
      refine next_spec _ (by scalar_tac) fun y hy => ?_
      rw [at_eq hi hx hy]
      omega
  · intro i hi
    unfold check.names_tensors_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]

theorem check_shape_spec (p : Program) (plan : Plan) :
    check.check_shape p plan ⦃ r => Decides r (plan.waits.val.length = p.ops.val.length ∧
      plan.offsets.val.length = p.tensors.val.length ∧ Named p) ⦄ := by
  unfold check.check_shape
  by_cases h1 : plan.waits.val.length = p.ops.val.length
  swap
  · rw [if_neg' (fun h => h1 (by
      have h2 := usize_eq_iff.mp h
      rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at h2)), WP.spec_ok]
    exact .inr ⟨⟨_, rfl⟩, fun h => h1 h.1⟩
  rw [if_pos' (usize_eq_iff.mpr (by rw [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val]; exact h1))]
  by_cases h2 : plan.offsets.val.length = p.tensors.val.length
  swap
  · rw [if_pos' (by
      rw [bne_iff_ne, ne_eq, usize_eq_iff, alloc.vec.Vec.len_val, alloc.vec.Vec.len_val]
      exact h2), WP.spec_ok]
    exact .inr ⟨⟨_, rfl⟩, fun h => h2 h.2.1⟩
  rw [if_neg' (by
    rw [bne_iff_ne, ne_eq, usize_eq_iff, alloc.vec.Vec.len_val, alloc.vec.Vec.len_val, not_not]
    exact h2)]
  unfold check.check_shape_loop
  refine scan_decides p.ops.val.length
    (fun j => ∀ x ∈ touches p j, x.tensor.val < p.tensors.val.length) ?_ ?_ ⟨fun h => ⟨h1, h2,
      fun j x hx => h j (touches_lt hx) x hx⟩, fun h j _ => h.2.2 j⟩
  · intro j hj
    unfold check.check_shape_loop.body
    rw [if_pos' (vec_len_lt.mpr hj)]
    step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
    step with names_tensors_spec as ⟨b, hb⟩
    rw [deref_val, hv, ← touches_eq hj, alloc.vec.Vec.len_val] at hb
    cases b with
    | true =>
      simp only [↓reduceIte]
      exact next_spec _ (by scalar_tac) (hb.mp rfl)
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨⟨_, rfl⟩, fun h => absurd (hb.mpr h) (by decide)⟩
  · intro j hj
    unfold check.check_shape_loop.body
    rw [if_neg' (fun h => by have := vec_len_lt.mp h; omega), WP.spec_ok]

/-! ## The order kept -/

theorem rising_spec (s : Slice Std.Usize) (i : Std.Usize) (hi : i.val < s.val.length) :
    check.rising s i ⦃ b => b = true ↔ i.val = 0 ∨ at! s (i.val - 1) < at! s i.val ⦄ := by
  unfold check.rising
  by_cases h : i.val = 0
  · rw [if_pos' (usize_eq_iff.mpr h), WP.spec_ok]
    exact ⟨fun _ => .inl h, fun _ => rfl⟩
  · rw [if_neg' (fun h1 => h (usize_eq_iff.mp h1))]
    step with Usize.sub_spec as ⟨i1, hi1⟩
    have hv : i1.val = i.val - 1 := by omega
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with Slice.index_usize_spec as ⟨b, hb⟩
    have hav : a.val = at! s (i.val - 1) := by
      rw [ha, ← hv]
      exact at!_eq s i1.val (show i1.val < s.val.length by omega)
    have hbv : b.val = at! s i.val := by
      rw [hb]
      exact at!_eq s i.val hi
    rw [decide_eq_true_iff, UScalar.lt_equiv, hav, hbv]
    exact ⟨.inr, fun h1 => h1.resolve_left h⟩

/-- `keep`: the waits of one operation accepted where they are on earlier ones and rise, and each, with all
before it, put before the operation. -/
theorem keep_spec {kept : order.Order} {n : ℕ} (h : Room kept n) (waits : Slice Std.Usize)
    (op : Std.Usize) (hop : op.val < n) :
    check.keep kept waits op ⦃ b o =>
      (b = true ↔ (∀ w ∈ dims waits, w < op.val) ∧ (dims waits).Pairwise (· < ·)) ∧
      (b = true → Room o n ∧ ∀ i < n, ∀ j < n, (bit o i j = true ↔ bit kept i j = true ∨
        j = op.val ∧ ∃ w ∈ dims waits, i = w ∨ bit kept i w = true)) ⦄ := by
  have hlen : (dims waits).length = waits.val.length := List.length_map _
  unfold check.keep check.keep_loop
  apply loop.spec_decr_nat (fun (s : order.Order × Std.Usize) => waits.val.length - s.2.val)
    (fun (s : order.Order × Std.Usize) => s.2.val ≤ waits.val.length ∧ Room s.1 n ∧
      (∀ k < s.2.val, at! waits k < op.val ∧ (k = 0 ∨ at! waits (k - 1) < at! waits k)) ∧
      ∀ i < n, ∀ j < n, (bit s.1 i j = true ↔ bit kept i j = true ∨
        j = op.val ∧ ∃ k < s.2.val, i = at! waits k ∨ bit kept i (at! waits k) = true))
  · rintro ⟨o, k⟩ ⟨h1, h2, h3, h4⟩
    simp only at h1 h2 h3 h4
    unfold check.keep_loop.body
    simp only
    by_cases hk : k.val < waits.val.length
    · rw [if_pos' (len_lt.mpr hk)]
      step with Slice.index_usize_spec as ⟨w, hw⟩
      have hwv : w.val = at! waits k.val := by
        rw [hw]
        exact at!_eq waits k.val hk
      have hmem : at! waits k.val ∈ dims waits := mem_dims.mpr ⟨_, hk, rfl⟩
      by_cases hlt : w.val < op.val
      swap
      · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega)), WP.spec_ok]
        dsimp only
        refine ⟨⟨fun h5 => absurd h5 (by decide), fun h5 => ?_⟩, fun h5 => absurd h5 (by decide)⟩
        have h6 := h5.1 _ hmem
        omega
      rw [if_neg' (fun h5 => by have := (UScalar.le_equiv _ _).mp h5; omega)]
      step with rising_spec waits k hk as ⟨b, hb⟩
      cases b with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine ⟨⟨fun h5 => absurd h5 (by decide), fun h5 => ?_⟩, fun h5 => absurd h5 (by decide)⟩
        have h6 := (rises_iff _).mp h5.2 k.val (by omega)
        refine absurd (hb.mpr ?_) (by decide)
        rcases h6 with h6 | h6
        · exact .inl h6
        · right
          rwa [dims_at hk, dims_at (by omega)] at h6
      | true =>
        simp only [↓reduceIte]
        step with put_spec h2 w op (by omega) hop (by omega) as ⟨o1, ho1, hb1⟩
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun k1 hk1 => ?_
        rw [WP.spec_ok]
        dsimp only
        have h5 : ∀ j < k1.val, at! waits j < op.val ∧ (j = 0 ∨ at! waits (j - 1) < at! waits j) := by
          intro j hj
          rcases Nat.lt_or_ge j k.val with h6 | h6
          · exact h3 j h6
          · rw [show j = k.val by omega]
            exact ⟨by omega, hb.mp rfl⟩
        have h6 : ∀ i < n, ∀ j < n, (bit o1 i j = true ↔ bit kept i j = true ∨
            j = op.val ∧ ∃ k < k1.val, i = at! waits k ∨ bit kept i (at! waits k) = true) := by
          intro i hi j hj
          -- the row of `w`, an earlier operation, is as it was
          have h7 : bit o i w.val = true ↔ bit kept i w.val = true := by
            rw [h4 i hi w.val (by omega)]
            exact ⟨fun h8 => h8.resolve_right fun h9 => by omega, .inl⟩
          rw [hb1 i hi j hj, h4 i hi j hj, h7, hwv]
          constructor
          · rintro ((h8 | ⟨h8, m, hm, h9⟩) | ⟨h8, h9⟩)
            · exact .inl h8
            · exact .inr ⟨h8, m, by omega, h9⟩
            · exact .inr ⟨h8, k.val, by omega, h9⟩
          · rintro (h8 | ⟨h8, m, hm, h9⟩)
            · exact .inl (.inl h8)
            · rcases Nat.lt_or_ge m k.val with h10 | h10
              · exact .inl (.inr ⟨h8, m, h10, h9⟩)
              · rw [show m = k.val by omega] at h9
                exact .inr ⟨h8, h9⟩
        have h7 : waits.val.length - k1.val < waits.val.length - k.val := by omega
        exact ⟨by omega, ho1, h5, h6, h7⟩
    · rw [if_neg' (fun h5 => hk (len_lt.mp h5)), WP.spec_ok]
      have hkl : k.val = waits.val.length := by omega
      refine ⟨⟨fun _ => ⟨fun w hw => ?_, (rises_iff _).mpr fun i hi => ?_⟩, fun _ => rfl⟩,
        fun _ => ⟨h2, fun i hi j hj => ?_⟩⟩
      · obtain ⟨m, hm, rfl⟩ := mem_dims.mp hw
        exact (h3 m (by omega)).1
      · rw [hlen] at hi
        rw [dims_at hi, dims_at (by omega)]
        exact (h3 i (by omega)).2
      · rw [h4 i hi j hj]
        constructor
        · rintro (h8 | ⟨h8, m, hm, h9⟩)
          · exact .inl h8
          · exact .inr ⟨h8, _, mem_dims.mpr ⟨m, by omega, rfl⟩, h9⟩
        · rintro (h8 | ⟨h8, w, hw, h9⟩)
          · exact .inl h8
          · obtain ⟨m, hm, rfl⟩ := mem_dims.mp hw
            exact .inr ⟨h8, m, by omega, h9⟩
  · refine ⟨Nat.zero_le _, h, fun k hk => absurd hk (Nat.not_lt_zero _), fun i _ j _ => ?_⟩
    exact ⟨.inl, fun h1 => h1.resolve_right fun ⟨_, m, hm, _⟩ => absurd hm (Nat.not_lt_zero _)⟩

/-- The waits are on earlier operations, and listed in order. -/
def Listed (plan : Plan) : Prop :=
  (∀ i j, Waits plan i j → i < j) ∧ ∀ j, (waitsOn plan j).Pairwise (· < ·)

/-- The matrix holds, for operations before `m`, what `R` implies, and nothing for the others. -/
def HoldsTo (o : order.Order) (n m : ℕ) (R : ℕ → ℕ → Prop) : Prop :=
  Room o n ∧ ∀ i < n, ∀ j < n, (bit o i j = true ↔ j < m ∧ Before R i j)

theorem kept_order_spec (plan : Plan) {n : ℕ} (hn : plan.waits.val.length = n)
    (hfit : (n + 63) / 64 * n ≤ Usize.max) :
    check.kept_order plan ⦃ r =>
      (∃ o, r = .Ok o ∧ Listed plan ∧ HoldsTo o n n (Waits plan)) ∨
        ((∃ e, r = .Err e) ∧ ¬ Listed plan) ⦄ := by
  unfold check.kept_order
  have hl := alloc.vec.Vec.len_val plan.waits
  have hl' : (alloc.vec.Vec.len plan.waits).val = n := by rw [hl]; exact hn
  step with new_spec _ (by rw [hl']; exact hfit) as ⟨o0, hr0, hb0⟩
  rw [hl'] at hr0
  unfold check.kept_order_loop
  apply loop.spec_decr_nat (fun (s : order.Order × Std.Usize) => n - s.2.val)
    (fun (s : order.Order × Std.Usize) => s.2.val ≤ n ∧ HoldsTo s.1 n s.2.val (Waits plan) ∧
      ∀ j < s.2.val, (∀ w ∈ waitsOn plan j, w < j) ∧ (waitsOn plan j).Pairwise (· < ·))
  · rintro ⟨o, op⟩ ⟨h1, ⟨h2, h3⟩, h4⟩
    simp only at h1 h2 h3 h4
    unfold check.kept_order_loop.body
    simp only
    by_cases hop : op.val < n
    · rw [if_pos' (vec_len_lt.mpr (by omega))]
      step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
      have hd : dims (alloc.vec.Vec.deref v) = waitsOn plan op.val := by
        rw [waitsOn_eq (by omega), dims, deref_val, hv]
      step with keep_spec h2 _ op hop as ⟨b, o1, hb, ho1⟩
      rw [hd] at hb ho1
      cases b with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine .inr ⟨⟨_, rfl⟩, fun h5 => absurd (hb.mpr ⟨fun w hw => h5.1 w op.val hw, h5.2 _⟩)
          (by decide)⟩
      | true =>
        simp only [↓reduceIte]
        obtain ⟨h5, h6⟩ := ho1 rfl
        obtain ⟨h7, h8⟩ := hb.mp rfl
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun op1 hop1 => ?_
        rw [WP.spec_ok]
        dsimp only
        have h9 : HoldsTo o1 n op1.val (Waits plan) := by
          refine ⟨h5, fun i hi j hj => ?_⟩
          rw [h6 i hi j hj, h3 i hi j hj]
          constructor
          · rintro (⟨h10, h11⟩ | ⟨rfl, w, hw, h11⟩)
            · exact ⟨by omega, h11⟩
            · refine ⟨by omega, before_iff.mpr ⟨w, hw, ?_⟩⟩
              rcases h11 with h11 | h11
              · exact .inl h11
              · have h12 := h7 w hw
                exact .inr ((h3 i hi w (by omega)).mp h11).2
          · rintro ⟨h10, h11⟩
            rcases Nat.lt_or_ge j op.val with h12 | h12
            · exact .inl ⟨h12, h11⟩
            · have h13 : j = op.val := by omega
              subst h13
              obtain ⟨w, hw, h14⟩ := before_iff.mp h11
              have h15 := h7 w hw
              refine .inr ⟨rfl, w, hw, ?_⟩
              rcases h14 with h14 | h14
              · exact .inl h14
              · exact .inr ((h3 i hi w (by omega)).mpr ⟨h15, h14⟩)
        have h10 : ∀ j < op1.val, (∀ w ∈ waitsOn plan j, w < j) ∧
            (waitsOn plan j).Pairwise (· < ·) := by
          intro j hj
          rcases Nat.lt_or_ge j op.val with h11 | h11
          · exact h4 j h11
          · rw [show j = op.val by omega]
            exact ⟨h7, h8⟩
        have h11 : n - op1.val < n - op.val := by omega
        exact ⟨by omega, h9, h10, h11⟩
    · rw [if_neg' (fun h5 => hop (by have := vec_len_lt.mp h5; omega)), WP.spec_ok]
      have h5 : op.val = n := by omega
      rw [h5] at h3 h4
      refine .inl ⟨o, rfl, ⟨fun i j hw => (h4 j (by have := waits_lt hw; omega)).1 i hw, fun j => ?_⟩,
        h2, h3⟩
      rcases Nat.lt_or_ge j n with h6 | h6
      · exact (h4 j h6).2
      · rw [waitsOn, List.getElem?_eq_none (by omega)]
        exact List.Pairwise.nil
  · refine ⟨Nat.zero_le _, ⟨hr0, fun i _ j _ => ?_⟩, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
    rw [hb0]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1.1 (Nat.not_lt_zero _)⟩

/-! ## The order needed -/
/-- The interval comparison in the graph checker, PJRT's view placer and CUDA's replay
checks decides whether there is an actual common byte, including empty ranges and addresses
whose one-past end would not fit in a machine word. -/
theorem overlap_spec (s l s' l' : Std.U64) :
    check.overlap s l s' l' ⦃ r => r = true ↔ Share (s.val, l.val) (s'.val, l'.val) ⦄ := by
  unfold check.overlap
  unfold Share
  simp only
  by_cases h1 : s.val ≤ s'.val
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr h1)]
    by_cases h2 : 0 < l'.val
    · rw [if_pos' (u64_pos.mpr h2)]
      step with U64.sub_spec as ⟨d, hd⟩
      rw [decide_eq_true_iff, UScalar.lt_equiv]
      omega
    · rw [if_neg' (fun h3 => h2 (u64_pos.mp h3)), WP.spec_ok]
      exact ⟨fun h3 => absurd h3 (by decide), fun h3 => absurd h3.2.1 h2⟩
  · rw [if_neg' (fun h2 => h1 ((UScalar.le_equiv _ _).mp h2))]
    by_cases h2 : 0 < l.val
    · rw [if_pos' (u64_pos.mpr h2)]
      step with U64.sub_spec as ⟨d, hd⟩
      rw [decide_eq_true_iff, UScalar.lt_equiv]
      omega
    · rw [if_neg' (fun h3 => h2 (u64_pos.mp h3)), WP.spec_ok]
      exact ⟨fun h3 => absurd h3 (by decide), fun h3 => absurd h3.1 h2⟩


theorem same_bytes_spec (p : Program) (a b : Std.Usize) (ha : a.val < p.tensors.val.length)
    (hb : b.val < p.tensors.val.length) :
    check.same_bytes (alloc.vec.Vec.deref p.tensors) a b ⦃ r =>
      r = true ↔ SameBytes p a.val b.val ⦄ := by
  have hl : (alloc.vec.Vec.deref p.tensors).length = p.tensors.val.length := Rime.Canon.deref_length _
  unfold check.same_bytes
  by_cases h : a.val = b.val
  · rw [if_pos' (usize_eq_iff.mpr h), WP.spec_ok]
    exact ⟨fun _ => .inl h, fun _ => rfl⟩
  rw [if_neg' (fun h1 => h (usize_eq_iff.mp h1))]
  step with Slice.index_usize_spec as ⟨m, hm⟩
  step with Slice.index_usize_spec as ⟨m', hm'⟩
  have hma : memory p a.val = m := by
    rw [memory_eq ha, hm]
    simp only [deref_val]
  have hmb : memory p b.val = m' := by
    rw [memory_eq hb, hm']
    simp only [deref_val]
  have hother : (∀ s l, m ≠ .At s l) ∨ (∀ s l, m' ≠ .At s l) → ¬ SameBytes p a.val b.val := by
    rintro h1 (h2 | ⟨s, l, s', l', h2, h3, -⟩)
    · exact h h2
    · rcases h1 with h1 | h1
      · exact h1 s l (hma.symm.trans h2)
      · exact h1 s' l' (hmb.symm.trans h3)
  cases m with
  | Elsewhere =>
    rw [WP.spec_ok]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hother (.inl (by simp)))⟩
  | Workspace _ _ =>
    rw [WP.spec_ok]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hother (.inl (by simp)))⟩
  | At s l =>
    cases m' with
    | Elsewhere =>
      rw [WP.spec_ok]
      exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hother (.inr (by simp)))⟩
    | Workspace _ _ =>
      rw [WP.spec_ok]
      exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hother (.inr (by simp)))⟩
    | At s' l' =>
      have key : SameBytes p a.val b.val ↔ Share (s.val, l.val) (s'.val, l'.val) := by
        constructor
        · rintro (h2 | ⟨s1, l1, s2, l2, h2, h3, h4⟩)
          · exact absurd h2 h
          · have h5 := hma.symm.trans h2
            have h6 := hmb.symm.trans h3
            cases h5
            cases h6
            exact h4
        · intro h2
          exact .inr ⟨s, l, s', l', hma, hmb, h2⟩
      rw [key]
      exact overlap_spec s l s' l'

/-- Two accesses touch the same bytes and one of them writes. -/
def Clash (p : Program) (x y : Access) : Prop :=
  (writes x = true ∨ writes y = true) ∧ SameBytes p x.tensor.val y.tensor.val

theorem not_forall_at {α : Type} {xs : List α} {R : α → Prop} :
    (¬ ∀ k < xs.length, ∀ x, xs[k]? = some x → ¬ R x) ↔ ∃ x ∈ xs, R x := by
  constructor
  · intro h
    by_contra h1
    exact h (forall_at.mpr fun x hx hr => h1 ⟨x, hx, hr⟩)
  · rintro ⟨x, hx, hr⟩ h
    exact forall_at.mp h x hx hr

theorem conflicts_with_spec (p : Program) (x : Access) (others : Slice Access)
    (hx : x.tensor.val < p.tensors.val.length)
    (ho : ∀ y ∈ others.val, y.tensor.val < p.tensors.val.length) :
    check.conflicts_with (alloc.vec.Vec.deref p.tensors) x others ⦃ b =>
      b = true ↔ ∃ y ∈ others.val, Clash p x y ⦄ := by
  unfold check.conflicts_with check.conflicts_with_loop
  refine WP.spec_mono (scan0 others.val.length (fun k => ∀ y, others.val[k]? = some y → ¬ Clash p x y)
    (· = false) (· = true) ?_ ?_) fun b hb => (bool_iff_not hb).trans not_forall_at
  · intro j hj
    have hat : others.val[j.val]? = some others.val[j.val] := List.getElem?_eq_getElem hj
    unfold check.conflicts_with_loop.body
    rw [if_pos' (len_lt.mpr hj)]
    simp only [writes_eq, bind_ok]
    apply WP.spec_bind (Pₘ := fun w => w = true ↔ writes x = true ∨ writes others.val[j.val] = true)
    · cases hw : writes x with
      | true =>
        simp only [↓reduceIte, WP.spec_ok, true_or]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, false_or]
        step with Slice.index_usize_spec as ⟨y, hy⟩
        rw [hy]
    · intro w hw
      cases w with
      | true =>
        simp only [↓reduceIte]
        step with Slice.index_usize_spec as ⟨y, hy⟩
        step with same_bytes_spec p x.tensor y.tensor hx (by rw [hy]; exact ho _ (List.getElem_mem _))
          as ⟨b, hb⟩
        have hw' := hw.mp rfl
        cases b with
        | true =>
          simp only [↓reduceIte, WP.spec_ok]
          refine ⟨rfl, fun h1 => ?_⟩
          exact h1 _ hat ⟨hw', by rw [← hy]; exact hb.mp rfl⟩
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          refine next_spec _ (by scalar_tac) fun z hz h1 => ?_
          rw [at_eq hj hy hz] at h1
          exact absurd (hb.mpr h1.2) (by decide)
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine next_spec _ (by scalar_tac) fun z hz h1 => ?_
        rw [at_eq hj rfl hz] at h1
        exact absurd (hw.mpr h1.1) (by decide)
  · intro j hj
    unfold check.conflicts_with_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]

theorem conflict_spec (p : Program) (first next : Slice Access)
    (hf : ∀ x ∈ first.val, x.tensor.val < p.tensors.val.length)
    (hn : ∀ y ∈ next.val, y.tensor.val < p.tensors.val.length) :
    check.conflict (alloc.vec.Vec.deref p.tensors) first next ⦃ b =>
      b = true ↔ ∃ x ∈ first.val, ∃ y ∈ next.val, Clash p x y ⦄ := by
  unfold check.conflict check.conflict_loop
  refine WP.spec_mono (scan0 first.val.length
    (fun k => ∀ x, first.val[k]? = some x → ¬ ∃ y ∈ next.val, Clash p x y)
    (· = false) (· = true) ?_ ?_) fun b hb => (bool_iff_not hb).trans not_forall_at
  · intro i hi
    unfold check.conflict_loop.body
    rw [if_pos' (len_lt.mpr hi)]
    step with Slice.index_usize_spec as ⟨x, hx⟩
    step with conflicts_with_spec p x next (by rw [hx]; exact hf _ (List.getElem_mem _)) hn
      as ⟨b, hb⟩
    cases b with
    | true =>
      simp only [↓reduceIte, WP.spec_ok]
      refine ⟨rfl, fun h1 => ?_⟩
      exact h1 x (by rw [List.getElem?_eq_getElem hi, hx]) (hb.mp rfl)
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine next_spec _ (by scalar_tac) fun z hz h1 => ?_
      rw [at_eq hi hx hz] at h1
      exact absurd (hb.mpr h1) (by decide)
  · intro i hi
    unfold check.conflict_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]

/-- `need`: what the program needs before `next`, added to what it needs before the operations before. -/
theorem need_spec {needed : order.Order} {n : ℕ} (p : Program) (hn : p.ops.val.length = n)
    (hp : Named p) (next : Std.Usize) (hnext : next.val < n)
    (h : HoldsTo needed n next.val (Needs p)) :
    check.need needed p next ⦃ o => HoldsTo o n (next.val + 1) (Needs p) ⦄ := by
  unfold check.need check.need_loop
  apply loop.spec_decr_nat (fun (s : order.Order × Std.Usize) => s.2.val)
    (fun (s : order.Order × Std.Usize) => s.2.val ≤ next.val ∧ Room s.1 n ∧
      ∀ i < n, ∀ j < n, (bit s.1 i j = true ↔ (j < next.val ∧ Before (Needs p) i j) ∨
        (j = next.val ∧ ∃ g, s.2.val ≤ g ∧ g < next.val ∧ Needs p g next.val ∧
          (i = g ∨ Before (Needs p) i g))))
  · rintro ⟨o, f⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold check.need_loop.body
    simp only
    by_cases hf : 0 < f.val
    · rw [if_pos' (usize_pos.mpr hf)]
      step with Usize.sub_spec as ⟨g, hg⟩
      have hgv : g.val = f.val - 1 := by omega
      have hdecr : g.val < f.val := by omega
      step with has_spec h2 g next (by omega) hnext as ⟨b, hb⟩
      have hbit := h3 g.val (by omega) next.val hnext
      rw [← hb] at hbit
      cases b with
      | true =>
        simp only [↓reduceIte, WP.spec_ok]
        obtain ⟨g1, hg1, hg2, hg3, hg4⟩ :=
          ((hbit.mp rfl).resolve_left fun h4 => absurd h4.1 (lt_irrefl _)).2
        have hg5 : Before (Needs p) g.val g1 := hg4.resolve_left (by omega)
        clear hbit
        refine ⟨by omega, h2, fun i hi j hj => ?_, hdecr⟩
        rw [h3 i hi j hj]
        constructor
        · rintro (h4 | ⟨h4, g2, h5, h6⟩)
          · exact .inl h4
          · exact .inr ⟨h4, g2, by omega, h6⟩
        · rintro (h4 | ⟨h4, g2, h5, h6, h7, h8⟩)
          · exact .inl h4
          · rcases Nat.lt_or_ge g2 f.val with h9 | h9
            · -- `g` itself, which is already before `next` through `g1`
              have h10 : g2 = g.val := by omega
              subst h10
              refine .inr ⟨h4, g1, hg1, hg2, hg3, .inr ?_⟩
              rcases h8 with h8 | h8
              · rw [h8]
                exact hg5
              · exact h8.trans hg5
            · exact .inr ⟨h4, g2, h9, h6, h7, h8⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        clear hbit
        have hgl : g.val < p.ops.val.length := by omega
        have hnl : next.val < p.ops.val.length := by omega
        step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨v', hv'⟩
        have hvt : (alloc.vec.Vec.deref v).val = touches p g.val := by
          rw [deref_val, touches_eq hgl, hv]
        have hvt' : (alloc.vec.Vec.deref v').val = touches p next.val := by
          rw [deref_val, touches_eq hnl, hv']
        step with conflict_spec p _ _ (by rw [hvt]; exact hp _) (by rw [hvt']; exact hp _)
          as ⟨c, hc⟩
        rw [hvt, hvt'] at hc
        have hneeds : c = true ↔ Needs p g.val next.val := by
          rw [hc]
          exact ⟨fun h4 => ⟨by omega, hnl, h4⟩, fun h4 => h4.2.2⟩
        cases c with
        | true =>
          simp only [↓reduceIte]
          have hneed := hneeds.mp rfl
          refine WP.spec_bind (put_spec h2 g next (by omega) hnext (by omega)) ?_
          rintro o1 ⟨ho1, hb1⟩
          rw [WP.spec_ok]
          dsimp only
          refine ⟨by omega, ho1, fun i hi j hj => ?_, hdecr⟩
          have h4 : bit o i g.val = true ↔ Before (Needs p) i g.val := by
            rw [h3 i hi g.val (by omega)]
            exact ⟨fun h5 => (h5.resolve_right fun h6 => by omega).2, fun h5 => .inl ⟨by omega, h5⟩⟩
          rw [hb1 i hi j hj, h3 i hi j hj, h4]
          constructor
          · rintro ((h5 | ⟨h5, g2, h6, h7⟩) | ⟨h5, h6⟩)
            · exact .inl h5
            · exact .inr ⟨h5, g2, by omega, h7⟩
            · exact .inr ⟨h5, g.val, le_refl _, by omega, hneed, h6⟩
          · rintro (h5 | ⟨h5, g2, h6, h7, h8, h9⟩)
            · exact .inl (.inl h5)
            · rcases Nat.lt_or_ge g2 f.val with h10 | h10
              · have h11 : g2 = g.val := by omega
                subst h11
                exact .inr ⟨h5, h9⟩
              · exact .inl (.inr ⟨h5, g2, h10, h7, h8, h9⟩)
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          refine ⟨by omega, h2, fun i hi j hj => ?_, hdecr⟩
          rw [h3 i hi j hj]
          constructor
          · rintro (h4 | ⟨h4, g2, h5, h6⟩)
            · exact .inl h4
            · exact .inr ⟨h4, g2, by omega, h6⟩
          · rintro (h4 | ⟨h4, g2, h5, h6, h7, h8⟩)
            · exact .inl h4
            · rcases Nat.lt_or_ge g2 f.val with h9 | h9
              · have h10 : g2 = g.val := by omega
                subst h10
                exact absurd (hneeds.mpr h7) (by decide)
              · exact .inr ⟨h4, g2, h9, h6, h7, h8⟩
    · rw [if_neg' (fun h4 => hf (usize_pos.mp h4)), WP.spec_ok]
      refine ⟨h2, fun i hi j hj => ?_⟩
      rw [h3 i hi j hj]
      constructor
      · rintro (⟨h4, h5⟩ | ⟨rfl, g, h5, h6, h7, h8⟩)
        · exact ⟨by omega, h5⟩
        · exact ⟨by omega, before_iff.mpr ⟨g, h7, h8⟩⟩
      · rintro ⟨h4, h5⟩
        rcases Nat.lt_or_ge j next.val with h6 | h6
        · exact .inl ⟨h6, h5⟩
        · have h7 : j = next.val := by omega
          subst h7
          obtain ⟨g, h8, h9⟩ := before_iff.mp h5
          exact .inr ⟨rfl, g, by omega, h8.1, h8, h9⟩
  · refine ⟨le_refl _, h.1, fun i hi j hj => ?_⟩
    rw [h.2 i hi j hj]
    refine ⟨.inl, fun h1 => h1.resolve_right ?_⟩
    rintro ⟨-, g, h2, h3, -⟩
    exact absurd h3 (by have : next.val ≤ g := h2; omega)

/-! ## The two compared -/

theorem same_before_spec {needed kept : order.Order} {n : ℕ} (hr : Room needed n) (hk : Room kept n)
    (next : Std.Usize) (hnext : next.val < n) :
    check.same_before needed kept next ⦃ r => Decides r (∀ k < next.val,
      (bit needed k next.val = true ↔ bit kept k next.val = true)) ⦄ := by
  unfold check.same_before check.same_before_loop
  refine scan_decides next.val (fun k => (bit needed k next.val = true ↔ bit kept k next.val = true)) ?_ ?_ Iff.rfl
  · intro f hf
    unfold check.same_before_loop.body
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hf)]
    step with has_spec hr f next (by omega) hnext as ⟨b, hb⟩
    step with has_spec hk f next (by omega) hnext as ⟨b', hb'⟩
    rw [← hb, ← hb']
    cases b <;> cases b' <;> simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    · exact next_spec _ (by scalar_tac) (by simp)
    · exact ⟨⟨_, rfl⟩, by simp⟩
    · exact ⟨⟨_, rfl⟩, by simp⟩
    · exact next_spec _ (by scalar_tac) (by simp)
  · intro f hf
    unfold check.same_before_loop.body
    rw [if_neg' (fun h => by have := (UScalar.lt_equiv _ _).mp h; omega), WP.spec_ok]

theorem before_later_spec {kept : order.Order} {n : ℕ} (hk : Room kept n) (waits : Slice Std.Usize)
    (hw : ∀ w ∈ dims waits, w < n) (i : Std.Usize) (hi : i.val < waits.val.length) :
    check.before_later kept waits i ⦃ b => b = true ↔
      ∃ j < waits.val.length, i.val < j ∧ bit kept (at! waits i.val) (at! waits j) = true ⦄ := by
  have hlen : waits.val.length ≤ Usize.max := waits.property
  unfold check.before_later
  step as ⟨i1, hi1⟩
  unfold check.before_later_loop
  refine WP.spec_mono (scan waits.val.length
    (fun j => ¬ bit kept (at! waits i.val) (at! waits j) = true)
    (· = false) (· = true) i1 (by omega) ?_ ?_) fun b hb => (bool_iff_not hb).trans ?_
  · intro j hj1 hj
    unfold check.before_later_loop.body
    rw [if_pos' (len_lt.mpr hj)]
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with Slice.index_usize_spec as ⟨c, hc⟩
    have hav : a.val = at! waits i.val := by
      rw [ha]
      exact at!_eq waits i.val hi
    have hcv : c.val = at! waits j.val := by
      rw [hc]
      exact at!_eq waits j.val hj
    step with has_spec hk a c (by rw [hav]; exact hw _ (mem_dims.mpr ⟨_, hi, rfl⟩))
      (by rw [hcv]; exact hw _ (mem_dims.mpr ⟨_, hj, rfl⟩)) as ⟨b, hb⟩
    rw [hav, hcv] at hb
    cases b with
    | true =>
      simp only [↓reduceIte, WP.spec_ok]
      exact ⟨rfl, fun h => h hb.symm⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact next_spec _ (by scalar_tac) (fun h => absurd (hb.trans h) (by decide))
  · intro j hj
    unfold check.before_later_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]
  · constructor
    · intro h
      by_contra h1
      exact h fun k hk1 hk2 h2 => h1 ⟨k, hk2, by omega, h2⟩
    · rintro ⟨j, h1, h2, h3⟩ h4
      exact h4 j (by omega) h1 h3

theorem each_needed_spec {kept : order.Order} {n : ℕ} (hk : Room kept n) (waits : Slice Std.Usize)
    (hw : ∀ w ∈ dims waits, w < n) (next : Std.Usize) :
    check.each_needed kept waits next ⦃ r => Decides r (∀ i < waits.val.length,
      ¬ ∃ j < waits.val.length, i < j ∧ bit kept (at! waits i) (at! waits j) = true) ⦄ := by
  unfold check.each_needed check.each_needed_loop
  refine scan_decides waits.val.length
    (fun i => ¬ ∃ j < waits.val.length, i < j ∧ bit kept (at! waits i) (at! waits j) = true) ?_ ?_ Iff.rfl
  · intro i hi
    unfold check.each_needed_loop.body
    rw [if_pos' (len_lt.mpr hi)]
    step with before_later_spec hk waits hw i hi as ⟨b, hb⟩
    cases b with
    | true =>
      simp only [↓reduceIte]
      refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun a ha => ?_
      rw [WP.spec_ok]
      exact ⟨⟨_, rfl⟩, fun h => h (hb.mp rfl)⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact next_spec _ (by scalar_tac) (fun h => absurd (hb.mpr h) (by decide))
  · intro i hi
    unfold check.each_needed_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]

/-- The plan's waits imply the orders the program needs and no others, and none is implied by another. -/
def Exact (p : Program) (plan : Plan) : Prop :=
  (∀ i j, Before (Needs p) i j ↔ Before (Waits plan) i j) ∧
    ∀ i j k, Waits plan i j → Waits plan k j → ¬ Before (Waits plan) i k

theorem check_waits_spec (p : Program) (plan : Plan) {n : ℕ} (hn : p.ops.val.length = n)
    (hw : plan.waits.val.length = n) (hfit : (n + 63) / 64 * n ≤ Usize.max) (hp : Named p)
    (hl : Listed plan) {kept : order.Order} (hk : HoldsTo kept n n (Waits plan)) :
    check.check_waits p plan kept ⦃ r => Decides r (Exact p plan) ⦄ := by
  have hforward : Forward n (Waits plan) := fun i j h => ⟨hl.1 i j h, hw ▸ waits_lt h⟩
  have hneeds : Forward n (Needs p) := hn ▸ needs_forward p
  unfold check.check_waits
  have hlen : (alloc.vec.Vec.len p.ops).val = n := by
    rw [alloc.vec.Vec.len_val]
    exact hn
  step with new_spec _ (by rw [hlen]; exact hfit) as ⟨o0, hr0, hb0⟩
  rw [hlen] at hr0
  unfold check.check_waits_loop
  apply loop.spec_decr_nat (fun (s : order.Order × Std.Usize) => n - s.2.val)
    (fun (s : order.Order × Std.Usize) => s.2.val ≤ n ∧ HoldsTo s.1 n s.2.val (Needs p) ∧
      ∀ j < s.2.val, (∀ i, Before (Needs p) i j ↔ Before (Waits plan) i j) ∧
        ∀ i k, Waits plan i j → Waits plan k j → ¬ Before (Waits plan) i k)
  · rintro ⟨o, next⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold check.check_waits_loop.body
    simp only
    by_cases hx : next.val < n
    · rw [if_pos' (vec_len_lt.mpr (by omega))]
      step with need_spec p hn hp next hx h2 as ⟨o1, ho1⟩
      step with same_before_spec ho1.1 hk.1 next hx as ⟨r, hr⟩
      -- the row of `next` in both matrices, as orders
      have hrow : (∀ k < next.val, (bit o1 k next.val = true ↔ bit kept k next.val = true)) ↔
          ∀ i, Before (Needs p) i next.val ↔ Before (Waits plan) i next.val := by
        have h4 : ∀ k < next.val, (bit o1 k next.val = true ↔ Before (Needs p) k next.val) := by
          intro k hk1
          rw [ho1.2 k (by omega) next.val hx]
          exact ⟨fun h5 => h5.2, fun h5 => ⟨by omega, h5⟩⟩
        have h5 : ∀ k < next.val, (bit kept k next.val = true ↔ Before (Waits plan) k next.val) := by
          intro k hk1
          rw [hk.2 k (by omega) next.val hx]
          exact ⟨fun h5 => h5.2, fun h5 => ⟨hx, h5⟩⟩
        constructor
        · intro h6 i
          rcases Nat.lt_or_ge i next.val with h7 | h7
          · rw [← h4 i h7, ← h5 i h7]
            exact h6 i h7
          · constructor
            · intro h8
              have := (Before.forward hneeds _ _ h8).1
              omega
            · intro h8
              have := (Before.forward hforward _ _ h8).1
              omega
        · intro h6 k hk1
          rw [h4 k hk1, h5 k hk1]
          exact h6 k
      rcases hr with ⟨rfl, h4⟩ | ⟨⟨e, rfl⟩, h4⟩
      swap
      · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
        exact .inr ⟨⟨_, rfl⟩, fun h5 => h4 (hrow.mpr fun i => h5.1 i next.val)⟩
      simp only [branch_ok, bind_ok]
      step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
      have hd : dims (alloc.vec.Vec.deref v) = waitsOn plan next.val := by
        rw [waitsOn_eq (by omega), dims, deref_val, hv]
      have hlt : ∀ w ∈ dims (alloc.vec.Vec.deref v), w < n := by
        intro w hw1
        rw [hd] at hw1
        have := hl.1 w next.val hw1
        omega
      step with each_needed_spec hk.1 _ hlt next as ⟨r1, hr1⟩
      -- no wait of `next` before another of them
      have honce : (∀ i < (alloc.vec.Vec.deref v).val.length,
          ¬ ∃ j < (alloc.vec.Vec.deref v).val.length, i < j ∧
            bit kept (at! (alloc.vec.Vec.deref v) i) (at! (alloc.vec.Vec.deref v) j) = true) ↔
          ∀ i k, Waits plan i next.val → Waits plan k next.val → ¬ Before (Waits plan) i k := by
        generalize alloc.vec.Vec.deref v = s at hd hlt
        have hbit : ∀ a < s.val.length, ∀ b < s.val.length,
            (bit kept (at! s a) (at! s b) = true ↔ Before (Waits plan) (at! s a) (at! s b)) := by
          intro a ha b hb
          have h6 := hlt _ (mem_dims.mpr ⟨b, hb, rfl⟩)
          rw [hk.2 _ (hlt _ (mem_dims.mpr ⟨a, ha, rfl⟩)) _ h6]
          exact ⟨fun h7 => h7.2, fun h7 => ⟨h6, h7⟩⟩
        constructor
        · intro h5 i k hi hk1 h6
          have hi' : i ∈ dims s := by rw [hd]; exact hi
          have hk' : k ∈ dims s := by rw [hd]; exact hk1
          obtain ⟨a, ha, rfl⟩ := mem_dims.mp hi'
          obtain ⟨b, hb, rfl⟩ := mem_dims.mp hk'
          rcases Nat.lt_or_ge a b with h7 | h7
          · exact h5 a ha ⟨b, hb, h7, (hbit a ha b hb).mpr h6⟩
          · -- later in the list is no earlier, so not before
            have h8 := (Before.forward hforward _ _ h6).1
            have h9 := hl.2 next.val
            rw [← hd, List.pairwise_iff_getElem] at h9
            rcases Nat.eq_or_lt_of_le h7 with h10 | h10
            · rw [h10] at h8
              exact lt_irrefl _ h8
            · have h11 := h9 b a (by simpa using hb) (by simpa using ha) h10
              rw [List.getElem_map, List.getElem_map] at h11
              have h12 := at!_eq s a ha
              have h13 := at!_eq s b hb
              omega
        · rintro h5 a ha ⟨b, hb, -, h6⟩
          refine h5 _ _ ?_ ?_ ((hbit a ha b hb).mp h6)
          · show at! s a ∈ waitsOn plan next.val
            rw [← hd]
            exact mem_dims.mpr ⟨a, ha, rfl⟩
          · show at! s b ∈ waitsOn plan next.val
            rw [← hd]
            exact mem_dims.mpr ⟨b, hb, rfl⟩
      rcases hr1 with ⟨rfl, h5⟩ | ⟨⟨e, rfl⟩, h5⟩
      swap
      · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
        exact .inr ⟨⟨_, rfl⟩, fun h6 => h5 (honce.mpr fun i k => h6.2 i next.val k)⟩
      simp only [branch_ok, bind_ok]
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun next1 hnext1 => ?_
      rw [WP.spec_ok]
      dsimp only
      have h6 : ∀ j < next1.val, (∀ i, Before (Needs p) i j ↔ Before (Waits plan) i j) ∧
          ∀ i k, Waits plan i j → Waits plan k j → ¬ Before (Waits plan) i k := by
        intro j hj
        rcases Nat.lt_or_ge j next.val with h7 | h7
        · exact h3 j h7
        · rw [show j = next.val by omega]
          exact ⟨hrow.mp h4, honce.mp h5⟩
      have h7 : n - next1.val < n - next.val := by omega
      exact ⟨by omega, by rw [hnext1]; exact ho1, h6, h7⟩
    · rw [if_neg' (fun h4 => hx (by have := vec_len_lt.mp h4; omega)), WP.spec_ok]
      refine .inl ⟨rfl, fun i j => ?_, fun i j k hi hk1 => ?_⟩
      · rcases Nat.lt_or_ge j n with h4 | h4
        · exact (h3 j (by omega)).1 i
        · constructor
          · intro h5
            have := (Before.forward hneeds _ _ h5).2
            omega
          · intro h5
            have := (Before.forward hforward _ _ h5).2
            omega
      · have := (hforward _ _ hi).2
        exact (h3 j (by omega)).2 i k hi hk1
  · refine ⟨Nat.zero_le _, ⟨hr0, fun i _ j _ => ?_⟩, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
    rw [hb0]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1.1 (Nat.not_lt_zero _)⟩

end Rime.Graph
