import Rime.Canon.Valid
import Rime.Graph.Waits
import NV.Bounds.Rate

/-!
# `rime_graph::check` accepts exactly the valid plans

`check_spec`: where its tables are allocations Rust allows (`Fits`), `check` returns without a panic, and returns `Ok`
where the plan is `Valid` and an error where it is not. What a valid plan guarantees is `Rime.Graph.Plan`'s.
-/

namespace Rime.Graph

open Aeneas Aeneas.Std Result rime_graph
open Rime.Canon Rime.Algebra
open Rime.Facts (branch_ok branch_err from_residual_err)

/-- Tensor `t` is workspace. -/
def IsSpace (p : Program) (t : ℕ) : Prop := ∃ b l, memory p t = .Workspace b l

/-! ## What is read was written -/

theorem reads_written_spec (p : Program) (hp : Named p) (written : Slice Bool)
    (hlen : written.val.length = p.tensors.val.length) (op : Std.Usize)
    (hop : op.val < p.ops.val.length) :
    check.reads_written p written op ⦃ r => Decides r (∀ x ∈ touches p op.val, reads x = true →
      IsSpace p x.tensor.val → written.val[x.tensor.val]! = true) ⦄ := by
  unfold check.reads_written
  step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
  have hvt : v.val = touches p op.val := by rw [touches_eq hop, hv]
  unfold check.reads_written_loop
  refine scan_decides v.val.length (fun k => ∀ x, v.val[k]? = some x → reads x = true →
    IsSpace p x.tensor.val → written.val[x.tensor.val]! = true) ?_ ?_ (by rw [forall_at, hvt])
  · intro i hi
    unfold check.reads_written_loop.body
    rw [if_pos' (vec_len_lt.mpr hi)]
    step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
    have hxt : x.tensor.val < p.tensors.val.length := by
      apply hp op.val
      rw [← hvt, hx]
      exact List.getElem_mem _
    step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
    have hmem : memory p x.tensor.val = m := by rw [memory_eq hxt, hm]
    apply WP.spec_bind (Pₘ := fun b => b = true ↔ IsSpace p x.tensor.val)
    · cases m <;> rw [WP.spec_ok] <;> simp [IsSpace, hmem]
    intro b hb
    cases b with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine next_spec _ (lt_of_lt_of_le hi v.property) fun y hy _ h2 => ?_
      rw [at_eq hi hx hy] at h2
      exact absurd (hb.mpr h2) (by decide)
    | true =>
      simp only [↓reduceIte, reads_eq, bind_ok]
      cases hr : reads x with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        refine next_spec _ (lt_of_lt_of_le hi v.property) fun y hy h1 _ => ?_
        rw [at_eq hi hx hy, hr] at h1
        exact absurd h1 (by decide)
      | true =>
        simp only [↓reduceIte]
        refine WP.spec_bind (Slice.index_usize_spec _ _ (by rw [Slice.length, hlen]; exact hxt))
          fun w hw => ?_
        have hwv : written.val[x.tensor.val]! = w := by
          rw [getElem!_pos _ _ (by rw [hlen]; exact hxt), hw]
        cases w with
        | true =>
          simp only [↓reduceIte]
          refine next_spec _ (lt_of_lt_of_le hi v.property) fun y hy _ _ => ?_
          rw [at_eq hi hx hy, hwv]
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [WP.spec_ok]
          refine ⟨⟨_, rfl⟩, fun h => ?_⟩
          have h1 := h x (by rw [List.getElem?_eq_getElem hi, hx]) hr (hb.mp rfl)
          rw [hwv] at h1
          exact absurd h1 (by decide)
  · intro i hi
    unfold check.reads_written_loop.body
    rw [if_neg' (fun h => by have := vec_len_lt.mp h; omega), WP.spec_ok]

/-- One of `xs` writes all of tensor `t`. -/
def WritesAll (xs : List Access) (t : ℕ) : Prop := ∃ x ∈ xs, x.tensor.val = t ∧ writesAll x = true

theorem write_spec (written : Slice Bool) (accesses : Slice Access)
    (hn : ∀ x ∈ accesses.val, x.tensor.val < written.val.length) :
    check.write written accesses ⦃ w => w.val.length = written.val.length ∧
      ∀ t < written.val.length, (w.val[t]! = true ↔ written.val[t]! = true ∨
        WritesAll accesses.val t) ⦄ := by
  unfold check.write check.write_loop
  apply loop.spec_decr_nat (fun (s : Slice Bool × Std.Usize) => accesses.val.length - s.2.val)
    (fun (s : Slice Bool × Std.Usize) => s.2.val ≤ accesses.val.length ∧
      s.1.val.length = written.val.length ∧ ∀ t < written.val.length,
        (s.1.val[t]! = true ↔ written.val[t]! = true ∨ WritesAll (accesses.val.take s.2.val) t))
  · rintro ⟨w, i⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold check.write_loop.body
    simp only
    by_cases hi : i.val < accesses.val.length
    · rw [if_pos' (len_lt.mpr hi)]
      refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun x hx => ?_
      have hxt : x.tensor.val < written.val.length := hn x (by rw [hx]; exact List.getElem_mem _)
      simp only [writes_all_eq, bind_ok]
      refine WP.spec_bind (Pₘ := fun w1 : Slice Bool => w1.val.length = written.val.length ∧
        ∀ t < written.val.length, (w1.val[t]! = true ↔ w.val[t]! = true ∨
          x.tensor.val = t ∧ writesAll x = true)) ?_ ?_
      · cases hw : writesAll x with
        | true =>
          simp only [↓reduceIte]
          apply WP.spec_mono (Slice.update_spec w x.tensor true (by rw [Slice.length, h2]; exact hxt))
          intro w1 hw1
          subst hw1
          refine ⟨by rw [Slice.set_val_eq, List.length_set]; exact h2, fun t ht => ?_⟩
          have h4 := get!_set w x.tensor true t (by rw [Slice.length, h2]; exact hxt)
          simp only [get!] at h4
          rw [h4]
          by_cases h5 : t = x.tensor.val
          · rw [if_pos' h5]
            simp [h5]
          · rw [if_neg' h5]
            exact ⟨.inl, fun h6 => h6.resolve_right fun h7 => h5 h7.1.symm⟩
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨h2, fun t _ => ⟨.inl, fun h6 => h6.resolve_right fun h7 =>
            absurd h7.2 (by decide)⟩⟩
      · rintro w1 ⟨h4, h5⟩
        refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun i1 hi1 => ?_
        rw [WP.spec_ok]
        have hdecr : accesses.val.length - i1.val < accesses.val.length - i.val := by omega
        refine ⟨⟨by show i1.val ≤ _; omega, h4, fun t ht => ?_⟩, hdecr⟩
        show w1.val[t]! = true ↔ written.val[t]! = true ∨ WritesAll (accesses.val.take i1.val) t
        rw [h5 t ht, h3 t ht, hi1, take_succ_of_lt _ _ hi, ← hx]
        unfold WritesAll
        simp only [List.mem_append, List.mem_singleton, or_and_right, exists_or, exists_eq_left,
          or_assoc]
    · rw [if_neg' (fun h => hi (len_lt.mp h)), WP.spec_ok]
      rw [List.take_of_length_le (by omega)] at h3
      exact ⟨h2, h3⟩
  · refine ⟨Nat.zero_le _, rfl, fun t _ => ?_⟩
    show written.val[t]! = true ↔ written.val[t]! = true ∨ WritesAll (accesses.val.take 0) t
    rw [List.take_zero]
    exact ⟨.inl, fun h => h.resolve_right fun ⟨x, hx, _⟩ => absurd hx List.not_mem_nil⟩

/-- All of a workspace tensor is written by an earlier operation than any that reads it. -/
def Written (p : Program) : Prop :=
  ∀ j, ∀ x ∈ touches p j, reads x = true → IsSpace p x.tensor.val →
    ∃ i < j, WritesAll (touches p i) x.tensor.val

theorem check_first_uses_spec (p : Program) (hp : Named p) :
    check.check_first_uses p ⦃ r => Decides r (Written p) ⦄ := by
  unfold check.check_first_uses
  refine WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl) ?_
  rintro w0 ⟨hw0, hwl⟩
  rw [alloc.vec.Vec.len_val] at hw0
  unfold check.check_first_uses_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Bool × Std.Usize) => p.ops.val.length - s.2.val)
    (fun (s : alloc.vec.Vec Bool × Std.Usize) => s.2.val ≤ p.ops.val.length ∧
      s.1.val.length = p.tensors.val.length ∧
      (∀ t < p.tensors.val.length, (s.1.val[t]! = true ↔ ∃ i < s.2.val, WritesAll (touches p i) t)) ∧
      ∀ j < s.2.val, ∀ x ∈ touches p j, reads x = true → IsSpace p x.tensor.val →
        ∃ i < j, WritesAll (touches p i) x.tensor.val)
  · rintro ⟨w, op⟩ ⟨h1, h2, h3, h4⟩
    simp only at h1 h2 h3 h4
    unfold check.check_first_uses_loop.body
    simp only
    by_cases hop : op.val < p.ops.val.length
    · rw [if_pos' (vec_len_lt.mpr hop)]
      refine WP.spec_bind (reads_written_spec p hp (alloc.vec.Vec.deref w)
        (by rw [deref_val]; exact h2) op hop) fun r hr => ?_
      have hread : (∀ x ∈ touches p op.val, reads x = true → IsSpace p x.tensor.val →
          (alloc.vec.Vec.deref w).val[x.tensor.val]! = true) ↔
          ∀ x ∈ touches p op.val, reads x = true → IsSpace p x.tensor.val →
            ∃ i < op.val, WritesAll (touches p i) x.tensor.val := by
        rw [deref_val]
        constructor
        · intro h5 x hx h6 h7
          exact (h3 _ (hp _ x hx)).mp (h5 x hx h6 h7)
        · intro h5 x hx h6 h7
          exact (h3 _ (hp _ x hx)).mpr (h5 x hx h6 h7)
      rcases hr with ⟨rfl, h5⟩ | ⟨⟨e, rfl⟩, h5⟩
      swap
      · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
        exact .inr ⟨⟨_, rfl⟩, fun h6 => h5 (hread.mpr (h6 op.val))⟩
      simp only [branch_ok, bind_ok, lift, alloc.vec.Vec.deref_mut]
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec p.ops op hop) fun v hv => ?_
      have hvt : (alloc.vec.Vec.deref v).val = touches p op.val := by
        rw [deref_val, touches_eq hop, hv]
      refine WP.spec_bind (write_spec w.slice (alloc.vec.Vec.deref v) (fun x hx => ?_)) ?_
      · rw [hvt] at hx
        show x.tensor.val < w.val.length
        rw [h2]
        exact hp _ x hx
      rintro w1 ⟨h6, h7⟩
      rw [hvt] at h7
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun op1 hop1 => ?_
      rw [WP.spec_ok]
      have hdecr : p.ops.val.length - op1.val < p.ops.val.length - op.val := by omega
      have h8 : w1.val.length = p.tensors.val.length := h6.trans h2
      have h9 : ∀ t < p.tensors.val.length,
          (w1.val[t]! = true ↔ ∃ i < op1.val, WritesAll (touches p i) t) := by
        intro t ht
        have h10 := h7 t (by show t < w.val.length; omega)
        have h11 : w.slice.val[t]! = true ↔ ∃ i < op.val, WritesAll (touches p i) t := h3 t ht
        rw [h10, h11]
        constructor
        · rintro (⟨i, hi, h12⟩ | h12)
          · exact ⟨i, by omega, h12⟩
          · exact ⟨op.val, by omega, h12⟩
        · rintro ⟨i, hi, h12⟩
          rcases Nat.lt_or_ge i op.val with h13 | h13
          · exact .inl ⟨i, h13, h12⟩
          · rw [show i = op.val by omega] at h12
            exact .inr h12
      have h10 : ∀ j < op1.val, ∀ x ∈ touches p j, reads x = true → IsSpace p x.tensor.val →
          ∃ i < j, WritesAll (touches p i) x.tensor.val := by
        intro j hj
        rcases Nat.lt_or_ge j op.val with h11 | h11
        · exact h4 j h11
        · rw [show j = op.val by omega]
          exact hread.mp h5
      exact ⟨⟨by show op1.val ≤ _; omega, h8, h9, h10⟩, hdecr⟩
    · rw [if_neg' (fun h => hop (vec_len_lt.mp h)), WP.spec_ok]
      exact .inl ⟨rfl, fun j x hx => h4 j (by have := touches_lt hx; omega) x hx⟩
  · refine ⟨Nat.zero_le _, by rw [hw0, List.length_replicate], fun t ht => ?_,
      fun j hj => absurd hj (Nat.not_lt_zero _)⟩
    show w0.val[t]! = true ↔ _
    rw [hw0, getElem!_pos _ _ (by rw [List.length_replicate]; exact ht), List.getElem_replicate]
    exact ⟨fun h => absurd h (by decide), fun ⟨i, hi, _⟩ => absurd hi (Nat.not_lt_zero _)⟩

/-! ## Who uses each tensor -/

/-- `us` lists, for each tensor, the operations that use it. -/
def UsersOf (p : Program) (us : List (alloc.vec.Vec Std.Usize)) : Prop :=
  us.length = p.tensors.val.length ∧
    ∀ t v, us[t]? = some v → ∀ j, j ∈ v.val.map (·.val) ↔ Uses p t j

/-- How many accesses the first `m` operations make. -/
def accesses (p : Program) (m : ℕ) : ℕ := ((p.ops.val.take m).map (·.val.length)).sum

theorem accesses_succ {p : Program} {m : ℕ} (h : m < p.ops.val.length) :
    accesses p (m + 1) = accesses p m + p.ops.val[m].val.length := by
  rw [accesses, take_succ_of_lt _ _ h, List.map_append, List.sum_append]
  simp [accesses]

theorem accesses_le (p : Program) (m : ℕ) : accesses p m ≤ accesses p p.ops.val.length := by
  rw [accesses, accesses, List.take_length]
  conv_rhs => rw [← List.take_append_drop m p.ops.val]
  rw [List.map_append, List.sum_append]
  exact Nat.le_add_right _ _

/-- What the loops of `users` have listed: the uses by operations before `op`, and those of `op` among its
first `i` accesses. -/
def UsersTo (p : Program) (us : List (alloc.vec.Vec Std.Usize)) (op i : ℕ) : Prop :=
  us.length = p.tensors.val.length ∧ ∀ t v, us[t]? = some v →
    v.val.length ≤ accesses p op + i ∧ ∀ j, j ∈ v.val.map (·.val) ↔
      (j < op ∧ Uses p t j) ∨ (j = op ∧ ∃ x ∈ (touches p op).take i, x.tensor.val = t)

theorem users_inner_spec (p : Program) (hp : Named p)
    (hfit : accesses p p.ops.val.length < Usize.max) (op : Std.Usize)
    (hop : op.val < p.ops.val.length) (found : alloc.vec.Vec (alloc.vec.Vec Std.Usize))
    (h : UsersTo p found.val op.val 0) :
    check.users_loop0_loop0 p.ops found op 0#usize ⦃ us => UsersTo p us.val (op.val + 1) 0 ⦄ := by
  have hsucc := accesses_succ hop
  have hle := accesses_le p (op.val + 1)
  have ht := touches_eq hop
  unfold check.users_loop0_loop0
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
      p.ops.val[op.val].val.length - s.2.val)
    (fun (s : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
      s.2.val ≤ p.ops.val[op.val].val.length ∧ UsersTo p s.1.val op.val s.2.val)
  · rintro ⟨us, i⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold check.users_loop0_loop0.body
    simp only
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec p.ops op hop) fun v hv => ?_
    subst hv
    by_cases hi : i.val < p.ops.val[op.val].val.length
    · rw [if_pos' (vec_len_lt.mpr hi)]
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ i hi) fun x hx => ?_
      have hxt : x.tensor.val < us.val.length := by
        rw [h2]
        apply hp op.val
        rw [ht, hx]
        exact List.getElem_mem _
      step with alloc.vec.Vec.index_mut_usize_spec us x.tensor hxt as ⟨mine, back, hmine, hback⟩
      have hat : us.val[x.tensor.val]? = some mine := by rw [List.getElem?_eq_getElem hxt, hmine]
      obtain ⟨h4, h5⟩ := h3 _ _ hat
      refine WP.spec_bind (alloc.vec.Vec.push_spec mine op (by
        show mine.val.length < Usize.max
        omega)) fun more hmore => ?_
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun i1 hi1 => ?_
      rw [WP.spec_ok]
      have hdecr : p.ops.val[op.val].val.length - i1.val < p.ops.val[op.val].val.length - i.val := by
        omega
      refine ⟨by show i1.val ≤ _; omega, ?_, hdecr⟩
      show UsersTo p (back more).val op.val i1.val
      rw [hback, alloc.vec.Vec.set_val_eq]
      refine ⟨by rw [List.length_set]; exact h2, fun t v hv => ?_⟩
      have htake : (touches p op.val).take i1.val = (touches p op.val).take i.val ++ [x] := by
        rw [hi1, take_succ_of_lt _ _ (by rw [ht]; exact hi)]
        congr 2
        rw [hx]
        simp only [ht]
      rw [htake]
      by_cases h6 : x.tensor.val = t
      · subst h6
        rw [List.getElem?_set_self hxt] at hv
        cases hv
        refine ⟨by rw [hmore, List.length_append, List.length_singleton]; omega, fun j => ?_⟩
        rw [hmore, List.map_append, List.mem_append, h5 j]
        simp only [List.map_cons, List.map_nil, List.mem_singleton, List.mem_append]
        constructor
        · rintro ((h7 | ⟨h7, y, hy, h8⟩) | h7)
          · exact .inl h7
          · exact .inr ⟨h7, y, .inl hy, h8⟩
          · exact .inr ⟨h7, x, .inr rfl, rfl⟩
        · rintro (h7 | ⟨h7, y, hy | hy, h8⟩)
          · exact .inl (.inl h7)
          · exact .inl (.inr ⟨h7, y, hy, h8⟩)
          · exact .inr h7
      · rw [List.getElem?_set_ne h6] at hv
        obtain ⟨h7, h8⟩ := h3 t v hv
        refine ⟨by omega, fun j => ?_⟩
        rw [h8 j]
        simp only [List.mem_append, List.mem_singleton]
        constructor
        · rintro (h9 | ⟨h9, y, hy, h10⟩)
          · exact .inl h9
          · exact .inr ⟨h9, y, .inl hy, h10⟩
        · rintro (h9 | ⟨h9, y, hy | hy, h10⟩)
          · exact .inl h9
          · exact .inr ⟨h9, y, hy, h10⟩
          · rw [hy] at h10
            exact absurd h10 h6
    · rw [if_neg' (fun h => hi (vec_len_lt.mp h)), WP.spec_ok]
      refine ⟨h2, fun t v hv => ?_⟩
      obtain ⟨h4, h5⟩ := h3 t v hv
      refine ⟨by omega, fun j => ?_⟩
      rw [h5 j, List.take_of_length_le (by rw [ht]; omega), List.take_zero]
      constructor
      · rintro (⟨h6, h7⟩ | ⟨rfl, h7⟩)
        · exact .inl ⟨by omega, h7⟩
        · exact .inl ⟨by omega, h7⟩
      · rintro (⟨h6, h7⟩ | ⟨-, y, hy, -⟩)
        · rcases Nat.lt_or_ge j op.val with h8 | h8
          · exact .inl ⟨h8, h7⟩
          · have h9 : j = op.val := by omega
            subst h9
            exact .inr ⟨rfl, h7⟩
        · exact absurd hy List.not_mem_nil
  · exact ⟨Nat.zero_le _, h⟩

theorem users_spec (p : Program) (hp : Named p) (hfit : accesses p p.ops.val.length < Usize.max) :
    check.users p ⦃ us => UsersOf p us.val ⦄ := by
  unfold check.users
  have hclone : (core.clone.CloneallocvecVec core.clone.CloneUsize).clone
      (alloc.vec.Vec.new Std.Usize) = ok (alloc.vec.Vec.new Std.Usize) := by
    show alloc.vec.CloneVec.clone core.clone.CloneUsize (alloc.vec.Vec.new Std.Usize) = _
    unfold alloc.vec.CloneVec.clone Slice.clone List.clone
    rw [mapM_with_length_ok _ (fun _ => rfl)]
    simp [alloc.vec.Vec.new, alloc.vec.Vec.from]
  refine WP.spec_bind (alloc.vec.from_elem_global_spec _ (alloc.vec.Vec.new Std.Usize) _ hclone) ?_
  rintro f0 ⟨hf0, -⟩
  rw [alloc.vec.Vec.len_val] at hf0
  unfold check.users_loop0
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
      p.ops.val.length - s.2.val)
    (fun (s : alloc.vec.Vec (alloc.vec.Vec Std.Usize) × Std.Usize) =>
      s.2.val ≤ p.ops.val.length ∧ UsersTo p s.1.val s.2.val 0)
  · rintro ⟨us, op⟩ ⟨h1, h2⟩
    simp only at h1 h2
    unfold check.users_loop0.body
    simp only
    by_cases hop : op.val < p.ops.val.length
    · rw [if_pos' (vec_len_lt.mpr hop)]
      refine WP.spec_bind (users_inner_spec p hp hfit op hop us h2) fun us1 h3 => ?_
      refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun op1 hop1 => ?_
      rw [WP.spec_ok]
      have hdecr : p.ops.val.length - op1.val < p.ops.val.length - op.val := by omega
      exact ⟨⟨by show op1.val ≤ _; omega, by show UsersTo p us1.val op1.val 0; rw [hop1]; exact h3⟩,
        hdecr⟩
    · rw [if_neg' (fun h => hop (vec_len_lt.mp h)), WP.spec_ok]
      refine ⟨h2.1, fun t v hv j => ?_⟩
      rw [(h2.2 t v hv).2 j]
      constructor
      · rintro (h3 | ⟨-, y, hy, -⟩)
        · exact h3.2
        · exact absurd hy List.not_mem_nil
      · intro h3
        have h4 : j < p.ops.val.length := touches_lt h3.choose_spec.1
        exact .inl ⟨by omega, h3⟩
  · refine ⟨Nat.zero_le _, by rw [hf0, List.length_replicate], fun t v hv => ?_⟩
    have h1 : v = alloc.vec.Vec.new Std.Usize := by
      rw [hf0] at hv
      exact List.eq_of_mem_replicate (List.mem_of_getElem? hv)
    have h2 : v.val = [] := by
      rw [h1]
      rfl
    rw [h2]
    refine ⟨Nat.zero_le _, fun j => ⟨fun h => absurd h List.not_mem_nil, ?_⟩⟩
    rintro (⟨h3, -⟩ | ⟨-, y, hy, -⟩)
    · exact absurd h3 (Nat.not_lt_zero _)
    · exact absurd hy List.not_mem_nil

theorem UsersOf.get {p : Program} {us : List (alloc.vec.Vec Std.Usize)} (h : UsersOf p us) {t : ℕ}
    (ht : t < us.length) (j : ℕ) : j ∈ us[t].val.map (·.val) ↔ Uses p t j :=
  h.2 t _ (List.getElem?_eq_getElem ht) j

/-- A tensor's list is empty where no operation uses it. -/
theorem empty_spec {p : Program} {us : List (alloc.vec.Vec Std.Usize)} (h : UsersOf p us) {t : ℕ}
    (ht : t < us.length) :
    alloc.vec.Vec.is_empty us[t] ⦃ b => b = false ↔ ∃ j, Uses p t j ⦄ := by
  apply WP.spec_mono (alloc.vec.Vec.is_empty.spec us[t])
  intro b hb
  have h1 : (us[t].val = []) ↔ ¬ ∃ j, Uses p t j := by
    constructor
    · rintro h2 ⟨j, hj⟩
      have h3 := (h.get ht j).mpr hj
      rw [h2] at h3
      exact absurd h3 List.not_mem_nil
    · intro h2
      by_contra h3
      obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ h3
      exact h2 ⟨x.val, (h.get ht _).mp (List.mem_map.mpr ⟨x, hx, rfl⟩)⟩
  have h2 : b = true ↔ us[t].val = [] := by
    rw [hb]
    simp
  cases b with
  | true =>
    exact ⟨fun h3 => absurd h3 (by decide), fun h3 => absurd h3 (h1.mp (h2.mp rfl))⟩
  | false =>
    refine ⟨fun _ => ?_, fun _ => rfl⟩
    by_contra h3
    exact absurd (h2.mpr (h1.mpr h3)) (by decide)

/-! ## Places -/

theorem multiple_spec (x unit : Std.U64) :
    core.num.U64.is_multiple_of x unit ⦃ b => b = true ↔ x.val % unit.val = 0 ⦄ :=
  WP.spec_mono (core.num.U64.is_multiple_of.spec x unit) fun _ h => by rw [h]

/-- Where a plan puts workspace tensor `t`: at whole blocks and inside the workspace. -/
def Placed (p : Program) (plan : Plan) (unit t : ℕ) : Prop :=
  ∀ b l, memory p t = .Workspace b l → l.val ≤ b.val ∧
    ((∃ j, Uses p t j) → offset plan t % unit = 0 ∧ offset plan t + b.val ≤ plan.bytes.val)

theorem check_places_spec (p : Program) (plan : Plan) (unit : Std.U64)
    (hw : plan.offsets.val.length = p.tensors.val.length) (users : Slice (alloc.vec.Vec Std.Usize))
    (hu : UsersOf p users.val) :
    check.check_places p plan users unit ⦃ r => Decides r (plan.bytes.val % unit.val = 0 ∧
      ∀ t < p.tensors.val.length, Placed p plan unit.val t) ⦄ := by
  unfold check.check_places
  refine WP.spec_bind (multiple_spec plan.bytes unit) fun b hb => ?_
  cases b with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact .inr ⟨⟨_, rfl⟩, fun h => absurd (hb.mpr h.1) (by decide)⟩
  | true =>
    simp only [↓reduceIte]
    unfold check.check_places_loop
    refine scan_decides p.tensors.val.length (Placed p plan unit.val) ?_ ?_
        ⟨fun h => ⟨hb.mp rfl, h⟩, fun h => h.2⟩
    · intro t ht
      unfold check.check_places_loop.body
      rw [if_pos' (vec_len_lt.mpr ht)]
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ ht) fun m hm => ?_
      have hmem : memory p t.val = m := by rw [memory_eq ht, hm]
      cases m with
      | At s l =>
        refine next_spec _ (by scalar_tac) fun b' l' h => ?_
        rw [hmem] at h
        cases h
      | Elsewhere =>
        refine next_spec _ (by scalar_tac) fun b' l' h => ?_
        rw [hmem] at h
        cases h
      | Workspace bytes least =>
        simp only
        by_cases hleast : bytes.val < least.val
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hleast), WP.spec_ok]
          refine ⟨⟨_, rfl⟩, fun h => ?_⟩
          have := (h bytes least hmem).1
          omega
        rw [if_neg' (fun h => hleast ((UScalar.lt_equiv _ _).mp h))]
        have hto : t.val < plan.offsets.val.length := by omega
        refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hto) fun off hoff => ?_
        have hoffv : offset plan t.val = off.val := by rw [offset_eq hto, hoff]
        simp only [lift, bind_ok]
        refine WP.spec_bind (Pₘ := fun b => b = true ↔ off.val + bytes.val ≤ plan.bytes.val) ?_ ?_
        · have hadd := U64.checked_add_bv_spec off bytes
          cases ho : U64.checked_add off bytes with
          | none =>
            rw [ho] at hadd
            simp only [WP.spec_ok]
            have h1 : plan.bytes.val ≤ U64.max := by scalar_tac
            refine ⟨fun h => absurd h (by decide), fun h => ?_⟩
            exact absurd hadd (by omega)
          | some e =>
            rw [ho] at hadd
            simp only [WP.spec_ok]
            rw [decide_eq_true_iff, UScalar.le_equiv, hadd.2.1]
        intro inside hinside
        have htu : t.val < users.val.length := by rw [hu.1]; exact ht
        refine WP.spec_bind (Slice.index_usize_spec _ _ htu) fun v hv => ?_
        subst hv
        refine WP.spec_bind (empty_spec hu htu) fun e he => ?_
        cases e with
        | true =>
          simp only [↓reduceIte]
          refine next_spec _ (by scalar_tac) fun b' l' h => ?_
          rw [hmem] at h
          cases h
          exact ⟨by omega, fun h1 => absurd (he.mpr h1) (by decide)⟩
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          cases inside with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            refine ⟨⟨_, rfl⟩, fun h => ?_⟩
            have h1 := ((h bytes least hmem).2 (he.mp rfl)).2
            rw [hoffv] at h1
            exact absurd (hinside.mpr h1) (by decide)
          | true =>
            simp only [↓reduceIte]
            refine WP.spec_bind (multiple_spec off unit) fun w hw1 => ?_
            cases w with
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              refine ⟨⟨_, rfl⟩, fun h => ?_⟩
              have h1 := ((h bytes least hmem).2 (he.mp rfl)).1
              rw [hoffv] at h1
              exact absurd (hw1.mpr h1) (by decide)
            | true =>
              simp only [↓reduceIte]
              refine next_spec _ (by scalar_tac) fun b' l' h => ?_
              rw [hmem] at h
              cases h
              rw [hoffv]
              exact ⟨by omega, fun _ => ⟨hw1.mp rfl, hinside.mp rfl⟩⟩
    · intro t ht
      unfold check.check_places_loop.body
      rw [if_neg' (fun h => by have := vec_len_lt.mp h; omega), WP.spec_ok]

/-! ## Apart in time -/

section Apart

variable {p : Program} {plan : Plan} {kept : order.Order} {n : ℕ}

theorem before_all_spec (hk : HoldsTo kept n n (Waits plan)) (first : Std.Usize)
    (hf : first.val < n) (next : Slice Std.Usize) (hn : ∀ j ∈ dims next, j < n) :
    check.before_all kept first next ⦃ b =>
      b = true ↔ ∀ j ∈ dims next, Before (Waits plan) first.val j ⦄ := by
  unfold check.before_all check.before_all_loop
  refine WP.spec_mono (scan0 next.val.length
    (fun k => Before (Waits plan) first.val (at! next k)) (· = true) (· = false) ?_ ?_)
    fun b hb => (bool_iff hb).trans ⟨fun h j hj => ?_, fun h k hk1 => h _ (mem_dims.mpr ⟨k, hk1, rfl⟩)⟩
  · intro k hk1
    unfold check.before_all_loop.body
    rw [if_pos' (len_lt.mpr hk1)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hk1) fun j hj => ?_
    have hjv : j.val = at! next k.val := by
      rw [hj]
      exact at!_eq next k.val hk1
    have hjn : j.val < n := by
      rw [hjv]
      exact hn _ (mem_dims.mpr ⟨_, hk1, rfl⟩)
    refine WP.spec_bind (has_spec hk.1 first j hf hjn) fun b hb => ?_
    have h1 := hk.2 first.val hf j.val hjn
    rw [← hb, hjv] at h1
    cases b with
    | true =>
      simp only [↓reduceIte]
      exact next_spec _ (by scalar_tac) (h1.mp rfl).2
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨rfl, fun h => absurd (h1.mpr ⟨hjv ▸ hjn, h⟩) (by decide)⟩
  · intro k hk1
    unfold check.before_all_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]
  · obtain ⟨k, hk1, rfl⟩ := mem_dims.mp hj
    exact h k hk1

theorem all_before_spec (hk : HoldsTo kept n n (Waits plan)) (first next : Slice Std.Usize)
    (hf : ∀ i ∈ dims first, i < n) (hn : ∀ j ∈ dims next, j < n) :
    check.all_before kept first next ⦃ b =>
      b = true ↔ ∀ i ∈ dims first, ∀ j ∈ dims next, Before (Waits plan) i j ⦄ := by
  unfold check.all_before check.all_before_loop
  refine WP.spec_mono (scan0 first.val.length
    (fun k => ∀ j ∈ dims next, Before (Waits plan) (at! first k) j) (· = true) (· = false) ?_ ?_)
    fun b hb => (bool_iff hb).trans ⟨fun h i hi => ?_, fun h k hk1 => h _ (mem_dims.mpr ⟨k, hk1, rfl⟩)⟩
  · intro k hk1
    unfold check.all_before_loop.body
    rw [if_pos' (len_lt.mpr hk1)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hk1) fun i hi => ?_
    have hiv : i.val = at! first k.val := by
      rw [hi]
      exact at!_eq first k.val hk1
    have hin : i.val < n := by
      rw [hiv]
      exact hf _ (mem_dims.mpr ⟨_, hk1, rfl⟩)
    refine WP.spec_bind (before_all_spec hk i hin next hn) fun b hb => ?_
    rw [hiv] at hb
    cases b with
    | true =>
      simp only [↓reduceIte]
      exact next_spec _ (by scalar_tac) (hb.mp rfl)
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨rfl, fun h => absurd (hb.mpr h) (by decide)⟩
  · intro k hk1
    unfold check.all_before_loop.body
    rw [if_neg' (fun h => by have := len_lt.mp h; omega), WP.spec_ok]
  · obtain ⟨k, hk1, rfl⟩ := mem_dims.mp hi
    exact h k hk1

/-- Whether two tensors' uses are over before each other's, from their lists. -/
theorem apart_spec (hops : p.ops.val.length = n) (hk : HoldsTo kept n n (Waits plan))
    {us : List (alloc.vec.Vec Std.Usize)} (hu : UsersOf p us) {a b : ℕ} (ha : a < us.length)
    (hb : b < us.length) :
    check.apart_in_time kept (alloc.vec.Vec.deref us[a]) (alloc.vec.Vec.deref us[b]) ⦃ r =>
      r = true ↔ Over p plan a b ∨ Over p plan b a ⦄ := by
  have hmem : ∀ {t : ℕ} (ht : t < us.length) (j : ℕ),
      j ∈ dims (alloc.vec.Vec.deref us[t]) ↔ Uses p t j := by
    intro t ht j
    rw [dims, deref_val]
    exact hu.get ht j
  have hlt : ∀ {t : ℕ} (ht : t < us.length), ∀ j ∈ dims (alloc.vec.Vec.deref us[t]), j < n := by
    intro t ht j hj
    have h1 := touches_lt ((hmem ht j).mp hj).choose_spec.1
    omega
  have hover : ∀ {s t : ℕ} (hs : s < us.length) (ht : t < us.length),
      (∀ i ∈ dims (alloc.vec.Vec.deref us[s]), ∀ j ∈ dims (alloc.vec.Vec.deref us[t]),
        Before (Waits plan) i j) ↔ Over p plan s t := by
    intro s t hs ht
    constructor
    · intro h i j hi hj
      exact h i ((hmem hs i).mpr hi) j ((hmem ht j).mpr hj)
    · intro h i hi j hj
      exact h i j ((hmem hs i).mp hi) ((hmem ht j).mp hj)
  unfold check.apart_in_time
  refine WP.spec_bind (all_before_spec hk _ _ (hlt ha) (hlt hb)) fun r hr => ?_
  rw [hover ha hb] at hr
  cases r with
  | true =>
    simp only [↓reduceIte, WP.spec_ok, true_iff]
    exact .inl (hr.mp rfl)
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    apply WP.spec_mono (all_before_spec hk _ _ (hlt hb) (hlt ha))
    intro r hr1
    rw [hover hb ha] at hr1
    rw [hr1]
    exact ⟨.inr, fun h => h.resolve_left fun h1 => absurd (hr.mpr h1) (by decide)⟩

/-! ## Sharing -/

/-- Two workspace tensors in use have a byte in common where the plan puts them. -/
def Shares (p : Program) (plan : Plan) (a b : ℕ) : Prop :=
  ∃ m l m' l', Held p a m l ∧ Held p b m' l' ∧ Share (offset plan a, m) (offset plan b, m')

theorem share_spec (hw : plan.offsets.val.length = p.tensors.val.length)
    (users : Slice (alloc.vec.Vec Std.Usize))
    (hu : UsersOf p users.val) (a b : Std.Usize) (ha : a.val < p.tensors.val.length)
    (hb : b.val < p.tensors.val.length) :
    check.share p plan users a b ⦃ r => r = true ↔ Shares p plan a.val b.val ⦄ := by
  have hau : a.val < users.val.length := by rw [hu.1]; exact ha
  have hbu : b.val < users.val.length := by rw [hu.1]; exact hb
  unfold check.share
  refine WP.spec_bind (Slice.index_usize_spec _ _ hau) fun v hv => ?_
  subst hv
  refine WP.spec_bind (empty_spec hu hau) fun ea hea => ?_
  cases ea with
  | true =>
    simp only [↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
    rintro ⟨m, l, m', l', h1, -, -⟩
    exact absurd (hea.mpr h1.2) (by decide)
  | false =>
  simp only [Bool.false_eq_true, ↓reduceIte]
  refine WP.spec_bind (Slice.index_usize_spec _ _ hbu) fun v hv => ?_
  subst hv
  refine WP.spec_bind (empty_spec hu hbu) fun eb heb => ?_
  cases eb with
  | true =>
    simp only [↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
    rintro ⟨m, l, m', l', -, h1, -⟩
    exact absurd (heb.mpr h1.2) (by decide)
  | false =>
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hua := hea.mp rfl
  have hub := heb.mp rfl
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ ha) fun m hm => ?_
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hb) fun m' hm' => ?_
  have hma : memory p a.val = m := by rw [memory_eq ha, hm]
  have hmb : memory p b.val = m' := by rw [memory_eq hb, hm']
  have hnot : (∀ s l, m ≠ .Workspace s l) ∨ (∀ s l, m' ≠ .Workspace s l) →
      ¬ Shares p plan a.val b.val := by
    rintro h1 ⟨-, -, -, -, ⟨⟨s, l, h2, -⟩, -⟩, ⟨⟨s', l', h3, -⟩, -⟩, -⟩
    rcases h1 with h1 | h1
    · exact h1 s l (hma.symm.trans h2)
    · exact h1 s' l' (hmb.symm.trans h3)
  cases m with
  | At _ _ =>
    rw [WP.spec_ok]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hnot (.inl (by simp)))⟩
  | Elsewhere =>
    rw [WP.spec_ok]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hnot (.inl (by simp)))⟩
  | Workspace s l =>
  cases m' with
  | At _ _ =>
    rw [WP.spec_ok]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hnot (.inr (by simp)))⟩
  | Elsewhere =>
    rw [WP.spec_ok]
    exact ⟨fun h1 => absurd h1 (by decide), fun h1 => absurd h1 (hnot (.inr (by simp)))⟩
  | Workspace s' l' =>
  have key : Shares p plan a.val b.val ↔
      Share (offset plan a.val, s.val) (offset plan b.val, s'.val) := by
    constructor
    · rintro ⟨-, -, -, -, ⟨⟨s1, l1, h2, rfl, -⟩, -⟩, ⟨⟨s2, l2, h3, rfl, -⟩, -⟩, h4⟩
      have h5 := hma.symm.trans h2
      have h6 := hmb.symm.trans h3
      cases h5
      cases h6
      exact h4
    · intro h2
      exact ⟨s.val, l.val, s'.val, l'.val, ⟨⟨s, l, hma, rfl, rfl⟩, hua⟩,
        ⟨⟨s', l', hmb, rfl, rfl⟩, hub⟩, h2⟩
  rw [key]
  have hao : a.val < plan.offsets.val.length := by omega
  have hbo : b.val < plan.offsets.val.length := by omega
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hao) fun oa hoa => ?_
  refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hbo) fun ob hob => ?_
  have hoav : offset plan a.val = oa.val := by rw [offset_eq hao, hoa]
  have hobv : offset plan b.val = ob.val := by rw [offset_eq hbo, hob]
  rw [hoav, hobv]
  exact overlap_spec oa s ob s'

theorem in_workspace_spec (users : Slice (alloc.vec.Vec Std.Usize)) (hu : UsersOf p users.val)
    (t : Std.Usize) (ht : t.val < p.tensors.val.length) :
    check.in_workspace p users t ⦃ r => r = true ↔ ∃ b l, Held p t.val b l ⦄ := by
  have htu : t.val < users.val.length := by rw [hu.1]; exact ht
  unfold check.in_workspace
  refine WP.spec_bind (Slice.index_usize_spec _ _ htu) fun v hv => ?_
  subst hv
  refine WP.spec_bind (empty_spec hu htu) fun e he => ?_
  cases e with
  | true =>
    simp only [↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
    rintro ⟨b, l, -, h⟩
    exact absurd (he.mpr h) (by decide)
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ ht) fun m hm => ?_
    have hmem : memory p t.val = m := by rw [memory_eq ht, hm]
    cases m with
    | At _ _ =>
      rw [WP.spec_ok]
      refine ⟨fun h => absurd h (by decide), ?_⟩
      rintro ⟨_, _, ⟨_, _, h, -⟩, -⟩
      rw [hmem] at h
      cases h
    | Elsewhere =>
      rw [WP.spec_ok]
      refine ⟨fun h => absurd h (by decide), ?_⟩
      rintro ⟨_, _, ⟨_, _, h, -⟩, -⟩
      rw [hmem] at h
      cases h
    | Workspace b l =>
      rw [WP.spec_ok]
      exact ⟨fun _ => ⟨b.val, l.val, ⟨b, l, hmem, rfl, rfl⟩, he.mp rfl⟩, fun _ => rfl⟩

theorem check_sharing_spec (hops : p.ops.val.length = n)
    (hw : plan.offsets.val.length = p.tensors.val.length)
    (hk : HoldsTo kept n n (Waits plan))
    (users : Slice (alloc.vec.Vec Std.Usize)) (hu : UsersOf p users.val) :
    check.check_sharing p plan kept users ⦃ r => Decides r (∀ b < p.tensors.val.length, ∀ a < b,
      Shares p plan a b → Over p plan a b ∨ Over p plan b a) ⦄ := by
  unfold check.check_sharing check.check_sharing_loop
  refine scan_decides p.tensors.val.length
    (fun b => ∀ a < b, Shares p plan a b → Over p plan a b ∨ Over p plan b a) ?_ ?_ Iff.rfl
  · intro b hb
    unfold check.check_sharing_loop.body
    rw [if_pos' (vec_len_lt.mpr hb)]
    -- one tensor against those before it
    have hinner : check.shares_apart p plan kept users b ⦃ r => Decides r (∀ a < b.val,
        Shares p plan a b.val → Over p plan a b.val ∨ Over p plan b.val a) ⦄ := by
      have hbu : b.val < users.val.length := by rw [hu.1]; exact hb
      unfold check.shares_apart
      refine WP.spec_bind (in_workspace_spec users hu b hb) fun w hw1 => ?_
      cases w with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine .inl ⟨rfl, fun a _ h => ?_⟩
        obtain ⟨_, _, m, l, -, h1, -⟩ := h
        exact absurd (hw1.mpr ⟨m, l, h1⟩) (by decide)
      | true =>
      simp only [↓reduceIte]
      unfold check.shares_apart_loop
      refine scan_decides b.val (fun a => Shares p plan a b.val → Over p plan a b.val ∨ Over p plan b.val a) ?_ ?_ Iff.rfl
      · intro a ha
        have hau : a.val < users.val.length := by omega
        unfold check.shares_apart_loop.body
        rw [if_pos' ((UScalar.lt_equiv _ _).mpr ha)]
        refine WP.spec_bind (share_spec hw users hu a b (by omega) hb) fun s hs => ?_
        cases s with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          exact next_spec _ (by scalar_tac) (fun h => absurd (hs.mpr h) (by decide))
        | true =>
          simp only [↓reduceIte]
          refine WP.spec_bind (Slice.index_usize_spec _ _ hau) fun v hv => ?_
          subst hv
          refine WP.spec_bind (Slice.index_usize_spec _ _ hbu) fun v hv => ?_
          subst hv
          refine WP.spec_bind (apart_spec hops hk hu hau hbu) fun t ht => ?_
          cases t with
          | true =>
            simp only [↓reduceIte]
            exact next_spec _ (by scalar_tac) (fun _ => ht.mp rfl)
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact ⟨⟨_, rfl⟩, fun h => absurd (ht.mpr (h (hs.mp rfl))) (by decide)⟩
      · intro a ha
        unfold check.shares_apart_loop.body
        rw [if_neg' (fun h => by have := (UScalar.lt_equiv _ _).mp h; omega), WP.spec_ok]
    refine WP.spec_bind hinner fun r hr => ?_
    rcases hr with ⟨rfl, h1⟩ | ⟨⟨e, rfl⟩, h1⟩
    · simp only [branch_ok, bind_ok]
      exact next_spec _ (by scalar_tac) h1
    · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
      exact ⟨⟨_, rfl⟩, h1⟩
  · intro b hb
    unfold check.check_sharing_loop.body
    rw [if_neg' (fun h => by have := vec_len_lt.mp h; omega), WP.spec_ok]

/-! ## The bound -/

theorem aligned_spec (x unit : Std.U64) (hunit : 0 < unit.val) :
    aligned x unit ⦃ r => match r with
      | some y => y.val = blocks unit.val x.val
      | none => U64.max < blocks unit.val x.val ⦄ := by
  have hn : unit.val ≠ 0 := by omega
  have hm := Nat.mod_lt x.val hunit
  unfold aligned blocks
  step as ⟨over, hover⟩
  rw [← hover]
  by_cases h1 : over.val = 0
  · rw [if_pos' (scalar_eq_of_val h1), WP.spec_ok]
    simp only [h1, ↓reduceIte]
  · rw [if_neg' (fun h2 => h1 (by rw [h2]; rfl))]
    simp only [h1, ↓reduceIte]
    step as ⟨more, hmore⟩
    have hadd := U64.checked_add_bv_spec x more
    cases ho : U64.checked_add x more with
    | none =>
      rw [ho] at hadd
      simp only at hadd ⊢
      omega
    | some y =>
      rw [ho] at hadd
      simp only at hadd ⊢
      have := hadd.2.1
      omega

/-- The `i`th of a bound's tensors is in use, above the one before it, and in use together with each before
it. -/
def Together (p : Program) (plan : Plan) (s : Slice Std.Usize) (i : ℕ) : Prop :=
  (at! s i < p.tensors.val.length ∧ ∃ j, Uses p (at! s i) j) ∧
    (i = 0 ∨ at! s (i - 1) < at! s i) ∧
    ∀ k < i, ¬ (Over p plan (at! s k) (at! s i) ∨ Over p plan (at! s i) (at! s k))

theorem held_together_spec (hops : p.ops.val.length = n) (hk : HoldsTo kept n n (Waits plan))
    (users : Slice (alloc.vec.Vec Std.Usize)) (hu : UsersOf p users.val) (s : Slice Std.Usize)
    (i : Std.Usize) (hi : i.val < s.val.length)
    (hbefore : ∀ k < i.val, at! s k < p.tensors.val.length) :
    check.held_together kept users s i ⦃ b => b = true ↔ Together p plan s i.val ⦄ := by
  unfold check.held_together
  refine WP.spec_bind (Slice.index_usize_spec _ _ hi) fun t ht => ?_
  have htv : t.val = at! s i.val := by
    rw [ht]
    exact at!_eq s i.val hi
  by_cases h1 : t.val < users.val.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [Slice.len_val]; show users.val.length ≤ _; omega)),
      WP.spec_ok]
    refine ⟨fun h2 => absurd h2 (by decide), fun h2 => ?_⟩
    have h3 := h2.1.1
    rw [hu.1] at h1
    omega
  rw [if_neg' (fun h2 => by
    have h3 := (UScalar.le_equiv _ _).mp h2
    rw [Slice.len_val] at h3
    exact absurd h1 (Nat.not_lt.mpr h3))]
  have hlt : at! s i.val < p.tensors.val.length := by rw [← htv, ← hu.1]; exact h1
  refine WP.spec_bind (Slice.index_usize_spec _ _ h1) fun v hv => ?_
  subst hv
  refine WP.spec_bind (empty_spec hu h1) fun e he => ?_
  rw [htv] at he
  cases e with
  | true =>
    simp only [↓reduceIte, WP.spec_ok]
    exact ⟨fun h2 => absurd h2 (by decide), fun h2 => absurd (he.mpr h2.1.2) (by decide)⟩
  | false =>
  simp only [Bool.false_eq_true, ↓reduceIte]
  refine WP.spec_bind (rising_spec s i hi) fun r hr => ?_
  cases r with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
    exact ⟨fun h2 => absurd h2 (by decide), fun h2 => absurd (hr.mpr h2.2.1) (by decide)⟩
  | true =>
  simp only [↓reduceIte]
  unfold check.held_together_loop
  refine WP.spec_mono (scan0 i.val (fun k => ¬ (Over p plan (at! s k) (at! s i.val) ∨
    Over p plan (at! s i.val) (at! s k))) (· = true) (· = false) ?_ ?_) fun b hb =>
      (bool_iff hb).trans ⟨fun h2 => ⟨⟨hlt, he.mp rfl⟩, hr.mp rfl, h2⟩, fun h2 => h2.2.2⟩
  · intro k hk1
    have hks : k.val < s.val.length := by omega
    unfold check.held_together_loop.body
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hk1)]
    refine WP.spec_bind (Slice.index_usize_spec _ _ hks) fun u hu1 => ?_
    have huv : u.val = at! s k.val := by
      rw [hu1]
      exact at!_eq s k.val hks
    have huu : u.val < users.val.length := by rw [huv, hu.1]; exact hbefore _ hk1
    refine WP.spec_bind (Slice.index_usize_spec _ _ huu) fun v hv => ?_
    subst hv
    refine WP.spec_bind (Slice.index_usize_spec _ _ h1) fun v hv => ?_
    subst hv
    refine WP.spec_bind (apart_spec hops hk hu huu h1) fun b hb => ?_
    rw [huv, htv] at hb
    cases b with
    | true =>
      simp only [↓reduceIte, WP.spec_ok]
      exact ⟨rfl, fun h2 => h2 (hb.mp rfl)⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact next_spec _ (by scalar_tac) (fun h2 => absurd (hb.mpr h2) (by decide))
  · intro k hk1
    unfold check.held_together_loop.body
    rw [if_neg' (fun h => by have := (UScalar.lt_equiv _ _).mp h; omega), WP.spec_ok]

/-- What `check_bound` asks of the tensor at `i`: as `Together`, and that it is workspace. -/
def Counts (p : Program) (plan : Plan) (s : Slice Std.Usize) (i : ℕ) : Prop :=
  Together p plan s i ∧ IsSpace p (at! s i)

/-- The first `i` of a bound's tensors, in whole blocks. -/
def sumTo (p : Program) (unit : ℕ) (s : Slice Std.Usize) (i : ℕ) : ℕ := (((dims s).take i).map (leastOf p unit)).sum

theorem sumTo_succ (unit : ℕ) {s : Slice Std.Usize} {i : ℕ} (h : i < s.val.length) :
    sumTo p unit s (i + 1) = sumTo p unit s i + leastOf p unit (at! s i) := by
  rw [sumTo, take_succ_of_lt _ _ (by simpa using h), List.map_append, List.sum_append]
  simp only [List.getElem_map, List.map_cons, List.map_nil, List.sum_singleton]
  rw [at!_eq s i h]
  rfl

theorem sumTo_mono (unit : ℕ) (s : Slice Std.Usize) (i : ℕ) : sumTo p unit s i ≤ sumTo p unit s s.val.length := by
  have h : (dims s).take s.val.length = dims s := List.take_of_length_le (by simp)
  rw [sumTo, sumTo, h]
  conv_rhs => rw [← List.take_append_drop i (dims s)]
  rw [List.map_append, List.sum_append]
  exact Nat.le_add_right _ _

theorem check_bound_spec (a : Std.U64) (ha : 0 < a.val) (hops : p.ops.val.length = n) (hk : HoldsTo kept n n (Waits plan))
    (users : Slice (alloc.vec.Vec Std.Usize)) (hu : UsersOf p users.val)
    (s : Slice Std.Usize) (hs : s = alloc.vec.Vec.deref plan.bound.tensors) :
    check.check_bound p plan kept users a ⦃ r => Decides r ((∀ i < s.val.length, Counts p plan s i) ∧
      plan.bound.bytes.val = sumTo p a.val s s.val.length ∧ plan.bound.bytes.val ≤ plan.bytes.val) ⦄ := by
  have hsv : s.val = plan.bound.tensors.val := by rw [hs, deref_val]
  unfold check.check_bound check.check_bound_loop
  apply loop.spec_decr_nat (fun (x : Std.U64 × Std.Usize) => s.val.length - x.2.val)
    (fun (x : Std.U64 × Std.Usize) => x.2.val ≤ s.val.length ∧ (∀ i < x.2.val, Counts p plan s i) ∧
      x.1.val = sumTo p a.val s x.2.val)
  · rintro ⟨bytes, i⟩ ⟨h1, h2, h3⟩
    simp only at h1 h2 h3
    unfold check.check_bound_loop.body
    simp only
    by_cases hi : i.val < s.val.length
    · rw [if_pos' (vec_len_lt.mpr (by rw [← hsv]; exact hi)), ← hs]
      refine WP.spec_bind (held_together_spec hops hk users hu s i hi fun k hk1 => (h2 k hk1).1.1.1)
        fun b hb => ?_
      cases b with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact .inr ⟨⟨_, rfl⟩, fun h4 => absurd (hb.mpr (h4.1 _ hi).1) (by decide)⟩
      | true =>
      have htogether := hb.mp rfl
      simp only [↓reduceIte]
      have hib : i.val < plan.bound.tensors.val.length := by rw [← hsv]; exact hi
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ hib) fun t ht => ?_
      have htv : t.val = at! s i.val := by
        rw [ht, ← at!_eq s i.val hi]
        simp only [hsv]
      have htl : t.val < p.tensors.val.length := by rw [htv]; exact htogether.1.1
      refine WP.spec_bind (alloc.vec.Vec.index_usize_spec _ _ htl) fun m hm => ?_
      have hmem : memory p (at! s i.val) = m := by rw [← htv, memory_eq htl, hm]
      -- the size this tensor adds, where there is one
      refine WP.spec_bind (Pₘ := fun o : Option Std.U64 => match o with
        | some y => IsSpace p (at! s i.val) ∧ y.val = leastOf p a.val (at! s i.val)
        | none => IsSpace p (at! s i.val) → U64.max < leastOf p a.val (at! s i.val)) ?_ ?_
      · cases m with
        | At _ _ =>
          rw [WP.spec_ok]
          rintro ⟨_, _, h4⟩
          rw [hmem] at h4
          cases h4
        | Elsewhere =>
          rw [WP.spec_ok]
          rintro ⟨_, _, h4⟩
          rw [hmem] at h4
          cases h4
        | Workspace b l =>
          apply WP.spec_mono (aligned_spec l a ha)
          intro o ho
          have h4 : leastOf p a.val (at! s i.val) = blocks a.val l.val := by rw [leastOf, hmem]
          cases o with
          | none =>
            intro _
            rw [h4]
            exact ho
          | some y => exact ⟨⟨b, l, hmem⟩, by rw [h4]; exact ho⟩
      intro o ho
      have hrefuse : IsSpace p (at! s i.val) → U64.max < sumTo p a.val s (i.val + 1) →
          ¬ ((∀ i < s.val.length, Counts p plan s i) ∧
            plan.bound.bytes.val = sumTo p a.val s s.val.length ∧
            plan.bound.bytes.val ≤ plan.bytes.val) := by
        rintro - h4 ⟨-, h5, -⟩
        have h6 : sumTo p a.val s (i.val + 1) ≤ sumTo p a.val s s.val.length := by
          have h7 := sumTo_mono (p := p) a.val s (i.val + 1)
          exact h7
        have h7 : plan.bound.bytes.val ≤ U64.max := by scalar_tac
        omega
      have hsucc := sumTo_succ (p := p) a.val hi
      cases o with
      | none =>
        simp only [WP.spec_ok]
        refine .inr ⟨⟨_, rfl⟩, fun h4 => ?_⟩
        have h5 := (h4.1 _ hi).2
        exact hrefuse h5 (by have := ho h5; omega) h4
      | some y =>
        obtain ⟨h4, h5⟩ := ho
        simp only [lift, bind_ok]
        have hadd := U64.checked_add_bv_spec bytes y
        cases hsum : U64.checked_add bytes y with
        | none =>
          rw [hsum] at hadd
          simp only at hadd
          simp only [WP.spec_ok]
          exact .inr ⟨⟨_, rfl⟩, hrefuse h4 (by omega)⟩
        | some sum =>
          rw [hsum] at hadd
          simp only at hadd
          have h6 := hadd.2.1
          simp only
          refine WP.spec_bind (succ_spec _ (by scalar_tac)) fun i1 hi1 => ?_
          rw [WP.spec_ok]
          have hdecr : s.val.length - i1.val < s.val.length - i.val := by omega
          refine ⟨⟨by show i1.val ≤ _; omega, fun k hk1 => ?_, ?_⟩, hdecr⟩
          · have hk2 : k < i1.val := hk1
            rcases Nat.lt_or_ge k i.val with h7 | h7
            · exact h2 k h7
            · rw [show k = i.val by omega]
              exact ⟨htogether, h4⟩
          · show sum.val = sumTo p a.val s i1.val
            rw [hi1]
            omega
    · rw [if_neg' (fun h => hi (by have := vec_len_lt.mp h; rw [hsv]; exact this))]
      have h4 : i.val = s.val.length := by omega
      rw [h4] at h2 h3
      by_cases h5 : plan.bound.bytes.val = bytes.val
      swap
      · rw [if_neg' (fun h => h5 (by rw [h])), WP.spec_ok]
        exact .inr ⟨⟨_, rfl⟩, fun h => h5 (h.2.1.trans h3.symm)⟩
      rw [if_pos' (scalar_eq_of_val h5)]
      by_cases h6 : bytes.val ≤ plan.bytes.val
      swap
      · rw [if_neg' (fun h => h6 ((UScalar.le_equiv _ _).mp h)), WP.spec_ok]
        exact .inr ⟨⟨_, rfl⟩, fun h => h6 (h5 ▸ h.2.2)⟩
      rw [if_pos' ((UScalar.le_equiv _ _).mpr h6), WP.spec_ok]
      exact .inl ⟨rfl, h2, h5.trans h3, h5 ▸ h6⟩
  · refine ⟨Nat.zero_le _, fun i hi => absurd hi (Nat.not_lt_zero _), ?_⟩
    show (0 : ℕ) = sumTo p a.val s 0
    rw [sumTo, List.take_zero]
    rfl

theorem bounds_iff (unit : ℕ) (s : Slice Std.Usize) (hs : s.val = plan.bound.tensors.val) :
    ((∀ i < s.val.length, Counts p plan s i) ∧ plan.bound.bytes.val = sumTo p unit s s.val.length ∧
      plan.bound.bytes.val ≤ plan.bytes.val) ↔ Bounds p plan unit := by
  have hd : plan.bound.tensors.val.map (·.val) = dims s := by rw [dims, hs]
  have hlen : (dims s).length = s.val.length := List.length_map _
  have htake : (dims s).take s.val.length = dims s := List.take_of_length_le (by omega)
  constructor
  · rintro ⟨h1, h2, h3⟩
    refine ⟨?_, fun t ht => ?_, fun a ha b hb hab => ?_, ?_, h3⟩
    · rw [hd, rises_iff]
      intro i hi
      rw [hlen] at hi
      rw [dims_at hi, dims_at (by omega)]
      exact (h1 i hi).1.2.1
    · rw [hd] at ht
      obtain ⟨i, hi, rfl⟩ := mem_dims.mp ht
      obtain ⟨⟨h4, -⟩, b, l, h5⟩ := h1 i hi
      exact ⟨b.val, l.val, ⟨b, l, h5, rfl, rfl⟩, h4.2⟩
    · rw [hd] at ha hb
      obtain ⟨i, hi, rfl⟩ := mem_dims.mp ha
      obtain ⟨j, hj, rfl⟩ := mem_dims.mp hb
      have h4 : i < j := by
        by_contra h5
        have h6 : (dims s).Pairwise (· < ·) := by
          rw [rises_iff]
          intro k hk1
          rw [hlen] at hk1
          rw [dims_at hk1, dims_at (by omega)]
          exact (h1 k hk1).1.2.1
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp h5) with h7 | h7
        · subst h7
          exact lt_irrefl _ hab
        · have h8 := List.pairwise_iff_getElem.mp h6 j i (by omega) (by omega) h7
          rw [← getElem!_pos (dims s) j (by omega), ← getElem!_pos (dims s) i (by omega), dims_at hj,
            dims_at hi] at h8
          omega
      exact not_or.mp ((h1 j hj).1.2.2 i h4)
    · rw [hd, h2, sumTo, htake]
  · rintro ⟨h1, h2, h3, h4, h5⟩
    rw [hd] at h1 h2 h3 h4
    refine ⟨fun i hi => ?_, by rw [h4, sumTo, htake], h5⟩
    have hmem : at! s i ∈ dims s := mem_dims.mpr ⟨i, hi, rfl⟩
    obtain ⟨b, l, ⟨b', l', h6, -, -⟩, h7⟩ := h2 _ hmem
    have h8 : at! s i < p.tensors.val.length := by
      by_contra h9
      rw [memory, List.getElem?_eq_none (by omega)] at h6
      cases h6
    refine ⟨⟨⟨h8, h7⟩, ?_, fun k hk1 => ?_⟩, b', l', h6⟩
    · have h9 := (rises_iff _).mp h1 i (by omega)
      rwa [dims_at hi, dims_at (by omega)] at h9
    · have h9 := List.pairwise_iff_getElem.mp h1 k i (by omega) (by omega) hk1
      rw [← getElem!_pos (dims s) k (by omega), ← getElem!_pos (dims s) i (by omega),
        dims_at (by omega), dims_at hi] at h9
      exact not_or.mpr (h3 _ (mem_dims.mpr ⟨k, by omega, rfl⟩) _ hmem h9)

end Apart

/-! ## The whole check -/

/-- Each table `check` makes is one allocation Rust allows: at most `isize::MAX` bytes at the target's sizes
(`ArrayFits`), past which `Vec` panics. Aeneas's `Vec` has no such limit, so Lean would not notice a table left out. -/
structure Fits (p : Program) : Prop where
  /-- Two matrices, a bit for each pair of operations. -/
  orders : (p.ops.val.length + 63) / 64 * p.ops.val.length ≤ Usize.max ∧
    ArrayFits Std.U64 ((p.ops.val.length + 63) / 64 * p.ops.val.length)
  /-- Whether each tensor is written. -/
  written : ArrayFits Bool p.tensors.val.length
  /-- A list of uses for each tensor. -/
  lists : ArrayFits (alloc.vec.Vec Std.Usize) p.tensors.val.length
  /-- One such list, no longer than all accesses, with the room it may have doubled to, from 4. -/
  uses : (p.ops.val.map (·.val.length)).sum < Usize.max ∧
    ArrayFits Std.Usize (2 * (p.ops.val.map (·.val.length)).sum + 4)

theorem memory_lt {p : Program} {t : ℕ} (h : IsSpace p t) : t < p.tensors.val.length := by
  obtain ⟨b, l, h1⟩ := h
  by_contra h2
  rw [memory, List.getElem?_eq_none (by omega)] at h1
  cases h1

theorem written_iff {p : Program} : Written p ↔ ∀ j, ∀ x ∈ touches p j, reads x = true →
    (∃ b l, memory p x.tensor.val = .Workspace b l) →
      ∃ i < j, ∃ y ∈ touches p i, y.tensor = x.tensor ∧ writesAll y = true := by
  have h : ∀ (x y : Access), y.tensor.val = x.tensor.val ↔ y.tensor = x.tensor :=
    fun x y => usize_eq_iff.symm
  unfold Written WritesAll IsSpace
  simp only [h]

/-- The checker behind `check_in` decides validity for every nonzero arena alignment. -/
theorem check_aligned_spec (p : Program) (plan : Plan) (hfit : Fits p) (a : Std.U64) (ha : 0 < a.val) :
    check.check_aligned p plan a ⦃ r => r = .Ok () ↔ Valid p plan a.val ⦄ := by
  have hrefused : ∀ {e : check.Violation} {C : Prop}, ¬ C → (Valid p plan a.val → C) →
      ((core.result.Result.Err e : core.result.Result Unit check.Violation) = .Ok () ↔
        Valid p plan a.val) := by
    intro e C h1 h2
    exact ⟨fun h3 => (by cases h3), fun h3 => absurd (h2 h3) h1⟩
  unfold check.check_aligned
  refine WP.spec_bind (check_shape_spec p plan) fun r hr => ?_
  rcases hr with ⟨rfl, hops, hoffsets, hp⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
    exact hrefused hr fun h => ⟨h.ops, h.tensors, h.named⟩
  simp only [branch_ok, bind_ok]
  refine WP.spec_bind (kept_order_spec plan hops hfit.orders.1) fun r hr => ?_
  rcases hr with ⟨kept, rfl, hlisted, hk⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
    exact hrefused hr fun h => ⟨h.earlier, h.rising⟩
  simp only [branch_ok, bind_ok]
  refine WP.spec_bind (check_waits_spec p plan rfl hops hfit.orders.1 hp hlisted hk) fun r hr => ?_
  rcases hr with ⟨rfl, hexact⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
    exact hrefused hr fun h => ⟨h.order, h.once⟩
  simp only [branch_ok, bind_ok]
  refine WP.spec_bind (check_first_uses_spec p hp) fun r hr => ?_
  rcases hr with ⟨rfl, hwritten⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
    exact hrefused hr fun h => written_iff.mpr h.written
  simp only [branch_ok, bind_ok]
  refine WP.spec_bind (users_spec p hp (by
    rw [accesses, List.take_length]
    exact hfit.uses.1)) fun us hus => ?_
  have hu : UsersOf p (alloc.vec.Vec.deref us).val := by rw [deref_val]; exact hus
  refine WP.spec_bind (check_places_spec p plan a hoffsets _ hu) fun r hr => ?_
  rcases hr with ⟨rfl, hwhole, hplaced⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
    refine hrefused hr fun h => ⟨h.whole, fun t _ b l hm => ⟨h.least t b l hm, fun hj =>
      h.placed t b.val l.val ⟨⟨b, l, hm, rfl, rfl⟩, hj⟩⟩⟩
  simp only [branch_ok, bind_ok]
  refine WP.spec_bind (check_sharing_spec rfl hoffsets hk _ hu) fun r hr => ?_
  rcases hr with ⟨rfl, hapart⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · simp only [branch_err, from_residual_err, bind_ok, WP.spec_ok]
    exact hrefused hr fun h b _ a hab ⟨m, l, m', l', h1, h2, h3⟩ => h.apart a b m l m' l' hab h1 h2 h3
  simp only [branch_ok, bind_ok]
  apply WP.spec_mono (check_bound_spec a ha rfl hk _ hu _ rfl)
  intro r hr
  rcases hr with ⟨rfl, hbound⟩ | ⟨⟨e, rfl⟩, hr⟩
  swap
  · exact hrefused hr fun h => (bounds_iff a.val _ (deref_val _)).mpr h.bound
  refine ⟨fun _ => ?_, fun _ => rfl⟩
  exact {
    ops := hops
    tensors := hoffsets
    named := hp
    earlier := hlisted.1
    rising := hlisted.2
    order := hexact.1
    once := hexact.2
    written := written_iff.mp hwritten
    whole := hwhole
    least := fun t b l hm => (hplaced t (memory_lt ⟨b, l, hm⟩) b l hm).1
    placed := by
      rintro t - - ⟨⟨b, l, hm, rfl, rfl⟩, hj⟩
      exact (hplaced t (memory_lt ⟨b, l, hm⟩) b l hm).2 hj
    apart := by
      intro a b m l m' l' hab h1 h2 h3
      obtain ⟨⟨s, w, hm, -, -⟩, -⟩ := id h2
      exact hapart b (memory_lt ⟨s, w, hm⟩) a hab ⟨m, l, m', l', h1, h2, h3⟩
    bound := (bounds_iff a.val _ (deref_val _)).mp hbound }

/-- The default CUDA checker specializes the same theorem. -/
theorem check_spec (p : Program) (plan : Plan) (hfit : Fits p) :
    check.check p plan ⦃ r => r = .Ok () ↔ Valid p plan ⦄ := by
  unfold check.check
  have h := check_aligned_spec p plan hfit ALIGN (by unfold ALIGN; decide)
  rw [show ALIGN.val = 256 by unfold ALIGN; rfl] at h
  exact h

/-! ## What an accepted plan guarantees -/

/-- **No correct order starts any operation earlier** than an accepted plan does, each operation starting as
soon as its waits are over, however long the operations take; and none of its waits can be left out. -/
theorem accepted_soonest (p : Program) (plan : Plan) (hfit : Fits p) :
    check.check p plan ⦃ r => r = .Ok () →
      (∀ t, Respects t (Needs p) (soonest p.ops.val.length (Waits plan) t) ∧
        ∀ s, Respects t (Needs p) s → ∀ j, soonest p.ops.val.length (Waits plan) t j ≤ s j) ∧
      ∀ i j, Waits plan i j → ¬ Before (fun a b => Waits plan a b ∧ ¬ (a = i ∧ b = j)) i j ⦄ :=
  WP.spec_mono (check_spec p plan hfit) fun _ hr hok =>
    ⟨(hr.mp hok).optimal, fun _ _ hw => ((hr.mp hok).no_wait_spare hw).2⟩

/-! ## Hardware bounds for an accepted graph -/

namespace Cycles

open NV.Bounds
open Rime.Schedule.Pipeline (Times largest largest_le)

/-- An unavoidable amount of work on a rate-limited port, or a
number of issues on a pipelined engine. The scope of a demand can
be a single operation or one resource shared by the entire graph. -/
inductive Demand
  | port (capacity : Capacity) (units : ℕ)
  | pipe (instances interval issues : ℕ)

def Demand.ticks : Demand → ℕ
  | .port capacity units => capacity.minCycles units
  | .pipe instances interval issues => pipeCycles instances interval issues

/-- The engine's actual service history. A pipelined operation
may finish issuing before its last use of the execution pipe ends. -/
def Demand.served (duration : ℕ) : Demand → Prop
  | .port capacity units =>
    0 < capacity.instances * capacity.rate.units ∧
      ∃ use : Use capacity duration, units ≤ use.units
  | .pipe instances interval issues =>
    0 < instances ∧ 0 < interval ∧
      ∃ use : Slots instances interval duration, issues ≤ use.count

def floorOf (work : List Demand) : ℕ := largest (work.map Demand.ticks)

theorem service_floor {work : List Demand} {duration : ℕ}
    (evidence : ∀ d ∈ work, d.served duration) : floorOf work ≤ duration := by
  apply largest_le
  intro cycles present
  obtain ⟨d, hd, rfl⟩ := List.mem_map.mp present
  cases d with
  | port c units =>
    obtain ⟨pos, use, enough⟩ := evidence (.port c units) hd
    exact use.time_ge pos enough
  | pipe n interval issues =>
    obtain ⟨positive, intervalPos, use, enough⟩ := evidence (.pipe n interval issues) hd
    exact use.time_ge positive intervalPos enough

/-- Each operation gets the maximum of its individual hardware bounds.
No service history has to serialize independent engines. -/
def minimum (work : ℕ → List Demand) : Times where
  busy := fun _ => 0
  done := fun i => floorOf (work i)
  busy_le_done := fun _ => Nat.zero_le _

/-- A lower bound for the step is the maximum of its total resource
demand and the earliest possible finish of any operation. Using
both catches independent loads that contend for the same DRAM port
as well as dependent operations using different resources. -/
noncomputable def stepBound (p : Program) (plan : Plan)
    (work : ℕ → List Demand) (total : List Demand) : ℕ :=
  let t := minimum work
  let start := soonest p.ops.val.length (Waits plan) t
  max (floorOf total) (largest ((List.range p.ops.val.length).map fun i => start i + t.done i))

/-- A feasible execution gives the dependency order and a completion
deadline for every operation. Its histories must cover the stated
demands. In particular a byte served from cache cannot be charged as
a compulsory DRAM read without a separate justification. -/
def Finishes (p : Program) (work : ℕ → List Demand) (total : List Demand) (deadline : ℕ) : Prop :=
  ∃ (t : Times) (s : ℕ → ℕ), Respects t (Needs p) s ∧
    (∀ i < p.ops.val.length, s i + t.done i ≤ deadline) ∧
    (∀ i < p.ops.val.length, ∀ d ∈ work i, d.served (t.done i)) ∧
    ∀ d ∈ total, d.served deadline

theorem lower {p : Program} {plan : Plan} (valid : Valid p plan)
    {work : ℕ → List Demand} {total : List Demand} {deadline : ℕ}
    (run : Finishes p work total deadline) : stepBound p plan work total ≤ deadline := by
  obtain ⟨t, s, respects, ends, localWork, globalWork⟩ := run
  have perOp : ∀ i < p.ops.val.length, (minimum work).done i ≤ t.done i :=
    fun i hi => service_floor (localWork i hi)
  have deps : Respects (minimum work) (Needs p) s := by
    intro i j needs
    exact (Nat.add_le_add (Nat.le_refl (s i)) (perOp i (needs.1.trans needs.2.1))).trans (respects i j needs)
  have starts := (valid.optimal (minimum work)).2 s deps
  refine max_le (service_floor globalWork) (largest_le ?_)
  intro finish present
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp present
  have inside := List.mem_range.mp hi
  exact (Nat.add_le_add (starts i) (perOp i inside)).trans (ends i inside)

end Cycles

/-- A checked plan's hardware bound holds for all executions of
the program respecting its dependencies and resource requirements,
including schedules with different waits. A feasible execution meeting
the bound is optimal among them, even with different operation times. -/
theorem accepted_cycle_bound (p : Program) (plan : Plan) (hf : Fits p) :
    check.check p plan ⦃ r => r = .Ok () →
      ∀ work total,
        let bound := Cycles.stepBound p plan work total
        (∀ deadline, Cycles.Finishes p work total deadline → bound ≤ deadline) ∧
        ∀ actual, Cycles.Finishes p work total actual → actual ≤ bound →
          actual = bound ∧ ∀ other, Cycles.Finishes p work total other → actual ≤ other ⦄ := by
  refine WP.spec_mono (check_spec p plan hf) ?_
  intro r hr ok work total bound
  have valid := hr.mp ok
  refine ⟨fun _ run => Cycles.lower valid run, ?_⟩
  intro actual run attained
  exact ⟨Nat.le_antisymm attained (Cycles.lower valid run),
    fun _ other => attained.trans (Cycles.lower valid other)⟩

/-- Execution times with just the selected communication removed. All
producer, reuse and ordered-link dependencies remain in the graph. -/
def withoutTransfers (t : Rime.Schedule.Pipeline.Times) (transfer : ℕ → Bool) :
    Rime.Schedule.Pipeline.Times where
  busy := fun i => if transfer i then 0 else t.busy i
  done := fun i => if transfer i then 0 else t.done i
  busy_le_done := by
    intro i
    split
    · exact Nat.le_refl _
    · exact t.busy_le_done i

/-- A prefetch witness assigns a start to each exchange without moving
any compute operation from its earliest start with free communication.
If the witness meets the program's dependency edges, the checked waits
delay no compute operation. This includes any final compute sink whose
dependencies include every exchange.
Applies to a paired loop body and to unrolled layers alike. Durations
are inputs to this dependency model, not measured hardware times. -/
theorem accepted_overlap (p : Program) (plan : Plan) (hf : Fits p) :
    check.check p plan ⦃ r => r = .Ok () →
      ∀ t transfer,
        let baseline := soonest p.ops.val.length (Waits plan) (withoutTransfers t transfer)
        ∀ prefetch : ℕ → ℕ,
          Respects t (Needs p) (fun i => if transfer i then prefetch i else baseline i) →
          ∀ i, transfer i = false → soonest p.ops.val.length (Waits plan) t i = baseline i ⦄ := by
  refine WP.spec_mono (check_spec p plan hf) ?_
  intro r hr hok t transfer baseline prefetch feasible i compute
  have valid := hr.mp hok
  have actual := valid.optimal t
  apply Nat.le_antisymm
  · simpa [compute] using actual.2 _ feasible i
  · refine (valid.optimal (withoutTransfers t transfer)).2 _ ?_ i
    intro a b edge
    apply le_trans _ (actual.1 a b edge)
    apply Nat.add_le_add_left
    simp only [withoutTransfers]
    split <;> omega

/-- **Memory that tensors share holds one at a time**, whenever the operations of an accepted plan start
after their waits: all uses of one are over before any of the other; and what an operation reads of a
workspace tensor, one that writes all of it has written. -/
theorem accepted_undisturbed (p : Program) (plan : Plan) (hfit : Fits p) :
    check.check p plan ⦃ r => r = .Ok () → ∀ t s, Respects t (Waits plan) s →
      (∀ a b m l m' l', a ≠ b → Held p a m l → Held p b m' l' →
        Share (offset plan a, m) (offset plan b, m') →
        (∀ i j, Uses p a i → Uses p b j → s i + t.done i ≤ s j) ∨
          ∀ i j, Uses p a i → Uses p b j → s j + t.done j ≤ s i) ∧
      ∀ j, ∀ x ∈ touches p j, reads x = true → IsSpace p x.tensor.val →
        ∃ i, ∃ y ∈ touches p i, y.tensor = x.tensor ∧ writesAll y = true ∧ s i + t.done i ≤ s j ⦄ :=
  WP.spec_mono (check_spec p plan hfit) fun _ hr hok _ _ hs =>
    ⟨fun _ _ _ _ _ _ hab ha hb hshare => (hr.mp hok).undisturbed hs hab ha hb hshare,
      fun _ _ hx h1 h2 => (hr.mp hok).written_before hs hx h1 h2⟩

/-- A producer gives its result to a later consumer. In particular a callback
can give a token to a join or to another callback. Tensor identity carries the
dependency even if the token occupies no bytes in the workspace. -/
def Gives (p : Program) (i j : ℕ) : Prop :=
  i < j ∧ ∃ x ∈ touches p i, ∃ y ∈ touches p j,
    writesAll x = true ∧ reads y = true ∧ x.tensor = y.tensor

/-- Every producer in a chain of tokens has completed before the final
consumer may run. This includes every incoming chain of an after-all join
and holds even if intermediate operations take zero time. -/
theorem accepted_tokens (p : Program) (plan : Plan) (hfit : Fits p) :
    check.check p plan ⦃ r => r = .Ok () → ∀ t s, Respects t (Waits plan) s →
      ∀ i j, Before (Gives p) i j → s i + t.done i ≤ s j ⦄ := by
  refine WP.spec_mono (check_spec p plan hfit) ?_
  intro r hr hok t s hs i j chain
  have edge : ∀ a b, Gives p a b → Needs p a b := by
    rintro a b ⟨lt, x, hx, y, hy, hw, _, same⟩
    exact ⟨lt, touches_lt hy, x, hx, y, hy, .inl (writes_of_all hw), .inl (by rw [same])⟩
  have before : Before (Needs p) i j := by
    induction chain with
    | single h => exact .single (edge _ _ h)
    | tail _ h ih => exact ih.tail (edge _ _ h)
  exact (((hr.mp hok).order i j).mp before).over hs

/-- **An old reader of a donated slice is done before the first write of any byte it reads.**
The placer records read and write accesses on the backing tensor, retaining each view's interval.
For each old reader other than the kernel's own update operand, it checks disjointness if the
reader is at or after the writer in program order. This includes simultaneous sibling reads.
For an earlier reader, the graph's checked waits establish the order in actual execution.
The claim quantifies over every such access, including a loop's captured reads. The kernel's
own permitted input-output alias and the correspondence of accesses to launches are premises. -/
theorem accepted_donation (p : Program) (plan : Plan) (hfit : Fits p) :
    check.check p plan ⦃ r => r = .Ok () → ∀ t s, Respects t (Waits plan) s →
      ∀ i j, ∀ x ∈ touches p i, ∀ y ∈ touches p j,
      reads x = true → writes y = true → x.tensor = y.tensor →
      ∀ a n b m : Std.U64, (j ≤ i → check.overlap a n b m = ok false) →
      ∀ byte, byte ∈ bytesOf (a.val, n.val) → byte ∈ bytesOf (b.val, m.val) →
      s i + t.done i ≤ s j ⦄ := by
  refine WP.spec_mono (check_spec p plan hfit) ?_
  intro r hr hok t s hs i j x hx y hy _ hw heq a n b m apart byte ha hb
  have earlier : i < j := by
    by_contra! h
    have test := overlap_spec a n b m
    rw [apart h, WP.spec_ok] at test
    exact Bool.false_ne_true (test.mpr (share_iff.mpr ⟨byte, ha, hb⟩))
  have need : Needs p i j := ⟨earlier, touches_lt hy, x, hx, y, hy, .inr hw, .inl (by rw [heq])⟩
  exact (((hr.mp hok).order i j).mp (.single need)).over hs

/-- **The bound is one**: an accepted plan's bound is no larger than the workspace of any accepted plan of
the same program, so a plan as small as its bound is the smallest. -/
theorem accepted_bound (p : Program) (plan plan' : Plan) (hfit : Fits p)
    (h' : check.check p plan' = ok (.Ok ())) :
    check.check p plan ⦃ r => r = .Ok () → plan.bound.bytes.val ≤ plan'.bytes.val ⦄ := by
  have hvalid : Valid p plan' := by
    have h1 := check_spec p plan' hfit
    rw [h', WP.spec_ok] at h1
    exact h1.mp rfl
  exact WP.spec_mono (check_spec p plan hfit) fun _ hr hok => (hr.mp hok).bound_least hvalid

/-- A physical byte touched through a view lies in the arena that owns its
root. This also applies to a loop's entire child arena at its parent offset. -/
theorem Valid.physical {p : Program} {plan : Plan} (h : Valid p plan)
    {a n l base off len byte : ℕ} (ha : Held p a n l) (inside : off + len ≤ n)
    (lo : base + offset plan a + off ≤ byte) (hi : byte < base + offset plan a + off + len) :
    base ≤ byte ∧ byte < base + plan.bytes.val := by
  have := (h.placed _ _ _ ha).2
  omega

/-- Both the ordinary and collective arena are independently checked. With
disjoint base allocations their views share no physical byte, even if their
offsets coincide. The two bounds add, including nested turn reservations. -/
theorem accepted_arenas (p q : Program) (plan net : Plan) (hp : Fits p) (hq : Fits q)
    (okNet : check.check q net = ok (.Ok ())) :
    check.check p plan ⦃ r => r = .Ok () →
      (∀ a b m l n k base addr i j u v byte,
        Held p a m l → Held q b n k → ¬ Share (base, plan.bytes.val) (addr, net.bytes.val) →
        i + u ≤ m → j + v ≤ n →
        base + offset plan a + i ≤ byte → byte < base + offset plan a + i + u →
        addr + offset net b + j ≤ byte → byte < addr + offset net b + j + v → False) ∧
      ∀ x y, Valid p x → Valid q y →
        plan.bound.bytes.val + net.bound.bytes.val ≤ x.bytes.val + y.bytes.val ⦄ := by
  have other := check_spec q net hq
  rw [okNet, WP.spec_ok] at other
  have hn := other.mp rfl
  refine WP.spec_mono (check_spec p plan hp) ?_
  intro r hr hok
  have h := hr.mp hok
  constructor
  · intro a b m l n k base addr i j u v byte ha hb apart ia ib al ah bl bh
    have ra := h.physical ha ia al ah
    have rb := hn.physical hb ib bl bh
    apply apart
    unfold Share
    dsimp
    omega
  · intro x y hx hy
    exact Nat.add_le_add (h.bound_least hx) (hn.bound_least hy)

/-- Physical overlap of two views of distinct arena slots implies overlap
of their roots. The checker therefore orders all uses, even at nonzero
offsets from the allocation's actual address. -/
theorem accepted_views (p : Program) (plan : Plan) (hf : Fits p) :
    check.check p plan ⦃ r => r = .Ok () → ∀ t s, Respects t (Waits plan) s →
      ∀ a b m l n k base i j u v,
      a ≠ b → Held p a m l → Held p b n k → i + u ≤ m → j + v ≤ n →
      Share (base + offset plan a + i, u) (base + offset plan b + j, v) →
      (∀ x y, Uses p a x → Uses p b y → s x + t.done x ≤ s y) ∨
      ∀ x y, Uses p a x → Uses p b y → s y + t.done y ≤ s x ⦄ := by
  refine WP.spec_mono (check_spec p plan hf) ?_
  intro r hr hok t s hs a b m l n k base i j u v ne ha hb ia ib overlap
  apply (hr.mp hok).undisturbed hs ne ha hb
  simp only [Share] at overlap ⊢
  omega

/-- Repeated packets cannot cover more distinct bytes than they carry. -/
private theorem covered_le (packets : List (ℕ × ℕ)) :
    (cover packets).card ≤ (packets.map Prod.snd).sum := by
  induction packets with
  | nil => simp [cover]
  | cons a rest ih =>
    rw [List.map_cons, List.sum_cons]
    change (bytesOf a ∪ cover rest).card ≤ a.2 + (rest.map Prod.snd).sum
    apply (Finset.card_union_le _ _).trans
    exact Nat.add_le_add (by simp [bytesOf]) ih

/-- The payload bytes which must arrive across the receiver's links in
a gather or transpose. The local slice consumes no link bandwidth. -/
def remote (ranks width owner : ℕ) : Finset ℕ :=
  Finset.range (ranks * width) \ bytesOf (owner * width, width)

theorem remote_size {ranks width owner : ℕ} (inside : owner < ranks) :
    (remote ranks width owner).card = (ranks - 1) * width := by
  have sub : bytesOf (owner * width, width) ⊆ Finset.range (ranks * width) := by
    intro k hk
    simp only [bytesOf, Finset.mem_Ico] at hk
    have bound := Nat.mul_le_mul_right width (Nat.succ_le_of_lt inside)
    rw [Nat.succ_mul] at bound
    exact Finset.mem_range.mpr (hk.2.trans_le bound)
  rw [remote, Finset.card_sdiff_of_subset sub, Finset.card_range, Nat.sub_mul]
  simp [bytesOf]

/-- One direct gather or all-to-all into a checked workspace view.
Sender `i` writes the whole interval starting at `i * width` on every
receiver. Every destination byte is in that receiver's arena and belongs
to exactly one sender. The receiving node includes both rendezvous, so
all its stores are over before a subsequent local reader may start.
For an uncompressed transfer, any packetization delivering the remote
bytes through a receiver port has at least the indicated cycle cost.
The port rate and service history are the premises of NV's rate model. -/
theorem accepted_distribution (p : Program) (plan : Plan) (hf : Fits p) :
    check.check p plan ⦃ r => r = .Ok () →
      ∀ t s, Respects t (Waits plan) s → ∀ i j, i < j →
      ∀ x ∈ touches p i, ∀ y ∈ touches p j,
      writes x = true → reads y = true → x.tensor = y.tensor →
      ∀ n l base off ranks width : ℕ, Held p x.tensor.val n l →
      off + ranks * width ≤ n → 0 < width →
      s i + t.done i ≤ s j ∧
      (∀ k, k < ranks * width →
        base + offset plan x.tensor.val + off + k < base + plan.bytes.val ∧
        ∃! sender : ℕ, sender < ranks ∧ sender * width ≤ k ∧ k < sender * width + width) ∧
      ∀ owner, owner < ranks → ∀ packets, remote ranks width owner ⊆ cover packets →
        ∀ (c : NV.Bounds.Capacity) (T : ℕ) (u : NV.Bounds.Use c T),
        0 < c.instances * c.rate.units → (packets.map Prod.snd).sum ≤ u.units →
        c.minCycles ((ranks - 1) * width) ≤ T ⦄ := by
  refine WP.spec_mono (check_spec p plan hf) ?_
  intro r hr hok t s hs i j before x hx y hy hw _ eq n l base off ranks width held inside pos
  have valid := hr.mp hok
  have need : Needs p i j :=
    ⟨before, touches_lt hy, x, hx, y, hy, .inl hw, .inl (by rw [eq])⟩
  refine ⟨(((valid.order i j).mp (.single need)).over hs), ?_, ?_⟩
  swap
  · intro owner belongs packets covers c T u rate serviced
    apply u.time_ge rate
    rw [← remote_size belongs]
    exact (Finset.card_le_card covers).trans ((covered_le packets).trans serviced)
  intro k hk
  constructor
  · have := (valid.placed _ _ _ held).2
    omega
  · have decomp := Nat.div_add_mod' k width
    have rest := Nat.mod_lt k pos
    refine ⟨k / width, ⟨(Nat.div_lt_iff_lt_mul pos).mpr hk, by omega, by omega⟩, ?_⟩
    rintro a ⟨_, lo, hi⟩
    apply Nat.le_antisymm
    · by_contra! h
      exact (Nat.not_lt_of_ge lo) ((Nat.div_lt_iff_lt_mul pos).mp h)
    · exact Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul pos).mpr (by rw [Nat.succ_mul]; exact hi))

/-- Stores to the rows of a scan, most recent first. Each occurrence
names its operation and the half-open byte interval it replaces. The
payload is independent of the prior contents of that interval. -/
def assembled (payload : ℕ → ℕ → ℕ) (seed : ℕ → ℕ) (k : ℕ) :
    List (ℕ × (ℕ × ℕ)) → ℕ
  | [] => seed k
  | (op, range) :: rest =>
    if k ∈ bytesOf range then payload op k else assembled payload seed k rest

private theorem assembled_eq {k : ℕ} (stores : List (ℕ × (ℕ × ℕ)))
    (covered : k ∈ cover (stores.map Prod.snd)) (payload : ℕ → ℕ → ℕ)
    (seed other : ℕ → ℕ) :
    assembled payload seed k stores = assembled payload other k stores := by
  induction stores with
  | nil => simp [cover] at covered
  | cons a rest ih =>
    rcases a with ⟨op, span⟩
    change k ∈ bytesOf span ∪ cover (rest.map Prod.snd) at covered
    by_cases h : k ∈ bytesOf span
    · simp [assembled, h]
    · have tail := (Finset.mem_union.mp covered).resolve_left h
      simpa only [assembled, ite_eq_right h] using ih tail

/-- When a scan's writes before the first observer cover its buffer,
an accepted graph orders every one of them before the observation.
Replaying those stores gives the same bytes with any initial contents.
Even overlapping stores must transfer at least the buffer's size. -/
theorem accepted_assembly (p : Program) (plan : Plan) (hf : Fits p) :
    check.check p plan ⦃ r => r = .Ok () →
      ∀ t s, Respects t (Waits plan) s → ∀ j, ∀ x ∈ touches p j, reads x = true →
      ∀ (n : ℕ) (stores : List (ℕ × (ℕ × ℕ))),
      (∀ a ∈ stores, a.1 < j ∧ ∃ y ∈ touches p a.1, writes y = true ∧ y.tensor = x.tensor) →
      Finset.range n ⊆ cover (stores.map Prod.snd) →
      (∀ a ∈ stores, s a.1 + t.done a.1 ≤ s j) ∧
      (∀ payload seed other k, k < n →
        assembled payload seed k stores = assembled payload other k stores) ∧
      ∀ (c : NV.Bounds.Capacity) (T : ℕ) (u : NV.Bounds.Use c T),
        0 < c.instances * c.rate.units → ((stores.map Prod.snd).map Prod.snd).sum ≤ u.units →
        c.minCycles n ≤ T ⦄ := by
  refine WP.spec_mono (check_spec p plan hf) ?_
  intro r hr hok t s hs j x hx _ n stores producers covers
  refine ⟨?_, ?_, ?_⟩
  · intro a ha
    obtain ⟨before, y, hy, hw, eq⟩ := producers a ha
    have need : Needs p a.1 j :=
      ⟨before, touches_lt hx, y, hy, x, hx, .inl hw, .inl (by rw [eq])⟩
    exact (((hr.mp hok).order a.1 j).mp (.single need)).over hs
  · intro payload seed other k hk
    exact assembled_eq stores (covers (Finset.mem_range.mpr hk)) payload seed other
  · intro c T u rate serviced
    apply u.time_ge rate
    have bound := (Finset.card_le_card covers).trans ((covered_le _).trans serviced)
    simpa only [Finset.card_range] using bound

end Rime.Graph
