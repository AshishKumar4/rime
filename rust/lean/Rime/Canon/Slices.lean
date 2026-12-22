import Aeneas

/-!
# Slices read as functions

The invariants of the canonicalization's loops read each buffer as a function of the position
(`at!`, `get!`): an update changes one position, a read in bounds is the function's value.
-/

open Aeneas Aeneas.Std

namespace Rime.Canon

/-- The `i`th entry of a slice of integers, as a number. -/
abbrev at! {ty : UScalarTy} (s : Slice (UScalar ty)) (i : ℕ) : ℕ := (s.val[i]!).val

/-- The `i`th entry of a slice. -/
abbrev get! {α : Type} [Inhabited α] (s : Slice α) (i : ℕ) : α := s.val[i]!

theorem get!_eq {α : Type} [Inhabited α] (s : Slice α) (i : ℕ) (h : i < s.length) :
    s.val[i]'h = get! s i := by
  simp [get!, getElem!_pos s.val i h]

theorem at!_eq {ty : UScalarTy} (s : Slice (UScalar ty)) (i : ℕ) (h : i < s.length) :
    (s.val[i]'h).val = at! s i := by
  simp [at!, getElem!_pos s.val i h]

/-- `f` of a slice's entries, a position at a time. -/
theorem map_range_at! {ty : UScalarTy} {β : Type} (s : Slice (UScalar ty)) (f : ℕ → β) :
    ((List.range' 0 s.length).map fun i => f (at! s i)) = (s.val.map (·.val)).map f := by
  apply List.ext_getElem
  · simp [Slice.length]
  · intro i h1 h2
    have hi : i < s.val.length := by simpa using h2
    simp only [List.getElem_map, List.getElem_range', Nat.zero_add, Nat.one_mul, at!,
      getElem!_pos s.val i hi]

@[simp] theorem get!_set {α : Type} [Inhabited α] (s : Slice α) (i : Std.Usize) (x : α) (j : ℕ)
    (h : i.val < s.length) : get! (s.set i x) j = if j = i.val then x else get! s j := by
  simp only [get!, Slice.set_val_eq]
  split
  · subst_vars
    exact List.set_getElem!_eq _ _ _ _ ⟨h, rfl⟩
  · exact List.set_getElem!_ne _ _ _ _ (by simp only [Nat.not_eq]; omega)

@[simp] theorem at!_set {ty : UScalarTy} (s : Slice (UScalar ty)) (i : Std.Usize) (x : UScalar ty)
    (j : ℕ) (h : i.val < s.length) : at! (s.set i x) j = if j = i.val then x.val else at! s j := by
  have := get!_set s i x j h
  simp only [get!] at this
  simp only [at!, this]
  split <;> rfl

@[simp] theorem set_length' {α : Type} (s : Slice α) (i : Std.Usize) (x : α) :
    (s.set i x).length = s.length := by
  simp [Slice.length, Slice.set_val_eq]

/-- An entry of a fixed-size array after an update. -/
theorem array_get!_set {α : Type} [Inhabited α] {n : Std.Usize} (a : Std.Array α n) (i : Std.Usize)
    (x : α) (j : ℕ) (h : i.val < a.length) :
    (a.set i x).val[j]! = if j = i.val then x else a.val[j]! := by
  rw [Array.set_val_eq]
  split
  · subst_vars
    exact List.set_getElem!_eq _ _ _ _ ⟨h, rfl⟩
  · exact List.set_getElem!_ne _ _ _ _ (by simp only [Nat.not_eq]; omega)

theorem u32_le_usize : U32.max ≤ Usize.max := by
  rcases Usize.bounds_eq with h | h <;> simp [h, U32.max_eq, U64.max_eq]

theorem usize_le_u64 : Usize.max ≤ U64.max := by
  rcases Usize.bounds_eq with h | h <;> simp [h, U32.max_eq, U64.max_eq]

/-- A cast to `usize` keeps a value `usize` holds. -/
theorem cast_usize_val {ty : UScalarTy} (x : UScalar ty) (h : x.val ≤ Usize.max) :
    (UScalar.cast .Usize x).val = x.val := by
  have := UScalar.cast_inBounds_spec .Usize x (by rw [UScalar.max_USize_eq]; exact h)
  simp only [lift, WP.spec_ok] at this
  exact this

theorem cast_u32_usize (x : Std.U32) : (UScalar.cast .Usize x).val = x.val :=
  cast_usize_val x (le_trans (by scalar_tac) u32_le_usize)

/-- A cast of a `usize` to `u64` keeps its value. -/
theorem cast_usize_u64 (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  have := UScalar.cast_inBounds_spec .U64 x (by
    simp only [UScalar.max_UScalarTy_U64_eq]; exact le_trans (by scalar_tac) usize_le_u64)
  simp only [lift, WP.spec_ok] at this
  exact this

theorem len_u64 {α : Type} (s : Slice α) : (UScalar.cast .U64 (Slice.len s)).val = s.val.length := by
  rw [cast_usize_u64]; simp [Slice.len]

theorem len_lt {α : Type} {s : Slice α} {i : Std.Usize} :
    i < Slice.len s ↔ i.val < s.val.length := by
  rw [UScalar.lt_equiv]; simp [Slice.len]

theorem vec_len_u64 {α : Type} (v : alloc.vec.Vec α) :
    (UScalar.cast .U64 (alloc.vec.Vec.len v)).val = v.val.length := by
  rw [cast_usize_u64, alloc.vec.Vec.len_val]

theorem vec_len_lt {α : Type} {v : alloc.vec.Vec α} {i : Std.Usize} :
    i < alloc.vec.Vec.len v ↔ i.val < v.val.length := by
  rw [UScalar.lt_equiv, alloc.vec.Vec.len_val]

theorem u32_max_val : (core.num.U32.MAX).val = U32.max := by
  rw [U32.max_eq]
  decide

theorem scalar_eq_of_val {ty : UScalarTy} {x y : UScalar ty} (h : x.val = y.val) : x = y := by
  rw [UScalar.eq_equiv_bv_eq]
  exact BitVec.eq_of_toNat_eq h

open Result in
/-- Mapping a list with a function that returns what it is given returns the list. -/
theorem mapM_with_length_ok {α : Type} (f : α → Result α) (hf : ∀ x, f x = ok x) :
    ∀ l : List α, List.mapM_with_length f l = ok ⟨l, rfl⟩
  | [] => rfl
  | a :: tl => by
    simp only [List.mapM_with_length, mapM_with_length_ok f hf tl, hf, bind_tc_ok, pure_tc_eq]

theorem if_pos' {c : Prop} [Decidable c] {α : Type} {a b : α} (h : c) :
    (if c then a else b) = a := by simp [h]

theorem if_neg' {c : Prop} [Decidable c] {α : Type} {a b : α} (h : ¬ c) :
    (if c then a else b) = b := by simp [h]

/-- Every entry of `s` is one of `t`'s (a sort only moves entries). -/
def EntriesOf {α : Type} [Inhabited α] (s t : Slice α) : Prop :=
  ∀ i < s.length, ∃ j < t.length, get! s i = get! t j

theorem EntriesOf.refl {α : Type} [Inhabited α] (s : Slice α) : EntriesOf s s :=
  fun i hi => ⟨i, hi, rfl⟩

theorem EntriesOf.trans {α : Type} [Inhabited α] {s t u : Slice α} (h1 : EntriesOf s t)
    (h2 : EntriesOf t u) : EntriesOf s u := by
  intro i hi
  obtain ⟨j, hj, hij⟩ := h1 i hi
  obtain ⟨k, hk, hjk⟩ := h2 j hj
  exact ⟨k, hk, hij.trans hjk⟩

/-- A swap's entries are the slice's. -/
theorem entriesOf_swap {α : Type} [Inhabited α] {s s' : Slice α} {a b : ℕ} (ha : a < s.length)
    (hb : b < s.length) (hl : s'.length = s.length) (h1 : s'.val[a]! = s.val[b]!)
    (h2 : s'.val[b]! = s.val[a]!) (h3 : ∀ i, i ≠ a → i ≠ b → s'.val[i]! = s.val[i]!) :
    EntriesOf s' s := by
  intro i hi
  by_cases hia : i = a
  · subst hia; exact ⟨b, hb, h1⟩
  by_cases hib : i = b
  · subst hib; exact ⟨a, ha, h2⟩
  exact ⟨i, by omega, h3 i hia hib⟩

/-- What holds of every entry of `t` holds of every entry of `s`. -/
theorem EntriesOf.all {α : Type} [Inhabited α] {s t : Slice α} (h : EntriesOf s t) {P : α → Prop}
    (hp : ∀ j < t.length, P (get! t j)) : ∀ i < s.length, P (get! s i) := by
  intro i hi
  obtain ⟨j, hj, hij⟩ := h i hi
  rw [hij]; exact hp j hj

/-- A vector's slice view reads its list. -/
theorem deref_val {α : Type} (v : alloc.vec.Vec α) : (alloc.vec.Vec.deref v).val = v.val := by
  simp only [alloc.vec.Vec.deref, Slice.from_val]

theorem deref_eq_slice {α : Type} (v : alloc.vec.Vec α) : alloc.vec.Vec.deref v = v.slice :=
  Slice.ext _ _ (deref_val v)

theorem deref_length {α : Type} (v : alloc.vec.Vec α) :
    (alloc.vec.Vec.deref v).length = v.length := by
  show (alloc.vec.Vec.deref v).val.length = v.val.length
  rw [deref_val]

end Rime.Canon
