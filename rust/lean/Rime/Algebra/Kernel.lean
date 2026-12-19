import RimeAlgebra.Funs
import Rime.Canon.Slices
import Rime.Algebra.Shapes

/-!
# The solver boundary's shape kernel (`rime_algebra::validate::kernel`)

Each shape function of the kernel computes JAX's rule (`Rime.Algebra.Shapes`) on the dimensions it
is given: `none` exactly where JAX raises, and otherwise the result's dimensions.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')

namespace Rime.Algebra

/-- A slice of dimensions as numbers. -/
abbrev dims (s : Slice Std.Usize) : List ℕ := s.val.map (·.val)

/-- A vector of dimensions as numbers. -/
abbrev vdims (v : alloc.vec.Vec Std.Usize) : List ℕ := v.val.map (·.val)

theorem usize_eq_iff {a b : Std.Usize} : a = b ↔ a.val = b.val :=
  ⟨fun h => by rw [h], fun h => scalar_eq_of_val h⟩

theorem usize_list_eq {a b : List Std.Usize} : a = b ↔ a.map (·.val) = b.map (·.val) := by
  constructor
  · intro h; rw [h]
  · intro h
    apply List.map_injective_iff.mpr _ h
    intro x y hxy
    exact scalar_eq_of_val hxy

theorem take_succ_of_lt {α : Type} (l : List α) (i : ℕ) (h : i < l.length) :
    l.take (i + 1) = l.take i ++ [l[i]] := by
  rw [List.take_add_one, List.getElem?_eq_getElem h, Option.toList_some]

theorem len_eq_iff {α : Type} (a b : Slice α) :
    Slice.len a = Slice.len b ↔ a.length = b.length := by
  rw [usize_eq_iff, Slice.len_val, Slice.len_val]

theorem deref_dims (v : alloc.vec.Vec Std.Usize) : dims (alloc.vec.Vec.deref v) = vdims v := by
  show (alloc.vec.Vec.deref v).val.map (·.val) = v.val.map (·.val)
  rw [alloc.vec.Vec.deref, Slice.from_val]

theorem deref_length {α : Type} (v : alloc.vec.Vec α) :
    (alloc.vec.Vec.deref v).length = v.length := by
  show (alloc.vec.Vec.deref v).val.length = v.val.length
  rw [alloc.vec.Vec.deref, Slice.from_val]

theorem eq_len_iff {α : Type} (i : Std.Usize) (s : Slice α) :
    i = Slice.len s ↔ i.val = s.length := by
  rw [usize_eq_iff, Slice.len_val]

theorem len_bne_iff {α : Type} (a b : Slice α) :
    (Slice.len a != Slice.len b) = true ↔ a.length ≠ b.length := by
  rw [bne_iff_ne, ne_eq, len_eq_iff]

theorem lt_len_iff {α : Type} (i : Std.Usize) (s : Slice α) :
    i < Slice.len s ↔ i.val < s.length := by
  constructor
  · intro h; have := (UScalar.lt_equiv i (Slice.len s)).mp h; rwa [Slice.len_val] at this
  · intro h; exact (UScalar.lt_equiv i (Slice.len s)).mpr (by rw [Slice.len_val]; exact h)

/-! ## Copying -/

/-- `copy_dims`'s loop: the dimensions before `s.2` copied. -/
def Copied (xs : Slice Std.Usize) : alloc.vec.Vec Std.Usize × Std.Usize → Prop
  | (out, i) => i.val ≤ xs.length ∧ out.val = xs.val.take i.val

/-- `copy_dims(xs)`: `xs`. -/
@[step]
theorem copy_dims_spec (xs : Slice Std.Usize) :
    validate.kernel.copy_dims xs ⦃ v => v.val = xs.val ⦄ := by
  unfold validate.kernel.copy_dims validate.kernel.copy_dims_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => xs.length - s.2.val)
    (Copied xs)
  · rintro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout ⊢
    unfold validate.kernel.copy_dims_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < xs.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨x, hx⟩
      have hpush : out.val.length < Usize.max := by
        have h1 : xs.val.length ≤ Usize.max := xs.property
        rw [hout, List.length_take]
        have h2 : xs.length = xs.val.length := rfl
        omega
      step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      rw [hout1, hout, hi1, hx, take_succ_of_lt _ _ hlt']
    · rename_i hge
      have hle : xs.length ≤ i.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hout, List.take_of_length_le (by have : xs.length = xs.val.length := rfl; omega)]
  · exact ⟨by simp, by simp⟩

/-! ## Broadcasting -/

/-- `dim_join(a, b)`: `dimJoin`. -/
@[step]
theorem dim_join_spec (a b : Std.Usize) :
    validate.kernel.dim_join a b ⦃ o => o.map (·.val) = dimJoin a.val b.val ⦄ := by
  unfold validate.kernel.dim_join dimJoin
  by_cases h1 : a.val = b.val
  · rw [if_pos' (usize_eq_iff.mpr h1), if_pos' h1]
    simp
  · rw [if_neg' (fun e => h1 (usize_eq_iff.mp e)), if_neg' h1]
    by_cases h2 : a.val = 1
    · rw [if_pos' (usize_eq_iff.mpr (by simpa using h2)), if_pos' h2]
      simp
    · rw [if_neg' (fun e => h2 (by simpa using usize_eq_iff.mp e)), if_neg' h2]
      by_cases h3 : b.val = 1
      · rw [if_pos' (usize_eq_iff.mpr (by simpa using h3)), if_pos' h3]
        simp
      · rw [if_neg' (fun e => h3 (by simpa using usize_eq_iff.mp e)), if_neg' h3]
        simp

theorem zipJoin_snoc (ls rs : List ℕ) (a b : ℕ) (h : ls.length = rs.length) :
    zipJoin (ls ++ [a]) (rs ++ [b]) =
      (zipJoin ls rs).bind (fun ds => (dimJoin a b).map (ds ++ [·])) := by
  induction ls generalizing rs with
  | nil =>
    cases rs with
    | nil => rcases h : dimJoin a b with _ | d <;> simp [zipJoin, h]
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases rs with
    | nil => simp at h
    | cons y ys =>
      simp only [List.cons_append, zipJoin]
      rw [ih ys (by simpa using h)]
      cases dimJoin x y <;> cases zipJoin xs ys <;> cases dimJoin a b <;> simp

theorem zipJoin_none (l r : List ℕ) (h : l.length = r.length) (i : ℕ) (hi : i < l.length)
    (hn : dimJoin (l[i]'hi) (r[i]'(by omega)) = none) : zipJoin l r = none := by
  induction l generalizing r i with
  | nil => simp at hi
  | cons x xs ih =>
    cases r with
    | nil => simp at h
    | cons y ys =>
      simp only [zipJoin]
      cases i with
      | zero => simp only [List.getElem_cons_zero] at hn; simp [hn]
      | succ k =>
        simp only [List.getElem_cons_succ] at hn
        rw [ih ys (by simpa using h) k (by simpa using hi) hn]
        cases dimJoin x y <;> simp

/-- `broadcast2`'s loop: while every dimension so far joins, the joined ones; once one does not,
not every dimension joins. -/
def Joined (l r : Slice Std.Usize) :
    alloc.vec.Vec Std.Usize × Bool × Std.Usize → Prop
  | (out, joined, i) => i.val ≤ l.length ∧
    (joined = true → zipJoin ((dims l).take i.val) ((dims r).take i.val) = some (vdims out)) ∧
    (joined = false → zipJoin (dims l) (dims r) = none) ∧ out.val.length ≤ i.val

/-- `broadcast2(l, r)`: JAX's two-operand broadcast. -/
@[step]
theorem broadcast2_spec (l r : Slice Std.Usize) :
    validate.kernel.broadcast2 l r ⦃ o => o.map vdims = broadcast2 (dims l) (dims r) ⦄ := by
  unfold validate.kernel.broadcast2 broadcast2
  have hlen : (dims l).length = l.length := by simp [dims, Slice.length]
  have hlenr : (dims r).length = r.length := by simp [dims, Slice.length]
  step with core.slice.Slice.is_empty_spec as ⟨b, hb⟩
  by_cases hl : dims l = []
  · have hb' : b = true := by
      rw [hb]; simpa [dims, Slice.length] using hl
    rw [if_pos' hb', if_pos' hl]
    step with copy_dims_spec as ⟨v, hv⟩
    simp [vdims, hv]
  rw [if_neg' (show ¬ b = true by rw [hb]; simpa [dims, Slice.length] using hl), if_neg' hl]
  step with core.slice.Slice.is_empty_spec as ⟨b1, hb1⟩
  by_cases hr : dims r = []
  · have hb1' : b1 = true := by
      rw [hb1]; simpa [dims, Slice.length] using hr
    rw [if_pos' hb1', if_pos' hr]
    step with copy_dims_spec as ⟨v, hv⟩
    simp [vdims, hv]
  rw [if_neg' (show ¬ b1 = true by rw [hb1]; simpa [dims, Slice.length] using hr), if_neg' hr]
  by_cases heq : l.length = r.length
  swap
  · rw [if_pos' ((len_bne_iff l r).mpr heq),
      if_neg' (show ¬ (dims l).length = (dims r).length by rw [hlen, hlenr]; exact heq)]
    simp
  rw [if_neg' (fun e => (len_bne_iff l r).mp e heq),
    if_pos' (show (dims l).length = (dims r).length by rw [hlen, hlenr, heq])]
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec Std.Usize × Bool) =>
    (p.2 = true → zipJoin (dims l) (dims r) = some (vdims p.1)) ∧
    (p.2 = false → zipJoin (dims l) (dims r) = none))
  · unfold validate.kernel.broadcast2_loop
    apply loop.spec_decr_nat
      (fun (s : alloc.vec.Vec Std.Usize × Bool × Std.Usize) =>
        (if s.2.1 then 1 else 0) + (l.length - s.2.2.val))
      (Joined l r)
    · rintro ⟨out, joined, i⟩ ⟨hi, hj, hn, hol⟩
      dsimp only at hi hj hn hol ⊢
      unfold validate.kernel.broadcast2_loop.body
      dsimp only
      cases joined with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨fun h => by simp at h, fun _ => hn rfl⟩
      | true =>
        simp only [↓reduceIte]
        by_cases hlt : i.val < l.length
        · rw [if_pos' ((lt_len_iff i l).mpr hlt)]
          have hltr : i.val < r.length := by omega
          step with Slice.index_usize_spec as ⟨x, hx⟩
          step with Slice.index_usize_spec as ⟨y, hy⟩
          step with dim_join_spec as ⟨o, ho⟩
          have hxv : x.val = (dims l)[i.val]'(by rw [hlen]; exact hlt) := by simp [dims, hx]
          have hyv : y.val = (dims r)[i.val]'(by rw [hlenr]; exact hltr) := by simp [dims, hy]
          have htl : (dims l).take (i.val + 1) = (dims l).take i.val ++ [x.val] := by
            rw [take_succ_of_lt _ _ (by rw [hlen]; exact hlt), hxv]
          have htr : (dims r).take (i.val + 1) = (dims r).take i.val ++ [y.val] := by
            rw [take_succ_of_lt _ _ (by rw [hlenr]; exact hltr), hyv]
          have htlen : ((dims l).take i.val).length = ((dims r).take i.val).length := by
            simp only [List.length_take, hlen, hlenr]; omega
          cases o with
          | none =>
            step with Usize.add_spec as ⟨i1, hi1⟩
            refine ⟨⟨by omega, fun h => by simp at h, fun _ => ?_, by omega⟩, by simp; omega⟩
            simp only [Option.map_none] at ho
            exact zipJoin_none _ _ (by rw [hlen, hlenr, heq]) i.val (by rw [hlen]; exact hlt)
              (by rw [← hxv, ← hyv]; exact ho.symm)
          | some d =>
            have hpush : out.val.length < Usize.max := by
              have h1 : l.val.length ≤ Usize.max := l.property
              have h2 : l.length = l.val.length := rfl
              omega
            step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
            step with Usize.add_spec as ⟨i1, hi1⟩
            refine ⟨⟨by omega, fun _ => ?_, fun h => by simp at h, ?_⟩, ?_⟩
            · rw [hi1, htl, htr, zipJoin_snoc _ _ _ _ htlen, hj rfl]
              simp only [Option.map_some] at ho
              simp [← ho, vdims, hout1]
            · rw [hout1, List.length_append, List.length_singleton, hi1]; omega
            · show 1 + (l.length - i1.val) < 1 + (l.length - i.val); omega
        · rw [if_neg' (fun h => hlt ((lt_len_iff i l).mp h))]
          simp only [WP.spec_ok]
          refine ⟨fun _ => ?_, fun h => by simp at h⟩
          have h1 := hj rfl
          rw [List.take_of_length_le (by rw [hlen]; omega),
            List.take_of_length_le (by rw [hlenr]; omega)] at h1
          exact h1
    · exact ⟨by simp, fun _ => by simp [zipJoin, vdims], fun h => by simp at h, by simp⟩
  · rintro ⟨out, joined⟩ ⟨hj, hn⟩
    dsimp only at hj hn
    show (if joined = true then ok (some out) else ok none) ⦃ _ ⦄
    by_cases h : joined = true
    · rw [if_pos' h]
      simp only [WP.spec_ok, Option.map_some]
      exact (hj h).symm
    · rw [if_neg' h]
      simp only [WP.spec_ok, Option.map_none]
      exact (hn (by simpa using h)).symm

/-! ## Equal shapes, selection and clamping -/

/-- `same_dims`'s loop: the dimensions before `i` agree. -/
def Agree (a b : Slice Std.Usize) (i : Std.Usize) : Prop :=
  i.val ≤ a.length ∧ ∀ j < i.val, a.val[j]! = b.val[j]!

/-- `same_dims(a, b)`: whether the shapes are equal. -/
@[step]
theorem same_dims_spec (a b : Slice Std.Usize) :
    validate.kernel.same_dims a b ⦃ r => r = decide (dims a = dims b) ⦄ := by
  unfold validate.kernel.same_dims
  dsimp only
  by_cases hl : a.length = b.length
  · rw [if_neg' (fun e => (len_bne_iff a b).mp e hl)]
    apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => i.val ≤ a.length ∧
      (∀ j < i.val, a.val[j]! = b.val[j]!) ∧ (i.val < a.length → a.val[i.val]! ≠ b.val[i.val]!))
    · unfold validate.kernel.same_dims_loop
      apply loop.spec_decr_nat (fun (i : Std.Usize) => a.length - i.val) (Agree a b)
      · rintro i ⟨hi, hagree⟩
        unfold validate.kernel.same_dims_loop.body
        dsimp only
        split
        · rename_i hlt
          have hlt' : i.val < a.length := (lt_len_iff _ _).mp hlt
          step with Slice.index_usize_spec as ⟨x, hx⟩
          step with Slice.index_usize_spec as ⟨y, hy⟩
          have hxv : x = a.val[i.val]! := by rw [hx, getElem!_pos]
          have hyv : y = b.val[i.val]! := by
            rw [hy, getElem!_pos]
          split
          · rename_i heq
            step with Usize.add_spec as ⟨i1, hi1⟩
            refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
            by_cases hji : j = i.val
            · rw [hji, ← hxv, ← hyv, heq]
            · exact hagree j (by omega)
          · rename_i hne
            simp only [WP.spec_ok]
            refine ⟨hi, hagree, fun _ => ?_⟩
            rw [← hxv, ← hyv]
            exact hne
        · rename_i hge
          simp only [WP.spec_ok]
          refine ⟨hi, hagree, fun h => absurd ((lt_len_iff _ _).mpr h) hge⟩
      · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
    · rintro i ⟨hi, hagree, hstop⟩
      simp only [WP.spec_ok]
      have hiff : (i.val = a.val.length) ↔ dims a = dims b := by
        constructor
        · intro h
          apply List.ext_getElem (by simp [dims, Slice.length] at hl ⊢; exact hl)
          intro j h1 h2
          simp only [dims, List.getElem_map]
          have hj : j < i.val := by simp [dims] at h1; omega
          have := hagree j hj
          rw [getElem!_pos a.val j (by simp [dims] at h1; exact h1),
            getElem!_pos b.val j (by simp [dims] at h2; exact h2)] at this
          rw [this]
        · intro h
          by_contra hc
          have hlt : i.val < a.length := by
            have : a.length = a.val.length := rfl
            omega
          apply hstop hlt
          have hb : i.val < b.val.length := by
            have : b.length = b.val.length := rfl
            have : a.length = a.val.length := rfl
            omega
          rw [getElem!_pos a.val i.val (by have : a.length = a.val.length := rfl; omega),
            getElem!_pos b.val i.val hb]
          apply scalar_eq_of_val
          have := congrArg (fun L => L[i.val]?) h
          simpa [dims, List.getElem?_map, List.getElem?_eq_getElem hb,
            List.getElem?_eq_getElem (show i.val < a.val.length by
              have : a.length = a.val.length := rfl; omega)] using this
      have hiff' : i = Slice.len a ↔ dims a = dims b := by
        rw [usize_eq_iff, Slice.len_val]; exact hiff
      by_cases h : dims a = dims b
      · rw [decide_eq_true h]
        exact decide_eq_true (hiff'.mpr h)
      · rw [decide_eq_false h]
        exact decide_eq_false (fun e => h (hiff'.mp e))
  · rw [if_pos' ((len_bne_iff a b).mpr hl)]
    simp only [WP.spec_ok]
    symm
    apply decide_eq_false
    intro h
    apply hl
    have := congrArg List.length h
    simpa [dims, Slice.length] using this

/-- `select_shape(which, x, y)`: JAX's `select_n` shape rule. -/
@[step]
theorem select_shape_spec (which x y : Slice Std.Usize) :
    validate.kernel.select_shape which x y ⦃ o =>
      o.map vdims = selectShape (dims which) (dims x) (dims y) ⦄ := by
  unfold validate.kernel.select_shape selectShape
  step with same_dims_spec as ⟨b, hb⟩
  by_cases hxy : dims x = dims y
  · rw [hb, decide_eq_true hxy]
    simp only [↓reduceIte]
    step with core.slice.Slice.is_empty_spec as ⟨b1, hb1⟩
    by_cases hw : dims which = []
    · have : b1 = true := by rw [hb1]; simpa [dims] using hw
      rw [if_pos' this]
      step with copy_dims_spec as ⟨v, hv⟩
      rw [if_pos' ⟨hxy, Or.inl hw⟩]
      simp [vdims, hv]
    · rw [if_neg' (show ¬ b1 = true by rw [hb1]; simpa [dims] using hw)]
      step with same_dims_spec as ⟨b2, hb2⟩
      by_cases hwx : dims which = dims x
      · rw [hb2, decide_eq_true hwx]
        simp only [↓reduceIte]
        step with copy_dims_spec as ⟨v, hv⟩
        rw [if_pos' ⟨hxy, Or.inr hwx⟩]
        simp [vdims, hv]
      · rw [hb2, decide_eq_false hwx]
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
        rw [if_neg' (fun h => h.2.elim hw hwx)]
  · rw [hb, decide_eq_false hxy]
    simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
    rw [if_neg' (fun h => hxy h.1)]

/-- `clamp_shape`'s check of the upper bound, once the lower one holds. -/
theorem clamp_hi (hi x : Slice Std.Usize) (P : Prop) [Decidable P] (hP : P) :
    (do
      let b ← core.slice.Slice.is_empty hi
      if b = true then
        let v ← validate.kernel.copy_dims x
        ok (some v)
      else
        let b' ← validate.kernel.same_dims hi x
        if b' = true then
          let v ← validate.kernel.copy_dims x
          ok (some v)
        else ok none) ⦃ o => o.map vdims =
          if P ∧ (dims hi = [] ∨ dims hi = dims x) then some (dims x) else none ⦄ := by
  step with core.slice.Slice.is_empty_spec as ⟨b, hb⟩
  by_cases hh : dims hi = []
  · rw [if_pos' (show b = true by rw [hb]; simpa [dims] using hh)]
    step with copy_dims_spec as ⟨v, hv⟩
    rw [if_pos' ⟨hP, Or.inl hh⟩]
    simp [vdims, hv]
  · rw [if_neg' (show ¬ b = true by rw [hb]; simpa [dims] using hh)]
    step with same_dims_spec as ⟨b', hb'⟩
    by_cases hhx : dims hi = dims x
    · rw [hb', decide_eq_true hhx]
      simp only [↓reduceIte]
      step with copy_dims_spec as ⟨v, hv⟩
      rw [if_pos' ⟨hP, Or.inr hhx⟩]
      simp [vdims, hv]
    · rw [hb', decide_eq_false hhx]
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
      rw [if_neg' (fun h => h.2.elim hh hhx)]

/-- `clamp_shape(lo, x, hi)`: JAX's `clamp` shape rule. -/
@[step]
theorem clamp_shape_spec (lo x hi : Slice Std.Usize) :
    validate.kernel.clamp_shape lo x hi ⦃ o =>
      o.map vdims = clampShape (dims lo) (dims x) (dims hi) ⦄ := by
  unfold validate.kernel.clamp_shape clampShape
  step with core.slice.Slice.is_empty_spec as ⟨b, hb⟩
  by_cases hl : dims lo = []
  · rw [if_pos' (show b = true by rw [hb]; simpa [dims] using hl)]
    exact clamp_hi hi x (dims lo = [] ∨ dims lo = dims x) (Or.inl hl)
  · rw [if_neg' (show ¬ b = true by rw [hb]; simpa [dims] using hl)]
    step with same_dims_spec as ⟨b1, hb1⟩
    by_cases hlx : dims lo = dims x
    · rw [hb1, decide_eq_true hlx]
      simp only [↓reduceIte]
      exact clamp_hi hi x (dims lo = [] ∨ dims lo = dims x) (Or.inr hlx)
    · rw [hb1, decide_eq_false hlx]
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
      rw [if_neg' (fun h => h.1.elim hl hlx)]

/-! ## Axis masks -/

/-- The axes `axes` are fresh against `marked`: distinct, below `rank`, and unmarked. -/
def Fresh (rank : ℕ) (marked : List Bool) (axes : List ℕ) : Prop :=
  axes.Nodup ∧ ∀ a ∈ axes, a < rank ∧ marked[a]! = false

instance (rank : ℕ) (marked : List Bool) (axes : List ℕ) : Decidable (Fresh rank marked axes) := by
  unfold Fresh; infer_instance

/-- `marked` with `axes` marked too. -/
def marking (rank : ℕ) (marked : List Bool) (axes : List ℕ) : List Bool :=
  (List.range rank).map (fun j => marked[j]! || decide (j ∈ axes))

theorem marking_length (rank : ℕ) (marked : List Bool) (axes : List ℕ) :
    (marking rank marked axes).length = rank := by simp [marking]

theorem marking_get (rank : ℕ) (marked : List Bool) (axes : List ℕ) (j : ℕ) (h : j < rank) :
    (marking rank marked axes)[j]! = (marked[j]! || decide (j ∈ axes)) := by
  rw [getElem!_pos _ j (by rw [marking_length]; exact h)]
  simp [marking]

/-- `mark_axes`'s loop: while fresh, the axes before `s.2.2` are fresh and marked; once not, the
axes are not fresh. -/
def Marking (rank : ℕ) (marked : List Bool) (axes : Slice Std.Usize) :
    alloc.vec.Vec Bool × Bool × Std.Usize → Prop
  | (mask, fresh, i) => i.val ≤ axes.length ∧ mask.val.length = rank ∧
    (fresh = true → Fresh rank marked ((dims axes).take i.val) ∧
      mask.val = marking rank marked ((dims axes).take i.val)) ∧
    (fresh = false → ¬ Fresh rank marked (dims axes))

theorem not_fresh_of_prefix {rank : ℕ} {marked : List Bool} {axes : List ℕ} (i : ℕ)
    (h : ¬ Fresh rank marked ((axes.take i))) : ¬ Fresh rank marked axes := by
  intro hf
  apply h
  exact ⟨hf.1.sublist (List.take_sublist _ _),
    fun a ha => hf.2 a (List.mem_of_mem_take ha)⟩

/-- `mark_axes(rank, axes, marked)`: `axes` marked over `marked` where they are fresh. -/
@[step]
theorem mark_axes_spec (rank : Std.Usize) (axes : Slice Std.Usize) (marked : alloc.vec.Vec Bool)
    (hm : marked.val.length = rank.val) :
    validate.kernel.mark_axes rank axes marked ⦃ o => o.map (·.val) =
      if Fresh rank.val marked.val (dims axes)
      then some (marking rank.val marked.val (dims axes)) else none ⦄ := by
  unfold validate.kernel.mark_axes
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec Bool × Bool) =>
    (p.2 = true → Fresh rank.val marked.val (dims axes) ∧
      p.1.val = marking rank.val marked.val (dims axes)) ∧
    (p.2 = false → ¬ Fresh rank.val marked.val (dims axes)))
  · unfold validate.kernel.mark_axes_loop
    apply loop.spec_decr_nat
      (fun (s : alloc.vec.Vec Bool × Bool × Std.Usize) =>
        (if s.2.1 then 1 else 0) + (axes.length - s.2.2.val))
      (Marking rank.val marked.val axes)
    · rintro ⟨mask, fresh, i⟩ ⟨hi, hml, hf, hn⟩
      dsimp only at hi hml hf hn ⊢
      unfold validate.kernel.mark_axes_loop.body
      dsimp only
      cases fresh with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨fun h => by simp at h, fun _ => hn rfl⟩
      | true =>
        obtain ⟨hfr, hmv⟩ := hf rfl
        simp only [↓reduceIte]
        split
        · rename_i hlt
          have hlt' : i.val < axes.length := (lt_len_iff _ _).mp hlt
          step with Slice.index_usize_spec as ⟨ax, hax⟩
          have haxv : (dims axes)[i.val]'(by simp [dims, Slice.length] at hlt' ⊢; exact hlt') =
              ax.val := by simp [dims, hax]
          have htake : (dims axes).take (i.val + 1) = (dims axes).take i.val ++ [ax.val] := by
            rw [take_succ_of_lt _ _ (by simp [dims, Slice.length] at hlt' ⊢; exact hlt'), haxv]
          split
          · rename_i hrank
            have hrank' : ax.val < rank.val := by scalar_tac
            step with alloc.vec.Vec.index_usize_spec as ⟨b, hb⟩
            have hbv : b = (marked.val[ax.val]! || decide (ax.val ∈ (dims axes).take i.val)) := by
              rw [hb, ← marking_get rank.val marked.val _ ax.val hrank', ← hmv,
                getElem!_pos]
            split
            · rename_i hbt
              step with Usize.add_spec as ⟨i1, hi1⟩
              refine ⟨⟨by omega, hml, fun h => by simp at h, fun _ => ?_⟩,
                by simp; omega⟩
              apply not_fresh_of_prefix (i.val + 1)
              rw [htake]
              intro hf'
              rw [hbv] at hbt
              rcases Bool.or_eq_true_iff.mp hbt with h1 | h1
              · have := (hf'.2 ax.val (by simp)).2
                rw [h1] at this
                exact absurd this (by decide)
              · have hnd := hf'.1
                rw [List.nodup_append] at hnd
                exact hnd.2.2 _ (of_decide_eq_true h1) _ (by simp) rfl
            · rename_i hbf
              step with alloc.vec.Vec.index_mut_usize_spec as ⟨old, hold, hback⟩
              obtain ⟨_, back⟩ := old
              dsimp only at hback
              step with Usize.add_spec as ⟨i1, hi1⟩
              have hal : axes.length = axes.val.length := rfl
              have hbf' : b = false := by simpa using hbf
              rw [hbv] at hbf'
              have hmk : marked.val[ax.val]! = false := by
                simp only [Bool.or_eq_false_iff] at hbf'; exact hbf'.1
              have hnot : ax.val ∉ (dims axes).take i.val := by
                simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not] at hbf'; exact hbf'.2
              refine ⟨⟨by omega, ?_, fun _ => ⟨?_, ?_⟩, fun h => by simp at h⟩,
                by simp; omega⟩
              · rw [hback]; simp [hml]
              · rw [hi1, htake]
                refine ⟨List.nodup_append.mpr ⟨hfr.1, by simp, ?_⟩, ?_⟩
                · intro a ha b' hb' hab
                  simp at hb'
                  subst hb'
                  exact hnot (hab ▸ ha)
                · intro a ha
                  rcases List.mem_append.mp ha with h1 | h1
                  · exact hfr.2 a h1
                  · simp at h1; subst h1; exact ⟨hrank', hmk⟩
              · rw [hback, hi1, htake]
                apply List.ext_getElem
                · simp [hml, marking]
                · intro j h1 h2
                  simp only [alloc.vec.Vec.set_val_eq, List.getElem_set]
                  have hj : j < rank.val := by simp [hml] at h1; exact h1
                  have hm2 := congrArg (fun L => L[j]!) hmv
                  rw [getElem!_pos _ j (by rw [hml]; exact hj), marking_get _ _ _ j hj] at hm2
                  have hr : (marking rank.val marked.val ((dims axes).take i.val ++ [ax.val]))[j] =
                      (marked.val[j]! || decide (j ∈ (dims axes).take i.val ++ [ax.val])) := by
                    rw [← getElem!_pos, marking_get _ _ _ j hj]
                  rw [hr]
                  split
                  · rename_i hjx
                    subst hjx
                    simp
                  · rename_i hjx
                    rw [hm2]
                    simp [Ne.symm hjx]
          · rename_i hrank
            have hrank' : rank.val ≤ ax.val := by scalar_tac
            step with Usize.add_spec as ⟨i1, hi1⟩
            refine ⟨⟨by omega, hml, fun h => by simp at h, fun _ => ?_⟩,
              by simp; omega⟩
            apply not_fresh_of_prefix (i.val + 1)
            rw [htake]
            intro hf'
            have := (hf'.2 ax.val (by simp)).1
            omega
        · rename_i hge
          have hge' : axes.length ≤ i.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
          simp only [WP.spec_ok]
          have hall : (dims axes).take i.val = dims axes :=
            List.take_of_length_le (by simp [dims, Slice.length] at hge' ⊢; omega)
          rw [hall] at hfr hmv
          exact ⟨fun _ => ⟨hfr, hmv⟩, fun h => by simp at h⟩
    · refine ⟨by simp, hm, fun _ => ⟨?_, ?_⟩, fun h => by simp at h⟩
      · simp [Fresh]
      · apply List.ext_getElem
        · simp [hm, marking]
        · intro j h1 h2
          rw [← getElem!_pos marked.val j h1, ← getElem!_pos _ j h2,
            marking_get _ _ _ j (by rw [← hm]; exact h1)]
          simp
  · rintro ⟨mask, fresh⟩ ⟨hf, hn⟩
    dsimp only at hf hn
    show (if fresh = true then ok (some mask) else ok none) ⦃ _ ⦄
    by_cases h : fresh = true
    · rw [if_pos' h]
      simp only [WP.spec_ok, Option.map_some]
      rw [if_pos' (hf h).1, (hf h).2]
    · rw [if_neg' h]
      simp only [WP.spec_ok, Option.map_none]
      rw [if_neg' (hn (by simpa using h))]

/-! ## Masks from nothing, and the dimensions they leave -/

theorem fresh_none (n : ℕ) (axes : List ℕ) :
    Fresh n (List.replicate n false) axes ↔ AxesOk n axes := by
  unfold Fresh AxesOk
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨h1, fun a ha => (h2 a ha).1⟩
  · rintro ⟨h1, h2⟩
    refine ⟨h1, fun a ha => ⟨h2 a ha, ?_⟩⟩
    rw [getElem!_pos _ a (by simp; exact h2 a ha)]
    simp

theorem marking_none_get (n : ℕ) (axes : List ℕ) (j : ℕ) (h : j < n) :
    (marking n (List.replicate n false) axes)[j]! = decide (j ∈ axes) := by
  rw [marking_get _ _ _ j h, getElem!_pos _ j (by simp; exact h)]
  simp

/-- Marking two axis lists in turn is marking both. -/
theorem marking_marking (n : ℕ) (m : List Bool) (a b : List ℕ) :
    marking n (marking n m a) b = marking n m (a ++ b) := by
  apply List.ext_getElem (by simp [marking_length])
  intro j h1 _
  have hj : j < n := by simpa [marking_length] using h1
  rw [← getElem!_pos _ j h1, ← getElem!_pos _ j (by rw [marking_length]; exact hj),
    marking_get _ _ _ j hj, marking_get _ _ _ j hj, marking_get _ _ _ j hj]
  simp [Bool.or_assoc]

/-- Two axis lists fresh in turn are fresh together. -/
theorem fresh_append (n : ℕ) (m : List Bool) (a b : List ℕ) :
    (Fresh n m a ∧ Fresh n (marking n m a) b) ↔ Fresh n m (a ++ b) := by
  unfold Fresh
  constructor
  · rintro ⟨⟨ha1, ha2⟩, ⟨hb1, hb2⟩⟩
    refine ⟨List.nodup_append.mpr ⟨ha1, hb1, ?_⟩, ?_⟩
    · intro x hx y hy hxy
      subst hxy
      have := (hb2 x hy).2
      rw [marking_get _ _ _ x (hb2 x hy).1] at this
      simp [hx] at this
    · intro x hx
      rcases List.mem_append.mp hx with h | h
      · exact ha2 x h
      · have := (hb2 x h).2
        rw [marking_get _ _ _ x (hb2 x h).1] at this
        simp only [Bool.or_eq_false_iff] at this
        exact ⟨(hb2 x h).1, this.1⟩
  · rintro ⟨hn, hx⟩
    obtain ⟨ha1, hb1, hab⟩ := List.nodup_append.mp hn
    refine ⟨⟨ha1, fun x h => hx x (List.mem_append_left _ h)⟩, ⟨hb1, fun x h => ?_⟩⟩
    have hx' := hx x (List.mem_append_right _ h)
    refine ⟨hx'.1, ?_⟩
    rw [marking_get _ _ _ x hx'.1]
    simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]
    exact ⟨hx'.2, fun ha => hab x ha x h rfl⟩

/-- The dimensions of `xs` at the axes before `k` a mask leaves unmarked. -/
def kept (xs : List ℕ) (mask : List Bool) (k : ℕ) : List ℕ :=
  ((List.range k).filter (fun j => mask[j]! = false)).map (fun j => xs[j]!)

theorem kept_succ (xs : List ℕ) (mask : List Bool) (k : ℕ) :
    kept xs mask (k + 1) =
      kept xs mask k ++ (if mask[k]! = false then [xs[k]!] else []) := by
  unfold kept
  rw [List.range_succ, List.filter_append, List.map_append]
  congr 1
  by_cases h : mask[k]! = false
  · rw [if_pos' h, List.filter_cons_of_pos (p := fun j => decide (mask[j]! = false))
      (decide_eq_true h)]
    rfl
  · rw [if_neg' h, List.filter_cons_of_neg (p := fun j => decide (mask[j]! = false))
      (by simpa using h)]
    rfl

/-- With the mask of `axes` from nothing, the kept dimensions are those `dropAxes` keeps. -/
theorem kept_none (xs : List ℕ) (axes : List ℕ) :
    kept xs (marking xs.length (List.replicate xs.length false) axes) xs.length =
      dropAxes xs axes := by
  unfold kept dropAxes
  congr 1
  apply List.filter_congr
  intro j hj
  have hj' : j < xs.length := List.mem_range.mp hj
  rw [marking_none_get _ _ j hj']
  simp

/-- `unmarked_dims`'s loop: the unmarked dimensions before `s.2` kept. -/
def Unmarked (xs : Slice Std.Usize) (mask : Slice Bool) :
    alloc.vec.Vec Std.Usize × Std.Usize → Prop
  | (out, a) => a.val ≤ xs.length ∧ vdims out = kept (dims xs) mask.val a.val ∧
    out.val.length ≤ a.val

/-- `unmarked_dims(xs, mask)`: the dimensions the mask leaves unmarked, in order. -/
@[step]
theorem unmarked_dims_spec (xs : Slice Std.Usize) (mask : Slice Bool)
    (h : mask.length = xs.length) :
    validate.kernel.unmarked_dims xs mask ⦃ v => vdims v = kept (dims xs) mask.val xs.length ⦄ := by
  unfold validate.kernel.unmarked_dims validate.kernel.unmarked_dims_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => xs.length - s.2.val)
    (Unmarked xs mask)
  · rintro ⟨out, a⟩ ⟨ha, hout, hol⟩
    dsimp only at ha hout hol ⊢
    unfold validate.kernel.unmarked_dims_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : a.val < xs.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨b, hb⟩
      have hbv : b = mask.val[a.val]! := by rw [hb, getElem!_pos]
      have hxa : (dims xs)[a.val]! = (xs.val[a.val]!).val := by
        rw [getElem!_pos _ a.val (by simp [dims, Slice.length] at hlt' ⊢; exact hlt'),
          getElem!_pos _ a.val (by simpa [Slice.length] using hlt')]
        simp [dims]
      apply WP.spec_bind (Pₘ := fun (o : alloc.vec.Vec Std.Usize) =>
        vdims o = vdims out ++ (if mask.val[a.val]! = false then [(dims xs)[a.val]!] else []) ∧
        o.val.length ≤ out.val.length + 1)
      · split
        · rename_i hbt
          simp only [WP.spec_ok]
          have : mask.val[a.val]! = true := by rw [← hbv]; exact hbt
          simp [this]
        · rename_i hbf
          step with Slice.index_usize_spec as ⟨x, hx⟩
          have hpush : out.val.length < Usize.max := by
            have h1 : xs.val.length ≤ Usize.max := xs.property
            have h2 : xs.length = xs.val.length := rfl
            omega
          step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
          have : mask.val[a.val]! = false := by rw [← hbv]; simpa using hbf
          refine ⟨?_, by rw [hout1]; simp⟩
          rw [if_pos' this, hxa, getElem!_pos _ a.val hlt']
          simp [vdims, hout1, hx]
      · rintro o ⟨ho1, ho2⟩
        step with Usize.add_spec as ⟨a1, ha1⟩
        refine ⟨⟨by omega, ?_, by omega⟩, by omega⟩
        rw [ho1, hout, ha1, kept_succ]
    · rename_i hge
      have hge' : xs.length ≤ a.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hout, show a.val = xs.length by omega]
  · exact ⟨by simp, by simp [vdims, kept], by simp⟩

theorem dims_length (s : Slice Std.Usize) : (dims s).length = s.length := by
  simp [dims, Slice.length]

/-- `reduce_shape(xs, axes)`: JAX's reduction shape rule. -/
@[step]
theorem reduce_shape_spec (xs axes : Slice Std.Usize) :
    validate.kernel.reduce_shape xs axes ⦃ o =>
      o.map vdims = reduceShape (dims xs) (dims axes) ⦄ := by
  unfold validate.kernel.reduce_shape reduceShape
  dsimp only
  apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
  rintro v ⟨hv, hvl⟩
  apply WP.spec_bind (mark_axes_spec _ _ _ (by rw [hv]; simp))
  intro o ho
  rw [hv, Slice.len_val] at ho
  have hn : xs.val.length = (dims xs).length := by simp [dims]
  by_cases hf : AxesOk (dims xs).length (dims axes)
  · have hf' : Fresh (Slice.length xs) (List.replicate (Slice.length xs) false) (dims axes) := by
      rw [fresh_none]; rw [dims_length] at hf; exact hf
    rw [if_pos' hf] 
    rw [if_pos' hf'] at ho
    cases o with
    | none => simp at ho
    | some mask =>
      simp only [Option.map_some, Option.some.injEq] at ho
      step with unmarked_dims_spec as ⟨w, hw⟩
      · simp [alloc.vec.Vec.deref, Slice.from_val, Slice.length, ho, marking_length]
      simp only [Option.map_some, Option.some.injEq]
      rw [hw]
      have hm : (alloc.vec.Vec.deref mask).val = mask.val := Slice.from_val _ _
      rw [hm, ho, ← dims_length, kept_none]
  · have hf' : ¬ Fresh (Slice.length xs) (List.replicate (Slice.length xs) false) (dims axes) := by
      rw [fresh_none]; rw [dims_length] at hf; exact hf
    rw [if_neg' hf]
    rw [if_neg' hf'] at ho
    cases o with
    | none => simp
    | some _ => simp at ho

/-! ## Gathering, and the shape rules built on it -/

/-- A gathering loop: the dimensions of `d` at the axes before `s.2` pushed. -/
def Gathered (d axes : Slice Std.Usize) : alloc.vec.Vec Std.Usize × Std.Usize → Prop
  | (out, i) => i.val ≤ axes.length ∧
    vdims out = ((dims axes).take i.val).map (fun k => (dims d)[k]!) ∧ out.val.length = i.val

theorem dims_get (s : Slice Std.Usize) (i : ℕ) (h : i < s.length) :
    (dims s)[i]! = (s.val[i]'(by simpa [Slice.length] using h)).val := by
  rw [getElem!_pos _ i (by rw [dims_length]; exact h)]
  simp [dims]

theorem gather_step (d axes : Slice Std.Usize) (i : ℕ) (hi : i < axes.length) (out : List ℕ)
    (hout : out = ((dims axes).take i).map (fun k => (dims d)[k]!)) (x : ℕ)
    (hx : x = (dims d)[(dims axes)[i]!]!) :
    out ++ [x] = ((dims axes).take (i + 1)).map (fun k => (dims d)[k]!) := by
  rw [take_succ_of_lt _ _ (by rw [dims_length]; exact hi), List.map_append, ← hout, hx,
    getElem!_pos _ i (by rw [dims_length]; exact hi)]
  rfl

/-- `dims_at(d, axes)`: `d` at each axis (each below `d.len()`). -/
@[step]
theorem dims_at_spec (d axes : Slice Std.Usize) (h : ∀ a ∈ dims axes, a < d.length) :
    validate.kernel.dims_at d axes ⦃ v => vdims v = (dims axes).map (fun k => (dims d)[k]!) ∧
      v.val.length = axes.length ⦄ := by
  unfold validate.kernel.dims_at validate.kernel.dims_at_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => axes.length - s.2.val)
    (Gathered d axes)
  · rintro ⟨out, i⟩ ⟨hi, hout, hol⟩
    dsimp only at hi hout hol ⊢
    unfold validate.kernel.dims_at_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < axes.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hav : (dims axes)[i.val]! = a.val := by rw [dims_get _ _ hlt', ha]
      have had : a.val < d.length := by
        rw [← hav]
        exact h _ (by
          rw [getElem!_pos _ _ (by rw [dims_length]; exact hlt')]; exact List.getElem_mem _)
      step with Slice.index_usize_spec as ⟨x, hx⟩
      have hpush : out.val.length < Usize.max := by
        have h1 : axes.val.length ≤ Usize.max := axes.property
        have h2 : axes.length = axes.val.length := rfl
        omega
      step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · simp only [vdims, hout1, hi1, List.map_append, List.map_cons, List.map_nil]
        apply gather_step d axes i.val hlt' _ hout
        rw [hav, dims_get _ _ had, hx]
      · rw [hout1]; simp [hol, hi1]
    · rename_i hge
      have hge' : axes.length ≤ i.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      refine ⟨?_, by omega⟩
      rw [hout, List.take_of_length_le (by rw [dims_length]; omega)]
  · exact ⟨by simp, by simp [vdims], by simp⟩

/-- `transpose_shape(xs, perm)`: JAX's transpose shape rule. -/
@[step]
theorem transpose_shape_spec (xs perm : Slice Std.Usize) :
    validate.kernel.transpose_shape xs perm ⦃ o =>
      o.map vdims = transposeShape (dims xs) (dims perm) ⦄ := by
  unfold validate.kernel.transpose_shape transposeShape
  dsimp only
  by_cases hl : perm.length = xs.length
  · rw [if_neg' (fun e => (len_bne_iff perm xs).mp e hl)]
    apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
    rintro v ⟨hv, hvl⟩
    apply WP.spec_bind (mark_axes_spec _ _ _ (by rw [hv]; simp))
    intro o ho
    rw [hv, Slice.len_val] at ho
    by_cases hf : AxesOk (dims xs).length (dims perm)
    · have hf' : Fresh (Slice.length xs) (List.replicate (Slice.length xs) false) (dims perm) := by
        rw [fresh_none]; rw [dims_length] at hf; exact hf
      rw [if_pos' hf'] at ho
      rw [if_pos' ⟨by rw [dims_length, dims_length]; exact hl, hf⟩]
      cases o with
      | none => simp at ho
      | some _ =>
        simp only
        apply WP.spec_bind (Pₘ := fun (out : alloc.vec.Vec Std.Usize) =>
          vdims out = (dims perm).map (fun k => (dims xs)[k]!))
        · unfold validate.kernel.transpose_shape_loop
          apply loop.spec_decr_nat
            (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => perm.length - s.2.val)
            (Gathered xs perm)
          · rintro ⟨out, i⟩ ⟨hi, hout, hol⟩
            dsimp only at hi hout hol ⊢
            unfold validate.kernel.transpose_shape_loop.body
            dsimp only
            split
            · rename_i hlt
              have hlt' : i.val < perm.length := (lt_len_iff _ _).mp hlt
              step with Slice.index_usize_spec as ⟨a, ha⟩
              have hav : (dims perm)[i.val]! = a.val := by rw [dims_get _ _ hlt', ha]
              have had : a.val < xs.length := by
                rw [← hav, ← dims_length]
                exact hf.2 _ (by
                  rw [getElem!_pos _ _ (by rw [dims_length]; exact hlt')]
                  exact List.getElem_mem _)
              step with Slice.index_usize_spec as ⟨x, hx⟩
              have hpush : out.val.length < Usize.max := by
                have h1 : perm.val.length ≤ Usize.max := perm.property
                have h2 : perm.length = perm.val.length := rfl
                omega
              step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
              step with Usize.add_spec as ⟨i1, hi1⟩
              refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
              · simp only [vdims, hout1, hi1, List.map_append, List.map_cons, List.map_nil]
                apply gather_step xs perm i.val hlt' _ hout
                rw [hav, dims_get _ _ had, hx]
              · rw [hout1]; simp [hol, hi1]
            · rename_i hge
              have hge' : perm.length ≤ i.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
              simp only [WP.spec_ok]
              rw [hout, List.take_of_length_le (by rw [dims_length]; omega)]
          · exact ⟨by simp, by simp [vdims], by simp⟩
        · intro out hout
          simp only [WP.spec_ok, Option.map_some, hout]
    · have hf' :
          ¬ Fresh (Slice.length xs) (List.replicate (Slice.length xs) false) (dims perm) := by
        rw [fresh_none]; rw [dims_length] at hf; exact hf
      rw [if_neg' hf'] at ho
      rw [if_neg' (fun h => hf h.2)]
      cases o with
      | none => simp
      | some _ => simp at ho
  · rw [if_pos' ((len_bne_iff _ _).mpr hl)]
    rw [if_neg' (fun h => hl (by rw [← dims_length, ← dims_length]; exact h.1))]
    simp

/-! ## Scans: unit axes, fitting a target, a zero dimension -/

/-- A scan that stops at its first failure: every index before `i` passes. -/
def Passing (len : ℕ) (pass : ℕ → Prop) (i : Std.Usize) : Prop :=
  i.val ≤ len ∧ ∀ j < i.val, pass j

/-- `all_unit(xs, axes)`: whether every axis (each below `xs.len()`) has size one. -/
@[step]
theorem all_unit_spec (xs axes : Slice Std.Usize) (h : ∀ a ∈ dims axes, a < xs.length) :
    validate.kernel.all_unit xs axes ⦃ b => b = decide (∀ a ∈ dims axes, (dims xs)[a]! = 1) ⦄ := by
  unfold validate.kernel.all_unit
  apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => i.val ≤ axes.length ∧
    (∀ j < i.val, (dims xs)[(dims axes)[j]!]! = 1) ∧
    (i.val < axes.length → (dims xs)[(dims axes)[i.val]!]! ≠ 1))
  · unfold validate.kernel.all_unit_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => axes.length - i.val)
      (Passing axes.length (fun j => (dims xs)[(dims axes)[j]!]! = 1))
    · rintro i ⟨hi, hp⟩
      unfold validate.kernel.all_unit_loop.body
      dsimp only
      split
      · rename_i hlt
        have hlt' : i.val < axes.length := (lt_len_iff _ _).mp hlt
        step with Slice.index_usize_spec as ⟨a, ha⟩
        have hav : (dims axes)[i.val]! = a.val := by rw [dims_get _ _ hlt', ha]
        have hax : a.val < xs.length := by
          rw [← hav]
          exact h _ (by
            rw [getElem!_pos _ _ (by rw [dims_length]; exact hlt')]; exact List.getElem_mem _)
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxv : (dims xs)[(dims axes)[i.val]!]! = x.val := by rw [hav, dims_get _ _ hax, hx]
        split
        · rename_i h1
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
          by_cases hji : j = i.val
          · rw [hji]
            show (dims xs)[(dims axes)[i.val]!]! = 1
            rw [hxv]; simpa using usize_eq_iff.mp h1
          · exact hp j (by omega)
        · rename_i h1
          simp only [WP.spec_ok]
          refine ⟨hi, hp, fun _ => ?_⟩
          rw [hxv]
          intro e
          exact h1 (usize_eq_iff.mpr (by simpa using e))
      · rename_i hge
        simp only [WP.spec_ok]
        exact ⟨hi, hp, fun h' => absurd ((lt_len_iff _ _).mpr h') hge⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro i ⟨hi, hp, hstop⟩
    simp only [WP.spec_ok]
    have hiff : i.val = axes.length ↔ ∀ a ∈ dims axes, (dims xs)[a]! = 1 := by
      constructor
      · intro he a ha
        obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem ha
        rw [dims_length] at hj
        have := hp j (by omega)
        rwa [getElem!_pos _ j (by rw [dims_length]; exact hj)] at this
      · intro hall
        by_contra hne
        apply hstop (by omega)
        apply hall
        rw [getElem!_pos _ _ (by rw [dims_length]; omega)]
        exact List.getElem_mem _
    by_cases hall : ∀ a ∈ dims axes, (dims xs)[a]! = 1
    · rw [decide_eq_true hall]
      exact decide_eq_true ((eq_len_iff _ _).mpr (hiff.mpr hall))
    · rw [decide_eq_false hall]
      exact decide_eq_false (fun e => hall (hiff.mp ((eq_len_iff _ _).mp e)))

/-- `squeeze_shape(xs, axes)`: JAX's squeeze shape rule. -/
@[step]
theorem squeeze_shape_spec (xs axes : Slice Std.Usize) :
    validate.kernel.squeeze_shape xs axes ⦃ o =>
      o.map vdims = squeezeShape (dims xs) (dims axes) ⦄ := by
  unfold validate.kernel.squeeze_shape squeezeShape
  dsimp only
  apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
  rintro v ⟨hv, hvl⟩
  apply WP.spec_bind (mark_axes_spec _ _ _ (by rw [hv]; simp))
  intro o ho
  rw [hv, Slice.len_val] at ho
  by_cases hf : AxesOk (dims xs).length (dims axes)
  · have hf' : Fresh (Slice.length xs) (List.replicate (Slice.length xs) false) (dims axes) := by
      rw [fresh_none]; rw [dims_length] at hf; exact hf
    rw [if_pos' hf'] at ho
    cases o with
    | none => simp at ho
    | some mask =>
      simp only [Option.map_some, Option.some.injEq] at ho
      simp only
      step with all_unit_spec as ⟨b, hb⟩
      · intro a ha; rw [← dims_length]; exact hf.2 a ha
      by_cases hu : ∀ a ∈ dims axes, (dims xs)[a]! = 1
      · rw [hb, decide_eq_true hu]
        simp only [↓reduceIte]
        step with unmarked_dims_spec as ⟨w, hw⟩
        · simp [alloc.vec.Vec.deref, Slice.from_val, Slice.length, ho, marking_length]
        rw [if_pos' ⟨hf, hu⟩]
        simp only [Option.map_some, Option.some.injEq]
        rw [hw]
        have hm : (alloc.vec.Vec.deref mask).val = mask.val := Slice.from_val _ _
        rw [hm, ho, ← dims_length, kept_none]
      · rw [hb, decide_eq_false hu]
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
        rw [if_neg' (fun h => hu h.2)]
  · have hf' : ¬ Fresh (Slice.length xs) (List.replicate (Slice.length xs) false) (dims axes) := by
      rw [fresh_none]; rw [dims_length] at hf; exact hf
    rw [if_neg' hf'] at ho
    rw [if_neg' (fun h => hf h.1)]
    cases o with
    | none => simp
    | some _ => simp at ho

/-- Operand dimension `i` is `1` or the target dimension it maps to. -/
def Fits (xs target dims : List ℕ) (i : ℕ) : Prop := xs[i]! = 1 ∨ xs[i]! = target[dims[i]!]!

instance (xs target dims : List ℕ) : DecidablePred (Fits xs target dims) := fun _ => by
  unfold Fits; infer_instance

/-- `fits_target(xs, target, dims)`: whether each operand dimension is `1` or its target's (each
of `dims` below `target.len()`, one a dimension of `xs`). -/
@[step]
theorem fits_target_spec (xs target dims' : Slice Std.Usize) (hl : dims'.length = xs.length)
    (h : ∀ a ∈ dims dims', a < target.length) :
    validate.kernel.fits_target xs target dims' ⦃ b =>
      b = decide (∀ i < xs.length, Fits (dims xs) (dims target) (dims dims') i) ⦄ := by
  unfold validate.kernel.fits_target
  apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => i.val ≤ xs.length ∧
    (∀ j < i.val, Fits (dims xs) (dims target) (dims dims') j) ∧
    (i.val < xs.length → ¬ Fits (dims xs) (dims target) (dims dims') i.val))
  · unfold validate.kernel.fits_target_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => xs.length - i.val)
      (Passing xs.length (Fits (dims xs) (dims target) (dims dims')))
    · rintro i ⟨hi, hp⟩
      unfold validate.kernel.fits_target_loop.body
      dsimp only
      split
      · rename_i hlt
        have hlt' : i.val < xs.length := (lt_len_iff _ _).mp hlt
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxv : (dims xs)[i.val]! = x.val := by rw [dims_get _ _ hlt', hx]
        split
        · rename_i h1
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
          by_cases hji : j = i.val
          · rw [hji]; left; rw [hxv]; simpa using usize_eq_iff.mp h1
          · exact hp j (by omega)
        · rename_i h1
          have hld : i.val < dims'.length := by omega
          step with Slice.index_usize_spec as ⟨d, hd⟩
          have hdv : (dims dims')[i.val]! = d.val := by rw [dims_get _ _ hld, hd]
          have hdt : d.val < target.length := by
            rw [← hdv]
            exact h _ (by
              rw [getElem!_pos _ _ (by rw [dims_length]; exact hld)]; exact List.getElem_mem _)
          step with Slice.index_usize_spec as ⟨t, ht⟩
          have htv : (dims target)[(dims dims')[i.val]!]! = t.val := by
            rw [hdv, dims_get _ _ hdt, ht]
          split
          · rename_i h2
            step with Usize.add_spec as ⟨i1, hi1⟩
            refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
            by_cases hji : j = i.val
            · rw [hji]; right; rw [hxv, htv]; exact usize_eq_iff.mp h2
            · exact hp j (by omega)
          · rename_i h2
            simp only [WP.spec_ok]
            refine ⟨hi, hp, fun _ hf => ?_⟩
            rcases hf with hf | hf
            · rw [hxv] at hf; exact h1 (usize_eq_iff.mpr (by simpa using hf))
            · rw [hxv, htv] at hf; exact h2 (usize_eq_iff.mpr hf)
      · rename_i hge
        simp only [WP.spec_ok]
        exact ⟨hi, hp, fun h' => absurd ((lt_len_iff _ _).mpr h') hge⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro i ⟨hi, hp, hstop⟩
    simp only [WP.spec_ok]
    have hiff :
        i.val = xs.length ↔ ∀ j < xs.length, Fits (dims xs) (dims target) (dims dims') j := by
      constructor
      · intro he j hj; exact hp j (by omega)
      · intro hall; by_contra hne; exact hstop (by omega) (hall _ (by omega))
    by_cases hall : ∀ j < xs.length, Fits (dims xs) (dims target) (dims dims') j
    · rw [decide_eq_true hall]
      exact decide_eq_true ((eq_len_iff _ _).mpr (hiff.mpr hall))
    · rw [decide_eq_false hall]
      exact decide_eq_false (fun e => hall (hiff.mp ((eq_len_iff _ _).mp e)))

/-- `broadcast_in_dim_shape(xs, target, dims)`: JAX's `broadcast_in_dim` shape rule. -/
@[step]
theorem broadcast_in_dim_shape_spec (xs target dims' : Slice Std.Usize) :
    validate.kernel.broadcast_in_dim_shape xs target dims' ⦃ o =>
      o.map vdims = broadcastInDimShape (dims xs) (dims target) (dims dims') ⦄ := by
  unfold validate.kernel.broadcast_in_dim_shape broadcastInDimShape
  dsimp only
  by_cases hl : dims'.length = xs.length
  · rw [if_neg' (fun e => (len_bne_iff dims' xs).mp e hl)]
    apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
    rintro v ⟨hv, hvl⟩
    apply WP.spec_bind (mark_axes_spec _ _ _ (by rw [hv]; simp))
    intro o ho
    rw [hv, Slice.len_val] at ho
    by_cases hf : AxesOk (dims target).length (dims dims')
    · have hf' : Fresh (Slice.length target) (List.replicate (Slice.length target) false)
          (dims dims') := by
        rw [fresh_none]; rw [dims_length] at hf; exact hf
      rw [if_pos' hf'] at ho
      cases o with
      | none => simp at ho
      | some _ =>
        simp only
        step with fits_target_spec as ⟨b, hb⟩
        · intro a ha; rw [← dims_length]; exact hf.2 a ha
        have hfits : (∀ i < xs.length, Fits (dims xs) (dims target) (dims dims') i) ↔
            ∀ i < (dims xs).length,
              (dims xs)[i]! = 1 ∨ (dims xs)[i]! = (dims target)[(dims dims')[i]!]! := by
          rw [dims_length]; rfl
        by_cases hall : ∀ i < xs.length, Fits (dims xs) (dims target) (dims dims') i
        · rw [hb, decide_eq_true hall]
          simp only [↓reduceIte]
          step with copy_dims_spec as ⟨w, hw⟩
          rw [if_pos' ⟨by rw [dims_length, dims_length]; exact hl, hf, hfits.mp hall⟩]
          simp [vdims, hw]
        · rw [hb, decide_eq_false hall]
          simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
          rw [if_neg' (fun h => hall (hfits.mpr h.2.2))]
    · have hf' : ¬ Fresh (Slice.length target) (List.replicate (Slice.length target) false)
          (dims dims') := by
        rw [fresh_none]; rw [dims_length] at hf; exact hf
      rw [if_neg' hf'] at ho
      rw [if_neg' (fun h => hf h.2.1)]
      cases o with
      | none => simp
      | some _ => simp at ho
  · rw [if_pos' ((len_bne_iff _ _).mpr hl)]
    rw [if_neg' (fun h => hl (by rw [← dims_length, ← dims_length]; exact h.1))]
    simp

/-! ## Element counts and reshaping -/

/-- `has_zero(xs)`: whether some dimension is zero. -/
@[step]
theorem has_zero_spec (xs : Slice Std.Usize) :
    validate.kernel.has_zero xs ⦃ b => b = decide (0 ∈ dims xs) ⦄ := by
  unfold validate.kernel.has_zero
  apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => i.val ≤ xs.length ∧
    (∀ j < i.val, (dims xs)[j]! ≠ 0) ∧ (i.val < xs.length → (dims xs)[i.val]! = 0))
  · unfold validate.kernel.has_zero_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => xs.length - i.val)
      (Passing xs.length (fun j => (dims xs)[j]! ≠ 0))
    · rintro i ⟨hi, hp⟩
      unfold validate.kernel.has_zero_loop.body
      dsimp only
      split
      · rename_i hlt
        have hlt' : i.val < xs.length := (lt_len_iff _ _).mp hlt
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxv : (dims xs)[i.val]! = x.val := by rw [dims_get _ _ hlt', hx]
        split
        · rename_i h1
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
          by_cases hji : j = i.val
          · rw [hji]
            show (dims xs)[i.val]! ≠ 0
            rw [hxv]
            intro e
            exact bne_iff_ne.mp h1 (usize_eq_iff.mpr (by simpa using e))
          · exact hp j (by omega)
        · rename_i h1
          simp only [WP.spec_ok]
          refine ⟨hi, hp, fun _ => ?_⟩
          rw [hxv]
          by_contra hne
          exact h1 (bne_iff_ne.mpr (fun e => hne (by rw [e]; rfl)))
      · rename_i hge
        simp only [WP.spec_ok]
        exact ⟨hi, hp, fun h' => absurd ((lt_len_iff _ _).mpr h') hge⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro i ⟨hi, hp, hstop⟩
    simp only [WP.spec_ok]
    have hiff : i.val < xs.length ↔ 0 ∈ dims xs := by
      constructor
      · intro hlt
        have := hstop hlt
        rw [getElem!_pos _ _ (by rw [dims_length]; exact hlt)] at this
        rw [← this]; exact List.getElem_mem _
      · intro hmem
        by_contra hge
        obtain ⟨j, hj, hj0⟩ := List.getElem_of_mem hmem
        rw [dims_length] at hj
        have := hp j (by omega)
        rw [getElem!_pos _ _ (by rw [dims_length]; exact hj)] at this
        exact this hj0
    by_cases hz : 0 ∈ dims xs
    · rw [decide_eq_true hz]
      exact decide_eq_true ((lt_len_iff _ _).mpr (hiff.mpr hz))
    · rw [decide_eq_false hz]
      exact decide_eq_false (fun e => hz (hiff.mp ((lt_len_iff _ _).mp e)))

theorem u128_max_val : U128.max = 2 ^ 128 - 1 := by
  rw [U128.max_eq]; norm_num

/-- `element_count`'s product loop: the product of the dimensions before `s.2`, where it fits. -/
def Counted (xs : Slice Std.Usize) : Option Std.U128 × Std.Usize → Prop
  | (prod, i) => i.val ≤ xs.length ∧
    prod.map (·.val) = if ((dims xs).take i.val).prod < 2 ^ 128
      then some ((dims xs).take i.val).prod else none

/-- `element_count(xs)`: the element count, where it is below `2^128`. -/
@[step]
theorem element_count_spec (xs : Slice Std.Usize) :
    validate.kernel.element_count xs ⦃ o => o.map (·.val) =
      if (dims xs).prod < 2 ^ 128 then some (dims xs).prod else none ⦄ := by
  unfold validate.kernel.element_count
  step with has_zero_spec as ⟨z, hz⟩
  by_cases h0 : 0 ∈ dims xs
  · rw [hz, decide_eq_true h0]
    simp only [↓reduceIte, WP.spec_ok, Option.map_some]
    rw [List.prod_eq_zero h0]
    simp
  rw [hz, decide_eq_false h0]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hpos : ∀ x ∈ dims xs, 0 < x := fun x hx => Nat.pos_of_ne_zero (fun e => h0 (e ▸ hx))
  unfold validate.kernel.element_count_loop
  apply loop.spec_decr_nat (fun (s : Option Std.U128 × Std.Usize) => xs.length - s.2.val)
    (Counted xs)
  · rintro ⟨prod, i⟩ ⟨hi, hp⟩
    dsimp only at hi hp ⊢
    unfold validate.kernel.element_count_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < xs.length := (lt_len_iff _ _).mp hlt
      have htake : ((dims xs).take (i.val + 1)).prod = ((dims xs).take i.val).prod *
          (dims xs)[i.val]! := by
        rw [take_succ_of_lt _ _ (by rw [dims_length]; exact hlt'), List.prod_append,
          List.prod_singleton, getElem!_pos _ _ (by rw [dims_length]; exact hlt')]
      have hxpos : 0 < (dims xs)[i.val]! := by
        rw [getElem!_pos _ _ (by rw [dims_length]; exact hlt')]
        exact hpos _ (List.getElem_mem _)
      apply WP.spec_bind (Pₘ := fun (q : Option Std.U128) => q.map (·.val) =
        if ((dims xs).take (i.val + 1)).prod < 2 ^ 128
        then some ((dims xs).take (i.val + 1)).prod else none)
      · cases prod with
        | none =>
          simp only [WP.spec_ok, Option.map_none]
          have hge : 2 ^ 128 ≤ ((dims xs).take i.val).prod := by
            by_contra hc; rw [if_pos' (by omega)] at hp; simp at hp
          rw [if_neg' (by
            rw [htake]; exact not_lt.mpr (le_trans hge (Nat.le_mul_of_pos_right _ hxpos)))]
        | some pv =>
          have hpv : pv.val = ((dims xs).take i.val).prod := by
            by_cases hc : ((dims xs).take i.val).prod < 2 ^ 128
            · rw [if_pos' hc] at hp; simpa using hp
            · rw [if_neg' hc] at hp; simp at hp
          simp only
          step with Slice.index_usize_spec as ⟨x, hx⟩
          have hxv : (dims xs)[i.val]! = x.val := by rw [dims_get _ _ hlt', hx]
          simp only [lift, bind_ok, WP.spec_ok]
          have hcast : (UScalar.cast .U128 x).val = x.val := by
            rw [UScalar.cast_val_eq]
            apply Nat.mod_eq_of_lt
            have := x.hBounds
            have h64 : x.val < 2 ^ 64 := by
              have := Usize.bounds_eq; rcases Usize.bounds_eq with h | h <;> scalar_tac
            calc x.val < 2 ^ 64 := h64
              _ ≤ 2 ^ UScalarTy.U128.numBits := by simp
          have hm := U128.checked_mul_bv_spec pv (UScalar.cast .U128 x)
          rw [htake, ← hpv, hxv, ← hcast]
          cases hq : U128.checked_mul pv (UScalar.cast .U128 x) with
          | none =>
            rw [hq] at hm
            simp only [Option.map_none]
            rw [if_neg' (by rw [u128_max_val] at hm; omega)]
          | some q =>
            rw [hq] at hm
            obtain ⟨hle, hqv, -⟩ := hm
            simp only [Option.map_some]
            rw [if_pos' (by rw [u128_max_val] at hle; omega), hqv]
      · intro q hq
        step with Usize.add_spec as ⟨i1, hi1⟩
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hi1]; exact hq
    · rename_i hge
      have hge' : xs.length ≤ i.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hp, List.take_of_length_le (by rw [dims_length]; omega)]
  · refine ⟨by simp, ?_⟩
    simp

/-- `reshape_shape(xs, dims, perm)`: JAX's reshape shape rule, where both element counts are below
`2^128` (every array memory can hold). -/
@[step]
theorem reshape_shape_spec (xs ds perm : Slice Std.Usize) :
    validate.kernel.reshape_shape xs ds perm ⦃ o => o.map vdims =
      if (dims xs).prod < 2 ^ 128 ∧ (dims ds).prod < 2 ^ 128
      then reshapeShape (dims xs) (dims ds) (dims perm) else none ⦄ := by
  unfold validate.kernel.reshape_shape reshapeShape
  step with core.slice.Slice.is_empty_spec as ⟨b, hb⟩
  apply WP.spec_bind (Pₘ := fun (permuted : Bool) => permuted = decide (dims perm = [] ∨
    ((dims perm).length = (dims xs).length ∧ AxesOk (dims xs).length (dims perm))))
  · by_cases hp : dims perm = []
    · rw [if_pos' (show b = true by rw [hb]; simpa [dims] using hp)]
      simp only [WP.spec_ok]
      exact (decide_eq_true (Or.inl hp)).symm
    · rw [if_neg' (show ¬ b = true by rw [hb]; simpa [dims] using hp)]
      step with transpose_shape_spec as ⟨o, ho⟩
      unfold transposeShape at ho
      by_cases hq : (dims perm).length = (dims xs).length ∧ AxesOk (dims xs).length (dims perm)
      · rw [if_pos' hq] at ho
        cases o with
        | none => simp at ho
        | some _ => exact (decide_eq_true (Or.inr hq)).symm
      · rw [if_neg' hq] at ho
        cases o with
        | none => exact (decide_eq_false (fun h => h.elim hp hq)).symm
        | some _ => simp at ho
  · intro permuted hperm
    step with element_count_spec as ⟨ca, hca⟩
    step with element_count_spec as ⟨cb, hcb⟩
    by_cases hx : (dims xs).prod < 2 ^ 128
    · rw [if_pos' hx] at hca
      by_cases hd : (dims ds).prod < 2 ^ 128
      · rw [if_pos' hd] at hcb
        rw [if_pos' ⟨hx, hd⟩]
        cases ca with
        | none => simp at hca
        | some a =>
          cases cb with
          | none => simp at hcb
          | some c =>
            simp only [Option.map_some, Option.some.injEq] at hca hcb
            simp only
            by_cases hc : dims perm = [] ∨
                ((dims perm).length = (dims xs).length ∧ AxesOk (dims xs).length (dims perm))
            · rw [hperm, decide_eq_true hc]
              simp only [↓reduceIte]
              by_cases heq : (dims xs).prod = (dims ds).prod
              · rw [if_pos' (show a = c from scalar_eq_of_val (by rw [hca, hcb]; exact heq))]
                step with copy_dims_spec as ⟨w, hw⟩
                rw [if_pos' ⟨hc, heq⟩]
                simp [vdims, hw]
              · rw [if_neg' (fun e => heq (by rw [← hca, ← hcb, e]))]
                simp only [WP.spec_ok, Option.map_none]
                rw [if_neg' (fun h => heq h.2)]
            · rw [hperm, decide_eq_false hc]
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
              rw [if_neg' (fun h => hc h.1)]
      · rw [if_neg' hd] at hcb
        rw [if_neg' (fun h => hd h.2)]
        cases ca with
        | none => simp
        | some _ =>
          cases cb with
          | none => simp
          | some _ => simp at hcb
    · rw [if_neg' hx] at hca
      rw [if_neg' (fun h => hx h.1)]
      cases ca with
      | none => simp
      | some _ => simp at hca

/-! ## Products -/

/-- Marking two axis lists in turn from nothing: the mask of both, where they are distinct and in
range together. -/
theorem mark_twice (n : ℕ) (a b : List ℕ) (m₁ : Option (List Bool))
    (h₁ : m₁ = if Fresh n (List.replicate n false) a
      then some (marking n (List.replicate n false) a) else none)
    (m₂ : List Bool → Option (List Bool))
    (h₂ : ∀ m, m.length = n → m₂ m = if Fresh n m b then some (marking n m b) else none) :
    m₁.bind m₂ = if AxesOk n (a ++ b)
      then some (marking n (List.replicate n false) (a ++ b)) else none := by
  have hiff : AxesOk n (a ++ b) ↔
      Fresh n (List.replicate n false) a ∧ Fresh n (marking n (List.replicate n false) a) b := by
    rw [← fresh_none n (a ++ b), fresh_append n _ a b]
  by_cases ha : Fresh n (List.replicate n false) a
  · rw [h₁, if_pos' ha, Option.bind_some, h₂ _ (marking_length _ _ _)]
    by_cases hb : Fresh n (marking n (List.replicate n false) a) b
    · rw [if_pos' hb, if_pos' (hiff.mpr ⟨ha, hb⟩), marking_marking]
    · rw [if_neg' hb, if_neg' (fun h => hb (hiff.mp h).2)]
  · rw [h₁, if_neg' ha, if_neg' (fun h => ha (hiff.mp h).1)]
    rfl

/-- Distinct in-range axes and the dimensions they leave together count the dimensions. -/
theorem dropAxes_length (xs axes : List ℕ) (h : AxesOk xs.length axes) :
    (dropAxes xs axes).length + axes.length = xs.length := by
  have hperm : ((List.range xs.length).filter (· ∈ axes)).Perm axes := by
    apply (List.perm_ext_iff_of_nodup ((List.nodup_range).filter _) h.1).mpr
    intro x
    simp only [List.mem_filter, List.mem_range, decide_eq_true_eq]
    exact ⟨fun h' => h'.2, fun h' => ⟨h.2 x h', h'⟩⟩
  have hsplit := List.length_eq_countP_add_countP (fun x => decide (x ∈ axes))
    (l := List.range xs.length)
  rw [List.length_range, List.countP_eq_length_filter, List.countP_eq_length_filter] at hsplit
  unfold dropAxes
  rw [List.length_map, ← hperm.length_eq]
  simp only [decide_not, decide_eq_true_eq] at hsplit ⊢
  omega

/-- A pushing loop over a vector's entries: `start` and the entries before `s.2` pushed. -/
def Appended (start : List ℕ) (src : alloc.vec.Vec Std.Usize) :
    alloc.vec.Vec Std.Usize × Std.Usize → Prop
  | (out, i) => i.val ≤ src.val.length ∧ vdims out = start ++ (vdims src).take i.val ∧
    out.val.length = start.length + i.val

theorem appended_step (start : List ℕ) (src out out1 : alloc.vec.Vec Std.Usize) (i : ℕ)
    (hlt : i < src.val.length) (hout : vdims out = start ++ (vdims src).take i)
    (x : Std.Usize) (hx : x = src.val[i]) (h1 : out1.val = out.val ++ [x]) :
    vdims out1 = start ++ (vdims src).take (i + 1) := by
  simp only [vdims] at hout ⊢
  rw [h1, List.map_append, hout, take_succ_of_lt _ _ (by simpa using hlt), List.append_assoc, hx]
  simp

/-- `dot_shape`'s first loop: the lhs's free dimensions pushed after the batch ones. -/
@[step]
theorem dot_shape_loop0_spec (out lfree : alloc.vec.Vec Std.Usize)
    (h : out.val.length + lfree.val.length ≤ Usize.max) :
    validate.kernel.dot_shape_loop0 out lfree 0#usize ⦃ res =>
      vdims res = vdims out ++ vdims lfree ∧
        res.val.length = out.val.length + lfree.val.length ⦄ := by
  unfold validate.kernel.dot_shape_loop0
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => lfree.val.length - s.2.val)
    (Appended (vdims out) lfree)
  · rintro ⟨o, i⟩ ⟨hi, ho, hol⟩
    dsimp only at hi ho hol ⊢
    unfold validate.kernel.dot_shape_loop0.body
    dsimp only
    have hvl : (vdims out).length = out.val.length := by simp [vdims]
    split
    · rename_i hlt
      have hlt' : i.val < lfree.val.length := by
        simpa [alloc.vec.Vec.len, alloc.vec.Vec.length] using hlt
      simp only [alloc.vec.Vec.index_slice_index]
      step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
      have hpush : o.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · rw [hi1]; exact appended_step _ _ _ _ _ hlt' ho x hx ho1
      · rw [ho1, List.length_append, hol, hi1]; simp; omega
    · rename_i hge
      have hge' : lfree.val.length ≤ i.val := by
        simpa [alloc.vec.Vec.len, alloc.vec.Vec.length] using hge
      simp only [WP.spec_ok]
      refine ⟨?_, by omega⟩
      rw [ho, List.take_of_length_le (by simp [vdims]; omega)]
  · exact ⟨by simp, by simp, by simp [vdims]⟩

/-- `dot_shape`'s second loop: the rhs's free dimensions pushed after the rest. -/
@[step]
theorem dot_shape_loop1_spec (out rfree : alloc.vec.Vec Std.Usize)
    (h : out.val.length + rfree.val.length ≤ Usize.max) :
    validate.kernel.dot_shape_loop1 out rfree 0#usize ⦃ res =>
      vdims res = vdims out ++ vdims rfree ∧
        res.val.length = out.val.length + rfree.val.length ⦄ := by
  unfold validate.kernel.dot_shape_loop1
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => rfree.val.length - s.2.val)
    (Appended (vdims out) rfree)
  · rintro ⟨o, i⟩ ⟨hi, ho, hol⟩
    dsimp only at hi ho hol ⊢
    unfold validate.kernel.dot_shape_loop1.body
    dsimp only
    have hvl : (vdims out).length = out.val.length := by simp [vdims]
    split
    · rename_i hlt
      have hlt' : i.val < rfree.val.length := by
        simpa [alloc.vec.Vec.len, alloc.vec.Vec.length] using hlt
      simp only [alloc.vec.Vec.index_slice_index]
      step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
      have hpush : o.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨o1, ho1⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · rw [hi1]; exact appended_step _ _ _ _ _ hlt' ho x hx ho1
      · rw [ho1, List.length_append, hol, hi1]; simp; omega
    · rename_i hge
      have hge' : rfree.val.length ≤ i.val := by
        simpa [alloc.vec.Vec.len, alloc.vec.Vec.length] using hge
      simp only [WP.spec_ok]
      refine ⟨?_, by omega⟩
      rw [ho, List.take_of_length_le (by simp [vdims]; omega)]
  · exact ⟨by simp, by simp, by simp [vdims]⟩

/-- One side's masks: given the batch axes' mask from nothing (`o`), the contracted axes marked
over it, which is the mask of both where they are distinct and in range together. -/
theorem side_mask (n : Std.Usize) (b c : Slice Std.Usize) (o : Option (alloc.vec.Vec Bool))
    (ho : o.map (·.val) = if Fresh n.val (List.replicate n.val false) (dims b)
      then some (marking n.val (List.replicate n.val false) (dims b)) else none)
    (prog : Result (Option (alloc.vec.Vec Bool)))
    (hnone : o = none → prog = ok none)
    (hsome : ∀ m, o = some m → prog = validate.kernel.mark_axes n c m) :
    prog ⦃ mask => mask.map (·.val) =
      if AxesOk n.val (dims b ++ dims c)
      then some (marking n.val (List.replicate n.val false) (dims b ++ dims c)) else none ⦄ := by
  have hm₂ : ∀ m : List Bool, m.length = n.val →
      (fun mm => if Fresh n.val mm (dims c) then some (marking n.val mm (dims c)) else none) m =
        if Fresh n.val m (dims c) then some (marking n.val m (dims c)) else none := fun _ _ => rfl
  have htwice := mark_twice n.val (dims b) (dims c) (o.map (·.val)) ho _ hm₂
  cases o with
  | none =>
    rw [hnone rfl]
    simp only [WP.spec_ok, Option.map_none, Option.bind_none] at htwice ⊢
    exact htwice
  | some m =>
    have hm : m.val.length = n.val := by
      by_cases hf : Fresh n.val (List.replicate n.val false) (dims b)
      · rw [if_pos' hf] at ho; simp only [Option.map_some, Option.some.injEq] at ho
        rw [ho, marking_length]
      · rw [if_neg' hf] at ho; simp at ho
    rw [hsome m rfl]
    step with mark_axes_spec as ⟨o2, ho2⟩
    simp only [Option.map_some, Option.bind_some] at htwice
    rw [ho2, htwice]

/-- `dot_shape(l, r, lb, rb, lc, rc)`: JAX's `dot_general` shape rule, for operands whose ranks
fit in a `usize` together. -/
@[step]
theorem dot_shape_spec (l r lb rb lc rc : Slice Std.Usize) (hn : l.length + r.length ≤ Usize.max) :
    validate.kernel.dot_shape l r lb rb lc rc ⦃ o => o.map vdims =
      dotShape (dims l) (dims r) (dims lb) (dims rb) (dims lc) (dims rc) ⦄ := by
  unfold validate.kernel.dot_shape dotShape
  dsimp only
  by_cases hb : lb.length = rb.length
  swap
  · rw [if_pos' ((len_bne_iff lb rb).mpr hb)]
    rw [if_neg' (fun h => hb (by rw [← dims_length, ← dims_length]; exact h.1))]
    simp
  rw [if_neg' (fun e => (len_bne_iff lb rb).mp e hb)]
  by_cases hc : lc.length = rc.length
  swap
  · rw [if_pos' ((len_bne_iff lc rc).mpr hc)]
    rw [if_neg' (fun h => hc (by rw [← dims_length, ← dims_length]; exact h.2.1))]
    simp
  rw [if_neg' (fun e => (len_bne_iff lc rc).mp e hc)]
  apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
  rintro v ⟨hv, -⟩
  apply WP.spec_bind (mark_axes_spec _ _ _ (by rw [hv]; simp))
  intro o ho
  rw [hv] at ho
  refine WP.spec_bind (side_mask _ lb lc o ho _ ?_ ?_) ?_
  · intro h; subst h; rfl
  · intro m h; subst h; rfl
  intro lmask hlm
  rw [Slice.len_val] at hlm
  apply WP.spec_bind (alloc.vec.from_elem_global_spec core.clone.CloneBool false _ rfl)
  rintro v' ⟨hv', -⟩
  apply WP.spec_bind (mark_axes_spec _ _ _ (by rw [hv']; simp))
  intro o' ho'
  rw [hv'] at ho'
  refine WP.spec_bind (side_mask _ rb rc o' ho' _ ?_ ?_) ?_
  · intro h; subst h; rfl
  · intro m h; subst h; rfl
  intro rmask hrm
  rw [Slice.len_val] at hrm
  by_cases hl : AxesOk l.length (dims lb ++ dims lc)
  swap
  · rw [if_neg' hl] at hlm
    cases lmask with
    | some _ => simp at hlm
    | none =>
      simp only [WP.spec_ok, Option.map_none]
      rw [if_neg' (fun h => hl (by have := h.2.2.1; rwa [dims_length] at this))]
  rw [if_pos' hl] at hlm
  by_cases hr : AxesOk r.length (dims rb ++ dims rc)
  swap
  · rw [if_neg' hr] at hrm
    cases lmask with
    | none => simp at hlm
    | some _ =>
      cases rmask with
      | some _ => simp at hrm
      | none =>
        simp only [WP.spec_ok, Option.map_none]
        rw [if_neg' (fun h => hr (by have := h.2.2.2.1; rwa [dims_length] at this))]
  rw [if_pos' hr] at hrm
  cases lmask with
  | none => simp at hlm
  | some lm =>
    cases rmask with
    | none => simp at hrm
    | some rm =>
      simp only [Option.map_some, Option.some.injEq] at hlm hrm
      simp only
      have hinl : ∀ a ∈ dims lb, a < l.length := fun a ha => hl.2 a (List.mem_append_left _ ha)
      have hinlc : ∀ a ∈ dims lc, a < l.length := fun a ha => hl.2 a (List.mem_append_right _ ha)
      have hinr : ∀ a ∈ dims rb, a < r.length := fun a ha => hr.2 a (List.mem_append_left _ ha)
      have hinrc : ∀ a ∈ dims rc, a < r.length := fun a ha => hr.2 a (List.mem_append_right _ ha)
      have hok : DotSideOk (dims l).length (dims lb) (dims lc) ∧
          DotSideOk (dims r).length (dims rb) (dims rc) := by
        rw [dims_length, dims_length]; exact ⟨hl, hr⟩
      have hlens : (dims lb).length = (dims rb).length ∧ (dims lc).length = (dims rc).length := by
        rw [dims_length, dims_length, dims_length, dims_length]; exact ⟨hb, hc⟩
      step with dims_at_spec as ⟨batch, hbatch, hbl⟩
      step with dims_at_spec as ⟨rbat, hrbat, hrbl⟩
      step with same_dims_spec as ⟨s1, hs1⟩
      have hbe_iff : dims (alloc.vec.Vec.deref batch) = dims (alloc.vec.Vec.deref rbat) ↔
          (dims lb).map (fun k => (dims l)[k]!) = (dims rb).map (fun k => (dims r)[k]!) := by
        rw [deref_dims, deref_dims, hbatch, hrbat]
      by_cases hbe : (dims lb).map (fun k => (dims l)[k]!) = (dims rb).map (fun k => (dims r)[k]!)
      swap
      · rw [hs1, decide_eq_false (fun e => hbe (hbe_iff.mp e))]
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
        rw [if_neg' (fun h => hbe h.2.2.2.2.1)]
      rw [hs1, decide_eq_true (hbe_iff.mpr hbe)]
      simp only [↓reduceIte]
      step with dims_at_spec as ⟨lcd, hlcd, hlcl⟩
      step with dims_at_spec as ⟨rcd, hrcd, hrcl⟩
      step with same_dims_spec as ⟨s2, hs2⟩
      have hce_iff : dims (alloc.vec.Vec.deref lcd) = dims (alloc.vec.Vec.deref rcd) ↔
          (dims lc).map (fun k => (dims l)[k]!) = (dims rc).map (fun k => (dims r)[k]!) := by
        rw [deref_dims, deref_dims, hlcd, hrcd]
      by_cases hce : (dims lc).map (fun k => (dims l)[k]!) = (dims rc).map (fun k => (dims r)[k]!)
      swap
      · rw [hs2, decide_eq_false (fun e => hce (hce_iff.mp e))]
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, Option.map_none]
        rw [if_neg' (fun h => hce h.2.2.2.2.2)]
      rw [hs2, decide_eq_true (hce_iff.mpr hce)]
      simp only [↓reduceIte]
      rw [if_pos' ⟨hlens.1, hlens.2, hok.1, hok.2, hbe, hce⟩]
      step with unmarked_dims_spec as ⟨lfree, hlfree⟩
      · simp [alloc.vec.Vec.deref, Slice.length, hlm, marking_length]
      step with unmarked_dims_spec as ⟨rfree, hrfree⟩
      · simp [alloc.vec.Vec.deref, Slice.length, hrm, marking_length]
      have hlf : vdims lfree = dropAxes (dims l) (dims lb ++ dims lc) := by
        rw [hlfree]
        have hd : (alloc.vec.Vec.deref lm).val = lm.val := Slice.from_val _ _
        rw [hd, hlm, ← dims_length, kept_none]
      have hrf : vdims rfree = dropAxes (dims r) (dims rb ++ dims rc) := by
        rw [hrfree]
        have hd : (alloc.vec.Vec.deref rm).val = rm.val := Slice.from_val _ _
        rw [hd, hrm, ← dims_length, kept_none]
      have hlfl : lfree.val.length + (dims lb ++ dims lc).length = l.length := by
        have h1 := dropAxes_length (dims l) (dims lb ++ dims lc) (by rw [dims_length]; exact hl)
        have h2 := congrArg List.length hlf
        simp only [vdims, List.length_map] at h2
        rw [h2, ← dims_length l]; exact h1
      have hrfl : rfree.val.length + (dims rb ++ dims rc).length = r.length := by
        have h1 := dropAxes_length (dims r) (dims rb ++ dims rc) (by rw [dims_length]; exact hr)
        have h2 := congrArg List.length hrf
        simp only [vdims, List.length_map] at h2
        rw [h2, ← dims_length r]; exact h1
      simp only [List.length_append, dims_length] at hlfl hrfl
      step with dot_shape_loop0_spec as ⟨out, hout, houtl⟩
      step with dot_shape_loop1_spec as ⟨out1, hout1, hout1l⟩
      simp only [Option.map_some, Option.some.injEq]
      rw [hout1, hout, hbatch, hlf, hrf]

end Rime.Algebra
