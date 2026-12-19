import Rime.Algebra.Check

/-!
# One node's check is JAX's typing rule

`term_node_spec`: checking one node against its children's types returns the type `termRule`
gives it, and rejects it exactly where `termRule` gives none.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel

/- A child's type stays `(types.val.map ty)[c]?`, as the child specs and `termRule` state it, and a
dtype class stays named, as the case hypotheses state it. -/
attribute [-simp] List.getElem?_map isIntK isInexactK isNumK isAnyK isOrderedK isBoolOrIntK isFloatK
  isFixedK

theorem u32_bne_true {a b : Std.U32} (h : ¬ a = b) : (a != b) = true := bne_iff_ne.mpr h

theorem u32_bne_false {a b : Std.U32} (h : a = b) : ¬ (a != b) = true := by
  rw [bne_iff_ne, ne_eq, not_not]; exact h

/-- A rejection propagated by `?`: the program's `none` is the spec's, whose first bound value is
`none`. -/
macro "fail_with " h:ident : tactic => `(tactic|
  (simp only [okv_err, Option.map_none] at $h:ident
   simp [branch_err, from_residual_err, ← $h:ident]))

/-- A value passed on by `?`. -/
macro "pass_with " h:ident : tactic => `(tactic|
  (simp only [okv_ok, Option.map_some] at $h:ident
   simp only [branch_ok, bind_ok]))

/-- A term child's abstract value passed on by `?`, as its components: the spec's decisions then
carry them in their instances too, as `rw` needs. -/
macro "pass_term_with " h:ident : tactic => `(tactic|
  (simp only [okv_ok, Option.map_some, av] at $h:ident
   simp only [branch_ok, bind_ok]))

theorem dims_of_three (ch : Slice Std.Usize) (a b d : Std.Usize) (h : ch.val = [a, b, d]) :
    dims ch = [a.val, b.val, d.val] := by
  simp [dims, h]

theorem dims_of_two (ch : Slice Std.Usize) (a b : Std.Usize) (h : ch.val = [a, b]) :
    dims ch = [a.val, b.val] := by
  simp [dims, h]

theorem dims_of_one (ch : Slice Std.Usize) (a : Std.Usize) (h : ch.val = [a]) :
    dims ch = [a.val] := by
  simp [dims, h]

/-- Checking one node against its children's types (each below `types.len()`) returns the type
`termRule` gives it, and rejects it exactly where `termRule` gives none. -/
theorem term_node_spec (dag : CheckedDag) (c : TermContract) (types : Slice NodeType)
    (op : CheckedOp) (ch : Slice Std.Usize) (hch : ∀ x ∈ ch.val, x.val < types.length)
    (hs : 0 < dag.str_indptr.length) :
    term_node dag c types op ch ⦃ r => (okv r).map ty =
      termRule c (dag.str_indptr.length - 1) (types.val.map ty) op (dims ch) ⦄ := by
  unfold term_node
  cases op <;> dsimp only
  case IntLit v =>
    rw [arity_eq]
    by_cases hn : ch.length = 0
    · rw [if_pos' (by simp [hn])]
      simp [branch_ok, termRule, hn, ty]
    · rw [if_neg' (by simp [hn])]
      simp [branch_err, from_residual_err, termRule, hn]
  case FloatLit f =>
    rw [arity_eq]
    by_cases hn : ch.length = 0
    · rw [if_pos' (by simp [hn])]
      simp [branch_ok, termRule, hn, ty]
    · rw [if_neg' (by simp [hn])]
      simp [branch_err, from_residual_err, termRule, hn]
  case VecEmpty =>
    rw [arity_eq]
    by_cases hn : ch.length = 0
    · rw [if_pos' (by simp [hn])]
      simp [branch_ok, termRule, hn, ty]
    · rw [if_neg' (by simp [hn])]
      simp [branch_err, from_residual_err, termRule, hn]
  case StrLit s =>
    rw [arity_eq]
    by_cases hn : ch.length = 0
    · rw [if_pos' (by simp [hn])]
      simp only [branch_ok, bind_ok]
      step with str_atom_spec _ _ hs as ⟨r, hr⟩
      rw [hr]
      by_cases hlt : s.val < dag.str_indptr.length - 1 <;> simp [termRule, hn, hlt, ty]
    · rw [if_neg' (by simp [hn])]
      simp [branch_err, from_residual_err, termRule, hn]
  case VecOf =>
    step with vec_of_spec types ch hch as ⟨r, hr⟩
    rw [hr]
    simp [termRule]
  case TermLeaf =>
    rw [arity_eq]
    by_cases hn : ch.length = 1
    swap
    · rw [if_neg' (show ¬ ch.length = (1#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (1#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, hl⟩ := List.length_eq_one_iff.mp hn
    simp only [termRule, dims_of_one ch a hl, List.length_cons, List.length_nil,
      zero_add, ↓reduceIte, List.getElem!_cons_zero]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with int_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with v | e
    · pass_with h0
      obtain ⟨o, ho, hov⟩ := index_of_eq v (alloc.vec.Vec.len c.leaves)
      rw [ho, bind_ok, alloc.vec.Vec.len_val] at *
      rw [← h0]
      simp only [intOf, some_bind'] at *
      cases o with
      | none => simp only [Option.map_none] at hov; simp [← hov]
      | some k =>
        simp only [Option.map_some] at hov
        rw [← hov]
        have hk : k.val < c.leaves.val.length := idx_lt hov.symm
        step with alloc.vec.Vec.index_usize_spec as ⟨a1, ha1⟩
        step with copy_aval_spec as ⟨a2, ha2⟩
        simp [List.getElem?_eq_getElem hk, ha1, ha2, ty]
    · fail_with h0
  case TermLiteral =>
    rw [arity_eq]
    by_cases hn : ch.length = 1
    swap
    · rw [if_neg' (show ¬ ch.length = (1#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (1#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, hl⟩ := List.length_eq_one_iff.mp hn
    simp only [termRule, dims_of_one ch a hl, List.length_cons, List.length_nil,
      zero_add, ↓reduceIte, List.getElem!_cons_zero]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with int_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with v | e
    · pass_with h0
      obtain ⟨o, ho, hov⟩ := index_of_eq v (alloc.vec.Vec.len c.literals)
      rw [ho, bind_ok, alloc.vec.Vec.len_val] at *
      rw [← h0]
      simp only [intOf, some_bind'] at *
      cases o with
      | none => simp only [Option.map_none] at hov; simp [← hov]
      | some k =>
        simp only [Option.map_some] at hov
        rw [← hov]
        have hk : k.val < c.literals.val.length := idx_lt hov.symm
        step with alloc.vec.Vec.index_usize_spec as ⟨a1, ha1⟩
        step with copy_aval_spec as ⟨a2, ha2⟩
        simp [List.getElem?_eq_getElem hk, ha1, ha2, ty]
    · fail_with h0
  case TermState =>
    rw [arity_eq]
    by_cases hn : ch.length = 2
    swap
    · rw [if_neg' (show ¬ ch.length = (2#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (2#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, hl⟩ := List.length_eq_two.mp hn
    simp only [termRule, dims_of_two ch a b hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with int_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with v | e
    · pass_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with int_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with w | e
      · pass_with h1
        rw [side_ok_eq]
        by_cases hw : w.val = 0 ∨ w.val = 1
        · rw [if_pos' hw]
          simp only [branch_ok, bind_ok]
          have hside : SideOk (types.val.map ty)[i1.val]? := by
            unfold SideOk; rw [← h1]; simpa [intOf] using hw
          rw [if_pos' hside]
          obtain ⟨o, ho, hov⟩ := index_of_eq v (alloc.vec.Vec.len c.states)
          rw [ho, bind_ok, alloc.vec.Vec.len_val] at *
          rw [← h0]
          simp only [intOf, some_bind'] at *
          cases o with
          | none => simp only [Option.map_none] at hov; simp [← hov]
          | some k =>
            simp only [Option.map_some] at hov
            rw [← hov]
            have hk : k.val < c.states.val.length := idx_lt hov.symm
            step with alloc.vec.Vec.index_usize_spec as ⟨a1, ha1⟩
            step with copy_aval_spec as ⟨a2, ha2⟩
            simp [List.getElem?_eq_getElem hk, ha1, ha2, ty]
        · rw [if_neg' hw]
          have hside : ¬ SideOk (types.val.map ty)[i1.val]? := by
            unfold SideOk; rw [← h1]; simpa [intOf] using hw
          simp [branch_err, from_residual_err, hside]
      · simp only [okv_err, Option.map_none] at h1
        have hside : ¬ SideOk (types.val.map ty)[i1.val]? := by
          unfold SideOk; rw [← h1]; simp
        simp [branch_err, from_residual_err, hside]
    · simp only [okv_err, Option.map_none] at h0
      simp only [branch_err, bind_ok, from_residual_err, WP.spec_ok, okv_err, Option.map_none]
      split_ifs <;> simp [← h0]
  case TermHeld =>
    rw [arity_eq]
    by_cases hn : ch.length = 2
    swap
    · rw [if_neg' (show ¬ ch.length = (2#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (2#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    rw [marked_eq]
    by_cases hm : c.markers
    swap
    · simp [hm, branch_err, from_residual_err, termRule]
    simp only [hm, ↓reduceIte, branch_ok, bind_ok]
    obtain ⟨a, b, hl⟩ := List.length_eq_two.mp hn
    simp only [termRule, dims_of_two ch a b hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, List.getElem!_cons_zero, List.getElem!_cons_succ, hm, true_and]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with int_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with w | e
      · pass_with h1
        rw [side_ok_eq]
        by_cases hw : w.val = 0 ∨ w.val = 1
        · rw [if_pos' hw]
          simp only [branch_ok, bind_ok]
          have hside : SideOk (types.val.map ty)[i1.val]? := by
            unfold SideOk; rw [← h1]; simpa [intOf] using hw
          rw [if_pos' hside]
          step with copy_aval_spec as ⟨a2, ha2⟩
          simp [← h0, ha2, ty]
          rfl
        · rw [if_neg' hw]
          have hside : ¬ SideOk (types.val.map ty)[i1.val]? := by
            unfold SideOk; rw [← h1]; simpa [intOf] using hw
          simp [branch_err, from_residual_err, hside]
      · simp only [okv_err, Option.map_none] at h1
        have hside : ¬ SideOk (types.val.map ty)[i1.val]? := by
          unfold SideOk; rw [← h1]; simp
        simp [branch_err, from_residual_err, hside]
    · simp only [okv_err, Option.map_none] at h0
      simp only [branch_err, bind_ok, from_residual_err, WP.spec_ok, okv_err, Option.map_none]
      split_ifs <;> simp [← h0]
  case TermStepped =>
    rw [arity_eq]
    by_cases hn : ch.length = 1
    swap
    · rw [if_neg' (show ¬ ch.length = (1#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (1#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    rw [marked_eq]
    by_cases hm : c.markers
    swap
    · simp [hm, branch_err, from_residual_err, termRule]
    simp only [hm, ↓reduceIte, branch_ok, bind_ok]
    obtain ⟨a, hl⟩ := List.length_eq_one_iff.mp hn
    simp only [termRule, dims_of_one ch a hl, List.length_cons, List.length_nil,
      zero_add, hm, true_and, ↓reduceIte, List.getElem!_cons_zero]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with copy_aval_spec as ⟨a2, ha2⟩
      simp [← h0, ha2, ty]
      rfl
    · fail_with h0
  case TermMerged =>
    rw [arity_eq]
    by_cases hn : ch.length = 1
    swap
    · rw [if_neg' (show ¬ ch.length = (1#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (1#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    rw [marked_eq]
    by_cases hm : c.markers
    swap
    · simp [hm, branch_err, from_residual_err, termRule]
    simp only [hm, ↓reduceIte, branch_ok, bind_ok]
    obtain ⟨a, hl⟩ := List.length_eq_one_iff.mp hn
    simp only [termRule, dims_of_one ch a hl, List.length_cons, List.length_nil,
      zero_add, hm, true_and, ↓reduceIte, List.getElem!_cons_zero]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with copy_aval_spec as ⟨a2, ha2⟩
      simp [← h0, ha2, ty]
      rfl
    · fail_with h0
  case TermFinished =>
    rw [arity_eq]
    by_cases hn : ch.length = 1
    swap
    · rw [if_neg' (show ¬ ch.length = (1#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (1#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    rw [marked_eq]
    by_cases hm : c.markers
    swap
    · simp [hm, branch_err, from_residual_err, termRule]
    simp only [hm, ↓reduceIte, branch_ok, bind_ok]
    obtain ⟨a, hl⟩ := List.length_eq_one_iff.mp hn
    simp only [termRule, dims_of_one ch a hl, List.length_cons, List.length_nil,
      zero_add, hm, true_and, ↓reduceIte, List.getElem!_cons_zero]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with copy_aval_spec as ⟨a2, ha2⟩
      simp [← h0, ha2, ty]
      rfl
    · fail_with h0
  case TermBundle =>
    rw [arity_eq]
    by_cases hn : ch.length = 1
    swap
    · rw [if_neg' (show ¬ ch.length = (1#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (1#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, hl⟩ := List.length_eq_one_iff.mp hn
    simp only [termRule, dims_of_one ch a hl, List.length_cons, List.length_nil,
      zero_add, ↓reduceIte, List.getElem!_cons_zero]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    have hc : i0.val < types.length := hch _ (by simp [hl])
    step with Slice.index_usize_spec as ⟨nt, hnt⟩
    have hc' : i0.val < types.val.length := hc
    rw [List.getElem?_map, List.getElem?_eq_getElem hc', ← hnt]
    cases nt
    case Empty => simp [ty]
    case Terms avs =>
      step with copy_avals_spec as ⟨v, hv⟩
      simp [ty, hv, slice_val_deref]
    all_goals simp [ty]
  case TermBinary p =>
    rw [arity_eq]
    by_cases hn : ch.length = 3
    swap
    · rw [if_neg' (show ¬ ch.length = (3#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (3#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, d, hl⟩ := List.length_eq_three.mp hn
    simp only [termRule, dims_of_three ch a b d hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with l | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with term_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with r | e
      · pass_term_with h1
        step with Slice.index_usize_spec as ⟨i2, hi2⟩
        obtain rfl : i2 = d := by simp [hi2, hl]
        step with param_at_spec c types i2 (hch _ (by simp [hl])) as ⟨r2, h2⟩
        rcases r2 with pc | e
        · simp only [okv_ok] at h2
          simp only [branch_ok, bind_ok]
          step with binary_binds_spec as ⟨bb, hbb⟩
          subst hbb
          rw [← h0, ← h1, ← h2]
          simp only [some_bind']
          by_cases hb : binaryBindsP c.rescaled.val p pc.prim
          · rw [if_pos' hb, if_pos' hb]
            rcases hp : pc.prim with q | q | q | q | q | _ | _ | _
            all_goals first
              | (step with typematch_spec as ⟨t, ht⟩
                 exact ht)
              | (dsimp only
                 rw [mul_out_eq]
                 simp only [bind_ok]
                 step with binary_dtype_spec as ⟨r3, h3⟩
                 rcases r3 with dt | e
                 · simp only [okv_ok, Option.map_some] at h3
                   simp only [branch_ok, bind_ok]
                   step with broadcast2_spec as ⟨o, ho⟩
                   rw [term_eq]
                   simp only [WP.spec_ok]
                   rw [term_ty, ho, deref_dims, deref_dims, ← h3]
                   rfl
                 · simp only [okv_err, Option.map_none] at h3
                   simp only [branch_err, bind_ok, from_residual_err, WP.spec_ok, okv_err,
                     Option.map_none]
                   rw [← h3]
                   rfl)
          · rw [if_neg' hb, if_neg' hb]
            simp
        · fail_with h2
      · fail_with h1
    · fail_with h0

  case TermCompare p =>
    rw [arity_eq]
    by_cases hn : ch.length = 3
    swap
    · rw [if_neg' (show ¬ ch.length = (3#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (3#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, d, hl⟩ := List.length_eq_three.mp hn
    simp only [termRule, dims_of_three ch a b d hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with l | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with term_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with r | e
      · pass_term_with h1
        step with Slice.index_usize_spec as ⟨i2, hi2⟩
        obtain rfl : i2 = d := by simp [hi2, hl]
        step with param_at_spec c types i2 (hch _ (by simp [hl])) as ⟨r2, h2⟩
        rcases r2 with pc | e
        · simp only [okv_ok] at h2
          simp only [branch_ok, bind_ok]
          rw [← h0, ← h1, ← h2]
          simp only [some_bind', compare_binds_eq, bind_ok]
          by_cases hb : compareBindsP p pc.prim
          swap
          · rw [if_neg' hb, if_neg' hb]
            simp
          rw [if_pos' hb, if_pos' hb]
          step with kind_of_spec as ⟨rlk, hlk⟩
          rcases rlk with lk | e
          · simp only [okv_ok] at hlk
            simp only [branch_ok, bind_ok]
            step with kind_of_spec as ⟨rrk, hrk⟩
            rcases rrk with rk | e
            · simp only [okv_ok] at hrk
              simp only [branch_ok, bind_ok]
              simp only [compare_accepts_eq, bind_ok, ← hlk, ← hrk, some_bind']
              by_cases ha : compareAcceptsK p lk
              swap
              · rw [if_neg' ha]
                simp [ha]
              rw [if_pos' ha]
              by_cases hb2 : compareAcceptsK p rk
              swap
              · rw [if_neg' hb2]
                simp [ha, hb2]
              rw [if_pos' hb2]
              by_cases hd : l.dtype.val = r.dtype.val
              swap
              · rw [if_neg' (fun e => hd (congrArg UScalar.val e))]
                simp [ha, hb2, hd]
              rw [if_pos' ((u32_eq_iff _ _).mpr hd)]
              step with broadcast2_spec as ⟨o, ho⟩
              step with bool_dtype_spec as ⟨rb, hbd⟩
              rcases rb with bv | e
              · simp only [okv_ok, Option.map_some] at hbd
                simp only [branch_ok, bind_ok, term_eq, WP.spec_ok]
                rw [term_ty, ho, deref_dims, deref_dims]
                simp [ha, hb2, hd, ← hbd]
              · simp only [okv_err, Option.map_none] at hbd
                simp [branch_err, from_residual_err, ha, hb2, hd, ← hbd]
            · fail_with hrk
          · fail_with hlk
        · fail_with h2
      · fail_with h1
    · fail_with h0
  case TermUnary p =>
    rw [arity_eq]
    by_cases hn : ch.length = 2
    swap
    · rw [if_neg' (show ¬ ch.length = (2#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (2#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, hl⟩ := List.length_eq_two.mp hn
    simp only [termRule, dims_of_two ch a b hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with param_at_spec c types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with pc | e
      · simp only [okv_ok] at h1
        simp only [branch_ok, bind_ok]
        rw [← h0, ← h1]
        simp only [some_bind', unary_binds_eq, bind_ok]
        by_cases hb : unaryBindsP p pc.prim
        swap
        · rw [if_neg' hb, if_neg' hb]
          simp
        rw [if_pos' hb, if_pos' hb]
        exact unary_spec c p x pc
      · fail_with h1
    · fail_with h0
  case TermSelect =>
    rw [arity_eq]
    by_cases hn : ch.length = 3
    swap
    · rw [if_neg' (show ¬ ch.length = (3#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (3#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, d, hl⟩ := List.length_eq_three.mp hn
    simp only [termRule, dims_of_three ch a b d hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with w | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with term_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with f | e
      · pass_term_with h1
        step with Slice.index_usize_spec as ⟨i2, hi2⟩
        obtain rfl : i2 = d := by simp [hi2, hl]
        step with term_at_spec types i2 (hch _ (by simp [hl])) as ⟨r2, h2⟩
        rcases r2 with t | e
        · pass_term_with h2
          rw [← h0, ← h1, ← h2]
          simp only [some_bind']
          step with kind_of_spec as ⟨rwk, hwk⟩
          rcases rwk with wk | e
          · simp only [okv_ok] at hwk
            simp only [branch_ok, bind_ok]
            simp only [is_bool_or_int_eq, bind_ok, ← hwk, some_bind']
            by_cases hw : isBoolOrIntK wk
            swap
            · rw [if_neg' hw]
              simp [hw]
            rw [if_pos' hw]
            by_cases hd : f.dtype.val = t.dtype.val
            swap
            · rw [if_pos' (u32_bne_true (fun e => hd (congrArg UScalar.val e)))]
              simp [hd]
            rw [if_neg' (u32_bne_false ((u32_eq_iff _ _).mpr hd))]
            step with select_shape_spec as ⟨o, ho⟩
            rw [term_eq]
            simp only [WP.spec_ok]
            rw [term_ty, ho, deref_dims, deref_dims, deref_dims]
            simp [hw, hd]
          · fail_with hwk
        · fail_with h2
      · fail_with h1
    · fail_with h0
  case TermClamp =>
    rw [arity_eq]
    by_cases hn : ch.length = 3
    swap
    · rw [if_neg' (show ¬ ch.length = (3#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (3#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, d, hl⟩ := List.length_eq_three.mp hn
    simp only [termRule, dims_of_three ch a b d hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with lo | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with term_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with x | e
      · pass_term_with h1
        step with Slice.index_usize_spec as ⟨i2, hi2⟩
        obtain rfl : i2 = d := by simp [hi2, hl]
        step with term_at_spec types i2 (hch _ (by simp [hl])) as ⟨r2, h2⟩
        rcases r2 with hi | e
        · pass_term_with h2
          rw [← h0, ← h1, ← h2]
          simp only [some_bind']
          step with kind_of_spec as ⟨rxk, hxk⟩
          rcases rxk with xk | e
          · simp only [okv_ok] at hxk
            simp only [branch_ok, bind_ok]
            simp only [is_any_eq, bind_ok, ← hxk, some_bind']
            by_cases hx : isAnyK xk
            swap
            · rw [if_neg' hx]
              simp [hx]
            rw [if_pos' hx]
            by_cases hdl : lo.dtype.val = x.dtype.val
            swap
            · rw [if_pos' (u32_bne_true (fun e => hdl (congrArg UScalar.val e)))]
              simp [hdl]
            rw [if_neg' (u32_bne_false ((u32_eq_iff _ _).mpr hdl))]
            by_cases hdh : hi.dtype.val = x.dtype.val
            swap
            · rw [if_pos' (u32_bne_true (fun e => hdh (congrArg UScalar.val e)))]
              simp [hdl, hdh]
            rw [if_neg' (u32_bne_false ((u32_eq_iff _ _).mpr hdh))]
            step with clamp_shape_spec as ⟨o, ho⟩
            rw [term_eq]
            simp only [WP.spec_ok]
            rw [term_ty, ho, deref_dims, deref_dims, deref_dims]
            simp [hx, hdl, hdh]
          · fail_with hxk
        · fail_with h2
      · fail_with h1
    · fail_with h0
  case TermConvert =>
    rw [arity_eq]
    by_cases hn : ch.length = 2
    swap
    · rw [if_neg' (show ¬ ch.length = (2#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (2#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, hl⟩ := List.length_eq_two.mp hn
    simp only [termRule, dims_of_two ch a b hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with param_at_spec c types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with pc | e
      · simp only [okv_ok] at h1
        simp only [branch_ok, bind_ok]
        rw [← h0, ← h1]
        simp only [some_bind', convert_target_eq, bind_ok]
        rcases hp : pc.prim <;> rcases hd : pc.out_dtype with _ | d
        all_goals simp only []
        case Convert.some =>
          step with kind_of_spec as ⟨rxk, hxk⟩
          rcases rxk with xk | e
          · simp only [okv_ok] at hxk
            simp only [branch_ok, bind_ok]
            simp only [is_any_eq, bind_ok, ← hxk, some_bind']
            by_cases hx : isAnyK xk
            swap
            · rw [if_neg' hx]
              simp [hx]
            rw [if_pos' hx]
            step with kind_of_spec as ⟨rdk, hdk⟩
            rcases rdk with dk | e
            · simp only [okv_ok] at hdk
              simp only [branch_ok, bind_ok]
              simp only [← hdk, some_bind']
              by_cases hdk' : isAnyK dk
              swap
              · rw [if_neg' hdk']
                simp [hx, hdk']
              rw [if_pos' hdk']
              step with copy_dims_spec as ⟨v, hv⟩
              simp [term_eq, ty, av, vdims, hv, slice_val_deref, hx, hdk']
            · fail_with hdk
          · fail_with hxk
        all_goals simp
      · fail_with h1
    · fail_with h0
  case TermShaped p =>
    rw [arity_eq]
    by_cases hn : ch.length = 2
    swap
    · rw [if_neg' (show ¬ ch.length = (2#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (2#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, hl⟩ := List.length_eq_two.mp hn
    simp only [termRule, dims_of_two ch a b hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with param_at_spec c types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with pc | e
      · simp only [okv_ok] at h1
        simp only [branch_ok, bind_ok]
        rw [← h0, ← h1]
        simp only [some_bind', shaped_binds_eq, bind_ok]
        by_cases hb : shapedBindsP p pc.prim
        swap
        · rw [if_neg' hb, if_neg' hb]
          simp
        rw [if_pos' hb, if_pos' hb]
        step with shaped_spec as ⟨o, ho⟩
        rw [term_eq]
        simp only [WP.spec_ok]
        rw [term_ty, ho, deref_dims]
      · fail_with h1
    · fail_with h0
  case TermReduce p =>
    rw [arity_eq]
    by_cases hn : ch.length = 3
    swap
    · rw [if_neg' (show ¬ ch.length = (3#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (3#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, d, hl⟩ := List.length_eq_three.mp hn
    simp only [termRule, dims_of_three ch a b d hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with x | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i2, hi2⟩
      obtain rfl : i2 = d := by simp [hi2, hl]
      step with param_at_spec c types i2 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with pc | e
      · simp only [okv_ok] at h1
        simp only [branch_ok, bind_ok]
        rw [← h0, ← h1]
        simp only [some_bind', reduce_binds_eq, bind_ok]
        by_cases hb : reduceBindsP p pc.prim
        swap
        · rw [if_neg' hb, if_neg' (fun h => hb h.1)]
          simp
        rw [if_pos' hb]
        step with Slice.index_usize_spec as ⟨i1, hi1⟩
        obtain rfl : i1 = b := by simp [hi1, hl]
        have hc : i1.val < types.length := hch _ (by simp [hl])
        step with Slice.index_usize_spec as ⟨nt, hnt⟩
        step with axes_match_spec as ⟨m, hm⟩
        have hkid : (types.val.map ty)[i1.val]? = some (ty nt) := by
          rw [List.getElem?_map, List.getElem?_eq_getElem hc, ← hnt]; rfl
        rw [hm, deref_dims, ← hkid]
        by_cases hax : AxesMatch (types.val.map ty)[i1.val]? (vdims pc.axes)
        swap
        · rw [if_neg' (by simpa using hax), if_neg' (fun h => hax h.2)]
          simp
        rw [if_pos' (by simpa using hax), if_pos' ⟨hb, hax⟩]
        step with kind_of_spec as ⟨rxk, hxk⟩
        rcases rxk with xk | e
        · simp only [okv_ok] at hxk
          simp only [branch_ok, bind_ok]
          simp only [reduce_accepts_eq, bind_ok, ← hxk, some_bind']
          by_cases hx : reduceAcceptsK p xk
          swap
          · rw [if_neg' hx, if_neg' hx]
            simp
          rw [if_pos' hx, if_pos' hx]
          step with reduce_shape_spec as ⟨o, ho⟩
          rw [term_eq]
          simp only [WP.spec_ok]
          rw [term_ty, ho, deref_dims, deref_dims]
        · fail_with hxk
      · fail_with h1
    · fail_with h0
  case TermDot =>
    rw [arity_eq]
    by_cases hn : ch.length = 3
    swap
    · rw [if_neg' (show ¬ ch.length = (3#usize).val by simpa using hn)]
      simp [branch_err, from_residual_err, termRule, hn]
    rw [if_pos' (show ch.length = (3#usize).val by simpa using hn)]
    simp only [branch_ok, bind_ok]
    obtain ⟨a, b, d, hl⟩ := List.length_eq_three.mp hn
    simp only [termRule, dims_of_three ch a b d hl, List.length_cons, List.length_nil,
      zero_add, Nat.reduceAdd, ↓reduceIte, List.getElem!_cons_zero, List.getElem!_cons_succ]
    step with Slice.index_usize_spec as ⟨i0, hi0⟩
    obtain rfl : i0 = a := by simp [hi0, hl]
    step with term_at_spec types i0 (hch _ (by simp [hl])) as ⟨r0, h0⟩
    rcases r0 with l | e
    · pass_term_with h0
      step with Slice.index_usize_spec as ⟨i1, hi1⟩
      obtain rfl : i1 = b := by simp [hi1, hl]
      step with term_at_spec types i1 (hch _ (by simp [hl])) as ⟨r1, h1⟩
      rcases r1 with r | e
      · pass_term_with h1
        step with Slice.index_usize_spec as ⟨i2, hi2⟩
        obtain rfl : i2 = d := by simp [hi2, hl]
        step with param_at_spec c types i2 (hch _ (by simp [hl])) as ⟨r2, h2⟩
        rcases r2 with pc | e
        · simp only [okv_ok] at h2
          simp only [branch_ok, bind_ok]
          rw [← h0, ← h1, ← h2]
          simp only [some_bind', dot_of_eq, bind_ok]
          rcases hp : pc.prim <;> rcases hd : pc.dot with _ | dc
          all_goals simp only []
          case Dot.some =>
            unfold dotRule
            by_cases hl0 : l.dtype.val = dc.lhs_dtype.val
            swap
            · rw [if_pos' (u32_bne_true (fun e => hl0 (congrArg UScalar.val e)))]
              simp [hl0]
            rw [if_neg' (u32_bne_false ((u32_eq_iff _ _).mpr hl0))]
            by_cases hr0 : r.dtype.val = dc.rhs_dtype.val
            swap
            · rw [if_pos' (u32_bne_true (fun e => hr0 (congrArg UScalar.val e)))]
              simp [hl0, hr0]
            rw [if_neg' (u32_bne_false ((u32_eq_iff _ _).mpr hr0))]
            have hmax : (alloc.vec.Vec.len r.dims).val ≤ (core.num.Usize.MAX).val := by
              rw [alloc.vec.Vec.len_val]; have := r.dims.property; simp
            step as ⟨m, hm⟩
            have hmv : m.val = Usize.max - r.dims.length := by
              rw [hm, alloc.vec.Vec.len_val]
            have hrl : r.dims.length ≤ Usize.max := r.dims.property
            by_cases hfit : l.dims.length + r.dims.length ≤ Usize.max
            swap
            · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val, hmv]; omega))]
              simp [vdims, hl0, hr0, hfit]
            rw [if_neg' (fun h => by
              have := (UScalar.lt_equiv _ _).mp h
              rw [alloc.vec.Vec.len_val, hmv] at this; omega)]
            step with dot_shape_spec (alloc.vec.Vec.deref l.dims) (alloc.vec.Vec.deref r.dims)
                _ _ _ _
                (by simp only [Slice.length, slice_val_deref]; exact hfit)
              as ⟨o, ho⟩
            rw [term_eq]
            simp only [WP.spec_ok]
            rw [term_ty]
            simp only [deref_dims] at ho
            simp [hl0, hr0, ← ho, Option.map_map]
            intro h
            have : l.dims.length = l.dims.val.length := rfl
            have : r.dims.length = r.dims.val.length := rfl
            omega
          all_goals simp
        · fail_with h2
      · fail_with h1
    · fail_with h0
  all_goals simp [termRule]

end Rime.Algebra
