import Rime.Algebra.Check

/-!
# One node's sort check is its language's signature

`sort_node_spec`: checking one `Token`/`Affine` or `Chunk` node against its children's sorts
returns the sort `sortRule` gives it, and rejects it exactly where `sortRule` gives none.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel

theorem wanted_eq (w : Want) (t : NodeType) : wanted w t = ok (wantedT w (some (ty t))) := by
  cases w <;> cases t <;> rfl

theorem fits_length (tys : List Ty) :
    ∀ (ws : List Want) (ks : List ℕ), fits tys ws ks = true → ws.length = ks.length
  | [], [], _ => rfl
  | _ :: ws, _ :: ks, h => by
    simp only [fits, Bool.and_eq_true] at h
    simp [fits_length tys ws ks h.2]
  | [], _ :: _, h => by simp [fits] at h
  | _ :: _, [], h => by simp [fits] at h

theorem fits_snoc (tys : List Ty) (w : Want) (k : ℕ) :
    ∀ (ws : List Want) (ks : List ℕ), ws.length = ks.length →
      fits tys (ws ++ [w]) (ks ++ [k]) = (fits tys ws ks && wantedT w tys[k]?)
  | [], [], _ => by simp [fits]
  | _ :: ws, _ :: ks, h => by
    simp only [List.cons_append, fits, fits_snoc tys w k ws ks (by simpa using h), Bool.and_assoc]
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

theorem fits_mid_false (tys : List Ty) (w : Want) (k : ℕ) (hw : wantedT w tys[k]? = false)
    (ws' : List Want) (ks' : List ℕ) :
    ∀ (ws : List Want) (ks : List ℕ), ws.length = ks.length →
      fits tys (ws ++ w :: ws') (ks ++ k :: ks') = false
  | [], [], _ => by simp [fits, hw]
  | _ :: ws, _ :: ks, h => by
    simp only [List.cons_append, fits, fits_mid_false tys w k hw ws' ks' ws ks (by simpa using h),
      Bool.and_false]
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

/-- `sorts`' loop: the children before `i` are the sorts wanted. -/
def SortsSoFar (types : Slice NodeType) (ch : Slice Std.Usize) (wants : Slice Want)
    (i : Std.Usize) : Prop :=
  i.val ≤ ch.length ∧ fits (types.val.map ty) (wants.val.take i.val) ((dims ch).take i.val) = true

theorem sorts_loop_spec (types : Slice NodeType) (ch : Slice Std.Usize) (wants : Slice Want)
    (hl : ch.length = wants.length) (hch : ∀ x ∈ ch.val, x.val < types.length) :
    sorts_loop types ch wants 0#usize ⦃ i =>
      (fits (types.val.map ty) wants.val (dims ch) = true ↔ i.val = ch.length) ⦄ := by
  have hcl : ch.length = ch.val.length := rfl
  have hwl : wants.length = wants.val.length := rfl
  have hdl : (dims ch).length = ch.length := dims_length ch
  unfold sorts_loop
  apply loop.spec_decr_nat (fun (i : Std.Usize) => ch.length - i.val) (SortsSoFar types ch wants)
  · rintro i ⟨hi, hfit⟩
    unfold sorts_loop.body
    by_cases hlt : i.val < ch.length
    · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨w, hw⟩
      step with Slice.index_usize_spec as ⟨x, hx⟩
      have hb : x.val < types.length := by rw [hx]; exact hch _ (List.getElem_mem _)
      step with Slice.index_usize_spec as ⟨nt, hnt⟩
      simp only [wanted_eq, bind_ok]
      have hk : (dims ch)[i.val]'(by omega) = x.val := by simp [dims, hx]
      have hty : (types.val.map ty)[x.val]? = some (ty nt) := by
        rw [List.getElem?_map, List.getElem?_eq_getElem hb, ← hnt]; rfl
      have hws : wants.val.take (i.val + 1) = wants.val.take i.val ++ [w] := by
        rw [take_succ_of_lt _ _ (by omega), hw]
      have hks : (dims ch).take (i.val + 1) = (dims ch).take i.val ++ [x.val] := by
        rw [take_succ_of_lt _ _ (by omega), hk]
      have htl : (wants.val.take i.val).length = ((dims ch).take i.val).length := by
        simp only [List.length_take, hdl]; omega
      by_cases hwt : wantedT w (some (ty nt)) = true
      · rw [if_pos' hwt]
        step as ⟨i1, hi1⟩
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hi1, hws, hks, fits_snoc _ _ _ _ _ htl, hfit, hty, hwt]
        rfl
      · rw [if_neg' hwt]
        simp only [WP.spec_ok]
        have hw' : wants.val.drop i.val = w :: wants.val.drop (i.val + 1) := by
          rw [List.drop_eq_getElem_cons (by omega : i.val < wants.val.length), ← hw]
        have hk' : (dims ch).drop i.val = x.val :: (dims ch).drop (i.val + 1) := by
          rw [List.drop_eq_getElem_cons (by omega : i.val < (dims ch).length), hk]
        have hfalse : fits (types.val.map ty) wants.val (dims ch) = false := by
          rw [← List.take_append_drop i.val wants.val, ← List.take_append_drop i.val (dims ch),
            hw', hk']
          exact fits_mid_false _ _ _ (by rw [hty]; simpa using hwt) _ _ _ _ htl
        rw [hfalse]
        simp only [Bool.false_eq_true, false_iff]
        omega
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      have hie : i.val = ch.length := by omega
      rw [hie, List.take_of_length_le (by omega), List.take_of_length_le (by omega)] at hfit
      exact ⟨fun _ => hie, fun _ => hfit⟩
  · exact ⟨by simp, by simp [fits]⟩

theorem len_bne_iff' {α β : Type} (a : Slice α) (b : Slice β) :
    (Slice.len a != Slice.len b) = true ↔ a.length ≠ b.length := by
  rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, Slice.len_val]

/-- Checking children's sorts: they are, in number and in order, the sorts wanted. -/
theorem sorts_spec (types : Slice NodeType) (ch : Slice Std.Usize) (wants : Slice Want)
    (hch : ∀ x ∈ ch.val, x.val < types.length) :
    sorts types ch wants ⦃ r => (okv r).isSome = fits (types.val.map ty) wants.val (dims ch) ⦄ := by
  unfold sorts
  dsimp only
  by_cases hl : ch.length = wants.length
  swap
  · rw [if_pos' ((len_bne_iff' _ _).mpr hl)]
    simp only [WP.spec_ok, okv_err, Option.isSome_none]
    refine (Bool.eq_false_iff.mpr fun h => hl ?_).symm
    have := fits_length _ _ _ h
    rw [dims_length] at this
    exact this.symm.trans rfl
  rw [if_neg' (fun h => (len_bne_iff' _ _).mp h hl)]
  step with sorts_loop_spec types ch wants hl hch as ⟨i, hi⟩
  by_cases hie : i.val = ch.length
  · rw [if_pos' ((eq_len_iff _ _).mpr hie)]
    simp only [WP.spec_ok, okv_ok, Option.isSome_some]
    exact (hi.mpr hie).symm
  · rw [if_neg' (fun h => hie ((eq_len_iff _ _).mp h))]
    simp only [WP.spec_ok, okv_err, Option.isSome_none]
    exact (Bool.eq_false_iff.mpr fun h => hie (hi.mp h)).symm

theorem empty_val (α : Type) : (Std.Array.empty α).val = [] := rfl

set_option hygiene false in
/-- A constructor whose children's sorts `sorts` checks against a signature table. -/
macro "sorts_arm" : tactic => `(tactic| (
  simp only [lift, bind_ok]
  step with sorts_spec _ _ _ hch as ⟨r, hr⟩
  simp only [Std.Array.val_to_slice, NONE, INT, FLOAT, STR, TOKEN, TOKEN2, DECAYED, CORRECTED, ERASED,
    COUPLED, CHUNK, CHUNK2, CHUNK3, CHUNK4, NAMED, GRAM, Std.Array.make_val, empty_val] at hr
  rcases r with u | f
  · simp only [okv_ok, Option.isSome_some] at hr
    simp [branch_ok, sortRule, signature, ty, ← hr]
  · simp only [okv_err, Option.isSome_none] at hr
    simp [branch_err, from_residual_err, sortRule, signature, ← hr]))

set_option hygiene false in
/-- An atom: no children. -/
macro "atom_arm" : tactic => `(tactic| (
  rw [arity_eq]
  by_cases hn : ch.length = 0
  · rw [if_pos' (by simp [hn])]
    simp [branch_ok, sortRule, dims_length, hn, ty]
  · rw [if_neg' (by simp [hn])]
    simp [branch_err, from_residual_err, sortRule, dims_length, hn]))

set_option hygiene false in
/-- A string atom: no children, and a string of the table. -/
macro "str_arm" : tactic => `(tactic| (
  rename_i s
  rw [arity_eq]
  by_cases hn : ch.length = 0
  · rw [if_pos' (by simp [hn])]
    simp only [branch_ok, bind_ok]
    step with str_atom_spec _ _ hs as ⟨r, hr⟩
    rw [hr]
    by_cases hlt : s.val < dag.str_indptr.length - 1 <;> simp [sortRule, dims_length, hn, hlt, ty]
  · rw [if_neg' (by simp [hn])]
    simp [branch_err, from_residual_err, sortRule, dims_length, hn]))

set_option linter.unusedSimpArgs false in
/-- Checking one `Token`/`Affine` or `Chunk` node against its children's sorts (each below
`types.len()`) returns the sort `sortRule` gives it, and rejects it exactly where `sortRule`
gives none. -/
theorem sort_node_spec (dag : CheckedDag) (lang : Language) (types : Slice NodeType)
    (op : CheckedOp) (ch : Slice Std.Usize) (hch : ∀ x ∈ ch.val, x.val < types.length)
    (hs : 0 < dag.str_indptr.length) :
    sort_node dag lang types op ch ⦃ r => (okv r).map ty =
      sortRule lang (dag.str_indptr.length - 1) (types.val.map ty) op (dims ch) ⦄ := by
  unfold sort_node
  cases op <;> cases lang <;> dsimp only
  all_goals first
    | atom_arm
    | str_arm
    | sorts_arm
    | simp [sortRule, signature]

theorem root_sorted_spec (lang : Language) (t : NodeType) :
    root_sorted lang t ⦃ b => (b = true ↔ RootSorted lang (ty t)) ⦄ := by
  unfold root_sorted
  cases lang <;> cases t <;> simp [RootSorted, ty]

end Rime.Algebra
