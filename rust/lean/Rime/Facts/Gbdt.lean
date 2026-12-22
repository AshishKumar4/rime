import Aeneas
import RimeFacts.Funs
import Rime.Canon.Slices
import Rime.Float.Order

/-!
# A flat regression tree's walk

`RegressionTree::fault` finds the first node a tree cannot stand on; a tree without one is laid out
for `RegressionTree::predict`: its root exists, every value is finite, a leaf names no right child,
and an internal node reads a feature below the tree's width and names children after it and
before its end. On such a tree, given that many features, `predict` reaches a leaf, never indexing
past a node or a feature, and returns its finite value. A boosted member adds its trees' leaves to a
finite base score: the sum may overflow to an infinity, but never becomes NaN, so the ensemble's
clip of it is a number within the clip's bounds.
-/

open Aeneas Aeneas.Std Result rime_facts
open Rime.Canon (if_pos' if_neg' scalar_eq_of_val len_lt)

namespace Rime.Facts

instance : Inhabited gbdt.TreeNode :=
  ⟨{ feature := 0#u16, left := 0#u16, right := 0#u16, value := IEEEFloat.zero false }⟩

instance : Inhabited gbdt.RegressionTree := ⟨{ nodes := alloc.vec.Vec.new gbdt.TreeNode }⟩

/-- Node `k` of `t` is one a walk over `d` features stands on: its value finite; a leaf
(`left = 0`) names no right child; an internal node reads a feature below `d` and names children
after it and before the last node. -/
def NodeOk (t : gbdt.RegressionTree) (d k : ℕ) : Prop :=
  (t.nodes.val[k]!).value.isFinite = true ∧
  ((t.nodes.val[k]!).left.val = 0 → (t.nodes.val[k]!).right.val = 0) ∧
  ((t.nodes.val[k]!).left.val ≠ 0 →
    (t.nodes.val[k]!).feature.val < d ∧ k < (t.nodes.val[k]!).left.val ∧
    k < (t.nodes.val[k]!).right.val ∧ (t.nodes.val[k]!).left.val < t.nodes.length ∧
    (t.nodes.val[k]!).right.val < t.nodes.length)

/-- A tree a walk over `d` features stands on: a root, and every node one (`NodeOk`). -/
def TreeOk (t : gbdt.RegressionTree) (d : ℕ) : Prop :=
  0 < t.nodes.length ∧ ∀ k < t.nodes.length, NodeOk t d k

/-- `node_fault(node, idx, n, d)`: where it finds no fault, `node`, at `idx` of `n`, is one a walk
over `d` features stands on. -/
theorem node_fault_spec (node : gbdt.TreeNode) (idx n d : Std.Usize) :
    gbdt.node_fault node idx n d ⦃ o => o = none →
      node.value.isFinite = true ∧ (node.left.val = 0 → node.right.val = 0) ∧
      (node.left.val ≠ 0 → node.feature.val < d.val ∧ idx.val < node.left.val ∧
        idx.val < node.right.val ∧ node.left.val < n.val ∧ node.right.val < n.val) ⦄ := by
  unfold gbdt.node_fault
  have hl := core.convert.num.FromUsizeU16.from_val_eq node.left
  have hr := core.convert.num.FromUsizeU16.from_val_eq node.right
  have hf := core.convert.num.FromUsizeU16.from_val_eq node.feature
  simp only [lift, bind_ok, core.f64.is_finite]
  split_ifs with h1 h2 h3 h4 h5 h6 h7 h8 <;>
    simp only [WP.spec_ok, reduceCtorEq, false_implies]
  · -- a leaf naming no right child
    intro _
    have h0 : node.left.val = 0 := by simpa [hl] using congrArg UScalar.val h2
    have hr0 : node.right.val = 0 := by
      simp only [bne_iff_ne, ne_eq, not_not] at h3
      simpa [hr] using congrArg UScalar.val h3
    exact ⟨h1, fun _ => hr0, fun h => absurd h0 h⟩
  · -- an internal node whose feature and children are in range
    intro _
    have h0 : node.left.val ≠ 0 := fun h => h2 (scalar_eq_of_val (by simp [hl, h]))
    refine ⟨h1, fun h => absurd h h0, fun _ => ⟨?_, ?_, ?_, ?_, ?_⟩⟩ <;> scalar_tac

/-- `fault`'s loop: the nodes before `idx` are ones a walk stands on, unless a fault is found. -/
theorem tree_fault_loop_spec (t : gbdt.RegressionTree) (d n : Std.Usize)
    (hn : n.val = t.nodes.length) :
    gbdt.RegressionTree.fault_loop t.nodes d n none 0#usize ⦃ r => r = none →
      ∀ k < t.nodes.length, NodeOk t d.val k ⦄ := by
  unfold gbdt.RegressionTree.fault_loop
  have hnl : t.nodes.length = t.nodes.val.length := rfl
  apply loop.spec_decr_nat
    (fun (st : Option (Std.Usize × gbdt.TreeFault) × Std.Usize) =>
      (if st.1.isNone then 1 else 0) + (n.val - st.2.val))
    (fun st => st.2.val ≤ n.val ∧ (st.1 = none → ∀ k < st.2.val, NodeOk t d.val k))
  · rintro ⟨found, idx⟩ ⟨hidx, hall⟩
    dsimp only at hidx hall
    unfold gbdt.RegressionTree.fault_loop.body
    cases found with
    | some f =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
        WP.spec_ok]
      intro h; cases h
    | none =>
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      by_cases hlt : idx.val < n.val
      swap
      · rw [if_neg' (by scalar_tac), WP.spec_ok]
        intro _ k hk
        exact hall rfl k (by omega)
      rw [if_pos' (by scalar_tac)]
      step with alloc.vec.Vec.index_usize_spec as ⟨tn, htn⟩
      step with node_fault_spec tn idx n d as ⟨o, ho⟩
      cases o with
      | none =>
        simp only
        step as ⟨idx1, hidx1⟩
        refine ⟨by omega, fun _ k hk => ?_, by simp only [Option.isNone_none, ↓reduceIte]; omega⟩
        by_cases hkj : k = idx.val
        · obtain ⟨hfin, hleaf, hint⟩ := ho rfl
          have htk : t.nodes.val[k]! = tn := by
            rw [hkj, getElem!_pos t.nodes.val idx.val (by omega), htn]
          unfold NodeOk
          rw [htk]
          refine ⟨hfin, hleaf, fun h => ?_⟩
          obtain ⟨h1, h2, h3, h4, h5⟩ := hint h
          exact ⟨h1, by omega, by omega, by omega, by omega⟩
        · exact hall rfl k (by omega)
      | some why =>
        simp only [WP.spec_ok]
        exact ⟨hidx, ⟨fun h => absurd h (by simp), by simp⟩⟩
  · exact ⟨by simp, fun _ k hk => absurd hk (by simp)⟩

/-- `RegressionTree::fault(d)`: where it finds no fault, the tree is one a walk over `d` features
stands on. -/
theorem tree_fault_spec (t : gbdt.RegressionTree) (d : Std.Usize) :
    gbdt.RegressionTree.fault t d ⦃ r => r = none → TreeOk t d.val ⦄ := by
  unfold gbdt.RegressionTree.fault
  simp only
  have hlen : (alloc.vec.Vec.len t.nodes).val = t.nodes.length := alloc.vec.Vec.len_val t.nodes
  by_cases h0 : t.nodes.length = 0
  · rw [if_pos' (scalar_eq_of_val (by simp [h0]))]
    simp [WP.spec_ok]
  · rw [if_neg' (fun h => h0 (by simpa [hlen] using congrArg UScalar.val h))]
    apply WP.spec_mono (tree_fault_loop_spec t d (alloc.vec.Vec.len t.nodes) hlen)
    intro r hr hnone
    exact ⟨by omega, hr hnone⟩

/-- `predict`'s loop: from a node of a tree a walk stands on, over enough features, it reaches a
leaf and returns the tree's nodes and the leaf's index. -/
theorem tree_predict_loop_spec (t : gbdt.RegressionTree) (d : ℕ) (features : Slice F64)
    (ht : TreeOk t d) (hd : d ≤ features.length) (idx : Std.Usize)
    (hidx : idx.val < t.nodes.length) :
    gbdt.RegressionTree.predict_loop t features idx ⦃ r =>
      r.1 = t.nodes ∧ r.2.val < t.nodes.length ∧ (t.nodes.val[r.2.val]!).left.val = 0 ⦄ := by
  unfold gbdt.RegressionTree.predict_loop
  have hnl : t.nodes.length = t.nodes.val.length := rfl
  apply loop.spec_decr_nat (fun (i : Std.Usize) => t.nodes.length - i.val)
    (fun i => i.val < t.nodes.length)
  · intro i hi
    unfold gbdt.RegressionTree.predict_loop.body
    step with alloc.vec.Vec.index_usize_spec as ⟨tn, htn⟩
    have htk : t.nodes.val[i.val]! = tn := by rw [getElem!_pos t.nodes.val i.val (by omega), htn]
    have hok := ht.2 i.val hi
    unfold NodeOk at hok
    rw [htk] at hok
    obtain ⟨_, _, hint⟩ := hok
    by_cases hleaf : tn.left.val = 0
    · rw [if_neg' (by
        rw [bne_iff_ne, ne_eq, not_not]
        exact scalar_eq_of_val (by simp [hleaf]))]
      simp only [WP.spec_ok]
      exact ⟨trivial, hi, by rw [htk]; exact hleaf⟩
    rw [if_pos' (by rw [bne_iff_ne]; intro h; apply hleaf; rw [h]; rfl)]
    obtain ⟨hfeat, hl, hr, hln, hrn⟩ := hint hleaf
    have hfv := core.convert.num.FromUsizeU16.from_val_eq tn.feature
    simp only [lift, bind_ok]
    step with Slice.index_usize_spec as ⟨fl, hfl⟩
    apply WP.spec_bind (Pₘ := fun (u : Std.U16) => i.val < u.val ∧ u.val < t.nodes.length)
    · split
      · simp only [WP.spec_ok]; exact ⟨hl, hln⟩
      · simp only [WP.spec_ok]; exact ⟨hr, hrn⟩
    intro u ⟨hu1, hu2⟩
    have huv := core.convert.num.FromUsizeU16.from_val_eq u
    simp only [WP.spec_ok]
    exact ⟨by rw [huv]; exact hu2, by rw [huv]; omega⟩
  · exact hidx

/-- `RegressionTree::predict(features)`: on a tree a walk over `d` features stands on, given at
least `d` features, it indexes no node or feature out of range, ends, and returns a leaf's value,
which is finite. -/
theorem tree_predict_spec (t : gbdt.RegressionTree) (d : ℕ) (features : Slice F64)
    (ht : TreeOk t d) (hd : d ≤ features.length) :
    gbdt.RegressionTree.predict t features ⦃ v => ∃ k < t.nodes.length,
      (t.nodes.val[k]!).left.val = 0 ∧ v = (t.nodes.val[k]!).value ∧ v.isFinite = true ⦄ := by
  unfold gbdt.RegressionTree.predict
  have hnl : t.nodes.length = t.nodes.val.length := rfl
  apply WP.spec_bind (tree_predict_loop_spec t d features ht hd 0#usize (by simpa using ht.1))
  rintro ⟨v, idx⟩ ⟨hv, hidx, hleaf⟩
  obtain rfl : v = t.nodes := hv
  change idx.val < t.nodes.length at hidx
  change (t.nodes.val[idx.val]!).left.val = 0 at hleaf
  step with alloc.vec.Vec.index_usize_spec as ⟨tn, htn⟩
  have htk : t.nodes.val[idx.val]! = tn := by
    rw [getElem!_pos t.nodes.val idx.val (by omega), htn]
  refine ⟨idx.val, hidx, hleaf, by rw [htk], ?_⟩
  rw [← htk]
  exact (ht.2 idx.val hidx).1

/-- `GbdtMember::predict`'s loop: from a non-NaN sum, adding the leaves of trees a walk over `d`
features stands on, given that many features, it indexes no tree out of range and ends on a sum
that is not NaN (finite leaves only push an overflowed sum further, never against itself). -/
theorem member_predict_loop_spec (trees : alloc.vec.Vec gbdt.RegressionTree) (d : ℕ)
    (features : Slice F64) (ht : ∀ k < trees.length, TreeOk (trees.val[k]!) d)
    (hd : d ≤ features.length) (out : F64) (hout : out.isNaN = false) (i : Std.Usize)
    (hi : i.val ≤ trees.length) :
    gbdt.GbdtMember.predict_loop trees features out i ⦃ v => v.isNaN = false ⦄ := by
  unfold gbdt.GbdtMember.predict_loop
  have hlen : (alloc.vec.Vec.len trees).val = trees.length := alloc.vec.Vec.len_val trees
  apply loop.spec_decr_nat (fun (p : F64 × Std.Usize) => trees.length - p.2.val)
    (fun p => p.1.isNaN = false ∧ p.2.val ≤ trees.length)
  · rintro ⟨o, j⟩ ⟨ho, hj⟩
    dsimp only at ho hj ⊢
    unfold gbdt.GbdtMember.predict_loop.body
    by_cases hlt : j.val < trees.length
    swap
    · rw [if_neg' (by scalar_tac), WP.spec_ok]
      exact ho
    rw [if_pos' (by scalar_tac)]
    step with alloc.vec.Vec.index_usize_spec as ⟨rt, hrt⟩
    have hrk : trees.val[j.val]! = rt := by
      rw [getElem!_pos trees.val j.val (by scalar_tac), hrt]
    apply WP.spec_bind (tree_predict_spec rt d features (hrk ▸ ht j.val hlt) hd)
    rintro fl ⟨_, _, _, _, hfin⟩
    have hsum := IEEEFloat.add_isNaN_of_finite (by decide : 0 < binary64.top) ho hfin
    step
    refine ⟨hsum, ?_, ?_⟩ <;> scalar_tac
  · exact ⟨hout, hi⟩

/-- `GbdtMember::predict(features)`: on a member whose base score is finite and whose trees a walk
over `d` features stands on, given that many features, it indexes no tree, node or feature out of
range, ends, and returns a sum that is not NaN. -/
theorem member_predict_spec (m : gbdt.GbdtMember) (d : ℕ) (features : Slice F64)
    (hbase : m.base_score.isFinite = true)
    (ht : ∀ k < m.trees.length, TreeOk (m.trees.val[k]!) d) (hd : d ≤ features.length) :
    gbdt.GbdtMember.predict m features ⦃ v => v.isNaN = false ⦄ := by
  unfold gbdt.GbdtMember.predict
  have hbaseN : m.base_score.isNaN = false := by
    simp only [IEEEFloat.isFinite, bne_iff_ne, ne_eq] at hbase
    simp [IEEEFloat.isNaN, hbase]
  exact member_predict_loop_spec m.trees d features ht hd m.base_score hbaseN 0#usize
    (by simp)

/-- `RegressionTree::has_split`: terminates without panicking on any tree and returns `true` iff
the tree is non-empty and its root node is an internal split (`left ≠ 0`). -/
theorem tree_has_split_spec (t : gbdt.RegressionTree) :
    gbdt.RegressionTree.has_split t ⦃ b =>
      b = true ↔ 0 < t.nodes.length ∧ (t.nodes.val[0]!).left.val ≠ 0 ⦄ := by
  unfold gbdt.RegressionTree.has_split
  step with alloc.vec.Vec.is_empty.spec as ⟨e, he⟩
  have hnl : t.nodes.length = t.nodes.val.length := rfl
  by_cases hem : t.nodes.length = 0
  · rw [if_pos' (by rw [he]; simpa using hem)]
    simp [WP.spec_ok, hem]
  · rw [if_neg' (by rw [he]; simpa using hem)]
    step with alloc.vec.Vec.index_usize_spec as ⟨tn, htn⟩
    have ht0 : t.nodes.val[0]! = tn := by
      rw [getElem!_pos t.nodes.val 0 (by omega), htn]
    simp only [ht0, bne_iff_ne, ne_eq]
    constructor
    · intro hne
      refine ⟨by omega, fun h0 => hne (scalar_eq_of_val (by simp [h0]))⟩
    · rintro ⟨_, h0⟩ heq
      exact h0 (by simpa using congrArg UScalar.val heq)

/-- `GbdtMember::has_learned_split`'s loop: checks every tree from `i` onward without panicking
and returns `true` iff some tree at or after `i` has an internal root split. -/
theorem member_has_learned_split_loop_spec (m : gbdt.GbdtMember) (i : Std.Usize)
    (hi : i.val ≤ m.trees.length) :
    gbdt.GbdtMember.has_learned_split_loop m i ⦃ b =>
      b = true ↔ ∃ k, i.val ≤ k ∧ k < m.trees.length ∧
        0 < (m.trees.val[k]!).nodes.length ∧ ((m.trees.val[k]!).nodes.val[0]!).left.val ≠ 0 ⦄ := by
  unfold gbdt.GbdtMember.has_learned_split_loop
  have hlen : (alloc.vec.Vec.len m.trees).val = m.trees.length := alloc.vec.Vec.len_val m.trees
  apply loop.spec_decr_nat (fun (j : Std.Usize) => m.trees.length - j.val)
    (fun j => i.val ≤ j.val ∧ j.val ≤ m.trees.length ∧
      ∀ k, i.val ≤ k → k < j.val →
        ¬(0 < (m.trees.val[k]!).nodes.length ∧ ((m.trees.val[k]!).nodes.val[0]!).left.val ≠ 0))
  · intro j ⟨hij, hj, hprev⟩
    unfold gbdt.GbdtMember.has_learned_split_loop.body
    by_cases hlt : j.val < m.trees.length
    swap
    · rw [if_neg' (by scalar_tac), WP.spec_ok]
      simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
      intro k hki hkl hpos hne
      exact hprev k hki (by omega) ⟨hpos, hne⟩
    rw [if_pos' (by scalar_tac)]
    step with alloc.vec.Vec.index_usize_spec as ⟨rt, hrt⟩
    have hrk : m.trees.val[j.val]! = rt := by
      rw [getElem!_pos m.trees.val j.val (by scalar_tac), hrt]
    step with tree_has_split_spec rt as ⟨b, hb⟩
    cases b with
    | true =>
      simp only [↓reduceIte, WP.spec_ok, true_iff]
      obtain ⟨hpos, hne⟩ := hb.mp rfl
      exact ⟨j.val, hij, hlt, hrk ▸ hpos, hrk ▸ hne⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      step as ⟨j1, hj1⟩
      refine ⟨by omega, by omega, fun k hki hkj => ?_, by omega⟩
      by_cases hkeq : k = j.val
      · subst hkeq
        rw [hrk]
        intro hsplit
        have := hb.mpr hsplit
        cases this
      · exact hprev k hki (by omega)
  · exact ⟨le_refl _, hi, fun k h1 h2 => by omega⟩

/-- `GbdtMember::has_learned_split`: terminates without panicking on any member and returns
`true` iff at least one tree in the member has an internal root split. -/
theorem member_has_learned_split_spec (m : gbdt.GbdtMember) :
    gbdt.GbdtMember.has_learned_split m ⦃ b =>
      b = true ↔ ∃ k < m.trees.length,
        0 < (m.trees.val[k]!).nodes.length ∧ ((m.trees.val[k]!).nodes.val[0]!).left.val ≠ 0 ⦄ := by
  unfold gbdt.GbdtMember.has_learned_split
  apply WP.spec_mono (member_has_learned_split_loop_spec m 0#usize (by simp))
  intro b hb
  simpa using hb

/-! ## Which model prices a row -/

/-- The features of a row `priced` or not: all there, all finite, and the flag that says which. -/
def Gate (features : Slice F64) (priced : Bool) : Prop :=
  features.val.length = gbdt.RESIDUAL_FEATURE_COUNT.val ∧
  (∀ x ∈ features.val, core.f64.is_finite x = true) ∧
  ∃ flag, features.val[gbdt.RIME_PRICED_FEATURE_IDX.val]? = some flag ∧
    (flag == (if priced then F64.ofBits 4607182418800017408#64 else F64.ofBits 0#64)) = true

/-- `rime_priced(features)`: what the flag says of a row that is whole, and a fault exactly for one
that is not. -/
theorem rime_priced_spec (features : Slice F64) :
    gbdt.rime_priced features ⦃ r => match r with
      | .Ok priced => Gate features priced
      | .Err _ => ∀ priced, ¬ Gate features priced ⦄ := by
  have hl : (Slice.len features).val = features.val.length := by simp [Slice.len]
  unfold gbdt.rime_priced
  dsimp only
  split
  · rename_i hne
    rw [WP.spec_ok]
    dsimp only
    intro b hg
    rw [bne_iff_ne] at hne
    exact hne (scalar_eq_of_val (by rw [hl]; exact hg.1))
  · rename_i heq
    have hlen : features.val.length = gbdt.RESIDUAL_FEATURE_COUNT.val := by
      rw [bne_iff_ne, not_not] at heq
      rw [← hl, heq]
    unfold gbdt.rime_priced_loop
    apply loop.spec_decr_nat (fun i : Std.Usize => features.val.length - i.val)
      (fun i => i.val ≤ features.val.length ∧ ∀ (k : ℕ) (h : k < features.val.length), k < i.val →
        core.f64.is_finite features.val[k] = true)
    · rintro i ⟨hi, hall⟩
      unfold gbdt.rime_priced_loop.body
      dsimp only
      by_cases hin : i.val < features.val.length
      · rw [if_pos' (len_lt.mpr hin)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        simp only [lift, bind_ok]
        by_cases hf : core.f64.is_finite x = true
        · rw [if_pos' hf]
          step with Usize.add_spec as ⟨i2, hi2⟩
          refine ⟨by omega, fun k hk hki => ?_, by omega⟩
          rcases Nat.lt_or_ge k i.val with h | h
          · exact hall k hk h
          · have hki' : k = i.val := by omega
            subst hki'
            rw [← hx]; exact hf
        · rw [if_neg' hf, WP.spec_ok]
          dsimp only
          intro b hg
          exact hf (hg.2.1 x (by rw [hx]; exact List.getElem_mem _))
      · rw [if_neg' (fun h => hin (len_lt.mp h))]
        have hidx : gbdt.RIME_PRICED_FEATURE_IDX.val < features.val.length := by
          rw [hlen]; simp [gbdt.RIME_PRICED_FEATURE_IDX, gbdt.RESIDUAL_FEATURE_COUNT]
        have hfin : ∀ x ∈ features.val, core.f64.is_finite x = true := by
          intro x hx
          obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hx
          exact hall k hk (by omega)
        step with Slice.index_usize_spec as ⟨flag, hflag⟩
        have hat : features.val[gbdt.RIME_PRICED_FEATURE_IDX.val]? = some flag := by
          rw [List.getElem?_eq_getElem hidx, hflag]
        by_cases h1 : (flag == F64.ofBits 4607182418800017408#64) = true
        · rw [if_pos' h1, WP.spec_ok]
          exact ⟨hlen, hfin, flag, hat, h1⟩
        · rw [if_neg' h1]
          by_cases h0 : (flag == F64.ofBits 0#64) = true
          · rw [if_pos' h0, WP.spec_ok]
            exact ⟨hlen, hfin, flag, hat, h0⟩
          · rw [if_neg' h0, WP.spec_ok]
            dsimp only
            rintro b ⟨_, _, flag', hat', he⟩
            rw [hat, Option.some.injEq] at hat'
            subst hat'
            cases b with
            | true => exact h1 he
            | false => exact h0 he
    · exact ⟨by simp, fun k _ h => by simp at h⟩

end Rime.Facts
