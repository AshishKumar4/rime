import Rime.Cute.Hierarchy
import Rime.Cute.Swizzle
import Rime.Cute.Mma

/-!
# Formal Aeneas proofs for `AxisProjection::size`, `IntTuple` constructors/`depth`/`clone_tree`,
`ComposedLayout`, `TiledMma::accum_layout`, and `Layout::{mode, select, eval_modes}` (`rime-cute`)
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-! ## `AxisProjection::size`, `IntTuple` constructors/`depth`/`clone_tree`, `ComposedLayout`, and `TiledMma::accum_layout` -/

local instance : Inhabited layout.IntTuple := ⟨.Leaf 0#u64⟩
local instance : Inhabited layout.Layout := ⟨{ shape := .Leaf 0#u64, stride := .Leaf 0#u64 }⟩

/-- `AxisProjection::size` returns the exact precomputed codomain extent. -/
theorem axis_projection_size_spec (p : layout.AxisProjection) :
    layout.AxisProjection.size p ⦃ s => s = p.codomain_size ⦄ := by
  simp [layout.AxisProjection.size, WP.spec_ok]

/-- `IntTuple::leaf` wraps a scalar extent or stride in a leaf node. -/
theorem int_tuple_leaf_spec (v : U64) :
    layout.IntTuple.leaf v ⦃ t => t = .Leaf v ⦄ := by
  simp [layout.IntTuple.leaf, WP.spec_ok]

/-- `IntTuple::tuple` wraps a vector of child nodes in a tuple node. -/
theorem int_tuple_tuple_spec (items : alloc.vec.Vec layout.IntTuple) :
    layout.IntTuple.tuple items ⦃ t => t = .Tuple items ⦄ := by
  simp [layout.IntTuple.tuple, WP.spec_ok]

/-- `IntTuple::rank` returns `1` for a leaf and child count for a tuple. -/
theorem int_tuple_rank_spec (self : layout.IntTuple) :
    layout.IntTuple.rank self ⦃ r =>
      match self with
      | .Leaf _ => r.val = 1
      | .Tuple v => r.val = v.val.length ⦄ := by
  unfold layout.IntTuple.rank
  cases self <;> simp [alloc.vec.Vec.len, WP.spec_ok]

mutual
/-- Mathematical nesting depth of an `IntTuple` (`0` for `Leaf`, `1 + max child depth` for `Tuple`). -/
def intTupleDepth : layout.IntTuple → ℕ
  | .Leaf _ => 0
  | .Tuple v => 1 + intTupleListMaxDepth v.val
termination_by t => sizeOf t
decreasing_by exact Nat.lt_trans (vec_val_sizeOf_lt v) (by simp)

/-- Maximum nesting depth over a list of `IntTuple` children (`0` when empty). -/
def intTupleListMaxDepth : List layout.IntTuple → ℕ
  | [] => 0
  | x :: xs => max (intTupleDepth x) (intTupleListMaxDepth xs)
termination_by l => sizeOf l
decreasing_by
  · simp_wf; omega
  · simp_wf
end

theorem intTupleDepth_leaf (v : U64) : intTupleDepth (.Leaf v) = 0 := by
  unfold intTupleDepth; rfl

theorem intTupleDepth_tuple (v : alloc.vec.Vec layout.IntTuple) :
    intTupleDepth (.Tuple v) = 1 + intTupleListMaxDepth v.val := by
  conv_lhs => unfold intTupleDepth

theorem intTupleListMaxDepth_nil : intTupleListMaxDepth [] = 0 := by
  unfold intTupleListMaxDepth; rfl

theorem intTupleListMaxDepth_cons (x : layout.IntTuple) (xs : List layout.IntTuple) :
    intTupleListMaxDepth (x :: xs) = max (intTupleDepth x) (intTupleListMaxDepth xs) := by
  conv_lhs => unfold intTupleListMaxDepth

private theorem intTupleListMaxDepth_singleton (x : layout.IntTuple) :
    intTupleListMaxDepth [x] = intTupleDepth x := by
  rw [intTupleListMaxDepth_cons, intTupleListMaxDepth_nil]; omega

private theorem intTupleListMaxDepth_append (l₁ l₂ : List layout.IntTuple) :
    intTupleListMaxDepth (l₁ ++ l₂) = max (intTupleListMaxDepth l₁) (intTupleListMaxDepth l₂) := by
  induction l₁ with
  | nil => rw [List.nil_append, intTupleListMaxDepth_nil, Nat.zero_max]
  | cons x xs ih =>
    rw [List.cons_append, intTupleListMaxDepth_cons, intTupleListMaxDepth_cons, ih, Nat.max_assoc]

private theorem intTupleDepth_le_listMax {x : layout.IntTuple} {l : List layout.IntTuple}
    (hx : x ∈ l) : intTupleDepth x ≤ intTupleListMaxDepth l := by
  induction l with
  | nil => contradiction
  | cons y ys ih =>
    rw [intTupleListMaxDepth_cons]
    rcases List.mem_cons.mp hx with rfl | hmem
    · exact Nat.le_max_left _ _
    · exact le_trans (ih hmem) (Nat.le_max_right _ _)

private theorem int_tuple_depth_range_aux
    (items : Slice layout.IntTuple)
    (hsub : ∀ x ∈ items.val, layout.IntTuple.depth x ⦃ d => d.val = intTupleDepth x ⦄) :
    ∀ (w : ℕ) (lo hi : Usize),
      lo.val ≤ hi.val →
      hi.val ≤ items.val.length →
      hi.val - lo.val = w →
      layout.IntTuple.depth_range items lo hi ⦃ d =>
        d.val = intTupleListMaxDepth (listSlice items.val lo.val hi.val) ⦄ := by
  intro w
  induction w using Nat.strong_induction_on with
  | ind w ih =>
    intro lo hi hlh hhi hw
    rw [layout.IntTuple.depth_range]
    step as ⟨len, hlen⟩
    by_cases h0 : len = 0#usize
    · rw [ite_eq_left h0, WP.spec_ok]
      have heq : lo.val = hi.val := by have := congrArg UScalar.val h0; change len.val = 0 at this; omega
      rw [listSlice_empty items.val heq, intTupleListMaxDepth_nil]; rfl
    · rw [ite_eq_right h0]
      by_cases h1 : len = 1#usize
      · rw [ite_eq_left h1]
        have hlt : lo.val < items.val.length := by
          have := congrArg UScalar.val h1; change len.val = 1 at this; omega
        have hhi1 : hi.val = lo.val + 1 := by
          have := congrArg UScalar.val h1; change len.val = 1 at this; omega
        step with Slice.index_usize_spec as ⟨it, hit⟩
        have hmem : it ∈ items.val := by rw [hit]; exact List.getElem_mem hlt
        apply WP.spec_mono (hsub it hmem)
        intro d hd
        rw [hhi1, listSlice_singleton items.val hlt, intTupleListMaxDepth_singleton,
          getElem!_pos items.val lo.val hlt, ← hit, hd]
      · rw [ite_eq_right h1]
        have hw2 : 2 ≤ w := by
          have hn0 : len.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
          have hn1 : len.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
          omega
        step as ⟨half, hhalf⟩
        step as ⟨mid, hmid⟩
        have hmid_lo : lo.val ≤ mid.val := by omega
        have hmid_hi : mid.val ≤ hi.val := by omega
        have hleft_lt : mid.val - lo.val < w := by omega
        have hright_lt : hi.val - mid.val < w := by omega
        apply WP.spec_bind (ih (mid.val - lo.val) hleft_lt lo mid hmid_lo (by omega) rfl)
        intro a ha
        apply WP.spec_bind (ih (hi.val - mid.val) hright_lt mid hi hmid_hi hhi rfl)
        intro b hb
        rw [listSlice_split items.val hmid_lo hmid_hi, intTupleListMaxDepth_append]
        by_cases hgt : a > b
        · rw [ite_eq_left hgt, WP.spec_ok]
          have hlt_ba : b.val < a.val := (UScalar.lt_equiv b a).mp hgt
          rw [ha, hb] at hlt_ba; rw [ha]; omega
        · rw [ite_eq_right hgt, WP.spec_ok]
          have hle_ab : a.val ≤ b.val := by
            have := mt (UScalar.lt_equiv b a).mpr hgt; omega
          rw [ha, hb] at hle_ab; rw [hb]; omega

/-- `IntTuple::depth` computes the exact mathematical nesting depth `intTupleDepth self` for
every `IntTuple` whose depth fits `usize`. -/
theorem int_tuple_depth_spec (self : layout.IntTuple)
    (hfit : intTupleDepth self ≤ Usize.max) :
    layout.IntTuple.depth self ⦃ d => d.val = intTupleDepth self ⦄ := by
  have aux : ∀ n (t : layout.IntTuple), sizeOf t ≤ n → intTupleDepth t ≤ Usize.max →
      layout.IntTuple.depth t ⦃ d => d.val = intTupleDepth t ⦄ := by
    intro n
    induction n with
    | zero => intro t hsz; cases t <;> simp at hsz
    | succ k ih =>
      intro t hsz hft
      rw [layout.IntTuple.depth.eq_def]
      cases t with
      | Leaf v => simp only [WP.spec_ok, intTupleDepth_leaf]; rfl
      | Tuple v =>
        have hderef : (alloc.vec.Vec.deref v).val = v.val := by simp [alloc.vec.Vec.deref]
        have hlen_v : (alloc.vec.Vec.len v).val = v.val.length := by simp [alloc.vec.Vec.len]
        have hsub : ∀ x ∈ (alloc.vec.Vec.deref v).val,
            layout.IntTuple.depth x ⦃ d => d.val = intTupleDepth x ⦄ := by
          intro x hx
          rw [hderef] at hx
          have hszx : sizeOf x ≤ k :=
            Nat.le_of_lt_succ (Nat.lt_of_lt_of_le (mem_sizeOf_lt_tuple v x hx) hsz)
          have hdx : intTupleDepth x ≤ Usize.max := by
            have hle := intTupleDepth_le_listMax hx
            rw [intTupleDepth_tuple] at hft; omega
          exact ih x hszx hdx
        apply WP.spec_bind (int_tuple_depth_range_aux (alloc.vec.Vec.deref v) hsub
          v.val.length 0#usize (alloc.vec.Vec.len v) (Nat.zero_le _) (by rw [hderef, hlen_v])
          (by rw [hlen_v]; rfl))
        intro i1 hi1
        have hfull : listSlice (alloc.vec.Vec.deref v).val (0#usize).val (alloc.vec.Vec.len v).val = v.val := by
          rw [hderef, hlen_v]; exact listSlice_full v.val
        rw [hfull] at hi1
        have hadd : (1#usize).val + i1.val ≤ Usize.max := by
          rw [hi1]; rw [intTupleDepth_tuple] at hft; exact hft
        apply WP.spec_mono (Usize.add_spec hadd)
        intro d hd
        rw [hd, hi1, intTupleDepth_tuple]; rfl
  exact aux (sizeOf self) self le_rfl hfit

private theorem listN_toList_length {α : Type} : ∀ {n : ℕ} (a : Data.ListN.ListN α n),
    a.toList.length = n
  | 0, .nil => rfl
  | _ + 1, .cons _ xs => by simp [Data.ListN.ListN.toList, listN_toList_length xs]

private theorem listN_toList_inj {α : Type} : ∀ {n : ℕ} {a b : Data.ListN.ListN α n},
    a.toList = b.toList → a = b
  | 0, .nil, .nil, _ => rfl
  | _ + 1, .cons x xs, .cons y ys, h => by
    simp only [Data.ListN.ListN.toList, List.cons.injEq] at h
    rw [h.1, listN_toList_inj h.2]

private theorem vec_eq_of_val_eq {α : Type} {a b : alloc.vec.Vec α} (h : a.val = b.val) : a = b := by
  rcases a with ⟨⟨la, xa, ba⟩⟩
  rcases b with ⟨⟨lb, xb, bb⟩⟩
  have hval : xa.toList = xb.toList := h
  have hlen : la = lb := by
    rw [← listN_toList_length xa, ← listN_toList_length xb, hval]
  subst hlen
  have hx : xa = xb := listN_toList_inj hval
  subst hx
  rfl

private theorem int_tuple_clone_range_aux
    (items : Slice layout.IntTuple)
    (hsub : ∀ x ∈ items.val, layout.IntTuple.clone_tree x ⦃ r => r = x ⦄) :
    ∀ (w : ℕ) (lo hi : Usize) (out : alloc.vec.Vec layout.IntTuple),
      lo.val ≤ hi.val →
      hi.val ≤ items.val.length →
      hi.val - lo.val = w →
      out.val.length + w ≤ Usize.max →
      layout.IntTuple.clone_range items lo hi out ⦃ out' =>
        out'.val = out.val ++ listSlice items.val lo.val hi.val ⦄ := by
  intro w
  induction w using Nat.strong_induction_on with
  | ind w ih =>
    intro lo hi out hlh hhi hw hcap
    rw [layout.IntTuple.clone_range]
    step as ⟨len, hlen⟩
    by_cases h0 : len = 0#usize
    · rw [ite_eq_left h0, WP.spec_ok]
      have heq : lo.val = hi.val := by have := congrArg UScalar.val h0; change len.val = 0 at this; omega
      rw [listSlice_empty items.val heq, List.append_nil]
    · rw [ite_eq_right h0]
      by_cases h1 : len = 1#usize
      · rw [ite_eq_left h1]
        have hlt : lo.val < items.val.length := by
          have := congrArg UScalar.val h1; change len.val = 1 at this; omega
        have hhi1 : hi.val = lo.val + 1 := by
          have := congrArg UScalar.val h1; change len.val = 1 at this; omega
        step with Slice.index_usize_spec as ⟨it, hit⟩
        have hmem : it ∈ items.val := by rw [hit]; exact List.getElem_mem hlt
        apply WP.spec_bind (hsub it hmem)
        rintro it1 rfl
        have hroom : out.val.length < Usize.max := by omega
        step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
        rw [hout1, hhi1, listSlice_singleton items.val hlt, getElem!_pos items.val lo.val hlt, ← hit]
      · rw [ite_eq_right h1]
        have hw2 : 2 ≤ w := by
          have hn0 : len.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
          have hn1 : len.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
          omega
        step as ⟨half, hhalf⟩
        step as ⟨mid, hmid⟩
        have hmid_lo : lo.val ≤ mid.val := by omega
        have hmid_hi : mid.val ≤ hi.val := by omega
        have hleft_lt : mid.val - lo.val < w := by omega
        have hright_lt : hi.val - mid.val < w := by omega
        apply WP.spec_bind (ih (mid.val - lo.val) hleft_lt lo mid out hmid_lo (by omega) rfl (by omega))
        intro out1 hout1
        have hlen1 : out1.val.length = out.val.length + (mid.val - lo.val) := by
          rw [hout1, List.length_append, listSlice_length items.val (by omega)]
        apply WP.spec_mono (ih (hi.val - mid.val) hright_lt mid hi out1 hmid_hi hhi rfl (by omega))
        intro out2 hout2
        rw [hout2, hout1, List.append_assoc, listSlice_split items.val hmid_lo hmid_hi]

/-- `IntTuple::clone_tree` reproduces any `IntTuple` identically in `O(log N)` stack depth. -/
theorem int_tuple_clone_tree_spec (self : layout.IntTuple) :
    layout.IntTuple.clone_tree self ⦃ r => r = self ⦄ := by
  have aux : ∀ n (t : layout.IntTuple), sizeOf t ≤ n →
      layout.IntTuple.clone_tree t ⦃ r => r = t ⦄ := by
    intro n
    induction n with
    | zero => intro t hsz; cases t <;> simp at hsz
    | succ k ih =>
      intro t hsz
      rw [layout.IntTuple.clone_tree.eq_def]
      cases t with
      | Leaf v => rw [WP.spec_ok]
      | Tuple items =>
        have hderef : (alloc.vec.Vec.deref items).val = items.val := by simp [alloc.vec.Vec.deref]
        have hlen_i : (alloc.vec.Vec.len items).val = items.val.length := by simp [alloc.vec.Vec.len]
        have hsub : ∀ x ∈ (alloc.vec.Vec.deref items).val,
            layout.IntTuple.clone_tree x ⦃ r => r = x ⦄ := by
          intro x hx
          rw [hderef] at hx
          exact ih x (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le (mem_sizeOf_lt_tuple items x hx) hsz))
        have hcap : (alloc.vec.Vec.with_capacity layout.IntTuple (alloc.vec.Vec.len items)).val.length +
            items.val.length ≤ Usize.max := by
          simp [alloc.vec.Vec.with_capacity]
        apply WP.spec_bind (int_tuple_clone_range_aux (alloc.vec.Vec.deref items) hsub
          items.val.length 0#usize (alloc.vec.Vec.len items)
          (alloc.vec.Vec.with_capacity layout.IntTuple (alloc.vec.Vec.len items))
          (Nat.zero_le _) (by rw [hderef, hlen_i]) (by rw [hlen_i]; rfl) hcap)
        intro out1 hout1
        rw [WP.spec_ok]
        have hfull : listSlice (alloc.vec.Vec.deref items).val (0#usize).val (alloc.vec.Vec.len items).val = items.val := by
          rw [hderef, hlen_i]; exact listSlice_full items.val
        rw [hfull] at hout1
        simp [alloc.vec.Vec.with_capacity] at hout1
        rw [vec_eq_of_val_eq hout1]
  exact aux (sizeOf self) self le_rfl

/-- `ComposedLayout::new` constructs the exact `(swizzle, offset, layout)` record. -/
theorem composed_layout_new_spec (swz : swizzle.Swizzle) (offset : U64) (l : layout.Layout) :
    swizzle.ComposedLayout.new swz offset l ⦃ cl =>
      cl = { swizzle := swz, offset, layout := l } ⦄ := by
  simp [swizzle.ComposedLayout.new, WP.spec_ok]

/-- `ComposedLayout::crd2idx` characterizes every error variant (`CongruenceMismatch`, `ZeroExtent`,
`Overflow`) and on `Ok addr` computes `swizzle(offset + crd2idx(layout, idx))` with exact
involution recovery `swizzle(addr) = offset + crd2idx(layout, idx)`. -/
theorem composed_layout_crd2idx_spec (self : swizzle.ComposedLayout) (idx : U64)
    (hswz : SwizzleOk self.swizzle)
    (hs_fit : (intTupleLeaves self.layout.shape).length ≤ Usize.max) :
    swizzle.ComposedLayout.crd2idx self idx ⦃ r =>
      let lin := self.offset.val +
        crd2idxPrefix (layoutFlatModes self.layout) idx.val (layoutFlatModes self.layout).length
      match r with
      | .Err .CongruenceMismatch =>
          intTupleCongruent self.layout.shape self.layout.stride = false
      | .Err .ZeroExtent =>
          intTupleCongruent self.layout.shape self.layout.stride = true ∧
          ∃ x ∈ intTupleLeaves self.layout.shape, x.val = 0
      | .Err .Overflow =>
          LayoutOk self.layout ∧
          U64.max < lin
      | .Err _ => False
      | .Ok addr =>
          LayoutOk self.layout ∧
          lin ≤ U64.max ∧
          addr.val = swizzleNat self.swizzle.bits.val self.swizzle.base.val self.swizzle.shift.val lin ∧
          swizzleNat self.swizzle.bits.val self.swizzle.base.val self.swizzle.shift.val addr.val = lin ⦄ := by
  unfold swizzle.ComposedLayout.crd2idx
  apply WP.spec_bind (layout_crd2idx_spec self.layout idx hs_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e with
    | ZeroExtent =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact hr1
    | Overflow =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact ⟨hr1.1, by omega⟩
    | CongruenceMismatch =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact hr1
    | _ => exact False.elim hr1
  | Ok lin0 =>
    obtain ⟨hlok, hlin0, _⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, lift]
    cases hadd : U64.checked_add self.offset lin0 with
    | none =>
      simp [core.option.Option.ok_or, bind_ok,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      have hov := u64_checked_add_none hadd
      exact ⟨hlok, by rw [← hlin0]; exact hov⟩
    | some shifted =>
      have hsh := u64_checked_add_some hadd
      have hsh_le : shifted.val ≤ U64.max := by scalar_tac
      simp [core.option.Option.ok_or, bind_ok]
      apply WP.spec_bind (swizzle_apply_u64_spec self.swizzle hswz shifted)
      rintro addr ⟨haddr, hinv, _, _⟩
      rw [WP.spec_ok]
      refine ⟨hlok, by rw [← hlin0, ← hsh]; exact hsh_le, ?_, ?_⟩
      · rw [← hlin0, ← hsh]; exact haddr
      · rw [← hlin0, ← hsh]; exact hinv

/-- `TiledMma::accum_layout` builds the exact 2D row-major `(tile_m, tile_n)` accumulator `Layout`
with `size = cosize = tile_m * tile_n` and `strides = [tile_n, 1]`: returns `Err Overflow` iff
`tile_mnk` overflows `u32`, `Err ZeroExtent` iff `tile_mnk` succeeds and `tile_m = 0 ∨ tile_n = 0`,
and is guaranteed `Ok` on every valid representable `TiledMma` (since `u32::MAX * u32::MAX < u64::MAX`). -/
theorem tiled_mma_accum_layout_spec (self : mma.TiledMma) :
    mma.TiledMma.accum_layout self ⦃ r =>
      let tm := self.atom.m.val * (self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val
      let tn := self.atom.n.val * (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val
      let tk := self.atom.k.val * (self.atom_grid.val[2]!).val * (self.val_reps.val[2]!).val
      match r with
      | .Err .Overflow =>
          U32.max < self.atom.m.val * (self.atom_grid.val[0]!).val ∨ U32.max < tm ∨
          U32.max < self.atom.n.val * (self.atom_grid.val[1]!).val ∨ U32.max < tn ∨
          U32.max < self.atom.k.val * (self.atom_grid.val[2]!).val ∨ U32.max < tk
      | .Err .ZeroExtent =>
          self.atom.m.val * (self.atom_grid.val[0]!).val ≤ U32.max ∧ tm ≤ U32.max ∧
          self.atom.n.val * (self.atom_grid.val[1]!).val ≤ U32.max ∧ tn ≤ U32.max ∧
          self.atom.k.val * (self.atom_grid.val[2]!).val ≤ U32.max ∧ tk ≤ U32.max ∧
          (tm = 0 ∨ tn = 0)
      | .Err _ => False
      | .Ok l =>
          LayoutOk l ∧ 0 < tm ∧ 0 < tn ∧
          self.atom.m.val * (self.atom_grid.val[0]!).val ≤ U32.max ∧ tm ≤ U32.max ∧
          self.atom.n.val * (self.atom_grid.val[1]!).val ≤ U32.max ∧ tn ≤ U32.max ∧
          self.atom.k.val * (self.atom_grid.val[2]!).val ≤ U32.max ∧ tk ≤ U32.max ∧
          (layoutFlatModes l).length = 2 ∧
          ((layoutFlatModes l)[0]!).shape.val = tm ∧
          ((layoutFlatModes l)[0]!).stride.val = tn ∧
          ((layoutFlatModes l)[1]!).shape.val = tn ∧
          ((layoutFlatModes l)[1]!).stride.val = 1 ∧
          modeListSize (layoutFlatModes l) = tm * tn ∧
          modeListCosize (layoutFlatModes l) = tm * tn ⦄ := by
  unfold mma.TiledMma.accum_layout
  apply WP.spec_bind (tiled_mma_tile_mnk_spec self)
  intro o ho
  cases o with
  | none =>
    simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    simpa using ho
  | some arr =>
    obtain ⟨hm1, htm_le, hn1, htn_le, hk1, htk_le, htm_eq, htn_eq, htk_eq⟩ := ho
    simp only [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step with Array.index_usize_spec as ⟨tm_u, htm_u⟩
    step with Array.index_usize_spec as ⟨tn_u, htn_u⟩
    have htm_v : tm_u.val = self.atom.m.val * (self.atom_grid.val[0]!).val * (self.val_reps.val[0]!).val := by
      rw [← htm_eq, getElem!_pos arr.val 0 (by simp), htm_u]
    have htn_v : tn_u.val = self.atom.n.val * (self.atom_grid.val[1]!).val * (self.val_reps.val[1]!).val := by
      rw [← htn_eq, getElem!_pos arr.val 1 (by simp), htn_u]
    simp only [lift, bind_ok]
    set s := Array.to_slice (Array.make 2#usize [UScalar.cast .U64 tm_u, UScalar.cast .U64 tn_u])
    have hs_val : s.val = [UScalar.cast .U64 tm_u, UScalar.cast .U64 tn_u] := by
      simp [s, Array.to_slice, Array.make]
    have hs_len : s.length = 2 := by show s.val.length = 2; rw [hs_val]; rfl
    have hcast_m : (UScalar.cast .U64 tm_u).val = tm_u.val := by scalar_tac
    have hcast_n : (UScalar.cast .U64 tn_u).val = tn_u.val := by scalar_tac
    have hcs1 : compactStrideNat s.val true 1 = tn_u.val := by
      simp [compactStrideNat, hs_val, hcast_n]
    have hcs2 : compactStrideNat s.val true 2 = tn_u.val * tm_u.val := by
      simp [compactStrideNat, hs_val, hcast_m, hcast_n]
    have hmax_prod : tn_u.val * tm_u.val ≤ U64.max := by
      have hm32 : tm_u.val ≤ 4294967295 := by rw [← U32.max_eq]; scalar_tac
      have hn32 : tn_u.val ≤ 4294967295 := by rw [← U32.max_eq]; scalar_tac
      have h1 : tn_u.val * tm_u.val ≤ 4294967295 * 4294967295 := Nat.mul_le_mul hn32 hm32
      rw [U64.max_eq]; omega
    apply WP.spec_mono (layout_row_major_spec s)
    intro r2 hr2
    cases r2 with
    | Err e =>
      cases e with
      | ZeroExtent =>
        obtain ⟨k, hk, _, hzk⟩ := hr2
        have hk2 : k = 0 ∨ k = 1 := by rw [hs_val] at hk; simp at hk; omega
        refine ⟨hm1, htm_le, hn1, htn_le, hk1, htk_le, ?_⟩
        rcases hk2 with rfl | rfl
        · simp [hs_val, hcast_n] at hzk; exact Or.inr (by omega)
        · simp [hs_val, hcast_m] at hzk; exact Or.inl (by omega)
      | Overflow =>
        obtain ⟨k, hk, _, hok⟩ := hr2
        have hk2 : k = 0 ∨ k = 1 := by rw [hs_val] at hk; simp at hk; omega
        rcases hk2 with rfl | rfl
        · rw [hcs1] at hok; have : tn_u.val ≤ U32.max := by scalar_tac
          rw [U32.max_eq] at this; rw [U64.max_eq] at hok; omega
        · rw [hcs2] at hok; omega
      | _ => exact False.elim hr2
    | Ok l =>
      obtain ⟨hlok, hpref, hcos, _, hdet⟩ := hr2
      obtain ⟨hlen2, hks⟩ := hdet (by omega)
      have hk0 := hks 0 (by omega)
      have hks1 := hks 1 (by omega)
      have hlen_l : (layoutFlatModes l).length = 2 := by rw [hlen2, hs_len]
      have hm0 : ((layoutFlatModes l)[0]!).shape.val = tm_u.val ∧
          ((layoutFlatModes l)[0]!).stride.val = tn_u.val := by
        rw [hcs1] at hks1
        simpa [hs_len, hs_val, hcast_m] using
          And.intro (congrArg UScalar.val hks1.1) hks1.2
      have hm1_m : ((layoutFlatModes l)[1]!).shape.val = tn_u.val ∧
          ((layoutFlatModes l)[1]!).stride.val = 1 := by
        simpa [hs_len, hs_val, hcast_n, compactStrideNat] using
          And.intro (congrArg UScalar.val hk0.1) hk0.2
      have hsz_l : modeListSize (layoutFlatModes l) = tm_u.val * tn_u.val := by
        cases hms : layoutFlatModes l with
        | nil => rw [hms] at hlen_l; simp at hlen_l
        | cons a rest =>
          cases rest with
          | nil => rw [hms] at hlen_l; simp at hlen_l
          | cons b tail =>
            cases tail with
            | cons _ _ => rw [hms] at hlen_l; simp at hlen_l
            | nil =>
              rw [hms] at hm0 hm1_m
              simp only [List.getElem!_cons_zero, List.getElem!_cons_succ] at hm0 hm1_m
              simp [modeListSize, hm0.1, hm1_m.1]
      have hp0 := (hpref 0 (by rw [hs_len]; decide)).1
      have hp1 := (hpref 1 (by rw [hs_len]; decide)).1
      simp [hs_val, hcast_n, hcast_m] at hp0 hp1
      refine ⟨hlok, by omega, by omega, hm1, htm_le, hn1, htn_le, hk1, htk_le, hlen_l,
        by rw [hm0.1, htm_v], by rw [hm0.2, htn_v], by rw [hm1_m.1, htn_v], hm1_m.2,
        by rw [hsz_l, htm_v, htn_v], by rw [hcos, hsz_l, htm_v, htn_v]⟩

/-! ## Hierarchical `Layout::{mode, select, eval_modes}` -/

/-- Top-level rank of a hierarchical `Layout`. -/
def layoutRankNat (self : layout.Layout) : ℕ :=
  match self.shape with
  | .Leaf _ => 1
  | .Tuple v => v.val.length

/-- Pure top-level child extraction `self.mode(idx)`. -/
def layoutModeAt (self : layout.Layout) (idx : ℕ) : Option layout.Layout :=
  match self.shape, self.stride with
  | .Leaf s, .Leaf d => if idx = 0 then some { shape := .Leaf s, stride := .Leaf d } else none
  | .Tuple sv, .Tuple dv =>
      if sv.val.length = dv.val.length ∧ idx < sv.val.length then
        some { shape := sv.val[idx]!, stride := dv.val[idx]! }
      else none
  | _, _ => none

/-- Exact error characterization of `Layout::mode`. -/
def LayoutModeErrorSpec (self : layout.Layout) (idx : ℕ) : layout.LayoutError → Prop
  | .CongruenceMismatch => intTupleCongruent self.shape self.stride = false
  | .OutOfBounds => intTupleCongruent self.shape self.stride = true ∧ layoutRankNat self ≤ idx
  | .ZeroExtent =>
      intTupleCongruent self.shape self.stride = true ∧
      ∃ sub, layoutModeAt self idx = some sub ∧ ∃ x ∈ intTupleLeaves sub.shape, x.val = 0
  | _ => False

/-- `Layout::mode` characterizes every error variant (`CongruenceMismatch`, `OutOfBounds`,
`ZeroExtent`) after full structural congruence validation and on `Ok sub` returns the exact valid
`LayoutOk` top-level child `layoutModeAt`. -/
theorem layout_mode_spec (self : layout.Layout) (mode_idx : Usize)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.mode self mode_idx ⦃ r =>
      match r with
      | .Err e => LayoutModeErrorSpec self mode_idx.val e
      | .Ok sub =>
          intTupleCongruent self.shape self.stride = true ∧
          LayoutOk sub ∧ layoutModeAt self mode_idx.val = some sub ⦄ := by
  unfold layout.Layout.mode
  apply WP.spec_bind (layout_check_congruent_spec self)
  intro rc hrc
  cases rc with
  | Err e =>
    obtain ⟨rfl, hnc⟩ := hrc
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok,
      LayoutModeErrorSpec, hnc]
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    rcases self with ⟨sh, st⟩
    dsimp only at hrc hs_fit ⊢
    cases sh with
    | Leaf s =>
      cases st with
      | Leaf d =>
        by_cases h0 : mode_idx = 0#usize
        · rw [ite_eq_left h0]
          have hv0 : mode_idx.val = 0 := by rw [h0]; rfl
          apply WP.spec_mono (layout_new_spec (.Leaf s) (.Leaf d) hs_fit)
          intro r hr
          cases r with
          | Err e =>
            cases e with
            | CongruenceMismatch => rw [hrc] at hr; exact nomatch hr
            | ZeroExtent =>
              exact ⟨hrc, { shape := .Leaf s, stride := .Leaf d }, by simp [layoutModeAt, hv0], hr.2⟩
            | _ => exact False.elim hr
          | Ok sub =>
            obtain ⟨hlok, rfl⟩ := hr
            exact ⟨hrc, hlok, by simp [layoutModeAt, hv0]⟩
        · rw [ite_eq_right h0, WP.spec_ok]
          have hne0 : mode_idx.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
          exact ⟨hrc, by simp [layoutRankNat]; omega⟩
      | Tuple dv =>
        rw [intTupleCongruent_leaf_tuple] at hrc; exact nomatch hrc
    | Tuple sv =>
      cases st with
      | Leaf d =>
        rw [intTupleCongruent_tuple_leaf] at hrc; exact nomatch hrc
      | Tuple dv =>
        dsimp only
        have hcong_td := hrc
        rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq] at hcong_td
        obtain ⟨hlv, hlist⟩ := hcong_td
        by_cases hoob : mode_idx ≥ alloc.vec.Vec.len sv
        · rw [ite_eq_left hoob, WP.spec_ok]
          have hge : sv.val.length ≤ mode_idx.val := by
            have := (UScalar.le_equiv (alloc.vec.Vec.len sv) mode_idx).mp hoob
            simpa [alloc.vec.Vec.len] using this
          exact ⟨hrc, by simp [layoutRankNat, hge]⟩
        · rw [ite_eq_right hoob]
          have hlt : mode_idx.val < sv.val.length := by
            have hsv_len : sv.length = sv.val.length := rfl
            have := mt (UScalar.le_equiv (alloc.vec.Vec.len sv) mode_idx).mpr hoob
            simp only [alloc.vec.Vec.len_val] at this; omega
          have hlt_d : mode_idx.val < dv.val.length := by omega
          step with alloc.vec.Vec.index_usize_spec as ⟨it_s, hits⟩
          apply WP.spec_bind (int_tuple_clone_tree_spec it_s)
          intro it1 hit1; subst it1
          step with alloc.vec.Vec.index_usize_spec as ⟨it_d, hitd⟩
          apply WP.spec_bind (int_tuple_clone_tree_spec it_d)
          intro it3 hit3; subst it3
          have hsub_cong : intTupleCongruent it_s it_d = true := by
            rw [hits, hitd]; exact intTupleListCongruent_getElem sv.val dv.val hlv hlist mode_idx.val hlt
          have hsub_fit : (intTupleLeaves it_s).length ≤ Usize.max := by
            rw [intTupleLeaves_tuple] at hs_fit
            have hmem : it_s ∈ sv.val := by rw [hits]; exact List.getElem_mem hlt
            have hle : ∀ (l : List layout.IntTuple), it_s ∈ l →
                (intTupleLeaves it_s).length ≤ (intTupleListLeaves l).length := by
              intro l hl
              induction l with
              | nil => contradiction
              | cons y ys ihl =>
                rw [intTupleListLeaves_cons, List.length_append]
                rcases List.mem_cons.mp hl with rfl | hrest
                · omega
                · have := ihl hrest; omega
            exact le_trans (hle sv.val hmem) hs_fit
          have hmode_eq : layoutModeAt { shape := .Tuple sv, stride := .Tuple dv } mode_idx.val =
              some { shape := it_s, stride := it_d } := by
            simp [layoutModeAt, hlv, hlt_d, hits, hitd]
          apply WP.spec_mono (layout_new_spec it_s it_d hsub_fit)
          intro r hr
          cases r with
          | Err e =>
            cases e with
            | CongruenceMismatch => rw [hsub_cong] at hr; exact nomatch hr
            | ZeroExtent => exact ⟨hrc, { shape := it_s, stride := it_d }, hmode_eq, hr.2⟩
            | _ => exact False.elim hr
          | Ok sub =>
            obtain ⟨hlok, rfl⟩ := hr
            exact ⟨hrc, hlok, hmode_eq⟩

/-- Prefix validity up to axis `k` for `Layout::select`. -/
def SelectPrefixOk (self : layout.Layout) (axes : List Usize) (k : ℕ) : Prop :=
  ∀ j < k, ∃ sub, layoutModeAt self (axes[j]!).val = some sub ∧ LayoutOk sub

/-- Exact first-error characterization for `Layout::select` when `axes.length ≥ 2`. -/
def SelectErrorSpec (self : layout.Layout) (axes : List Usize) (e : layout.LayoutError) : Prop :=
  ∃ k < axes.length, SelectPrefixOk self axes k ∧ LayoutModeErrorSpec self (axes[k]!).val e

/-- `Layout::select` validates structural congruence upfront, then projects onto the ordered
top-level mode subset `axes`: returns scalar `[1:0]` for empty `axes`, delegates to `Layout::mode`
for singleton `axes`, and for `axes.len ≥ 2` characterizes the exact first failing axis or returns
a valid `LayoutOk` tuple of the exact selected sub-layouts. -/
theorem layout_select_spec (self : layout.Layout) (axes : Slice Usize)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hout_fit : axes.length * (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.select self axes ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          intTupleCongruent self.shape self.stride = false
      | .Err e =>
          intTupleCongruent self.shape self.stride = true ∧
          ((axes.length = 1 ∧ LayoutModeErrorSpec self (axes.val[0]!).val e) ∨
           (2 ≤ axes.length ∧ SelectErrorSpec self axes.val e))
      | .Ok l =>
          intTupleCongruent self.shape self.stride = true ∧
          LayoutOk l ∧
          (axes.length = 0 → l = { shape := .Leaf 1#u64, stride := .Leaf 0#u64 }) ∧
          (axes.length = 1 → layoutModeAt self (axes.val[0]!).val = some l) ∧
          (2 ≤ axes.length →
            ∃ sv dv, l = { shape := .Tuple sv, stride := .Tuple dv } ∧
              sv.val.length = axes.length ∧ dv.val.length = axes.length ∧
              ∀ k < axes.length,
                layoutModeAt self (axes.val[k]!).val = some { shape := sv.val[k]!, stride := dv.val[k]! }) ⦄ := by
  have hsub_le_self : ∀ (idx : ℕ) (sub : layout.Layout),
      layoutModeAt self idx = some sub →
      (intTupleLeaves sub.shape).length ≤ (intTupleLeaves self.shape).length := by
    intro idx sub hm
    rcases self with ⟨sh, st⟩
    cases sh with
    | Leaf s =>
      cases st with
      | Leaf d =>
        simp only [layoutModeAt] at hm
        split at hm
        · injection hm with hsub; subst hsub; exact le_rfl
        · contradiction
      | Tuple _ => simp [layoutModeAt] at hm
    | Tuple sv =>
      cases st with
      | Leaf _ => simp [layoutModeAt] at hm
      | Tuple dv =>
        simp only [layoutModeAt] at hm
        split at hm
        · next hcond =>
          injection hm with hsub; subst hsub
          rw [intTupleLeaves_tuple]
          have hmem : sv.val[idx]! ∈ sv.val := by
            rw [getElem!_pos sv.val idx hcond.2]; exact List.getElem_mem hcond.2
          have hle : ∀ (l : List layout.IntTuple), sv.val[idx]! ∈ l →
              (intTupleLeaves sv.val[idx]!).length ≤ (intTupleListLeaves l).length := by
            intro l hl
            induction l with
            | nil => contradiction
            | cons y ys ihl =>
              rw [intTupleListLeaves_cons, List.length_append]
              rcases List.mem_cons.mp hl with rfl | hrest
              · omega
              · have := ihl hrest; omega
          exact hle sv.val hmem
        · contradiction
  unfold layout.Layout.select
  apply WP.spec_bind (layout_check_congruent_spec self)
  intro rc hrc
  cases rc with
  | Err e =>
    obtain ⟨rfl, hnc⟩ := hrc
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hnc]
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step with core.slice.Slice.is_empty_spec as ⟨empty, hempty⟩
    by_cases hemp : empty = true
    · rw [ite_eq_left hemp]
      have h0 : axes.length = 0 := by simpa [hempty] using hemp
      apply WP.spec_mono (layout_new_spec (.Leaf 1#u64) (.Leaf 0#u64) (by rw [intTupleLeaves_leaf]; scalar_tac))
      intro r hr
      cases r with
      | Err e =>
        cases e with
        | CongruenceMismatch => rw [intTupleCongruent_leaf_leaf] at hr; exact nomatch hr
        | ZeroExtent =>
          obtain ⟨_, x, hx, hx0⟩ := hr
          rw [intTupleLeaves_leaf, List.mem_singleton] at hx; subst hx; simp at hx0
        | _ => exact False.elim hr
      | Ok l =>
        obtain ⟨hlok, rfl⟩ := hr
        exact ⟨hrc, hlok, fun _ => rfl, fun h => by omega, fun h => by omega⟩
    · rw [ite_eq_right hemp]
      have hpos : 0 < axes.length := by
        have hax_len : axes.length = axes.val.length := rfl
        have : axes.val.length ≠ 0 := fun h0 => hemp (by simpa [hempty] using h0)
        omega
      by_cases h1 : Slice.len axes = 1#usize
      · rw [ite_eq_left h1]
        have hl1 : axes.length = 1 := by
          have := congrArg UScalar.val h1; simpa [Slice.len_val] using this
        step with Slice.index_usize_spec as ⟨ax0, hax0⟩
        have hax0' : axes.val[0]! = ax0 := by rw [getElem!_pos axes.val 0 (by omega), hax0]
        apply WP.spec_mono (layout_mode_spec self ax0 hs_fit)
        intro r hr
        cases r with
        | Err e =>
          cases e with
          | CongruenceMismatch => dsimp only [LayoutModeErrorSpec] at hr; rw [hrc] at hr; exact nomatch hr
          | _ => exact ⟨hrc, Or.inl ⟨hl1, by rwa [hax0']⟩⟩
        | Ok sub =>
          exact ⟨hrc, hr.2.1, fun h => by omega, fun _ => by rw [hax0']; exact hr.2.2, fun h => by omega⟩
      · rw [ite_eq_right h1]
        have hge2 : 2 ≤ axes.length := by
          have hne1 : axes.length ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq (by simpa [Slice.len_val] using h))
          omega
        apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple × Option layout.LayoutError) =>
          match p.2.2 with
          | some e => SelectErrorSpec self axes.val e
          | none =>
              p.1.val.length = axes.length ∧ p.2.1.val.length = axes.length ∧
              intTupleListCongruent p.1.val p.2.1.val = true ∧
              (∀ x ∈ intTupleListLeaves p.1.val, 0 < x.val) ∧
              (intTupleListLeaves p.1.val).length ≤ axes.length * (intTupleLeaves self.shape).length ∧
              ∀ k < axes.length,
                layoutModeAt self (axes.val[k]!).val = some { shape := p.1.val[k]!, stride := p.2.1.val[k]! })
        · unfold layout.Layout.select_loop
          apply loop.spec_decr_nat
            (fun (st : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple × Option layout.LayoutError × Usize) =>
              axes.length - st.2.2.2.val + if st.2.2.1.isNone then 1 else 0)
            (fun st => st.2.2.2.val ≤ axes.length ∧
              match st.2.2.1 with
              | some e => SelectErrorSpec self axes.val e
              | none =>
                  st.1.val.length = st.2.2.2.val ∧ st.2.1.val.length = st.2.2.2.val ∧
                  intTupleListCongruent st.1.val st.2.1.val = true ∧
                  (∀ x ∈ intTupleListLeaves st.1.val, 0 < x.val) ∧
                  (intTupleListLeaves st.1.val).length ≤ st.2.2.2.val * (intTupleLeaves self.shape).length ∧
                  SelectPrefixOk self axes.val st.2.2.2.val ∧
                  ∀ k < st.2.2.2.val,
                    layoutModeAt self (axes.val[k]!).val = some { shape := st.1.val[k]!, stride := st.2.1.val[k]! })
          · rintro ⟨os, od, err, i⟩ ⟨hi, hinv⟩
            dsimp only at hi hinv ⊢
            unfold layout.Layout.select_loop.body
            cases err with
            | some e =>
              simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact hinv
            | none =>
              obtain ⟨hosl, hodl, hcong, hpos_l, hleaf_le, hpref, hall⟩ := hinv
              simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
              by_cases hlt : i.val < axes.length
              swap
              · rw [ite_eq_right (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
                have hieq : i.val = axes.length := by omega
                dsimp only
                exact ⟨by omega, by omega, hcong, hpos_l, by rwa [← hieq], fun k hk => hall k (by omega)⟩
              rw [ite_eq_left ((lt_len_iff _ _).mpr hlt)]
              step with Slice.index_usize_spec as ⟨ax, hax⟩
              have haxv : axes.val[i.val]! = ax := by rw [getElem!_pos axes.val i.val hlt, hax]
              apply WP.spec_bind (layout_mode_spec self ax hs_fit)
              intro rmode hrmode
              cases rmode with
              | Err e =>
                simp only [bind_ok]
                step as ⟨i3, hi3⟩
                refine ⟨by omega, ?_, by simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]; omega⟩
                exact ⟨i.val, hlt, hpref, by rwa [haxv]⟩
              | Ok sub =>
                obtain ⟨_, hsub_ok, hsub_at⟩ := hrmode
                have hroom_s : os.val.length < Usize.max := by
                  have : axes.length ≤ Usize.max := by scalar_tac
                  omega
                have hroom_d : od.val.length < Usize.max := by
                  have : axes.length ≤ Usize.max := by scalar_tac
                  omega
                step with alloc.vec.Vec.push_spec as ⟨os2, hos2⟩
                step with alloc.vec.Vec.push_spec as ⟨od2, hod2⟩
                step as ⟨i3, hi3⟩
                have hcong2 : intTupleListCongruent os2.val od2.val = true := by
                  rw [hos2, hod2, intTupleListCongruent_append _ _ _ _ (by omega),
                    hcong, intTupleListCongruent_singleton, hsub_ok.1]; rfl
                have hpos2 : ∀ x ∈ intTupleListLeaves os2.val, 0 < x.val := by
                  intro x hx
                  rw [hos2, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                  rcases hx with h1 | h2
                  · exact hpos_l x h1
                  · exact hsub_ok.2 x h2
                have hsub_leaf := hsub_le_self ax.val sub hsub_at
                have hleaf2 : (intTupleListLeaves os2.val).length ≤ i3.val * (intTupleLeaves self.shape).length := by
                  rw [hos2, intTupleListLeaves_append, intTupleListLeaves_singleton, List.length_append,
                    hi3, Nat.add_mul, Nat.one_mul]
                  omega
                have hpref2 : SelectPrefixOk self axes.val i3.val := by
                  intro j hj
                  by_cases hji : j < i.val
                  · exact hpref j hji
                  · have hjeq : j = i.val := by omega
                    rw [hjeq, haxv]; exact ⟨sub, hsub_at, hsub_ok⟩
                refine ⟨by omega, by rw [hos2, List.length_append]; simp [hosl, hi3],
                  by rw [hod2, List.length_append]; simp [hodl, hi3],
                  hcong2, hpos2, hleaf2, hpref2, fun k hk => ?_,
                  by simp only [Option.isNone_none, ↓reduceIte]; omega⟩
                by_cases hki : k < i.val
                · rw [hos2, hod2,
                    getElem!_pos (os.val ++ [sub.shape]) k (by rw [List.length_append]; omega),
                    getElem!_pos (od.val ++ [sub.stride]) k (by rw [List.length_append]; omega),
                    List.getElem_append_left (by omega), List.getElem_append_left (by omega),
                    ← getElem!_pos os.val k (by omega), ← getElem!_pos od.val k (by omega)]
                  exact hall k hki
                · have hkeq : k = i.val := by omega
                  rw [hkeq, haxv, hos2, hod2,
                    getElem!_pos (os.val ++ [sub.shape]) i.val (by rw [List.length_append]; simp [hosl]),
                    getElem!_pos (od.val ++ [sub.stride]) i.val (by rw [List.length_append]; simp [hodl]),
                    List.getElem_append_right (by omega), List.getElem_append_right (by omega)]
                  simp [hosl, hodl, hsub_at]
          · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity],
              by simp [alloc.vec.Vec.with_capacity], by simp [alloc.vec.Vec.with_capacity, intTupleListCongruent_nil],
              by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
              by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
              fun j hj => absurd hj (Nat.not_lt_zero _), fun k hk => absurd hk (Nat.not_lt_zero _)⟩
        · rintro ⟨os1, od1, err⟩ h
          cases err with
          | some e =>
            dsimp only at h
            cases e with
            | CongruenceMismatch =>
              obtain ⟨_, _, _, hcm⟩ := h
              dsimp only [LayoutModeErrorSpec] at hcm; rw [hrc] at hcm; exact nomatch hcm
            | _ =>
              change ok (core.result.Result.Err _) ⦃ _ ⦄; rw [WP.spec_ok]; exact ⟨hrc, Or.inr ⟨hge2, h⟩⟩
          | none =>
            dsimp only at h ⊢
            obtain ⟨hosl, hodl, hcong, hpos_l, hleaf_le, hall⟩ := h
            have hfit_out : (intTupleLeaves (.Tuple os1)).length ≤ Usize.max := by
              rw [intTupleLeaves_tuple]; exact le_trans hleaf_le hout_fit
            have hcong_t : intTupleCongruent (.Tuple os1) (.Tuple od1) = true := by
              rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq]
              exact ⟨by omega, hcong⟩
            apply WP.spec_mono (layout_new_spec (.Tuple os1) (.Tuple od1) hfit_out)
            intro r2 hr2
            cases r2 with
            | Err e =>
              cases e with
              | CongruenceMismatch => rw [hcong_t] at hr2; exact nomatch hr2
              | ZeroExtent =>
                obtain ⟨_, x, hx, hx0⟩ := hr2
                rw [intTupleLeaves_tuple] at hx
                have := hpos_l x hx; omega
              | _ => exact False.elim hr2
            | Ok l =>
              obtain ⟨hlok, rfl⟩ := hr2
              exact ⟨hrc, hlok, fun h0 => by omega, fun h1' => by omega,
                fun _ => ⟨os1, od1, rfl, hosl, hodl, hall⟩⟩

/-- Exact cumulative offset over the first `n` top-level modes of `Layout::eval_modes`. -/
def evalModesPrefix (self : layout.Layout) (coords : List U64) : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      evalModesPrefix self coords n +
        match layoutModeAt self n with
        | some sub => crd2idxPrefix (layoutFlatModes sub) (coords[n]!).val (layoutFlatModes sub).length
        | none => 0

/-- Exact prefix validity up to mode `k` of `Layout::eval_modes`. -/
def EvalModesPrefixOk (self : layout.Layout) (coords : List U64) (k : ℕ) : Prop :=
  ∀ j < k, ∃ sub, layoutModeAt self j = some sub ∧ LayoutOk sub ∧
    modeListSize (layoutFlatModes sub) ≤ U64.max ∧
    (coords[j]!).val < modeListSize (layoutFlatModes sub) ∧
    evalModesPrefix self coords (j + 1) ≤ U64.max

/-- Exact first-error characterization for one step of `Layout::eval_modes`. -/
def EvalModeStepErrorSpec (self : layout.Layout) (i : ℕ) (c off : ℕ) : layout.LayoutError → Prop
  | .CongruenceMismatch => LayoutModeErrorSpec self i .CongruenceMismatch
  | .ZeroExtent => LayoutModeErrorSpec self i .ZeroExtent
  | .OutOfBounds =>
      LayoutModeErrorSpec self i .OutOfBounds ∨
      ∃ sub, layoutModeAt self i = some sub ∧ LayoutOk sub ∧
        modeListSize (layoutFlatModes sub) ≤ U64.max ∧
        modeListSize (layoutFlatModes sub) ≤ c
  | .Overflow =>
      ∃ sub, layoutModeAt self i = some sub ∧ LayoutOk sub ∧
        (U64.max < modeListSize (layoutFlatModes sub) ∨
          (c < modeListSize (layoutFlatModes sub) ∧
            U64.max < off + crd2idxPrefix (layoutFlatModes sub) c (layoutFlatModes sub).length))
  | _ => False

private theorem eval_mode_step_spec (self : layout.Layout) (i : Usize) (c off : U64)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.eval_mode_step self i c off ⦃ r =>
      match r with
      | .Err e => EvalModeStepErrorSpec self i.val c.val off.val e
      | .Ok next =>
          ∃ sub, layoutModeAt self i.val = some sub ∧ LayoutOk sub ∧
            modeListSize (layoutFlatModes sub) ≤ U64.max ∧
            c.val < modeListSize (layoutFlatModes sub) ∧
            next.val = off.val + crd2idxPrefix (layoutFlatModes sub) c.val (layoutFlatModes sub).length ⦄ := by
  have hsub_le_self : ∀ (sub : layout.Layout),
      layoutModeAt self i.val = some sub →
      (intTupleLeaves sub.shape).length ≤ (intTupleLeaves self.shape).length := by
    intro sub hm
    rcases self with ⟨sh, st⟩
    cases sh with
    | Leaf s =>
      cases st with
      | Leaf d =>
        simp only [layoutModeAt] at hm
        split at hm
        · injection hm with hsub; subst hsub; exact le_rfl
        · contradiction
      | Tuple _ => simp [layoutModeAt] at hm
    | Tuple sv =>
      cases st with
      | Leaf _ => simp [layoutModeAt] at hm
      | Tuple dv =>
        simp only [layoutModeAt] at hm
        split at hm
        · next hcond =>
          injection hm with hsub; subst hsub
          rw [intTupleLeaves_tuple]
          have hmem : sv.val[i.val]! ∈ sv.val := by
            rw [getElem!_pos sv.val i.val hcond.2]; exact List.getElem_mem hcond.2
          have hle : ∀ (l : List layout.IntTuple), sv.val[i.val]! ∈ l →
              (intTupleLeaves sv.val[i.val]!).length ≤ (intTupleListLeaves l).length := by
            intro l hl
            induction l with
            | nil => contradiction
            | cons y ys ihl =>
              rw [intTupleListLeaves_cons, List.length_append]
              rcases List.mem_cons.mp hl with rfl | hrest
              · omega
              · have := ihl hrest; omega
          exact hle sv.val hmem
        · contradiction
  unfold layout.Layout.eval_mode_step
  apply WP.spec_bind (layout_mode_spec self i hs_fit)
  intro rmode hrmode
  cases rmode with
  | Err e =>
    cases e with
    | ZeroExtent =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok,
        EvalModeStepErrorSpec]
      exact hrmode
    | OutOfBounds =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok,
        EvalModeStepErrorSpec]
      exact Or.inl hrmode
    | CongruenceMismatch =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok,
        EvalModeStepErrorSpec]
      exact hrmode
    | _ => exact False.elim hrmode
  | Ok sub =>
    obtain ⟨_, hsub_ok, hsub_at⟩ := hrmode
    have hsub_sfit : (intTupleLeaves sub.shape).length ≤ Usize.max :=
      le_trans (hsub_le_self sub hsub_at) hs_fit
    have hsub_len_eq : (intTupleLeaves sub.shape).length = (intTupleLeaves sub.stride).length :=
      intTupleCongruent_leaves_length _ _ hsub_ok.1
    have hsub_sz_eq : u64ListProd (intTupleLeaves sub.shape) = modeListSize (layoutFlatModes sub) := by
      have hzip : ∀ (ss ds : List U64), ss.length = ds.length →
          modeListSize (List.zipWith (fun s d => ({ shape := s, stride := d } : layout.Mode)) ss ds) =
            u64ListProd ss := by
        intro ss
        induction ss with
        | nil => intro ds h; cases ds with | nil => rfl | cons _ _ => simp at h
        | cons x xs ihs =>
          intro ds h
          cases ds with
          | nil => simp at h
          | cons y ys =>
            rw [List.zipWith_cons_cons, modeListSize_cons, ihs ys (by simpa using h), u64ListProd]
      unfold layoutFlatModes
      cases hs : intTupleLeaves sub.shape with
      | nil => simp [u64ListProd, modeListSize]
      | cons x xs =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
        rw [← hs, hzip _ _ hsub_len_eq]
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_size_spec sub)
    intro rsz hrsz
    cases rsz with
    | Err e =>
      obtain ⟨rfl, hov⟩ := hrsz
      simp [bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
        WP.spec_ok, EvalModeStepErrorSpec]
      exact ⟨sub, hsub_at, hsub_ok, Or.inl (by rw [← hsub_sz_eq]; exact hov hsub_ok.2)⟩
    | Ok sz =>
      have hsz_eq : sz.val = modeListSize (layoutFlatModes sub) := by rw [hrsz, hsub_sz_eq]
      have hsz_le : modeListSize (layoutFlatModes sub) ≤ U64.max := by rw [← hsz_eq]; scalar_tac
      simp only [bind_ok]
      by_cases hge : c ≥ sz
      · rw [ite_eq_left hge, WP.spec_ok]
        have hcle : modeListSize (layoutFlatModes sub) ≤ c.val := by
          rw [← hsz_eq]; exact (UScalar.le_equiv sz c).mp hge
        exact Or.inr ⟨sub, hsub_at, hsub_ok, hsz_le, hcle⟩
      · rw [ite_eq_right hge]
        have hclt : c.val < modeListSize (layoutFlatModes sub) := by
          have := mt (UScalar.le_equiv sz c).mpr hge; omega
        apply WP.spec_bind (layout_crd2idx_spec sub c hsub_sfit)
        intro rcrd hrcrd
        cases rcrd with
        | Err e =>
          cases e with
          | ZeroExtent =>
            obtain ⟨_, x, hx, hx0⟩ := hrcrd; have := hsub_ok.2 x hx; omega
          | Overflow =>
            simp [bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
              WP.spec_ok, EvalModeStepErrorSpec]
            exact ⟨sub, hsub_at, hsub_ok, Or.inr ⟨hclt, by omega⟩⟩
          | CongruenceMismatch => rw [hsub_ok.1] at hrcrd; exact nomatch hrcrd
          | _ => exact False.elim hrcrd
        | Ok part =>
          obtain ⟨_, hpart, _⟩ := hrcrd
          simp only [bind_ok, lift]
          cases hadd : U64.checked_add off part with
          | none =>
            simp only [core.option.Option.ok_or, WP.spec_ok]
            have hov := u64_checked_add_none hadd
            exact ⟨sub, hsub_at, hsub_ok, Or.inr ⟨hclt, by rw [← hpart]; exact hov⟩⟩
          | some next =>
            simp only [core.option.Option.ok_or, WP.spec_ok]
            have hnv := u64_checked_add_some hadd
            exact ⟨sub, hsub_at, hsub_ok, hsz_le, hclt, by rw [hnv, hpart]⟩

/-- `Layout::eval_modes` validates structural congruence upfront (including empty-rank layouts),
evaluates top-level mode coordinates `coords[0..rank]`, rejects length mismatch with
`CongruenceMismatch`, characterizes the exact first failing mode (`ZeroExtent`, `OutOfBounds`, or
`Overflow`), and on `Ok off` returning the exact sum `evalModesPrefix self coords.val coords.length`. -/
theorem layout_eval_modes_spec (self : layout.Layout) (coords : Slice U64)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.eval_modes self coords ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          intTupleCongruent self.shape self.stride = false ∨ coords.length ≠ layoutRankNat self
      | .Err e =>
          intTupleCongruent self.shape self.stride = true ∧
          coords.length = layoutRankNat self ∧
          ∃ k < coords.length, EvalModesPrefixOk self coords.val k ∧
            EvalModeStepErrorSpec self k (coords.val[k]!).val (evalModesPrefix self coords.val k) e
      | .Ok off =>
          intTupleCongruent self.shape self.stride = true ∧
          coords.length = layoutRankNat self ∧
          EvalModesPrefixOk self coords.val coords.length ∧
          off.val = evalModesPrefix self coords.val coords.length ⦄ := by
  unfold layout.Layout.eval_modes
  apply WP.spec_bind (layout_check_congruent_spec self)
  intro rc hrc
  cases rc with
  | Err e =>
    obtain ⟨rfl, hnc⟩ := hrc
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hnc]
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_rank_spec self)
    intro rk hrk
    have hrk_eq : rk.val = layoutRankNat self := by
      cases hsh : self.shape with
      | Leaf _ => rw [hsh] at hrk; simp [layoutRankNat, hsh, hrk]
      | Tuple v => rw [hsh] at hrk; simp [layoutRankNat, hsh, hrk]
    by_cases hne : Slice.len coords ≠ rk
    · have hbt : (Slice.len coords != rk) = true := bne_iff_ne.mpr hne
      rw [ite_eq_left hbt, WP.spec_ok]
      exact Or.inr (fun h => hne (UScalar.eq_of_val_eq (by rw [Slice.len_val, hrk_eq]; exact h)))
    · have hbf : (Slice.len coords != rk) = false := bne_eq_false_iff_eq.mpr (not_not.mp hne)
      simp only [hbf, Bool.false_eq_true, ↓reduceIte]
      have hlen_eq : coords.length = layoutRankNat self := by
        have := congrArg UScalar.val (not_not.mp hne)
        simpa [Slice.len_val, hrk_eq] using this
      apply WP.spec_bind (Pₘ := fun (p : U64 × Option layout.LayoutError) =>
        match p.2 with
        | some e =>
            ∃ k < coords.length, EvalModesPrefixOk self coords.val k ∧
              EvalModeStepErrorSpec self k (coords.val[k]!).val (evalModesPrefix self coords.val k) e
        | none =>
            EvalModesPrefixOk self coords.val coords.length ∧
            p.1.val = evalModesPrefix self coords.val coords.length)
      · unfold layout.Layout.eval_modes_loop
        apply loop.spec_decr_nat
          (fun (st : U64 × Option layout.LayoutError × Usize) =>
            coords.length - st.2.2.val + if st.2.1.isNone then 1 else 0)
          (fun st => st.2.2.val ≤ coords.length ∧
            match st.2.1 with
            | some e =>
                ∃ k < coords.length, EvalModesPrefixOk self coords.val k ∧
                  EvalModeStepErrorSpec self k (coords.val[k]!).val (evalModesPrefix self coords.val k) e
            | none =>
                EvalModesPrefixOk self coords.val st.2.2.val ∧
                st.1.val = evalModesPrefix self coords.val st.2.2.val)
        · rintro ⟨off, err, i⟩ ⟨hi, hinv⟩
          dsimp only at hi hinv ⊢
          unfold layout.Layout.eval_modes_loop.body
          cases err with
          | some e =>
            simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
            exact hinv
          | none =>
            obtain ⟨hpref, hoff⟩ := hinv
            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
            by_cases hlt : i.val < coords.length
            swap
            · rw [ite_eq_right (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
              have hieq : i.val = coords.length := by omega
              dsimp only
              exact ⟨by rwa [← hieq], by rwa [← hieq]⟩
            rw [ite_eq_left ((lt_len_iff _ _).mpr hlt)]
            step with Slice.index_usize_spec as ⟨c, hc⟩
            have hcv : coords.val[i.val]! = c := by rw [getElem!_pos coords.val i.val hlt, hc]
            apply WP.spec_bind (eval_mode_step_spec self i c off hs_fit)
            intro rstep hrstep
            cases rstep with
            | Err e =>
              simp only [bind_ok]
              step as ⟨i3, hi3⟩
              refine ⟨by omega, ?_, by simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]; omega⟩
              exact ⟨i.val, hlt, hpref, by rwa [hcv, ← hoff]⟩
            | Ok next =>
              obtain ⟨sub, hsub_at, hsub_ok, hsz_le, hclt, hnext⟩ := hrstep
              simp only [bind_ok]
              step as ⟨i3, hi3⟩
              have hnext_pref : next.val = evalModesPrefix self coords.val i3.val := by
                rw [hi3, evalModesPrefix, hsub_at, hcv, ← hoff, hnext]
              have hpref1 : EvalModesPrefixOk self coords.val i3.val := by
                intro j hj
                by_cases hji : j < i.val
                · exact hpref j hji
                · have hjeq : j = i.val := by omega
                  rw [hjeq]
                  have hnext_le : next.val ≤ U64.max := by scalar_tac
                  exact ⟨sub, hsub_at, hsub_ok, hsz_le, by rwa [hcv], by rw [← hi3, ← hnext_pref]; exact hnext_le⟩
              exact ⟨by omega, hpref1, hnext_pref, by simp only [Option.isNone_none, ↓reduceIte]; omega⟩
        · exact ⟨Nat.zero_le _, fun j hj => absurd hj (Nat.not_lt_zero _), rfl⟩
      · rintro ⟨off, err⟩ h
        cases err with
        | none =>
          dsimp only at h
          change ok (core.result.Result.Ok off) ⦃ _ ⦄; rw [WP.spec_ok]; exact ⟨hrc, hlen_eq, h.1, h.2⟩
        | some e =>
          dsimp only at h
          cases e with
          | CongruenceMismatch =>
            obtain ⟨_, _, _, hcm⟩ := h
            dsimp only [EvalModeStepErrorSpec, LayoutModeErrorSpec] at hcm; rw [hrc] at hcm; exact nomatch hcm
          | _ =>
            change ok (core.result.Result.Err _) ⦃ _ ⦄; rw [WP.spec_ok]
            exact ⟨hrc, hlen_eq, h⟩

end Rime.Cute
