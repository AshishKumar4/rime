import Rime.Cute.Injective
import Rime.Cute.Subbyte

/-!
# CuTe `CopyAtom`, `IntTuple`, hierarchical `Layout`, `TiledCopy`, and `PackedLayout` (`rime_cute`)

Unbounded Lean 4 proofs completing formal verification of `rime-cute`:
- `CopyAtom` (`copy_atom_{spaces,scope,atom_threads,bytes_per_thread}_spec`): exact hardware address-space
  direction, execution scope, participating thread count (`1`/`32`), and overflow-free per-thread transfer width.
- `IntTuple` (`int_tuple_{size,is_congruent,flatten}_spec`): exact tree leaf flattening, structural congruence,
  and leaf-product size with exact overflow characterization on positive tuples.
- Hierarchical `Layout` (`layout_{new,flatten,size,cosize,crd2idx}_spec`): sound and complete congruence and
  zero-extent validation, exact equivalence between hierarchical `Layout` and flattened `FlatLayout`, and
  cosize/in-bounds `crd2idx` bounds.
- `TiledCopy` (`tiled_copy_{new,num_threads,vals_per_thread,tile_elements,tv_to_tile_offset,is_collision_free}_spec`):
  exact thread/value counts, tile element count, `(thr_idx, val_idx)` offset formula, and sound-and-complete
  unbounded 2D thread-value collision freedom (`is_collision_free = Ok true ↔` distinct `(t, v)` pairs map to
  strictly distinct tile offsets without overflow).
- `PackedLayout` (`packed_layout_{byte_and_bit_offset,storage_bytes}_spec`): exact bit-to-byte addressing
  (`byte * 8 + bit = elem_off * elemBits`, `bit < 8`) and in-bounds sub-byte storage (`byte < storage_bytes`
  for every `idx < size`).
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-! ## `CopyAtom` taxonomy and transfer widths -/

/-- Source and destination address spaces of a `CopyAtom`. -/
def copyAtomSpaces : copy.CopyAtom → copy.CopySpace × copy.CopySpace
  | .TmaLoad _ _ | .CpAsync _ _ => (.Global, .Shared)
  | .TmaStore _ => (.Shared, .Global)
  | .LdMatrix _ _ => (.Shared, .Register)
  | .StMatrix _ _ => (.Register, .Shared)
  | .LdgVec _ => (.Global, .Register)
  | .StgVec _ => (.Register, .Global)
  | .Tcgen05Ld _ => (.TensorMemory, .Register)
  | .Tcgen05St _ => (.Register, .TensorMemory)

/-- Execution scope of a `CopyAtom`. -/
def copyAtomScope : copy.CopyAtom → copy.CopyScope
  | .TmaLoad _ _ | .TmaStore _ => .AsyncLeader
  | .CpAsync _ _ | .LdgVec _ | .StgVec _ => .Thread
  | .LdMatrix _ _ | .StMatrix _ _ | .Tcgen05Ld _ | .Tcgen05St _ => .Warp

/-- Number of participating threads per `CopyAtom` issue. -/
def copyAtomThreadsNat (a : copy.CopyAtom) : ℕ :=
  match copyAtomScope a with
  | .Warp => 32
  | .Thread | .AsyncLeader => 1

/-- Per-thread byte width of one `CopyAtom` issue (`none` for descriptor-sized TMA). -/
def copyAtomBytesPerThreadOpt : copy.CopyAtom → Option ℕ
  | .TmaLoad _ _ | .TmaStore _ => none
  | .CpAsync b _ | .LdgVec b | .StgVec b => some b.val
  | .LdMatrix m _ | .StMatrix m _ => some (m.val * 4)
  | .Tcgen05Ld c | .Tcgen05St c => some (c.val * 4)

theorem copy_atom_spaces_spec (a : copy.CopyAtom) :
    copy.CopyAtom.spaces a ⦃ p => p = copyAtomSpaces a ⦄ := by
  cases a <;> simp [copy.CopyAtom.spaces, copyAtomSpaces, WP.spec_ok]

@[step]
theorem copy_atom_scope_spec (a : copy.CopyAtom) :
    copy.CopyAtom.scope a ⦃ s => s = copyAtomScope a ⦄ := by
  cases a <;> simp [copy.CopyAtom.scope, copyAtomScope, WP.spec_ok]

@[step]
theorem copy_atom_atom_threads_spec (a : copy.CopyAtom) :
    copy.CopyAtom.atom_threads a ⦃ t => t.val = copyAtomThreadsNat a ⦄ := by
  unfold copy.CopyAtom.atom_threads copyAtomThreadsNat
  cases a <;> simp [copy.CopyAtom.scope, copyAtomScope, WP.spec_ok]

theorem copy_atom_bytes_per_thread_spec (a : copy.CopyAtom) :
    copy.CopyAtom.bytes_per_thread a ⦃ r =>
      r.map UScalar.val = copyAtomBytesPerThreadOpt a ⦄ := by
  unfold copy.CopyAtom.bytes_per_thread copyAtomBytesPerThreadOpt
  cases a with
  | TmaLoad _ _ | TmaStore _ => simp [WP.spec_ok]
  | CpAsync b _ | LdgVec b | StgVec b =>
    simp only [lift, bind_ok, WP.spec_ok, Option.map_some]
    have hlt : b.val < 2 ^ 8 := by scalar_tac
    rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq, Nat.mod_eq_of_lt (by omega)]
  | LdMatrix m _ | StMatrix m _ =>
    simp only [lift, bind_ok]
    have hm : m.val < 2 ^ 8 := by scalar_tac
    have hcast : (UScalar.cast .U32 m).val = m.val := by
      rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq, Nat.mod_eq_of_lt (by omega)]
    have h1 : (8#u32).val * (8#u32).val ≤ U32.max := by rw [U32.max_eq]; decide
    apply WP.spec_bind (U32.mul_spec h1); intro i1 hi1
    have h2 : i1.val * (2#u32).val ≤ U32.max := by rw [hi1, U32.max_eq]; decide
    apply WP.spec_bind (U32.mul_spec h2); intro i2 hi2
    have hi2_val : i2.val = 128 := by rw [hi2, hi1]; decide
    have h3 : (UScalar.cast .U32 m).val * i2.val ≤ U32.max := by
      rw [hcast, hi2_val, U32.max_eq]; omega
    apply WP.spec_bind (U32.mul_spec h3); intro i3 hi3
    apply WP.spec_bind (copy_atom_atom_threads_spec _); intro i4 hi4
    have hi4_val : i4.val = 32 := by rw [hi4]; rfl
    have hnz : i4.val ≠ 0 := by omega
    apply WP.spec_bind (U32.div_spec i3 hnz); intro i5 hi5
    rw [WP.spec_ok, Option.map_some, hi5, hi3, hcast, hi2_val, hi4_val]
    congr 1; omega
  | Tcgen05Ld c | Tcgen05St c =>
    simp only [lift, bind_ok]
    have hc : c.val < 2 ^ 16 := by scalar_tac
    have hcast : (UScalar.cast .U32 c).val = c.val := by
      rw [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq, Nat.mod_eq_of_lt (by omega)]
    have hmul : (UScalar.cast .U32 c).val * (4#u32).val ≤ U32.max := by
      rw [hcast, U32.max_eq]; change c.val * 4 ≤ _; omega
    apply WP.spec_bind (U32.mul_spec hmul); intro i1 hi1
    rw [WP.spec_ok, Option.map_some, hi1, hcast]; rfl

/-! ## `IntTuple` pure mathematical models and Aeneas proofs -/

private theorem vec_val_sizeOf_lt {α : Type} [SizeOf α] (v : alloc.vec.Vec α) :
    sizeOf v.val < sizeOf v := by
  cases v with
  | mk s =>
    cases s with
    | mk _ a bound =>
      have hle : sizeOf a.toList ≤ sizeOf a := by
        clear bound
        induction a with
        | nil => simp [Data.ListN.ListN.toList]
        | cons x xs ih => simp [Data.ListN.ListN.toList]; omega
      simp [alloc.vec.Vec.val, Slice.val]
      omega

local instance : Inhabited layout.IntTuple := ⟨.Leaf 0#u64⟩

mutual
/-- Leaves of an `IntTuple` in colexicographical left-to-right order. -/
def intTupleLeaves : layout.IntTuple → List Std.U64
  | .Leaf v => [v]
  | .Tuple items => intTupleListLeaves items.val
termination_by t => sizeOf t
decreasing_by
  have := vec_val_sizeOf_lt items
  simp_wf; omega

/-- Leaves of a list of `IntTuple` children in left-to-right order. -/
def intTupleListLeaves : List layout.IntTuple → List Std.U64
  | [] => []
  | t :: ts => intTupleLeaves t ++ intTupleListLeaves ts
termination_by l => sizeOf l
decreasing_by
  · simp_wf; omega
  · simp_wf
end

/-- Mathematical product of a list of `U64` extents. -/
def u64ListProd : List Std.U64 → ℕ
  | [] => 1
  | x :: xs => x.val * u64ListProd xs

mutual
/-- Structural congruence of two `IntTuple` trees. -/
def intTupleCongruent : layout.IntTuple → layout.IntTuple → Bool
  | .Leaf _, .Leaf _ => true
  | .Tuple a, .Tuple b => a.val.length == b.val.length && intTupleListCongruent a.val b.val
  | .Leaf _, .Tuple _ => false
  | .Tuple _, .Leaf _ => false
termination_by a _b => sizeOf a
decreasing_by
  have := vec_val_sizeOf_lt a
  simp_wf; omega

/-- Elementwise structural congruence of two equal-length child lists. -/
def intTupleListCongruent : List layout.IntTuple → List layout.IntTuple → Bool
  | [], [] => true
  | x :: xs, y :: ys => intTupleCongruent x y && intTupleListCongruent xs ys
  | [], _ :: _ => false
  | _ :: _, [] => false
termination_by a _b => sizeOf a
decreasing_by
  · simp_wf; omega
  · simp_wf
end

private theorem intTupleCongruent_leaf_leaf (a b : Std.U64) :
    intTupleCongruent (.Leaf a) (.Leaf b) = true := by
  unfold intTupleCongruent; rfl

private theorem intTupleCongruent_leaf_tuple (a : Std.U64) (b : alloc.vec.Vec layout.IntTuple) :
    intTupleCongruent (.Leaf a) (.Tuple b) = false := by
  unfold intTupleCongruent; rfl

private theorem intTupleCongruent_tuple_leaf (a : alloc.vec.Vec layout.IntTuple) (b : Std.U64) :
    intTupleCongruent (.Tuple a) (.Leaf b) = false := by
  unfold intTupleCongruent; rfl

private theorem intTupleCongruent_tuple_tuple (a b : alloc.vec.Vec layout.IntTuple) :
    intTupleCongruent (.Tuple a) (.Tuple b) =
      (a.val.length == b.val.length && intTupleListCongruent a.val b.val) := by
  unfold intTupleCongruent; rfl

private theorem intTupleListCongruent_nil : intTupleListCongruent [] [] = true := by
  unfold intTupleListCongruent; rfl

private theorem intTupleListCongruent_cons (x y : layout.IntTuple) (xs ys : List layout.IntTuple) :
    intTupleListCongruent (x :: xs) (y :: ys) =
      (intTupleCongruent x y && intTupleListCongruent xs ys) := by
  conv_lhs => unfold intTupleListCongruent

private theorem u64ListProd_append (l₁ l₂ : List Std.U64) :
    u64ListProd (l₁ ++ l₂) = u64ListProd l₁ * u64ListProd l₂ := by
  induction l₁ with
  | nil => simp [u64ListProd]
  | cons x xs ih => simp [u64ListProd, ih, Nat.mul_assoc]

private theorem u64ListProd_pos (l : List Std.U64) (h : ∀ x ∈ l, 0 < x.val) :
    0 < u64ListProd l := by
  induction l with
  | nil => simp [u64ListProd]
  | cons x xs ih =>
    simp only [u64ListProd]
    exact Nat.mul_pos (h x (List.mem_cons_self ..)) (ih fun y hy => h y (List.mem_cons_of_mem x hy))

private theorem intTupleLeaves_leaf (v : Std.U64) : intTupleLeaves (.Leaf v) = [v] := by
  unfold intTupleLeaves; rfl

private theorem intTupleLeaves_tuple (items : alloc.vec.Vec layout.IntTuple) :
    intTupleLeaves (.Tuple items) = intTupleListLeaves items.val := by
  unfold intTupleLeaves; rfl

private theorem intTupleListLeaves_nil : intTupleListLeaves [] = [] := by
  unfold intTupleListLeaves; rfl

private theorem intTupleListLeaves_cons (t : layout.IntTuple) (ts : List layout.IntTuple) :
    intTupleListLeaves (t :: ts) = intTupleLeaves t ++ intTupleListLeaves ts := by
  conv_lhs => unfold intTupleListLeaves

private def listSlice {α : Type} (l : List α) (lo hi : ℕ) : List α :=
  (l.drop lo).take (hi - lo)

private theorem listSlice_empty {α : Type} (l : List α) {lo hi : ℕ} (h : lo = hi) :
    listSlice l lo hi = [] := by
  simp [listSlice, h]

private theorem listSlice_singleton {α : Type} [Inhabited α] (l : List α) {lo : ℕ}
    (h : lo < l.length) : listSlice l lo (lo + 1) = [l[lo]!] := by
  unfold listSlice
  rw [List.drop_eq_getElem_cons h, show lo + 1 - lo = 1 by omega,
    List.take_succ_cons, List.take_zero, getElem!_pos l lo h]

private theorem listSlice_split {α : Type} (l : List α) {lo mid hi : ℕ}
    (h1 : lo ≤ mid) (h2 : mid ≤ hi) :
    listSlice l lo hi = listSlice l lo mid ++ listSlice l mid hi := by
  unfold listSlice
  have heq : hi - lo = (mid - lo) + (hi - mid) := by omega
  rw [heq, List.take_add, List.drop_drop, show lo + (mid - lo) = mid by omega]

private theorem listSlice_full {α : Type} (l : List α) : listSlice l 0 l.length = l := by
  simp [listSlice]

private theorem listSlice_length {α : Type} (l : List α) {lo hi : ℕ} (h : hi ≤ l.length) :
    (listSlice l lo hi).length = hi - lo := by
  simp [listSlice]; omega

private theorem intTupleListLeaves_singleton (t : layout.IntTuple) :
    intTupleListLeaves [t] = intTupleLeaves t := by
  rw [intTupleListLeaves_cons, intTupleListLeaves_nil, List.append_nil]

private theorem intTupleListLeaves_append (l₁ l₂ : List layout.IntTuple) :
    intTupleListLeaves (l₁ ++ l₂) = intTupleListLeaves l₁ ++ intTupleListLeaves l₂ := by
  induction l₁ with
  | nil => simp [intTupleListLeaves_nil]
  | cons x xs ih => simp [intTupleListLeaves_cons, ih, List.append_assoc]

private theorem intTupleListCongruent_singleton (x y : layout.IntTuple) :
    intTupleListCongruent [x] [y] = intTupleCongruent x y := by
  rw [intTupleListCongruent_cons, intTupleListCongruent_nil, Bool.and_true]

private theorem intTupleListCongruent_append (a₁ a₂ b₁ b₂ : List layout.IntTuple)
    (hlen : a₁.length = b₁.length) :
    intTupleListCongruent (a₁ ++ a₂) (b₁ ++ b₂) =
      (intTupleListCongruent a₁ b₁ && intTupleListCongruent a₂ b₂) := by
  induction a₁ generalizing b₁ with
  | nil =>
    cases b₁ with
    | nil => simp [intTupleListCongruent_nil]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases b₁ with
    | nil => simp at hlen
    | cons y ys =>
      simp [intTupleListCongruent_cons, ih ys (by simpa using hlen), Bool.and_assoc]

private theorem mem_sizeOf_lt_tuple (v : alloc.vec.Vec layout.IntTuple) (x : layout.IntTuple)
    (hx : x ∈ v.val) : sizeOf x < sizeOf (layout.IntTuple.Tuple v) := by
  have h1 : sizeOf x < sizeOf v.val := List.sizeOf_lt_of_mem hx
  have h2 : sizeOf v.val < sizeOf v := vec_val_sizeOf_lt v
  have h3 : sizeOf v < sizeOf (layout.IntTuple.Tuple v) := by simp
  omega

theorem intTupleCongruent_leaves_length (a b : layout.IntTuple)
    (h : intTupleCongruent a b = true) :
    (intTupleLeaves a).length = (intTupleLeaves b).length := by
  have aux : ∀ n (a b : layout.IntTuple), sizeOf a ≤ n →
      intTupleCongruent a b = true → (intTupleLeaves a).length = (intTupleLeaves b).length := by
    intro n
    induction n with
    | zero =>
      intro a _ hsz
      cases a <;> simp at hsz
    | succ k ih =>
      intro a b hsz hc
      cases a with
      | Leaf va =>
        cases b with
        | Leaf vb => rw [intTupleLeaves_leaf, intTupleLeaves_leaf] ; rfl
        | Tuple vb => rw [intTupleCongruent_leaf_tuple] at hc; contradiction
      | Tuple va =>
        cases b with
        | Leaf vb => rw [intTupleCongruent_tuple_leaf] at hc; contradiction
        | Tuple vb =>
          rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq] at hc
          obtain ⟨hlen, hlist⟩ := hc
          rw [intTupleLeaves_tuple, intTupleLeaves_tuple]
          have hmem : ∀ x ∈ va.val, sizeOf x ≤ k := fun x hx =>
            Nat.le_of_lt_succ (Nat.lt_of_lt_of_le (mem_sizeOf_lt_tuple va x hx) hsz)
          have hlists : ∀ (la lb : List layout.IntTuple),
              (∀ x ∈ la, sizeOf x ≤ k) →
              la.length = lb.length →
              intTupleListCongruent la lb = true →
              (intTupleListLeaves la).length = (intTupleListLeaves lb).length := by
            intro la
            induction la with
            | nil =>
              intro lb _ hlen' _
              cases lb with
              | nil => rfl
              | cons _ _ => simp at hlen'
            | cons x xs ihL =>
              intro lb hmem' hlen' hc'
              cases lb with
              | nil => simp at hlen'
              | cons y ys =>
                rw [intTupleListCongruent_cons, Bool.and_eq_true] at hc'
                rw [intTupleListLeaves_cons, intTupleListLeaves_cons,
                  List.length_append, List.length_append]
                rw [ih x y (hmem' x (List.mem_cons_self ..)) hc'.1,
                    ihL ys (fun z hz => hmem' z (List.mem_cons_of_mem x hz))
                      (by simpa using hlen') hc'.2]
          exact hlists va.val vb.val hmem hlen hlist
  exact aux (sizeOf a) a b le_rfl h

private theorem int_tuple_size_range_aux
    (items : Slice layout.IntTuple)
    (hsub : ∀ x ∈ items.val, layout.IntTuple.size x ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ y ∈ intTupleLeaves x, 0 < y.val) → U64.max < u64ListProd (intTupleLeaves x))
      | .Ok s => s.val = u64ListProd (intTupleLeaves x) ⦄) :
    ∀ (w : ℕ) (lo hi : Usize) (acc : U64),
      lo.val ≤ hi.val →
      hi.val ≤ items.val.length →
      hi.val - lo.val = w →
      layout.IntTuple.size_range items lo hi acc ⦃ r =>
        match r with
        | .Err e => e = .Overflow ∧
            (0 < acc.val → (∀ y ∈ intTupleListLeaves (listSlice items.val lo.val hi.val), 0 < y.val) →
              U64.max < acc.val * u64ListProd (intTupleListLeaves (listSlice items.val lo.val hi.val)))
        | .Ok s => s.val = acc.val * u64ListProd (intTupleListLeaves (listSlice items.val lo.val hi.val)) ⦄ := by
  intro w
  induction w using Nat.strong_induction_on with
  | ind w ih =>
    intro lo hi acc hlh hhi hw
    rw [layout.IntTuple.size_range]
    step as ⟨len, hlen⟩
    by_cases h0 : len = 0#usize
    · simp only [h0, ↓reduceIte, WP.spec_ok]
      have heq : lo.val = hi.val := by have := congrArg UScalar.val h0; change len.val = 0 at this; omega
      rw [listSlice_empty items.val heq, intTupleListLeaves_nil, u64ListProd, Nat.mul_one]
    · simp only [h0, ↓reduceIte]
      have hlen_ne0 : len.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
      by_cases h1 : len = 1#usize
      · simp only [h1, ↓reduceIte]
        have hlen1 : len.val = 1 := by have := congrArg UScalar.val h1; exact this
        have hhi_eq : hi.val = lo.val + 1 := by omega
        have hlt : lo.val < items.val.length := by omega
        step with Slice.index_usize_spec as ⟨it, hit⟩
        have hit_eq : it = items.val[lo.val]! := by rw [getElem!_pos items.val lo.val hlt, hit]
        have hit_mem : it ∈ items.val := by rw [hit]; exact List.getElem_mem hlt
        have hslice : intTupleListLeaves (listSlice items.val lo.val hi.val) = intTupleLeaves it := by
          rw [hhi_eq, listSlice_singleton items.val hlt, ← hit_eq, intTupleListLeaves_singleton]
        apply WP.spec_bind (hsub it hit_mem)
        intro r hr
        cases r with
        | Err e =>
          simp [core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          refine ⟨hr.1, fun hacc hpos => ?_⟩
          rw [hslice] at hpos ⊢
          have hov := hr.2 hpos
          have hmul_le : 1 * u64ListProd (intTupleLeaves it) ≤ acc.val * u64ListProd (intTupleLeaves it) :=
            Nat.mul_le_mul_right _ hacc
          rw [Nat.one_mul] at hmul_le; omega
        | Ok sub =>
          simp only [core.result.Result.Insts.CoreOpsTry.branch, lift, bind_ok]
          cases hmul : U64.checked_mul acc sub with
          | none =>
            simp [core.option.Option.ok_or, WP.spec_ok]
            intro _ _
            rw [hslice, ← hr]
            exact u64_checked_mul_none hmul
          | some prod =>
            simp only [core.option.Option.ok_or, WP.spec_ok]
            rw [u64_checked_mul_some hmul, hr, hslice]
      · simp only [h1, ↓reduceIte]
        have hlen_ne1 : len.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
        have h2nz : (2#usize).val ≠ 0 := by show 2 ≠ 0; omega
        apply WP.spec_bind (Usize.div_spec len h2nz); intro half hhalf
        have hhalf_eq : half.val = len.val / 2 := by simpa using hhalf
        have hmid_fit : lo.val + half.val ≤ Usize.max := by
          have := items.property; omega
        step with Usize.add_spec hmid_fit as ⟨mid, hmid⟩
        have hmid_lo : lo.val < mid.val := by omega
        have hmid_hi : mid.val < hi.val := by omega
        have hsplit : intTupleListLeaves (listSlice items.val lo.val hi.val) =
            intTupleListLeaves (listSlice items.val lo.val mid.val) ++
            intTupleListLeaves (listSlice items.val mid.val hi.val) := by
          rw [listSlice_split items.val (mid := mid.val) (by omega) (by omega), intTupleListLeaves_append]
        apply WP.spec_bind (ih (mid.val - lo.val) (by omega) lo mid acc (by omega) (by omega) rfl)
        intro r1 hr1
        cases r1 with
        | Err e =>
          simp [core.result.Result.Insts.CoreOpsTry.branch,
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          refine ⟨hr1.1, fun hacc hpos => ?_⟩
          rw [hsplit, u64ListProd_append]
          have hpos_l : ∀ y ∈ intTupleListLeaves (listSlice items.val lo.val mid.val), 0 < y.val :=
            fun y hy => hpos y (by rw [hsplit]; exact List.mem_append_left _ hy)
          have hpos_r : ∀ y ∈ intTupleListLeaves (listSlice items.val mid.val hi.val), 0 < y.val :=
            fun y hy => hpos y (by rw [hsplit]; exact List.mem_append_right _ hy)
          have hr_pos := u64ListProd_pos _ hpos_r
          have hov := hr1.2 hacc hpos_l
          have hmul_le : acc.val * u64ListProd (intTupleListLeaves (listSlice items.val lo.val mid.val)) * 1 ≤
              acc.val * u64ListProd (intTupleListLeaves (listSlice items.val lo.val mid.val)) *
                u64ListProd (intTupleListLeaves (listSlice items.val mid.val hi.val)) :=
            Nat.mul_le_mul_left _ hr_pos
          rw [Nat.mul_one] at hmul_le; rw [← Nat.mul_assoc]; omega
        | Ok acc1 =>
          simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
          apply WP.spec_mono (ih (hi.val - mid.val) (by omega) mid hi acc1 (by omega) hhi rfl)
          intro r2 hr2
          cases r2 with
          | Err e =>
            refine ⟨hr2.1, fun hacc hpos => ?_⟩
            have hpos_l : ∀ y ∈ intTupleListLeaves (listSlice items.val lo.val mid.val), 0 < y.val :=
              fun y hy => hpos y (by rw [hsplit]; exact List.mem_append_left _ hy)
            have hpos_r : ∀ y ∈ intTupleListLeaves (listSlice items.val mid.val hi.val), 0 < y.val :=
              fun y hy => hpos y (by rw [hsplit]; exact List.mem_append_right _ hy)
            have hl_pos := u64ListProd_pos _ hpos_l
            have hacc1_pos : 0 < acc1.val := by rw [hr1]; exact Nat.mul_pos hacc hl_pos
            have hov := hr2.2 hacc1_pos hpos_r
            rw [hr1, Nat.mul_assoc] at hov
            rwa [hsplit, u64ListProd_append]
          | Ok s =>
            rw [hsplit, u64ListProd_append, ← Nat.mul_assoc, ← hr1]
            exact hr2

/-- `IntTuple::size` computes the exact mathematical product of all leaves, returning `Overflow`
iff the product exceeds `u64::MAX` whenever all leaves are positive. -/
theorem int_tuple_size_spec (self : layout.IntTuple) :
    layout.IntTuple.size self ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ x ∈ intTupleLeaves self, 0 < x.val) → U64.max < u64ListProd (intTupleLeaves self))
      | .Ok s => s.val = u64ListProd (intTupleLeaves self) ⦄ := by
  have aux : ∀ n (t : layout.IntTuple), sizeOf t ≤ n →
      layout.IntTuple.size t ⦃ r =>
        match r with
        | .Err e => e = .Overflow ∧
            ((∀ x ∈ intTupleLeaves t, 0 < x.val) → U64.max < u64ListProd (intTupleLeaves t))
        | .Ok s => s.val = u64ListProd (intTupleLeaves t) ⦄ := by
    intro n
    induction n with
    | zero => intro t hsz; cases t <;> simp at hsz
    | succ k ih =>
      intro t hsz
      rw [layout.IntTuple.size.eq_def]
      cases t with
      | Leaf v =>
        rw [WP.spec_ok, intTupleLeaves_leaf]
        simp [u64ListProd]
      | Tuple v =>
        rw [intTupleLeaves_tuple]
        have hderef : (alloc.vec.Vec.deref v).val = v.val := by simp [alloc.vec.Vec.deref]
        have hlen_v : (alloc.vec.Vec.len v).val = v.val.length := by simp [alloc.vec.Vec.len]
        have hsub : ∀ x ∈ (alloc.vec.Vec.deref v).val, layout.IntTuple.size x ⦃ r =>
            match r with
            | .Err e => e = .Overflow ∧
                ((∀ y ∈ intTupleLeaves x, 0 < y.val) → U64.max < u64ListProd (intTupleLeaves x))
            | .Ok s => s.val = u64ListProd (intTupleLeaves x) ⦄ := fun x hx =>
          ih x (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le (mem_sizeOf_lt_tuple v x (hderef ▸ hx)) hsz))
        apply WP.spec_mono (int_tuple_size_range_aux (alloc.vec.Vec.deref v) hsub
          v.val.length 0#usize (alloc.vec.Vec.len v) 1#u64 (Nat.zero_le _) (by rw [hderef, hlen_v])
          (by rw [hlen_v]; exact Nat.sub_zero _))
        intro r hr
        have hfull : listSlice (alloc.vec.Vec.deref v).val (0#usize).val (alloc.vec.Vec.len v).val = v.val := by
          rw [hderef, hlen_v]; exact listSlice_full v.val
        have h1 : (1#u64).val = 1 := rfl
        cases r with
        | Err e =>
          refine ⟨hr.1, fun hpos => ?_⟩
          have h := hr.2 (by omega) (by rw [hfull]; exact hpos)
          rwa [h1, Nat.one_mul, hfull] at h
        | Ok s =>
          rwa [h1, Nat.one_mul, hfull] at hr
  exact aux (sizeOf self) self le_rfl

private theorem int_tuple_is_congruent_range_aux
    (a b : Slice layout.IntTuple) (hlen_ab : a.val.length = b.val.length)
    (hsub : ∀ x ∈ a.val, ∀ y, layout.IntTuple.is_congruent x y ⦃ res => res = intTupleCongruent x y ⦄) :
    ∀ (w : ℕ) (lo hi : Usize),
      lo.val ≤ hi.val →
      hi.val ≤ a.val.length →
      hi.val - lo.val = w →
      layout.IntTuple.is_congruent_range a b lo hi ⦃ res =>
        res = intTupleListCongruent (listSlice a.val lo.val hi.val) (listSlice b.val lo.val hi.val) ⦄ := by
  intro w
  induction w using Nat.strong_induction_on with
  | ind w ih =>
    intro lo hi hlh hhi hw
    rw [layout.IntTuple.is_congruent_range]
    step as ⟨len, hlen⟩
    by_cases h0 : len = 0#usize
    · simp only [h0, ↓reduceIte, WP.spec_ok]
      have heq : lo.val = hi.val := by have := congrArg UScalar.val h0; change len.val = 0 at this; omega
      rw [listSlice_empty a.val heq, listSlice_empty b.val heq, intTupleListCongruent_nil]
    · simp only [h0, ↓reduceIte]
      have hlen_ne0 : len.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
      by_cases h1 : len = 1#usize
      · simp only [h1, ↓reduceIte]
        have hlen1 : len.val = 1 := by have := congrArg UScalar.val h1; exact this
        have hhi_eq : hi.val = lo.val + 1 := by omega
        have hlt_a : lo.val < a.val.length := by omega
        have hlt_b : lo.val < b.val.length := by omega
        step with Slice.index_usize_spec as ⟨it, hit⟩
        step with Slice.index_usize_spec as ⟨it1, hit1⟩
        have hit_eq : it = a.val[lo.val]! := by rw [getElem!_pos a.val lo.val hlt_a, hit]
        have hit1_eq : it1 = b.val[lo.val]! := by rw [getElem!_pos b.val lo.val hlt_b, hit1]
        have hit_mem : it ∈ a.val := by rw [hit]; exact List.getElem_mem hlt_a
        apply WP.spec_mono (hsub it hit_mem it1)
        intro res hres
        rw [hhi_eq, listSlice_singleton a.val hlt_a, listSlice_singleton b.val hlt_b,
          ← hit_eq, ← hit1_eq, intTupleListCongruent_singleton]
        exact hres
      · simp only [h1, ↓reduceIte]
        have hlen_ne1 : len.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
        have h2nz : (2#usize).val ≠ 0 := by show 2 ≠ 0; omega
        apply WP.spec_bind (Usize.div_spec len h2nz); intro half hhalf
        have hhalf_eq : half.val = len.val / 2 := by simpa using hhalf
        have hmid_fit : lo.val + half.val ≤ Usize.max := by
          have := a.property; omega
        step with Usize.add_spec hmid_fit as ⟨mid, hmid⟩
        have hsplit : intTupleListCongruent (listSlice a.val lo.val hi.val) (listSlice b.val lo.val hi.val) =
            (intTupleListCongruent (listSlice a.val lo.val mid.val) (listSlice b.val lo.val mid.val) &&
             intTupleListCongruent (listSlice a.val mid.val hi.val) (listSlice b.val mid.val hi.val)) := by
          rw [listSlice_split a.val (mid := mid.val) (by omega) (by omega),
            listSlice_split b.val (mid := mid.val) (by omega) (by omega),
            intTupleListCongruent_append _ _ _ _ (by rw [listSlice_length a.val (by omega), listSlice_length b.val (by omega)])]
        apply WP.spec_bind (ih (mid.val - lo.val) (by omega) lo mid (by omega) (by omega) rfl)
        intro b1 hb1
        cases b1 with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, hsplit, ← hb1, Bool.false_and]
        | true =>
          simp only [↓reduceIte, hsplit, ← hb1, Bool.true_and]
          exact ih (hi.val - mid.val) (by omega) mid hi (by omega) hhi rfl

/-- `IntTuple::is_congruent` decides exact tree-structure congruence for all `IntTuple` pairs. -/
theorem int_tuple_is_congruent_spec (self other : layout.IntTuple) :
    layout.IntTuple.is_congruent self other ⦃ b => b = intTupleCongruent self other ⦄ := by
  have aux : ∀ n (a b : layout.IntTuple), sizeOf a ≤ n →
      layout.IntTuple.is_congruent a b ⦃ res => res = intTupleCongruent a b ⦄ := by
    intro n
    induction n with
    | zero => intro a _ hsz; cases a <;> simp at hsz
    | succ k ih =>
      intro a b hsz
      rw [layout.IntTuple.is_congruent.eq_def]
      cases a with
      | Leaf _ =>
        cases b with
        | Leaf _ => simp only [WP.spec_ok, intTupleCongruent_leaf_leaf]
        | Tuple _ => simp only [WP.spec_ok, intTupleCongruent_leaf_tuple]
      | Tuple va =>
        cases b with
        | Leaf _ => simp only [WP.spec_ok, intTupleCongruent_tuple_leaf]
        | Tuple vb =>
          by_cases hlen : alloc.vec.Vec.len va = alloc.vec.Vec.len vb
          · simp only [hlen, ↓reduceIte]
            have hlen_val : va.val.length = vb.val.length := by
              have h := congrArg UScalar.val hlen
              simpa [alloc.vec.Vec.len] using h
            have hda : (alloc.vec.Vec.deref va).val = va.val := by simp [alloc.vec.Vec.deref]
            have hdb : (alloc.vec.Vec.deref vb).val = vb.val := by simp [alloc.vec.Vec.deref]
            have hlen_va : (alloc.vec.Vec.len va).val = va.val.length := by simp [alloc.vec.Vec.len]
            have hsub : ∀ x ∈ (alloc.vec.Vec.deref va).val, ∀ y,
                layout.IntTuple.is_congruent x y ⦃ res => res = intTupleCongruent x y ⦄ := fun x hx y =>
              ih x y (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le (mem_sizeOf_lt_tuple va x (hda ▸ hx)) hsz))
            rw [← hlen]
            exact WP.spec_mono (int_tuple_is_congruent_range_aux
              (alloc.vec.Vec.deref va) (alloc.vec.Vec.deref vb)
              (by rw [hda, hdb]; exact hlen_val) hsub
              va.val.length 0#usize (alloc.vec.Vec.len va) (Nat.zero_le _) (by rw [hda, hlen_va])
              (by rw [hlen_va]; exact Nat.sub_zero _)) fun res hres => by
              have hfa : listSlice (alloc.vec.Vec.deref va).val (0#usize).val (alloc.vec.Vec.len va).val = va.val := by
                rw [hda, hlen_va]; exact listSlice_full va.val
              have hfb : listSlice (alloc.vec.Vec.deref vb).val (0#usize).val (alloc.vec.Vec.len va).val = vb.val := by
                rw [hdb, hlen_va, hlen_val]; exact listSlice_full vb.val
              rw [intTupleCongruent_tuple_tuple]
              simp only [hlen_val, beq_self_eq_true, Bool.true_and]
              rwa [hfa, hfb] at hres
          · simp only [hlen, ↓reduceIte, WP.spec_ok]
            rw [intTupleCongruent_tuple_tuple]
            have hne : va.val.length ≠ vb.val.length := fun heq =>
              hlen (UScalar.eq_of_val_eq (by simpa [alloc.vec.Vec.len] using heq))
            simp [hne]
  exact aux (sizeOf self) self other le_rfl

private theorem int_tuple_flatten_range_aux
    (items : Slice layout.IntTuple)
    (hsub : ∀ x ∈ items.val, ∀ (out : alloc.vec.Vec Std.U64),
      out.val.length + (intTupleLeaves x).length ≤ Usize.max →
      layout.IntTuple.flatten x out ⦃ out' => out'.val = out.val ++ intTupleLeaves x ⦄) :
    ∀ (w : ℕ) (lo hi : Usize) (out : alloc.vec.Vec Std.U64),
      lo.val ≤ hi.val →
      hi.val ≤ items.val.length →
      hi.val - lo.val = w →
      out.val.length + (intTupleListLeaves (listSlice items.val lo.val hi.val)).length ≤ Usize.max →
      layout.IntTuple.flatten_range items lo hi out ⦃ out' =>
        out'.val = out.val ++ intTupleListLeaves (listSlice items.val lo.val hi.val) ⦄ := by
  intro w
  induction w using Nat.strong_induction_on with
  | ind w ih =>
    intro lo hi out hlh hhi hw hfit
    rw [layout.IntTuple.flatten_range]
    step as ⟨len, hlen⟩
    by_cases h0 : len = 0#usize
    · simp only [h0, ↓reduceIte, WP.spec_ok]
      have heq : lo.val = hi.val := by have := congrArg UScalar.val h0; change len.val = 0 at this; omega
      rw [listSlice_empty items.val heq, intTupleListLeaves_nil, List.append_nil]
    · simp only [h0, ↓reduceIte]
      have hlen_ne0 : len.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
      by_cases h1 : len = 1#usize
      · simp only [h1, ↓reduceIte]
        have hlen1 : len.val = 1 := by have := congrArg UScalar.val h1; exact this
        have hhi_eq : hi.val = lo.val + 1 := by omega
        have hlt : lo.val < items.val.length := by omega
        step with Slice.index_usize_spec as ⟨it, hit⟩
        have hit_eq : it = items.val[lo.val]! := by rw [getElem!_pos items.val lo.val hlt, hit]
        have hit_mem : it ∈ items.val := by rw [hit]; exact List.getElem_mem hlt
        have hslice : intTupleListLeaves (listSlice items.val lo.val hi.val) = intTupleLeaves it := by
          rw [hhi_eq, listSlice_singleton items.val hlt, ← hit_eq, intTupleListLeaves_singleton]
        rw [hslice] at hfit ⊢
        exact hsub it hit_mem out hfit
      · simp only [h1, ↓reduceIte]
        have hlen_ne1 : len.val ≠ 1 := fun h => h1 (UScalar.eq_of_val_eq h)
        have h2nz : (2#usize).val ≠ 0 := by show 2 ≠ 0; omega
        apply WP.spec_bind (Usize.div_spec len h2nz); intro half hhalf
        have hhalf_eq : half.val = len.val / 2 := by simpa using hhalf
        have hmid_fit : lo.val + half.val ≤ Usize.max := by
          have := items.property; omega
        step with Usize.add_spec hmid_fit as ⟨mid, hmid⟩
        have hsplit : intTupleListLeaves (listSlice items.val lo.val hi.val) =
            intTupleListLeaves (listSlice items.val lo.val mid.val) ++
            intTupleListLeaves (listSlice items.val mid.val hi.val) := by
          rw [listSlice_split items.val (mid := mid.val) (by omega) (by omega), intTupleListLeaves_append]
        have hfit_l : out.val.length + (intTupleListLeaves (listSlice items.val lo.val mid.val)).length ≤ Usize.max := by
          rw [hsplit, List.length_append] at hfit; omega
        apply WP.spec_bind (ih (mid.val - lo.val) (by omega) lo mid out (by omega) (by omega) rfl hfit_l)
        intro out1 hout1
        have hfit_r : out1.val.length + (intTupleListLeaves (listSlice items.val mid.val hi.val)).length ≤ Usize.max := by
          rw [hout1, List.length_append]
          rw [hsplit, List.length_append] at hfit; omega
        apply WP.spec_mono (ih (hi.val - mid.val) (by omega) mid hi out1 (by omega) hhi rfl hfit_r)
        intro out' hout'
        rw [hout', hout1, hsplit, List.append_assoc]

/-- `IntTuple::flatten` appends all leaves of `self` in exact left-to-right order. -/
theorem int_tuple_flatten_spec (self : layout.IntTuple) (out : alloc.vec.Vec Std.U64)
    (hfit : out.val.length + (intTupleLeaves self).length ≤ Usize.max) :
    layout.IntTuple.flatten self out ⦃ out' => out'.val = out.val ++ intTupleLeaves self ⦄ := by
  have aux : ∀ n (t : layout.IntTuple) (out : alloc.vec.Vec Std.U64),
      sizeOf t ≤ n →
      out.val.length + (intTupleLeaves t).length ≤ Usize.max →
      layout.IntTuple.flatten t out ⦃ out' => out'.val = out.val ++ intTupleLeaves t ⦄ := by
    intro n
    induction n with
    | zero => intro t _ hsz _; cases t <;> simp at hsz
    | succ k ih =>
      intro t out hsz hfit
      rw [layout.IntTuple.flatten.eq_def]
      cases t with
      | Leaf v =>
        rw [intTupleLeaves_leaf] at hfit ⊢
        simp only [List.length_singleton] at hfit
        have _ : out.val.length < Usize.max := by omega
        step with alloc.vec.Vec.push_spec as ⟨out', hout'⟩
        exact hout'
      | Tuple items =>
        rw [intTupleLeaves_tuple] at hfit ⊢
        have hderef : (alloc.vec.Vec.deref items).val = items.val := by simp [alloc.vec.Vec.deref]
        have hlen_i : (alloc.vec.Vec.len items).val = items.val.length := by simp [alloc.vec.Vec.len]
        have hsub : ∀ x ∈ (alloc.vec.Vec.deref items).val, ∀ (o : alloc.vec.Vec Std.U64),
            o.val.length + (intTupleLeaves x).length ≤ Usize.max →
            layout.IntTuple.flatten x o ⦃ o' => o'.val = o.val ++ intTupleLeaves x ⦄ := fun x hx o ho =>
          ih x o (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le (mem_sizeOf_lt_tuple items x (hderef ▸ hx)) hsz)) ho
        have hfull : listSlice (alloc.vec.Vec.deref items).val (0#usize).val (alloc.vec.Vec.len items).val = items.val := by
          rw [hderef, hlen_i]; exact listSlice_full items.val
        apply WP.spec_mono (int_tuple_flatten_range_aux (alloc.vec.Vec.deref items) hsub
          items.val.length 0#usize (alloc.vec.Vec.len items) out (Nat.zero_le _) (by rw [hderef, hlen_i])
          (by rw [hlen_i]; exact Nat.sub_zero _) (by rw [hfull]; exact hfit))
        intro out' hout'
        rwa [hfull] at hout'
  exact aux (sizeOf self) self out le_rfl hfit

/-! ## Hierarchical `Layout` specifications -/

/-- Well-formedness invariant enforced by `Layout::new`: congruent trees and all shape leaves positive. -/
def LayoutOk (l : layout.Layout) : Prop :=
  intTupleCongruent l.shape l.stride = true ∧ ∀ x ∈ intTupleLeaves l.shape, 0 < x.val

/-- Flattened mode list produced by `Layout::flatten` (normalized to `[1:0]` when empty). -/
def layoutFlatModes (l : layout.Layout) : List layout.Mode :=
  let s := intTupleLeaves l.shape
  let d := intTupleLeaves l.stride
  if s.isEmpty then [{ shape := 1#u64, stride := 0#u64 }]
  else List.zipWith (fun sh st => { shape := sh, stride := st }) s d

private theorem modeListSize_zipWith_modes (s d : List Std.U64) (hlen : s.length = d.length) :
    modeListSize (List.zipWith (fun sh st => ({ shape := sh, stride := st } : layout.Mode)) s d) =
      u64ListProd s := by
  induction s generalizing d with
  | nil => simp [modeListSize, u64ListProd]
  | cons sh ss ih =>
    cases d with
    | nil => simp at hlen
    | cons st ds =>
      simp only [List.zipWith_cons_cons, modeListSize_cons, u64ListProd]
      rw [ih ds (by simpa using hlen)]

theorem modeListSize_layoutFlatModes (l : layout.Layout)
    (hlen : (intTupleLeaves l.shape).length = (intTupleLeaves l.stride).length) :
    modeListSize (layoutFlatModes l) = u64ListProd (intTupleLeaves l.shape) := by
  unfold layoutFlatModes
  dsimp only
  cases hs : (intTupleLeaves l.shape).isEmpty with
  | true =>
    have hnil : intTupleLeaves l.shape = [] := List.isEmpty_iff.mp hs
    simp [hnil, modeListSize, u64ListProd]
  | false =>
    simp [modeListSize_zipWith_modes _ _ hlen]

/-- `Layout::new` accepts `(shape, stride)` iff the trees are congruent and every shape leaf is positive. -/
theorem layout_new_spec (shape stride : layout.IntTuple)
    (hfit : (intTupleLeaves shape).length ≤ Usize.max) :
    layout.Layout.new shape stride ⦃ r =>
      match r with
      | .Err .CongruenceMismatch => intTupleCongruent shape stride = false
      | .Err .ZeroExtent =>
          intTupleCongruent shape stride = true ∧ ∃ x ∈ intTupleLeaves shape, x.val = 0
      | .Err _ => False
      | .Ok l => LayoutOk l ∧ l = { shape, stride } ⦄ := by
  unfold layout.Layout.new
  apply WP.spec_bind (int_tuple_is_congruent_spec shape stride)
  intro b hb
  cases b with
  | false =>
    simp [hb.symm, WP.spec_ok]
  | true =>
    simp only [↓reduceIte]
    have hfit0 : (alloc.vec.Vec.new Std.U64).val.length + (intTupleLeaves shape).length ≤ Usize.max := by
      simpa [alloc.vec.Vec.new] using hfit
    apply WP.spec_bind (int_tuple_flatten_spec shape (alloc.vec.Vec.new Std.U64) hfit0)
    intro s_flat hs_flat
    have hs_eq : s_flat.val = intTupleLeaves shape := by simpa [alloc.vec.Vec.new] using hs_flat
    apply WP.spec_bind (Pₘ := fun has_zero =>
      has_zero = true ↔ ∃ x ∈ s_flat.val, x.val = 0)
    · unfold layout.Layout.new_loop
      apply loop.spec_decr_nat
        (fun (st : Bool × Usize) => s_flat.val.length - st.2.val + if st.1 then 0 else 1)
        (fun st => st.2.val ≤ s_flat.val.length ∧
          (st.1 = true ↔ ∃ j < st.2.val, (s_flat.val[j]!).val = 0))
      · intro ⟨hz, i⟩ ⟨hle, hinv⟩
        dsimp only at hle hinv
        unfold layout.Layout.new_loop.body
        cases hz with
        | true =>
          simp only [↓reduceIte, WP.spec_ok]
          refine ⟨fun _ => ?_, fun _ => trivial⟩
          obtain ⟨j, hj, hj0⟩ := hinv.mp rfl
          refine ⟨s_flat.val[j]!, ?_, hj0⟩
          rw [getElem!_pos s_flat.val j (by omega)]
          exact List.getElem_mem (by omega)
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          by_cases hlt : i < alloc.vec.Vec.len s_flat
          · simp only [hlt, ↓reduceIte]
            have hlt_v : i.val < s_flat.val.length := by simpa [alloc.vec.Vec.len] using hlt
            step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
            have hv_eq : v = s_flat.val[i.val]! := by rw [getElem!_pos s_flat.val i.val hlt_v, hv]
            have hif : (if v = 0#u64 then ok true else ok false) ⦃ hz1 =>
                hz1 = true ↔ v.val = 0 ⦄ := by
              by_cases h0 : v = 0#u64
              · simp [h0, WP.spec_ok]
              · have hne : v.val ≠ 0 := fun h => h0 (UScalar.eq_of_val_eq h)
                simp [h0, hne, WP.spec_ok]
            apply WP.spec_bind hif; intro hz1 hhz1
            have hi_fit : i.val + (1#usize).val ≤ Usize.max := by
              have : s_flat.val.length ≤ Usize.max := s_flat.property
              change i.val + 1 ≤ Usize.max; omega
            step with Usize.add_spec hi_fit as ⟨i3, hi3⟩
            have hi3' : i3.val = i.val + 1 := by simpa using hi3
            refine ⟨by omega, ?_, ?_⟩
            · constructor
              · intro h1
                exact ⟨i.val, by omega, by rw [← hv_eq]; exact hhz1.mp h1⟩
              · rintro ⟨j, hj, hj0⟩
                by_cases hji : j < i.val
                · exact absurd (hinv.mpr ⟨j, hji, hj0⟩) (by decide)
                · have hjeq : j = i.val := by omega
                  subst hjeq
                  exact hhz1.mpr (by rwa [hv_eq])
            · cases hz1 <;> simp [hi3'] <;> omega
          · simp only [hlt, ↓reduceIte, WP.spec_ok]
            have hge : s_flat.val.length ≤ i.val := by
              have : ¬(i.val < s_flat.val.length) := by simpa [alloc.vec.Vec.len] using hlt
              omega
            refine ⟨fun h => absurd h (by decide), fun ⟨x, hx, hx0⟩ => ?_⟩
            obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hx
            have hmem0 : (s_flat.val[j]!).val = 0 := by rw [getElem!_pos s_flat.val j hj]; exact hx0
            exact absurd (hinv.mpr ⟨j, by omega, hmem0⟩) (by decide)
      · refine ⟨Nat.zero_le _, by simp⟩
    · intro has_zero hhz
      cases has_zero with
      | true =>
        simp only [↓reduceIte, WP.spec_ok]
        exact ⟨hb.symm, by rw [← hs_eq]; exact hhz.mp rfl⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        refine ⟨⟨hb.symm, fun x hx => ?_⟩, trivial⟩
        by_contra h0
        have hx0 : x.val = 0 := by omega
        have := hhz.mpr ⟨x, hs_eq.symm ▸ hx, hx0⟩
        contradiction

/-- `Layout::flatten` lowers a hierarchical `Layout` to its exact equivalent `FlatLayout`. -/
theorem layout_flatten_spec (self : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hd_fit : (intTupleLeaves self.stride).length ≤ Usize.max) :
    layout.Layout.flatten self ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.shape).length ≠ (intTupleLeaves self.stride).length
      | .Err .ZeroExtent =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
            ∃ x ∈ intTupleLeaves self.shape, x.val = 0
      | .Err _ => False
      | .Ok fl =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          (∀ x ∈ intTupleLeaves self.shape, 0 < x.val) ∧
          FlatLayoutOk fl ∧
          0 < fl.modes.length ∧
          fl.modes.val = layoutFlatModes self ∧
          modeListSize fl.modes.val = u64ListProd (intTupleLeaves self.shape) ⦄ := by
  unfold layout.Layout.flatten
  have hs0 : (alloc.vec.Vec.new Std.U64).val.length + (intTupleLeaves self.shape).length ≤ Usize.max := by
    simpa [alloc.vec.Vec.new] using hs_fit
  have hd0 : (alloc.vec.Vec.new Std.U64).val.length + (intTupleLeaves self.stride).length ≤ Usize.max := by
    simpa [alloc.vec.Vec.new] using hd_fit
  apply WP.spec_bind (int_tuple_flatten_spec self.shape (alloc.vec.Vec.new Std.U64) hs0)
  intro s hs
  have hs_eq : s.val = intTupleLeaves self.shape := by simpa [alloc.vec.Vec.new] using hs
  apply WP.spec_bind (int_tuple_flatten_spec self.stride (alloc.vec.Vec.new Std.U64) hd0)
  intro d hd
  have hd_eq : d.val = intTupleLeaves self.stride := by simpa [alloc.vec.Vec.new] using hd
  by_cases hne : alloc.vec.Vec.len s != alloc.vec.Vec.len d
  · simp only [hne, ↓reduceIte, WP.spec_ok]
    intro heq
    have hlen_eq : alloc.vec.Vec.len s = alloc.vec.Vec.len d :=
      UScalar.eq_of_val_eq (by simpa [alloc.vec.Vec.len, hs_eq, hd_eq] using heq)
    simp [hlen_eq] at hne
  · simp only [hne]
    have hlen_eq : s.val.length = d.val.length := by
      simpa [alloc.vec.Vec.len] using hne
    have hleaves_len : (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length := by
      rwa [← hs_eq, ← hd_eq]
    apply WP.spec_bind (Pₘ := fun modes1 =>
      modes1.val = List.zipWith (fun sh st => ({ shape := sh, stride := st } : layout.Mode)) s.val d.val)
    · unfold layout.Layout.flatten_loop
      apply loop.spec_decr_nat
        (fun (st : alloc.vec.Vec layout.Mode × Usize) => s.val.length - st.2.val)
        (fun st => st.2.val ≤ s.val.length ∧
          st.1.val = List.zipWith (fun sh st' => ({ shape := sh, stride := st' } : layout.Mode))
            (s.val.take st.2.val) (d.val.take st.2.val))
      · intro ⟨modes, i⟩ ⟨hle, hinv⟩
        dsimp only at hle hinv
        unfold layout.Layout.flatten_loop.body
        by_cases hlt : i < alloc.vec.Vec.len s
        · simp only [hlt, ↓reduceIte]
          have hlt_v : i.val < s.val.length := by simpa [alloc.vec.Vec.len] using hlt
          step with alloc.vec.Vec.index_usize_spec as ⟨sv, hsv⟩
          step with alloc.vec.Vec.index_usize_spec as ⟨dv, hdv⟩
          have hmodes_len : modes.val.length = i.val := by
            rw [hinv, List.length_zipWith, List.length_take, List.length_take]; omega
          have _hpush_fit : modes.val.length < Usize.max := by
            have : s.val.length ≤ Usize.max := s.property
            omega
          step with alloc.vec.Vec.push_spec as ⟨modes1, hmodes1⟩
          have hi_fit : i.val + (1#usize).val ≤ Usize.max := by
            have : s.val.length ≤ Usize.max := s.property
            change i.val + 1 ≤ Usize.max; omega
          step with Usize.add_spec hi_fit as ⟨i4, hi4⟩
          have hi4' : i4.val = i.val + 1 := by simpa using hi4
          refine ⟨by omega, ?_, by omega⟩
          rw [hmodes1, hinv, hi4',
            List.take_succ_eq_append_getElem hlt_v,
            List.take_succ_eq_append_getElem (by omega : i.val < d.val.length),
            List.zipWith_append (by simp; omega)]
          simp [hsv, hdv]
        · simp only [hlt, ↓reduceIte, WP.spec_ok]
          have hge : s.val.length ≤ i.val := by
            have : ¬(i.val < s.val.length) := by simpa [alloc.vec.Vec.len] using hlt
            omega
          rw [hinv, List.take_of_length_le hge, List.take_of_length_le (by omega)]
      · refine ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity]⟩
    · intro modes1 hmodes1
      apply WP.spec_mono (flat_layout_new_spec modes1)
      intro r hr
      have hshapes_map : modes1.val.map (fun m => m.shape) = s.val := by
        rw [hmodes1]
        clear hmodes1 hr
        have haux : ∀ (xs ys : List Std.U64), xs.length = ys.length →
            (List.zipWith (fun sh st => ({ shape := sh, stride := st } : layout.Mode)) xs ys).map
              (fun m => m.shape) = xs := by
          intro xs
          induction xs with
          | nil => intro ys _; simp
          | cons x xt ih =>
            intro ys hlen'
            cases ys with
            | nil => simp at hlen'
            | cons y yt => simp [ih yt (by simpa using hlen')]
        exact haux s.val d.val hlen_eq
      cases r with
      | Err e =>
        obtain ⟨rfl, m, hm, hm0⟩ := hr
        refine ⟨hleaves_len, m.shape, ?_, hm0⟩
        rw [← hs_eq, ← hshapes_map]
        exact List.mem_map_of_mem hm
      | Ok fl =>
        obtain ⟨hok, hpos_len, hfl_modes⟩ := hr
        have hpos_shapes : ∀ x ∈ intTupleLeaves self.shape, 0 < x.val := by
          intro x hx
          rw [← hs_eq, ← hshapes_map] at hx
          obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hx
          have hnonempty : modes1.val.isEmpty = false := by
            cases hml : modes1.val with
            | nil => simp [hml] at hm
            | cons _ _ => rfl
          rw [hnonempty] at hfl_modes
          exact hok m (by simpa [hfl_modes] using hm)
        have hfl_eq : fl.modes.val = layoutFlatModes self := by
          unfold layoutFlatModes
          dsimp only
          have hise : modes1.val.isEmpty = (intTupleLeaves self.shape).isEmpty := by
            rw [← hs_eq, ← hshapes_map]
            cases modes1.val <;> rfl
          rw [hfl_modes, hise, hmodes1, hs_eq, hd_eq]
        refine ⟨hleaves_len, hpos_shapes, hok, hpos_len, hfl_eq, ?_⟩
        rw [hfl_eq, modeListSize_layoutFlatModes self hleaves_len]

/-- `Layout::size` returns the exact product of `self.shape` leaves. -/
theorem layout_size_spec (self : layout.Layout) :
    layout.Layout.size self ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ x ∈ intTupleLeaves self.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves self.shape))
      | .Ok s => s.val = u64ListProd (intTupleLeaves self.shape) ⦄ := by
  unfold layout.Layout.size
  exact int_tuple_size_spec self.shape

/-- `Layout::cosize` equals the exact cosize of its flattened `FlatLayout`, characterizing all errors
so every valid layout whose cosize fits `u64` is guaranteed to return `Ok`. -/
theorem layout_cosize_spec (self : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hd_fit : (intTupleLeaves self.stride).length ≤ Usize.max) :
    layout.Layout.cosize self ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.shape).length ≠ (intTupleLeaves self.stride).length
      | .Err .ZeroExtent =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          ∃ x ∈ intTupleLeaves self.shape, x.val = 0
      | .Err .Overflow =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          (∀ x ∈ intTupleLeaves self.shape, 0 < x.val) ∧
          U64.max < modeListCosize (layoutFlatModes self)
      | .Err _ => False
      | .Ok c =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          (∀ x ∈ intTupleLeaves self.shape, 0 < x.val) ∧
          c.val = modeListCosize (layoutFlatModes self) ⦄ := by
  unfold layout.Layout.cosize
  apply WP.spec_bind (layout_flatten_spec self hs_fit hd_fit)
  intro r hr
  cases r with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr ⊢
    all_goals exact hr
  | Ok fl =>
    obtain ⟨hlen, hpos, hok, _, hmodes, _⟩ := hr
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_mono (flat_layout_cosize_spec fl)
    intro r2 hr2
    cases r2 with
    | Err e =>
      obtain ⟨rfl, hov⟩ := hr2
      exact ⟨hlen, hpos, by rw [← hmodes]; exact hov hok⟩
    | Ok c =>
      refine ⟨hlen, hpos, ?_⟩
      rw [hr2.2, hmodes]

/-- `Layout::crd2idx` evaluates the exact colexicographical offset of its flattened `FlatLayout`,
strictly below `cosize` for every `idx < size`, and characterizes every error variant so every
valid layout whose offset fits `u64` is guaranteed to return `Ok`. -/
theorem layout_crd2idx_spec (self : layout.Layout) (idx : U64)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hd_fit : (intTupleLeaves self.stride).length ≤ Usize.max) :
    layout.Layout.crd2idx self idx ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.shape).length ≠ (intTupleLeaves self.stride).length
      | .Err .ZeroExtent =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          ∃ x ∈ intTupleLeaves self.shape, x.val = 0
      | .Err .Overflow =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          (∀ x ∈ intTupleLeaves self.shape, 0 < x.val) ∧
          U64.max < crd2idxPrefix (layoutFlatModes self) idx.val (layoutFlatModes self).length
      | .Err _ => False
      | .Ok off =>
          (intTupleLeaves self.shape).length = (intTupleLeaves self.stride).length ∧
          (∀ x ∈ intTupleLeaves self.shape, 0 < x.val) ∧
          off.val = crd2idxPrefix (layoutFlatModes self) idx.val (layoutFlatModes self).length ∧
          (idx.val < u64ListProd (intTupleLeaves self.shape) →
            off.val < modeListCosize (layoutFlatModes self)) ⦄ := by
  unfold layout.Layout.crd2idx
  apply WP.spec_bind (layout_flatten_spec self hs_fit hd_fit)
  intro r hr
  cases r with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr ⊢
    all_goals exact hr
  | Ok fl =>
    obtain ⟨hlen, hpos, hok, _, hmodes, hsz⟩ := hr
    have hlen_fl : fl.modes.length = (layoutFlatModes self).length := by
      change fl.modes.val.length = _; rw [hmodes]
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_mono (flat_layout_crd2idx_spec fl idx)
    intro r2 hr2
    cases r2 with
    | Err e =>
      rcases hr2 with ⟨rfl, hnotok⟩ | ⟨rfl, hov⟩
      · exact False.elim (hnotok hok)
      · exact ⟨hlen, hpos, by rwa [hmodes, hlen_fl] at hov⟩
    | Ok off =>
      obtain ⟨_, hoff, hlt⟩ := hr2
      refine ⟨hlen, hpos, ?_, fun hidx => ?_⟩
      · rw [hoff, hmodes, hlen_fl]
      · have h := hlt (by rwa [hsz])
        rwa [hmodes] at h

/-! ## `TiledCopy` geometry and 2D thread-value collision freedom -/

/-- `TiledCopy::new` validates that both `thr_layout` and `val_layout` sizes fit `u64`. -/
theorem tiled_copy_new_spec (atom : copy.CopyAtom) (thr_layout val_layout : layout.Layout) :
    copy.TiledCopy.new atom thr_layout val_layout ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ x ∈ intTupleLeaves thr_layout.shape, 0 < x.val) →
           (∀ x ∈ intTupleLeaves val_layout.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves thr_layout.shape) ∨
            U64.max < u64ListProd (intTupleLeaves val_layout.shape))
      | .Ok tc =>
          tc = { atom, thr_layout, val_layout } ∧
          u64ListProd (intTupleLeaves thr_layout.shape) ≤ U64.max ∧
          u64ListProd (intTupleLeaves val_layout.shape) ≤ U64.max ⦄ := by
  unfold copy.TiledCopy.new
  apply WP.spec_bind (layout_size_spec thr_layout)
  intro r1 hr1
  cases r1 with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact ⟨hr1.1, fun ht _ => Or.inl (hr1.2 ht)⟩
  | Ok s1 =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_size_spec val_layout)
    intro r2 hr2
    cases r2 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact ⟨hr2.1, fun _ hv => Or.inr (hr2.2 hv)⟩
    | Ok s2 =>
      simp only [bind_ok, WP.spec_ok]
      exact ⟨trivial, by rw [← hr1]; exact u64_val_le_max s1, by rw [← hr2]; exact u64_val_le_max s2⟩

theorem tiled_copy_num_threads_spec (self : copy.TiledCopy) :
    copy.TiledCopy.num_threads self ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ x ∈ intTupleLeaves self.thr_layout.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves self.thr_layout.shape))
      | .Ok n => n.val = u64ListProd (intTupleLeaves self.thr_layout.shape) ⦄ := by
  unfold copy.TiledCopy.num_threads
  exact layout_size_spec self.thr_layout

theorem tiled_copy_vals_per_thread_spec (self : copy.TiledCopy) :
    copy.TiledCopy.vals_per_thread self ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ x ∈ intTupleLeaves self.val_layout.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves self.val_layout.shape))
      | .Ok v => v.val = u64ListProd (intTupleLeaves self.val_layout.shape) ⦄ := by
  unfold copy.TiledCopy.vals_per_thread
  exact layout_size_spec self.val_layout

/-- `TiledCopy::tile_elements` returns exact `num_threads * vals_per_thread` or `Overflow`. -/
theorem tiled_copy_tile_elements_spec (self : copy.TiledCopy) :
    copy.TiledCopy.tile_elements self ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧
          ((∀ x ∈ intTupleLeaves self.thr_layout.shape, 0 < x.val) →
           (∀ x ∈ intTupleLeaves self.val_layout.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves self.thr_layout.shape) *
              u64ListProd (intTupleLeaves self.val_layout.shape))
      | .Ok tot =>
          tot.val = u64ListProd (intTupleLeaves self.thr_layout.shape) *
            u64ListProd (intTupleLeaves self.val_layout.shape) ⦄ := by
  unfold copy.TiledCopy.tile_elements
  apply WP.spec_bind (tiled_copy_num_threads_spec self)
  intro r1 hr1
  cases r1 with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    refine ⟨hr1.1, fun ht hv => ?_⟩
    have hv_pos := u64ListProd_pos _ hv
    have hov := hr1.2 ht
    have hle : u64ListProd (intTupleLeaves self.thr_layout.shape) * 1 ≤
        u64ListProd (intTupleLeaves self.thr_layout.shape) *
          u64ListProd (intTupleLeaves self.val_layout.shape) := Nat.mul_le_mul_left _ hv_pos
    omega
  | Ok n =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (tiled_copy_vals_per_thread_spec self)
    intro r2 hr2
    cases r2 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      refine ⟨hr2.1, fun ht hv => ?_⟩
      have ht_pos := u64ListProd_pos _ ht
      have hov := hr2.2 hv
      have hle : 1 * u64ListProd (intTupleLeaves self.val_layout.shape) ≤
          u64ListProd (intTupleLeaves self.thr_layout.shape) *
            u64ListProd (intTupleLeaves self.val_layout.shape) := Nat.mul_le_mul_right _ ht_pos
      omega
    | Ok v =>
      simp only [lift, bind_ok]
      cases hmul : U64.checked_mul n v with
      | none =>
        simp only [core.option.Option.ok_or, WP.spec_ok]
        refine ⟨trivial, fun _ _ => ?_⟩
        have hov := u64_checked_mul_none hmul
        rwa [hr1, hr2] at hov
      | some tot =>
        simp only [core.option.Option.ok_or, WP.spec_ok]
        rw [u64_checked_mul_some hmul, hr1, hr2]

/-- `TiledCopy::tv_to_tile_offset` bounds-checks `(thr_idx, val_idx)` against `(num_threads, vals_per_thread)`,
characterizes every error variant so valid representable coordinates are guaranteed to succeed,
and returns the exact sum `crd2idx(thr_layout, thr_idx) + crd2idx(val_layout, val_idx)`. -/
theorem tiled_copy_tv_to_tile_offset_spec (self : copy.TiledCopy) (thr_idx val_idx : U64)
    (hts_fit : (intTupleLeaves self.thr_layout.shape).length ≤ Usize.max)
    (htd_fit : (intTupleLeaves self.thr_layout.stride).length ≤ Usize.max)
    (hvs_fit : (intTupleLeaves self.val_layout.shape).length ≤ Usize.max)
    (hvd_fit : (intTupleLeaves self.val_layout.stride).length ≤ Usize.max) :
    copy.TiledCopy.tv_to_tile_offset self thr_idx val_idx ⦃ r =>
      match r with
      | .Err .OutOfBounds =>
          u64ListProd (intTupleLeaves self.thr_layout.shape) ≤ thr_idx.val ∨
          u64ListProd (intTupleLeaves self.val_layout.shape) ≤ val_idx.val
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.thr_layout.shape).length ≠ (intTupleLeaves self.thr_layout.stride).length ∨
          (intTupleLeaves self.val_layout.shape).length ≠ (intTupleLeaves self.val_layout.stride).length
      | .Err .ZeroExtent =>
          (∃ x ∈ intTupleLeaves self.thr_layout.shape, x.val = 0) ∨
          (∃ x ∈ intTupleLeaves self.val_layout.shape, x.val = 0)
      | .Err .Overflow =>
          ((∀ x ∈ intTupleLeaves self.thr_layout.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves self.thr_layout.shape)) ∨
          ((∀ x ∈ intTupleLeaves self.val_layout.shape, 0 < x.val) →
            U64.max < u64ListProd (intTupleLeaves self.val_layout.shape)) ∨
          U64.max <
            crd2idxPrefix (layoutFlatModes self.thr_layout) thr_idx.val (layoutFlatModes self.thr_layout).length +
            crd2idxPrefix (layoutFlatModes self.val_layout) val_idx.val (layoutFlatModes self.val_layout).length
      | .Err _ => False
      | .Ok off =>
          thr_idx.val < u64ListProd (intTupleLeaves self.thr_layout.shape) ∧
          val_idx.val < u64ListProd (intTupleLeaves self.val_layout.shape) ∧
          off.val =
            crd2idxPrefix (layoutFlatModes self.thr_layout) thr_idx.val (layoutFlatModes self.thr_layout).length +
            crd2idxPrefix (layoutFlatModes self.val_layout) val_idx.val (layoutFlatModes self.val_layout).length ⦄ := by
  unfold copy.TiledCopy.tv_to_tile_offset
  apply WP.spec_bind (layout_size_spec self.thr_layout)
  intro r0 hr0
  cases r0 with
  | Err e =>
    obtain ⟨rfl, hov⟩ := hr0
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact Or.inl hov
  | Ok nt =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    by_cases ht_oob : nt ≤ thr_idx
    · simp only [ht_oob, ↓reduceIte, WP.spec_ok]
      left; rw [← hr0]; exact ht_oob
    · simp only [ht_oob, ↓reduceIte]
      have ht_lt : thr_idx.val < u64ListProd (intTupleLeaves self.thr_layout.shape) := by
        rw [← hr0]; change ¬(nt.val ≤ thr_idx.val) at ht_oob; omega
      apply WP.spec_bind (layout_size_spec self.val_layout)
      intro r1 hr1
      cases r1 with
      | Err e =>
        obtain ⟨rfl, hov⟩ := hr1
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        exact Or.inr (Or.inl hov)
      | Ok nv =>
        simp only [bind_ok]
        by_cases hv_oob : nv ≤ val_idx
        · simp only [hv_oob, ↓reduceIte, WP.spec_ok]
          right; rw [← hr1]; exact hv_oob
        · simp only [hv_oob, ↓reduceIte]
          have hv_lt : val_idx.val < u64ListProd (intTupleLeaves self.val_layout.shape) := by
            rw [← hr1]; change ¬(nv.val ≤ val_idx.val) at hv_oob; omega
          apply WP.spec_bind (layout_crd2idx_spec self.thr_layout thr_idx hts_fit htd_fit)
          intro r2 hr2
          cases r2 with
          | Err e =>
            cases e <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr2 ⊢
            · exact Or.inl hr2.2
            · exact Or.inl hr2
            · exact Or.inr (Or.inr (by omega))
          | Ok toff =>
            simp only [bind_ok]
            apply WP.spec_bind (layout_crd2idx_spec self.val_layout val_idx hvs_fit hvd_fit)
            intro r3 hr3
            cases r3 with
            | Err e =>
              cases e <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr3 ⊢
              · exact Or.inr hr3.2
              · exact Or.inr hr3
              · exact Or.inr (Or.inr (by omega))
            | Ok voff =>
              simp only [lift, bind_ok]
              cases hadd : U64.checked_add toff voff with
              | none =>
                simp [core.option.Option.ok_or, WP.spec_ok]
                have hov := u64_checked_add_none hadd
                exact Or.inr (Or.inr (by rw [← hr2.2.2.1, ← hr3.2.2.1]; exact hov))
              | some tot =>
                simp only [core.option.Option.ok_or, WP.spec_ok]
                have htot := u64_checked_add_some hadd
                exact ⟨ht_lt, hv_lt, by rw [htot, hr2.2.2.1, hr3.2.2.1]⟩

/-- 2D thread-value injectivity of `(t, v) ↦ crd2idx(tModes, t) + crd2idx(vModes, v)` is equivalent
to 1D injectivity of `tModes ++ vModes`. -/
private theorem tv_injective_iff_append_injective
    (tModes vModes : List layout.Mode)
    (ht_ok : ∀ m ∈ tModes, ModeOk m) (hv_ok : ∀ m ∈ vModes, ModeOk m) :
    (∀ i j, i < modeListSize (tModes ++ vModes) → j < modeListSize (tModes ++ vModes) →
      crd2idxPrefix (tModes ++ vModes) i (tModes ++ vModes).length =
        crd2idxPrefix (tModes ++ vModes) j (tModes ++ vModes).length → i = j) ↔
    (∀ t₁ v₁ t₂ v₂,
      t₁ < modeListSize tModes → v₁ < modeListSize vModes →
      t₂ < modeListSize tModes → v₂ < modeListSize vModes →
      crd2idxPrefix tModes t₁ tModes.length + crd2idxPrefix vModes v₁ vModes.length =
        crd2idxPrefix tModes t₂ tModes.length + crd2idxPrefix vModes v₂ vModes.length →
      t₁ = t₂ ∧ v₁ = v₂) := by
  have hst_pos : 0 < modeListSize tModes := modeListSize_pos_of_ok tModes ht_ok
  have hok_all : ∀ m ∈ tModes ++ vModes, ModeOk m := fun m hm => by
    rcases List.mem_append.mp hm with h | h
    · exact ht_ok m h
    · exact hv_ok m h
  have hok_idx : ∀ (ms : List layout.Mode), (∀ m ∈ ms, ModeOk m) → ∀ j < ms.length, ModeOk (ms[j]!) := by
    intro ms hok j hj
    rw [getElem!_pos ms j hj]; exact hok _ (List.getElem_mem hj)
  have heval_tv : ∀ t v, t < modeListSize tModes → v < modeListSize vModes →
      t + modeListSize tModes * v < modeListSize (tModes ++ vModes) ∧
      crd2idxPrefix (tModes ++ vModes) (t + modeListSize tModes * v) (tModes ++ vModes).length =
        crd2idxPrefix tModes t tModes.length + crd2idxPrefix vModes v vModes.length := by
    intro t v ht hv
    set St := modeListSize tModes
    have hlt : t + St * v < St * modeListSize vModes := by
      have h1 : St * (v + 1) ≤ St * modeListSize vModes := Nat.mul_le_mul_left St (by omega)
      rw [Nat.mul_add, Nat.mul_one] at h1; omega
    have hlt_app : t + St * v < modeListSize (tModes ++ vModes) := by
      rw [modeListSize_append_list]; exact hlt
    refine ⟨hlt_app, ?_⟩
    rw [← crd2idxMod_eq_crd2idx (tModes ++ vModes) (t + St * v) (hok_idx _ hok_all) hlt_app,
      crd2idxMod_append_list tModes vModes (t + St * v) ht_ok,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht,
      Nat.add_mul_div_left t v hst_pos, Nat.div_eq_of_lt ht, Nat.zero_add,
      crd2idxMod_eq_crd2idx tModes t (hok_idx _ ht_ok) ht,
      crd2idxMod_eq_crd2idx vModes v (hok_idx _ hv_ok) hv]
  constructor
  · intro hinj t₁ v₁ t₂ v₂ ht₁ hv₁ ht₂ hv₂ heq
    obtain ⟨hk₁, hc₁⟩ := heval_tv t₁ v₁ ht₁ hv₁
    obtain ⟨hk₂, hc₂⟩ := heval_tv t₂ v₂ ht₂ hv₂
    have hk_eq : t₁ + modeListSize tModes * v₁ = t₂ + modeListSize tModes * v₂ :=
      hinj _ _ hk₁ hk₂ (by rw [hc₁, hc₂, heq])
    have hv_eq : v₁ = v₂ := by
      have h1 := congrArg (· / modeListSize tModes) hk_eq
      rw [Nat.add_mul_div_left t₁ v₁ hst_pos, Nat.div_eq_of_lt ht₁, Nat.zero_add,
          Nat.add_mul_div_left t₂ v₂ hst_pos, Nat.div_eq_of_lt ht₂, Nat.zero_add] at h1
      exact h1
    subst hv_eq
    exact ⟨by omega, rfl⟩
  · intro h2d i j hi hj heq
    set St := modeListSize tModes
    have hi_sz : i < St * modeListSize vModes := by rwa [modeListSize_append_list] at hi
    have hj_sz : j < St * modeListSize vModes := by rwa [modeListSize_append_list] at hj
    have hti : i % St < St := Nat.mod_lt i hst_pos
    have htj : j % St < St := Nat.mod_lt j hst_pos
    have hvi : i / St < modeListSize vModes := (Nat.div_lt_iff_lt_mul hst_pos).mpr (by rw [Nat.mul_comm]; exact hi_sz)
    have hvj : j / St < modeListSize vModes := (Nat.div_lt_iff_lt_mul hst_pos).mpr (by rw [Nat.mul_comm]; exact hj_sz)
    have hi_dec : i % St + St * (i / St) = i := by have := Nat.div_add_mod i St; omega
    have hj_dec : j % St + St * (j / St) = j := by have := Nat.div_add_mod j St; omega
    obtain ⟨_, hci⟩ := heval_tv (i % St) (i / St) hti hvi
    obtain ⟨_, hcj⟩ := heval_tv (j % St) (j / St) htj hvj
    rw [hi_dec] at hci; rw [hj_dec] at hcj
    have ⟨ht_eq, hv_eq⟩ := h2d (i % St) (i / St) (j % St) (j / St) hti hvi htj hvj (by rw [← hci, ← hcj, heq])
    rw [← hi_dec, ← hj_dec, ht_eq, hv_eq]

/-- `TiledCopy::is_collision_free` is sound and complete for unbounded 2D thread-value collision freedom:
characterizes every error variant so valid representable layouts are guaranteed to succeed, and
when `Ok b`, `b = true` iff distinct `(thr_idx, val_idx)` pairs map to strictly distinct tile offsets. -/
theorem tiled_copy_is_collision_free_spec (self : copy.TiledCopy)
    (hts_fit : (intTupleLeaves self.thr_layout.shape).length ≤ Usize.max)
    (htd_fit : (intTupleLeaves self.thr_layout.stride).length ≤ Usize.max)
    (hvs_fit : (intTupleLeaves self.val_layout.shape).length ≤ Usize.max)
    (hvd_fit : (intTupleLeaves self.val_layout.stride).length ≤ Usize.max)
    (hcomb_fit : (layoutFlatModes self.thr_layout).length + (layoutFlatModes self.val_layout).length ≤ Usize.max) :
    copy.TiledCopy.is_collision_free self ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.thr_layout.shape).length ≠ (intTupleLeaves self.thr_layout.stride).length ∨
          (intTupleLeaves self.val_layout.shape).length ≠ (intTupleLeaves self.val_layout.stride).length
      | .Err .ZeroExtent =>
          (∃ x ∈ intTupleLeaves self.thr_layout.shape, x.val = 0) ∨
          (∃ x ∈ intTupleLeaves self.val_layout.shape, x.val = 0)
      | .Err .Overflow =>
          U64.max < modeListSpanSum (layoutFlatModes self.thr_layout ++ layoutFlatModes self.val_layout)
      | .Err _ => False
      | .Ok b =>
          (∀ x ∈ intTupleLeaves self.thr_layout.shape, 0 < x.val) ∧
          (∀ x ∈ intTupleLeaves self.val_layout.shape, 0 < x.val) ∧
          (b = true ↔
            ∀ t₁ v₁ t₂ v₂,
              t₁ < u64ListProd (intTupleLeaves self.thr_layout.shape) →
              v₁ < u64ListProd (intTupleLeaves self.val_layout.shape) →
              t₂ < u64ListProd (intTupleLeaves self.thr_layout.shape) →
              v₂ < u64ListProd (intTupleLeaves self.val_layout.shape) →
              crd2idxPrefix (layoutFlatModes self.thr_layout) t₁ (layoutFlatModes self.thr_layout).length +
                crd2idxPrefix (layoutFlatModes self.val_layout) v₁ (layoutFlatModes self.val_layout).length =
                crd2idxPrefix (layoutFlatModes self.thr_layout) t₂ (layoutFlatModes self.thr_layout).length +
                crd2idxPrefix (layoutFlatModes self.val_layout) v₂ (layoutFlatModes self.val_layout).length →
              t₁ = t₂ ∧ v₁ = v₂) ⦄ := by
  unfold copy.TiledCopy.is_collision_free
  apply WP.spec_bind (layout_flatten_spec self.thr_layout hts_fit htd_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    · exact Or.inl hr1.2
    · exact Or.inl hr1
  | Ok tf =>
    obtain ⟨_, ht_pos, ht_ok, _, ht_modes, ht_sz⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_flatten_spec self.val_layout hvs_fit hvd_fit)
    intro r2 hr2
    cases r2 with
    | Err e =>
      cases e <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr2 ⊢
      · exact Or.inr hr2.2
      · exact Or.inr hr2
    | Ok vf =>
      obtain ⟨_, hv_pos, hv_ok, _, hv_modes, hv_sz⟩ := hr2
      simp only [bind_ok]
      have hfit_b : tf.modes.length + vf.modes.length ≤ Usize.max := by
        change tf.modes.val.length + vf.modes.val.length ≤ Usize.max
        rwa [ht_modes, hv_modes]
      apply WP.spec_bind (flat_layout_beside_spec tf vf hfit_b)
      intro fl hfl
      have hfl_eq : fl.modes.val = layoutFlatModes self.thr_layout ++ layoutFlatModes self.val_layout := by
        rw [hfl, ht_modes, hv_modes]
      have hfl_ok : FlatLayoutOk fl := fun m hm => by
        rw [hfl] at hm
        rcases List.mem_append.mp hm with h | h
        · exact ht_ok m h
        · exact hv_ok m h
      apply WP.spec_mono (flat_layout_is_injective_spec fl)
      intro r3 hr3
      cases r3 with
      | Err e =>
        cases e with
        | ZeroExtent => exact False.elim (hr3 hfl_ok)
        | Overflow => rw [← hfl_eq]; exact hr3.2
        | _ => exact False.elim hr3
      | Ok b =>
        obtain ⟨_, hbij⟩ := hr3
        have hfl_len : fl.modes.length = (layoutFlatModes self.thr_layout ++ layoutFlatModes self.val_layout).length := by
          change fl.modes.val.length = _; rw [hfl_eq]
        have ht_ok_m : ∀ m ∈ layoutFlatModes self.thr_layout, ModeOk m := fun m hm => ht_ok m (by simpa [ht_modes] using hm)
        have hv_ok_m : ∀ m ∈ layoutFlatModes self.val_layout, ModeOk m := fun m hm => hv_ok m (by simpa [hv_modes] using hm)
        refine ⟨ht_pos, hv_pos, ?_⟩
        rw [hbij, hfl_eq, hfl_len, tv_injective_iff_append_injective _ _ ht_ok_m hv_ok_m]
        rw [← ht_modes, ht_sz, ← hv_modes, hv_sz]

/-! ## `PackedLayout` bit/byte addressing and in-bounds storage -/

/-- `PackedLayout::storage_bytes` characterizes every error variant (guaranteeing `Ok` whenever the
layout is valid and `cosize * elemBits ≤ u64::MAX`) and returns exact `⌈cosize * elemBits / 8⌉`. -/
theorem packed_layout_storage_bytes_spec (self : subbyte.PackedLayout)
    (hs_fit : (intTupleLeaves self.layout.shape).length ≤ Usize.max)
    (hd_fit : (intTupleLeaves self.layout.stride).length ≤ Usize.max) :
    subbyte.PackedLayout.storage_bytes self ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.layout.shape).length ≠ (intTupleLeaves self.layout.stride).length
      | .Err .ZeroExtent =>
          (intTupleLeaves self.layout.shape).length = (intTupleLeaves self.layout.stride).length ∧
          ∃ x ∈ intTupleLeaves self.layout.shape, x.val = 0
      | .Err .Overflow =>
          (intTupleLeaves self.layout.shape).length = (intTupleLeaves self.layout.stride).length ∧
          (∀ x ∈ intTupleLeaves self.layout.shape, 0 < x.val) ∧
          U64.max < modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem
      | .Err _ => False
      | .Ok bytes =>
          (intTupleLeaves self.layout.shape).length = (intTupleLeaves self.layout.stride).length ∧
          (∀ x ∈ intTupleLeaves self.layout.shape, 0 < x.val) ∧
          bytes.val = (modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem + 7) / 8 ⦄ := by
  have heb_ge1 : 1 ≤ elemBitsNat self.elem := by cases self.elem <;> simp [elemBitsNat]
  unfold subbyte.PackedLayout.storage_bytes
  apply WP.spec_bind (layout_cosize_spec self.layout hs_fit hd_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    · exact hr1
    · exact hr1
    · refine ⟨hr1.1, hr1.2.1, ?_⟩
      have h1 : modeListCosize (layoutFlatModes self.layout) * 1 ≤
          modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem :=
        Nat.mul_le_mul_left _ heb_ge1
      have h2 := hr1.2.2
      omega
  | Ok cos =>
    obtain ⟨hlen, hpos, hcos⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (element_bits_spec self.elem)
    intro eb heb
    simp only [lift, bind_ok]
    have hfrom : (core.convert.num.FromU64U32.from eb).val = elemBitsNat self.elem := by
      have h1 : (core.convert.num.FromU64U32.from eb).val = eb.val := by scalar_tac
      rw [h1, heb]
    cases hmul : U64.checked_mul cos (core.convert.num.FromU64U32.from eb) with
    | none =>
      simp [core.option.Option.ok_or,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      have hov := u64_checked_mul_none hmul
      rw [hcos, hfrom] at hov
      exact ⟨hlen, hpos, hov⟩
    | some bits =>
      have hbits := u64_checked_mul_some hmul
      simp only [core.option.Option.ok_or, bind_ok]
      step as ⟨bytes, hbytes⟩
      refine ⟨hlen, hpos, ?_⟩
      rw [hbytes, Nat.ceilDiv_eq_add_pred_div, hbits, hcos, hfrom]
      rfl

/-- `PackedLayout::byte_and_bit_offset` characterizes every error variant (guaranteeing `Ok` on
every valid layout whose bit offset fits `u64`), maps `idx` to exact `(byte, bit)` with `bit < 8`
and `byte * 8 + bit = crd2idx * elemBits`, and proves for every `idx < size` that `byte` stays
strictly below both the closed-form byte footprint and the `Ok` result of `PackedLayout::storage_bytes`
whenever `cosize * elemBits ≤ u64::MAX`. -/
theorem packed_layout_byte_and_bit_offset_spec (self : subbyte.PackedLayout) (idx : U64)
    (hs_fit : (intTupleLeaves self.layout.shape).length ≤ Usize.max)
    (hd_fit : (intTupleLeaves self.layout.stride).length ≤ Usize.max) :
    subbyte.PackedLayout.byte_and_bit_offset self idx ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          (intTupleLeaves self.layout.shape).length ≠ (intTupleLeaves self.layout.stride).length
      | .Err .ZeroExtent =>
          (intTupleLeaves self.layout.shape).length = (intTupleLeaves self.layout.stride).length ∧
          ∃ x ∈ intTupleLeaves self.layout.shape, x.val = 0
      | .Err .Overflow =>
          (intTupleLeaves self.layout.shape).length = (intTupleLeaves self.layout.stride).length ∧
          (∀ x ∈ intTupleLeaves self.layout.shape, 0 < x.val) ∧
          U64.max < crd2idxPrefix (layoutFlatModes self.layout) idx.val (layoutFlatModes self.layout).length *
            elemBitsNat self.elem
      | .Err _ => False
      | .Ok p =>
          (intTupleLeaves self.layout.shape).length = (intTupleLeaves self.layout.stride).length ∧
          (∀ x ∈ intTupleLeaves self.layout.shape, 0 < x.val) ∧
          p.2.val < 8 ∧
          p.1.val * 8 + p.2.val =
            crd2idxPrefix (layoutFlatModes self.layout) idx.val (layoutFlatModes self.layout).length *
              elemBitsNat self.elem ∧
          (idx.val < u64ListProd (intTupleLeaves self.layout.shape) →
            p.1.val < (modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem + 7) / 8 ∧
            (modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem ≤ U64.max →
              subbyte.PackedLayout.storage_bytes self ⦃ rsb => ∃ sb, rsb = .Ok sb ∧ p.1.val < sb.val ⦄)) ⦄ := by
  have heb_ge1 : 1 ≤ elemBitsNat self.elem := by cases self.elem <;> simp [elemBitsNat]
  unfold subbyte.PackedLayout.byte_and_bit_offset
  apply WP.spec_bind (layout_crd2idx_spec self.layout idx hs_fit hd_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    · exact hr1
    · exact hr1
    · refine ⟨hr1.1, hr1.2.1, ?_⟩
      have h1 : crd2idxPrefix (layoutFlatModes self.layout) idx.val (layoutFlatModes self.layout).length * 1 ≤
          crd2idxPrefix (layoutFlatModes self.layout) idx.val (layoutFlatModes self.layout).length *
            elemBitsNat self.elem :=
        Nat.mul_le_mul_left _ heb_ge1
      have h2 := hr1.2.2
      omega
  | Ok elem_off =>
    obtain ⟨hlen, hpos, hoff, hlt_cos⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (element_bits_spec self.elem)
    intro eb heb
    simp only [lift, bind_ok]
    have hfrom : (core.convert.num.FromU64U32.from eb).val = elemBitsNat self.elem := by
      have h1 : (core.convert.num.FromU64U32.from eb).val = eb.val := by scalar_tac
      rw [h1, heb]
    cases hmul : U64.checked_mul elem_off (core.convert.num.FromU64U32.from eb) with
    | none =>
      simp [core.option.Option.ok_or,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      have hov := u64_checked_mul_none hmul
      rw [hoff, hfrom] at hov
      exact ⟨hlen, hpos, hov⟩
    | some bit_off =>
      have hbit := u64_checked_mul_some hmul
      simp only [core.option.Option.ok_or, bind_ok]
      have h8 : (8#u64).val ≠ 0 := by show 8 ≠ 0; omega
      apply WP.spec_bind (U64.div_spec bit_off h8); intro byte hbyte
      apply WP.spec_bind (U64.rem_spec bit_off h8); intro rem hrem
      rw [WP.spec_ok]
      have hrem_lt : rem.val < 8 := by
        rw [hrem]; exact Nat.mod_lt _ (by show 0 < 8; omega)
      have hcast : (UScalar.cast .U8 rem).val = rem.val := by
        rw [UScalar.cast_val_eq, UScalarTy.U8_numBits_eq, Nat.mod_eq_of_lt (by omega)]
      have hdivmod : byte.val * 8 + (UScalar.cast .U8 rem).val = bit_off.val := by
        rw [hcast, hbyte, hrem]
        have h := Nat.div_add_mod bit_off.val 8
        change bit_off.val / 8 * 8 + bit_off.val % 8 = bit_off.val
        omega
      refine ⟨hlen, hpos, by dsimp only; omega, by dsimp only; rw [hdivmod, hbit, hoff, hfrom], fun hidx => ?_⟩
      dsimp only
      have he_lt := hlt_cos hidx
      have hbit_lt : bit_off.val < modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem := by
        rw [hbit, hfrom]
        have h1 : (elem_off.val + 1) * elemBitsNat self.elem ≤
            modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem :=
          Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have hbyte_lt : byte.val < (modeListCosize (layoutFlatModes self.layout) * elemBitsNat self.elem + 7) / 8 := by
        omega
      refine ⟨hbyte_lt, fun hfit_sb => ?_⟩
      apply WP.spec_mono (packed_layout_storage_bytes_spec self hs_fit hd_fit)
      intro rsb hrsb
      cases rsb with
      | Err e =>
        cases e with
        | ZeroExtent =>
          obtain ⟨_, x, hx, hx0⟩ := hrsb
          have := hpos x hx; omega
        | CongruenceMismatch => exact False.elim (hrsb hlen)
        | Overflow => have := hrsb.2.2; omega
        | _ => exact False.elim hrsb
      | Ok sb =>
        exact ⟨sb, rfl, by rw [hrsb.2.2]; exact hbyte_lt⟩

end Rime.Cute
