import Rime.Cute.Copy
import Rime.Cute.Compose
import Rime.Cute.Subbyte

/-!
# Formal Aeneas proofs for hierarchical `Layout` algebra and `subbyte` helpers (`rime-cute`)

Completes deductive Lean 4 verification of the remaining `rime-cute` hierarchical layout
constructors/algebra (`Layout::{from_flat, col_major, row_major, rank, coalesce, complement,
logical_product, contiguous_stride, is_contiguous}`) and subbyte/scale-factor helpers
(`ElementBits::{elems_per_byte, whole_bytes}`, `BlockScaleKind::{elem_bits, scale_group_size}`,
`PackedLayout::new`, and `blackwell_scale_factor_layout_128x4`).
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

/-! ## `ElementBits`, `BlockScaleKind`, `PackedLayout::new`, and hierarchical `blackwell_scale_factor_layout_128x4` -/

/-- `ElementBits::elems_per_byte` returns exact sub-byte packing factor (`4` for 2-bit, `2` for
4-bit, `1` for byte-addressed formats), satisfying `epb * bits = 8` for every sub-byte width. -/
theorem element_bits_elems_per_byte_spec (e : subbyte.ElementBits) :
    subbyte.ElementBits.elems_per_byte e ⦃ n =>
      (elemBitsNat e < 8 → n.val * elemBitsNat e = 8) ∧
      (8 ≤ elemBitsNat e → n.val = 1) ⦄ := by
  cases e <;> simp [subbyte.ElementBits.elems_per_byte, elemBitsNat, WP.spec_ok]

/-- `ElementBits::whole_bytes` returns `none` iff `bits < 8`, and `some b` with `b * 8 = bits`
for every byte-addressed element width. -/
theorem element_bits_whole_bytes_spec (e : subbyte.ElementBits) :
    subbyte.ElementBits.whole_bytes e ⦃ r =>
      match r with
      | none => elemBitsNat e < 8
      | some b => b.val * 8 = elemBitsNat e ⦄ := by
  cases e <;> simp [subbyte.ElementBits.whole_bytes, elemBitsNat, WP.spec_ok]

/-- `BlockScaleKind::elem_bits` maps each block-scaled format to its exact code width. -/
theorem block_scale_kind_elem_bits_spec (k : subbyte.BlockScaleKind) :
    subbyte.BlockScaleKind.elem_bits k ⦃ e =>
      match k with
      | .MxFp8 => e = .Bits8
      | .NvFp4 => e = .Bits4
      | .MxFp4 => e = .Bits4
      | .Ternary _ => e = .Bits2 ⦄ := by
  cases k <;> simp [subbyte.BlockScaleKind.elem_bits, WP.spec_ok]

/-- `BlockScaleKind::scale_group_size` returns exact hardware scale-group width (`32` for OCP
MXFP8/MXFP4, `16` for NVFP4, `group_size` for ternary). -/
theorem block_scale_kind_scale_group_size_spec (k : subbyte.BlockScaleKind) :
    subbyte.BlockScaleKind.scale_group_size k ⦃ g =>
      match k with
      | .MxFp8 => g.val = 32
      | .NvFp4 => g.val = 16
      | .MxFp4 => g.val = 32
      | .Ternary gs => g = gs ⦄ := by
  cases k <;> simp [subbyte.BlockScaleKind.scale_group_size, WP.spec_ok]

/-- `PackedLayout::new` constructs the exact `(elem, layout)` record. -/
theorem packed_layout_new_spec (elem : subbyte.ElementBits) (l : layout.Layout) :
    subbyte.PackedLayout.new elem l ⦃ pl => pl = { elem, layout := l } ⦄ := by
  simp [subbyte.PackedLayout.new, WP.spec_ok]

theorem int_tuple_pair_spec (a b : layout.IntTuple) :
    layout.IntTuple.pair a b ⦃ t =>
      ∃ v, t = .Tuple v ∧ v.val = [a, b] ∧
        intTupleLeaves t = intTupleLeaves a ++ intTupleLeaves b ⦄ := by
  unfold layout.IntTuple.pair layout.IntTuple.push_pair
  have h0 : (alloc.vec.Vec.with_capacity layout.IntTuple 2#usize).val.length < Usize.max := by
    simp [alloc.vec.Vec.with_capacity]; scalar_tac
  step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
  have h1 : v1.val.length < Usize.max := by
    rw [hv1]; simp [alloc.vec.Vec.with_capacity]; scalar_tac
  step with alloc.vec.Vec.push_spec as ⟨v2, hv2⟩
  have hv2_eq : v2.val = [a, b] := by simp [hv2, hv1, alloc.vec.Vec.with_capacity]
  refine ⟨v2, rfl, hv2_eq, ?_⟩
  rw [intTupleLeaves_tuple, hv2_eq, intTupleListLeaves_cons, intTupleListLeaves_cons,
    intTupleListLeaves_nil, List.append_nil]

private theorem intTupleLeaves_map_leaf (xs : List Std.U64) :
    intTupleListLeaves (xs.map layout.IntTuple.Leaf) = xs := by
  induction xs with
  | nil => exact intTupleListLeaves_nil
  | cons x xt ih =>
    rw [List.map_cons, intTupleListLeaves_cons, intTupleLeaves_leaf, ih]
    rfl

/-- `IntTuple::leaves` builds a 1-level tuple of `Leaf` nodes matching `values` verbatim. -/
theorem int_tuple_leaves_spec (values : Slice U64) :
    layout.IntTuple.leaves values ⦃ t =>
      ∃ v, t = .Tuple v ∧ v.val = values.val.map layout.IntTuple.Leaf ∧
        intTupleLeaves t = values.val ⦄ := by
  unfold layout.IntTuple.leaves
  apply WP.spec_bind (Pₘ := fun (items1 : alloc.vec.Vec layout.IntTuple) =>
    items1.val = values.val.map layout.IntTuple.Leaf)
  · unfold layout.IntTuple.leaves_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.IntTuple × Usize) => values.length - st.2.val)
      (fun st => st.2.val ≤ values.length ∧ st.1.val = (values.val.take st.2.val).map layout.IntTuple.Leaf)
    · rintro ⟨items, i⟩ ⟨hi, hval⟩
      dsimp only at hi hval ⊢
      unfold layout.IntTuple.leaves_loop.body
      by_cases hlt : i.val < values.length
      swap
      · rw [ite_eq_right (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
        have hieq : i.val = values.val.length := by
          have hvlen : values.length = values.val.length := rfl; omega
        dsimp only; rw [hval, hieq, List.take_length]
      rw [ite_eq_left ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨v, hv⟩
      have hroom : items.val.length < Usize.max := by
        have hvlen : values.length = values.val.length := rfl
        have hlen : items.val.length = i.val := by rw [hval, List.length_map, List.length_take]; omega
        have hcap : values.length ≤ Usize.max := by scalar_tac
        omega
      step with alloc.vec.Vec.push_spec as ⟨items1, hitems1⟩
      step as ⟨i3, hi3⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hitems1, hval, hi3, List.take_succ_eq_append_getElem hlt, List.map_append, List.map_singleton, hv]
    · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity]⟩
  · intro items1 hitems1
    rw [WP.spec_ok]
    exact ⟨items1, rfl, hitems1, by rw [intTupleLeaves_tuple, hitems1, intTupleLeaves_map_leaf]⟩

private theorem intTupleListCongruent_map_leaf (xs ys : List Std.U64) (hlen : xs.length = ys.length) :
    intTupleListCongruent (xs.map layout.IntTuple.Leaf) (ys.map layout.IntTuple.Leaf) = true := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact intTupleListCongruent_nil
    | cons _ _ => simp at hlen
  | cons x xt ih =>
    cases ys with
    | nil => simp at hlen
    | cons y yt =>
      rw [List.map_cons, List.map_cons, intTupleListCongruent_cons, intTupleCongruent_leaf_leaf,
        Bool.true_and]
      exact ih yt (by simpa using hlen)

private theorem five_leaves_pair (a b c d e : Std.U64)
    (ms ks vsh : alloc.vec.Vec layout.IntTuple)
    (hms : ms.val = [.Leaf a, .Leaf b, .Leaf c])
    (hks : ks.val = [.Leaf d, .Leaf e])
    (hvsh : vsh.val = [.Tuple ms, .Tuple ks]) :
    intTupleLeaves (.Tuple vsh) = [a, b, c, d, e] := by
  rw [intTupleLeaves_tuple, hvsh,
    intTupleListLeaves_cons, intTupleListLeaves_cons, intTupleListLeaves_nil,
    intTupleLeaves_tuple, hms, intTupleLeaves_tuple, hks,
    intTupleListLeaves_cons, intTupleListLeaves_cons, intTupleListLeaves_cons, intTupleListLeaves_nil,
    intTupleListLeaves_cons, intTupleListLeaves_cons, intTupleListLeaves_nil,
    intTupleLeaves_leaf, intTupleLeaves_leaf, intTupleLeaves_leaf, intTupleLeaves_leaf, intTupleLeaves_leaf]
  rfl

private theorem five_congruent_pair (a b c d e a' b' c' d' e' : Std.U64)
    (ms ks vsh md kd vst : alloc.vec.Vec layout.IntTuple)
    (hms : ms.val = [.Leaf a, .Leaf b, .Leaf c]) (hks : ks.val = [.Leaf d, .Leaf e])
    (hvsh : vsh.val = [.Tuple ms, .Tuple ks])
    (hmd : md.val = [.Leaf a', .Leaf b', .Leaf c']) (hkd : kd.val = [.Leaf d', .Leaf e'])
    (hvst : vst.val = [.Tuple md, .Tuple kd]) :
    intTupleCongruent (.Tuple vsh) (.Tuple vst) = true := by
  rw [intTupleCongruent_tuple_tuple, hvsh, hvst]
  simp only [List.length_cons, List.length_nil, beq_self_eq_true, Bool.true_and]
  rw [intTupleListCongruent_cons, intTupleListCongruent_cons, intTupleListCongruent_nil,
    intTupleCongruent_tuple_tuple, hms, hmd, intTupleCongruent_tuple_tuple, hks, hkd]
  simp only [List.length_cons, List.length_nil, beq_self_eq_true, Bool.true_and]
  rw [intTupleListCongruent_cons, intTupleListCongruent_cons, intTupleListCongruent_cons,
    intTupleListCongruent_nil, intTupleListCongruent_cons, intTupleListCongruent_cons,
    intTupleListCongruent_nil,
    intTupleCongruent_leaf_leaf, intTupleCongruent_leaf_leaf, intTupleCongruent_leaf_leaf,
    intTupleCongruent_leaf_leaf, intTupleCongruent_leaf_leaf]
  rfl

/-- `blackwell_scale_factor_layout_128x4` characterizes `ZeroExtent` and `Overflow` exactly, and
on `Ok l` produces a valid hierarchical `LayoutOk l` whose flattened modes equal the exact 5-mode
Blackwell `128×4` scale layout and whose `crd2idx` agrees pointwise with `blockScaleOffsetNat`. -/
theorem blackwell_scale_factor_layout_128x4_spec (m_tiles k_sf_tiles : U64) :
    subbyte.blackwell_scale_factor_layout_128x4 m_tiles k_sf_tiles ⦃ r =>
      match r with
      | .Err .ZeroExtent => m_tiles.val = 0 ∨ k_sf_tiles.val = 0
      | .Err .Overflow => 0 < m_tiles.val ∧ 0 < k_sf_tiles.val ∧ U64.max < k_sf_tiles.val * 512
      | .Err _ => False
      | .Ok l =>
          0 < m_tiles.val ∧ 0 < k_sf_tiles.val ∧ k_sf_tiles.val * 512 ≤ U64.max ∧
          LayoutOk l ∧
          ∃ m_stride : U64,
            m_stride.val = k_sf_tiles.val * 512 ∧
            layoutFlatModes l = blackwell128x4Modes m_tiles k_sf_tiles m_stride ∧
            modeListSize (layoutFlatModes l) = 512 * m_tiles.val * k_sf_tiles.val ∧
            ∀ idx < 512 * m_tiles.val * k_sf_tiles.val,
              let lane := idx % 32
              let rep := (idx / 32) % 4
              let m_tile := (idx / 128) % m_tiles.val
              let k_in := (idx / (128 * m_tiles.val)) % 4
              let k_tile := idx / (512 * m_tiles.val)
              crd2idxPrefix (layoutFlatModes l) idx 5 =
                blockScaleOffsetNat (m_tile * 128 + rep * 32 + lane) (k_tile * 4 + k_in) k_sf_tiles.val ⦄ := by
  unfold subbyte.blackwell_scale_factor_layout_128x4
  by_cases hm0 : m_tiles = 0#u64
  · rw [ite_eq_left hm0, WP.spec_ok]; left; rw [hm0]; rfl
  · rw [ite_eq_right hm0]
    have hm_pos : 0 < m_tiles.val := by
      have : m_tiles.val ≠ 0 := fun h => hm0 (UScalar.eq_of_val_eq h)
      omega
    by_cases hk0 : k_sf_tiles = 0#u64
    · rw [ite_eq_left hk0, WP.spec_ok]; right; rw [hk0]; rfl
    · rw [ite_eq_right hk0]
      have hk_pos : 0 < k_sf_tiles.val := by
        have : k_sf_tiles.val ≠ 0 := fun h => hk0 (UScalar.eq_of_val_eq h)
        omega
      rw [lift, bind_ok]
      cases hmul : U64.checked_mul k_sf_tiles 512#u64 with
      | none =>
        simp [core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        have hov := u64_checked_mul_none hmul
        exact ⟨hm_pos, hk_pos, hov⟩
      | some m_stride =>
        have hstr : m_stride.val = k_sf_tiles.val * 512 := u64_checked_mul_some hmul
        have hstr_le : k_sf_tiles.val * 512 ≤ U64.max := by rw [← hstr]; exact u64_val_le_max m_stride
        rw [core.option.Option.ok_or, bind_ok, core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
        have hu : 10 ≤ Usize.max := by scalar_tac
        simp only [lift, bind_ok]
        apply WP.spec_bind (int_tuple_leaves_spec _); rintro _ ⟨ms3, rfl, hms3, _⟩
        apply WP.spec_bind (int_tuple_leaves_spec _); rintro _ ⟨ks2, rfl, hks2, _⟩
        apply WP.spec_bind (int_tuple_pair_spec (layout.IntTuple.Tuple ms3) (layout.IntTuple.Tuple ks2))
        rintro shape ⟨vsh, rfl, hvsh, _⟩
        apply WP.spec_bind (int_tuple_leaves_spec _); rintro _ ⟨md3, rfl, hmd3, _⟩
        apply WP.spec_bind (int_tuple_leaves_spec _); rintro _ ⟨kd2, rfl, hkd2, _⟩
        apply WP.spec_bind (int_tuple_pair_spec (layout.IntTuple.Tuple md3) (layout.IntTuple.Tuple kd2))
        rintro stride ⟨vst, rfl, hvst, _⟩
        have hms3_eq : ms3.val = [layout.IntTuple.Leaf 32#u64, layout.IntTuple.Leaf 4#u64, layout.IntTuple.Leaf m_tiles] := by
          simpa [Array.to_slice, Array.make] using hms3
        have hks2_eq : ks2.val = [layout.IntTuple.Leaf 4#u64, layout.IntTuple.Leaf k_sf_tiles] := by
          simpa [Array.to_slice, Array.make] using hks2
        have hmd3_eq : md3.val = [layout.IntTuple.Leaf 16#u64, layout.IntTuple.Leaf 4#u64, layout.IntTuple.Leaf m_stride] := by
          simpa [Array.to_slice, Array.make] using hmd3
        have hkd2_eq : kd2.val = [layout.IntTuple.Leaf 1#u64, layout.IntTuple.Leaf 512#u64] := by
          simpa [Array.to_slice, Array.make] using hkd2
        have hsh_l := five_leaves_pair 32#u64 4#u64 m_tiles 4#u64 k_sf_tiles ms3 ks2 vsh hms3_eq hks2_eq hvsh
        have hst_l := five_leaves_pair 16#u64 4#u64 m_stride 1#u64 512#u64 md3 kd2 vst hmd3_eq hkd2_eq hvst
        have hcong := five_congruent_pair 32#u64 4#u64 m_tiles 4#u64 k_sf_tiles
          16#u64 4#u64 m_stride 1#u64 512#u64 ms3 ks2 vsh md3 kd2 vst
          hms3_eq hks2_eq hvsh hmd3_eq hkd2_eq hvst
        have hpos_sh : ∀ x ∈ intTupleLeaves (.Tuple vsh), 0 < x.val := by
          rw [hsh_l]; intro x hx
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
          rcases hx with rfl | rfl | rfl | rfl | rfl <;> first | exact hm_pos | exact hk_pos | decide
        have hfit : (intTupleLeaves (.Tuple vsh)).length ≤ Usize.max := by rw [hsh_l]; simp; omega
        apply WP.spec_mono (layout_new_spec (.Tuple vsh) (.Tuple vst) hfit)
        intro r hr
        cases r with
        | Err e =>
          cases e with
          | CongruenceMismatch => exact False.elim (by rw [hcong] at hr; exact Bool.noConfusion hr)
          | ZeroExtent =>
            obtain ⟨_, x, hx, hx0⟩ := hr
            have := hpos_sh x hx; omega
          | _ => exact False.elim hr
        | Ok l =>
          obtain ⟨hlok, rfl⟩ := hr
          have hflat_eq : layoutFlatModes { shape := .Tuple vsh, stride := .Tuple vst } =
              blackwell128x4Modes m_tiles k_sf_tiles m_stride := by
            unfold layoutFlatModes blackwell128x4Modes
            dsimp only
            rw [hsh_l, hst_l]
            rfl
          have hsz_eq : modeListSize (layoutFlatModes { shape := .Tuple vsh, stride := .Tuple vst }) =
              512 * m_tiles.val * k_sf_tiles.val := by
            rw [hflat_eq]; unfold blackwell128x4Modes
            simp only [modeListSize, List.foldl]
            change 1 * 32 * 4 * m_tiles.val * 4 * k_sf_tiles.val = 512 * m_tiles.val * k_sf_tiles.val
            congr 1; omega
          refine ⟨hm_pos, hk_pos, hstr_le, hlok, m_stride, hstr, hflat_eq, hsz_eq, fun idx hidx => ?_⟩
          rw [hflat_eq]
          exact blackwell128x4_crd2idx_eq m_tiles k_sf_tiles m_stride idx hm_pos hk_pos hstr hidx

/-! ## Hierarchical `Layout` constructors and algebra -/

/-- `Layout::from_flat` lifts any `FlatLayout` to a validated hierarchical `Layout`, failing with
`ZeroExtent` iff `¬FlatLayoutOk flat`, and preserving `flat.modes` verbatim when non-empty (or
normalizing empty mode lists to `[1:0]`). -/
theorem layout_from_flat_spec (flat : layout.FlatLayout) :
    layout.Layout.from_flat flat ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk flat
      | .Err _ => False
      | .Ok l =>
          FlatLayoutOk flat ∧ LayoutOk l ∧
          (intTupleLeaves l.shape).length = flat.modes.val.length ∧
          (intTupleLeaves l.stride).length = flat.modes.val.length ∧
          (0 < flat.modes.val.length → layoutFlatModes l = flat.modes.val) ∧
          (flat.modes.val = [] → layoutFlatModes l = [{ shape := 1#u64, stride := 0#u64 }]) ⦄ := by
  unfold layout.Layout.from_flat
  by_cases h1 : alloc.vec.Vec.len flat.modes = 1#usize
  · simp only [h1, ↓reduceIte]
    have hlen1 : flat.modes.val.length = 1 := by
      have h := congrArg UScalar.val h1; simpa [alloc.vec.Vec.len] using h
    have hlt0 : (0#usize).val < flat.modes.val.length := by change 0 < _; omega
    step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
    have hmodes_eq : flat.modes.val = [m] := by
      cases hmv : flat.modes.val with
      | nil => rw [hmv] at hlen1; cases hlen1
      | cons x xs =>
        cases xs with
        | nil =>
          have hhd : flat.modes.val.head? = some m := by
            rw [List.head?_eq_getElem?, List.getElem?_eq_getElem (by omega), hm]
          rw [hmv] at hhd
          have hx : x = m := Option.some.inj hhd
          subst hx; rfl
        | cons _ _ => rw [hmv] at hlen1; simp only [List.length_cons] at hlen1; omega
    have hfit : (intTupleLeaves (.Leaf m.shape)).length ≤ Usize.max := by
      have := flat.modes.property
      rw [intTupleLeaves_leaf, List.length_singleton]; omega
    apply WP.spec_mono (layout_new_spec (.Leaf m.shape) (.Leaf m.stride) hfit)
    intro r hr
    cases r with
    | Err e =>
      cases e with
      | CongruenceMismatch =>
        rw [intTupleCongruent_leaf_leaf] at hr; exact Bool.noConfusion hr
      | ZeroExtent =>
        obtain ⟨_, x, hx, hx0⟩ := hr
        rw [intTupleLeaves_leaf, List.mem_singleton] at hx
        subst hx
        intro hfl
        have hpos_m : 0 < m.shape.val := hfl m (by rw [hmodes_eq]; exact List.mem_cons_self ..)
        omega
      | _ => exact False.elim hr
    | Ok l =>
      obtain ⟨hlok, rfl⟩ := hr
      have hm_pos : 0 < m.shape.val := hlok.2 m.shape (by rw [intTupleLeaves_leaf]; exact List.mem_cons_self ..)
      have hfl_ok : FlatLayoutOk flat := fun x hx => by
        rw [hmodes_eq, List.mem_singleton] at hx; subst hx; exact hm_pos
      have hfm : layoutFlatModes { shape := .Leaf m.shape, stride := .Leaf m.stride } = [m] := by
        unfold layoutFlatModes; dsimp only; rw [intTupleLeaves_leaf, intTupleLeaves_leaf]; rfl
      refine ⟨hfl_ok, hlok, by rw [intTupleLeaves_leaf, hmodes_eq]; rfl,
        by rw [intTupleLeaves_leaf, hmodes_eq]; rfl,
        fun _ => by rw [hfm, hmodes_eq], fun hemp => by rw [hemp] at hlen1; simp at hlen1⟩
  · simp only [h1, ↓reduceIte]
    apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple) =>
      p.1.val = flat.modes.val.map (fun m => layout.IntTuple.Leaf m.shape) ∧
      p.2.val = flat.modes.val.map (fun m => layout.IntTuple.Leaf m.stride))
    · unfold layout.Layout.from_flat_loop
      apply loop.spec_decr_nat
        (fun (st : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple × Usize) =>
          flat.modes.val.length - st.2.2.val)
        (fun st => st.2.2.val ≤ flat.modes.val.length ∧
          st.1.val = (flat.modes.val.take st.2.2.val).map (fun m => layout.IntTuple.Leaf m.shape) ∧
          st.2.1.val = (flat.modes.val.take st.2.2.val).map (fun m => layout.IntTuple.Leaf m.stride))
      · rintro ⟨shapes, strides, i⟩ ⟨hle, hsh, hst⟩
        dsimp only at hle hsh hst
        unfold layout.Layout.from_flat_loop.body
        by_cases hlt : i < alloc.vec.Vec.len flat.modes
        · simp only [hlt, ↓reduceIte]
          have hlt_v : i.val < flat.modes.val.length := by simpa [alloc.vec.Vec.len] using hlt
          step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
          have hlen_sh : shapes.val.length < Usize.max := by
            have := flat.modes.property
            rw [hsh, List.length_map, List.length_take]; omega
          step with alloc.vec.Vec.push_spec as ⟨shapes1, hshapes1⟩
          have hlen_st : strides.val.length < Usize.max := by
            have := flat.modes.property
            rw [hst, List.length_map, List.length_take]; omega
          step with alloc.vec.Vec.push_spec as ⟨strides1, hstrides1⟩
          have hi_fit : i.val + (1#usize).val ≤ Usize.max := by
            have := flat.modes.property
            change i.val + 1 ≤ Usize.max; omega
          step with Usize.add_spec hi_fit as ⟨i2, hi2⟩
          have hi2' : i2.val = i.val + 1 := by simpa using hi2
          refine ⟨by omega, ?_, ?_, by omega⟩
          · rw [hshapes1, hsh, hi2', List.take_succ_eq_append_getElem hlt_v, List.map_append,
              List.map_singleton, hm]
          · rw [hstrides1, hst, hi2', List.take_succ_eq_append_getElem hlt_v, List.map_append,
              List.map_singleton, hm]
        · simp only [hlt, ↓reduceIte, WP.spec_ok]
          have hge : flat.modes.val.length ≤ i.val := by
            have : ¬(i.val < flat.modes.val.length) := by simpa [alloc.vec.Vec.len] using hlt
            omega
          rw [hsh, hst, List.take_of_length_le hge]
          exact ⟨rfl, rfl⟩
      · refine ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity], by simp [alloc.vec.Vec.with_capacity]⟩
    · rintro ⟨shapes1, strides1⟩ ⟨hsh1, hst1⟩
      dsimp only at hsh1 hst1
      have hmap_sh : flat.modes.val.map (fun m => layout.IntTuple.Leaf m.shape) =
          (flat.modes.val.map (fun m => m.shape)).map layout.IntTuple.Leaf := by
        rw [List.map_map]; rfl
      have hmap_st : flat.modes.val.map (fun m => layout.IntTuple.Leaf m.stride) =
          (flat.modes.val.map (fun m => m.stride)).map layout.IntTuple.Leaf := by
        rw [List.map_map]; rfl
      have hsh_leaves : intTupleLeaves (.Tuple shapes1) = flat.modes.val.map (fun m => m.shape) := by
        rw [intTupleLeaves_tuple, hsh1, hmap_sh, intTupleLeaves_map_leaf]
      have hst_leaves : intTupleLeaves (.Tuple strides1) = flat.modes.val.map (fun m => m.stride) := by
        rw [intTupleLeaves_tuple, hst1, hmap_st, intTupleLeaves_map_leaf]
      have hcong : intTupleCongruent (.Tuple shapes1) (.Tuple strides1) = true := by
        rw [intTupleCongruent_tuple_tuple, hsh1, hst1, List.length_map, List.length_map,
          beq_self_eq_true, Bool.true_and, hmap_sh, hmap_st]
        exact intTupleListCongruent_map_leaf _ _ (by simp)
      have hfit : (intTupleLeaves (.Tuple shapes1)).length ≤ Usize.max := by
        rw [hsh_leaves, List.length_map]; exact flat.modes.property
      apply WP.spec_mono (layout_new_spec (.Tuple shapes1) (.Tuple strides1) hfit)
      intro r hr
      cases r with
      | Err e =>
        cases e with
        | CongruenceMismatch => rw [hcong] at hr; exact Bool.noConfusion hr
        | ZeroExtent =>
          obtain ⟨_, x, hx, hx0⟩ := hr
          rw [hsh_leaves, List.mem_map] at hx
          obtain ⟨m, hm, rfl⟩ := hx
          intro hfl
          have hpos_m : 0 < m.shape.val := hfl m hm
          omega
        | _ => exact False.elim hr
      | Ok l =>
        obtain ⟨hlok, rfl⟩ := hr
        have hfl_ok : FlatLayoutOk flat := fun m hm =>
          hlok.2 m.shape (by rw [hsh_leaves]; exact List.mem_map_of_mem hm)
        have hzip : List.zipWith (fun sh st => ({ shape := sh, stride := st } : layout.Mode))
            (flat.modes.val.map (fun m => m.shape)) (flat.modes.val.map (fun m => m.stride)) =
            flat.modes.val := by
          clear hfl_ok hlok hfit hcong hsh_leaves hst_leaves hsh1 hst1 h1
          induction flat.modes.val with
          | nil => rfl
          | cons m ms ih => simp [ih]
        refine ⟨hfl_ok, hlok, by rw [hsh_leaves, List.length_map],
          by rw [hst_leaves, List.length_map], fun hpos => ?_, fun hemp => ?_⟩
        · unfold layoutFlatModes; dsimp only; rw [hsh_leaves, hst_leaves, hzip]
          have hne : (flat.modes.val.map (fun m => m.shape)).isEmpty = false := by
            cases hmv : flat.modes.val with
            | nil => simp [hmv] at hpos
            | cons _ _ => rfl
          simp [hne]
        · unfold layoutFlatModes; dsimp only; rw [hsh_leaves, hst_leaves, hemp]; rfl

/-- `Layout::col_major` produces a valid column-major `LayoutOk` with `cosize = size` and
identity `crd2idx` on `[0, size)`, with exact first-error `ZeroExtent`/`Overflow` precedence
guaranteeing `Ok` on valid representable extents. -/
theorem layout_col_major_spec (extents : Slice U64) :
    layout.Layout.col_major extents ⦃ r =>
      match r with
      | .Err e => CompactErrorSpec extents.val false e
      | .Ok l =>
          LayoutOk l ∧
          CompactPrefixOk extents.val false extents.length ∧
          modeListCosize (layoutFlatModes l) = modeListSize (layoutFlatModes l) ∧
          (∀ idx < modeListSize (layoutFlatModes l),
            crd2idxPrefix (layoutFlatModes l) idx (layoutFlatModes l).length = idx) ∧
          (extents.length = 0 → layoutFlatModes l = [{ shape := 1#u64, stride := 0#u64 }]) ∧
          (0 < extents.length → (layoutFlatModes l).length = extents.length ∧
            ∀ j < extents.length, ((layoutFlatModes l)[j]!).shape = extents.val[j]! ∧
              ((layoutFlatModes l)[j]!).stride.val = compactStrideNat extents.val false j) ⦄ := by
  unfold layout.Layout.col_major
  apply WP.spec_bind (flat_layout_compact_col_major_spec extents)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact hr
  | Ok fl =>
    obtain ⟨hfl_ok, hpos_len, hpref, hcos, hid, hempty, hdet⟩ := hr
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_mono (layout_from_flat_spec fl)
    intro r2 hr2
    cases r2 with
    | Err e =>
      cases e with
      | ZeroExtent => exact False.elim (hr2 hfl_ok)
      | _ => exact False.elim hr2
    | Ok l =>
      obtain ⟨_, hlok, _, _, hfm, _⟩ := hr2
      have hfm_eq : layoutFlatModes l = fl.modes.val := hfm hpos_len
      have hlen_eq : (layoutFlatModes l).length = fl.modes.length := by
        change (layoutFlatModes l).length = fl.modes.val.length; rw [hfm_eq]
      refine ⟨hlok, hpref, by rw [hfm_eq]; exact hcos, fun idx hidx => ?_,
        fun h0 => by rw [hfm_eq]; exact hempty h0, fun hpos => ?_⟩
      · rw [hlen_eq, hfm_eq]; exact hid idx (by rwa [← hfm_eq])
      · rw [hfm_eq]; exact hdet hpos

/-- `Layout::row_major` produces a valid row-major `LayoutOk` with `cosize = size` and exact
reverse-prefix-product strides, with exact first-error `ZeroExtent`/`Overflow` precedence
guaranteeing `Ok` on valid representable extents. -/
theorem layout_row_major_spec (extents : Slice U64) :
    layout.Layout.row_major extents ⦃ r =>
      match r with
      | .Err e => CompactErrorSpec extents.val true e
      | .Ok l =>
          LayoutOk l ∧
          CompactPrefixOk extents.val true extents.length ∧
          modeListCosize (layoutFlatModes l) = modeListSize (layoutFlatModes l) ∧
          (extents.length = 0 → layoutFlatModes l = [{ shape := 1#u64, stride := 0#u64 }]) ∧
          (0 < extents.length → (layoutFlatModes l).length = extents.length ∧
            ∀ k < extents.length,
              ((layoutFlatModes l)[extents.length - 1 - k]!).shape = extents.val[extents.length - 1 - k]! ∧
              ((layoutFlatModes l)[extents.length - 1 - k]!).stride.val = compactStrideNat extents.val true k) ⦄ := by
  unfold layout.Layout.row_major
  apply WP.spec_bind (flat_layout_compact_row_major_spec extents)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact hr
  | Ok fl =>
    obtain ⟨hfl_ok, hpos_len, hpref, hcos, hempty, hdet⟩ := hr
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_mono (layout_from_flat_spec fl)
    intro r2 hr2
    cases r2 with
    | Err e =>
      cases e with
      | ZeroExtent => exact False.elim (hr2 hfl_ok)
      | _ => exact False.elim hr2
    | Ok l =>
      obtain ⟨_, hlok, _, _, hfm, _⟩ := hr2
      have hfm_eq : layoutFlatModes l = fl.modes.val := hfm hpos_len
      refine ⟨hlok, hpref, by rw [hfm_eq]; exact hcos,
        fun h0 => by rw [hfm_eq]; exact hempty h0, fun hpos => ?_⟩
      rw [hfm_eq]; exact hdet hpos

/-- `Layout::rank` returns `1` for a leaf layout and top-level child count for a tuple layout. -/
theorem layout_rank_spec (self : layout.Layout) :
    layout.Layout.rank self ⦃ r =>
      match self.shape with
      | .Leaf _ => r.val = 1
      | .Tuple v => r.val = v.val.length ⦄ := by
  unfold layout.Layout.rank layout.IntTuple.rank
  cases self.shape <;> simp [alloc.vec.Vec.len, WP.spec_ok]

/-- `Layout::coalesce` characterizes every error variant and preserves `size`, `cosize`, and
pointwise `crd2idx` across every in-bounds index `idx < size`. -/
theorem layout_coalesce_spec (self : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.coalesce self ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          intTupleCongruent self.shape self.stride = false
      | .Err .ZeroExtent =>
          intTupleCongruent self.shape self.stride = true ∧
          ∃ x ∈ intTupleLeaves self.shape, x.val = 0
      | .Err .Overflow =>
          LayoutOk self ∧
          U64.max < u64ListProd (intTupleLeaves self.shape)
      | .Err _ => False
      | .Ok l =>
          LayoutOk self ∧
          LayoutOk l ∧
          modeListSize (layoutFlatModes l) = modeListSize (layoutFlatModes self) ∧
          modeListCosize (layoutFlatModes l) = modeListCosize (layoutFlatModes self) ∧
          ∀ idx < modeListSize (layoutFlatModes self),
            crd2idxPrefix (layoutFlatModes l) idx (layoutFlatModes l).length =
              crd2idxPrefix (layoutFlatModes self) idx (layoutFlatModes self).length ⦄ := by
  unfold layout.Layout.coalesce
  apply WP.spec_bind (layout_flatten_spec self hs_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    all_goals exact hr1
  | Ok fl =>
    obtain ⟨hself_ok, hfl_ok, _, hmodes, hsz⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (flat_layout_coalesce_spec fl)
    intro r2 hr2
    cases r2 with
    | Err e =>
      cases e <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr2 ⊢
      · exact False.elim (hr2 hfl_ok)
      · rcases hr2 with hnot | hov
        · exact False.elim (hnot hfl_ok)
        · exact ⟨hself_ok, by rwa [hsz] at hov⟩
    | Ok cfl =>
      obtain ⟨_, hcfl_ok, hcfl_pos, _, hcfl_sz, hcfl_cos, hcfl_crd⟩ := hr2
      simp only [bind_ok]
      apply WP.spec_mono (layout_from_flat_spec cfl)
      intro r3 hr3
      cases r3 with
      | Err e =>
        cases e with
        | ZeroExtent => exact False.elim (hr3 hcfl_ok)
        | _ => exact False.elim hr3
      | Ok l =>
        obtain ⟨_, hlok, _, _, hfm, _⟩ := hr3
        have hfm_eq : layoutFlatModes l = cfl.modes.val := hfm hcfl_pos
        have hl_len : (layoutFlatModes l).length = cfl.modes.length := by
          change (layoutFlatModes l).length = cfl.modes.val.length; rw [hfm_eq]
        have hfl_len : (layoutFlatModes self).length = fl.modes.length := by
          change (layoutFlatModes self).length = fl.modes.val.length; rw [hmodes]
        refine ⟨hself_ok, hlok, by rw [hfm_eq, ← hmodes]; exact hcfl_sz,
          by rw [hfm_eq, ← hmodes]; exact hcfl_cos, fun idx hidx => ?_⟩
        rw [hl_len, hfl_len, hfm_eq, ← hmodes]
        exact hcfl_crd idx (by rwa [hmodes])

/-- `Layout::complement` produces a valid hierarchical complement `LayoutOk comp` satisfying the
exact disjoint-tiling bijection and span-sum / `cotarget` coverage theorem. -/
theorem layout_complement_spec (self : layout.Layout) (cotarget : U64)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hroom : (layoutFlatModes self).length < Usize.max) :
    layout.Layout.complement self cotarget ⦃ r =>
      match r with
      | .Err .CongruenceMismatch =>
          intTupleCongruent self.shape self.stride = false
      | .Err .ZeroExtent =>
          intTupleCongruent self.shape self.stride = true ∧
          ∃ x ∈ intTupleLeaves self.shape, x.val = 0
      | .Err .InvalidComplement => LayoutOk self
      | .Err .Overflow => LayoutOk self
      | .Err _ => False
      | .Ok comp =>
          LayoutOk self ∧
          LayoutOk comp ∧
          DisjointTiling (posModes (layoutFlatModes self)) (layoutFlatModes comp)
            (posModeSize (layoutFlatModes self) * modeListSize (layoutFlatModes comp)) ∧
          modeListSpanSum (layoutFlatModes self) + modeListSpanSum (layoutFlatModes comp) + 1 =
            posModeSize (layoutFlatModes self) * modeListSize (layoutFlatModes comp) ∧
          cotarget.val ≤ posModeSize (layoutFlatModes self) * modeListSize (layoutFlatModes comp) ⦄ := by
  unfold layout.Layout.complement
  apply WP.spec_bind (layout_flatten_spec self hs_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    all_goals exact hr1
  | Ok fl =>
    obtain ⟨hself_ok, hfl_ok, _, hmodes, _⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    have hfl_room : fl.modes.length < Usize.max := by
      change fl.modes.val.length < Usize.max; rwa [hmodes]
    apply WP.spec_bind (flat_layout_complement_spec fl cotarget hfl_room)
    intro r2 hr2
    cases r2 with
    | Err e =>
      cases e <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr2 ⊢
      · exact False.elim (hr2 hfl_ok)
      · exact hself_ok
      · exact hself_ok
    | Ok cfl =>
      obtain ⟨_, _, hcfl_ok, hcfl_pos, _, hspan, hcov, hdt, _⟩ := hr2
      simp only [bind_ok]
      apply WP.spec_mono (layout_from_flat_spec cfl)
      intro r3 hr3
      cases r3 with
      | Err e =>
        cases e with
        | ZeroExtent => exact False.elim (hr3 hcfl_ok)
        | _ => exact False.elim hr3
      | Ok comp =>
        obtain ⟨_, hlok, _, _, hfm, _⟩ := hr3
        have hfm_eq : layoutFlatModes comp = cfl.modes.val := hfm hcfl_pos
        refine ⟨hself_ok, hlok, ?_, ?_, ?_⟩
        · rw [hfm_eq, ← hmodes]; exact hdt
        · rw [hfm_eq, ← hmodes]; exact hspan
        · rw [hfm_eq, ← hmodes]; exact hcov

/-- `Layout::logical_product` pairs `self` with its repetition layout `rep`, rejecting incongruent
inputs with `CongruenceMismatch`, and on `Ok prod` preserving `LayoutOk`, exact concatenated flat
modes `layoutFlatModes self ++ repModes`, and the CuTe logical-product composition and
disjoint-tile laws. -/
theorem layout_logical_product_spec (self tiler : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hts_fit : (intTupleLeaves tiler.shape).length ≤ Usize.max)
    (hself_room : (layoutFlatModes self).length < Usize.max)
    (htiler_room : 64 * (layoutFlatModes tiler).length ≤ Usize.max)
    (hsum_fit : (layoutFlatModes self).length + 64 * (layoutFlatModes tiler).length ≤ Usize.max) :
    layout.Layout.logical_product self tiler ⦃ r =>
      match r with
      | .Err e =>
          (intTupleCongruent self.shape self.stride = false ∨
           intTupleCongruent tiler.shape tiler.stride = false) → e = .CongruenceMismatch
      | .Ok prod =>
          LayoutOk self ∧ LayoutOk tiler ∧ LayoutOk prod ∧
          ∃ repModes : List layout.Mode,
            layoutFlatModes prod = layoutFlatModes self ++ repModes ∧
            modeListSize repModes = modeListSize (layoutFlatModes tiler) ∧
            ∃ comp : layout.FlatLayout,
              FlatLayoutOk comp ∧ 0 < comp.modes.length ∧
              modeListCosize (layoutFlatModes tiler) ≤ modeListSize comp.modes.val ∧
              DisjointTiling (posModes (layoutFlatModes self)) comp.modes.val
                (posModeSize (layoutFlatModes self) * modeListSize comp.modes.val) ∧
              (∀ j < modeListSize (layoutFlatModes tiler),
                crd2idxPrefix repModes j repModes.length =
                  crd2idxPrefix comp.modes.val
                    (crd2idxPrefix (layoutFlatModes tiler) j (layoutFlatModes tiler).length)
                    comp.modes.length) ∧
              (∀ i₁ i₂, i₁ < posModeSize (layoutFlatModes self) → i₂ < posModeSize (layoutFlatModes self) →
                ∀ j₁ j₂, j₁ < modeListSize (layoutFlatModes tiler) → j₂ < modeListSize (layoutFlatModes tiler) →
                crd2idxMod (posModes (layoutFlatModes self)) i₁ +
                  crd2idxPrefix repModes j₁ repModes.length =
                crd2idxMod (posModes (layoutFlatModes self)) i₂ +
                  crd2idxPrefix repModes j₂ repModes.length →
                i₁ = i₂ ∧
                  crd2idxPrefix (layoutFlatModes tiler) j₁ (layoutFlatModes tiler).length =
                    crd2idxPrefix (layoutFlatModes tiler) j₂ (layoutFlatModes tiler).length) ⦄ := by
  unfold layout.Layout.logical_product
  apply WP.spec_bind (layout_check_congruent_spec self)
  intro rc0 hrc0
  cases rc0 with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hrc0.1]
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_check_congruent_spec tiler)
    intro rc1 hrc1
    cases rc1 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hrc1.1]
    | Ok _ =>
      have hbad_absurd : ∀ (e : layout.LayoutError),
          (intTupleCongruent self.shape self.stride = false ∨
           intTupleCongruent tiler.shape tiler.stride = false) → e = .CongruenceMismatch := by
        intro _ h; rcases h with h | h <;> simp_all
      simp only [bind_ok]
      apply WP.spec_bind (layout_flatten_spec self hs_fit)
      intro r1 hr1
      cases r1 with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        exact hbad_absurd e
      | Ok afl =>
        obtain ⟨hself_ok, hafl_ok, hafl_pos, hamodes, _⟩ := hr1
        simp only [bind_ok]
        apply WP.spec_bind (layout_flatten_spec tiler hts_fit)
        intro r2 hr2
        cases r2 with
        | Err e =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          exact hbad_absurd e
        | Ok tfl =>
          obtain ⟨htiler_ok, _, htfl_pos, htmodes, _⟩ := hr2
          simp only [bind_ok]
          have ha_room : afl.modes.length < Usize.max := by
            change afl.modes.val.length < Usize.max; rwa [hamodes]
          have ht_room : 64 * tfl.modes.length ≤ Usize.max := by
            change 64 * tfl.modes.val.length ≤ Usize.max; rwa [htmodes]
          apply WP.spec_bind (flat_layout_logical_product_spec afl tfl ha_room ht_room)
          intro r3 hr3
          cases r3 with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
            exact hbad_absurd e
          | Ok p =>
            rcases p with ⟨base, rep⟩
            obtain ⟨rfl, _, _, hrep_ok, hrep_pos, hrep_le, hrep_sz, comp, hcomp_ok, hcomp_pos, hcos_le, _, hdt, hrep_crd, hdisj_off⟩ := hr3
            simp only [bind_ok]
            apply WP.spec_bind (layout_from_flat_spec base)
            intro r4 hr4
            cases r4 with
            | Err e =>
              cases e with
              | ZeroExtent => exact False.elim (hr4 hafl_ok)
              | _ => exact False.elim hr4
            | Ok base_l =>
              obtain ⟨_, hbase_ok, hbase_sh_len, hbase_st_len, hbase_fm, _⟩ := hr4
              simp only [bind_ok]
              apply WP.spec_bind (layout_from_flat_spec rep)
              intro r5 hr5
              cases r5 with
              | Err e =>
                cases e with
                | ZeroExtent => exact False.elim (hr5 hrep_ok)
                | _ => exact False.elim hr5
              | Ok rep_l =>
                obtain ⟨_, hrep_lok, hrep_sh_len, hrep_st_len, hrep_fm, _⟩ := hr5
                simp only [bind_ok]
                apply WP.spec_bind (int_tuple_pair_spec base_l.shape rep_l.shape)
                rintro sh_pair ⟨vsh, rfl, hvsh, hsh_leaves⟩
                apply WP.spec_bind (int_tuple_pair_spec base_l.stride rep_l.stride)
                rintro st_pair ⟨vst, rfl, hvst, hst_leaves⟩
                have hbase_fm_eq : layoutFlatModes base_l = base.modes.val := hbase_fm hafl_pos
                have hrep_fm_eq : layoutFlatModes rep_l = rep.modes.val := hrep_fm hrep_pos
                have hfit_pair : (intTupleLeaves (.Tuple vsh)).length ≤ Usize.max := by
                  have hle_rep : rep.modes.val.length ≤ max 1 (64 * tfl.modes.val.length) := hrep_le
                  have htfl_pos' : 0 < tfl.modes.val.length := htfl_pos
                  rw [hsh_leaves, List.length_append, hbase_sh_len, hrep_sh_len, hamodes]
                  rw [htmodes] at hle_rep htfl_pos'
                  omega
                have hpair_cong : intTupleCongruent (.Tuple vsh) (.Tuple vst) = true := by
                  rw [intTupleCongruent_tuple_tuple, hvsh, hvst, intTupleListCongruent_cons,
                    intTupleListCongruent_cons, intTupleListCongruent_nil, hbase_ok.1, hrep_lok.1]
                  rfl
                have hpair_pos : ∀ x ∈ intTupleLeaves (.Tuple vsh), 0 < x.val := by
                  intro x hx
                  rw [hsh_leaves, List.mem_append] at hx
                  rcases hx with h1 | h2
                  · exact hbase_ok.2 x h1
                  · exact hrep_lok.2 x h2
                apply WP.spec_mono (layout_new_spec (.Tuple vsh) (.Tuple vst) hfit_pair)
                intro r6 hr6
                cases r6 with
                | Err e =>
                  cases e with
                  | CongruenceMismatch => rw [hpair_cong] at hr6; exact nomatch hr6
                  | ZeroExtent =>
                    obtain ⟨_, x, hx, hx0⟩ := hr6
                    have := hpair_pos x hx
                    omega
                  | _ => exact False.elim hr6
                | Ok prod =>
                  obtain ⟨hprod_ok, rfl⟩ := hr6
                  have hprod_fm : layoutFlatModes { shape := .Tuple vsh, stride := .Tuple vst } =
                      layoutFlatModes self ++ rep.modes.val := by
                    have hafl_pos' : 0 < base.modes.val.length := hafl_pos
                    have hrep_pos' : 0 < rep.modes.val.length := hrep_pos
                    have hbase_zip : List.zipWith (fun sh st => ({ shape := sh, stride := st } : layout.Mode))
                        (intTupleLeaves base_l.shape) (intTupleLeaves base_l.stride) = base.modes.val := by
                      unfold layoutFlatModes at hbase_fm_eq; dsimp only at hbase_fm_eq
                      have hne : (intTupleLeaves base_l.shape).isEmpty = false := by
                        cases hl : intTupleLeaves base_l.shape with
                        | nil => rw [hl] at hbase_sh_len; simp only [List.length_nil] at hbase_sh_len; omega
                        | cons _ _ => rfl
                      simpa [hne] using hbase_fm_eq
                    have hrep_zip : List.zipWith (fun sh st => ({ shape := sh, stride := st } : layout.Mode))
                        (intTupleLeaves rep_l.shape) (intTupleLeaves rep_l.stride) = rep.modes.val := by
                      unfold layoutFlatModes at hrep_fm_eq; dsimp only at hrep_fm_eq
                      have hne : (intTupleLeaves rep_l.shape).isEmpty = false := by
                        cases hl : intTupleLeaves rep_l.shape with
                        | nil => rw [hl] at hrep_sh_len; simp only [List.length_nil] at hrep_sh_len; omega
                        | cons _ _ => rfl
                      simpa [hne] using hrep_fm_eq
                    conv_lhs => unfold layoutFlatModes
                    dsimp only
                    rw [hsh_leaves, hst_leaves, List.zipWith_append (by omega), hbase_zip, hrep_zip, ← hamodes]
                    have hne : (intTupleLeaves base_l.shape ++ intTupleLeaves rep_l.shape).isEmpty = false := by
                      cases hl : intTupleLeaves base_l.shape with
                      | nil => rw [hl] at hbase_sh_len; simp only [List.length_nil] at hbase_sh_len; omega
                      | cons _ _ => rfl
                    simp [hne]
                  have ht_len : (layoutFlatModes tiler).length = tfl.modes.length := by
                    change (layoutFlatModes tiler).length = tfl.modes.val.length; rw [htmodes]
                  refine ⟨hself_ok, htiler_ok, hprod_ok, rep.modes.val, hprod_fm, by rw [← htmodes]; exact hrep_sz,
                    comp, hcomp_ok, hcomp_pos, by rw [← htmodes]; exact hcos_le,
                    by rw [← hamodes]; exact hdt, fun j hj => ?_, fun i₁ i₂ hi₁ hi₂ j₁ j₂ hj₁ hj₂ heq => ?_⟩
                  · rw [ht_len, ← htmodes]
                    exact hrep_crd j (by rwa [htmodes])
                  · rw [ht_len, ← htmodes]
                    exact hdisj_off i₁ i₂ (by rwa [hamodes]) (by rwa [hamodes]) j₁ j₂
                      (by rwa [htmodes]) (by rwa [htmodes]) (by simpa only [← hamodes, ← htmodes] using heq)

/-- `Layout::contiguous_stride` is sound and complete for strided bijectivity of a hierarchical
layout's flattened `crd2idx`. -/
theorem layout_contiguous_stride_spec (self : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.contiguous_stride self ⦃ r =>
      match r with
      | .Err _ =>
          intTupleCongruent self.shape self.stride = false ∨
          (∃ x ∈ intTupleLeaves self.shape, x.val = 0) ∨
          (∃ m0 ∈ layoutFlatModes self, 1 < m0.shape.val ∧
            (∀ m ∈ layoutFlatModes self, 1 < m.shape.val → m0.stride.val ≤ m.stride.val) ∧
            U64.max < m0.stride.val * modeListSize (layoutFlatModes self))
      | .Ok none =>
          LayoutOk self ∧
          ∀ s, ¬HasContiguousStride (layoutFlatModes self) s
      | .Ok (some s) =>
          LayoutOk self ∧
          HasContiguousStride (layoutFlatModes self) s.val ∧
          modeListSpanSum (layoutFlatModes self) = s.val * (modeListSize (layoutFlatModes self) - 1) ∧
          (s.val ≠ 1 → ¬HasContiguousStride (layoutFlatModes self) 1) ⦄ := by
  unfold layout.Layout.contiguous_stride
  apply WP.spec_bind (layout_flatten_spec self hs_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    · exact Or.inr (Or.inl hr1.2)
    · exact Or.inl hr1
  | Ok fl =>
    obtain ⟨hself_ok, hfl_ok, _, hmodes, _⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_mono (flat_layout_contiguous_stride_spec fl)
    intro r2 hr2
    cases r2 with
    | Err _ =>
      rcases hr2 with hnot | hov
      · exact False.elim (hnot hfl_ok)
      · exact Or.inr (Or.inr (by rwa [hmodes] at hov))
    | Ok opt =>
      cases opt with
      | none => exact ⟨hself_ok, by rw [← hmodes]; exact hr2.2⟩
      | some s =>
        obtain ⟨_, hcs, hspan, hne1⟩ := hr2
        exact ⟨hself_ok, by rwa [hmodes] at hcs, by rwa [hmodes] at hspan, by rwa [hmodes] at hne1⟩

/-- `Layout::is_contiguous` is sound and complete for unit-stride bijectivity of a hierarchical
layout onto `[0, size)`. -/
theorem layout_is_contiguous_spec (self : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max) :
    layout.Layout.is_contiguous self ⦃ r =>
      match r with
      | .Err _ =>
          intTupleCongruent self.shape self.stride = false ∨
          (∃ x ∈ intTupleLeaves self.shape, x.val = 0) ∨
          (∃ m0 ∈ layoutFlatModes self, 1 < m0.shape.val ∧
            (∀ m ∈ layoutFlatModes self, 1 < m.shape.val → m0.stride.val ≤ m.stride.val) ∧
            U64.max < m0.stride.val * modeListSize (layoutFlatModes self))
      | .Ok b =>
          LayoutOk self ∧
          (b = true ↔ HasContiguousStride (layoutFlatModes self) 1) ∧
          (b = true → modeListCosize (layoutFlatModes self) = modeListSize (layoutFlatModes self)) ⦄ := by
  unfold layout.Layout.is_contiguous
  apply WP.spec_bind (layout_flatten_spec self hs_fit)
  intro r1 hr1
  cases r1 with
  | Err e =>
    cases e <;> simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok] at hr1 ⊢
    · exact Or.inr (Or.inl hr1.2)
    · exact Or.inl hr1
  | Ok fl =>
    obtain ⟨hself_ok, hfl_ok, _, hmodes, _⟩ := hr1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_mono (flat_layout_is_contiguous_spec fl)
    intro r2 hr2
    cases r2 with
    | Err _ =>
      rcases hr2 with hnot | hov
      · exact False.elim (hnot hfl_ok)
      · exact Or.inr (Or.inr (by rwa [hmodes] at hov))
    | Ok b =>
      obtain ⟨_, hiff, hcos⟩ := hr2
      exact ⟨hself_ok, by rwa [hmodes] at hiff, by rwa [hmodes] at hcos⟩

end Rime.Cute
