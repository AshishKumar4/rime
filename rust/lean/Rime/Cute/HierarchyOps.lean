import Rime.Cute.TupleOps

/-!
# Formal Aeneas proofs for hierarchical `Layout::{compose, logical_divide, zipped_divide}` (`rime-cute`)
-/

open Aeneas Aeneas.Std Result rime_cute

namespace Rime.Cute

local instance : Inhabited layout.IntTuple := ⟨.Leaf 0#u64⟩
local instance : Inhabited layout.Layout := ⟨{ shape := .Leaf 0#u64, stride := .Leaf 0#u64 }⟩

/-! ## Hierarchical `Layout::{compose, logical_divide, zipped_divide}` -/

/-- Flattened mode list of a sequence of `IntTuple` children (empty when no leaves; algebraically
equivalent under `modeListSize` and `crd2idxMod` to `[1:0]`). -/
def listLayoutFlatModes (ss ds : List layout.IntTuple) : List layout.Mode :=
  List.zipWith (fun s d => ({ shape := s, stride := d } : layout.Mode))
    (intTupleListLeaves ss) (intTupleListLeaves ds)

private theorem listLayoutFlatModes_nil : listLayoutFlatModes [] [] = [] := by
  simp [listLayoutFlatModes, intTupleListLeaves_nil]

private theorem listLayoutFlatModes_append (s₁ s₂ d₁ d₂ : List layout.IntTuple)
    (hlen : (intTupleListLeaves s₁).length = (intTupleListLeaves d₁).length) :
    listLayoutFlatModes (s₁ ++ s₂) (d₁ ++ d₂) =
      listLayoutFlatModes s₁ d₁ ++ listLayoutFlatModes s₂ d₂ := by
  simp only [listLayoutFlatModes, intTupleListLeaves_append, List.zipWith_append hlen]

private theorem listLayoutFlatModes_tuple_size (vs vd : alloc.vec.Vec layout.IntTuple) :
    modeListSize (layoutFlatModes { shape := .Tuple vs, stride := .Tuple vd }) =
      modeListSize (listLayoutFlatModes vs.val vd.val) := by
  unfold layoutFlatModes listLayoutFlatModes
  dsimp only
  rw [intTupleLeaves_tuple, intTupleLeaves_tuple]
  cases h : intTupleListLeaves vs.val with
  | nil => simp [modeListSize]
  | cons _ _ => rfl

private theorem listLayoutFlatModes_tuple_crd2idxMod (vs vd : alloc.vec.Vec layout.IntTuple) (idx : ℕ) :
    crd2idxMod (layoutFlatModes { shape := .Tuple vs, stride := .Tuple vd }) idx =
      crd2idxMod (listLayoutFlatModes vs.val vd.val) idx := by
  unfold layoutFlatModes listLayoutFlatModes
  dsimp only
  rw [intTupleLeaves_tuple, intTupleLeaves_tuple]
  cases h : intTupleListLeaves vs.val with
  | nil => simp [crd2idxMod, crd2idxModPrefix]
  | cons _ _ => rfl

private theorem listLayoutFlatModes_single_size (sub : layout.Layout) :
    modeListSize (layoutFlatModes sub) =
      modeListSize (listLayoutFlatModes [sub.shape] [sub.stride]) := by
  unfold layoutFlatModes listLayoutFlatModes
  rw [intTupleListLeaves_singleton, intTupleListLeaves_singleton]
  cases h : intTupleLeaves sub.shape with
  | nil => simp [modeListSize]
  | cons _ _ => rfl

private theorem listLayoutFlatModes_single_crd2idxMod (sub : layout.Layout) (idx : ℕ) :
    crd2idxMod (layoutFlatModes sub) idx =
      crd2idxMod (listLayoutFlatModes [sub.shape] [sub.stride]) idx := by
  unfold layoutFlatModes listLayoutFlatModes
  rw [intTupleListLeaves_singleton, intTupleListLeaves_singleton]
  cases h : intTupleLeaves sub.shape with
  | nil => simp [crd2idxMod, crd2idxModPrefix]
  | cons _ _ => rfl

private theorem layoutFlatModes_ok (l : layout.Layout)
    (hpos : ∀ x ∈ intTupleLeaves l.shape, 0 < x.val) :
    ∀ m ∈ layoutFlatModes l, ModeOk m := by
  intro m hm
  unfold layoutFlatModes at hm
  dsimp only at hm
  split at hm
  · rw [List.mem_singleton] at hm; subst hm; unfold ModeOk; decide
  · obtain ⟨k, hk, hmk⟩ := List.mem_iff_getElem.mp hm
    rw [List.length_zipWith] at hk
    rw [List.getElem_zipWith] at hmk
    subst hmk
    exact hpos _ (List.getElem_mem (lt_of_lt_of_le hk (Nat.min_le_left _ _)))

private theorem listLayoutFlatModes_ok (ss ds : List layout.IntTuple)
    (hpos : ∀ x ∈ intTupleListLeaves ss, 0 < x.val) :
    ∀ m ∈ listLayoutFlatModes ss ds, ModeOk m := by
  intro m hm
  unfold listLayoutFlatModes at hm
  obtain ⟨k, hk, hmk⟩ := List.mem_iff_getElem.mp hm
  rw [List.length_zipWith] at hk
  rw [List.getElem_zipWith] at hmk
  subst hmk
  exact hpos _ (List.getElem_mem (lt_of_lt_of_le hk (Nat.min_le_left _ _)))

private theorem intTupleLeaves_le_of_mem_list {t : layout.IntTuple} {l : List layout.IntTuple}
    (ht : t ∈ l) : (intTupleLeaves t).length ≤ (intTupleListLeaves l).length := by
  induction l with
  | nil => contradiction
  | cons y ys ih =>
    rw [intTupleListLeaves_cons, List.length_append]
    rcases List.mem_cons.mp ht with rfl | hrest
    · omega
    · have := ih hrest; omega

private theorem list_take_succ_eq {α : Type} [Inhabited α] (l : List α) {i : ℕ} (hi : i < l.length) :
    l.take (i + 1) = l.take i ++ [l[i]!] := by
  rw [List.take_succ_eq_append_getElem hi, getElem!_pos l i hi]

private theorem compose_mode_step_spec
    (a_flat : layout.FlatLayout) (s d : layout.IntTuple) (digits : layout.Digits)
    (hok : FlatLayoutOk a_flat)
    (hulen : digits.used.length = a_flat.modes.length)
    (hinit : digits.carry = false →
      ∀ j, j + 1 < a_flat.modes.length → (digits.used.val[j]!).val < (a_flat.modes.val[j]!).shape.val)
    (hs_fit : (intTupleLeaves s).length ≤ Usize.max)
    (hroom : 64 * ((intTupleLeaves s).length + 1) ≤ Usize.max) :
    layout.Layout.compose_mode_step a_flat s d digits ⦃ p =>
      p.2.used.length = a_flat.modes.length ∧
      match p.1 with
      | .Err _ => True
      | .Ok sub_res =>
          LayoutOk { shape := s, stride := d } ∧
          LayoutOk sub_res ∧
          (intTupleLeaves sub_res.shape).length ≤ 64 * (intTupleLeaves s).length + 64 ∧
          modeListSize (layoutFlatModes sub_res) =
            modeListSize (layoutFlatModes { shape := s, stride := d }) ∧
          ∃ src out : List layout.Mode,
            out.length = src.length ∧
            (∀ m ∈ src, ModeOk m) ∧
            (∀ m ∈ out, ModeOk m) ∧
            modeListSize src = modeListSize (layoutFlatModes { shape := s, stride := d }) ∧
            modeListSize out = modeListSize (layoutFlatModes { shape := s, stride := d }) ∧
            (∀ idx, crd2idxMod src idx = crd2idxMod (layoutFlatModes { shape := s, stride := d }) idx) ∧
            (∀ idx, crd2idxMod (layoutFlatModes sub_res) idx = crd2idxMod out idx) ∧
            (∀ k < src.length,
              (out[k]!).shape = (src[k]!).shape ∧
              (out[k]!).stride.val = crd2idxPrefix a_flat.modes.val (src[k]!).stride.val a_flat.modes.length) ∧
            (p.2.carry = false →
              digits.carry = false ∧
              ∀ j, j + 1 < a_flat.modes.length →
                (p.2.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed a_flat.modes.val j src ∧
                (p.2.used.val[j]!).val < (a_flat.modes.val[j]!).shape.val) ⦄ := by
  unfold layout.Layout.compose_mode_step
  apply WP.spec_bind (int_tuple_clone_tree_spec s); intro s1 hs1; subst s1
  apply WP.spec_bind (int_tuple_clone_tree_spec d); intro d1 hd1; subst d1
  apply WP.spec_bind (layout_new_spec s d hs_fit)
  intro r0 hr0
  cases r0 with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hulen]
  | Ok sub_rhs =>
    obtain ⟨hsub_ok, rfl⟩ := hr0
    have hlen_sd : (intTupleLeaves s).length = (intTupleLeaves d).length :=
      intTupleCongruent_leaves_length s d hsub_ok.1
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_flatten_spec { shape := s, stride := d } hs_fit)
    intro r1 hr1
    cases r1 with
    | Err _ =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hulen]
    | Ok fl_rhs =>
      obtain ⟨_, _, _, hfl_modes, _⟩ := hr1
      simp only [bind_ok]
      have hfl_len_le : fl_rhs.modes.length ≤ (intTupleLeaves s).length + 1 := by
        show fl_rhs.modes.val.length ≤ (intTupleLeaves s).length + 1
        rw [hfl_modes]
        unfold layoutFlatModes; dsimp only
        cases h : intTupleLeaves s with
        | nil => simp
        | cons _ _ =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.length_zipWith]
          rw [← h]; omega
      step with compose_axes_spec a_flat fl_rhs digits hok hulen hinit (by omega) as ⟨r2, digits1, hd1_len, hr2⟩
      cases r2 with
      | Err _ =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hd1_len]
      | Ok fl_res =>
        obtain ⟨_, hres_ok, hres_pos, hres_le, hres_sz, src, out, hlen_so, hsok, hout_ok,
          hsrc_sz, hout_sz, hsrc_crd, hres_mod, hmatch, hdig1⟩ := hr2
        simp only [bind_ok]
        apply WP.spec_bind (layout_from_flat_spec fl_res)
        intro r3 hr3
        rw [WP.spec_ok]
        refine ⟨hd1_len, ?_⟩
        cases r3 with
        | Err e =>
          cases e with
          | ZeroExtent => exact False.elim (hr3 hres_ok)
          | _ => exact False.elim hr3
        | Ok sub_res =>
          obtain ⟨_, hsr_ok, hsr_sh, _, hsr_fm, _⟩ := hr3
          have hsr_eq : layoutFlatModes sub_res = fl_res.modes.val := hsr_fm hres_pos
          have hsr_leaf_le : (intTupleLeaves sub_res.shape).length ≤ 64 * (intTupleLeaves s).length + 64 := by
            have h1 : fl_res.modes.val.length ≤ max 1 (64 * fl_rhs.modes.val.length) := hres_le
            have h2 : fl_rhs.modes.val.length ≤ (intTupleLeaves s).length + 1 := hfl_len_le
            omega
          refine ⟨hsub_ok, hsr_ok, hsr_leaf_le, by rw [hsr_eq, hres_sz, hfl_modes],
            src, out, hlen_so, hsok, hout_ok,
            by rw [hsrc_sz, hfl_modes], by rw [hout_sz, hfl_modes],
            fun idx => by rw [hsrc_crd idx, hfl_modes],
            fun idx => by rw [hsr_eq, hres_mod idx],
            hmatch, hdig1⟩

private def ComposeAccRel (base : layout.FlatLayout) (rs rd os od : List layout.IntTuple)
    (dig : layout.Digits) : Prop :=
  os.length = rs.length ∧ od.length = rd.length ∧
  intTupleListCongruent os od = true ∧
  intTupleListCongruent rs rd = true ∧
  (∀ x ∈ intTupleListLeaves os, 0 < x.val) ∧
  (∀ x ∈ intTupleListLeaves rs, 0 < x.val) ∧
  (intTupleListLeaves os).length ≤ 64 * rs.length + 64 * (intTupleListLeaves rs).length ∧
  ∃ src out : List layout.Mode,
    out.length = src.length ∧
    (∀ m ∈ src, ModeOk m) ∧
    (∀ m ∈ out, ModeOk m) ∧
    modeListSize src = modeListSize (listLayoutFlatModes rs rd) ∧
    modeListSize out = modeListSize (listLayoutFlatModes rs rd) ∧
    modeListSize (listLayoutFlatModes os od) = modeListSize (listLayoutFlatModes rs rd) ∧
    (∀ idx, crd2idxMod src idx = crd2idxMod (listLayoutFlatModes rs rd) idx) ∧
    (∀ idx, crd2idxMod (listLayoutFlatModes os od) idx = crd2idxMod out idx) ∧
    (∀ k < src.length,
      (out[k]!).shape = (src[k]!).shape ∧
      (out[k]!).stride.val = crd2idxPrefix base.modes.val (src[k]!).stride.val base.modes.length) ∧
    (dig.carry = false →
      ∀ j, j + 1 < base.modes.length →
        (dig.used.val[j]!).val = digitUsed base.modes.val j src ∧
        (dig.used.val[j]!).val < (base.modes.val[j]!).shape.val)

/-- `Layout::compose` composes hierarchical `self ∘ rhs`: validates structural congruence of both
operands upfront (rejecting mixed `Leaf`/`Tuple` or mismatched trees with `CongruenceMismatch`), and
on `Ok res` returns a valid `LayoutOk` (with `LayoutOk self` and `LayoutOk rhs`) preserving top-level
tuple rank whenever `rhs.shape` is a `Tuple`, with `size(res) = size(rhs)` and the exact CuTe
composition law `crd2idx(res, idx) = crd2idx(self, crd2idx(rhs, idx))` for every `idx < size(rhs)`
across both the no-carry digit path and carry verification. -/
theorem layout_compose_spec (self rhs : layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hrs_fit : (intTupleLeaves rhs.shape).length ≤ Usize.max)
    (hroom : 64 * layoutRankNat rhs + 64 * (intTupleLeaves rhs.shape).length + 64 ≤ Usize.max) :
    layout.Layout.compose self rhs ⦃ r =>
      match r with
      | .Err e =>
          (intTupleCongruent self.shape self.stride = false ∨
           intTupleCongruent rhs.shape rhs.stride = false) → e = .CongruenceMismatch
      | .Ok res =>
          LayoutOk self ∧ LayoutOk rhs ∧ LayoutOk res ∧
          (∀ rs, rhs.shape = .Tuple rs →
            ∃ os od, res = { shape := .Tuple os, stride := .Tuple od } ∧
              os.val.length = rs.val.length ∧ od.val.length = rs.val.length) ∧
          modeListSize (layoutFlatModes res) = modeListSize (layoutFlatModes rhs) ∧
          ∀ idx < modeListSize (layoutFlatModes rhs),
            crd2idxPrefix (layoutFlatModes res) idx (layoutFlatModes res).length =
              crd2idxPrefix (layoutFlatModes self)
                (crd2idxPrefix (layoutFlatModes rhs) idx (layoutFlatModes rhs).length)
                (layoutFlatModes self).length ⦄ := by
  have hflat_branch : ∀ (afl : layout.FlatLayout),
      LayoutOk self →
      intTupleCongruent rhs.shape rhs.stride = true →
      FlatLayoutOk afl →
      afl.modes.val = layoutFlatModes self →
      (∀ rs, rhs.shape = .Tuple rs → False) →
      (do
        let r1 ← layout.Layout.flatten rhs
        let cf1 ← core.result.Result.Insts.CoreOpsTry.branch r1
        match cf1 with
        | .Continue val1 =>
          let r2 ← layout.FlatLayout.compose afl val1
          let cf2 ← core.result.Result.Insts.CoreOpsTry.branch r2
          match cf2 with
          | .Continue val2 => layout.Layout.from_flat val2
          | .Break residual =>
            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
              layout.Layout (core.convert.FromSame layout.LayoutError) residual
        | .Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            layout.Layout (core.convert.FromSame layout.LayoutError) residual) ⦃ r =>
        match r with
        | .Err e =>
            (intTupleCongruent self.shape self.stride = false ∨
             intTupleCongruent rhs.shape rhs.stride = false) → e = .CongruenceMismatch
        | .Ok res =>
            LayoutOk self ∧ LayoutOk rhs ∧ LayoutOk res ∧
            (∀ rs, rhs.shape = .Tuple rs →
              ∃ os od, res = { shape := .Tuple os, stride := .Tuple od } ∧
                os.val.length = rs.val.length ∧ od.val.length = rs.val.length) ∧
            modeListSize (layoutFlatModes res) = modeListSize (layoutFlatModes rhs) ∧
            ∀ idx < modeListSize (layoutFlatModes rhs),
              crd2idxPrefix (layoutFlatModes res) idx (layoutFlatModes res).length =
                crd2idxPrefix (layoutFlatModes self)
                  (crd2idxPrefix (layoutFlatModes rhs) idx (layoutFlatModes rhs).length)
                  (layoutFlatModes self).length ⦄ := by
    intro afl hself_ok hrhs_cong hafl_ok hamodes hnot_tup
    have hbad : ∀ (e : layout.LayoutError),
        (intTupleCongruent self.shape self.stride = false ∨
         intTupleCongruent rhs.shape rhs.stride = false) → e = .CongruenceMismatch := by
      intro _ h; rcases h with h | h
      · rw [hself_ok.1] at h; exact nomatch h
      · rw [hrhs_cong] at h; exact nomatch h
    apply WP.spec_bind (layout_flatten_spec rhs hrs_fit)
    intro r1 hr1
    cases r1 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact hbad e
    | Ok rfl_rhs =>
      obtain ⟨hrhs_ok, _, _, hrmodes, _⟩ := hr1
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      have hr_len_le : rfl_rhs.modes.length ≤ (intTupleLeaves rhs.shape).length + 1 := by
        show rfl_rhs.modes.val.length ≤ (intTupleLeaves rhs.shape).length + 1
        rw [hrmodes]; unfold layoutFlatModes
        cases h : intTupleLeaves rhs.shape with
        | nil => simp
        | cons _ _ => simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.length_zipWith]; rw [← h]; omega
      apply WP.spec_bind (flat_layout_compose_spec afl rfl_rhs (by omega))
      intro r2 hr2
      cases r2 with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        exact hbad e
      | Ok fl_res =>
        obtain ⟨_, _, hres_ok, hres_pos, _, hres_sz, hres_crd⟩ := hr2
        simp only [bind_ok]
        apply WP.spec_mono (layout_from_flat_spec fl_res)
        intro r3 hr3
        cases r3 with
        | Err e =>
          cases e with
          | ZeroExtent => exact False.elim (hr3 hres_ok)
          | _ => exact False.elim hr3
        | Ok res =>
          obtain ⟨_, hlok, _, _, hfm, _⟩ := hr3
          have hfm_eq : layoutFlatModes res = fl_res.modes.val := hfm hres_pos
          have ha_len : (layoutFlatModes self).length = afl.modes.length := by
            change (layoutFlatModes self).length = afl.modes.val.length; rw [hamodes]
          have hr_len : (layoutFlatModes rhs).length = rfl_rhs.modes.length := by
            change (layoutFlatModes rhs).length = rfl_rhs.modes.val.length; rw [hrmodes]
          have hres_len : (layoutFlatModes res).length = fl_res.modes.length := by
            change (layoutFlatModes res).length = fl_res.modes.val.length; rw [hfm_eq]
          refine ⟨hself_ok, hrhs_ok, hlok, fun rs h1 => False.elim (hnot_tup rs h1),
            by rw [hfm_eq, hres_sz, hrmodes], fun idx hidx => ?_⟩
          rw [hres_len, hfm_eq, ha_len, hr_len, ← hamodes, ← hrmodes]
          exact hres_crd idx (by rwa [hrmodes])
  unfold layout.Layout.compose
  apply WP.spec_bind (layout_check_congruent_spec self)
  intro rc0 hrc0
  cases rc0 with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hrc0.1]
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_check_congruent_spec rhs)
    intro rc1 hrc1
    cases rc1 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hrc1.1]
    | Ok _ =>
      have hbad : ∀ (e : layout.LayoutError),
          (intTupleCongruent self.shape self.stride = false ∨
           intTupleCongruent rhs.shape rhs.stride = false) → e = .CongruenceMismatch := by
        intro _ h; rcases h with h | h <;> simp_all
      simp only [bind_ok]
      apply WP.spec_bind (layout_flatten_spec self hs_fit)
      intro r0 hr0
      cases r0 with
      | Err e =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        exact hbad e
      | Ok afl =>
        obtain ⟨hself_ok, hafl_ok, _, hamodes, _⟩ := hr0
        simp only [bind_ok]
        rcases rhs with ⟨rsh, rst⟩
        dsimp only at hrs_fit hroom hrc1 hbad hflat_branch ⊢
        cases rsh with
        | Leaf rs_v =>
          exact hflat_branch afl hself_ok hrc1 hafl_ok hamodes (fun _ h => nomatch h)
        | Tuple rs =>
          cases rst with
          | Leaf rd_v =>
            rw [intTupleCongruent_tuple_leaf] at hrc1; exact nomatch hrc1
          | Tuple rd =>
            dsimp only
            have hrc_td := hrc1
            rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq] at hrc_td
            obtain ⟨hlen_rd, _⟩ := hrc_td
            apply WP.spec_bind (flat_layout_coalesced_spec afl true)
            intro r1 hr1
            cases r1 with
            | Err e =>
              simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
              exact hbad e
            | Ok base =>
              obtain ⟨_, hbase_ok, _, _, _, _, _, hbase_open⟩ := hr1
              have hbase_crd : ∀ x, crd2idxPrefix base.modes.val x base.modes.length =
                  crd2idxPrefix (layoutFlatModes self) x (layoutFlatModes self).length := by
                intro x
                have ha_len : (layoutFlatModes self).length = afl.modes.length := by
                  change (layoutFlatModes self).length = afl.modes.val.length; rw [hamodes]
                rw [ha_len, ← hamodes]; exact hbase_open rfl x
              simp only [bind_ok]
              apply WP.spec_bind (flat_layout_digits_spec base hbase_ok)
              intro digits0 ⟨hd0_carry, hd0_len, hd0_zero, hd0_init⟩
              have hrank_rs : layoutRankNat { shape := .Tuple rs, stride := .Tuple rd } = rs.val.length := rfl
              rw [hrank_rs, intTupleLeaves_tuple] at hroom
              rw [intTupleLeaves_tuple] at hrs_fit
              apply WP.spec_bind (Pₘ := fun (p : layout.Digits × alloc.vec.Vec layout.IntTuple ×
                  alloc.vec.Vec layout.IntTuple × Option layout.LayoutError) =>
                match p.2.2.2 with
                | some _ => True
                | none => ComposeAccRel base rs.val rd.val p.2.1.val p.2.2.1.val p.1)
              · unfold layout.Layout.compose_loop
                apply loop.spec_decr_nat
                  (fun (st : layout.Digits × alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple ×
                      Option layout.LayoutError × Usize) =>
                    rs.val.length - st.2.2.2.2.val + if st.2.2.2.1.isNone then 1 else 0)
                  (fun st => st.2.2.2.2.val ≤ rs.val.length ∧ st.1.used.length = base.modes.length ∧
                    match st.2.2.2.1 with
                    | some _ => True
                    | none =>
                        ComposeAccRel base (rs.val.take st.2.2.2.2.val) (rd.val.take st.2.2.2.2.val)
                          st.2.1.val st.2.2.1.val st.1)
                · rintro ⟨dig, os, od, err, i⟩ ⟨hi, hdig_len, hinv⟩
                  dsimp only at hi hdig_len hinv ⊢
                  unfold layout.Layout.compose_loop.body
                  cases err with
                  | some _ =>
                    simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                  | none =>
                    simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                    by_cases hlt : i.val < rs.val.length
                    swap
                    · rw [ite_eq_right (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
                      have hieq : i.val = rs.val.length := by omega
                      have htk_s : rs.val.take i.val = rs.val := by rw [hieq, List.take_length]
                      have htk_d : rd.val.take i.val = rd.val := by rw [hieq, hlen_rd, List.take_length]
                      dsimp only
                      rw [htk_s, htk_d] at hinv
                      exact hinv
                    obtain ⟨hosl, hodl, hcong_o, hcong_r, hpos_o, hpos_r, hleaf_le,
                      src, out, hlen_so, hsok, hout_ok, hsrc_sz, hout_sz, hos_sz,
                      hsrc_crd, hos_crd, hmatch, hdig_inv⟩ := hinv
                    have hosl' : os.val.length = i.val := by simp [List.length_take] at hosl; omega
                    have hodl' : od.val.length = i.val := by simp [List.length_take] at hodl; omega
                    have hleaf_le' : (intTupleListLeaves os.val).length ≤
                        64 * i.val + 64 * (intTupleListLeaves (rs.val.take i.val)).length := by
                      simp only [List.length_take, Nat.min_eq_left hi] at hleaf_le; exact hleaf_le
                    rw [ite_eq_left ((vlt_len_iff _ _).mpr hlt)]
                    have hlt_d : i.val < rd.val.length := by omega
                    step with alloc.vec.Vec.index_usize_spec as ⟨s_i, hsi⟩
                    step with alloc.vec.Vec.index_usize_spec as ⟨d_i, hdi⟩
                    have hsi_mem : s_i ∈ rs.val := by rw [hsi]; exact List.getElem_mem hlt
                    have hsi_le : (intTupleLeaves s_i).length ≤ (intTupleListLeaves rs.val).length :=
                      intTupleLeaves_le_of_mem_list hsi_mem
                    have hdig_init : dig.carry = false →
                        ∀ j, j + 1 < base.modes.length → (dig.used.val[j]!).val < (base.modes.val[j]!).shape.val :=
                      fun hc j hj => (hdig_inv hc j hj).2
                    step with compose_mode_step_spec base s_i d_i dig hbase_ok hdig_len hdig_init
                      (by omega) (by omega) as ⟨rstep, dig1, hdig1_len, hrstep⟩
                    cases rstep with
                    | Err _ =>
                      simp only [bind_ok]
                      step as ⟨i2, hi2⟩
                      exact ⟨by omega, hdig1_len,
                        by simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]; omega⟩
                    | Ok sub_res =>
                      obtain ⟨hsub_rhs_ok, hsub_res_ok, hsub_leaf_le, hsub_sz,
                        src_i, out_i, hlen_soi, hsok_i, hout_ok_i, hsrc_szi, hout_szi,
                        hsrc_crdi, hres_crdi, hmatch_i, hdig1⟩ := hrstep
                      have hroom_s : os.val.length < Usize.max := by
                        have : rs.val.length ≤ Usize.max := by scalar_tac
                        omega
                      have hroom_d : od.val.length < Usize.max := by
                        have : rd.val.length ≤ Usize.max := by scalar_tac
                        omega
                      step with alloc.vec.Vec.push_spec os sub_res.shape hroom_s as ⟨os2, hos2⟩
                      step with alloc.vec.Vec.push_spec od sub_res.stride hroom_d as ⟨od2, hod2⟩
                      step as ⟨i2, hi2⟩
                      have htk_s1 : rs.val.take i2.val = rs.val.take i.val ++ [s_i] := by
                        rw [hi2, list_take_succ_eq rs.val hlt, getElem!_pos rs.val i.val hlt, hsi]
                      have htk_d1 : rd.val.take i2.val = rd.val.take i.val ++ [d_i] := by
                        rw [hi2, list_take_succ_eq rd.val hlt_d, getElem!_pos rd.val i.val hlt_d, hdi]
                      have hcong_o2 : intTupleListCongruent os2.val od2.val = true := by
                        rw [hos2, hod2, intTupleListCongruent_append _ _ _ _ (by omega),
                          hcong_o, intTupleListCongruent_singleton, hsub_res_ok.1]; rfl
                      have hcong_r2 : intTupleListCongruent (rs.val.take i2.val) (rd.val.take i2.val) = true := by
                        rw [htk_s1, htk_d1, intTupleListCongruent_append _ _ _ _ (by simp; omega),
                          hcong_r, intTupleListCongruent_singleton, hsub_rhs_ok.1]; rfl
                      have hpos_o2 : ∀ x ∈ intTupleListLeaves os2.val, 0 < x.val := by
                        intro x hx
                        rw [hos2, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                        rcases hx with h1 | h2
                        · exact hpos_o x h1
                        · exact hsub_res_ok.2 x h2
                      have hpos_r2 : ∀ x ∈ intTupleListLeaves (rs.val.take i2.val), 0 < x.val := by
                        intro x hx
                        rw [htk_s1, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                        rcases hx with h1 | h2
                        · exact hpos_r x h1
                        · exact hsub_rhs_ok.2 x h2
                      have hleaf_le2 : (intTupleListLeaves os2.val).length ≤
                          64 * (rs.val.take i2.val).length + 64 * (intTupleListLeaves (rs.val.take i2.val)).length := by
                        rw [hos2, htk_s1, intTupleListLeaves_append, intTupleListLeaves_singleton,
                          intTupleListLeaves_append, intTupleListLeaves_singleton,
                          List.length_append, List.length_append, List.length_append, List.length_take]
                        simp only [List.length_cons, List.length_nil]
                        omega
                      have hlen_l_o : (intTupleListLeaves os.val).length = (intTupleListLeaves od.val).length := by
                        have h1 : intTupleCongruent (.Tuple os) (.Tuple od) = true := by
                          rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq]
                          exact ⟨by omega, hcong_o⟩
                        simpa [intTupleLeaves_tuple] using intTupleCongruent_leaves_length _ _ h1
                      have hlen_l_r : (intTupleListLeaves (rs.val.take i.val)).length =
                          (intTupleListLeaves (rd.val.take i.val)).length := by
                        have aux_len : ∀ (la lb : List layout.IntTuple),
                            la.length = lb.length → intTupleListCongruent la lb = true →
                            (intTupleListLeaves la).length = (intTupleListLeaves lb).length := by
                          intro la
                          induction la with
                          | nil => intro lb hl _; cases lb with | nil => rfl | cons _ _ => simp at hl
                          | cons x xs ihl =>
                            intro lb hl hc
                            cases lb with
                            | nil => simp at hl
                            | cons y ys =>
                              rw [intTupleListCongruent_cons, Bool.and_eq_true] at hc
                              rw [intTupleListLeaves_cons, intTupleListLeaves_cons, List.length_append, List.length_append,
                                intTupleCongruent_leaves_length x y hc.1, ihl ys (by simpa using hl) hc.2]
                        exact aux_len _ _ (by simp; omega) hcong_r
                      have hfm_o2 : listLayoutFlatModes os2.val od2.val =
                          listLayoutFlatModes os.val od.val ++ listLayoutFlatModes [sub_res.shape] [sub_res.stride] := by
                        rw [hos2, hod2, listLayoutFlatModes_append _ _ _ _ hlen_l_o]
                      have hfm_r2 : listLayoutFlatModes (rs.val.take i2.val) (rd.val.take i2.val) =
                          listLayoutFlatModes (rs.val.take i.val) (rd.val.take i.val) ++
                            listLayoutFlatModes [s_i] [d_i] := by
                        rw [htk_s1, htk_d1, listLayoutFlatModes_append _ _ _ _ hlen_l_r]
                      have hsrc_ok2 : ∀ m ∈ src ++ src_i, ModeOk m := fun m hm => by
                        rcases List.mem_append.mp hm with h1 | h2
                        · exact hsok m h1
                        · exact hsok_i m h2
                      have hout_ok2 : ∀ m ∈ out ++ out_i, ModeOk m := fun m hm => by
                        rcases List.mem_append.mp hm with h1 | h2
                        · exact hout_ok m h1
                        · exact hout_ok_i m h2
                      have hsr_ok_flat := listLayoutFlatModes_ok (rs.val.take i.val) (rd.val.take i.val) hpos_r
                      have hos_ok_flat := listLayoutFlatModes_ok os.val od.val hpos_o
                      refine ⟨by omega, hdig1_len,
                        ⟨by rw [hos2, List.length_append, List.length_take]; simp [hosl', hi2]; omega,
                         by rw [hod2, List.length_append, List.length_take]; simp [hodl', hi2]; omega,
                         hcong_o2, hcong_r2, hpos_o2, hpos_r2, hleaf_le2,
                         src ++ src_i, out ++ out_i, by rw [List.length_append, List.length_append, hlen_so, hlen_soi],
                         hsrc_ok2, hout_ok2, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩,
                        by simp only [Option.isNone_none, ↓reduceIte]; omega⟩
                      · rw [modeListSize_append_list, hfm_r2, modeListSize_append_list, hsrc_sz, hsrc_szi,
                          listLayoutFlatModes_single_size { shape := s_i, stride := d_i }]
                      · rw [modeListSize_append_list, hfm_r2, modeListSize_append_list, hout_sz, hout_szi,
                          listLayoutFlatModes_single_size { shape := s_i, stride := d_i }]
                      · rw [hfm_o2, hfm_r2, modeListSize_append_list, modeListSize_append_list, hos_sz,
                          ← listLayoutFlatModes_single_size sub_res, hsub_sz,
                          listLayoutFlatModes_single_size { shape := s_i, stride := d_i }]
                      · intro idx
                        rw [crd2idxMod_append_list src src_i idx hsok, hfm_r2,
                          crd2idxMod_append_list _ _ idx hsr_ok_flat,
                          hsrc_sz, hsrc_crd, hsrc_crdi,
                          listLayoutFlatModes_single_crd2idxMod { shape := s_i, stride := d_i }]
                      · intro idx
                        rw [hfm_o2, crd2idxMod_append_list _ _ idx hos_ok_flat,
                          crd2idxMod_append_list out out_i idx hout_ok,
                          hos_sz, hout_sz, hos_crd,
                          ← listLayoutFlatModes_single_crd2idxMod sub_res, hres_crdi]
                      · intro k hk
                        rw [List.length_append] at hk
                        rcases Nat.lt_or_ge k src.length with hlt_k | hge_k
                        · rw [getElem!_pos (out ++ out_i) k (by rw [List.length_append]; omega),
                            getElem!_pos (src ++ src_i) k (by rw [List.length_append]; omega),
                            List.getElem_append_left (by omega), List.getElem_append_left hlt_k,
                            ← getElem!_pos out k (by omega), ← getElem!_pos src k hlt_k]
                          exact hmatch k hlt_k
                        · rw [getElem!_pos (out ++ out_i) k (by rw [List.length_append]; omega),
                            getElem!_pos (src ++ src_i) k (by rw [List.length_append]; omega),
                            List.getElem_append_right (by omega), List.getElem_append_right hge_k,
                            ← getElem!_pos out_i (k - out.length) (by omega),
                            ← getElem!_pos src_i (k - src.length) (by omega)]
                          have heq_idx : k - out.length = k - src.length := by omega
                          rw [heq_idx]; exact hmatch_i (k - src.length) (by omega)
                      · intro hc1 j hj
                        obtain ⟨hc0, hdig_step⟩ := hdig1 hc1
                        obtain ⟨hu0, _⟩ := hdig_inv hc0 j hj
                        obtain ⟨hu1, hlt1⟩ := hdig_step j hj
                        rw [digitUsed_append]
                        exact ⟨by omega, hlt1⟩
                · dsimp only
                  refine ⟨Nat.zero_le _, hd0_len,
                    by simp [alloc.vec.Vec.with_capacity], by simp [alloc.vec.Vec.with_capacity],
                    by simp [alloc.vec.Vec.with_capacity, intTupleListCongruent_nil],
                    by simp [intTupleListCongruent_nil],
                    by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
                    by simp [intTupleListLeaves_nil],
                    by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
                    ([] : List layout.Mode), ([] : List layout.Mode), rfl,
                    fun _ h => by simp at h, fun _ h => by simp at h, ?_, ?_, ?_, ?_, ?_,
                    fun _ hk => absurd hk (Nat.not_lt_zero _),
                    fun _ j hj => ⟨by have hbl : base.modes.length = base.modes.val.length := rfl
                                      rw [hd0_zero j (by omega)]; rfl, hd0_init hd0_carry j hj⟩⟩
                  · change modeListSize [] = modeListSize (listLayoutFlatModes (rs.val.take 0) (rd.val.take 0))
                    simp [listLayoutFlatModes_nil]
                  · change modeListSize [] = modeListSize (listLayoutFlatModes (rs.val.take 0) (rd.val.take 0))
                    simp [listLayoutFlatModes_nil]
                  · simp [alloc.vec.Vec.with_capacity, listLayoutFlatModes_nil]
                  · intro idx
                    change crd2idxMod [] idx = crd2idxMod (listLayoutFlatModes (rs.val.take 0) (rd.val.take 0)) idx
                    simp [listLayoutFlatModes_nil]
                  · intro idx
                    simp [alloc.vec.Vec.with_capacity, listLayoutFlatModes_nil]
              · rintro ⟨digits1, os1, od1, err⟩ h
                cases err with
                | some e => change ok (core.result.Result.Err e) ⦃ _ ⦄; rw [WP.spec_ok]; exact hbad e
                | none =>
                  dsimp only at h ⊢
                  obtain ⟨hosl, hodl, hcong_o, hcong_r, hpos_o, hpos_r, hleaf_le,
                    src, out, hlen_so, hsok, hout_ok, hsrc_sz, hout_sz, hos_sz,
                    hsrc_crd, hos_crd, hmatch, hdig_inv⟩ := h
                  have hrhs_ok : LayoutOk { shape := .Tuple rs, stride := .Tuple rd } :=
                    ⟨hrc1, by rw [intTupleLeaves_tuple]; exact hpos_r⟩
                  have hfit_o : (intTupleLeaves (.Tuple os1)).length ≤ Usize.max := by
                    rw [intTupleLeaves_tuple]; omega
                  have hcong_ot : intTupleCongruent (.Tuple os1) (.Tuple od1) = true := by
                    rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq]
                    exact ⟨by omega, hcong_o⟩
                  apply WP.spec_bind (layout_new_spec (.Tuple os1) (.Tuple od1) hfit_o)
                  intro r2 hr2
                  cases r2 with
                  | Err e =>
                    cases e with
                    | CongruenceMismatch => rw [hcong_ot] at hr2; exact nomatch hr2
                    | ZeroExtent =>
                      obtain ⟨_, x, hx, hx0⟩ := hr2
                      rw [intTupleLeaves_tuple] at hx; have := hpos_o x hx; omega
                    | _ => exact False.elim hr2
                  | Ok res =>
                    obtain ⟨hres_ok, rfl⟩ := hr2
                    simp only [bind_ok]
                    have hsz_eq : modeListSize (layoutFlatModes { shape := .Tuple os1, stride := .Tuple od1 }) =
                        modeListSize (layoutFlatModes { shape := .Tuple rs, stride := .Tuple rd }) := by
                      rw [listLayoutFlatModes_tuple_size, listLayoutFlatModes_tuple_size, hos_sz]
                    have htup_pres : ∀ rs', layout.IntTuple.Tuple rs = .Tuple rs' →
                        ∃ os od, ({ shape := .Tuple os1, stride := .Tuple od1 } : layout.Layout) =
                          { shape := .Tuple os, stride := .Tuple od } ∧
                          os.val.length = rs'.val.length ∧ od.val.length = rs'.val.length := by
                      intro rs' h1
                      injection h1 with h1; subst h1
                      exact ⟨os1, od1, rfl, hosl, by omega⟩
                    cases hcarry1 : digits1.carry with
                    | true =>
                      simp only [↓reduceIte]
                      apply WP.spec_bind (layout_flatten_spec { shape := .Tuple rs, stride := .Tuple rd }
                        (by rw [intTupleLeaves_tuple]; exact hrs_fit))
                      intro r3 hr3
                      cases r3 with
                      | Err e =>
                        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
                        exact hbad e
                      | Ok fl_rhs =>
                        obtain ⟨_, _, _, hrmodes, _⟩ := hr3
                        simp only [bind_ok]
                        apply WP.spec_bind (layout_flatten_spec { shape := .Tuple os1, stride := .Tuple od1 } hfit_o)
                        intro r4 hr4
                        cases r4 with
                        | Err e =>
                          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
                          exact hbad e
                        | Ok fl_res =>
                          obtain ⟨_, _, _, hres_modes, _⟩ := hr4
                          simp only [bind_ok]
                          apply WP.spec_bind (matches_composition_spec base fl_rhs fl_res)
                          intro r5 hr5
                          cases r5 with
                          | Err e =>
                            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
                            exact hbad e
                          | Ok _ =>
                            simp only [bind_ok, WP.spec_ok]
                            refine ⟨hself_ok, hrhs_ok, hres_ok, htup_pres, hsz_eq, fun idx hidx => ?_⟩
                            have hm := hr5 idx (by rwa [hrmodes])
                            have hfl_res_len : (layoutFlatModes { shape := .Tuple os1, stride := .Tuple od1 }).length =
                                fl_res.modes.length := by
                              change _ = fl_res.modes.val.length; rw [hres_modes]
                            have hfl_rhs_len : (layoutFlatModes { shape := .Tuple rs, stride := .Tuple rd }).length =
                                fl_rhs.modes.length := by
                              change _ = fl_rhs.modes.val.length; rw [hrmodes]
                            rw [hfl_res_len, hfl_rhs_len, ← hres_modes, ← hrmodes, hm, hbase_crd]
                    | false =>
                      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                      have hnc : ∀ j, j + 1 < base.modes.val.length →
                          digitUsed base.modes.val j src < (base.modes.val[j]!).shape.val := by
                        intro j hj
                        obtain ⟨hu, hlt⟩ := hdig_inv hcarry1 j hj
                        omega
                      have hres_j : ∀ j < (layoutFlatModes { shape := .Tuple os1, stride := .Tuple od1 }).length,
                          ModeOk ((layoutFlatModes { shape := .Tuple os1, stride := .Tuple od1 })[j]!) := by
                        intro j hj
                        rw [getElem!_pos _ j hj]
                        exact layoutFlatModes_ok { shape := .Tuple os1, stride := .Tuple od1 } hres_ok.2 _ (List.getElem_mem hj)
                      have hrhs_j : ∀ j < (layoutFlatModes { shape := .Tuple rs, stride := .Tuple rd }).length,
                          ModeOk ((layoutFlatModes { shape := .Tuple rs, stride := .Tuple rd })[j]!) := by
                        intro j hj
                        rw [getElem!_pos _ j hj]
                        exact layoutFlatModes_ok { shape := .Tuple rs, stride := .Tuple rd }
                          (by rw [intTupleLeaves_tuple]; exact hpos_r) _ (List.getElem_mem hj)
                      refine ⟨hself_ok, hrhs_ok, hres_ok, htup_pres, hsz_eq, fun idx hidx => ?_⟩
                      have hcomp := (crd2idxPrefix_crd2idxMod_of_no_carry base.modes.val src out
                        hbase_ok hsok hlen_so hmatch hnc idx).2
                      rw [← crd2idxMod_eq_crd2idx _ idx hres_j (by rwa [hsz_eq]),
                        ← crd2idxMod_eq_crd2idx _ idx hrhs_j hidx,
                        listLayoutFlatModes_tuple_crd2idxMod os1 od1 idx,
                        listLayoutFlatModes_tuple_crd2idxMod rs rd idx,
                        hos_crd idx, ← hcomp, hsrc_crd idx, hbase_crd]

/-- Reusable mathematical contract for a CuTe flat logical division `(tile, rest) = a / t`. -/
def FlatDivideOk (aModes tModes tileModes restModes : List layout.Mode) : Prop :=
  (∀ m ∈ aModes, ModeOk m) ∧ (∀ m ∈ tModes, ModeOk m) ∧
  (∀ m ∈ tileModes, ModeOk m) ∧ (∀ m ∈ restModes, ModeOk m) ∧
  modeListSize tileModes = modeListSize tModes ∧
  ∃ comp : layout.FlatLayout,
    FlatLayoutOk comp ∧ 0 < comp.modes.length ∧
    modeListSize restModes = modeListSize comp.modes.val ∧
    modeListSize aModes ≤ posModeSize tModes * modeListSize comp.modes.val ∧
    DisjointTiling (posModes tModes) comp.modes.val
      (posModeSize tModes * modeListSize comp.modes.val) ∧
    ∀ i < modeListSize tModes, ∀ j < modeListSize comp.modes.val,
      crd2idxPrefix tileModes i tileModes.length +
        crd2idxPrefix restModes j restModes.length =
      crd2idxPrefix aModes
        (crd2idxPrefix tModes i tModes.length +
          crd2idxPrefix comp.modes.val j comp.modes.length)
        aModes.length

private theorem divide_layouts_spec (a t : layout.Layout)
    (has_fit : (intTupleLeaves a.shape).length ≤ Usize.max)
    (hts_fit : (intTupleLeaves t.shape).length ≤ Usize.max)
    (hroom : 128 * (intTupleLeaves t.shape).length + 256 ≤ Usize.max) :
    layout.Layout.divide_layouts a t ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok (tl, rl) =>
          LayoutOk a ∧ LayoutOk t ∧ LayoutOk tl ∧ LayoutOk rl ∧
          (intTupleLeaves tl.shape).length ≤ 64 * (intTupleLeaves t.shape).length + 64 ∧
          (intTupleLeaves rl.shape).length ≤ 64 * (intTupleLeaves t.shape).length + 128 ∧
          FlatDivideOk (layoutFlatModes a) (layoutFlatModes t)
            (layoutFlatModes tl) (layoutFlatModes rl) ⦄ := by
  unfold layout.Layout.divide_layouts
  apply WP.spec_bind (layout_flatten_spec a has_fit)
  intro r0 hr0
  cases r0 with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok afl =>
    obtain ⟨ha_lok, _, _, hamodes, _⟩ := hr0
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_flatten_spec t hts_fit)
    intro r1 hr1
    cases r1 with
    | Err _ =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok tfl =>
      obtain ⟨ht_lok, _, _, htmodes, _⟩ := hr1
      simp only [bind_ok]
      have ht_len_le : tfl.modes.length ≤ (intTupleLeaves t.shape).length + 1 := by
        show tfl.modes.val.length ≤ (intTupleLeaves t.shape).length + 1
        rw [htmodes]; unfold layoutFlatModes
        cases h : intTupleLeaves t.shape with
        | nil => simp
        | cons _ _ => simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.length_zipWith]; rw [← h]; omega
      apply WP.spec_bind (flat_layout_logical_divide_spec afl tfl (by omega))
      intro r2 hr2
      cases r2 with
      | Err _ =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | Ok p =>
        rcases p with ⟨tile, rest⟩
        obtain ⟨ha_ok, ht_ok, htile_ok, hrest_ok, htile_pos, hrest_pos,
          htile_le, hrest_le, htile_sz, comp, hcomp_ok, hcomp_pos, hrest_sz,
          hcov, hdt, hdiv_eq⟩ := hr2
        simp only [bind_ok]
        apply WP.spec_bind (layout_from_flat_spec tile)
        intro r3 hr3
        cases r3 with
        | Err e =>
          cases e with
          | ZeroExtent => exact False.elim (hr3 htile_ok)
          | _ => exact False.elim hr3
        | Ok tl =>
          obtain ⟨_, htl_ok, htl_sh, _, htl_fm, _⟩ := hr3
          simp only [bind_ok]
          apply WP.spec_bind (layout_from_flat_spec rest)
          intro r4 hr4
          cases r4 with
          | Err e =>
            cases e with
            | ZeroExtent => exact False.elim (hr4 hrest_ok)
            | _ => exact False.elim hr4
          | Ok rl =>
            obtain ⟨_, hrl_ok, hrl_sh, _, hrl_fm, _⟩ := hr4
            simp only [bind_ok, WP.spec_ok]
            have htl_eq : layoutFlatModes tl = tile.modes.val := htl_fm htile_pos
            have hrl_eq : layoutFlatModes rl = rest.modes.val := hrl_fm hrest_pos
            have htl_len_le : (intTupleLeaves tl.shape).length ≤ 64 * (intTupleLeaves t.shape).length + 64 := by
              have : tile.modes.val.length ≤ max 1 (64 * tfl.modes.val.length) := htile_le
              have : tfl.modes.val.length ≤ (intTupleLeaves t.shape).length + 1 := ht_len_le
              omega
            have hrl_len_le : (intTupleLeaves rl.shape).length ≤ 64 * (intTupleLeaves t.shape).length + 128 := by
              have : rest.modes.val.length ≤ max 1 (64 * (tfl.modes.val.length + 1)) := hrest_le
              have : tfl.modes.val.length ≤ (intTupleLeaves t.shape).length + 1 := ht_len_le
              omega
            refine ⟨ha_lok, ht_lok, htl_ok, hrl_ok, htl_len_le, hrl_len_le,
              by rw [← hamodes]; exact ha_ok, by rw [← htmodes]; exact ht_ok,
              by rw [htl_eq]; exact htile_ok, by rw [hrl_eq]; exact hrest_ok,
              by rw [htl_eq, htile_sz, htmodes],
              comp, hcomp_ok, hcomp_pos, by rw [hrl_eq, hrest_sz],
              by rw [← hamodes, ← htmodes]; exact hcov,
              by rw [← htmodes]; exact hdt, fun i hi j hj => ?_⟩
            have htl_l : (layoutFlatModes tl).length = tile.modes.length := by
              change (layoutFlatModes tl).length = tile.modes.val.length; rw [htl_eq]
            have hrl_l : (layoutFlatModes rl).length = rest.modes.length := by
              change (layoutFlatModes rl).length = rest.modes.val.length; rw [hrl_eq]
            have ha_l : (layoutFlatModes a).length = afl.modes.length := by
              change (layoutFlatModes a).length = afl.modes.val.length; rw [hamodes]
            have ht_l : (layoutFlatModes t).length = tfl.modes.length := by
              change (layoutFlatModes t).length = tfl.modes.val.length; rw [htmodes]
            rw [htl_l, hrl_l, ha_l, ht_l, htl_eq, hrl_eq, ← hamodes, ← htmodes]
            exact hdiv_eq i (by rwa [htmodes]) j hj

/-- `Layout::logical_divide` partitions `self` by `tiler`: validates structural congruence of both
operands upfront (rejecting incongruent inputs even with scalar tilers), and on `Ok res` guarantees
`LayoutOk self`, `LayoutOk tiler`, and `LayoutOk res`, forming mode-wise `((tile_k, rest_k), ...)`
when both inputs are matching-rank tuples or the flat 2-mode pair `(tile, rest)` otherwise, with
every `(tile, rest)` pair satisfying `FlatDivideOk`. -/
theorem layout_logical_divide_spec (self tiler : layout.Layout)
    (has_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hts_fit : (intTupleLeaves tiler.shape).length ≤ Usize.max)
    (hroom : 256 * layoutRankNat tiler + 128 * (intTupleLeaves tiler.shape).length + 256 ≤ Usize.max) :
    layout.Layout.logical_divide self tiler ⦃ r =>
      match r with
      | .Err e =>
          (intTupleCongruent self.shape self.stride = false ∨
           intTupleCongruent tiler.shape tiler.stride = false) → e = .CongruenceMismatch
      | .Ok res =>
          LayoutOk self ∧ LayoutOk tiler ∧ LayoutOk res ∧
          match self.shape, tiler.shape with
          | .Tuple asv, .Tuple tsv =>
              if asv.val.length = tsv.val.length then
                ∃ adv tdv os od, self.stride = .Tuple adv ∧ tiler.stride = .Tuple tdv ∧
                  asv.val.length = adv.val.length ∧ tsv.val.length = tdv.val.length ∧
                  res = { shape := .Tuple os, stride := .Tuple od } ∧
                  os.val.length = asv.val.length ∧ od.val.length = asv.val.length ∧
                  ∀ k < asv.val.length,
                    ∃ tl rl ps pd, LayoutOk tl ∧ LayoutOk rl ∧
                      os.val[k]! = .Tuple ps ∧ od.val[k]! = .Tuple pd ∧
                      ps.val = [tl.shape, rl.shape] ∧ pd.val = [tl.stride, rl.stride] ∧
                      FlatDivideOk
                        (layoutFlatModes { shape := asv.val[k]!, stride := adv.val[k]! })
                        (layoutFlatModes { shape := tsv.val[k]!, stride := tdv.val[k]! })
                        (layoutFlatModes tl) (layoutFlatModes rl)
              else
                ∃ tl rl ps pd, LayoutOk tl ∧ LayoutOk rl ∧
                  res = { shape := .Tuple ps, stride := .Tuple pd } ∧
                  ps.val = [tl.shape, rl.shape] ∧ pd.val = [tl.stride, rl.stride] ∧
                  FlatDivideOk (layoutFlatModes self) (layoutFlatModes tiler)
                    (layoutFlatModes tl) (layoutFlatModes rl)
          | _, _ =>
              ∃ tl rl ps pd, LayoutOk tl ∧ LayoutOk rl ∧
                res = { shape := .Tuple ps, stride := .Tuple pd } ∧
                ps.val = [tl.shape, rl.shape] ∧ pd.val = [tl.stride, rl.stride] ∧
                FlatDivideOk (layoutFlatModes self) (layoutFlatModes tiler)
                  (layoutFlatModes tl) (layoutFlatModes rl) ⦄ := by
  have hflat_div :
      intTupleCongruent self.shape self.stride = true →
      intTupleCongruent tiler.shape tiler.stride = true →
      (do
        let r ← layout.Layout.divide_layouts self tiler
        let cf ← core.result.Result.Insts.CoreOpsTry.branch r
        match cf with
        | .Continue val =>
          let (tile_l, rest_l) := val
          let it ← layout.IntTuple.pair tile_l.shape rest_l.shape
          let it1 ← layout.IntTuple.pair tile_l.stride rest_l.stride
          layout.Layout.new it it1
        | .Break residual =>
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
            layout.Layout (core.convert.FromSame layout.LayoutError) residual) ⦃ r =>
        match r with
        | .Err e =>
            (intTupleCongruent self.shape self.stride = false ∨
             intTupleCongruent tiler.shape tiler.stride = false) → e = .CongruenceMismatch
        | .Ok res =>
            LayoutOk self ∧ LayoutOk tiler ∧ LayoutOk res ∧
            ∃ tl rl ps pd, LayoutOk tl ∧ LayoutOk rl ∧
              res = { shape := .Tuple ps, stride := .Tuple pd } ∧
              ps.val = [tl.shape, rl.shape] ∧ pd.val = [tl.stride, rl.stride] ∧
              FlatDivideOk (layoutFlatModes self) (layoutFlatModes tiler)
                (layoutFlatModes tl) (layoutFlatModes rl) ⦄ := by
    intro hsc htc
    have hbad : ∀ (e : layout.LayoutError),
        (intTupleCongruent self.shape self.stride = false ∨
         intTupleCongruent tiler.shape tiler.stride = false) → e = .CongruenceMismatch := by
      intro _ h; rcases h with h | h <;> simp_all
    apply WP.spec_bind (divide_layouts_spec self tiler has_fit hts_fit (by omega))
    intro r hr
    cases r with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      exact hbad e
    | Ok p =>
      rcases p with ⟨tl, rl⟩
      obtain ⟨ha_lok, ht_lok, htl_ok, hrl_ok, htl_le, hrl_le, hdiv⟩ := hr
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
      apply WP.spec_bind (int_tuple_pair_spec tl.shape rl.shape)
      rintro sh_p ⟨ps, rfl, hps, hsh_leaves⟩
      apply WP.spec_bind (int_tuple_pair_spec tl.stride rl.stride)
      rintro st_p ⟨pd, rfl, hpd, _⟩
      have hfit_p : (intTupleLeaves (.Tuple ps)).length ≤ Usize.max := by
        rw [hsh_leaves, List.length_append]; omega
      have hcong_p : intTupleCongruent (.Tuple ps) (.Tuple pd) = true := by
        rw [intTupleCongruent_tuple_tuple, hps, hpd, intTupleListCongruent_cons,
          intTupleListCongruent_cons, intTupleListCongruent_nil, htl_ok.1, hrl_ok.1]; rfl
      apply WP.spec_mono (layout_new_spec (.Tuple ps) (.Tuple pd) hfit_p)
      intro r2 hr2
      cases r2 with
      | Err e =>
        cases e with
        | CongruenceMismatch => rw [hcong_p] at hr2; exact nomatch hr2
        | ZeroExtent =>
          obtain ⟨_, x, hx, hx0⟩ := hr2
          rw [hsh_leaves, List.mem_append] at hx
          rcases hx with h1 | h2
          · have := htl_ok.2 x h1; omega
          · have := hrl_ok.2 x h2; omega
        | _ => exact False.elim hr2
      | Ok res =>
        obtain ⟨hres_ok, rfl⟩ := hr2
        exact ⟨ha_lok, ht_lok, hres_ok, tl, rl, ps, pd, htl_ok, hrl_ok, rfl, hps, hpd, hdiv⟩
  unfold layout.Layout.logical_divide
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
      have hbad : ∀ (e : layout.LayoutError),
          (intTupleCongruent self.shape self.stride = false ∨
           intTupleCongruent tiler.shape tiler.stride = false) → e = .CongruenceMismatch := by
        intro _ h; rcases h with h | h <;> simp_all
      simp only [bind_ok]
      rcases self with ⟨ash, ast⟩
      rcases tiler with ⟨tsh, tst⟩
      dsimp only at has_fit hts_fit hroom hrc0 hrc1 hbad hflat_div ⊢
      cases ash with
      | Leaf _ => exact hflat_div hrc0 hrc1
      | Tuple asv =>
        cases ast with
        | Leaf _ => rw [intTupleCongruent_tuple_leaf] at hrc0; exact nomatch hrc0
        | Tuple adv =>
          cases tsh with
          | Leaf _ => exact hflat_div hrc0 hrc1
          | Tuple tsv =>
            cases tst with
            | Leaf _ => rw [intTupleCongruent_tuple_leaf] at hrc1; exact nomatch hrc1
            | Tuple tdv =>
              dsimp only
              have hsc_td := hrc0
              rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq] at hsc_td
              obtain ⟨hlen_a, _⟩ := hsc_td
              have htc_td := hrc1
              rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq] at htc_td
              obtain ⟨hlen_t, _⟩ := htc_td
              by_cases heq_len : alloc.vec.Vec.len asv = alloc.vec.Vec.len tsv
              · rw [ite_eq_left heq_len]
                have hlen_at : asv.val.length = tsv.val.length := by
                  have := congrArg UScalar.val heq_len; simpa [alloc.vec.Vec.len] using this
                have hrank_t : layoutRankNat { shape := .Tuple tsv, stride := .Tuple tdv } = tsv.val.length := rfl
                rw [hrank_t, intTupleLeaves_tuple] at hroom
                rw [intTupleLeaves_tuple] at has_fit hts_fit
                apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.IntTuple ×
                    alloc.vec.Vec layout.IntTuple × Option layout.LayoutError) =>
                  match p.2.2 with
                  | some _ => True
                  | none =>
                      p.1.val.length = asv.val.length ∧ p.2.1.val.length = asv.val.length ∧
                      intTupleListCongruent p.1.val p.2.1.val = true ∧
                      (∀ x ∈ intTupleListLeaves p.1.val, 0 < x.val) ∧
                      (∀ x ∈ intTupleListLeaves asv.val, 0 < x.val) ∧
                      (∀ x ∈ intTupleListLeaves tsv.val, 0 < x.val) ∧
                      (intTupleListLeaves p.1.val).length ≤
                        192 * asv.val.length + 128 * (intTupleListLeaves tsv.val).length ∧
                      ∀ k < asv.val.length,
                        ∃ tl rl ps pd, LayoutOk tl ∧ LayoutOk rl ∧
                          p.1.val[k]! = .Tuple ps ∧ p.2.1.val[k]! = .Tuple pd ∧
                          ps.val = [tl.shape, rl.shape] ∧ pd.val = [tl.stride, rl.stride] ∧
                          FlatDivideOk
                            (layoutFlatModes { shape := asv.val[k]!, stride := adv.val[k]! })
                            (layoutFlatModes { shape := tsv.val[k]!, stride := tdv.val[k]! })
                            (layoutFlatModes tl) (layoutFlatModes rl))
                · unfold layout.Layout.logical_divide_loop
                  apply loop.spec_decr_nat
                    (fun (st : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple ×
                        Option layout.LayoutError × Usize) =>
                      asv.val.length - st.2.2.2.val + if st.2.2.1.isNone then 1 else 0)
                    (fun st => st.2.2.2.val ≤ asv.val.length ∧
                      match st.2.2.1 with
                      | some _ => True
                      | none =>
                          st.1.val.length = st.2.2.2.val ∧ st.2.1.val.length = st.2.2.2.val ∧
                          intTupleListCongruent st.1.val st.2.1.val = true ∧
                          (∀ x ∈ intTupleListLeaves st.1.val, 0 < x.val) ∧
                          (∀ x ∈ intTupleListLeaves (asv.val.take st.2.2.2.val), 0 < x.val) ∧
                          (∀ x ∈ intTupleListLeaves (tsv.val.take st.2.2.2.val), 0 < x.val) ∧
                          (intTupleListLeaves st.1.val).length ≤
                            192 * st.2.2.2.val + 128 * (intTupleListLeaves (tsv.val.take st.2.2.2.val)).length ∧
                          ∀ k < st.2.2.2.val,
                            ∃ tl rl ps pd, LayoutOk tl ∧ LayoutOk rl ∧
                              st.1.val[k]! = .Tuple ps ∧ st.2.1.val[k]! = .Tuple pd ∧
                              ps.val = [tl.shape, rl.shape] ∧ pd.val = [tl.stride, rl.stride] ∧
                              FlatDivideOk
                                (layoutFlatModes { shape := asv.val[k]!, stride := adv.val[k]! })
                                (layoutFlatModes { shape := tsv.val[k]!, stride := tdv.val[k]! })
                                (layoutFlatModes tl) (layoutFlatModes rl))
                  · rintro ⟨os, od, err, i⟩ ⟨hi, hinv⟩
                    dsimp only at hi hinv ⊢
                    unfold layout.Layout.logical_divide_loop.body
                    cases err with
                    | some _ =>
                      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    | none =>
                      obtain ⟨hosl, hodl, hcong, hpos_l, hpos_a, hpos_t, hleaf_le, hall⟩ := hinv
                      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
                      by_cases hlt : i.val < asv.val.length
                      swap
                      · rw [ite_eq_right (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
                        have hieq : i.val = asv.val.length := by omega
                        have htka : asv.val.take i.val = asv.val := by rw [hieq, List.take_length]
                        have htk : tsv.val.take i.val = tsv.val := by rw [hieq, hlen_at, List.take_length]
                        rw [htka] at hpos_a; rw [htk] at hpos_t hleaf_le
                        dsimp only
                        exact ⟨by omega, by omega, hcong, hpos_l, hpos_a, hpos_t,
                          by rwa [← hieq], fun k hk => hall k (by omega)⟩
                      rw [ite_eq_left ((vlt_len_iff _ _).mpr hlt)]
                      have hstep_spec : layout.Layout.divide_mode_step
                          (alloc.vec.Vec.deref asv) (alloc.vec.Vec.deref adv)
                          (alloc.vec.Vec.deref tsv) (alloc.vec.Vec.deref tdv) i ⦃ r =>
                        match r with
                        | .Err _ => True
                        | .Ok (tl, rl) =>
                            LayoutOk { shape := asv.val[i.val]!, stride := adv.val[i.val]! } ∧
                            LayoutOk { shape := tsv.val[i.val]!, stride := tdv.val[i.val]! } ∧
                            LayoutOk tl ∧ LayoutOk rl ∧
                            (intTupleLeaves tl.shape).length ≤ 64 * (intTupleLeaves tsv.val[i.val]!).length + 64 ∧
                            (intTupleLeaves rl.shape).length ≤ 64 * (intTupleLeaves tsv.val[i.val]!).length + 128 ∧
                            FlatDivideOk
                              (layoutFlatModes { shape := asv.val[i.val]!, stride := adv.val[i.val]! })
                              (layoutFlatModes { shape := tsv.val[i.val]!, stride := tdv.val[i.val]! })
                              (layoutFlatModes tl) (layoutFlatModes rl) ⦄ := by
                        unfold layout.Layout.divide_mode_step
                        have hda : (alloc.vec.Vec.deref asv).val = asv.val := by simp [alloc.vec.Vec.deref]
                        have hdb : (alloc.vec.Vec.deref adv).val = adv.val := by simp [alloc.vec.Vec.deref]
                        have hdc : (alloc.vec.Vec.deref tsv).val = tsv.val := by simp [alloc.vec.Vec.deref]
                        have hdd : (alloc.vec.Vec.deref tdv).val = tdv.val := by simp [alloc.vec.Vec.deref]
                        step with Slice.index_usize_spec as ⟨ai, hai⟩
                        apply WP.spec_bind (int_tuple_clone_tree_spec ai); intro ai1 hai1; subst ai1
                        step with Slice.index_usize_spec as ⟨adi, hadi⟩
                        apply WP.spec_bind (int_tuple_clone_tree_spec adi); intro adi1 hadi1; subst adi1
                        have hai_eq : asv.val[i.val]! = ai := by
                          rw [getElem!_pos asv.val i.val hlt, hai]; simp [alloc.vec.Vec.deref]
                        have hadi_eq : adv.val[i.val]! = adi := by
                          rw [getElem!_pos adv.val i.val (by omega), hadi]; simp [alloc.vec.Vec.deref]
                        have hai_fit : (intTupleLeaves ai).length ≤ Usize.max :=
                          le_trans (intTupleLeaves_le_of_mem_list (by rw [← hai_eq, getElem!_pos asv.val i.val hlt]; exact List.getElem_mem hlt)) has_fit
                        apply WP.spec_bind (layout_new_spec ai adi hai_fit)
                        intro ra hra
                        cases ra with
                        | Err _ =>
                          simp [core.result.Result.Insts.CoreOpsTry.branch,
                            core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
                        | Ok sub_a =>
                          obtain ⟨_, rfl⟩ := hra
                          simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
                          step with Slice.index_usize_spec as ⟨ti, hti⟩
                          apply WP.spec_bind (int_tuple_clone_tree_spec ti); intro ti1 hti1; subst ti1
                          step with Slice.index_usize_spec as ⟨tdi, htdi⟩
                          apply WP.spec_bind (int_tuple_clone_tree_spec tdi); intro tdi1 htdi1; subst tdi1
                          have hti_eq : tsv.val[i.val]! = ti := by
                            rw [getElem!_pos tsv.val i.val (by omega), hti]; simp [alloc.vec.Vec.deref]
                          have htdi_eq : tdv.val[i.val]! = tdi := by
                            rw [getElem!_pos tdv.val i.val (by omega), htdi]; simp [alloc.vec.Vec.deref]
                          have hti_le : (intTupleLeaves ti).length ≤ (intTupleListLeaves tsv.val).length :=
                            intTupleLeaves_le_of_mem_list (by rw [← hti_eq, getElem!_pos tsv.val i.val (by omega)]; exact List.getElem_mem (by omega))
                          apply WP.spec_bind (layout_new_spec ti tdi (by omega))
                          intro rt hrt
                          cases rt with
                          | Err _ =>
                            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
                          | Ok sub_t =>
                            obtain ⟨_, rfl⟩ := hrt
                            simp only [bind_ok]
                            apply WP.spec_mono (divide_layouts_spec { shape := ai, stride := adi }
                              { shape := ti, stride := tdi } hai_fit (by dsimp only; omega) (by dsimp only; omega))
                            intro rdiv hrdiv
                            cases rdiv with
                            | Err _ => trivial
                            | Ok p =>
                              rcases p with ⟨tl, rl⟩
                              rw [hai_eq, hadi_eq, hti_eq, htdi_eq]; exact hrdiv
                      apply WP.spec_bind hstep_spec
                      intro rstep hrstep
                      cases rstep with
                      | Err _ =>
                        simp only [bind_ok]
                        step as ⟨i2, hi2⟩
                        exact ⟨by omega, by simp; omega⟩
                      | Ok p =>
                        rcases p with ⟨tl, rl⟩
                        obtain ⟨hsuba_ok, hsubt_ok, htl_ok, hrl_ok, htl_le, hrl_le, hdiv⟩ := hrstep
                        step with int_tuple_pair_spec tl.shape rl.shape as ⟨sh_p, ps, hsh_eq, hps, hsh_leaves⟩
                        subst hsh_eq
                        have hroom_s : os.val.length < Usize.max := by
                          have : asv.val.length ≤ Usize.max := by scalar_tac
                          omega
                        step with alloc.vec.Vec.push_spec os (.Tuple ps) hroom_s as ⟨os2, hos2⟩
                        step with int_tuple_pair_spec tl.stride rl.stride as ⟨st_p, pd, hst_eq, hpd, _⟩
                        subst hst_eq
                        have hroom_d : od.val.length < Usize.max := by
                          have : asv.val.length ≤ Usize.max := by scalar_tac
                          omega
                        step with alloc.vec.Vec.push_spec od (.Tuple pd) hroom_d as ⟨od2, hod2⟩
                        step as ⟨i2, hi2⟩
                        have hcong_p : intTupleCongruent (.Tuple ps) (.Tuple pd) = true := by
                          rw [intTupleCongruent_tuple_tuple, hps, hpd, intTupleListCongruent_cons,
                            intTupleListCongruent_cons, intTupleListCongruent_nil, htl_ok.1, hrl_ok.1]; rfl
                        have hcong2 : intTupleListCongruent os2.val od2.val = true := by
                          rw [hos2, hod2, intTupleListCongruent_append _ _ _ _ (by omega),
                            hcong, intTupleListCongruent_singleton, hcong_p]; rfl
                        have hpos2 : ∀ x ∈ intTupleListLeaves os2.val, 0 < x.val := by
                          intro x hx
                          rw [hos2, intTupleListLeaves_append, intTupleListLeaves_singleton, hsh_leaves,
                            List.mem_append, List.mem_append] at hx
                          rcases hx with h1 | h2 | h3
                          · exact hpos_l x h1
                          · exact htl_ok.2 x h2
                          · exact hrl_ok.2 x h3
                        have htk_a1 : asv.val.take i2.val = asv.val.take i.val ++ [asv.val[i.val]!] := by
                          rw [hi2, list_take_succ_eq asv.val hlt]
                        have htk_t1 : tsv.val.take i2.val = tsv.val.take i.val ++ [tsv.val[i.val]!] := by
                          rw [hi2, list_take_succ_eq tsv.val (by omega)]
                        have hpos_a2 : ∀ x ∈ intTupleListLeaves (asv.val.take i2.val), 0 < x.val := by
                          intro x hx
                          rw [htk_a1, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                          rcases hx with h1 | h2
                          · exact hpos_a x h1
                          · exact hsuba_ok.2 x h2
                        have hpos_t2 : ∀ x ∈ intTupleListLeaves (tsv.val.take i2.val), 0 < x.val := by
                          intro x hx
                          rw [htk_t1, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                          rcases hx with h1 | h2
                          · exact hpos_t x h1
                          · exact hsubt_ok.2 x h2
                        have hleaf2 : (intTupleListLeaves os2.val).length ≤
                            192 * i2.val + 128 * (intTupleListLeaves (tsv.val.take i2.val)).length := by
                          rw [hos2, htk_t1, intTupleListLeaves_append, intTupleListLeaves_singleton,
                            intTupleListLeaves_append, intTupleListLeaves_singleton, hsh_leaves,
                            List.length_append, List.length_append, List.length_append, hi2]
                          omega
                        refine ⟨by omega, by rw [hos2, List.length_append]; simp [hosl, hi2],
                          by rw [hod2, List.length_append]; simp [hodl, hi2],
                          hcong2, hpos2, hpos_a2, hpos_t2, hleaf2, fun k hk => ?_,
                          by simp only [Option.isNone_none, ↓reduceIte]; omega⟩
                        by_cases hki : k < i.val
                        · have hos_k : os2.val[k]! = os.val[k]! := by
                            rw [hos2, getElem!_pos _ k (by rw [List.length_append]; omega),
                              List.getElem_append_left (by omega), ← getElem!_pos os.val k (by omega)]
                          have hod_k : od2.val[k]! = od.val[k]! := by
                            rw [hod2, getElem!_pos _ k (by rw [List.length_append]; omega),
                              List.getElem_append_left (by omega), ← getElem!_pos od.val k (by omega)]
                          rw [hos_k, hod_k]
                          exact hall k hki
                        · have hkeq : k = i.val := by omega
                          rw [hkeq]
                          refine ⟨tl, rl, ps, pd, htl_ok, hrl_ok, ?_, ?_, hps, hpd, hdiv⟩
                          · rw [hos2, ← hosl, getElem!_pos _ os.val.length (by simp),
                              List.getElem_append_right le_rfl]; simp
                          · rw [hod2, ← hodl, getElem!_pos _ od.val.length (by simp),
                              List.getElem_append_right le_rfl]; simp
                  · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity],
                      by simp [alloc.vec.Vec.with_capacity],
                      by simp [alloc.vec.Vec.with_capacity, intTupleListCongruent_nil],
                      by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
                      by simp [intTupleListLeaves_nil],
                      by simp [intTupleListLeaves_nil],
                      by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
                      fun k hk => absurd hk (Nat.not_lt_zero _)⟩
                · rintro ⟨os1, od1, err⟩ h
                  cases err with
                  | some e => change ok (core.result.Result.Err e) ⦃ _ ⦄; rw [WP.spec_ok]; exact hbad e
                  | none =>
                    dsimp only at h ⊢
                    obtain ⟨hosl, hodl, hcong, hpos_l, hpos_a, hpos_t, hleaf_le, hall⟩ := h
                    have hself_ok : LayoutOk { shape := .Tuple asv, stride := .Tuple adv } :=
                      ⟨hrc0, by rw [intTupleLeaves_tuple]; exact hpos_a⟩
                    have htiler_ok : LayoutOk { shape := .Tuple tsv, stride := .Tuple tdv } :=
                      ⟨hrc1, by rw [intTupleLeaves_tuple]; exact hpos_t⟩
                    have hfit_o : (intTupleLeaves (.Tuple os1)).length ≤ Usize.max := by
                      rw [intTupleLeaves_tuple]; omega
                    have hcong_o : intTupleCongruent (.Tuple os1) (.Tuple od1) = true := by
                      rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq]
                      exact ⟨by omega, hcong⟩
                    apply WP.spec_mono (layout_new_spec (.Tuple os1) (.Tuple od1) hfit_o)
                    intro r2 hr2
                    cases r2 with
                    | Err e =>
                      cases e with
                      | CongruenceMismatch => rw [hcong_o] at hr2; exact nomatch hr2
                      | ZeroExtent =>
                        obtain ⟨_, x, hx, hx0⟩ := hr2
                        rw [intTupleLeaves_tuple] at hx; have := hpos_l x hx; omega
                      | _ => exact False.elim hr2
                    | Ok res =>
                      obtain ⟨hres_ok, rfl⟩ := hr2
                      exact ⟨hself_ok, htiler_ok, hres_ok, by
                        rw [ite_eq_left hlen_at]
                        exact ⟨adv, tdv, os1, od1, rfl, rfl, hlen_a, hlen_t, rfl, hosl, hodl, hall⟩⟩
              · rw [ite_eq_right heq_len]
                have hne_at : asv.val.length ≠ tsv.val.length := fun h =>
                  heq_len (UScalar.eq_of_val_eq (by simpa [alloc.vec.Vec.len] using h))
                apply WP.spec_mono (hflat_div hrc0 hrc1)
                intro r hr
                cases r with
                | Err e => exact hr
                | Ok res => exact ⟨hr.1, hr.2.1, hr.2.2.1, by simp only [hne_at, ↓reduceIte]; exact hr.2.2.2⟩

/-- Total shape-leaf count across a list of tiler layouts. -/
def layoutListShapeLeaves : List layout.Layout → ℕ
  | [] => 0
  | l :: ls => (intTupleLeaves l.shape).length + layoutListShapeLeaves ls

private theorem layoutListShapeLeaves_append (l₁ l₂ : List layout.Layout) :
    layoutListShapeLeaves (l₁ ++ l₂) = layoutListShapeLeaves l₁ + layoutListShapeLeaves l₂ := by
  induction l₁ with
  | nil => simp [layoutListShapeLeaves]
  | cons x xs ih => simp [layoutListShapeLeaves, ih, Nat.add_assoc]

private theorem layoutListShapeLeaves_le_of_mem {t : layout.Layout} {l : List layout.Layout}
    (ht : t ∈ l) : (intTupleLeaves t.shape).length ≤ layoutListShapeLeaves l := by
  induction l with
  | nil => contradiction
  | cons y ys ih =>
    simp only [layoutListShapeLeaves]
    rcases List.mem_cons.mp ht with rfl | hrest
    · omega
    · have := ih hrest; omega

/-- `Layout::zipped_divide` validates structural congruence upfront (including empty-rank layouts),
partitions each mode `k` by `tilers[k]`, and zips all tile sub-layouts into mode 0 and all rest
sub-layouts into mode 1: `((tile_0, ..., tile_{r-1}), (rest_0, ..., rest_{r-1}))`. Rejects
incongruent `self` or `tilers.len ≠ rank(self)` with `CongruenceMismatch`, and on `Ok res` returns
a valid `LayoutOk` (with `LayoutOk self` and `LayoutOk tilers[k]`) whose mode 0 and mode 1 satisfy
`FlatDivideOk` pointwise on every `k < tilers.len`. -/
theorem layout_zipped_divide_spec (self : layout.Layout) (tilers : Slice layout.Layout)
    (hs_fit : (intTupleLeaves self.shape).length ≤ Usize.max)
    (hroom : 256 * tilers.length + 128 * layoutListShapeLeaves tilers.val + 256 ≤ Usize.max) :
    layout.Layout.zipped_divide self tilers ⦃ r =>
      match r with
      | .Err e =>
          (intTupleCongruent self.shape self.stride = false ∨
           tilers.length ≠ layoutRankNat self) → e = .CongruenceMismatch
      | .Ok res =>
          LayoutOk self ∧ LayoutOk res ∧
          tilers.length = layoutRankNat self ∧
          ∃ ts td rs rd ps pd,
            res = { shape := .Tuple ps, stride := .Tuple pd } ∧
            ps.val = [.Tuple ts, .Tuple rs] ∧ pd.val = [.Tuple td, .Tuple rd] ∧
            ts.val.length = tilers.length ∧ td.val.length = tilers.length ∧
            rs.val.length = tilers.length ∧ rd.val.length = tilers.length ∧
            ∀ k < tilers.length,
              ∃ sub, layoutModeAt self k = some sub ∧ LayoutOk sub ∧
                LayoutOk tilers.val[k]! ∧
                LayoutOk { shape := ts.val[k]!, stride := td.val[k]! } ∧
                LayoutOk { shape := rs.val[k]!, stride := rd.val[k]! } ∧
                FlatDivideOk (layoutFlatModes sub) (layoutFlatModes tilers.val[k]!)
                  (layoutFlatModes { shape := ts.val[k]!, stride := td.val[k]! })
                  (layoutFlatModes { shape := rs.val[k]!, stride := rd.val[k]! }) ⦄ := by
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
          exact intTupleLeaves_le_of_mem_list (by rw [getElem!_pos sv.val idx hcond.2]; exact List.getElem_mem hcond.2)
        · contradiction
  unfold layout.Layout.zipped_divide
  apply WP.spec_bind (layout_check_congruent_spec self)
  intro rc hrc
  cases rc with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok, hrc.1]
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (layout_rank_spec self)
    intro rk hrk
    have hrk_eq : rk.val = layoutRankNat self := by
      cases hsh : self.shape with
      | Leaf _ => rw [hsh] at hrk; simp [layoutRankNat, hsh, hrk]
      | Tuple v => rw [hsh] at hrk; simp [layoutRankNat, hsh, hrk]
    by_cases hne : Slice.len tilers ≠ rk
    · have hbt : (Slice.len tilers != rk) = true := bne_iff_ne.mpr hne
      rw [ite_eq_left hbt, WP.spec_ok]; intro _; rfl
    · have hbf : (Slice.len tilers != rk) = false := bne_eq_false_iff_eq.mpr (not_not.mp hne)
      simp only [hbf, Bool.false_eq_true, ↓reduceIte]
      have hlen_eq : tilers.length = layoutRankNat self := by
        have := congrArg UScalar.val (not_not.mp hne); simpa [Slice.len_val, hrk_eq] using this
      have hbad : ∀ (e : layout.LayoutError),
          (intTupleCongruent self.shape self.stride = false ∨
           tilers.length ≠ layoutRankNat self) → e = .CongruenceMismatch := by
        intro _ h; rcases h with h | h
        · rw [hrc] at h; exact nomatch h
        · exact False.elim (h hlen_eq)
      apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple ×
          alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple × Option layout.LayoutError) =>
        match p.2.2.2.2 with
        | some _ => True
        | none =>
            p.1.val.length = tilers.length ∧ p.2.1.val.length = tilers.length ∧
            p.2.2.1.val.length = tilers.length ∧ p.2.2.2.1.val.length = tilers.length ∧
            intTupleListCongruent p.1.val p.2.1.val = true ∧
            intTupleListCongruent p.2.2.1.val p.2.2.2.1.val = true ∧
            (∀ x ∈ intTupleListLeaves p.1.val, 0 < x.val) ∧
            (∀ x ∈ intTupleListLeaves p.2.2.1.val, 0 < x.val) ∧
            (intTupleListLeaves p.1.val).length + (intTupleListLeaves p.2.2.1.val).length ≤
              192 * tilers.length + 128 * layoutListShapeLeaves tilers.val ∧
            ∀ k < tilers.length,
              ∃ sub, layoutModeAt self k = some sub ∧ LayoutOk sub ∧
                LayoutOk tilers.val[k]! ∧
                LayoutOk { shape := p.1.val[k]!, stride := p.2.1.val[k]! } ∧
                LayoutOk { shape := p.2.2.1.val[k]!, stride := p.2.2.2.1.val[k]! } ∧
                FlatDivideOk (layoutFlatModes sub) (layoutFlatModes tilers.val[k]!)
                  (layoutFlatModes { shape := p.1.val[k]!, stride := p.2.1.val[k]! })
                  (layoutFlatModes { shape := p.2.2.1.val[k]!, stride := p.2.2.2.1.val[k]! }))
      · unfold layout.Layout.zipped_divide_loop
        apply loop.spec_decr_nat
          (fun (st : alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple ×
              alloc.vec.Vec layout.IntTuple × alloc.vec.Vec layout.IntTuple ×
              Option layout.LayoutError × Usize) =>
            tilers.length - st.2.2.2.2.2.val + if st.2.2.2.2.1.isNone then 1 else 0)
          (fun st => st.2.2.2.2.2.val ≤ tilers.length ∧
            match st.2.2.2.2.1 with
            | some _ => True
            | none =>
                st.1.val.length = st.2.2.2.2.2.val ∧ st.2.1.val.length = st.2.2.2.2.2.val ∧
                st.2.2.1.val.length = st.2.2.2.2.2.val ∧ st.2.2.2.1.val.length = st.2.2.2.2.2.val ∧
                intTupleListCongruent st.1.val st.2.1.val = true ∧
                intTupleListCongruent st.2.2.1.val st.2.2.2.1.val = true ∧
                (∀ x ∈ intTupleListLeaves st.1.val, 0 < x.val) ∧
                (∀ x ∈ intTupleListLeaves st.2.2.1.val, 0 < x.val) ∧
                (intTupleListLeaves st.1.val).length + (intTupleListLeaves st.2.2.1.val).length ≤
                  192 * st.2.2.2.2.2.val + 128 * layoutListShapeLeaves (tilers.val.take st.2.2.2.2.2.val) ∧
                ∀ k < st.2.2.2.2.2.val,
                  ∃ sub, layoutModeAt self k = some sub ∧ LayoutOk sub ∧
                    LayoutOk tilers.val[k]! ∧
                    LayoutOk { shape := st.1.val[k]!, stride := st.2.1.val[k]! } ∧
                    LayoutOk { shape := st.2.2.1.val[k]!, stride := st.2.2.2.1.val[k]! } ∧
                    FlatDivideOk (layoutFlatModes sub) (layoutFlatModes tilers.val[k]!)
                      (layoutFlatModes { shape := st.1.val[k]!, stride := st.2.1.val[k]! })
                      (layoutFlatModes { shape := st.2.2.1.val[k]!, stride := st.2.2.2.1.val[k]! }))
        · rintro ⟨ts, td, rs, rd, err, i⟩ ⟨hi, hinv⟩
          dsimp only at hi hinv ⊢
          unfold layout.Layout.zipped_divide_loop.body
          cases err with
          | some _ =>
            simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          | none =>
            obtain ⟨htsl, htdl, hrsl, hrdl, hcong_t, hcong_r, hpos_t, hpos_r, hleaf_le, hall⟩ := hinv
            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
            by_cases hlt : i.val < tilers.length
            swap
            · rw [ite_eq_right (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
              have htl_len : tilers.length = tilers.val.length := rfl
              have hieq : i.val = tilers.val.length := by omega
              have htk : tilers.val.take i.val = tilers.val := by rw [hieq, List.take_length]
              rw [htk] at hleaf_le
              dsimp only
              exact ⟨by omega, by omega, by omega, by omega, hcong_t, hcong_r, hpos_t, hpos_r,
                by rw [← htl_len] at hieq; rwa [← hieq], fun k hk => hall k (by omega)⟩
            rw [ite_eq_left ((lt_len_iff _ _).mpr hlt)]
            step with Slice.index_usize_spec as ⟨t_i, hti⟩
            have hti_eq : tilers.val[i.val]! = t_i := by rw [getElem!_pos tilers.val i.val hlt, hti]
            have hti_mem : t_i ∈ tilers.val := by rw [hti]; exact List.getElem_mem hlt
            have hti_sfit : (intTupleLeaves t_i.shape).length ≤ layoutListShapeLeaves tilers.val :=
              layoutListShapeLeaves_le_of_mem hti_mem
            have hstep_spec : layout.Layout.zipped_divide_step self i t_i ⦃ r =>
              match r with
              | .Err _ => True
              | .Ok (tl, rl) =>
                  ∃ sub, layoutModeAt self i.val = some sub ∧ LayoutOk sub ∧
                    LayoutOk t_i ∧ LayoutOk tl ∧ LayoutOk rl ∧
                    (intTupleLeaves tl.shape).length ≤ 64 * (intTupleLeaves t_i.shape).length + 64 ∧
                    (intTupleLeaves rl.shape).length ≤ 64 * (intTupleLeaves t_i.shape).length + 128 ∧
                    FlatDivideOk (layoutFlatModes sub) (layoutFlatModes t_i)
                      (layoutFlatModes tl) (layoutFlatModes rl) ⦄ := by
              unfold layout.Layout.zipped_divide_step
              apply WP.spec_bind (layout_mode_spec self i hs_fit)
              intro rm hrm
              cases rm with
              | Err _ =>
                simp [core.result.Result.Insts.CoreOpsTry.branch,
                  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
              | Ok sub =>
                obtain ⟨_, hsub_ok, hsub_at⟩ := hrm
                simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
                have hsub_sfit : (intTupleLeaves sub.shape).length ≤ Usize.max :=
                  le_trans (hsub_le_self i.val sub hsub_at) hs_fit
                apply WP.spec_mono (divide_layouts_spec sub t_i hsub_sfit (by omega) (by omega))
                intro rdiv hrdiv
                cases rdiv with
                | Err _ => trivial
                | Ok p =>
                  rcases p with ⟨tl, rl⟩
                  exact ⟨sub, hsub_at, hrdiv⟩
            apply WP.spec_bind hstep_spec
            intro rstep hrstep
            cases rstep with
            | Err _ =>
              simp only [bind_ok]
              step as ⟨i2, hi2⟩
              exact ⟨by omega, by simp; omega⟩
            | Ok p =>
              rcases p with ⟨tl, rl⟩
              obtain ⟨sub, hsub_at, hsub_ok, hti_ok, htl_ok, hrl_ok, htl_le, hrl_le, hdiv⟩ := hrstep
              have hcap_all : tilers.length ≤ Usize.max := by scalar_tac
              step with alloc.vec.Vec.push_spec as ⟨ts2, hts2⟩
              step with alloc.vec.Vec.push_spec as ⟨td2, htd2⟩
              step with alloc.vec.Vec.push_spec as ⟨rs2, hrs2⟩
              step with alloc.vec.Vec.push_spec as ⟨rd2, hrd2⟩
              step as ⟨i2, hi2⟩
              have hcong_t2 : intTupleListCongruent ts2.val td2.val = true := by
                rw [hts2, htd2, intTupleListCongruent_append _ _ _ _ (by omega),
                  hcong_t, intTupleListCongruent_singleton, htl_ok.1]; rfl
              have hcong_r2 : intTupleListCongruent rs2.val rd2.val = true := by
                rw [hrs2, hrd2, intTupleListCongruent_append _ _ _ _ (by omega),
                  hcong_r, intTupleListCongruent_singleton, hrl_ok.1]; rfl
              have hpos_t2 : ∀ x ∈ intTupleListLeaves ts2.val, 0 < x.val := by
                intro x hx
                rw [hts2, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                rcases hx with h1 | h2
                · exact hpos_t x h1
                · exact htl_ok.2 x h2
              have hpos_r2 : ∀ x ∈ intTupleListLeaves rs2.val, 0 < x.val := by
                intro x hx
                rw [hrs2, intTupleListLeaves_append, intTupleListLeaves_singleton, List.mem_append] at hx
                rcases hx with h1 | h2
                · exact hpos_r x h1
                · exact hrl_ok.2 x h2
              have htk_t1 : tilers.val.take i2.val = tilers.val.take i.val ++ [t_i] := by
                rw [hi2, list_take_succ_eq tilers.val hlt, hti_eq]
              have hleaf2 : (intTupleListLeaves ts2.val).length + (intTupleListLeaves rs2.val).length ≤
                  192 * i2.val + 128 * layoutListShapeLeaves (tilers.val.take i2.val) := by
                rw [hts2, hrs2, htk_t1, intTupleListLeaves_append, intTupleListLeaves_singleton,
                  intTupleListLeaves_append, intTupleListLeaves_singleton,
                  layoutListShapeLeaves_append, layoutListShapeLeaves, layoutListShapeLeaves,
                  List.length_append, List.length_append, hi2]
                omega
              refine ⟨by omega,
                by rw [hts2, List.length_append]; simp [htsl, hi2],
                by rw [htd2, List.length_append]; simp [htdl, hi2],
                by rw [hrs2, List.length_append]; simp [hrsl, hi2],
                by rw [hrd2, List.length_append]; simp [hrdl, hi2],
                hcong_t2, hcong_r2, hpos_t2, hpos_r2, hleaf2, fun k hk => ?_,
                by simp only [Option.isNone_none, ↓reduceIte]; omega⟩
              by_cases hki : k < i.val
              · have hts_k : ts2.val[k]! = ts.val[k]! := by
                  rw [hts2, getElem!_pos _ k (by rw [List.length_append]; omega),
                    List.getElem_append_left (by omega), ← getElem!_pos ts.val k (by omega)]
                have htd_k : td2.val[k]! = td.val[k]! := by
                  rw [htd2, getElem!_pos _ k (by rw [List.length_append]; omega),
                    List.getElem_append_left (by omega), ← getElem!_pos td.val k (by omega)]
                have hrs_k : rs2.val[k]! = rs.val[k]! := by
                  rw [hrs2, getElem!_pos _ k (by rw [List.length_append]; omega),
                    List.getElem_append_left (by omega), ← getElem!_pos rs.val k (by omega)]
                have hrd_k : rd2.val[k]! = rd.val[k]! := by
                  rw [hrd2, getElem!_pos _ k (by rw [List.length_append]; omega),
                    List.getElem_append_left (by omega), ← getElem!_pos rd.val k (by omega)]
                rw [hts_k, htd_k, hrs_k, hrd_k]
                exact hall k hki
              · have hkeq : k = i.val := by omega
                have hts_i : ts2.val[i.val]! = tl.shape := by
                  rw [hts2, ← htsl, getElem!_pos _ ts.val.length (by simp), List.getElem_append_right le_rfl]; simp
                have htd_i : td2.val[i.val]! = tl.stride := by
                  rw [htd2, ← htdl, getElem!_pos _ td.val.length (by simp), List.getElem_append_right le_rfl]; simp
                have hrs_i : rs2.val[i.val]! = rl.shape := by
                  rw [hrs2, ← hrsl, getElem!_pos _ rs.val.length (by simp), List.getElem_append_right le_rfl]; simp
                have hrd_i : rd2.val[i.val]! = rl.stride := by
                  rw [hrd2, ← hrdl, getElem!_pos _ rd.val.length (by simp), List.getElem_append_right le_rfl]; simp
                rw [hkeq, hti_eq, hts_i, htd_i, hrs_i, hrd_i]
                exact ⟨sub, hsub_at, hsub_ok, hti_ok, htl_ok, hrl_ok, hdiv⟩
        · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity],
            by simp [alloc.vec.Vec.with_capacity], by simp [alloc.vec.Vec.with_capacity],
            by simp [alloc.vec.Vec.with_capacity],
            by simp [alloc.vec.Vec.with_capacity, intTupleListCongruent_nil],
            by simp [alloc.vec.Vec.with_capacity, intTupleListCongruent_nil],
            by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
            by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil],
            by simp [alloc.vec.Vec.with_capacity, intTupleListLeaves_nil, layoutListShapeLeaves],
            fun k hk => absurd hk (Nat.not_lt_zero _)⟩
      · rintro ⟨ts1, td1, rs1, rd1, err⟩ h
        cases err with
        | some e => change ok (core.result.Result.Err e) ⦃ _ ⦄; rw [WP.spec_ok]; exact hbad e
        | none =>
          dsimp only at h ⊢
          obtain ⟨htsl, htdl, hrsl, hrdl, hcong_t, hcong_r, hpos_t, hpos_r, hleaf_le, hall⟩ := h
          have hself_ok : LayoutOk self := by
            refine ⟨hrc, fun x hx => ?_⟩
            rcases self with ⟨sh, st⟩
            dsimp only at hrc hlen_eq hall hx
            cases sh with
            | Leaf s =>
              cases st with
              | Leaf d =>
                obtain ⟨sub, hsub_at, hsub_ok, _⟩ := hall 0 (by rw [hlen_eq]; simp [layoutRankNat])
                simp [layoutModeAt] at hsub_at; subst hsub_at
                exact hsub_ok.2 x hx
              | Tuple _ => rw [intTupleCongruent_leaf_tuple] at hrc; exact nomatch hrc
            | Tuple sv =>
              cases st with
              | Leaf _ => rw [intTupleCongruent_tuple_leaf] at hrc; exact nomatch hrc
              | Tuple dv =>
                have htd := hrc
                rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq] at htd
                rw [intTupleLeaves_tuple, intTupleListLeaves_mem_iff] at hx
                obtain ⟨t, ht_mem, hxt⟩ := hx
                obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem ht_mem
                have hkd : k < dv.val.length := by omega
                obtain ⟨sub, hsub_at, hsub_ok, _⟩ := hall k (by rw [hlen_eq]; exact hk)
                simp only [layoutModeAt, htd.1, hkd, and_self, ↓reduceIte, Option.some.injEq] at hsub_at
                subst hsub_at
                exact hsub_ok.2 x (by rwa [getElem!_pos sv.val k hk])
          apply WP.spec_bind (int_tuple_pair_spec (.Tuple ts1) (.Tuple rs1))
          rintro sh_p ⟨ps, rfl, hps, hsh_leaves⟩
          apply WP.spec_bind (int_tuple_pair_spec (.Tuple td1) (.Tuple rd1))
          rintro st_p ⟨pd, rfl, hpd, _⟩
          have htl_len : tilers.length = tilers.val.length := rfl
          have hfit_p : (intTupleLeaves (.Tuple ps)).length ≤ Usize.max := by
            rw [hsh_leaves, List.length_append, intTupleLeaves_tuple, intTupleLeaves_tuple]; omega
          have hcong_p : intTupleCongruent (.Tuple ps) (.Tuple pd) = true := by
            have ht_c : intTupleCongruent (.Tuple ts1) (.Tuple td1) = true := by
              rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq]; exact ⟨by omega, hcong_t⟩
            have hr_c : intTupleCongruent (.Tuple rs1) (.Tuple rd1) = true := by
              rw [intTupleCongruent_tuple_tuple, Bool.and_eq_true, beq_iff_eq]; exact ⟨by omega, hcong_r⟩
            rw [intTupleCongruent_tuple_tuple, hps, hpd, intTupleListCongruent_cons,
              intTupleListCongruent_cons, intTupleListCongruent_nil, ht_c, hr_c]; rfl
          apply WP.spec_mono (layout_new_spec (.Tuple ps) (.Tuple pd) hfit_p)
          intro r2 hr2
          cases r2 with
          | Err e =>
            cases e with
            | CongruenceMismatch => rw [hcong_p] at hr2; exact nomatch hr2
            | ZeroExtent =>
              obtain ⟨_, x, hx, hx0⟩ := hr2
              rw [hsh_leaves, List.mem_append, intTupleLeaves_tuple, intTupleLeaves_tuple] at hx
              rcases hx with h1 | h2
              · have := hpos_t x h1; omega
              · have := hpos_r x h2; omega
            | _ => exact False.elim hr2
          | Ok res =>
            obtain ⟨hres_ok, rfl⟩ := hr2
            exact ⟨hself_ok, hres_ok, hlen_eq, ts1, td1, rs1, rd1, ps, pd, rfl, hps, hpd,
              htsl, htdl, hrsl, hrdl, hall⟩

end Rime.Cute
