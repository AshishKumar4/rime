import RimeCute.Funs
import Rime.Canon.Slices

/-!
# Flat CuTe layout algebra and mesh axis projection (`rime_cute::layout`)

Unbounded Lean 4 proofs over the Aeneas-extracted core layout operations in `rime_cute::layout`:
- `mode_new_spec` & `mode_span_spec`: positive extent and exact `(shape - 1) * stride` span.
- `flat_layout_new_spec`: rejects zero extents and produces a non-empty valid `FlatLayout`.
- `flat_layout_size_spec` & `flat_layout_cosize_spec`: exact product of shapes and exact
  `1 + ∑ (shape_i - 1) * stride_i` codomain bound.
- `flat_layout_eval_coords_spec` & `flat_layout_crd2idx_spec`: exact coordinate evaluation and
  the fundamental CuTe containment bound: every in-bounds coordinate tuple or flat index `< size`
  maps strictly below `cosize`.
- `flat_layout_compact_col_major_spec` & `flat_layout_compact_row_major_spec`: valid positive-extent
  compact layouts with exact prefix/suffix strides.
- `axis_projection_project_spec`: panic-free bounded rank projection (`project(rank) < codomain_size`).
-/

open Aeneas Aeneas.Std Result rime_cute Rime.Canon

namespace Rime.Cute

instance : Inhabited layout.Mode := ⟨⟨0#u64, 0#u64⟩⟩
instance : Inhabited layout.ProjectionAxis := ⟨⟨0#u64, 0#u64, 0#u64⟩⟩

theorem vlt_len_iff {α : Type} (i : Std.Usize) (v : alloc.vec.Vec α) :
    i < alloc.vec.Vec.len v ↔ i.val < v.length := by
  rw [UScalar.lt_equiv, alloc.vec.Vec.len_val]

theorem lt_len_iff {α : Type} (i : Std.Usize) (s : Slice α) :
    i < Slice.len s ↔ i.val < s.length := by
  rw [UScalar.lt_equiv, Slice.len_val]

/-- A `Mode` with positive extent. -/
def ModeOk (m : layout.Mode) : Prop :=
  0 < m.shape.val

/-- Every mode in a `FlatLayout` has positive extent. -/
def FlatLayoutOk (l : layout.FlatLayout) : Prop :=
  ∀ m ∈ l.modes.val, ModeOk m

/-- Product of mode shapes (`size` in `ℕ`). -/
def modeListSize (ms : List layout.Mode) : ℕ :=
  ms.foldl (fun acc m => acc * m.shape.val) 1

/-- Sum of mode spans `∑ (shape_i - 1) * stride_i` in `ℕ`. -/
def modeListSpanSum (ms : List layout.Mode) : ℕ :=
  ms.foldl (fun acc m => acc + (m.shape.val - 1) * m.stride.val) 0

/-- Codomain extent `1 + ∑ (shape_i - 1) * stride_i` in `ℕ`. -/
def modeListCosize (ms : List layout.Mode) : ℕ :=
  1 + modeListSpanSum ms

/-- Exact dot product `∑ coords[j] * modes[j].stride` over the first `n` modes. -/
def evalCoordsPrefix (ms : List layout.Mode) (cs : List U64) : ℕ → ℕ
  | 0 => 0
  | n + 1 => evalCoordsPrefix ms cs n + (cs[n]!).val * (ms[n]!).stride.val

/-- Exact colexicographical `crd2idx` sum over the first `n` modes of `ms`. -/
def crd2idxPrefix (ms : List layout.Mode) (idx : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      let rem := idx / modeListSize (ms.take n)
      let coord := if n + 1 = ms.length then rem else rem % (ms[n]!).shape.val
      crd2idxPrefix ms idx n + coord * (ms[n]!).stride.val

private theorem u64_checked_sub_some {a b r : U64} (h : U64.checked_sub a b = some r) :
    b.val ≤ a.val ∧ r.val = a.val - b.val := by
  have hs := U64.checked_sub_bv_spec a b
  rw [h] at hs
  exact ⟨by omega, hs.2.1⟩

private theorem u64_checked_sub_none {a b : U64} (h : U64.checked_sub a b = none) :
    a.val < b.val := by
  have hs := U64.checked_sub_bv_spec a b
  rw [h] at hs
  omega

theorem u64_checked_mul_some {a b r : U64} (h : U64.checked_mul a b = some r) :
    r.val = a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  exact hs.2.1

theorem u64_checked_mul_none {a b : U64} (h : U64.checked_mul a b = none) :
    U64.max < a.val * b.val := by
  have hs := U64.checked_mul_bv_spec a b
  rw [h] at hs
  omega

private theorem u64_checked_add_some {a b r : U64} (h : U64.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

private theorem u64_checked_add_none {a b : U64} (h : U64.checked_add a b = none) :
    U64.max < a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  omega

theorem modeListSize_cons (m : layout.Mode) (ms : List layout.Mode) :
    modeListSize (m :: ms) = m.shape.val * modeListSize ms := by
  have hfold : ∀ (xs : List layout.Mode) (a : ℕ),
      xs.foldl (fun acc x => acc * x.shape.val) a = a * xs.foldl (fun acc x => acc * x.shape.val) 1 := by
    intro xs
    induction xs with
    | nil => intro a; simp
    | cons x xs ih =>
      intro a
      simp only [List.foldl_cons, Nat.one_mul]
      rw [ih (a * x.shape.val), ih x.shape.val, Nat.mul_assoc]
  unfold modeListSize
  simp only [List.foldl_cons, Nat.one_mul]
  exact hfold ms m.shape.val

theorem modeListSize_append_list (l₁ l₂ : List layout.Mode) :
    modeListSize (l₁ ++ l₂) = modeListSize l₁ * modeListSize l₂ := by
  induction l₁ with
  | nil => simp [modeListSize]
  | cons m xs ih =>
    rw [List.cons_append, modeListSize_cons, modeListSize_cons, ih, Nat.mul_assoc]

theorem modeListSize_append (ms : List layout.Mode) (m : layout.Mode) :
    modeListSize (ms ++ [m]) = modeListSize ms * m.shape.val := by
  rw [modeListSize_append_list, modeListSize_cons]
  simp [modeListSize]

theorem modeListSize_pos_of_ok (ms : List layout.Mode) (hok : ∀ m ∈ ms, ModeOk m) :
    0 < modeListSize ms := by
  induction ms with
  | nil => simp [modeListSize]
  | cons m xs ih =>
    rw [modeListSize_cons]
    exact Nat.mul_pos (hok m (List.mem_cons_self ..)) (ih fun x hx => hok x (List.mem_cons_of_mem m hx))

theorem modeListSpanSum_append (ms : List layout.Mode) (m : layout.Mode) :
    modeListSpanSum (ms ++ [m]) = modeListSpanSum ms + (m.shape.val - 1) * m.stride.val := by
  simp [modeListSpanSum, List.foldl_append]

theorem modeListSize_take_succ (ms : List layout.Mode) {i : ℕ} (hi : i < ms.length) :
    modeListSize (ms.take (i + 1)) = modeListSize (ms.take i) * (ms[i]!).shape.val := by
  rw [List.take_succ_eq_append_getElem hi, modeListSize_append, getElem!_pos ms i hi]

theorem modeListSpanSum_take_succ (ms : List layout.Mode) {i : ℕ} (hi : i < ms.length) :
    modeListSpanSum (ms.take (i + 1)) =
      modeListSpanSum (ms.take i) + ((ms[i]!).shape.val - 1) * (ms[i]!).stride.val := by
  rw [List.take_succ_eq_append_getElem hi, modeListSpanSum_append, getElem!_pos ms i hi]

@[step]
theorem mode_new_spec (shape stride : U64) :
    layout.Mode.new shape stride ⦃ r =>
      match r with
      | .Err e => shape.val = 0 ∧ e = .ZeroExtent
      | .Ok m => ModeOk m ∧ m.shape = shape ∧ m.stride = stride ⦄ := by
  unfold layout.Mode.new
  by_cases hz : shape = 0#u64
  · simp [hz, WP.spec_ok]
  · have hpos : 0 < shape.val := by scalar_tac
    simp only [hz, ↓reduceIte, ModeOk]
    rw [WP.spec_ok]
    exact ⟨hpos, rfl, rfl⟩

@[step]
theorem mode_span_spec (m : layout.Mode) :
    layout.Mode.span m ⦃ r =>
      match r with
      | none => m.shape.val = 0 ∨ U64.max < (m.shape.val - 1) * m.stride.val
      | some s => ModeOk m ∧ s.val = (m.shape.val - 1) * m.stride.val ⦄ := by
  unfold layout.Mode.span
  simp only [lift, bind_ok]
  cases hsub : U64.checked_sub m.shape 1#u64 with
  | none =>
    simp only [WP.spec_ok]
    left
    have hlt := u64_checked_sub_none hsub
    have : (1#u64).val = 1 := rfl
    omega
  | some last =>
    obtain ⟨hge, hlast⟩ := u64_checked_sub_some hsub
    have h1 : (1#u64).val = 1 := rfl
    rw [h1] at hge hlast
    simp only [WP.spec_ok]
    cases hmul : U64.checked_mul last m.stride with
    | none =>
      right
      have hgt := u64_checked_mul_none hmul
      rwa [hlast] at hgt
    | some s =>
      exact ⟨by unfold ModeOk; omega, by rw [u64_checked_mul_some hmul, hlast]⟩

theorem flat_layout_new_spec (modes : alloc.vec.Vec layout.Mode) :
    layout.FlatLayout.new modes ⦃ r =>
      match r with
      | .Err e => e = .ZeroExtent ∧ ∃ m ∈ modes.val, m.shape.val = 0
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ⦄ := by
  have hml : modes.length = modes.val.length := rfl
  unfold layout.FlatLayout.new
  apply WP.spec_bind (Pₘ := fun (i : Std.Usize) =>
    i.val ≤ modes.length ∧ (∀ j < i.val, ModeOk (modes.val[j]!)) ∧
      (i.val < modes.length → (modes.val[i.val]!).shape.val = 0))
  · unfold layout.FlatLayout.new_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => modes.length - i.val)
      (fun (i : Std.Usize) => i.val ≤ modes.length ∧ ∀ j < i.val, ModeOk (modes.val[j]!))
    · rintro i ⟨hi, hall⟩
      unfold layout.FlatLayout.new_loop.body
      by_cases hlt : i.val < modes.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        by_cases hnz : m.shape ≠ 0#u64
        · have hpos : 0 < m.shape.val := by scalar_tac
          rw [if_pos' (by simp [bne_iff_ne, ne_eq, hnz])]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          rcases Nat.lt_or_ge j i.val with h | h
          · exact hall j h
          · rw [show j = i.val by omega, hmv]; exact hpos
        · push Not at hnz
          rw [if_neg' (by simp [hnz]), WP.spec_ok]
          refine ⟨hi, hall, fun _ => by rw [hmv, hnz]; rfl⟩
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨hi, hall, fun h => absurd h hlt⟩
    · exact ⟨Nat.zero_le _, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
  · rintro i ⟨hi, hall, hzero⟩
    by_cases hne : i ≠ alloc.vec.Vec.len modes
    · have hlt : i.val < modes.length := by
        have : i.val ≠ modes.length := by
          intro heq
          apply hne
          apply UScalar.eq_of_val_eq
          simpa [alloc.vec.Vec.len_val] using heq
        omega
      rw [if_pos' (by simp [bne_iff_ne, ne_eq, hne]), WP.spec_ok]
      refine ⟨rfl, modes.val[i.val]!, ?_, hzero hlt⟩
      rw [getElem!_pos modes.val i.val (by omega)]
      exact List.getElem_mem (by omega)
    · push Not at hne
      have heq : i.val = modes.length := by
        have := congrArg UScalar.val hne
        rwa [alloc.vec.Vec.len_val] at this
      rw [if_neg' (by simp [hne])]
      step with alloc.vec.Vec.is_empty.spec as ⟨empty, hempty⟩
      by_cases hemp : empty = true
      · simp only [hemp, ↓reduceIte]
        have hlen0 : modes.val.length = 0 := by
          have : modes.val = [] := by simpa [hemp] using hempty
          simp [this]
        have hroom : modes.val.length < Usize.max := by rw [hlen0]; scalar_tac
        step with alloc.vec.Vec.push_spec as ⟨modes1, hmodes1⟩
        simp only [FlatLayoutOk]
        refine ⟨fun m hm => ?_, ?_⟩
        · rw [hmodes1] at hm
          have hnil : modes.val = [] := List.eq_nil_of_length_eq_zero hlen0
          rw [hnil, List.nil_append, List.mem_singleton] at hm
          subst hm
          unfold ModeOk
          decide
        · show 0 < modes1.val.length
          rw [hmodes1, List.length_append]
          simp
      · have hpos_len : 0 < modes.val.length := by
          have hne_nil : modes.val ≠ [] := by
            intro hnil
            have : empty = true := by simpa [hnil] using hempty
            exact hemp this
          exact List.length_pos_of_ne_nil hne_nil
        simp only [hemp, Bool.false_eq_true, ↓reduceIte, WP.spec_ok, FlatLayoutOk]
        refine ⟨fun m hm => ?_, hpos_len⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hall j (by omega)
        rwa [getElem!_pos modes.val j hj] at this

theorem flat_layout_size_spec (self : layout.FlatLayout) :
    layout.FlatLayout.size self ⦃ r =>
      match r with
      | .Err e => e = .Overflow
      | .Ok s => s.val = modeListSize self.modes.val ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.size
  apply WP.spec_bind (Pₘ := fun (p : U64 × Bool) =>
    p.2 = true → p.1.val = modeListSize self.modes.val)
  · unfold layout.FlatLayout.size_loop
    apply loop.spec_decr_nat
      (fun (st : Std.Usize × U64 × Bool) => self.modes.length - st.1.val + if st.2.2 then 1 else 0)
      (fun st => st.1.val ≤ self.modes.length ∧
        (st.2.2 = true → st.2.1.val = modeListSize (self.modes.val.take st.1.val)))
    · rintro ⟨i, sz, valid⟩ ⟨hi, hsz⟩
      dsimp only at hi hsz ⊢
      unfold layout.FlatLayout.size_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro hv
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        rw [hsz hv, htake]
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases valid
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        intro h; exact nomatch h
      simp only [↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
      have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
      simp only [lift, bind_ok]
      cases hmul : U64.checked_mul sz m.shape with
      | none =>
        simp only [bind_ok]
        step as ⟨i1, hi1⟩
        refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
      | some prod =>
        simp only [bind_ok]
        step as ⟨i1, hi1⟩
        refine ⟨by omega, fun _ => ?_, by simp; omega⟩
        rw [hi1, modeListSize_take_succ self.modes.val (by omega), hmv, u64_checked_mul_some hmul,
          hsz rfl]
    · exact ⟨Nat.zero_le _, fun _ => rfl⟩
  · rintro ⟨sz, valid⟩ h
    rcases valid with _ | _
    · simp
    · simpa using h rfl

theorem flat_layout_cosize_spec (self : layout.FlatLayout) :
    layout.FlatLayout.cosize self ⦃ r =>
      match r with
      | .Err e => e = .Overflow
      | .Ok c => FlatLayoutOk self ∧ c.val = modeListCosize self.modes.val ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.cosize
  apply WP.spec_bind (Pₘ := fun (p : U64 × Bool) =>
    p.2 = true → FlatLayoutOk self ∧ p.1.val = modeListCosize self.modes.val)
  · unfold layout.FlatLayout.cosize_loop
    apply loop.spec_decr_nat
      (fun (st : Std.Usize × U64 × Bool) => self.modes.length - st.1.val + if st.2.2 then 1 else 0)
      (fun st => st.1.val ≤ self.modes.length ∧
        (st.2.2 = true → (∀ j < st.1.val, ModeOk (self.modes.val[j]!)) ∧
          st.2.1.val = 1 + modeListSpanSum (self.modes.val.take st.1.val)))
    · rintro ⟨i, sz, valid⟩ ⟨hi, hsz⟩
      dsimp only at hi hsz ⊢
      unfold layout.FlatLayout.cosize_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro hv
        obtain ⟨hok, hval⟩ := hsz hv
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, by unfold modeListCosize; rw [hval, htake]⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok j (by omega)
        rwa [getElem!_pos self.modes.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases valid
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        intro h; exact nomatch h
      simp only [↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
      have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
      step with mode_span_spec m as ⟨ospan, hospan⟩
      cases ospan with
      | none =>
        simp only [bind_ok]
        step as ⟨i1, hi1⟩
        refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
      | some span =>
        simp only [bind_ok]
        obtain ⟨hmok, hspan⟩ := hospan
        cases hadd : U64.checked_add sz span with
        | none =>
          simp only [bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
        | some next =>
          simp only [bind_ok]
          step as ⟨i1, hi1⟩
          obtain ⟨hok, hval⟩ := hsz rfl
          refine ⟨by omega, fun _ => ⟨fun j hj => ?_, ?_⟩, by simp; omega⟩
          · rcases Nat.lt_or_ge j i.val with h | h
            · exact hok j h
            · rw [show j = i.val by omega, hmv]; exact hmok
          · rw [hi1, modeListSpanSum_take_succ self.modes.val (by omega), hmv,
              u64_checked_add_some hadd, hval, hspan]
            omega
    · exact ⟨Nat.zero_le _, fun _ => ⟨fun j hj => absurd hj (Nat.not_lt_zero _), rfl⟩⟩
  · rintro ⟨sz, valid⟩ h
    rcases valid with _ | _
    · simp
    · simpa using h rfl

@[step]
theorem add_offset_spec (at_ coord stride : U64) :
    layout.FlatLayout.add_offset at_ coord stride ⦃ o =>
      match o with
      | none => U64.max < at_.val + coord.val * stride.val
      | some next => next.val = at_.val + coord.val * stride.val ⦄ := by
  unfold layout.FlatLayout.add_offset
  simp only [lift, bind_ok]
  cases hm : U64.checked_mul coord stride with
  | none =>
    simp only [WP.spec_ok]
    have := u64_checked_mul_none hm
    omega
  | some delta =>
    simp only [WP.spec_ok]
    cases ha : U64.checked_add at_ delta with
    | none =>
      have h1 := u64_checked_add_none ha
      have h2 := u64_checked_mul_some hm
      omega
    | some next =>
      dsimp only
      rw [u64_checked_add_some ha, u64_checked_mul_some hm]

theorem modeListSize_take_pos (ms : List layout.Mode) (n : ℕ)
    (h : ∀ j < n, j < ms.length → ModeOk (ms[j]!)) : 0 < modeListSize (ms.take n) :=
  modeListSize_pos_of_ok (ms.take n) (fun m hm => by
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
    have hjn : j < n := by rw [List.length_take] at hj; omega
    have hjl : j < ms.length := by rw [List.length_take] at hj; omega
    rw [List.getElem_take, ← getElem!_pos ms j hjl]
    exact h j hjn hjl)

/-- Every accepted `eval_coords` evaluates `∑ coords[i] * stride_i` exactly and stays strictly
below `modeListCosize`. -/
theorem flat_layout_eval_coords_spec (self : layout.FlatLayout) (coords : Slice U64) :
    layout.FlatLayout.eval_coords self coords ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok off =>
          coords.length = self.modes.length ∧ FlatLayoutOk self ∧
            (∀ i < self.modes.length, (coords.val[i]!).val < (self.modes.val[i]!).shape.val) ∧
            off.val = evalCoordsPrefix self.modes.val coords.val self.modes.length ∧
            off.val < modeListCosize self.modes.val ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  have hcl : coords.length = coords.val.length := rfl
  unfold layout.FlatLayout.eval_coords
  by_cases hne : Slice.len coords ≠ alloc.vec.Vec.len self.modes
  · rw [if_pos' (by simp [bne_iff_ne, ne_eq, hne]), WP.spec_ok]; trivial
  push Not at hne
  have hlen : coords.length = self.modes.length := by
    have := congrArg UScalar.val hne
    rwa [Slice.len_val, alloc.vec.Vec.len_val] at this
  rw [if_neg' (by simp [hne])]
  unfold layout.FlatLayout.offset
  apply WP.spec_bind (Pₘ := fun (p : U64 × Option layout.LayoutError) =>
    p.2 = none →
      FlatLayoutOk self ∧
        (∀ i < self.modes.length, (coords.val[i]!).val < (self.modes.val[i]!).shape.val) ∧
        p.1.val = evalCoordsPrefix self.modes.val coords.val self.modes.length ∧
        p.1.val < modeListCosize self.modes.val)
  · unfold layout.FlatLayout.offset_loop
    apply loop.spec_decr_nat
      (fun (st : U64 × Option (Slice U64) × U64 × Std.Usize × Option layout.LayoutError) =>
        self.modes.length - st.2.2.2.1.val + if st.2.2.2.2.isNone then 1 else 0)
      (fun st => st.2.1 = some coords ∧ st.2.2.2.1.val ≤ self.modes.length ∧
        (st.2.2.2.2 = none →
          (∀ j < st.2.2.2.1.val, ModeOk (self.modes.val[j]!) ∧
            (coords.val[j]!).val < (self.modes.val[j]!).shape.val) ∧
          st.2.2.1.val = evalCoordsPrefix self.modes.val coords.val st.2.2.2.1.val ∧
          st.2.2.1.val ≤ modeListSpanSum (self.modes.val.take st.2.2.2.1.val)))
    · rintro ⟨idx, cs, at_, i, err⟩ ⟨hcs, hi, hinv⟩
      dsimp only at hcs hi hinv ⊢
      subst hcs
      unfold layout.FlatLayout.offset_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro herr
        obtain ⟨hok, hval, hle⟩ := hinv herr
        have hieq : i.val = self.modes.length := by omega
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, fun j hj => (hok j (by omega)).2, by rw [hval, hieq], ?_⟩
        · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
          have := (hok j (by omega)).1
          rwa [getElem!_pos self.modes.val j hj] at this
        · dsimp only
          unfold modeListCosize
          rw [htake] at hle
          omega
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        intro h; exact nomatch h
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        by_cases hmz : m.shape = 0#u64
        · simp only [hmz, ite_true, bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
        · have hmpos : 0 < m.shape.val := by scalar_tac
          simp only [hmz, ite_false]
          step with Slice.index_usize_spec as ⟨coord, hcoord⟩
          have hcv : coords.val[i.val]! = coord := by rw [getElem!_pos _ _ (by omega), hcoord]
          simp only [Option.isSome_some, ite_true]
          by_cases hoob : coord ≥ m.shape
          · simp only [hoob, ite_true, bind_ok]
            step as ⟨i1, hi1⟩
            refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
          · have hclt : coord.val < m.shape.val := by scalar_tac
            simp only [hoob, ite_false]
            step with add_offset_spec at_ coord m.stride as ⟨onext, honext⟩
            cases onext with
            | none =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
            | some next =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              obtain ⟨hok, hval, hle⟩ := hinv rfl
              refine ⟨by omega, fun _ => ⟨fun j hj => ?_, ?_, ?_⟩, by simp; omega⟩
              · rcases Nat.lt_or_ge j i.val with h | h
                · exact hok j h
                · rw [show j = i.val by omega, hmv, hcv]; exact ⟨hmpos, hclt⟩
              · rw [hi1, evalCoordsPrefix, honext, hval, hmv, hcv]
              · rw [hi1, modeListSpanSum_take_succ self.modes.val (by omega), hmv, honext]
                have hmul_le : coord.val * m.stride.val ≤ (m.shape.val - 1) * m.stride.val :=
                  Nat.mul_le_mul_right m.stride.val (by omega)
                omega
    · exact ⟨rfl, Nat.zero_le _, fun _ => ⟨fun j hj => absurd hj (Nat.not_lt_zero _), rfl, le_rfl⟩⟩
  · rintro ⟨at_, err⟩ h
    rcases err with _ | _
    · simpa using And.intro hlen (h rfl)
    · simp

/-- Every accepted `crd2idx` evaluates the colexicographical layout formula exactly, and every
in-bounds flat index `idx < size(self)` maps strictly below `cosize(self)`. -/
theorem flat_layout_crd2idx_spec (self : layout.FlatLayout) (idx : U64) :
    layout.FlatLayout.crd2idx self idx ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok off =>
          FlatLayoutOk self ∧
            off.val = crd2idxPrefix self.modes.val idx.val self.modes.length ∧
            (idx.val < modeListSize self.modes.val → off.val < modeListCosize self.modes.val) ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.crd2idx layout.FlatLayout.offset
  apply WP.spec_bind (Pₘ := fun (p : U64 × Option layout.LayoutError) =>
    p.2 = none →
      FlatLayoutOk self ∧
        p.1.val = crd2idxPrefix self.modes.val idx.val self.modes.length ∧
        (idx.val < modeListSize self.modes.val → p.1.val < modeListCosize self.modes.val))
  · unfold layout.FlatLayout.offset_loop
    apply loop.spec_decr_nat
      (fun (st : U64 × Option (Slice U64) × U64 × Std.Usize × Option layout.LayoutError) =>
        self.modes.length - st.2.2.2.1.val + if st.2.2.2.2.isNone then 1 else 0)
      (fun st => st.2.1 = none ∧ st.2.2.2.1.val ≤ self.modes.length ∧
        (st.2.2.2.2 = none →
          (∀ j < st.2.2.2.1.val, ModeOk (self.modes.val[j]!)) ∧
          (st.2.2.2.1.val < self.modes.length →
            st.1.val = idx.val / modeListSize (self.modes.val.take st.2.2.2.1.val)) ∧
          st.2.2.1.val = crd2idxPrefix self.modes.val idx.val st.2.2.2.1.val ∧
          (idx.val < modeListSize self.modes.val →
            st.2.2.1.val ≤ modeListSpanSum (self.modes.val.take st.2.2.2.1.val))))
    · rintro ⟨cur, cs, at_, i, err⟩ ⟨hcs, hi, hinv⟩
      dsimp only at hcs hi hinv ⊢
      subst hcs
      unfold layout.FlatLayout.offset_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro herr
        obtain ⟨hok, _, hval, hle⟩ := hinv herr
        have hieq : i.val = self.modes.length := by omega
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, by rw [hval, hieq], fun hidx => ?_⟩
        · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
          have := hok j (by omega)
          rwa [getElem!_pos self.modes.val j hj] at this
        · dsimp only
          unfold modeListCosize
          have := hle hidx
          rw [htake] at this
          omega
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        intro h; exact nomatch h
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        by_cases hmz : m.shape = 0#u64
        · simp only [hmz, ite_true, bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
        · have hmpos : 0 < m.shape.val := by scalar_tac
          simp only [hmz, ite_false]
          obtain ⟨hok, hcur_eq, hval, hle⟩ := hinv rfl
          have hcur : cur.val = idx.val / modeListSize (self.modes.val.take i.val) := hcur_eq hlt
          step as ⟨ip1, hip1⟩
          by_cases hlast : ip1 = alloc.vec.Vec.len self.modes
          · have hlast_eq : i.val + 1 = self.modes.val.length := by
              have := congrArg UScalar.val hlast
              rw [hip1, alloc.vec.Vec.len_val] at this
              exact this
            simp only [hlast, ite_true, bind_ok, Option.isSome_none,
              Bool.false_eq_true, ite_false]
            step with add_offset_spec at_ cur m.stride as ⟨onext, honext⟩
            cases onext with
            | none =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
            | some next =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun _ => ⟨fun j hj => ?_, fun hlt1 => by omega, ?_, fun hidx => ?_⟩,
                by simp; omega⟩
              · rcases Nat.lt_or_ge j i.val with h | h
                · exact hok j h
                · rw [show j = i.val by omega, hmv]; exact hmpos
              · rw [hi1, crd2idxPrefix]
                simp only [hlast_eq, ↓reduceIte, hmv, honext, hval, hcur]
              · rw [hi1, modeListSpanSum_take_succ self.modes.val (by omega), hmv, honext]
                have htake_all : self.modes.val.take (i.val + 1) = self.modes.val :=
                  List.take_of_length_le (by omega)
                have hsz_eq : modeListSize self.modes.val =
                    modeListSize (self.modes.val.take i.val) * m.shape.val :=
                  calc modeListSize self.modes.val
                    _ = modeListSize (self.modes.val.take (i.val + 1)) := by rw [htake_all]
                    _ = modeListSize (self.modes.val.take i.val) * m.shape.val := by
                        rw [modeListSize_take_succ self.modes.val (by omega), hmv]
                have hpos_pre : 0 < modeListSize (self.modes.val.take i.val) :=
                  modeListSize_take_pos self.modes.val i.val (fun j hj _ => hok j hj)
                have hcur_lt : cur.val < m.shape.val := by
                  rw [hcur]
                  exact Nat.div_lt_of_lt_mul (by rwa [← hsz_eq])
                have hmul_le : cur.val * m.stride.val ≤ (m.shape.val - 1) * m.stride.val :=
                  Nat.mul_le_mul_right m.stride.val (by omega)
                have := hle hidx
                omega
          · have hlast_ne : i.val + 1 ≠ self.modes.val.length := by
              intro heq
              apply hlast
              apply UScalar.eq_of_val_eq
              rw [hip1, alloc.vec.Vec.len_val]
              exact heq
            simp only [hlast, ite_false]
            apply WP.spec_bind (Pₘ := fun (pr : U64 × U64) =>
              pr.1.val = cur.val / m.shape.val ∧ pr.2.val = cur.val % m.shape.val)
            · apply WP.spec_bind (U64.rem_spec cur (by omega))
              intro digit hdigit
              apply WP.spec_bind (U64.div_spec cur (by omega))
              intro idx3 hidx3
              rw [WP.spec_ok]
              exact ⟨hidx3, hdigit⟩
            rintro ⟨idx3, digit⟩ ⟨hidx3, hdigit⟩
            dsimp at hidx3 hdigit ⊢
            step with add_offset_spec at_ digit m.stride as ⟨onext, honext⟩
            cases onext with
            | none =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
            | some next =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun _ => ⟨fun j hj => ?_, fun _ => ?_, ?_, fun hidx => ?_⟩,
                by simp; omega⟩
              · rcases Nat.lt_or_ge j i.val with h | h
                · exact hok j h
                · rw [show j = i.val by omega, hmv]; exact hmpos
              · rw [hi1, modeListSize_take_succ self.modes.val (by omega), hmv, hidx3, hcur,
                  Nat.div_div_eq_div_mul]
              · rw [hi1, crd2idxPrefix]
                simp only [hlast_ne, ↓reduceIte, hmv, honext, hval, hdigit, hcur]
              · rw [hi1, modeListSpanSum_take_succ self.modes.val (by omega), hmv, honext]
                have hd_lt : digit.val < m.shape.val := by rw [hdigit]; exact Nat.mod_lt _ hmpos
                have hmul_le : digit.val * m.stride.val ≤ (m.shape.val - 1) * m.stride.val :=
                  Nat.mul_le_mul_right m.stride.val (by omega)
                have := hle hidx
                omega
    · exact ⟨rfl, Nat.zero_le _, fun _ =>
        ⟨fun j hj => absurd hj (Nat.not_lt_zero _), fun _ => by simp [modeListSize], rfl,
          fun _ => le_rfl⟩⟩
  · rintro ⟨at_, err⟩ h
    rcases err with _ | _
    · simpa using h rfl
    · simp

/-- Running product of the first `k` shape entries in col-major (`row_major = false`) or
row-major (`row_major = true`, from the innermost dimension) order. -/
def compactStrideNat (shapes : List U64) (row_major : Bool) : ℕ → ℕ
  | 0 => 1
  | k + 1 =>
      let at_ := if row_major then shapes.length - 1 - k else k
      compactStrideNat shapes row_major k * (shapes[at_]!).val

/-- Exact col-major compact strides: `stride_j = ∏_{t < j} shape_t` gives `cosize = size`
and makes `crd2idx` the identity map on `[0, size)`. -/
theorem col_major_cosize_eq_size (ms : List layout.Mode)
    (hok : ∀ j < ms.length, ModeOk (ms[j]!))
    (hstr : ∀ j < ms.length, (ms[j]!).stride.val = modeListSize (ms.take j)) :
    modeListCosize ms = modeListSize ms := by
  have hprefix : ∀ n ≤ ms.length, 1 + modeListSpanSum (ms.take n) = modeListSize (ms.take n) := by
    intro n hn
    induction n with
    | zero => rfl
    | succ k ih =>
      have hk : k < ms.length := by omega
      rw [modeListSpanSum_take_succ ms hk, modeListSize_take_succ ms hk, hstr k hk]
      have hpos : 0 < (ms[k]!).shape.val := hok k hk
      have hih := ih (by omega)
      have hmul : modeListSize (ms.take k) * (ms[k]!).shape.val =
          modeListSize (ms.take k) + ((ms[k]!).shape.val - 1) * modeListSize (ms.take k) := by
        have h1 : (ms[k]!).shape.val = 1 + ((ms[k]!).shape.val - 1) := by omega
        calc modeListSize (ms.take k) * (ms[k]!).shape.val
          _ = modeListSize (ms.take k) * (1 + ((ms[k]!).shape.val - 1)) := by rw [← h1]
          _ = modeListSize (ms.take k) + ((ms[k]!).shape.val - 1) * modeListSize (ms.take k) := by ring
      omega
  unfold modeListCosize
  have := hprefix ms.length le_rfl
  rwa [List.take_length] at this

/-- On a compact column-major layout, `crd2idx` maps every `idx < size` to itself (`crd2idx = id`),
hence bijects `[0, size)` onto `[0, size)`. -/
theorem col_major_crd2idx_eq_self (ms : List layout.Mode) (idx : ℕ)
    (hok : ∀ j < ms.length, ModeOk (ms[j]!))
    (hstr : ∀ j < ms.length, (ms[j]!).stride.val = modeListSize (ms.take j))
    (hidx : idx < modeListSize ms) :
    crd2idxPrefix ms idx ms.length = idx := by
  have hpre : ∀ n ≤ ms.length, crd2idxPrefix ms idx n = idx % modeListSize (ms.take n) := by
    intro n hn
    induction n with
    | zero => simp [crd2idxPrefix, modeListSize, Nat.mod_one]
    | succ k ih =>
      have hk : k < ms.length := by omega
      unfold crd2idxPrefix
      rw [ih (by omega), hstr k hk, modeListSize_take_succ ms hk]
      set p := modeListSize (ms.take k)
      set s := (ms[k]!).shape.val
      have hp : 0 < p := modeListSize_take_pos ms k (fun j hj _ => hok j (by omega))
      have hs : 0 < s := hok k hk
      by_cases hlast : k + 1 = ms.length
      · simp only [hlast, ↓reduceIte]
        have htake : ms.take (k + 1) = ms := List.take_of_length_le (by omega)
        have hps : p * s = modeListSize ms := by
          rw [← htake, modeListSize_take_succ ms hk]
        have hlt : idx < p * s := by rwa [hps]
        rw [Nat.mod_eq_of_lt hlt, Nat.mul_comm (idx / p) p, Nat.add_comm, Nat.div_add_mod]
      · simp only [hlast, ↓reduceIte]
        have hdm : idx % (p * s) = idx % p + p * ((idx / p) % s) := by
          have h1 := Nat.div_add_mod idx (p * s)
          have h2 := Nat.div_add_mod idx p
          have h3 := Nat.div_add_mod (idx / p) s
          have h4 : idx / (p * s) = (idx / p) / s := (Nat.div_div_eq_div_mul idx p s).symm
          have h5 : idx % p + p * ((idx / p) % s) < p * s := by
            have hmp : idx % p < p := Nat.mod_lt idx hp
            have hms : (idx / p) % s < s := Nat.mod_lt (idx / p) hs
            have : (idx / p) % s + 1 ≤ s := hms
            have : p * ((idx / p) % s + 1) ≤ p * s := Nat.mul_le_mul_left p this
            have : p * ((idx / p) % s + 1) = p * ((idx / p) % s) + p := Nat.mul_succ _ _
            omega
          have h6 : p * s * (idx / (p * s)) + (idx % p + p * ((idx / p) % s)) = idx := by
            calc p * s * (idx / (p * s)) + (idx % p + p * ((idx / p) % s))
              _ = p * (s * ((idx / p) / s) + (idx / p) % s) + idx % p := by rw [h4]; ring
              _ = p * (idx / p) + idx % p := by rw [h3]
              _ = idx := h2
          have h7 : (p * s * (idx / (p * s)) + (idx % p + p * ((idx / p) % s))) % (p * s) =
              (idx % p + p * ((idx / p) % s)) % (p * s) := by
            rw [Nat.mul_add_mod]
          rw [h6, Nat.mod_eq_of_lt h5] at h7
          exact h7
        rw [hdm, Nat.mul_comm ((idx / p) % s) p]
  have := hpre ms.length le_rfl
  rw [List.take_length, Nat.mod_eq_of_lt hidx] at this
  exact this

private theorem modeListSize_reverse (ms : List layout.Mode) :
    modeListSize ms.reverse = modeListSize ms := by
  unfold modeListSize
  induction ms with
  | nil => rfl
  | cons m tl ih =>
    have hfold : ∀ (xs : List layout.Mode) (a : ℕ),
        xs.foldl (fun acc x => acc * x.shape.val) a = a * xs.foldl (fun acc x => acc * x.shape.val) 1 := by
      intro xs
      induction xs with
      | nil => intro a; simp
      | cons x xs ihx =>
        intro a
        simp only [List.foldl_cons, Nat.one_mul]
        rw [ihx (a * x.shape.val), ihx x.shape.val, Nat.mul_assoc]
    rw [List.reverse_cons, List.foldl_append, List.foldl_cons, List.foldl_nil,
      List.foldl_cons, Nat.one_mul, hfold tl m.shape.val, ih, Nat.mul_comm]

private theorem modeListSpanSum_reverse (ms : List layout.Mode) :
    modeListSpanSum ms.reverse = modeListSpanSum ms := by
  unfold modeListSpanSum
  induction ms with
  | nil => rfl
  | cons m tl ih =>
    have hfold : ∀ (xs : List layout.Mode) (a : ℕ),
        xs.foldl (fun acc x => acc + (x.shape.val - 1) * x.stride.val) a =
          a + xs.foldl (fun acc x => acc + (x.shape.val - 1) * x.stride.val) 0 := by
      intro xs
      induction xs with
      | nil => intro a; simp
      | cons x xs ihx =>
        intro a
        simp only [List.foldl_cons, Nat.zero_add]
        rw [ihx (a + (x.shape.val - 1) * x.stride.val), ihx ((x.shape.val - 1) * x.stride.val),
          Nat.add_assoc]
    rw [List.reverse_cons, List.foldl_append, List.foldl_cons, List.foldl_nil,
      List.foldl_cons, Nat.zero_add, hfold tl _, ih, Nat.add_comm]

/-- On a compact row-major layout (`stride_{n-1-k} = ∏_{t < k} shape_{n-1-t}`), `cosize = size`. -/
theorem row_major_cosize_eq_size (ms : List layout.Mode)
    (hok : ∀ j < ms.length, ModeOk (ms[j]!))
    (hstr : ∀ k < ms.length,
      (ms[ms.length - 1 - k]!).stride.val =
        (ms.reverse.take k).foldl (fun acc m => acc * m.shape.val) 1) :
    modeListCosize ms = modeListSize ms := by
  have hrev_len : ms.reverse.length = ms.length := List.length_reverse
  have hrev_get : ∀ k < ms.length, ms.reverse[k]! = ms[ms.length - 1 - k]! := by
    intro k hk
    rw [getElem!_pos ms.reverse k (by omega), List.getElem_reverse,
      getElem!_pos ms (ms.length - 1 - k) (by omega)]
  have hcol := col_major_cosize_eq_size ms.reverse
    (fun j hj => by rw [hrev_get j (by omega)]; exact hok _ (by omega))
    (fun j hj => by rw [hrev_get j (by omega)]; exact hstr j (by omega))
  unfold modeListCosize at hcol ⊢
  rw [modeListSpanSum_reverse, modeListSize_reverse] at hcol
  exact hcol

private theorem compact_spec (shapes : Slice U64) (row_major : Bool) :
    layout.FlatLayout.compact shapes row_major ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          modeListCosize l.modes.val = modeListSize l.modes.val ∧
          (shapes.length = 0 → l.modes.val = [{ shape := 1#u64, stride := 0#u64 }]) ∧
          (0 < shapes.length → l.modes.length = shapes.length ∧
            ∀ k < shapes.length,
              let at_ := if row_major then shapes.length - 1 - k else k
              (l.modes.val[at_]!).shape = shapes.val[at_]! ∧
              (l.modes.val[at_]!).stride.val = compactStrideNat shapes.val row_major k) ⦄ := by
  have hsl : shapes.length = shapes.val.length := rfl
  unfold layout.FlatLayout.compact
  step with core.slice.Slice.is_empty_spec as ⟨empty, hempty⟩
  by_cases hemp : empty = true
  · simp only [hemp, ↓reduceIte]
    have h0 : shapes.val.length = 0 := by simpa [hempty] using hemp
    unfold layout.FlatLayout.new layout.FlatLayout.new_loop
    have hnotlt : ¬ (0#usize < alloc.vec.Vec.len (alloc.vec.Vec.new layout.Mode)) := by
      intro hlt
      have := (vlt_len_iff _ _).mp hlt
      simp at this
    rw [loop.eq_1]
    unfold layout.FlatLayout.new_loop.body
    simp only [hnotlt, ↓reduceIte, bind_ok]
    have hlen0 : (alloc.vec.Vec.new layout.Mode).len = 0#usize := by scalar_tac
    simp only [hlen0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    step with alloc.vec.Vec.is_empty.spec as ⟨e0, he0⟩
    have he0t : e0 = true := by simpa using he0
    simp only [he0t, ↓reduceIte]
    have hroom : (alloc.vec.Vec.new layout.Mode).val.length < Usize.max := by
      simp; scalar_tac
    step with alloc.vec.Vec.push_spec as ⟨m1, hm1⟩
    have hm1v : m1.val = [{ shape := 1#u64, stride := 0#u64 }] := by simpa using hm1
    refine ⟨fun m hm => ?_, by show 0 < m1.val.length; rw [hm1v]; simp, ?_, fun _ => hm1v, fun h => by omega⟩
    · rw [hm1v, List.mem_singleton] at hm; subst hm; unfold ModeOk; decide
    · rw [hm1v]; decide
  · have hpos : 0 < shapes.length := by
      have : shapes.val.length ≠ 0 := fun h0 => hemp (by simpa [hempty] using h0)
      omega
    simp only [hemp, Bool.false_eq_true, ↓reduceIte]
    refine WP.spec_bind
      (alloc.vec.from_elem_global_spec layout.Mode.Insts.CoreCloneClone
        ({ shape := 1#u64, stride := 0#u64 } : layout.Mode) (Slice.len shapes) rfl) ?_
    rintro modes0 ⟨_, hlen0⟩
    rw [Slice.len_val] at hlen0
    apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
      p.2 = none → p.1.length = shapes.length ∧
        ∀ k < shapes.length,
          let at_ := if row_major then shapes.length - 1 - k else k
          ModeOk (p.1.val[at_]!) ∧ (p.1.val[at_]!).shape = shapes.val[at_]! ∧
            (p.1.val[at_]!).stride.val = compactStrideNat shapes.val row_major k)
    · unfold layout.FlatLayout.compact_loop
      apply loop.spec_decr_nat
        (fun (st : alloc.vec.Vec layout.Mode × Std.Usize × U64 × Option layout.LayoutError) =>
          shapes.length - st.2.1.val + if st.2.2.2.isNone then 1 else 0)
        (fun st => st.1.length = shapes.length ∧ st.2.1.val ≤ shapes.length ∧
          (st.2.2.2 = none → 0 < st.2.2.1.val ∧
            st.2.2.1.val = compactStrideNat shapes.val row_major st.2.1.val ∧
            ∀ k < st.2.1.val,
              let at_ := if row_major then shapes.length - 1 - k else k
              ModeOk (st.1.val[at_]!) ∧ (st.1.val[at_]!).shape = shapes.val[at_]! ∧
                (st.1.val[at_]!).stride.val = compactStrideNat shapes.val row_major k))
      · rintro ⟨ms, i, st, err⟩ ⟨hmsl, hi, hinv⟩
        dsimp only at hmsl hi hinv ⊢
        unfold layout.FlatLayout.compact_loop.body
        by_cases hlt : i.val < shapes.length
        swap
        · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
          intro herr
          obtain ⟨_, _, hall⟩ := hinv herr
          exact ⟨hmsl, fun k hk => hall k (by omega)⟩
        rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        cases err with
        | some e =>
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
            WP.spec_ok]
          intro h; exact nomatch h
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          apply WP.spec_bind (Pₘ := fun (at_ : Std.Usize) =>
            at_.val = (if row_major then shapes.length - 1 - i.val else i.val) ∧ at_.val < shapes.length)
          · cases row_major
            · simp only [Bool.false_eq_true, ↓reduceIte]
              rw [WP.spec_ok]
              exact ⟨rfl, hlt⟩
            · simp only [↓reduceIte]
              step as ⟨i3, hi3⟩
              step as ⟨i4, hi4⟩
              rw [Slice.len_val] at hi3
              exact ⟨by omega, by omega⟩
          · rintro at_ ⟨hat_eq, hat_lt⟩
            step with Slice.index_usize_spec as ⟨sh, hsh⟩
            have hshv : shapes.val[at_.val]! = sh := by rw [getElem!_pos _ _ (by omega), hsh]
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
            simp only [lift, bind_ok]
            cases hmul : U64.checked_mul st sh with
            | none =>
              dsimp only
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by rw [hback]; simp [hmsl], by omega, fun h => (nomatch h), by simp; omega⟩
            | some next =>
              dsimp only
              split
              · simp only [bind_ok]
                step as ⟨i1, hi1⟩
                refine ⟨by rw [hback]; simp [hmsl], by omega, fun h => (nomatch h), by simp; omega⟩
              · next hne =>
                have hnz : next ≠ 0#u64 := fun heq => hne heq
                have hnext_pos : 0 < next.val := by scalar_tac
                have hsh_pos : 0 < sh.val := by
                  have hprod := u64_checked_mul_some hmul
                  by_contra h0
                  have : sh.val = 0 := by omega
                  rw [this, Nat.mul_zero] at hprod
                  omega
                simp only [bind_ok]
                step as ⟨i1, hi1⟩
                obtain ⟨_, hst_eq, hall⟩ := hinv rfl
                have hlen_set : (back { shape := sh, stride := st }).length = shapes.length := by
                  rw [hback]; simp [hmsl]
                have hnext_eq : next.val = compactStrideNat shapes.val row_major i1.val := by
                  rw [hi1, compactStrideNat, u64_checked_mul_some hmul, hst_eq]
                  have hsh' : (shapes.val[if row_major = true then shapes.val.length - 1 - i.val else i.val]!) = sh := by
                    rw [← hsl, ← hat_eq, hshv]
                  rw [hsh']
                refine ⟨hlen_set, by omega, fun _ => ⟨hnext_pos, hnext_eq, fun k hk => ?_⟩, by simp; omega⟩
                rw [hback, alloc.vec.Vec.set_val_eq]
                change let idx_k := if row_major then shapes.length - 1 - k else k
                  ModeOk ((ms.val.set at_.val { shape := sh, stride := st })[idx_k]!) ∧
                    ((ms.val.set at_.val { shape := sh, stride := st })[idx_k]!).shape =
                      shapes.val[idx_k]! ∧
                    ((ms.val.set at_.val { shape := sh, stride := st })[idx_k]!).stride.val =
                      compactStrideNat shapes.val row_major k
                dsimp only
                set idx_k := if row_major then shapes.length - 1 - k else k
                have hmsv : ms.length = ms.val.length := rfl
                have hidx_lt : idx_k < ms.val.length := by
                  have : idx_k < shapes.length := by
                    cases row_major <;> simp [idx_k] <;> omega
                  omega
                rw [getElem!_pos _ _ (by rw [List.length_set]; exact hidx_lt), List.getElem_set]
                by_cases hkeq : at_.val = idx_k
                · have hki : k = i.val := by
                    cases row_major <;> simp [idx_k] at hkeq hat_eq <;> omega
                  simp only [hkeq, ↓reduceIte, ModeOk]
                  exact ⟨hsh_pos, by rw [← hkeq, hshv], by rw [hki, hst_eq]⟩
                · simp only [hkeq, ↓reduceIte]
                  have hklt : k < i.val := by
                    by_contra hge
                    have hki : k = i.val := by omega
                    apply hkeq
                    simp [idx_k, hat_eq, hki]
                  have hprev := hall k hklt
                  simpa [idx_k, getElem!_pos ms.val idx_k hidx_lt] using hprev
      · exact ⟨hlen0, Nat.zero_le _, fun _ => ⟨by dsimp; decide, rfl, fun k hk => absurd hk (Nat.not_lt_zero _)⟩⟩
    · rintro ⟨ms, err⟩ h
      rcases err with _ | _
      · obtain ⟨hlen, hall⟩ := h rfl
        dsimp only at hlen hall
        have hmsv : ms.length = ms.val.length := rfl
        have hok_j : ∀ j < ms.val.length, ModeOk (ms.val[j]!) := by
          intro j hj
          cases row_major
          · simpa using (hall j (by omega)).1
          · have hk : shapes.length - 1 - j < shapes.length := by omega
            have heq : shapes.length - 1 - (shapes.length - 1 - j) = j := by omega
            simpa [heq] using (hall (shapes.length - 1 - j) hk).1
        have hok : FlatLayoutOk { modes := ms } := by
          intro m hm
          obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
          dsimp only at hj
          have := hok_j j hj
          rwa [getElem!_pos ms.val j hj] at this
        have hcos : modeListCosize ms.val = modeListSize ms.val := by
          cases row_major
          · apply col_major_cosize_eq_size ms.val hok_j
            intro j hj
            have hst_j : (ms.val[j]!).stride.val = compactStrideNat shapes.val false j := by
              simpa using (hall j (by omega)).2.2
            rw [hst_j]
            clear hst_j
            induction j with
            | zero => rfl
            | succ t iht =>
              rw [compactStrideNat, modeListSize_take_succ ms.val (by omega), iht (by omega)]
              have hsh_t : (ms.val[t]!).shape = shapes.val[t]! := by
                simpa using (hall t (by omega)).2.1
              simp only [Bool.false_eq_true, ↓reduceIte]
              rw [hsh_t]
          · apply row_major_cosize_eq_size ms.val hok_j
            intro k hk
            have hst_k : (ms.val[ms.val.length - 1 - k]!).stride.val =
                compactStrideNat shapes.val true k := by
              have := (hall k (by omega)).2.2
              simpa [hlen, hmsv] using this
            rw [hst_k]
            clear hst_k
            induction k with
            | zero => rfl
            | succ t iht =>
              have ht : t < ms.val.length := by omega
              rw [compactStrideNat, List.take_succ_eq_append_getElem (by rw [List.length_reverse]; exact ht),
                List.foldl_append, List.foldl_cons, List.foldl_nil, iht ht, List.getElem_reverse]
              have hsh_t : (ms.val[ms.val.length - 1 - t]!).shape = shapes.val[shapes.length - 1 - t]! := by
                have := (hall t (by omega)).2.1
                simpa [hlen, hmsv] using this
              have hget : ms.val[ms.val.length - 1 - t] = ms.val[ms.val.length - 1 - t]! :=
                (getElem!_pos ms.val (ms.val.length - 1 - t) (by omega)).symm
              rw [hget, hsh_t]
              simp
        simpa using And.intro hok (And.intro (show 0 < ms.length by omega)
          (And.intro hcos (And.intro (fun (h0 : shapes.length = 0) => absurd h0 (by omega))
            (fun (_ : 0 < shapes.length) =>
              And.intro hlen (fun k hk => And.intro (hall k hk).2.1 (hall k hk).2.2)))))
      · simp

/-- Accepted compact column-major layout has exact prefix-product strides, `cosize = size`,
and bijective identity `crd2idx` on `[0, size)`. -/
theorem flat_layout_compact_col_major_spec (shapes : Slice U64) :
    layout.FlatLayout.compact_col_major shapes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          modeListCosize l.modes.val = modeListSize l.modes.val ∧
          (∀ idx < modeListSize l.modes.val, crd2idxPrefix l.modes.val idx l.modes.length = idx) ∧
          (0 < shapes.length → l.modes.length = shapes.length ∧
            ∀ j < shapes.length, (l.modes.val[j]!).shape = shapes.val[j]! ∧
              (l.modes.val[j]!).stride.val = compactStrideNat shapes.val false j) ⦄ := by
  apply WP.spec_mono (compact_spec shapes false)
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok l =>
    obtain ⟨hok, hpos, hcos, hempty, hdet⟩ := hr
    have hok_j : ∀ j < l.modes.val.length, ModeOk (l.modes.val[j]!) := fun j hj =>
      hok (l.modes.val[j]!) (by rw [getElem!_pos l.modes.val j hj]; exact List.getElem_mem hj)
    refine ⟨hok, hpos, hcos, fun idx hidx => ?_, fun hp => ?_⟩
    · by_cases hs0 : shapes.length = 0
      · have hmv := hempty hs0
        have hlen1 : l.modes.length = 1 := by show l.modes.val.length = 1; rw [hmv]; rfl
        have hsz1 : modeListSize l.modes.val = 1 := by rw [hmv]; decide
        have hi0 : idx = 0 := by omega
        rw [hi0, hlen1, hmv]
        decide
      · obtain ⟨hlen, hks⟩ := hdet (by omega)
        have hlml : l.modes.length = l.modes.val.length := rfl
        apply col_major_crd2idx_eq_self l.modes.val idx hok_j _ hidx
        intro j hj
        have hst_j : (l.modes.val[j]!).stride.val = compactStrideNat shapes.val false j := by
          simpa using (hks j (by omega)).2
        rw [hst_j]
        clear hst_j
        induction j with
        | zero => rfl
        | succ t iht =>
          rw [compactStrideNat, modeListSize_take_succ l.modes.val (by omega), iht (by omega)]
          have hsh_t : (l.modes.val[t]!).shape = shapes.val[t]! := by
            simpa using (hks t (by omega)).1
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [hsh_t]
    · obtain ⟨hlen, hks⟩ := hdet hp
      exact ⟨hlen, fun j hj => by simpa using hks j hj⟩

/-- Accepted compact row-major layout has exact reverse-prefix-product strides and `cosize = size`. -/
theorem flat_layout_compact_row_major_spec (shapes : Slice U64) :
    layout.FlatLayout.compact_row_major shapes ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          modeListCosize l.modes.val = modeListSize l.modes.val ∧
          (0 < shapes.length → l.modes.length = shapes.length ∧
            ∀ k < shapes.length,
              (l.modes.val[shapes.length - 1 - k]!).shape = shapes.val[shapes.length - 1 - k]! ∧
              (l.modes.val[shapes.length - 1 - k]!).stride.val = compactStrideNat shapes.val true k) ⦄ := by
  apply WP.spec_mono (compact_spec shapes true)
  intro r hr
  cases r with
  | Err _ => trivial
  | Ok l =>
    obtain ⟨hok, hpos, hcos, _, hdet⟩ := hr
    exact ⟨hok, hpos, hcos, fun hp => by
      obtain ⟨hlen, hks⟩ := hdet hp
      exact ⟨hlen, fun k hk => by simpa using hks k hk⟩⟩

/-- Exact sum of projected coordinates over the first `n` axes of `axes`. -/
def projectPrefix (axes : List layout.ProjectionAxis) (rank : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      let a := axes[n]!
      projectPrefix axes rank n + ((rank / a.src_stride.val) % a.shape.val) * a.dst_stride.val

/-- Maximum possible projected coordinate across `axes`. -/
def projectSpanSum (axes : List layout.ProjectionAxis) : ℕ :=
  axes.foldl (fun acc a => acc + (a.shape.val - 1) * a.dst_stride.val) 0

private theorem projectSpanSum_take_succ (axes : List layout.ProjectionAxis) {i : ℕ}
    (hi : i < axes.length) :
    projectSpanSum (axes.take (i + 1)) =
      projectSpanSum (axes.take i) + ((axes[i]!).shape.val - 1) * (axes[i]!).dst_stride.val := by
  unfold projectSpanSum
  rw [List.take_succ_eq_append_getElem hi, List.foldl_append, getElem!_pos axes i hi]
  rfl

private theorem projectSpanSum_take_le (axes : List layout.ProjectionAxis) :
    ∀ {n : ℕ}, n ≤ axes.length → projectSpanSum (axes.take n) ≤ projectSpanSum axes := by
  intro n hn
  have hsplit : axes = axes.take n ++ axes.drop n := (List.take_append_drop n axes).symm
  have hfold : ∀ (ys : List layout.ProjectionAxis) (acc : ℕ),
      acc ≤ ys.foldl (fun a x => a + (x.shape.val - 1) * x.dst_stride.val) acc := by
    intro ys
    induction ys with
    | nil => intro acc; exact le_rfl
    | cons y ys ih =>
      intro acc
      simp only [List.foldl_cons]
      exact le_trans (Nat.le_add_right acc _) (ih _)
  conv_rhs => rw [hsplit]
  unfold projectSpanSum
  rw [List.foldl_append]
  exact hfold (axes.drop n) _

/-- Invariant of a valid `AxisProjection` whose image fits strictly below `codomain_size ≤ U64.max`. -/
def AxisProjectionOk (p : layout.AxisProjection) : Prop :=
  (∀ a ∈ p.axes.val, 0 < a.src_stride.val ∧ 0 < a.shape.val) ∧
    projectSpanSum p.axes.val < p.codomain_size.val ∧
    p.codomain_size.val ≤ U64.max

/-- `AxisProjection.project` never panics on any valid projection and maps every rank strictly
below `codomain_size`. -/
theorem axis_projection_project_spec (p : layout.AxisProjection) (rank : U64)
    (hp : AxisProjectionOk p) :
    layout.AxisProjection.project p rank ⦃ out =>
      out.val = projectPrefix p.axes.val rank.val p.axes.length ∧
        out.val < p.codomain_size.val ⦄ := by
  obtain ⟨haxes, hspan, hmax⟩ := hp
  have hal : p.axes.length = p.axes.val.length := rfl
  unfold layout.AxisProjection.project layout.AxisProjection.project_loop
  apply loop.spec_decr_nat
    (fun (st : U64 × Std.Usize) => p.axes.length - st.2.val)
    (fun st => st.2.val ≤ p.axes.length ∧
      st.1.val = projectPrefix p.axes.val rank.val st.2.val ∧
      st.1.val ≤ projectSpanSum (p.axes.val.take st.2.val))
  · rintro ⟨out, i⟩ ⟨hi, hout, hle⟩
    dsimp only at hi hout hle ⊢
    unfold layout.AxisProjection.project_loop.body
    by_cases hlt : i.val < p.axes.length
    swap
    · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hieq : i.val = p.axes.length := by omega
      have htake : p.axes.val.take i.val = p.axes.val := List.take_of_length_le (by omega)
      rw [htake] at hle
      exact ⟨by rw [hout, hieq], by omega⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨a, ha⟩
    have hav : p.axes.val[i.val]! = a := by rw [getElem!_pos _ _ (by omega), ha]
    have ha_mem : a ∈ p.axes.val := by rw [← hav, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega)
    obtain ⟨hsrc_pos, hsh_pos⟩ := haxes a ha_mem
    apply WP.spec_bind (U64.div_spec rank (by omega))
    intro q hq
    apply WP.spec_bind (U64.rem_spec q (by omega))
    intro coord hcoord
    have hcoord_lt : coord.val < a.shape.val := by rw [hcoord]; exact Nat.mod_lt _ hsh_pos
    have hstep_le : coord.val * a.dst_stride.val ≤ (a.shape.val - 1) * a.dst_stride.val :=
      Nat.mul_le_mul_right a.dst_stride.val (by omega)
    have hspan_next : projectSpanSum (p.axes.val.take (i.val + 1)) ≤ projectSpanSum p.axes.val :=
      projectSpanSum_take_le p.axes.val (by omega)
    have hspan_succ := projectSpanSum_take_succ p.axes.val (by omega)
    rw [hav] at hspan_succ
    have hmul_fit : coord.val * a.dst_stride.val ≤ U64.max := by omega
    step as ⟨i3, hi3⟩
    have hadd_fit : out.val + i3.val ≤ U64.max := by omega
    step as ⟨out1, hout1⟩
    step as ⟨i1, hi1⟩
    refine ⟨by omega, ?_, ?_, by omega⟩
    · rw [hi1, projectPrefix, hout1, hi3, hout, hcoord, hq, hav]
    · rw [hi1, projectSpanSum_take_succ p.axes.val (by omega), hav, hout1, hi3]
      omega
  · exact ⟨Nat.zero_le _, rfl, le_rfl⟩

end Rime.Cute
