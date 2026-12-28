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

theorem u64_val_le_max (x : U64) : x.val ≤ U64.max := by
  scalar_tac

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

theorem u64_checked_add_some {a b r : U64} (h : U64.checked_add a b = some r) :
    r.val = a.val + b.val := by
  have hs := U64.checked_add_bv_spec a b
  rw [h] at hs
  exact hs.2.1

theorem u64_checked_add_none {a b : U64} (h : U64.checked_add a b = none) :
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
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          l.modes.val = if modes.val.isEmpty then [{ shape := 1#u64, stride := 0#u64 }] else modes.val ⦄ := by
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
        have hnil : modes.val = [] := List.eq_nil_of_length_eq_zero hlen0
        refine ⟨fun m hm => ?_, ?_, ?_⟩
        · rw [hmodes1, hnil, List.nil_append, List.mem_singleton] at hm
          subst hm
          unfold ModeOk
          decide
        · show 0 < modes1.val.length
          rw [hmodes1, List.length_append]
          simp
        · rw [hmodes1, hnil]; rfl
      · have hpos_len : 0 < modes.val.length := by
          have hne_nil : modes.val ≠ [] := by
            intro hnil
            have : empty = true := by simpa [hnil] using hempty
            exact hemp this
          exact List.length_pos_of_ne_nil hne_nil
        simp only [hemp, Bool.false_eq_true, ↓reduceIte, WP.spec_ok, FlatLayoutOk]
        refine ⟨fun m hm => ?_, hpos_len, ?_⟩
        · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
          have := hall j (by omega)
          rwa [getElem!_pos modes.val j hj] at this
        · have hne : modes.val.isEmpty = false := List.isEmpty_eq_false_iff.mpr (List.ne_nil_of_length_pos hpos_len)
          rw [hne]; rfl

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

private theorem modeListSpanSum_take_le (ms : List layout.Mode) :
    ∀ k, modeListSpanSum (ms.take k) ≤ modeListSpanSum ms := by
  intro k
  by_cases hle : k ≤ ms.length
  · have haux : ∀ n, n ≤ ms.length → modeListSpanSum (ms.take n) ≤ modeListSpanSum ms := by
      intro n hn
      have hrem : ∀ d, n + d ≤ ms.length → modeListSpanSum (ms.take n) ≤ modeListSpanSum (ms.take (n + d)) := by
        intro d
        induction d with
        | zero => intro _; exact le_rfl
        | succ d ih =>
          intro hsum
          have hstep := modeListSpanSum_take_succ ms (i := n + d) (by omega)
          have hprev := ih (by omega)
          rw [show n + (d + 1) = (n + d) + 1 by omega, hstep]
          omega
      have h := hrem (ms.length - n) (by omega)
      rw [show n + (ms.length - n) = ms.length by omega, List.take_length] at h
      exact h
    exact haux k hle
  · rw [List.take_of_length_le (by omega)]

theorem flat_layout_cosize_spec (self : layout.FlatLayout) :
    layout.FlatLayout.cosize self ⦃ r =>
      match r with
      | .Err e => e = .Overflow ∧ (FlatLayoutOk self → U64.max < modeListCosize self.modes.val)
      | .Ok c => FlatLayoutOk self ∧ c.val = modeListCosize self.modes.val ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.cosize
  apply WP.spec_bind (Pₘ := fun (p : U64 × Bool) =>
    (p.2 = false → FlatLayoutOk self → U64.max < modeListCosize self.modes.val) ∧
    (p.2 = true → FlatLayoutOk self ∧ p.1.val = modeListCosize self.modes.val))
  · unfold layout.FlatLayout.cosize_loop
    apply loop.spec_decr_nat
      (fun (st : Std.Usize × U64 × Bool) => self.modes.length - st.1.val + if st.2.2 then 1 else 0)
      (fun st => st.1.val ≤ self.modes.length ∧
        (st.2.2 = false → FlatLayoutOk self → U64.max < modeListCosize self.modes.val) ∧
        (st.2.2 = true → (∀ j < st.1.val, ModeOk (self.modes.val[j]!)) ∧
          st.2.1.val = 1 + modeListSpanSum (self.modes.val.take st.1.val)))
    · rintro ⟨i, sz, valid⟩ ⟨hi, hbad, hsz⟩
      dsimp only at hi hbad hsz ⊢
      unfold layout.FlatLayout.cosize_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        refine ⟨hbad, fun hv => ?_⟩
        obtain ⟨hok, hval⟩ := hsz hv
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, by unfold modeListCosize; rw [hval, htake]⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok j (by omega)
        rwa [getElem!_pos self.modes.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases valid
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨fun _ => hbad rfl, fun h => nomatch h⟩
      simp only [↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
      have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
      step with mode_span_spec m as ⟨ospan, hospan⟩
      cases ospan with
      | none =>
        simp only [bind_ok]
        step as ⟨i1, hi1⟩
        refine ⟨by omega, fun _ hfl => ?_, fun h => (nomatch h), by simp; omega⟩
        have hm_pos : 0 < m.shape.val := hfl m (by rw [hm]; exact List.getElem_mem (by omega))
        rcases hospan with h0 | hov
        · omega
        · have hstep := modeListSpanSum_take_succ self.modes.val (i := i.val) (by omega)
          have hle_all := modeListSpanSum_take_le self.modes.val (i.val + 1)
          rw [hmv] at hstep
          unfold modeListCosize
          omega
      | some span =>
        simp only [bind_ok]
        obtain ⟨hmok, hspan⟩ := hospan
        cases hadd : U64.checked_add sz span with
        | none =>
          simp only [bind_ok]
          step as ⟨i1, hi1⟩
          obtain ⟨_, hval⟩ := hsz rfl
          have hov := u64_checked_add_none hadd
          have hstep := modeListSpanSum_take_succ self.modes.val (i := i.val) (by omega)
          have hle_all := modeListSpanSum_take_le self.modes.val (i.val + 1)
          rw [hmv] at hstep
          refine ⟨by omega, fun _ _ => ?_, fun h => (nomatch h), by simp; omega⟩
          unfold modeListCosize
          omega
        | some next =>
          simp only [bind_ok]
          step as ⟨i1, hi1⟩
          obtain ⟨hok, hval⟩ := hsz rfl
          refine ⟨by omega, fun h => (nomatch h), fun _ => ⟨fun j hj => ?_, ?_⟩, by simp; omega⟩
          · rcases Nat.lt_or_ge j i.val with h | h
            · exact hok j h
            · rw [show j = i.val by omega, hmv]; exact hmok
          · rw [hi1, modeListSpanSum_take_succ self.modes.val (by omega), hmv,
              u64_checked_add_some hadd, hval, hspan]
            omega
    · exact ⟨Nat.zero_le _, fun h => (nomatch h), fun _ => ⟨fun j hj => absurd hj (Nat.not_lt_zero _), rfl⟩⟩
  · rintro ⟨sz, valid⟩ ⟨hbad, hok⟩
    rcases valid with _ | _
    · simpa [WP.spec_ok] using hbad rfl
    · simpa using hok rfl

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

private theorem crd2idxPrefix_mono (ms : List layout.Mode) (idx : ℕ) :
    ∀ {k n : ℕ}, k ≤ n → crd2idxPrefix ms idx k ≤ crd2idxPrefix ms idx n := by
  intro k n hkn
  induction n with
  | zero =>
    have hk : k = 0 := by omega
    subst hk; exact le_rfl
  | succ m ih =>
    rcases Nat.lt_or_eq_of_le hkn with hlt | rfl
    · have h1 := ih (by omega)
      dsimp only [crd2idxPrefix]
      omega
    · exact le_rfl

/-- Every accepted `crd2idx` evaluates the colexicographical layout formula exactly, and every
in-bounds flat index `idx < size(self)` maps strictly below `cosize(self)`, while errors arise
only from zero extents (`¬FlatLayoutOk`) or `u64` offset overflow (`U64.max < crd2idxPrefix`). -/
theorem flat_layout_crd2idx_spec (self : layout.FlatLayout) (idx : U64) :
    layout.FlatLayout.crd2idx self idx ⦃ r =>
      match r with
      | .Err e =>
          (e = .ZeroExtent ∧ ¬FlatLayoutOk self) ∨
          (e = .Overflow ∧ U64.max < crd2idxPrefix self.modes.val idx.val self.modes.length)
      | .Ok off =>
          FlatLayoutOk self ∧
            off.val = crd2idxPrefix self.modes.val idx.val self.modes.length ∧
            (idx.val < modeListSize self.modes.val → off.val < modeListCosize self.modes.val) ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.crd2idx layout.FlatLayout.offset
  apply WP.spec_bind (Pₘ := fun (p : U64 × Option layout.LayoutError) =>
    (∀ e, p.2 = some e →
      (e = .ZeroExtent ∧ ¬FlatLayoutOk self) ∨
      (e = .Overflow ∧ U64.max < crd2idxPrefix self.modes.val idx.val self.modes.length)) ∧
    (p.2 = none →
      FlatLayoutOk self ∧
        p.1.val = crd2idxPrefix self.modes.val idx.val self.modes.length ∧
        (idx.val < modeListSize self.modes.val → p.1.val < modeListCosize self.modes.val)))
  · unfold layout.FlatLayout.offset_loop
    apply loop.spec_decr_nat
      (fun (st : U64 × Option (Slice U64) × U64 × Std.Usize × Option layout.LayoutError) =>
        self.modes.length - st.2.2.2.1.val + if st.2.2.2.2.isNone then 1 else 0)
      (fun st => st.2.1 = none ∧ st.2.2.2.1.val ≤ self.modes.length ∧
        (∀ e, st.2.2.2.2 = some e →
          (e = .ZeroExtent ∧ ¬FlatLayoutOk self) ∨
          (e = .Overflow ∧ U64.max < crd2idxPrefix self.modes.val idx.val self.modes.length)) ∧
        (st.2.2.2.2 = none →
          (∀ j < st.2.2.2.1.val, ModeOk (self.modes.val[j]!)) ∧
          (st.2.2.2.1.val < self.modes.length →
            st.1.val = idx.val / modeListSize (self.modes.val.take st.2.2.2.1.val)) ∧
          st.2.2.1.val = crd2idxPrefix self.modes.val idx.val st.2.2.2.1.val ∧
          (idx.val < modeListSize self.modes.val →
            st.2.2.1.val ≤ modeListSpanSum (self.modes.val.take st.2.2.2.1.val))))
    · rintro ⟨cur, cs, at_, i, err⟩ ⟨hcs, hi, herr_inv, hinv⟩
      dsimp only at hcs hi herr_inv hinv ⊢
      subst hcs
      unfold layout.FlatLayout.offset_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        refine ⟨herr_inv, fun herr => ?_⟩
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
        exact ⟨herr_inv, fun h => nomatch h⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        by_cases hmz : m.shape = 0#u64
        · simp only [hmz, ite_true, bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun e he => by
            injection he with he
            exact Or.inl ⟨he.symm, fun hfl => by
              have hm_pos : 0 < m.shape.val := hfl m (by rw [hm]; exact List.getElem_mem (by omega))
              rw [hmz] at hm_pos; exact Nat.lt_irrefl 0 hm_pos⟩,
            fun h => (nomatch h), by simp; omega⟩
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
              have hcrd : crd2idxPrefix self.modes.val idx.val (i.val + 1) =
                  at_.val + cur.val * m.stride.val := by
                rw [crd2idxPrefix]; simp only [hlast_eq, ↓reduceIte, hmv, hval, hcur]
              dsimp only at honext
              have hmono := crd2idxPrefix_mono self.modes.val idx.val (show i.val + 1 ≤ self.modes.length by omega)
              have hmono' : crd2idxPrefix self.modes.val idx.val (i.val + 1) ≤
                  crd2idxPrefix self.modes.val idx.val self.modes.val.length := hmono
              refine ⟨by omega, fun e he => by
                injection he with he
                exact Or.inr ⟨he.symm, by omega⟩,
                fun h => (nomatch h), by simp; omega⟩
            | some next =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun _ h => (nomatch h), fun _ => ⟨fun j hj => ?_, fun hlt1 => by omega, ?_, fun hidx => ?_⟩,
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
              have hcrd : crd2idxPrefix self.modes.val idx.val (i.val + 1) =
                  at_.val + digit.val * m.stride.val := by
                rw [crd2idxPrefix]; simp only [hlast_ne, ↓reduceIte, hmv, hval, hdigit, hcur]
              dsimp only at honext
              have hmono := crd2idxPrefix_mono self.modes.val idx.val (show i.val + 1 ≤ self.modes.length by omega)
              have hmono' : crd2idxPrefix self.modes.val idx.val (i.val + 1) ≤
                  crd2idxPrefix self.modes.val idx.val self.modes.val.length := hmono
              refine ⟨by omega, fun e he => by
                injection he with he
                exact Or.inr ⟨he.symm, by omega⟩,
                fun h => (nomatch h), by simp; omega⟩
            | some next =>
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by omega, fun _ h => (nomatch h), fun _ => ⟨fun j hj => ?_, fun _ => ?_, ?_, fun hidx => ?_⟩,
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
    · exact ⟨rfl, Nat.zero_le _, fun _ h => (nomatch h), fun _ =>
        ⟨fun j hj => absurd hj (Nat.not_lt_zero _), fun _ => by simp [modeListSize], rfl,
          fun _ => le_rfl⟩⟩
  · rintro ⟨at_, err⟩ ⟨herr_inv, h⟩
    rcases err with _ | e
    · simpa using h rfl
    · simpa [WP.spec_ok] using herr_inv e rfl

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

/-- Exact prefix validity up to step `k` of `FlatLayout::compact`: every earlier extent in
traversal order is positive and its cumulative stride fits `u64`. -/
def CompactPrefixOk (shapes : List U64) (row_major : Bool) (k : ℕ) : Prop :=
  ∀ j < k,
    let aj := if row_major then shapes.length - 1 - j else j
    0 < (shapes[aj]!).val ∧ compactStrideNat shapes row_major (j + 1) ≤ U64.max

/-- Exact first-error characterization for `FlatLayout::compact` (mutually exclusive with `.Ok`
and between `.ZeroExtent` and `.Overflow`). -/
def CompactErrorSpec (shapes : List U64) (row_major : Bool) : layout.LayoutError → Prop
  | .ZeroExtent =>
      ∃ k < shapes.length, CompactPrefixOk shapes row_major k ∧
        (shapes[if row_major then shapes.length - 1 - k else k]!).val = 0
  | .Overflow =>
      ∃ k < shapes.length, CompactPrefixOk shapes row_major k ∧
        U64.max < compactStrideNat shapes row_major (k + 1)
  | _ => False

private theorem compact_spec (shapes : Slice U64) (row_major : Bool) :
    layout.FlatLayout.compact shapes row_major ⦃ r =>
      match r with
      | .Err e => CompactErrorSpec shapes.val row_major e
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          CompactPrefixOk shapes.val row_major shapes.length ∧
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
    refine ⟨fun m hm => ?_, by show 0 < m1.val.length; rw [hm1v]; simp,
      fun j hj => by omega, ?_, fun _ => hm1v, fun h => by omega⟩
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
      match p.2 with
      | none =>
          p.1.length = shapes.length ∧
          CompactPrefixOk shapes.val row_major shapes.length ∧
          ∀ k < shapes.length,
            let at_ := if row_major then shapes.length - 1 - k else k
            ModeOk (p.1.val[at_]!) ∧ (p.1.val[at_]!).shape = shapes.val[at_]! ∧
              (p.1.val[at_]!).stride.val = compactStrideNat shapes.val row_major k
      | some e => CompactErrorSpec shapes.val row_major e)
    · unfold layout.FlatLayout.compact_loop
      apply loop.spec_decr_nat
        (fun (st : alloc.vec.Vec layout.Mode × Std.Usize × U64 × Option layout.LayoutError) =>
          shapes.length - st.2.1.val + if st.2.2.2.isNone then 1 else 0)
        (fun st => st.1.length = shapes.length ∧ st.2.1.val ≤ shapes.length ∧
          match st.2.2.2 with
          | none =>
              0 < st.2.2.1.val ∧
              st.2.2.1.val = compactStrideNat shapes.val row_major st.2.1.val ∧
              CompactPrefixOk shapes.val row_major st.2.1.val ∧
              ∀ k < st.2.1.val,
                let at_ := if row_major then shapes.length - 1 - k else k
                ModeOk (st.1.val[at_]!) ∧ (st.1.val[at_]!).shape = shapes.val[at_]! ∧
                  (st.1.val[at_]!).stride.val = compactStrideNat shapes.val row_major k
          | some e => CompactErrorSpec shapes.val row_major e)
      · rintro ⟨ms, i, st, err⟩ ⟨hmsl, hi, hinv⟩
        dsimp only at hmsl hi hinv ⊢
        unfold layout.FlatLayout.compact_loop.body
        by_cases hlt : i.val < shapes.length
        swap
        · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
          cases err with
          | none =>
            obtain ⟨_, _, hpref, hall⟩ := hinv
            have hieq : i.val = shapes.length := by omega
            exact ⟨hmsl, by rwa [← hieq], fun k hk => hall k (by omega)⟩
          | some e => exact hinv
        rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        cases err with
        | some e =>
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
            WP.spec_ok]
          exact hinv
        | none =>
          obtain ⟨hst_pos, hst_eq, hpref, hall⟩ := hinv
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
            have hsh' : (shapes.val[if row_major = true then shapes.val.length - 1 - i.val else i.val]!) = sh := by
              rw [← hsl, ← hat_eq, hshv]
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
            simp only [lift, bind_ok]
            cases hmul : U64.checked_mul st sh with
            | none =>
              have hov : U64.max < st.val * sh.val := u64_checked_mul_none hmul
              have hnext_eq : compactStrideNat shapes.val row_major (i.val + 1) = st.val * sh.val := by
                rw [compactStrideNat, hst_eq, hsh']
              dsimp only
              simp only [bind_ok]
              step as ⟨i1, hi1⟩
              refine ⟨by rw [hback]; simp [hmsl], by omega, ?_, by simp; omega⟩
              exact ⟨i.val, hlt, hpref, by omega⟩
            | some next =>
              dsimp only
              split
              · have hprod := u64_checked_mul_some hmul
                have h0 : st.val * sh.val = 0 := by rw [← hprod]; decide
                have hsh0 : sh.val = 0 := by
                  rcases Nat.mul_eq_zero.mp h0 with hst0 | hs0
                  · omega
                  · exact hs0
                simp only [bind_ok]
                step as ⟨i1, hi1⟩
                refine ⟨by rw [hback]; simp [hmsl], by omega, ?_, by simp; omega⟩
                exact ⟨i.val, hlt, hpref, by rw [hsh']; exact hsh0⟩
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
                have hlen_set : (back { shape := sh, stride := st }).length = shapes.length := by
                  rw [hback]; simp [hmsl]
                have hnext_eq : next.val = compactStrideNat shapes.val row_major i1.val := by
                  rw [hi1, compactStrideNat, u64_checked_mul_some hmul, hst_eq, hsh']
                have hpref1 : CompactPrefixOk shapes.val row_major i1.val := by
                  intro j hj
                  by_cases hji : j < i.val
                  · exact hpref j hji
                  · have hj_eq : j = i.val := by omega
                    rw [hj_eq]
                    have hle_max : next.val ≤ U64.max := by scalar_tac
                    exact ⟨by simpa [hsh'] using hsh_pos, by rw [← hi1, ← hnext_eq]; exact hle_max⟩
                refine ⟨hlen_set, by omega, hnext_pos, hnext_eq, hpref1, fun k hk => ?_, by simp; omega⟩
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
      · exact ⟨hlen0, Nat.zero_le _, ⟨by dsimp; decide, rfl,
          fun j hj => absurd hj (Nat.not_lt_zero _), fun k hk => absurd hk (Nat.not_lt_zero _)⟩⟩
    · rintro ⟨ms, err⟩ h
      rcases err with _ | e
      · obtain ⟨hlen, hpref, hall⟩ := h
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
          (And.intro hpref (And.intro hcos (And.intro (fun (h0 : shapes.length = 0) => absurd h0 (by omega))
            (fun (_ : 0 < shapes.length) =>
              And.intro hlen (fun k hk => And.intro (hall k hk).2.1 (hall k hk).2.2))))))
      · simpa [WP.spec_ok] using h

/-- Accepted compact column-major layout has exact prefix-product strides, `cosize = size`,
and bijective identity `crd2idx` on `[0, size)`, with mutually exclusive first-error
characterization (`ZeroExtent` / `Overflow`) guaranteeing `Ok` on valid representable extents. -/
theorem flat_layout_compact_col_major_spec (shapes : Slice U64) :
    layout.FlatLayout.compact_col_major shapes ⦃ r =>
      match r with
      | .Err e => CompactErrorSpec shapes.val false e
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          CompactPrefixOk shapes.val false shapes.length ∧
          modeListCosize l.modes.val = modeListSize l.modes.val ∧
          (∀ idx < modeListSize l.modes.val, crd2idxPrefix l.modes.val idx l.modes.length = idx) ∧
          (shapes.length = 0 → l.modes.val = [{ shape := 1#u64, stride := 0#u64 }]) ∧
          (0 < shapes.length → l.modes.length = shapes.length ∧
            ∀ j < shapes.length, (l.modes.val[j]!).shape = shapes.val[j]! ∧
              (l.modes.val[j]!).stride.val = compactStrideNat shapes.val false j) ⦄ := by
  apply WP.spec_mono (compact_spec shapes false)
  intro r hr
  cases r with
  | Err _ => exact hr
  | Ok l =>
    obtain ⟨hok, hpos, hpref, hcos, hempty, hdet⟩ := hr
    have hok_j : ∀ j < l.modes.val.length, ModeOk (l.modes.val[j]!) := fun j hj =>
      hok (l.modes.val[j]!) (by rw [getElem!_pos l.modes.val j hj]; exact List.getElem_mem hj)
    refine ⟨hok, hpos, hpref, hcos, fun idx hidx => ?_, hempty, fun hp => ?_⟩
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
      | .Err e => CompactErrorSpec shapes.val true e
      | .Ok l => FlatLayoutOk l ∧ 0 < l.modes.length ∧
          CompactPrefixOk shapes.val true shapes.length ∧
          modeListCosize l.modes.val = modeListSize l.modes.val ∧
          (shapes.length = 0 → l.modes.val = [{ shape := 1#u64, stride := 0#u64 }]) ∧
          (0 < shapes.length → l.modes.length = shapes.length ∧
            ∀ k < shapes.length,
              (l.modes.val[shapes.length - 1 - k]!).shape = shapes.val[shapes.length - 1 - k]! ∧
              (l.modes.val[shapes.length - 1 - k]!).stride.val = compactStrideNat shapes.val true k) ⦄ := by
  apply WP.spec_mono (compact_spec shapes true)
  intro r hr
  cases r with
  | Err _ => exact hr
  | Ok l =>
    obtain ⟨hok, hpos, hpref, hcos, hempty, hdet⟩ := hr
    exact ⟨hok, hpos, hpref, hcos, hempty, fun hp => by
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

/-! ## `idx2crd`, `row_major_idx2crd`, `select`, and `row_major_projection` (20/20 `FlatLayout`) -/

private theorem modeListSize_drop_eq (ms : List layout.Mode) {k : ℕ} (hk : k < ms.length) :
    modeListSize (ms.drop k) = (ms[k]!).shape.val * modeListSize (ms.drop (k + 1)) := by
  have hcons : ms.drop k = ms[k]! :: ms.drop (k + 1) := by
    rw [List.drop_eq_getElem_cons hk, getElem!_pos ms k hk]
  rw [hcons, modeListSize_cons]

private theorem modeListSize_drop_le (ms : List layout.Mode) (k : ℕ)
    (hok : ∀ m ∈ ms, ModeOk m) :
    modeListSize (ms.drop k) ≤ modeListSize ms := by
  conv_rhs => rw [← List.take_append_drop k ms, modeListSize_append_list]
  have htake : 0 < modeListSize (ms.take k) :=
    modeListSize_pos_of_ok _ (fun m hm => hok m (List.mem_of_mem_take hm))
  have : 1 * modeListSize (ms.drop k) ≤ modeListSize (ms.take k) * modeListSize (ms.drop k) :=
    Nat.mul_le_mul_right _ htake
  omega

/-- `FlatLayout::idx2crd` characterizes `ZeroExtent` exactly and decomposes `idx` into
colexicographical natural coordinates whose `evalCoordsPrefix` equals `crd2idxPrefix`. -/
theorem flat_layout_idx2crd_spec (self : layout.FlatLayout) (idx : U64) :
    layout.FlatLayout.idx2crd self idx ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk self
      | .Err _ => False
      | .Ok coords =>
          FlatLayoutOk self ∧
            coords.val.length = self.modes.val.length ∧
            (∀ k < self.modes.val.length,
              (coords.val[k]!).val =
                if k + 1 = self.modes.val.length then idx.val / modeListSize (self.modes.val.take k)
                else (idx.val / modeListSize (self.modes.val.take k)) % (self.modes.val[k]!).shape.val) ∧
            evalCoordsPrefix self.modes.val coords.val self.modes.length =
              crd2idxPrefix self.modes.val idx.val self.modes.length ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.idx2crd
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec U64 × Option layout.LayoutError) =>
    (∀ e, p.2 = some e → e = layout.LayoutError.ZeroExtent ∧ ¬FlatLayoutOk self) ∧
    (p.2 = none →
      FlatLayoutOk self ∧
        p.1.val.length = self.modes.val.length ∧
        ∀ k < self.modes.val.length,
          (p.1.val[k]!).val =
            if k + 1 = self.modes.val.length then idx.val / modeListSize (self.modes.val.take k)
            else (idx.val / modeListSize (self.modes.val.take k)) % (self.modes.val[k]!).shape.val))
  · unfold layout.FlatLayout.idx2crd_loop
    apply loop.spec_decr_nat
      (fun (st : U64 × alloc.vec.Vec U64 × Std.Usize × Option layout.LayoutError) =>
        self.modes.length - st.2.2.1.val + if st.2.2.2.isNone then 1 else 0)
      (fun st => st.2.2.1.val ≤ self.modes.length ∧
        (∀ e, st.2.2.2 = some e → e = layout.LayoutError.ZeroExtent ∧ ¬FlatLayoutOk self) ∧
        (st.2.2.2 = none →
          st.2.1.val.length = st.2.2.1.val ∧
          st.1.val = idx.val / modeListSize (self.modes.val.take st.2.2.1.val) ∧
          (∀ j < st.2.2.1.val, ModeOk (self.modes.val[j]!)) ∧
          ∀ k < st.2.2.1.val,
            (st.2.1.val[k]!).val =
              if k + 1 = self.modes.val.length then idx.val / modeListSize (self.modes.val.take k)
              else (idx.val / modeListSize (self.modes.val.take k)) % (self.modes.val[k]!).shape.val))
    · rintro ⟨rem, coords, i, err⟩ ⟨hi, herr_bad, hinv⟩
      dsimp only at hi herr_bad hinv ⊢
      unfold layout.FlatLayout.idx2crd_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        dsimp only
        refine ⟨herr_bad, fun hn => ?_⟩
        obtain ⟨hclen, _, hok_j, hcrd⟩ := hinv hn
        have hieq : i.val = self.modes.val.length := by omega
        refine ⟨fun m hm => ?_, by omega, fun k hk => hcrd k (by omega)⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok_j j (by omega)
        rwa [getElem!_pos self.modes.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨herr_bad, fun h => (nomatch h)⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        obtain ⟨hclen, hrem, hok_j, hcrd⟩ := hinv rfl
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos self.modes.val i.val (by omega), hm]
        have hi_room : i.val + 1 ≤ Usize.max := by
          have := self.modes.property; omega
        have hpush_room : coords.val.length < Usize.max := by
          have := self.modes.property; omega
        apply WP.spec_bind (Pₘ := fun (st : U64 × alloc.vec.Vec U64 × Option layout.LayoutError) =>
          (∀ e, st.2.2 = some e → e = layout.LayoutError.ZeroExtent ∧ ¬FlatLayoutOk self) ∧
          (st.2.2 = none →
            st.2.1.val.length = i.val + 1 ∧
            st.1.val = idx.val / modeListSize (self.modes.val.take (i.val + 1)) ∧
            (∀ j < i.val + 1, ModeOk (self.modes.val[j]!)) ∧
            ∀ k < i.val + 1,
              (st.2.1.val[k]!).val =
                if k + 1 = self.modes.val.length then idx.val / modeListSize (self.modes.val.take k)
                else (idx.val / modeListSize (self.modes.val.take k)) % (self.modes.val[k]!).shape.val))
        · by_cases hz : m.shape = 0#u64
          · simp only [hz, ↓reduceIte, WP.spec_ok]
            refine ⟨fun e he => ⟨(Option.some.inj he).symm, fun hok_all => ?_⟩, fun h => (nomatch h)⟩
            have hm_mem : m ∈ self.modes.val := by rw [hm]; exact List.getElem_mem (by omega)
            have := hok_all m hm_mem
            have hm0 : m.shape.val = 0 := by rw [hz]; rfl
            unfold ModeOk at this; omega
          · have hm_pos : 0 < m.shape.val := by
              by_contra h0; apply hz; apply UScalar.eq_of_val_eq; change m.shape.val = 0; omega
            have hm_nz : m.shape.val ≠ 0 := by omega
            simp only [hz, ↓reduceIte]
            step as ⟨i2, hi2⟩
            by_cases hlast : i2 = alloc.vec.Vec.len self.modes
            · have hlast_eq : i.val + 1 = self.modes.val.length := by
                have := congrArg UScalar.val hlast
                rw [alloc.vec.Vec.len_val] at this; omega
              simp only [hlast, ↓reduceIte]
              step with alloc.vec.Vec.push_spec as ⟨coords2, hcoords2⟩
              step as ⟨rem2, hrem2⟩
              refine ⟨fun _ h => (nomatch h), fun _ => ⟨by rw [hcoords2, List.length_append]; simp; omega, ?_, ?_, ?_⟩⟩
              · rw [hrem2, hrem, Nat.div_div_eq_div_mul, modeListSize_take_succ self.modes.val (by omega), hmv]
              · intro j hj
                rcases Nat.lt_or_ge j i.val with h | h
                · exact hok_j j h
                · rw [show j = i.val by omega, hmv]; exact hm_pos
              · intro k hk
                rcases Nat.lt_or_ge k i.val with h | h
                · rw [hcoords2, getElem!_pos (coords.val ++ [rem]) k (by rw [List.length_append]; simp; omega),
                    List.getElem_append_left (by omega), ← getElem!_pos coords.val k (by omega)]
                  exact hcrd k h
                · have hkeq : k = i.val := by omega
                  subst hkeq
                  rw [hcoords2, getElem!_pos (coords.val ++ [rem]) i.val (by rw [List.length_append]; simp; omega),
                    List.getElem_append_right (by omega)]
                  simp [hclen, if_pos' hlast_eq, hrem]
            · have hlast_ne : i.val + 1 ≠ self.modes.val.length := by
                intro heq; apply hlast; apply UScalar.eq_of_val_eq
                rw [alloc.vec.Vec.len_val]; omega
              simp only [hlast, ↓reduceIte]
              step as ⟨dig, hdig⟩
              step with alloc.vec.Vec.push_spec as ⟨coords2, hcoords2⟩
              step as ⟨rem2, hrem2⟩
              refine ⟨fun _ h => (nomatch h), fun _ => ⟨by rw [hcoords2, List.length_append]; simp; omega, ?_, ?_, ?_⟩⟩
              · rw [hrem2, hrem, Nat.div_div_eq_div_mul, modeListSize_take_succ self.modes.val (by omega), hmv]
              · intro j hj
                rcases Nat.lt_or_ge j i.val with h | h
                · exact hok_j j h
                · rw [show j = i.val by omega, hmv]; exact hm_pos
              · intro k hk
                rcases Nat.lt_or_ge k i.val with h | h
                · rw [hcoords2, getElem!_pos (coords.val ++ [dig]) k (by rw [List.length_append]; simp; omega),
                    List.getElem_append_left (by omega), ← getElem!_pos coords.val k (by omega)]
                  exact hcrd k h
                · have hkeq : k = i.val := by omega
                  subst hkeq
                  rw [hcoords2, getElem!_pos (coords.val ++ [dig]) i.val (by rw [List.length_append]; simp; omega),
                    List.getElem_append_right (by omega)]
                  simp [hclen, if_neg' hlast_ne, hdig, hrem, hmv]
        · rintro ⟨rem1, coords1, err1⟩ ⟨herr1, hinv1⟩
          dsimp only at herr1 hinv1
          step as ⟨i1, hi1⟩
          refine ⟨by omega, herr1, fun hn => ?_, ?_⟩
          · rw [hi1]; exact hinv1 hn
          · cases err1 <;> simp <;> omega
    · refine ⟨Nat.zero_le _, fun _ h => (nomatch h), fun _ => ⟨by simp [alloc.vec.Vec.with_capacity],
        by simp [modeListSize], fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _)⟩⟩
  · rintro ⟨coords1, err⟩ ⟨herr_bad, hgood⟩
    cases err with
    | some e =>
      obtain ⟨rfl, hbad⟩ := herr_bad e rfl
      change ok (core.result.Result.Err layout.LayoutError.ZeroExtent) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact hbad
    | none =>
      obtain ⟨hok, hclen, hcrd⟩ := hgood rfl
      change ok (core.result.Result.Ok coords1) ⦃ _ ⦄
      rw [WP.spec_ok]
      refine ⟨hok, hclen, hcrd, ?_⟩
      have heq_pre : ∀ n ≤ self.modes.val.length,
          evalCoordsPrefix self.modes.val coords1.val n = crd2idxPrefix self.modes.val idx.val n := by
        intro n hn
        induction n with
        | zero => rfl
        | succ t ih =>
          rw [evalCoordsPrefix, crd2idxPrefix, ih (by omega), hcrd t (by omega)]
      exact heq_pre self.modes.val.length le_rfl

private theorem row_major_eval_idx2crd (ms : List layout.Mode) (coords : List U64) (idx : ℕ)
    (hok : ∀ k < ms.length, ModeOk (ms[k]!))
    (hcoord : ∀ k < ms.length, (coords[k]!).val = (idx / modeListSize (ms.drop (k + 1))) % (ms[k]!).shape.val)
    (hstr : ∀ k < ms.length, (ms[k]!).stride.val = modeListSize (ms.drop (k + 1))) :
    ∀ n ≤ ms.length,
      evalCoordsPrefix ms coords n + idx % modeListSize (ms.drop n) = idx % modeListSize ms := by
  intro n hn
  induction n with
  | zero => simp [evalCoordsPrefix]
  | succ t ih =>
    have ht : t < ms.length := by omega
    rw [evalCoordsPrefix, hcoord t ht, hstr t ht]
    have hstep := ih (by omega)
    rw [modeListSize_drop_eq ms ht] at hstep
    set D := modeListSize (ms.drop (t + 1))
    set S := (ms[t]!).shape.val
    have hD_pos : 0 < D := modeListSize_pos_of_ok _ (fun m hm => by
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
      have hj' : t + 1 + j < ms.length := by rw [List.length_drop] at hj; omega
      have := hok (t + 1 + j) hj'
      rwa [getElem!_pos ms _ hj', ← List.getElem_drop (i := t + 1) (j := j)] at this)
    have hmod_split : idx % (S * D) = (idx / D % S) * D + idx % D := by
      have h1 := Nat.div_add_mod idx D
      have h2 := Nat.div_add_mod (idx / D) S
      have hlt : (idx / D % S) * D + idx % D < S * D := by
        have hlt1 : idx / D % S + 1 ≤ S := hok t ht |> fun hS => Nat.mod_lt _ hS
        have hlt2 : idx % D < D := Nat.mod_lt idx hD_pos
        have hmul : (idx / D % S + 1) * D ≤ S * D := Nat.mul_le_mul_right D hlt1
        rw [Nat.succ_mul] at hmul; omega
      have hdecomp : idx = (idx / D / S) * (S * D) + ((idx / D % S) * D + idx % D) := by
        calc idx = D * (idx / D) + idx % D := h1.symm
          _ = D * (S * (idx / D / S) + idx / D % S) + idx % D := by rw [h2]
          _ = (idx / D / S) * (S * D) + ((idx / D % S) * D + idx % D) := by ring
      conv_lhs => rw [hdecomp]
      rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hlt]
    rw [hmod_split] at hstep
    omega

/-- `FlatLayout::row_major_idx2crd` characterizes `ZeroExtent` exactly, computes exact row-major
coordinates `(idx / prod_{j > k} shape[j]) % shape[k]`, and is the inverse of row-major `eval_coords`. -/
theorem flat_layout_row_major_idx2crd_spec (self : layout.FlatLayout) (idx : U64) :
    layout.FlatLayout.row_major_idx2crd self idx ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk self
      | .Err _ => False
      | .Ok coords =>
          FlatLayoutOk self ∧
            coords.val.length = self.modes.val.length ∧
            (∀ k < self.modes.val.length,
              (coords.val[k]!).val =
                (idx.val / modeListSize (self.modes.val.drop (k + 1))) % (self.modes.val[k]!).shape.val) ∧
            (idx.val < modeListSize self.modes.val →
              (∀ k < self.modes.val.length,
                (self.modes.val[k]!).stride.val = modeListSize (self.modes.val.drop (k + 1))) →
              evalCoordsPrefix self.modes.val coords.val self.modes.length = idx.val) ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.row_major_idx2crd
  apply WP.spec_bind
    (alloc.vec.from_elem_global_spec core.clone.CloneU64 0#u64 (alloc.vec.Vec.len self.modes) rfl)
  intro coords0 ⟨hcoords0_eq, _⟩
  have hc0_len : coords0.val.length = self.modes.val.length := by
    rw [hcoords0_eq, List.length_replicate, alloc.vec.Vec.len_val]
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec U64 × Option layout.LayoutError) =>
    (∀ e, p.2 = some e → e = layout.LayoutError.ZeroExtent ∧ ¬FlatLayoutOk self) ∧
    (p.2 = none →
      FlatLayoutOk self ∧
        p.1.val.length = self.modes.val.length ∧
        ∀ k < self.modes.val.length,
          (p.1.val[k]!).val =
            (idx.val / modeListSize (self.modes.val.drop (k + 1))) % (self.modes.val[k]!).shape.val))
  · unfold layout.FlatLayout.row_major_idx2crd_loop
    apply loop.spec_decr_nat
      (fun (st : U64 × alloc.vec.Vec U64 × Std.Usize × Option layout.LayoutError) =>
        st.2.2.1.val + if st.2.2.2.isNone then 1 else 0)
      (fun st => st.2.2.1.val ≤ self.modes.val.length ∧
        (∀ e, st.2.2.2 = some e → e = layout.LayoutError.ZeroExtent ∧ ¬FlatLayoutOk self) ∧
        (st.2.2.2 = none →
          st.2.1.val.length = self.modes.val.length ∧
          st.1.val = idx.val / modeListSize (self.modes.val.drop st.2.2.1.val) ∧
          (∀ j, st.2.2.1.val ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
          ∀ k, st.2.2.1.val ≤ k → k < self.modes.val.length →
            (st.2.1.val[k]!).val =
              (idx.val / modeListSize (self.modes.val.drop (k + 1))) % (self.modes.val[k]!).shape.val))
    · rintro ⟨rem, coords, i, err⟩ ⟨hi, herr_bad, hinv⟩
      dsimp only at hi herr_bad hinv ⊢
      unfold layout.FlatLayout.row_major_idx2crd_loop.body
      by_cases hgt0 : i > 0#usize
      swap
      · have hi0 : i.val = 0 := by
          have := mt (UScalar.lt_equiv 0#usize i).mpr hgt0; change ¬(0 < i.val) at this; omega
        simp only [hgt0, ↓reduceIte, WP.spec_ok]
        refine ⟨herr_bad, fun hn => ?_⟩
        obtain ⟨hclen, _, hok_j, hcrd⟩ := hinv hn
        refine ⟨fun m hm => ?_, hclen, fun k hk => hcrd k (by omega) hk⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok_j j (by omega) hj
        rwa [getElem!_pos self.modes.val j hj] at this
      have hi_pos : 0 < i.val := (UScalar.lt_equiv 0#usize i).mp hgt0
      simp only [hgt0, ↓reduceIte]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨herr_bad, fun h => (nomatch h)⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        obtain ⟨hclen, hrem, hok_j, hcrd⟩ := hinv rfl
        step as ⟨i1, hi1⟩
        have hi1_lt : i1.val < self.modes.val.length := by omega
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[i1.val]! = m := by rw [getElem!_pos self.modes.val i1.val hi1_lt, hm]
        by_cases hz : m.shape = 0#u64
        · simp only [hz, ↓reduceIte, WP.spec_ok]
          refine ⟨by omega, fun e he => ⟨(Option.some.inj he).symm, fun hok_all => ?_⟩,
            fun h => (nomatch h), by simp; omega⟩
          have hm_mem : m ∈ self.modes.val := by rw [hm]; exact List.getElem_mem hi1_lt
          have := hok_all m hm_mem
          have hm0 : m.shape.val = 0 := by rw [hz]; rfl
          unfold ModeOk at this; omega
        · have hm_pos : 0 < m.shape.val := by
            by_contra h0; apply hz; apply UScalar.eq_of_val_eq; change m.shape.val = 0; omega
          have hm_nz : m.shape.val ≠ 0 := by omega
          simp only [hz, ↓reduceIte]
          step as ⟨dig, hdig⟩
          step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
          step as ⟨rem1, hrem1⟩
          refine ⟨by omega, fun _ h => (nomatch h), fun _ => ?_, by simp; omega⟩
          rw [hback, alloc.vec.Vec.set_val_eq]
          have hset_len : (coords.val.set i1.val dig).length = self.modes.val.length := by
            rw [List.length_set, hclen]
          refine ⟨hset_len, ?_, ?_, ?_⟩
          · rw [hrem1, hrem, Nat.div_div_eq_div_mul,
              show i.val = i1.val + 1 by omega,
              modeListSize_drop_eq self.modes.val hi1_lt, hmv, Nat.mul_comm]
          · intro j hj1 hj2
            rcases Nat.eq_or_lt_of_le hj1 with rfl | hlt_j
            · rw [hmv]; exact hm_pos
            · exact hok_j j (by omega) hj2
          · intro k hk1 hk2
            rcases Nat.eq_or_lt_of_le hk1 with rfl | hlt_k
            · rw [getElem!_pos _ i1.val (by omega), List.getElem_set_self (by omega),
                hdig, hrem, show i.val = i1.val + 1 by omega, hmv]
            · rw [getElem!_pos _ k (by omega), List.getElem_set_ne (by omega) (by omega),
                ← getElem!_pos coords.val k (by omega)]
              exact hcrd k (by omega) hk2
    · refine ⟨by rw [alloc.vec.Vec.len_val], fun _ h => (nomatch h), fun _ => ?_⟩
      refine ⟨hc0_len, ?_, fun j hj1 hj2 => by rw [alloc.vec.Vec.len_val] at hj1; omega,
        fun k hk1 hk2 => by rw [alloc.vec.Vec.len_val] at hk1; omega⟩
      rw [alloc.vec.Vec.len_val, show self.modes.length = self.modes.val.length from rfl,
        List.drop_length]
      simp [modeListSize]
  · rintro ⟨coords1, err⟩ ⟨herr_bad, hgood⟩
    cases err with
    | some e =>
      obtain ⟨rfl, hbad⟩ := herr_bad e rfl
      change ok (core.result.Result.Err layout.LayoutError.ZeroExtent) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact hbad
    | none =>
      obtain ⟨hok, hclen, hcrd⟩ := hgood rfl
      change ok (core.result.Result.Ok coords1) ⦃ _ ⦄
      rw [WP.spec_ok]
      refine ⟨hok, hclen, hcrd, fun hlt hstr => ?_⟩
      have hok_j : ∀ k < self.modes.val.length, ModeOk (self.modes.val[k]!) := fun k hk => by
        rw [getElem!_pos self.modes.val k hk]; exact hok _ (List.getElem_mem hk)
      have htel := row_major_eval_idx2crd self.modes.val coords1.val idx.val hok_j hcrd hstr
        self.modes.val.length le_rfl
      rw [List.drop_length, show modeListSize [] = 1 from rfl, Nat.mod_one, Nat.add_zero,
        Nat.mod_eq_of_lt hlt] at htel
      exact htel

/-- `FlatLayout::select` characterizes `OutOfBounds` and `ZeroExtent` exactly and produces the
selected mode list (normalized to `[1:0]` when `axes` is empty). -/
theorem flat_layout_select_spec (self : layout.FlatLayout) (axes : Slice Std.Usize) :
    layout.FlatLayout.select self axes ⦃ r =>
      match r with
      | .Err .OutOfBounds => ∃ a ∈ axes.val, self.modes.val.length ≤ a.val
      | .Err .ZeroExtent =>
          (∀ a ∈ axes.val, a.val < self.modes.val.length) ∧
            ∃ a ∈ axes.val, (self.modes.val[a.val]!).shape.val = 0
      | .Err _ => False
      | .Ok sub =>
          (∀ a ∈ axes.val, a.val < self.modes.val.length) ∧
            FlatLayoutOk sub ∧ 0 < sub.modes.length ∧
            sub.modes.val =
              if axes.val.isEmpty then [{ shape := 1#u64, stride := 0#u64 }]
              else axes.val.map (fun a => self.modes.val[a.val]!) ⦄ := by
  have hal : axes.length = axes.val.length := rfl
  unfold layout.FlatLayout.select
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
    (∀ e, p.2 = some e → e = layout.LayoutError.OutOfBounds ∧
      ∃ a ∈ axes.val, self.modes.val.length ≤ a.val) ∧
    (p.2 = none →
      (∀ a ∈ axes.val, a.val < self.modes.val.length) ∧
      p.1.val = axes.val.map (fun a => self.modes.val[a.val]!)))
  · unfold layout.FlatLayout.select_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize × Option layout.LayoutError) =>
        axes.length - st.2.1.val + if st.2.2.isNone then 1 else 0)
      (fun st => st.2.1.val ≤ axes.val.length ∧
        (∀ e, st.2.2 = some e → e = layout.LayoutError.OutOfBounds ∧
          ∃ a ∈ axes.val, self.modes.val.length ≤ a.val) ∧
        (st.2.2 = none →
          (∀ j < st.2.1.val, (axes.val[j]!).val < self.modes.val.length) ∧
          st.1.val = (axes.val.take st.2.1.val).map (fun a => self.modes.val[a.val]!)))
    · rintro ⟨modes, i, err⟩ ⟨hi, herr_bad, hinv⟩
      dsimp only at hi herr_bad hinv ⊢
      unfold layout.FlatLayout.select_loop.body
      by_cases hlt : i.val < axes.val.length
      swap
      · have hnot : ¬(i < Slice.len axes) := fun h => hlt (by
          have := (UScalar.lt_equiv i (Slice.len axes)).mp h; rwa [Slice.len_val] at this)
        simp only [hnot, ↓reduceIte, WP.spec_ok]
        refine ⟨herr_bad, fun hn => ?_⟩
        obtain ⟨hbnd, hmap⟩ := hinv hn
        have htake : axes.val.take i.val = axes.val := List.take_of_length_le (by omega)
        refine ⟨fun a ha => ?_, by rwa [htake] at hmap⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp ha
        have := hbnd j (by omega)
        rwa [getElem!_pos axes.val j hj] at this
      have hlt_sl : i < Slice.len axes :=
        (UScalar.lt_equiv i (Slice.len axes)).mpr (by rw [Slice.len_val]; exact hlt)
      simp only [hlt_sl, ↓reduceIte]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨herr_bad, fun h => (nomatch h)⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        obtain ⟨hbnd, hmap⟩ := hinv rfl
        step with Slice.index_usize_spec as ⟨axis, haxis⟩
        have hax_get : axes.val[i.val]! = axis := by rw [getElem!_pos axes.val i.val hlt, haxis]
        have hax_mem : axis ∈ axes.val := by rw [haxis]; exact List.getElem_mem hlt
        have hi_room : i.val + 1 ≤ Usize.max := by have := axes.property; omega
        apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
          (∀ e, st.2 = some e → e = layout.LayoutError.OutOfBounds ∧
            ∃ a ∈ axes.val, self.modes.val.length ≤ a.val) ∧
          (st.2 = none →
            (∀ j < i.val + 1, (axes.val[j]!).val < self.modes.val.length) ∧
            st.1.val = (axes.val.take (i.val + 1)).map (fun a => self.modes.val[a.val]!)))
        · by_cases hoob : axis ≥ alloc.vec.Vec.len self.modes
          · have hge : self.modes.val.length ≤ axis.val := by
              have := (UScalar.le_equiv (alloc.vec.Vec.len self.modes) axis).mp hoob
              rwa [alloc.vec.Vec.len_val] at this
            simp only [hoob, ↓reduceIte, WP.spec_ok]
            exact ⟨fun e he => ⟨(Option.some.inj he).symm, axis, hax_mem, hge⟩, fun h => (nomatch h)⟩
          · have hax_lt : axis.val < self.modes.val.length := by
              have := mt (UScalar.le_equiv (alloc.vec.Vec.len self.modes) axis).mpr hoob
              rw [alloc.vec.Vec.len_val] at this
              change ¬(self.modes.val.length ≤ axis.val) at this; omega
            simp only [hoob, ↓reduceIte]
            step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
            have hpush_room : modes.val.length < Usize.max := by
              have hlen : modes.val.length = i.val := by
                rw [hmap, List.length_map, List.length_take]; omega
              have := axes.property; omega
            step with alloc.vec.Vec.push_spec as ⟨modes2, hmodes2⟩
            refine ⟨fun _ h => (nomatch h), fun _ => ⟨fun j hj => ?_, ?_⟩⟩
            · rcases Nat.lt_or_ge j i.val with h | h
              · exact hbnd j h
              · rw [show j = i.val by omega, hax_get]; exact hax_lt
            · rw [hmodes2, hmap, List.take_succ_eq_append_getElem hlt, List.map_append, List.map_singleton,
                ← haxis, getElem!_pos self.modes.val axis.val hax_lt, hm]
        · rintro ⟨modes1, err1⟩ ⟨herr1, hinv1⟩
          dsimp only at herr1 hinv1
          step as ⟨i1, hi1⟩
          refine ⟨by omega, herr1, fun hn => ?_, ?_⟩
          · rw [hi1]; exact hinv1 hn
          · cases err1 <;> simp <;> omega
    · refine ⟨Nat.zero_le _, fun _ h => (nomatch h), fun _ =>
        ⟨fun _ h => absurd h (Nat.not_lt_zero _), by simp [alloc.vec.Vec.with_capacity]⟩⟩
  · rintro ⟨modes1, err⟩ ⟨herr_bad, hgood⟩
    cases err with
    | some e =>
      obtain ⟨rfl, hoob⟩ := herr_bad e rfl
      change ok (core.result.Result.Err layout.LayoutError.OutOfBounds) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact hoob
    | none =>
      obtain ⟨hbnd, hmap⟩ := hgood rfl
      change layout.FlatLayout.new modes1 ⦃ _ ⦄
      apply WP.spec_mono (flat_layout_new_spec modes1)
      rintro r hr
      cases r with
      | Err e =>
        obtain ⟨rfl, m, hm_in, hm0⟩ := hr
        rw [hmap, List.mem_map] at hm_in
        obtain ⟨a, ha_in, rfl⟩ := hm_in
        exact ⟨hbnd, a, ha_in, hm0⟩
      | Ok sub =>
        obtain ⟨hok, hpos, hval⟩ := hr
        have hemp_eq : modes1.val.isEmpty = axes.val.isEmpty := by
          rw [hmap, List.isEmpty_map]
        rw [hemp_eq, hmap] at hval
        exact ⟨hbnd, hok, hpos, hval⟩

private theorem row_major_projectSpanSum_add_one (axes : List layout.ProjectionAxis) :
    ∀ n ≤ axes.length,
      (∀ i < axes.length, 0 < (axes[i]!).shape.val ∧
        (axes[i]!).dst_stride.val =
          (axes.drop (i + 1)).foldl (fun acc a => acc * a.shape.val) 1) →
      projectSpanSum (axes.take n) +
          (axes.drop n).foldl (fun acc a => acc * a.shape.val) 1 =
        axes.foldl (fun acc a => acc * a.shape.val) 1 := by
  have hfold_cons : ∀ (x : layout.ProjectionAxis) (xs : List layout.ProjectionAxis),
      (x :: xs).foldl (fun acc a => acc * a.shape.val) 1 =
        x.shape.val * xs.foldl (fun acc a => acc * a.shape.val) 1 := by
    intro x xs
    have hacc : ∀ (ys : List layout.ProjectionAxis) (a : ℕ),
        ys.foldl (fun acc y => acc * y.shape.val) a = a * ys.foldl (fun acc y => acc * y.shape.val) 1 := by
      intro ys
      induction ys with
      | nil => intro a; simp
      | cons y ys ih =>
        intro a
        simp only [List.foldl_cons, Nat.one_mul]
        rw [ih (a * y.shape.val), ih y.shape.val, Nat.mul_assoc]
    simp only [List.foldl_cons, Nat.one_mul]
    exact hacc xs x.shape.val
  intro n hn hall
  induction n with
  | zero => simp [projectSpanSum]
  | succ t ih =>
    have ht : t < axes.length := by omega
    have hstep := ih (by omega)
    have hdrop : axes.drop t = axes[t]! :: axes.drop (t + 1) := by
      rw [List.drop_eq_getElem_cons ht, getElem!_pos axes t ht]
    rw [hdrop, hfold_cons] at hstep
    obtain ⟨hsh_pos, hdst⟩ := hall t ht
    rw [projectSpanSum_take_succ axes ht, hdst]
    set P := (axes.drop (t + 1)).foldl (fun acc a => acc * a.shape.val) 1
    have hsh1 : (axes[t]!).shape.val = ((axes[t]!).shape.val - 1) + 1 := by omega
    have hmul : ((axes[t]!).shape.val - 1) * P + P = (axes[t]!).shape.val * P := by
      calc ((axes[t]!).shape.val - 1) * P + P
        _ = (((axes[t]!).shape.val - 1) + 1) * P := by ring
        _ = (axes[t]!).shape.val * P := by rw [← hsh1]
    omega

/-- `FlatLayout::row_major_projection` characterizes every error variant (`ZeroExtent`, `OutOfBounds`,
`Overflow`) with mutually exclusive rightmost-suffix conditions and on acceptance builds an
`AxisProjectionOk` projection whose exact `src_stride`, `shape`, `dst_stride`, and `codomain_size`
discharge `axis_projection_project_spec` end to end. -/
theorem flat_layout_row_major_projection_spec (self : layout.FlatLayout) (axes : Slice Std.Usize) :
    layout.FlatLayout.row_major_projection self axes ⦃ r =>
      match r with
      | .Err .ZeroExtent =>
          ∃ k < self.modes.val.length,
            (self.modes.val[k]!).shape.val = 0 ∧
            (∀ j, k + 1 ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
            modeListSize (self.modes.val.drop (k + 1)) ≤ U64.max
      | .Err .OutOfBounds =>
          FlatLayoutOk self ∧ modeListSize self.modes.val ≤ U64.max ∧
            ∃ j < axes.val.length,
              self.modes.val.length ≤ (axes.val[j]!).val ∧
              (∀ i, j + 1 ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
              modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!) ≤ U64.max
      | .Err .Overflow =>
          (∃ k < self.modes.val.length,
            (∀ j, k ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
            modeListSize (self.modes.val.drop (k + 1)) ≤ U64.max ∧
            U64.max < modeListSize (self.modes.val.drop k)) ∨
            (FlatLayoutOk self ∧ modeListSize self.modes.val ≤ U64.max ∧
              ∃ j < axes.val.length,
                (∀ i, j ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
                modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!) ≤ U64.max ∧
                U64.max < modeListSize ((axes.val.drop j).map fun a => self.modes.val[a.val]!))
      | .Err _ => False
      | .Ok proj =>
          FlatLayoutOk self ∧
            modeListSize self.modes.val ≤ U64.max ∧
            (∀ a ∈ axes.val, a.val < self.modes.val.length) ∧
            AxisProjectionOk proj ∧
            proj.axes.val.length = axes.val.length ∧
            proj.codomain_size.val = modeListSize (axes.val.map fun a => self.modes.val[a.val]!) ∧
            ∀ i < axes.val.length,
              (proj.axes.val[i]!).shape = (self.modes.val[(axes.val[i]!).val]!).shape ∧
              (proj.axes.val[i]!).src_stride.val =
                modeListSize (self.modes.val.drop ((axes.val[i]!).val + 1)) ∧
              (proj.axes.val[i]!).dst_stride.val =
                modeListSize ((axes.val.drop (i + 1)).map fun a => self.modes.val[a.val]!) ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  have hal : axes.length = axes.val.length := rfl
  unfold layout.FlatLayout.row_major_projection
  apply WP.spec_bind
    (alloc.vec.from_elem_global_spec core.clone.CloneU64 1#u64 (alloc.vec.Vec.len self.modes) rfl)
  intro src0 ⟨hsrc0_eq, _⟩
  have hs0_len : src0.val.length = self.modes.val.length := by
    rw [hsrc0_eq, List.length_replicate, alloc.vec.Vec.len_val]
  apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec U64 × Option layout.LayoutError) =>
    (p.2 = some layout.LayoutError.ZeroExtent →
      ∃ k < self.modes.val.length,
        (self.modes.val[k]!).shape.val = 0 ∧
        (∀ j, k + 1 ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
        modeListSize (self.modes.val.drop (k + 1)) ≤ U64.max) ∧
    (p.2 = some layout.LayoutError.Overflow →
      ∃ k < self.modes.val.length,
        (∀ j, k ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
        modeListSize (self.modes.val.drop (k + 1)) ≤ U64.max ∧
        U64.max < modeListSize (self.modes.val.drop k)) ∧
    (∀ e, p.2 = some e → e = layout.LayoutError.ZeroExtent ∨ e = layout.LayoutError.Overflow) ∧
    (p.2 = none →
      FlatLayoutOk self ∧
        modeListSize self.modes.val ≤ U64.max ∧
        p.1.val.length = self.modes.val.length ∧
        ∀ k < self.modes.val.length,
          (p.1.val[k]!).val = modeListSize (self.modes.val.drop (k + 1))))
  · unfold layout.FlatLayout.row_major_projection_loop0
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec U64 × U64 × Std.Usize × Option layout.LayoutError) =>
        st.2.2.1.val + if st.2.2.2.isNone then 1 else 0)
      (fun st => st.2.2.1.val ≤ self.modes.val.length ∧
        (st.2.2.2 = some layout.LayoutError.ZeroExtent →
          ∃ k < self.modes.val.length,
            (self.modes.val[k]!).shape.val = 0 ∧
            (∀ j, k + 1 ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
            modeListSize (self.modes.val.drop (k + 1)) ≤ U64.max) ∧
        (st.2.2.2 = some layout.LayoutError.Overflow →
          ∃ k < self.modes.val.length,
            (∀ j, k ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
            modeListSize (self.modes.val.drop (k + 1)) ≤ U64.max ∧
            U64.max < modeListSize (self.modes.val.drop k)) ∧
        (∀ e, st.2.2.2 = some e → e = layout.LayoutError.ZeroExtent ∨ e = layout.LayoutError.Overflow) ∧
        (st.2.2.2 = none →
          st.1.val.length = self.modes.val.length ∧
          st.2.1.val = modeListSize (self.modes.val.drop st.2.2.1.val) ∧
          (∀ j, st.2.2.1.val ≤ j → j < self.modes.val.length → ModeOk (self.modes.val[j]!)) ∧
          ∀ k, st.2.2.1.val ≤ k → k < self.modes.val.length →
            (st.1.val[k]!).val = modeListSize (self.modes.val.drop (k + 1))))
    · rintro ⟨srcs, stride, k, err⟩ ⟨hk, hez, heo, hkind, hinv⟩
      dsimp only at hk hez heo hkind hinv ⊢
      unfold layout.FlatLayout.row_major_projection_loop0.body
      by_cases hgt0 : k > 0#usize
      swap
      · have hk0 : k.val = 0 := by
          have := mt (UScalar.lt_equiv 0#usize k).mpr hgt0; change ¬(0 < k.val) at this; omega
        simp only [hgt0, ↓reduceIte, WP.spec_ok]
        refine ⟨hez, heo, hkind, fun hn => ?_⟩
        obtain ⟨hslen, hstr, hok_j, hsrcs⟩ := hinv hn
        rw [hk0, List.drop_zero] at hstr
        refine ⟨fun m hm => ?_, by rw [← hstr]; exact u64_val_le_max stride, hslen,
          fun j hj => hsrcs j (by omega) hj⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok_j j (by omega) hj
        rwa [getElem!_pos self.modes.val j hj] at this
      have hk_pos : 0 < k.val := (UScalar.lt_equiv 0#usize k).mp hgt0
      simp only [hgt0, ↓reduceIte]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨hez, heo, hkind, fun h => (nomatch h)⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        obtain ⟨hslen, hstr, hok_j, hsrcs⟩ := hinv rfl
        step as ⟨k1, hk1⟩
        have hk1_lt : k1.val < self.modes.val.length := by omega
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[k1.val]! = m := by rw [getElem!_pos self.modes.val k1.val hk1_lt, hm]
        by_cases hz : m.shape = 0#u64
        · simp only [hz, ↓reduceIte, WP.spec_ok]
          refine ⟨by omega, fun _ => ?_, fun h => (nomatch h),
            fun e he => Or.inl (Option.some.inj he).symm, fun h => (nomatch h), by simp; omega⟩
          refine ⟨k1.val, hk1_lt, ?_, fun j hj1 hj2 => hok_j j (by omega) hj2, ?_⟩
          · rw [hmv, hz]; rfl
          · rw [show k1.val + 1 = k.val by omega, ← hstr]; exact u64_val_le_max stride
        · have hm_pos : 0 < m.shape.val := by
            by_contra h0; apply hz; apply UScalar.eq_of_val_eq; change m.shape.val = 0; omega
          simp only [hz, ↓reduceIte]
          step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
          simp only [lift, bind_ok]
          cases hmul : U64.checked_mul stride m.shape with
          | none =>
            rw [WP.spec_ok]; dsimp only
            refine ⟨by omega, fun h => (nomatch h), fun _ => ?_,
              fun e he => Or.inr (Option.some.inj he).symm, fun h => (nomatch h), by simp; omega⟩
            have hgt := u64_checked_mul_none hmul
            rw [hstr, show k.val = k1.val + 1 by omega, Nat.mul_comm,
              ← hmv, ← modeListSize_drop_eq self.modes.val hk1_lt] at hgt
            refine ⟨k1.val, hk1_lt, fun j hj1 hj2 => ?_, ?_, hgt⟩
            · rcases Nat.eq_or_lt_of_le hj1 with rfl | hlt_j
              · rw [hmv]; exact hm_pos
              · exact hok_j j (by omega) hj2
            · rw [show k1.val + 1 = k.val by omega, ← hstr]; exact u64_val_le_max stride
          | some next =>
            have hnext := u64_checked_mul_some hmul
            rw [WP.spec_ok]; dsimp only
            refine ⟨by omega, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
              fun _ => ?_, by simp; omega⟩
            rw [hback, alloc.vec.Vec.set_val_eq]
            have hset_len : (srcs.val.set k1.val stride).length = self.modes.val.length := by
              rw [List.length_set, hslen]
            refine ⟨hset_len, ?_, ?_, ?_⟩
            · rw [hnext, hstr, show k.val = k1.val + 1 by omega, Nat.mul_comm,
                ← hmv, ← modeListSize_drop_eq self.modes.val hk1_lt]
            · intro j hj1 hj2
              rcases Nat.eq_or_lt_of_le hj1 with rfl | hlt_j
              · rw [hmv]; exact hm_pos
              · exact hok_j j (by omega) hj2
            · intro j hj1 hj2
              rcases Nat.eq_or_lt_of_le hj1 with rfl | hlt_j
              · rw [getElem!_pos _ k1.val (by omega),
                  List.getElem_set_self (by omega), hstr, show k.val = k1.val + 1 by omega]
              · rw [getElem!_pos _ j (by omega),
                  List.getElem_set_ne (by omega) (by omega), ← getElem!_pos srcs.val j (by omega)]
                exact hsrcs j (by omega) hj2
    · refine ⟨by rw [alloc.vec.Vec.len_val], fun h => (nomatch h), fun h => (nomatch h),
        fun _ h => (nomatch h), fun _ => ?_⟩
      refine ⟨hs0_len, ?_, fun j hj1 hj2 => by rw [alloc.vec.Vec.len_val] at hj1; omega,
        fun j hj1 hj2 => by rw [alloc.vec.Vec.len_val] at hj1; omega⟩
      rw [alloc.vec.Vec.len_val, show self.modes.length = self.modes.val.length from rfl,
        List.drop_length]
      rfl
  · rintro ⟨src_strides1, err0⟩ ⟨hez0, heo0, hkind0, hgood0⟩
    cases err0 with
    | some e =>
      rcases hkind0 e rfl with rfl | rfl
      · change ok (core.result.Result.Err layout.LayoutError.ZeroExtent) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact hez0 rfl
      · change ok (core.result.Result.Err layout.LayoutError.Overflow) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact Or.inl (heo0 rfl)
    | none =>
      obtain ⟨hok, hsz_self_le, hsrc_len, hsrc_eq⟩ := hgood0 rfl
      dsimp only at hsrc_len hsrc_eq
      dsimp only
      apply WP.spec_bind
        (alloc.vec.from_elem_global_spec core.clone.CloneU64 1#u64 (Slice.len axes) rfl)
      intro dst0 ⟨hdst0_eq, _⟩
      have hd0_len : dst0.val.length = axes.val.length := by
        rw [hdst0_eq, List.length_replicate, Slice.len_val]
      apply WP.spec_bind (Pₘ := fun (t : Option layout.LayoutError × alloc.vec.Vec U64 × U64) =>
        (t.1 = some layout.LayoutError.OutOfBounds →
          ∃ j < axes.val.length,
            self.modes.val.length ≤ (axes.val[j]!).val ∧
            (∀ i, j + 1 ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
            modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!) ≤ U64.max) ∧
        (t.1 = some layout.LayoutError.Overflow →
          ∃ j < axes.val.length,
            (∀ i, j ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
            modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!) ≤ U64.max ∧
            U64.max < modeListSize ((axes.val.drop j).map fun a => self.modes.val[a.val]!)) ∧
        (∀ e, t.1 = some e → e = layout.LayoutError.OutOfBounds ∨ e = layout.LayoutError.Overflow) ∧
        (t.1 = none →
          (∀ a ∈ axes.val, a.val < self.modes.val.length) ∧
          t.2.1.val.length = axes.val.length ∧
          t.2.2.val = modeListSize (axes.val.map fun a => self.modes.val[a.val]!) ∧
          ∀ j < axes.val.length,
            (t.2.1.val[j]!).val =
              modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!)))
      · unfold layout.FlatLayout.row_major_projection_loop1
        apply loop.spec_decr_nat
          (fun (st : Option layout.LayoutError × alloc.vec.Vec U64 × U64 × Std.Usize) =>
            st.2.2.2.val + if st.1.isNone then 1 else 0)
          (fun st => st.2.2.2.val ≤ axes.val.length ∧
            (st.1 = some layout.LayoutError.OutOfBounds →
              ∃ j < axes.val.length,
                self.modes.val.length ≤ (axes.val[j]!).val ∧
                (∀ i, j + 1 ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
                modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!) ≤ U64.max) ∧
            (st.1 = some layout.LayoutError.Overflow →
              ∃ j < axes.val.length,
                (∀ i, j ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
                modeListSize ((axes.val.drop (j + 1)).map fun a => self.modes.val[a.val]!) ≤ U64.max ∧
                U64.max < modeListSize ((axes.val.drop j).map fun a => self.modes.val[a.val]!)) ∧
            (∀ e, st.1 = some e → e = layout.LayoutError.OutOfBounds ∨ e = layout.LayoutError.Overflow) ∧
            (st.1 = none →
              st.2.1.val.length = axes.val.length ∧
              st.2.2.1.val = modeListSize ((axes.val.drop st.2.2.2.val).map fun a => self.modes.val[a.val]!) ∧
              (∀ i, st.2.2.2.val ≤ i → i < axes.val.length → (axes.val[i]!).val < self.modes.val.length) ∧
              ∀ i, st.2.2.2.val ≤ i → i < axes.val.length →
                (st.2.1.val[i]!).val =
                  modeListSize ((axes.val.drop (i + 1)).map fun a => self.modes.val[a.val]!)))
        · rintro ⟨err1, dsts, dsz, j⟩ ⟨hj, heo1, hov1, hkind1, hinv1⟩
          dsimp only at hj heo1 hov1 hkind1 hinv1 ⊢
          unfold layout.FlatLayout.row_major_projection_loop1.body
          by_cases hgt0 : j > 0#usize
          swap
          · have hj0 : j.val = 0 := by
              have := mt (UScalar.lt_equiv 0#usize j).mpr hgt0; change ¬(0 < j.val) at this; omega
            simp only [hgt0, ↓reduceIte, WP.spec_ok]
            refine ⟨heo1, hov1, hkind1, fun hn => ?_⟩
            obtain ⟨hdlen, hdsz, hbnd, hdsts⟩ := hinv1 hn
            rw [hj0, List.drop_zero] at hdsz
            refine ⟨fun a ha => ?_, hdlen, hdsz, fun i hi => hdsts i (by omega) hi⟩
            obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
            have := hbnd i (by omega) hi
            rwa [getElem!_pos axes.val i hi] at this
          have hj_pos : 0 < j.val := (UScalar.lt_equiv 0#usize j).mp hgt0
          simp only [hgt0, ↓reduceIte]
          cases err1 with
          | some e =>
            simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
              WP.spec_ok]
            exact ⟨heo1, hov1, hkind1, fun h => (nomatch h)⟩
          | none =>
            simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
            obtain ⟨hdlen, hdsz, hbnd, hdsts⟩ := hinv1 rfl
            step as ⟨j1, hj1⟩
            have hj1_lt : j1.val < axes.val.length := by omega
            step with Slice.index_usize_spec as ⟨axis, haxis⟩
            have hax_get : axes.val[j1.val]! = axis := by rw [getElem!_pos axes.val j1.val hj1_lt, haxis]
            have hax_mem : axis ∈ axes.val := by rw [haxis]; exact List.getElem_mem hj1_lt
            by_cases hoob : axis ≥ alloc.vec.Vec.len self.modes
            · have hge : self.modes.val.length ≤ axis.val := by
                have := (UScalar.le_equiv (alloc.vec.Vec.len self.modes) axis).mp hoob
                rwa [alloc.vec.Vec.len_val] at this
              simp only [hoob, ↓reduceIte, WP.spec_ok]
              refine ⟨by omega, fun _ => ?_, fun h => (nomatch h),
                fun e he => Or.inl (Option.some.inj he).symm, fun h => (nomatch h), by simp; omega⟩
              refine ⟨j1.val, hj1_lt, by rwa [hax_get], fun i hi1 hi2 => hbnd i (by omega) hi2, ?_⟩
              rw [show j1.val + 1 = j.val by omega, ← hdsz]; exact u64_val_le_max dsz
            · have hax_lt : axis.val < self.modes.val.length := by
                have := mt (UScalar.le_equiv (alloc.vec.Vec.len self.modes) axis).mpr hoob
                rw [alloc.vec.Vec.len_val] at this
                change ¬(self.modes.val.length ≤ axis.val) at this; omega
              simp only [hoob, ↓reduceIte]
              step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
              step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
              have hmv : self.modes.val[axis.val]! = m := by rw [getElem!_pos self.modes.val axis.val hax_lt, hm]
              simp only [lift, bind_ok]
              have hdrop_map :
                  (axes.val.drop j1.val).map (fun a => self.modes.val[a.val]!) =
                    m :: (axes.val.drop (j1.val + 1)).map (fun a => self.modes.val[a.val]!) := by
                rw [List.drop_eq_getElem_cons hj1_lt, List.map_cons, ← getElem!_pos axes.val j1.val hj1_lt,
                  hax_get, hmv]
              cases hmul : U64.checked_mul dsz m.shape with
              | none =>
                rw [WP.spec_ok]; dsimp only
                refine ⟨by omega, fun h => (nomatch h), fun _ => ?_,
                  fun e he => Or.inr (Option.some.inj he).symm, fun h => (nomatch h), by simp; omega⟩
                have hgt := u64_checked_mul_none hmul
                rw [hdsz, show j.val = j1.val + 1 by omega, Nat.mul_comm,
                  ← modeListSize_cons, ← hdrop_map] at hgt
                refine ⟨j1.val, hj1_lt, fun i hi1 hi2 => ?_, ?_, hgt⟩
                · rcases Nat.eq_or_lt_of_le hi1 with rfl | hlt_i
                  · rw [hax_get]; exact hax_lt
                  · exact hbnd i (by omega) hi2
                · rw [show j1.val + 1 = j.val by omega, ← hdsz]; exact u64_val_le_max dsz
              | some next =>
                have hnext := u64_checked_mul_some hmul
                rw [WP.spec_ok]; dsimp only
                refine ⟨by omega, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
                  fun _ => ?_, by simp; omega⟩
                rw [hback, alloc.vec.Vec.set_val_eq]
                have hset_len : (dsts.val.set j1.val dsz).length = axes.val.length := by
                  rw [List.length_set, hdlen]
                refine ⟨hset_len, ?_, ?_, ?_⟩
                · rw [hnext, hdsz, show j.val = j1.val + 1 by omega, Nat.mul_comm,
                    ← modeListSize_cons, ← hdrop_map]
                · intro i hi1 hi2
                  rcases Nat.eq_or_lt_of_le hi1 with rfl | hlt_i
                  · rw [hax_get]; exact hax_lt
                  · exact hbnd i (by omega) hi2
                · intro i hi1 hi2
                  rcases Nat.eq_or_lt_of_le hi1 with rfl | hlt_i
                  · rw [getElem!_pos _ j1.val (by omega),
                      List.getElem_set_self (by omega), hdsz, show j.val = j1.val + 1 by omega]
                  · rw [getElem!_pos _ i (by omega),
                      List.getElem_set_ne (by omega) (by omega), ← getElem!_pos dsts.val i (by omega)]
                    exact hdsts i (by omega) hi2
        · refine ⟨by rw [Slice.len_val], fun h => (nomatch h), fun h => (nomatch h),
            fun _ h => (nomatch h), fun _ => ?_⟩
          refine ⟨hd0_len, ?_, fun i hi1 hi2 => by rw [Slice.len_val] at hi1; omega,
            fun i hi1 hi2 => by rw [Slice.len_val] at hi1; omega⟩
          rw [Slice.len_val, show axes.length = axes.val.length from rfl, List.drop_length]
          rfl
      · rintro ⟨err1, dst_strides1, dst_size⟩ ⟨heo1, hov1, hkind1, hgood1⟩
        cases err1 with
        | some e =>
          rcases hkind1 e rfl with rfl | rfl
          · change ok (core.result.Result.Err layout.LayoutError.OutOfBounds) ⦃ _ ⦄
            rw [WP.spec_ok]
            exact ⟨hok, hsz_self_le, heo1 rfl⟩
          · change ok (core.result.Result.Err layout.LayoutError.Overflow) ⦃ _ ⦄
            rw [WP.spec_ok]
            exact Or.inr ⟨hok, hsz_self_le, hov1 rfl⟩
        | none =>
          obtain ⟨hbnd, hdst_len, hdsz_eq, hdst_eq⟩ := hgood1 rfl
          dsimp only at hdst_len hdsz_eq hdst_eq
          apply WP.spec_bind (Pₘ := fun (entries : alloc.vec.Vec layout.ProjectionAxis) =>
            entries.val.length = axes.val.length ∧
            ∀ i < axes.val.length,
              (entries.val[i]!).shape = (self.modes.val[(axes.val[i]!).val]!).shape ∧
              (entries.val[i]!).src_stride.val =
                modeListSize (self.modes.val.drop ((axes.val[i]!).val + 1)) ∧
              (entries.val[i]!).dst_stride.val =
                modeListSize ((axes.val.drop (i + 1)).map fun a => self.modes.val[a.val]!))
          · unfold layout.FlatLayout.row_major_projection_loop2
            apply loop.spec_decr_nat
              (fun (st : alloc.vec.Vec layout.ProjectionAxis × Std.Usize) => axes.val.length - st.2.val)
              (fun st => st.2.val ≤ axes.val.length ∧
                st.1.val.length = st.2.val ∧
                ∀ i < st.2.val,
                  (st.1.val[i]!).shape = (self.modes.val[(axes.val[i]!).val]!).shape ∧
                  (st.1.val[i]!).src_stride.val =
                    modeListSize (self.modes.val.drop ((axes.val[i]!).val + 1)) ∧
                  (st.1.val[i]!).dst_stride.val =
                    modeListSize ((axes.val.drop (i + 1)).map fun a => self.modes.val[a.val]!))
            · rintro ⟨entries, i⟩ ⟨hi, helen, he_eq⟩
              dsimp only at hi helen he_eq ⊢
              unfold layout.FlatLayout.row_major_projection_loop2.body
              by_cases hlt : i.val < axes.val.length
              swap
              · have hnot : ¬(i < Slice.len axes) := fun h => hlt (by
                  have := (UScalar.lt_equiv i (Slice.len axes)).mp h; rwa [Slice.len_val] at this)
                simp only [hnot, ↓reduceIte, WP.spec_ok]
                exact ⟨by omega, fun k hk => he_eq k (by omega)⟩
              have hlt_sl : i < Slice.len axes :=
                (UScalar.lt_equiv i (Slice.len axes)).mpr (by rw [Slice.len_val]; exact hlt)
              simp only [hlt_sl, ↓reduceIte]
              step with Slice.index_usize_spec as ⟨axis, haxis⟩
              have hax_get : axes.val[i.val]! = axis := by rw [getElem!_pos axes.val i.val hlt, haxis]
              have hax_lt : axis.val < self.modes.val.length :=
                hbnd axis (by rw [haxis]; exact List.getElem_mem hlt)
              step with alloc.vec.Vec.index_usize_spec as ⟨s_str, hs_str⟩
              step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
              step with alloc.vec.Vec.index_usize_spec as ⟨d_str, hd_str⟩
              have hpush_room : entries.val.length < Usize.max := by have := axes.property; omega
              step with alloc.vec.Vec.push_spec as ⟨entries1, hentries1⟩
              have hi_room : i.val + 1 ≤ Usize.max := by have := axes.property; omega
              step as ⟨i1, hi1⟩
              refine ⟨by omega, by rw [hentries1, List.length_append]; simp; omega, fun k hk => ?_, by omega⟩
              rcases Nat.lt_or_ge k i.val with h | h
              · rw [hentries1, getElem!_pos _ k (by rw [List.length_append]; simp; omega),
                  List.getElem_append_left (by omega), ← getElem!_pos entries.val k (by omega)]
                exact he_eq k h
              · have hkeq : k = i.val := by omega
                subst hkeq
                rw [hentries1, getElem!_pos _ i.val (by rw [List.length_append]; simp; omega),
                  List.getElem_append_right (by omega)]
                simp only [helen, Nat.sub_self, List.getElem_singleton, hax_get]
                refine ⟨?_, ?_, ?_⟩
                · rw [getElem!_pos self.modes.val axis.val hax_lt, hm]
                · rw [← hsrc_eq axis.val hax_lt, getElem!_pos src_strides1.val axis.val (by omega), hs_str]
                · rw [← hdst_eq i.val hlt, getElem!_pos dst_strides1.val i.val (by omega), hd_str]
            · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity], fun _ h => absurd h (Nat.not_lt_zero _)⟩
          · rintro entries1 ⟨helen, he_eq⟩
            rw [WP.spec_ok]
            have haxes_ok : ∀ a ∈ entries1.val, 0 < a.src_stride.val ∧ 0 < a.shape.val := by
              intro a ha
              obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
              have hi' : i < axes.val.length := by omega
              obtain ⟨hsh, hsrc, _⟩ := he_eq i hi'
              rw [getElem!_pos entries1.val i hi] at hsh hsrc
              have hax_lt : (axes.val[i]!).val < self.modes.val.length :=
                hbnd _ (by rw [getElem!_pos axes.val i hi']; exact List.getElem_mem hi')
              refine ⟨?_, ?_⟩
              · rw [hsrc]
                exact modeListSize_pos_of_ok _ (fun x hx => hok x (List.mem_of_mem_drop hx))
              · rw [hsh, getElem!_pos self.modes.val _ hax_lt]
                exact hok _ (List.getElem_mem hax_lt)
            have hfold_eq_size : ∀ (k : ℕ), k ≤ axes.val.length →
                (entries1.val.drop k).foldl (fun acc a => acc * a.shape.val) 1 =
                  modeListSize ((axes.val.drop k).map fun a => self.modes.val[a.val]!) := by
              have hmap_sh : entries1.val.map (fun a => a.shape) =
                  (axes.val.map fun a => self.modes.val[a.val]!).map (fun m => m.shape) := by
                apply List.ext_getElem (by simp [helen])
                intro i h1 h2
                have hi' : i < axes.val.length := by simpa [helen] using h1
                simp only [List.getElem_map]
                have := (he_eq i hi').1
                rwa [getElem!_pos entries1.val i (by omega), getElem!_pos axes.val i hi'] at this
              have hfold_map : ∀ (xs : List layout.ProjectionAxis) (ms : List layout.Mode),
                  xs.map (fun a => a.shape) = ms.map (fun m => m.shape) →
                  xs.foldl (fun acc a => acc * a.shape.val) 1 = modeListSize ms := by
                intro xs ms hsh
                unfold modeListSize
                have hgen : ∀ (a : ℕ),
                    xs.foldl (fun acc x => acc * x.shape.val) a =
                      ms.foldl (fun acc m => acc * m.shape.val) a := by
                  induction xs generalizing ms with
                  | nil =>
                    cases ms with
                    | nil => intro _; rfl
                    | cons _ _ => simp at hsh
                  | cons x xs ih =>
                    cases ms with
                    | nil => simp at hsh
                    | cons m ms =>
                      simp only [List.map_cons, List.cons.injEq] at hsh
                      intro a
                      simp only [List.foldl_cons, hsh.1]
                      exact ih ms hsh.2 _
                exact hgen 1
              intro k _
              apply hfold_map
              rw [List.map_drop, List.map_drop, List.map_drop, hmap_sh]
            have hspan_add1 : projectSpanSum entries1.val + 1 = dst_size.val := by
              have htel := row_major_projectSpanSum_add_one entries1.val entries1.val.length le_rfl (fun i hi => by
                have hi' : i < axes.val.length := by omega
                have hax_lt : (axes.val[i]!).val < self.modes.val.length :=
                  hbnd _ (by rw [getElem!_pos axes.val i hi']; exact List.getElem_mem hi')
                obtain ⟨hsh, _, hdst⟩ := he_eq i hi'
                refine ⟨?_, ?_⟩
                · rw [hsh, getElem!_pos self.modes.val _ hax_lt]
                  exact hok _ (List.getElem_mem hax_lt)
                · rw [hdst, hfold_eq_size (i + 1) (by omega)])
              rw [List.take_length, List.drop_length, List.foldl_nil] at htel
              have h0 := hfold_eq_size 0 (Nat.zero_le _)
              rw [List.drop_zero, List.drop_zero] at h0
              rw [h0, ← hdsz_eq] at htel
              exact htel
            have hproj_ok : AxisProjectionOk { axes := entries1, codomain_size := dst_size } :=
              ⟨haxes_ok, by change projectSpanSum entries1.val < dst_size.val; omega, u64_val_le_max dst_size⟩
            exact ⟨hok, hsz_self_le, hbnd, hproj_ok, helen, hdsz_eq, he_eq⟩

end Rime.Cute
