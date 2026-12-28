import Rime.Cute.Algebra

/-!
# Flat CuTe layout composition, logical divide, and logical product (`rime_cute::layout`)

Unbounded Lean 4 proofs over the Aeneas-extracted composition and partitioning operations in
`rime_cute::layout`:
- `flat_layout_compose_spec`: on `Ok res`, `FlatLayoutOk self ∧ FlatLayoutOk rhs ∧ FlatLayoutOk res`,
  `0 < res.modes.length`, `size(res) = size(rhs)`, and the fundamental CuTe composition law
  `crd2idx(res, i) = crd2idx(self, crd2idx(rhs, i))` holds for every `i < size(rhs)` — proved
  both on the fast zero-carry path (via mixed-radix digit non-interference) and on the carry
  fallback (`matches_composition`).
- `flat_layout_logical_divide_spec`: on `Ok (tile, rest)`, there exists a valid complement `comp`
  of `tiler` up to `size(self)` with `DisjointTiling (posModes tiler) comp (posModeSize tiler * size comp)`
  and `size(self) ≤ posModeSize(tiler) * size(comp)`, such that `size(tile) = size(tiler)`,
  `size(rest) = size(comp)`, and for every `i < size(tiler)` and `j < size(comp)`:
  `crd2idx(tile, i) + crd2idx(rest, j) = crd2idx(self, crd2idx(tiler, i) + crd2idx(comp, j))`.
- `flat_layout_logical_product_spec`: on `Ok (a, rep)`, `a = self`, `size(rep) = size(tiler)`,
  and there exists a valid complement `comp` of `self` up to `size(self) * cosize(tiler)` such that
  `DisjointTiling (posModes self) comp (posModeSize self * size comp)`, `cosize(tiler) ≤ size(comp)`,
  `crd2idx(rep, j) = crd2idx(comp, crd2idx(tiler, j))` for every `j < size(tiler)`, and tiles at
  distinct `tiler` offsets are strictly disjoint.
-/

open Aeneas Aeneas.Std Result rime_cute Rime.Canon

namespace Rime.Cute

/-! ## Mixed-radix digit non-interference lemmas -/

/-- The `j`-th mixed-radix digit of `x` in `base`: `(x / ∏_{k < j} base[k].shape) % base[j].shape`. -/
def radixDigit (base : List layout.Mode) (j : ℕ) (x : ℕ) : ℕ :=
  (x / modeListSize (base.take j)) % (base[j]!).shape.val

/-- Total maximum usage of the `j`-th mixed-radix digit of `base` across a list of modes `ms`. -/
def digitUsed (base : List layout.Mode) (j : ℕ) : List layout.Mode → ℕ
  | [] => 0
  | m :: ms => (m.shape.val - 1) * radixDigit base j m.stride.val + digitUsed base j ms

private theorem digitUsed_append (base : List layout.Mode) (j : ℕ) (l₁ l₂ : List layout.Mode) :
    digitUsed base j (l₁ ++ l₂) = digitUsed base j l₁ + digitUsed base j l₂ := by
  induction l₁ with
  | nil => simp [digitUsed]
  | cons m xs ih => simp [digitUsed, ih, Nat.add_assoc]

private theorem crd2idxPrefix_zero (ms : List layout.Mode) (n : ℕ) :
    crd2idxPrefix ms 0 n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold crd2idxPrefix
    rw [ih, Nat.zero_div]
    simp [Nat.zero_mod]

private theorem radixDigit_zero (base : List layout.Mode) (j : ℕ) :
    radixDigit base j 0 = 0 := by
  unfold radixDigit
  simp

private theorem modeListSize_take_mono (ms : List layout.Mode)
    (hok : ∀ m ∈ ms, ModeOk m) {a b : ℕ} (hab : a ≤ b) :
    modeListSize (ms.take a) ≤ modeListSize (ms.take b) := by
  induction hab with
  | refl => exact le_rfl
  | @step k hle ih =>
    by_cases hk : k < ms.length
    · rw [modeListSize_take_succ ms hk]
      have hmk : ModeOk (ms[k]!) := by
        rw [getElem!_pos ms k hk]; exact hok _ (List.getElem_mem hk)
      have hmul : modeListSize (ms.take k) * 1 ≤ modeListSize (ms.take k) * (ms[k]!).shape.val :=
        Nat.mul_le_mul_left _ hmk
      omega
    · have ht1 : ms.take k = ms := List.take_of_length_le (by omega)
      have ht2 : ms.take (k + 1) = ms := List.take_of_length_le (by omega)
      rw [show ms.take (k + 1) = ms.take k by rw [ht1, ht2]]
      exact ih

private theorem div_sum_no_carry (base : List layout.Mode) (x y : ℕ)
    (hok : ∀ m ∈ base, ModeOk m)
    (hnc : ∀ j, j + 1 < base.length → radixDigit base j x + radixDigit base j y < (base[j]!).shape.val) :
    ∀ k, k < base.length →
      (x + y) / modeListSize (base.take k) =
        x / modeListSize (base.take k) + y / modeListSize (base.take k) := by
  intro k
  induction k with
  | zero => intro _; simp [modeListSize]
  | succ k ih =>
    intro hlt
    have hk_lt : k + 1 < base.length := hlt
    have hprev := ih (by omega)
    have hmk_ok : ModeOk (base[k]!) := by
      rw [getElem!_pos base k (by omega)]
      exact hok _ (List.getElem_mem (by omega))
    have hr_pos : 0 < (base[k]!).shape.val := hmk_ok
    rw [modeListSize_take_succ base (by omega), ← Nat.div_div_eq_div_mul,
      ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, hprev]
    set P := modeListSize (base.take k)
    set r := (base[k]!).shape.val
    have hdx_dy : x / P % r + y / P % r < r := hnc k hk_lt
    have hx_split := Nat.div_add_mod (x / P) r
    have hy_split := Nat.div_add_mod (y / P) r
    have hsum : x / P + y / P = r * (x / P / r + y / P / r) + (x / P % r + y / P % r) := by
      calc x / P + y / P
        _ = (r * (x / P / r) + x / P % r) + (r * (y / P / r) + y / P % r) := by rw [hx_split, hy_split]
        _ = r * (x / P / r + y / P / r) + (x / P % r + y / P % r) := by ring
    rw [hsum, Nat.mul_add_div hr_pos, Nat.div_eq_of_lt hdx_dy, Nat.add_zero]

private theorem crd2idxPrefix_add_of_no_carry (base : List layout.Mode) (x y : ℕ)
    (hok : ∀ m ∈ base, ModeOk m)
    (hnc : ∀ j, j + 1 < base.length → radixDigit base j x + radixDigit base j y < (base[j]!).shape.val) :
    (∀ j, j + 1 < base.length → radixDigit base j (x + y) = radixDigit base j x + radixDigit base j y) ∧
      crd2idxPrefix base (x + y) base.length =
        crd2idxPrefix base x base.length + crd2idxPrefix base y base.length := by
  have hdiv := div_sum_no_carry base x y hok hnc
  have hdig : ∀ j, j + 1 < base.length →
      radixDigit base j (x + y) = radixDigit base j x + radixDigit base j y := by
    intro j hj
    unfold radixDigit
    rw [hdiv j (by omega)]
    set P := modeListSize (base.take j)
    set r := (base[j]!).shape.val
    have hdx_dy : x / P % r + y / P % r < r := hnc j hj
    have hx_split := Nat.div_add_mod (x / P) r
    have hy_split := Nat.div_add_mod (y / P) r
    have hsum : x / P + y / P = r * (x / P / r + y / P / r) + (x / P % r + y / P % r) := by
      calc x / P + y / P
        _ = (r * (x / P / r) + x / P % r) + (r * (y / P / r) + y / P % r) := by rw [hx_split, hy_split]
        _ = r * (x / P / r + y / P / r) + (x / P % r + y / P % r) := by ring
    rw [hsum, Nat.mul_add_mod, Nat.mod_eq_of_lt hdx_dy]
  refine ⟨hdig, ?_⟩
  have hpref : ∀ n ≤ base.length,
      crd2idxPrefix base (x + y) n = crd2idxPrefix base x n + crd2idxPrefix base y n := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ k ih =>
      intro hle
      unfold crd2idxPrefix
      rw [ih (by omega)]
      by_cases hlast : k + 1 = base.length
      · simp only [hlast, ↓reduceIte]
        rw [hdiv k (by omega)]
        ring
      · simp only [hlast, ↓reduceIte]
        have hdk := hdig k (by omega)
        unfold radixDigit at hdk
        rw [hdk]
        ring
  exact hpref base.length le_rfl

private theorem crd2idxPrefix_mul_of_no_carry (base : List layout.Mode) (c d : ℕ)
    (hok : ∀ m ∈ base, ModeOk m)
    (hnc : ∀ j, j + 1 < base.length → c * radixDigit base j d < (base[j]!).shape.val) :
    (∀ j, j + 1 < base.length → radixDigit base j (c * d) = c * radixDigit base j d) ∧
      crd2idxPrefix base (c * d) base.length = c * crd2idxPrefix base d base.length := by
  induction c with
  | zero =>
    refine ⟨fun j _ => by simp [radixDigit_zero], by simp [crd2idxPrefix_zero]⟩
  | succ k ih =>
    have hnc_k : ∀ j, j + 1 < base.length → k * radixDigit base j d < (base[j]!).shape.val := by
      intro j hj
      have h1 := hnc j hj
      have h2 : k * radixDigit base j d ≤ (k + 1) * radixDigit base j d :=
        Nat.mul_le_mul_right _ (Nat.le_succ k)
      omega
    obtain ⟨hdig_k, hcrd_k⟩ := ih hnc_k
    have hnc_add : ∀ j, j + 1 < base.length →
        radixDigit base j (k * d) + radixDigit base j d < (base[j]!).shape.val := by
      intro j hj
      rw [hdig_k j hj]
      have h1 := hnc j hj
      rw [Nat.succ_mul] at h1
      exact h1
    obtain ⟨hdig_s, hcrd_s⟩ := crd2idxPrefix_add_of_no_carry base (k * d) d hok hnc_add
    refine ⟨fun j hj => ?_, ?_⟩
    · rw [Nat.succ_mul, hdig_s j hj, hdig_k j hj, Nat.succ_mul]
    · rw [Nat.succ_mul, hcrd_s, hcrd_k, Nat.succ_mul]

private theorem crd2idxPrefix_crd2idxMod_of_no_carry (base src out : List layout.Mode)
    (hok : ∀ m ∈ base, ModeOk m)
    (hsok : ∀ m ∈ src, ModeOk m)
    (hlen : out.length = src.length)
    (hmatch : ∀ k < src.length,
      (out[k]!).shape = (src[k]!).shape ∧
      (out[k]!).stride.val = crd2idxPrefix base (src[k]!).stride.val base.length)
    (hnc : ∀ j, j + 1 < base.length → digitUsed base j src < (base[j]!).shape.val)
    (idx : ℕ) :
    (∀ j, j + 1 < base.length → radixDigit base j (crd2idxMod src idx) ≤ digitUsed base j src) ∧
      crd2idxPrefix base (crd2idxMod src idx) base.length = crd2idxMod out idx := by
  induction src generalizing out idx with
  | nil =>
    cases out with
    | nil =>
      refine ⟨fun j _ => by simp [crd2idxMod, crd2idxModPrefix, radixDigit_zero],
        by simp [crd2idxMod, crd2idxModPrefix, crd2idxPrefix_zero]⟩
    | cons _ _ => simp at hlen
  | cons s ss ih =>
    cases out with
    | nil => simp at hlen
    | cons o os =>
      have hs_ok : ModeOk s := hsok s (List.mem_cons_self ..)
      have hss_ok : ∀ m ∈ ss, ModeOk m := fun m hm => hsok m (List.mem_cons_of_mem s hm)
      have hm0 := hmatch 0 (by simp)
      simp only [List.getElem!_cons_zero] at hm0
      obtain ⟨hsh0, hst0⟩ := hm0
      have hlen' : os.length = ss.length := by simpa using hlen
      have hmatch' : ∀ k < ss.length,
          (os[k]!).shape = (ss[k]!).shape ∧
          (os[k]!).stride.val = crd2idxPrefix base (ss[k]!).stride.val base.length := by
        intro k hk
        have hm := hmatch (k + 1) (by simp; omega)
        simpa using hm
      have hnc_ss : ∀ j, j + 1 < base.length → digitUsed base j ss < (base[j]!).shape.val := by
        intro j hj
        have h1 := hnc j hj
        simp only [digitUsed] at h1
        omega
      set c := idx % s.shape.val
      have hc_le : c ≤ s.shape.val - 1 := by
        have hlt : idx % s.shape.val < s.shape.val := Nat.mod_lt idx hs_ok
        omega
      have hnc_head : ∀ j, j + 1 < base.length → c * radixDigit base j s.stride.val < (base[j]!).shape.val := by
        intro j hj
        have h1 := hnc j hj
        simp only [digitUsed] at h1
        have h2 : c * radixDigit base j s.stride.val ≤ (s.shape.val - 1) * radixDigit base j s.stride.val :=
          Nat.mul_le_mul_right _ hc_le
        omega
      obtain ⟨hdig_h, hcrd_h⟩ := crd2idxPrefix_mul_of_no_carry base c s.stride.val hok hnc_head
      obtain ⟨hdig_t, hcrd_t⟩ := ih os hss_ok hlen' hmatch' hnc_ss (idx / s.shape.val)
      have hnc_add : ∀ j, j + 1 < base.length →
          radixDigit base j (c * s.stride.val) + radixDigit base j (crd2idxMod ss (idx / s.shape.val)) <
            (base[j]!).shape.val := by
        intro j hj
        rw [hdig_h j hj]
        have ht := hdig_t j hj
        have h1 := hnc j hj
        simp only [digitUsed] at h1
        have h2 : c * radixDigit base j s.stride.val ≤ (s.shape.val - 1) * radixDigit base j s.stride.val :=
          Nat.mul_le_mul_right _ hc_le
        omega
      obtain ⟨hdig_sum, hcrd_sum⟩ :=
        crd2idxPrefix_add_of_no_carry base (c * s.stride.val) (crd2idxMod ss (idx / s.shape.val)) hok hnc_add
      refine ⟨fun j hj => ?_, ?_⟩
      · rw [crd2idxMod_cons, hdig_sum j hj, hdig_h j hj]
        have ht := hdig_t j hj
        have h2 : c * radixDigit base j s.stride.val ≤ (s.shape.val - 1) * radixDigit base j s.stride.val :=
          Nat.mul_le_mul_right _ hc_le
        simp only [digitUsed]
        omega
      · rw [crd2idxMod_cons, hcrd_sum, hcrd_h, hcrd_t, crd2idxMod_cons, hsh0, hst0]

private theorem posModeSize_le_modeListSize (ms : List layout.Mode)
    (hok : ∀ m ∈ ms, ModeOk m) :
    posModeSize ms ≤ modeListSize ms := by
  induction ms with
  | nil => simp [posModeSize, modeListSize]
  | cons m xs ih =>
    have hm : 0 < m.shape.val := hok m (List.mem_cons_self ..)
    have hxs := ih (fun x hx => hok x (List.mem_cons_of_mem m hx))
    rw [posModeSize_cons, modeListSize_cons]
    split_ifs
    · exact Nat.mul_le_mul_left _ hxs
    · calc 1 * posModeSize xs
        _ ≤ m.shape.val * posModeSize xs := Nat.mul_le_mul_right _ hm
        _ ≤ m.shape.val * modeListSize xs := Nat.mul_le_mul_left _ hxs

private theorem crd2idxPrefix_lt_cosize (ms : List layout.Mode) (idx : ℕ)
    (hok : ∀ m ∈ ms, ModeOk m) (hidx : idx < modeListSize ms) :
    crd2idxPrefix ms idx ms.length < modeListCosize ms := by
  have hok_j : ∀ j < ms.length, ModeOk (ms[j]!) := fun j hj => by
    rw [getElem!_pos ms j hj]; exact hok _ (List.getElem_mem hj)
  rw [← crd2idxMod_eq_crd2idx ms idx hok_j hidx]
  unfold modeListCosize
  have hle : ∀ (l : List layout.Mode) (k : ℕ), (∀ m ∈ l, ModeOk m) →
      crd2idxMod l k ≤ modeListSpanSum l := by
    intro l
    induction l with
    | nil => intro _ _; simp [crd2idxMod, crd2idxModPrefix, modeListSpanSum]
    | cons m xs ih =>
      intro k hokl
      have hm : 0 < m.shape.val := hokl m (List.mem_cons_self ..)
      have hxs : ∀ x ∈ xs, ModeOk x := fun x hx => hokl x (List.mem_cons_of_mem m hx)
      rw [crd2idxMod_cons]
      have hsp_cons : modeListSpanSum (m :: xs) = (m.shape.val - 1) * m.stride.val + modeListSpanSum xs := by
        have hfold : ∀ (ys : List layout.Mode) (a : ℕ),
            ys.foldl (fun acc y => acc + (y.shape.val - 1) * y.stride.val) a =
              a + ys.foldl (fun acc y => acc + (y.shape.val - 1) * y.stride.val) 0 := by
          intro ys
          induction ys with
          | nil => intro a; simp
          | cons y ys' ihy =>
            intro a
            simp only [List.foldl_cons, Nat.zero_add]
            rw [ihy (a + (y.shape.val - 1) * y.stride.val), ihy ((y.shape.val - 1) * y.stride.val),
              Nat.add_assoc]
        unfold modeListSpanSum
        simp only [List.foldl_cons, Nat.zero_add]
        exact hfold xs ((m.shape.val - 1) * m.stride.val)
      rw [hsp_cons]
      have hmod_le : k % m.shape.val ≤ m.shape.val - 1 := by
        have := Nat.mod_lt k hm; omega
      have h1 : k % m.shape.val * m.stride.val ≤ (m.shape.val - 1) * m.stride.val :=
        Nat.mul_le_mul_right _ hmod_le
      have h2 := ih (k / m.shape.val) hxs
      omega
  have := hle ms idx hok
  omega

private theorem pow2_lt_64_bound {n : ℕ} (h : 2 ^ n < 2 ^ 64) : n < 64 := by
  by_contra hge
  have hle : 64 ≤ n := by omega
  have hpow : 2 ^ 64 ≤ 2 ^ n := Nat.pow_le_pow_right (by omega) hle
  omega

/-! ## Small helper specs (`clone`, `beside`, `digits`) -/

private theorem clone_modes_spec (v : alloc.vec.Vec layout.Mode) :
    alloc.vec.CloneVec.clone layout.Mode.Insts.CoreCloneClone v ⦃ r => r = v ⦄ := by
  unfold alloc.vec.CloneVec.clone layout.Mode.Insts.CoreCloneClone layout.Mode.Insts.CoreCloneClone.clone
  step with Slice.clone_spec (fun _ _ => rfl) as ⟨s', hs'⟩
  cases v; dsimp only at hs' ⊢; rw [hs']

private theorem extend_modes_spec (v : alloc.vec.Vec layout.Mode) (s : Slice layout.Mode)
    (h : v.length + s.length ≤ Usize.max) :
    alloc.vec.Vec.extend_from_slice layout.Mode.Insts.CoreCloneClone v s ⦃ r =>
      r.val = v.val ++ s.val ⦄ := by
  unfold alloc.vec.Vec.extend_from_slice layout.Mode.Insts.CoreCloneClone layout.Mode.Insts.CoreCloneClone.clone
  simp only [h, ↓reduceDIte]
  step with List.clone_spec (fun _ _ => rfl) as ⟨s', hs', _⟩
  simp [hs']

private theorem flat_layout_clone_spec (self : layout.FlatLayout) :
    layout.FlatLayout.Insts.CoreCloneClone.clone self ⦃ r => r = self ⦄ := by
  unfold layout.FlatLayout.Insts.CoreCloneClone.clone
  step with clone_modes_spec as ⟨v, hv⟩
  cases self; dsimp only at hv ⊢; rw [hv]

private theorem flat_layout_beside_spec (self other : layout.FlatLayout)
    (h : self.modes.length + other.modes.length ≤ Usize.max) :
    layout.FlatLayout.beside self other ⦃ r =>
      r.modes.val = self.modes.val ++ other.modes.val ⦄ := by
  unfold layout.FlatLayout.beside
  step with clone_modes_spec as ⟨v, hv⟩
  have hderef : (alloc.vec.Vec.deref other.modes).val = other.modes.val := by
    simp [alloc.vec.Vec.deref]
  have hfit : v.length + (alloc.vec.Vec.deref other.modes).length ≤ Usize.max := by
    change v.val.length + (alloc.vec.Vec.deref other.modes).val.length ≤ Usize.max
    rw [hv, hderef]; exact h
  step with extend_modes_spec v (alloc.vec.Vec.deref other.modes) hfit as ⟨v1, hv1⟩
  rw [hv1, hv, hderef]

private theorem flat_layout_digits_spec (self : layout.FlatLayout) :
    layout.FlatLayout.digits self ⦃ d =>
      d.carry = false ∧ d.used.val = List.replicate self.modes.length 0#u64 ⦄ := by
  unfold layout.FlatLayout.digits
  apply WP.spec_bind
    (alloc.vec.from_elem_global_spec core.clone.CloneU64 0#u64 (alloc.vec.Vec.len self.modes) rfl)
  intro v ⟨hv_eq, _⟩
  simp only [WP.spec_ok, true_and]
  rw [hv_eq, alloc.vec.Vec.len_val]

/-! ## `first_run`, `occupy`, `compose_mode`, `compose_axes`, `matches_composition` -/

private theorem first_run_spec (self : layout.FlatLayout) (mode : layout.Mode)
    (hok : FlatLayoutOk self) (hgt1 : 1 < mode.shape.val) :
    layout.FlatLayout.first_run self mode ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok run =>
          1 < run.shape.val ∧ run.shape.val ≤ mode.shape.val ∧
            run.shape.val ∣ mode.shape.val ∧
            run.stride.val = crd2idxPrefix self.modes.val mode.stride.val self.modes.length ⦄ := by
  unfold layout.FlatLayout.first_run
  apply WP.spec_bind (flat_layout_crd2idx_spec self mode.stride)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok stride_val =>
    obtain ⟨_, hstride_eq, _⟩ := hr
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.Mode × U64) =>
      p.1 = self.modes ∧ 1 < p.2.val ∧ p.2.val ≤ mode.shape.val)
    · unfold layout.FlatLayout.first_run_loop0
      apply loop.spec_decr_nat
        (fun (st : U64 × U64 × Std.Usize) => self.modes.length - st.2.2.val)
        (fun st => st.2.2.val < Usize.max ∧ 1 < st.1.val ∧ st.1.val ≤ mode.shape.val)
      · rintro ⟨sh, stp, idx⟩ ⟨hidx_lt, hsh1, hshle⟩
        dsimp only at hidx_lt hsh1 hshle ⊢
        unfold layout.FlatLayout.first_run_loop0.body
        step as ⟨idx1, hidx1⟩
        by_cases hlt_len : idx1 < alloc.vec.Vec.len self.modes
        swap
        · rw [if_neg' hlt_len, WP.spec_ok]
          exact ⟨rfl, hsh1, hshle⟩
        have hidx1_lt : idx1.val < self.modes.val.length := (vlt_len_iff _ _).mp hlt_len
        have hidx1_max : idx1.val < Usize.max := by
          have := self.modes.property; omega
        rw [if_pos' hlt_len]
        by_cases hstp0 : stp = 0#u64
        · simp only [hstp0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨trivial, hsh1, hshle⟩
        · have hstp_ne : (stp != 0#u64) = true := by simp [bne_iff_ne, hstp0]
          simp only [hstp_ne, ↓reduceIte]
          step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
          have hm_ok : ModeOk m := hok m (by rw [hm]; exact List.getElem_mem (by omega))
          have hm_ne : m.shape.val ≠ 0 := by unfold ModeOk at hm_ok; omega
          step as ⟨digit, hdigit⟩
          step as ⟨stp1, hstp1⟩
          have hdig_lt : digit.val < m.shape.val := by
            rw [hdigit]; exact Nat.mod_lt _ hm_ok
          apply WP.spec_bind (Pₘ := fun sh1 : U64 => 1 < sh1.val ∧ sh1.val ≤ mode.shape.val)
          · by_cases hd0 : digit = 0#u64
            · simp only [hd0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hsh1, hshle⟩
            · have hd_ne : (digit != 0#u64) = true := by simp [bne_iff_ne, hd0]
              have hd_pos : 0 < digit.val := by
                by_contra h0
                apply hd0; apply UScalar.eq_of_val_eq; change digit.val = 0; omega
              have hd_nz : digit.val ≠ 0 := by omega
              simp only [hd_ne, ↓reduceIte]
              step as ⟨run, hrun⟩
              have hrun_ge2 : 2 ≤ run.val := by
                rw [hrun]
                have h2 : 2 * digit.val ≤ m.shape.val + digit.val - 1 := by omega
                have := Nat.div_le_div_right (c := digit.val) h2
                rwa [Nat.mul_div_cancel 2 hd_pos] at this
              by_cases hlt_run : run < sh
              · have hrl : run.val < sh.val := (UScalar.lt_equiv run sh).mp hlt_run
                simp only [hlt_run, ↓reduceIte, WP.spec_ok]
                omega
              · simp only [hlt_run, ↓reduceIte, WP.spec_ok]
                exact ⟨hsh1, hshle⟩
          · rintro sh1 ⟨hsh1', hshle'⟩
            simp only [WP.spec_ok]
            exact ⟨hidx1_max, hsh1', hshle', by change self.modes.val.length - idx1.val < self.modes.val.length - idx.val; omega⟩
      · exact ⟨by show 0 < Usize.max; scalar_tac, hgt1, le_rfl⟩
    · rintro ⟨v, sh0⟩ ⟨rfl, hsh0_gt1, hsh0_le⟩
      dsimp only at hsh0_gt1 hsh0_le
      apply WP.spec_bind (Pₘ := fun (p : U64 × Bool) =>
        1 < p.1.val ∧ p.1.val ≤ mode.shape.val)
      · unfold layout.FlatLayout.first_run_loop1
        apply loop.spec_decr_nat
          (fun (st : U64 × Bool × Bool) =>
            (mode.shape.val - st.1.val) + (if st.2.2 then 1 else 0) + (if st.2.1 then 0 else 1))
          (fun st => 1 < st.1.val ∧ st.1.val ≤ mode.shape.val)
        · rintro ⟨sh, ovf, lin⟩ ⟨hsh1, hshle⟩
          dsimp only at hsh1 hshle ⊢
          unfold layout.FlatLayout.first_run_loop1.body
          by_cases hlt : sh < mode.shape
          · have hsh_lt : sh.val < mode.shape.val := (UScalar.lt_equiv sh mode.shape).mp hlt
            simp only [hlt, ↓reduceIte]
            cases lin with
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hsh1, hshle⟩
            | true =>
              simp only [↓reduceIte]
              cases ovf with
              | true =>
                simp only [↓reduceIte, WP.spec_ok]
                exact ⟨hsh1, hshle⟩
              | false =>
                simp only [Bool.false_eq_true, ↓reduceIte, lift, bind_ok]
                cases h1 : U64.checked_mul sh mode.stride with
                | none =>
                  simp only [WP.spec_ok]
                  exact ⟨⟨hsh1, hshle⟩, by simp⟩
                | some at_ =>
                  cases h2 : U64.checked_mul sh stride_val with
                  | none =>
                    simp only [WP.spec_ok]
                    exact ⟨⟨hsh1, hshle⟩, by simp⟩
                  | some exp_ =>
                    apply WP.spec_bind (flat_layout_crd2idx_spec self at_)
                    intro r1 _
                    cases r1 with
                    | Err _ =>
                      simp only [WP.spec_ok]
                      exact ⟨⟨hsh1, hshle⟩, by simp⟩
                    | Ok act_ =>
                      by_cases heq : exp_ = act_
                      · simp only [heq, ↓reduceIte]
                        have hroom : sh.val + 1 ≤ U64.max := by scalar_tac
                        step as ⟨sh1, hsh1_eq⟩
                        exact ⟨by omega, by omega, by simp; omega⟩
                      · simp only [heq, ↓reduceIte, WP.spec_ok]
                        exact ⟨⟨hsh1, hshle⟩, by simp⟩
          · simp only [hlt, ↓reduceIte, WP.spec_ok]
            exact ⟨hsh1, hshle⟩
        · exact ⟨hsh0_gt1, hsh0_le⟩
      · rintro ⟨sh1, ovf⟩ ⟨hsh1_gt1, hsh1_le⟩
        dsimp only at hsh1_gt1 hsh1_le
        cases ovf with
        | true =>
          change ok (core.result.Result.Err layout.LayoutError.Overflow) ⦃ _ ⦄
          rw [WP.spec_ok]; trivial
        | false =>
          change (do
            let b ← core.num.U64.is_multiple_of mode.shape sh1
            if b = true then ok (core.result.Result.Ok ({ shape := sh1, stride := stride_val } : layout.Mode))
            else ok (core.result.Result.Err layout.LayoutError.IndivisibleCompose)) ⦃ _ ⦄
          apply WP.spec_bind (core.num.U64.is_multiple_of.spec mode.shape sh1)
          intro b hb
          by_cases hbt : b = true
          · simp only [hbt, ↓reduceIte, WP.spec_ok]
            have hdvd : sh1.val ∣ mode.shape.val := by
              have hmod : mode.shape.val % sh1.val = 0 := by simpa [hbt] using hb
              exact Nat.dvd_of_mod_eq_zero hmod
            exact ⟨hsh1_gt1, hsh1_le, hdvd, hstride_eq⟩
          · rw [if_neg' hbt, WP.spec_ok]
            trivial

private theorem occupy_spec (self : layout.FlatLayout) (mode : layout.Mode) (digits : layout.Digits)
    (hok : FlatLayoutOk self) (hmode_ok : ModeOk mode)
    (hulen : digits.used.length = self.modes.length)
    (hinit : digits.carry = false →
      ∀ j, j + 1 < self.modes.length → (digits.used.val[j]!).val < (self.modes.val[j]!).shape.val) :
    layout.FlatLayout.occupy self mode digits ⦃ d =>
      d.used.length = self.modes.length ∧
      (d.carry = false →
        digits.carry = false ∧
        ∀ j, j + 1 < self.modes.length →
          (d.used.val[j]!).val = (digits.used.val[j]!).val +
            (mode.shape.val - 1) * radixDigit self.modes.val j mode.stride.val ∧
          (d.used.val[j]!).val < (self.modes.val[j]!).shape.val) ⦄ := by
  unfold layout.FlatLayout.occupy layout.FlatLayout.occupy_loop
  apply loop.spec_decr_nat
    (fun (st : layout.Digits × U64 × Std.Usize) => self.modes.length - st.2.2.val)
    (fun st =>
      st.2.2.val < Usize.max ∧
      st.2.1.val = mode.stride.val / modeListSize (self.modes.val.take st.2.2.val) ∧
      st.1.used.length = self.modes.length ∧
      (st.1.carry = false →
        digits.carry = false ∧
        (∀ j, j < st.2.2.val → j + 1 < self.modes.length →
          (st.1.used.val[j]!).val = (digits.used.val[j]!).val +
            (mode.shape.val - 1) * radixDigit self.modes.val j mode.stride.val ∧
          (st.1.used.val[j]!).val < (self.modes.val[j]!).shape.val) ∧
        (∀ j, st.2.2.val ≤ j → j + 1 < self.modes.length →
          st.1.used.val[j]! = digits.used.val[j]!)))
  · rintro ⟨d, stp, idx⟩ ⟨hidx_lt, hstp_eq, hdlen, hdinv⟩
    dsimp only at hidx_lt hstp_eq hdlen hdinv ⊢
    have hdlen_v : d.used.val.length = self.modes.val.length := hdlen
    unfold layout.FlatLayout.occupy_loop.body
    step as ⟨idx1, hidx1⟩
    by_cases hlt_len : idx1 < alloc.vec.Vec.len self.modes
    swap
    · have hge : self.modes.length ≤ idx.val + 1 := by
        have := mt (vlt_len_iff idx1 self.modes).mpr hlt_len; omega
      rw [if_neg' hlt_len, WP.spec_ok]
      refine ⟨hdlen, fun hcf => ?_⟩
      obtain ⟨hdc, hlt_j, _⟩ := hdinv hcf
      exact ⟨hdc, fun j hj => hlt_j j (by omega) hj⟩
    have hidx1_lt : idx1.val < self.modes.val.length := (vlt_len_iff _ _).mp hlt_len
    have hidx1_max : idx1.val < Usize.max := by
      have := self.modes.property; omega
    rw [if_pos' hlt_len]
    by_cases hstp0 : stp = 0#u64
    · simp only [hstp0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      refine ⟨hdlen, fun hcf => ?_⟩
      obtain ⟨hdc, hlt_j, hge_j⟩ := hdinv hcf
      refine ⟨hdc, fun j hj => ?_⟩
      rcases Nat.lt_or_ge j idx.val with hlt | hge
      · exact hlt_j j hlt hj
      · have hzero_div : mode.stride.val / modeListSize (self.modes.val.take idx.val) = 0 := by
          rw [← hstp_eq, hstp0]; rfl
        have hpos_i : 0 < modeListSize (self.modes.val.take idx.val) :=
          modeListSize_pos_of_ok _ (fun x hx => hok x (List.mem_of_mem_take hx))
        have hlt_i : mode.stride.val < modeListSize (self.modes.val.take idx.val) :=
          (Nat.div_eq_zero_iff_lt hpos_i).mp hzero_div
        have hmono := modeListSize_take_mono self.modes.val hok hge
        have hzero_j : mode.stride.val / modeListSize (self.modes.val.take j) = 0 :=
          Nat.div_eq_of_lt (by omega)
        have hdig0 : radixDigit self.modes.val j mode.stride.val = 0 := by
          unfold radixDigit; rw [hzero_j, Nat.zero_mod]
        rw [hge_j j hge hj, hdig0, Nat.mul_zero, Nat.add_zero]
        exact ⟨rfl, hinit hdc j hj⟩
    · have hstp_ne : (stp != 0#u64) = true := by simp [bne_iff_ne, hstp0]
      simp only [hstp_ne, ↓reduceIte]
      cases hcarry : d.carry with
      | true =>
        simp only [↓reduceIte, WP.spec_ok]
        exact ⟨hdlen, fun h => by rw [hcarry] at h; cases h⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        obtain ⟨hdc, hlt_j, hge_j⟩ := hdinv hcarry
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hm_get : self.modes.val[idx.val]! = m := by
          rw [getElem!_pos _ _ (by omega), hm]
        have hm_ok : ModeOk m := hok m (by rw [hm]; exact List.getElem_mem (by omega))
        have hm_ne : m.shape.val ≠ 0 := by unfold ModeOk at hm_ok; omega
        step as ⟨digit, hdigit⟩
        step as ⟨stp1, hstp1⟩
        have hstp1_eq : stp1.val = mode.stride.val / modeListSize (self.modes.val.take idx1.val) := by
          rw [hstp1, hstp_eq, Nat.div_div_eq_div_mul, hidx1, modeListSize_take_succ self.modes.val (by omega),
            hm_get]
        have hdig_eq : digit.val = radixDigit self.modes.val idx.val mode.stride.val := by
          unfold radixDigit; rw [hdigit, hstp_eq, hm_get]
        step with alloc.vec.Vec.index_usize_spec as ⟨cur_u, hcur_u⟩
        have hcur_get : d.used.val[idx.val]! = cur_u := by
          rw [getElem!_pos _ _ (by omega), hcur_u]
        have hcur_orig : cur_u = digits.used.val[idx.val]! := by
          rw [← hcur_get]; exact hge_j idx.val le_rfl (by show idx.val + 1 < self.modes.val.length; omega)
        have hmode_ge1 : 1 ≤ mode.shape.val := hmode_ok
        step as ⟨m1, hm1⟩
        apply WP.spec_bind (add_offset_spec cur_u m1 digit)
        intro o ho
        apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec U64 × Bool) =>
          p.1.length = self.modes.length ∧
          (p.2 = false →
            (∀ j, j < idx1.val → j + 1 < self.modes.length →
              (p.1.val[j]!).val = (digits.used.val[j]!).val +
                (mode.shape.val - 1) * radixDigit self.modes.val j mode.stride.val ∧
              (p.1.val[j]!).val < (self.modes.val[j]!).shape.val) ∧
            (∀ j, idx1.val ≤ j → j + 1 < self.modes.length →
              p.1.val[j]! = digits.used.val[j]!)))
        · cases o with
          | none =>
            simp only [WP.spec_ok]
            exact ⟨hdlen, fun h => nomatch h⟩
          | some end_ =>
            by_cases hend_lt : end_ < m.shape
            · have hend_v : end_.val < m.shape.val := (UScalar.lt_equiv end_ m.shape).mp hend_lt
              simp only [hend_lt, ↓reduceIte]
              step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
              have hv1 : (back end_).val = d.used.val.set idx.val end_ := by
                rw [hback, alloc.vec.Vec.set_val_eq]
              have hv1_len_v : (back end_).val.length = self.modes.val.length := by
                rw [hv1, List.length_set]; exact hdlen_v
              have hv1_len : (back end_).length = self.modes.length := hv1_len_v
              refine ⟨hv1_len, fun _ => ⟨fun j hj hj1 => ?_, fun j hj hj1 => ?_⟩⟩
              · change j + 1 < self.modes.val.length at hj1
                by_cases hjeq : j = idx.val
                · subst hjeq
                  rw [hv1, getElem!_pos _ idx.val (by rw [List.length_set, hdlen_v]; omega),
                    List.getElem_set_self (by rw [List.length_set, hdlen_v]; omega)]
                  refine ⟨by rw [ho, hm1, hdig_eq, hcur_orig], by rw [hm_get]; exact hend_v⟩
                · rw [hv1, getElem!_pos _ j (by rw [List.length_set, hdlen_v]; omega),
                    List.getElem_set_ne (by omega) (by rw [List.length_set, hdlen_v]; omega),
                    ← getElem!_pos d.used.val j (by rw [hdlen_v]; omega)]
                  exact hlt_j j (by omega) hj1
              · change j + 1 < self.modes.val.length at hj1
                rw [hv1, getElem!_pos _ j (by rw [List.length_set, hdlen_v]; omega),
                  List.getElem_set_ne (by omega) (by rw [List.length_set, hdlen_v]; omega),
                  ← getElem!_pos d.used.val j (by rw [hdlen_v]; omega)]
                exact hge_j j (by omega) hj1
            · simp only [hend_lt, ↓reduceIte, WP.spec_ok]
              exact ⟨hdlen, fun h => (nomatch h)⟩
        · rintro ⟨v1, b1⟩ ⟨hv1_len, hv1_inv⟩
          dsimp only at hv1_len hv1_inv
          change ok (ControlFlow.cont (({ used := v1, carry := b1 } : layout.Digits), stp1, idx1)) ⦃ _ ⦄
          rw [WP.spec_ok]
          refine ⟨hidx1_max, hstp1_eq, hv1_len, fun hb => ⟨hdc, (hv1_inv hb).1, (hv1_inv hb).2⟩,
            by change self.modes.val.length - idx1.val < self.modes.val.length - idx.val; omega⟩
  · refine ⟨by show 0 < Usize.max; scalar_tac, by simp [modeListSize], hulen, fun hcf => ?_⟩
    exact ⟨hcf, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ _ => rfl⟩

private theorem compose_mode_spec (self : layout.FlatLayout) (mode : layout.Mode)
    (digits : layout.Digits) (out : alloc.vec.Vec layout.Mode)
    (hok : FlatLayoutOk self)
    (hulen : digits.used.length = self.modes.length)
    (hinit : digits.carry = false →
      ∀ j, j + 1 < self.modes.length → (digits.used.val[j]!).val < (self.modes.val[j]!).shape.val)
    (hroom : out.length + 64 ≤ Usize.max) :
    layout.FlatLayout.compose_mode self mode digits out ⦃ t =>
      t.2.1.used.length = self.modes.length ∧
      match t.1 with
      | .Err _ => True
      | .Ok _ =>
          ModeOk mode ∧
          ∃ src emitted : List layout.Mode,
            t.2.2.val = out.val ++ emitted ∧
            emitted.length ≤ 64 ∧
            emitted.length = src.length ∧
            (∀ m ∈ src, ModeOk m) ∧
            (∀ m ∈ emitted, ModeOk m) ∧
            modeListSize src = mode.shape.val ∧
            modeListSize emitted = mode.shape.val ∧
            (∀ idx, crd2idxMod src idx = (idx % mode.shape.val) * mode.stride.val) ∧
            (∀ k < src.length,
              (emitted[k]!).shape = (src[k]!).shape ∧
              (emitted[k]!).stride.val = crd2idxPrefix self.modes.val (src[k]!).stride.val self.modes.length) ∧
            (t.2.1.carry = false →
              digits.carry = false ∧
              ∀ j, j + 1 < self.modes.length →
                (t.2.1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src ∧
                (t.2.1.used.val[j]!).val < (self.modes.val[j]!).shape.val) ⦄ := by
  unfold layout.FlatLayout.compose_mode
  by_cases hm0 : mode.shape = 0#u64
  · simp only [hm0, ↓reduceIte, WP.spec_ok]
    exact ⟨hulen, trivial⟩
  have hm_pos : 0 < mode.shape.val := by scalar_tac
  simp only [hm0, ↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (p : layout.Digits × alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
    p.1.used.length = self.modes.length ∧
    (p.2.2 = none →
      ∃ src emitted : List layout.Mode,
        p.2.1.val = out.val ++ emitted ∧
        emitted.length ≤ 64 ∧
        emitted.length = src.length ∧
        (∀ m ∈ src, ModeOk m) ∧
        (∀ m ∈ emitted, ModeOk m) ∧
        modeListSize src = mode.shape.val ∧
        modeListSize emitted = mode.shape.val ∧
        (∀ idx, crd2idxMod src idx = (idx % mode.shape.val) * mode.stride.val) ∧
        (∀ k < src.length,
          (emitted[k]!).shape = (src[k]!).shape ∧
          (emitted[k]!).stride.val = crd2idxPrefix self.modes.val (src[k]!).stride.val self.modes.length) ∧
        (p.1.carry = false →
          digits.carry = false ∧
          ∀ j, j + 1 < self.modes.length →
            (p.1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src ∧
            (p.1.used.val[j]!).val < (self.modes.val[j]!).shape.val)))
  · unfold layout.FlatLayout.compose_mode_loop
    apply loop.spec_decr_nat
      (fun (st : U64 × U64 × layout.Digits × alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
        st.1.val + if st.2.2.2.2.isNone then 1 else 0)
      (fun st =>
        st.2.2.1.used.length = self.modes.length ∧
        (st.2.2.2.2 = none →
          0 < st.1.val ∧
          ∃ src emitted : List layout.Mode,
            st.2.2.2.1.val = out.val ++ emitted ∧
            2 ^ emitted.length * st.1.val ≤ mode.shape.val ∧
            emitted.length = src.length ∧
            (∀ m ∈ src, ModeOk m) ∧
            (∀ m ∈ emitted, ModeOk m) ∧
            modeListSize src * st.1.val = mode.shape.val ∧
            modeListSize emitted = modeListSize src ∧
            (1 < st.1.val → st.2.1.val = mode.stride.val * modeListSize src) ∧
            (∀ idx, crd2idxMod src idx +
              ((idx / modeListSize src) % st.1.val) * (mode.stride.val * modeListSize src) =
                (idx % mode.shape.val) * mode.stride.val) ∧
            (∀ k < src.length,
              (emitted[k]!).shape = (src[k]!).shape ∧
              (emitted[k]!).stride.val = crd2idxPrefix self.modes.val (src[k]!).stride.val self.modes.length) ∧
            (st.2.2.1.carry = false →
              digits.carry = false ∧
              ∀ j, j + 1 < self.modes.length →
                (st.2.2.1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src ∧
                (st.2.2.1.used.val[j]!).val < (self.modes.val[j]!).shape.val)))
    · rintro ⟨rem, cstr, d, outc, err⟩ ⟨hdlen, hinv⟩
      dsimp only at hdlen hinv ⊢
      unfold layout.FlatLayout.compose_mode_loop.body
      by_cases hgt1 : rem > 1#u64
      swap
      · rw [if_neg' hgt1, WP.spec_ok]
        refine ⟨hdlen, fun herr => ?_⟩
        obtain ⟨hrem_pos, src, emitted, hout_eq, hpow, hlen, hsok, heok, hsz, hesz, _, hcrd, hmatch, hdig⟩ :=
          hinv herr
        have hrem1 : rem.val = 1 := by
          have := mt (UScalar.lt_equiv 1#u64 rem).mpr hgt1
          change ¬(1 < rem.val) at this; omega
        have hpow64 : 2 ^ emitted.length < 2 ^ 64 := by
          have hm_u64 : mode.shape.val < 2 ^ 64 := by scalar_tac
          rw [hrem1, Nat.mul_one] at hpow
          omega
        have hlen64 : emitted.length ≤ 64 := Nat.le_of_lt (pow2_lt_64_bound hpow64)
        have hsz_eq : modeListSize src = mode.shape.val := by rw [hrem1, Nat.mul_one] at hsz; exact hsz
        refine ⟨src, emitted, hout_eq, hlen64, hlen, hsok, heok, hsz_eq, hesz.trans hsz_eq, fun idx => ?_,
          hmatch, hdig⟩
        have hc := hcrd idx
        rw [hrem1, Nat.mod_one, Nat.zero_mul, Nat.add_zero] at hc
        exact hc
      have hrem_gt1 : 1 < rem.val := (UScalar.lt_equiv 1#u64 rem).mp hgt1
      rw [if_pos' hgt1]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨hdlen, fun h => nomatch h⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        obtain ⟨_, src, emitted, hout_eq, hpow, hlen, hsok, heok, hsz, hesz, hcstr, hcrd, hmatch, hdig⟩ :=
          hinv rfl
        apply WP.spec_bind (first_run_spec self { shape := rem, stride := cstr } hok hrem_gt1)
        intro r hr
        cases r with
        | Err why =>
          simp only [WP.spec_ok]
          exact ⟨⟨hdlen, fun h => (nomatch h)⟩, by simp⟩
        | Ok run =>
          obtain ⟨hrun_gt1, hrun_le, hrun_dvd, hrun_str⟩ := hr
          have hrun_ok : ModeOk { run with stride := cstr } := by
            unfold ModeOk; change 0 < run.shape.val; omega
          have hd_init : d.carry = false →
              ∀ j, j + 1 < self.modes.length → (d.used.val[j]!).val < (self.modes.val[j]!).shape.val :=
            fun hc j hj => ((hdig hc).2 j hj).2
          apply WP.spec_bind (occupy_spec self { run with stride := cstr } d hok hrun_ok hdlen hd_init)
          intro d1 ⟨hd1_len, hd1_inv⟩
          have hpow_step : 2 ^ (emitted.length + 1) < 2 ^ 64 := by
            have hm_u64 : mode.shape.val < 2 ^ 64 := by scalar_tac
            have h1 : 2 ^ (emitted.length + 1) ≤ 2 ^ emitted.length * rem.val := by
              rw [Nat.pow_succ]; exact Nat.mul_le_mul_left _ (by omega)
            omega
          have helen_lt63 : emitted.length + 1 < 64 := pow2_lt_64_bound hpow_step
          have hpush_room : outc.val.length < Usize.max := by
            rw [hout_eq, List.length_append]
            show out.val.length + emitted.length < Usize.max
            have : out.val.length + 64 ≤ Usize.max := hroom
            omega
          step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
          have hrun_nz : run.shape.val ≠ 0 := by omega
          step as ⟨rem1, hrem1⟩
          set s_m : layout.Mode := { shape := run.shape, stride := cstr }
          set src1 := src ++ [s_m]
          set em1 := emitted ++ [run]
          have hrem_mul : run.shape.val * rem1.val = rem.val := by
            rw [hrem1]; exact Nat.mul_div_cancel' hrun_dvd
          have hrem1_pos : 0 < rem1.val := by
            by_contra h0
            have hz : rem1.val = 0 := by omega
            rw [hz, Nat.mul_zero] at hrem_mul; omega
          have hpow1 : 2 ^ em1.length * rem1.val ≤ mode.shape.val := by
            show 2 ^ (emitted ++ [run]).length * rem1.val ≤ mode.shape.val
            rw [List.length_append, List.length_singleton, Nat.pow_succ, Nat.mul_assoc]
            have h2le : 2 * rem1.val ≤ run.shape.val * rem1.val :=
              Nat.mul_le_mul_right _ (by omega)
            have hle : 2 ^ emitted.length * (2 * rem1.val) ≤ 2 ^ emitted.length * rem.val := by
              rw [← hrem_mul]; exact Nat.mul_le_mul_left _ h2le
            omega
          have hsz1 : modeListSize src1 * rem1.val = mode.shape.val := by
            show modeListSize (src ++ [s_m]) * rem1.val = mode.shape.val
            rw [modeListSize_append, Nat.mul_assoc]
            change modeListSize src * (run.shape.val * rem1.val) = mode.shape.val
            rw [hrem_mul, hsz]
          have hesz1 : modeListSize em1 = modeListSize src1 := by
            show modeListSize (emitted ++ [run]) = modeListSize (src ++ [s_m])
            rw [modeListSize_append, modeListSize_append, hesz]
          have hcstr_eq : cstr.val = mode.stride.val * modeListSize src := hcstr hrem_gt1
          have hcrd1 : ∀ idx, crd2idxMod src1 idx +
              ((idx / modeListSize src1) % rem1.val) * (mode.stride.val * modeListSize src1) =
                (idx % mode.shape.val) * mode.stride.val := by
            intro idx
            show crd2idxMod (src ++ [s_m]) idx +
              ((idx / modeListSize (src ++ [s_m])) % rem1.val) * (mode.stride.val * modeListSize (src ++ [s_m])) = _
            rw [crd2idxMod_append, modeListSize_append]
            change crd2idxMod src idx + ((idx / modeListSize src) % run.shape.val) * cstr.val +
              ((idx / (modeListSize src * run.shape.val)) % rem1.val) * (mode.stride.val * (modeListSize src * run.shape.val)) = _
            rw [← Nat.div_div_eq_div_mul, hcstr_eq]
            have hdm := div_mod_mul_identity (idx / modeListSize src) run.shape.val rem1.val
              (by omega) hrem1_pos
            rw [hrem_mul] at hdm
            have hlhs : ((idx / modeListSize src) % run.shape.val) * (mode.stride.val * modeListSize src) +
                (((idx / modeListSize src) / run.shape.val) % rem1.val) *
                  (mode.stride.val * (modeListSize src * run.shape.val)) =
                ((idx / modeListSize src) % rem.val) * (mode.stride.val * modeListSize src) := by
              rw [hdm]; ring
            have := hcrd idx
            omega
          have hmatch1 : ∀ k < src1.length,
              (em1[k]!).shape = (src1[k]!).shape ∧
              (em1[k]!).stride.val = crd2idxPrefix self.modes.val (src1[k]!).stride.val self.modes.length := by
            intro k hk
            show ((emitted ++ [run])[k]!).shape = ((src ++ [s_m])[k]!).shape ∧ _
            rw [List.length_append, List.length_singleton] at hk
            rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hk) with hlt | heq
            · rw [getElem!_pos _ k (by rw [List.length_append, List.length_singleton]; omega),
                getElem!_pos _ k (by rw [List.length_append, List.length_singleton]; omega),
                List.getElem_append_left (by omega), List.getElem_append_left hlt,
                ← getElem!_pos emitted k (by omega), ← getElem!_pos src k hlt]
              exact hmatch k hlt
            · subst heq
              rw [getElem!_pos _ src.length (by rw [List.length_append, List.length_singleton]; omega),
                getElem!_pos _ src.length (by rw [List.length_append, List.length_singleton]; omega),
                List.getElem_append_right (by omega), List.getElem_append_right le_rfl]
              have hlen_sub : src.length - emitted.length = 0 := by omega
              simp [hlen_sub, s_m, hrun_str]
          have hdig1 : d1.carry = false →
              digits.carry = false ∧
              ∀ j, j + 1 < self.modes.length →
                (d1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src1 ∧
                (d1.used.val[j]!).val < (self.modes.val[j]!).shape.val := by
            intro hcf1
            obtain ⟨hcf, hstep⟩ := hd1_inv hcf1
            obtain ⟨hcf0, hprev⟩ := hdig hcf
            refine ⟨hcf0, fun j hj => ?_⟩
            obtain ⟨hu1, hlt1⟩ := hstep j hj
            obtain ⟨hu0, _⟩ := hprev j hj
            refine ⟨?_, hlt1⟩
            show (d1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j (src ++ [s_m])
            rw [digitUsed_append, hu1, hu0]
            simp only [digitUsed, s_m, Nat.add_zero]
            omega
          have hrem_decr : rem1.val < rem.val := by
            have : 1 * rem1.val < run.shape.val * rem1.val :=
              Nat.mul_lt_mul_of_pos_right hrun_gt1 hrem1_pos
            omega
          by_cases hrem1_gt1 : rem1 > 1#u64
          · simp only [hrem1_gt1, ↓reduceIte, lift, bind_ok]
            cases hmul : U64.checked_mul cstr run.shape with
            | none =>
              simp only [WP.spec_ok]
              exact ⟨hd1_len, fun h => (nomatch h), by simp; omega⟩
            | some next_str =>
              have hnext_eq := u64_checked_mul_some hmul
              simp only [WP.spec_ok]
              refine ⟨hd1_len, fun _ => ⟨hrem1_pos, src1, em1, by rw [hout1, hout_eq, List.append_assoc],
                hpow1, by simp [src1, em1, hlen], fun x hx => ?_, fun x hx => ?_, hsz1, hesz1,
                fun _ => ?_, hcrd1, hmatch1, hdig1⟩, by simp; omega⟩
              · rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | hx
                · exact hsok x hx
                · rw [hx]; unfold ModeOk; change 0 < run.shape.val; omega
              · rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | hx
                · exact heok x hx
                · rw [hx]; unfold ModeOk; omega
              · show next_str.val = mode.stride.val * modeListSize (src ++ [s_m])
                rw [hnext_eq, hcstr_eq, modeListSize_append]
                change mode.stride.val * modeListSize src * run.shape.val =
                  mode.stride.val * (modeListSize src * run.shape.val)
                ring
          · have hrem1_le1 : rem1.val ≤ 1 := by
              have := mt (UScalar.lt_equiv 1#u64 rem1).mpr hrem1_gt1
              change ¬(1 < rem1.val) at this; omega
            simp only [hrem1_gt1, ↓reduceIte, WP.spec_ok]
            refine ⟨hd1_len, fun _ => ⟨hrem1_pos, src1, em1, by rw [hout1, hout_eq, List.append_assoc],
              hpow1, by simp [src1, em1, hlen], fun x hx => ?_, fun x hx => ?_, hsz1, hesz1,
              fun hgt => absurd hgt (by omega), hcrd1, hmatch1, hdig1⟩, by simp; omega⟩
            · rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | hx
              · exact hsok x hx
              · rw [hx]; unfold ModeOk; change 0 < run.shape.val; omega
            · rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | hx
              · exact heok x hx
              · rw [hx]; unfold ModeOk; omega
    · refine ⟨hulen, fun _ => ⟨hm_pos, [], [], by simp, by simp, rfl,
        fun _ h => (nomatch h), fun _ h => (nomatch h), by simp [modeListSize], rfl,
        fun _ => by simp [modeListSize], fun idx => by simp [modeListSize, crd2idxMod, crd2idxModPrefix],
        fun _ h => absurd h (Nat.not_lt_zero _), fun hcf => ⟨hcf, fun j hj => by
          simp only [digitUsed, Nat.add_zero]; exact ⟨trivial, hinit hcf j hj⟩⟩⟩⟩
  · rintro ⟨d1, out1, err⟩ ⟨hd1_len, hpost⟩
    dsimp only at hd1_len hpost
    cases err with
    | none =>
      change ok (core.result.Result.Ok (), d1, out1) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact ⟨hd1_len, hm_pos, hpost rfl⟩
    | some why =>
      change ok (core.result.Result.Err why, d1, out1) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact ⟨hd1_len, trivial⟩

private theorem compose_axes_spec (self rhs : layout.FlatLayout) (digits : layout.Digits)
    (hok : FlatLayoutOk self)
    (hulen : digits.used.length = self.modes.length)
    (hinit : digits.carry = false →
      ∀ j, j + 1 < self.modes.length → (digits.used.val[j]!).val < (self.modes.val[j]!).shape.val)
    (hroom : 64 * rhs.modes.length ≤ Usize.max) :
    layout.FlatLayout.compose_axes self rhs digits ⦃ p =>
      p.2.used.length = self.modes.length ∧
      match p.1 with
      | .Err _ => True
      | .Ok res =>
          FlatLayoutOk rhs ∧ FlatLayoutOk res ∧ 0 < res.modes.length ∧
          res.modes.length ≤ max 1 (64 * rhs.modes.length) ∧
          modeListSize res.modes.val = modeListSize rhs.modes.val ∧
          ∃ src out : List layout.Mode,
            out.length = src.length ∧
            (∀ m ∈ src, ModeOk m) ∧
            (∀ m ∈ out, ModeOk m) ∧
            modeListSize src = modeListSize rhs.modes.val ∧
            modeListSize out = modeListSize rhs.modes.val ∧
            (∀ idx, crd2idxMod src idx = crd2idxMod rhs.modes.val idx) ∧
            (∀ idx, crd2idxMod res.modes.val idx = crd2idxMod out idx) ∧
            (∀ k < src.length,
              (out[k]!).shape = (src[k]!).shape ∧
              (out[k]!).stride.val = crd2idxPrefix self.modes.val (src[k]!).stride.val self.modes.length) ∧
            (p.2.carry = false →
              digits.carry = false ∧
              ∀ j, j + 1 < self.modes.length →
                (p.2.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src ∧
                (p.2.used.val[j]!).val < (self.modes.val[j]!).shape.val) ⦄ := by
  unfold layout.FlatLayout.compose_axes
  apply WP.spec_bind (Pₘ := fun (t : layout.Digits × alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
    t.1.used.length = self.modes.length ∧
    (t.2.2 = none →
      FlatLayoutOk rhs ∧
      t.2.1.val.length ≤ 64 * rhs.modes.length ∧
      ∃ src : List layout.Mode,
        t.2.1.val.length = src.length ∧
        (∀ m ∈ src, ModeOk m) ∧
        (∀ m ∈ t.2.1.val, ModeOk m) ∧
        modeListSize src = modeListSize rhs.modes.val ∧
        modeListSize t.2.1.val = modeListSize rhs.modes.val ∧
        (∀ idx, crd2idxMod src idx = crd2idxMod rhs.modes.val idx) ∧
        (∀ k < src.length,
          (t.2.1.val[k]!).shape = (src[k]!).shape ∧
          (t.2.1.val[k]!).stride.val = crd2idxPrefix self.modes.val (src[k]!).stride.val self.modes.length) ∧
        (t.1.carry = false →
          digits.carry = false ∧
          ∀ j, j + 1 < self.modes.length →
            (t.1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src ∧
            (t.1.used.val[j]!).val < (self.modes.val[j]!).shape.val)))
  · unfold layout.FlatLayout.compose_axes_loop
    apply loop.spec_decr_nat
      (fun (st : layout.Digits × alloc.vec.Vec layout.Mode × Std.Usize × Option layout.LayoutError) =>
        rhs.modes.length - st.2.2.1.val + if st.2.2.2.isNone then 1 else 0)
      (fun st =>
        st.2.2.1.val ≤ rhs.modes.length ∧
        st.1.used.length = self.modes.length ∧
        (st.2.2.2 = none →
          (∀ j < st.2.2.1.val, ModeOk (rhs.modes.val[j]!)) ∧
          st.2.1.val.length ≤ 64 * st.2.2.1.val ∧
          ∃ src : List layout.Mode,
            st.2.1.val.length = src.length ∧
            (∀ m ∈ src, ModeOk m) ∧
            (∀ m ∈ st.2.1.val, ModeOk m) ∧
            modeListSize src = modeListSize (rhs.modes.val.take st.2.2.1.val) ∧
            modeListSize st.2.1.val = modeListSize (rhs.modes.val.take st.2.2.1.val) ∧
            (∀ idx, crd2idxMod src idx = crd2idxMod (rhs.modes.val.take st.2.2.1.val) idx) ∧
            (∀ k < src.length,
              (st.2.1.val[k]!).shape = (src[k]!).shape ∧
              (st.2.1.val[k]!).stride.val = crd2idxPrefix self.modes.val (src[k]!).stride.val self.modes.length) ∧
            (st.1.carry = false →
              digits.carry = false ∧
              ∀ j, j + 1 < self.modes.length →
                (st.1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j src ∧
                (st.1.used.val[j]!).val < (self.modes.val[j]!).shape.val)))
    · rintro ⟨d, outc, idx, err⟩ ⟨hidx_le, hdlen, hinv⟩
      dsimp only at hidx_le hdlen hinv ⊢
      unfold layout.FlatLayout.compose_axes_loop.body
      by_cases hlt : idx.val < rhs.modes.length
      swap
      · change idx.val ≤ rhs.modes.val.length at hidx_le
        change ¬(idx.val < rhs.modes.val.length) at hlt
        rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        refine ⟨hdlen, fun herr => ?_⟩
        obtain ⟨hok_j, hlen_o, src, hlen_s, hsok, heok, hsz, hesz, hcrd, hmatch, hdig⟩ := hinv herr
        have htake : rhs.modes.val.take idx.val = rhs.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, by show outc.val.length ≤ 64 * rhs.modes.val.length; omega, src, hlen_s, hsok, heok, by rwa [htake] at hsz,
          by rwa [htake] at hesz, fun idx' => by simpa [htake] using hcrd idx', hmatch, hdig⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok_j j (by omega)
        rwa [getElem!_pos rhs.modes.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨hdlen, fun h => nomatch h⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        obtain ⟨hok_j, hlen_o, src, hlen_s, hsok, heok, hsz, hesz, hcrd, hmatch, hdig⟩ := hinv rfl
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : rhs.modes.val[idx.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        have htake_s : rhs.modes.val.take (idx.val + 1) = rhs.modes.val.take idx.val ++ [m] := by
          rw [List.take_succ_eq_append_getElem (by omega), ← hmv, getElem!_pos _ _ (by omega)]
        have hd_init : d.carry = false →
            ∀ j, j + 1 < self.modes.length → (d.used.val[j]!).val < (self.modes.val[j]!).shape.val :=
          fun hc j hj => ((hdig hc).2 j hj).2
        have hroom_m : outc.length + 64 ≤ Usize.max := by
          show outc.val.length + 64 ≤ Usize.max
          have : 64 * (idx.val + 1) ≤ 64 * rhs.modes.length := Nat.mul_le_mul_left 64 (by omega)
          omega
        step with compose_mode_spec self m d outc hok hdlen hd_init hroom_m as ⟨rm, d1, out1, hd1_len, hrm⟩
        change idx.val < rhs.modes.val.length at hlt
        cases rm with
        | Err why =>
          simp only [bind_ok]
          step as ⟨idx1, hidx1⟩
          exact ⟨by show idx1.val ≤ rhs.modes.val.length; omega, hd1_len, fun h => (nomatch h),
            by change rhs.modes.val.length - idx1.val + 0 < rhs.modes.val.length - idx.val + 1; omega⟩
        | Ok _ =>
          obtain ⟨hm_ok, src_m, em_m, hout1_eq, hem_le, hlen_m, hsm_ok, hem_ok, hsz_m, hesz_m,
            hcrd_m, hmatch_m, hdig_m⟩ := hrm
          simp only [bind_ok]
          step as ⟨idx1, hidx1⟩
          set src1 := src ++ src_m
          refine ⟨by show idx1.val ≤ rhs.modes.val.length; omega, hd1_len, fun _ => ⟨fun j hj => ?_,
            by rw [hout1_eq, List.length_append]; omega,
            src1, by rw [hout1_eq, List.length_append, List.length_append, hlen_s, hlen_m],
            fun x hx => ?_, fun x hx => ?_, ?_, ?_, fun k => ?_, fun k hk => ?_, fun hcf1 => ?_⟩,
            by change rhs.modes.val.length - idx1.val + 1 < rhs.modes.val.length - idx.val + 1; omega⟩
          · rcases Nat.lt_or_ge j idx.val with h | h
            · exact hok_j j h
            · rw [show j = idx.val by omega, hmv]; exact hm_ok
          · rw [List.mem_append] at hx
            rcases hx with hx | hx
            · exact hsok x hx
            · exact hsm_ok x hx
          · rw [hout1_eq, List.mem_append] at hx
            rcases hx with hx | hx
            · exact heok x hx
            · exact hem_ok x hx
          · rw [hidx1, htake_s, modeListSize_append, ← hsz, modeListSize_append_list, hsz_m]
          · rw [hidx1, htake_s, modeListSize_append, ← hesz, hout1_eq, modeListSize_append_list, hesz_m]
          · rw [hidx1, htake_s, crd2idxMod_append, ← hcrd k, ← hsz,
              crd2idxMod_append_list src src_m k hsok, crd2idxMod_mod_size src k hsok, hcrd_m]
          · rw [List.length_append] at hk
            rcases Nat.lt_or_ge k src.length with hlt_k | hge_k
            · rw [hout1_eq, getElem!_pos _ k (by rw [List.length_append]; omega),
                getElem!_pos src1 k (by rw [List.length_append]; omega),
                List.getElem_append_left (by omega), List.getElem_append_left hlt_k,
                ← getElem!_pos outc.val k (by omega), ← getElem!_pos src k hlt_k]
              exact hmatch k hlt_k
            · rw [hout1_eq, getElem!_pos _ k (by rw [List.length_append]; omega),
                getElem!_pos src1 k (by rw [List.length_append]; omega),
                List.getElem_append_right (by omega), List.getElem_append_right hge_k,
                ← getElem!_pos em_m (k - outc.val.length) (by omega),
                ← getElem!_pos src_m (k - src.length) (by omega)]
              have heq_idx : k - outc.val.length = k - src.length := by omega
              rw [heq_idx]
              exact hmatch_m (k - src.length) (by omega)
          · obtain ⟨hcf, hm_step⟩ := hdig_m hcf1
            obtain ⟨hcf0, hprev⟩ := hdig hcf
            refine ⟨hcf0, fun j hj => ?_⟩
            obtain ⟨hu1, hlt1⟩ := hm_step j hj
            obtain ⟨hu0, _⟩ := hprev j hj
            refine ⟨?_, hlt1⟩
            show (d1.used.val[j]!).val = (digits.used.val[j]!).val + digitUsed self.modes.val j (src ++ src_m)
            rw [digitUsed_append, hu1, hu0]
            omega
    · refine ⟨Nat.zero_le _, hulen, fun _ => ⟨fun _ hj => absurd hj (Nat.not_lt_zero _),
        by simp [alloc.vec.Vec.new], [], by simp [alloc.vec.Vec.new],
        fun _ h => (nomatch h), fun _ h => by simp [alloc.vec.Vec.new] at h,
        by simp [modeListSize], by simp [alloc.vec.Vec.new, modeListSize],
        fun _ => by simp [crd2idxMod, crd2idxModPrefix],
        fun _ h => absurd h (Nat.not_lt_zero _),
        fun hcf => ⟨hcf, fun j hj => by simp only [digitUsed, Nat.add_zero]; exact ⟨trivial, hinit hcf j hj⟩⟩⟩⟩
  · rintro ⟨d1, out, err⟩ ⟨hd1_len, hloop⟩
    dsimp only at hd1_len hloop
    cases err with
    | some why =>
      change ok (core.result.Result.Err why, d1) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact ⟨hd1_len, trivial⟩
    | none =>
      change (do let r ← layout.FlatLayout.coalesce { modes := out }; ok (r, d1)) ⦃ _ ⦄
      obtain ⟨hrhs_ok, hout_le, src, hlen_s, hsok, heok, hsz, hesz, hcrd, hmatch, hdig⟩ := hloop rfl
      apply WP.spec_bind (flat_layout_coalesce_spec { modes := out })
      intro r hr
      simp only [WP.spec_ok]
      refine ⟨hd1_len, ?_⟩
      cases r with
      | Err _ => trivial
      | Ok res =>
        obtain ⟨_, hres_ok, hres_pos, hres_le, hres_sz, _, hres_crd⟩ := hr
        dsimp only at hres_le hres_sz hres_crd
        have hres_j : ∀ j < res.modes.val.length, ModeOk (res.modes.val[j]!) := fun j hj => by
          rw [getElem!_pos res.modes.val j hj]; exact hres_ok _ (List.getElem_mem hj)
        have hout_j : ∀ j < out.val.length, ModeOk (out.val[j]!) := fun j hj => by
          rw [getElem!_pos out.val j hj]; exact heok _ (List.getElem_mem hj)
        have hres_mod : ∀ idx, crd2idxMod res.modes.val idx = crd2idxMod out.val idx := by
          intro idx
          have hpos_o : 0 < modeListSize out.val := modeListSize_pos_of_ok out.val heok
          have hmod_lt : idx % modeListSize out.val < modeListSize out.val := Nat.mod_lt idx hpos_o
          rw [← crd2idxMod_mod_size res.modes.val idx hres_ok, hres_sz,
            ← crd2idxMod_mod_size out.val idx heok,
            crd2idxMod_eq_crd2idx res.modes.val (idx % modeListSize out.val) hres_j (by rwa [hres_sz]),
            crd2idxMod_eq_crd2idx out.val (idx % modeListSize out.val) hout_j hmod_lt]
          exact hres_crd (idx % modeListSize out.val) hmod_lt
        refine ⟨hrhs_ok, hres_ok, hres_pos,
          by change res.modes.val.length ≤ max 1 out.val.length at hres_le
             change out.val.length ≤ 64 * rhs.modes.val.length at hout_le
             show res.modes.val.length ≤ max 1 (64 * rhs.modes.val.length)
             omega,
          hres_sz.trans hesz, src, out.val, hlen_s, hsok, heok, hsz, hesz, hcrd, hres_mod, hmatch, hdig⟩

private theorem matches_composition_spec (self rhs candidate : layout.FlatLayout) :
    layout.FlatLayout.matches_composition self rhs candidate ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok _ =>
          ∀ idx < modeListSize rhs.modes.val,
            crd2idxPrefix candidate.modes.val idx candidate.modes.length =
              crd2idxPrefix self.modes.val
                (crd2idxPrefix rhs.modes.val idx rhs.modes.length)
                self.modes.length ⦄ := by
  unfold layout.FlatLayout.matches_composition
  apply WP.spec_bind (flat_layout_size_spec rhs)
  intro r hr
  cases r with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok count =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (Pₘ := fun (err : Option layout.LayoutError) =>
      err = none →
        ∀ idx < count.val,
          crd2idxPrefix candidate.modes.val idx candidate.modes.length =
            crd2idxPrefix self.modes.val
              (crd2idxPrefix rhs.modes.val idx rhs.modes.length)
              self.modes.length)
    · unfold layout.FlatLayout.matches_composition_loop
      apply loop.spec_decr_nat
        (fun (st : U64 × Option layout.LayoutError) =>
          count.val - st.1.val + if st.2.isNone then 1 else 0)
        (fun st =>
          st.1.val ≤ count.val ∧
          (st.2 = none →
            ∀ idx < st.1.val,
              crd2idxPrefix candidate.modes.val idx candidate.modes.length =
                crd2idxPrefix self.modes.val
                  (crd2idxPrefix rhs.modes.val idx rhs.modes.length)
                  self.modes.length))
      · rintro ⟨i, err⟩ ⟨hi_le, hinv⟩
        dsimp only at hi_le hinv ⊢
        unfold layout.FlatLayout.matches_composition_loop.body
        by_cases hlt : i < count
        swap
        · have hi_eq : i.val = count.val := by
            have := mt (UScalar.lt_equiv i count).mpr hlt; omega
          rw [if_neg' hlt, WP.spec_ok]
          intro herr idx hidx
          exact hinv herr idx (by omega)
        have hi_lt : i.val < count.val := (UScalar.lt_equiv i count).mp hlt
        rw [if_pos' hlt]
        cases err with
        | some e =>
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
            WP.spec_ok]
          intro h; cases h
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          apply WP.spec_bind (flat_layout_crd2idx_spec rhs i)
          intro r_at hr_at
          apply WP.spec_bind (Pₘ := fun (err1 : Option layout.LayoutError) =>
            err1 = none →
              crd2idxPrefix candidate.modes.val i.val candidate.modes.length =
                crd2idxPrefix self.modes.val
                  (crd2idxPrefix rhs.modes.val i.val rhs.modes.length)
                  self.modes.length)
          · cases r_at with
            | Err _ => simp [WP.spec_ok]
            | Ok at_ =>
              obtain ⟨_, hat_eq, _⟩ := hr_at
              apply WP.spec_bind (flat_layout_crd2idx_spec self at_)
              intro r1 hr1
              apply WP.spec_bind (flat_layout_crd2idx_spec candidate i)
              intro r2 hr2
              cases r1 with
              | Err _ => simp [WP.spec_ok]
              | Ok act_ =>
                obtain ⟨_, hact_eq, _⟩ := hr1
                cases r2 with
                | Err _ => simp [WP.spec_ok]
                | Ok res_ =>
                  obtain ⟨_, hres_eq, _⟩ := hr2
                  by_cases hne : act_ != res_
                  · simp only [hne, ↓reduceIte, WP.spec_ok]
                    intro h; cases h
                  · have heq : act_ = res_ := by
                      by_contra h
                      exact hne (by simp [bne_iff_ne, h])
                    simp only [hne, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
                    intro _
                    rw [← hres_eq, ← heq, hact_eq, hat_eq]
          · intro err1 herr1
            have hroom : i.val + 1 ≤ U64.max := by scalar_tac
            step as ⟨i1, hi1⟩
            refine ⟨by omega, fun hnone idx hidx => ?_, ?_⟩
            · rcases Nat.lt_or_ge idx i.val with h | h
              · exact hinv rfl idx h
              · rw [show idx = i.val by omega]
                exact herr1 hnone
            · cases err1 <;> simp <;> omega
      · exact ⟨Nat.zero_le _, fun _ idx hidx => absurd hidx (Nat.not_lt_zero _)⟩
    · intro err herr
      cases err with
      | some why => simp [WP.spec_ok]
      | none =>
        simp only [WP.spec_ok]
        intro idx hidx
        exact herr rfl idx (by rw [hr]; exact hidx)

/-! ## Public specifications: `compose`, `logical_divide`, `logical_product` -/

/-- CuTe composition `self.compose(rhs)`: whenever accepted (`Ok res`), both inputs and the result
are valid positive-extent layouts, `res` is non-empty with `size(res) = size(rhs)`, and the
fundamental CuTe composition law holds for every flat index `i < size(rhs)`:
`crd2idx(res, i) = crd2idx(self, crd2idx(rhs, i))`. -/
theorem flat_layout_compose_spec (self rhs : layout.FlatLayout)
    (hroom : 64 * rhs.modes.length ≤ Usize.max) :
    layout.FlatLayout.compose self rhs ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok res =>
          FlatLayoutOk self ∧ FlatLayoutOk rhs ∧ FlatLayoutOk res ∧ 0 < res.modes.length ∧
            modeListSize res.modes.val = modeListSize rhs.modes.val ∧
            ∀ idx < modeListSize rhs.modes.val,
              crd2idxPrefix res.modes.val idx res.modes.length =
                crd2idxPrefix self.modes.val
                  (crd2idxPrefix rhs.modes.val idx rhs.modes.length)
                  self.modes.length ⦄ := by
  unfold layout.FlatLayout.compose
  apply WP.spec_bind (flat_layout_coalesced_spec self true)
  intro r hr
  cases r with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok base =>
    obtain ⟨hself_ok, hbase_ok, _, _, _, _, _, hbase_open⟩ := hr
    have hbase_crd : ∀ x, crd2idxPrefix base.modes.val x base.modes.length =
        crd2idxPrefix self.modes.val x self.modes.length := hbase_open rfl
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (flat_layout_digits_spec base)
    intro digits ⟨hd_carry, hd_used⟩
    have hd_len : digits.used.length = base.modes.length := by
      show digits.used.val.length = base.modes.length
      rw [hd_used, List.length_replicate]
    have hd_init : digits.carry = false →
        ∀ j, j + 1 < base.modes.length → (digits.used.val[j]!).val < (base.modes.val[j]!).shape.val := by
      intro _ j hj
      change j + 1 < base.modes.val.length at hj
      have hget : digits.used.val[j]! = 0#u64 := by
        rw [hd_used, getElem!_pos _ j (by rw [List.length_replicate]; show j < base.modes.val.length; omega),
          List.getElem_replicate]
      rw [hget]
      have hmj : ModeOk (base.modes.val[j]!) := by
        rw [getElem!_pos base.modes.val j (by omega)]; exact hbase_ok _ (List.getElem_mem (by omega))
      exact hmj
    step with compose_axes_spec base rhs digits hbase_ok hd_len hd_init hroom as ⟨r1, digits1, _, hr1⟩
    cases r1 with
    | Err e =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok res =>
      obtain ⟨hrhs_ok, hres_ok, hres_pos, _, hres_sz, src, out, hlen_so, hsok, heok,
        hsrc_sz, hout_sz, hsrc_crd, hres_mod, hmatch, hdig1⟩ := hr1
      simp only [bind_ok]
      cases hcarry1 : digits1.carry with
      | true =>
        simp only [↓reduceIte]
        apply WP.spec_bind (matches_composition_spec base rhs res)
        intro r2 hr2
        cases r2 with
        | Err _ =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok _ =>
          simp only [bind_ok, WP.spec_ok]
          refine ⟨hself_ok, hrhs_ok, hres_ok, hres_pos, hres_sz, fun idx hidx => ?_⟩
          rw [hr2 idx hidx, hbase_crd]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        obtain ⟨_, hdig_bound⟩ := hdig1 hcarry1
        have hnc : ∀ j, j + 1 < base.modes.val.length →
            digitUsed base.modes.val j src < (base.modes.val[j]!).shape.val := by
          intro j hj
          obtain ⟨hu, hlt⟩ := hdig_bound j hj
          have hu0 : (digits.used.val[j]!).val = 0 := by
            have hget : digits.used.val[j]! = 0#u64 := by
              rw [hd_used, getElem!_pos _ j (by rw [List.length_replicate]; show j < base.modes.val.length; omega),
                List.getElem_replicate]
            rw [hget]; rfl
          omega
        have hres_j : ∀ j < res.modes.val.length, ModeOk (res.modes.val[j]!) := fun j hj => by
          rw [getElem!_pos res.modes.val j hj]; exact hres_ok _ (List.getElem_mem hj)
        have hrhs_j : ∀ j < rhs.modes.val.length, ModeOk (rhs.modes.val[j]!) := fun j hj => by
          rw [getElem!_pos rhs.modes.val j hj]; exact hrhs_ok _ (List.getElem_mem hj)
        refine ⟨hself_ok, hrhs_ok, hres_ok, hres_pos, hres_sz, fun idx hidx => ?_⟩
        have hcomp := (crd2idxPrefix_crd2idxMod_of_no_carry base.modes.val src out
          hbase_ok hsok hlen_so hmatch hnc idx).2
        rw [← crd2idxMod_eq_crd2idx res.modes.val idx hres_j (by rwa [hres_sz]),
          ← crd2idxMod_eq_crd2idx rhs.modes.val idx hrhs_j hidx,
          hres_mod idx, ← hcomp, hsrc_crd idx, hbase_crd]

/-- CuTe logical divide `self.logical_divide(tiler)`: whenever accepted (`Ok (tile, rest)`),
both inputs and both halves are valid positive-extent layouts, and there exists a valid complement
`comp` of `tiler` up to `size(self)` satisfying:
- `DisjointTiling (posModes tiler) comp (posModeSize tiler * size comp)` and
  `size(self) ≤ posModeSize(tiler) * size(comp)`;
- `size(tile) = size(tiler)` and `size(rest) = size(comp)`;
- for every `i < size(tiler)` and `j < size(comp)`:
  `crd2idx(tile, i) + crd2idx(rest, j) = crd2idx(self, crd2idx(tiler, i) + crd2idx(comp, j))`. -/
theorem flat_layout_logical_divide_spec (self tiler : layout.FlatLayout)
    (hroom : 128 * tiler.modes.length + 128 ≤ Usize.max) :
    layout.FlatLayout.logical_divide self tiler ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok (tile, rest) =>
          FlatLayoutOk self ∧ FlatLayoutOk tiler ∧ FlatLayoutOk tile ∧ FlatLayoutOk rest ∧
            0 < tile.modes.length ∧ 0 < rest.modes.length ∧
            modeListSize tile.modes.val = modeListSize tiler.modes.val ∧
            ∃ comp : layout.FlatLayout,
              FlatLayoutOk comp ∧ 0 < comp.modes.length ∧
              modeListSize rest.modes.val = modeListSize comp.modes.val ∧
              modeListSize self.modes.val ≤ posModeSize tiler.modes.val * modeListSize comp.modes.val ∧
              DisjointTiling (posModes tiler.modes.val) comp.modes.val
                (posModeSize tiler.modes.val * modeListSize comp.modes.val) ∧
              ∀ i < modeListSize tiler.modes.val, ∀ j < modeListSize comp.modes.val,
                crd2idxPrefix tile.modes.val i tile.modes.length +
                  crd2idxPrefix rest.modes.val j rest.modes.length =
                crd2idxPrefix self.modes.val
                  (crd2idxPrefix tiler.modes.val i tiler.modes.length +
                    crd2idxPrefix comp.modes.val j comp.modes.length)
                  self.modes.length ⦄ := by
  unfold layout.FlatLayout.logical_divide
  apply WP.spec_bind (flat_layout_coalesced_spec self true)
  intro r hr
  cases r with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok base =>
    obtain ⟨hself_ok, hbase_ok, _, _, hbase_sz, _, _, hbase_open⟩ := hr
    have hbase_crd : ∀ x, crd2idxPrefix base.modes.val x base.modes.length =
        crd2idxPrefix self.modes.val x self.modes.length := hbase_open rfl
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (flat_layout_size_spec base)
    intro r1 hr1
    cases r1 with
    | Err _ =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok bsz =>
      have hbsz_eq : bsz.val = modeListSize self.modes.val := hr1.trans hbase_sz
      simp only [bind_ok]
      apply WP.spec_bind (flat_layout_complement_spec tiler bsz (by omega))
      intro r2 hr2
      cases r2 with
      | Err _ =>
        simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | Ok comp =>
        obtain ⟨_, htiler_ok, hcomp_ok, hcomp_pos, hcomp_le, _, hcomp_cov, hcomp_tile, _⟩ := hr2
        simp only [bind_ok]
        apply WP.spec_bind (flat_layout_digits_spec base)
        intro digits ⟨hd_carry, hd_used⟩
        have hd_len : digits.used.length = base.modes.length := by
          show digits.used.val.length = base.modes.length
          rw [hd_used, List.length_replicate]
        have hd_init : digits.carry = false →
            ∀ j, j + 1 < base.modes.length →
              (digits.used.val[j]!).val < (base.modes.val[j]!).shape.val := by
          intro _ j hj
          change j + 1 < base.modes.val.length at hj
          have hget : digits.used.val[j]! = 0#u64 := by
            rw [hd_used, getElem!_pos _ j (by rw [List.length_replicate]; show j < base.modes.val.length; omega),
              List.getElem_replicate]
          rw [hget]
          have hmj : ModeOk (base.modes.val[j]!) := by
            rw [getElem!_pos base.modes.val j (by omega)]; exact hbase_ok _ (List.getElem_mem (by omega))
          exact hmj
        step with compose_axes_spec base tiler digits hbase_ok hd_len hd_init (by omega) as ⟨r3, digits1, hd1_len, hr3⟩
        cases r3 with
        | Err e =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok tile =>
          obtain ⟨_, htile_ok, htile_pos, htile_le, htile_sz, src_t, out_t, hlen_t, hst_ok, hot_ok,
            hst_sz, hot_sz, hst_crd, htile_mod, hmatch_t, hdig1⟩ := hr3
          simp only [bind_ok]
          have hd1_init : digits1.carry = false →
              ∀ j, j + 1 < base.modes.length →
                (digits1.used.val[j]!).val < (base.modes.val[j]!).shape.val :=
            fun hc j hj => ((hdig1 hc).2 j hj).2
          have hcomp_room : 64 * comp.modes.length ≤ Usize.max := by omega
          step with compose_axes_spec base comp digits1 hbase_ok hd1_len hd1_init hcomp_room as ⟨r4, digits2, _, hr4⟩
          cases r4 with
          | Err e =>
            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          | Ok rest =>
            obtain ⟨_, hrest_ok, hrest_pos, hrest_le, hrest_sz, src_r, out_r, hlen_r, hsr_ok, hor_ok,
              hsr_sz, hor_sz, hsr_crd, hrest_mod, hmatch_r, hdig2⟩ := hr4
            simp only [bind_ok]
            have htile_j : ∀ j < tile.modes.val.length, ModeOk (tile.modes.val[j]!) := fun j hj => by
              rw [getElem!_pos tile.modes.val j hj]; exact htile_ok _ (List.getElem_mem hj)
            have hrest_j : ∀ j < rest.modes.val.length, ModeOk (rest.modes.val[j]!) := fun j hj => by
              rw [getElem!_pos rest.modes.val j hj]; exact hrest_ok _ (List.getElem_mem hj)
            have htiler_j : ∀ j < tiler.modes.val.length, ModeOk (tiler.modes.val[j]!) := fun j hj => by
              rw [getElem!_pos tiler.modes.val j hj]; exact htiler_ok _ (List.getElem_mem hj)
            have hcomp_j : ∀ j < comp.modes.val.length, ModeOk (comp.modes.val[j]!) := fun j hj => by
              rw [getElem!_pos comp.modes.val j hj]; exact hcomp_ok _ (List.getElem_mem hj)
            cases hcarry2 : digits2.carry with
            | true =>
              simp only [↓reduceIte]
              have hfit1 : tiler.modes.length + comp.modes.length ≤ Usize.max := by omega
              have hfit2 : tile.modes.length + rest.modes.length ≤ Usize.max := by omega
              apply WP.spec_bind (flat_layout_beside_spec tiler comp hfit1)
              intro fl hfl
              apply WP.spec_bind (flat_layout_beside_spec tile rest hfit2)
              intro fl1 hfl1
              apply WP.spec_bind (matches_composition_spec base fl fl1)
              intro r5 hr5
              cases r5 with
              | Err _ =>
                simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
              | Ok _ =>
                simp only [bind_ok, WP.spec_ok]
                refine ⟨hself_ok, htiler_ok, htile_ok, hrest_ok, htile_pos, hrest_pos, htile_sz,
                  comp, hcomp_ok, hcomp_pos, hrest_sz, by rwa [← hbsz_eq], hcomp_tile,
                  fun i hi j hj => ?_⟩
                set S := modeListSize tiler.modes.val
                have hS_pos : 0 < S := modeListSize_pos_of_ok tiler.modes.val htiler_ok
                set idx := i + j * S
                have hidx_lt : idx < modeListSize fl.modes.val := by
                  rw [hfl, modeListSize_append_list]
                  have h1 : j * S + S ≤ modeListSize comp.modes.val * S := by
                    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right S (by omega)
                  have hcomm : S * modeListSize comp.modes.val = modeListSize comp.modes.val * S :=
                    Nat.mul_comm _ _
                  dsimp only [idx, S] at h1 hcomm ⊢; omega
                have hidx_lt1 : idx < modeListSize fl1.modes.val := by
                  rw [hfl1, modeListSize_append_list, htile_sz, hrest_sz]
                  rwa [hfl, modeListSize_append_list] at hidx_lt
                have hfl_ok : ∀ k < fl.modes.val.length, ModeOk (fl.modes.val[k]!) := fun k hk => by
                  rw [getElem!_pos fl.modes.val k hk]
                  have hm : fl.modes.val[k] ∈ tiler.modes.val ++ comp.modes.val := by
                    rw [← hfl]; exact List.getElem_mem hk
                  rw [List.mem_append] at hm
                  rcases hm with hm | hm
                  · exact htiler_ok _ hm
                  · exact hcomp_ok _ hm
                have hfl1_ok : ∀ k < fl1.modes.val.length, ModeOk (fl1.modes.val[k]!) := fun k hk => by
                  rw [getElem!_pos fl1.modes.val k hk]
                  have hm : fl1.modes.val[k] ∈ tile.modes.val ++ rest.modes.val := by
                    rw [← hfl1]; exact List.getElem_mem hk
                  rw [List.mem_append] at hm
                  rcases hm with hm | hm
                  · exact htile_ok _ hm
                  · exact hrest_ok _ hm
                have hmod_i : idx % S = i := by
                  show (i + j * S) % S = i
                  rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
                have hdiv_j : idx / S = j := by
                  show (i + j * S) / S = j
                  rw [Nat.add_mul_div_right i j hS_pos, Nat.div_eq_of_lt hi, Nat.zero_add]
                have hfl_eval : crd2idxPrefix fl.modes.val idx fl.modes.length =
                    crd2idxPrefix tiler.modes.val i tiler.modes.length +
                      crd2idxPrefix comp.modes.val j comp.modes.length := by
                  rw [← crd2idxMod_eq_crd2idx fl.modes.val idx hfl_ok hidx_lt,
                    hfl, crd2idxMod_append_list tiler.modes.val comp.modes.val idx htiler_ok,
                    hmod_i, hdiv_j,
                    crd2idxMod_eq_crd2idx tiler.modes.val i htiler_j hi,
                    crd2idxMod_eq_crd2idx comp.modes.val j hcomp_j hj]
                have hfl1_eval : crd2idxPrefix fl1.modes.val idx fl1.modes.length =
                    crd2idxPrefix tile.modes.val i tile.modes.length +
                      crd2idxPrefix rest.modes.val j rest.modes.length := by
                  rw [← crd2idxMod_eq_crd2idx fl1.modes.val idx hfl1_ok hidx_lt1,
                    hfl1, crd2idxMod_append_list tile.modes.val rest.modes.val idx htile_ok,
                    htile_sz, hmod_i, hdiv_j,
                    crd2idxMod_eq_crd2idx tile.modes.val i htile_j (by rwa [htile_sz]),
                    crd2idxMod_eq_crd2idx rest.modes.val j hrest_j (by rwa [hrest_sz])]
                have hm := hr5 idx hidx_lt
                rw [hfl1_eval, hfl_eval, hbase_crd] at hm
                exact hm
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              obtain ⟨hcarry1, hdig2_bound⟩ := hdig2 hcarry2
              obtain ⟨_, hdig1_bound⟩ := hdig1 hcarry1
              have hnc : ∀ j, j + 1 < base.modes.val.length →
                  digitUsed base.modes.val j (src_t ++ src_r) < (base.modes.val[j]!).shape.val := by
                intro j hj
                obtain ⟨hu2, hlt2⟩ := hdig2_bound j hj
                obtain ⟨hu1, _⟩ := hdig1_bound j hj
                have hu0 : (digits.used.val[j]!).val = 0 := by
                  have hget : digits.used.val[j]! = 0#u64 := by
                    rw [hd_used, getElem!_pos _ j (by rw [List.length_replicate]; show j < base.modes.val.length; omega),
                      List.getElem_replicate]
                  rw [hget]; rfl
                rw [digitUsed_append]
                omega
              have hsrc_ok : ∀ m ∈ src_t ++ src_r, ModeOk m := fun m hm => by
                rw [List.mem_append] at hm
                rcases hm with hm | hm
                · exact hst_ok m hm
                · exact hsr_ok m hm
              have hmatch_all : ∀ k < (src_t ++ src_r).length,
                  ((out_t ++ out_r)[k]!).shape = ((src_t ++ src_r)[k]!).shape ∧
                  ((out_t ++ out_r)[k]!).stride.val =
                    crd2idxPrefix base.modes.val ((src_t ++ src_r)[k]!).stride.val base.modes.length := by
                intro k hk
                rw [List.length_append] at hk
                rcases Nat.lt_or_ge k src_t.length with hlt_k | hge_k
                · rw [getElem!_pos (out_t ++ out_r) k (by rw [List.length_append]; omega),
                    getElem!_pos (src_t ++ src_r) k (by rw [List.length_append]; omega),
                    List.getElem_append_left (by omega), List.getElem_append_left hlt_k,
                    ← getElem!_pos out_t k (by omega), ← getElem!_pos src_t k hlt_k]
                  exact hmatch_t k hlt_k
                · rw [getElem!_pos (out_t ++ out_r) k (by rw [List.length_append]; omega),
                    getElem!_pos (src_t ++ src_r) k (by rw [List.length_append]; omega),
                    List.getElem_append_right (by omega), List.getElem_append_right hge_k,
                    ← getElem!_pos out_r (k - out_t.length) (by omega),
                    ← getElem!_pos src_r (k - src_t.length) (by omega)]
                  have heq_idx : k - out_t.length = k - src_t.length := by omega
                  rw [heq_idx]
                  exact hmatch_r (k - src_t.length) (by omega)
              refine ⟨hself_ok, htiler_ok, htile_ok, hrest_ok, htile_pos, hrest_pos, htile_sz,
                comp, hcomp_ok, hcomp_pos, hrest_sz, by rwa [← hbsz_eq], hcomp_tile,
                fun i hi j hj => ?_⟩
              set S := modeListSize tiler.modes.val
              have hS_pos : 0 < S := modeListSize_pos_of_ok tiler.modes.val htiler_ok
              set idx := i + j * S
              have hmod_i : idx % S = i := by
                show (i + j * S) % S = i
                rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
              have hdiv_j : idx / S = j := by
                show (i + j * S) / S = j
                rw [Nat.add_mul_div_right i j hS_pos, Nat.div_eq_of_lt hi, Nat.zero_add]
              have hcomp_eq := (crd2idxPrefix_crd2idxMod_of_no_carry base.modes.val
                (src_t ++ src_r) (out_t ++ out_r) hbase_ok hsrc_ok
                (by rw [List.length_append, List.length_append, hlen_t, hlen_r])
                hmatch_all hnc idx).2
              rw [crd2idxMod_append_list src_t src_r idx hst_ok,
                crd2idxMod_append_list out_t out_r idx hot_ok,
                hst_sz, hot_sz, hmod_i, hdiv_j, hst_crd i, hsr_crd j,
                ← htile_mod i, ← hrest_mod j,
                crd2idxMod_eq_crd2idx tiler.modes.val i htiler_j hi,
                crd2idxMod_eq_crd2idx comp.modes.val j hcomp_j hj,
                crd2idxMod_eq_crd2idx tile.modes.val i htile_j (by rwa [htile_sz]),
                crd2idxMod_eq_crd2idx rest.modes.val j hrest_j (by rwa [hrest_sz]),
                hbase_crd] at hcomp_eq
              exact hcomp_eq.symm

/-- CuTe logical product `self.logical_product(tiler)`: whenever accepted (`Ok (a, rep)`),
`a = self`, both inputs and `rep` are valid positive-extent layouts with `size(rep) = size(tiler)`,
and there exists a valid complement `comp` of `self` up to `size(self) * cosize(tiler)` such that:
- `DisjointTiling (posModes self) comp (posModeSize self * size comp)` and `cosize(tiler) ≤ size(comp)`;
- `crd2idx(rep, j) = crd2idx(comp, crd2idx(tiler, j))` for every `j < size(tiler)`;
- tiles at distinct `tiler` offsets are strictly disjoint:
  `crd2idxMod(posModes self, i₁) + crd2idx(rep, j₁) = crd2idxMod(posModes self, i₂) + crd2idx(rep, j₂)`
  implies `i₁ = i₂` and `crd2idx(tiler, j₁) = crd2idx(tiler, j₂)`. -/
theorem flat_layout_logical_product_spec (self tiler : layout.FlatLayout)
    (hself_room : self.modes.length < Usize.max)
    (htiler_room : 64 * tiler.modes.length ≤ Usize.max) :
    layout.FlatLayout.logical_product self tiler ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok (a, rep) =>
          a = self ∧ FlatLayoutOk self ∧ FlatLayoutOk tiler ∧ FlatLayoutOk rep ∧
            0 < rep.modes.length ∧
            modeListSize rep.modes.val = modeListSize tiler.modes.val ∧
            ∃ comp : layout.FlatLayout,
              FlatLayoutOk comp ∧ 0 < comp.modes.length ∧
              modeListCosize tiler.modes.val ≤ modeListSize comp.modes.val ∧
              modeListSize self.modes.val * modeListCosize tiler.modes.val ≤
                posModeSize self.modes.val * modeListSize comp.modes.val ∧
              DisjointTiling (posModes self.modes.val) comp.modes.val
                (posModeSize self.modes.val * modeListSize comp.modes.val) ∧
              (∀ j < modeListSize tiler.modes.val,
                crd2idxPrefix rep.modes.val j rep.modes.length =
                  crd2idxPrefix comp.modes.val
                    (crd2idxPrefix tiler.modes.val j tiler.modes.length)
                    comp.modes.length) ∧
              (∀ i₁ i₂, i₁ < posModeSize self.modes.val → i₂ < posModeSize self.modes.val →
                ∀ j₁ j₂, j₁ < modeListSize tiler.modes.val → j₂ < modeListSize tiler.modes.val →
                crd2idxMod (posModes self.modes.val) i₁ +
                  crd2idxPrefix rep.modes.val j₁ rep.modes.length =
                crd2idxMod (posModes self.modes.val) i₂ +
                  crd2idxPrefix rep.modes.val j₂ rep.modes.length →
                i₁ = i₂ ∧
                  crd2idxPrefix tiler.modes.val j₁ tiler.modes.length =
                    crd2idxPrefix tiler.modes.val j₂ tiler.modes.length) ⦄ := by
  unfold layout.FlatLayout.logical_product
  apply WP.spec_bind (flat_layout_size_spec self)
  intro r hr
  cases r with
  | Err _ =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok a_size =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    apply WP.spec_bind (flat_layout_cosize_spec tiler)
    intro r1 hr1
    cases r1 with
    | Err _ =>
      simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    | Ok b_cosize =>
      obtain ⟨htiler_ok, hb_cos⟩ := hr1
      simp only [bind_ok, lift]
      cases hmul : U64.checked_mul a_size b_cosize with
      | none =>
        simp [core.option.Option.ok_or,
          core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
      | some cotarget =>
        have hct_eq : cotarget.val = modeListSize self.modes.val * modeListCosize tiler.modes.val := by
          rw [u64_checked_mul_some hmul, hr, hb_cos]
        simp only [core.option.Option.ok_or, bind_ok]
        apply WP.spec_bind (flat_layout_complement_spec self cotarget hself_room)
        intro r3 hr3
        cases r3 with
        | Err _ =>
          simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
        | Ok comp =>
          obtain ⟨_, hself_ok, hcomp_ok, hcomp_pos, _, _, hcomp_cov, hcomp_tile, _⟩ := hr3
          simp only [bind_ok]
          apply WP.spec_bind (flat_layout_compose_spec comp tiler htiler_room)
          intro r4 hr4
          cases r4 with
          | Err _ =>
            simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
          | Ok rep =>
            obtain ⟨_, _, hrep_ok, hrep_pos, hrep_sz, hrep_crd⟩ := hr4
            simp only [bind_ok]
            apply WP.spec_bind (flat_layout_clone_spec self)
            intro fl hfl
            simp only [WP.spec_ok]
            have hcov : modeListSize self.modes.val * modeListCosize tiler.modes.val ≤
                posModeSize self.modes.val * modeListSize comp.modes.val := by
              rwa [← hct_eq]
            have hpos_pos : 0 < posModeSize self.modes.val := by
              rw [← modeListSize_posModes]
              exact modeListSize_pos_of_ok _ (fun x hx => hself_ok x (mem_posModes.mp hx).1)
            have hpos_le : posModeSize self.modes.val ≤ modeListSize self.modes.val :=
              posModeSize_le_modeListSize self.modes.val hself_ok
            have hcos_le_comp : modeListCosize tiler.modes.val ≤ modeListSize comp.modes.val := by
              have h1 : posModeSize self.modes.val * modeListCosize tiler.modes.val ≤
                  modeListSize self.modes.val * modeListCosize tiler.modes.val :=
                Nat.mul_le_mul_right _ hpos_le
              exact Nat.le_of_mul_le_mul_left (le_trans h1 hcov) hpos_pos
            have hcomp_j : ∀ j < comp.modes.val.length, ModeOk (comp.modes.val[j]!) := fun j hj => by
              rw [getElem!_pos comp.modes.val j hj]; exact hcomp_ok _ (List.getElem_mem hj)
            refine ⟨hfl, hself_ok, htiler_ok, hrep_ok, hrep_pos, hrep_sz,
              comp, hcomp_ok, hcomp_pos, hcos_le_comp, hcov, hcomp_tile, hrep_crd,
              fun i₁ i₂ hi₁ hi₂ j₁ j₂ hj₁ hj₂ heq => ?_⟩
            have ht₁_lt : crd2idxPrefix tiler.modes.val j₁ tiler.modes.length < modeListSize comp.modes.val :=
              lt_of_lt_of_le (crd2idxPrefix_lt_cosize tiler.modes.val j₁ htiler_ok hj₁) hcos_le_comp
            have ht₂_lt : crd2idxPrefix tiler.modes.val j₂ tiler.modes.length < modeListSize comp.modes.val :=
              lt_of_lt_of_le (crd2idxPrefix_lt_cosize tiler.modes.val j₂ htiler_ok hj₂) hcos_le_comp
            rw [hrep_crd j₁ hj₁, hrep_crd j₂ hj₂,
              ← crd2idxMod_eq_crd2idx comp.modes.val _ hcomp_j ht₁_lt,
              ← crd2idxMod_eq_crd2idx comp.modes.val _ hcomp_j ht₂_lt] at heq
            exact hcomp_tile.2.2.1 i₁ i₂ _ _
              (by rwa [modeListSize_posModes]) (by rwa [modeListSize_posModes]) ht₁_lt ht₂_lt heq

end Rime.Cute
