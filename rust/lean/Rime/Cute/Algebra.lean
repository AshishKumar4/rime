import Rime.Cute.Layout

/-!
# Algebraic CuTe layout laws (`rime_cute::layout`)

Unbounded Lean 4 proofs (soundness, completeness, and exact error characterization) over
`FlatLayout`'s algebraic transformations and structural predicates:
- `flat_layout_coalesce_spec`: errors only when `self` is invalid or `size > u64::MAX`; on `Ok`,
  preserves validity (`FlatLayoutOk`), exact `size`, exact `cosize`, and exact `crd2idx` for every
  in-bounds flat index `idx < size`.
- `flat_layout_contiguous_stride_spec`: errors only when `self` is invalid or `m0.stride * size`
  overflows `u64` (for the minimum-stride active mode `m0`); `Ok none` iff no stride `s > 0` makes
  `crd2idx` a bijection onto `{0, s, ..., (size - 1) * s}`; `Ok (some s)` iff `HasContiguousStride`
  with `spanSum = s * (size - 1)`.
- `flat_layout_is_contiguous_spec` and `flat_layout_is_bijective_spec`: sound and complete
  characterization — `Ok b` proves `b = true ↔ HasContiguousStride self 1` (bijection
  `[0, size) ↔ [0, size)`), and errors only when `self` is invalid or `u64` overflows.
- `flat_layout_complement_spec`: characterizes every error variant and on `Ok c` proves exact
  disjoint-tiling bijection `DisjointTiling (posModes self) c (posModeSize self * size c)` (plus
  concatenated bijection `HasContiguousStride (self ++ c) 1` when active modes have positive stride),
  exact span identity `spanSum(self) + spanSum(c) + 1 = posModeSize(self) * size(c)`, and coverage
  `≥ cotarget`.
-/

open Aeneas Aeneas.Std Result rime_cute Rime.Canon

namespace Rime.Cute

/-! ## Modular `crd2idx` and positive-stride extent helpers -/

/-- Product of shapes of positive-stride modes (those contributing to the covered co-domain). -/
def posModeSize (ms : List layout.Mode) : ℕ :=
  ms.foldl (fun acc m => if 0 < m.stride.val then acc * m.shape.val else acc) 1

/-- Positive-stride modes of a layout in order. -/
def posModes (ms : List layout.Mode) : List layout.Mode :=
  ms.filter (fun m => decide (0 < m.stride.val))

/-- `HasContiguousStride ms s` holds when `s > 0` and `crd2idx` is a bijection from
`[0, size ms)` onto `{0, s, 2s, ..., (size ms - 1) * s}`. -/
def HasContiguousStride (ms : List layout.Mode) (s : ℕ) : Prop :=
  0 < s ∧
  (∀ i j, i < modeListSize ms → j < modeListSize ms →
    crd2idxPrefix ms i ms.length = crd2idxPrefix ms j ms.length → i = j) ∧
  (∀ k < modeListSize ms, ∃ i < modeListSize ms,
    crd2idxPrefix ms i ms.length = s * k)

/-- Exact modular `crd2idx` sum over all modes (coincides with `crd2idxPrefix` for `idx < size`). -/
def crd2idxModPrefix (ms : List layout.Mode) (idx : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      let rem := idx / modeListSize (ms.take n)
      crd2idxModPrefix ms idx n + (rem % (ms[n]!).shape.val) * (ms[n]!).stride.val

def crd2idxMod (ms : List layout.Mode) (idx : ℕ) : ℕ :=
  crd2idxModPrefix ms idx ms.length

/-- `DisjointTiling l₁ l₂ N` states that `(i, j) ↦ crd2idxMod l₁ i + crd2idxMod l₂ j` is an
exact bijection from `[0, size l₁) × [0, size l₂)` onto `[0, N)`. -/
def DisjointTiling (l₁ l₂ : List layout.Mode) (N : ℕ) : Prop :=
  modeListSize l₁ * modeListSize l₂ = N ∧
  (∀ i < modeListSize l₁, ∀ j < modeListSize l₂,
    crd2idxMod l₁ i + crd2idxMod l₂ j < N) ∧
  (∀ i₁ i₂ j₁ j₂, i₁ < modeListSize l₁ → i₂ < modeListSize l₁ →
    j₁ < modeListSize l₂ → j₂ < modeListSize l₂ →
    crd2idxMod l₁ i₁ + crd2idxMod l₂ j₁ = crd2idxMod l₁ i₂ + crd2idxMod l₂ j₂ →
    i₁ = i₂ ∧ j₁ = j₂) ∧
  (∀ y < N, ∃ i < modeListSize l₁, ∃ j < modeListSize l₂,
    crd2idxMod l₁ i + crd2idxMod l₂ j = y)

/-- Running coverage extent across stride-sorted active modes: starts at `1` and advances to
`m.stride * m.shape` on each positive-stride mode `m`. -/
def complementExtent (ms : List layout.Mode) : ℕ :=
  ms.foldl (fun cur m => if 0 < m.stride.val then m.stride.val * m.shape.val else cur) 1

/-- Non-decreasing stride order across a mode list. -/
def SortedByStride (ms : List layout.Mode) : Prop :=
  ∀ a b, a < b → b < ms.length → (ms[a]!).stride.val ≤ (ms[b]!).stride.val

private theorem complementExtent_append (ms : List layout.Mode) (m : layout.Mode) :
    complementExtent (ms ++ [m]) =
      if 0 < m.stride.val then m.stride.val * m.shape.val else complementExtent ms := by
  unfold complementExtent
  rw [List.foldl_append]
  rfl

private theorem complementExtent_take_succ (ms : List layout.Mode) {i : ℕ} (hi : i < ms.length) :
    complementExtent (ms.take (i + 1)) =
      if 0 < (ms[i]!).stride.val then (ms[i]!).stride.val * (ms[i]!).shape.val
      else complementExtent (ms.take i) := by
  rw [List.take_succ_eq_append_getElem hi, complementExtent_append, getElem!_pos ms i hi]

private theorem u64_val_le_max (x : U64) : x.val ≤ U64.max := by
  scalar_tac

/-- Every positive-stride mode before index `k` in `act` divides cleanly into the running
`complementExtent` and fits its product `stride * shape` in `u64`. -/
def ComplementPrefixOk (act : List layout.Mode) (k : ℕ) : Prop :=
  ∀ j < k, 0 < (act[j]!).stride.val →
    complementExtent (act.take j) ∣ (act[j]!).stride.val ∧
    (act[j]!).stride.val * (act[j]!).shape.val ≤ U64.max

theorem modeListSpanSum_cons (m : layout.Mode) (ms : List layout.Mode) :
    modeListSpanSum (m :: ms) = (m.shape.val - 1) * m.stride.val + modeListSpanSum ms := by
  have hfold : ∀ (xs : List layout.Mode) (a : ℕ),
      xs.foldl (fun acc x => acc + (x.shape.val - 1) * x.stride.val) a =
        a + xs.foldl (fun acc x => acc + (x.shape.val - 1) * x.stride.val) 0 := by
    intro xs
    induction xs with
    | nil => intro a; simp
    | cons x xs ih =>
      intro a
      simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (a + (x.shape.val - 1) * x.stride.val), ih ((x.shape.val - 1) * x.stride.val),
        Nat.add_assoc]
  unfold modeListSpanSum
  simp only [List.foldl_cons, Nat.zero_add]
  exact hfold ms ((m.shape.val - 1) * m.stride.val)

theorem posModeSize_cons (m : layout.Mode) (ms : List layout.Mode) :
    posModeSize (m :: ms) = (if 0 < m.stride.val then m.shape.val else 1) * posModeSize ms := by
  have hfold : ∀ (xs : List layout.Mode) (a : ℕ),
      xs.foldl (fun acc x => if 0 < x.stride.val then acc * x.shape.val else acc) a =
        a * xs.foldl (fun acc x => if 0 < x.stride.val then acc * x.shape.val else acc) 1 := by
    intro xs
    induction xs with
    | nil => intro a; simp
    | cons x xs ih =>
      intro a
      simp only [List.foldl_cons]
      by_cases hs : 0 < x.stride.val
      · simp only [hs, ↓reduceIte, Nat.one_mul]
        rw [ih (a * x.shape.val), ih x.shape.val, Nat.mul_assoc]
      · simp only [hs, ↓reduceIte]
        exact ih a
  unfold posModeSize
  simp only [List.foldl_cons]
  by_cases hs : 0 < m.stride.val
  · simp only [hs, ↓reduceIte, Nat.one_mul]
    exact hfold ms m.shape.val
  · simp only [hs, ↓reduceIte, Nat.one_mul]

private theorem posModeSize_append (ms : List layout.Mode) (m : layout.Mode) :
    posModeSize (ms ++ [m]) = posModeSize ms * (if 0 < m.stride.val then m.shape.val else 1) := by
  unfold posModeSize
  rw [List.foldl_append]
  by_cases hs : 0 < m.stride.val <;> simp [hs]

private theorem posModeSize_take_succ (ms : List layout.Mode) {i : ℕ} (hi : i < ms.length) :
    posModeSize (ms.take (i + 1)) =
      posModeSize (ms.take i) * (if 0 < (ms[i]!).stride.val then (ms[i]!).shape.val else 1) := by
  rw [List.take_succ_eq_append_getElem hi, posModeSize_append, getElem!_pos ms i hi]

private theorem modeListSize_perm {l₁ l₂ : List layout.Mode} (h : l₁.Perm l₂) :
    modeListSize l₁ = modeListSize l₂ := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [modeListSize_cons, modeListSize_cons, ih]
  | swap x y l =>
    rw [modeListSize_cons, modeListSize_cons, modeListSize_cons, modeListSize_cons]
    ring
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem modeListSpanSum_perm {l₁ l₂ : List layout.Mode} (h : l₁.Perm l₂) :
    modeListSpanSum l₁ = modeListSpanSum l₂ := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [modeListSpanSum_cons, modeListSpanSum_cons, ih]
  | swap x y l =>
    rw [modeListSpanSum_cons, modeListSpanSum_cons, modeListSpanSum_cons, modeListSpanSum_cons]
    omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem posModeSize_perm {l₁ l₂ : List layout.Mode} (h : l₁.Perm l₂) :
    posModeSize l₁ = posModeSize l₂ := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [posModeSize_cons, posModeSize_cons, ih]
  | swap x y l =>
    rw [posModeSize_cons, posModeSize_cons, posModeSize_cons, posModeSize_cons]
    ring
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem crd2idxModPrefix_take (ms : List layout.Mode) (idx k n : ℕ) (hkn : k ≤ n) :
    crd2idxModPrefix (ms.take n) idx k = crd2idxModPrefix ms idx k := by
  induction k with
  | zero => rfl
  | succ j ih =>
    unfold crd2idxModPrefix
    rw [ih (by omega), List.take_take, Nat.min_eq_left (by omega)]
    by_cases hjl : j < ms.length
    · rw [getElem!_pos (ms.take n) j (by rw [List.length_take]; omega),
        List.getElem_take, getElem!_pos ms j hjl]
    · rw [getElem!_neg (ms.take n) j (by rw [List.length_take]; omega),
        getElem!_neg ms j (by omega)]

theorem crd2idxMod_append (ms : List layout.Mode) (m : layout.Mode) (idx : ℕ) :
    crd2idxMod (ms ++ [m]) idx =
      crd2idxMod ms idx + ((idx / modeListSize ms) % m.shape.val) * m.stride.val := by
  unfold crd2idxMod
  rw [List.length_append, List.length_singleton]
  have htake : (ms ++ [m]).take ms.length = ms := List.take_left
  have hpre : crd2idxModPrefix (ms ++ [m]) idx ms.length = crd2idxModPrefix ms idx ms.length := by
    have := crd2idxModPrefix_take (ms ++ [m]) idx ms.length ms.length le_rfl
    rw [htake] at this
    exact this.symm
  have hget : (ms ++ [m])[ms.length]! = m := by
    rw [getElem!_pos (ms ++ [m]) ms.length (by simp)]
    simp
  simp only [crd2idxModPrefix, hpre, htake, hget]

theorem crd2idxMod_cons (m : layout.Mode) (ms : List layout.Mode) (idx : ℕ) :
    crd2idxMod (m :: ms) idx =
      (idx % m.shape.val) * m.stride.val + crd2idxMod ms (idx / m.shape.val) := by
  have hstep : ∀ k ≤ ms.length,
      crd2idxModPrefix (m :: ms) idx (k + 1) =
        (idx % m.shape.val) * m.stride.val + crd2idxModPrefix ms (idx / m.shape.val) k := by
    intro k hk
    induction k with
    | zero =>
      simp [crd2idxModPrefix, modeListSize]
    | succ j ih =>
      unfold crd2idxModPrefix
      rw [ih (by omega), List.take_succ_cons, modeListSize_cons, ← Nat.div_div_eq_div_mul,
        getElem!_pos (m :: ms) (j + 1) (by simp; omega), getElem!_pos ms j (by omega)]
      simp only [List.getElem_cons_succ, Nat.add_assoc]
  unfold crd2idxMod
  rw [List.length_cons]
  exact hstep ms.length le_rfl

theorem crd2idxMod_eq_crd2idx (ms : List layout.Mode) (idx : ℕ)
    (hok : ∀ j < ms.length, ModeOk (ms[j]!)) (hidx : idx < modeListSize ms) :
    crd2idxMod ms idx = crd2idxPrefix ms idx ms.length := by
  unfold crd2idxMod
  have hlt : ∀ n < ms.length, crd2idxModPrefix ms idx n = crd2idxPrefix ms idx n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ k ih =>
      unfold crd2idxModPrefix crd2idxPrefix
      have hne : k + 1 ≠ ms.length := by omega
      simp only [hne, ↓reduceIte, ih (by omega)]
  cases hlen : ms.length with
  | zero => rfl
  | succ k =>
    unfold crd2idxModPrefix crd2idxPrefix
    have hkeq : k + 1 = ms.length := hlen.symm
    simp only [hkeq, ↓reduceIte, hlt k (by omega)]
    have hk : k < ms.length := by omega
    have htake : ms.take (k + 1) = ms := List.take_of_length_le (by omega)
    have hsz : modeListSize ms = modeListSize (ms.take k) * (ms[k]!).shape.val := by
      calc modeListSize ms
        _ = modeListSize (ms.take (k + 1)) := by rw [htake]
        _ = modeListSize (ms.take k) * (ms[k]!).shape.val := modeListSize_take_succ ms hk
    have hpos_pre : 0 < modeListSize (ms.take k) :=
      modeListSize_take_pos ms k (fun j hj _ => hok j (by omega))
    have hrem : idx / modeListSize (ms.take k) < (ms[k]!).shape.val :=
      Nat.div_lt_of_lt_mul (by rwa [← hsz])
    rw [Nat.mod_eq_of_lt hrem]

/-! ## Bijection equivalence between reordered / unit-stripped mode lists -/

/-- Two mode lists evaluate the same `crd2idxMod` multiset via an explicit domain bijection. -/
private def ModeEquiv (l₁ l₂ : List layout.Mode) : Prop :=
  ∃ (σ τ : ℕ → ℕ),
    (∀ i < modeListSize l₁, σ i < modeListSize l₂ ∧ τ (σ i) = i ∧
      crd2idxMod l₂ (σ i) = crd2idxMod l₁ i) ∧
    (∀ j < modeListSize l₂, τ j < modeListSize l₁ ∧ σ (τ j) = j)

private theorem modeEquiv_refl (l : List layout.Mode) : ModeEquiv l l :=
  ⟨id, id, fun _ hi => ⟨hi, rfl, rfl⟩, fun _ hj => ⟨hj, rfl⟩⟩

private theorem modeEquiv_symm {l₁ l₂ : List layout.Mode} (h : ModeEquiv l₁ l₂) :
    ModeEquiv l₂ l₁ := by
  obtain ⟨σ, τ, hσ, hτ⟩ := h
  refine ⟨τ, σ, fun j hj => ?_, fun i hi => ⟨(hσ i hi).1, (hσ i hi).2.1⟩⟩
  obtain ⟨hlt, hst⟩ := hτ j hj
  have hcrd := (hσ (τ j) hlt).2.2
  rw [hst] at hcrd
  exact ⟨hlt, hst, hcrd.symm⟩

private theorem modeEquiv_trans {l₁ l₂ l₃ : List layout.Mode}
    (h12 : ModeEquiv l₁ l₂) (h23 : ModeEquiv l₂ l₃) : ModeEquiv l₁ l₃ := by
  obtain ⟨σ1, τ1, hσ1, hτ1⟩ := h12
  obtain ⟨σ2, τ2, hσ2, hτ2⟩ := h23
  refine ⟨fun i => σ2 (σ1 i), fun k => τ1 (τ2 k), fun i hi => ?_, fun k hk => ?_⟩
  · obtain ⟨h1, ht1, hc1⟩ := hσ1 i hi
    obtain ⟨h2, ht2, hc2⟩ := hσ2 (σ1 i) h1
    exact ⟨h2, by dsimp only; rw [ht2, ht1], hc2.trans hc1⟩
  · obtain ⟨h2, hs2⟩ := hτ2 k hk
    obtain ⟨h1, hs1⟩ := hτ1 (τ2 k) h2
    exact ⟨h1, by dsimp only; rw [hs1, hs2]⟩

private theorem modeEquiv_cons (m : layout.Mode) (hm : ModeOk m)
    {l₁ l₂ : List layout.Mode} (h : ModeEquiv l₁ l₂) :
    ModeEquiv (m :: l₁) (m :: l₂) := by
  obtain ⟨σ, τ, hσ, hτ⟩ := h
  have hmpos : 0 < m.shape.val := hm
  refine ⟨fun i => i % m.shape.val + m.shape.val * σ (i / m.shape.val),
    fun j => j % m.shape.val + m.shape.val * τ (j / m.shape.val),
    fun i hi => ?_, fun j hj => ?_⟩
  · rw [modeListSize_cons] at hi ⊢
    have hq : i / m.shape.val < modeListSize l₁ := Nat.div_lt_of_lt_mul hi
    have hr : i % m.shape.val < m.shape.val := Nat.mod_lt i hmpos
    obtain ⟨hσq, hτσ, hcrd⟩ := hσ (i / m.shape.val) hq
    set v := i % m.shape.val + m.shape.val * σ (i / m.shape.val)
    have hv_mod : v % m.shape.val = i % m.shape.val := by
      dsimp only [v]
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
    have hv_div : v / m.shape.val = σ (i / m.shape.val) := by
      dsimp only [v]
      rw [Nat.add_mul_div_left _ _ hmpos, Nat.div_eq_of_lt hr, Nat.zero_add]
    have hv_lt : v < m.shape.val * modeListSize l₂ := by
      have hle : m.shape.val * (σ (i / m.shape.val) + 1) ≤ m.shape.val * modeListSize l₂ :=
        Nat.mul_le_mul_left m.shape.val hσq
      rw [Nat.mul_succ] at hle
      dsimp only [v]; omega
    refine ⟨hv_lt, ?_, ?_⟩
    · dsimp only
      rw [hv_mod, hv_div, hτσ, Nat.add_comm, Nat.div_add_mod]
    · dsimp only
      rw [crd2idxMod_cons, crd2idxMod_cons, hv_mod, hv_div, hcrd]
  · rw [modeListSize_cons] at hj ⊢
    have hq : j / m.shape.val < modeListSize l₂ := Nat.div_lt_of_lt_mul hj
    have hr : j % m.shape.val < m.shape.val := Nat.mod_lt j hmpos
    obtain ⟨hτq, hστ⟩ := hτ (j / m.shape.val) hq
    set v := j % m.shape.val + m.shape.val * τ (j / m.shape.val)
    have hv_mod : v % m.shape.val = j % m.shape.val := by
      dsimp only [v]
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
    have hv_div : v / m.shape.val = τ (j / m.shape.val) := by
      dsimp only [v]
      rw [Nat.add_mul_div_left _ _ hmpos, Nat.div_eq_of_lt hr, Nat.zero_add]
    have hv_lt : v < m.shape.val * modeListSize l₁ := by
      have hle : m.shape.val * (τ (j / m.shape.val) + 1) ≤ m.shape.val * modeListSize l₁ :=
        Nat.mul_le_mul_left m.shape.val hτq
      rw [Nat.mul_succ] at hle
      dsimp only [v]; omega
    refine ⟨hv_lt, ?_⟩
    dsimp only
    rw [hv_mod, hv_div, hστ, Nat.add_comm, Nat.div_add_mod]

private theorem modeEquiv_swap (x y : layout.Mode) (l : List layout.Mode)
    (hx : ModeOk x) (hy : ModeOk y) :
    ModeEquiv (x :: y :: l) (y :: x :: l) := by
  have hxp : 0 < x.shape.val := hx
  have hyp : 0 < y.shape.val := hy
  let swapF (a b : ℕ) (i : ℕ) : ℕ :=
    (i / a) % b + b * (i % a + a * ((i / a) / b))
  have hstep : ∀ (a b n i : ℕ), 0 < a → 0 < b → i < a * (b * n) →
      let v := swapF a b i
      v < b * (a * n) ∧ v % b = (i / a) % b ∧
      (v / b) % a = i % a ∧ (v / b) / a = (i / a) / b ∧ swapF b a v = i := by
    intro a b n i ha hb hi
    dsimp only [swapF]
    set d0 := i % a
    set q := i / a
    set d1 := q % b
    set r := q / b
    have hd0 : d0 < a := Nat.mod_lt i ha
    have hd1 : d1 < b := Nat.mod_lt q hb
    have hq_lt : q < b * n := Nat.div_lt_of_lt_mul hi
    have hr_lt : r < n := Nat.div_lt_of_lt_mul hq_lt
    set inner := d0 + a * r
    have hinner_lt : inner < a * n := by
      have hle : a * (r + 1) ≤ a * n := Nat.mul_le_mul_left a hr_lt
      rw [Nat.mul_succ] at hle
      dsimp only [inner]; omega
    set v := d1 + b * inner
    have hv_lt : v < b * (a * n) := by
      have hle : b * (inner + 1) ≤ b * (a * n) := Nat.mul_le_mul_left b hinner_lt
      rw [Nat.mul_succ] at hle
      dsimp only [v]; omega
    have hv_mod : v % b = d1 := by
      dsimp only [v]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd1]
    have hv_div : v / b = inner := by
      dsimp only [v]; rw [Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt hd1, Nat.zero_add]
    have hvb_mod : (v / b) % a = d0 := by
      rw [hv_div]; dsimp only [inner]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd0]
    have hvb_div : (v / b) / a = r := by
      rw [hv_div]; dsimp only [inner]; rw [Nat.add_mul_div_left _ _ ha, Nat.div_eq_of_lt hd0, Nat.zero_add]
    refine ⟨hv_lt, hv_mod, hvb_mod, hvb_div, ?_⟩
    rw [hv_mod, hvb_mod, hvb_div]
    have hq_eq : d1 + b * r = q := by rw [Nat.add_comm]; exact Nat.div_add_mod q b
    rw [hq_eq, Nat.add_comm]
    exact Nat.div_add_mod i a
  refine ⟨swapF x.shape.val y.shape.val, swapF y.shape.val x.shape.val, fun i hi => ?_, fun j hj => ?_⟩
  · rw [modeListSize_cons, modeListSize_cons] at hi ⊢
    obtain ⟨hlt, hvm, hvbm, hvbd, hinv⟩ := hstep x.shape.val y.shape.val (modeListSize l) i hxp hyp hi
    refine ⟨hlt, hinv, ?_⟩
    rw [crd2idxMod_cons, crd2idxMod_cons, crd2idxMod_cons, crd2idxMod_cons, hvm, hvbm, hvbd]
    omega
  · rw [modeListSize_cons, modeListSize_cons] at hj ⊢
    obtain ⟨hlt, _, _, _, hinv⟩ := hstep y.shape.val x.shape.val (modeListSize l) j hyp hxp hj
    exact ⟨hlt, hinv⟩

private theorem modeEquiv_of_perm {l₁ l₂ : List layout.Mode} (h : l₁.Perm l₂)
    (hok : ∀ m ∈ l₁, ModeOk m) : ModeEquiv l₁ l₂ := by
  induction h with
  | nil => exact modeEquiv_refl []
  | cons x _ ih =>
    exact modeEquiv_cons x (hok x (List.mem_cons_self ..))
      (ih fun m hm => hok m (List.mem_cons_of_mem x hm))
  | swap x y l =>
    exact modeEquiv_swap y x l
      (hok y (List.mem_cons_self ..))
      (hok x (List.mem_cons_of_mem y (List.mem_cons_self ..)))
  | trans h1 h2 ih1 ih2 =>
    exact modeEquiv_trans (ih1 hok) (ih2 fun m hm => hok m (h1.symm.subset hm))

private theorem modeEquiv_append_unit (l : List layout.Mode) (m : layout.Mode) (hm : m.shape.val = 1) :
    ModeEquiv (l ++ [m]) l := by
  refine ⟨id, id, fun i hi => ?_, fun j hj => ?_⟩
  · rw [modeListSize_append, hm, Nat.mul_one] at hi
    refine ⟨hi, rfl, ?_⟩
    rw [crd2idxMod_append, hm]
    simp [Nat.mod_one]
  · rw [modeListSize_append, hm, Nat.mul_one]
    exact ⟨hj, rfl⟩

private theorem modeEquiv_append_right {l₁ l₂ : List layout.Mode} (h : ModeEquiv l₁ l₂)
    (m : layout.Mode) (hm : ModeOk m) (hok1 : ∀ x ∈ l₁, ModeOk x) (hok2 : ∀ x ∈ l₂, ModeOk x) :
    ModeEquiv (l₁ ++ [m]) (l₂ ++ [m]) := by
  have h1 : ModeEquiv (l₁ ++ [m]) (m :: l₁) :=
    modeEquiv_of_perm (List.perm_append_singleton m l₁) (fun x hx => by
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx' | rfl
      · exact hok1 x hx'
      · exact hm)
  have h2 : ModeEquiv (m :: l₂) (l₂ ++ [m]) :=
    modeEquiv_of_perm (List.perm_append_singleton m l₂).symm (fun x hx => by
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact hm
      · exact hok2 x hx')
  exact modeEquiv_trans (modeEquiv_trans h1 (modeEquiv_cons m hm h)) h2

private theorem modeEquiv_cons_unit (m : layout.Mode) (l : List layout.Mode) (hm : m.shape.val = 1) :
    ModeEquiv (m :: l) l := by
  refine ⟨id, id, fun i hi => ?_, fun j hj => ?_⟩
  · rw [modeListSize_cons, hm, Nat.one_mul] at hi
    refine ⟨hi, rfl, ?_⟩
    rw [crd2idxMod_cons, hm]
    simp [Nat.mod_one, Nat.div_one]
  · rw [modeListSize_cons, hm, Nat.one_mul]
    exact ⟨hj, rfl⟩

private theorem posModes_cons (m : layout.Mode) (ms : List layout.Mode) :
    posModes (m :: ms) = if 0 < m.stride.val then m :: posModes ms else posModes ms := by
  unfold posModes
  by_cases hs : 0 < m.stride.val <;> simp [hs]

private theorem posModes_append (ms : List layout.Mode) (m : layout.Mode) :
    posModes (ms ++ [m]) = if 0 < m.stride.val then posModes ms ++ [m] else posModes ms := by
  unfold posModes
  rw [List.filter_append]
  by_cases hs : 0 < m.stride.val <;> simp [hs]

theorem mem_posModes {m : layout.Mode} {ms : List layout.Mode} :
    m ∈ posModes ms ↔ m ∈ ms ∧ 0 < m.stride.val := by
  unfold posModes
  simp

theorem modeListSize_posModes (ms : List layout.Mode) :
    modeListSize (posModes ms) = posModeSize ms := by
  induction ms with
  | nil => rfl
  | cons m xs ih =>
    rw [posModes_cons, posModeSize_cons]
    by_cases hs : 0 < m.stride.val
    · simp only [hs, ↓reduceIte, modeListSize_cons, ih]
    · simp only [hs, ↓reduceIte, Nat.one_mul, ih]

private theorem modeEquiv_posModes_of_pos_strides (ms : List layout.Mode)
    (hok : ∀ m ∈ ms, ModeOk m) (hpos : ∀ m ∈ ms, 1 < m.shape.val → 0 < m.stride.val) :
    ModeEquiv ms (posModes ms) := by
  induction ms with
  | nil => exact modeEquiv_refl []
  | cons m xs ih =>
    have hmok : ModeOk m := hok m (List.mem_cons_self ..)
    have ih' := ih (fun x hx => hok x (List.mem_cons_of_mem m hx))
      (fun x hx => hpos x (List.mem_cons_of_mem m hx))
    rw [posModes_cons]
    by_cases hs : 0 < m.stride.val
    · simp only [hs, ↓reduceIte]
      exact modeEquiv_cons m hmok ih'
    · simp only [hs, ↓reduceIte]
      have hm1 : m.shape.val = 1 := by
        have := hpos m (List.mem_cons_self ..)
        unfold ModeOk at hmok; omega
      exact modeEquiv_trans (modeEquiv_cons_unit m xs hm1) ih'

theorem crd2idxMod_zero (ms : List layout.Mode) : crd2idxMod ms 0 = 0 := by
  induction ms with
  | nil => rfl
  | cons m xs ih => rw [crd2idxMod_cons, Nat.zero_mod, Nat.zero_mul, Nat.zero_div, ih]

theorem crd2idxMod_mod_size (ms : List layout.Mode) (idx : ℕ)
    (hok : ∀ m ∈ ms, ModeOk m) :
    crd2idxMod ms (idx % modeListSize ms) = crd2idxMod ms idx := by
  induction ms generalizing idx with
  | nil => rfl
  | cons m xs ih =>
    have hm : 0 < m.shape.val := hok m (List.mem_cons_self ..)
    have hxs_ok : ∀ x ∈ xs, ModeOk x := fun x hx => hok x (List.mem_cons_of_mem m hx)
    have hxs_pos : 0 < modeListSize xs := modeListSize_pos_of_ok xs hxs_ok
    rw [modeListSize_cons, crd2idxMod_cons, crd2idxMod_cons]
    have hmod_mod : (idx % (m.shape.val * modeListSize xs)) % m.shape.val = idx % m.shape.val :=
      Nat.mod_mul_right_mod idx m.shape.val (modeListSize xs)
    have hmod_div : (idx % (m.shape.val * modeListSize xs)) / m.shape.val =
        (idx / m.shape.val) % modeListSize xs := by
      have h1 := Nat.div_add_mod idx (m.shape.val * modeListSize xs)
      have h2 := Nat.div_add_mod (idx / m.shape.val) (modeListSize xs)
      have h3 := Nat.div_add_mod idx m.shape.val
      have hdiv_eq : idx / (m.shape.val * modeListSize xs) = (idx / m.shape.val) / modeListSize xs :=
        (Nat.div_div_eq_div_mul idx m.shape.val (modeListSize xs)).symm
      set r := idx % (m.shape.val * modeListSize xs)
      have hr_eq : r = m.shape.val * ((idx / m.shape.val) % modeListSize xs) + idx % m.shape.val := by
        have hsum : m.shape.val * modeListSize xs * (idx / (m.shape.val * modeListSize xs)) +
            (m.shape.val * ((idx / m.shape.val) % modeListSize xs) + idx % m.shape.val) = idx := by
          calc m.shape.val * modeListSize xs * (idx / (m.shape.val * modeListSize xs)) +
                (m.shape.val * ((idx / m.shape.val) % modeListSize xs) + idx % m.shape.val)
            _ = m.shape.val * (modeListSize xs * ((idx / m.shape.val) / modeListSize xs) +
                  (idx / m.shape.val) % modeListSize xs) + idx % m.shape.val := by rw [hdiv_eq]; ring
            _ = m.shape.val * (idx / m.shape.val) + idx % m.shape.val := by rw [h2]
            _ = idx := h3
        omega
      rw [hr_eq, Nat.mul_add_div hm, Nat.div_eq_of_lt (Nat.mod_lt idx hm), Nat.add_zero]
    rw [hmod_mod, hmod_div, ih (idx / m.shape.val) hxs_ok]

theorem crd2idxMod_append_list (l₁ l₂ : List layout.Mode) (idx : ℕ)
    (hok1 : ∀ m ∈ l₁, ModeOk m) :
    crd2idxMod (l₁ ++ l₂) idx =
      crd2idxMod l₁ (idx % modeListSize l₁) + crd2idxMod l₂ (idx / modeListSize l₁) := by
  induction l₁ generalizing idx with
  | nil => simp [modeListSize, crd2idxMod, crd2idxModPrefix]
  | cons m xs ih =>
    have hm : ModeOk m := hok1 m (List.mem_cons_self ..)
    have hxs_ok : ∀ x ∈ xs, ModeOk x := fun x hx => hok1 x (List.mem_cons_of_mem m hx)
    rw [List.cons_append, crd2idxMod_cons, ih (idx / m.shape.val) hxs_ok,
      crd2idxMod_mod_size xs (idx / m.shape.val) hxs_ok,
      Nat.div_div_eq_div_mul, ← modeListSize_cons m xs, ← Nat.add_assoc, ← crd2idxMod_cons m xs idx,
      ← crd2idxMod_mod_size (m :: xs) idx hok1]

/-! ## Exact disjoint-tiling and pigeonhole completeness lemmas -/

private theorem disjointTiling_nil : DisjointTiling [] [] 1 := by
  refine ⟨by simp [modeListSize], fun i hi j hj => ?_, fun i₁ i₂ j₁ j₂ hi₁ hi₂ hj₁ hj₂ _ => ?_,
    fun y hy => ?_⟩
  · simp [crd2idxMod, crd2idxModPrefix]
  · simp [modeListSize] at hi₁ hi₂ hj₁ hj₂; omega
  · refine ⟨0, by simp [modeListSize], 0, by simp [modeListSize], ?_⟩
    simp [crd2idxMod, crd2idxModPrefix]; omega

private theorem disjointTiling_comm {l₁ l₂ : List layout.Mode} {N : ℕ}
    (h : DisjointTiling l₁ l₂ N) : DisjointTiling l₂ l₁ N := by
  obtain ⟨hsz, hlt, hinj, hsurj⟩ := h
  refine ⟨by rw [Nat.mul_comm]; exact hsz,
    fun i hi j hj => by rw [Nat.add_comm]; exact hlt j hj i hi,
    fun i₁ i₂ j₁ j₂ hi₁ hi₂ hj₁ hj₂ heq => ?_,
    fun y hy => ?_⟩
  · have h' := hinj j₁ j₂ i₁ i₂ hj₁ hj₂ hi₁ hi₂ (by omega)
    exact ⟨h'.2, h'.1⟩
  · obtain ⟨j, hj, i, hi, heq⟩ := hsurj y hy
    exact ⟨i, hi, j, hj, by omega⟩

private theorem disjointTiling_append_right {l₁ l₂ : List layout.Mode} {N : ℕ}
    (h : DisjointTiling l₁ l₂ N) (hok2 : ∀ x ∈ l₂, ModeOk x)
    (hN : 0 < N) (m : layout.Mode) (hm : ModeOk m) (hst : m.stride.val = N) :
    DisjointTiling l₁ (l₂ ++ [m]) (N * m.shape.val) := by
  obtain ⟨hsz, hlt, hinj, hsurj⟩ := h
  have hS2 : 0 < modeListSize l₂ := modeListSize_pos_of_ok l₂ hok2
  have hm_pos : 0 < m.shape.val := hm
  refine ⟨by rw [modeListSize_append, ← Nat.mul_assoc, hsz],
    fun i hi j hj => ?_,
    fun i₁ i₂ j₁ j₂ hi₁ hi₂ hj₁ hj₂ heq => ?_,
    fun y hy => ?_⟩
  · rw [modeListSize_append] at hj
    rw [crd2idxMod_append, ← crd2idxMod_mod_size l₂ j hok2, hst]
    have hq : j / modeListSize l₂ < m.shape.val := Nat.div_lt_of_lt_mul hj
    rw [Nat.mod_eq_of_lt hq]
    have hbase := hlt i hi (j % modeListSize l₂) (Nat.mod_lt j hS2)
    have hmul : (j / modeListSize l₂ + 1) * N ≤ m.shape.val * N := Nat.mul_le_mul_right N hq
    have hmul' : (j / modeListSize l₂ + 1) * N = (j / modeListSize l₂) * N + N := by ring
    have hcomm : m.shape.val * N = N * m.shape.val := Nat.mul_comm _ _
    omega
  · rw [modeListSize_append] at hj₁ hj₂
    rw [crd2idxMod_append, crd2idxMod_append, ← crd2idxMod_mod_size l₂ j₁ hok2,
      ← crd2idxMod_mod_size l₂ j₂ hok2, hst] at heq
    have hq1 : j₁ / modeListSize l₂ < m.shape.val := Nat.div_lt_of_lt_mul hj₁
    have hq2 : j₂ / modeListSize l₂ < m.shape.val := Nat.div_lt_of_lt_mul hj₂
    rw [Nat.mod_eq_of_lt hq1, Nat.mod_eq_of_lt hq2] at heq
    set a₁ := crd2idxMod l₁ i₁ + crd2idxMod l₂ (j₁ % modeListSize l₂)
    set a₂ := crd2idxMod l₁ i₂ + crd2idxMod l₂ (j₂ % modeListSize l₂)
    have ha1 : a₁ < N := hlt i₁ hi₁ (j₁ % modeListSize l₂) (Nat.mod_lt j₁ hS2)
    have ha2 : a₂ < N := hlt i₂ hi₂ (j₂ % modeListSize l₂) (Nat.mod_lt j₂ hS2)
    have heq' : a₁ + (j₁ / modeListSize l₂) * N = a₂ + (j₂ / modeListSize l₂) * N := by omega
    have hq_eq : j₁ / modeListSize l₂ = j₂ / modeListSize l₂ := by
      have hd1 := congrArg (· / N) heq'
      rw [Nat.add_mul_div_right _ _ hN, Nat.add_mul_div_right _ _ hN,
        Nat.div_eq_of_lt ha1, Nat.div_eq_of_lt ha2, Nat.zero_add, Nat.zero_add] at hd1
      exact hd1
    have ha_eq : a₁ = a₂ := by rw [hq_eq] at heq'; omega
    obtain ⟨hi_eq, hjm_eq⟩ := hinj i₁ i₂ (j₁ % modeListSize l₂) (j₂ % modeListSize l₂)
      hi₁ hi₂ (Nat.mod_lt j₁ hS2) (Nat.mod_lt j₂ hS2) ha_eq
    refine ⟨hi_eq, ?_⟩
    have hd1 := Nat.div_add_mod j₁ (modeListSize l₂)
    have hd2 := Nat.div_add_mod j₂ (modeListSize l₂)
    rw [hq_eq, hjm_eq] at hd1
    omega
  · have hq : y / N < m.shape.val := Nat.div_lt_of_lt_mul hy
    have hr : y % N < N := Nat.mod_lt y hN
    obtain ⟨i, hi, j0, hj0, hsum⟩ := hsurj (y % N) hr
    set j := j0 + modeListSize l₂ * (y / N)
    have hj_lt : j < modeListSize (l₂ ++ [m]) := by
      rw [modeListSize_append]
      have hle : modeListSize l₂ * (y / N + 1) ≤ modeListSize l₂ * m.shape.val :=
        Nat.mul_le_mul_left (modeListSize l₂) hq
      rw [Nat.mul_succ] at hle
      dsimp only [j]; omega
    have hj_mod : j % modeListSize l₂ = j0 := by
      dsimp only [j]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj0]
    have hj_div : j / modeListSize l₂ = y / N := by
      dsimp only [j]; rw [Nat.add_mul_div_left _ _ hS2, Nat.div_eq_of_lt hj0, Nat.zero_add]
    refine ⟨i, hi, j, hj_lt, ?_⟩
    rw [crd2idxMod_append, ← crd2idxMod_mod_size l₂ j hok2, hj_mod, hj_div,
      Nat.mod_eq_of_lt hq, hst]
    have hdiv := Nat.div_add_mod y N
    have hcomm : N * (y / N) = (y / N) * N := Nat.mul_comm _ _
    omega

private theorem disjointTiling_append_left {l₁ l₂ : List layout.Mode} {N : ℕ}
    (h : DisjointTiling l₁ l₂ N) (hok1 : ∀ x ∈ l₁, ModeOk x)
    (hN : 0 < N) (m : layout.Mode) (hm : ModeOk m) (hst : m.stride.val = N) :
    DisjointTiling (l₁ ++ [m]) l₂ (N * m.shape.val) :=
  disjointTiling_comm (disjointTiling_append_right (disjointTiling_comm h) hok1 hN m hm hst)

private theorem disjointTiling_congr_left {l₁ l₁' l₂ : List layout.Mode} {N : ℕ}
    (h : DisjointTiling l₁ l₂ N) (heqv : ModeEquiv l₁' l₁)
    (hsz_eq : modeListSize l₁' = modeListSize l₁) :
    DisjointTiling l₁' l₂ N := by
  obtain ⟨hsz, hlt, hinj, hsurj⟩ := h
  obtain ⟨σ, τ, hσ, hτ⟩ := heqv
  refine ⟨by rw [hsz_eq]; exact hsz,
    fun i hi j hj => by
      obtain ⟨hσi, _, hci⟩ := hσ i hi
      rw [← hci]; exact hlt (σ i) hσi j hj,
    fun i₁ i₂ j₁ j₂ hi₁ hi₂ hj₁ hj₂ heq => ?_,
    fun y hy => ?_⟩
  · obtain ⟨hσ1, hτ1, hc1⟩ := hσ i₁ hi₁
    obtain ⟨hσ2, hτ2, hc2⟩ := hσ i₂ hi₂
    rw [← hc1, ← hc2] at heq
    obtain ⟨hσeq, hjeq⟩ := hinj (σ i₁) (σ i₂) j₁ j₂ hσ1 hσ2 hj₁ hj₂ heq
    exact ⟨by rw [← hτ1, ← hτ2, hσeq], hjeq⟩
  · obtain ⟨i, hi, j, hj, heq⟩ := hsurj y hy
    obtain ⟨hτi, hστ⟩ := hτ i hi
    have hc := (hσ (τ i) hτi).2.2
    rw [hστ] at hc
    exact ⟨τ i, hτi, j, hj, by rw [← hc]; exact heq⟩

private theorem disjointTiling_congr_right {l₁ l₂ l₂' : List layout.Mode} {N : ℕ}
    (h : DisjointTiling l₁ l₂ N) (hsz_eq : modeListSize l₂' = modeListSize l₂)
    (hcrd : ∀ j < modeListSize l₂, crd2idxMod l₂' j = crd2idxMod l₂ j) :
    DisjointTiling l₁ l₂' N := by
  obtain ⟨hsz, hlt, hinj, hsurj⟩ := h
  refine ⟨by rw [hsz_eq]; exact hsz,
    fun i hi j hj => by
      have hj' : j < modeListSize l₂ := by rwa [← hsz_eq]
      rw [hcrd j hj']; exact hlt i hi j hj',
    fun i₁ i₂ j₁ j₂ hi₁ hi₂ hj₁ hj₂ heq => ?_,
    fun y hy => ?_⟩
  · have hj₁' : j₁ < modeListSize l₂ := by rwa [← hsz_eq]
    have hj₂' : j₂ < modeListSize l₂ := by rwa [← hsz_eq]
    rw [hcrd j₁ hj₁', hcrd j₂ hj₂'] at heq
    exact hinj i₁ i₂ j₁ j₂ hi₁ hi₂ hj₁' hj₂' heq
  · obtain ⟨i, hi, j, hj, heq⟩ := hsurj y hy
    exact ⟨i, hi, j, by rwa [hsz_eq], by rw [hcrd j hj]; exact heq⟩

private theorem disjointTiling_concat_bijection {l₁ l₂ : List layout.Mode} {N : ℕ}
    (h : DisjointTiling l₁ l₂ N)
    (hok1 : ∀ m ∈ l₁, ModeOk m) (hok2 : ∀ m ∈ l₂, ModeOk m) :
    HasContiguousStride (l₁ ++ l₂) 1 := by
  obtain ⟨hsz, _, hinj, hsurj⟩ := h
  have hS1 : 0 < modeListSize l₁ := modeListSize_pos_of_ok l₁ hok1
  have hS2 : 0 < modeListSize l₂ := modeListSize_pos_of_ok l₂ hok2
  have hok12 : ∀ j < (l₁ ++ l₂).length, ModeOk ((l₁ ++ l₂)[j]!) := fun j hj => by
    rw [getElem!_pos (l₁ ++ l₂) j hj]
    rcases List.mem_append.mp (List.getElem_mem hj) with hm | hm
    · exact hok1 _ hm
    · exact hok2 _ hm
  have hsz12 : modeListSize (l₁ ++ l₂) = N := by rw [modeListSize_append_list, hsz]
  refine ⟨by decide, fun a b ha hb heq => ?_, fun y hy => ?_⟩
  · rw [← crd2idxMod_eq_crd2idx (l₁ ++ l₂) a hok12 ha,
      ← crd2idxMod_eq_crd2idx (l₁ ++ l₂) b hok12 hb,
      crd2idxMod_append_list l₁ l₂ a hok1, crd2idxMod_append_list l₁ l₂ b hok1] at heq
    rw [modeListSize_append_list] at ha hb
    obtain ⟨hm_eq, hd_eq⟩ := hinj (a % modeListSize l₁) (b % modeListSize l₁)
      (a / modeListSize l₁) (b / modeListSize l₁)
      (Nat.mod_lt a hS1) (Nat.mod_lt b hS1)
      (Nat.div_lt_of_lt_mul ha) (Nat.div_lt_of_lt_mul hb) heq
    have ha' := Nat.div_add_mod a (modeListSize l₁)
    have hb' := Nat.div_add_mod b (modeListSize l₁)
    rw [hm_eq, hd_eq] at ha'
    omega
  · rw [hsz12] at hy
    obtain ⟨i, hi, j, hj, heq⟩ := hsurj y hy
    set k := i + modeListSize l₁ * j
    have hk_lt : k < modeListSize (l₁ ++ l₂) := by
      rw [modeListSize_append_list]
      have hle : modeListSize l₁ * (j + 1) ≤ modeListSize l₁ * modeListSize l₂ :=
        Nat.mul_le_mul_left (modeListSize l₁) hj
      rw [Nat.mul_succ] at hle
      dsimp only [k]; omega
    have hk_mod : k % modeListSize l₁ = i := by
      dsimp only [k]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi]
    have hk_div : k / modeListSize l₁ = j := by
      dsimp only [k]; rw [Nat.add_mul_div_left _ _ hS1, Nat.div_eq_of_lt hi, Nat.zero_add]
    refine ⟨k, hk_lt, ?_⟩
    rw [← crd2idxMod_eq_crd2idx (l₁ ++ l₂) k hok12 hk_lt,
      crd2idxMod_append_list l₁ l₂ k hok1, hk_mod, hk_div, Nat.one_mul]
    exact heq

private theorem nat_surjective_of_injective_lt :
    ∀ (n : ℕ) (f : ℕ → ℕ),
      (∀ i < n, f i < n) →
      (∀ i j, i < n → j < n → f i = f j → i = j) →
      ∀ y < n, ∃ i < n, f i = y
  | 0, _, _, _, _, hy => absurd hy (Nat.not_lt_zero _)
  | n + 1, f, hlt, hinj, y, hy => by
    by_cases hhit : ∃ a < n + 1, f a = n
    · obtain ⟨a, ha, hfa⟩ := hhit
      by_cases hyn : y = n
      · exact ⟨a, ha, hfa.trans hyn.symm⟩
      have hylt : y < n := by omega
      let g : ℕ → ℕ := fun i => if i = a then f n else f i
      have hglt : ∀ i < n, g i < n := by
        intro i hi
        dsimp only [g]
        by_cases hia : i = a
        · simp only [hia, ↓reduceIte]
          have hfn_lt : f n < n + 1 := hlt n (by omega)
          have hfn_ne : f n ≠ n := fun h => by
            have := hinj n a (by omega) ha (h.trans hfa.symm); omega
          omega
        · simp only [hia, ↓reduceIte]
          have hfi_lt : f i < n + 1 := hlt i (by omega)
          have hfi_ne : f i ≠ n := fun h => hia (hinj i a (by omega) ha (h.trans hfa.symm))
          omega
      have hginj : ∀ i j, i < n → j < n → g i = g j → i = j := by
        intro i j hi hj heq
        dsimp only [g] at heq
        by_cases hia : i = a <;> by_cases hja : j = a
        · omega
        · simp only [hia, hja, ↓reduceIte] at heq
          have := hinj n j (by omega) (by omega) heq; omega
        · simp only [hia, hja, ↓reduceIte] at heq
          have := hinj i n (by omega) (by omega) heq; omega
        · simp only [hia, hja, ↓reduceIte] at heq
          exact hinj i j (by omega) (by omega) heq
      obtain ⟨i, hi, hgi⟩ := nat_surjective_of_injective_lt n g hglt hginj y hylt
      dsimp only [g] at hgi
      by_cases hia : i = a
      · simp only [hia, ↓reduceIte] at hgi; exact ⟨n, by omega, hgi⟩
      · simp only [hia, ↓reduceIte] at hgi; exact ⟨i, by omega, hgi⟩
    · have hlt' : ∀ i < n + 1, f i < n := fun i hi => by
        have h1 := hlt i hi
        have hne : f i ≠ n := fun h => hhit ⟨i, hi, h⟩
        omega
      have hfn : f n < n := hlt' n (by omega)
      obtain ⟨i, hi, hfi⟩ := nat_surjective_of_injective_lt n f
        (fun i hi => hlt' i (by omega))
        (fun i j hi hj h => hinj i j (by omega) (by omega) h) (f n) hfn
      have := hinj i n (by omega) (by omega) hfi
      omega

private theorem crd2idxMod_take_of_lt (act : List layout.Mode) (m : ℕ) (_hm : m ≤ act.length)
    (i : ℕ) (hi : i < modeListSize (act.take m)) (hok : ∀ x ∈ act, ModeOk x) :
    crd2idxMod act i = crd2idxMod (act.take m) i := by
  have htake_ok : ∀ x ∈ act.take m, ModeOk x := fun x hx => hok x (List.mem_of_mem_take hx)
  conv_lhs => rw [← List.take_append_drop m act]
  rw [crd2idxMod_append_list (act.take m) (act.drop m) i htake_ok,
    Nat.mod_eq_of_lt hi, Nat.div_eq_of_lt hi, crd2idxMod_zero, Nat.add_zero]

private theorem crd2idxMod_at_prefix_size (act : List layout.Mode) (m : ℕ) (hm : m < act.length)
    (hgt1 : ∀ x ∈ act, 1 < x.shape.val) :
    crd2idxMod act (modeListSize (act.take m)) = (act[m]!).stride.val := by
  have hok : ∀ x ∈ act, ModeOk x := fun x hx => by have := hgt1 x hx; unfold ModeOk; omega
  have htake_ok : ∀ x ∈ act.take m, ModeOk x := fun x hx => hok x (List.mem_of_mem_take hx)
  have hP : 0 < modeListSize (act.take m) := modeListSize_pos_of_ok (act.take m) htake_ok
  have hsplit : act = act.take m ++ act[m] :: act.drop (m + 1) := by
    have h1 := List.take_append_drop m act
    have h2 : act.drop m = act[m] :: act.drop (m + 1) := List.drop_eq_getElem_cons hm
    rw [h2] at h1
    exact h1.symm
  have hmgt1 : 1 < act[m].shape.val := hgt1 act[m] (List.getElem_mem hm)
  set P := modeListSize (act.take m)
  conv_lhs => rw [hsplit]
  rw [crd2idxMod_append_list (act.take m) (act[m] :: act.drop (m + 1)) P
    htake_ok, Nat.mod_self, crd2idxMod_zero, Nat.zero_add, Nat.div_self hP, crd2idxMod_cons,
    Nat.mod_eq_of_lt hmgt1, Nat.one_mul, Nat.div_eq_of_lt hmgt1, crd2idxMod_zero, Nat.add_zero,
    getElem!_pos act m hm]

private theorem crd2idxMod_pos_ge_min_stride :
    ∀ (xs : List layout.Mode) (d : ℕ),
      (∀ x ∈ xs, d ≤ x.stride.val) →
      (∀ x ∈ xs, ModeOk x) →
      ∀ q, 0 < q → q < modeListSize xs → d ≤ crd2idxMod xs q
  | [], _, _, _, q, hq0, hql => by simp [modeListSize] at hql; omega
  | x :: rest, d, hd, hok, q, hq0, hql => by
    have hxm : ModeOk x := hok x (List.mem_cons_self ..)
    have hxd : d ≤ x.stride.val := hd x (List.mem_cons_self ..)
    rw [crd2idxMod_cons]
    by_cases hmod : 0 < q % x.shape.val
    · have h1 : d ≤ (q % x.shape.val) * x.stride.val := by
        calc d = 1 * d := (Nat.one_mul d).symm
          _ ≤ (q % x.shape.val) * x.stride.val := Nat.mul_le_mul hmod hxd
      omega
    · have hdiv_pos : 0 < q / x.shape.val :=
        Nat.div_pos (Nat.le_of_dvd hq0 (Nat.dvd_of_mod_eq_zero (by omega))) hxm
      rw [modeListSize_cons] at hql
      have hdiv_lt : q / x.shape.val < modeListSize rest := Nat.div_lt_of_lt_mul hql
      have ih := crd2idxMod_pos_ge_min_stride rest d
        (fun y hy => hd y (List.mem_cons_of_mem x hy))
        (fun y hy => hok y (List.mem_cons_of_mem x hy))
        (q / x.shape.val) hdiv_pos hdiv_lt
      omega

private theorem crd2idxMod_ge_stride_of_ge_prefix_size (act : List layout.Mode) (m : ℕ)
    (hm : m < act.length) (hsort : SortedByStride act) (hok : ∀ x ∈ act, ModeOk x)
    (i : ℕ) (hi_lo : modeListSize (act.take m) ≤ i) (hi_hi : i < modeListSize act) :
    (act[m]!).stride.val ≤ crd2idxMod act i := by
  have htake_ok : ∀ x ∈ act.take m, ModeOk x := fun x hx => hok x (List.mem_of_mem_take hx)
  have hdrop_ok : ∀ x ∈ act.drop m, ModeOk x := fun x hx => hok x (List.mem_of_mem_drop hx)
  have hP : 0 < modeListSize (act.take m) := modeListSize_pos_of_ok (act.take m) htake_ok
  have hsz : modeListSize act = modeListSize (act.take m) * modeListSize (act.drop m) := by
    conv_lhs => rw [← List.take_append_drop m act]
    exact modeListSize_append_list _ _
  have hq_pos : 0 < i / modeListSize (act.take m) :=
    Nat.div_pos hi_lo hP
  have hq_lt : i / modeListSize (act.take m) < modeListSize (act.drop m) :=
    Nat.div_lt_of_lt_mul (by rwa [← hsz])
  have hdrop_ge : ∀ x ∈ act.drop m, (act[m]!).stride.val ≤ x.stride.val := fun x hx => by
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hx
    rw [List.getElem_drop]
    have hmj : m + j < act.length := by rw [List.length_drop] at hj; omega
    by_cases hj0 : j = 0
    · subst hj0; simp [getElem!_pos act m hm]
    · have := hsort m (m + j) (by omega) hmj
      rwa [getElem!_pos act (m + j) hmj] at this
  conv_rhs => rw [← List.take_append_drop m act]
  rw [crd2idxMod_append_list (act.take m) (act.drop m) i htake_ok]
  have hge := crd2idxMod_pos_ge_min_stride (act.drop m) (act[m]!).stride.val
    hdrop_ge hdrop_ok (i / modeListSize (act.take m)) hq_pos hq_lt
  omega

private theorem contiguous_crd2idxMod :
    ∀ (act : List layout.Mode) (s : ℕ),
      (∀ m ∈ act, ModeOk m) →
      (∀ k < act.length, (act[k]!).stride.val = s * modeListSize (act.take k)) →
      ∀ i < modeListSize act, crd2idxMod act i = s * i
  | [], _, _, _, i, hi => by
    have : i = 0 := by simp [modeListSize] at hi; omega
    subst this; simp [crd2idxMod, crd2idxModPrefix]
  | m :: xs, s, hok, hstr, i, hi => by
    have hm : ModeOk m := hok m (List.mem_cons_self ..)
    have hms : m.stride.val = s := by
      have h0 := hstr 0 (by simp)
      simpa [modeListSize] using h0
    have hxs_str : ∀ k < xs.length, (xs[k]!).stride.val = (s * m.shape.val) * modeListSize (xs.take k) := by
      intro k hk
      have hk1 := hstr (k + 1) (by simp; omega)
      rw [getElem!_pos (m :: xs) (k + 1) (by simp; omega), List.getElem_cons_succ,
        ← getElem!_pos xs k hk, List.take_succ_cons, modeListSize_cons, ← Nat.mul_assoc] at hk1
      exact hk1
    rw [modeListSize_cons] at hi
    have hq : i / m.shape.val < modeListSize xs := Nat.div_lt_of_lt_mul hi
    have ih := contiguous_crd2idxMod xs (s * m.shape.val)
      (fun x hx => hok x (List.mem_cons_of_mem m hx)) hxs_str (i / m.shape.val) hq
    rw [crd2idxMod_cons, hms, ih]
    have hdiv := Nat.div_add_mod i m.shape.val
    calc i % m.shape.val * s + s * m.shape.val * (i / m.shape.val)
      _ = s * (m.shape.val * (i / m.shape.val) + i % m.shape.val) := by ring
      _ = s * i := by rw [hdiv]

/-- Converse of `contiguous_crd2idxMod`: if `act` has all `shape > 1`, is sorted by stride, and
`crd2idxMod act` is a bijection `[0, size act) ↔ {0, s, ..., (size act - 1) * s}` for `s > 0`,
then every mode `m` MUST have exact stride `s * modeListSize (act.take m)`. -/
private theorem sorted_active_hasContiguousStride_implies (act : List layout.Mode) (s : ℕ)
    (hgt1 : ∀ m ∈ act, 1 < m.shape.val) (hsort : SortedByStride act) (hs : 0 < s)
    (hinj : ∀ i j, i < modeListSize act → j < modeListSize act →
      crd2idxMod act i = crd2idxMod act j → i = j)
    (hsurj : ∀ k < modeListSize act, ∃ i < modeListSize act, crd2idxMod act i = s * k) :
    ∀ m < act.length, (act[m]!).stride.val = s * modeListSize (act.take m) := by
  have hok : ∀ x ∈ act, ModeOk x := fun x hx => by have := hgt1 x hx; unfold ModeOk; omega
  -- Every value in `[0, size act)` maps to some `s * k` (`k < size act`) by pigeonhole on `Fin`.
  have hall_mul : ∀ i < modeListSize act, ∃ k < modeListSize act, crd2idxMod act i = s * k := by
    let g : ℕ → ℕ := fun k =>
      if hk : k < modeListSize act then Classical.choose (hsurj k hk) else 0
    have hg_lt : ∀ k < modeListSize act, g k < modeListSize act := fun k hk => by
      simp only [g, hk, ↓reduceDIte]; exact (Classical.choose_spec (hsurj k hk)).1
    have hg_val : ∀ k < modeListSize act, crd2idxMod act (g k) = s * k := fun k hk => by
      simp only [g, hk, ↓reduceDIte]; exact (Classical.choose_spec (hsurj k hk)).2
    have hg_inj : ∀ k₁ k₂, k₁ < modeListSize act → k₂ < modeListSize act → g k₁ = g k₂ → k₁ = k₂ := by
      intro k₁ k₂ hk1 hk2 heq
      have h1 := hg_val k₁ hk1
      have h2 := hg_val k₂ hk2
      rw [heq] at h1
      exact Nat.eq_of_mul_eq_mul_left hs (h1.symm.trans h2)
    intro i hi
    obtain ⟨k, hk, hgk⟩ := nat_surjective_of_injective_lt (modeListSize act) g hg_lt hg_inj i hi
    exact ⟨k, hk, by rw [← hgk]; exact hg_val k hk⟩
  -- Strong induction on `m < act.length`.
  intro m
  induction m using Nat.strong_induction_on with
  | ind m ih =>
    intro hm
    have htake_ok : ∀ x ∈ act.take m, ModeOk x := fun x hx => hok x (List.mem_of_mem_take hx)
    have hdrop_pos : 1 < modeListSize (act.drop m) := by
      have hsplit : act.drop m = act[m] :: act.drop (m + 1) := List.drop_eq_getElem_cons hm
      rw [hsplit, modeListSize_cons]
      have h1 : 1 < act[m].shape.val := hgt1 act[m] (List.getElem_mem hm)
      have h2 : 0 < modeListSize (act.drop (m + 1)) :=
        modeListSize_pos_of_ok _ (fun x hx => hok x (List.mem_of_mem_drop hx))
      have : act[m].shape.val * 1 ≤ act[m].shape.val * modeListSize (act.drop (m + 1)) :=
        Nat.mul_le_mul_left _ h2
      omega
    have hP_pos : 0 < modeListSize (act.take m) := modeListSize_pos_of_ok (act.take m) htake_ok
    have hsz_eq : modeListSize act = modeListSize (act.take m) * modeListSize (act.drop m) := by
      conv_lhs => rw [← List.take_append_drop m act]
      exact modeListSize_append_list _ _
    set P := modeListSize (act.take m)
    have hP_lt : P < modeListSize act := by
      rw [hsz_eq]
      have : P * 2 ≤ P * modeListSize (act.drop m) := Nat.mul_le_mul_left P hdrop_pos
      omega
    -- Prefix linearity from IH: for all `j < P`, `crd2idxMod act j = s * j`.
    have hpre_lin : ∀ j < P, crd2idxMod act j = s * j := by
      intro j hj
      rw [crd2idxMod_take_of_lt act m (by omega) j hj hok]
      apply contiguous_crd2idxMod (act.take m) s htake_ok (fun k hk => ?_) j hj
      have hkm : k < m := by rw [List.length_take] at hk; omega
      have htake_k : (act.take m).take k = act.take k := by
        rw [List.take_take, Nat.min_eq_left (by omega)]
      rw [getElem!_pos (act.take m) k hk, List.getElem_take,
        ← getElem!_pos act k (by omega), htake_k]
      exact ih k hkm (by omega)
    -- `crd2idxMod act P = (act[m]!).stride.val = s * q` for some `q < size act`.
    obtain ⟨q, hq_lt, hq_eq⟩ := hall_mul P hP_lt
    rw [crd2idxMod_at_prefix_size act m hm hgt1] at hq_eq
    rcases Nat.lt_trichotomy q P with hqlt | hqeq | hqgt
    · -- `q < P` collides with `crd2idxMod act q = s * q`.
      have hcol : crd2idxMod act q = crd2idxMod act P := by
        rw [hpre_lin q hqlt, crd2idxMod_at_prefix_size act m hm hgt1, hq_eq]
      have := hinj q P (by omega) hP_lt hcol
      omega
    · rw [hq_eq, hqeq]
    · -- `q > P` leaves `s * P` unreachable.
      obtain ⟨i, hi_lt, hi_eq⟩ := hsurj P hP_lt
      by_cases hiP : i < P
      · rw [hpre_lin i hiP] at hi_eq
        have := Nat.eq_of_mul_eq_mul_left hs hi_eq
        omega
      · have hge := crd2idxMod_ge_stride_of_ge_prefix_size act m hm hsort hok i (by omega) hi_lt
        rw [hi_eq, hq_eq] at hge
        have hle : s * (P + 1) ≤ s * q := Nat.mul_le_mul_left s hqgt
        rw [Nat.mul_succ] at hle
        omega

/-- Replacing adjacent indices `i` and `i + 1` by swapping `x` (at `i + 1`) with `l[i]` preserves
list permutation. -/
private theorem list_set_swap_perm {α : Type} [Inhabited α] (l : List α) (i : ℕ) (x : α)
    (hi : i + 1 < l.length) :
    ((l.set (i + 1) l[i]!).set i x).Perm (l.set (i + 1) x) := by
  have hlen_t : (l.take i).length = i := List.length_take_of_le (by omega)
  have hL : (l.set (i + 1) l[i]!).set i x = l.take i ++ [x, l[i]!] ++ l.drop (i + 2) := by
    apply List.ext_getElem
    · simp [List.length_take, List.length_drop]; omega
    · intro j hj1 hj2
      simp only [List.getElem_set, List.append_assoc, List.cons_append, List.nil_append]
      rcases Nat.lt_trichotomy j i with hjlt | rfl | hjgt
      · rw [if_neg' (by omega), if_neg' (by omega), List.getElem_append_left (by omega),
          List.getElem_take]
      · rw [if_pos' rfl, List.getElem_append_right (le_of_eq hlen_t)]
        simp only [hlen_t, Nat.sub_self, List.getElem_cons_zero]
      · by_cases hj1eq : j = i + 1
        · subst hj1eq
          rw [if_neg' (by omega), if_pos' rfl, List.getElem_append_right (by omega)]
          simp only [hlen_t, Nat.add_sub_cancel_left, List.getElem_cons_succ, List.getElem_cons_zero]
        · rw [if_neg' (by omega), if_neg' (by omega), List.getElem_append_right (by omega)]
          have hge2 : j - i = (j - (i + 2)) + 2 := by omega
          simp only [hlen_t, hge2, List.getElem_cons_succ, List.getElem_drop]
          congr 1; omega
  have hR : l.set (i + 1) x = l.take i ++ [l[i]!, x] ++ l.drop (i + 2) := by
    apply List.ext_getElem
    · simp [List.length_take, List.length_drop]; omega
    · intro j hj1 hj2
      simp only [List.getElem_set, List.append_assoc, List.cons_append, List.nil_append]
      rcases Nat.lt_trichotomy j i with hjlt | rfl | hjgt
      · rw [if_neg' (by omega), List.getElem_append_left (by omega), List.getElem_take]
      · rw [if_neg' (by omega), List.getElem_append_right (le_of_eq hlen_t)]
        simp only [hlen_t, Nat.sub_self, List.getElem_cons_zero]
        rw [getElem!_pos l j (by omega)]
      · by_cases hj1eq : j = i + 1
        · subst hj1eq
          rw [if_pos' rfl, List.getElem_append_right (by omega)]
          simp only [hlen_t, Nat.add_sub_cancel_left, List.getElem_cons_succ, List.getElem_cons_zero]
        · rw [if_neg' (by omega), List.getElem_append_right (by omega)]
          have hge2 : j - i = (j - (i + 2)) + 2 := by omega
          simp only [hlen_t, hge2, List.getElem_cons_succ, List.getElem_drop]
          congr 1; omega
  rw [hL, hR]
  have hswap : ([x, l[i]!] : List α).Perm [l[i]!, x] := List.Perm.swap l[i]! x []
  exact (List.Perm.append_left (l.take i) hswap).append_right (l.drop (i + 2))

/-! ## `insert_mode` and `ordered_modes` -/

private theorem insert_mode_spec (active : alloc.vec.Vec layout.Mode) (mode : layout.Mode)
    (hroom : active.val.length < Usize.max) (hsort : SortedByStride active.val) :
    layout.FlatLayout.insert_mode active mode ⦃ res =>
      res.val.Perm (mode :: active.val) ∧ SortedByStride res.val ⦄ := by
  unfold layout.FlatLayout.insert_mode
  step with alloc.vec.Vec.push_spec as ⟨active1, hactive1⟩
  have hlen1 : active1.val.length = active.val.length + 1 := by
    rw [hactive1, List.length_append]; simp
  apply WP.spec_bind (Pₘ := fun (t : alloc.vec.Vec layout.Mode × layout.Mode × Std.Usize) =>
    t.2.1 = mode ∧ t.2.2.val < t.1.val.length ∧
    (t.1.val.set t.2.2.val mode).Perm (mode :: active.val) ∧
    SortedByStride (t.1.val.set t.2.2.val mode))
  · unfold layout.FlatLayout.insert_mode_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize) => st.2.val)
      (fun st => st.2.val < st.1.val.length ∧
        (st.1.val.set st.2.val mode).Perm (mode :: active.val) ∧
        (∀ j k, j < k → k < st.1.val.length → j ≠ st.2.val → k ≠ st.2.val →
          (st.1.val[j]!).stride.val ≤ (st.1.val[k]!).stride.val) ∧
        (∀ k, st.2.val < k → k < st.1.val.length → mode.stride.val < (st.1.val[k]!).stride.val))
    · rintro ⟨a, at_⟩ ⟨hat, hperm, hord, hright⟩
      dsimp only at hat hperm hord hright ⊢
      unfold layout.FlatLayout.insert_mode_loop.body
      have hfinish : (at_.val = 0 ∨ (a.val[at_.val - 1]!).stride.val ≤ mode.stride.val) →
          SortedByStride (a.val.set at_.val mode) := by
        intro hbound x y hxy hy
        rw [List.length_set] at hy
        rw [getElem!_pos (a.val.set at_.val mode) x (by rw [List.length_set]; omega),
          getElem!_pos (a.val.set at_.val mode) y (by rw [List.length_set]; omega),
          List.getElem_set, List.getElem_set]
        by_cases hx : at_.val = x
        · rw [if_pos' hx, if_neg' (by omega)]
          have := hright y (by omega) hy
          rw [getElem!_pos a.val y hy] at this
          omega
        · by_cases hy' : at_.val = y
          · rw [if_neg' hx, if_pos' hy']
            rcases hbound with h0 | hle
            · omega
            · by_cases hxe : x = at_.val - 1
              · rw [← getElem!_pos a.val x (by omega), hxe]; exact hle
              · have := hord x (at_.val - 1) (by omega) (by omega) (by omega) (by omega)
                rw [getElem!_pos a.val x (by omega)] at this
                omega
          · rw [if_neg' hx, if_neg' hy']
            have := hord x y hxy hy (by omega) (by omega)
            rwa [getElem!_pos a.val x (by omega), getElem!_pos a.val y hy] at this
      by_cases hpos : at_ > 0#usize
      swap
      · have hat0 : at_.val = 0 := by scalar_tac
        simp only [hpos, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, hat, hperm, hfinish (Or.inl hat0)⟩
      have hat_pos : 0 < at_.val := by scalar_tac
      simp only [hpos, ↓reduceIte]
      step as ⟨i, hi⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
      have hmv : a.val[i.val]! = m := by rw [getElem!_pos a.val i.val (by omega), hm]
      by_cases hgt : m.stride > mode.stride
      swap
      · have hle : m.stride.val ≤ mode.stride.val := by scalar_tac
        simp only [hgt, ↓reduceIte, WP.spec_ok]
        refine ⟨trivial, hat, hperm, hfinish (Or.inr ?_)⟩
        have : at_.val - 1 = i.val := by omega
        rw [this, hmv]; exact hle
      have hgtv : mode.stride.val < m.stride.val := by scalar_tac
      simp only [hgt, ↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m1, hm1⟩
      have hm1v : a.val[i.val]! = m1 := by rw [getElem!_pos a.val i.val (by omega), hm1]
      step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
      have hset : (back m1).val = a.val.set at_.val a.val[i.val]! := by
        rw [hback, alloc.vec.Vec.set_val_eq, hm1v]
      have hat_eq : at_.val = i.val + 1 := by omega
      have hlen_s : (back m1).val.length = a.val.length := by rw [hset, List.length_set]
      refine ⟨by omega, ?_, ?_, ?_, by omega⟩
      · rw [hset]
        rw [hat_eq] at hperm ⊢
        exact (list_set_swap_perm a.val i.val mode (by omega)).trans hperm
      · intro j k hjk hk hji hki
        rw [hlen_s] at hk
        rw [hset, getElem!_pos _ j (by rw [List.length_set]; omega),
          getElem!_pos _ k (by rw [List.length_set]; omega), List.getElem_set, List.getElem_set]
        by_cases hja : at_.val = j
        · rw [if_pos' hja, if_neg' (by omega)]
          have := hord i.val k (by omega) hk (by omega) (by omega)
          rwa [getElem!_pos a.val k hk] at this
        · by_cases hka : at_.val = k
          · rw [if_neg' hja, if_pos' hka]
            have := hord j i.val (by omega) (by omega) (by omega) (by omega)
            rwa [getElem!_pos a.val j (by omega)] at this
          · rw [if_neg' hja, if_neg' hka]
            have := hord j k hjk hk (by omega) (by omega)
            rwa [getElem!_pos a.val j (by omega), getElem!_pos a.val k hk] at this
      · intro k hki hk
        rw [hlen_s] at hk
        rw [hset, getElem!_pos _ k (by rw [List.length_set]; omega), List.getElem_set]
        by_cases hka : at_.val = k
        · rw [if_pos' hka, hmv]; exact hgtv
        · rw [if_neg' hka]
          have := hright k (by omega) hk
          rwa [getElem!_pos a.val k hk] at this
    · have hact_l : active.length = active.val.length := rfl
      refine ⟨by rw [hlen1, alloc.vec.Vec.len_val]; omega, ?_, ?_, ?_⟩
      · have hset_end : (active.val ++ [mode]).set active.val.length mode = active.val ++ [mode] := by
          apply List.ext_getElem
          · simp
          · intro j hj1 hj2
            rw [List.getElem_set]
            by_cases hjeq : active.val.length = j
            · rw [if_pos' hjeq, List.getElem_append_right (by omega)]
              simp [hjeq]
            · rw [if_neg' hjeq]
        rw [hactive1, alloc.vec.Vec.len_val, hact_l, hset_end]
        exact List.perm_append_singleton mode active.val
      · intro j k hjk hk _ hkl
        rw [hactive1, List.length_append, List.length_singleton] at hk
        rw [alloc.vec.Vec.len_val, hact_l] at hkl
        have hklt : k < active.val.length := by omega
        rw [hactive1, getElem!_pos _ j (by rw [List.length_append]; simp; omega),
          getElem!_pos _ k (by rw [List.length_append]; simp; omega),
          List.getElem_append_left (by omega), List.getElem_append_left hklt,
          ← getElem!_pos active.val j (by omega), ← getElem!_pos active.val k hklt]
        exact hsort j k hjk hklt
      · intro k hkl hk
        rw [hactive1, List.length_append, List.length_singleton] at hk
        rw [alloc.vec.Vec.len_val, hact_l] at hkl
        omega
  · rintro ⟨a2, m2, at2⟩ ⟨hm2, hat2, hperm2, hsort2⟩
    dsimp only at hm2 hat2 hperm2 hsort2 ⊢
    subst hm2
    step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
    rw [hback, alloc.vec.Vec.set_val_eq]
    exact ⟨hperm2, hsort2⟩

private theorem ordered_modes_spec (self : layout.FlatLayout) :
    layout.FlatLayout.ordered_modes self ⦃ r =>
      match r with
      | .Err e => e = layout.LayoutError.ZeroExtent ∧ ¬FlatLayoutOk self
      | .Ok active =>
          FlatLayoutOk self ∧
            active.val.length ≤ self.modes.length ∧
            (∀ m ∈ active.val, 1 < m.shape.val) ∧
            active.val.Perm (self.modes.val.filter (fun m => decide (1 < m.shape.val))) ∧
            SortedByStride active.val ∧
            modeListSize active.val = modeListSize self.modes.val ∧
            modeListSpanSum active.val = modeListSpanSum self.modes.val ∧
            posModeSize active.val = posModeSize self.modes.val ∧
            ModeEquiv self.modes.val active.val ∧
            ModeEquiv (posModes self.modes.val) (posModes active.val) ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.ordered_modes
  apply WP.spec_bind (Pₘ := fun (pr : alloc.vec.Vec layout.Mode × Std.Usize) =>
    (pr.2.val ≠ self.modes.length → ¬FlatLayoutOk self) ∧
    (pr.2.val = self.modes.length →
      FlatLayoutOk self ∧
        pr.1.val.length ≤ self.modes.length ∧
        (∀ m ∈ pr.1.val, 1 < m.shape.val) ∧
        pr.1.val.Perm (self.modes.val.filter (fun m => decide (1 < m.shape.val))) ∧
        SortedByStride pr.1.val ∧
        modeListSize pr.1.val = modeListSize self.modes.val ∧
        modeListSpanSum pr.1.val = modeListSpanSum self.modes.val ∧
        posModeSize pr.1.val = posModeSize self.modes.val ∧
        ModeEquiv self.modes.val pr.1.val ∧
        ModeEquiv (posModes self.modes.val) (posModes pr.1.val)))
  · unfold layout.FlatLayout.ordered_modes_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize) => self.modes.length - st.2.val)
      (fun st => st.2.val ≤ self.modes.length ∧ st.1.val.length ≤ st.2.val ∧
        (∀ j < st.2.val, ModeOk (self.modes.val[j]!)) ∧
        (∀ m ∈ st.1.val, 1 < m.shape.val) ∧
        st.1.val.Perm ((self.modes.val.take st.2.val).filter (fun m => decide (1 < m.shape.val))) ∧
        SortedByStride st.1.val ∧
        modeListSize st.1.val = modeListSize (self.modes.val.take st.2.val) ∧
        modeListSpanSum st.1.val = modeListSpanSum (self.modes.val.take st.2.val) ∧
        posModeSize st.1.val = posModeSize (self.modes.val.take st.2.val) ∧
        ModeEquiv (self.modes.val.take st.2.val) st.1.val ∧
        ModeEquiv (posModes (self.modes.val.take st.2.val)) (posModes st.1.val))
    · rintro ⟨act, i⟩ ⟨hi, hlen, hok, hgt1, hperm_act, hsort, hsz, hsp, hpos_sz, heqv, heqv_pos⟩
      dsimp only at hi hlen hok hgt1 hperm_act hsort hsz hsp hpos_sz heqv heqv_pos ⊢
      unfold layout.FlatLayout.ordered_modes_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        dsimp only
        have hieq : i.val = self.modes.length := by omega
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun hne => absurd hieq hne, fun _ => ?_⟩
        refine ⟨fun m hm => ?_, by omega, hgt1, by rwa [htake] at hperm_act, hsort,
          by rwa [htake] at hsz, by rwa [htake] at hsp, by rwa [htake] at hpos_sz,
          by rwa [htake] at heqv, by rwa [htake] at heqv_pos⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok j (by omega)
        rwa [getElem!_pos self.modes.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
      have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
      have htake_s : self.modes.val.take (i.val + 1) = self.modes.val.take i.val ++ [m] := by
        rw [List.take_succ_eq_append_getElem (by omega), ← hmv, getElem!_pos _ _ (by omega)]
      by_cases hpos : m.shape > 0#u64
      swap
      · have hm0 : m.shape.val = 0 := by scalar_tac
        simp only [hpos, ↓reduceIte, WP.spec_ok]
        refine ⟨fun _ hok_all => ?_, fun hieq => by omega⟩
        have hm_in : m ∈ self.modes.val := by
          rw [← hmv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega)
        have := hok_all m hm_in
        unfold ModeOk at this; omega
      have hmpos : 0 < m.shape.val := by scalar_tac
      simp only [hpos, ↓reduceIte]
      have htake_ok : ∀ x ∈ self.modes.val.take i.val, ModeOk x := fun x hx => by
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hx
        have hjlt : j < i.val := by rw [List.length_take] at hj; omega
        have := hok j hjlt
        rwa [getElem!_pos self.modes.val j (by omega), ← List.getElem_take] at this
      have hact_ok : ∀ x ∈ act.val, ModeOk x := fun x hx => by
        have := hgt1 x hx; unfold ModeOk; omega
      apply WP.spec_bind (Pₘ := fun (act1 : alloc.vec.Vec layout.Mode) =>
        act1.val.length ≤ i.val + 1 ∧
        (∀ x ∈ act1.val, 1 < x.shape.val) ∧
        act1.val.Perm ((self.modes.val.take (i.val + 1)).filter (fun x => decide (1 < x.shape.val))) ∧
        SortedByStride act1.val ∧
        modeListSize act1.val = modeListSize (self.modes.val.take (i.val + 1)) ∧
        modeListSpanSum act1.val = modeListSpanSum (self.modes.val.take (i.val + 1)) ∧
        posModeSize act1.val = posModeSize (self.modes.val.take (i.val + 1)) ∧
        ModeEquiv (self.modes.val.take (i.val + 1)) act1.val ∧
        ModeEquiv (posModes (self.modes.val.take (i.val + 1))) (posModes act1.val))
      · by_cases hgt : m.shape > 1#u64
        · have hmgt : 1 < m.shape.val := by scalar_tac
          simp only [hgt, ↓reduceIte]
          have hroom : act.val.length < Usize.max := by scalar_tac
          apply WP.spec_mono (insert_mode_spec act m hroom hsort)
          rintro act1 ⟨hperm, hsort1⟩
          refine ⟨by rw [hperm.length_eq]; simp; omega, fun x hx => ?_, ?_, hsort1,
            ?_, ?_, ?_, ?_, ?_⟩
          · rw [hperm.mem_iff] at hx
            rcases List.mem_cons.mp hx with rfl | hx'
            · exact hmgt
            · exact hgt1 x hx'
          · rw [htake_s, List.filter_append]
            have hm_filt : [m].filter (fun x => decide (1 < x.shape.val)) = [m] := by
              simp [hmgt]
            rw [hm_filt]
            exact hperm.trans ((List.perm_append_singleton m act.val).symm.trans (hperm_act.append_right [m]))
          · rw [modeListSize_perm hperm, modeListSize_cons, hsz,
              modeListSize_take_succ self.modes.val (by omega), hmv, Nat.mul_comm]
          · rw [modeListSpanSum_perm hperm, modeListSpanSum_cons, hsp,
              modeListSpanSum_take_succ self.modes.val (by omega), hmv, Nat.add_comm]
          · rw [posModeSize_perm hperm, posModeSize_cons, hpos_sz,
              posModeSize_take_succ self.modes.val (by omega), hmv, Nat.mul_comm]
          · rw [htake_s]
            have h1 := modeEquiv_append_right heqv m hmpos htake_ok hact_ok
            have h2 := modeEquiv_of_perm ((List.perm_append_singleton m act.val).trans hperm.symm)
              (fun x hx => by
                rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx' | rfl
                · exact hact_ok x hx'
                · exact hmpos)
            exact modeEquiv_trans h1 h2
          · rw [htake_s, posModes_append]
            have hp_perm : (posModes act1.val).Perm (posModes (m :: act.val)) := hperm.filter _
            rw [posModes_cons] at hp_perm
            by_cases hms : 0 < m.stride.val
            · simp only [hms, ↓reduceIte] at hp_perm ⊢
              have h1 := modeEquiv_append_right heqv_pos m hmpos
                (fun x hx => htake_ok x (mem_posModes.mp hx).1)
                (fun x hx => hact_ok x (mem_posModes.mp hx).1)
              have h2 := modeEquiv_of_perm
                ((List.perm_append_singleton m (posModes act.val)).trans hp_perm.symm)
                (fun x hx => by
                  rw [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx' | rfl
                  · exact hact_ok x (mem_posModes.mp hx').1
                  · exact hmpos)
              exact modeEquiv_trans h1 h2
            · simp only [hms, ↓reduceIte] at hp_perm ⊢
              exact modeEquiv_trans heqv_pos
                (modeEquiv_of_perm hp_perm.symm fun x hx => hact_ok x (mem_posModes.mp hx).1)
        · have hm1 : m.shape.val = 1 := by scalar_tac
          simp only [hgt, ↓reduceIte, WP.spec_ok]
          refine ⟨by omega, hgt1, ?_, hsort, ?_, ?_, ?_, ?_, ?_⟩
          · rw [htake_s, List.filter_append]
            have hm_filt : [m].filter (fun x => decide (1 < x.shape.val)) = [] := by
              simp [hm1]
            rw [hm_filt, List.append_nil]
            exact hperm_act
          · rw [modeListSize_take_succ self.modes.val (by omega), hmv, hm1, Nat.mul_one, hsz]
          · rw [modeListSpanSum_take_succ self.modes.val (by omega), hmv, hm1]
            simpa using hsp
          · rw [posModeSize_take_succ self.modes.val (by omega), hmv, hm1]
            by_cases hs : 0 < m.stride.val <;> simpa [hs] using hpos_sz
          · rw [htake_s]
            exact modeEquiv_trans (modeEquiv_append_unit (self.modes.val.take i.val) m hm1) heqv
          · rw [htake_s, posModes_append]
            by_cases hms : 0 < m.stride.val
            · simp only [hms, ↓reduceIte]
              exact modeEquiv_trans
                (modeEquiv_append_unit (posModes (self.modes.val.take i.val)) m hm1) heqv_pos
            · simp only [hms, ↓reduceIte]; exact heqv_pos
      · rintro act1 ⟨hlen1, hgt1', hperm1, hsort1, hsz1, hsp1, hpos1, heqv1, heqv_pos1⟩
        step as ⟨i1, hi1⟩
        refine ⟨by omega, by omega, fun j hj => ?_, hgt1', by rw [hi1]; exact hperm1,
          hsort1, by rw [hi1]; exact hsz1, by rw [hi1]; exact hsp1, by rw [hi1]; exact hpos1,
          by rw [hi1]; exact heqv1, by rw [hi1]; exact heqv_pos1, by omega⟩
        rcases Nat.lt_or_ge j i.val with h | h
        · exact hok j h
        · rw [show j = i.val by omega, hmv]; exact hmpos
    · have hempty :
          (alloc.vec.Vec.with_capacity layout.Mode (alloc.vec.Vec.len self.modes)).val = [] := by
        simp [alloc.vec.Vec.with_capacity]
      refine ⟨Nat.zero_le _, by simp [hempty], fun j hj => absurd hj (Nat.not_lt_zero _),
        fun _ h => by simp [hempty] at h, by simp [hempty],
        fun _ _ _ hb => by simp [hempty] at hb,
        by simp [hempty, modeListSize], by simp [hempty, modeListSpanSum],
        by simp [hempty, posModeSize], by simp [hempty]; exact modeEquiv_refl [],
        by simp [hempty, posModes]; exact modeEquiv_refl []⟩
  · rintro ⟨act, i1⟩ ⟨hbad, hgood⟩
    by_cases heq : i1 = alloc.vec.Vec.len self.modes
    · have hieq : i1.val = self.modes.length := by
        have := congrArg UScalar.val heq
        rwa [alloc.vec.Vec.len_val] at this
      simpa [heq] using hgood hieq
    · have hne : i1.val ≠ self.modes.length := by
        intro h
        apply heq
        apply UScalar.eq_of_val_eq
        rwa [alloc.vec.Vec.len_val]
      simp [heq, WP.spec_ok]
      exact hbad hne

/-! ## `contiguous_stride`, `is_contiguous`, and `is_bijective` -/

private theorem modeListSize_take_le (ms : List layout.Mode) (k : ℕ)
    (hok : ∀ m ∈ ms, ModeOk m) :
    modeListSize (ms.take k) ≤ modeListSize ms := by
  conv_rhs => rw [← List.take_append_drop k ms, modeListSize_append_list]
  have hdrop : 0 < modeListSize (ms.drop k) :=
    modeListSize_pos_of_ok (ms.drop k) (fun x hx => hok x (List.mem_of_mem_drop hx))
  have : modeListSize (ms.take k) * 1 ≤ modeListSize (ms.take k) * modeListSize (ms.drop k) :=
    Nat.mul_le_mul_left _ hdrop
  omega

private theorem hasContiguousStride_transfer_to_act (self : layout.FlatLayout)
    (act : List layout.Mode) (s : ℕ)
    (hok : FlatLayoutOk self) (hsz : modeListSize act = modeListSize self.modes.val)
    (heqv : ModeEquiv self.modes.val act) (hcs : HasContiguousStride self.modes.val s) :
    0 < s ∧
    (∀ i j, i < modeListSize act → j < modeListSize act →
      crd2idxMod act i = crd2idxMod act j → i = j) ∧
    (∀ k < modeListSize act, ∃ i < modeListSize act, crd2idxMod act i = s * k) := by
  obtain ⟨hs, hinj, hsurj⟩ := hcs
  obtain ⟨σ, τ, hσ, hτ⟩ := heqv
  have hself_j : ∀ j < self.modes.val.length, ModeOk (self.modes.val[j]!) := fun j hj =>
    hok _ (by rw [getElem!_pos self.modes.val j hj]; exact List.getElem_mem hj)
  refine ⟨hs, fun i j hi hj hcrd => ?_, fun k hk => ?_⟩
  · obtain ⟨hτi, hστi⟩ := hτ i hi
    obtain ⟨hτj, hστj⟩ := hτ j hj
    have hci := (hσ (τ i) hτi).2.2
    have hcj := (hσ (τ j) hτj).2.2
    rw [hστi] at hci; rw [hστj] at hcj
    have hpre : crd2idxPrefix self.modes.val (τ i) self.modes.length =
        crd2idxPrefix self.modes.val (τ j) self.modes.length := by
      rw [← crd2idxMod_eq_crd2idx self.modes.val (τ i) hself_j hτi,
        ← crd2idxMod_eq_crd2idx self.modes.val (τ j) hself_j hτj, ← hci, ← hcj, hcrd]
    have hτeq := hinj (τ i) (τ j) hτi hτj hpre
    rw [← hστi, ← hστj, hτeq]
  · obtain ⟨i, hi, hci⟩ := hsurj k (by rwa [← hsz])
    obtain ⟨hσi, _, hcm⟩ := hσ i hi
    refine ⟨σ i, hσi, ?_⟩
    rw [hcm, crd2idxMod_eq_crd2idx self.modes.val i hself_j hi]
    exact hci

/-- Sound and complete specification of `contiguous_stride`:
- `Err _` occurs only when `self` is invalid or `m0.stride * size` overflows `u64` for the
  minimum-stride active mode `m0`.
- `Ok none` proves `FlatLayoutOk self` and that NO stride `s > 0` makes `crd2idx` a bijection onto
  `{0, s, ..., (size - 1) * s}`.
- `Ok (some s)` proves `FlatLayoutOk self`, `HasContiguousStride self s`,
  `spanSum = s * (size - 1)`, and uniqueness of stride `1` when `s ≠ 1`. -/
theorem flat_layout_contiguous_stride_spec (self : layout.FlatLayout) :
    layout.FlatLayout.contiguous_stride self ⦃ r =>
      match r with
      | .Err _ => ¬FlatLayoutOk self ∨
          (∃ m0 ∈ self.modes.val, 1 < m0.shape.val ∧
            (∀ m ∈ self.modes.val, 1 < m.shape.val → m0.stride.val ≤ m.stride.val) ∧
            U64.max < m0.stride.val * modeListSize self.modes.val)
      | .Ok none => FlatLayoutOk self ∧ ∀ s, ¬HasContiguousStride self.modes.val s
      | .Ok (some s) =>
          FlatLayoutOk self ∧ HasContiguousStride self.modes.val s.val ∧
            modeListSpanSum self.modes.val = s.val * (modeListSize self.modes.val - 1) ∧
            (s.val ≠ 1 → ¬HasContiguousStride self.modes.val 1) ⦄ := by
  unfold layout.FlatLayout.contiguous_stride
  apply WP.spec_bind (ordered_modes_spec self)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact Or.inl hr.2
  | Ok act =>
    obtain ⟨hok, _, hgt1, hperm_act, hsort, hsz, hsp, _, heqv, _⟩ := hr
    have hself_j : ∀ j < self.modes.val.length, ModeOk (self.modes.val[j]!) := fun j hj =>
      hok _ (by rw [getElem!_pos self.modes.val j hj]; exact List.getElem_mem hj)
    have hact_ok : ∀ m ∈ act.val, ModeOk m := fun m hm => by
      have := hgt1 m hm; unfold ModeOk; omega
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step with alloc.vec.Vec.is_empty.spec as ⟨emp, hemp⟩
    by_cases he : emp = true
    · have hnil : act.val = [] := by simpa [he] using hemp
      have hsz1 : modeListSize self.modes.val = 1 := by rw [← hsz, hnil]; rfl
      simp only [he, ↓reduceIte, WP.spec_ok]
      refine ⟨hok, ⟨by decide, ?_, ?_⟩, ?_, fun h => absurd rfl h⟩
      · intro i j hi hj _; omega
      · intro k hk
        have hk0 : k = 0 := by omega
        subst hk0
        refine ⟨0, by omega, ?_⟩
        rw [← crd2idxMod_eq_crd2idx self.modes.val 0 hself_j (by omega)]
        obtain ⟨σ, _, hσ, _⟩ := heqv
        have h0 := (hσ 0 (by omega)).2.2
        have hσ0 : σ 0 = 0 := by
          have := (hσ 0 (by omega)).1; rw [hnil] at this; simp [modeListSize] at this; omega
        rw [← h0, hσ0, hnil]
        simp [crd2idxMod, crd2idxModPrefix]
      · rw [← hsp, ← hsz, hnil]; rfl
    · have hpos : 0 < act.val.length :=
        List.length_pos_of_ne_nil (fun h0 => he (by simpa [h0] using hemp))
      simp only [he, Bool.false_eq_true, ↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m0, hm0⟩
      have hm0v : act.val[0]! = m0 := by rw [getElem!_pos act.val 0 hpos, hm0]
      have hm0_in_act : m0 ∈ act.val := by rw [hm0]; exact List.getElem_mem hpos
      have hm0_min : m0 ∈ self.modes.val ∧ 1 < m0.shape.val ∧
          ∀ m ∈ self.modes.val, 1 < m.shape.val → m0.stride.val ≤ m.stride.val := by
        have hm0_self : m0 ∈ self.modes.val := (List.mem_filter.mp (hperm_act.mem_iff.mp hm0_in_act)).1
        refine ⟨hm0_self, hgt1 m0 hm0_in_act, fun m hm_s hm_gt1 => ?_⟩
        have hm_act : m ∈ act.val :=
          hperm_act.mem_iff.mpr (List.mem_filter.mpr ⟨hm_s, decide_eq_true hm_gt1⟩)
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm_act
        by_cases hj0 : j = 0
        · subst hj0; rw [← hm0]
        · have := hsort 0 j (by omega) hj
          rwa [hm0v, getElem!_pos act.val j hj] at this
      by_cases hst0 : m0.stride = 0#u64
      · simp only [hst0, ↓reduceIte, WP.spec_ok]
        refine ⟨hok, fun s hcs => ?_⟩
        obtain ⟨hs, hinj, hsurj⟩ := hasContiguousStride_transfer_to_act self act.val s hok hsz heqv hcs
        have h0 := sorted_active_hasContiguousStride_implies act.val s hgt1 hsort hs hinj hsurj 0 hpos
        rw [hm0v, hst0] at h0
        simp [modeListSize] at h0
        omega
      · have hs0 : 0 < m0.stride.val := by scalar_tac
        simp only [hst0, ↓reduceIte]
        apply WP.spec_bind (Pₘ := fun (pr : Std.Usize × Bool) =>
          pr.1.val ≤ act.length ∧
          (pr.2 = true → U64.max < m0.stride.val * modeListSize act.val) ∧
          (pr.2 = false → pr.1.val < act.length →
            ∃ j < act.val.length, (act.val[j]!).stride.val ≠ m0.stride.val * modeListSize (act.val.take j)) ∧
          (pr.2 = false → pr.1.val = act.length →
            modeListSpanSum act.val = m0.stride.val * (modeListSize act.val - 1) ∧
            ∀ j < act.val.length, (act.val[j]!).stride.val = m0.stride.val * modeListSize (act.val.take j)))
        · unfold layout.FlatLayout.contiguous_stride_loop
          apply loop.spec_decr_nat
            (fun (st : U64 × Std.Usize × Bool) => act.length - st.2.1.val + if st.2.2 then 0 else 1)
            (fun st => st.2.1.val ≤ act.length ∧
              (st.2.2 = true → U64.max < m0.stride.val * modeListSize act.val) ∧
              (st.2.2 = false →
                st.1.val = m0.stride.val * modeListSize (act.val.take st.2.1.val) ∧
                modeListSpanSum (act.val.take st.2.1.val) =
                  m0.stride.val * (modeListSize (act.val.take st.2.1.val) - 1) ∧
                ∀ j < st.2.1.val, (act.val[j]!).stride.val = m0.stride.val * modeListSize (act.val.take j)))
          · rintro ⟨exp, k, ovf⟩ ⟨hk, hovf_inv, hinv⟩
            dsimp only at hk hovf_inv hinv ⊢
            unfold layout.FlatLayout.contiguous_stride_loop.body
            by_cases hlt : k.val < act.length
            swap
            · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
              dsimp only
              refine ⟨hk, hovf_inv, fun _ hlt' => by omega, fun hovf hkeq => ?_⟩
              have hact_len : act.val.length = act.length := rfl
              have htake : act.val.take k.val = act.val := List.take_of_length_le (by omega)
              obtain ⟨_, hspan_all, hstr_all⟩ := hinv hovf
              exact ⟨by rwa [htake] at hspan_all, fun j hj => hstr_all j (by omega)⟩
            rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
            cases ovf
            swap
            · simp only [↓reduceIte, WP.spec_ok]
              exact ⟨hk, fun _ => hovf_inv rfl, fun h => (nomatch h), fun h => (nomatch h)⟩
            simp only [Bool.false_eq_true, ↓reduceIte]
            step with alloc.vec.Vec.index_usize_spec as ⟨mk, hmk⟩
            have hmkv : act.val[k.val]! = mk := by rw [getElem!_pos _ _ (by omega), hmk]
            by_cases hmatch : mk.stride = exp
            swap
            · simp only [hmatch, ↓reduceIte, WP.spec_ok]
              obtain ⟨hexp, _, _⟩ := hinv rfl
              refine ⟨hk, fun h => (nomatch h), fun _ _ => ⟨k.val, by omega, ?_⟩, fun _ hkeq => by omega⟩
              rw [hmkv, ← hexp]
              intro heqv_st
              exact hmatch (UScalar.eq_of_val_eq heqv_st)
            simp only [hmatch, ↓reduceIte, lift, bind_ok]
            cases hmul : U64.checked_mul exp mk.shape with
            | none =>
              simp only [bind_ok]
              step as ⟨k1, hk1⟩
              obtain ⟨hexp, _, _⟩ := hinv rfl
              have hgt_max : U64.max < exp.val * mk.shape.val := u64_checked_mul_none hmul
              have hle_all : exp.val * mk.shape.val ≤ m0.stride.val * modeListSize act.val := by
                rw [hexp, Nat.mul_assoc, ← hmkv, ← modeListSize_take_succ act.val (by omega)]
                exact Nat.mul_le_mul_left m0.stride.val (modeListSize_take_le act.val (k.val + 1) hact_ok)
              refine ⟨by omega, fun _ => by omega, fun h => (nomatch h), by simp; omega⟩
            | some next =>
              simp only [bind_ok]
              step as ⟨k1, hk1⟩
              obtain ⟨hexp, hspan_k, hstr_k⟩ := hinv rfl
              have hmk_pos : 1 < mk.shape.val :=
                hgt1 mk (by rw [← hmkv, getElem!_pos act.val k.val (by omega)]; exact List.getElem_mem (by omega))
              have hsz_pos : 0 < modeListSize (act.val.take k.val) :=
                modeListSize_take_pos act.val k.val (fun j hj hjl => by
                  have h1 := hgt1 (act.val[j]!) (by rw [getElem!_pos act.val j hjl]; exact List.getElem_mem hjl)
                  unfold ModeOk; omega)
              refine ⟨by omega, fun h => (nomatch h), fun _ => ⟨?_, ?_, fun j hj => ?_⟩, ?_⟩
              · rw [hk1, modeListSize_take_succ act.val (by omega), hmkv, u64_checked_mul_some hmul,
                  hexp, Nat.mul_assoc]
              · rw [hk1, modeListSpanSum_take_succ act.val (by omega),
                  modeListSize_take_succ act.val (by omega), hmkv, hspan_k, hmatch, hexp]
                set P := modeListSize (act.val.take k.val)
                set S := mk.shape.val
                have hP1 : P = (P - 1) + 1 := by omega
                have hS1 : S = (S - 1) + 1 := by omega
                have hPS1 : P * S - 1 = (P - 1) + (S - 1) * P := by
                  have : P * S = ((P - 1) + 1) * ((S - 1) + 1) := by rw [← hP1, ← hS1]
                  have : ((P - 1) + 1) * ((S - 1) + 1) = (P - 1) + (S - 1) * P + 1 := by
                    calc ((P - 1) + 1) * ((S - 1) + 1)
                      _ = (P - 1) + (S - 1) * ((P - 1) + 1) + 1 := by ring
                      _ = (P - 1) + (S - 1) * P + 1 := by rw [← hP1]
                  omega
                rw [hPS1]
                ring
              · rcases Nat.lt_or_ge j k.val with h | h
                · exact hstr_k j h
                · rw [show j = k.val by omega, hmkv, hmatch, hexp]
              · simp only [Bool.false_eq_true, ↓reduceIte]
                omega
          · exact ⟨Nat.zero_le _, fun h => (nomatch h), fun _ =>
              ⟨by simp [modeListSize], by simp [modeListSpanSum, modeListSize],
                fun j hj => absurd hj (Nat.not_lt_zero _)⟩⟩
        · rintro ⟨k, ovf⟩ ⟨hk_le, hovf_p, hbad_p, hgood_p⟩
          dsimp only at hk_le hovf_p hbad_p hgood_p
          change (if ovf = true then ok (core.result.Result.Err layout.LayoutError.Overflow)
            else if k = alloc.vec.Vec.len act then ok (core.result.Result.Ok (some m0.stride))
            else ok (core.result.Result.Ok none)) ⦃ _ ⦄
          by_cases hovf : ovf = true
          · rw [if_pos' hovf, WP.spec_ok]
            refine Or.inr ⟨m0, hm0_min.1, hm0_min.2.1, hm0_min.2.2, ?_⟩
            rw [← hsz]
            exact hovf_p hovf
          · rw [if_neg' hovf]
            have hovf_f : ovf = false := Bool.eq_false_iff.mpr hovf
            by_cases hkeq : k = alloc.vec.Vec.len act
            · have hk' : k.val = act.length := by
                have := congrArg UScalar.val hkeq
                rwa [alloc.vec.Vec.len_val] at this
              obtain ⟨hspan_all, hstr_all⟩ := hgood_p hovf_f hk'
              rw [hsp, hsz] at hspan_all
              have hact_lin := contiguous_crd2idxMod act.val m0.stride.val hact_ok hstr_all
              have ⟨σ, τ, hσ, hτ⟩ := heqv
              rw [if_pos' hkeq, WP.spec_ok]
              refine ⟨hok, ⟨hs0, fun i j hi hj hcrd => ?_, fun idx hidx => ?_⟩, hspan_all, fun hne1 hcs1 => ?_⟩
              · rw [← crd2idxMod_eq_crd2idx self.modes.val i hself_j hi,
                  ← crd2idxMod_eq_crd2idx self.modes.val j hself_j hj] at hcrd
                obtain ⟨hσi, hτi, hci⟩ := hσ i hi
                obtain ⟨hσj, hτj, hcj⟩ := hσ j hj
                rw [← hci, ← hcj, hact_lin (σ i) hσi, hact_lin (σ j) hσj] at hcrd
                have hσeq : σ i = σ j := Nat.eq_of_mul_eq_mul_left hs0 hcrd
                rw [← hτi, ← hτj, hσeq]
              · have hidx' : idx < modeListSize act.val := by rwa [hsz]
                obtain ⟨hτlt, hστ⟩ := hτ idx hidx'
                refine ⟨τ idx, hτlt, ?_⟩
                rw [← crd2idxMod_eq_crd2idx self.modes.val (τ idx) hself_j hτlt]
                have hc := (hσ (τ idx) hτlt).2.2
                rw [hστ] at hc
                rw [← hc, hact_lin idx hidx']
              · obtain ⟨hs1, hinj1, hsurj1⟩ :=
                  hasContiguousStride_transfer_to_act self act.val 1 hok hsz heqv hcs1
                have h0 := sorted_active_hasContiguousStride_implies act.val 1 hgt1 hsort hs1
                  hinj1 hsurj1 0 hpos
                rw [hm0v] at h0
                simp [modeListSize] at h0
                exact hne1 h0
            · have hk_lt : k.val < act.length := by
                by_contra hge
                exact hkeq (UScalar.eq_of_val_eq (by rw [alloc.vec.Vec.len_val]; omega))
              obtain ⟨j, hj_lt, hj_ne⟩ := hbad_p hovf_f hk_lt
              rw [if_neg' hkeq, WP.spec_ok]
              refine ⟨hok, fun s hcs => ?_⟩
              obtain ⟨hs, hinj, hsurj⟩ :=
                hasContiguousStride_transfer_to_act self act.val s hok hsz heqv hcs
              have hall := sorted_active_hasContiguousStride_implies act.val s hgt1 hsort hs hinj hsurj
              have h0 := hall 0 hpos
              rw [hm0v] at h0
              simp [modeListSize] at h0
              have hj_eq := hall j hj_lt
              rw [← h0] at hj_eq
              exact hj_ne hj_eq

private theorem opt_u64_eq_spec (a b : Option U64) :
    core.option.Option.Insts.CoreCmpPartialEqOption.eq core.cmp.PartialEqU64 a b ⦃ r =>
      r = true ↔ a = b ⦄ := by
  cases a <;> cases b <;>
    simp [core.option.Option.Insts.CoreCmpPartialEqOption.eq, WP.spec_ok]

/-- Sound and complete specification of `is_contiguous`:
- `Err _` occurs only on an invalid layout or `u64` overflow of `m0.stride * size` (hence never on
  a valid bijective layout with `size ≤ U64.max`, where `m0.stride = 1`).
- `Ok b` proves `FlatLayoutOk self`, `b = true ↔ HasContiguousStride self 1` (i.e. `crd2idx` is a
  bijection `[0, size) ↔ [0, size)`), and `b = true → cosize = size`. -/
theorem flat_layout_is_contiguous_spec (self : layout.FlatLayout) :
    layout.FlatLayout.is_contiguous self ⦃ r =>
      match r with
      | .Err _ => ¬FlatLayoutOk self ∨
          (∃ m0 ∈ self.modes.val, 1 < m0.shape.val ∧
            (∀ m ∈ self.modes.val, 1 < m.shape.val → m0.stride.val ≤ m.stride.val) ∧
            U64.max < m0.stride.val * modeListSize self.modes.val)
      | .Ok b => FlatLayoutOk self ∧
          (b = true ↔ HasContiguousStride self.modes.val 1) ∧
          (b = true → modeListCosize self.modes.val = modeListSize self.modes.val) ⦄ := by
  unfold layout.FlatLayout.is_contiguous
  apply WP.spec_bind (flat_layout_contiguous_stride_spec self)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact hr
  | Ok opt =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step with opt_u64_eq_spec opt (some 1#u64) as ⟨eq1, heq1⟩
    cases opt with
    | none =>
      obtain ⟨hok, hno⟩ := hr
      have hf : eq1 = false := by
        cases h : eq1
        · rfl
        · exact nomatch (heq1.mp h)
      rw [hf]
      exact ⟨hok, ⟨fun h => (nomatch h), fun hcs => absurd hcs (hno 1)⟩, fun h => (nomatch h)⟩
    | some s =>
      obtain ⟨hok, hcs, hsp, hne1⟩ := hr
      cases h : eq1
      · have hsne : s.val ≠ 1 := by
          intro h1
          have : some s = some 1#u64 := congrArg some (UScalar.eq_of_val_eq h1)
          have ht := heq1.mpr this
          rw [h] at ht; exact nomatch ht
        exact ⟨hok, ⟨fun hf => (nomatch hf), fun hcs1 => absurd hcs1 (hne1 hsne)⟩, fun hf => (nomatch hf)⟩
      · have hs1 : s = 1#u64 := Option.some.inj (heq1.mp h)
        have h1 : s.val = 1 := by rw [hs1]; rfl
        have hpos : 0 < modeListSize self.modes.val :=
          modeListSize_pos_of_ok self.modes.val hok
        rw [h1] at hcs hsp
        refine ⟨hok, ⟨fun _ => hcs, fun _ => rfl⟩, fun _ => ?_⟩
        unfold modeListCosize
        rw [hsp, Nat.one_mul]
        omega

/-- Sound and complete specification of `is_bijective` (delegates directly to `is_contiguous`). -/
theorem flat_layout_is_bijective_spec (self : layout.FlatLayout) :
    layout.FlatLayout.is_bijective self ⦃ r =>
      match r with
      | .Err _ => ¬FlatLayoutOk self ∨
          (∃ m0 ∈ self.modes.val, 1 < m0.shape.val ∧
            (∀ m ∈ self.modes.val, 1 < m.shape.val → m0.stride.val ≤ m.stride.val) ∧
            U64.max < m0.stride.val * modeListSize self.modes.val)
      | .Ok b => FlatLayoutOk self ∧
          (b = true ↔ HasContiguousStride self.modes.val 1) ∧
          (b = true → modeListCosize self.modes.val = modeListSize self.modes.val) ⦄ :=
  flat_layout_is_contiguous_spec self

/-! ## `coalesce` preserves `size`, `cosize`, and `crd2idx` -/

theorem div_mod_mul_identity (q s1 s2 : ℕ) (hs1 : 0 < s1) (hs2 : 0 < s2) :
    q % (s1 * s2) = q % s1 + s1 * ((q / s1) % s2) := by
  have h2 := Nat.div_add_mod q s1
  have h3 := Nat.div_add_mod (q / s1) s2
  have h4 : q / (s1 * s2) = (q / s1) / s2 := (Nat.div_div_eq_div_mul q s1 s2).symm
  have hlt : q % s1 + s1 * ((q / s1) % s2) < s1 * s2 := by
    have h1 : q % s1 < s1 := Nat.mod_lt q hs1
    have h2' : (q / s1) % s2 < s2 := Nat.mod_lt (q / s1) hs2
    have h3' : s1 * ((q / s1) % s2 + 1) ≤ s1 * s2 := Nat.mul_le_mul_left s1 h2'
    have h4' : s1 * ((q / s1) % s2 + 1) = s1 * ((q / s1) % s2) + s1 := Nat.mul_succ _ _
    omega
  have hsum : s1 * s2 * (q / (s1 * s2)) + (q % s1 + s1 * ((q / s1) % s2)) = q := by
    calc s1 * s2 * (q / (s1 * s2)) + (q % s1 + s1 * ((q / s1) % s2))
      _ = s1 * (s2 * ((q / s1) / s2) + (q / s1) % s2) + q % s1 := by rw [h4]; ring
      _ = s1 * (q / s1) + q % s1 := by rw [h3]
      _ = q := h2
  have hmod : (s1 * s2 * (q / (s1 * s2)) + (q % s1 + s1 * ((q / s1) % s2))) % (s1 * s2) =
      (q % s1 + s1 * ((q / s1) % s2)) % (s1 * s2) := by rw [Nat.mul_add_mod]
  rw [hsum, Nat.mod_eq_of_lt hlt] at hmod
  exact hmod

theorem crd2idxPrefix_append_last (pre : List layout.Mode) (m : layout.Mode) (idx : ℕ) :
    crd2idxPrefix (pre ++ [m]) idx (pre.length + 1) =
      crd2idxMod pre idx + (idx / modeListSize pre) * m.stride.val := by
  have hlt : ∀ k ≤ pre.length, crd2idxPrefix (pre ++ [m]) idx k = crd2idxModPrefix pre idx k := by
    intro k hk
    induction k with
    | zero => rfl
    | succ j ih =>
      unfold crd2idxPrefix crd2idxModPrefix
      have hne : j + 1 ≠ (pre ++ [m]).length := by simp; omega
      have htake : (pre ++ [m]).take j = pre.take j := by
        rw [List.take_append_of_le_length (by omega)]
      have hget : (pre ++ [m])[j]! = pre[j]! := by
        rw [getElem!_pos (pre ++ [m]) j (by simp; omega), List.getElem_append_left (by omega),
          getElem!_pos pre j (by omega)]
      simp only [hne, ↓reduceIte, ih (by omega), htake, hget]
  unfold crd2idxPrefix crd2idxMod
  have heq : pre.length + 1 = (pre ++ [m]).length := by simp
  have htake : (pre ++ [m]).take pre.length = pre := List.take_left
  have hget : (pre ++ [m])[pre.length]! = m := by
    rw [getElem!_pos (pre ++ [m]) pre.length (by simp)]; simp
  simp only [heq, ↓reduceIte, hlt pre.length le_rfl, htake, hget]

/-- `coalesced(self, open_)` errors only with `ZeroExtent` (`¬FlatLayoutOk`) or `Overflow`
(`size > u64::MAX`), and on `Ok` preserves validity (`FlatLayoutOk`), exact `size`, exact `cosize`,
exact `crd2idx` for every in-bounds `idx < size`, and (when `open_ = true`) exact unbounded
`crd2idx` for EVERY `idx : ℕ` (preserving the open trailing stride). -/
theorem flat_layout_coalesced_spec (self : layout.FlatLayout) (open_ : Bool) :
    layout.FlatLayout.coalesced self open_ ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk self
      | .Err .Overflow => ¬FlatLayoutOk self ∨ U64.max < modeListSize self.modes.val
      | .Err _ => False
      | .Ok l =>
          FlatLayoutOk self ∧ FlatLayoutOk l ∧ 0 < l.modes.length ∧
            l.modes.length ≤ max 1 self.modes.length ∧
            modeListSize l.modes.val = modeListSize self.modes.val ∧
            modeListCosize l.modes.val = modeListCosize self.modes.val ∧
            (∀ idx < modeListSize self.modes.val,
              crd2idxPrefix l.modes.val idx l.modes.length =
                crd2idxPrefix self.modes.val idx self.modes.length) ∧
            (open_ = true → ∀ idx,
              crd2idxPrefix l.modes.val idx l.modes.length =
                crd2idxPrefix self.modes.val idx self.modes.length) ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.coalesced
  apply WP.spec_bind (Pₘ := fun (pr : alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
    (pr.2 = some layout.LayoutError.ZeroExtent → ¬FlatLayoutOk self) ∧
    (pr.2 = some layout.LayoutError.Overflow → ¬FlatLayoutOk self ∨ U64.max < modeListSize self.modes.val) ∧
    (∀ e, pr.2 = some e → e = layout.LayoutError.ZeroExtent ∨ e = layout.LayoutError.Overflow) ∧
    (pr.2 = none →
      pr.1.val.length ≤ self.modes.length ∧
      FlatLayoutOk self ∧
        (∀ m ∈ pr.1.val, ModeOk m) ∧
        modeListSize pr.1.val = modeListSize self.modes.val ∧
        modeListSpanSum pr.1.val = modeListSpanSum self.modes.val ∧
        (∀ idx, crd2idxMod pr.1.val idx = crd2idxMod self.modes.val idx) ∧
        (open_ = true → 0 < self.modes.val.length →
          0 < pr.1.val.length ∧
          ∀ idx, crd2idxPrefix pr.1.val idx pr.1.val.length =
            crd2idxPrefix self.modes.val idx self.modes.val.length)))
  · unfold layout.FlatLayout.coalesced_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize × Option layout.LayoutError) =>
        self.modes.length - st.2.1.val + if st.2.2.isNone then 1 else 0)
      (fun st => st.2.1.val ≤ self.modes.length ∧ st.1.val.length ≤ st.2.1.val ∧
        (st.2.2 = some layout.LayoutError.ZeroExtent → ¬FlatLayoutOk self) ∧
        (st.2.2 = some layout.LayoutError.Overflow → ¬FlatLayoutOk self ∨ U64.max < modeListSize self.modes.val) ∧
        (∀ e, st.2.2 = some e → e = layout.LayoutError.ZeroExtent ∨ e = layout.LayoutError.Overflow) ∧
        (st.2.2 = none →
          (∀ j < st.2.1.val, ModeOk (self.modes.val[j]!)) ∧
          (∀ m ∈ st.1.val, ModeOk m) ∧
          modeListSize st.1.val = modeListSize (self.modes.val.take st.2.1.val) ∧
          modeListSpanSum st.1.val = modeListSpanSum (self.modes.val.take st.2.1.val) ∧
          (∀ idx, crd2idxMod st.1.val idx = crd2idxMod (self.modes.val.take st.2.1.val) idx) ∧
          (open_ = true → st.2.1.val = self.modes.length → 0 < self.modes.val.length →
            0 < st.1.val.length ∧
            ∀ idx, crd2idxPrefix st.1.val idx st.1.val.length =
              crd2idxPrefix self.modes.val idx self.modes.val.length)))
    · rintro ⟨out, i, err⟩ ⟨hi, hlen, hz_inv, ho_inv, hkind_inv, hinv⟩
      dsimp only at hi hlen hz_inv ho_inv hkind_inv hinv ⊢
      unfold layout.FlatLayout.coalesced_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        dsimp only
        refine ⟨hz_inv, ho_inv, hkind_inv, fun herr => ?_⟩
        obtain ⟨hok, hout_ok, hsz, hsp, hcrd, hopen⟩ := hinv herr
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨by omega, fun m hm => ?_, hout_ok, by rwa [htake] at hsz, by rwa [htake] at hsp,
          fun idx => by simpa [htake] using hcrd idx,
          fun hop hpos => hopen hop (by omega) hpos⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok j (by omega)
        rwa [getElem!_pos self.modes.val j hj] at this
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      cases err with
      | some e =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨hz_inv, ho_inv, hkind_inv, fun h => (nomatch h)⟩
      | none =>
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
        have hmv : self.modes.val[i.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        have htake_s : self.modes.val.take (i.val + 1) = self.modes.val.take i.val ++ [m] := by
          rw [List.take_succ_eq_append_getElem (by omega), ← hmv, getElem!_pos _ _ (by omega)]
        by_cases hmz : m.shape = 0#u64
        · simp only [hmz, ite_true, bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, by omega, fun _ hok_all => ?_, fun h => (nomatch h),
            fun e he => Or.inl (Option.some.inj he).symm, fun h => (nomatch h), by simp; omega⟩
          have hm_in : m ∈ self.modes.val := by
            rw [← hmv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega)
          have h0 := hok_all m hm_in
          have hmv0 : m.shape.val = 0 := by rw [hmz]; rfl
          unfold ModeOk at h0; omega
        have hmpos : 0 < m.shape.val := by scalar_tac
        simp only [hmz, ite_false]
        obtain ⟨hok, hout_ok, hsz, hsp, hcrd, _⟩ := hinv rfl
        have hpush_ok : ∀ (out1 : alloc.vec.Vec layout.Mode),
            out1.val = out.val ++ [m] →
            out1.val.length ≤ i.val + 1 ∧
              (∀ x ∈ out1.val, ModeOk x) ∧
              modeListSize out1.val = modeListSize (self.modes.val.take (i.val + 1)) ∧
              modeListSpanSum out1.val = modeListSpanSum (self.modes.val.take (i.val + 1)) ∧
              (∀ idx, crd2idxMod out1.val idx = crd2idxMod (self.modes.val.take (i.val + 1)) idx) ∧
              (i.val + 1 = self.modes.length →
                0 < out1.val.length ∧
                ∀ idx, crd2idxPrefix out1.val idx out1.val.length =
                  crd2idxPrefix self.modes.val idx self.modes.val.length) := by
          intro out1 hout1
          refine ⟨by rw [hout1, List.length_append]; simp; omega, fun x hx => ?_, ?_, ?_, fun idx => ?_,
            fun hlast => ?_⟩
          · rw [hout1, List.mem_append, List.mem_singleton] at hx
            rcases hx with hx' | rfl
            · exact hout_ok x hx'
            · exact hmpos
          · rw [hout1, htake_s, modeListSize_append, modeListSize_append, hsz]
          · rw [hout1, htake_s, modeListSpanSum_append, modeListSpanSum_append, hsp]
          · rw [hout1, htake_s, crd2idxMod_append, crd2idxMod_append, hcrd idx, hsz]
          · have hfull : self.modes.val = self.modes.val.take i.val ++ [m] := by
              have : self.modes.val.take (i.val + 1) = self.modes.val := List.take_of_length_le (by omega)
              exact this.symm.trans htake_s
            have hlt_len : (self.modes.val.take i.val).length = i.val :=
              List.length_take_of_le (by omega)
            refine ⟨by rw [hout1, List.length_append]; simp, fun idx => ?_⟩
            rw [hout1, List.length_append, List.length_singleton, crd2idxPrefix_append_last, hcrd idx, hsz]
            conv_rhs => rw [hfull, List.length_append, List.length_singleton, crd2idxPrefix_append_last]
        have hstep_post :
            (if alloc.vec.Vec.len out > 0#usize then do
              let i2 ← alloc.vec.Vec.len out - 1#usize
              let m1 ← out.index_usize i2
              let m2 ← out.index_usize i2
              let o ← lift (U64.checked_mul m1.shape m2.stride)
              let b1 ← core.option.Option.Insts.CoreCmpPartialEqOption.eq core.cmp.PartialEqU64 o (some m.stride)
              if b1 then do
                let m3 ← out.index_usize i2
                let o1 ← lift (U64.checked_mul m3.shape m.shape)
                match o1 with
                | none => ok (out, some layout.LayoutError.Overflow)
                | some size =>
                  let (m4, back) ← out.index_mut_usize i2
                  ok (back { m4 with shape := size }, none)
              else do
                let out2 ← alloc.vec.Vec.push out m
                ok (out2, none)
            else do
              let out2 ← alloc.vec.Vec.push out m
              ok (out2, none)) ⦃ p =>
              p.1.val.length ≤ i.val + 1 ∧
              (p.2 = some layout.LayoutError.ZeroExtent → ¬FlatLayoutOk self) ∧
              (p.2 = some layout.LayoutError.Overflow → ¬FlatLayoutOk self ∨ U64.max < modeListSize self.modes.val) ∧
              (∀ e, p.2 = some e → e = layout.LayoutError.ZeroExtent ∨ e = layout.LayoutError.Overflow) ∧
              (p.2 = none →
                (∀ x ∈ p.1.val, ModeOk x) ∧
                modeListSize p.1.val = modeListSize (self.modes.val.take (i.val + 1)) ∧
                modeListSpanSum p.1.val = modeListSpanSum (self.modes.val.take (i.val + 1)) ∧
                (∀ idx, crd2idxMod p.1.val idx = crd2idxMod (self.modes.val.take (i.val + 1)) idx) ∧
                (open_ = true → i.val + 1 = self.modes.length →
                  0 < p.1.val.length ∧
                  ∀ idx, crd2idxPrefix p.1.val idx p.1.val.length =
                    crd2idxPrefix self.modes.val idx self.modes.val.length)) ⦄ := by
          by_cases hnonemp : alloc.vec.Vec.len out > 0#usize
          swap
          · rw [if_neg' hnonemp]
            have hroom : out.val.length < Usize.max := by scalar_tac
            step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
            obtain ⟨hl1, ho1, hs1, hsp1, hc1, hlast1⟩ := hpush_ok out1 hout1
            exact ⟨hl1, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
              fun _ => ⟨ho1, hs1, hsp1, hc1, fun _ hlast => hlast1 hlast⟩⟩
          have hout_pos : 0 < out.val.length := by
            have := (UScalar.lt_equiv _ _).mp hnonemp
            rwa [alloc.vec.Vec.len_val] at this
          rw [if_pos' hnonemp]
          step as ⟨last_i, hlast_i⟩
          have hlast_eq : last_i.val = out.val.length - 1 := by
            rw [hlast_i, alloc.vec.Vec.len_val]
          step with alloc.vec.Vec.index_usize_spec as ⟨m1, hm1⟩
          step with alloc.vec.Vec.index_usize_spec as ⟨m2, hm2⟩
          have hm12 : m1 = m2 := hm1.trans hm2.symm
          subst hm12
          simp only [lift, bind_ok]
          have hm1_ok : ModeOk m1 :=
            hout_ok m1 (by rw [hm1]; exact List.getElem_mem (by omega))
          step with opt_u64_eq_spec (U64.checked_mul m1.shape m1.stride) (some m.stride) as ⟨eqb, heqb⟩
          by_cases heqt : eqb = true
          swap
          · rw [if_neg' heqt]
            have hroom : out.val.length < Usize.max := by scalar_tac
            step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
            obtain ⟨hl1, ho1, hs1, hsp1, hc1, hlast1⟩ := hpush_ok out1 hout1
            exact ⟨hl1, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
              fun _ => ⟨ho1, hs1, hsp1, hc1, fun _ hlast => hlast1 hlast⟩⟩
          rw [if_pos' heqt]
          have hm_stride_eq : m.stride.val = m1.shape.val * m1.stride.val :=
            u64_checked_mul_some (heqb.mp heqt)
          step with alloc.vec.Vec.index_usize_spec as ⟨m3, hm3⟩
          have hm13 : m3 = m1 := hm3.trans hm1.symm
          rw [hm13]
          have hsplit_out : out.val = out.val.take last_i.val ++ [m1] := by
            have h1 : out.val.take (last_i.val + 1) = out.val := List.take_of_length_le (by omega)
            exact h1.symm.trans (by rw [List.take_succ_eq_append_getElem (by omega), hm1])
          cases hmul_sh : U64.checked_mul m1.shape m.shape with
          | none =>
            simp only [WP.spec_ok]
            have hgt_max : U64.max < m1.shape.val * m.shape.val := u64_checked_mul_none hmul_sh
            refine ⟨by omega, fun h => (nomatch h), fun _ => ?_,
              fun e he => Or.inr (Option.some.inj he).symm, fun h => (nomatch h)⟩
            by_cases hok_all : FlatLayoutOk self
            · right
              have hpre_pos : 0 < modeListSize (out.val.take last_i.val) :=
                modeListSize_pos_of_ok _ (fun x hx => hout_ok x (List.mem_of_mem_take hx))
              have hm1_le : m1.shape.val ≤ modeListSize (self.modes.val.take i.val) := by
                rw [← hsz, hsplit_out, modeListSize_append]
                have : 1 * m1.shape.val ≤ modeListSize (out.val.take last_i.val) * m1.shape.val :=
                  Nat.mul_le_mul_right _ hpre_pos
                omega
              have hstep_le : m1.shape.val * m.shape.val ≤ modeListSize (self.modes.val.take (i.val + 1)) := by
                rw [htake_s, modeListSize_append]
                exact Nat.mul_le_mul_right m.shape.val hm1_le
              have hall_le := modeListSize_take_le self.modes.val (i.val + 1) hok_all
              omega
            · exact Or.inl hok_all
          | some new_sh =>
            have hnew_sh := u64_checked_mul_some hmul_sh
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨m4, back, hm4, hback⟩
            have hm14 : m4 = m1 := hm4.trans hm1.symm
            rw [hm14]
            set merged : layout.Mode := { shape := new_sh, stride := m1.stride }
            have hout2 : (back merged).val = out.val.take last_i.val ++ [merged] := by
              rw [hback, alloc.vec.Vec.set_val_eq]
              apply List.ext_getElem
              · simp [List.length_take]; omega
              · intro j hj1 hj2
                rw [List.getElem_set]
                have hlen_take : (out.val.take last_i.val).length = last_i.val :=
                  List.length_take_of_le (by omega)
                by_cases hjeq : last_i.val = j
                · rw [if_pos' hjeq, List.getElem_append_right (by omega)]
                  simp [hjeq]
                · rw [if_neg' hjeq]
                  have hjlt : j < (out.val.take last_i.val).length := by
                    rw [List.length_set] at hj1; omega
                  rw [List.getElem_append_left hjlt, List.getElem_take]
            have hmerged_ok : ModeOk merged := by
              unfold ModeOk; change 0 < new_sh.val; rw [hnew_sh]; exact Nat.mul_pos hm1_ok hmpos
            refine ⟨by rw [hout2, List.length_append, List.length_take]; simp; omega,
              fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
              fun _ => ⟨fun x hx => ?_, ?_, ?_, fun idx => ?_, fun _ hlast => ?_⟩⟩
            · rw [hout2, List.mem_append, List.mem_singleton] at hx
              rcases hx with hx' | rfl
              · exact hout_ok x (List.mem_of_mem_take hx')
              · exact hmerged_ok
            · rw [htake_s, modeListSize_append, ← hsz, hout2, modeListSize_append]
              conv_rhs => rw [hsplit_out]
              rw [modeListSize_append]
              change modeListSize (out.val.take last_i.val) * new_sh.val = _
              rw [hnew_sh, Nat.mul_assoc]
            · rw [htake_s, modeListSpanSum_append, ← hsp, hout2, modeListSpanSum_append]
              conv_rhs => rw [hsplit_out]
              rw [modeListSpanSum_append]
              change modeListSpanSum (out.val.take last_i.val) + (new_sh.val - 1) * m1.stride.val = _
              rw [hnew_sh, hm_stride_eq]
              have h1 : m1.shape.val = (m1.shape.val - 1) + 1 := by unfold ModeOk at hm1_ok; omega
              have h2 : m.shape.val = (m.shape.val - 1) + 1 := by omega
              have h3 : m1.shape.val * m.shape.val - 1 =
                  (m1.shape.val - 1) + (m.shape.val - 1) * m1.shape.val := by
                have hmul1 : m1.shape.val * m.shape.val =
                    (m1.shape.val - 1) + (m.shape.val - 1) * m1.shape.val + 1 := by
                  calc m1.shape.val * m.shape.val
                    _ = m1.shape.val * ((m.shape.val - 1) + 1) := by rw [← h2]
                    _ = m1.shape.val + (m.shape.val - 1) * m1.shape.val := by ring
                    _ = (m1.shape.val - 1) + (m.shape.val - 1) * m1.shape.val + 1 := by omega
                omega
              rw [h3]
              ring
            · rw [htake_s, crd2idxMod_append, ← hcrd idx, ← hsz, hout2, crd2idxMod_append]
              conv_rhs => rw [hsplit_out]
              rw [crd2idxMod_append, modeListSize_append]
              change crd2idxMod (out.val.take last_i.val) idx +
                ((idx / modeListSize (out.val.take last_i.val)) % new_sh.val) * m1.stride.val = _
              rw [hnew_sh, hm_stride_eq, ← Nat.div_div_eq_div_mul,
                div_mod_mul_identity (idx / modeListSize (out.val.take last_i.val))
                  m1.shape.val m.shape.val hm1_ok hmpos]
              ring
            · have hfull : self.modes.val = self.modes.val.take i.val ++ [m] := by
                have : self.modes.val.take (i.val + 1) = self.modes.val := List.take_of_length_le (by omega)
                exact this.symm.trans htake_s
              refine ⟨by rw [hout2, List.length_append]; simp, fun idx => ?_⟩
              rw [hout2, List.length_append, List.length_singleton, crd2idxPrefix_append_last]
              conv_rhs =>
                rw [hfull, List.length_append, List.length_singleton, crd2idxPrefix_append_last,
                  ← hcrd idx, ← hsz, hsplit_out, crd2idxMod_append, modeListSize_append,
                  ← Nat.div_div_eq_div_mul, hm_stride_eq]
              change crd2idxMod (out.val.take last_i.val) idx +
                (idx / modeListSize (out.val.take last_i.val)) * m1.stride.val = _
              set q := idx / modeListSize (out.val.take last_i.val)
              have hdiv := Nat.div_add_mod q m1.shape.val
              calc crd2idxMod (out.val.take last_i.val) idx + q * m1.stride.val
                _ = crd2idxMod (out.val.take last_i.val) idx +
                    (m1.shape.val * (q / m1.shape.val) + q % m1.shape.val) * m1.stride.val := by rw [hdiv]
                _ = crd2idxMod (out.val.take last_i.val) idx +
                    q % m1.shape.val * m1.stride.val + q / m1.shape.val * (m1.shape.val * m1.stride.val) := by ring
        apply WP.spec_bind (Pₘ := fun (p : alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
          p.1.val.length ≤ i.val + 1 ∧
          (p.2 = some layout.LayoutError.ZeroExtent → ¬FlatLayoutOk self) ∧
          (p.2 = some layout.LayoutError.Overflow → ¬FlatLayoutOk self ∨ U64.max < modeListSize self.modes.val) ∧
          (∀ e, p.2 = some e → e = layout.LayoutError.ZeroExtent ∨ e = layout.LayoutError.Overflow) ∧
          (p.2 = none →
            (∀ x ∈ p.1.val, ModeOk x) ∧
            modeListSize p.1.val = modeListSize (self.modes.val.take (i.val + 1)) ∧
            modeListSpanSum p.1.val = modeListSpanSum (self.modes.val.take (i.val + 1)) ∧
            (∀ idx, crd2idxMod p.1.val idx = crd2idxMod (self.modes.val.take (i.val + 1)) idx) ∧
            (open_ = true → i.val + 1 = self.modes.length →
              0 < p.1.val.length ∧
              ∀ idx, crd2idxPrefix p.1.val idx p.1.val.length =
                crd2idxPrefix self.modes.val idx self.modes.val.length)))
        · by_cases hmgt1 : m.shape > 1#u64
          · simp only [hmgt1, ite_true]
            exact hstep_post
          · have hm1 : m.shape.val = 1 := by scalar_tac
            simp only [hmgt1, ite_false]
            cases open_ with
            | false =>
              simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              refine ⟨by omega, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
                fun _ => ⟨hout_ok, ?_, ?_, fun idx => ?_, fun h => (nomatch h)⟩⟩
              · rw [htake_s, modeListSize_append, hm1, Nat.mul_one, hsz]
              · rw [htake_s, modeListSpanSum_append, hm1]; simpa using hsp
              · rw [htake_s, crd2idxMod_append, hm1, Nat.mod_one, Nat.zero_mul, Nat.add_zero]
                exact hcrd idx
            | true =>
              simp only [↓reduceIte]
              apply WP.spec_bind (UScalar.add_spec (by scalar_tac))
              intro ip1 hip1
              by_cases hlast : ip1 = alloc.vec.Vec.len self.modes
              · simp only [hlast, ↓reduceIte]
                exact WP.spec_mono hstep_post (fun _ hp => by simpa using hp)
              · have hne_last : i.val + 1 ≠ self.modes.length := by
                  intro heq
                  apply hlast
                  apply UScalar.eq_of_val_eq
                  rw [hip1, alloc.vec.Vec.len_val]; exact heq
                simp only [hlast, ↓reduceIte, WP.spec_ok]
                refine ⟨by omega, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
                  fun _ => ⟨hout_ok, ?_, ?_, fun idx => ?_, fun _ hbad => absurd hbad hne_last⟩⟩
                · rw [htake_s, modeListSize_append, hm1, Nat.mul_one, hsz]
                · rw [htake_s, modeListSpanSum_append, hm1]; simpa using hsp
                · rw [htake_s, crd2idxMod_append, hm1, Nat.mod_one, Nat.zero_mul, Nat.add_zero]
                  exact hcrd idx
        · rintro ⟨out1, err1⟩ ⟨hl1, hz1, ho1, hke1, hg1⟩
          dsimp only at hl1 hz1 ho1 hke1 hg1
          step as ⟨i1, hi1⟩
          refine ⟨by omega, by omega, hz1, ho1, hke1, fun hn => ?_, ?_⟩
          · obtain ⟨ho1', hs1', hsp1', hc1', hopen1'⟩ := hg1 hn
            refine ⟨fun j hj => ?_, ho1', by rw [hi1]; exact hs1', by rw [hi1]; exact hsp1',
              fun idx => by rw [hi1]; exact hc1' idx,
              fun hop hieq _ => hopen1' hop (by omega)⟩
            rcases Nat.lt_or_ge j i.val with h | h
            · exact hok j h
            · rw [show j = i.val by omega, hmv]; exact hmpos
          · cases err1 <;> simp <;> omega
    · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity], fun h => (nomatch h),
        fun h => (nomatch h), fun _ h => (nomatch h), fun _ =>
        ⟨fun j hj => absurd hj (Nat.not_lt_zero _),
          fun _ h => by simp [alloc.vec.Vec.with_capacity] at h,
          by simp [alloc.vec.Vec.with_capacity, modeListSize],
          by simp [alloc.vec.Vec.with_capacity, modeListSpanSum],
          fun _ => by simp [alloc.vec.Vec.with_capacity, crd2idxMod],
          fun _ h0 hpos => by change 0 = self.modes.val.length at h0; omega⟩⟩
  · rintro ⟨out1, err⟩ ⟨hz_p, ho_p, hkind_p, hgood_p⟩
    rcases err with _ | e
    · obtain ⟨hlen_out, hok, hout_ok, hsz, hsp, hcrd, hopen⟩ := hgood_p rfl
      dsimp only at hlen_out hok hout_ok hsz hsp hcrd hopen
      have hself_j : ∀ j < self.modes.val.length, ModeOk (self.modes.val[j]!) := fun j hj =>
        hok _ (by rw [getElem!_pos self.modes.val j hj]; exact List.getElem_mem hj)
      step with alloc.vec.Vec.is_empty.spec as ⟨emp, hemp⟩
      by_cases he : emp = true
      · have hnil : out1.val = [] := by simpa [he] using hemp
        simp only [he, ↓reduceIte]
        have hroom : out1.val.length < Usize.max := by rw [hnil]; scalar_tac
        step with alloc.vec.Vec.push_spec as ⟨out2, hout2⟩
        have hout2v : out2.val = [{ shape := 1#u64, stride := 0#u64 }] := by
          rw [hout2, hnil]; rfl
        have hok2 : FlatLayoutOk { modes := out2 } := by
          intro m hm; rw [hout2v, List.mem_singleton] at hm; subst hm; unfold ModeOk; decide
        have hsz2 : modeListSize out2.val = modeListSize self.modes.val := by
          rw [← hsz, hnil, hout2v]; rfl
        have hcos2 : modeListCosize out2.val = modeListCosize self.modes.val := by
          unfold modeListCosize; rw [← hsp, hnil, hout2v]; rfl
        refine ⟨hok, hok2, by show 0 < out2.val.length; rw [hout2v]; simp,
          by show out2.val.length ≤ max 1 self.modes.val.length; rw [hout2v]; simp,
          hsz2, hcos2,
          fun idx hidx => ?_, fun hop idx => ?_⟩
        · rw [← crd2idxMod_eq_crd2idx self.modes.val idx hself_j hidx, ← hcrd idx, hnil]
          have hsz1 : modeListSize self.modes.val = 1 := by rw [← hsz, hnil]; rfl
          have hi0 : idx = 0 := by omega
          have hlen1 : out2.length = 1 := by show out2.val.length = 1; rw [hout2v]; rfl
          rw [hi0, hlen1, hout2v]
          decide
        · have hself_nil : self.modes.val.length = 0 := by
            by_contra hpos
            have h1 := (hopen hop (by omega)).1
            rw [hnil] at h1; simp at h1
          have hlen1 : out2.length = 1 := by show out2.val.length = 1; rw [hout2v]; rfl
          rw [hlen1, hout2v, show self.modes.length = 0 from hself_nil]
          simp [crd2idxPrefix]
      · have hpos : 0 < out1.val.length :=
          List.length_pos_of_ne_nil (fun h0 => he (by simpa [h0] using hemp))
        simp only [he, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        have hout_j : ∀ j < out1.val.length, ModeOk (out1.val[j]!) := fun j hj =>
          hout_ok _ (by rw [getElem!_pos out1.val j hj]; exact List.getElem_mem hj)
        refine ⟨hok, hout_ok, hpos,
          by show out1.val.length ≤ max 1 self.modes.val.length; omega,
          hsz, by unfold modeListCosize; rw [hsp],
          fun idx hidx => ?_, fun hop idx => ?_⟩
        · rw [← crd2idxMod_eq_crd2idx out1.val idx hout_j (by rwa [hsz]),
            ← crd2idxMod_eq_crd2idx self.modes.val idx hself_j hidx, hcrd idx]
        · have hself_pos : 0 < self.modes.val.length := by omega
          exact (hopen hop hself_pos).2 idx
    · rcases hkind_p e rfl with rfl | rfl
      · simpa [WP.spec_ok] using hz_p rfl
      · simpa [WP.spec_ok] using ho_p rfl

/-- `coalesce` errors only with `ZeroExtent` (`¬FlatLayoutOk`) or `Overflow` (`size > u64::MAX`),
and on `Ok` preserves validity (`FlatLayoutOk`), exact `size`, exact `cosize`, and exact `crd2idx`
for every in-bounds flat index `idx < size`. -/
theorem flat_layout_coalesce_spec (self : layout.FlatLayout) :
    layout.FlatLayout.coalesce self ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk self
      | .Err .Overflow => ¬FlatLayoutOk self ∨ U64.max < modeListSize self.modes.val
      | .Err _ => False
      | .Ok l =>
          FlatLayoutOk self ∧ FlatLayoutOk l ∧ 0 < l.modes.length ∧
            l.modes.length ≤ max 1 self.modes.length ∧
            modeListSize l.modes.val = modeListSize self.modes.val ∧
            modeListCosize l.modes.val = modeListCosize self.modes.val ∧
            ∀ idx < modeListSize self.modes.val,
              crd2idxPrefix l.modes.val idx l.modes.length =
                crd2idxPrefix self.modes.val idx self.modes.length ⦄ := by
  unfold layout.FlatLayout.coalesce
  apply WP.spec_mono (flat_layout_coalesced_spec self false)
  rintro r hr
  cases r with
  | Err e => cases e <;> exact hr
  | Ok l =>
    obtain ⟨h1, h2, h3, hlen, h4, h5, h6, _⟩ := hr
    exact ⟨h1, h2, h3, hlen, h4, h5, h6⟩

/-! ## `complement` exact disjoint-tiling bijection and error characterization -/

private theorem complementExtent_eq_one_of_posModeSize_eq_one (ms : List layout.Mode)
    (hgt1 : ∀ m ∈ ms, 1 < m.shape.val) (hpos1 : posModeSize ms = 1) :
    complementExtent ms = 1 := by
  induction ms using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    rw [posModeSize_append] at hpos1
    have hxs_gt1 : ∀ m ∈ xs, 1 < m.shape.val := fun m hm => hgt1 m (List.mem_append_left _ hm)
    have hx_gt1 : 1 < x.shape.val := hgt1 x (List.mem_append_right _ (List.mem_singleton_self _))
    by_cases hxs : 0 < x.stride.val
    · simp only [hxs, ↓reduceIte] at hpos1
      have hxs_pos : 0 < posModeSize xs := by
        rw [← modeListSize_posModes]
        exact modeListSize_pos_of_ok _ (fun m hm => by
          have := hxs_gt1 m (mem_posModes.mp hm).1; unfold ModeOk; omega)
      have : 2 ≤ posModeSize xs * x.shape.val := by nlinarith
      omega
    · simp only [hxs, ↓reduceIte, Nat.mul_one] at hpos1
      rw [complementExtent_append, if_neg' hxs]
      exact ih hxs_gt1 hpos1

/-- `complement(self, cotarget)` characterizes every error variant, and on acceptance produces a
valid non-empty complement `c` such that:
- `DisjointTiling (posModes self.modes) c.modes (posModeSize self * size c)` — `(i, j) ↦ crd2idx(posModes self, i) + crd2idx(c, j)` is a bijection `[0, posModeSize self) × [0, size c) ↔ [0, posModeSize self * size c)`.
- When every active mode of `self` has positive stride, the concatenated layout `self ++ c` is a
  bijection `[0, size(self) * size(c)) ↔ [0, size(self) * size(c))`.
- `spanSum(self) + spanSum(c) + 1 = posModeSize(self) * size(c) ≥ cotarget`. -/
theorem flat_layout_complement_spec (self : layout.FlatLayout) (cotarget : U64)
    (hroom : self.modes.length < Usize.max) :
    layout.FlatLayout.complement self cotarget ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk self
      | .Err .InvalidComplement =>
          cotarget.val = 0 ∨
            (0 < cotarget.val ∧ FlatLayoutOk self ∧
              ∃ act : List layout.Mode,
                act.Perm (self.modes.val.filter (fun m => decide (1 < m.shape.val))) ∧
                SortedByStride act ∧
                ∃ k < act.length, ComplementPrefixOk act k ∧
                  0 < (act[k]!).stride.val ∧
                  ¬(complementExtent (act.take k) ∣ (act[k]!).stride.val))
      | .Err .Overflow =>
          0 < cotarget.val ∧ FlatLayoutOk self ∧
            ∃ act : List layout.Mode,
              act.Perm (self.modes.val.filter (fun m => decide (1 < m.shape.val))) ∧
              SortedByStride act ∧
              ∃ k < act.length, ComplementPrefixOk act k ∧
                0 < (act[k]!).stride.val ∧
                complementExtent (act.take k) ∣ (act[k]!).stride.val ∧
                U64.max < (act[k]!).stride.val * (act[k]!).shape.val
      | .Err _ => False
      | .Ok c =>
          0 < cotarget.val ∧ FlatLayoutOk self ∧ FlatLayoutOk c ∧ 0 < c.modes.length ∧
            c.modes.length ≤ self.modes.length + 1 ∧
            modeListSpanSum self.modes.val + modeListSpanSum c.modes.val + 1 =
              posModeSize self.modes.val * modeListSize c.modes.val ∧
            cotarget.val ≤ posModeSize self.modes.val * modeListSize c.modes.val ∧
            DisjointTiling (posModes self.modes.val) c.modes.val
              (posModeSize self.modes.val * modeListSize c.modes.val) ∧
            ((∀ m ∈ self.modes.val, 1 < m.shape.val → 0 < m.stride.val) →
              HasContiguousStride (self.modes.val ++ c.modes.val) 1) ⦄ := by
  unfold layout.FlatLayout.complement
  by_cases hct0 : cotarget = 0#u64
  · simp only [hct0, ↓reduceIte, WP.spec_ok]
    exact Or.inl rfl
  have hct_pos : 0 < cotarget.val := by scalar_tac
  simp only [hct0, ↓reduceIte]
  apply WP.spec_bind (ordered_modes_spec self)
  intro r hr
  cases r with
  | Err e =>
    obtain ⟨rfl, hbad⟩ := hr
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact hbad
  | Ok act =>
    obtain ⟨hok, hact_le, hgt1, hperm_act, hsort, _, hsp, hpos_sz, _, heqv_pos⟩ := hr
    have hact_room : act.length < Usize.max := by show act.val.length < Usize.max; omega
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step as ⟨cap, _⟩
    apply WP.spec_bind (Pₘ := fun (t : alloc.vec.Vec layout.Mode × U64 × Option layout.LayoutError) =>
      (t.2.2 = some layout.LayoutError.InvalidComplement →
        ∃ k < act.val.length, ComplementPrefixOk act.val k ∧
          0 < (act.val[k]!).stride.val ∧
          ¬(complementExtent (act.val.take k) ∣ (act.val[k]!).stride.val)) ∧
      (t.2.2 = some layout.LayoutError.Overflow →
        ∃ k < act.val.length, ComplementPrefixOk act.val k ∧
          0 < (act.val[k]!).stride.val ∧
          complementExtent (act.val.take k) ∣ (act.val[k]!).stride.val ∧
          U64.max < (act.val[k]!).stride.val * (act.val[k]!).shape.val) ∧
      (∀ e, t.2.2 = some e →
        e = layout.LayoutError.InvalidComplement ∨ e = layout.LayoutError.Overflow) ∧
      (t.2.2 = none →
        t.1.val.length ≤ act.length ∧
        0 < t.2.1.val ∧
        t.2.1.val = complementExtent act.val ∧
        (∀ m ∈ t.1.val, ModeOk m) ∧
        posModeSize act.val * modeListSize t.1.val = t.2.1.val ∧
        modeListSpanSum act.val + modeListSpanSum t.1.val + 1 = t.2.1.val ∧
        DisjointTiling (posModes act.val) t.1.val t.2.1.val))
    · unfold layout.FlatLayout.complement_loop
      apply loop.spec_decr_nat
        (fun (st : alloc.vec.Vec layout.Mode × U64 × Std.Usize × Option layout.LayoutError) =>
          act.length - st.2.2.1.val)
        (fun st => st.2.2.1.val ≤ act.length ∧ st.1.val.length ≤ st.2.2.1.val ∧
          (st.2.2.2 = some layout.LayoutError.InvalidComplement →
            ∃ k < act.val.length, ComplementPrefixOk act.val k ∧
              0 < (act.val[k]!).stride.val ∧
              ¬(complementExtent (act.val.take k) ∣ (act.val[k]!).stride.val)) ∧
          (st.2.2.2 = some layout.LayoutError.Overflow →
            ∃ k < act.val.length, ComplementPrefixOk act.val k ∧
              0 < (act.val[k]!).stride.val ∧
              complementExtent (act.val.take k) ∣ (act.val[k]!).stride.val ∧
              U64.max < (act.val[k]!).stride.val * (act.val[k]!).shape.val) ∧
          (∀ e, st.2.2.2 = some e →
            e = layout.LayoutError.InvalidComplement ∨ e = layout.LayoutError.Overflow) ∧
          (st.2.2.2 = none →
            ComplementPrefixOk act.val st.2.2.1.val ∧
            0 < st.2.1.val ∧
            st.2.1.val = complementExtent (act.val.take st.2.2.1.val) ∧
            (∀ m ∈ st.1.val, ModeOk m) ∧
            posModeSize (act.val.take st.2.2.1.val) * modeListSize st.1.val = st.2.1.val ∧
            modeListSpanSum (act.val.take st.2.2.1.val) + modeListSpanSum st.1.val + 1 = st.2.1.val ∧
            DisjointTiling (posModes (act.val.take st.2.2.1.val)) st.1.val st.2.1.val))
      · rintro ⟨comp, cur, k, err⟩ ⟨hk, hclen, he_inc, he_ovf, hkind, hinv⟩
        dsimp only at hk hclen he_inc he_ovf hkind hinv ⊢
        unfold layout.FlatLayout.complement_loop.body
        by_cases hlt : k.val < act.length
        swap
        · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          dsimp only
          refine ⟨he_inc, he_ovf, hkind, fun herr => ?_⟩
          have hactl : act.length = act.val.length := rfl
          have htake : act.val.take k.val = act.val := List.take_of_length_le (by omega)
          obtain ⟨_, hcur, hcext, hcok, hprod, hsum, htile⟩ := hinv herr
          exact ⟨by omega, hcur, by rwa [htake] at hcext, hcok, by rwa [htake] at hprod,
            by rwa [htake] at hsum, by rwa [htake] at htile⟩
        rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        cases err with
        | some e =>
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
            WP.spec_ok]
          exact ⟨he_inc, he_ovf, hkind, fun h => (nomatch h)⟩
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          obtain ⟨hpre, hcur, hcext, hcok, hprod, hsum, htile⟩ := hinv rfl
          step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
          have hmv : act.val[k.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
          have hm_in_act : m ∈ act.val := by
            rw [← hmv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega)
          have hmgt1 : 1 < m.shape.val := hgt1 m hm_in_act
          have htake_s : act.val.take (k.val + 1) = act.val.take k.val ++ [m] := by
            rw [List.take_succ_eq_append_getElem (by omega), ← hmv, getElem!_pos _ _ (by omega)]
          have hpos_take_ok : ∀ x ∈ posModes (act.val.take k.val), ModeOk x := fun x hx => by
            have hx' := List.mem_of_mem_take (mem_posModes.mp hx).1
            have := hgt1 x hx'; unfold ModeOk; omega
          apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec layout.Mode × U64 × Option layout.LayoutError) =>
            st.1.val.length ≤ k.val + 1 ∧
            (st.2.2 = some layout.LayoutError.InvalidComplement →
              ∃ j < act.val.length, ComplementPrefixOk act.val j ∧
                0 < (act.val[j]!).stride.val ∧
                ¬(complementExtent (act.val.take j) ∣ (act.val[j]!).stride.val)) ∧
            (st.2.2 = some layout.LayoutError.Overflow →
              ∃ j < act.val.length, ComplementPrefixOk act.val j ∧
                0 < (act.val[j]!).stride.val ∧
                complementExtent (act.val.take j) ∣ (act.val[j]!).stride.val ∧
                U64.max < (act.val[j]!).stride.val * (act.val[j]!).shape.val) ∧
            (∀ e, st.2.2 = some e →
              e = layout.LayoutError.InvalidComplement ∨ e = layout.LayoutError.Overflow) ∧
            (st.2.2 = none →
              ComplementPrefixOk act.val (k.val + 1) ∧
              0 < st.2.1.val ∧
              st.2.1.val = complementExtent (act.val.take (k.val + 1)) ∧
              (∀ x ∈ st.1.val, ModeOk x) ∧
              posModeSize (act.val.take (k.val + 1)) * modeListSize st.1.val = st.2.1.val ∧
              modeListSpanSum (act.val.take (k.val + 1)) + modeListSpanSum st.1.val + 1 = st.2.1.val ∧
              DisjointTiling (posModes (act.val.take (k.val + 1))) st.1.val st.2.1.val))
          · by_cases hmst : m.stride > 0#u64
            swap
            · have hmst0 : m.stride.val = 0 := by scalar_tac
              simp only [hmst, ↓reduceIte, WP.spec_ok]
              refine ⟨by omega, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
                fun _ => ⟨?_, hcur, ?_, hcok, ?_, ?_, ?_⟩⟩
              · intro j hj hjs
                rcases Nat.lt_or_ge j k.val with hjlt | hjge
                · exact hpre j hjlt hjs
                · have hjeq : j = k.val := by omega
                  subst hjeq; rw [hmv] at hjs; omega
              · rw [complementExtent_take_succ act.val (by omega), hmv, hmst0]
                simpa using hcext
              · rw [posModeSize_take_succ act.val (by omega), hmv, hmst0]
                simpa using hprod
              · rw [modeListSpanSum_take_succ act.val (by omega), hmv, hmst0]
                simpa using hsum
              · rw [htake_s, posModes_append, hmst0]
                simpa using htile
            have hmst_pos : 0 < m.stride.val := by scalar_tac
            simp only [hmst, ↓reduceIte]
            apply WP.spec_bind (core.num.U64.is_multiple_of.spec m.stride cur)
            intro bmul hbmul
            by_cases hbm : bmul = true
            swap
            · rw [if_neg' hbm, WP.spec_ok]
              dsimp only
              refine ⟨by omega, fun _ => ⟨k.val, by omega, hpre, by rwa [hmv], ?_⟩, fun h => (nomatch h),
                fun e he => Or.inl (Option.some.inj he).symm, fun h => (nomatch h)⟩
              rw [hmv, ← hcext]
              intro hdvd
              have hmod0 : m.stride.val % cur.val = 0 := Nat.mod_eq_zero_of_dvd hdvd
              have htrue : bmul = true := hbmul.mpr hmod0
              exact hbm htrue
            have hmod0 : m.stride.val % cur.val = 0 := by
              have := (hbmul.mp hbm); omega
            have hdvd_k : complementExtent (act.val.take k.val) ∣ m.stride.val := by
              rw [← hcext]; exact Nat.dvd_of_mod_eq_zero hmod0
            rw [if_pos' hbm]
            have hcur_ne : cur.val ≠ 0 := by omega
            step as ⟨gap, hgap⟩
            have hgap_mul : cur.val * gap.val = m.stride.val := by
              rw [hgap]
              have h := Nat.div_add_mod m.stride.val cur.val
              omega
            have hgap_pos : 0 < gap.val := by
              by_contra h0
              have hg0 : gap.val = 0 := by omega
              rw [hg0, Nat.mul_zero] at hgap_mul
              omega
            apply WP.spec_bind (Pₘ := fun (comp2 : alloc.vec.Vec layout.Mode) =>
              comp2.val.length ≤ k.val + 1 ∧
              (∀ x ∈ comp2.val, ModeOk x) ∧
              posModeSize (act.val.take k.val) * modeListSize comp2.val = m.stride.val ∧
              modeListSpanSum (act.val.take k.val) + modeListSpanSum comp2.val + 1 = m.stride.val ∧
              DisjointTiling (posModes (act.val.take k.val)) comp2.val m.stride.val)
            · by_cases hgap1 : gap > 1#u64
              · simp only [hgap1, ↓reduceIte]
                have hpush_room : comp.val.length < Usize.max := by omega
                step with alloc.vec.Vec.push_spec as ⟨comp2, hcomp2⟩
                refine ⟨by rw [hcomp2, List.length_append]; simp; omega, fun x hx => ?_, ?_, ?_, ?_⟩
                · rw [hcomp2, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx' | rfl
                  · exact hcok x hx'
                  · exact hgap_pos
                · rw [hcomp2, modeListSize_append, ← Nat.mul_assoc, hprod, hgap_mul]
                · rw [hcomp2, modeListSpanSum_append]
                  change modeListSpanSum (act.val.take k.val) +
                    (modeListSpanSum comp.val + (gap.val - 1) * cur.val) + 1 = m.stride.val
                  have hg1 : gap.val = (gap.val - 1) + 1 := by omega
                  have : (gap.val - 1) * cur.val + cur.val = cur.val * gap.val := by
                    calc (gap.val - 1) * cur.val + cur.val
                      _ = cur.val * ((gap.val - 1) + 1) := by ring
                      _ = cur.val * gap.val := by rw [← hg1]
                  omega
                · rw [hcomp2, ← hgap_mul]
                  exact disjointTiling_append_right htile hcok hcur { shape := gap, stride := cur }
                    hgap_pos rfl
              · have hgap_eq1 : gap.val = 1 := by scalar_tac
                have hst_eq : m.stride.val = cur.val := by rw [← hgap_mul, hgap_eq1, Nat.mul_one]
                simp only [hgap1, ↓reduceIte, WP.spec_ok]
                exact ⟨by omega, hcok, by rwa [hst_eq], by rwa [hst_eq], by rwa [hst_eq]⟩
            · rintro comp2 ⟨hclen2, hcok2, hprod2, hsum2, htile2⟩
              simp only [lift, bind_ok]
              cases hmul : U64.checked_mul m.stride m.shape with
              | none =>
                simp only [bind_ok]
                change ok (comp2, cur, some layout.LayoutError.Overflow) ⦃ _ ⦄
                rw [WP.spec_ok]
                dsimp only
                exact ⟨by omega, fun h => (nomatch h),
                  fun _ => ⟨k.val, by omega, hpre, by rwa [hmv], by rwa [hmv],
                    by rw [hmv]; exact u64_checked_mul_none hmul⟩,
                  fun e he => Or.inr (Option.some.inj he).symm, fun h => (nomatch h)⟩
              | some next =>
                have hnext := u64_checked_mul_some hmul
                simp only [bind_ok]
                change ok (comp2, next, none) ⦃ _ ⦄
                rw [WP.spec_ok]
                dsimp only
                refine ⟨by omega, fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
                  fun _ => ⟨?_, ?_, ?_, hcok2, ?_, ?_, ?_⟩⟩
                · intro j hj hjs
                  rcases Nat.lt_or_ge j k.val with hjlt | hjge
                  · exact hpre j hjlt hjs
                  · have hjeq : j = k.val := by omega
                    subst hjeq; rw [hmv]
                    exact ⟨hdvd_k, by rw [← hnext]; exact u64_val_le_max next⟩
                · rw [hnext]; exact Nat.mul_pos hmst_pos (by omega)
                · rw [complementExtent_take_succ act.val (by omega), hmv, if_pos' hmst_pos, hnext]
                · rw [posModeSize_take_succ act.val (by omega), hmv, if_pos' hmst_pos]
                  calc posModeSize (act.val.take k.val) * m.shape.val * modeListSize comp2.val
                    _ = (posModeSize (act.val.take k.val) * modeListSize comp2.val) * m.shape.val := by ring
                    _ = m.stride.val * m.shape.val := by rw [hprod2]
                    _ = next.val := hnext.symm
                · rw [modeListSpanSum_take_succ act.val (by omega), hmv, hnext]
                  have hms1 : m.shape.val = (m.shape.val - 1) + 1 := by omega
                  have : (m.shape.val - 1) * m.stride.val + m.stride.val = m.stride.val * m.shape.val := by
                    calc (m.shape.val - 1) * m.stride.val + m.stride.val
                      _ = m.stride.val * ((m.shape.val - 1) + 1) := by ring
                      _ = m.stride.val * m.shape.val := by rw [← hms1]
                  omega
                · rw [htake_s, posModes_append, if_pos' hmst_pos, hnext]
                  exact disjointTiling_append_left htile2 hpos_take_ok hmst_pos m
                    (by unfold ModeOk; omega) rfl
          · rintro ⟨comp1, cur1, err1⟩ ⟨hlen1, hi1, ho1, hk1_err, hinv1⟩
            dsimp only at hlen1 hi1 ho1 hk1_err hinv1
            step as ⟨k1, hk1⟩
            exact ⟨by omega, by omega, hi1, ho1, hk1_err, by simpa [hk1] using hinv1, by omega⟩
      · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity],
          fun h => (nomatch h), fun h => (nomatch h), fun _ h => (nomatch h),
          fun _ =>
            ⟨fun _ hj => absurd hj (Nat.not_lt_zero _),
              by simp, by simp [complementExtent], fun _ h => by simp [alloc.vec.Vec.with_capacity] at h,
              by simp [posModeSize, modeListSize, alloc.vec.Vec.with_capacity],
              by simp [modeListSpanSum, alloc.vec.Vec.with_capacity],
              by simp [posModes, alloc.vec.Vec.with_capacity]; exact disjointTiling_nil⟩⟩
    · rintro ⟨comp1, cur, err⟩ ⟨he_inc, he_ovf, hkind, hloop⟩
      rcases err with _ | e
      · obtain ⟨hc1_le, hcur_pos, hcext, hc1_ok, hprod1, hsum1, htile1⟩ := hloop rfl
        dsimp only at hc1_le hcur_pos hcext hc1_ok hprod1 hsum1 htile1
        change comp1.val.length ≤ act.val.length at hc1_le
        change act.val.length ≤ self.modes.val.length at hact_le
        change act.val.length < Usize.max at hact_room
        apply WP.spec_bind (Pₘ := fun (comp2 : alloc.vec.Vec layout.Mode) =>
          comp2.val.length ≤ self.modes.val.length + 1 ∧
          (∀ m ∈ comp2.val, ModeOk m) ∧
          modeListSpanSum self.modes.val + modeListSpanSum comp2.val + 1 =
            posModeSize self.modes.val * modeListSize comp2.val ∧
          cotarget.val ≤ posModeSize self.modes.val * modeListSize comp2.val ∧
          DisjointTiling (posModes act.val) comp2.val
            (posModeSize self.modes.val * modeListSize comp2.val) ∧
          modeListSize comp2.val ≤ U64.max)
        · by_cases htail_need : cotarget > cur
          · have hct_gt : cur.val < cotarget.val := (UScalar.lt_equiv cur cotarget).mp htail_need
            simp only [htail_need, ↓reduceIte]
            have hcur_ne : cur.val ≠ 0 := by omega
            step as ⟨tail, htail⟩
            have htail_ge2 : 2 ≤ tail.val ∧ cotarget.val ≤ tail.val * cur.val := by
              rw [htail]
              have hdiv := Nat.div_add_mod (cotarget.val + cur.val - 1) cur.val
              have hrem : (cotarget.val + cur.val - 1) % cur.val < cur.val := Nat.mod_lt _ hcur_pos
              have h2 : 2 * cur.val ≤ cotarget.val + cur.val - 1 := by omega
              have hq2 : 2 ≤ (cotarget.val + cur.val - 1) / cur.val := by
                have := Nat.div_le_div_right (c := cur.val) h2
                rwa [Nat.mul_div_cancel 2 hcur_pos] at this
              have hcov : cotarget.val ≤ (cotarget.val + cur.val - 1) / cur.val * cur.val := by
                have : cur.val * ((cotarget.val + cur.val - 1) / cur.val) =
                    (cotarget.val + cur.val - 1) / cur.val * cur.val := Nat.mul_comm _ _
                omega
              exact ⟨hq2, hcov⟩
            have htail_gt1 : tail > 1#u64 := (UScalar.lt_equiv 1#u64 tail).mpr (by change 1 < tail.val; omega)
            simp only [htail_gt1, ↓reduceIte]
            have hpush_room : comp1.val.length < Usize.max := by omega
            step with alloc.vec.Vec.push_spec as ⟨comp2, hcomp2⟩
            refine ⟨by rw [hcomp2, List.length_append]; simp; omega, fun x hx => ?_, ?_, ?_, ?_, ?_⟩
            · rw [hcomp2, List.mem_append, List.mem_singleton] at hx
              rcases hx with hx' | rfl
              · exact hc1_ok x hx'
              · unfold ModeOk; change 0 < tail.val; omega
            · rw [hcomp2, modeListSpanSum_append, modeListSize_append, ← hsp, ← hpos_sz,
                ← Nat.mul_assoc, hprod1]
              change modeListSpanSum act.val + (modeListSpanSum comp1.val + (tail.val - 1) * cur.val) + 1 =
                cur.val * tail.val
              have ht1 : tail.val = (tail.val - 1) + 1 := by omega
              have : (tail.val - 1) * cur.val + cur.val = cur.val * tail.val := by
                calc (tail.val - 1) * cur.val + cur.val
                  _ = cur.val * ((tail.val - 1) + 1) := by ring
                  _ = cur.val * tail.val := by rw [← ht1]
              omega
            · rw [hcomp2, modeListSize_append, ← hpos_sz, ← Nat.mul_assoc, hprod1]
              change cotarget.val ≤ cur.val * tail.val
              rw [Nat.mul_comm]; exact htail_ge2.2
            · rw [hcomp2, modeListSize_append, ← hpos_sz, ← Nat.mul_assoc, hprod1]
              exact disjointTiling_append_right htile1 hc1_ok hcur_pos
                { shape := tail, stride := cur } (by unfold ModeOk; change 0 < tail.val; omega) rfl
            · rw [hcomp2, modeListSize_append]
              change modeListSize comp1.val * tail.val ≤ U64.max
              have hpos_act_pos : 0 < posModeSize act.val := by
                rw [← modeListSize_posModes]
                exact modeListSize_pos_of_ok _ (fun x hx => by
                  have := hgt1 x (mem_posModes.mp hx).1; unfold ModeOk; omega)
              have hct_le : cotarget.val ≤ U64.max := u64_val_le_max cotarget
              have hcur_le : cur.val ≤ U64.max := u64_val_le_max cur
              rcases Nat.lt_or_ge (posModeSize act.val) 2 with hP1 | hP2
              · have hP_eq1 : posModeSize act.val = 1 := by omega
                have hcur1 : cur.val = 1 := by
                  rw [hcext]; exact complementExtent_eq_one_of_posModeSize_eq_one act.val hgt1 hP_eq1
                have hc1_1 : modeListSize comp1.val = 1 := by
                  rw [hP_eq1, Nat.one_mul, hcur1] at hprod1; exact hprod1
                rw [hc1_1, Nat.one_mul]
                exact u64_val_le_max tail
              · have hmul_le : 2 * (modeListSize comp1.val * tail.val) ≤ tail.val * cur.val := by
                  calc 2 * (modeListSize comp1.val * tail.val)
                    _ ≤ posModeSize act.val * (modeListSize comp1.val * tail.val) :=
                        Nat.mul_le_mul_right _ hP2
                    _ = (posModeSize act.val * modeListSize comp1.val) * tail.val := by ring
                    _ = cur.val * tail.val := by rw [hprod1]
                    _ = tail.val * cur.val := Nat.mul_comm _ _
                have hdiv_le : tail.val * cur.val ≤ cotarget.val + cur.val - 1 := by
                  rw [htail]; exact Nat.div_mul_le_self _ _
                omega
          · have hct_le : cotarget.val ≤ cur.val := by
              have h := mt (UScalar.lt_equiv cur cotarget).mpr htail_need
              omega
            simp only [htail_need, ↓reduceIte, WP.spec_ok]
            rw [hsp] at hsum1; rw [hpos_sz] at hprod1
            refine ⟨by omega, hc1_ok, hsum1.trans hprod1.symm, by omega, by rwa [hprod1], ?_⟩
            have hpos_act_pos : 0 < posModeSize self.modes.val := by
              rw [← modeListSize_posModes]
              exact modeListSize_pos_of_ok _ (fun x hx => hok x (mem_posModes.mp hx).1)
            have hc1_le_cur : modeListSize comp1.val ≤ cur.val := by
              have : 1 * modeListSize comp1.val ≤ posModeSize self.modes.val * modeListSize comp1.val :=
                Nat.mul_le_mul_right _ hpos_act_pos
              omega
            have hcur_le : cur.val ≤ U64.max := u64_val_le_max cur
            omega
        · rintro comp2 ⟨hc2_le, hc2_ok, hsum2, hcov2, htile2, hc2_sz_le⟩
          step with alloc.vec.Vec.is_empty.spec as ⟨emp, hemp⟩
          apply WP.spec_bind (Pₘ := fun (comp3 : alloc.vec.Vec layout.Mode) =>
            comp3.val.length ≤ self.modes.val.length + 1 ∧
            (∀ m ∈ comp3.val, ModeOk m) ∧
            modeListSpanSum self.modes.val + modeListSpanSum comp3.val + 1 =
              posModeSize self.modes.val * modeListSize comp3.val ∧
            cotarget.val ≤ posModeSize self.modes.val * modeListSize comp3.val ∧
            DisjointTiling (posModes act.val) comp3.val
              (posModeSize self.modes.val * modeListSize comp3.val) ∧
            modeListSize comp3.val ≤ U64.max)
          · by_cases he : emp = true
            · have hnil : comp2.val = [] := by simpa [he] using hemp
              simp only [he, ↓reduceIte]
              have hroom3 : comp2.val.length < Usize.max := by rw [hnil]; show 0 < Usize.max; omega
              step with alloc.vec.Vec.push_spec as ⟨comp3, hcomp3⟩
              have hc3v : comp3.val = [{ shape := 1#u64, stride := 0#u64 }] := by rw [hcomp3, hnil]; rfl
              have hsz3 : modeListSize comp3.val = modeListSize comp2.val := by rw [hc3v, hnil]; rfl
              have hsp3 : modeListSpanSum comp3.val = modeListSpanSum comp2.val := by rw [hc3v, hnil]; rfl
              refine ⟨by rw [hc3v]; simp, fun x hx => ?_, by rw [hsz3, hsp3]; exact hsum2, by rw [hsz3]; exact hcov2,
                ?_, by rw [hsz3]; exact hc2_sz_le⟩
              · rw [hc3v, List.mem_singleton] at hx; subst hx; unfold ModeOk; decide
              · rw [hsz3]
                refine disjointTiling_congr_right htile2 hsz3 (fun j hj => ?_)
                rw [hc3v, hnil]
                simp [crd2idxMod, crd2idxModPrefix]
            · simp only [he, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hc2_le, hc2_ok, hsum2, hcov2, htile2, hc2_sz_le⟩
          · rintro comp3 ⟨hc3_le, hc3_ok, hsum3, hcov3, htile3, hc3_sz_le⟩
            apply WP.spec_mono (flat_layout_coalesce_spec { modes := comp3 })
            rintro r hr
            cases r with
            | Err e =>
              cases e with
              | ZeroExtent => exact absurd hc3_ok hr
              | Overflow =>
                exfalso
                rcases hr with hbad | hovf_c3
                · exact absurd hc3_ok hbad
                · dsimp only at hovf_c3; omega
              | CongruenceMismatch => exact hr
              | IndivisibleCompose => exact hr
              | InvalidComplement => exact False.elim hr
              | OutOfBounds => exact hr
            | Ok c =>
              obtain ⟨_, hc_ok, hc_pos, hc_le, hc_sz, hc_cos, hc_crd⟩ := hr
              dsimp only at hc_le hc_sz hc_cos hc_crd
              have hc_sp : modeListSpanSum c.modes.val = modeListSpanSum comp3.val := by
                unfold modeListCosize at hc_cos; omega
              have hc_j : ∀ j < c.modes.val.length, ModeOk (c.modes.val[j]!) := fun j hj =>
                hc_ok _ (by rw [getElem!_pos c.modes.val j hj]; exact List.getElem_mem hj)
              have hc3_j : ∀ j < comp3.val.length, ModeOk (comp3.val[j]!) := fun j hj =>
                hc3_ok _ (by rw [getElem!_pos comp3.val j hj]; exact List.getElem_mem hj)
              have htile_c : DisjointTiling (posModes self.modes.val) c.modes.val
                  (posModeSize self.modes.val * modeListSize c.modes.val) := by
                have h1 : DisjointTiling (posModes act.val) c.modes.val
                    (posModeSize self.modes.val * modeListSize c.modes.val) := by
                  rw [hc_sz]
                  refine disjointTiling_congr_right htile3 hc_sz (fun j hj => ?_)
                  rw [crd2idxMod_eq_crd2idx c.modes.val j hc_j (by rwa [hc_sz]),
                    crd2idxMod_eq_crd2idx comp3.val j hc3_j hj]
                  exact hc_crd j hj
                have hsz_pm : modeListSize (posModes self.modes.val) = modeListSize (posModes act.val) := by
                  rw [modeListSize_posModes, modeListSize_posModes, hpos_sz]
                exact disjointTiling_congr_left h1 heqv_pos hsz_pm
              refine ⟨hct_pos, hok, hc_ok, hc_pos,
                by change c.modes.val.length ≤ max 1 comp3.val.length at hc_le
                   show c.modes.val.length ≤ self.modes.val.length + 1
                   omega,
                ?_, ?_, htile_c, fun hall_pos => ?_⟩
              · rw [hc_sp, hc_sz]; exact hsum3
              · rw [hc_sz]; exact hcov3
              · have heqv_self : ModeEquiv self.modes.val (posModes self.modes.val) :=
                  modeEquiv_posModes_of_pos_strides self.modes.val hok hall_pos
                have hsz_self_pm : modeListSize self.modes.val = modeListSize (posModes self.modes.val) := by
                  have h1 : ∀ ms : List layout.Mode, (∀ m ∈ ms, ModeOk m) →
                      (∀ m ∈ ms, 1 < m.shape.val → 0 < m.stride.val) →
                      modeListSize ms = posModeSize ms := by
                    intro ms
                    induction ms with
                    | nil => intro _ _; rfl
                    | cons x xs ih =>
                      intro hokx hpx
                      rw [modeListSize_cons, posModeSize_cons,
                        ih (fun y hy => hokx y (List.mem_cons_of_mem x hy))
                           (fun y hy => hpx y (List.mem_cons_of_mem x hy))]
                      by_cases hxs : 0 < x.stride.val
                      · simp [hxs]
                      · have hxok := hokx x (List.mem_cons_self ..)
                        have hxp := hpx x (List.mem_cons_self ..)
                        have hx1 : x.shape.val = 1 := by unfold ModeOk at hxok; omega
                        simp [hxs, hx1]
                  rw [modeListSize_posModes]
                  exact h1 self.modes.val hok hall_pos
                have htile_self := disjointTiling_congr_left htile_c heqv_self hsz_self_pm
                exact disjointTiling_concat_bijection htile_self hok hc_ok
      · rcases hkind e rfl with rfl | rfl
        · have hinc : cotarget.val = 0 ∨
              (0 < cotarget.val ∧ FlatLayoutOk self ∧
                ∃ a : List layout.Mode,
                  a.Perm (self.modes.val.filter (fun m => decide (1 < m.shape.val))) ∧
                  SortedByStride a ∧
                  ∃ k < a.length, ComplementPrefixOk a k ∧
                    0 < (a[k]!).stride.val ∧
                    ¬(complementExtent (a.take k) ∣ (a[k]!).stride.val)) :=
            Or.inr ⟨hct_pos, hok, act.val, hperm_act, hsort, he_inc rfl⟩
          simpa [WP.spec_ok] using hinc
        · have hovf : 0 < cotarget.val ∧ FlatLayoutOk self ∧
              ∃ a : List layout.Mode,
                a.Perm (self.modes.val.filter (fun m => decide (1 < m.shape.val))) ∧
                SortedByStride a ∧
                ∃ k < a.length, ComplementPrefixOk a k ∧
                  0 < (a[k]!).stride.val ∧
                  complementExtent (a.take k) ∣ (a[k]!).stride.val ∧
                  U64.max < (a[k]!).stride.val * (a[k]!).shape.val :=
            ⟨hct_pos, hok, act.val, hperm_act, hsort, he_ovf rfl⟩
          simpa [WP.spec_ok] using hovf

end Rime.Cute
