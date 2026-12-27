import Rime.Cute.Layout

/-!
# Algebraic CuTe layout laws (`rime_cute::layout`)

Unbounded Lean 4 proofs over `FlatLayout`'s algebraic transformations and structural predicates:
- `flat_layout_coalesce_spec`: `coalesce` preserves validity (`FlatLayoutOk`), exact `size`,
  exact `cosize`, and exact `crd2idx` for every in-bounds flat index `idx < size`.
- `flat_layout_contiguous_stride_spec`: a layout accepted as contiguous with stride `s > 0`
  satisfies `spanSum = s * (size - 1)` and its `crd2idx` map is an exact bijection from
  `[0, size)` onto `{0, s, 2s, ..., (size - 1) * s}`.
- `flat_layout_is_contiguous_spec` and `flat_layout_is_bijective_spec`: `Ok true` proves
  `cosize = size` and that `crd2idx` is a bijection `[0, size) ↔ [0, size)`.
- `flat_layout_complement_spec`: `complement(self, cotarget)` rejects `cotarget = 0` and on
  acceptance produces a valid non-empty layout whose disjoint tiling product with `self`'s
  positive-stride modes satisfies `spanSum(self) + spanSum(comp) + 1 = posModeSize(self) * size(comp)`
  and covers every offset up to `cotarget`.
-/

open Aeneas Aeneas.Std Result rime_cute Rime.Canon

namespace Rime.Cute

/-! ## Modular `crd2idx` and positive-stride extent helpers -/

/-- Product of shapes of positive-stride modes (those contributing to the covered co-domain). -/
def posModeSize (ms : List layout.Mode) : ℕ :=
  ms.foldl (fun acc m => if 0 < m.stride.val then acc * m.shape.val else acc) 1

/-- Exact modular `crd2idx` sum over all modes (coincides with `crd2idxPrefix` for `idx < size`). -/
def crd2idxModPrefix (ms : List layout.Mode) (idx : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 =>
      let rem := idx / modeListSize (ms.take n)
      crd2idxModPrefix ms idx n + (rem % (ms[n]!).shape.val) * (ms[n]!).stride.val

def crd2idxMod (ms : List layout.Mode) (idx : ℕ) : ℕ :=
  crd2idxModPrefix ms idx ms.length

private theorem modeListSize_cons (m : layout.Mode) (ms : List layout.Mode) :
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

private theorem modeListSpanSum_cons (m : layout.Mode) (ms : List layout.Mode) :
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

private theorem posModeSize_cons (m : layout.Mode) (ms : List layout.Mode) :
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

private theorem crd2idxMod_append (ms : List layout.Mode) (m : layout.Mode) (idx : ℕ) :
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

private theorem crd2idxMod_cons (m : layout.Mode) (ms : List layout.Mode) (idx : ℕ) :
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

private theorem crd2idxMod_eq_crd2idx (ms : List layout.Mode) (idx : ℕ)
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
    (hroom : active.val.length < Usize.max) :
    layout.FlatLayout.insert_mode active mode ⦃ res =>
      res.val.Perm (mode :: active.val) ⦄ := by
  unfold layout.FlatLayout.insert_mode
  step with alloc.vec.Vec.push_spec as ⟨active1, hactive1⟩
  have hlen1 : active1.val.length = active.val.length + 1 := by
    rw [hactive1, List.length_append]; simp
  apply WP.spec_bind (Pₘ := fun (t : alloc.vec.Vec layout.Mode × layout.Mode × Std.Usize) =>
    t.2.1 = mode ∧ t.2.2.val < t.1.val.length ∧ (t.1.val.set t.2.2.val mode).Perm (mode :: active.val))
  · unfold layout.FlatLayout.insert_mode_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize) => st.2.val)
      (fun st => st.2.val < st.1.val.length ∧
        (st.1.val.set st.2.val mode).Perm (mode :: active.val))
    · rintro ⟨a, at_⟩ ⟨hat, hperm⟩
      dsimp only at hat hperm ⊢
      unfold layout.FlatLayout.insert_mode_loop.body
      by_cases hpos : at_ > 0#usize
      swap
      · simp only [hpos, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, hat, hperm⟩
      have hat_pos : 0 < at_.val := by scalar_tac
      simp only [hpos, ↓reduceIte]
      step as ⟨i, hi⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
      by_cases hgt : m.stride > mode.stride
      swap
      · simp only [hgt, ↓reduceIte, WP.spec_ok]
        exact ⟨trivial, hat, hperm⟩
      simp only [hgt, ↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m1, hm1⟩
      have hm1v : a.val[i.val]! = m1 := by rw [getElem!_pos a.val i.val (by omega), hm1]
      step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
      have hset : (back m1).val = a.val.set at_.val a.val[i.val]! := by
        rw [hback, alloc.vec.Vec.set_val_eq, hm1v]
      refine ⟨by rw [hset, List.length_set]; omega, ?_, by omega⟩
      rw [hset]
      have hat_eq : at_.val = i.val + 1 := by omega
      rw [hat_eq] at hperm ⊢
      exact (list_set_swap_perm a.val i.val mode (by omega)).trans hperm
    · have hact_l : active.length = active.val.length := rfl
      refine ⟨by rw [hlen1, alloc.vec.Vec.len_val]; omega, ?_⟩
      have hset_end : (active.val ++ [mode]).set active.val.length mode = active.val ++ [mode] := by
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
  · rintro ⟨a2, m2, at2⟩ ⟨hm2, hat2, hperm2⟩
    dsimp only at hm2 hat2 hperm2 ⊢
    subst hm2
    step with alloc.vec.Vec.index_mut_usize_spec as ⟨_, back, _, hback⟩
    rw [hback, alloc.vec.Vec.set_val_eq]
    exact hperm2

private theorem ordered_modes_spec (self : layout.FlatLayout) :
    layout.FlatLayout.ordered_modes self ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok active =>
          FlatLayoutOk self ∧
            active.val.length ≤ self.modes.length ∧
            (∀ m ∈ active.val, 1 < m.shape.val) ∧
            modeListSize active.val = modeListSize self.modes.val ∧
            modeListSpanSum active.val = modeListSpanSum self.modes.val ∧
            posModeSize active.val = posModeSize self.modes.val ∧
            ModeEquiv self.modes.val active.val ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.ordered_modes
  apply WP.spec_bind (Pₘ := fun (pr : alloc.vec.Vec layout.Mode × Std.Usize) =>
    pr.2.val = self.modes.length →
      FlatLayoutOk self ∧
        pr.1.val.length ≤ self.modes.length ∧
        (∀ m ∈ pr.1.val, 1 < m.shape.val) ∧
        modeListSize pr.1.val = modeListSize self.modes.val ∧
        modeListSpanSum pr.1.val = modeListSpanSum self.modes.val ∧
        posModeSize pr.1.val = posModeSize self.modes.val ∧
        ModeEquiv self.modes.val pr.1.val)
  · unfold layout.FlatLayout.ordered_modes_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize) => self.modes.length - st.2.val)
      (fun st => st.2.val ≤ self.modes.length ∧ st.1.val.length ≤ st.2.val ∧
        (∀ j < st.2.val, ModeOk (self.modes.val[j]!)) ∧
        (∀ m ∈ st.1.val, 1 < m.shape.val) ∧
        modeListSize st.1.val = modeListSize (self.modes.val.take st.2.val) ∧
        modeListSpanSum st.1.val = modeListSpanSum (self.modes.val.take st.2.val) ∧
        posModeSize st.1.val = posModeSize (self.modes.val.take st.2.val) ∧
        ModeEquiv (self.modes.val.take st.2.val) st.1.val)
    · rintro ⟨act, i⟩ ⟨hi, hlen, hok, hgt1, hsz, hsp, hpos_sz, heqv⟩
      dsimp only at hi hlen hok hgt1 hsz hsp hpos_sz heqv ⊢
      unfold layout.FlatLayout.ordered_modes_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro hieq
        dsimp only at hieq ⊢
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, by omega, hgt1, by rwa [htake] at hsz, by rwa [htake] at hsp,
          by rwa [htake] at hpos_sz, by rwa [htake] at heqv⟩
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
      · simp only [hpos, ↓reduceIte, WP.spec_ok]
        intro hieq; omega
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
        modeListSize act1.val = modeListSize (self.modes.val.take (i.val + 1)) ∧
        modeListSpanSum act1.val = modeListSpanSum (self.modes.val.take (i.val + 1)) ∧
        posModeSize act1.val = posModeSize (self.modes.val.take (i.val + 1)) ∧
        ModeEquiv (self.modes.val.take (i.val + 1)) act1.val)
      · by_cases hgt : m.shape > 1#u64
        · have hmgt : 1 < m.shape.val := by scalar_tac
          simp only [hgt, ↓reduceIte]
          have hroom : act.val.length < Usize.max := by scalar_tac
          apply WP.spec_mono (insert_mode_spec act m hroom)
          intro act1 hperm
          refine ⟨by rw [hperm.length_eq]; simp; omega, fun x hx => ?_, ?_, ?_, ?_, ?_⟩
          · rw [hperm.mem_iff] at hx
            rcases List.mem_cons.mp hx with rfl | hx'
            · exact hmgt
            · exact hgt1 x hx'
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
        · have hm1 : m.shape.val = 1 := by scalar_tac
          simp only [hgt, ↓reduceIte, WP.spec_ok]
          refine ⟨by omega, hgt1, ?_, ?_, ?_, ?_⟩
          · rw [modeListSize_take_succ self.modes.val (by omega), hmv, hm1, Nat.mul_one, hsz]
          · rw [modeListSpanSum_take_succ self.modes.val (by omega), hmv, hm1]
            simpa using hsp
          · rw [posModeSize_take_succ self.modes.val (by omega), hmv, hm1]
            by_cases hs : 0 < m.stride.val <;> simpa [hs] using hpos_sz
          · rw [htake_s]
            exact modeEquiv_trans (modeEquiv_append_unit (self.modes.val.take i.val) m hm1) heqv
      · rintro act1 ⟨hlen1, hgt1', hsz1, hsp1, hpos1, heqv1⟩
        step as ⟨i1, hi1⟩
        refine ⟨by omega, by omega, fun j hj => ?_, hgt1', by rw [hi1]; exact hsz1,
          by rw [hi1]; exact hsp1, by rw [hi1]; exact hpos1, by rw [hi1]; exact heqv1, by omega⟩
        rcases Nat.lt_or_ge j i.val with h | h
        · exact hok j h
        · rw [show j = i.val by omega, hmv]; exact hmpos
    · have hempty :
          (alloc.vec.Vec.with_capacity layout.Mode (alloc.vec.Vec.len self.modes)).val = [] := by
        simp [alloc.vec.Vec.with_capacity]
      refine ⟨Nat.zero_le _, by simp [hempty], fun j hj => absurd hj (Nat.not_lt_zero _),
        fun _ h => by simp [hempty] at h,
        by simp [hempty, modeListSize], by simp [hempty, modeListSpanSum],
        by simp [hempty, posModeSize], by simp [hempty]; exact modeEquiv_refl []⟩
  · rintro ⟨act, i1⟩ h
    by_cases heq : i1 = alloc.vec.Vec.len self.modes
    · have hieq : i1.val = self.modes.length := by
        have := congrArg UScalar.val heq
        rwa [alloc.vec.Vec.len_val] at this
      simpa [heq] using h hieq
    · simp [heq]

/-! ## `contiguous_stride`, `is_contiguous`, and `is_bijective` -/

/-- When `contiguous_stride` accepts with `some s`, `s > 0`, `self` is valid, its span equals
`s * (size - 1)`, and `crd2idx` is an exact bijection `[0, size) ↔ {0, s, ..., (size - 1) * s}`. -/
theorem flat_layout_contiguous_stride_spec (self : layout.FlatLayout) :
    layout.FlatLayout.contiguous_stride self ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok none => FlatLayoutOk self
      | .Ok (some s) =>
          FlatLayoutOk self ∧ 0 < s.val ∧
            modeListSpanSum self.modes.val = s.val * (modeListSize self.modes.val - 1) ∧
            (∀ i j, i < modeListSize self.modes.val → j < modeListSize self.modes.val →
              crd2idxPrefix self.modes.val i self.modes.length =
                crd2idxPrefix self.modes.val j self.modes.length → i = j) ∧
            (∀ k < modeListSize self.modes.val, ∃ i < modeListSize self.modes.val,
              crd2idxPrefix self.modes.val i self.modes.length = s.val * k) ⦄ := by
  unfold layout.FlatLayout.contiguous_stride
  apply WP.spec_bind (ordered_modes_spec self)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok act =>
    obtain ⟨hok, _, hgt1, hsz, hsp, _, heqv⟩ := hr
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
      refine ⟨hok, by decide, ?_, ?_, ?_⟩
      · rw [← hsp, ← hsz, hnil]; rfl
      · intro i j hi hj _; omega
      · intro k hk
        have hk0 : k = 0 := by omega
        subst hk0
        refine ⟨0, by omega, ?_⟩
        rw [← crd2idxMod_eq_crd2idx self.modes.val 0 hself_j (by omega)]
        obtain ⟨σ, _, hσ, _⟩ := heqv
        have h0 := (hσ 0 (by omega)).2.2
        have hσ0 : σ 0 = 0 := by have := (hσ 0 (by omega)).1; rw [hnil] at this; simp [modeListSize] at this; omega
        rw [← h0, hσ0, hnil]
        simp [crd2idxMod, crd2idxModPrefix]
    · have hpos : 0 < act.val.length := List.length_pos_of_ne_nil (fun h0 => he (by simpa [h0] using hemp))
      simp only [he, Bool.false_eq_true, ↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨m0, hm0⟩
      by_cases hst0 : m0.stride = 0#u64
      · simp only [hst0, ↓reduceIte, WP.spec_ok]
        exact hok
      · have hs0 : 0 < m0.stride.val := by scalar_tac
        simp only [hst0, ↓reduceIte]
        apply WP.spec_bind (Pₘ := fun (pr : Std.Usize × Bool) =>
          pr.2 = false → pr.1.val = act.length →
            modeListSpanSum act.val = m0.stride.val * (modeListSize act.val - 1) ∧
            ∀ j < act.val.length, (act.val[j]!).stride.val = m0.stride.val * modeListSize (act.val.take j))
        · unfold layout.FlatLayout.contiguous_stride_loop
          apply loop.spec_decr_nat
            (fun (st : U64 × Std.Usize × Bool) => act.length - st.2.1.val + if st.2.2 then 0 else 1)
            (fun st => st.2.1.val ≤ act.length ∧
              (st.2.2 = false →
                st.1.val = m0.stride.val * modeListSize (act.val.take st.2.1.val) ∧
                modeListSpanSum (act.val.take st.2.1.val) =
                  m0.stride.val * (modeListSize (act.val.take st.2.1.val) - 1) ∧
                ∀ j < st.2.1.val, (act.val[j]!).stride.val = m0.stride.val * modeListSize (act.val.take j)))
          · rintro ⟨exp, k, ovf⟩ ⟨hk, hinv⟩
            dsimp only at hk hinv ⊢
            unfold layout.FlatLayout.contiguous_stride_loop.body
            by_cases hlt : k.val < act.length
            swap
            · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
              intro hovf hkeq
              dsimp only at hovf hkeq
              have hact_len : act.val.length = act.length := rfl
              have htake : act.val.take k.val = act.val := List.take_of_length_le (by omega)
              obtain ⟨_, hspan_all, hstr_all⟩ := hinv hovf
              refine ⟨by rwa [htake] at hspan_all, fun j hj => hstr_all j (by omega)⟩
            rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
            cases ovf
            swap
            · simp only [↓reduceIte, WP.spec_ok]; intro h; exact nomatch h
            simp only [Bool.false_eq_true, ↓reduceIte]
            step with alloc.vec.Vec.index_usize_spec as ⟨mk, hmk⟩
            have hmkv : act.val[k.val]! = mk := by rw [getElem!_pos _ _ (by omega), hmk]
            by_cases hmatch : mk.stride = exp
            swap
            · simp only [hmatch, ↓reduceIte, WP.spec_ok]
              intro _ hkeq; omega
            simp only [hmatch, ↓reduceIte, lift, bind_ok]
            cases hmul : U64.checked_mul exp mk.shape with
            | none =>
              simp only [bind_ok]
              step as ⟨k1, hk1⟩
              refine ⟨by omega, fun h => (nomatch h), by simp; omega⟩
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
              refine ⟨by omega, fun _ => ⟨?_, ?_, fun j hj => ?_⟩, ?_⟩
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
          · exact ⟨Nat.zero_le _, fun _ => ⟨by simp [modeListSize], by simp [modeListSpanSum, modeListSize],
              fun j hj => absurd hj (Nat.not_lt_zero _)⟩⟩
        · rintro ⟨k, ovf⟩ h
          dsimp only at h
          change (if ovf = true then ok (core.result.Result.Err layout.LayoutError.Overflow)
            else if k = alloc.vec.Vec.len act then ok (core.result.Result.Ok (some m0.stride))
            else ok (core.result.Result.Ok none)) ⦃ _ ⦄
          by_cases hovf : ovf = true
          · rw [if_pos' hovf, WP.spec_ok]; trivial
          · rw [if_neg' hovf]
            have hovf_f : ovf = false := Bool.eq_false_iff.mpr hovf
            by_cases hkeq : k = alloc.vec.Vec.len act
            · have hk' : k.val = act.length := by
                have := congrArg UScalar.val hkeq
                rwa [alloc.vec.Vec.len_val] at this
              obtain ⟨hspan_all, hstr_all⟩ := h hovf_f hk'
              rw [hsp, hsz] at hspan_all
              have hact_lin := contiguous_crd2idxMod act.val m0.stride.val hact_ok hstr_all
              obtain ⟨σ, τ, hσ, hτ⟩ := heqv
              rw [if_pos' hkeq, WP.spec_ok]
              refine ⟨hok, hs0, hspan_all, fun i j hi hj hcrd => ?_, fun idx hidx => ?_⟩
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
            · rw [if_neg' hkeq, WP.spec_ok]; exact hok

private theorem opt_u64_eq_spec (a b : Option U64) :
    core.option.Option.Insts.CoreCmpPartialEqOption.eq core.cmp.PartialEqU64 a b ⦃ r =>
      r = true ↔ a = b ⦄ := by
  cases a <;> cases b <;>
    simp [core.option.Option.Insts.CoreCmpPartialEqOption.eq, WP.spec_ok]

/-- `is_contiguous` returning `Ok true` guarantees `FlatLayoutOk`, `cosize = size`, and that
`crd2idx` is a bijection `[0, size) ↔ [0, size)`. -/
theorem flat_layout_is_contiguous_spec (self : layout.FlatLayout) :
    layout.FlatLayout.is_contiguous self ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok false => FlatLayoutOk self
      | .Ok true => FlatLayoutOk self ∧
          modeListCosize self.modes.val = modeListSize self.modes.val ∧
          (∀ i j, i < modeListSize self.modes.val → j < modeListSize self.modes.val →
            crd2idxPrefix self.modes.val i self.modes.length =
              crd2idxPrefix self.modes.val j self.modes.length → i = j) ∧
          (∀ y < modeListSize self.modes.val, ∃ i < modeListSize self.modes.val,
            crd2idxPrefix self.modes.val i self.modes.length = y) ⦄ := by
  unfold layout.FlatLayout.is_contiguous
  apply WP.spec_bind (flat_layout_contiguous_stride_spec self)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok opt =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step with opt_u64_eq_spec opt (some 1#u64) as ⟨eq1, heq1⟩
    cases opt with
    | none =>
      have hf : eq1 = false := by
        cases h : eq1
        · rfl
        · exact nomatch (heq1.mp h)
      rw [hf]; exact hr
    | some s =>
      obtain ⟨hok, _, hsp, hinj, hsurj⟩ := hr
      cases h : eq1
      · exact hok
      · have hs1 : s = 1#u64 := Option.some.inj (heq1.mp h)
        have h1 : s.val = 1 := by rw [hs1]; rfl
        have hpos : 0 < modeListSize self.modes.val := by
          have := modeListSize_take_pos self.modes.val self.modes.val.length
            (fun j hj hjl => hok _ (by rw [getElem!_pos self.modes.val j hjl]; exact List.getElem_mem hjl))
          rwa [List.take_length] at this
        refine ⟨hok, ?_, hinj, fun y hy => ?_⟩
        · unfold modeListCosize
          rw [hsp, h1, Nat.one_mul]
          omega
        · obtain ⟨i, hi, heq⟩ := hsurj y hy
          rw [h1, Nat.one_mul] at heq
          exact ⟨i, hi, heq⟩

/-- `is_bijective` returning `Ok true` guarantees `FlatLayoutOk`, `cosize = size`, and that
`crd2idx` is a bijection `[0, size) ↔ [0, size)`. -/
theorem flat_layout_is_bijective_spec (self : layout.FlatLayout) :
    layout.FlatLayout.is_bijective self ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok false => FlatLayoutOk self
      | .Ok true => FlatLayoutOk self ∧
          modeListCosize self.modes.val = modeListSize self.modes.val ∧
          (∀ i j, i < modeListSize self.modes.val → j < modeListSize self.modes.val →
            crd2idxPrefix self.modes.val i self.modes.length =
              crd2idxPrefix self.modes.val j self.modes.length → i = j) ∧
          (∀ y < modeListSize self.modes.val, ∃ i < modeListSize self.modes.val,
            crd2idxPrefix self.modes.val i self.modes.length = y) ⦄ :=
  flat_layout_is_contiguous_spec self

/-! ## `coalesce` preserves `size`, `cosize`, and `crd2idx` -/

private theorem div_mod_mul_identity (q s1 s2 : ℕ) (hs1 : 0 < s1) (hs2 : 0 < s2) :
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

/-- `coalesce` preserves validity (`FlatLayoutOk`), exact `size`, exact `cosize`, and exact
`crd2idx` for every in-bounds flat index `idx < size`. -/
theorem flat_layout_coalesce_spec (self : layout.FlatLayout) :
    layout.FlatLayout.coalesce self ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok l =>
          FlatLayoutOk self ∧ FlatLayoutOk l ∧ 0 < l.modes.length ∧
            modeListSize l.modes.val = modeListSize self.modes.val ∧
            modeListCosize l.modes.val = modeListCosize self.modes.val ∧
            ∀ idx < modeListSize self.modes.val,
              crd2idxPrefix l.modes.val idx l.modes.length =
                crd2idxPrefix self.modes.val idx self.modes.length ⦄ := by
  have hml : self.modes.length = self.modes.val.length := rfl
  unfold layout.FlatLayout.coalesce layout.FlatLayout.coalesced
  apply WP.spec_bind (Pₘ := fun (pr : alloc.vec.Vec layout.Mode × Option layout.LayoutError) =>
    pr.2 = none →
      FlatLayoutOk self ∧
        (∀ m ∈ pr.1.val, ModeOk m) ∧
        modeListSize pr.1.val = modeListSize self.modes.val ∧
        modeListSpanSum pr.1.val = modeListSpanSum self.modes.val ∧
        ∀ idx, crd2idxMod pr.1.val idx = crd2idxMod self.modes.val idx)
  · unfold layout.FlatLayout.coalesced_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec layout.Mode × Std.Usize × Option layout.LayoutError) =>
        self.modes.length - st.2.1.val + if st.2.2.isNone then 1 else 0)
      (fun st => st.2.1.val ≤ self.modes.length ∧ st.1.val.length ≤ st.2.1.val ∧
        (st.2.2 = none →
          (∀ j < st.2.1.val, ModeOk (self.modes.val[j]!)) ∧
          (∀ m ∈ st.1.val, ModeOk m) ∧
          modeListSize st.1.val = modeListSize (self.modes.val.take st.2.1.val) ∧
          modeListSpanSum st.1.val = modeListSpanSum (self.modes.val.take st.2.1.val) ∧
          ∀ idx, crd2idxMod st.1.val idx = crd2idxMod (self.modes.val.take st.2.1.val) idx))
    · rintro ⟨out, i, err⟩ ⟨hi, hlen, hinv⟩
      dsimp only at hi hlen hinv ⊢
      unfold layout.FlatLayout.coalesced_loop.body
      by_cases hlt : i.val < self.modes.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro herr
        obtain ⟨hok, hout_ok, hsz, hsp, hcrd⟩ := hinv herr
        have htake : self.modes.val.take i.val = self.modes.val := List.take_of_length_le (by omega)
        refine ⟨fun m hm => ?_, hout_ok, by rwa [htake] at hsz, by rwa [htake] at hsp,
          fun idx => by simpa [htake] using hcrd idx⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
        have := hok j (by omega)
        rwa [getElem!_pos self.modes.val j hj] at this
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
        have htake_s : self.modes.val.take (i.val + 1) = self.modes.val.take i.val ++ [m] := by
          rw [List.take_succ_eq_append_getElem (by omega), ← hmv, getElem!_pos _ _ (by omega)]
        by_cases hmz : m.shape = 0#u64
        · simp only [hmz, ite_true, bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, by omega, fun h => (nomatch h), by simp; omega⟩
        have hmpos : 0 < m.shape.val := by scalar_tac
        simp only [hmz, ite_false]
        obtain ⟨hok, hout_ok, hsz, hsp, hcrd⟩ := hinv rfl
        by_cases hmgt1 : m.shape > 1#u64
        swap
        · have hm1 : m.shape.val = 1 := by scalar_tac
          simp only [hmgt1, ite_false, Bool.false_eq_true, bind_ok]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, by omega, fun _ => ⟨fun j hj => ?_, hout_ok, ?_, ?_, fun idx => ?_⟩,
            by simp; omega⟩
          · rcases Nat.lt_or_ge j i.val with h | h
            · exact hok j h
            · rw [show j = i.val by omega, hmv]; exact hmpos
          · rw [hi1, htake_s, modeListSize_append, hm1, Nat.mul_one, hsz]
          · rw [hi1, htake_s, modeListSpanSum_append, hm1]
            simpa using hsp
          · rw [hi1, htake_s, crd2idxMod_append, hm1, Nat.mod_one, Nat.zero_mul, Nat.add_zero]
            exact hcrd idx
        simp only [hmgt1, ite_true]
        have hpush_ok : ∀ (out1 : alloc.vec.Vec layout.Mode),
            out1.val = out.val ++ [m] →
            out1.val.length ≤ i.val + 1 ∧
              (∀ x ∈ out1.val, ModeOk x) ∧
              modeListSize out1.val = modeListSize (self.modes.val.take (i.val + 1)) ∧
              modeListSpanSum out1.val = modeListSpanSum (self.modes.val.take (i.val + 1)) ∧
              ∀ idx, crd2idxMod out1.val idx = crd2idxMod (self.modes.val.take (i.val + 1)) idx := by
          intro out1 hout1
          refine ⟨by rw [hout1, List.length_append]; simp; omega, fun x hx => ?_, ?_, ?_, fun idx => ?_⟩
          · rw [hout1, List.mem_append, List.mem_singleton] at hx
            rcases hx with hx' | rfl
            · exact hout_ok x hx'
            · exact hmpos
          · rw [hout1, htake_s, modeListSize_append, modeListSize_append, hsz]
          · rw [hout1, htake_s, modeListSpanSum_append, modeListSpanSum_append, hsp]
          · rw [hout1, htake_s, crd2idxMod_append, crd2idxMod_append, hcrd idx, hsz]
        by_cases hnonemp : alloc.vec.Vec.len out > 0#usize
        swap
        · rw [if_neg' hnonemp]
          have hroom : out.val.length < Usize.max := by scalar_tac
          step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
          step as ⟨i1, hi1⟩
          obtain ⟨hl1, ho1, hs1, hsp1, hc1⟩ := hpush_ok out1 hout1
          refine ⟨by omega, by omega, fun _ => ⟨fun j hj => ?_, ho1, by rw [hi1]; exact hs1,
            by rw [hi1]; exact hsp1, fun idx => by rw [hi1]; exact hc1 idx⟩, by simp; omega⟩
          rcases Nat.lt_or_ge j i.val with h | h
          · exact hok j h
          · rw [show j = i.val by omega, hmv]; exact hmpos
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
          step as ⟨i1, hi1⟩
          obtain ⟨hl1, ho1, hs1, hsp1, hc1⟩ := hpush_ok out1 hout1
          refine ⟨by omega, by omega, fun _ => ⟨fun j hj => ?_, ho1, by rw [hi1]; exact hs1,
            by rw [hi1]; exact hsp1, fun idx => by rw [hi1]; exact hc1 idx⟩, by simp; omega⟩
          rcases Nat.lt_or_ge j i.val with h | h
          · exact hok j h
          · rw [show j = i.val by omega, hmv]; exact hmpos
        rw [if_pos' heqt]
        have hm_stride_eq : m.stride.val = m1.shape.val * m1.stride.val :=
          u64_checked_mul_some (heqb.mp heqt)
        step with alloc.vec.Vec.index_usize_spec as ⟨m3, hm3⟩
        have hm13 : m3 = m1 := hm3.trans hm1.symm
        rw [hm13]
        cases hmul_sh : U64.checked_mul m1.shape m.shape with
        | none =>
          dsimp only
          step as ⟨i1, hi1⟩
          refine ⟨by omega, by omega, fun h => (nomatch h), by simp; omega⟩
        | some new_sh =>
          dsimp only
          have hnew_sh := u64_checked_mul_some hmul_sh
          step with alloc.vec.Vec.index_mut_usize_spec as ⟨old, hm4, hback⟩
          obtain ⟨m4, back⟩ := old
          dsimp only at hm4 hback
          have hm14 : m4 = m1 := hm4.trans hm1.symm
          rw [hm14]
          step as ⟨i1, hi1⟩
          have hsplit_out : out.val = out.val.take last_i.val ++ [m1] := by
            have h1 : out.val.take (last_i.val + 1) = out.val := List.take_of_length_le (by omega)
            exact h1.symm.trans (by rw [List.take_succ_eq_append_getElem (by omega), hm1])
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
          refine ⟨by omega, by rw [hout2, List.length_append, List.length_take]; simp; omega,
            fun _ => ⟨fun j hj => ?_, fun x hx => ?_, ?_, ?_, fun idx => ?_⟩, by simp; omega⟩
          · rcases Nat.lt_or_ge j i.val with h | h
            · exact hok j h
            · rw [show j = i.val by omega, hmv]; exact hmpos
          · rw [hout2, List.mem_append, List.mem_singleton] at hx
            rcases hx with hx' | rfl
            · exact hout_ok x (List.mem_of_mem_take hx')
            · exact hmerged_ok
          · rw [hi1, htake_s, modeListSize_append, ← hsz, hout2, modeListSize_append]
            conv_rhs => rw [hsplit_out]
            rw [modeListSize_append]
            change modeListSize (out.val.take last_i.val) * new_sh.val = _
            rw [hnew_sh, Nat.mul_assoc]
          · rw [hi1, htake_s, modeListSpanSum_append, ← hsp, hout2, modeListSpanSum_append]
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
          · rw [hi1, htake_s, crd2idxMod_append, ← hcrd idx, ← hsz, hout2, crd2idxMod_append]
            conv_rhs => rw [hsplit_out]
            rw [crd2idxMod_append, modeListSize_append]
            change crd2idxMod (out.val.take last_i.val) idx +
              ((idx / modeListSize (out.val.take last_i.val)) % new_sh.val) * m1.stride.val = _
            rw [hnew_sh, hm_stride_eq, ← Nat.div_div_eq_div_mul,
              div_mod_mul_identity (idx / modeListSize (out.val.take last_i.val))
                m1.shape.val m.shape.val hm1_ok hmpos]
            ring
    · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity], fun _ =>
        ⟨fun j hj => absurd hj (Nat.not_lt_zero _),
          fun _ h => by simp [alloc.vec.Vec.with_capacity] at h,
          by simp [alloc.vec.Vec.with_capacity, modeListSize],
          by simp [alloc.vec.Vec.with_capacity, modeListSpanSum],
          fun _ => by simp [alloc.vec.Vec.with_capacity, crd2idxMod]⟩⟩
  · rintro ⟨out1, err⟩ h
    rcases err with _ | _
    · obtain ⟨hok, hout_ok, hsz, hsp, hcrd⟩ := h rfl
      dsimp only at hok hout_ok hsz hsp hcrd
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
        refine ⟨hok, hok2, by show 0 < out2.val.length; rw [hout2v]; simp, hsz2, hcos2,
          fun idx hidx => ?_⟩
        rw [← crd2idxMod_eq_crd2idx self.modes.val idx hself_j hidx, ← hcrd idx, hnil]
        have hsz1 : modeListSize self.modes.val = 1 := by rw [← hsz, hnil]; rfl
        have hi0 : idx = 0 := by omega
        have hlen1 : out2.length = 1 := by show out2.val.length = 1; rw [hout2v]; rfl
        rw [hi0, hlen1, hout2v]
        decide
      · have hpos : 0 < out1.val.length := List.length_pos_of_ne_nil (fun h0 => he (by simpa [h0] using hemp))
        simp only [he, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        have hout_j : ∀ j < out1.val.length, ModeOk (out1.val[j]!) := fun j hj =>
          hout_ok _ (by rw [getElem!_pos out1.val j hj]; exact List.getElem_mem hj)
        refine ⟨hok, hout_ok, hpos, hsz, by unfold modeListCosize; rw [hsp], fun idx hidx => ?_⟩
        rw [← crd2idxMod_eq_crd2idx out1.val idx hout_j (by rwa [hsz]),
          ← crd2idxMod_eq_crd2idx self.modes.val idx hself_j hidx, hcrd idx]
    · simp

/-! ## `complement` exact disjoint-tiling and coverage law -/

/-- `complement(self, cotarget)` rejects `cotarget = 0`, and on acceptance produces a valid
non-empty layout whose disjoint tiling with `self`'s positive-stride modes satisfies
`spanSum(self) + spanSum(c) + 1 = posModeSize(self) * size(c) ≥ cotarget`. -/
theorem flat_layout_complement_spec (self : layout.FlatLayout) (cotarget : U64)
    (hroom : self.modes.length < Usize.max) :
    layout.FlatLayout.complement self cotarget ⦃ r =>
      match r with
      | .Err _ => True
      | .Ok c =>
          0 < cotarget.val ∧ FlatLayoutOk self ∧ FlatLayoutOk c ∧ 0 < c.modes.length ∧
            modeListSpanSum self.modes.val + modeListSpanSum c.modes.val + 1 =
              posModeSize self.modes.val * modeListSize c.modes.val ∧
            cotarget.val ≤ posModeSize self.modes.val * modeListSize c.modes.val ⦄ := by
  unfold layout.FlatLayout.complement
  by_cases hct0 : cotarget = 0#u64
  · simp only [hct0, ↓reduceIte, WP.spec_ok]
  have hct_pos : 0 < cotarget.val := by scalar_tac
  simp only [hct0, ↓reduceIte]
  apply WP.spec_bind (ordered_modes_spec self)
  intro r hr
  cases r with
  | Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
  | Ok act =>
    obtain ⟨hok, hact_le, hgt1, _, hsp, hpos_sz, _⟩ := hr
    have hact_room : act.length < Usize.max := by show act.val.length < Usize.max; omega
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    step as ⟨cap, _⟩
    apply WP.spec_bind (Pₘ := fun (t : alloc.vec.Vec layout.Mode × U64 × Option layout.LayoutError) =>
      t.2.2 = none →
        t.1.val.length ≤ act.length ∧
        0 < t.2.1.val ∧
        (∀ m ∈ t.1.val, ModeOk m) ∧
        posModeSize act.val * modeListSize t.1.val = t.2.1.val ∧
        modeListSpanSum act.val + modeListSpanSum t.1.val + 1 = t.2.1.val)
    · unfold layout.FlatLayout.complement_loop
      apply loop.spec_decr_nat
        (fun (st : alloc.vec.Vec layout.Mode × U64 × Std.Usize × Option layout.LayoutError) =>
          act.length - st.2.2.1.val)
        (fun st => st.2.2.1.val ≤ act.length ∧ st.1.val.length ≤ st.2.2.1.val ∧
          (st.2.2.2 = none →
            0 < st.2.1.val ∧
            (∀ m ∈ st.1.val, ModeOk m) ∧
            posModeSize (act.val.take st.2.2.1.val) * modeListSize st.1.val = st.2.1.val ∧
            modeListSpanSum (act.val.take st.2.2.1.val) + modeListSpanSum st.1.val + 1 = st.2.1.val))
      · rintro ⟨comp, cur, k, err⟩ ⟨hk, hclen, hinv⟩
        dsimp only at hk hclen hinv ⊢
        unfold layout.FlatLayout.complement_loop.body
        by_cases hlt : k.val < act.length
        swap
        · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          dsimp only
          intro herr
          have hactl : act.length = act.val.length := rfl
          have htake : act.val.take k.val = act.val := List.take_of_length_le (by omega)
          obtain ⟨hcur, hcok, hprod, hsum⟩ := hinv herr
          exact ⟨by omega, hcur, hcok, by rwa [htake] at hprod, by rwa [htake] at hsum⟩
        rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        cases err with
        | some e =>
          simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
            WP.spec_ok]
          intro h; exact nomatch h
        | none =>
          simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
          obtain ⟨hcur, hcok, hprod, hsum⟩ := hinv rfl
          step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
          have hmv : act.val[k.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
          have hmgt1 : 1 < m.shape.val :=
            hgt1 m (by rw [← hmv, getElem!_pos _ _ (by omega)]; exact List.getElem_mem (by omega))
          apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec layout.Mode × U64 × Option layout.LayoutError) =>
            st.1.val.length ≤ k.val + 1 ∧
            (st.2.2 = none →
              0 < st.2.1.val ∧
              (∀ x ∈ st.1.val, ModeOk x) ∧
              posModeSize (act.val.take (k.val + 1)) * modeListSize st.1.val = st.2.1.val ∧
              modeListSpanSum (act.val.take (k.val + 1)) + modeListSpanSum st.1.val + 1 = st.2.1.val))
          · by_cases hmst : m.stride > 0#u64
            swap
            · have hmst0 : m.stride.val = 0 := by scalar_tac
              simp only [hmst, ↓reduceIte, WP.spec_ok]
              refine ⟨by omega, fun _ => ⟨hcur, hcok, ?_, ?_⟩⟩
              · rw [posModeSize_take_succ act.val (by omega), hmv, hmst0]
                simpa using hprod
              · rw [modeListSpanSum_take_succ act.val (by omega), hmv, hmst0]
                simpa using hsum
            have hmst_pos : 0 < m.stride.val := by scalar_tac
            simp only [hmst, ↓reduceIte]
            apply WP.spec_bind (core.num.U64.is_multiple_of.spec m.stride cur)
            intro bmul hbmul
            by_cases hbm : bmul = true
            swap
            · rw [if_neg' hbm, WP.spec_ok]
              dsimp only
              exact ⟨by omega, fun h => (nomatch h)⟩
            have hmod0 : m.stride.val % cur.val = 0 := by
              have := (hbmul.mp hbm); omega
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
              modeListSpanSum (act.val.take k.val) + modeListSpanSum comp2.val + 1 = m.stride.val)
            · by_cases hgap1 : gap > 1#u64
              · simp only [hgap1, ↓reduceIte]
                have hpush_room : comp.val.length < Usize.max := by omega
                step with alloc.vec.Vec.push_spec as ⟨comp2, hcomp2⟩
                refine ⟨by rw [hcomp2, List.length_append]; simp; omega, fun x hx => ?_, ?_, ?_⟩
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
              · have hgap_eq1 : gap.val = 1 := by scalar_tac
                have hst_eq : m.stride.val = cur.val := by rw [← hgap_mul, hgap_eq1, Nat.mul_one]
                simp only [hgap1, ↓reduceIte, WP.spec_ok]
                exact ⟨by omega, hcok, by rwa [hst_eq], by rwa [hst_eq]⟩
            · rintro comp2 ⟨hclen2, hcok2, hprod2, hsum2⟩
              simp only [lift, bind_ok]
              cases hmul : U64.checked_mul m.stride m.shape with
              | none =>
                simp only [bind_ok]
                change ok (comp2, cur, some layout.LayoutError.Overflow) ⦃ _ ⦄
                rw [WP.spec_ok]
                dsimp only
                exact ⟨by omega, fun h => (nomatch h)⟩
              | some next =>
                have hnext := u64_checked_mul_some hmul
                simp only [bind_ok]
                change ok (comp2, next, none) ⦃ _ ⦄
                rw [WP.spec_ok]
                dsimp only
                refine ⟨by omega, fun _ => ⟨?_, hcok2, ?_, ?_⟩⟩
                · rw [hnext]; exact Nat.mul_pos hmst_pos (by omega)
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
          · rintro ⟨comp1, cur1, err1⟩ ⟨hlen1, hinv1⟩
            dsimp only at hlen1 hinv1
            step as ⟨k1, hk1⟩
            exact ⟨by omega, by omega, by simpa [hk1] using hinv1, by omega⟩
      · exact ⟨Nat.zero_le _, by simp [alloc.vec.Vec.with_capacity], fun _ =>
          ⟨by simp, fun _ h => by simp [alloc.vec.Vec.with_capacity] at h,
            by simp [posModeSize, modeListSize, alloc.vec.Vec.with_capacity],
            by simp [modeListSpanSum, alloc.vec.Vec.with_capacity]⟩⟩
    · rintro ⟨comp1, cur, err⟩ hloop
      rcases err with _ | _
      · obtain ⟨hc1_le, hcur_pos, hc1_ok, hprod1, hsum1⟩ := hloop rfl
        dsimp only at hc1_le hcur_pos hc1_ok hprod1 hsum1
        apply WP.spec_bind (Pₘ := fun (comp2 : alloc.vec.Vec layout.Mode) =>
          (∀ m ∈ comp2.val, ModeOk m) ∧
          modeListSpanSum self.modes.val + modeListSpanSum comp2.val + 1 =
            posModeSize self.modes.val * modeListSize comp2.val ∧
          cotarget.val ≤ posModeSize self.modes.val * modeListSize comp2.val)
        · by_cases htail_need : cotarget > cur
          · have hct_gt : cur.val < cotarget.val := by scalar_tac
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
            have htail_gt1 : tail > 1#u64 := by scalar_tac
            simp only [htail_gt1, ↓reduceIte]
            have hpush_room : comp1.val.length < Usize.max := by omega
            step with alloc.vec.Vec.push_spec as ⟨comp2, hcomp2⟩
            refine ⟨fun x hx => ?_, ?_, ?_⟩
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
          · have hct_le : cotarget.val ≤ cur.val := by scalar_tac
            simp only [htail_need, ↓reduceIte, WP.spec_ok]
            rw [hsp] at hsum1; rw [hpos_sz] at hprod1
            exact ⟨hc1_ok, hsum1.trans hprod1.symm, by omega⟩
        · rintro comp2 ⟨hc2_ok, hsum2, hcov2⟩
          step with alloc.vec.Vec.is_empty.spec as ⟨emp, hemp⟩
          apply WP.spec_bind (Pₘ := fun (comp3 : alloc.vec.Vec layout.Mode) =>
            modeListSpanSum self.modes.val + modeListSpanSum comp3.val + 1 =
              posModeSize self.modes.val * modeListSize comp3.val ∧
            cotarget.val ≤ posModeSize self.modes.val * modeListSize comp3.val)
          · by_cases he : emp = true
            · have hnil : comp2.val = [] := by simpa [he] using hemp
              simp only [he, ↓reduceIte]
              have hroom3 : comp2.val.length < Usize.max := by rw [hnil]; scalar_tac
              step with alloc.vec.Vec.push_spec as ⟨comp3, hcomp3⟩
              have hc3v : comp3.val = [{ shape := 1#u64, stride := 0#u64 }] := by rw [hcomp3, hnil]; rfl
              have hsz3 : modeListSize comp3.val = modeListSize comp2.val := by rw [hc3v, hnil]; rfl
              have hsp3 : modeListSpanSum comp3.val = modeListSpanSum comp2.val := by rw [hc3v, hnil]; rfl
              rw [hsz3, hsp3]
              exact ⟨hsum2, hcov2⟩
            · simp only [he, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
              exact ⟨hsum2, hcov2⟩
          · rintro comp3 ⟨hsum3, hcov3⟩
            apply WP.spec_mono (flat_layout_coalesce_spec { modes := comp3 })
            rintro r hr
            cases r with
            | Err _ => trivial
            | Ok c =>
              obtain ⟨_, hc_ok, hc_pos, hc_sz, hc_cos, _⟩ := hr
              dsimp only at hc_sz hc_cos
              have hc_sp : modeListSpanSum c.modes.val = modeListSpanSum comp3.val := by
                unfold modeListCosize at hc_cos; omega
              refine ⟨hct_pos, hok, hc_ok, hc_pos, ?_, ?_⟩
              · rw [hc_sp, hc_sz]; exact hsum3
              · rw [hc_sz]; exact hcov3
      · simp

end Rime.Cute
