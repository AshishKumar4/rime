import Rime.Cute.Compose

/-!
# Flat CuTe layout injectivity decision procedure (`rime_cute::layout::FlatLayout::is_injective`)

Unbounded Lean 4 soundness, completeness, and exact error characterization for `FlatLayout::is_injective`
and its exact recursive distance-reachability engine (`gcd`, `reaches`, `reaches_range`, `overlaps`):
- `flat_layout_is_injective_spec`:
  - `.Err .ZeroExtent` iff `¬FlatLayoutOk self`;
  - `.Err .Overflow` implies `FlatLayoutOk self ∧ U64.max < modeListSpanSum self.modes.val`;
  - `.Ok b` implies `FlatLayoutOk self` and `b = true ↔ ∀ i j, i < size(self) → j < size(self) → crd2idx(self, i) = crd2idx(self, j) → i = j`.
-/

open Aeneas Aeneas.Std Result rime_cute Rime.Canon

namespace Rime.Cute

/-! ## Offset-difference reachability and injectivity equivalence lemmas -/

/-- Two flat coordinates in `[0, modeListSize (ms.take n))` whose `crd2idxMod` offsets differ
by `dist`. -/
def HasOffsetDiff (ms : List layout.Mode) (n : ℕ) (dist : ℕ) : Prop :=
  ∃ i j, i < modeListSize (ms.take n) ∧ j < modeListSize (ms.take n) ∧
    (crd2idxMod (ms.take n) i + dist = crd2idxMod (ms.take n) j ∨
     crd2idxMod (ms.take n) j + dist = crd2idxMod (ms.take n) i)

/-- Injectivity of `crd2idxMod` on the domain `[0, modeListSize ms)`. -/
def LayoutInjective (ms : List layout.Mode) : Prop :=
  ∀ i j, i < modeListSize ms → j < modeListSize ms →
    crd2idxMod ms i = crd2idxMod ms j → i = j

private theorem u64_le_max (x : U64) : x.val ≤ U64.max := by
  scalar_tac

private theorem u64_min_val (x y : U64) :
    (core.cmp.impls.OrdU64.min x y).val = min x.val y.val := by
  simp only [core.cmp.impls.OrdU64.min, min_def]
  split_ifs <;> scalar_tac

private theorem u64_saturating_sub_val (x y : U64) :
    (core.num.U64.saturating_sub x y).val = x.val - y.val := by
  simp only [core.num.U64.saturating_sub, UScalar.saturating_sub, UScalar.val, BitVec.toNat_ofNat]
  have hx : x.bv.toNat < 2 ^ 64 := x.bv.isLt
  exact Nat.mod_eq_of_lt (by omega)

private theorem u64_saturating_add_val (x y : U64) :
    (core.num.U64.saturating_add x y).val = min U64.max (x.val + y.val) := by
  simp only [core.num.U64.saturating_add, UScalar.saturating_add, UScalar.val, BitVec.toNat_ofNat,
    UScalar.max_UScalarTy_U64_eq, UScalarTy.U64_numBits_eq]
  have hm : U64.max = 2 ^ 64 - 1 := by rw [U64.max_eq]; decide
  exact Nat.mod_eq_of_lt (by omega)

private theorem hasOffsetDiff_zero (ms : List layout.Mode) (n : ℕ)
    (hok : ∀ m ∈ ms.take n, ModeOk m) : HasOffsetDiff ms n 0 := by
  have hpos : 0 < modeListSize (ms.take n) := modeListSize_pos_of_ok _ hok
  exact ⟨0, 0, hpos, hpos, Or.inl (Nat.add_zero _)⟩

private theorem hasOffsetDiff_of_end_zero (ms : List layout.Mode) (dist : ℕ) :
    HasOffsetDiff ms 0 dist ↔ dist = 0 := by
  constructor
  · rintro ⟨i, j, hi, hj, h | h⟩ <;>
      simp [modeListSize, crd2idxMod, crd2idxModPrefix] at hi hj h <;> omega
  · rintro rfl
    exact hasOffsetDiff_zero ms 0 (by simp)

private theorem hasOffsetDiff_le_span (ms : List layout.Mode) (n dist : ℕ)
    (hok : ∀ m ∈ ms.take n, ModeOk m) (h : HasOffsetDiff ms n dist) :
    dist ≤ modeListSpanSum (ms.take n) := by
  obtain ⟨i, j, _, _, h1 | h1⟩ := h
  · have := crd2idxMod_le_spanSum (ms.take n) j hok; omega
  · have := crd2idxMod_le_spanSum (ms.take n) i hok; omega

private theorem hasOffsetDiff_one (ms : List layout.Mode) (dist : ℕ)
    (h0 : 0 < ms.length) (hm0 : ModeOk (ms[0]!)) (hs0 : 0 < (ms[0]!).stride.val) :
    HasOffsetDiff ms 1 dist ↔
      dist ≤ ((ms[0]!).shape.val - 1) * (ms[0]!).stride.val ∧ (ms[0]!).stride.val ∣ dist := by
  have ht1 : ms.take 1 = [ms[0]!] := by
    cases ms with
    | nil => simp at h0
    | cons x xs => simp
  have hsz1 : modeListSize (ms.take 1) = (ms[0]!).shape.val := by
    rw [ht1, modeListSize_cons]; simp [modeListSize]
  have hcrd1 : ∀ k < (ms[0]!).shape.val, crd2idxMod (ms.take 1) k = k * (ms[0]!).stride.val := by
    intro k hk
    rw [ht1, crd2idxMod_cons, Nat.mod_eq_of_lt hk]
    simp [crd2idxMod, crd2idxModPrefix]
  constructor
  · rintro ⟨i, j, hi, hj, h | h⟩
    · rw [hsz1] at hi hj
      rw [hcrd1 i hi, hcrd1 j hj] at h
      have hij : i ≤ j := by
        by_contra hlt
        have : j * (ms[0]!).stride.val < i * (ms[0]!).stride.val :=
          Nat.mul_lt_mul_of_pos_right (by omega) hs0
        omega
      have hdist : dist = (j - i) * (ms[0]!).stride.val := by
        rw [Nat.sub_mul]; omega
      refine ⟨?_, ⟨j - i, by rw [hdist, Nat.mul_comm]⟩⟩
      rw [hdist]
      exact Nat.mul_le_mul_right _ (by omega)
    · rw [hsz1] at hi hj
      rw [hcrd1 i hi, hcrd1 j hj] at h
      have hji : j ≤ i := by
        by_contra hlt
        have : i * (ms[0]!).stride.val < j * (ms[0]!).stride.val :=
          Nat.mul_lt_mul_of_pos_right (by omega) hs0
        omega
      have hdist : dist = (i - j) * (ms[0]!).stride.val := by
        rw [Nat.sub_mul]; omega
      refine ⟨?_, ⟨i - j, by rw [hdist, Nat.mul_comm]⟩⟩
      rw [hdist]
      exact Nat.mul_le_mul_right _ (by omega)
  · rintro ⟨hle, ⟨k, hk⟩⟩
    have hkl : k ≤ (ms[0]!).shape.val - 1 := by
      have : k * (ms[0]!).stride.val ≤ ((ms[0]!).shape.val - 1) * (ms[0]!).stride.val := by
        rw [Nat.mul_comm]; omega
      exact Nat.le_of_mul_le_mul_right this hs0
    have hk_lt : k < (ms[0]!).shape.val := by unfold ModeOk at hm0; omega
    refine ⟨0, k, by rw [hsz1]; exact hm0, by rw [hsz1]; exact hk_lt, Or.inl ?_⟩
    rw [hcrd1 0 hm0, hcrd1 k hk_lt, Nat.zero_mul, Nat.zero_add, hk, Nat.mul_comm]

private theorem hasOffsetDiff_succ (ms : List layout.Mode) (n dist : ℕ)
    (hn : n < ms.length) (hok : ∀ m ∈ ms.take (n + 1), ModeOk m) :
    HasOffsetDiff ms (n + 1) dist ↔
      ∃ k < (ms[n]!).shape.val,
        HasOffsetDiff ms n ((dist - k * (ms[n]!).stride.val) + (k * (ms[n]!).stride.val - dist)) ∨
        (0 < k * (ms[n]!).stride.val ∧
          dist + k * (ms[n]!).stride.val ≤ modeListSpanSum (ms.take n) ∧
          HasOffsetDiff ms n (dist + k * (ms[n]!).stride.val)) := by
  have htake : ms.take (n + 1) = ms.take n ++ [ms[n]!] := by
    rw [List.take_succ_eq_append_getElem hn, getElem!_pos ms n hn]
  have hok_pre : ∀ m ∈ ms.take n, ModeOk m := fun m hm =>
    hok m (by rw [htake]; exact List.mem_append_left _ hm)
  have hm_ok : ModeOk (ms[n]!) := hok _ (by rw [htake]; exact List.mem_append_right _ (List.mem_singleton_self _))
  set P := modeListSize (ms.take n)
  have hP_pos : 0 < P := modeListSize_pos_of_ok _ hok_pre
  have hsz_succ : modeListSize (ms.take (n + 1)) = P * (ms[n]!).shape.val := by
    rw [htake, modeListSize_append]
  have hcrd_split : ∀ x < P * (ms[n]!).shape.val,
      crd2idxMod (ms.take (n + 1)) x =
        crd2idxMod (ms.take n) (x % P) + (x / P) * (ms[n]!).stride.val := by
    intro x hx
    rw [htake, crd2idxMod_append, crd2idxMod_mod_size (ms.take n) x hok_pre,
      Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul hx)]
  constructor
  · rintro ⟨i, j, hi, hj, hdiff⟩
    rw [hsz_succ] at hi hj
    rw [hcrd_split i hi, hcrd_split j hj] at hdiff
    set a := i / P
    set b := j / P
    set ip := i % P
    set jp := j % P
    have ha : a < (ms[n]!).shape.val := Nat.div_lt_of_lt_mul hi
    have hb : b < (ms[n]!).shape.val := Nat.div_lt_of_lt_mul hj
    have hip : ip < P := Nat.mod_lt i hP_pos
    have hjp : jp < P := Nat.mod_lt j hP_pos
    set k := (a - b) + (b - a)
    have hk : k < (ms[n]!).shape.val := by
      rcases Nat.le_total a b with h | h
      · have hke : k = b - a := by
          dsimp only [k]; rw [Nat.sub_eq_zero_of_le h, Nat.zero_add]
        rw [hke]; exact lt_of_le_of_lt (Nat.sub_le b a) hb
      · have hke : k = a - b := by
          dsimp only [k]; rw [Nat.sub_eq_zero_of_le h, Nat.add_zero]
        rw [hke]; exact lt_of_le_of_lt (Nat.sub_le a b) ha
    refine ⟨k, hk, ?_⟩
    set s := (ms[n]!).stride.val
    set ei := crd2idxMod (ms.take n) ip
    set ej := crd2idxMod (ms.take n) jp
    have hei_le : ei ≤ modeListSpanSum (ms.take n) := crd2idxMod_le_spanSum _ ip hok_pre
    have hej_le : ej ≤ modeListSpanSum (ms.take n) := crd2idxMod_le_spanSum _ jp hok_pre
    have hcase : ∀ (a1 b1 : ℕ) (e1 e2 : ℕ),
        e1 ≤ modeListSpanSum (ms.take n) → e2 ≤ modeListSpanSum (ms.take n) →
        HasOffsetDiff ms n ((e1 - e2) + (e2 - e1)) →
        e1 + a1 * s + dist = e2 + b1 * s →
        HasOffsetDiff ms n ((dist - ((a1 - b1) + (b1 - a1)) * s) + (((a1 - b1) + (b1 - a1)) * s - dist)) ∨
        (0 < ((a1 - b1) + (b1 - a1)) * s ∧
          dist + ((a1 - b1) + (b1 - a1)) * s ≤ modeListSpanSum (ms.take n) ∧
          HasOffsetDiff ms n (dist + ((a1 - b1) + (b1 - a1)) * s)) := by
      intro a1 b1 e1 e2 he1 he2 hprev heq
      by_cases hab : a1 ≤ b1
      · have hks : ((a1 - b1) + (b1 - a1)) * s = b1 * s - a1 * s := by
          have : (a1 - b1) + (b1 - a1) = b1 - a1 := by omega
          rw [this, Nat.sub_mul]
        have hale : a1 * s ≤ b1 * s := Nat.mul_le_mul_right s hab
        left
        have hEq : (dist - ((a1 - b1) + (b1 - a1)) * s) + (((a1 - b1) + (b1 - a1)) * s - dist) =
            (e1 - e2) + (e2 - e1) := by omega
        rwa [hEq]
      · have hba : b1 ≤ a1 := by omega
        have hks : ((a1 - b1) + (b1 - a1)) * s = a1 * s - b1 * s := by
          have : (a1 - b1) + (b1 - a1) = a1 - b1 := by omega
          rw [this, Nat.sub_mul]
        have hble : b1 * s ≤ a1 * s := Nat.mul_le_mul_right s hba
        by_cases hks0 : ((a1 - b1) + (b1 - a1)) * s = 0
        · left
          have hEq : (dist - ((a1 - b1) + (b1 - a1)) * s) + (((a1 - b1) + (b1 - a1)) * s - dist) =
              (e1 - e2) + (e2 - e1) := by omega
          rwa [hEq]
        · right
          have hEq : dist + ((a1 - b1) + (b1 - a1)) * s = (e1 - e2) + (e2 - e1) := by omega
          refine ⟨by omega, by omega, by rwa [hEq]⟩
    have hprev_ij : HasOffsetDiff ms n ((ei - ej) + (ej - ei)) := by
      by_cases h : ej ≤ ei
      · exact ⟨jp, ip, hjp, hip, Or.inl (by omega)⟩
      · exact ⟨ip, jp, hip, hjp, Or.inl (by omega)⟩
    have hprev_ji : HasOffsetDiff ms n ((ej - ei) + (ei - ej)) := by
      have : (ej - ei) + (ei - ej) = (ei - ej) + (ej - ei) := by omega
      rwa [this]
    rcases hdiff with h1 | h1
    · exact hcase a b ei ej hei_le hej_le hprev_ij h1
    · have hkcomm : (b - a) + (a - b) = k := by omega
      have := hcase b a ej ei hej_le hei_le hprev_ji h1
      rwa [hkcomm] at this
  · rintro ⟨k, hk, hbr | ⟨_, _, hbr⟩⟩
    · obtain ⟨ip, jp, hip, hjp, h | h⟩ := hbr
      · by_cases hd : k * (ms[n]!).stride.val ≤ dist
        · refine ⟨ip, jp + k * P, by rw [hsz_succ]; exact lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok),
            by rw [hsz_succ]
               have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
               rw [Nat.succ_mul] at this
               have := Nat.mul_comm P (ms[n]!).shape.val
               omega, Or.inl ?_⟩
          have hip_lt : ip < P * (ms[n]!).shape.val :=
            lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok)
          have hjk_lt : jp + k * P < P * (ms[n]!).shape.val := by
            have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
            rw [Nat.succ_mul] at this
            have := Nat.mul_comm P (ms[n]!).shape.val; omega
          rw [hcrd_split ip hip_lt, hcrd_split (jp + k * P) hjk_lt,
            Nat.mod_eq_of_lt hip, Nat.div_eq_of_lt hip, Nat.zero_mul, Nat.add_zero,
            Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hjp,
            Nat.add_mul_div_right jp k hP_pos, Nat.div_eq_of_lt hjp, Nat.zero_add]
          omega
        · refine ⟨jp, ip + k * P, by rw [hsz_succ]; exact lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok),
            by rw [hsz_succ]
               have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
               rw [Nat.succ_mul] at this
               have := Nat.mul_comm P (ms[n]!).shape.val
               omega, Or.inl ?_⟩
          have hjp_lt : jp < P * (ms[n]!).shape.val :=
            lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok)
          have hik_lt : ip + k * P < P * (ms[n]!).shape.val := by
            have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
            rw [Nat.succ_mul] at this
            have := Nat.mul_comm P (ms[n]!).shape.val; omega
          rw [hcrd_split jp hjp_lt, hcrd_split (ip + k * P) hik_lt,
            Nat.mod_eq_of_lt hjp, Nat.div_eq_of_lt hjp, Nat.zero_mul, Nat.add_zero,
            Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hip,
            Nat.add_mul_div_right ip k hP_pos, Nat.div_eq_of_lt hip, Nat.zero_add]
          omega
      · by_cases hd : k * (ms[n]!).stride.val ≤ dist
        · refine ⟨jp, ip + k * P, by rw [hsz_succ]; exact lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok),
            by rw [hsz_succ]
               have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
               rw [Nat.succ_mul] at this
               have := Nat.mul_comm P (ms[n]!).shape.val
               omega, Or.inl ?_⟩
          have hjp_lt : jp < P * (ms[n]!).shape.val :=
            lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok)
          have hik_lt : ip + k * P < P * (ms[n]!).shape.val := by
            have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
            rw [Nat.succ_mul] at this
            have := Nat.mul_comm P (ms[n]!).shape.val; omega
          rw [hcrd_split jp hjp_lt, hcrd_split (ip + k * P) hik_lt,
            Nat.mod_eq_of_lt hjp, Nat.div_eq_of_lt hjp, Nat.zero_mul, Nat.add_zero,
            Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hip,
            Nat.add_mul_div_right ip k hP_pos, Nat.div_eq_of_lt hip, Nat.zero_add]
          omega
        · refine ⟨ip, jp + k * P, by rw [hsz_succ]; exact lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok),
            by rw [hsz_succ]
               have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
               rw [Nat.succ_mul] at this
               have := Nat.mul_comm P (ms[n]!).shape.val
               omega, Or.inl ?_⟩
          have hip_lt : ip < P * (ms[n]!).shape.val :=
            lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok)
          have hjk_lt : jp + k * P < P * (ms[n]!).shape.val := by
            have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
            rw [Nat.succ_mul] at this
            have := Nat.mul_comm P (ms[n]!).shape.val; omega
          rw [hcrd_split ip hip_lt, hcrd_split (jp + k * P) hjk_lt,
            Nat.mod_eq_of_lt hip, Nat.div_eq_of_lt hip, Nat.zero_mul, Nat.add_zero,
            Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hjp,
            Nat.add_mul_div_right jp k hP_pos, Nat.div_eq_of_lt hjp, Nat.zero_add]
          omega
    · obtain ⟨ip, jp, hip, hjp, h | h⟩ := hbr
      · refine ⟨ip + k * P, jp,
          by rw [hsz_succ]
             have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
             rw [Nat.succ_mul] at this
             have := Nat.mul_comm P (ms[n]!).shape.val; omega,
          by rw [hsz_succ]; exact lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok), Or.inl ?_⟩
        have hjp_lt : jp < P * (ms[n]!).shape.val :=
          lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok)
        have hik_lt : ip + k * P < P * (ms[n]!).shape.val := by
          have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
          rw [Nat.succ_mul] at this
          have := Nat.mul_comm P (ms[n]!).shape.val; omega
        rw [hcrd_split (ip + k * P) hik_lt, hcrd_split jp hjp_lt,
          Nat.mod_eq_of_lt hjp, Nat.div_eq_of_lt hjp, Nat.zero_mul, Nat.add_zero,
          Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hip,
          Nat.add_mul_div_right ip k hP_pos, Nat.div_eq_of_lt hip, Nat.zero_add]
        omega
      · refine ⟨jp + k * P, ip,
          by rw [hsz_succ]
             have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
             rw [Nat.succ_mul] at this
             have := Nat.mul_comm P (ms[n]!).shape.val; omega,
          by rw [hsz_succ]; exact lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok), Or.inl ?_⟩
        have hip_lt : ip < P * (ms[n]!).shape.val :=
          lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok)
        have hjk_lt : jp + k * P < P * (ms[n]!).shape.val := by
          have : (k + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
          rw [Nat.succ_mul] at this
          have := Nat.mul_comm P (ms[n]!).shape.val; omega
        rw [hcrd_split (jp + k * P) hjk_lt, hcrd_split ip hip_lt,
          Nat.mod_eq_of_lt hip, Nat.div_eq_of_lt hip, Nat.zero_mul, Nat.add_zero,
          Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hjp,
          Nat.add_mul_div_right jp k hP_pos, Nat.div_eq_of_lt hjp, Nat.zero_add]
        omega

private theorem layoutInjective_of_modeEquiv {l₁ l₂ : List layout.Mode} (h : ModeEquiv l₁ l₂) :
    LayoutInjective l₁ ↔ LayoutInjective l₂ := by
  obtain ⟨σ, τ, hσ, hτ⟩ := h
  constructor
  · intro hinj i j hi hj hcrd
    have hti := hτ i hi
    have htj := hτ j hj
    have hci := (hσ (τ i) hti.1).2.2
    have hcj := (hσ (τ j) htj.1).2.2
    rw [hti.2] at hci
    rw [htj.2] at hcj
    have heq := hinj (τ i) (τ j) hti.1 htj.1 (hci.symm.trans (hcrd.trans hcj))
    rw [← hti.2, ← htj.2, heq]
  · intro hinj i j hi hj hcrd
    have hsi := hσ i hi
    have hsj := hσ j hj
    have heq := hinj (σ i) (σ j) hsi.1 hsj.1 (hsi.2.2.trans (hcrd.trans hsj.2.2.symm))
    rw [← hsi.2.1, ← hsj.2.1, heq]

private theorem layoutInjective_take_succ (ms : List layout.Mode) (n : ℕ)
    (hn : n < ms.length) (hok : ∀ m ∈ ms.take (n + 1), ModeOk m) :
    LayoutInjective (ms.take (n + 1)) ↔
      LayoutInjective (ms.take n) ∧
        ∀ delta, 1 ≤ delta → delta < (ms[n]!).shape.val →
          ¬HasOffsetDiff ms n (delta * (ms[n]!).stride.val) := by
  have htake : ms.take (n + 1) = ms.take n ++ [ms[n]!] := by
    rw [List.take_succ_eq_append_getElem hn, getElem!_pos ms n hn]
  have hok_pre : ∀ m ∈ ms.take n, ModeOk m := fun m hm =>
    hok m (by rw [htake]; exact List.mem_append_left _ hm)
  have hm_ok : ModeOk (ms[n]!) := hok _ (by rw [htake]; exact List.mem_append_right _ (List.mem_singleton_self _))
  set P := modeListSize (ms.take n)
  have hP_pos : 0 < P := modeListSize_pos_of_ok _ hok_pre
  have hsz_succ : modeListSize (ms.take (n + 1)) = P * (ms[n]!).shape.val := by
    rw [htake, modeListSize_append]
  have hcrd_split : ∀ x < P * (ms[n]!).shape.val,
      crd2idxMod (ms.take (n + 1)) x =
        crd2idxMod (ms.take n) (x % P) + (x / P) * (ms[n]!).stride.val := by
    intro x hx
    rw [htake, crd2idxMod_append, crd2idxMod_mod_size (ms.take n) x hok_pre,
      Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul hx)]
  constructor
  · intro hinj
    refine ⟨fun i j hi hj hcrd => ?_, fun delta hd1 hdlt hdiff => ?_⟩
    · have hi' : i < P * (ms[n]!).shape.val := lt_of_lt_of_le hi (Nat.le_mul_of_pos_right P hm_ok)
      have hj' : j < P * (ms[n]!).shape.val := lt_of_lt_of_le hj (Nat.le_mul_of_pos_right P hm_ok)
      apply hinj i j (by rwa [hsz_succ]) (by rwa [hsz_succ])
      rw [hcrd_split i hi', hcrd_split j hj',
        Nat.mod_eq_of_lt hi, Nat.div_eq_of_lt hi, Nat.mod_eq_of_lt hj, Nat.div_eq_of_lt hj, hcrd]
    · rcases hdiff with ⟨ip, jp, hip, hjp, hd | hd⟩
      · have hip' : ip < P * (ms[n]!).shape.val := lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok)
        have hjp' : jp < P * (ms[n]!).shape.val := lt_of_lt_of_le hjp (Nat.le_mul_of_pos_right P hm_ok)
        have hik' : ip + delta * P < P * (ms[n]!).shape.val := by
          have : (delta + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
          rw [Nat.succ_mul] at this
          have := Nat.mul_comm P (ms[n]!).shape.val; omega
        have hcol : crd2idxMod (ms.take (n + 1)) (ip + delta * P) = crd2idxMod (ms.take (n + 1)) jp := by
          rw [hcrd_split (ip + delta * P) hik', hcrd_split jp hjp',
            Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hip,
            Nat.add_mul_div_right ip delta hP_pos, Nat.div_eq_of_lt hip, Nat.zero_add,
            Nat.mod_eq_of_lt hjp, Nat.div_eq_of_lt hjp, Nat.zero_mul, Nat.add_zero]
          exact hd
        have heq := hinj (ip + delta * P) jp (by rwa [hsz_succ]) (by rwa [hsz_succ]) hcol
        have : delta * P ≥ P := by
          calc delta * P ≥ 1 * P := Nat.mul_le_mul_right P hd1
            _ = P := Nat.one_mul P
        omega
      · have hip' : ip < P * (ms[n]!).shape.val := lt_of_lt_of_le hip (Nat.le_mul_of_pos_right P hm_ok)
        have hjk' : jp + delta * P < P * (ms[n]!).shape.val := by
          have : (delta + 1) * P ≤ (ms[n]!).shape.val * P := Nat.mul_le_mul_right P (by omega)
          rw [Nat.succ_mul] at this
          have := Nat.mul_comm P (ms[n]!).shape.val; omega
        have hcol : crd2idxMod (ms.take (n + 1)) (jp + delta * P) = crd2idxMod (ms.take (n + 1)) ip := by
          rw [hcrd_split (jp + delta * P) hjk', hcrd_split ip hip',
            Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hjp,
            Nat.add_mul_div_right jp delta hP_pos, Nat.div_eq_of_lt hjp, Nat.zero_add,
            Nat.mod_eq_of_lt hip, Nat.div_eq_of_lt hip, Nat.zero_mul, Nat.add_zero]
          exact hd
        have heq := hinj (jp + delta * P) ip (by rwa [hsz_succ]) (by rwa [hsz_succ]) hcol
        have : delta * P ≥ P := by
          calc delta * P ≥ 1 * P := Nat.mul_le_mul_right P hd1
            _ = P := Nat.one_mul P
        omega
  · rintro ⟨hinj_pre, hno_ov⟩ i j hi hj hcrd
    rw [hsz_succ] at hi hj
    rw [hcrd_split i hi, hcrd_split j hj] at hcrd
    set a := i / P
    set b := j / P
    set ip := i % P
    set jp := j % P
    have ha : a < (ms[n]!).shape.val := Nat.div_lt_of_lt_mul hi
    have hb : b < (ms[n]!).shape.val := Nat.div_lt_of_lt_mul hj
    have hip : ip < P := Nat.mod_lt i hP_pos
    have hjp : jp < P := Nat.mod_lt j hP_pos
    rcases lt_trichotomy a b with hab | hab | hab
    · exfalso
      apply hno_ov (b - a) (Nat.sub_pos_of_lt hab) (lt_of_le_of_lt (Nat.sub_le b a) hb)
      refine ⟨jp, ip, hjp, hip, Or.inl ?_⟩
      rw [Nat.sub_mul]
      have : a * (ms[n]!).stride.val ≤ b * (ms[n]!).stride.val :=
        Nat.mul_le_mul_right _ (Nat.le_of_lt hab)
      omega
    · have hmod_eq : ip = jp := hinj_pre ip jp hip hjp (by rw [hab] at hcrd; omega)
      have hi_sp := Nat.div_add_mod i P
      have hj_sp := Nat.div_add_mod j P
      rw [← hi_sp, ← hj_sp, show i / P = j / P from hab, show i % P = j % P from hmod_eq]
    · exfalso
      apply hno_ov (a - b) (Nat.sub_pos_of_lt hab) (lt_of_le_of_lt (Nat.sub_le a b) ha)
      refine ⟨ip, jp, hip, hjp, Or.inl ?_⟩
      rw [Nat.sub_mul]
      have : b * (ms[n]!).stride.val ≤ a * (ms[n]!).stride.val :=
        Nat.mul_le_mul_right _ (Nat.le_of_lt hab)
      omega

private theorem dvd_mul_iff_div_gcd_dvd {a b d : ℕ} (ha : 0 < a) :
    a ∣ d * b ↔ (a / Nat.gcd a b) ∣ d := by
  set g := Nat.gcd a b
  have hg_pos : 0 < g := Nat.gcd_pos_of_pos_left b ha
  have hg_a : g ∣ a := Nat.gcd_dvd_left a b
  have hg_b : g ∣ b := Nat.gcd_dvd_right a b
  have hcop : Nat.Coprime (a / g) (b / g) := Nat.coprime_div_gcd_div_gcd hg_pos
  have ha_eq : a = g * (a / g) := (Nat.mul_div_cancel' hg_a).symm
  have hb_eq : b = g * (b / g) := (Nat.mul_div_cancel' hg_b).symm
  constructor
  · intro h
    rw [ha_eq, hb_eq, ← Nat.mul_assoc, Nat.mul_comm d g, Nat.mul_assoc] at h
    have h' : (a / g) ∣ d * (b / g) := (Nat.mul_dvd_mul_iff_left hg_pos).mp h
    exact hcop.dvd_of_dvd_mul_right h'
  · intro h
    rw [ha_eq, hb_eq, ← Nat.mul_assoc, Nat.mul_comm d g, Nat.mul_assoc]
    exact Nat.mul_dvd_mul_left g (dvd_mul_of_dvd_left h _)

/-! ## `gcd`, `reaches`, `reaches_range`, `overlaps`, `is_injective` -/

private theorem flat_layout_gcd_spec (a b : U64) :
    layout.FlatLayout.gcd a b ⦃ g => g.val = Nat.gcd a.val b.val ⦄ := by
  unfold layout.FlatLayout.gcd layout.FlatLayout.gcd_loop
  apply loop.spec_decr_nat
    (fun st : U64 × U64 => st.2.val)
    (fun st => Nat.gcd st.1.val st.2.val = Nat.gcd a.val b.val)
  · rintro ⟨x, y⟩ hinv
    dsimp only at hinv ⊢
    unfold layout.FlatLayout.gcd_loop.body
    by_cases hy0 : y = 0#u64
    · simp only [hy0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      rw [← hinv, hy0]
      simp
    · have hy_ne : (y != 0#u64) = true := by simp [bne_iff_ne, hy0]
      have hy_pos : 0 < y.val := by
        by_contra h0; apply hy0; apply UScalar.eq_of_val_eq; change y.val = 0; omega
      have hy_nz : y.val ≠ 0 := by omega
      simp only [hy_ne, ↓reduceIte]
      step as ⟨rem, hrem⟩
      refine ⟨?_, ?_⟩
      · rw [hrem, ← hinv, Nat.gcd_comm y.val (x.val % y.val), ← Nat.gcd_rec y.val x.val, Nat.gcd_comm]
      · rw [hrem]
        exact Nat.mod_lt x.val hy_pos
  · rfl

private theorem reaches_spec_aux :
    ∀ (e : ℕ) (modes : Slice layout.Mode) (end_ : Std.Usize) (span distance : U64),
      end_.val = e →
      e ≤ modes.val.length →
      (∀ j < e, ModeOk (modes.val[j]!) ∧ 0 < (modes.val[j]!).stride.val) →
      span.val = modeListSpanSum (modes.val.take e) →
      layout.FlatLayout.reaches modes end_ span distance ⦃ b =>
        b = true ↔ HasOffsetDiff modes.val e distance.val ⦄ := by
  intro e
  induction e with
  | zero =>
    intro modes end_ span distance hend _ _ _
    rw [layout.FlatLayout.reaches]
    by_cases hd0 : distance = 0#u64
    · simp only [hd0, ↓reduceIte, WP.spec_ok]
      change True ↔ HasOffsetDiff modes.val 0 0
      rw [hasOffsetDiff_of_end_zero]; simp
    · have hd_ne : distance.val ≠ 0 := fun h => hd0 (UScalar.eq_of_val_eq h)
      have he0 : end_ = 0#usize := UScalar.eq_of_val_eq hend
      simp only [hd0, he0, ↓reduceIte, WP.spec_ok]
      rw [hasOffsetDiff_of_end_zero]; simp [hd_ne]
  | succ next ih =>
    intro modes end_ span distance hend hle hall hspan
    have hok_take : ∀ m ∈ modes.val.take (next + 1), ModeOk m := fun m hm => by
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hm
      have hlt : j < next + 1 := by rw [List.length_take] at hj; omega
      have hj_m : j < modes.val.length := by omega
      have := (hall j hlt).1
      rwa [getElem!_pos modes.val j hj_m, ← List.getElem_take (i := j) (j := next + 1)] at this
    rw [layout.FlatLayout.reaches]
    by_cases hd0 : distance = 0#u64
    · simp only [hd0, ↓reduceIte, WP.spec_ok]
      change True ↔ HasOffsetDiff modes.val (next + 1) 0
      simp [hasOffsetDiff_zero modes.val (next + 1) hok_take]
    · have hd_pos : 0 < distance.val := by
        by_contra h0; apply hd0; apply UScalar.eq_of_val_eq; change distance.val = 0; omega
      have he_ne : end_ ≠ 0#usize := fun h => by
        have : end_.val = 0 := by rw [h]; rfl
        omega
      simp only [hd0, he_ne, ↓reduceIte]
      by_cases hgt : distance > span
      · have hdg : span.val < distance.val := (UScalar.lt_equiv span distance).mp hgt
        simp only [hgt, ↓reduceIte, WP.spec_ok]
        simp only [Bool.false_eq_true, false_iff]
        intro hdiff
        have := hasOffsetDiff_le_span modes.val (next + 1) distance.val hok_take hdiff
        omega
      · have hd_le : distance.val ≤ span.val := by
          have := mt (UScalar.lt_equiv span distance).mpr hgt; omega
        simp only [hgt, ↓reduceIte]
        have hsub_ok : 1 ≤ end_.val := by omega
        step as ⟨next_u, hnext_u⟩
        have hnext_val : next_u.val = next := by omega
        have hidx_lt : next_u.val < modes.val.length := by omega
        step with Slice.index_usize_spec as ⟨m, hm⟩
        have hm_get : modes.val[next]! = m := by
          have h1 : modes.val[next]! = modes.val[next_u.val]! := by rw [hnext_val]
          rw [h1, getElem!_pos modes.val next_u.val hidx_lt, hm]
        have ⟨hm_ok, hm_str⟩ := hall next (Nat.lt_succ_self next)
        rw [hm_get] at hm_ok hm_str
        by_cases hn0 : next_u = 0#usize
        · have hnext0 : next = 0 := by
            have : next_u.val = 0 := by rw [hn0]; rfl
            omega
          subst hnext0
          simp only [hn0, ↓reduceIte]
          apply WP.spec_mono (core.num.U64.is_multiple_of.spec distance m.stride)
          intro b hb
          have hspan1 : span.val = (m.shape.val - 1) * m.stride.val := by
            rw [hspan, modeListSpanSum_take_succ modes.val (by omega), hm_get]
            simp [modeListSpanSum]
          rw [hasOffsetDiff_one modes.val distance.val (by omega) (by rwa [hm_get]) (by rwa [hm_get]),
            hm_get]
          constructor
          · intro hbt
            have hmod : distance.val % m.stride.val = 0 := by simpa [hbt] using hb
            exact ⟨by omega, Nat.dvd_of_mod_eq_zero hmod⟩
          · rintro ⟨_, hdvd⟩
            exact hb.mpr (Nat.mod_eq_zero_of_dvd hdvd)
        · have hnext_pos : 0 < next := by
            by_contra h0; apply hn0; apply UScalar.eq_of_val_eq; change next_u.val = 0; omega
          simp only [hn0, ↓reduceIte]
          have hm_ge1 : 1 ≤ m.shape.val := hm_ok
          step as ⟨m_last, hm_last⟩
          have hspan_split : span.val = modeListSpanSum (modes.val.take next) + (m.shape.val - 1) * m.stride.val := by
            rw [hspan, modeListSpanSum_take_succ modes.val (by omega), hm_get]
          have hm_span_le : (m.shape.val - 1) * m.stride.val ≤ span.val := by omega
          have hmul_fit : m_last.val * m.stride.val ≤ U64.max := by
            have hsp_u64 : span.val ≤ U64.max := u64_le_max span
            rw [hm_last]; omega
          step as ⟨m_span, hm_span⟩
          have hsub_span : m_span.val ≤ span.val := by rw [hm_span, hm_last]; omega
          step as ⟨rest, hrest⟩
          have hrest_eq : rest.val = modeListSpanSum (modes.val.take next) := by
            rw [hrest, hm_span, hm_last]; omega
          simp only [lift, bind_ok]
          set diff_sub := core.num.U64.saturating_sub distance rest
          have hdiff_sub : diff_sub.val = distance.val - rest.val :=
            u64_saturating_sub_val distance rest
          have hm_str_nz : m.stride.val ≠ 0 := by omega
          step as ⟨low, hlow⟩
          have hsat_add : (core.num.U64.saturating_add distance rest).val = min U64.max (distance.val + rest.val) :=
            u64_saturating_add_val distance rest
          set sum_add := core.num.U64.saturating_add distance rest
          step as ⟨hi_div, hhi_div⟩
          have hhigh_eq : (core.cmp.impls.OrdU64.min hi_div m_last).val =
              min hi_div.val m_last.val := u64_min_val hi_div m_last
          set high := core.cmp.impls.OrdU64.min hi_div m_last
          have hhigh_le : high.val ≤ m.shape.val - 1 := by
            rw [hhigh_eq, hm_last]; exact Nat.min_le_right _ _
          have hrange : ∀ (w : ℕ) (lo hi : U64),
              hi.val - lo.val ≤ w →
              hi.val ≤ m.shape.val - 1 →
              layout.FlatLayout.reaches_range modes next_u rest distance lo hi ⦃ b =>
                b = true ↔
                  ∃ k, lo.val ≤ k ∧ k ≤ hi.val ∧
                    (HasOffsetDiff modes.val next ((distance.val - k * m.stride.val) + (k * m.stride.val - distance.val)) ∨
                     (0 < k * m.stride.val ∧ distance.val + k * m.stride.val ≤ rest.val ∧
                       HasOffsetDiff modes.val next (distance.val + k * m.stride.val))) ⦄ := by
            intro w
            induction w using Nat.strong_induction_on with
            | ind w ihw =>
              intro lo hi hw hhi_le
              rw [layout.FlatLayout.reaches_range]
              by_cases hgt_lh : lo > hi
              · have hlg : hi.val < lo.val := (UScalar.lt_equiv hi lo).mp hgt_lh
                simp only [hgt_lh, ↓reduceIte, WP.spec_ok]
                simp only [Bool.false_eq_true, false_iff]
                rintro ⟨k, hk1, hk2, _⟩; omega
              · have hle_lh : lo.val ≤ hi.val := by
                  have := mt (UScalar.lt_equiv hi lo).mpr hgt_lh; omega
                simp only [hgt_lh, ↓reduceIte]
                by_cases hlt_lh : lo < hi
                · have hlt_v : lo.val < hi.val := (UScalar.lt_equiv lo hi).mp hlt_lh
                  simp only [hlt_lh, ↓reduceIte]
                  step as ⟨span_lh, hspan_lh⟩
                  step as ⟨half, hhalf⟩
                  have hmid_fit : lo.val + half.val ≤ U64.max := by
                    have hhi_u64 : hi.val ≤ U64.max := u64_le_max hi
                    rw [hhalf, hspan_lh]; omega
                  step as ⟨mid, hmid⟩
                  have hmid_bounds : lo.val ≤ mid.val ∧ mid.val < hi.val := by
                    rw [hmid, hhalf, hspan_lh]; omega
                  apply WP.spec_bind (ihw (mid.val - lo.val) (by omega) lo mid le_rfl (by omega))
                  intro b1 hb1
                  cases b1 with
                  | true =>
                    simp only [↓reduceIte, WP.spec_ok, true_iff]
                    obtain ⟨k, hk1, hk2, hkd⟩ := hb1.mp rfl
                    exact ⟨k, hk1, by omega, hkd⟩
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    have hmid1_fit : mid.val + 1 ≤ U64.max := by
                      have hhi_u64 : hi.val ≤ U64.max := u64_le_max hi
                      omega
                    step as ⟨mid1, hmid1⟩
                    apply WP.spec_mono (ihw (hi.val - mid1.val) (by omega) mid1 hi le_rfl hhi_le)
                    intro b2 hb2
                    rw [hb2]
                    constructor
                    · rintro ⟨k, hk1, hk2, hkd⟩
                      exact ⟨k, by omega, hk2, hkd⟩
                    · rintro ⟨k, hk1, hk2, hkd⟩
                      rcases Nat.lt_or_ge mid.val k with hkm | hkm
                      · exact ⟨k, by omega, hk2, hkd⟩
                      · exact absurd (hb1.mpr ⟨k, hk1, hkm, hkd⟩) (by decide)
                · have heq_lh : lo.val = hi.val := by
                    have := mt (UScalar.lt_equiv lo hi).mpr hlt_lh; omega
                  simp only [hlt_lh, ↓reduceIte]
                  step with Slice.index_usize_spec as ⟨m', hm'⟩
                  have hmm' : m' = m := hm'.trans hm.symm
                  rw [hmm']
                  have hoff_fit : lo.val * m.stride.val ≤ U64.max := by
                    have h1 : lo.val * m.stride.val ≤ (m.shape.val - 1) * m.stride.val :=
                      Nat.mul_le_mul_right _ (by omega)
                    have hsp_u64 : span.val ≤ U64.max := u64_le_max span
                    omega
                  step as ⟨off, hoff⟩
                  have habs_spec : core.num.U64.abs_diff distance off ⦃ d =>
                      d.val = (distance.val - off.val) + (off.val - distance.val) ⦄ := by
                    unfold core.num.U64.abs_diff
                    rw [WP.spec_ok]
                    change ((distance.val - off.val) + (off.val - distance.val)) % 2 ^ 64 = _
                    have hd_u64 : distance.val < 2 ^ 64 := distance.bv.isLt
                    have ho_u64 : off.val < 2 ^ 64 := off.bv.isLt
                    exact Nat.mod_eq_of_lt (by omega)
                  apply WP.spec_bind habs_spec
                  intro d_abs hd_abs
                  apply WP.spec_bind (ih modes next_u rest d_abs hnext_val (by omega)
                    (fun j hj => hall j (by omega)) hrest_eq)
                  intro b1 hb1
                  cases b1 with
                  | true =>
                    simp only [↓reduceIte, WP.spec_ok, true_iff]
                    refine ⟨lo.val, le_rfl, by omega, Or.inl ?_⟩
                    have h1 := hb1.mp rfl
                    rwa [hd_abs, hoff] at h1
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    by_cases hoff_pos : off > 0#u64
                    · have hoff_p : 0 < off.val := (UScalar.lt_equiv 0#u64 off).mp hoff_pos
                      simp only [hoff_pos, ↓reduceIte]
                      by_cases hoff_le : off ≤ rest
                      · have hoff_lr : off.val ≤ rest.val := (UScalar.le_equiv off rest).mp hoff_le
                        simp only [hoff_le, ↓reduceIte]
                        step as ⟨rem_r, hrem_r⟩
                        by_cases hd_le_r : distance ≤ rem_r
                        · have hd_lr : distance.val + off.val ≤ rest.val := by
                            have := (UScalar.le_equiv distance rem_r).mp hd_le_r
                            rw [hrem_r] at this; omega
                          simp only [hd_le_r, ↓reduceIte]
                          have hadd_fit : distance.val + off.val ≤ U64.max := by
                            have hr_u64 : rest.val ≤ U64.max := u64_le_max rest
                            omega
                          step as ⟨d_sum, hd_sum⟩
                          apply WP.spec_mono (ih modes next_u rest d_sum hnext_val (by omega)
                            (fun j hj => hall j (by omega)) hrest_eq)
                          intro b2 hb2
                          rw [hb2, hd_sum, hoff]
                          constructor
                          · intro h2
                            exact ⟨lo.val, le_rfl, by omega, Or.inr ⟨by omega, by omega, h2⟩⟩
                          · rintro ⟨k, hk1, hk2, hbr | ⟨_, _, h2⟩⟩
                            · have hkeq : k = lo.val := by omega
                              subst hkeq
                              exact absurd (hb1.mpr (by rwa [hd_abs, hoff])) (by decide)
                            · have hkeq : k = lo.val := by omega
                              rwa [hkeq] at h2
                        · have hd_gt : rest.val < distance.val + off.val := by
                            have := mt (UScalar.le_equiv distance rem_r).mpr hd_le_r
                            rw [hrem_r] at this; omega
                          simp only [hd_le_r, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
                          rintro ⟨k, hk1, hk2, hbr | ⟨_, hle_s, _⟩⟩
                          · have hkeq : k = lo.val := by omega
                            subst hkeq; exact absurd (hb1.mpr (by rwa [hd_abs, hoff])) (by decide)
                          · have hkeq : k = lo.val := by omega
                            rw [hkeq, ← hoff] at hle_s; omega
                      · have hoff_gt : rest.val < off.val := by
                          have := mt (UScalar.le_equiv off rest).mpr hoff_le; omega
                        simp only [hoff_le, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
                        rintro ⟨k, hk1, hk2, hbr | ⟨_, hle_s, _⟩⟩
                        · have hkeq : k = lo.val := by omega
                          subst hkeq; exact absurd (hb1.mpr (by rwa [hd_abs, hoff])) (by decide)
                        · have hkeq : k = lo.val := by omega
                          rw [hkeq, ← hoff] at hle_s; omega
                    · have hoff0 : off.val = 0 := by
                        have := mt (UScalar.lt_equiv 0#u64 off).mpr hoff_pos
                        change ¬(0 < off.val) at this; omega
                      simp only [hoff_pos, ↓reduceIte, WP.spec_ok, Bool.false_eq_true, false_iff]
                      rintro ⟨k, hk1, hk2, hbr | ⟨hpos_s, _, _⟩⟩
                      · have hkeq : k = lo.val := by omega
                        subst hkeq; exact absurd (hb1.mpr (by rwa [hd_abs, hoff])) (by decide)
                      · have hkeq : k = lo.val := by omega
                        rw [hkeq, ← hoff] at hpos_s; omega
          apply WP.spec_mono (hrange (high.val - low.val) low high le_rfl hhigh_le)
          intro b hb
          rw [hb, hasOffsetDiff_succ modes.val next distance.val (by omega) hok_take, hm_get, ← hrest_eq]
          constructor
          · rintro ⟨k, _, hk2, hkd⟩
            exact ⟨k, by unfold ModeOk at hm_ok; omega, hkd⟩
          · rintro ⟨k, hk_lt, hkd⟩
            have hok_next : ∀ x ∈ modes.val.take next, ModeOk x := fun x hx =>
              hok_take x (by
                rw [List.take_succ_eq_append_getElem (by omega)]
                exact List.mem_append_left _ hx)
            have hlow_eq : low.val = (distance.val - rest.val + m.stride.val - 1) / m.stride.val := by
              rw [hlow, hdiff_sub, Nat.ceilDiv_eq_add_pred_div]
            have hk_bounds : low.val ≤ k ∧ k ≤ high.val := by
              have hkd_le : (distance.val - k * m.stride.val) + (k * m.stride.val - distance.val) ≤ rest.val := by
                rcases hkd with h1 | ⟨_, h2, _⟩
                · have := hasOffsetDiff_le_span modes.val next _ hok_next h1
                  omega
                · omega
              refine ⟨?_, ?_⟩
              · rw [hlow_eq]
                by_cases hsub0 : distance.val ≤ rest.val
                · have h0 : distance.val - rest.val = 0 := Nat.sub_eq_zero_of_le hsub0
                  rw [h0, Nat.zero_add, Nat.div_eq_of_lt (Nat.sub_lt hm_str Nat.one_pos)]
                  exact Nat.zero_le _
                · have hge_mul : distance.val - rest.val ≤ k * m.stride.val := by
                    have hle1 : distance.val - k * m.stride.val ≤ rest.val :=
                      le_trans (Nat.le_add_right _ _) hkd_le
                    exact Nat.sub_le_iff_le_add.mpr (by
                      rw [Nat.add_comm]; exact Nat.sub_le_iff_le_add.mp hle1)
                  have hnum : distance.val - rest.val + m.stride.val - 1 < m.stride.val * (k + 1) := by
                    have h1 : distance.val - rest.val + m.stride.val ≤ k * m.stride.val + m.stride.val :=
                      Nat.add_le_add_right hge_mul m.stride.val
                    have h2 : distance.val - rest.val + m.stride.val - 1 < distance.val - rest.val + m.stride.val :=
                      Nat.sub_lt (Nat.add_pos_right _ hm_str) Nat.one_pos
                    rw [Nat.mul_succ, Nat.mul_comm m.stride.val k]
                    exact lt_of_lt_of_le h2 h1
                  exact Nat.lt_succ_iff.mp (Nat.div_lt_of_lt_mul hnum)
              · rw [hhigh_eq, hm_last, hhi_div, hsat_add]
                apply Nat.le_min.mpr
                refine ⟨?_, Nat.le_sub_one_of_lt hk_lt⟩
                by_cases hfit : distance.val + rest.val ≤ U64.max
                · rw [Nat.min_eq_right hfit]
                  have hks_le : k * m.stride.val ≤ distance.val + rest.val := by
                    have hle2 : k * m.stride.val - distance.val ≤ rest.val :=
                      le_trans (Nat.le_add_left _ _) hkd_le
                    rw [Nat.add_comm]
                    exact Nat.sub_le_iff_le_add.mp hle2
                  have hmul := Nat.div_le_div_right (c := m.stride.val) hks_le
                  rwa [Nat.mul_div_cancel k hm_str] at hmul
                · rw [Nat.min_eq_left (Nat.le_of_not_ge hfit)]
                  have hks_le : k * m.stride.val ≤ U64.max :=
                    le_trans (Nat.mul_le_mul_right _ (Nat.le_sub_one_of_lt hk_lt))
                      (le_trans hm_span_le (u64_le_max span))
                  have hmul := Nat.div_le_div_right (c := m.stride.val) hks_le
                  rwa [Nat.mul_div_cancel k hm_str] at hmul
            exact ⟨k, hk_bounds.1, hk_bounds.2, hkd⟩

private theorem overlaps_spec (modes : Slice layout.Mode) (at_ : Std.Usize) (span : U64)
    (hat_lt : at_.val < modes.val.length)
    (hall : ∀ j ≤ at_.val, ModeOk (modes.val[j]!) ∧ 0 < (modes.val[j]!).stride.val)
    (hspan : span.val = modeListSpanSum (modes.val.take at_.val)) :
    layout.FlatLayout.overlaps modes at_ span ⦃ b =>
      b = true ↔
        ∃ delta, 1 ≤ delta ∧ delta < (modes.val[at_.val]!).shape.val ∧
          HasOffsetDiff modes.val at_.val (delta * (modes.val[at_.val]!).stride.val) ⦄ := by
  unfold layout.FlatLayout.overlaps
  step with Slice.index_usize_spec as ⟨mode, hmode⟩
  have hm_get : modes.val[at_.val]! = mode := by rw [getElem!_pos modes.val at_.val hat_lt, hmode]
  have ⟨hm_ok, hm_str⟩ := hall at_.val le_rfl
  rw [hm_get] at hm_ok hm_str
  have hm_str_nz : mode.stride.val ≠ 0 := by omega
  have hm_ge1 : 1 ≤ mode.shape.val := hm_ok
  step as ⟨div_s, hdiv_s⟩
  step as ⟨m_last, hm_last⟩
  simp only [lift, bind_ok]
  set last := core.cmp.impls.OrdU64.min div_s m_last
  have hlast_val : last.val = min (span.val / mode.stride.val) (mode.shape.val - 1) := by
    rw [u64_min_val, hdiv_s, hm_last]
  have hlast_lt_max : last.val < U64.max := by
    have hm_u64 : mode.shape.val ≤ U64.max := u64_le_max mode.shape
    have : last.val ≤ mode.shape.val - 1 := by rw [hlast_val]; exact Nat.min_le_right _ _
    omega
  have hok_take : ∀ x ∈ modes.val.take at_.val, ModeOk x := fun x hx => by
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hx
    have hlt : j < at_.val := by rw [List.length_take] at hj; omega
    have := (hall j (by omega)).1
    rwa [getElem!_pos modes.val j (by omega), ← List.getElem_take (i := j) (j := at_.val)] at this
  have hdelta_le_last : ∀ delta, delta < mode.shape.val →
      HasOffsetDiff modes.val at_.val (delta * mode.stride.val) → delta ≤ last.val := by
    intro delta hdlt hdiff
    have hle := hasOffsetDiff_le_span modes.val at_.val _ hok_take hdiff
    rw [hlast_val]
    apply Nat.le_min.mpr
    refine ⟨?_, by omega⟩
    have hmul := Nat.div_le_div_right (c := mode.stride.val) (by omega : delta * mode.stride.val ≤ span.val)
    rwa [Nat.mul_div_cancel delta hm_str] at hmul
  by_cases hat1 : at_ = 1#usize
  · have hat_v1 : at_.val = 1 := by rw [hat1]; rfl
    simp only [hat1, ↓reduceIte]
    have h0_lt : 0 < modes.val.length := by omega
    step with Slice.index_usize_spec as ⟨m0, hm0⟩
    have hm0_get : modes.val[0]! = m0 := by rw [getElem!_pos modes.val 0 h0_lt, hm0]
    have ⟨hm0_ok, hm0_str⟩ := hall 0 (by omega)
    rw [hm0_get] at hm0_ok hm0_str
    apply WP.spec_bind (flat_layout_gcd_spec m0.stride mode.stride)
    intro g hg
    have hg_pos : 0 < g.val := by rw [hg]; exact Nat.gcd_pos_of_pos_left _ hm0_str
    have hg_nz : g.val ≠ 0 := by omega
    step as ⟨step_d, hstep_d⟩
    have h1_val : (1#usize).val = 1 := rfl
    have hm1 : modes.val[1]! = mode := by rwa [hat_v1] at hm_get
    rw [decide_eq_true_eq, UScalar.le_equiv, h1_val, hm1]
    have hspan1 : span.val = (m0.shape.val - 1) * m0.stride.val := by
      rw [hspan, hat_v1, modeListSpanSum_take_succ modes.val h0_lt, hm0_get]
      simp [modeListSpanSum]
    have hstep_pos : 1 ≤ step_d.val := by
      rw [hstep_d, hg]
      have hle_g : Nat.gcd m0.stride.val mode.stride.val ≤ m0.stride.val :=
        Nat.gcd_le_left _ hm0_str
      have hdiv_pos := Nat.div_pos hle_g (Nat.gcd_pos_of_pos_left _ hm0_str)
      omega
    constructor
    · intro hle_v
      have hle_div : step_d.val ≤ span.val / mode.stride.val := by
        rw [hlast_val] at hle_v; exact le_trans hle_v (Nat.min_le_left _ _)
      have hle_sh : step_d.val ≤ mode.shape.val - 1 := by
        rw [hlast_val] at hle_v; exact le_trans hle_v (Nat.min_le_right _ _)
      refine ⟨step_d.val, hstep_pos, by omega, ?_⟩
      rw [hasOffsetDiff_one modes.val _ h0_lt (by rwa [hm0_get]) (by rwa [hm0_get]), hm0_get]
      refine ⟨?_, ?_⟩
      · have hmul : step_d.val * mode.stride.val ≤ (span.val / mode.stride.val) * mode.stride.val :=
          Nat.mul_le_mul_right _ hle_div
        have hdiv_le : (span.val / mode.stride.val) * mode.stride.val ≤ span.val := by
          rw [Nat.mul_comm]; exact Nat.mul_div_le span.val mode.stride.val
        omega
      · rw [dvd_mul_iff_div_gcd_dvd hm0_str, ← hg, ← hstep_d]
    · rintro ⟨delta, hd1, hdlt, hdiff⟩
      have hd_le_last := hdelta_le_last delta hdlt (by rwa [hat_v1])
      rw [hasOffsetDiff_one modes.val _ h0_lt (by rwa [hm0_get]) (by rwa [hm0_get]), hm0_get] at hdiff
      have hdvd : step_d.val ∣ delta := by
        rw [hstep_d, hg]
        exact (dvd_mul_iff_div_gcd_dvd hm0_str).mp hdiff.2
      have hstep_le_d : step_d.val ≤ delta := Nat.le_of_dvd (by omega) hdvd
      omega
  · simp only [hat1, ↓reduceIte]
    have hloop : layout.FlatLayout.overlaps_loop modes at_ span mode.stride last 1#u64 false ⦃ b =>
        b = true ↔
          ∃ delta, 1 ≤ delta ∧ delta ≤ last.val ∧
            HasOffsetDiff modes.val at_.val (delta * mode.stride.val) ⦄ := by
      unfold layout.FlatLayout.overlaps_loop
      apply loop.spec_decr_nat
        (fun (st : U64 × Bool) => (last.val + 1 - st.1.val) + if st.2 then 0 else 1)
        (fun st =>
          1 ≤ st.1.val ∧ st.1.val ≤ last.val + 1 ∧
          (st.2 = true ↔
            ∃ delta, 1 ≤ delta ∧ delta < st.1.val ∧
              HasOffsetDiff modes.val at_.val (delta * mode.stride.val)))
      · rintro ⟨delta, found⟩ ⟨hd1, hdle, hinv⟩
        dsimp only at hd1 hdle hinv ⊢
        unfold layout.FlatLayout.overlaps_loop.body
        by_cases hle : delta ≤ last
        · have hd_le_v : delta.val ≤ last.val := (UScalar.le_equiv delta last).mp hle
          simp only [hle, ↓reduceIte]
          cases found with
          | true =>
            simp only [↓reduceIte, WP.spec_ok]
            simp only [true_iff]
            obtain ⟨d, hd1', hdlt', hdiff⟩ := hinv.mp rfl
            exact ⟨d, hd1', by omega, hdiff⟩
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            have hmul_fit : delta.val * mode.stride.val ≤ U64.max := by
              have h1 : delta.val ≤ span.val / mode.stride.val := by
                rw [hlast_val] at hd_le_v; exact le_trans hd_le_v (Nat.min_le_left _ _)
              have h2 : delta.val * mode.stride.val ≤ (span.val / mode.stride.val) * mode.stride.val :=
                Nat.mul_le_mul_right _ h1
              have h3 : (span.val / mode.stride.val) * mode.stride.val ≤ span.val := by
                rw [Nat.mul_comm]; exact Nat.mul_div_le span.val mode.stride.val
              have hsp_u64 : span.val ≤ U64.max := u64_le_max span
              omega
            step as ⟨dist_u, hdist_u⟩
            apply WP.spec_bind (reaches_spec_aux at_.val modes at_ span dist_u rfl (by omega)
              (fun j hj => hall j (by omega)) hspan)
            intro found1 hfound1
            have hd1_fit : delta.val + 1 ≤ U64.max := by omega
            step as ⟨delta1, hdelta1⟩
            refine ⟨by omega, by omega, ?_, ?_⟩
            · rw [hfound1, hdist_u]
              constructor
              · intro hdiff
                exact ⟨delta.val, hd1, by omega, hdiff⟩
              · rintro ⟨d, hd1', hdlt', hdiff⟩
                rcases Nat.lt_or_ge d delta.val with hlt | hge
                · exact absurd (hinv.mpr ⟨d, hd1', hlt, hdiff⟩) (by decide)
                · rwa [show delta.val = d by omega]
            · cases found1 <;> simp <;> omega
        · have hd_gt : last.val < delta.val := by
            have := mt (UScalar.le_equiv delta last).mpr hle; omega
          simp only [hle, ↓reduceIte, WP.spec_ok]
          rw [hinv]
          have heq : delta.val = last.val + 1 := by omega
          constructor
          · rintro ⟨d, hd1', hdlt', hdiff⟩; exact ⟨d, hd1', by omega, hdiff⟩
          · rintro ⟨d, hd1', hdle', hdiff⟩; exact ⟨d, hd1', by omega, hdiff⟩
      · refine ⟨by decide, by change 1 ≤ last.val + 1; omega, by simp⟩
    exact WP.spec_mono hloop (fun b hb => by
      rw [hb, hm_get]
      constructor
      · rintro ⟨delta, hd1, hdle, hdiff⟩
        have hle_sh : last.val ≤ mode.shape.val - 1 := by rw [hlast_val]; exact Nat.min_le_right _ _
        exact ⟨delta, hd1, by omega, hdiff⟩
      · rintro ⟨delta, hd1, hdlt, hdiff⟩
        exact ⟨delta, hd1, hdelta_le_last delta hdlt hdiff, hdiff⟩)

/-- `FlatLayout::is_injective` is sound and complete:
- `.Err .ZeroExtent` iff `¬FlatLayoutOk self`;
- `.Err .Overflow` implies `FlatLayoutOk self ∧ U64.max < modeListSpanSum self.modes.val`;
- `.Ok b` implies `FlatLayoutOk self` and `b = true` iff `crd2idx` is injective on `[0, size(self))`. -/
theorem flat_layout_is_injective_spec (self : layout.FlatLayout) :
    layout.FlatLayout.is_injective self ⦃ r =>
      match r with
      | .Err .ZeroExtent => ¬FlatLayoutOk self
      | .Err .Overflow => FlatLayoutOk self ∧ U64.max < modeListSpanSum self.modes.val
      | .Err _ => False
      | .Ok b =>
          FlatLayoutOk self ∧
            (b = true ↔
              ∀ i j, i < modeListSize self.modes.val → j < modeListSize self.modes.val →
                crd2idxPrefix self.modes.val i self.modes.length =
                  crd2idxPrefix self.modes.val j self.modes.length →
                i = j) ⦄ := by
  unfold layout.FlatLayout.is_injective
  apply WP.spec_bind (ordered_modes_spec self)
  intro r hr
  cases r with
  | Err e =>
    obtain ⟨rfl, hbad⟩ := hr
    simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, WP.spec_ok]
    exact hbad
  | Ok act =>
    obtain ⟨hok, _, hgt1, _, _, _, hsp, _, heqv, _⟩ := hr
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok]
    have hact_ok : ∀ m ∈ act.val, ModeOk m := fun m hm => by
      have := hgt1 m hm; unfold ModeOk; omega
    have hself_j : ∀ j < self.modes.val.length, ModeOk (self.modes.val[j]!) := fun j hj => by
      rw [getElem!_pos self.modes.val j hj]; exact hok _ (List.getElem_mem hj)
    have hself_inj_iff :
        (∀ i j, i < modeListSize self.modes.val → j < modeListSize self.modes.val →
          crd2idxPrefix self.modes.val i self.modes.length =
            crd2idxPrefix self.modes.val j self.modes.length → i = j) ↔
        LayoutInjective act.val := by
      rw [← layoutInjective_of_modeEquiv heqv]
      unfold LayoutInjective
      constructor
      · intro h i j hi hj hmod
        apply h i j hi hj
        rwa [← crd2idxMod_eq_crd2idx self.modes.val i hself_j hi,
          ← crd2idxMod_eq_crd2idx self.modes.val j hself_j hj]
      · intro h i j hi hj hcrd
        apply h i j hi hj
        rwa [crd2idxMod_eq_crd2idx self.modes.val i hself_j hi,
          crd2idxMod_eq_crd2idx self.modes.val j hself_j hj]
    have hspan_mono : ∀ k ≤ act.val.length, modeListSpanSum (act.val.take k) ≤ modeListSpanSum act.val := by
      intro k hk
      have hsplit : act.val = act.val.take k ++ act.val.drop k := (List.take_append_drop k act.val).symm
      have hfold : ∀ (l₁ l₂ : List layout.Mode),
          modeListSpanSum (l₁ ++ l₂) = modeListSpanSum l₁ + modeListSpanSum l₂ := by
        intro l₁ l₂
        induction l₂ using List.reverseRecOn with
        | nil => simp [modeListSpanSum]
        | append_singleton ys y ih =>
          rw [← List.append_assoc, modeListSpanSum_append, modeListSpanSum_append, ih, Nat.add_assoc]
      conv_rhs => rw [hsplit, hfold]
      omega
    apply WP.spec_bind (Pₘ := fun (p : Bool × Bool) =>
      (p.2 = true → U64.max < modeListSpanSum act.val) ∧
      (p.2 = false → (p.1 = true ↔ LayoutInjective act.val)))
    · unfold layout.FlatLayout.is_injective_loop
      apply loop.spec_decr_nat
        (fun (st : U64 × Std.Usize × Bool × Bool) =>
          act.val.length - st.2.1.val + (if st.2.2.1 then 1 else 0) + (if st.2.2.2 then 0 else 1))
        (fun st =>
          st.2.1.val ≤ act.val.length ∧
          (st.2.2.2 = true → U64.max < modeListSpanSum act.val) ∧
          (st.2.2.1 = false → st.2.2.2 = false → ¬LayoutInjective act.val) ∧
          (st.2.2.1 = true → st.2.2.2 = false →
            st.1.val = modeListSpanSum (act.val.take st.2.1.val) ∧
            (∀ j < st.2.1.val, 0 < (act.val[j]!).stride.val) ∧
            LayoutInjective (act.val.take st.2.1.val)))
      · rintro ⟨span, i, inj, ovf⟩ ⟨hi_le, hovf, hfalse, htrue⟩
        dsimp only at hi_le hovf hfalse htrue ⊢
        unfold layout.FlatLayout.is_injective_loop.body
        by_cases hlt : i.val < act.val.length
        swap
        · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          have htake : act.val.take i.val = act.val := List.take_of_length_le (by omega)
          refine ⟨hovf, fun hovf_f => ?_⟩
          cases inj with
          | true =>
            simp only [true_iff]
            have := (htrue rfl hovf_f).2.2
            rwa [htake] at this
          | false =>
            simp only [Bool.false_eq_true, false_iff]
            exact hfalse rfl hovf_f
        rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        cases inj with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          exact ⟨hovf, fun hovf_f => by simp [hfalse rfl hovf_f]⟩
        | true =>
          simp only [↓reduceIte]
          cases ovf with
          | true =>
            simp only [↓reduceIte, WP.spec_ok]
            exact ⟨fun _ => hovf rfl, fun h => nomatch h⟩
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            obtain ⟨hspan_eq, hpos_pre, hinj_pre⟩ := htrue rfl rfl
            step with alloc.vec.Vec.index_usize_spec as ⟨mode, hmode⟩
            have hm_get : act.val[i.val]! = mode := by rw [getElem!_pos act.val i.val hlt, hmode]
            have hm_gt1 : 1 < mode.shape.val := hgt1 mode (by rw [hmode]; exact List.getElem_mem hlt)
            have hm_ok : ModeOk mode := by unfold ModeOk; omega
            have hok_succ : ∀ m ∈ act.val.take (i.val + 1), ModeOk m := fun m hm =>
              hact_ok m (List.mem_of_mem_take hm)
            have hnot_inj_all : ¬LayoutInjective (act.val.take (i.val + 1)) → ¬LayoutInjective act.val := by
              intro hnot hall_inj
              apply hnot
              have hsplit : act.val = act.val.take (i.val + 1) ++ act.val.drop (i.val + 1) :=
                (List.take_append_drop (i.val + 1) act.val).symm
              have hdrop_ok : ∀ m ∈ act.val.drop (i.val + 1), ModeOk m := fun m hm =>
                hact_ok m (List.mem_of_mem_drop hm)
              have hdrop_pos : 0 < modeListSize (act.val.drop (i.val + 1)) :=
                modeListSize_pos_of_ok _ hdrop_ok
              intro a b ha hb hcrd
              have ha' : a < modeListSize act.val := by
                rw [hsplit, modeListSize_append_list]
                exact lt_of_lt_of_le ha (Nat.le_mul_of_pos_right _ hdrop_pos)
              have hb' : b < modeListSize act.val := by
                rw [hsplit, modeListSize_append_list]
                exact lt_of_lt_of_le hb (Nat.le_mul_of_pos_right _ hdrop_pos)
              apply hall_inj a b ha' hb'
              rw [hsplit, crd2idxMod_append_list _ _ a hok_succ, crd2idxMod_append_list _ _ b hok_succ,
                Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb, Nat.div_eq_of_lt ha, Nat.div_eq_of_lt hb, hcrd]
            have hstep_add :
                0 < mode.stride.val →
                LayoutInjective (act.val.take (i.val + 1)) →
                (do
                  let i2 ← mode.shape - 1#u64
                  let o ← layout.FlatLayout.add_offset span i2 mode.stride
                  let (i3, b) ←
                    match o with
                    | none => ok (span, true)
                    | some next => ok (next, false)
                  ok (i3, true, b)) ⦃ p =>
                  (p.2.2 = true → U64.max < modeListSpanSum act.val) ∧
                  (p.2.1 = false → p.2.2 = false → ¬LayoutInjective act.val) ∧
                  (p.2.1 = true → p.2.2 = false →
                    p.1.val = modeListSpanSum (act.val.take (i.val + 1)) ∧
                    (∀ j < i.val + 1, 0 < (act.val[j]!).stride.val) ∧
                    LayoutInjective (act.val.take (i.val + 1))) ⦄ := by
              intro hm_str_pos hinj_succ
              have hm_ge1 : 1 ≤ mode.shape.val := by omega
              step as ⟨m_last, hm_last⟩
              apply WP.spec_bind (add_offset_spec span m_last mode.stride)
              intro o ho
              cases o with
              | none =>
                simp only [bind_ok]
                change ok (span, true, true) ⦃ _ ⦄
                rw [WP.spec_ok]
                refine ⟨fun _ => ?_, fun h => (nomatch h), fun _ h => (nomatch h)⟩
                have hgt_max : U64.max < modeListSpanSum (act.val.take (i.val + 1)) := by
                  rw [modeListSpanSum_take_succ act.val hlt, hm_get, ← hspan_eq, ← hm_last]
                  exact ho
                have := hspan_mono (i.val + 1) (by omega)
                omega
              | some next_sp =>
                simp only [bind_ok]
                change ok (next_sp, true, false) ⦃ _ ⦄
                rw [WP.spec_ok]
                refine ⟨fun h => (nomatch h), fun h => (nomatch h), fun _ _ => ⟨?_, fun j hj => ?_, hinj_succ⟩⟩
                · rw [modeListSpanSum_take_succ act.val hlt, hm_get, ← hspan_eq, ← hm_last]; exact ho
                · rcases Nat.lt_or_ge j i.val with hlt_j | hge_j
                  · exact hpos_pre j hlt_j
                  · rw [show j = i.val by omega, hm_get]; exact hm_str_pos
            apply WP.spec_bind (Pₘ := fun (p : U64 × Bool × Bool) =>
              (p.2.2 = true → U64.max < modeListSpanSum act.val) ∧
              (p.2.1 = false → p.2.2 = false → ¬LayoutInjective act.val) ∧
              (p.2.1 = true → p.2.2 = false →
                p.1.val = modeListSpanSum (act.val.take (i.val + 1)) ∧
                (∀ j < i.val + 1, 0 < (act.val[j]!).stride.val) ∧
                LayoutInjective (act.val.take (i.val + 1))))
            · by_cases hstr0 : mode.stride = 0#u64
              · simp only [hstr0, ↓reduceIte, WP.spec_ok]
                refine ⟨fun h => (nomatch h), fun _ _ => hnot_inj_all ?_, fun h => (nomatch h)⟩
                rw [layoutInjective_take_succ act.val i.val hlt hok_succ]
                rintro ⟨_, hno⟩
                apply hno 1 le_rfl (by rw [hm_get]; exact hm_gt1)
                have hstr_v0 : (act.val[i.val]!).stride.val = 0 := by rw [hm_get, hstr0]; rfl
                rw [hstr_v0, Nat.mul_zero]
                exact hasOffsetDiff_zero act.val i.val (fun m hm => hact_ok m (List.mem_of_mem_take hm))
              · have hm_str_pos : 0 < mode.stride.val := by
                  by_contra h0; apply hstr0; apply UScalar.eq_of_val_eq; change mode.stride.val = 0; omega
                simp only [hstr0, ↓reduceIte]
                by_cases hle_sp : mode.stride ≤ span
                · simp only [hle_sp, ↓reduceIte]
                  have hall_i : ∀ j ≤ i.val, ModeOk ((alloc.vec.Vec.deref act).val[j]!) ∧
                      0 < ((alloc.vec.Vec.deref act).val[j]!).stride.val := by
                    intro j hj
                    have hderef : (alloc.vec.Vec.deref act).val = act.val := by simp [alloc.vec.Vec.deref]
                    rw [hderef]
                    refine ⟨hact_ok _ (by rw [getElem!_pos act.val j (by omega)]; exact List.getElem_mem (by omega)), ?_⟩
                    rcases Nat.lt_or_eq_of_le hj with hlt_j | rfl
                    · exact hpos_pre j hlt_j
                    · rw [hm_get]; exact hm_str_pos
                  have hderef : (alloc.vec.Vec.deref act).val = act.val := by simp [alloc.vec.Vec.deref]
                  apply WP.spec_bind (overlaps_spec (alloc.vec.Vec.deref act) i span
                    (by rw [hderef]; exact hlt) hall_i (by rw [hderef]; exact hspan_eq))
                  intro bov hbov
                  rw [hderef] at hbov
                  by_cases hbov_t : bov = true
                  · simp only [hbov_t, ↓reduceIte, WP.spec_ok]
                    refine ⟨fun h => (nomatch h), fun _ _ => hnot_inj_all ?_, fun h => (nomatch h)⟩
                    rw [layoutInjective_take_succ act.val i.val hlt hok_succ]
                    rintro ⟨_, hno⟩
                    obtain ⟨delta, hd1, hdlt, hdiff⟩ := hbov.mp hbov_t
                    exact hno delta hd1 hdlt hdiff
                  · simp only [hbov_t]
                    have hinj_succ : LayoutInjective (act.val.take (i.val + 1)) := by
                      rw [layoutInjective_take_succ act.val i.val hlt hok_succ]
                      exact ⟨hinj_pre, fun delta hd1 hdlt hdiff => hbov_t (hbov.mpr ⟨delta, hd1, hdlt, hdiff⟩)⟩
                    exact hstep_add hm_str_pos hinj_succ
                · have hstr_gt : span.val < mode.stride.val := by
                    have := mt (UScalar.le_equiv mode.stride span).mpr hle_sp; omega
                  simp only [hle_sp, ↓reduceIte]
                  have hinj_succ : LayoutInjective (act.val.take (i.val + 1)) := by
                    rw [layoutInjective_take_succ act.val i.val hlt hok_succ]
                    refine ⟨hinj_pre, fun delta hd1 _ hdiff => ?_⟩
                    have hle_d := hasOffsetDiff_le_span act.val i.val _
                      (fun m hm => hact_ok m (List.mem_of_mem_take hm)) hdiff
                    rw [hm_get] at hle_d
                    have : mode.stride.val ≤ delta * mode.stride.val :=
                      Nat.le_mul_of_pos_left _ (by omega)
                    omega
                  exact hstep_add hm_str_pos hinj_succ
            · rintro ⟨span1, inj1, ovf1⟩ ⟨hovf1, hfalse1, htrue1⟩
              dsimp only at hovf1 hfalse1 htrue1
              have hi_room : i.val + 1 ≤ Usize.max := by
                have := act.property; omega
              step as ⟨i1, hi1⟩
              refine ⟨by omega, hovf1, hfalse1, fun hi_t ho_f => ?_, ?_⟩
              · rw [hi1]; exact htrue1 hi_t ho_f
              · cases inj1 <;> cases ovf1 <;> simp <;> omega
      · exact ⟨Nat.zero_le _, fun h => (nomatch h), fun h => (nomatch h), fun _ _ =>
          ⟨by simp [modeListSpanSum], fun _ hj => absurd hj (Nat.not_lt_zero _),
            fun a b ha hb _ => by simp [modeListSize] at ha hb; omega⟩⟩
    · rintro ⟨inj, ovf⟩ ⟨hovf, hres⟩
      dsimp only at hovf hres
      cases ovf with
      | true =>
        change ok (core.result.Result.Err layout.LayoutError.Overflow) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact ⟨hok, by rw [← hsp]; exact hovf rfl⟩
      | false =>
        change ok (core.result.Result.Ok inj) ⦃ _ ⦄
        rw [WP.spec_ok]
        exact ⟨hok, (hres rfl).trans hself_inj_iff.symm⟩

end Rime.Cute
