import RimeFacts.Funs
import Rime.Float.Lemmas
import Rime.Canon.Slices

/-!
# Lossless dtype containment (`rime_facts::op_work::DtypeInfo::lossless_in`)

A datum is a rational, `-0`, an infinity or NaN (`Value`). A floating dtype's finite values
(`FiniteVal`) are the signed grid points `±m · 2^(e - nmant)`, `m < 2^(nmant + 1)` and
`minexp ≤ e < maxexp` (its normals and, at `minexp`, its subnormals), negative only where the dtype
is signed and between its `finfo` extrema; its values (`FloatVal`) are those, and `-0`, the
infinities and NaN where its descriptor says it holds them. An integer dtype's values are the
integers of its range, a boolean's `0` and `1`, a complex dtype's the pairs of its component's
(`Val`, the real and imaginary parts). `lossless_in_sound`: where `lossless_in(a, b)` holds, every
value of `a` is one of `b`'s, so a cast from `a` to `b` and back keeps each value: the same dtype;
floating dtypes whose target holds the source's special values and has as many significand bits,
as wide a normal exponent range and finite extrema as wide (`lossless_float_in_sound`); or a
complex target whose component holds a real source's values (its imaginary part zero) or a complex
source's components.

A cast keeps a NaN a NaN but need not keep its code (it may quiet a signaling NaN or drop its
payload). `round_trips_in_sound`: where `round_trips_in(a, b)` holds, a cast of each code of `a` to
`b` and back gives that code, for any encoding of `a` (`Encodes`: codes valued in `a`'s values, one
code for each value but NaN, `nan_codes` codes for NaN) and any casts keeping each value the target
holds and a NaN a NaN (`Keeps`), since `a`'s NaN has one code or none.
-/

open Aeneas Aeneas.Std Result rime_facts
open Rime.Canon (if_pos' if_neg')

namespace Rime.Facts

open op_work

/-! ## What a dtype's values are -/

/-- A datum's value: a rational (`+0` among them), `-0`, an infinity of a sign, or NaN. -/
inductive Value where
  | num (x : ℚ)
  | negZero
  | inf (neg : Bool)
  | nan
  deriving DecidableEq

/-- `x` is a finite value of the floating dtype `d`. -/
def FiniteVal (d : DtypeInfo) (x : ℚ) : Prop :=
  d.is_floating = true ∧ ∃ lo hi : F64, DtypeInfo.finfo_min d = ok (some lo) ∧
    DtypeInfo.finfo_max d = ok (some hi) ∧ lo.toRat ≤ x ∧ x ≤ hi.toRat ∧
    ∃ (neg : Bool) (m : ℕ) (e : ℤ), (neg = true → d.is_signed = true) ∧ d.minexp.val ≤ e ∧
      e < d.maxexp.val ∧ m < 2 ^ (d.nmant.val + 1) ∧
      x = (if neg then -1 else 1) * m * (2 : ℚ) ^ (e - d.nmant.val)

/-- `v` is a value of the floating dtype `d`: a finite one, or `-0`, an infinity or NaN where `d`
holds them. -/
def FloatVal (d : DtypeInfo) : Value → Prop
  | .num x => FiniteVal d x
  | .negZero => d.is_floating = true ∧ d.negative_zero = true
  | .inf _ => d.is_floating = true ∧ d.infinities = true
  | .nan => d.is_floating = true ∧ 0 < d.nan_codes.val

/-- `v` is a value of the real dtype `d`: a floating dtype's value, an integer of an integer dtype's
range, or a boolean's `0` or `1`. -/
def RealVal (d : DtypeInfo) (v : Value) : Prop :=
  if d.is_floating then FloatVal d v
  else ∃ x, v = .num x ∧ if d.is_integer then ∃ n : ℤ, x = n ∧
    if d.is_signed then -2 ^ (d.bits.val - 1) ≤ n ∧ n < 2 ^ (d.bits.val - 1)
    else 0 ≤ n ∧ n < 2 ^ d.bits.val
  else d.is_bool = true ∧ (x = 0 ∨ x = 1)

/-- `z` (real and imaginary parts) is a value of dtype `d`: a complex dtype's pair of component
values, or a real dtype's value with no imaginary part. -/
def Val (d : DtypeInfo) (z : Value × Value) : Prop :=
  (∃ c, DtypeInfo.complex_component d = ok (some c) ∧ FloatVal c z.1 ∧ FloatVal c z.2) ∨
    (DtypeInfo.complex_component d = ok none ∧ z.2 = .num 0 ∧ RealVal d z.1)

/-- A bind that returns ran its first action to a value. -/
theorem bind_eq_ok {α β : Type} {m : Result α} {f : α → Result β} {y : β} (h : (m >>= f) = ok y) :
    ∃ v, m = ok v ∧ f v = ok y := by
  cases hm : m.match with
  | ok v =>
    rw [Result.match.isOk] at hm
    subst hm
    exact ⟨v, rfl, by simpa using h⟩
  | vis e k =>
    rw [Result.match.isVis] at hm
    subst hm
    simp at h
  | div =>
    rw [Result.match.isDiv] at hm
    subst hm
    simp at h

/-! ## The IEEE order on finite data -/

theorem finite_not_nan_inf {x : F64} (h : x.isFinite = true) :
    x.isNaN = false ∧ x.isInf = false := by
  simp only [IEEEFloat.isFinite, IEEEFloat.isNaN, IEEEFloat.isInf, bne_iff_ne, ne_eq] at h ⊢
  simp [h]

/-- Between finite data, IEEE `≤` is the order of their values. -/
theorem toRat_le_of_le {x y : F64} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (h : x ≤ y) : x.toRat ≤ y.toRat := by
  obtain ⟨hxn, hxi⟩ := finite_not_nan_inf hx
  obtain ⟨hyn, hyi⟩ := finite_not_nan_inf hy
  change x.le y = true at h
  simp only [IEEEFloat.le, IEEEFloat.lt, hxn, hyn, hxi, hyi, Bool.or_false, Bool.not_false,
    Bool.true_and, Bool.false_eq_true, ↓reduceIte, Bool.not_eq_true', decide_eq_false_iff_not,
    not_lt] at h
  exact h

/-- Negation keeps a finite datum finite and negates its value. -/
theorem neg_finite {x : F64} (h : x.isFinite = true) :
    (IEEEFloat.neg x).isFinite = true ∧ (IEEEFloat.neg x).toRat = -x.toRat := by
  obtain ⟨hn, -⟩ := finite_not_nan_inf h
  have he : x.expField < 2 ^ binary64.e := Nat.mod_lt _ (Nat.two_pow_pos _)
  have ht : x.fracField < 2 ^ binary64.m := Nat.mod_lt _ (Nat.two_pow_pos _)
  simp only [IEEEFloat.neg, hn, Bool.false_eq_true, ↓reduceIte]
  have hfe := IEEEFloat.ofFields_expField (f := binary64) (!x.sign) x.expField x.fracField
  have hff := IEEEFloat.ofFields_fracField (f := binary64) (!x.sign) x.expField x.fracField
  have hfs := IEEEFloat.ofFields_sign (f := binary64) (!x.sign) x.expField x.fracField
  rw [Nat.mod_eq_of_lt he] at hfe
  rw [Nat.mod_eq_of_lt ht] at hff
  constructor
  · simp only [IEEEFloat.isFinite] at h ⊢
    rw [hfe]; exact h
  · simp only [IEEEFloat.toRat, IEEEFloat.mant, IEEEFloat.expo, hfe, hff, hfs]
    rcases x.sign with _ | _ <;> simp <;> split_ifs <;> ring

/-- A datum of sign bit zero is worth no less than zero. -/
theorem toRat_nonneg {x : F64} (h : x.sign = false) : 0 ≤ x.toRat := by
  unfold IEEEFloat.toRat
  rw [h]
  simp only [Bool.false_eq_true, ↓reduceIte, one_mul]
  exact mul_nonneg (Nat.cast_nonneg _) (zpow_nonneg (by norm_num) _)

/-! ## The extrema -/

/-- Each finite maximum is a finite datum of sign bit zero. -/
theorem finfo_max_finite (d : DtypeInfo) (hi : F64) (h : DtypeInfo.finfo_max d = ok (some hi)) :
    hi.isFinite = true ∧ hi.sign = false := by
  unfold DtypeInfo.finfo_max at h
  split at h
  · repeat' split at h
    all_goals first
      | (simp only [ok.injEq, Option.some.injEq] at h; subst h; exact ⟨by decide, by decide⟩)
      | simp at h
  · simp at h

theorem finfo_max_total (d : DtypeInfo) : ∃ o, DtypeInfo.finfo_max d = ok o := by
  unfold DtypeInfo.finfo_max
  split
  · repeat' split
    all_goals exact ⟨_, rfl⟩
  · exact ⟨_, rfl⟩

/-- Each finite minimum is finite: the maximum's negation, or an unsigned dtype's least value. -/
theorem finfo_min_finite (d : DtypeInfo) (lo : F64) (h : DtypeInfo.finfo_min d = ok (some lo)) :
    lo.isFinite = true := by
  unfold DtypeInfo.finfo_min at h
  obtain ⟨o, ho⟩ := finfo_max_total d
  rw [ho, bind_ok] at h
  cases o with
  | none => simp at h
  | some hi =>
    simp only at h
    split at h
    · simp only [ok.injEq, Option.some.injEq] at h
      subst h
      exact (neg_finite (finfo_max_finite d hi ho).1).1
    · repeat' split at h
      all_goals (simp only [ok.injEq, Option.some.injEq] at h; subst h; decide)

/-! ## Floating containment -/

/-- `holds_specials_of(t, s)`: `t` holds `-0`, the infinities and NaN where `s` does. -/
theorem holds_specials_of_sound (t s : DtypeInfo)
    (h : DtypeInfo.holds_specials_of t s = ok true) :
    (s.negative_zero = true → t.negative_zero = true) ∧
      (s.infinities = true → t.infinities = true) ∧
      (0 < s.nan_codes.val → 0 < t.nan_codes.val) := by
  unfold DtypeInfo.holds_specials_of at h
  split_ifs at h <;> simp_all

/-- `lossless_float_in(a, b)`: where it holds, both are floating and every value of `a` is one of
`b`'s. -/
theorem lossless_float_in_sound (a b : DtypeInfo) (h : DtypeInfo.lossless_float_in a b = ok true) :
    a.is_floating = true ∧ b.is_floating = true ∧ ∀ v, FloatVal a v → FloatVal b v := by
  unfold DtypeInfo.lossless_float_in at h
  split_ifs at h
  all_goals try (simp at h; done)
  -- What remains is one block, under a signed source and target or under an unsigned source: the
  -- special values', then the exponent and significand conditions.
  all_goals
    obtain ⟨sp, hsp, h⟩ := bind_eq_ok h
    cases sp
    · simp at h
    have hspec := holds_specials_of_sound b a hsp
    rw [if_pos' rfl] at h
    obtain ⟨oa, hoa, h⟩ := bind_eq_ok h
    obtain ⟨ob, hob, h⟩ := bind_eq_ok h
    obtain ⟨oc, hoc, h⟩ := bind_eq_ok h
    obtain ⟨od, hod, h⟩ := bind_eq_ok h
    rcases oa with _ | src_min
    · simp at h
    rcases ob with _ | src_max
    · simp at h
    rcases oc with _ | dst_min
    · simp at h
    rcases od with _ | dst_max
    · simp at h
    dsimp only at h
    obtain ⟨i, -, h⟩ := bind_eq_ok h
    obtain ⟨src_sub, -, h⟩ := bind_eq_ok h
    obtain ⟨i1, -, h⟩ := bind_eq_ok h
    obtain ⟨dst_sub, -, h⟩ := bind_eq_ok h
    try split_ifs at h
    all_goals first
      | (simp at h; done)
      | (have hfa : a.is_floating = true := by assumption
         have hfb : b.is_floating = true := by assumption
         have hn : a.nmant.val ≤ b.nmant.val := (UScalar.le_equiv _ _).mp (by assumption)
         have hmin : b.minexp.val ≤ a.minexp.val := (IScalar.le_equiv _ _).mp (by assumption)
         have hmax : a.maxexp.val ≤ b.maxexp.val := (IScalar.le_equiv _ _).mp (by assumption)
         have h5 : dst_min ≤ src_min := by assumption
         have h6 : src_max ≤ dst_max := by simpa using h
         refine ⟨hfa, hfb, fun v hv => ?_⟩
         cases v
         case negZero => exact ⟨hfb, hspec.1 hv.2⟩
         case inf => exact ⟨hfb, hspec.2.1 hv.2⟩
         case nan => exact ⟨hfb, hspec.2.2 hv.2⟩
         change FiniteVal a _ at hv
         show FiniteVal b _
         obtain ⟨-, lo, hi, hlo, hhi, hlox, hxhi, neg, m, e, hneg, he1, he2, hm, hxv⟩ := hv
         rw [hoa] at hlo
         simp only [ok.injEq, Option.some.injEq] at hlo
         subst hlo
         rw [hob] at hhi
         simp only [ok.injEq, Option.some.injEq] at hhi
         subst hhi
         have hlo' := toRat_le_of_le (finfo_min_finite b dst_min hoc)
           (finfo_min_finite a src_min hoa) h5
         have hhi' := toRat_le_of_le (finfo_max_finite a src_max hob).1
           (finfo_max_finite b dst_max hod).1 h6
         refine ⟨hfb, dst_min, dst_max, hoc, hod, le_trans hlo' hlox, le_trans hxhi hhi', neg,
           m * 2 ^ (b.nmant.val - a.nmant.val), e, ?_, by omega, by omega, ?_, ?_⟩
         · intro hn'
           first
             | exact (by assumption : b.is_signed = true)
             | exact absurd (hneg hn') (by assumption)
         · calc m * 2 ^ (b.nmant.val - a.nmant.val)
               < 2 ^ (a.nmant.val + 1) * 2 ^ (b.nmant.val - a.nmant.val) :=
                 Nat.mul_lt_mul_of_pos_right hm (Nat.two_pow_pos _)
             _ = 2 ^ (b.nmant.val + 1) := by rw [← Nat.pow_add]; congr 1; omega
         · rw [hxv]
           have hz : (2 : ℚ) ^ (e - (a.nmant.val : ℤ)) =
               (2 : ℚ) ^ (b.nmant.val - a.nmant.val) * (2 : ℚ) ^ (e - (b.nmant.val : ℤ)) := by
             rw [← zpow_natCast, ← zpow_add₀ (by norm_num)]
             congr 1
             push_cast [Nat.cast_sub hn]
             ring
           rw [hz]
           push_cast
           ring)

/-! ## Codes -/

/-- `val` values the codes `C` of the floating dtype `d`: each code's value is one of `d`'s, a value
other than NaN has one code, and NaN has `d.nan_codes`. -/
structure Encodes (d : DtypeInfo) {C : Type} [Fintype C] (val : C → Value) : Prop where
  mem : ∀ c, FloatVal d (val c)
  one : ∀ c c', val c = val c' → val c ≠ .nan → c = c'
  nans : (Finset.univ.filter fun c => val c = .nan).card = d.nan_codes.val

/-- The cast `f` from codes valued by `vc` to codes valued by `vd` keeps each value the target holds
(`Fits`), and a NaN a NaN, whatever its code. -/
def Keeps {C D : Type} (vc : C → Value) (vd : D → Value) (Fits : Value → Prop) (f : C → D) : Prop :=
  ∀ c, (vc c = .nan → vd (f c) = .nan) ∧ (vc c ≠ .nan → Fits (vc c) → vd (f c) = vc c)

/-- `round_trips_in(a, b)`: where it holds, a cast of each code of `a` to `b` and back gives that
code, for any encoding of `a` and any casts keeping each value their target holds and a NaN a
NaN. -/
theorem round_trips_in_sound (a b : DtypeInfo) (h : DtypeInfo.round_trips_in a b = ok true)
    {A B : Type} [Fintype A] {va : A → Value} {vb : B → Value} (ha : Encodes a va)
    {f : A → B} {g : B → A} (hf : Keeps va vb (FloatVal b) f) (hg : Keeps vb va (FloatVal a) g) :
    ∀ c, g (f c) = c := by
  unfold DtypeInfo.round_trips_in at h
  split_ifs at h with hone
  · obtain ⟨-, -, hab⟩ := lossless_float_in_sound a b h
    have hcard : (Finset.univ.filter fun c => va c = .nan).card ≤ 1 := by
      rw [ha.nans]
      exact (UScalar.le_equiv _ _).mp hone
    intro c
    by_cases hn : va c = .nan
    · exact Finset.card_le_one.mp hcard _ (by simpa using (hg (f c)).1 ((hf c).1 hn)) _
        (by simpa using hn)
    · have hv : vb (f c) = va c := (hf c).2 hn (hab _ (ha.mem c))
      have hback : va (g (f c)) = vb (f c) :=
        (hg (f c)).2 (by rw [hv]; exact hn) (by rw [hv]; exact ha.mem c)
      exact ha.one _ _ (hback.trans hv) (by rw [hback, hv]; exact hn)
  · simp at h

/-! ## Containment -/

theorem is_complex_of_floating (d : DtypeInfo) (h : d.is_floating = true) :
    DtypeInfo.complex_component d = ok none := by
  unfold DtypeInfo.complex_component DtypeInfo.is_complex
  simp [h]

/-- A complex dtype's component is `float32` or `float64`. -/
theorem complex_component_cases (d c : DtypeInfo)
    (h : DtypeInfo.complex_component d = ok (some c)) :
    c = DtypeInfo.Float32 ∨ c = DtypeInfo.Float64 := by
  unfold DtypeInfo.complex_component at h
  obtain ⟨b, -, h⟩ := bind_eq_ok h
  split_ifs at h
  all_goals simp at h
  · exact Or.inl h.symm
  · exact Or.inr h.symm

/-- `float32` and `float64`: floating, signed, a normal exponent range, and their maxima. -/
theorem float32_facts : DtypeInfo.Float32.is_floating = true ∧ DtypeInfo.Float32.is_signed = true ∧
    DtypeInfo.Float32.minexp.val < DtypeInfo.Float32.maxexp.val ∧
    DtypeInfo.finfo_max DtypeInfo.Float32 = ok (some (F64.ofBits 5183643170566569984#64)) := by
  unfold DtypeInfo.Float32
  refine ⟨rfl, rfl, by decide, ?_⟩
  unfold DtypeInfo.finfo_max
  rfl

theorem float64_facts : DtypeInfo.Float64.is_floating = true ∧ DtypeInfo.Float64.is_signed = true ∧
    DtypeInfo.Float64.minexp.val < DtypeInfo.Float64.maxexp.val ∧
    DtypeInfo.finfo_max DtypeInfo.Float64 = ok (some (F64.ofBits 9218868437227405311#64)) := by
  unfold DtypeInfo.Float64
  refine ⟨rfl, rfl, by decide, ?_⟩
  unfold DtypeInfo.finfo_max
  rfl

/-- A component dtype: floating, itself no complex dtype, and holding zero. -/
theorem component_facts (c : DtypeInfo) (h : c = DtypeInfo.Float32 ∨ c = DtypeInfo.Float64) :
    c.is_floating = true ∧ DtypeInfo.complex_component c = ok none ∧ FloatVal c (.num 0) := by
  obtain ⟨hcf, hcs, hce, hi, hhi⟩ : c.is_floating = true ∧ c.is_signed = true ∧
      c.minexp.val < c.maxexp.val ∧ ∃ hi, DtypeInfo.finfo_max c = ok (some hi) := by
    rcases h with rfl | rfl
    · exact ⟨float32_facts.1, float32_facts.2.1, float32_facts.2.2.1, _, float32_facts.2.2.2⟩
    · exact ⟨float64_facts.1, float64_facts.2.1, float64_facts.2.2.1, _, float64_facts.2.2.2⟩
  refine ⟨hcf, is_complex_of_floating c hcf, hcf, ?_⟩
  have hlo : DtypeInfo.finfo_min c = ok (some (IEEEFloat.neg hi)) := by
    unfold DtypeInfo.finfo_min
    rw [hhi, bind_ok]
    simp [hcs]
  obtain ⟨hfin, hsgn⟩ := finfo_max_finite c hi hhi
  have hnn := toRat_nonneg hsgn
  refine ⟨_, hi, hlo, hhi, by rw [(neg_finite hfin).2]; linarith, hnn, false, 0, c.minexp.val,
    (fun h' => by cases h'), le_refl _, hce, Nat.two_pow_pos _, by simp⟩

/-- The derived `==` on descriptors holds only of equal ones. -/
theorem dtype_eq_sound {a b : DtypeInfo}
    (h : DtypeInfo.Insts.CoreCmpPartialEqDtypeInfo.eq a b = ok true) : a = b := by
  unfold DtypeInfo.Insts.CoreCmpPartialEqDtypeInfo.eq at h
  split_ifs at h with h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
  all_goals try (simp at h; done)
  have h12 : a.nan_codes = b.nan_codes := by simpa using h
  cases a; cases b
  simp only at h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12
  simp [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12]

/-- `lossless_in(a, b)` for a real target: every value of `a` is one of `b`'s. -/
theorem lossless_in_real (a b : DtypeInfo) (hb : DtypeInfo.complex_component b = ok none)
    (h : DtypeInfo.lossless_in a b = ok true) : ∀ v, RealVal a v → RealVal b v := by
  unfold DtypeInfo.lossless_in at h
  obtain ⟨same, hsame, h⟩ := bind_eq_ok h
  cases same
  · rw [if_neg' Bool.false_ne_true, hb, bind_ok] at h
    obtain ⟨hfa, hfb, hab⟩ := lossless_float_in_sound a b h
    intro v hv
    unfold RealVal at hv ⊢
    rw [if_pos' hfa] at hv
    rw [if_pos' hfb]
    exact hab v hv
  · rw [dtype_eq_sound hsame]
    exact fun _ hv => hv

/-- Where `lossless_in(a, b)` holds, every value of `a` is one of `b`'s. -/
theorem lossless_in_sound (a b : DtypeInfo) (h : DtypeInfo.lossless_in a b = ok true) :
    ∀ z, Val a z → Val b z := by
  unfold DtypeInfo.lossless_in at h
  obtain ⟨same, hsame, h⟩ := bind_eq_ok h
  cases same
  · rw [if_neg' Bool.false_ne_true] at h
    -- Unequal dtypes: the target's component, if any, else floating containment.
    intro z hz
    obtain ⟨ob, hob, h⟩ := bind_eq_ok h
    rcases ob with _ | bc
    · obtain ⟨hfa, hfb, hab⟩ := lossless_float_in_sound a b h
      rcases hz with ⟨c, hc, -⟩ | ⟨-, hz2, hz1⟩
      · rw [is_complex_of_floating a hfa] at hc; simp at hc
      unfold RealVal at hz1
      rw [if_pos' hfa] at hz1
      refine Or.inr ⟨hob, hz2, ?_⟩
      unfold RealVal
      rw [if_pos' hfb]
      exact hab _ hz1
    · obtain ⟨hbcf, hbcn, hb0⟩ := component_facts bc (complex_component_cases b bc hob)
      dsimp only at h
      obtain ⟨oa, hoa, h⟩ := bind_eq_ok h
      obtain ⟨src, hsrc, h⟩ := bind_eq_ok h
      have hin := lossless_in_real src bc hbcn h
      rcases oa with _ | ac
      · have hs : src = a := by simpa using hsrc.symm
        subst hs
        rcases hz with ⟨c, hc, -⟩ | ⟨-, hz2, hz1⟩
        · rw [hoa] at hc; simp at hc
        have hb1 := hin _ hz1
        unfold RealVal at hb1
        rw [if_pos' hbcf] at hb1
        exact Or.inl ⟨bc, hob, hb1, by rw [hz2]; exact hb0⟩
      · have hs : src = ac := by simpa using hsrc.symm
        subst hs
        obtain ⟨hacf, -, -⟩ := component_facts src (complex_component_cases a src hoa)
        rcases hz with ⟨c, hc, hz1, hz2⟩ | ⟨hc, -⟩
        · have hcs : c = src := by rw [hoa] at hc; simpa using hc.symm
          rw [hcs] at hz1 hz2
          have hlift : ∀ x, FloatVal src x → FloatVal bc x := by
            intro x hx
            have := hin x (by unfold RealVal; rw [if_pos' hacf]; exact hx)
            unfold RealVal at this
            rwa [if_pos' hbcf] at this
          exact Or.inl ⟨bc, hob, hlift _ hz1, hlift _ hz2⟩
        · rw [hoa] at hc; simp at hc
  · rw [dtype_eq_sound hsame]
    exact fun _ hz => hz

end Rime.Facts
