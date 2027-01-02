import Rime.Algebra.Optimal
import Rime.Facts.Round

/-!
# `check_optimal`'s soundness

`check_optimal_sound`: where `check_optimal` accepts a certificate for a choice `check_choice`
accepts, every rooted feasible choice prices, level by level in exact arithmetic, at least as much
(`LexGe`). Each level's tree covers every choice by its leaves' fixings (`walk_level`); each leaf
either breaks a row every rooted feasible choice satisfies (`breaks`), or bounds the level from
below by a Lagrangian relaxation recomputed exactly (`bound_holds`).
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (Holds ExactAt count countBound holds_congr exact_add_holds)

namespace Rime.Algebra

open validate.kernel validate.replay validate.choice validate.optimal

instance : Inhabited rime_facts.exact.ExactSum :=
  ⟨⟨Array.repeat 34#usize 0#u64, F64.ofBits 0#64, 0#u64⟩⟩
instance : Inhabited Reduced := ⟨⟨default, false⟩⟩
instance : Inhabited LevelSpec := ⟨⟨alloc.vec.Vec.new _, none, none⟩⟩
instance : Inhabited LevelAt := ⟨⟨alloc.vec.Vec.new _, default⟩⟩

/-! ## Spans and small helpers -/

theorem get!_append_left {α : Type} [Inhabited α] (l₁ l₂ : List α) (i : ℕ)
    (h : i < l₁.length) : (l₁ ++ l₂)[i]! = l₁[i]! := by
  rw [getElem!_pos (l₁ ++ l₂) i (by simp; omega), getElem!_pos l₁ i h,
    List.getElem_append_left h]

theorem get!_append_last {α : Type} [Inhabited α] (l : List α) (x : α) :
    (l ++ [x])[l.length]! = x := by
  rw [getElem!_pos (l ++ [x]) l.length (by simp)]
  simp

theorem usize_bne_iff (a b : Std.Usize) : (a != b) = true ↔ a.val ≠ b.val := by
  simp [bne_iff_ne, ne_eq, usize_eq_iff]

theorem mem_spanOf_iff {α : Type} [Inhabited α] (ip : alloc.vec.Vec Std.Usize) (xs : List α)
    (r : ℕ) (x : α) :
    x ∈ spanOf ip xs r ↔ ∃ j, ip.val[r]!.val ≤ j ∧ j < ip.val[r + 1]!.val ∧ j < xs.length ∧
      xs[j]! = x := by
  constructor
  · intro hx
    unfold spanOf at hx
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    simp only [List.length_take, List.length_drop] at hi
    refine ⟨ip.val[r]!.val + i, by omega, by omega, by omega, ?_⟩
    rw [getElem!_pos xs _ (by omega)]
    simp only [List.getElem_take, List.getElem_drop]
  · rintro ⟨j, hlo, hhi, hj, rfl⟩
    exact mem_spanOf ip xs r j hlo hhi hj

/-- `has_span(indptr, q)`: span `q` exists. -/
theorem has_span_spec (ip : Slice Std.Usize) (q : Std.Usize) :
    has_span ip q ⦃ b => b = true ↔ q.val + 1 < ip.length ⦄ := by
  unfold has_span
  by_cases hq : q.val < ip.length
  · rw [if_pos' ((lt_len_iff _ _).mpr hq)]
    step as ⟨i, hi⟩
    rw [decide_eq_true_iff, lt_len_iff, hi]
  · rw [if_neg' (fun h => hq ((lt_len_iff _ _).mp h)), WP.spec_ok]
    constructor
    · intro h; exact absurd h (by decide)
    · intro h; omega

/-- `reads(p, n, d)`: node `n` reads class `d`. -/
theorem reads_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (n d : Std.Usize)
    (hn : n.val < p.node_owner.length) :
    reads p n d ⦃ b => b = true ↔ d.val ∈ kidsOf p n.val ⦄ := by
  obtain ⟨-, -, -, hsp, hipl, -⟩ := hl
  have hipv : p.child_indptr.length = p.child_indptr.val.length := rfl
  have hccl : p.child_classes.length = p.child_classes.val.length := rfl
  have hvl : (vdims p.child_indptr).length = p.child_indptr.length := by simp [vdims]
  have hlo : (p.child_indptr.val[n.val]!).val = (vdims p.child_indptr)[n.val]! :=
    vdims_get _ _ (by omega)
  have hhi : (p.child_indptr.val[n.val + 1]!).val = (vdims p.child_indptr)[n.val + 1]! :=
    vdims_get _ _ (by omega)
  have hle : (vdims p.child_indptr)[n.val]! ≤ (vdims p.child_indptr)[n.val + 1]! :=
    spans_mono hsp _ (by omega)
  have htop : (vdims p.child_indptr)[n.val + 1]! ≤ p.child_classes.length :=
    spans_le_last hsp _ (by omega)
  set lo := (vdims p.child_indptr)[n.val]! with hlo_def
  set hi := (vdims p.child_indptr)[n.val + 1]! with hhi_def
  unfold reads
  step with alloc.vec.Vec.index_usize_spec as ⟨j0, hj0⟩
  have hj0v : j0.val = lo := by rw [← hlo, getElem!_pos _ _ (by omega), hj0]
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => lo ≤ j.val ∧ j.val ≤ hi ∧
    (∀ i, lo ≤ i → i < j.val → (p.child_classes.val[i]!).val ≠ d.val) ∧
    (j.val < hi → (p.child_classes.val[j.val]!).val = d.val))
  · unfold reads_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => hi - j.val)
      (fun (j : Std.Usize) => lo ≤ j.val ∧ j.val ≤ hi ∧
        ∀ i, lo ≤ i → i < j.val → (p.child_classes.val[i]!).val ≠ d.val)
    · rintro j ⟨h1, h2, h3⟩
      unfold reads_loop.body
      step as ⟨n1, hn1⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
      have hev : e.val = hi := by
        have h1 : p.child_indptr.val[n1.val]! = e := by rw [getElem!_pos _ _ (by omega), he]
        rw [← h1, hn1, hhi]
      by_cases hjl : j.val < hi
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by omega))]
        step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
        have hxv : p.child_classes.val[j.val]! = x := by
          rw [getElem!_pos _ _ (by omega), hx]
        by_cases hxd : x.val = d.val
        · rw [if_neg' (by simp [bne_iff_ne, ne_eq, usize_eq_iff, hxd]), WP.spec_ok]
          exact ⟨h1, h2, h3, fun _ => by rw [hxv, hxd]⟩
        · rw [if_pos' (by simp [bne_iff_ne, ne_eq, hxd])]
          step as ⟨j1, hj1⟩
          refine ⟨by omega, by omega, fun i hi1 hi2 => ?_, by omega⟩
          rcases Nat.lt_or_ge i j.val with h | h
          · exact h3 i hi1 h
          · rw [show i = j.val by omega, hxv]; exact hxd
      · rw [if_neg' (fun h => hjl (by have := (UScalar.lt_equiv _ _).mp h; omega)), WP.spec_ok]
        exact ⟨h1, h2, h3, fun h => absurd h hjl⟩
    · exact ⟨by omega, by omega, fun i h1 h2 => absurd h2 (by omega)⟩
  · rintro j ⟨h1, h2, h3, h4⟩
    step as ⟨n1, hn1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
    have hev : e.val = hi := by
      have h1 : p.child_indptr.val[n1.val]! = e := by rw [getElem!_pos _ _ (by omega), he]
      rw [← h1, hn1, hhi]
    rw [decide_eq_true_iff, UScalar.lt_equiv, hev]
    unfold kidsOf
    constructor
    · intro hjl
      refine List.mem_map.mpr ⟨p.child_classes.val[j.val]!, ?_, h4 hjl⟩
      exact mem_spanOf _ _ _ _ (by rw [hlo]; exact h1) (by rw [hhi]; exact hjl) (by omega)
    · intro hmem
      obtain ⟨y, hy, hyd⟩ := List.mem_map.mp hmem
      obtain ⟨i, hi1, hi2, -, hiy⟩ := (mem_spanOf_iff _ _ _ _).mp hy
      rw [hlo] at hi1
      rw [hhi] at hi2
      by_contra hjl
      exact h3 i hi1 (by omega) (by rw [hiy, hyd])

/-- A fixing: `0` free, `1` untaken, `2` taken, one a node. -/
def FixOk (p : ChoiceProblem) (fix : List Std.U8) : Prop :=
  fix.length = p.node_owner.length

/-- `class_shut(p, fix, k)`: every node of class `k` is fixed untaken. -/
theorem class_shut_spec (p : ChoiceProblem) (fix : Slice Std.U8) (k : Std.Usize)
    (hf : FixOk p fix.val) :
    class_shut p fix k ⦃ b => b = true → ∀ n < p.node_owner.length,
      (p.node_owner.val[n]!).val = k.val → fix.val[n]! = UNTAKEN ⦄ := by
  have hfl : fix.length = fix.val.length := rfl
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  unfold FixOk at hf
  unfold class_shut
  apply WP.spec_bind (Pₘ := fun (n : Std.Usize) => n.val ≤ fix.length ∧
    ∀ i < n.val, (p.node_owner.val[i]!).val = k.val → fix.val[i]! = UNTAKEN)
  · unfold class_shut_loop
    apply loop.spec_decr_nat (fun (n : Std.Usize) => fix.length - n.val)
      (fun (n : Std.Usize) => n.val ≤ fix.length ∧
        ∀ i < n.val, (p.node_owner.val[i]!).val = k.val → fix.val[i]! = UNTAKEN)
    · rintro n ⟨h1, h2⟩
      unfold class_shut_loop.body
      by_cases hn : n.val < fix.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hn)]
        step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
        have hov : (p.node_owner.val[n.val]!) = o := by rw [getElem!_pos _ _ (by omega), ho]
        by_cases hok : o.val = k.val
        · rw [if_neg' (by simp [bne_iff_ne, ne_eq, usize_eq_iff, hok])]
          step with Slice.index_usize_spec as ⟨v, hv⟩
          have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
          by_cases hvu : v = UNTAKEN
          · rw [if_pos' hvu]
            step as ⟨n1, hn1⟩
            refine ⟨by omega, fun i hi hik => ?_, by omega⟩
            rcases Nat.lt_or_ge i n.val with h | h
            · exact h2 i h hik
            · rw [show i = n.val by omega, hvv, hvu]
          · rw [if_neg' hvu, WP.spec_ok]
            exact ⟨h1, h2⟩
        · rw [if_pos' (by simp [bne_iff_ne, ne_eq, hok])]
          step as ⟨n1, hn1⟩
          refine ⟨by omega, fun i hi hik => ?_, by omega⟩
          rcases Nat.lt_or_ge i n.val with h | h
          · exact h2 i h hik
          · rw [show i = n.val by omega, hov] at hik; exact absurd hik hok
      · rw [if_neg' (fun h => hn ((lt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨h1, h2⟩
    · exact ⟨by simp, fun i hi => absurd hi (by simp)⟩
  · rintro n ⟨h1, h2⟩
    rw [WP.spec_ok, decide_eq_true_iff, usize_eq_iff, Slice.len_val]
    intro hn i hi hik
    exact h2 i (by omega) hik

/-- `all_taken(fix, nodes)`: every node of `nodes` is fixed taken. -/
theorem all_taken_spec (fix : Slice Std.U8) (nodes : Slice Std.Usize)
    (hb : ∀ m ∈ nodes.val, m.val < fix.length) :
    all_taken fix nodes ⦃ b => b = true → ∀ m ∈ nodes.val, fix.val[m.val]! = TAKEN ⦄ := by
  have hfl : fix.length = fix.val.length := rfl
  have hnl : nodes.length = nodes.val.length := rfl
  unfold all_taken
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => j.val ≤ nodes.length ∧
    ∀ i < j.val, fix.val[(nodes.val[i]!).val]! = TAKEN)
  · unfold all_taken_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => nodes.length - j.val)
      (fun (j : Std.Usize) => j.val ≤ nodes.length ∧
        ∀ i < j.val, fix.val[(nodes.val[i]!).val]! = TAKEN)
    · rintro j ⟨h1, h2⟩
      unfold all_taken_loop.body
      by_cases hj : j.val < nodes.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hj)]
        step with Slice.index_usize_spec as ⟨m, hm⟩
        have hmv : nodes.val[j.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
        have hmb : m.val < fix.length := hb m (by rw [← hmv]; exact get_mem _ _ (by omega))
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hvv : fix.val[m.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
        by_cases hvt : v = TAKEN
        · rw [if_pos' hvt]
          step as ⟨j1, hj1⟩
          refine ⟨by omega, fun i hi => ?_, by omega⟩
          rcases Nat.lt_or_ge i j.val with h | h
          · exact h2 i h
          · rw [show i = j.val by omega, hmv, hvv, hvt]
        · rw [if_neg' hvt, WP.spec_ok]
          exact ⟨h1, h2⟩
      · rw [if_neg' (fun h => hj ((lt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨h1, h2⟩
    · exact ⟨by simp, fun i hi => absurd hi (by simp)⟩
  · rintro j ⟨h1, h2⟩
    rw [WP.spec_ok, decide_eq_true_iff, usize_eq_iff, Slice.len_val]
    intro hj m hm
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hm
    have := h2 i (by omega)
    rwa [getElem!_pos nodes.val i hi] at this

/-- `sum_of(p, n, k)`: node `n`'s summed value `k`. -/
theorem sum_of_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (n k : Std.Usize)
    (hn : n.val < p.node_owner.length) (hk : k.val < p.sum_width.val) :
    sum_of p n k ⦃ v => v = sumE p n.val k.val ⦄ := by
  obtain ⟨-, -, -, -, -, -, -, -, -, hsl, hsrows, -⟩ := hl
  have hsv : p.sums.length = p.sums.val.length := rfl
  unfold sum_of
  step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
  have hrowv : p.sums.val[n.val]! = row := by rw [getElem!_pos _ _ (by omega), hrow]
  have hrl : row.length = p.sum_width.val :=
    hsrows row (by rw [← hrowv]; exact get_mem _ _ (by omega))
  have hrv : row.length = row.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
  unfold sumE
  rw [hrowv, getElem!_pos _ _ (by omega), hv]

/-! ## Signs -/

/-- A finite datum's negation counts the negation of its count. -/
theorem count_neg {x : F64} (h : x.isFinite = true) :
    (IEEEFloat.neg x).isFinite = true ∧ count (IEEEFloat.neg x) = -count x := by
  have hn : x.isNaN = false := ((Rime.Facts.finite_iff x).mp h).1
  have he : x.expField < 2 ^ binary64.e := Nat.mod_lt _ (Nat.two_pow_pos _)
  have ht : x.fracField < 2 ^ binary64.m := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hfe := IEEEFloat.ofFields_expField (f := binary64) (!x.sign) x.expField x.fracField
  have hff := IEEEFloat.ofFields_fracField (f := binary64) (!x.sign) x.expField x.fracField
  have hfs := IEEEFloat.ofFields_sign (f := binary64) (!x.sign) x.expField x.fracField
  rw [Nat.mod_eq_of_lt he] at hfe
  rw [Nat.mod_eq_of_lt ht] at hff
  have hneg : IEEEFloat.neg x = IEEEFloat.ofFields (!x.sign) x.expField x.fracField := by
    simp [IEEEFloat.neg, hn]
  have hmant : (IEEEFloat.ofFields (!x.sign) x.expField x.fracField : F64).mant = x.mant := by
    simp only [IEEEFloat.mant, hfe, hff]
  have hexpo : (IEEEFloat.ofFields (!x.sign) x.expField x.fracField : F64).expo = x.expo := by
    simp only [IEEEFloat.expo, hfe]
  rw [hneg]
  constructor
  · simp only [IEEEFloat.isFinite] at h ⊢
    rw [hfe]; exact h
  · unfold count
    rw [hmant, hexpo, hfs]
    cases x.sign <;> simp

/-- `signed(x, negated)`: `x`, negated where asked. -/
theorem signed_spec (x : F64) (negated : Bool) :
    signed x negated ⦃ v => v = if negated then IEEEFloat.neg x else x ⦄ := by
  unfold signed
  cases negated <;> simp

/-! ## A choice's level components, exactly -/

/-- Level `lv`'s indices lie in the problem's values. -/
def LevelLaid (p : ChoiceProblem) (lv : LevelSpec) : Prop :=
  (∀ q ∈ lv.pieces.val, q.val < p.sum_width.val) ∧
    (∀ k, lv.peak = some k → k.val < p.max_width.val) ∧
    ∀ a, lv.added = some a → a.val < p.sum_width.val

/-- A component's index: piece `q` as `some q`, the rest as `none`. -/
def compIdx : Component → Option ℕ
  | .Piece q => some q.val
  | .Rest => none

/-- Node `m`'s added sum's count in level `lv`. -/
def addedCnt (p : ChoiceProblem) (lv : LevelSpec) (m : ℕ) : ℤ :=
  match lv.added with
  | some a => count (sumE p m a.val)
  | none => 0

theorem addedCnt_none {p : ChoiceProblem} {lv : LevelSpec} {m : ℕ} (h : lv.added = none) :
    addedCnt p lv m = 0 := by
  simp [addedCnt, h]

theorem addedCnt_some {p : ChoiceProblem} {lv : LevelSpec} {m : ℕ} {a : Std.Usize}
    (h : lv.added = some a) : addedCnt p lv m = count (sumE p m a.val) := by
  simp [addedCnt, h]

/-- Node `m`'s counts in component `j` of level `lv`: its added sum's and its piece's. -/
def nodeCnt (p : ChoiceProblem) (lv : LevelSpec) (j : Option ℕ) (m : ℕ) : ℤ :=
  addedCnt p lv m + match j with
    | some q => count (sumE p m (lv.pieces.val[q]!).val)
    | none => 0

theorem nodeCnt_some (p : ChoiceProblem) (lv : LevelSpec) (q m : ℕ) :
    nodeCnt p lv (some q) m = addedCnt p lv m + count (sumE p m (lv.pieces.val[q]!).val) := rfl

theorem nodeCnt_none (p : ChoiceProblem) (lv : LevelSpec) (m : ℕ) :
    nodeCnt p lv none m = addedCnt p lv m := by
  simp [nodeCnt]

/-- The rest's peak at `c`, in counts: the largest of `+0` and the chosen nodes' max value. -/
def restPeak (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) : ℤ :=
  match lv.peak with
  | some k => count (maxOf p c k.val)
  | none => 0

theorem restPeak_none {p : ChoiceProblem} {lv : LevelSpec} {c : Choice} (h : lv.peak = none) :
    restPeak p lv c = 0 := by
  simp [restPeak, h]

theorem restPeak_some {p : ChoiceProblem} {lv : LevelSpec} {c : Choice} {k : Std.Usize}
    (h : lv.peak = some k) : restPeak p lv c = count (maxOf p c k.val) := by
  simp [restPeak, h]

/-- Component `j`'s count over the first `m` nodes `c` takes. -/
def partCnt (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (j : Option ℕ) (m : ℕ) : ℤ :=
  ∑ i ∈ Finset.range m, if Taken p c i then nodeCnt p lv j i else 0

/-- The values component `j` counts at the first `m` nodes `c` takes are finite. -/
def PartFin (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (j : Option ℕ) (m : ℕ) : Prop :=
  ∀ i < m, Taken p c i →
    (∀ a, lv.added = some a → (sumE p i a.val).isFinite = true) ∧
    ∀ q, j = some q → (sumE p i (lv.pieces.val[q]!).val).isFinite = true

theorem partCnt_succ (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (j : Option ℕ) (m : ℕ) :
    partCnt p lv c j (m + 1) =
      partCnt p lv c j m + if Taken p c m then nodeCnt p lv j m else 0 :=
  Finset.sum_range_succ _ _

/-- Component `j` of level `lv` at choice `c`, in counts of `2^-1074`: its nodes' added sums and
pieces, and for the rest the peak. -/
def compCnt (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (j : Option ℕ) : ℤ :=
  partCnt p lv c j p.node_owner.length + if j = none then restPeak p lv c else 0

theorem compCnt_some (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (q : ℕ) :
    compCnt p lv c (some q) = partCnt p lv c (some q) p.node_owner.length := by
  simp [compCnt]

theorem compCnt_none (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) :
    compCnt p lv c none = partCnt p lv c none p.node_owner.length + restPeak p lv c := by
  simp [compCnt]

/-- Every value component `j` counts at `c` is finite. -/
def CompFin (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (j : Option ℕ) : Prop :=
  PartFin p lv c j p.node_owner.length ∧
    ∀ k, j = none → lv.peak = some k → (maxOf p c k.val).isFinite = true

theorem neg_finite_iff (v : F64) : (IEEEFloat.neg v).isFinite = v.isFinite := by
  unfold IEEEFloat.neg
  split
  · rfl
  · have he : v.expField < 2 ^ binary64.e := Nat.mod_lt _ (Nat.two_pow_pos _)
    have hfe := IEEEFloat.ofFields_expField (f := binary64) (!v.sign) v.expField v.fracField
    rw [Nat.mod_eq_of_lt he] at hfe
    simp only [IEEEFloat.isFinite]
    rw [hfe]

/-- A signed datum, where finite: its datum finite, counting the signed count. -/
theorem signed_count {v : F64} (neg : Bool)
    (h : (if neg then IEEEFloat.neg v else v).isFinite = true) :
    v.isFinite = true ∧
      count (if neg then IEEEFloat.neg v else v) = (if neg then -1 else 1) * count v := by
  cases neg
  · simp only [Bool.false_eq_true, ↓reduceIte] at h ⊢
    exact ⟨h, by ring⟩
  · simp only [↓reduceIte] at h ⊢
    rw [neg_finite_iff] at h
    rw [(count_neg h).2]
    exact ⟨h, by ring⟩

/-- `add_times` of a signed datum holds the signed count. -/
theorem add_times_signed (acc : rime_facts.exact.ExactSum) (n : Std.U64) (v : F64) (neg : Bool)
    (sc : Std.Usize) (T : ℤ) (hacc : Holds acc T) (hsc : sc.val + 64 ≤ Usize.max) :
    acc.add_times n (if neg then IEEEFloat.neg v else v) sc ⦃ r =>
      Holds r (T + (if neg then -1 else 1) * n.val * count v * 2 ^ sc.val) ∧
      (r.non_finite.isFinite = true → acc.non_finite.isFinite = true ∧
        (n.val ≠ 0 → v.isFinite = true)) ⦄ := by
  apply WP.spec_mono (Rime.Facts.exact_add_times_holds acc n _ sc T hacc hsc)
  rintro r ⟨hr, hf⟩
  refine ⟨holds_congr (fun hrf => ?_) hr, fun hrf => ⟨(hf hrf).1, fun hn =>
    (signed_count neg ((hf hrf).2 hn)).1⟩⟩
  by_cases hn : n.val = 0
  · rw [hn]; ring
  · rw [(signed_count neg ((hf hrf).2 hn)).2]; ring

/-- `add_component(p, lv, c, w, n, scale, negated, acc)` holds `acc`'s count plus (or minus)
`n` times component `w`'s count at `c`, scaled by `2^scale`; where it stays finite, so was `acc`
and, `n` not zero, every value the component counts. -/
theorem add_component_spec (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (w : Component)
    (n : Std.U64) (sc : Std.Usize) (neg : Bool) (acc : rime_facts.exact.ExactSum) (T : ℤ)
    (hl : Laid p c) (hc : Feasible p c) (hlv : LevelLaid p lv) (hw : CompIn lv (compIdx w))
    (hsc : sc.val + 64 ≤ Usize.max) (hacc : Holds acc T) :
    add_component p lv c w n sc neg acc ⦃ r =>
      Holds r (T + (if neg then -1 else 1) * n.val * compCnt p lv c (compIdx w) * 2 ^ sc.val) ∧
      (r.non_finite.isFinite = true → acc.non_finite.isFinite = true ∧
        (n.val ≠ 0 → CompFin p lv c (compIdx w))) ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  obtain ⟨hpieces, hpeak, hadded⟩ := hlv
  unfold add_component
  apply WP.spec_bind (Pₘ := fun (st : Std.Usize × alloc.vec.Vec Std.Usize ×
      alloc.vec.Vec Std.Usize × alloc.vec.Vec Std.Usize × alloc.vec.Vec Std.Usize ×
      alloc.vec.Vec Std.Usize × alloc.vec.Vec Std.Usize × Std.Usize ×
      alloc.vec.Vec (alloc.vec.Vec F64) × Std.Usize × alloc.vec.Vec (alloc.vec.Vec F64) ×
      LevelSpec × Component × rime_facts.exact.ExactSum) =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2.1, st.2.2.2.2.1, st.2.2.2.2.2.1, st.2.2.2.2.2.2.1,
      st.2.2.2.2.2.2.2.1, st.2.2.2.2.2.2.2.2.1, st.2.2.2.2.2.2.2.2.2.1,
      st.2.2.2.2.2.2.2.2.2.2.1, st.2.2.2.2.2.2.2.2.2.2.2.1, st.2.2.2.2.2.2.2.2.2.2.2.2.1) =
      (p.num_classes, p.node_owner, p.child_indptr, p.child_classes, p.roots, p.cut_indptr,
        p.cut_nodes, p.sum_width, p.sums, p.max_width, p.maxes, lv, w) ∧
    Holds st.2.2.2.2.2.2.2.2.2.2.2.2.2 (T + (if neg then -1 else 1) * n.val *
      partCnt p lv c (compIdx w) p.node_owner.length * 2 ^ sc.val) ∧
    (st.2.2.2.2.2.2.2.2.2.2.2.2.2.non_finite.isFinite = true →
      acc.non_finite.isFinite = true ∧
        (n.val ≠ 0 → PartFin p lv c (compIdx w) p.node_owner.length)))
  · unfold add_component_loop
    apply loop.spec_decr_nat
      (fun (st : LevelSpec × Component × rime_facts.exact.ExactSum × Std.Usize) =>
        p.node_owner.length - st.2.2.2.val)
      (fun st => st.1 = lv ∧ st.2.1 = w ∧ st.2.2.2.val ≤ p.node_owner.length ∧
        Holds st.2.2.1 (T + (if neg then -1 else 1) * n.val *
          partCnt p lv c (compIdx w) st.2.2.2.val * 2 ^ sc.val) ∧
        (st.2.2.1.non_finite.isFinite = true → acc.non_finite.isFinite = true ∧
          (n.val ≠ 0 → PartFin p lv c (compIdx w) st.2.2.2.val)))
    · rintro ⟨lv1, w1, a1, m⟩ ⟨hlv1, hw1, hm, hh, hf⟩
      dsimp only at hlv1 hw1 hm hh hf ⊢
      rw [hlv1, hw1]
      unfold add_component_loop.body
      by_cases hmn : m.val < p.node_owner.length
      swap
      · rw [if_neg' (fun h => hmn ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        have hme : m.val = p.node_owner.length := by omega
        rw [hme] at hh hf
        exact ⟨rfl, hh, hf⟩
      rw [if_pos' ((vlt_len_iff _ _).mpr hmn)]
      step with takes_spec p c m hl hmn as ⟨b, hb⟩
      by_cases hbt : b = true
      · have htk : Taken p c m.val := hb.mp hbt
        rw [if_pos' hbt]
        -- The node's added sum, then its piece: its count in the component.
        apply WP.spec_bind (Pₘ := fun (st : LevelSpec × Component × rime_facts.exact.ExactSum) =>
          st.1 = lv ∧ st.2.1 = w ∧
          Holds st.2.2 (T + (if neg then -1 else 1) * n.val *
            partCnt p lv c (compIdx w) (m.val + 1) * 2 ^ sc.val) ∧
          (st.2.2.non_finite.isFinite = true → a1.non_finite.isFinite = true ∧
            (n.val ≠ 0 → (∀ a, lv.added = some a → (sumE p m.val a.val).isFinite = true) ∧
              ∀ q, compIdx w = some q →
                (sumE p m.val (lv.pieces.val[q]!).val).isFinite = true)))
        · apply WP.spec_bind (Pₘ := fun (st : Option Std.Usize × rime_facts.exact.ExactSum) =>
            st.1 = lv.added ∧
            Holds st.2 (T + (if neg then -1 else 1) * n.val *
                partCnt p lv c (compIdx w) m.val * 2 ^ sc.val +
              (if neg then -1 else 1) * n.val * addedCnt p lv m.val * 2 ^ sc.val) ∧
            (st.2.non_finite.isFinite = true → a1.non_finite.isFinite = true ∧
              (n.val ≠ 0 → ∀ a, lv.added = some a → (sumE p m.val a.val).isFinite = true)))
          · cases hadd : lv.added with
            | none =>
              rw [WP.spec_ok]
              refine ⟨rfl, holds_congr (fun _ => by rw [addedCnt_none hadd]; ring) hh,
                fun h => ⟨h, fun _ a ha => ?_⟩⟩
              simp at ha
            | some a =>
              simp only
              step with sum_of_spec p c hl m a hmn (hadded a hadd) as ⟨fl, hfl⟩
              step with signed_spec fl neg as ⟨fl1, hfl1⟩
              rw [hfl1]
              apply WP.spec_bind (add_times_signed a1 n fl neg sc _ hh hsc)
              rintro a3 ⟨h3, hf3⟩
              rw [WP.spec_ok]
              refine ⟨rfl, by rw [addedCnt_some hadd, ← hfl]; exact h3,
                fun h => ⟨(hf3 h).1, fun hn a' ha' => ?_⟩⟩
              have hfa := (hf3 h).2 hn
              rw [hfl] at hfa
              rw [← Option.some.inj ha']
              exact hfa
          · rintro ⟨o, a2⟩ ⟨ho, h2, hf2⟩
            dsimp only at ho h2 hf2
            apply WP.spec_bind (Pₘ := fun (es : rime_facts.exact.ExactSum) =>
              Holds es (T + (if neg then -1 else 1) * n.val *
                partCnt p lv c (compIdx w) (m.val + 1) * 2 ^ sc.val) ∧
              (es.non_finite.isFinite = true → a2.non_finite.isFinite = true ∧
                (n.val ≠ 0 → ∀ q, compIdx w = some q →
                  (sumE p m.val (lv.pieces.val[q]!).val).isFinite = true)))
            · rw [partCnt_succ, if_pos' htk]
              cases w with
              | Piece q =>
                simp only [compIdx, nodeCnt_some] at hw h2 ⊢
                have hq : q.val < lv.pieces.length := hw
                have hpl : lv.pieces.length = lv.pieces.val.length := rfl
                step with alloc.vec.Vec.index_usize_spec as ⟨i1, hi1⟩
                have hi1v : lv.pieces.val[q.val]! = i1 := by
                  rw [getElem!_pos _ _ (by omega), hi1]
                have hi1b : i1.val < p.sum_width.val :=
                  hpieces i1 (by rw [← hi1v]; exact get_mem _ _ (by omega))
                step with sum_of_spec p c hl m i1 hmn hi1b as ⟨fl, hfl⟩
                step with signed_spec fl neg as ⟨fl1, hfl1⟩
                rw [hfl1]
                apply WP.spec_mono (add_times_signed a2 n fl neg sc _ h2 hsc)
                rintro a3 ⟨h3, hf3⟩
                refine ⟨holds_congr (fun _ => ?_) h3,
                  fun h => ⟨(hf3 h).1, fun hn q' hq' => ?_⟩⟩
                · rw [hfl, hi1v]; ring
                · have := (hf3 h).2 hn
                  rw [hfl] at this
                  rw [← Option.some.inj hq', hi1v]
                  exact this
              | Rest =>
                simp only [compIdx, nodeCnt_none] at h2 ⊢
                show (ok a2) ⦃ _ ⦄
                rw [WP.spec_ok]
                refine ⟨holds_congr (fun _ => by ring) h2, fun h => ⟨h, fun _ q hq => ?_⟩⟩
                simp at hq
            · intro es ⟨hes, hfes⟩
              rw [WP.spec_ok]
              refine ⟨by rw [ho], rfl, hes, fun h => ?_⟩
              obtain ⟨ha2, hfm⟩ := hfes h
              obtain ⟨ha1, hfa⟩ := hf2 ha2
              exact ⟨ha1, fun hn => ⟨hfa hn, hfm hn⟩⟩
        · rintro ⟨lv2, w2, es⟩ ⟨hlv2, hw2, hes, hfes⟩
          dsimp only at hlv2 hw2 hes hfes
          step as ⟨m1, hm1⟩
          refine ⟨hlv2, hw2, by omega, by rw [hm1]; exact hes, fun h => ?_, by omega⟩
          obtain ⟨ha1, hfin1⟩ := hfes h
          obtain ⟨hacc', hfin⟩ := hf ha1
          refine ⟨hacc', fun hn i hi htki => ?_⟩
          rw [hm1] at hi
          rcases Nat.lt_or_ge i m.val with hlt | hge
          · exact hfin hn i hlt htki
          · have hie : i = m.val := by omega
            subst hie
            exact hfin1 hn
      · rw [if_neg' hbt]
        have hntk : ¬ Taken p c m.val := fun h => hbt (hb.mpr h)
        step as ⟨m1, hm1⟩
        refine ⟨by omega, ?_, fun h => ?_, by omega⟩
        · rw [hm1, partCnt_succ, if_neg' hntk, add_zero]; exact hh
        · obtain ⟨hacc', hfin⟩ := hf h
          refine ⟨hacc', fun hn i hi htki => ?_⟩
          rw [hm1] at hi
          rcases Nat.lt_or_ge i m.val with hlt | hge
          · exact hfin hn i hlt htki
          · exact absurd (show i = m.val by omega ▸ htki) hntk
    · refine ⟨rfl, rfl, by simp, holds_congr (fun _ => by simp [partCnt]) hacc,
        fun h => ⟨h, fun _ i hi => absurd hi (by simp)⟩⟩
  · rintro ⟨i, v, v1, v2, v3, v4, v5, i1, v6, i2, v7, lv1, w1, a1⟩ ⟨hst, hh, hf⟩
    simp only [Prod.mk.injEq] at hst
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _⟩ := hst
    subst i v v1 v2 v3 v4 v5 i1 v6 i2 v7 lv1 w1
    dsimp only [uncurry] at hh hf ⊢
    unfold CompFin
    cases w with
    | Piece q =>
      simp only [compIdx] at hh hf ⊢
      rw [WP.spec_ok, compCnt_some]
      exact ⟨hh, fun h => ⟨(hf h).1, fun hn => ⟨(hf h).2 hn, fun k hk => by simp at hk⟩⟩⟩
    | Rest =>
      simp only [compIdx] at hh hf ⊢
      rw [compCnt_none]
      cases hk : lv.peak with
      | none =>
        dsimp only
        rw [WP.spec_ok, restPeak_none hk]
        refine ⟨holds_congr (fun _ => by ring) hh, fun h => ⟨(hf h).1, fun hn =>
          ⟨(hf h).2 hn, fun k hk' => by simp_all⟩⟩⟩
      | some k =>
        dsimp only
        rw [restPeak_some hk]
        have hkb : k.val < p.max_width.val := hpeak k hk
        have hch : ∀ i m, chosenAt c i = some m → m < p.node_owner.length := fun i m h =>
          (taken_of_chosen hc h).1
        step with largest_spec p c k hl hkb hch as ⟨fl, hfl⟩
        step with signed_spec fl neg as ⟨fl1, hfl1⟩
        rw [hfl1]
        apply WP.spec_mono (add_times_signed a1 n fl neg sc _ hh hsc)
        rintro r ⟨hr, hfr⟩
        rw [hfl] at hr hfr
        refine ⟨holds_congr (fun _ => by ring) hr, fun h => ⟨(hf (hfr h).1).1, fun hn =>
          ⟨(hf (hfr h).1).2 hn, fun k' hk' => ?_⟩⟩⟩
        rw [← Option.some.inj hk']
        exact (hfr h).2 hn

/-! ## A choice's level, exactly -/

/-- What `level_at` builds at scale `2^sc`: each piece's and the rest's count, scaled, the values
each counts finite wherever its sum stays finite. -/
def LevelAtOk (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (sc : ℕ) (la : LevelAt) :
    Prop :=
  la.pieces.length = lv.pieces.length ∧
  (∀ q < lv.pieces.length, Holds la.pieces.val[q]! (compCnt p lv c (some q) * 2 ^ sc) ∧
    ((la.pieces.val[q]!).non_finite.isFinite = true → CompFin p lv c (some q))) ∧
  Holds la.rest (compCnt p lv c none * 2 ^ sc) ∧
  (la.rest.non_finite.isFinite = true → CompFin p lv c none)

theorem level_at_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (l sc : Std.Usize)
    (hl : Laid p c) (hc : Feasible p c) (hlL : l.val < obj.levels.length)
    (hlv : LevelLaid p (obj.levels.val[l.val]!)) (hsc : sc.val + 64 ≤ Usize.max) :
    level_at p obj c l sc ⦃ la => LevelAtOk p (obj.levels.val[l.val]!) c sc.val la ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  unfold level_at
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[l.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  rw [hlv'] at hlv ⊢
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  have hcap : lv.pieces.val.length ≤ Usize.max := lv.pieces.property
  apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec Std.Usize × Option Std.Usize ×
      Option Std.Usize × alloc.vec.Vec rime_facts.exact.ExactSum) =>
    st.1 = lv.pieces ∧ st.2.1 = lv.peak ∧ st.2.2.1 = lv.added ∧
    st.2.2.2.length = lv.pieces.length ∧
    ∀ q < lv.pieces.length, Holds st.2.2.2.val[q]! (compCnt p lv c (some q) * 2 ^ sc.val) ∧
      ((st.2.2.2.val[q]!).non_finite.isFinite = true → CompFin p lv c (some q)))
  · unfold level_at_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec rime_facts.exact.ExactSum × Std.Usize) =>
        lv.pieces.length - st.2.val)
      (fun st => st.2.val ≤ lv.pieces.length ∧ st.1.length = st.2.val ∧
        ∀ q < st.2.val, Holds st.1.val[q]! (compCnt p lv c (some q) * 2 ^ sc.val) ∧
          ((st.1.val[q]!).non_finite.isFinite = true → CompFin p lv c (some q)))
    · rintro ⟨ps, q⟩ ⟨hq, hpsl, hall⟩
      dsimp only at hq hpsl hall ⊢
      unfold level_at_loop.body
      by_cases hql : q.val < lv.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hql)]
        apply WP.spec_bind Rime.Facts.exact_new_holds
        intro s0 hs0
        apply WP.spec_bind (add_component_spec p lv c (Component.Piece q) 1#u64 sc false s0 0
          hl hc hlv hql hsc hs0)
        rintro s1 ⟨hs1, hf1⟩
        have hpsv : ps.length = ps.val.length := rfl
        step with alloc.vec.Vec.push_spec as ⟨ps1, hps1⟩
        step as ⟨q1, hq1⟩
        refine ⟨by omega, by simp [alloc.vec.Vec.length, hps1]; omega, fun j hj => ?_, by omega⟩
        rw [hps1]
        rcases Nat.lt_or_ge j q.val with hlt | hge
        · rw [get!_append_left _ _ _ (by omega)]
          exact hall j hlt
        · have hje : j = ps.val.length := by omega
          have hpq : ps.val.length = q.val := by omega
          have h1 : (1#u64).val = 1 := rfl
          rw [hje, get!_append_last, hpq]
          refine ⟨holds_congr (fun _ => ?_) hs1, fun h => (hf1 h).2 (by rw [h1]; decide)⟩
          simp only [compIdx, h1]
          rw [if_neg' Bool.false_ne_true]
          ring
      · rw [if_neg' (fun h => hql ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        have hqe : q.val = lv.pieces.length := by omega
        rw [hqe] at hpsl hall
        exact ⟨rfl, rfl, rfl, hpsl, hall⟩
    · exact ⟨by simp, by simp, fun q hq => absurd hq (by simp)⟩
  · rintro ⟨v, o, o1, ps⟩ ⟨hv, ho, ho1, hpsl, hall⟩
    dsimp only at hv ho ho1 hpsl hall
    subst hv ho ho1
    apply WP.spec_bind Rime.Facts.exact_new_holds
    intro r0 hr0
    have hlveq : ({ pieces := lv.pieces, peak := lv.peak, added := lv.added } : LevelSpec) = lv :=
      rfl
    rw [hlveq]
    apply WP.spec_bind (add_component_spec p lv c Component.Rest 1#u64 sc false r0 0 hl hc hlv
      trivial hsc hr0)
    rintro r1 ⟨hr1, hfr1⟩
    rw [WP.spec_ok]
    have h1 : (1#u64).val = 1 := rfl
    refine ⟨hpsl, hall, holds_congr (fun _ => ?_) hr1, fun h => (hfr1 h).2 (by rw [h1]; decide)⟩
    simp only [compIdx, h1]
    rw [if_neg' Bool.false_ne_true]
    ring

/-- Every sum of a level exact: its pieces' counts and the rest's. -/
def LevelExact (la : LevelAt) (Ts : ℕ → ℤ) (R : ℤ) : Prop :=
  (∀ q < la.pieces.length, ExactAt la.pieces.val[q]! (Ts q)) ∧ ExactAt la.rest R

/-- `level_infinite(la)`: where it fails, every sum of the level is exact. -/
theorem level_infinite_spec (la : LevelAt) (Ts : ℕ → ℤ) (R : ℤ)
    (hp : ∀ q < la.pieces.length, Holds la.pieces.val[q]! (Ts q)) (hr : Holds la.rest R) :
    level_infinite la ⦃ b => b = false → LevelExact la Ts R ⦄ := by
  have hpl : la.pieces.length = la.pieces.val.length := rfl
  unfold level_infinite
  apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec rime_facts.exact.ExactSum ×
      rime_facts.exact.ExactSum × Std.Usize) =>
    st.1 = la.pieces ∧ st.2.1 = la.rest ∧ st.2.2.val ≤ la.pieces.length ∧
    ∀ q < st.2.2.val, ExactAt la.pieces.val[q]! (Ts q))
  · unfold level_infinite_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => la.pieces.length - i.val)
      (fun (i : Std.Usize) => i.val ≤ la.pieces.length ∧
        ∀ q < i.val, ExactAt la.pieces.val[q]! (Ts q))
    · rintro i ⟨hi, hall⟩
      unfold level_infinite_loop.body
      by_cases hil : i.val < la.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
        step with alloc.vec.Vec.index_usize_spec as ⟨es, hes⟩
        have hesv : la.pieces.val[i.val]! = es := by rw [getElem!_pos _ _ (by omega), hes]
        step with Rime.Facts.exact_is_finite_spec as ⟨b, hb⟩
        by_cases hbt : b = true
        · rw [if_pos' hbt]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun q hq => ?_, by omega⟩
          rcases Nat.lt_or_ge q i.val with h | h
          · exact hall q h
          · rw [show q = i.val by omega, hesv]
            exact Rime.Facts.exactAt_of (by rw [← hesv]; exact hp i.val hil) (hb hbt)
        · rw [if_neg' hbt, WP.spec_ok]
          exact ⟨rfl, rfl, hi, hall⟩
      · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, rfl, hi, hall⟩
    · exact ⟨by simp, fun q hq => absurd hq (by simp)⟩
  · rintro ⟨v, es, i⟩ ⟨hv, hes, hi, hall⟩
    dsimp only at hv hes hi hall
    subst hv hes
    dsimp only [uncurry]
    by_cases hil : i.val < la.pieces.length
    · rw [if_pos' ((vlt_len_iff _ _).mpr hil), WP.spec_ok]
      intro h; exact absurd h (by decide)
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h))]
      step with Rime.Facts.exact_is_finite_spec as ⟨b, hb⟩
      intro hnb
      have hbt : b = true := by simpa using hnb
      exact ⟨fun q hq => hall q (by omega), Rime.Facts.exactAt_of hr (hb hbt)⟩

/-- `at_least_all(s, la)`: whether `s`'s exact count is at least every component's. -/
theorem at_least_all_spec (s : rime_facts.exact.ExactSum) (la : LevelAt) (S : ℤ)
    (Ts : ℕ → ℤ) (R : ℤ) (hs : ExactAt s S) (hla : LevelExact la Ts R) :
    at_least_all s la ⦃ b => (b = true ↔ (∀ q < la.pieces.length, Ts q ≤ S) ∧ R ≤ S) ⦄ := by
  have hpl : la.pieces.length = la.pieces.val.length := rfl
  obtain ⟨hpe, hre⟩ := hla
  unfold at_least_all
  apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec rime_facts.exact.ExactSum ×
      rime_facts.exact.ExactSum × Std.Usize) =>
    st.1 = la.pieces ∧ st.2.1 = la.rest ∧ st.2.2.val ≤ la.pieces.length ∧
    (∀ q < st.2.2.val, Ts q ≤ S) ∧ (st.2.2.val < la.pieces.length → S < Ts st.2.2.val))
  · unfold at_least_all_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => la.pieces.length - i.val)
      (fun (i : Std.Usize) => i.val ≤ la.pieces.length ∧ ∀ q < i.val, Ts q ≤ S)
    · rintro i ⟨hi, hall⟩
      unfold at_least_all_loop.body
      by_cases hil : i.val < la.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
        step with alloc.vec.Vec.index_usize_spec as ⟨es, hes⟩
        have hesv : la.pieces.val[i.val]! = es := by rw [getElem!_pos _ _ (by omega), hes]
        have hese : ExactAt es (Ts i.val) := hesv ▸ hpe i.val hil
        step with Rime.Facts.at_least_exact s es hs hese as ⟨b, hb⟩
        by_cases hbt : b = true
        · rw [if_pos' hbt]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun q hq => ?_, by omega⟩
          rcases Nat.lt_or_ge q i.val with h | h
          · exact hall q h
          · rw [show q = i.val by omega]; exact hb.mp hbt
        · rw [if_neg' hbt, WP.spec_ok]
          exact ⟨rfl, rfl, hi, hall, fun _ => lt_of_not_ge fun h => hbt (hb.mpr h)⟩
      · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, rfl, hi, hall, fun h => absurd h hil⟩
    · exact ⟨by simp, fun q hq => absurd hq (by simp)⟩
  · rintro ⟨v, es, i⟩ ⟨hv, hes, hi, hall, hstop⟩
    dsimp only at hv hes hi hall hstop
    subst hv hes
    dsimp only [uncurry]
    by_cases hie : i.val = la.pieces.length
    · rw [if_pos' (by rw [usize_eq_iff, alloc.vec.Vec.len_val]; exact hie)]
      apply WP.spec_mono (Rime.Facts.at_least_exact s la.rest hs hre)
      intro b hb
      rw [hb]
      exact ⟨fun h => ⟨fun q hq => hall q (by omega), h⟩, fun h => h.2⟩
    · rw [if_neg' (by rw [usize_eq_iff, alloc.vec.Vec.len_val]; exact hie), WP.spec_ok]
      constructor
      · intro h; exact absurd h (by decide)
      · intro h
        have := h.1 i.val (by omega)
        exact absurd (hstop (by omega)) (not_lt.mpr this)

/-- `exceeds_level(s, la)`: where it holds, `s`'s exact count exceeds every component's. -/
theorem exceeds_level_spec (s : rime_facts.exact.ExactSum) (la : LevelAt) (S : ℤ)
    (Ts : ℕ → ℤ) (R : ℤ) (hs : ExactAt s S) (hla : LevelExact la Ts R) :
    exceeds_level s la ⦃ b => b = true → (∀ q < la.pieces.length, Ts q < S) ∧ R < S ⦄ := by
  have hpl : la.pieces.length = la.pieces.val.length := rfl
  obtain ⟨hpe, hre⟩ := hla
  unfold exceeds_level
  apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec rime_facts.exact.ExactSum ×
      rime_facts.exact.ExactSum × Std.Usize) =>
    st.1 = la.pieces ∧ st.2.1 = la.rest ∧ st.2.2.val ≤ la.pieces.length ∧
    ∀ q < st.2.2.val, Ts q < S)
  · unfold exceeds_level_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => la.pieces.length - i.val)
      (fun (i : Std.Usize) => i.val ≤ la.pieces.length ∧ ∀ q < i.val, Ts q < S)
    · rintro i ⟨hi, hall⟩
      unfold exceeds_level_loop.body
      by_cases hil : i.val < la.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
        step with alloc.vec.Vec.index_usize_spec as ⟨es, hes⟩
        have hesv : la.pieces.val[i.val]! = es := by rw [getElem!_pos _ _ (by omega), hes]
        have hese : ExactAt es (Ts i.val) := hesv ▸ hpe i.val hil
        step with Rime.Facts.at_least_exact es s hese hs as ⟨b, hb⟩
        by_cases hbt : b = true
        · rw [if_pos' hbt, WP.spec_ok]
          exact ⟨rfl, rfl, hi, hall⟩
        · rw [if_neg' hbt]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun q hq => ?_, by omega⟩
          rcases Nat.lt_or_ge q i.val with h | h
          · exact hall q h
          · rw [show q = i.val by omega]; exact lt_of_not_ge fun h' => hbt (hb.mpr h')
      · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, rfl, hi, hall⟩
    · exact ⟨by simp, fun q hq => absurd hq (by simp)⟩
  · rintro ⟨v, es, i⟩ ⟨hv, hes, hi, hall⟩
    dsimp only at hv hes hi hall
    subst hv hes
    dsimp only [uncurry]
    by_cases hie : i.val = la.pieces.length
    · rw [if_pos' (by rw [usize_eq_iff, alloc.vec.Vec.len_val]; exact hie)]
      step with Rime.Facts.at_least_exact la.rest s hre hs as ⟨b, hb⟩
      intro hnb
      have hbf : b = false := by simpa using hnb
      exact ⟨fun q hq => hall q (by omega), lt_of_not_ge fun h => by simp [hb.mpr h] at hbf⟩
    · rw [if_neg' (by rw [usize_eq_iff, alloc.vec.Vec.len_val]; exact hie), WP.spec_ok]
      intro h; exact absurd h (by decide)

/-- A component's exact count among a level's. -/
def compVal (Ts : ℕ → ℤ) (R : ℤ) : Component → ℤ
  | .Piece q => Ts q.val
  | .Rest => R

/-- `top_component(la)`: a component of the level at least every other. -/
theorem top_component_spec (la : LevelAt) (Ts : ℕ → ℤ) (R : ℤ) (hla : LevelExact la Ts R) :
    top_component la ⦃ w =>
      (∀ q, w = .Piece q → q.val < la.pieces.length) ∧
      (∀ q < la.pieces.length, Ts q ≤ compVal Ts R w) ∧ R ≤ compVal Ts R w ⦄ := by
  have hpl : la.pieces.length = la.pieces.val.length := rfl
  have hla' := hla
  obtain ⟨hpe, hre⟩ := hla'
  unfold top_component
  apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec rime_facts.exact.ExactSum × Std.Usize) =>
    st.1 = la.pieces ∧ st.2.val ≤ la.pieces.length ∧
    (∀ j < st.2.val, ¬ ((∀ q < la.pieces.length, Ts q ≤ Ts j) ∧ R ≤ Ts j)) ∧
    (st.2.val < la.pieces.length →
      (∀ q < la.pieces.length, Ts q ≤ Ts st.2.val) ∧ R ≤ Ts st.2.val))
  · unfold top_component_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => la.pieces.length - i.val)
      (fun (i : Std.Usize) => i.val ≤ la.pieces.length ∧
        ∀ j < i.val, ¬ ((∀ q < la.pieces.length, Ts q ≤ Ts j) ∧ R ≤ Ts j))
    · rintro i ⟨hi, hall⟩
      unfold top_component_loop.body
      by_cases hil : i.val < la.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
        step with alloc.vec.Vec.index_usize_spec as ⟨es, hes⟩
        have hesv : la.pieces.val[i.val]! = es := by rw [getElem!_pos _ _ (by omega), hes]
        have hese : ExactAt es (Ts i.val) := hesv ▸ hpe i.val hil
        step with at_least_all_spec es la (Ts i.val) Ts R hese hla as ⟨b, hb⟩
        by_cases hbt : b = true
        · rw [if_pos' hbt, WP.spec_ok]
          exact ⟨rfl, hi, hall, fun _ => hb.mp hbt⟩
        · rw [if_neg' hbt]
          step as ⟨i1, hi1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          rcases Nat.lt_or_ge j i.val with h | h
          · exact hall j h
          · rw [show j = i.val by omega]; exact fun h' => hbt (hb.mpr h')
      · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, hi, hall, fun h => absurd h hil⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro ⟨v, i⟩ ⟨hv, hi, hall, htop⟩
    dsimp only at hv hi hall htop
    subst hv
    dsimp only [uncurry]
    by_cases hil : i.val < la.pieces.length
    · rw [if_pos' ((vlt_len_iff _ _).mpr hil), WP.spec_ok]
      refine ⟨fun q hq => by simp only [Component.Piece.injEq] at hq; rw [← hq]; exact hil, ?_⟩
      exact htop hil
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      -- No piece is at least every component, so the rest is: a largest piece would be.
      refine ⟨fun q hq => by simp at hq, fun q0 hq0 => ?_, le_rfl⟩
      show Ts q0 ≤ R
      by_contra hR
      rw [not_le] at hR
      have hne : (Finset.range la.pieces.length).Nonempty := ⟨q0, Finset.mem_range.mpr hq0⟩
      obtain ⟨j, hjm, hjmax⟩ := Finset.exists_max_image _ Ts hne
      have hj := Finset.mem_range.mp hjm
      exact hall j (by omega) ⟨fun q hq => hjmax q (Finset.mem_range.mpr hq),
        le_trans (le_of_lt hR) (hjmax q0 (Finset.mem_range.mpr hq0))⟩

/-! ## The tree walk's fixings -/

/-- `x` agrees with fixing `fix`: it takes every node fixed taken and none fixed untaken. -/
def AgreesFix (p : ChoiceProblem) (fix : List Std.U8) (x : Choice) : Prop :=
  ∀ n < p.node_owner.length, (fix[n]! = TAKEN → Taken p x n) ∧ (fix[n]! = UNTAKEN → ¬ Taken p x n)

/-- `x` agrees with the first `d` splits above the walk: taken exactly where in a taken branch. -/
def AgreesUpTo (p : ChoiceProblem) (stack : List Std.Usize) (second : List Bool) (d : ℕ)
    (x : Choice) : Prop :=
  ∀ e < d, (Taken p x (stack[e]!).val ↔ second[e]! = true)

/-- `x` lies in a taken branch still to walk: below a split in its untaken branch, agreeing
above. -/
def Pending (p : ChoiceProblem) (stack : List Std.Usize) (second : List Bool) (depth : ℕ)
    (x : Choice) : Prop :=
  ∃ d < depth, second[d]! = false ∧ AgreesUpTo p stack second d x ∧ Taken p x (stack[d]!).val

/-- The walk's fixing is its stack of splits: each split node fixed by its branch, distinct and a
node, every other node free. -/
def Stacked (p : ChoiceProblem) (fix : List Std.U8) (stack : List Std.Usize) (second : List Bool)
    (depth : ℕ) : Prop :=
  fix.length = p.node_owner.length ∧ depth ≤ stack.length ∧ stack.length = second.length ∧
  (∀ e < depth, (stack[e]!).val < p.node_owner.length) ∧
  (∀ e < depth, ∀ e' < depth, (stack[e]!).val = (stack[e']!).val → e = e') ∧
  (∀ e < depth, fix[(stack[e]!).val]! = if second[e]! then TAKEN else UNTAKEN) ∧
  ∀ n < p.node_owner.length, (∀ e < depth, (stack[e]!).val ≠ n) → fix[n]! = FREE

theorem taken_ne_untaken : TAKEN ≠ UNTAKEN := fun h => by
  have := congrArg UScalar.val h
  simp [TAKEN, UNTAKEN] at this

theorem free_ne_taken : FREE ≠ TAKEN := fun h => by
  have := congrArg UScalar.val h
  simp [FREE, TAKEN] at this

theorem free_ne_untaken : FREE ≠ UNTAKEN := fun h => by
  have := congrArg UScalar.val h
  simp [FREE, UNTAKEN] at this

/-- On a stacked fixing, agreeing with it is agreeing with every split. -/
theorem agreesFix_iff {p : ChoiceProblem} {fix : List Std.U8} {stack : List Std.Usize}
    {second : List Bool} {depth : ℕ} (hs : Stacked p fix stack second depth) (x : Choice) :
    AgreesFix p fix x ↔ AgreesUpTo p stack second depth x := by
  obtain ⟨-, -, -, hlt, -, hfix, hfree⟩ := hs
  constructor
  · intro h e he
    have hfe := hfix e he
    constructor
    · intro ht
      by_contra hs2
      rw [Bool.not_eq_true] at hs2
      rw [hs2] at hfe
      exact (h _ (hlt e he)).2 (by simpa using hfe) ht
    · intro hs2
      rw [hs2] at hfe
      exact (h _ (hlt e he)).1 (by simpa using hfe)
  · intro h n hn
    by_cases hin : ∃ e < depth, (stack[e]!).val = n
    · obtain ⟨e, he, rfl⟩ := hin
      have hfe := hfix e he
      constructor
      · intro ht
        rw [ht] at hfe
        split_ifs at hfe with hs2
        · exact (h e he).mpr hs2
        · exact absurd hfe taken_ne_untaken
      · intro hu htk
        rw [hu] at hfe
        split_ifs at hfe with hs2
        · exact taken_ne_untaken hfe.symm
        · exact hs2 ((h e he).mp htk)
    · push Not at hin
      have hf := hfree n hn hin
      exact ⟨fun ht => absurd (hf.symm.trans ht) free_ne_taken,
        fun hu => absurd (hf.symm.trans hu) free_ne_untaken⟩

theorem list_get!_set {α : Type} [Inhabited α] (l : List α) (i j : ℕ) (v : α)
    (hi : i < l.length) : (l.set i v)[j]! = if j = i then v else l[j]! := by
  by_cases hj : j < l.length
  · rw [getElem!_pos (l.set i v) j (by simpa using hj), getElem!_pos l j hj, List.getElem_set]
    split_ifs with h1 h2 h2
    · rfl
    · exact absurd h1.symm h2
    · exact absurd h2.symm h1
    · rfl
  · rw [getElem!_neg (l.set i v) j (by simpa using hj), getElem!_neg l j hj]
    split_ifs with h
    · omega
    · rfl

/-- `backup`: after a closed leaf, pops the splits in their taken branch and turns the nearest in
its untaken branch to its taken one; every choice still to walk then agrees with the new fixing or
stays to walk, and where none is left there was none. -/
theorem backup_spec (p : ChoiceProblem) (fix : Slice Std.U8) (stack : Slice Std.Usize)
    (second : Slice Bool) (depth : Std.Usize)
    (hs : Stacked p fix.val stack.val second.val depth.val) :
    backup fix stack second depth ⦃ r =>
      Stacked p r.2.1.val stack.val r.2.2.1.val r.2.2.2.val ∧
      r.2.2.1.length = second.length ∧
      ∀ x, Pending p stack.val second.val depth.val x →
        r.1 = true ∧
          (AgreesFix p r.2.1.val x ∨ Pending p stack.val r.2.2.1.val r.2.2.2.val x) ⦄ := by
  have hsl : second.length = second.val.length := rfl
  have hstl : stack.length = stack.val.length := rfl
  have hfl : fix.length = fix.val.length := rfl
  unfold backup backup_loop
  apply loop.spec_decr_nat
    (fun (st : Slice Std.U8 × Slice Bool × Std.Usize × Bool) =>
      2 * st.2.2.1.val + if st.2.2.2 then 0 else 1)
    (fun st => Stacked p st.1.val stack.val st.2.1.val st.2.2.1.val ∧
      st.2.1.length = second.length ∧ st.2.2.1.val ≤ depth.val ∧
      (st.2.2.2 = false → (∀ e < st.2.2.1.val, st.2.1.val[e]! = second.val[e]!) ∧
        ∀ e, st.2.2.1.val ≤ e → e < depth.val → second.val[e]! = true) ∧
      (st.2.2.2 = true → ∀ x, Pending p stack.val second.val depth.val x →
        AgreesFix p st.1.val x ∨ Pending p stack.val st.2.1.val st.2.2.1.val x))
  · rintro ⟨f, sc, d, res⟩ ⟨hS, hscl, hd, hfalse, htrue⟩
    dsimp only at hS hscl hd hfalse htrue ⊢
    obtain ⟨hfixl, hdl, hssl, hlt, hdist, hfix, hfree⟩ := hS
    have hscl' : sc.length = sc.val.length := rfl
    unfold backup_loop.body
    cases res
    · simp only [Bool.false_eq_true, ↓reduceIte]
      obtain ⟨hsame, hrest⟩ := hfalse rfl
      by_cases hd0 : 0 < d.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by simpa using hd0))]
        step as ⟨d1, hd1⟩
        step with Slice.index_usize_spec as ⟨b, hb⟩
        have hbv : sc.val[d1.val]! = b := by rw [getElem!_pos _ _ (by omega), hb]
        cases b
        · simp only [Bool.false_eq_true, ↓reduceIte]
          step with Slice.index_usize_spec as ⟨m, hm⟩
          have hmv : stack.val[d1.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
          have hmN : m.val < f.val.length := by
            have := hlt d1.val (by omega); rw [hmv] at this; have : f.length = f.val.length := rfl
            omega
          step with Slice.update_spec as ⟨f1, hf1⟩
          step with Slice.update_spec as ⟨sc1, hsc1⟩
          replace hf1 : f1.val = f.val.set m.val TAKEN := by rw [hf1, Slice.set_val_eq]
          replace hsc1 : sc1.val = sc.val.set d1.val true := by rw [hsc1, Slice.set_val_eq]
          refine ⟨⟨by rw [hf1, List.length_set]; exact hfixl, hdl, ?_, fun e he => hlt e he,
            hdist, fun e he => ?_, fun n hn hne => ?_⟩, ?_, hd, fun h => by simp at h,
            fun _ x hx => ?_, by simp⟩
          · rw [hsc1, List.length_set]; exact hssl
          · rw [hf1, hsc1, list_get!_set _ _ _ _ (by omega), list_get!_set _ _ _ _ (by omega)]
            by_cases he1 : e = d1.val
            · rw [if_pos' he1, ← hmv, he1, if_pos' rfl]; rfl
            · have hne : (stack.val[e]!).val ≠ m.val := fun h' =>
                he1 (hdist e he d1.val (by omega) (by rw [h', hmv]))
              rw [if_neg' he1, if_neg' hne]
              exact hfix e he
          · rw [hf1, list_get!_set _ _ _ _ (by omega)]
            have hnm : n ≠ m.val := fun h' => hne d1.val (by omega) (by rw [hmv, h'])
            rw [if_neg' hnm]
            exact hfree n hn hne
          · show sc1.val.length = second.val.length
            rw [hsc1, List.length_set]; exact hscl
          · obtain ⟨d0, hd0l, hs0, hag, htk⟩ := hx
            have hd0d : d0 ≤ d1.val := by
              by_contra hgt
              have := hrest d0 (by omega) hd0l
              rw [hs0] at this; exact absurd this (by decide)
            rcases Nat.lt_or_ge d0 d1.val with hlt0 | hge0
            · right
              refine ⟨d0, by omega, ?_, fun e he => ?_, htk⟩
              · rw [hsc1, list_get!_set _ _ _ _ (by omega), if_neg' (by omega),
                  hsame d0 (by omega)]
                exact hs0
              · rw [hsc1, list_get!_set _ _ _ _ (by omega), if_neg' (by omega),
                  hsame e (by omega)]
                exact hag e he
            · have hd0e : d0 = d1.val := by omega
              subst hd0e
              left
              have hS' : Stacked p f1.val stack.val sc1.val d.val := by
                refine ⟨by rw [hf1, List.length_set]; exact hfixl, hdl,
                  by rw [hsc1, List.length_set]; exact hssl, fun e he => hlt e he, hdist,
                  fun e he => ?_, fun n hn hne => ?_⟩
                · rw [hf1, hsc1, list_get!_set _ _ _ _ (by omega),
                    list_get!_set _ _ _ _ (by omega)]
                  by_cases he1 : e = d1.val
                  · rw [if_pos' he1, ← hmv, he1, if_pos' rfl]; rfl
                  · have hne : (stack.val[e]!).val ≠ m.val := fun h' =>
                      he1 (hdist e he d1.val (by omega) (by rw [h', hmv]))
                    rw [if_neg' he1, if_neg' hne]
                    exact hfix e he
                · rw [hf1, list_get!_set _ _ _ _ (by omega)]
                  have hnm : n ≠ m.val := fun h' => hne d1.val (by omega) (by rw [hmv, h'])
                  rw [if_neg' hnm]
                  exact hfree n hn hne
              rw [agreesFix_iff hS']
              intro e he
              rw [hsc1, list_get!_set _ _ _ _ (by omega)]
              by_cases he1 : e = d1.val
              · rw [if_pos' he1, he1]
                simp only [iff_true]
                exact htk
              · rw [if_neg' he1, hsame e (by omega)]
                exact hag e (by omega)
        · simp only [↓reduceIte]
          step with Slice.index_usize_spec as ⟨m, hm⟩
          have hmv : stack.val[d1.val]! = m := by rw [getElem!_pos _ _ (by omega), hm]
          have hmN : m.val < f.val.length := by
            have := hlt d1.val (by omega); rw [hmv] at this; have : f.length = f.val.length := rfl
            omega
          step with Slice.update_spec as ⟨f1, hf1⟩
          replace hf1 : f1.val = f.val.set m.val FREE := by rw [hf1, Slice.set_val_eq]
          refine ⟨⟨by rw [hf1, List.length_set]; exact hfixl, by omega, hssl,
            fun e he => hlt e (by omega),
            fun e he e' he' h => hdist e (by omega) e' (by omega) h, fun e he => ?_,
            fun n hn hne => ?_⟩, hscl, by omega, fun _ => ⟨fun e he => hsame e (by omega),
            fun e he1 he2 => ?_⟩, fun h => by simp at h, by
              simp only [Bool.false_eq_true, ↓reduceIte]; omega⟩
          · rw [hf1, list_get!_set _ _ _ _ (by omega)]
            have hne : (stack.val[e]!).val ≠ m.val := fun h' =>
              (by omega : e ≠ d1.val) (hdist e (by omega) d1.val (by omega) (by rw [h', hmv]))
            rw [if_neg' hne]
            exact hfix e (by omega)
          · rw [hf1, list_get!_set _ _ _ _ (by omega)]
            by_cases hnm : n = m.val
            · rw [if_pos' hnm]
            · rw [if_neg' hnm]
              exact hfree n hn fun e he => by
                rcases Nat.lt_or_ge e d1.val with h' | h'
                · exact hne e h'
                · rw [show e = d1.val by omega, hmv]; exact Ne.symm hnm
          · rcases Nat.lt_or_ge e d1.val with h' | h'
            · omega
            rcases Nat.eq_or_lt_of_le h' with h'' | h''
            · rw [← h'', ← hsame d1.val (by omega), hbv]
            · exact hrest e (by omega) he2
      · rw [if_neg' (fun h => hd0 (by have := (UScalar.lt_equiv _ _).mp h; simpa using this))]
        rw [WP.spec_ok]
        refine ⟨⟨hfixl, hdl, hssl, hlt, hdist, hfix, hfree⟩, hscl, fun x hx => ?_⟩
        obtain ⟨d0, hd0l, hs0, -, -⟩ := hx
        have := hrest d0 (by omega) hd0l
        rw [hs0] at this
        exact absurd this (by decide)
    · simp only [↓reduceIte, WP.spec_ok]
      exact ⟨⟨hfixl, hdl, hssl, hlt, hdist, hfix, hfree⟩, hscl,
        fun x hx => ⟨trivial, htrue rfl x hx⟩⟩
  · refine ⟨hs, rfl, le_rfl, fun _ => ⟨fun _ _ => rfl, fun e h1 h2 => ?_⟩, fun h => by simp at h⟩
    simp only at h1 h2
    omega

/-! ## Charging reduced costs -/

/-- `charge(red, m, n, x, scale)`: adds `n · x · 2^scale` to node `m`'s reduced cost where `x` is
finite, or marks it infinite where it is not (and `n` is not zero); every other node's unchanged. -/
theorem charge_spec (r : Slice Reduced) (m : Std.Usize) (n : Std.U64) (x : F64) (sc : Std.Usize)
    (T : ℤ) (hm : m.val < r.length) (hsc : sc.val + 64 ≤ Usize.max)
    (hT : Holds (r.val[m.val]!).sum T) :
    charge r m n x sc ⦃ r' => r'.length = r.length ∧
      (∀ i, i ≠ m.val → r'.val[i]! = r.val[i]!) ∧
      Holds (r'.val[m.val]!).sum
        (T + if x.isFinite then (n.val : ℤ) * count x * 2 ^ sc.val else 0) ∧
      ((r'.val[m.val]!).infinite = true ↔
        ((r.val[m.val]!).infinite = true ∨ (n.val ≠ 0 ∧ x.isFinite = false))) ⦄ := by
  have hrl : r.length = r.val.length := rfl
  unfold charge
  by_cases hn : n = 0#u64
  · rw [if_pos' hn, WP.spec_ok]
    have hn0 : n.val = 0 := by rw [hn]; rfl
    refine ⟨rfl, fun _ _ => rfl, holds_congr (fun _ => by split <;> simp [hn0]) hT, ?_⟩
    constructor
    · intro h; exact Or.inl h
    · rintro (h | ⟨h, -⟩)
      · exact h
      · exact absurd hn0 h
  rw [if_neg' hn]
  have hn0 : n.val ≠ 0 := fun h => hn (scalar_eq_of_val (by rw [h]; rfl))
  simp only [lift, bind_ok, core.f64.is_finite]
  by_cases hx : x.isFinite = true
  · rw [if_pos' hx]
    step with Slice.index_mut_usize_spec as ⟨r1, back, hr1, hback⟩
    have hr1v : r.val[m.val]! = r1 := by rw [getElem!_pos _ _ (by omega), hr1]
    rw [hr1v] at hT
    apply WP.spec_bind (Rime.Facts.exact_add_times_holds r1.sum n x sc T hT hsc)
    rintro es ⟨hes, -⟩
    rw [WP.spec_ok, hback, Slice.set_val_eq]
    refine ⟨by simp [Slice.length], fun i hi => by rw [list_get!_set _ _ _ _ (by omega),
      if_neg' hi], ?_, ?_⟩
    · rw [list_get!_set _ _ _ _ (by omega), if_pos' rfl, if_pos' hx]
      exact hes
    · rw [list_get!_set _ _ _ _ (by omega), if_pos' rfl, hr1v]
      constructor
      · intro h; exact Or.inl h
      · rintro (h | ⟨-, h⟩)
        · exact h
        · rw [hx] at h; exact absurd h (by decide)
  · rw [if_neg' hx]
    rw [Bool.not_eq_true] at hx
    step with Slice.index_mut_usize_spec as ⟨r1, back, hr1, hback⟩
    have hr1v : r.val[m.val]! = r1 := by rw [getElem!_pos _ _ (by omega), hr1]
    rw [hback, Slice.set_val_eq]
    refine ⟨by simp [Slice.length], fun i hi => by rw [list_get!_set _ _ _ _ (by omega),
      if_neg' hi], ?_, ?_⟩
    · rw [list_get!_set _ _ _ _ (by omega), if_pos' rfl, if_neg' (by rw [hx]; decide)]
      rw [← hr1v]
      exact holds_congr (fun _ => by ring) hT
    · rw [list_get!_set _ _ _ _ (by omega), if_pos' rfl]
      exact ⟨fun _ => Or.inr ⟨hn0, hx⟩, fun _ => rfl⟩

/-- `infinite_at(p, obj, l, m)`: where it holds, one of node `m`'s values level `l` reads is
infinite. -/
theorem infinite_at_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (hl : Laid p c)
    (l m : Std.Usize) (hlL : l.val < obj.levels.length)
    (hlv : LevelLaid p (obj.levels.val[l.val]!)) (hm : m.val < p.node_owner.length) :
    infinite_at p obj l m ⦃ b => b = true →
      (∃ q ∈ (obj.levels.val[l.val]!).pieces.val, (sumE p m.val q.val).isInf = true) ∨
      (∃ k, (obj.levels.val[l.val]!).peak = some k ∧ (maxE p m.val k.val).isInf = true) ∨
      (∃ a, (obj.levels.val[l.val]!).added = some a ∧ (sumE p m.val a.val).isInf = true) ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  obtain ⟨hpieces, hpeak, hadded⟩ := hlv
  have hlaid := hl
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, hml, hmrows⟩ := hlaid
  unfold infinite_at
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[l.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  rw [hlv'] at hpieces hpeak hadded ⊢
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (st : alloc.vec.Vec Std.Usize × Option Std.Usize ×
      Option Std.Usize × Std.Usize) =>
    st.1 = lv.pieces ∧ st.2.1 = lv.peak ∧ st.2.2.1 = lv.added ∧
    (st.2.2.2.val < lv.pieces.length →
      ∃ q ∈ lv.pieces.val, (sumE p m.val q.val).isInf = true))
  · unfold infinite_at_loop
    apply loop.spec_decr_nat (fun (q : Std.Usize) => lv.pieces.length - q.val)
      (fun (q : Std.Usize) => q.val ≤ lv.pieces.length)
    · intro q hq
      unfold infinite_at_loop.body
      by_cases hql : q.val < lv.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hql)]
        step with alloc.vec.Vec.index_usize_spec as ⟨i1, hi1⟩
        have hi1v : lv.pieces.val[q.val]! = i1 := by rw [getElem!_pos _ _ (by omega), hi1]
        have hmem : i1 ∈ lv.pieces.val := by rw [← hi1v]; exact get_mem _ _ (by omega)
        step with sum_of_spec p c hl m i1 hm (hpieces i1 hmem) as ⟨fl, hfl⟩
        simp only [lift, bind_ok, core.f64.is_infinite]
        by_cases hinf : fl.isInf = true
        · rw [if_pos' hinf, WP.spec_ok]
          exact ⟨rfl, rfl, rfl, fun _ => ⟨i1, hmem, by rw [← hfl]; exact hinf⟩⟩
        · rw [if_neg' hinf]
          step as ⟨q1, hq1⟩
          exact ⟨by omega, by omega⟩
      · rw [if_neg' (fun h => hql ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, rfl, rfl, fun h => absurd h hql⟩
    · simp
  · rintro ⟨v, o, o1, q⟩ ⟨hv, ho, ho1, hq⟩
    dsimp only at hv ho ho1 hq
    subst hv ho ho1
    apply WP.spec_bind (Pₘ := fun (st : ChoiceProblem × Bool) => st.1 = p ∧
      (st.2 = true → ∃ k, lv.peak = some k ∧ (maxE p m.val k.val).isInf = true))
    · cases hk : lv.peak with
      | none => simp
      | some k =>
        simp only
        have hmsl : p.maxes.length = p.maxes.val.length := rfl
        step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
        have hrowv : p.maxes.val[m.val]! = row := by rw [getElem!_pos _ _ (by omega), hrow]
        have hrl : row.length = p.max_width.val :=
          hmrows row (by rw [← hrowv]; exact get_mem _ _ (by omega))
        have hrl' : row.length = row.val.length := rfl
        have hkb := hpeak k hk
        step with alloc.vec.Vec.index_usize_spec as ⟨fl, hfl⟩
        simp only [lift, bind_ok, core.f64.is_infinite, WP.spec_ok]
        refine ⟨trivial, fun h => ⟨k, rfl, ?_⟩⟩
        unfold maxE
        rw [hrowv, getElem!_pos _ _ (by omega), ← hfl]
        exact h
    · rintro ⟨p1, pk⟩ ⟨hp1, hpk⟩
      dsimp only at hp1 hpk
      subst p1
      apply WP.spec_bind (Pₘ := fun (b : Bool) =>
        b = true → ∃ a, lv.added = some a ∧ (sumE p m.val a.val).isInf = true)
      · cases ha : lv.added with
        | none => simp
        | some a =>
          simp only
          step with sum_of_spec p c hl m a hm (hadded a ha) as ⟨fl, hfl⟩
          intro h
          exact ⟨a, rfl, by rw [← hfl]; exact h⟩
      · intro ad had
        split
        · rename_i hql
          rw [WP.spec_ok]
          exact fun _ => Or.inl (hq ((vlt_len_iff _ _).mp hql))
        · split
          · rename_i hpkt
            rw [WP.spec_ok]
            exact fun _ => Or.inr (Or.inl (hpk hpkt))
          · rw [WP.spec_ok]
            exact fun h => Or.inr (Or.inr (had h))

/-! ## A bound's weights -/

theorem sat128_val (x y : Std.U128) :
    (core.num.U128.saturating_add x y).val = min U128.max (x.val + y.val) := by
  have h1 : UScalar.max UScalarTy.U128 = U128.max := by simp [U128.max_eq]
  show (BitVec.ofNat _ (min (UScalar.max UScalarTy.U128) (x.val + y.val))).toNat = _
  rw [BitVec.toNat_ofNat, h1]
  exact Nat.mod_eq_of_lt (lt_of_le_of_lt (min_le_left _ _) (by rw [U128.max_eq]; norm_num))

theorem cast128_val (x : Std.U64) : (UScalar.cast .U128 x).val = x.val := by
  rw [UScalar.cast_val_eq]
  exact Nat.mod_eq_of_lt (lt_trans x.hBounds (by norm_num))

/-- What `weights_ok` accepts: a scale below `2^11`, one weight a piece, peaks on nodes (only where
the level has a peak), all together at most `2^scale`. -/
def WeightsOk (p : ChoiceProblem) (lv : LevelSpec) (b : LeafBound) : Prop :=
  b.scale.val < 2048 ∧ b.pieces.length = lv.pieces.length ∧
  (∀ e ∈ b.peaks.val, e.1.val < p.node_owner.length ∧ (lv.peak.isSome = true ∨ e.2.val = 0)) ∧
  (b.pieces.val.map (·.val)).sum + (b.peaks.val.map (·.2.val)).sum ≤ 2 ^ b.scale.val

theorem weights_ok_spec (p : ChoiceProblem) (lv : LevelSpec) (b : LeafBound) :
    weights_ok p lv b ⦃ r => r = true → WeightsOk p lv b ⦄ := by
  have hbpl : b.pieces.length = b.pieces.val.length := rfl
  have hbkl : b.peaks.length = b.peaks.val.length := rfl
  unfold weights_ok
  have h2048 : (2048#usize).val = 2048 := rfl
  by_cases hsc : b.scale.val < 2048
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega)), WP.spec_ok]
    intro h; exact absurd h (by decide)
  have hnge : ¬ b.scale ≥ 2048#usize := fun h => by
    have := (UScalar.le_equiv _ _).mp h
    omega
  rw [if_neg' hnge]
  dsimp only
  by_cases hlen : b.pieces.length = lv.pieces.length
  swap
  · have hne : (alloc.vec.Vec.len b.pieces).val ≠ (alloc.vec.Vec.len lv.pieces).val := by
      rw [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val]; exact hlen
    rw [if_pos' ((usize_bne_iff _ _).mpr hne), WP.spec_ok]
    intro h; exact absurd h (by decide)
  have heq : (alloc.vec.Vec.len b.pieces).val = (alloc.vec.Vec.len lv.pieces).val := by
    rw [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val]; exact hlen
  rw [if_neg' (fun h => ((usize_bne_iff _ _).mp h) heq)]
  apply WP.spec_bind (Pₘ := fun (t : Std.U128) =>
    t.val = min U128.max ((b.pieces.val.map (·.val)).sum))
  · unfold weights_ok_loop0
    apply loop.spec_decr_nat (fun (st : Std.U128 × Std.Usize) => b.pieces.length - st.2.val)
      (fun st => st.2.val ≤ b.pieces.length ∧
        st.1.val = min U128.max (((b.pieces.val.take st.2.val).map (·.val)).sum))
    · rintro ⟨t, q⟩ ⟨hq, ht⟩
      dsimp only at hq ht ⊢
      unfold weights_ok_loop0.body
      by_cases hql : q.val < b.pieces.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hql)]
        step with alloc.vec.Vec.index_usize_spec as ⟨w, hw⟩
        simp only [lift, bind_ok]
        step as ⟨q1, hq1⟩
        refine ⟨by omega, ?_, by omega⟩
        rw [sat128_val, cast128_val, ht, hq1, List.take_add_one, List.map_append, List.sum_append,
          List.getElem?_eq_getElem (by omega)]
        simp only [Option.toList_some, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
          add_zero]
        rw [← hw]
        rcases le_total U128.max ((b.pieces.val.take q.val).map (·.val)).sum with h | h
        · rw [min_eq_left h, min_eq_left (by omega), min_eq_left (by omega)]
        · rw [min_eq_right h]
      · rw [if_neg' (fun h => hql ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        have hqe : q.val = b.pieces.length := by omega
        show t.val = _
        rw [ht, hqe, hbpl, List.take_length]
    · simp
  · intro t ht
    apply WP.spec_bind (Pₘ := fun (st : Std.U128 × Bool) => st.2 = true →
      (∀ e ∈ b.peaks.val, e.1.val < p.node_owner.length ∧ (lv.peak.isSome = true ∨ e.2.val = 0)) ∧
      st.1.val = min U128.max ((b.pieces.val.map (·.val)).sum + (b.peaks.val.map (·.2.val)).sum))
    · unfold weights_ok_loop1
      apply loop.spec_decr_nat
        (fun (st : Std.U128 × Bool × Std.Usize) =>
          b.peaks.length - st.2.2.val + if st.2.1 then 1 else 0)
        (fun st => st.2.2.val ≤ b.peaks.length ∧ (st.2.1 = true →
          (∀ j < st.2.2.val, (b.peaks.val[j]!).1.val < p.node_owner.length ∧
            (lv.peak.isSome = true ∨ (b.peaks.val[j]!).2.val = 0)) ∧
          st.1.val = min U128.max ((b.pieces.val.map (·.val)).sum +
            ((b.peaks.val.take st.2.2.val).map (·.2.val)).sum)))
      · rintro ⟨t1, okb, i⟩ ⟨hi, hinv⟩
        dsimp only at hi hinv ⊢
        unfold weights_ok_loop1.body
        cases okb
        · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
          intro h; exact absurd h (by decide)
        simp only [↓reduceIte]
        obtain ⟨hall, ht1⟩ := hinv rfl
        by_cases hil : i.val < b.peaks.length
        · rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
          step with alloc.vec.Vec.index_usize_spec as ⟨m, w, he⟩
          have hev : b.peaks.val[i.val]! = (m, w) := by rw [getElem!_pos _ _ (by omega), he]
          apply WP.spec_bind (Pₘ := fun (ok2 : Bool) => ok2 = true →
            m.val < p.node_owner.length ∧ (lv.peak.isSome = true ∨ w.val = 0))
          · by_cases hm : m.val < p.node_owner.length
            · rw [if_pos' ((vlt_len_iff _ _).mpr hm)]
              by_cases hpk : lv.peak.isSome = true
              · simp only [hpk, ↓reduceIte]
                rw [WP.spec_ok]
                exact fun _ => ⟨hm, Or.inl trivial⟩
              · simp only [hpk, Bool.false_eq_true, ↓reduceIte]
                rw [WP.spec_ok]
                intro hw
                refine ⟨hm, Or.inr ?_⟩
                have : w = 0#u64 := of_decide_eq_true hw
                rw [this]; rfl
            · rw [if_neg' (fun h => hm ((vlt_len_iff _ _).mp h)), WP.spec_ok]
              intro h; exact absurd h (by decide)
          · intro ok2 hok2
            simp only [lift, bind_ok]
            step as ⟨i1, hi1⟩
            refine ⟨by omega, fun hok => ⟨fun j hj => ?_, ?_⟩, by split <;> omega⟩
            · rcases Nat.lt_or_ge j i.val with h | h
              · exact hall j h
              · rw [show j = i.val by omega, hev]; exact hok2 hok
            · rw [sat128_val, cast128_val, ht1, hi1, List.take_add_one, List.map_append,
                List.sum_append, List.getElem?_eq_getElem (by omega)]
              simp only [Option.toList_some, List.map_cons, List.map_nil, List.sum_cons,
                List.sum_nil, add_zero]
              rw [← getElem!_pos b.peaks.val i.val (by omega), hev]
              rcases le_total U128.max ((b.pieces.val.map (·.val)).sum +
                  ((b.peaks.val.take i.val).map (·.2.val)).sum) with h | h
              · rw [min_eq_left h, min_eq_left (by omega), min_eq_left (by omega)]
              · rw [min_eq_right h, ← add_assoc]
        · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          intro _
          have hie : i.val = b.peaks.length := by omega
          refine ⟨fun e he => ?_, by rw [ht1, hie, hbkl, List.take_length]⟩
          obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp he
          have := hall j (by omega)
          rwa [getElem!_pos b.peaks.val j hj] at this
      · refine ⟨by simp, fun _ => ⟨fun j hj => absurd hj (by simp), ?_⟩⟩
        rw [ht]
        simp
    · rintro ⟨t2, ok2⟩ hok
      dsimp only [uncurry] at hok ⊢
      cases ok2
      · rw [if_neg' Bool.false_ne_true, WP.spec_ok]
        intro h; exact absurd h (by decide)
      rw [if_pos' rfl]
      obtain ⟨hpeaks, ht2⟩ := hok rfl
      have hmax : core.num.U128.MAX.val = U128.max := by
        rw [U128.max_eq]; simp [core.num.U128.MAX, U128.rMax]
      by_cases hlt : t2.val < U128.max
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [hmax]; exact hlt))]
        have htot : t2.val = (b.pieces.val.map (·.val)).sum + (b.peaks.val.map (·.2.val)).sum := by
          rcases le_total U128.max ((b.pieces.val.map (·.val)).sum +
              (b.peaks.val.map (·.2.val)).sum) with h | h
          · rw [ht2, min_eq_left h] at hlt; exact absurd hlt (lt_irrefl _)
          · rw [ht2, min_eq_right h]
        have h128v : (128#usize).val = 128 := rfl
        by_cases h128 : 128 ≤ b.scale.val
        · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega)), WP.spec_ok]
          intro _
          refine ⟨hsc, hlen, hpeaks, ?_⟩
          rw [← htot]
          have h2 : t2.val < 2 ^ 128 := lt_of_lt_of_le hlt (by rw [U128.max_eq]; norm_num)
          exact (lt_of_lt_of_le h2 (Nat.pow_le_pow_right (by norm_num) h128)).le
        · have hnge128 : ¬ b.scale ≥ 128#usize := fun h => by
            have := (UScalar.le_equiv _ _).mp h
            omega
          rw [if_neg' hnge128]
          apply WP.spec_bind (U128.ShiftLeft_spec 1#u128 b.scale (by omega))
          rintro sh ⟨hsh, -⟩
          rw [WP.spec_ok]
          intro hle
          refine ⟨hsc, hlen, hpeaks, ?_⟩
          have hle' : t2.val ≤ sh.val := (UScalar.le_equiv _ _).mp (of_decide_eq_true hle)
          have hshv : sh.val = 2 ^ b.scale.val := by
            have h1 : (1#u128).val = 1 := rfl
            rw [hsh, Nat.shiftLeft_eq, h1, one_mul]
            have hlt128 : 2 ^ b.scale.val < 2 ^ 128 := Nat.pow_lt_pow_right (by norm_num) (by omega)
            exact Nat.mod_eq_of_lt (by rw [U128.size_eq]; exact lt_of_lt_of_eq hlt128 (by norm_num))
          rw [← htot, ← hshv]
          exact hle'
      · rw [if_neg' (fun h => hlt (by have := (UScalar.lt_equiv _ _).mp h; rwa [hmax] at this)),
          WP.spec_ok]
        intro h; exact absurd h (by decide)


/-! ## Pins: an earlier level no dearer than the choice's -/

/-- Over the first `m` nodes `fix` fixes taken, component `j` of level `lv` (`nodeCnt`: piece `q`
or nothing, with the added sum), in counts of `2^-1074`. -/
def fixCnt (p : ChoiceProblem) (lv : LevelSpec) (fix : List Std.U8) (j : Option ℕ) (m : ℕ) : ℤ :=
  ∑ i ∈ Finset.range m, if fix[i]! = TAKEN then nodeCnt p lv j i else 0

theorem fixCnt_succ (p : ChoiceProblem) (lv : LevelSpec) (fix : List Std.U8) (j : Option ℕ)
    (m : ℕ) : fixCnt p lv fix j (m + 1) =
      fixCnt p lv fix j m + if fix[m]! = TAKEN then nodeCnt p lv j m else 0 :=
  Finset.sum_range_succ _ _

/-- The values `fixCnt` counts at the first `m` nodes fixed taken are finite. -/
def FixFin (p : ChoiceProblem) (lv : LevelSpec) (fix : List Std.U8) (j : Option ℕ) (m : ℕ) :
    Prop :=
  ∀ i < m, fix[i]! = TAKEN →
    (∀ a, lv.added = some a → (sumE p i a.val).isFinite = true) ∧
    ∀ q, j = some q → (sumE p i (lv.pieces.val[q]!).val).isFinite = true

/-- `pin_piece_taken(p, obj, fix, j, q, s)`: adds level `j`'s piece `q` and added sum over the
nodes fixed taken. -/
theorem pin_piece_taken_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (hl : Laid p c)
    (fix : Slice Std.U8) (j q : Std.Usize) (s : rime_facts.exact.ExactSum) (T : ℤ)
    (hf : FixOk p fix.val) (hj : j.val < obj.levels.length)
    (hlv : LevelLaid p (obj.levels.val[j.val]!))
    (hq : q.val < (obj.levels.val[j.val]!).pieces.length) (hs : Holds s T) :
    pin_piece_taken p obj fix j q s ⦃ r =>
      Holds r (T + fixCnt p (obj.levels.val[j.val]!) fix.val (some q.val) p.node_owner.length) ∧
      (r.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
        FixFin p (obj.levels.val[j.val]!) fix.val (some q.val) p.node_owner.length) ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hfl : fix.length = fix.val.length := rfl
  unfold FixOk at hf
  unfold pin_piece_taken
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  rw [hlv'] at hlv hq ⊢
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  obtain ⟨hpieces, -, hadded⟩ := hlv
  unfold pin_piece_taken_loop
  apply loop.spec_decr_nat
    (fun (st : rime_facts.exact.ExactSum × LevelSpec × Std.Usize) => fix.length - st.2.2.val)
    (fun st => st.2.1 = lv ∧ st.2.2.val ≤ fix.length ∧
      Holds st.1 (T + fixCnt p lv fix.val (some q.val) st.2.2.val) ∧
      (st.1.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
        FixFin p lv fix.val (some q.val) st.2.2.val))
  · rintro ⟨s1, lv1, n⟩ ⟨hlv1, hn, hh, hfin⟩
    dsimp only at hlv1 hn hh hfin ⊢
    subst lv1
    unfold pin_piece_taken_loop.body
    by_cases hnl : n.val < fix.length
    swap
    · rw [if_neg' (fun h => hnl ((lt_len_iff _ _).mp h)), WP.spec_ok]
      have hne : n.val = p.node_owner.length := by omega
      rw [hne] at hh hfin
      exact ⟨hh, hfin⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hnl)]
    step with Slice.index_usize_spec as ⟨v, hv⟩
    have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
    have hnN : n.val < p.node_owner.length := by omega
    apply WP.spec_bind (Pₘ := fun (st : rime_facts.exact.ExactSum × LevelSpec) => st.2 = lv ∧
      Holds st.1 (T + fixCnt p lv fix.val (some q.val) (n.val + 1)) ∧
      (st.1.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
        FixFin p lv fix.val (some q.val) (n.val + 1)))
    · by_cases hvt : v = TAKEN
      · rw [if_pos' hvt]
        step with alloc.vec.Vec.index_usize_spec as ⟨k, hk⟩
        have hkv : lv.pieces.val[q.val]! = k := by rw [getElem!_pos _ _ (by omega), hk]
        have hkb : k.val < p.sum_width.val := by
          rw [← hkv]; exact hpieces _ (get_mem _ _ (by omega))
        step with sum_of_spec p c hl n k hnN hkb as ⟨fl, hfl⟩
        apply WP.spec_bind (exact_add_holds s1 fl _ hh)
        rintro s2 ⟨h2, hf2⟩
        apply WP.spec_bind (Pₘ := fun (st : rime_facts.exact.ExactSum × Option Std.Usize) =>
          st.2 = lv.added ∧
          Holds st.1 (T + fixCnt p lv fix.val (some q.val) n.val + count fl +
            addedCnt p lv n.val) ∧
          (st.1.non_finite.isFinite = true → s2.non_finite.isFinite = true ∧
            ∀ a, lv.added = some a → (sumE p n.val a.val).isFinite = true))
        · cases hadd : lv.added with
          | none =>
            rw [WP.spec_ok]
            exact ⟨rfl, holds_congr (fun _ => by rw [addedCnt_none hadd]; ring) h2,
              fun h => ⟨h, fun a ha => by simp at ha⟩⟩
          | some a =>
            dsimp only
            step with sum_of_spec p c hl n a hnN (hadded a hadd) as ⟨fl1, hfl1⟩
            apply WP.spec_bind (exact_add_holds s2 fl1 _ h2)
            rintro s3 ⟨h3, hf3⟩
            rw [WP.spec_ok]
            refine ⟨rfl, by rw [addedCnt_some hadd, ← hfl1]; exact h3,
              fun h => ⟨(hf3 h).1, fun a' ha' => ?_⟩⟩
            rw [← Option.some.inj ha', ← hfl1]
            exact (hf3 h).2
        · rintro ⟨es, o⟩ ⟨ho, hes, hfes⟩
          dsimp only [uncurry] at ho hes hfes ⊢
          subst ho
          rw [WP.spec_ok]
          refine ⟨rfl, holds_congr (fun _ => ?_) hes, fun h => ?_⟩
          · rw [fixCnt_succ, hvv, if_pos' hvt, nodeCnt_some, hkv, ← hfl]
            ring
          · obtain ⟨hs2, hadd⟩ := hfes h
            obtain ⟨hs1, hflf⟩ := hf2 hs2
            obtain ⟨hs0, hfin0⟩ := hfin hs1
            refine ⟨hs0, fun i hi hit => ?_⟩
            rcases Nat.lt_or_ge i n.val with hlt | hge
            · exact hfin0 i hlt hit
            · have hin : i = n.val := by omega
              subst hin
              refine ⟨hadd, fun q' hq' => ?_⟩
              rw [← Option.some.inj hq', hkv, ← hfl]
              exact hflf
      · rw [if_neg' hvt, WP.spec_ok]
        refine ⟨rfl, holds_congr (fun _ => ?_) hh, fun h => ?_⟩
        · rw [fixCnt_succ, hvv, if_neg' hvt, add_zero]
        · obtain ⟨hs0, hfin0⟩ := hfin h
          refine ⟨hs0, fun i hi hit => ?_⟩
          rcases Nat.lt_or_ge i n.val with hlt | hge
          · exact hfin0 i hlt hit
          · have hin : i = n.val := by omega
            rw [hin, hvv] at hit
            exact absurd hit hvt
    · rintro ⟨s2, lv2⟩ ⟨hlv2, h2, hf2⟩
      dsimp only [uncurry] at hlv2 h2 hf2 ⊢
      step as ⟨n1, hn1⟩
      refine ⟨hlv2, by omega, by rw [hn1]; exact h2, by rw [hn1]; exact hf2, by omega⟩
  · exact ⟨rfl, by simp, holds_congr (fun _ => by simp [fixCnt]) hs,
      fun h => ⟨h, fun i hi => absurd hi (by simp)⟩⟩

/-- `pin_peak_taken(p, obj, fix, j, m, s)`: adds node `m`'s peak at level `j` (where it has one)
and its added sum over the nodes fixed taken. -/
theorem pin_peak_taken_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (hl : Laid p c)
    (fix : Slice Std.U8) (j m : Std.Usize) (s : rime_facts.exact.ExactSum) (T : ℤ)
    (hf : FixOk p fix.val) (hj : j.val < obj.levels.length)
    (hlv : LevelLaid p (obj.levels.val[j.val]!)) (hm : m.val < p.node_owner.length)
    (hs : Holds s T) :
    pin_peak_taken p obj fix j m s ⦃ r =>
      Holds r (T + (match (obj.levels.val[j.val]!).peak with
          | some k => count (maxE p m.val k.val) | none => 0) +
        fixCnt p (obj.levels.val[j.val]!) fix.val none p.node_owner.length) ∧
      (r.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
        (∀ k, (obj.levels.val[j.val]!).peak = some k → (maxE p m.val k.val).isFinite = true) ∧
        FixFin p (obj.levels.val[j.val]!) fix.val none p.node_owner.length) ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hfl : fix.length = fix.val.length := rfl
  unfold FixOk at hf
  have hlaid := hl
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, hml, hmrows⟩ := hlaid
  unfold pin_peak_taken
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  rw [hlv'] at hlv ⊢
  obtain ⟨-, hpeak, hadded⟩ := hlv
  -- The peak, then the added sums.
  apply WP.spec_bind (Pₘ := fun (st : ChoiceProblem × rime_facts.exact.ExactSum) => st.1 = p ∧
    Holds st.2 (T + match lv.peak with | some k => count (maxE p m.val k.val) | none => 0) ∧
    (st.2.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
      ∀ k, lv.peak = some k → (maxE p m.val k.val).isFinite = true))
  · cases hk : lv.peak with
    | none =>
      rw [WP.spec_ok]
      exact ⟨rfl, holds_congr (fun _ => by ring) hs, fun h => ⟨h, fun k hk' => by simp at hk'⟩⟩
    | some k =>
      dsimp only
      have hmsl : p.maxes.length = p.maxes.val.length := rfl
      step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
      have hrowv : p.maxes.val[m.val]! = row := by rw [getElem!_pos _ _ (by omega), hrow]
      have hrl : row.length = p.max_width.val :=
        hmrows row (by rw [← hrowv]; exact get_mem _ _ (by omega))
      have hrl' : row.length = row.val.length := rfl
      have hkb := hpeak k hk
      step with alloc.vec.Vec.index_usize_spec as ⟨fl, hfl⟩
      have hflv : maxE p m.val k.val = fl := by
        unfold maxE
        rw [hrowv, getElem!_pos _ _ (by omega), hfl]
      apply WP.spec_bind (exact_add_holds s fl _ hs)
      rintro s1 ⟨h1, hf1⟩
      rw [WP.spec_ok]
      refine ⟨rfl, by rw [hflv]; exact h1, fun h => ⟨(hf1 h).1, fun k' hk' => ?_⟩⟩
      rw [← Option.some.inj hk', hflv]
      exact (hf1 h).2
  · rintro ⟨p1, s1⟩ ⟨hp1, h1, hf1⟩
    dsimp only [uncurry] at hp1 h1 hf1 ⊢
    subst p1
    cases hadd : lv.added with
    | none =>
      dsimp only
      rw [WP.spec_ok]
      have hz : ∀ i, nodeCnt p lv none i = 0 := fun i => by rw [nodeCnt_none, addedCnt_none hadd]
      refine ⟨holds_congr (fun _ => by simp [fixCnt, hz]) h1, fun h => ⟨(hf1 h).1, (hf1 h).2,
        fun i _ _ => ⟨fun a ha => by simp [hadd] at ha, fun q hq => by simp at hq⟩⟩⟩
    | some a =>
      dsimp only
      unfold pin_peak_taken_loop
      apply loop.spec_decr_nat
        (fun (st : rime_facts.exact.ExactSum × Std.Usize) => fix.length - st.2.val)
        (fun st => st.2.val ≤ fix.length ∧
          Holds st.1 (T + (match lv.peak with | some k => count (maxE p m.val k.val) | none => 0) +
            fixCnt p lv fix.val none st.2.val) ∧
          (st.1.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
            (∀ k, lv.peak = some k → (maxE p m.val k.val).isFinite = true) ∧
            FixFin p lv fix.val none st.2.val))
      · rintro ⟨s2, n⟩ ⟨hn, h2, hf2⟩
        dsimp only at hn h2 hf2 ⊢
        unfold pin_peak_taken_loop.body
        by_cases hnl : n.val < fix.length
        swap
        · rw [if_neg' (fun h => hnl ((lt_len_iff _ _).mp h)), WP.spec_ok]
          have hne : n.val = p.node_owner.length := by omega
          rw [hne] at h2 hf2
          exact ⟨h2, hf2⟩
        rw [if_pos' ((lt_len_iff _ _).mpr hnl)]
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
        have hnN : n.val < p.node_owner.length := by omega
        apply WP.spec_bind (Pₘ := fun (s3 : rime_facts.exact.ExactSum) =>
          Holds s3 (T + (match lv.peak with | some k => count (maxE p m.val k.val) | none => 0) +
            fixCnt p lv fix.val none (n.val + 1)) ∧
          (s3.non_finite.isFinite = true → s.non_finite.isFinite = true ∧
            (∀ k, lv.peak = some k → (maxE p m.val k.val).isFinite = true) ∧
            FixFin p lv fix.val none (n.val + 1)))
        · by_cases hvt : v = TAKEN
          · rw [if_pos' hvt]
            step with sum_of_spec p c hl n a hnN (hadded a hadd) as ⟨fl, hfl⟩
            apply WP.spec_mono (exact_add_holds s2 fl _ h2)
            rintro s3 ⟨h3, hf3⟩
            refine ⟨holds_congr (fun _ => ?_) h3, fun h => ?_⟩
            · rw [fixCnt_succ, hvv, if_pos' hvt, nodeCnt_none, addedCnt_some hadd, ← hfl]
              ring
            · obtain ⟨hs2, hflf⟩ := hf3 h
              obtain ⟨hs0, hpk, hfin0⟩ := hf2 hs2
              refine ⟨hs0, hpk, fun i hi hit => ?_⟩
              rcases Nat.lt_or_ge i n.val with hlt | hge
              · exact hfin0 i hlt hit
              · have hin : i = n.val := by omega
                subst hin
                refine ⟨fun a' ha' => ?_, fun q hq => by simp at hq⟩
                rw [hadd] at ha'
                rw [← Option.some.inj ha', ← hfl]
                exact hflf
          · rw [if_neg' hvt, WP.spec_ok]
            refine ⟨holds_congr (fun _ => ?_) h2, fun h => ?_⟩
            · rw [fixCnt_succ, hvv, if_neg' hvt, add_zero]
            · obtain ⟨hs0, hpk, hfin0⟩ := hf2 h
              refine ⟨hs0, hpk, fun i hi hit => ?_⟩
              rcases Nat.lt_or_ge i n.val with hlt | hge
              · exact hfin0 i hlt hit
              · have hin : i = n.val := by omega
                rw [hin, hvv] at hit
                exact absurd hit hvt
        · rintro s3 ⟨h3, hf3⟩
          step as ⟨n1, hn1⟩
          refine ⟨by omega, by rw [hn1]; exact h3, by rw [hn1]; exact hf3, by omega⟩
      · exact ⟨by simp, holds_congr (fun _ => by simp [fixCnt]) h1,
          fun h => ⟨(hf1 h).1, (hf1 h).2, fun i hi => absurd hi (by simp)⟩⟩


/-! ## Counts as rationals -/

theorem count_q (x : F64) : (count x : ℚ) = 2 ^ 1074 * x.toRat := by
  rw [Rime.Facts.toRat_count]
  field_simp

/-- Node `m`'s added sum in level `lv`, as a rational. -/
def addedQ (p : ChoiceProblem) (lv : LevelSpec) (m : ℕ) : ℚ :=
  match lv.added with
  | some a => (sumE p m a.val).toRat
  | none => 0

/-- Node `m`'s values component `j` of level `lv` counts: its added sum and its piece. -/
def nodeQ (p : ChoiceProblem) (lv : LevelSpec) (j : Option ℕ) (m : ℕ) : ℚ :=
  addedQ p lv m + match j with
    | some q => (sumE p m (lv.pieces.val[q]!).val).toRat
    | none => 0

theorem addedCnt_q (p : ChoiceProblem) (lv : LevelSpec) (m : ℕ) :
    (addedCnt p lv m : ℚ) = 2 ^ 1074 * addedQ p lv m := by
  unfold addedCnt addedQ
  cases lv.added with
  | none => simp
  | some a => exact count_q _

theorem nodeCnt_q (p : ChoiceProblem) (lv : LevelSpec) (j : Option ℕ) (m : ℕ) :
    (nodeCnt p lv j m : ℚ) = 2 ^ 1074 * nodeQ p lv j m := by
  cases j with
  | none => rw [nodeCnt_none, addedCnt_q]; simp [nodeQ]
  | some q =>
    rw [nodeCnt_some]
    push_cast
    rw [addedCnt_q, count_q]
    simp only [nodeQ]
    rw [mul_add]

/-- A component's rationals: its nodes' values over the nodes `x` takes, and the rest's peak. -/
theorem compQ_eq (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) (j : Option ℕ) :
    compQ p x lv j = (∑ i ∈ Finset.range p.node_owner.length, tk p x i * nodeQ p lv j i) +
      match j with
      | some _ => 0
      | none => match lv.peak with | some k => peakQ p x k.val | none => 0 := by
  have hsum : ∀ k : ℕ, sumQ p x k =
      ∑ i ∈ Finset.range p.node_owner.length, tk p x i * (sumE p i k).toRat := fun _ => rfl
  cases j with
  | some q =>
    simp only [compQ, nodeQ, addedQ, mul_add, Finset.sum_add_distrib, add_zero]
    cases lv.added with
    | none => simp [hsum]
    | some a => simp only [hsum]; ring
  | none =>
    simp only [compQ, nodeQ, addedQ, add_zero]
    cases lv.added with
    | none => cases lv.peak <;> simp
    | some a => cases lv.peak <;> simp only [hsum] <;> ring

theorem partCnt_q (p : ChoiceProblem) (lv : LevelSpec) (c : Choice) (j : Option ℕ) (m : ℕ) :
    (partCnt p lv c j m : ℚ) =
      2 ^ 1074 * ∑ i ∈ Finset.range m, tk p c i * nodeQ p lv j i := by
  unfold partCnt
  push_cast
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold tk
  split_ifs <;> simp [nodeCnt_q]

/-- A component of a feasible choice, its peak finite: its count is its rationals'. -/
theorem compCnt_q {p : ChoiceProblem} {lv : LevelSpec} {c : Choice} (hc : Feasible p c)
    (hl : Laid p c) (hlv : LevelLaid p lv) (j : Option ℕ)
    (hpk : j = none → ∀ k, lv.peak = some k → (maxOf p c k.val).isFinite = true) :
    (compCnt p lv c j : ℚ) = 2 ^ 1074 * compQ p c lv j := by
  rw [compQ_eq, mul_add]
  unfold compCnt
  push_cast
  rw [partCnt_q]
  congr 1
  cases j with
  | some q => simp
  | none =>
    rw [if_pos' (rfl : (none : Option ℕ) = none)]
    unfold restPeak
    cases hk : lv.peak with
    | none => simp
    | some k =>
      have hfin := ((Rime.Facts.finite_iff _).mp (hpk rfl k hk)).2
      rw [count_q, (maxOf_peakQ hc hl (hlv.2.1 k hk) hfin).2]

/-- A level all of whose components are finite at a feasible choice is its rationals'. -/
theorem levelVal_fin {p : ChoiceProblem} {lv : LevelSpec} {c : Choice} (hc : Feasible p c)
    (hl : Laid p c) (hlv : LevelLaid p lv) (hfin : ∀ j, CompIn lv j → CompFin p lv c j) :
    levelVal p c lv = (levelQ p c lv : WithTop ℚ) := by
  have hnoinf : ∀ k : ℕ, (∀ n < p.node_owner.length, Taken p c n →
      (sumE p n k).isFinite = true) → sumAt p c k = (sumQ p c k : WithTop ℚ) := by
    intro k hk
    unfold sumAt
    rw [if_neg']
    rintro ⟨n, hn, ht, hi⟩
    rw [((Rime.Facts.finite_iff _).mp (hk n hn ht)).2] at hi
    exact absurd hi (by decide)
  apply levelVal_eq_of
  · intro q hq
    obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp hq
    apply hnoinf
    intro n hn ht
    have h1 := (((hfin (some idx) hidx).1 n hn ht).2 idx rfl)
    rwa [getElem!_pos lv.pieces.val idx hidx] at h1
  · intro k hk
    have hmf := (hfin none trivial).2 k rfl hk
    obtain ⟨hall, -⟩ := maxOf_peakQ hc hl (hlv.2.1 k hk) ((Rime.Facts.finite_iff _).mp hmf).2
    unfold peakAt
    rw [if_neg']
    rintro ⟨m, hm, hi⟩
    rw [hall m hm] at hi
    exact absurd hi (by decide)
  · intro a ha
    apply hnoinf
    intro n hn ht
    exact ((hfin none trivial).1 n hn ht).1 a ha

/-- A level no dearer than a finite value: its rationals' level, no more than that value, and no
node the choice takes infinite where the level reads it. -/
theorem levelQ_of_le {p : ChoiceProblem} {x : Choice} {lv : LevelSpec} {V : ℚ}
    (hle : levelVal p x lv ≤ (V : WithTop ℚ)) :
    levelQ p x lv ≤ V ∧
    (∀ q ∈ lv.pieces.val, ∀ n < p.node_owner.length, Taken p x n →
      (sumE p n q.val).isInf = false) ∧
    (∀ k, lv.peak = some k → ∀ m ∈ chosenNodes x, (maxE p m k.val).isInf = false) ∧
    (∀ a, lv.added = some a → ∀ n < p.node_owner.length, Taken p x n →
      (sumE p n a.val).isInf = false) := by
  have hne : levelVal p x lv ≠ ⊤ := ne_top_of_le_ne_top WithTop.coe_ne_top hle
  obtain ⟨heq, hp, hk, ha⟩ := levelVal_coe hne
  rw [heq] at hle
  exact ⟨WithTop.coe_le_coe.mp hle, fun q hq => (sumAt_coe (hp q hq)).2,
    fun k hk' => (peakAt_coe (hk k hk')).2, fun a ha' => (sumAt_coe (ha a ha')).2⟩

/-- A node a feasible choice takes, whose values the level reads finite: its component's values
are not negative. -/
theorem nodeQ_nonneg {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hl : Laid p c)
    (hx : Feasible p x) (hlv : LevelLaid p lv) {i : ℕ} (hiN : i < p.node_owner.length)
    (ht : Taken p x i) (j : Option ℕ) (hj : CompIn lv j)
    (hpq : ∀ q ∈ lv.pieces.val, ∀ n < p.node_owner.length, Taken p x n →
      (sumE p n q.val).isInf = false)
    (had : ∀ a, lv.added = some a → ∀ n < p.node_owner.length, Taken p x n →
      (sumE p n a.val).isInf = false) :
    0 ≤ nodeQ p lv j i := by
  obtain ⟨-, -, -, -, -, -, -, -, -, hsl, hsrows, -⟩ := hl
  have hssl : p.sums.length = p.sums.val.length := rfl
  have hrow : (p.sums.val[i]!).length = p.sum_width.val := hsrows _ (get_mem _ _ (by omega))
  have hval : ∀ k, k < p.sum_width.val → (sumE p i k).isInf = false →
      0 ≤ (sumE p i k).toRat := fun k hk hinf =>
    (sum_entry_facts hx ht (by rw [hrow]; exact hk)).2.2 hinf
  have h1 : 0 ≤ addedQ p lv i := by
    unfold addedQ
    cases ha : lv.added with
    | none => exact le_refl _
    | some a => exact hval _ (hlv.2.2 a ha) (had a ha i hiN ht)
  unfold nodeQ
  cases j with
  | none => simpa using h1
  | some q =>
    have hq : q < lv.pieces.val.length := hj
    have hmem : lv.pieces.val[q]! ∈ lv.pieces.val := get_mem _ _ hq
    exact add_nonneg h1 (hval _ (hlv.1 _ hmem) (hpq _ hmem i hiN ht))

/-- A fixing's count of component `j` is at most `x`'s where `x` agrees with it. -/
theorem fixCnt_le {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} {fix : List Std.U8}
    (hl : Laid p c) (hx : Feasible p x) (hlv : LevelLaid p lv) (hagree : AgreesFix p fix x)
    (j : Option ℕ) (hj : CompIn lv j)
    (hpq : ∀ q ∈ lv.pieces.val, ∀ n < p.node_owner.length, Taken p x n →
      (sumE p n q.val).isInf = false)
    (had : ∀ a, lv.added = some a → ∀ n < p.node_owner.length, Taken p x n →
      (sumE p n a.val).isInf = false) :
    (fixCnt p lv fix j p.node_owner.length : ℚ) ≤
      2 ^ 1074 * ∑ i ∈ Finset.range p.node_owner.length, tk p x i * nodeQ p lv j i := by
  unfold fixCnt
  push_cast
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  have hiN := Finset.mem_range.mp hi
  by_cases hft : fix[i]! = TAKEN
  · rw [if_pos' hft, nodeCnt_q, tk, if_pos' ((hagree i hiN).1 hft), one_mul]
  · rw [if_neg' hft]
    unfold tk
    split_ifs with ht
    · rw [one_mul]
      exact mul_nonneg (by positivity) (nodeQ_nonneg hl hx hlv hiN ht j hj hpq had)
    · simp

/-! ## A row the fixings break -/

/-- `x` is no dearer than `c` at each level before `l`. -/
def Pinned (p : ChoiceProblem) (obj : Objective) (c x : Choice) (l : ℕ) : Prop :=
  ∀ j < l, levelVal p x (obj.levels.val[j]!) ≤ levelVal p c (obj.levels.val[j]!)

/-- Every level's pieces, peak and added sum index the problem's values (`objective_laid`). -/
def ObjLaid (p : ChoiceProblem) (obj : Objective) : Prop :=
  ∀ j < obj.levels.length, LevelLaid p (obj.levels.val[j]!)

/-- Each pin is the choice's level, unscaled (`level_at` at scale `2^0`). -/
def PinsOk (p : ChoiceProblem) (obj : Objective) (c : Choice) (pins : List LevelAt) : Prop :=
  pins.length = obj.levels.length ∧
    ∀ j < pins.length, LevelAtOk p (obj.levels.val[j]!) c 0 pins[j]!

/-- Certificate cycle `i`'s nodes. -/
def cycleOf (cert : BranchCert) (i : ℕ) : List ℕ :=
  (spanOf cert.cycle_indptr cert.cycle_nodes.val i).map (·.val)

/-- The certificate's cycles (`cycles_ok`): spans laid over its nodes, each a node, each cycle's
node reading the next's class and the last the first's. -/
def CyclesOk (p : ChoiceProblem) (cert : BranchCert) : Prop :=
  SpansOk (vdims cert.cycle_indptr) cert.cycle_nodes.length ∧
  (∀ m ∈ cert.cycle_nodes.val, m.val < p.node_owner.length) ∧
  ∀ i, i + 1 < cert.cycle_indptr.length → cycleOf cert i ≠ [] ∧
    ∀ j < (cycleOf cert i).length,
      (p.node_owner.val[(cycleOf cert i)[(j + 1) % (cycleOf cert i).length]!]!).val ∈
        kidsOf p (cycleOf cert i)[j]!

/-- A finite pin's components are finite at the choice. -/
theorem compFin_of_exact {p : ChoiceProblem} {lv : LevelSpec} {c : Choice} {sc : ℕ}
    {la : LevelAt} {Ts : ℕ → ℤ} {R : ℤ} (hla : LevelAtOk p lv c sc la)
    (hex : LevelExact la Ts R) : ∀ j, CompIn lv j → CompFin p lv c j
  | some q, hq => (hla.2.1 q hq).2 (hex.1 q (by rw [hla.1]; exact hq)).2.1
  | none, _ => hla.2.2.2 hex.2.2.1

/-- A component over the nodes a fixing takes (`extra` beside it, at most the peak's part) worth
more than every component of the choice's finite level rules out each choice agreeing with the
fixing and no dearer there. -/
theorem pin_contra {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} {fix : List Std.U8}
    (hc : Feasible p c) (hl : Laid p c) (hx : Feasible p x) (hlv : LevelLaid p lv)
    (hcf : ∀ j, CompIn lv j → CompFin p lv c j) (hagree : AgreesFix p fix x)
    (j : Option ℕ) (hj : CompIn lv j) (extra : ℤ)
    (hextra : (extra : ℚ) ≤ 2 ^ 1074 * match j with
      | some _ => 0
      | none => match lv.peak with | some k => peakQ p x k.val | none => 0)
    (hexc : ∀ j', CompIn lv j' → compCnt p lv c j' < extra + fixCnt p lv fix j p.node_owner.length)
    (hpin : levelVal p x lv ≤ levelVal p c lv) : False := by
  rw [levelVal_fin hc hl hlv hcf] at hpin
  obtain ⟨hle, hpq, -, had⟩ := levelQ_of_le hpin
  obtain ⟨j', hj', hcj⟩ := levelQ_comp p c lv
  have h1 : (compCnt p lv c j' : ℚ) = 2 ^ 1074 * levelQ p c lv := by
    rw [compCnt_q hc hl hlv j' (fun _ k hk => (hcf none trivial).2 k rfl hk), hcj]
  have h2 := fixCnt_le hl hx hlv hagree j hj hpq had
  have h3 := compQ_le_levelQ p x lv j hj
  rw [compQ_eq] at h3
  have h4 : (compCnt p lv c j' : ℚ) < extra + fixCnt p lv fix j p.node_owner.length := by
    exact_mod_cast hexc j' hj'
  have hpow : (0 : ℚ) < 2 ^ 1074 := by positivity
  generalize (2 : ℚ) ^ 1074 = K at h1 h2 hextra hpow
  have hKle := mul_le_mul_of_nonneg_left hle hpow.le
  have hK3 := mul_le_mul_of_nonneg_left h3 hpow.le
  cases j with
  | some q =>
    simp only [add_zero] at hextra hK3
    linarith
  | none =>
    simp only at hextra hK3
    linarith


/-- Node `a` is of class `k` and fixed taken. -/
def ClassTaken (p : ChoiceProblem) (fix : List Std.U8) (k : Std.Usize) (a : ℕ) : Prop :=
  (p.node_owner.val[a]!).val = k.val ∧ fix[a]! = TAKEN

/-- `breaks`' count of the nodes of class `k` fixed taken: more than one where two distinct are. -/
theorem breaks_loop_spec (p : ChoiceProblem) (fix : Slice Std.U8) (k : Std.Usize)
    (hf : FixOk p fix.val) :
    breaks_loop p.node_owner fix (alloc.vec.Vec.len p.node_owner) k 0#usize 0#usize ⦃ t =>
      1 < t.val → ∃ a < p.node_owner.length, ∃ b < p.node_owner.length, a ≠ b ∧
        ClassTaken p fix.val k a ∧ ClassTaken p fix.val k b ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hfl : fix.length = fix.val.length := rfl
  unfold FixOk at hf
  unfold breaks_loop
  apply loop.spec_decr_nat
    (fun (st : Std.Usize × Std.Usize) => p.node_owner.length - st.2.val)
    (fun st => st.2.val ≤ p.node_owner.length ∧ st.1.val ≤ st.2.val ∧
      (1 ≤ st.1.val → ∃ a < st.2.val, ClassTaken p fix.val k a) ∧
      (2 ≤ st.1.val → ∃ a < st.2.val, ∃ b < st.2.val, a ≠ b ∧
        ClassTaken p fix.val k a ∧ ClassTaken p fix.val k b))
  · rintro ⟨t, n⟩ ⟨hn, htn, h1, h2⟩
    dsimp only at hn htn h1 h2 ⊢
    unfold breaks_loop.body
    by_cases hnl : n.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hnl ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hne : n.val = p.node_owner.length := by omega
      intro ht
      obtain ⟨a, ha, b, hb, hab, hta, htb⟩ := h2 (by omega)
      exact ⟨a, by omega, b, by omega, hab, hta, htb⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hnl)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hov : p.node_owner.val[n.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
    apply WP.spec_bind (Pₘ := fun (t1 : Std.Usize) => t1.val ≤ n.val + 1 ∧
      (1 ≤ t1.val → ∃ a < n.val + 1, ClassTaken p fix.val k a) ∧
      (2 ≤ t1.val → ∃ a < n.val + 1, ∃ b < n.val + 1, a ≠ b ∧
        ClassTaken p fix.val k a ∧ ClassTaken p fix.val k b))
    · by_cases hok : o = k
      · rw [if_pos' hok]
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
        by_cases hvt : v = TAKEN
        · rw [if_pos' hvt]
          step as ⟨t1, ht1⟩
          have hn' : ClassTaken p fix.val k n.val := ⟨by rw [hov, hok], by rw [hvv, hvt]⟩
          refine ⟨by omega, fun _ => ⟨n.val, by omega, hn'⟩, fun h2' => ?_⟩
          obtain ⟨a, ha, hta⟩ := h1 (by omega)
          exact ⟨a, by omega, n.val, by omega, by omega, hta, hn'⟩
        · rw [if_neg' hvt, WP.spec_ok]
          refine ⟨by omega, fun h => ?_, fun h => ?_⟩
          · obtain ⟨a, ha, hta⟩ := h1 h
            exact ⟨a, by omega, hta⟩
          · obtain ⟨a, ha, b, hb, hab, hta, htb⟩ := h2 h
            exact ⟨a, by omega, b, by omega, hab, hta, htb⟩
      · rw [if_neg' hok, WP.spec_ok]
        refine ⟨by omega, fun h => ?_, fun h => ?_⟩
        · obtain ⟨a, ha, hta⟩ := h1 h
          exact ⟨a, by omega, hta⟩
        · obtain ⟨a, ha, b, hb, hab, hta, htb⟩ := h2 h
          exact ⟨a, by omega, b, by omega, hab, hta, htb⟩
    · rintro t1 ⟨ht1, h1', h2'⟩
      step as ⟨n1, hn1⟩
      refine ⟨by omega, by omega, fun h => ?_, fun h => ?_, by omega⟩
      · obtain ⟨a, ha, hta⟩ := h1' h
        exact ⟨a, by omega, hta⟩
      · obtain ⟨a, ha, b, hb, hab, hta, htb⟩ := h2' h
        exact ⟨a, by omega, b, by omega, hab, hta, htb⟩
  · refine ⟨by simp, by simp, fun h => absurd h (by simp), fun h => absurd h (by simp)⟩


/-- A span of nodes all fixed taken, its nodes the problem's: each choice agreeing with the fixing
takes them all. -/
theorem span_taken {p : ChoiceProblem} {fix : Slice Std.U8} {x : Choice} {nodes : Slice Std.Usize}
    (hagree : AgreesFix p fix.val x) (hf : FixOk p fix.val)
    (hnb : ∀ m ∈ nodes.val, m.val < fix.length)
    (hall : ∀ m ∈ nodes.val, fix.val[m.val]! = TAKEN) : ∀ m ∈ nodes.val, Taken p x m.val := by
  intro m hm
  have hfl : fix.length = fix.val.length := rfl
  unfold FixOk at hf
  exact (hagree m.val (by have := hnb m hm; omega)).1 (hall m hm)

/-- `breaks(p, obj, cert, pins, l, fix, r)`: where it holds, no rooted feasible choice agreeing with
the fixing and no dearer than the choice before level `l` meets row `r`. -/
theorem breaks_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (cert : BranchCert)
    (pins : Slice LevelAt) (l : Std.Usize) (fix : Slice Std.U8) (r : Row)
    (hl : Laid p c) (hc : Feasible p c) (ho : ObjLaid p obj) (hpins : PinsOk p obj c pins.val)
    (hcy : CyclesOk p cert) (hf : FixOk p fix.val) (hlL : l.val ≤ obj.levels.length) :
    breaks p obj cert pins l fix r ⦃ b => b = true → ∀ x, Feasible p x →
      AgreesFix p fix.val x → Pinned p obj c x l.val → False ⦄ := by
  have hfl : fix.length = fix.val.length := rfl
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hpl : pins.length = pins.val.length := rfl
  have hfN := hf
  unfold FixOk at hfN
  have hl' := hl
  obtain ⟨-, -, -, -, -, -, -, hqsp, hcuts, -⟩ := hl'
  unfold breaks
  cases r with
  | AtMostOne k =>
    dsimp only
    apply WP.spec_bind (breaks_loop_spec p fix k hf)
    intro t ht
    rw [WP.spec_ok]
    intro hgt x hx hagree _
    have hgt' : 1 < t.val := by
      have := (UScalar.lt_equiv _ _).mp (of_decide_eq_true hgt)
      simpa using this
    obtain ⟨a, ha, b, hb, hab, hta, htb⟩ := ht hgt'
    obtain ⟨hka, hfa⟩ := hta
    obtain ⟨hkb, hfb⟩ := htb
    exact hab (taken_unique ((hagree a ha).1 hfa) ((hagree b hb).1 hfb) (by rw [hka, hkb]))
  | Root r1 =>
    dsimp only
    by_cases hr : r1.val < p.roots.length
    swap
    · rw [if_neg' (fun h => hr ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((vlt_len_iff _ _).mpr hr)]
    step with alloc.vec.Vec.index_usize_spec as ⟨cls, hcls⟩
    apply WP.spec_mono (class_shut_spec p fix cls hf)
    intro b hb hbt x hx hagree _
    have hmem : cls ∈ p.roots.val := by rw [hcls]; exact List.getElem_mem _
    obtain ⟨m, hm, hmo, hmt⟩ := root_taken hx hmem
    exact (hagree m hm).2 (hb hbt m hm hmo) hmt
  | Closure n d =>
    dsimp only
    by_cases hn : n.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hn ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((vlt_len_iff _ _).mpr hn)]
    by_cases hd : d.val < p.num_classes.val
    swap
    · rw [if_neg' (fun h => hd ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hd)]
    step with Slice.index_usize_spec as ⟨v, hv⟩
    have hvv : fix.val[n.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
    by_cases hvt : v = TAKEN
    swap
    · rw [if_neg' hvt, WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' hvt]
    step with reads_spec p c hl n d hn as ⟨b, hb⟩
    by_cases hbt : b = true
    swap
    · rw [if_neg' hbt, WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' hbt]
    apply WP.spec_mono (class_shut_spec p fix d hf)
    intro b2 hb2 hb2t x hx hagree _
    have htn : Taken p x n.val := (hagree n.val hn).1 (by rw [hvv, hvt])
    obtain ⟨m, hm, hmo, hmt⟩ := closure_taken hx htn (hb.mp hbt)
    exact (hagree m hm).2 (hb2 hb2t m hm hmo) hmt
  | Cut q =>
    dsimp only
    step with has_span_spec as ⟨b, hb⟩
    by_cases hbt : b = true
    swap
    · rw [if_neg' hbt, WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' hbt]
    have hq : q.val + 1 < p.cut_indptr.length := by have := hb.mp hbt; rwa [deref_length] at this
    have hipl : p.cut_indptr.length = p.cut_indptr.val.length := rfl
    have hcv : (vdims p.cut_indptr).length = p.cut_indptr.length := by simp [vdims]
    step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
    step as ⟨q1, hq1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
    have hk0v : k0.val = (vdims p.cut_indptr)[q.val]! := by
      rw [← vdims_get p.cut_indptr q.val (by omega),
        getElem!_pos p.cut_indptr.val q.val (by omega), hk0]
    have hk1v : k1.val = (vdims p.cut_indptr)[q.val + 1]! := by
      rw [← hq1, ← vdims_get p.cut_indptr q1.val (by omega),
        getElem!_pos p.cut_indptr.val q1.val (by omega), hk1]
    have hk01 : k0.val ≤ k1.val := by rw [hk0v, hk1v]; exact spans_mono hqsp _ (by omega)
    have hk1le : k1.val ≤ p.cut_nodes.length := by
      rw [hk1v]; exact spans_le_last hqsp _ (by omega)
    step with alloc.vec.Vec.index_Range_spec as ⟨nodes, hnodes, _⟩
    have hspan : spanOf p.cut_indptr p.cut_nodes.val q.val = nodes.val := by
      rw [hnodes, spanOf_eq _ _ _ (by omega), hk0v, hk1v]
    have hnb : ∀ m ∈ nodes.val, m.val < fix.length := by
      intro m hm
      rw [← hspan] at hm
      have := hcuts m (List.mem_of_mem_drop (List.mem_of_mem_take hm))
      omega
    apply WP.spec_mono (all_taken_spec fix nodes hnb)
    intro b2 hb2 hb2t x hx hagree _
    have htk := span_taken hagree hf hnb (hb2 hb2t)
    obtain ⟨m, hm, hmt⟩ := cut_untaken hx hq
    rw [hspan] at hm
    exact hmt (htk m hm)
  | Cycle i =>
    dsimp only
    obtain ⟨hcsp, hcnodes, hcyc⟩ := hcy
    step with has_span_spec as ⟨b, hb⟩
    by_cases hbt : b = true
    swap
    · rw [if_neg' hbt, WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' hbt]
    have hi : i.val + 1 < cert.cycle_indptr.length := by
      have := hb.mp hbt; rwa [deref_length] at this
    have hipl : cert.cycle_indptr.length = cert.cycle_indptr.val.length := rfl
    have hcv : (vdims cert.cycle_indptr).length = cert.cycle_indptr.length := by simp [vdims]
    step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
    step as ⟨i1, hi1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
    have hk0v : k0.val = (vdims cert.cycle_indptr)[i.val]! := by
      rw [← vdims_get cert.cycle_indptr i.val (by omega),
        getElem!_pos cert.cycle_indptr.val i.val (by omega), hk0]
    have hk1v : k1.val = (vdims cert.cycle_indptr)[i.val + 1]! := by
      rw [← hi1, ← vdims_get cert.cycle_indptr i1.val (by omega),
        getElem!_pos cert.cycle_indptr.val i1.val (by omega), hk1]
    have hk01 : k0.val ≤ k1.val := by rw [hk0v, hk1v]; exact spans_mono hcsp _ (by omega)
    have hk1le : k1.val ≤ cert.cycle_nodes.length := by
      rw [hk1v]; exact spans_le_last hcsp _ (by omega)
    step with alloc.vec.Vec.index_Range_spec as ⟨nodes, hnodes, _⟩
    have hspan : spanOf cert.cycle_indptr cert.cycle_nodes.val i.val = nodes.val := by
      rw [hnodes, spanOf_eq _ _ _ (by omega), hk0v, hk1v]
    have hnb : ∀ m ∈ nodes.val, m.val < fix.length := by
      intro m hm
      rw [← hspan] at hm
      have := hcnodes m (List.mem_of_mem_drop (List.mem_of_mem_take hm))
      omega
    apply WP.spec_mono (all_taken_spec fix nodes hnb)
    intro b2 hb2 hb2t x hx hagree _
    have htk := span_taken hagree hf hnb (hb2 hb2t)
    obtain ⟨hne, hreads⟩ := hcyc i.val hi
    obtain ⟨m, hm, hmt⟩ := cycle_untaken hx (cycleOf cert i.val) hne hreads
    unfold cycleOf at hm
    rw [hspan] at hm
    obtain ⟨m', hm', rfl⟩ := List.mem_map.mp hm
    exact hmt (htk m' hm')
  | PinPiece j q =>
    dsimp only
    by_cases hjl : j.val < l.val
    swap
    · rw [if_neg' (fun h => hjl ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hjl)]
    have hjL : j.val < obj.levels.length := by omega
    step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
    have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
    have hlvl := ho j.val hjL
    rw [hlv'] at hlvl
    by_cases hq : q.val < lv.pieces.length
    swap
    · rw [if_neg' (fun h => hq ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((vlt_len_iff _ _).mpr hq)]
    have hjp : j.val < pins.val.length := by rw [hpins.1]; exact hjL
    step with Slice.index_usize_spec as ⟨la, hla⟩
    have hlav : pins.val[j.val]! = la := by rw [getElem!_pos _ _ (by omega), hla]
    have hlaok : LevelAtOk p lv c 0 la := by
      have := hpins.2 j.val hjp
      rwa [hlav, hlv'] at this
    step with level_infinite_spec la (fun q' => compCnt p lv c (some q') * 2 ^ 0)
      (compCnt p lv c none * 2 ^ 0)
      (fun q' hq' => (hlaok.2.1 q' (by rw [← hlaok.1]; exact hq')).1) hlaok.2.2.1 as ⟨bi, hbi⟩
    by_cases hbit : bi = true
    · rw [if_pos' hbit, WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_neg' hbit]
    have hex := hbi (Bool.eq_false_iff.mpr hbit)
    apply WP.spec_bind Rime.Facts.exact_new_holds
    intro s0 hs0
    apply WP.spec_bind (pin_piece_taken_spec p obj c hl fix j q s0 0 hf hjL
      (by rw [hlv']; exact hlvl) (by rw [hlv']; exact hq) hs0)
    rintro s1 ⟨hs1, -⟩
    rw [hlv'] at hs1
    step with Rime.Facts.exact_is_finite_spec as ⟨bf, hbf⟩
    by_cases hbft : bf = true
    swap
    · rw [if_neg' hbft, WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' hbft]
    apply WP.spec_mono (exceeds_level_spec s1 la _ _ _ (Rime.Facts.exactAt_of hs1 (hbf hbft)) hex)
    intro be hbe hbet x hx hagree hpin
    obtain ⟨hts, hrs⟩ := hbe hbet
    have hcf := compFin_of_exact hlaok hex
    have hpinj := hpin j.val hjl
    rw [hlv'] at hpinj
    refine pin_contra hc hl hx hlvl hcf hagree (some q.val) hq 0 (by simp) (fun j' hj' => ?_)
      hpinj
    cases j' with
    | some q' =>
      have := hts q' (by rw [hlaok.1]; exact hj')
      simpa using this
    | none => simpa using hrs
  | PinPeak j m =>
    dsimp only
    by_cases hjl : j.val < l.val
    swap
    · rw [if_neg' (fun h => hjl ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hjl)]
    have hjL : j.val < obj.levels.length := by omega
    by_cases hm : m.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hm ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro h; exact absurd h (by decide)
    rw [if_pos' ((vlt_len_iff _ _).mpr hm)]
    step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
    have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
    have hlvl := ho j.val hjL
    rw [hlv'] at hlvl
    cases hk : lv.peak with
    | none =>
      simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro h; exact absurd h (by decide)
    | some k =>
      simp only [Option.isSome_some, ↓reduceIte]
      step with Slice.index_usize_spec as ⟨v, hv⟩
      have hvv : fix.val[m.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
      by_cases hvt : v = TAKEN
      swap
      · rw [if_neg' hvt, WP.spec_ok]
        intro h; exact absurd h (by decide)
      rw [if_pos' hvt]
      have hjp : j.val < pins.val.length := by rw [hpins.1]; exact hjL
      step with Slice.index_usize_spec as ⟨la, hla⟩
      have hlav : pins.val[j.val]! = la := by rw [getElem!_pos _ _ (by omega), hla]
      have hlaok : LevelAtOk p lv c 0 la := by
        have := hpins.2 j.val hjp
        rwa [hlav, hlv'] at this
      step with level_infinite_spec la (fun q' => compCnt p lv c (some q') * 2 ^ 0)
        (compCnt p lv c none * 2 ^ 0)
        (fun q' hq' => (hlaok.2.1 q' (by rw [← hlaok.1]; exact hq')).1) hlaok.2.2.1 as ⟨bi, hbi⟩
      by_cases hbit : bi = true
      · rw [if_pos' hbit, WP.spec_ok]
        intro h; exact absurd h (by decide)
      rw [if_neg' hbit]
      have hex := hbi (Bool.eq_false_iff.mpr hbit)
      apply WP.spec_bind Rime.Facts.exact_new_holds
      intro s0 hs0
      apply WP.spec_bind (pin_peak_taken_spec p obj c hl fix j m s0 0 hf hjL
        (by rw [hlv']; exact hlvl) hm hs0)
      rintro s1 ⟨hs1, -⟩
      rw [hlv', hk] at hs1
      step with Rime.Facts.exact_is_finite_spec as ⟨bf, hbf⟩
      by_cases hbft : bf = true
      swap
      · rw [if_neg' hbft, WP.spec_ok]
        intro h; exact absurd h (by decide)
      rw [if_pos' hbft]
      apply WP.spec_mono
        (exceeds_level_spec s1 la _ _ _ (Rime.Facts.exactAt_of hs1 (hbf hbft)) hex)
      intro be hbe hbet x hx hagree hpin
      obtain ⟨hts, hrs⟩ := hbe hbet
      have hcf := compFin_of_exact hlaok hex
      have hpinj := hpin j.val hjl
      rw [hlv'] at hpinj
      have hmx : m.val ∈ chosenNodes x :=
        (mem_chosenNodes hx _).mpr ((hagree m.val hm).1 (by rw [hvv, hvt]))
      have hextra : (count (maxE p m.val k.val) : ℚ) ≤ 2 ^ 1074 * match lv.peak with
          | some k => peakQ p x k.val
          | none => 0 := by
        rw [hk, count_q]
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        show (maxE p m.val k.val).toRat ≤ peakQ p x k.val
        rw [peakQ_eq]
        exact (le_foldl_max _ _).2 _ (List.mem_map_of_mem hmx)
      refine pin_contra hc hl hx hlvl hcf hagree none trivial (count (maxE p m.val k.val))
        hextra (fun j' hj' => ?_) hpinj
      cases j' with
      | some q' =>
        have := hts q' (by rw [hlaok.1]; exact hj')
        simpa [add_assoc] using this
      | none => simpa [add_assoc] using hrs


/-! ## Charging the reduced costs, node by node -/

/-- `1.0` and `-1.0`, the coefficients the structural rows charge. -/
abbrev oneF : F64 := F64.ofBits 4607182418800017408#64
abbrev negOneF : F64 := F64.ofBits 13830554455654793216#64

set_option exponentiation.threshold 2048 in
theorem count_one : count oneF = 2 ^ 1074 := by decide

set_option exponentiation.threshold 2048 in
theorem count_neg_one : count negOneF = -2 ^ 1074 := by decide

theorem one_finite : oneF.isFinite = true := by decide

theorem neg_one_finite : negOneF.isFinite = true := by decide

/-- What `charge` adds to a reduced cost: `n · x · 2^sc` where `x` is finite. -/
def chg (n : Std.U64) (x : F64) (sc : ℕ) : ℤ :=
  if x.isFinite then n.val * count x * 2 ^ sc else 0

/-- The reduced costs: `N` of them, node `m`'s holding `Rs m`. -/
def RedOk (red : List Reduced) (N : ℕ) (Rs : ℕ → ℤ) : Prop :=
  red.length = N ∧ ∀ m < N, Holds (red[m]!).sum (Rs m)

theorem redOk_congr {red : List Reduced} {N : ℕ} {Rs Ts : ℕ → ℤ} (h : ∀ m < N, Rs m = Ts m)
    (hr : RedOk red N Rs) : RedOk red N Ts :=
  ⟨hr.1, fun m hm => holds_congr (fun _ => h m hm) (hr.2 m hm)⟩

/-- `charge(r, i, n, x, sc)` over every node: node `i` gains `chg`, and a mark where `x` is not
finite (and `n` not zero); every other node is as it was. -/
theorem charge_at (r : Slice Reduced) (i : Std.Usize) (n : Std.U64) (x : F64) (sc : Std.Usize)
    (N : ℕ) (Rs : ℕ → ℤ) (hi : i.val < N) (hsc : sc.val + 64 ≤ Usize.max)
    (hr : RedOk r.val N Rs) :
    charge r i n x sc ⦃ r' =>
      RedOk r'.val N (fun m => Rs m + if m = i.val then chg n x sc.val else 0) ∧
      ∀ m < N, (r'.val[m]!).infinite = true →
        (r.val[m]!).infinite = true ∨ (m = i.val ∧ n.val ≠ 0 ∧ x.isFinite = false) ⦄ := by
  obtain ⟨hl, hh⟩ := hr
  have hrl : r.length = r.val.length := rfl
  apply WP.spec_mono (charge_spec r i n x sc (Rs i.val) (by omega) hsc (hh i.val hi))
  rintro r' ⟨hl', hoth, hi', hinf⟩
  have hrl' : r'.length = r'.val.length := rfl
  refine ⟨⟨by omega, fun m hm => ?_⟩, fun m hm h => ?_⟩
  · dsimp only
    by_cases hmi : m = i.val
    · subst hmi
      rw [if_pos' rfl]
      exact hi'
    · rw [if_neg' hmi, add_zero, hoth m hmi]
      exact hh m hm
  · by_cases hmi : m = i.val
    · subst hmi
      rcases hinf.mp h with h1 | h1
      · exact Or.inl h1
      · exact Or.inr ⟨rfl, h1⟩
    · rw [hoth m hmi] at h
      exact Or.inl h

theorem upto_step {P : ℕ → Prop} [DecidablePred P] (c : ℕ → ℤ) {i : ℕ} (m : ℕ) (hP : P i) :
    (if m < i ∧ P m then c m else 0) + (if m = i then c m else 0) =
      if m < i + 1 ∧ P m then c m else 0 := by
  by_cases hmi : m = i
  · subst hmi
    simp [hP]
  · have h : m < i + 1 ↔ m < i := by omega
    simp [h, hmi]

theorem upto_skip {P : ℕ → Prop} [DecidablePred P] (c : ℕ → ℤ) {i : ℕ} (m : ℕ) (hP : ¬ P i) :
    (if m < i ∧ P m then c m else 0) = if m < i + 1 ∧ P m then c m else 0 := by
  by_cases hmi : m = i
  · subst hmi
    simp [hP]
  · have h : m < i + 1 ↔ m < i := by omega
    simp [h]

/-- One step of a loop charging a finite `X` to each node meeting `P`: node `m` charged where it
does; no node newly infinite. -/
theorem class_step (red : Slice Reduced) (m : Std.Usize) (n : Std.U64) (X : F64) (sc : Std.Usize)
    (N : ℕ) (Rs : ℕ → ℤ) (P : ℕ → Prop) [DecidablePred P] (r0 : List Reduced) (Q : Prop)
    [Decidable Q] (hX : X.isFinite = true) (hm : m.val < N) (hsc : sc.val + 64 ≤ Usize.max)
    (hQ : Q ↔ P m.val)
    (hr : RedOk red.val N (fun i => Rs i + if i < m.val ∧ P i then chg n X sc.val else 0))
    (hinf : ∀ i < N, (red.val[i]!).infinite = true → (r0[i]!).infinite = true) :
    (if Q then charge red m n X sc else ok red) ⦃ r2 =>
      RedOk r2.val N (fun i => Rs i + if i < m.val + 1 ∧ P i then chg n X sc.val else 0) ∧
      ∀ i < N, (r2.val[i]!).infinite = true → (r0[i]!).infinite = true ⦄ := by
  by_cases hq : Q
  · rw [if_pos' hq]
    apply WP.spec_mono (charge_at red m n X sc _ _ hm hsc hr)
    rintro r2 ⟨hr2, hinf2⟩
    refine ⟨redOk_congr (fun i _ => ?_) hr2, fun i hi h => ?_⟩
    · rw [add_assoc, upto_step (fun _ => chg n X sc.val) i (P := P) (hQ.mp hq)]
    · rcases hinf2 i hi h with h1 | ⟨-, -, h1⟩
      · exact hinf i hi h1
      · rw [hX] at h1; exact absurd h1 (by decide)
  · rw [if_neg' hq, WP.spec_ok]
    exact ⟨redOk_congr (fun i _ => by rw [upto_skip (fun _ => chg n X sc.val) i (P := P)
      (fun h => hq (hQ.mpr h))]) hr, hinf⟩

/-- `charge_row_loop0`: `AtMostOne(k)` charges `1` to each node of class `k`. -/
theorem charge_row_loop0_spec (p : ChoiceProblem) (n : Std.U64) (sc : Std.Usize) (k : Std.Usize)
    (red : Slice Reduced) (Rs : ℕ → ℤ) (hsc : sc.val + 64 ≤ Usize.max)
    (hr : RedOk red.val p.node_owner.length Rs) :
    charge_row_loop0 p.node_owner n sc red (alloc.vec.Vec.len p.node_owner) k 0#usize ⦃ r =>
      RedOk r.val p.node_owner.length (fun m => Rs m +
        if (p.node_owner.val[m]!).val = k.val then chg n oneF sc.val else 0) ∧
      ∀ m < p.node_owner.length, (r.val[m]!).infinite = true → (red.val[m]!).infinite = true ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  unfold charge_row_loop0
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × Std.Usize) => p.node_owner.length - st.2.val)
    (fun st => st.2.val ≤ p.node_owner.length ∧
      RedOk st.1.val p.node_owner.length (fun m => Rs m +
        if m < st.2.val ∧ (p.node_owner.val[m]!).val = k.val then chg n oneF sc.val else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true)
  · rintro ⟨r1, i⟩ ⟨hi, hr1, hinf⟩
    dsimp only at hi hr1 hinf ⊢
    unfold charge_row_loop0.body
    by_cases hil : i.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hie : i.val = p.node_owner.length := by omega
      exact ⟨redOk_congr (fun m hm => by rw [hie]; simp only [hm, true_and]) hr1, hinf⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hov : p.node_owner.val[i.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
    apply WP.spec_bind (class_step r1 i n oneF sc _ Rs _ red.val (o = k) one_finite hil hsc
      ⟨fun h => by rw [hov, h], fun h => scalar_eq_of_val (by rw [← hov]; exact h)⟩ hr1 hinf)
    rintro r2 ⟨hr2, hinf2⟩
    step as ⟨i1, hi1⟩
    exact ⟨by omega, by rw [hi1]; exact hr2, hinf2, by omega⟩
  · exact ⟨by simp, redOk_congr (fun m _ => by simp) hr, fun _ _ h => h⟩

/-- `charge_row_loop1`: `Root(i)` charges `-1` to each node of root `i`'s class. -/
theorem charge_row_loop1_spec (p : ChoiceProblem) (n : Std.U64) (sc : Std.Usize) (ri : Std.Usize)
    (red : Slice Reduced) (Rs : ℕ → ℤ) (hsc : sc.val + 64 ≤ Usize.max)
    (hri : ri.val < p.roots.length) (hr : RedOk red.val p.node_owner.length Rs) :
    charge_row_loop1 p.node_owner p.roots n sc red (alloc.vec.Vec.len p.node_owner) ri 0#usize ⦃
      r => RedOk r.val p.node_owner.length (fun m => Rs m +
        if (p.node_owner.val[m]!).val = (p.roots.val[ri.val]!).val then chg n negOneF sc.val
        else 0) ∧
      ∀ m < p.node_owner.length, (r.val[m]!).infinite = true → (red.val[m]!).infinite = true ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hrl : p.roots.length = p.roots.val.length := rfl
  unfold charge_row_loop1
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × Std.Usize) => p.node_owner.length - st.2.val)
    (fun st => st.2.val ≤ p.node_owner.length ∧
      RedOk st.1.val p.node_owner.length (fun m => Rs m +
        if m < st.2.val ∧ (p.node_owner.val[m]!).val = (p.roots.val[ri.val]!).val then
          chg n negOneF sc.val else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true)
  · rintro ⟨r1, i⟩ ⟨hi, hr1, hinf⟩
    dsimp only at hi hr1 hinf ⊢
    unfold charge_row_loop1.body
    by_cases hil : i.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hie : i.val = p.node_owner.length := by omega
      exact ⟨redOk_congr (fun m hm => by rw [hie]; simp only [hm, true_and]) hr1, hinf⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hov : p.node_owner.val[i.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
    step with alloc.vec.Vec.index_usize_spec as ⟨rt, hrt⟩
    have hrtv : p.roots.val[ri.val]! = rt := by rw [getElem!_pos _ _ (by omega), hrt]
    have hq : o = rt ↔ (p.node_owner.val[i.val]!).val = (p.roots.val[ri.val]!).val :=
      ⟨fun h => by rw [hov, hrtv, h], fun h => scalar_eq_of_val (by rw [← hov, ← hrtv]; exact h)⟩
    apply WP.spec_bind (class_step r1 i n negOneF sc _ Rs _ red.val (o = rt) neg_one_finite hil
      hsc hq hr1 hinf)
    rintro r2 ⟨hr2, hinf2⟩
    step as ⟨i1, hi1⟩
    exact ⟨by omega, by rw [hi1]; exact hr2, hinf2, by omega⟩
  · exact ⟨by simp, redOk_congr (fun m _ => by simp) hr, fun _ _ h => h⟩

/-- `charge_row_loop2`: `Closure(a, d)` charges `-1` to each node of class `d`. -/
theorem charge_row_loop2_spec (p : ChoiceProblem) (n : Std.U64) (sc : Std.Usize) (d : Std.Usize)
    (red : Slice Reduced) (Rs : ℕ → ℤ) (hsc : sc.val + 64 ≤ Usize.max)
    (hr : RedOk red.val p.node_owner.length Rs) :
    charge_row_loop2 p.node_owner n sc red (alloc.vec.Vec.len p.node_owner) d 0#usize ⦃ r =>
      RedOk r.val p.node_owner.length (fun m => Rs m +
        if (p.node_owner.val[m]!).val = d.val then chg n negOneF sc.val else 0) ∧
      ∀ m < p.node_owner.length, (r.val[m]!).infinite = true → (red.val[m]!).infinite = true ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  unfold charge_row_loop2
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × Std.Usize) => p.node_owner.length - st.2.val)
    (fun st => st.2.val ≤ p.node_owner.length ∧
      RedOk st.1.val p.node_owner.length (fun m => Rs m +
        if m < st.2.val ∧ (p.node_owner.val[m]!).val = d.val then chg n negOneF sc.val else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true)
  · rintro ⟨r1, i⟩ ⟨hi, hr1, hinf⟩
    dsimp only at hi hr1 hinf ⊢
    unfold charge_row_loop2.body
    by_cases hil : i.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hie : i.val = p.node_owner.length := by omega
      exact ⟨redOk_congr (fun m hm => by rw [hie]; simp only [hm, true_and]) hr1, hinf⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hov : p.node_owner.val[i.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
    apply WP.spec_bind (class_step r1 i n negOneF sc _ Rs _ red.val (o = d) neg_one_finite hil
      hsc ⟨fun h => by rw [hov, h], fun h => scalar_eq_of_val (by rw [← hov]; exact h)⟩ hr1 hinf)
    rintro r2 ⟨hr2, hinf2⟩
    step as ⟨i1, hi1⟩
    exact ⟨by omega, by rw [hi1]; exact hr2, hinf2, by omega⟩
  · exact ⟨by simp, redOk_congr (fun m _ => by simp) hr, fun _ _ h => h⟩

/-- How often node `m` is among `xs[lo..j]`. -/
def occ (xs : List Std.Usize) (lo j m : ℕ) : ℤ :=
  ∑ t ∈ Finset.Ico lo j, if (xs[t]!).val = m then 1 else 0

theorem occ_self (xs : List Std.Usize) (lo m : ℕ) : occ xs lo lo m = 0 := by simp [occ]

theorem occ_succ (xs : List Std.Usize) {lo j : ℕ} (m : ℕ) (h : lo ≤ j) :
    occ xs lo (j + 1) m = occ xs lo j m + if (xs[j]!).val = m then 1 else 0 :=
  Finset.sum_Ico_succ_top h _

/-- A span loop (`Cut`, `Cycle`): each node of `xs[lo..hi]` charged `1`, the right-hand side `-1`
for each. -/
def SpanInv (xs : List Std.Usize) (lo : ℕ) (n : Std.U64) (sc : ℕ) (N : ℕ) (Rs : ℕ → ℤ)
    (L : ℤ) (r0 : List Reduced) (st : Slice Reduced × rime_facts.exact.ExactSum × Std.Usize) :
    Prop :=
  lo ≤ st.2.2.val ∧
  RedOk st.1.val N (fun m => Rs m + occ xs lo st.2.2.val m * chg n oneF sc) ∧
  Holds st.2.1 (L + (st.2.2.val - lo : ℕ) * (n.val * count negOneF * 2 ^ sc)) ∧
  ∀ m < N, (st.1.val[m]!).infinite = true → (r0[m]!).infinite = true

/-- One node of a span charged, then the rest of the step. -/
theorem span_step {α : Type} (xs : List Std.Usize) (lo : ℕ) (n : Std.U64) (sc : Std.Usize)
    (N : ℕ) (Rs : ℕ → ℤ) (L : ℤ) (r0 : List Reduced) (red : Slice Reduced)
    (rhs : rime_facts.exact.ExactSum) (j : Std.Usize) (node : Std.Usize)
    (K : Slice Reduced → rime_facts.exact.ExactSum → Result α) (Q : α → Prop)
    (hnode : xs[j.val]! = node) (hN : node.val < N) (hsc : sc.val + 64 ≤ Usize.max)
    (hinv : SpanInv xs lo n sc.val N Rs L r0 (red, rhs, j))
    (hK : ∀ red1 rhs1,
      RedOk red1.val N (fun m => Rs m + occ xs lo (j.val + 1) m * chg n oneF sc.val) →
      Holds rhs1 (L + (j.val + 1 - lo : ℕ) * (n.val * count negOneF * 2 ^ sc.val)) →
      (∀ m < N, (red1.val[m]!).infinite = true → (r0[m]!).infinite = true) →
      K red1 rhs1 ⦃ Q ⦄) :
    (do
      let red1 ← charge red node n oneF sc
      let rhs1 ← rime_facts.exact.ExactSum.add_times rhs n negOneF sc
      K red1 rhs1) ⦃ Q ⦄ := by
  obtain ⟨hlo, hr, hh, hinf⟩ := hinv
  dsimp only at hlo hr hh hinf
  apply WP.spec_bind (charge_at red node n oneF sc N _ hN hsc hr)
  rintro red1 ⟨hr1, hinf1⟩
  apply WP.spec_bind (Rime.Facts.exact_add_times_holds rhs n negOneF sc _ hh hsc)
  rintro rhs1 ⟨hh1, -⟩
  apply hK
  · refine redOk_congr (fun m _ => ?_) hr1
    rw [occ_succ xs m hlo, hnode, add_mul, ← add_assoc]
    by_cases hm : m = node.val
    · simp [hm]
    · rw [if_neg' hm, if_neg' (fun h => hm h.symm)]
      ring
  · refine holds_congr (fun _ => ?_) hh1
    rw [show j.val + 1 - lo = (j.val - lo) + 1 by omega]
    push_cast
    ring
  · intro m hm h
    rcases hinf1 m hm h with h1 | ⟨-, -, h1⟩
    · exact hinf m hm h1
    · rw [one_finite] at h1; exact absurd h1 (by decide)

/-- `charge_row_loop3`: `Cut(q)` charges `1` to each node of cut `q`, `-1` to the right-hand side
for each. -/
theorem charge_row_loop3_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (n : Std.U64)
    (sc : Std.Usize) (q : Std.Usize) (red : Slice Reduced) (rhs : rime_facts.exact.ExactSum)
    (Rs : ℕ → ℤ) (L : ℤ) (hsc : sc.val + 64 ≤ Usize.max) (hq : q.val + 1 < p.cut_indptr.length)
    (hr : RedOk red.val p.node_owner.length Rs) (hh : Holds rhs L) :
    charge_row_loop3 p.cut_indptr p.cut_nodes n sc red rhs q (p.cut_indptr.val[q.val]!) ⦃ st =>
      RedOk st.1.val p.node_owner.length (fun m => Rs m + occ p.cut_nodes.val
        (p.cut_indptr.val[q.val]!).val (p.cut_indptr.val[q.val + 1]!).val m * chg n oneF sc.val) ∧
      Holds st.2 (L + ((p.cut_indptr.val[q.val + 1]!).val - (p.cut_indptr.val[q.val]!).val : ℕ) *
        (n.val * count negOneF * 2 ^ sc.val)) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ⦄ := by
  have hl' := hl
  obtain ⟨-, -, -, -, -, -, -, hqsp, hcuts, -⟩ := hl'
  have hipl : p.cut_indptr.length = p.cut_indptr.val.length := rfl
  have hcnl : p.cut_nodes.length = p.cut_nodes.val.length := rfl
  have hcv : (vdims p.cut_indptr).length = p.cut_indptr.length := by simp [vdims]
  have hlo := vdims_get p.cut_indptr q.val (by omega)
  have hhi := vdims_get p.cut_indptr (q.val + 1) (by omega)
  have hle : (p.cut_indptr.val[q.val]!).val ≤ (p.cut_indptr.val[q.val + 1]!).val := by
    rw [hlo, hhi]; exact spans_mono hqsp _ (by omega)
  have hlast : (p.cut_indptr.val[q.val + 1]!).val ≤ p.cut_nodes.length := by
    rw [hhi]; exact spans_le_last hqsp _ (by omega)
  obtain ⟨lo, hlov⟩ : ∃ lo, lo = (p.cut_indptr.val[q.val]!).val := ⟨_, rfl⟩
  obtain ⟨hi, hhiv⟩ : ∃ hi, hi = (p.cut_indptr.val[q.val + 1]!).val := ⟨_, rfl⟩
  rw [← hlov] at hle ⊢
  rw [← hhiv] at hle hlast ⊢
  unfold charge_row_loop3
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × rime_facts.exact.ExactSum × Std.Usize) => hi - st.2.2.val)
    (fun st => st.2.2.val ≤ hi ∧
      SpanInv p.cut_nodes.val lo n sc.val p.node_owner.length Rs L red.val st)
  · rintro ⟨r1, h1, j⟩ ⟨hj, hinv⟩
    dsimp only at hj hinv ⊢
    unfold charge_row_loop3.body
    step as ⟨q1, hq1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
    have hev : e.val = hi := by rw [hhiv, ← hq1, getElem!_pos _ _ (by omega), he]
    by_cases hjl : j.val < hi
    swap
    · rw [if_neg' (fun h => hjl (by have := (UScalar.lt_equiv _ _).mp h; omega)), WP.spec_ok]
      have hje : j.val = hi := by omega
      obtain ⟨-, hr1, hh1, hinf1⟩ := hinv
      rw [hje] at hr1 hh1
      exact ⟨hr1, hh1, hinf1⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by omega))]
    step with alloc.vec.Vec.index_usize_spec as ⟨node, hnode⟩
    have hnv : p.cut_nodes.val[j.val]! = node := by rw [getElem!_pos _ _ (by omega), hnode]
    have hnN : node.val < p.node_owner.length :=
      hcuts node (by rw [← hnv]; exact get_mem _ _ (by omega))
    have hlo1 : lo ≤ j.val := hinv.1
    apply span_step p.cut_nodes.val lo n sc _ Rs L red.val r1 h1 j node _ _ hnv hnN hsc hinv
    intro red1 rhs1 hr2 hh2 hinf2
    step as ⟨j1, hj1⟩
    refine ⟨by omega, ⟨by dsimp only; omega, ?_, ?_, hinf2⟩, by omega⟩
    · rw [hj1]; exact hr2
    · rw [hj1]; exact hh2
  · refine ⟨by rw [← hlov]; exact hle, by rw [← hlov], redOk_congr (fun m _ => ?_) hr,
      holds_congr (fun _ => ?_) hh, fun _ _ h => h⟩
    · rw [← hlov, occ_self, zero_mul, add_zero]
    · rw [← hlov, Nat.sub_self, Nat.cast_zero, zero_mul, add_zero]

/-- `charge_row_loop4`: `Cycle(i)` charges `1` to each node of cycle `i`, `-1` to the right-hand
side for each. -/
theorem charge_row_loop4_spec (p : ChoiceProblem) (cert : BranchCert) (hcy : CyclesOk p cert)
    (n : Std.U64) (sc : Std.Usize) (i : Std.Usize) (red : Slice Reduced)
    (rhs : rime_facts.exact.ExactSum) (Rs : ℕ → ℤ) (L : ℤ) (hsc : sc.val + 64 ≤ Usize.max)
    (hi : i.val + 1 < cert.cycle_indptr.length) (hr : RedOk red.val p.node_owner.length Rs)
    (hh : Holds rhs L) :
    charge_row_loop4 cert.cycle_indptr cert.cycle_nodes n sc red rhs i
      (cert.cycle_indptr.val[i.val]!) ⦃ st =>
      RedOk st.1.val p.node_owner.length (fun m => Rs m + occ cert.cycle_nodes.val
        (cert.cycle_indptr.val[i.val]!).val (cert.cycle_indptr.val[i.val + 1]!).val m *
          chg n oneF sc.val) ∧
      Holds st.2 (L + ((cert.cycle_indptr.val[i.val + 1]!).val -
        (cert.cycle_indptr.val[i.val]!).val : ℕ) * (n.val * count negOneF * 2 ^ sc.val)) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ⦄ := by
  obtain ⟨hcsp, hcnodes, -⟩ := hcy
  have hipl : cert.cycle_indptr.length = cert.cycle_indptr.val.length := rfl
  have hcnl : cert.cycle_nodes.length = cert.cycle_nodes.val.length := rfl
  have hcv : (vdims cert.cycle_indptr).length = cert.cycle_indptr.length := by simp [vdims]
  have hlo := vdims_get cert.cycle_indptr i.val (by omega)
  have hhi := vdims_get cert.cycle_indptr (i.val + 1) (by omega)
  have hle : (cert.cycle_indptr.val[i.val]!).val ≤ (cert.cycle_indptr.val[i.val + 1]!).val := by
    rw [hlo, hhi]; exact spans_mono hcsp _ (by omega)
  have hlast : (cert.cycle_indptr.val[i.val + 1]!).val ≤ cert.cycle_nodes.length := by
    rw [hhi]; exact spans_le_last hcsp _ (by omega)
  obtain ⟨lo, hlov⟩ : ∃ lo, lo = (cert.cycle_indptr.val[i.val]!).val := ⟨_, rfl⟩
  obtain ⟨top, htopv⟩ : ∃ top, top = (cert.cycle_indptr.val[i.val + 1]!).val := ⟨_, rfl⟩
  rw [← hlov] at hle ⊢
  rw [← htopv] at hle hlast ⊢
  unfold charge_row_loop4
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × rime_facts.exact.ExactSum × Std.Usize) => top - st.2.2.val)
    (fun st => st.2.2.val ≤ top ∧
      SpanInv cert.cycle_nodes.val lo n sc.val p.node_owner.length Rs L red.val st)
  · rintro ⟨r1, h1, j⟩ ⟨hj, hinv⟩
    dsimp only at hj hinv ⊢
    unfold charge_row_loop4.body
    step as ⟨i1, hi1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
    have hev : e.val = top := by rw [htopv, ← hi1, getElem!_pos _ _ (by omega), he]
    by_cases hjl : j.val < top
    swap
    · rw [if_neg' (fun h => hjl (by have := (UScalar.lt_equiv _ _).mp h; omega)), WP.spec_ok]
      have hje : j.val = top := by omega
      obtain ⟨-, hr1, hh1, hinf1⟩ := hinv
      rw [hje] at hr1 hh1
      exact ⟨hr1, hh1, hinf1⟩
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by omega))]
    step with alloc.vec.Vec.index_usize_spec as ⟨node, hnode⟩
    have hnv : cert.cycle_nodes.val[j.val]! = node := by rw [getElem!_pos _ _ (by omega), hnode]
    have hnN : node.val < p.node_owner.length :=
      hcnodes node (by rw [← hnv]; exact get_mem _ _ (by omega))
    have hlo1 : lo ≤ j.val := hinv.1
    apply span_step cert.cycle_nodes.val lo n sc _ Rs L red.val r1 h1 j node _ _ hnv hnN hsc hinv
    intro red1 rhs1 hr2 hh2 hinf2
    step as ⟨j1, hj1⟩
    refine ⟨by omega, ⟨by dsimp only; omega, ?_, ?_, hinf2⟩, by omega⟩
    · rw [hj1]; exact hr2
    · rw [hj1]; exact hh2
  · refine ⟨by rw [← hlov]; exact hle, by rw [← hlov], redOk_congr (fun m _ => ?_) hr,
      holds_congr (fun _ => ?_) hh, fun _ _ h => h⟩
    · rw [← hlov, occ_self, zero_mul, add_zero]
    · rw [← hlov, Nat.sub_self, Nat.cast_zero, zero_mul, add_zero]


/-- What a pin row charges node `m` for level `lv`'s added sum. -/
def addedChg (p : ChoiceProblem) (lv : LevelSpec) (n : Std.U64) (sc m : ℕ) : ℤ :=
  match lv.added with
  | some a => chg n (sumE p m a.val) sc
  | none => 0

/-- What `PinPiece` charges node `m`: level `lv`'s piece `q` and added sum. -/
def pieceChg (p : ChoiceProblem) (lv : LevelSpec) (n : Std.U64) (sc q m : ℕ) : ℤ :=
  chg n (sumE p m (lv.pieces.val[q]!).val) sc + addedChg p lv n sc m

/-- Node `m`'s values level `lv` reads through piece `q` and its added sum are not all finite. -/
def PieceBad (p : ChoiceProblem) (lv : LevelSpec) (q m : ℕ) : Prop :=
  (sumE p m (lv.pieces.val[q]!).val).isFinite = false ∨
    ∃ a, lv.added = some a ∧ (sumE p m a.val).isFinite = false

/-- `charge_row_loop5`: `PinPiece` charges each node its piece and added sum. -/
theorem charge_row_loop5_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (n : Std.U64)
    (sc : Std.Usize) (q : Std.Usize) (lv : LevelSpec) (hlv : LevelLaid p lv)
    (hq : q.val < lv.pieces.length) (red : Slice Reduced) (Rs : ℕ → ℤ)
    (hsc : sc.val + 64 ≤ Usize.max) (hr : RedOk red.val p.node_owner.length Rs) :
    charge_row_loop5 p.num_classes p.node_owner p.child_indptr p.child_classes p.roots
      p.cut_indptr p.cut_nodes p.sum_width p.sums p.max_width p.maxes n sc red
      (alloc.vec.Vec.len p.node_owner) q lv 0#usize ⦃ r =>
      RedOk r.val p.node_owner.length (fun m => Rs m + pieceChg p lv n sc.val q.val m) ∧
      ∀ m < p.node_owner.length, (r.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ∨ (n.val ≠ 0 ∧ PieceBad p lv q.val m) ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  obtain ⟨hpieces, -, hadded⟩ := hlv
  have hkb : (lv.pieces.val[q.val]!).val < p.sum_width.val :=
    hpieces _ (get_mem _ _ (by omega))
  unfold charge_row_loop5
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × LevelSpec × Std.Usize) => p.node_owner.length - st.2.2.val)
    (fun st => st.2.1 = lv ∧ st.2.2.val ≤ p.node_owner.length ∧
      RedOk st.1.val p.node_owner.length (fun m => Rs m +
        if m < st.2.2.val then pieceChg p lv n sc.val q.val m else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ∨ (m < st.2.2.val ∧ n.val ≠ 0 ∧ PieceBad p lv q.val m))
  · rintro ⟨r1, lv1, i⟩ ⟨hlv1, hi, hr1, hinf⟩
    dsimp only at hlv1 hi hr1 hinf ⊢
    subst lv1
    unfold charge_row_loop5.body
    by_cases hil : i.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hie : i.val = p.node_owner.length := by omega
      refine ⟨redOk_congr (fun m hm => by rw [hie]; simp only [hm, ↓reduceIte]) hr1,
        fun m hm h => ?_⟩
      rcases hinf m hm h with h1 | ⟨-, h1⟩
      · exact Or.inl h1
      · exact Or.inr h1
    rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
    step with alloc.vec.Vec.index_usize_spec as ⟨k, hk⟩
    have hkv : lv.pieces.val[q.val]! = k := by rw [getElem!_pos _ _ (by omega), hk]
    rw [hkv] at hkb
    step with sum_of_spec p c hl i k hil hkb as ⟨fl, hfl⟩
    apply WP.spec_bind (charge_at r1 i n fl sc _ _ hil hsc hr1)
    rintro r2 ⟨hr2, hinf2⟩
    apply WP.spec_bind (Pₘ := fun (st : Slice Reduced × Option Std.Usize) => st.2 = lv.added ∧
      RedOk st.1.val p.node_owner.length (fun m => Rs m +
        if m < i.val + 1 then pieceChg p lv n sc.val q.val m else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ∨
          (m < i.val + 1 ∧ n.val ≠ 0 ∧ PieceBad p lv q.val m))
    · have hstep : ∀ m, (if m < i.val then pieceChg p lv n sc.val q.val m else 0) +
          (if m = i.val then pieceChg p lv n sc.val q.val m else 0) =
          if m < i.val + 1 then pieceChg p lv n sc.val q.val m else 0 := fun m => by
        by_cases hmi : m = i.val
        · subst hmi; simp
        · have h : m < i.val + 1 ↔ m < i.val := by omega
          simp [h, hmi]
      have hbad1 : ∀ m < p.node_owner.length, (r2.val[m]!).infinite = true →
          (red.val[m]!).infinite = true ∨ (m < i.val + 1 ∧ n.val ≠ 0 ∧ PieceBad p lv q.val m) := by
        intro m hm h
        rcases hinf2 m hm h with h1 | ⟨rfl, hn, hfin⟩
        · rcases hinf m hm h1 with h2 | ⟨h2, h3, h4⟩
          · exact Or.inl h2
          · exact Or.inr ⟨by omega, h3, h4⟩
        · refine Or.inr ⟨by omega, hn, Or.inl ?_⟩
          rw [hkv, ← hfl]; exact hfin
      cases hadd : lv.added with
      | none =>
        rw [WP.spec_ok]
        refine ⟨rfl, redOk_congr (fun m _ => ?_) hr2, hbad1⟩
        rw [add_assoc, ← hstep m]
        by_cases hmi : m = i.val
        · subst hmi
          simp [pieceChg, addedChg, hadd, hkv, hfl]
        · simp [hmi]
      | some a =>
        dsimp only
        step with sum_of_spec p c hl i a hil (hadded a hadd) as ⟨fl1, hfl1⟩
        apply WP.spec_bind (charge_at r2 i n fl1 sc _ _ hil hsc hr2)
        rintro r3 ⟨hr3, hinf3⟩
        rw [WP.spec_ok]
        refine ⟨rfl, redOk_congr (fun m _ => ?_) hr3, fun m hm h => ?_⟩
        · rw [add_assoc, add_assoc, ← hstep m]
          by_cases hmi : m = i.val
          · subst hmi
            simp [pieceChg, addedChg, hadd, hkv, hfl, hfl1]
          · simp [hmi]
        · rcases hinf3 m hm h with h1 | ⟨rfl, hn, hfin⟩
          · exact hbad1 m hm h1
          · refine Or.inr ⟨by omega, hn, Or.inr ⟨a, hadd, ?_⟩⟩
            rw [← hfl1]; exact hfin
    · rintro ⟨r3, o⟩ ⟨ho, hr3, hinf3⟩
      dsimp only [uncurry] at ho hr3 hinf3 ⊢
      step as ⟨i1, hi1⟩
      subst ho
      exact ⟨rfl, by omega, by rw [hi1]; exact hr3, by rw [hi1]; exact hinf3, by omega⟩
  · exact ⟨rfl, by simp, redOk_congr (fun m _ => by simp) hr, fun _ _ h => Or.inl h⟩

/-- `charge_row_loop6`: `PinPeak` charges each node its added sum `s`. -/
theorem charge_row_loop6_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (n : Std.U64)
    (sc : Std.Usize) (a : Std.Usize) (ha : a.val < p.sum_width.val) (red : Slice Reduced)
    (Rs : ℕ → ℤ) (hsc : sc.val + 64 ≤ Usize.max) (hr : RedOk red.val p.node_owner.length Rs) :
    charge_row_loop6 p.num_classes p.node_owner p.child_indptr p.child_classes p.roots
      p.cut_indptr p.cut_nodes p.sum_width p.sums p.max_width p.maxes n sc red
      (alloc.vec.Vec.len p.node_owner) a 0#usize ⦃ r =>
      RedOk r.val p.node_owner.length (fun m => Rs m + chg n (sumE p m a.val) sc.val) ∧
      ∀ m < p.node_owner.length, (r.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ∨ (n.val ≠ 0 ∧ (sumE p m a.val).isFinite = false) ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  unfold charge_row_loop6
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × Std.Usize) => p.node_owner.length - st.2.val)
    (fun st => st.2.val ≤ p.node_owner.length ∧
      RedOk st.1.val p.node_owner.length (fun m => Rs m +
        if m < st.2.val then chg n (sumE p m a.val) sc.val else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ∨
          (m < st.2.val ∧ n.val ≠ 0 ∧ (sumE p m a.val).isFinite = false))
  · rintro ⟨r1, i⟩ ⟨hi, hr1, hinf⟩
    dsimp only at hi hr1 hinf ⊢
    unfold charge_row_loop6.body
    by_cases hil : i.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hie : i.val = p.node_owner.length := by omega
      refine ⟨redOk_congr (fun m hm => by rw [hie]; simp only [hm, ↓reduceIte]) hr1,
        fun m hm h => ?_⟩
      rcases hinf m hm h with h1 | ⟨-, h1⟩
      · exact Or.inl h1
      · exact Or.inr h1
    rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
    step with sum_of_spec p c hl i a hil ha as ⟨fl, hfl⟩
    apply WP.spec_bind (charge_at r1 i n fl sc _ _ hil hsc hr1)
    rintro r2 ⟨hr2, hinf2⟩
    step as ⟨i1, hi1⟩
    refine ⟨by omega, redOk_congr (fun m _ => ?_) hr2, fun m hm h => ?_, by omega⟩
    · rw [hi1, add_assoc]
      by_cases hmi : m = i.val
      · subst hmi; simp [hfl]
      · have h : m < i.val + 1 ↔ m < i.val := by omega
        simp [h, hmi]
    · rcases hinf2 m hm h with h1 | ⟨rfl, hn, hfin⟩
      · rcases hinf m hm h1 with h2 | ⟨h2, h3, h4⟩
        · exact Or.inl h2
        · exact Or.inr ⟨by omega, h3, h4⟩
      · exact Or.inr ⟨by omega, hn, by rw [← hfl]; exact hfin⟩
  · exact ⟨by simp, redOk_congr (fun m _ => by simp) hr, fun _ _ h => Or.inl h⟩

/-- `sub_pin(p, obj, c, pins, j, n, sc, acc)`: subtracts `n` times the choice's level `j`, at its
top component. -/
theorem sub_pin_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (pins : Slice LevelAt)
    (j : Std.Usize) (n : Std.U64) (sc : Std.Usize) (acc : rime_facts.exact.ExactSum) (L : ℤ)
    (hl : Laid p c) (hc : Feasible p c) (hjL : j.val < obj.levels.length)
    (hlv : LevelLaid p (obj.levels.val[j.val]!)) (hjp : j.val < pins.length)
    (hla : LevelAtOk p (obj.levels.val[j.val]!) c 0 pins.val[j.val]!)
    (hex : LevelExact pins.val[j.val]!
      (fun q => compCnt p (obj.levels.val[j.val]!) c (some q) * 2 ^ 0)
      (compCnt p (obj.levels.val[j.val]!) c none * 2 ^ 0))
    (hsc : sc.val + 64 ≤ Usize.max) (hacc : Holds acc L) :
    sub_pin p obj c pins j n sc acc ⦃ r => ∃ W, CompIn (obj.levels.val[j.val]!) W ∧
      (∀ j', CompIn (obj.levels.val[j.val]!) j' →
        compCnt p (obj.levels.val[j.val]!) c j' ≤ compCnt p (obj.levels.val[j.val]!) c W) ∧
      Holds r (L - n.val * compCnt p (obj.levels.val[j.val]!) c W * 2 ^ sc.val) ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hpl : pins.length = pins.val.length := rfl
  unfold sub_pin
  step with Slice.index_usize_spec as ⟨la, hla'⟩
  have hlav : pins.val[j.val]! = la := by rw [getElem!_pos _ _ (by omega), hla']
  rw [hlav] at hla hex
  step with top_component_spec la _ _ hex as ⟨w, hw1, hw2, hw3⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  rw [hlv'] at hlv hla hw2 hw3 ⊢
  have hwin : CompIn lv (compIdx w) := by
    cases w with
    | Piece q => have := hw1 q rfl; rw [hla.1] at this; exact this
    | Rest => trivial
  apply WP.spec_mono (add_component_spec p lv c w n sc true acc L hl hc hlv hwin hsc hacc)
  rintro r ⟨hr, -⟩
  refine ⟨compIdx w, hwin, fun j' hj' => ?_, holds_congr (fun _ => by simp; ring) hr⟩
  have hcv : compVal (fun q => compCnt p lv c (some q) * 2 ^ 0) (compCnt p lv c none * 2 ^ 0) w =
      compCnt p lv c (compIdx w) := by
    cases w <;> simp [compVal, compIdx]
  rw [← hcv]
  cases j' with
  | some q' =>
    have := hw2 q' (by rw [hla.1]; exact hj')
    simpa using this
  | none => simpa using hw3


/-! ## A row's dual, charged: what it subtracts from every choice that may meet it -/

/-- `1` where `x` takes node `m`. -/
def tkZ (p : ChoiceProblem) (x : Choice) (m : ℕ) : ℤ := if Taken p x m then 1 else 0

/-- `D` summed over the first `N` nodes `x` takes. -/
def takenSum (p : ChoiceProblem) (x : Choice) (N : ℕ) (D : ℕ → ℤ) : ℤ :=
  ∑ m ∈ Finset.range N, tkZ p x m * D m

/-- A rooted feasible choice no dearer than the choice before level `l`. -/
def Good (p : ChoiceProblem) (obj : Objective) (c : Choice) (l : ℕ) (x : Choice) : Prop :=
  Feasible p x ∧ Pinned p obj c x l

theorem takenSum_add (p : ChoiceProblem) (x : Choice) (N : ℕ) (D E : ℕ → ℤ) :
    takenSum p x N (fun m => D m + E m) = takenSum p x N D + takenSum p x N E := by
  unfold takenSum
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem takenSum_congr {p : ChoiceProblem} {x : Choice} {N : ℕ} {D E : ℕ → ℤ}
    (h : ∀ m < N, Taken p x m → D m = E m) : takenSum p x N D = takenSum p x N E := by
  unfold takenSum
  refine Finset.sum_congr rfl fun m hm => ?_
  unfold tkZ
  split_ifs with ht
  · rw [h m (Finset.mem_range.mp hm) ht]
  · simp

theorem takenSum_ite (p : ChoiceProblem) (x : Choice) (N : ℕ) (P : ℕ → Prop) [DecidablePred P]
    (K : ℤ) : takenSum p x N (fun m => if P m then K else 0) =
      ((Finset.range N).filter fun m => Taken p x m ∧ P m).card * K := by
  unfold takenSum tkZ
  rw [Finset.card_eq_sum_ones, Nat.cast_sum, Finset.sum_mul, Finset.sum_filter]
  refine Finset.sum_congr rfl fun m _ => ?_
  by_cases ht : Taken p x m <;> by_cases hP : P m <;> simp [ht, hP]

theorem class_card_le_one {p : ChoiceProblem} {x : Choice} (N k : ℕ) :
    ((Finset.range N).filter fun m => Taken p x m ∧ (p.node_owner.val[m]!).val = k).card ≤ 1 := by
  refine Finset.card_le_one.mpr fun a ha b hb => ?_
  simp only [Finset.mem_filter] at ha hb
  exact taken_unique ha.2.1 hb.2.1 (by rw [ha.2.2, hb.2.2])

theorem class_card_pos {p : ChoiceProblem} {x : Choice} {k : ℕ}
    (h : ∃ m < p.node_owner.length, (p.node_owner.val[m]!).val = k ∧ Taken p x m) :
    1 ≤ ((Finset.range p.node_owner.length).filter
      fun m => Taken p x m ∧ (p.node_owner.val[m]!).val = k).card := by
  obtain ⟨m, hm, hmo, hmt⟩ := h
  exact Finset.card_pos.mpr ⟨m, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hm, hmt, hmo⟩⟩

/-- A span's occurrences, summed over the nodes `x` takes: its entries `x` takes. -/
theorem takenSum_occ (p : ChoiceProblem) (x : Choice) (xs : List Std.Usize) (lo hi : ℕ) (K : ℤ)
    (hb : ∀ t ∈ Finset.Ico lo hi, (xs[t]!).val < p.node_owner.length) :
    takenSum p x p.node_owner.length (fun m => occ xs lo hi m * K) =
      K * ∑ t ∈ Finset.Ico lo hi, tkZ p x (xs[t]!).val := by
  unfold takenSum occ
  rw [Finset.mul_sum]
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t ht => ?_
  rw [Finset.sum_eq_single (xs[t]!).val]
  · rw [if_pos' rfl]; ring
  · intro m _ hm
    rw [if_neg' (fun h => hm h.symm)]; ring
  · intro hn
    exact absurd (Finset.mem_range.mpr (hb t ht)) hn

/-- A span one of whose entries `x` does not take: `x` takes fewer than all. -/
theorem span_le {p : ChoiceProblem} {x : Choice} {xs : List Std.Usize} {lo hi : ℕ}
    (h : ∃ t ∈ Finset.Ico lo hi, ¬ Taken p x (xs[t]!).val) :
    ∑ t ∈ Finset.Ico lo hi, tkZ p x (xs[t]!).val ≤ (hi - lo : ℕ) - 1 := by
  obtain ⟨t0, ht0, hnt⟩ := h
  rw [← Finset.add_sum_erase _ _ ht0]
  have h0 : tkZ p x (xs[t0]!).val = 0 := by unfold tkZ; rw [if_neg' hnt]
  have hle : ∑ t ∈ (Finset.Ico lo hi).erase t0, tkZ p x (xs[t]!).val ≤
      ((Finset.Ico lo hi).erase t0).card := by
    rw [Finset.card_eq_sum_ones, Nat.cast_sum]
    exact Finset.sum_le_sum fun t _ => by unfold tkZ; split_ifs <;> simp
  rw [Finset.card_erase_of_mem ht0, Nat.card_Ico] at hle
  rw [h0, zero_add]
  have : 1 ≤ hi - lo := by
    have := Finset.mem_Ico.mp ht0; omega
  push_cast [Nat.cast_sub this] at hle ⊢
  linarith

/-- A pinned choice's values at a finite earlier level, at the nodes it takes, are finite. -/
theorem taken_fin_of_pin {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hc : Feasible p c)
    (hl : Laid p c) (hx : Feasible p x) (hlv : LevelLaid p lv)
    (hcf : ∀ j, CompIn lv j → CompFin p lv c j) (hpin : levelVal p x lv ≤ levelVal p c lv)
    {m : ℕ} (hm : m < p.node_owner.length) (ht : Taken p x m) :
    (∀ q ∈ lv.pieces.val, (sumE p m q.val).isFinite = true) ∧
    (∀ a, lv.added = some a → (sumE p m a.val).isFinite = true) ∧
    (∀ k, lv.peak = some k → (maxE p m k.val).isFinite = true) := by
  rw [levelVal_fin hc hl hlv hcf] at hpin
  obtain ⟨-, hpq, hpk, had⟩ := levelQ_of_le hpin
  obtain ⟨-, -, -, -, -, -, -, -, -, hsl, hsrows, hml, hmrows⟩ := hl
  have hssl : p.sums.length = p.sums.val.length := rfl
  have hmsl : p.maxes.length = p.maxes.val.length := rfl
  have hsrow : (p.sums.val[m]!).length = p.sum_width.val := hsrows _ (get_mem _ _ (by omega))
  have hmrow : (p.maxes.val[m]!).length = p.max_width.val := hmrows _ (get_mem _ _ (by omega))
  have hsfin : ∀ k, k < p.sum_width.val → (sumE p m k).isInf = false →
      (sumE p m k).isFinite = true := fun k hk hi =>
    (Rime.Facts.finite_iff _).mpr ⟨(sum_entry_facts hx ht (by rw [hsrow]; exact hk)).1, hi⟩
  refine ⟨fun q hq => hsfin _ (hlv.1 q hq) (hpq q hq m hm ht),
    fun a ha => hsfin _ (hlv.2.2 a ha) (had a ha m hm ht), fun k hk => ?_⟩
  have hkb := hlv.2.1 k hk
  exact (Rime.Facts.finite_iff _).mpr ⟨(max_entry_facts hx ht (by rw [hmrow]; exact hkb)).1,
    hpk k hk m ((mem_chosenNodes hx m).mpr ht)⟩

/-- A pinned choice's component `j` (with `E` beside it, at most the peak's part) is at most the
choice's top component `W`. -/
theorem pin_le {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hc : Feasible p c)
    (hl : Laid p c) (hlv : LevelLaid p lv) (hcf : ∀ j, CompIn lv j → CompFin p lv c j)
    (hpin : levelVal p x lv ≤ levelVal p c lv) (j : Option ℕ) (hj : CompIn lv j) (E : ℤ)
    (hE : (E : ℚ) ≤ 2 ^ 1074 * match j with
      | some _ => 0
      | none => match lv.peak with | some k => peakQ p x k.val | none => 0)
    (W : Option ℕ) (hW : ∀ j', CompIn lv j' → compCnt p lv c j' ≤ compCnt p lv c W) :
    E + ∑ m ∈ Finset.range p.node_owner.length, tkZ p x m * nodeCnt p lv j m ≤
      compCnt p lv c W := by
  rw [levelVal_fin hc hl hlv hcf] at hpin
  obtain ⟨hle, -, -, -⟩ := levelQ_of_le hpin
  obtain ⟨j', hj', hcj⟩ := levelQ_comp p c lv
  have h1 : (compCnt p lv c j' : ℚ) = 2 ^ 1074 * levelQ p c lv := by
    rw [compCnt_q hc hl hlv j' (fun _ k hk => (hcf none trivial).2 k rfl hk), hcj]
  have h3 := compQ_le_levelQ p x lv j hj
  rw [compQ_eq] at h3
  have hsum : ((∑ m ∈ Finset.range p.node_owner.length, tkZ p x m * nodeCnt p lv j m : ℤ) : ℚ) =
      2 ^ 1074 * ∑ m ∈ Finset.range p.node_owner.length, tk p x m * nodeQ p lv j m := by
    push_cast
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    unfold tkZ tk
    split_ifs <;> simp [nodeCnt_q]
  have hW' : (compCnt p lv c j' : ℚ) ≤ compCnt p lv c W := by exact_mod_cast hW j' hj'
  suffices h : (E : ℚ) + ((∑ m ∈ Finset.range p.node_owner.length,
      tkZ p x m * nodeCnt p lv j m : ℤ) : ℚ) ≤ compCnt p lv c W by exact_mod_cast h
  rw [hsum]
  have hpow : (0 : ℚ) < 2 ^ 1074 := by positivity
  generalize (2 : ℚ) ^ 1074 = K at h1 hE hpow
  have hKle := mul_le_mul_of_nonneg_left hle hpow.le
  have hK3 := mul_le_mul_of_nonneg_left h3 hpow.le
  cases j with
  | some q =>
    simp only [add_zero] at hE hK3
    linarith
  | none =>
    simp only at hE hK3
    linarith


theorem count_neg_one' : count negOneF = - count oneF := by rw [count_one, count_neg_one]

theorem count_one_pos : 0 < count oneF := by rw [count_one]; positivity

theorem chg_one (n : Std.U64) (sc : ℕ) : chg n oneF sc = n.val * count oneF * 2 ^ sc := by
  unfold chg; rw [if_pos' one_finite]

theorem chg_neg_one (n : Std.U64) (sc : ℕ) : chg n negOneF sc = -(n.val * count oneF * 2 ^ sc) := by
  unfold chg; rw [if_pos' neg_one_finite, count_neg_one']; ring

theorem chg_fin {n : Std.U64} {v : F64} (sc : ℕ) (h : v.isFinite = true) :
    chg n v sc = n.val * count v * 2 ^ sc := by
  unfold chg; rw [if_pos' h]

/-- What charging a row's dual leaves: each node's cost and the right-hand side moved by `D` and
`T`, a node newly infinite only where no choice that may meet the row takes it, and `D` over a
choice's nodes, with `T`, at most zero for each such choice. -/
def RowCharged (p : ChoiceProblem) (obj : Objective) (c : Choice) (l N : ℕ) (red0 : List Reduced)
    (Rs : ℕ → ℤ) (L : ℤ) (red : List Reduced) (rhs : rime_facts.exact.ExactSum) : Prop :=
  ∃ D : ℕ → ℤ, ∃ T : ℤ, RedOk red N (fun m => Rs m + D m) ∧ Holds rhs (L + T) ∧
    (∀ m < N, (red[m]!).infinite = true →
      (red0[m]!).infinite = true ∨ ∀ x, Good p obj c l x → ¬ Taken p x m) ∧
    ∀ x, Good p obj c l x → takenSum p x N D + T ≤ 0

/-- A pin at a finite earlier level: the choice's components there finite, the top one its. -/
theorem pin_facts {p : ChoiceProblem} {obj : Objective} {c : Choice} {pins : List LevelAt}
    (hpins : PinsOk p obj c pins) {j : ℕ} (hj : j < obj.levels.length)
    (hex : LevelExact pins[j]!
      (fun q => compCnt p (obj.levels.val[j]!) c (some q) * 2 ^ 0)
      (compCnt p (obj.levels.val[j]!) c none * 2 ^ 0)) :
    LevelAtOk p (obj.levels.val[j]!) c 0 pins[j]! ∧
      ∀ j', CompIn (obj.levels.val[j]!) j' → CompFin p (obj.levels.val[j]!) c j' :=
  ⟨hpins.2 j (by rw [hpins.1]; exact hj),
    compFin_of_exact (hpins.2 j (by rw [hpins.1]; exact hj)) hex⟩

theorem point_card_le (p : ChoiceProblem) (x : Choice) (N a : ℕ) :
    ((Finset.range N).filter fun m => Taken p x m ∧ m = a).card ≤ 1 :=
  Finset.card_le_one.mpr fun b hb b' hb' => by
    simp only [Finset.mem_filter] at hb hb'
    rw [hb.2.2, hb'.2.2]

theorem point_card_zero {p : ChoiceProblem} {x : Choice} (N : ℕ) {a : ℕ} (h : ¬ Taken p x a) :
    ((Finset.range N).filter fun m => Taken p x m ∧ m = a).card = 0 :=
  Finset.card_eq_zero.mpr (Finset.filter_eq_empty_iff.mpr fun _ _ hm => h (hm.2 ▸ hm.1))

/-- The point `a` charged `chg`, over the nodes `x` takes: `chg` where `x` takes `a`. -/
theorem takenSum_point (p : ChoiceProblem) (x : Choice) {N a : ℕ} (ha : a < N) (v : ℤ) :
    takenSum p x N (fun m => if m = a then v else 0) = tkZ p x a * v := by
  unfold takenSum
  rw [Finset.sum_eq_single a]
  · beta_reduce; rw [if_pos' rfl]
  · intro m _ hm; beta_reduce; rw [if_neg' hm, mul_zero]
  · intro hn; exact absurd (Finset.mem_range.mpr ha) hn

/-- A `PinPeak(j, a)` row's charge, over a pinned choice's nodes, at most the choice's level. -/
theorem peak_valid {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hc : Feasible p c)
    (hl : Laid p c) (hx : Feasible p x) (hlv : LevelLaid p lv)
    (hcf : ∀ j, CompIn lv j → CompFin p lv c j) (hpin : levelVal p x lv ≤ levelVal p c lv)
    {k : Std.Usize} (hk : lv.peak = some k) {a : ℕ} (ha : a < p.node_owner.length)
    (n : Std.U64) (sc : ℕ) (W : Option ℕ)
    (hW : ∀ j', CompIn lv j' → compCnt p lv c j' ≤ compCnt p lv c W) :
    takenSum p x p.node_owner.length (fun m =>
      (if m = a then chg n (maxE p a k.val) sc else 0) + addedChg p lv n sc m) +
      -(n.val * compCnt p lv c W * 2 ^ sc) ≤ 0 := by
  have hfin := fun m hm ht => taken_fin_of_pin hc hl hx hlv hcf hpin (m := m) hm ht
  have hE : ((tkZ p x a * count (maxE p a k.val) : ℤ) : ℚ) ≤ 2 ^ 1074 * match (none : Option ℕ) with
      | some _ => 0
      | none => match lv.peak with | some k => peakQ p x k.val | none => 0 := by
    simp only [hk]
    unfold tkZ
    split_ifs with ht
    · rw [one_mul, count_q]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      rw [peakQ_eq]
      exact (le_foldl_max _ _).2 _ (List.mem_map_of_mem ((mem_chosenNodes hx a).mpr ht))
    · simpa using mul_nonneg (by positivity : (0 : ℚ) ≤ 2 ^ 1074) (peakQ_nonneg p x k.val)
  have hle := pin_le hc hl hlv hcf hpin none trivial _ hE W hW
  rw [takenSum_add, takenSum_point p x ha]
  have hpt : tkZ p x a * chg n (maxE p a k.val) sc =
      n.val * 2 ^ sc * (tkZ p x a * count (maxE p a k.val)) := by
    unfold tkZ
    split_ifs with ht
    · rw [chg_fin sc ((hfin a ha ht).2.2 k hk)]; ring
    · ring
  have had : takenSum p x p.node_owner.length (addedChg p lv n sc) =
      n.val * 2 ^ sc * ∑ m ∈ Finset.range p.node_owner.length, tkZ p x m * nodeCnt p lv none m := by
    rw [Finset.mul_sum]
    unfold takenSum
    refine Finset.sum_congr rfl fun m hm => ?_
    unfold tkZ
    split_ifs with ht
    · rw [nodeCnt_none]
      unfold addedChg addedCnt
      cases hadd : lv.added with
      | none => simp
      | some s =>
        dsimp only
        rw [chg_fin sc ((hfin m (Finset.mem_range.mp hm) ht).2.1 s hadd)]
        ring
    · ring
  rw [hpt, had]
  have hnn : (0 : ℤ) ≤ n.val * 2 ^ sc := by positivity
  have := mul_le_mul_of_nonneg_left hle hnn
  linarith

/-- A `PinPiece(j, q)` row's charge, over a pinned choice's nodes, at most the choice's level. -/
theorem piece_valid {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hc : Feasible p c)
    (hl : Laid p c) (hx : Feasible p x) (hlv : LevelLaid p lv)
    (hcf : ∀ j, CompIn lv j → CompFin p lv c j) (hpin : levelVal p x lv ≤ levelVal p c lv)
    {q : ℕ} (hq : q < lv.pieces.length) (n : Std.U64) (sc : ℕ) (W : Option ℕ)
    (hW : ∀ j', CompIn lv j' → compCnt p lv c j' ≤ compCnt p lv c W) :
    takenSum p x p.node_owner.length (pieceChg p lv n sc q) +
      -(n.val * compCnt p lv c W * 2 ^ sc) ≤ 0 := by
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  have hfin := fun m hm ht => taken_fin_of_pin hc hl hx hlv hcf hpin (m := m) hm ht
  have hle := pin_le hc hl hlv hcf hpin (some q) hq 0 (by simp) W hW
  have hs : takenSum p x p.node_owner.length (pieceChg p lv n sc q) =
      n.val * 2 ^ sc * ∑ m ∈ Finset.range p.node_owner.length,
        tkZ p x m * nodeCnt p lv (some q) m := by
    rw [Finset.mul_sum]
    unfold takenSum
    refine Finset.sum_congr rfl fun m hm => ?_
    unfold tkZ
    split_ifs with ht
    · obtain ⟨hfp, hfa, -⟩ := hfin m (Finset.mem_range.mp hm) ht
      rw [nodeCnt_some]
      unfold pieceChg addedChg addedCnt
      rw [chg_fin sc (hfp _ (get_mem _ _ (by omega)))]
      cases hadd : lv.added with
      | none => simp; ring
      | some s =>
        dsimp only
        rw [chg_fin sc (hfa s hadd)]
        ring
    · ring
  rw [hs]
  have hnn : (0 : ℤ) ≤ n.val * 2 ^ sc := by positivity
  have := mul_le_mul_of_nonneg_left (show ∑ m ∈ Finset.range p.node_owner.length,
    tkZ p x m * nodeCnt p lv (some q) m ≤ compCnt p lv c W by linarith) hnn
  linarith

/-- A span with an entry `x` does not take, charged as a row (`Cut`, `Cycle`). -/
theorem span_valid {p : ChoiceProblem} {x : Choice} {xs : List Std.Usize} {lo hi : ℕ}
    (hb : ∀ t ∈ Finset.Ico lo hi, (xs[t]!).val < p.node_owner.length)
    (h : ∃ t ∈ Finset.Ico lo hi, ¬ Taken p x (xs[t]!).val) (n : Std.U64) (sc : ℕ) :
    takenSum p x p.node_owner.length (fun m => occ xs lo hi m * chg n oneF sc) +
      (n.val * count oneF * 2 ^ sc + (hi - lo : ℕ) * (n.val * count negOneF * 2 ^ sc)) ≤ 0 := by
  rw [takenSum_occ p x xs lo hi _ hb, chg_one, count_neg_one']
  have hsum := span_le h
  have hK : 0 ≤ (n.val : ℤ) * count oneF * 2 ^ sc :=
    mul_nonneg (mul_nonneg (by positivity) count_one_pos.le) (by positivity)
  have := mul_le_mul_of_nonneg_left hsum hK
  have hlo : 1 ≤ hi - lo := by
    obtain ⟨t, ht, -⟩ := h
    have := Finset.mem_Ico.mp ht; omega
  nlinarith

/-- `charge_row(…, r, n, sc, red, rhs)`: where it accepts the row, its dual is charged as a row
every rooted feasible choice no dearer than the choice before level `l` meets. -/
theorem charge_row_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (cert : BranchCert)
    (pins : Slice LevelAt) (l : Std.Usize) (r : Row) (n : Std.U64) (sc : Std.Usize)
    (red : Slice Reduced) (rhs : rime_facts.exact.ExactSum) (Rs : ℕ → ℤ) (L : ℤ)
    (hl : Laid p c) (hc : Feasible p c) (ho : ObjLaid p obj) (hpins : PinsOk p obj c pins.val)
    (hcy : CyclesOk p cert) (hlL : l.val ≤ obj.levels.length) (hsc : sc.val + 64 ≤ Usize.max)
    (hr : RedOk red.val p.node_owner.length Rs) (hh : Holds rhs L) :
    charge_row p obj c cert pins l r n sc red rhs ⦃ st => st.1 = true →
      RowCharged p obj c l.val p.node_owner.length red.val Rs L st.2.1.val st.2.2 ⦄ := by
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hpl : pins.length = pins.val.length := rfl
  have hK : ∀ s : ℕ, 0 ≤ (n.val : ℤ) * count oneF * 2 ^ s := fun s =>
    mul_nonneg (mul_nonneg (by positivity) count_one_pos.le) (by positivity)
  have hl' := hl
  obtain ⟨-, -, -, -, -, -, -, hqsp, hcuts, -⟩ := hl'
  unfold charge_row
  cases r with
  | AtMostOne k =>
    dsimp only
    apply WP.spec_bind (charge_row_loop0_spec p n sc k red Rs hsc hr)
    rintro red1 ⟨hr1, hinf1⟩
    apply WP.spec_bind (Rime.Facts.exact_add_times_holds rhs n negOneF sc L hh hsc)
    rintro rhs1 ⟨hh1, -⟩
    rw [WP.spec_ok]
    intro _
    refine ⟨_, _, hr1, hh1, fun m hm h => Or.inl (hinf1 m hm h), fun x _ => ?_⟩
    rw [takenSum_ite, chg_one, count_neg_one']
    have hc1 : ((((Finset.range p.node_owner.length).filter fun m =>
        Taken p x m ∧ (p.node_owner.val[m]!).val = k.val).card : ℕ) : ℤ) ≤ 1 := by
      exact_mod_cast class_card_le_one _ k.val
    have := mul_le_mul_of_nonneg_right hc1 (hK sc.val)
    linarith
  | Root ri =>
    dsimp only
    by_cases hri : ri.val < p.roots.length
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by
      have := (UScalar.le_equiv _ _).mp h; rw [alloc.vec.Vec.len_val] at this; omega)]
    apply WP.spec_bind (charge_row_loop1_spec p n sc ri red Rs hsc hri hr)
    rintro red1 ⟨hr1, hinf1⟩
    apply WP.spec_bind (Rime.Facts.exact_add_times_holds rhs n oneF sc L hh hsc)
    rintro rhs1 ⟨hh1, -⟩
    rw [WP.spec_ok]
    intro _
    refine ⟨_, _, hr1, hh1, fun m hm h => Or.inl (hinf1 m hm h), fun x ⟨hx, _⟩ => ?_⟩
    rw [takenSum_ite, chg_neg_one]
    have hrl : p.roots.length = p.roots.val.length := rfl
    have hmem : p.roots.val[ri.val]! ∈ p.roots.val := get_mem _ _ (by omega)
    have hc1 : (1 : ℤ) ≤ (((Finset.range p.node_owner.length).filter fun m =>
        Taken p x m ∧ (p.node_owner.val[m]!).val = (p.roots.val[ri.val]!).val).card : ℕ) := by
      exact_mod_cast class_card_pos (root_taken hx hmem)
    have := mul_le_mul_of_nonneg_right hc1 (hK sc.val)
    linarith
  | Closure a d =>
    dsimp only
    by_cases ha : a.val < p.node_owner.length
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by
      have := (UScalar.le_equiv _ _).mp h; rw [alloc.vec.Vec.len_val] at this; omega)]
    by_cases hd : d.val < p.num_classes.val
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
    step with reads_spec p c hl a d ha as ⟨b, hb⟩
    by_cases hbt : b = true
    swap
    · rw [if_neg' hbt, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hbt]
    apply WP.spec_bind (charge_at red a n oneF sc _ Rs ha hsc hr)
    rintro red1 ⟨hr1, hinf1⟩
    apply WP.spec_bind (charge_row_loop2_spec p n sc d red1 _ hsc hr1)
    rintro red2 ⟨hr2, hinf2⟩
    rw [WP.spec_ok]
    intro _
    refine ⟨fun m => (if m = a.val then chg n oneF sc.val else 0) +
      (if (p.node_owner.val[m]!).val = d.val then chg n negOneF sc.val else 0), 0,
      redOk_congr (fun m _ => by beta_reduce; ring) hr2,
      holds_congr (fun _ => (add_zero L).symm) hh, fun m hm h => ?_, fun x ⟨hx, _⟩ => ?_⟩
    · rcases hinf1 m hm (hinf2 m hm h) with h1 | ⟨-, -, h1⟩
      · exact Or.inl h1
      · rw [one_finite] at h1; exact absurd h1 (by decide)
    · rw [takenSum_add, takenSum_ite, takenSum_ite, chg_one, chg_neg_one]
      have hcard : ((((Finset.range p.node_owner.length).filter fun m =>
          Taken p x m ∧ m = a.val).card : ℕ) : ℤ) ≤
          (((Finset.range p.node_owner.length).filter fun m =>
            Taken p x m ∧ (p.node_owner.val[m]!).val = d.val).card : ℕ) := by
        by_cases hta : Taken p x a.val
        · have h1 := point_card_le p x p.node_owner.length a.val
          have h2 := class_card_pos (closure_taken hx hta (hb.mp hbt))
          exact_mod_cast le_trans h1 h2
        · rw [point_card_zero _ hta]; simp
      have := mul_le_mul_of_nonneg_right hcard (hK sc.val)
      linarith
  | Cut q =>
    dsimp only
    step with has_span_spec as ⟨b, hb⟩
    by_cases hbt : b = true
    swap
    · rw [if_neg' hbt, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hbt]
    have hq : q.val + 1 < p.cut_indptr.length := by
      have := hb.mp hbt; rwa [deref_length] at this
    have hipl : p.cut_indptr.length = p.cut_indptr.val.length := rfl
    have hcnl : p.cut_nodes.length = p.cut_nodes.val.length := rfl
    apply WP.spec_bind (Rime.Facts.exact_add_times_holds rhs n oneF sc L hh hsc)
    rintro rhs1 ⟨hh1, -⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨j0, hj0⟩
    have hj0v : j0 = p.cut_indptr.val[q.val]! := by rw [getElem!_pos _ _ (by omega), hj0]
    rw [hj0v]
    apply WP.spec_bind (charge_row_loop3_spec p c hl n sc q red rhs1 Rs _ hsc hq hr hh1)
    rintro ⟨red1, rhs2⟩ ⟨hr1, hh2, hinf1⟩
    dsimp only [uncurry]
    rw [WP.spec_ok]
    intro _
    refine ⟨_, n.val * count oneF * 2 ^ sc.val + ((p.cut_indptr.val[q.val + 1]!).val -
      (p.cut_indptr.val[q.val]!).val : ℕ) * (n.val * count negOneF * 2 ^ sc.val), hr1,
      holds_congr (fun _ => by ring) hh2, fun m hm h => Or.inl (hinf1 m hm h),
      fun x ⟨hx, _⟩ => ?_⟩
    have hcv : (vdims p.cut_indptr).length = p.cut_indptr.length := by simp [vdims]
    have hhi : (p.cut_indptr.val[q.val + 1]!).val ≤ p.cut_nodes.length := by
      rw [vdims_get p.cut_indptr (q.val + 1) (by omega)]
      exact spans_le_last hqsp _ (by omega)
    apply span_valid (fun t ht => hcuts _ (get_mem _ _ (by
      have := Finset.mem_Ico.mp ht; omega)))
    obtain ⟨m, hm, hmt⟩ := cut_untaken hx hq
    obtain ⟨t, hlo, hhi', -, rfl⟩ := (mem_spanOf_iff _ _ _ _).mp hm
    exact ⟨t, Finset.mem_Ico.mpr ⟨hlo, hhi'⟩, hmt⟩
  | Cycle i =>
    dsimp only
    obtain ⟨hcsp, hcnodes, hcyc⟩ := hcy
    step with has_span_spec as ⟨b, hb⟩
    by_cases hbt : b = true
    swap
    · rw [if_neg' hbt, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_pos' hbt]
    have hi : i.val + 1 < cert.cycle_indptr.length := by
      have := hb.mp hbt; rwa [deref_length] at this
    have hipl : cert.cycle_indptr.length = cert.cycle_indptr.val.length := rfl
    have hcnl : cert.cycle_nodes.length = cert.cycle_nodes.val.length := rfl
    apply WP.spec_bind (Rime.Facts.exact_add_times_holds rhs n oneF sc L hh hsc)
    rintro rhs1 ⟨hh1, -⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨j0, hj0⟩
    have hj0v : j0 = cert.cycle_indptr.val[i.val]! := by rw [getElem!_pos _ _ (by omega), hj0]
    rw [hj0v]
    apply WP.spec_bind (charge_row_loop4_spec p cert ⟨hcsp, hcnodes, hcyc⟩ n sc i red rhs1 Rs _
      hsc hi hr hh1)
    rintro ⟨red1, rhs2⟩ ⟨hr1, hh2, hinf1⟩
    dsimp only [uncurry]
    rw [WP.spec_ok]
    intro _
    refine ⟨_, n.val * count oneF * 2 ^ sc.val + ((cert.cycle_indptr.val[i.val + 1]!).val -
      (cert.cycle_indptr.val[i.val]!).val : ℕ) * (n.val * count negOneF * 2 ^ sc.val), hr1,
      holds_congr (fun _ => by ring) hh2, fun m hm h => Or.inl (hinf1 m hm h),
      fun x ⟨hx, _⟩ => ?_⟩
    have hcv : (vdims cert.cycle_indptr).length = cert.cycle_indptr.length := by simp [vdims]
    have hhi : (cert.cycle_indptr.val[i.val + 1]!).val ≤ cert.cycle_nodes.length := by
      rw [vdims_get cert.cycle_indptr (i.val + 1) (by omega)]
      exact spans_le_last hcsp _ (by omega)
    apply span_valid (fun t ht => hcnodes _ (get_mem _ _ (by
      have := Finset.mem_Ico.mp ht; omega)))
    obtain ⟨hne, hreads⟩ := hcyc i.val hi
    obtain ⟨m, hm, hmt⟩ := cycle_untaken hx (cycleOf cert i.val) hne hreads
    unfold cycleOf at hm
    obtain ⟨m', hm', rfl⟩ := List.mem_map.mp hm
    obtain ⟨t, hlo, hhi', -, rfl⟩ := (mem_spanOf_iff _ _ _ _).mp hm'
    exact ⟨t, Finset.mem_Ico.mpr ⟨hlo, hhi'⟩, hmt⟩
  | PinPiece j q =>
    dsimp only
    by_cases hjl : j.val < l.val
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
    have hjL : j.val < obj.levels.length := by omega
    step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
    have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
    have hlvl := ho j.val hjL
    rw [hlv'] at hlvl
    by_cases hq : q.val < lv.pieces.length
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by
      have := (UScalar.le_equiv _ _).mp h; rw [alloc.vec.Vec.len_val] at this; omega)]
    have hjp : j.val < pins.val.length := by rw [hpins.1]; exact hjL
    step with Slice.index_usize_spec as ⟨la, hla⟩
    have hlav : pins.val[j.val]! = la := by rw [getElem!_pos _ _ (by omega), hla]
    have hlaok : LevelAtOk p lv c 0 la := by
      have := hpins.2 j.val hjp
      rwa [hlav, hlv'] at this
    step with level_infinite_spec la (fun q' => compCnt p lv c (some q') * 2 ^ 0)
      (compCnt p lv c none * 2 ^ 0)
      (fun q' hq' => (hlaok.2.1 q' (by rw [← hlaok.1]; exact hq')).1) hlaok.2.2.1 as ⟨bi, hbi⟩
    by_cases hbit : bi = true
    · rw [if_pos' hbit, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' hbit]
    have hex := hbi (Bool.eq_false_iff.mpr hbit)
    have hcf := compFin_of_exact hlaok hex
    apply WP.spec_bind (charge_row_loop5_spec p c hl n sc q lv hlvl hq red Rs hsc hr)
    rintro red1 ⟨hr1, hinf1⟩
    apply WP.spec_bind (sub_pin_spec p obj c pins j n sc rhs L hl hc hjL
      (by rw [hlv']; exact hlvl) (by omega) (by rw [hlav, hlv']; exact hlaok)
      (by rw [hlav, hlv']; exact hex) hsc hh)
    rintro rhs1 ⟨W, hW, hWtop, hh1⟩
    rw [hlv'] at hW hWtop hh1
    rw [WP.spec_ok]
    intro _
    refine ⟨_, -(n.val * compCnt p lv c W * 2 ^ sc.val), hr1,
      holds_congr (fun _ => by ring) hh1, fun m hm h => ?_, fun x ⟨hx, hpin⟩ => ?_⟩
    · rcases hinf1 m hm h with h1 | ⟨-, hbad⟩
      · exact Or.inl h1
      · refine Or.inr fun x ⟨hx, hpin⟩ ht => ?_
        have hpj := hpin j.val hjl
        rw [hlv'] at hpj
        obtain ⟨hfp, hfa, -⟩ := taken_fin_of_pin hc hl hx hlvl hcf hpj hm ht
        have hpl : lv.pieces.length = lv.pieces.val.length := rfl
        rcases hbad with hb | ⟨a, ha, hb⟩
        · rw [hfp _ (get_mem _ _ (by omega))] at hb; exact absurd hb (by decide)
        · rw [hfa a ha] at hb; exact absurd hb (by decide)
    · have hpj := hpin j.val hjl
      rw [hlv'] at hpj
      exact piece_valid hc hl hx hlvl hcf hpj hq n sc.val W hWtop
  | PinPeak j a =>
    dsimp only
    by_cases hjl : j.val < l.val
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
    have hjL : j.val < obj.levels.length := by omega
    by_cases ha : a.val < p.node_owner.length
    swap
    · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; omega)), WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' (fun h => by
      have := (UScalar.le_equiv _ _).mp h; rw [alloc.vec.Vec.len_val] at this; omega)]
    step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
    have hlv' : obj.levels.val[j.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
    have hlvl := ho j.val hjL
    rw [hlv'] at hlvl
    cases hk : lv.peak with
    | none =>
      simp only [Option.isNone_none, ↓reduceIte, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    | some k =>
      simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
      have hjp : j.val < pins.val.length := by rw [hpins.1]; exact hjL
      step with Slice.index_usize_spec as ⟨la, hla⟩
      have hlav : pins.val[j.val]! = la := by rw [getElem!_pos _ _ (by omega), hla]
      have hlaok : LevelAtOk p lv c 0 la := by
        have := hpins.2 j.val hjp
        rwa [hlav, hlv'] at this
      step with level_infinite_spec la (fun q' => compCnt p lv c (some q') * 2 ^ 0)
        (compCnt p lv c none * 2 ^ 0)
        (fun q' hq' => (hlaok.2.1 q' (by rw [← hlaok.1]; exact hq')).1) hlaok.2.2.1 as ⟨bi, hbi⟩
      by_cases hbit : bi = true
      · rw [if_pos' hbit, WP.spec_ok]
        intro h; exact absurd h Bool.false_ne_true
      rw [if_neg' hbit]
      have hex := hbi (Bool.eq_false_iff.mpr hbit)
      have hcf := compFin_of_exact hlaok hex
      obtain ⟨-, -, -, -, -, -, -, -, -, -, -, hml, hmrows⟩ := id hl
      have hmsl : p.maxes.length = p.maxes.val.length := rfl
      step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
      have hrowv : p.maxes.val[a.val]! = row := by rw [getElem!_pos _ _ (by omega), hrow]
      have hrl : row.length = p.max_width.val :=
        hmrows row (by rw [← hrowv]; exact get_mem _ _ (by omega))
      have hrl' : row.length = row.val.length := rfl
      have hkb := hlvl.2.1 k hk
      step with alloc.vec.Vec.index_usize_spec as ⟨fl, hfl⟩
      have hflv : maxE p a.val k.val = fl := by
        unfold maxE
        rw [hrowv, getElem!_pos _ _ (by omega), hfl]
      apply WP.spec_bind (charge_at red a n fl sc _ Rs ha hsc hr)
      rintro red1 ⟨hr1, hinf1⟩
      have hbad1 : ∀ m < p.node_owner.length, (red1.val[m]!).infinite = true →
          (red.val[m]!).infinite = true ∨ ∀ x, Good p obj c l.val x → ¬ Taken p x m := by
        intro m hm h
        rcases hinf1 m hm h with h1 | ⟨rfl, -, h1⟩
        · exact Or.inl h1
        · refine Or.inr fun x ⟨hx, hpin⟩ ht => ?_
          have hpj := hpin j.val hjl
          rw [hlv'] at hpj
          have := (taken_fin_of_pin hc hl hx hlvl hcf hpj hm ht).2.2 k hk
          rw [hflv, h1] at this
          exact absurd this (by decide)
      cases hadd : lv.added with
      | none =>
        dsimp only
        apply WP.spec_bind (sub_pin_spec p obj c pins j n sc rhs L hl hc hjL
          (by rw [hlv']; exact hlvl) (by omega) (by rw [hlav, hlv']; exact hlaok)
          (by rw [hlav, hlv']; exact hex) hsc hh)
        rintro rhs1 ⟨W, hW, hWtop, hh1⟩
        rw [hlv'] at hW hWtop hh1
        rw [WP.spec_ok]
        intro _
        refine ⟨fun m => (if m = a.val then chg n (maxE p a.val k.val) sc.val else 0) +
          addedChg p lv n sc.val m, -(n.val * compCnt p lv c W * 2 ^ sc.val),
          redOk_congr (fun m _ => by simp [addedChg, hadd, hflv]) hr1,
          holds_congr (fun _ => by ring) hh1, hbad1, fun x ⟨hx, hpin⟩ => ?_⟩
        have hpj := hpin j.val hjl
        rw [hlv'] at hpj
        exact peak_valid hc hl hx hlvl hcf hpj hk ha n sc.val W hWtop
      | some s =>
        dsimp only
        apply WP.spec_bind (charge_row_loop6_spec p c hl n sc s (hlvl.2.2 s hadd) red1 _ hsc hr1)
        rintro red2 ⟨hr2, hinf2⟩
        apply WP.spec_bind (sub_pin_spec p obj c pins j n sc rhs L hl hc hjL
          (by rw [hlv']; exact hlvl) (by omega) (by rw [hlav, hlv']; exact hlaok)
          (by rw [hlav, hlv']; exact hex) hsc hh)
        rintro rhs1 ⟨W, hW, hWtop, hh1⟩
        rw [hlv'] at hW hWtop hh1
        rw [WP.spec_ok]
        intro _
        refine ⟨fun m => (if m = a.val then chg n (maxE p a.val k.val) sc.val else 0) +
          addedChg p lv n sc.val m, -(n.val * compCnt p lv c W * 2 ^ sc.val),
          redOk_congr (fun m _ => by simp only [addedChg, hadd, hflv]; ring) hr2,
          holds_congr (fun _ => by ring) hh1, fun m hm h => ?_, fun x ⟨hx, hpin⟩ => ?_⟩
        · rcases hinf2 m hm h with h1 | ⟨-, h1⟩
          · exact hbad1 m hm h1
          · refine Or.inr fun x ⟨hx, hpin⟩ ht => ?_
            have hpj := hpin j.val hjl
            rw [hlv'] at hpj
            have := (taken_fin_of_pin hc hl hx hlvl hcf hpj hm ht).2.1 s hadd
            rw [h1] at this
            exact absurd this (by decide)
        · have hpj := hpin j.val hjl
          rw [hlv'] at hpj
          exact peak_valid hc hl hx hlvl hcf hpj hk ha n sc.val W hWtop


/-! ## The rows of a bound, charged in turn -/

theorem rowCharged_refl (p : ChoiceProblem) (obj : Objective) (c : Choice) (l N : ℕ)
    (red : List Reduced) (Rs : ℕ → ℤ) (L : ℤ) (rhs : rime_facts.exact.ExactSum)
    (hr : RedOk red N Rs) (hh : Holds rhs L) : RowCharged p obj c l N red Rs L red rhs :=
  ⟨fun _ => 0, 0, redOk_congr (fun _ _ => (add_zero _).symm) hr,
    holds_congr (fun _ => (add_zero _).symm) hh, fun _ _ h => Or.inl h,
    fun x _ => by simp [takenSum]⟩

theorem rowCharged_trans {p : ChoiceProblem} {obj : Objective} {c : Choice} {l N : ℕ}
    {red0 red1 red2 : List Reduced} {Rs D1 : ℕ → ℤ} {L T1 : ℤ}
    {rhs2 : rime_facts.exact.ExactSum}
    (hf1 : ∀ m < N, (red1[m]!).infinite = true →
      (red0[m]!).infinite = true ∨ ∀ x, Good p obj c l x → ¬ Taken p x m)
    (hv1 : ∀ x, Good p obj c l x → takenSum p x N D1 + T1 ≤ 0)
    (h2 : RowCharged p obj c l N red1 (fun m => Rs m + D1 m) (L + T1) red2 rhs2) :
    RowCharged p obj c l N red0 Rs L red2 rhs2 := by
  obtain ⟨D2, T2, hr2, hh2, hf2, hv2⟩ := h2
  refine ⟨fun m => D1 m + D2 m, T1 + T2, redOk_congr (fun _ _ => by ring) hr2,
    holds_congr (fun _ => by ring) hh2, fun m hm h => ?_, fun x hx => ?_⟩
  · rcases hf2 m hm h with h' | h'
    · exact hf1 m hm h'
    · exact Or.inr h'
  · rw [takenSum_add]
    linarith [hv1 x hx, hv2 x hx]

/-- `charge_rows(…, duals, red, lb)`: where it accepts every row, each dual is charged as a row
every rooted feasible choice no dearer than the choice before level `l` meets. -/
theorem charge_rows_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (cert : BranchCert)
    (pins : Slice LevelAt) (l : Std.Usize) (duals : Slice (Row × Std.U64)) (red : Slice Reduced)
    (lb : rime_facts.exact.ExactSum) (Rs : ℕ → ℤ) (L : ℤ)
    (hl : Laid p c) (hc : Feasible p c) (ho : ObjLaid p obj) (hpins : PinsOk p obj c pins.val)
    (hcy : CyclesOk p cert) (hlL : l.val ≤ obj.levels.length)
    (hr : RedOk red.val p.node_owner.length Rs) (hh : Holds lb L) :
    charge_rows p obj c cert pins l duals red lb ⦃ st => st.1 = true →
      RowCharged p obj c l.val p.node_owner.length red.val Rs L st.2.1.val st.2.2 ⦄ := by
  have hdl : duals.length = duals.val.length := rfl
  have hsc : (0#usize).val + 64 ≤ Usize.max := by
    have : (0#usize).val = 0 := rfl
    rw [this]; rcases Usize.bounds_eq with e | e <;> scalar_tac
  unfold charge_rows charge_rows_loop
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × rime_facts.exact.ExactSum × Bool × Std.Usize) =>
      duals.length - st.2.2.2.val + if st.2.2.1 then 1 else 0)
    (fun st => st.2.2.2.val ≤ duals.length ∧ (st.2.2.1 = true →
      RowCharged p obj c l.val p.node_owner.length red.val Rs L st.1.val st.2.1))
  · rintro ⟨r1, lb1, okb, i⟩ ⟨hi, hinv⟩
    dsimp only at hi hinv ⊢
    unfold charge_rows_loop.body
    cases okb
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro h; exact h.elim
    simp only [↓reduceIte]
    have hrc := hinv rfl
    by_cases hil : i.val < duals.length
    swap
    · rw [if_neg' (fun h => hil ((lt_len_iff _ _).mp h)), WP.spec_ok]
      exact fun _ => hrc
    rw [if_pos' ((lt_len_iff _ _).mpr hil)]
    step with Slice.index_usize_spec as ⟨pr, hpr⟩
    obtain ⟨r, n⟩ := pr
    obtain ⟨D1, T1, hr1, hh1, hf1, hv1⟩ := id hrc
    apply WP.spec_bind (charge_row_spec p obj c cert pins l r n 0#usize r1 lb1 _ _ hl hc ho hpins
      hcy hlL hsc hr1 hh1)
    rintro ⟨ok2, r2, lb2⟩ hrow
    step as ⟨i1, hi1⟩
    exact ⟨by omega, fun hok => rowCharged_trans hf1 hv1 (hrow hok), by split <;> omega⟩
  · exact ⟨by simp, fun _ => rowCharged_refl _ _ _ _ _ _ _ _ _ hr hh⟩


/-! ## Gathering a bound over the fixings -/

/-- Each node's fixing is free, taken or untaken. -/
def FixVals (fix : List Std.U8) (N : ℕ) : Prop :=
  ∀ m < N, fix[m]! = FREE ∨ fix[m]! = TAKEN ∨ fix[m]! = UNTAKEN

/-- `lowers(s)`: where it fails, the sum is exact and not negative; where it holds and the sum is
exact, it is negative. -/
theorem lowers_spec (s : rime_facts.exact.ExactSum) (T : ℤ) (hs : Holds s T) :
    lowers s ⦃ b => (b = false → ExactAt s T ∧ 0 ≤ T) ∧
      (b = true → s.non_finite.isFinite = true → s.terms.val < U64.max → T < 0) ⦄ := by
  unfold lowers
  step with Rime.Facts.exact_is_finite_iff s hs as ⟨bf, hbf⟩
  by_cases hbft : bf = true
  · rw [if_pos' hbft]
    have hex := Rime.Facts.exactAt_of hs (hbf.mp hbft)
    apply WP.spec_mono (Rime.Facts.is_negative_exact s hex)
    intro b hb
    refine ⟨fun hb0 => ⟨hex, le_of_not_gt fun hlt => ?_⟩, fun hbt _ _ => hb.mp hbt⟩
    rw [hb.mpr hlt] at hb0
    exact nomatch hb0
  · rw [if_neg' hbft, WP.spec_ok]
    exact ⟨fun h => (nomatch h), fun _ hf ht => absurd (hbf.mpr ⟨hf, ht⟩) hbft⟩

/-- `gathers(fixed, r)`: a node's reduced cost joins the bound where it is fixed taken, or free, not
infinite and may lower it. -/
theorem gathers_spec (fixed : Std.U8) (r : Reduced) (T : ℤ) (hs : Holds r.sum T) :
    gathers fixed r ⦃ g =>
      (g = true → fixed = TAKEN ∨ (fixed = FREE ∧
        (r.sum.non_finite.isFinite = true → r.sum.terms.val < U64.max → T < 0))) ∧
      (g = false → fixed ≠ TAKEN ∧ (fixed = FREE → r.infinite = false → 0 ≤ T)) ⦄ := by
  unfold gathers
  by_cases ht : fixed = TAKEN
  · rw [if_pos' ht, WP.spec_ok]
    exact ⟨fun _ => Or.inl ht, fun h => (nomatch h)⟩
  rw [if_neg' ht]
  by_cases hf : fixed = FREE
  · rw [if_pos' hf]
    by_cases hi : r.infinite = true
    · rw [if_pos' hi, WP.spec_ok]
      exact ⟨fun h => absurd h Bool.false_ne_true, fun _ => ⟨ht, fun _ h => absurd hi (by
        rw [h]; exact Bool.false_ne_true)⟩⟩
    · rw [if_neg' hi]
      apply WP.spec_mono (lowers_spec r.sum T hs)
      rintro b ⟨hb0, hb1⟩
      exact ⟨fun h => Or.inr ⟨hf, hb1 h⟩, fun h => ⟨ht, fun _ _ => (hb0 h).2⟩⟩
  · rw [if_neg' hf, WP.spec_ok]
    exact ⟨fun h => absurd h Bool.false_ne_true, fun _ => ⟨ht, fun h => absurd h hf⟩⟩

theorem takenSum_succ (p : ChoiceProblem) (x : Choice) (m : ℕ) (D : ℕ → ℤ) :
    takenSum p x (m + 1) D = takenSum p x m D + tkZ p x m * D m :=
  Finset.sum_range_succ _ _

/-- `gather(fix, red, lb)`: whether a node fixed taken is infinite, and `lb` plus the gathered
costs, at most, where exact, what they sum to over the nodes any choice agreeing with the fixing
and avoiding the infinite ones takes. -/
theorem gather_spec (p : ChoiceProblem) (fix : Slice Std.U8) (red : Slice Reduced)
    (lb : rime_facts.exact.ExactSum) (R : ℕ → ℤ) (L : ℤ) (hf : FixOk p fix.val)
    (hfv : FixVals fix.val p.node_owner.length) (hr : RedOk red.val p.node_owner.length R)
    (hh : Holds lb L) :
    gather fix red lb ⦃ st =>
      (st.1 = true → ∃ m < p.node_owner.length,
        fix.val[m]! = TAKEN ∧ (red.val[m]!).infinite = true) ∧
      ∃ G, Holds st.2 (L + G) ∧
        (st.2.non_finite.isFinite = true → st.2.terms.val < U64.max →
          ∀ x, AgreesFix p fix.val x →
            (∀ m < p.node_owner.length, (red.val[m]!).infinite = true → ¬ Taken p x m) →
            G ≤ takenSum p x p.node_owner.length R) ⦄ := by
  have hfl : fix.length = fix.val.length := rfl
  have hrl : red.length = red.val.length := rfl
  unfold FixOk at hf
  obtain ⟨hrlen, hrh⟩ := hr
  unfold gather gather_loop
  apply loop.spec_decr_nat
    (fun (st : rime_facts.exact.ExactSum × Bool × Std.Usize) => fix.length - st.2.2.val)
    (fun st => st.2.2.val ≤ fix.length ∧
      (st.2.1 = true → ∃ m < p.node_owner.length,
        fix.val[m]! = TAKEN ∧ (red.val[m]!).infinite = true) ∧
      ∃ G, Holds st.1 (L + G) ∧
        (st.1.non_finite.isFinite = true → st.1.terms.val < U64.max →
          ∀ x, AgreesFix p fix.val x →
            (∀ m < p.node_owner.length, (red.val[m]!).infinite = true → ¬ Taken p x m) →
            G ≤ takenSum p x st.2.2.val R))
  · rintro ⟨lb1, unb, m⟩ ⟨hm, hunb, G, hG, hGle⟩
    dsimp only at hm hunb hG hGle ⊢
    unfold gather_loop.body
    by_cases hml : m.val < fix.length
    swap
    · rw [if_neg' (fun h => hml ((lt_len_iff _ _).mp h)), WP.spec_ok]
      have hme : m.val = p.node_owner.length := by omega
      rw [hme] at hGle
      exact ⟨hunb, G, hG, hGle⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hml)]
    have hmN : m.val < p.node_owner.length := by omega
    apply WP.spec_bind (Pₘ := fun (u : Bool) => u = true → ∃ m' < p.node_owner.length,
      fix.val[m']! = TAKEN ∧ (red.val[m']!).infinite = true)
    · by_cases hu : unb = true
      · rw [if_pos' hu, WP.spec_ok]; exact fun _ => hunb hu
      · rw [if_neg' hu]
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hvv : fix.val[m.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
        by_cases hvt : v = TAKEN
        · rw [if_pos' hvt]
          step with Slice.index_usize_spec as ⟨r, hr'⟩
          have hrv : red.val[m.val]! = r := by rw [getElem!_pos _ _ (by omega), hr']
          exact fun h => ⟨m.val, hmN, by rw [hvv, hvt], by rw [hrv]; exact h⟩
        · rw [if_neg' hvt, WP.spec_ok]; exact fun h => absurd h Bool.false_ne_true
    intro unb1 hunb1
    step with Slice.index_usize_spec as ⟨v, hv⟩
    have hvv : fix.val[m.val]! = v := by rw [getElem!_pos _ _ (by omega), hv]
    step with Slice.index_usize_spec as ⟨r, hr'⟩
    have hrv : red.val[m.val]! = r := by rw [getElem!_pos _ _ (by omega), hr']
    have hRm : Holds r.sum (R m.val) := by rw [← hrv]; exact hrh m.val hmN
    step with gathers_spec v r (R m.val) hRm as ⟨g, hg1, hg0⟩
    apply WP.spec_bind (Pₘ := fun (lb2 : rime_facts.exact.ExactSum) => ∃ G', Holds lb2 (L + G') ∧
      (lb2.non_finite.isFinite = true → lb2.terms.val < U64.max →
        ∀ x, AgreesFix p fix.val x →
          (∀ m' < p.node_owner.length, (red.val[m']!).infinite = true → ¬ Taken p x m') →
          G' ≤ takenSum p x (m.val + 1) R))
    · by_cases hgt : g = true
      · rw [if_pos' hgt]
        apply WP.spec_mono (Rime.Facts.exact_merge_holds lb1 r.sum (L + G) (R m.val) hG hRm)
        rintro lb2 ⟨hh2, hfin2, hterms2⟩
        refine ⟨G + R m.val, holds_congr (fun _ => by ring) hh2, fun hf2 ht2 x hagree havoid => ?_⟩
        obtain ⟨hf1, hfr⟩ := hfin2 hf2
        obtain ⟨ht1, htr⟩ := hterms2 ht2
        have hle := hGle hf1 ht1 x hagree havoid
        rw [takenSum_succ]
        have hstep : R m.val ≤ tkZ p x m.val * R m.val := by
          rcases hg1 hgt with htk | ⟨-, hneg⟩
          · have := (hagree m.val hmN).1 (by rw [hvv, htk])
            simp [tkZ, this]
          · have := hneg hfr htr
            unfold tkZ; split_ifs <;> linarith
        linarith
      · rw [if_neg' hgt, WP.spec_ok]
        refine ⟨G, hG, fun hf2 ht2 x hagree havoid => ?_⟩
        have hle := hGle hf2 ht2 x hagree havoid
        rw [takenSum_succ]
        obtain ⟨hnt, hfree⟩ := hg0 (Bool.eq_false_iff.mpr hgt)
        have hstep : 0 ≤ tkZ p x m.val * R m.val := by
          rcases hfv m.val hmN with hF | hT | hU
          · rw [hvv] at hF
            by_cases hinf : r.infinite = true
            · have := havoid m.val hmN (by rw [hrv]; exact hinf)
              simp [tkZ, this]
            · have := hfree hF (Bool.eq_false_iff.mpr hinf)
              unfold tkZ; split_ifs <;> simp [this]
          · rw [hvv] at hT; exact absurd hT hnt
          · have := (hagree m.val hmN).2 hU
            simp [tkZ, this]
        linarith
    · rintro lb2 ⟨G', hG', hG'le⟩
      step as ⟨m1, hm1⟩
      refine ⟨by omega, hunb1, ⟨G', hG', fun hf2 ht2 x hagree havoid => ?_⟩, by omega⟩
      rw [hm1]; exact hG'le hf2 ht2 x hagree havoid
  · refine ⟨by simp, fun h => absurd h Bool.false_ne_true, 0,
      holds_congr (fun _ => (add_zero L).symm) hh, fun _ _ x _ _ => by simp [takenSum]⟩


/-! ## A bound's costs before its rows -/

/-- One of node `m`'s values level `lv` reads is infinite. -/
def InfAt (p : ChoiceProblem) (lv : LevelSpec) (m : ℕ) : Prop :=
  (∃ q ∈ lv.pieces.val, (sumE p m q.val).isInf = true) ∨
    (∃ k, lv.peak = some k ∧ (maxE p m k.val).isInf = true) ∨
    ∃ a, lv.added = some a ∧ (sumE p m a.val).isInf = true

/-- Node `m`'s added sum at scale `2^s`, where finite. -/
def addedS (p : ChoiceProblem) (lv : LevelSpec) (s m : ℕ) : ℤ :=
  match lv.added with
  | some a => if (sumE p m a.val).isFinite then count (sumE p m a.val) * 2 ^ s else 0
  | none => 0

/-- What `initial_costs` starts node `i` at, held by `v`: at a level the choice cannot pay, a count
only where the node is infinite at it, and no node infinite; else its added sum, infinite only where
that is. -/
def InitAt (p : ChoiceProblem) (lv : LevelSpec) (s : ℕ) (unpayable : Bool) (r : Reduced) (i : ℕ)
    (v : ℤ) : Prop :=
  Holds r.sum v ∧
  (unpayable = true → r.infinite = false ∧ (v ≠ 0 → InfAt p lv i)) ∧
  (unpayable = false → v = addedS p lv s i ∧
    (r.infinite = true → ∃ a, lv.added = some a ∧ (sumE p i a.val).isFinite = false))

/-- `initial_costs(p, obj, l, b, unpayable)`: each node's cost before the rows (`InitAt`). -/
theorem initial_costs_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (hl : Laid p c)
    (l : Std.Usize) (b : LeafBound) (unpayable : Bool) (hlL : l.val < obj.levels.length)
    (hlv : LevelLaid p (obj.levels.val[l.val]!)) :
    initial_costs p obj l b unpayable ⦃ red => red.val.length = p.node_owner.length ∧
      ∀ i < p.node_owner.length, ∃ v,
        InitAt p (obj.levels.val[l.val]!) b.scale.val unpayable (red.val[i]!) i v ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  have hcap : p.node_owner.val.length ≤ Usize.max := p.node_owner.property
  unfold initial_costs
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[l.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  rw [hlv'] at hlv ⊢
  unfold initial_costs_loop
  apply loop.spec_decr_nat
    (fun (st : LeafBound × LevelSpec × alloc.vec.Vec Reduced × Std.Usize) =>
      p.node_owner.length - st.2.2.2.val)
    (fun st => st.1 = b ∧ st.2.1 = lv ∧ st.2.2.2.val ≤ p.node_owner.length ∧
      st.2.2.1.val.length = st.2.2.2.val ∧
      ∀ i < st.2.2.2.val, ∃ v, InitAt p lv b.scale.val unpayable (st.2.2.1.val[i]!) i v)
  · rintro ⟨b1, lv1, red, m⟩ ⟨hb1, hlv1, hm, hrl, hall⟩
    dsimp only at hb1 hlv1 hm hrl hall ⊢
    subst b1 lv1
    unfold initial_costs_loop.body
    by_cases hmN : m.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hmN ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hme : m.val = p.node_owner.length := by omega
      rw [hme] at hrl hall
      exact ⟨hrl, hall⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hmN)]
    apply WP.spec_bind Rime.Facts.exact_new_holds
    intro es hes
    apply WP.spec_bind (Pₘ := fun
        (st : LeafBound × LevelSpec × rime_facts.exact.ExactSum × Bool) =>
      st.1 = b ∧ st.2.1 = lv ∧ ∃ v, InitAt p lv b.scale.val unpayable ⟨st.2.2.1, st.2.2.2⟩ m.val v)
    · cases hu : unpayable
      · simp only [Bool.false_eq_true, ↓reduceIte]
        apply WP.spec_bind (Pₘ := fun
            (st : LeafBound × Option Std.Usize × rime_facts.exact.ExactSum × Bool) =>
          st.1 = b ∧ st.2.1 = lv.added ∧
            ∃ v, InitAt p lv b.scale.val false ⟨st.2.2.1, st.2.2.2⟩ m.val v)
        · cases hadd : lv.added with
          | none =>
            rw [WP.spec_ok]
            exact ⟨rfl, rfl, 0, hes, fun h => (nomatch h),
              fun _ => ⟨by simp [addedS, hadd], fun h => (nomatch h)⟩⟩
          | some a =>
            dsimp only
            step with sum_of_spec p c hl m a hmN (hlv.2.2 a hadd) as ⟨fl, hfl⟩
            simp only [lift, bind_ok, core.f64.is_finite]
            apply WP.spec_bind (Pₘ := fun (st : LeafBound × rime_facts.exact.ExactSum × Bool) =>
              st.1 = b ∧ ∃ v, InitAt p lv b.scale.val false ⟨st.2.1, st.2.2⟩ m.val v)
            · by_cases hfin : fl.isFinite = true
              · rw [if_pos' hfin]
                apply WP.spec_bind (Rime.Facts.exact_add_scaled_holds es fl b.scale 0 hes)
                rintro es4 ⟨h4, -⟩
                rw [WP.spec_ok]
                refine ⟨rfl, count fl * 2 ^ b.scale.val, holds_congr (fun _ => by ring) h4,
                  fun h => (nomatch h), fun _ => ⟨by simp [addedS, hadd, ← hfl, hfin],
                    fun h => (nomatch h)⟩⟩
              · rw [if_neg' hfin, WP.spec_ok]
                refine ⟨rfl, 0, hes, fun h => (nomatch h), fun _ => ⟨?_, fun _ => ⟨a, hadd,
                  by rw [← hfl]; exact Bool.eq_false_iff.mpr hfin⟩⟩⟩
                simp [addedS, hadd, ← hfl, hfin]
            · rintro ⟨b5, es3, i5⟩ ⟨hb5, v, hv⟩
              dsimp only [uncurry] at hb5 hv ⊢
              rw [WP.spec_ok]
              exact ⟨hb5, rfl, v, hv⟩
        · rintro ⟨b5, o, es3, i5⟩ ⟨hb5, ho, v, hv⟩
          dsimp only [uncurry] at hb5 ho hv ⊢
          rw [WP.spec_ok, ho]
          exact ⟨hb5, rfl, v, hv⟩
      · simp only [↓reduceIte]
        step with infinite_at_spec p obj c hl l m hlL (by rw [hlv']; exact hlv) hmN as ⟨bi, hbi⟩
        rw [hlv'] at hbi
        apply WP.spec_bind (Pₘ := fun (st : LeafBound × rime_facts.exact.ExactSum) =>
          st.1 = b ∧ ∃ v, InitAt p lv b.scale.val true ⟨st.2, false⟩ m.val v)
        · by_cases hbit : bi = true
          · rw [if_pos' hbit]
            apply WP.spec_bind (Rime.Facts.exact_add_scaled_holds es oneF b.scale 0 hes)
            rintro es3 ⟨h3, -⟩
            rw [WP.spec_ok]
            exact ⟨rfl, _, h3, fun _ => ⟨rfl, fun _ => hbi hbit⟩, fun h => (nomatch h)⟩
          · rw [if_neg' hbit, WP.spec_ok]
            exact ⟨rfl, 0, hes, fun _ => ⟨rfl, fun h => absurd rfl h⟩, fun h => (nomatch h)⟩
        · rintro ⟨b5, es3⟩ ⟨hb5, v, hv⟩
          dsimp only [uncurry] at hb5 hv ⊢
          rw [WP.spec_ok]
          exact ⟨hb5, rfl, v, hv⟩
    · rintro ⟨b2, lv2, es1, inf1⟩ ⟨hb2, hlv2, v, hv⟩
      dsimp only [uncurry] at hb2 hlv2 hv ⊢
      have hpush : red.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨red1, hred1⟩
      step as ⟨m1, hm1⟩
      refine ⟨hb2, hlv2, by omega, by simp [hred1, hrl, hm1], fun i hi => ?_, by omega⟩
      rw [hred1]
      rcases Nat.lt_or_ge i m.val with h | h
      · rw [get!_append_left _ _ _ (by omega)]
        exact hall i h
      · have hie : i = m.val := by omega
        subst hie
        rw [show m.val = red.val.length by omega, get!_append_last]
        rw [show red.val.length = m.val by omega]
        exact ⟨v, hv⟩
  · exact ⟨rfl, rfl, by simp, by simp, fun i hi => absurd hi (by simp)⟩


/-! ## A bound's weights, charged -/

/-- Pieces `0..Q`'s weighted values at node `m`. -/
def objPieces (p : ChoiceProblem) (lv : LevelSpec) (b : LeafBound) (Q m : ℕ) : ℤ :=
  ∑ q ∈ Finset.range Q, chg (b.pieces.val[q]!) (sumE p m (lv.pieces.val[q]!).val) 0

/-- Peak weights `0..I`'s weighted max values `k` at node `m`. -/
def objPeaks (p : ChoiceProblem) (b : LeafBound) (k I m : ℕ) : ℤ :=
  ∑ i ∈ Finset.range I,
    if (b.peaks.val[i]!).1.val = m then chg (b.peaks.val[i]!).2 (maxE p m k) 0 else 0

/-- One of node `m`'s values level `lv` weighs is not finite. -/
def ObjBad (p : ChoiceProblem) (lv : LevelSpec) (m : ℕ) : Prop :=
  (∃ q ∈ lv.pieces.val, (sumE p m q.val).isFinite = false) ∨
    ∃ k, lv.peak = some k ∧ (maxE p m k.val).isFinite = false

/-- What `charge_objective` charges node `m`. -/
def objC (p : ChoiceProblem) (lv : LevelSpec) (b : LeafBound) (m : ℕ) : ℤ :=
  objPieces p lv b lv.pieces.length m +
    match lv.peak with
    | some k => objPeaks p b k.val b.peaks.length m
    | none => 0

theorem sc0 : (0#usize).val + 64 ≤ Usize.max := by
  have : (0#usize).val = 0 := rfl
  rw [this]; rcases Usize.bounds_eq with e | e <;> scalar_tac

/-- `charge_objective`'s inner loop: piece `q`'s weighted value charged to every node. -/
theorem charge_objective_inner_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c)
    (lv : LevelSpec) (hlv : LevelLaid p lv) (b : LeafBound) (q : Std.Usize)
    (hq : q.val < lv.pieces.length) (hqb : q.val < b.pieces.length) (red : Slice Reduced)
    (red0 : List Reduced) (Base : ℕ → ℤ) (hr : RedOk red.val p.node_owner.length Base)
    (hinf : ∀ m < p.node_owner.length, (red.val[m]!).infinite = true →
      (red0[m]!).infinite = true ∨ ObjBad p lv m) :
    charge_objective_loop0_loop0 p lv.pieces b red q 0#usize ⦃ st => ∃ red1,
      st = (p.num_classes, p.node_owner, p.child_indptr, p.child_classes, p.roots, p.cut_indptr,
        p.cut_nodes, p.sum_width, p.sums, p.max_width, p.maxes, b, red1) ∧
      RedOk red1.val p.node_owner.length (fun m => Base m +
        chg (b.pieces.val[q.val]!) (sumE p m (lv.pieces.val[q.val]!).val) 0) ∧
      ∀ m < p.node_owner.length, (red1.val[m]!).infinite = true →
        (red0[m]!).infinite = true ∨ ObjBad p lv m ⦄ := by
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  have hbl : b.pieces.length = b.pieces.val.length := rfl
  have hmem : lv.pieces.val[q.val]! ∈ lv.pieces.val := get_mem _ _ (by omega)
  have hkb : (lv.pieces.val[q.val]!).val < p.sum_width.val := hlv.1 _ hmem
  unfold charge_objective_loop0_loop0
  apply loop.spec_decr_nat
    (fun (st : Slice Reduced × Std.Usize) => p.node_owner.length - st.2.val)
    (fun st => st.2.val ≤ p.node_owner.length ∧
      RedOk st.1.val p.node_owner.length (fun m => Base m + if m < st.2.val then
        chg (b.pieces.val[q.val]!) (sumE p m (lv.pieces.val[q.val]!).val) 0 else 0) ∧
      ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
        (red0[m]!).infinite = true ∨ ObjBad p lv m)
  · rintro ⟨r1, m⟩ ⟨hm, hr1, hinf1⟩
    dsimp only at hm hr1 hinf1 ⊢
    unfold charge_objective_loop0_loop0.body
    by_cases hmN : m.val < p.node_owner.length
    swap
    · rw [if_neg' (fun h => hmN ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      have hme : m.val = p.node_owner.length := by omega
      refine ⟨r1, rfl, redOk_congr (fun i hi => by rw [hme]; simp only [hi, ↓reduceIte]) hr1,
        hinf1⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hmN)]
    step with alloc.vec.Vec.index_usize_spec as ⟨w, hw⟩
    have hwv : b.pieces.val[q.val]! = w := by rw [getElem!_pos _ _ (by omega), hw]
    step with alloc.vec.Vec.index_usize_spec as ⟨k, hk⟩
    have hkv : lv.pieces.val[q.val]! = k := by rw [getElem!_pos _ _ (by omega), hk]
    rw [hkv] at hkb hmem
    step with sum_of_spec p c hl m k hmN hkb as ⟨fl, hfl⟩
    apply WP.spec_bind (charge_at r1 m w fl 0#usize _ _ hmN sc0 hr1)
    rintro r2 ⟨hr2, hinf2⟩
    step as ⟨m1, hm1⟩
    refine ⟨by omega, redOk_congr (fun i _ => ?_) hr2, fun i hi h => ?_, by omega⟩
    · rw [hm1, add_assoc]
      by_cases hmi : i = m.val
      · subst hmi; simp [hwv, hkv, hfl]
      · have h' : i < m.val + 1 ↔ i < m.val := by omega
        simp [h', hmi]
    · rcases hinf2 i hi h with h1 | ⟨rfl, -, h1⟩
      · exact hinf1 i hi h1
      · exact Or.inr (Or.inl ⟨k, hmem, by rw [← hfl]; exact h1⟩)
  · exact ⟨by simp, redOk_congr (fun _ _ => by simp) hr, hinf⟩

/-- `charge_objective(p, lv, b, red)`: each node charged its weighted pieces and, where the level
has a peak, its weighted max values (`objC`); a node newly infinite only where one is not finite. -/
theorem charge_objective_holds (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (lv : LevelSpec)
    (hlv : LevelLaid p lv) (b : LeafBound) (hw : b.pieces.length = lv.pieces.length)
    (hpk : ∀ e ∈ b.peaks.val, e.1.val < p.node_owner.length) (red : Slice Reduced)
    (O : ℕ → ℤ) (hr : RedOk red.val p.node_owner.length O) :
    charge_objective p lv b red ⦃ r =>
      RedOk r.val p.node_owner.length (fun m => O m + objC p lv b m) ∧
      ∀ m < p.node_owner.length, (r.val[m]!).infinite = true →
        (red.val[m]!).infinite = true ∨ ObjBad p lv m ⦄ := by
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  have hkl : b.peaks.length = b.peaks.val.length := rfl
  have hmsl : p.maxes.length = p.maxes.val.length := rfl
  unfold charge_objective
  apply WP.spec_bind (Pₘ := fun
      (st : ChoiceProblem × Option Std.Usize × LeafBound × Slice Reduced) =>
    st.1 = p ∧ st.2.1 = lv.peak ∧ st.2.2.1 = b ∧
    RedOk st.2.2.2.val p.node_owner.length
      (fun m => O m + objPieces p lv b lv.pieces.length m) ∧
    ∀ m < p.node_owner.length, (st.2.2.2.val[m]!).infinite = true →
      (red.val[m]!).infinite = true ∨ ObjBad p lv m)
  · unfold charge_objective_loop0
    apply loop.spec_decr_nat
      (fun (st : ChoiceProblem × LeafBound × Slice Reduced × Std.Usize) =>
        lv.pieces.length - st.2.2.2.val)
      (fun st => st.1 = p ∧ st.2.1 = b ∧ st.2.2.2.val ≤ lv.pieces.length ∧
        RedOk st.2.2.1.val p.node_owner.length (fun m => O m + objPieces p lv b st.2.2.2.val m) ∧
        ∀ m < p.node_owner.length, (st.2.2.1.val[m]!).infinite = true →
          (red.val[m]!).infinite = true ∨ ObjBad p lv m)
    · rintro ⟨p1, b1, r1, q⟩ ⟨hp1, hb1, hq, hr1, hinf1⟩
      dsimp only at hp1 hb1 hq hr1 hinf1 ⊢
      subst p1 b1
      unfold charge_objective_loop0.body
      by_cases hql : q.val < lv.pieces.length
      swap
      · rw [if_neg' (fun h => hql ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        have hqe : q.val = lv.pieces.length := by omega
        rw [hqe] at hr1
        exact ⟨rfl, rfl, rfl, hr1, hinf1⟩
      rw [if_pos' ((vlt_len_iff _ _).mpr hql)]
      apply WP.spec_bind (charge_objective_inner_spec p c hl lv hlv b q hql (by omega) r1 red.val
        _ hr1 hinf1)
      rintro st ⟨r2, hst, hr2, hinf2⟩
      subst hst
      dsimp only [uncurry]
      step as ⟨q1, hq1⟩
      refine ⟨by omega, redOk_congr (fun m _ => ?_) hr2, hinf2, by omega⟩
      rw [hq1, add_assoc]
      unfold objPieces
      rw [Finset.sum_range_succ]
    · exact ⟨rfl, rfl, by simp, redOk_congr (fun _ _ => by simp [objPieces]) hr,
        fun _ _ h => Or.inl h⟩
  · rintro ⟨p1, o, b1, r1⟩ ⟨hp1, ho, hb1, hr1, hinf1⟩
    dsimp only [uncurry] at hp1 ho hb1 hr1 hinf1 ⊢
    subst p1 b1
    cases hk : lv.peak with
    | none =>
      rw [ho, hk]
      dsimp only
      rw [WP.spec_ok]
      exact ⟨redOk_congr (fun m _ => by simp [objC, hk]) hr1, hinf1⟩
    | some k =>
      rw [ho, hk]
      dsimp only
      obtain ⟨-, -, -, -, -, -, -, -, -, -, -, hml, hmrows⟩ := id hl
      have hkb := hlv.2.1 k hk
      unfold charge_objective_loop1
      apply loop.spec_decr_nat
        (fun (st : Slice Reduced × Std.Usize) => b.peaks.length - st.2.val)
        (fun st => st.2.val ≤ b.peaks.length ∧
          RedOk st.1.val p.node_owner.length (fun m => O m +
            objPieces p lv b lv.pieces.length m + objPeaks p b k.val st.2.val m) ∧
          ∀ m < p.node_owner.length, (st.1.val[m]!).infinite = true →
            (red.val[m]!).infinite = true ∨ ObjBad p lv m)
      · rintro ⟨r2, i⟩ ⟨hi, hr2, hinf2⟩
        dsimp only at hi hr2 hinf2 ⊢
        unfold charge_objective_loop1.body
        by_cases hil : i.val < b.peaks.length
        swap
        · rw [if_neg' (fun h => hil ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          have hie : i.val = b.peaks.length := by omega
          rw [hie] at hr2
          exact ⟨redOk_congr (fun m _ => by simp only [objC, hk]; ring) hr2, hinf2⟩
        rw [if_pos' ((vlt_len_iff _ _).mpr hil)]
        step with alloc.vec.Vec.index_usize_spec as ⟨m, w, he⟩
        have hev : b.peaks.val[i.val]! = (m, w) := by rw [getElem!_pos _ _ (by omega), he]
        have hmN : m.val < p.node_owner.length := by
          have := hpk _ (get_mem b.peaks.val i.val (by omega)); rw [hev] at this; exact this
        step with alloc.vec.Vec.index_usize_spec as ⟨row, hrow⟩
        have hrowv : p.maxes.val[m.val]! = row := by rw [getElem!_pos _ _ (by omega), hrow]
        have hrl : row.length = p.max_width.val :=
          hmrows row (by rw [← hrowv]; exact get_mem _ _ (by omega))
        have hrl' : row.length = row.val.length := rfl
        step with alloc.vec.Vec.index_usize_spec as ⟨fl, hfl⟩
        have hflv : maxE p m.val k.val = fl := by
          unfold maxE
          rw [hrowv, getElem!_pos _ _ (by omega), hfl]
        apply WP.spec_bind (charge_at r2 m w fl 0#usize _ _ hmN sc0 hr2)
        rintro r3 ⟨hr3, hinf3⟩
        step as ⟨i1, hi1⟩
        refine ⟨by omega, redOk_congr (fun j _ => ?_) hr3, fun j hj h => ?_, by omega⟩
        · rw [hi1]
          unfold objPeaks
          rw [Finset.sum_range_succ, hev]
          by_cases hjm : j = m.val
          · subst hjm; simp [hflv]; ring
          · simp [hjm, Ne.symm hjm]
        · rcases hinf3 j hj h with h1 | ⟨rfl, -, h1⟩
          · exact hinf2 j hj h1
          · exact Or.inr (Or.inr ⟨k, hk, by rw [hflv]; exact h1⟩)
      · exact ⟨by simp, redOk_congr (fun _ _ => by simp [objPeaks]) hr1, hinf1⟩


/-! ## The weighted level, over a choice's nodes, at most its level -/

/-- A finite level's values at the nodes a feasible choice takes are finite. -/
theorem taken_fin_of_level {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hl : Laid p c)
    (hx : Feasible p x) (hlv : LevelLaid p lv) (hfin : levelVal p x lv ≠ ⊤) {m : ℕ}
    (hm : m < p.node_owner.length) (ht : Taken p x m) :
    (∀ q ∈ lv.pieces.val, (sumE p m q.val).isFinite = true) ∧
    (∀ a, lv.added = some a → (sumE p m a.val).isFinite = true) ∧
    (∀ k, lv.peak = some k → (maxE p m k.val).isFinite = true) := by
  obtain ⟨-, hpq, hpk, had⟩ := levelVal_coe hfin
  obtain ⟨-, -, -, -, -, -, -, -, -, hsl, hsrows, hml, hmrows⟩ := hl
  have hssl : p.sums.length = p.sums.val.length := rfl
  have hmsl : p.maxes.length = p.maxes.val.length := rfl
  have hsrow : (p.sums.val[m]!).length = p.sum_width.val := hsrows _ (get_mem _ _ (by omega))
  have hmrow : (p.maxes.val[m]!).length = p.max_width.val := hmrows _ (get_mem _ _ (by omega))
  have hsfin : ∀ k, k < p.sum_width.val → sumAt p x k ≠ ⊤ → (sumE p m k).isFinite = true :=
    fun k hk hne => (Rime.Facts.finite_iff _).mpr
      ⟨(sum_entry_facts hx ht (by rw [hsrow]; exact hk)).1, (sumAt_coe hne).2 m hm ht⟩
  refine ⟨fun q hq => hsfin _ (hlv.1 q hq) (hpq q hq),
    fun a ha => hsfin _ (hlv.2.2 a ha) (had a ha), fun k hk => ?_⟩
  have hkb := hlv.2.1 k hk
  exact (Rime.Facts.finite_iff _).mpr ⟨(max_entry_facts hx ht (by rw [hmrow]; exact hkb)).1,
    (peakAt_coe (hpk k hk)).2 m ((mem_chosenNodes hx m).mpr ht)⟩

/-- A level's largest component (before its added sum): at least zero, each piece's sum and the
peak. -/
theorem levelMax_facts (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) :
    (∀ q ∈ lv.pieces.val, sumQ p x q.val ≤ (lv.pieces.val.map fun q => sumQ p x q.val).foldl max
      (match lv.peak with | some k => peakQ p x k.val | none => 0)) ∧
    (∀ k, lv.peak = some k → peakQ p x k.val ≤ (lv.pieces.val.map fun q => sumQ p x q.val).foldl
      max (match lv.peak with | some k => peakQ p x k.val | none => 0)) ∧
    0 ≤ (lv.pieces.val.map fun q => sumQ p x q.val).foldl max
      (match lv.peak with | some k => peakQ p x k.val | none => 0) := by
  have h := le_foldl_max (lv.pieces.val.map fun q => sumQ p x q.val)
    (match lv.peak with | some k => peakQ p x k.val | none => 0)
  refine ⟨fun q hq => h.2 _ (List.mem_map_of_mem hq), fun k hk => ?_, ?_⟩
  · have := h.1; simp only [hk] at this ⊢; exact this
  · refine le_trans ?_ h.1
    cases lv.peak with
    | none => exact le_refl _
    | some k => exact peakQ_nonneg p x k.val

theorem list_sum_range {α : Type} [Inhabited α] (f : α → ℕ) :
    ∀ l : List α, (((l.map f).sum : ℕ) : ℚ) = ∑ i ∈ Finset.range l.length, ((f l[i]! : ℕ) : ℚ)
  | [] => by simp
  | a :: l => by
    rw [List.map_cons, List.sum_cons, List.length_cons, Finset.sum_range_succ', Nat.cast_add,
      list_sum_range f l]
    simp [add_comm]

set_option exponentiation.threshold 2048 in
/-- The weights' total at the scale bounds the weighted pieces and peaks at the nodes a choice
takes, whose level is finite, by `2^1074 · 2^scale` times its level. -/
theorem obj_bound {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} {b : LeafBound}
    (hl : Laid p c) (hx : Feasible p x) (hlv : LevelLaid p lv) (hw : WeightsOk p lv b)
    (hfin : levelVal p x lv ≠ ⊤) :
    ((takenSum p x p.node_owner.length (fun m => addedS p lv b.scale.val m + objC p lv b m) : ℤ) :
      ℚ) ≤ 2 ^ 1074 * 2 ^ b.scale.val * levelQ p x lv := by
  obtain ⟨hsc, hwl, hpk, htot⟩ := hw
  have hpl : lv.pieces.length = lv.pieces.val.length := rfl
  have hbl : b.pieces.length = b.pieces.val.length := rfl
  have hkl : b.peaks.length = b.peaks.val.length := rfl
  have hf := fun m hm ht => taken_fin_of_level hl hx hlv hfin (m := m) hm ht
  obtain ⟨hM1, hM2, hM0⟩ := levelMax_facts p x lv
  set M := (lv.pieces.val.map fun q => sumQ p x q.val).foldl max
    (match lv.peak with | some k => peakQ p x k.val | none => 0) with hMdef
  set A : ℚ := match lv.added with | some a => sumQ p x a.val | none => 0 with hAdef
  have hlevel : levelQ p x lv = M + A := rfl
  have hC : (0 : ℚ) < 2 ^ 1074 := by positivity
  -- The added sums.
  have hadd : ((takenSum p x p.node_owner.length (addedS p lv b.scale.val) : ℤ) : ℚ) =
      2 ^ 1074 * 2 ^ b.scale.val * A := by
    rw [hAdef]
    unfold takenSum addedS
    cases hadded : lv.added with
    | none => simp
    | some a =>
      dsimp only
      push_cast
      unfold sumQ
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m hm => ?_
      unfold tkZ tk
      split_ifs with ht hfa
      · rw [count_q]; push_cast; ring
      · exact absurd ((hf m (Finset.mem_range.mp hm) ht).2.1 a hadded) hfa
      · simp
      · simp
  -- The pieces.
  have hpieces : ((takenSum p x p.node_owner.length (objPieces p lv b lv.pieces.length) : ℤ) :
      ℚ) = ∑ q ∈ Finset.range lv.pieces.length,
        ((b.pieces.val[q]!).val : ℚ) * (2 ^ 1074 * sumQ p x (lv.pieces.val[q]!).val) := by
    unfold takenSum objPieces
    push_cast
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun q hq => ?_
    unfold sumQ
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun m hm => ?_
    unfold tkZ tk
    split_ifs with ht
    · have hfq := (hf m (Finset.mem_range.mp hm) ht).1 _
        (get_mem _ _ (by have := Finset.mem_range.mp hq; omega))
      rw [chg_fin 0 hfq]
      push_cast
      rw [count_q]
      ring
    · simp
  -- The peaks.
  have hpeaks : ∀ k, lv.peak = some k →
      ((takenSum p x p.node_owner.length (objPeaks p b k.val b.peaks.length) : ℤ) : ℚ) ≤
        ∑ i ∈ Finset.range b.peaks.length,
          ((b.peaks.val[i]!).2.val : ℚ) * (2 ^ 1074 * peakQ p x k.val) := by
    intro k hk
    unfold takenSum objPeaks
    push_cast
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun i hi => ?_
    have hiN : (b.peaks.val[i]!).1.val < p.node_owner.length :=
      (hpk _ (get_mem _ _ (by have := Finset.mem_range.mp hi; omega))).1
    rw [Finset.sum_eq_single (b.peaks.val[i]!).1.val]
    · rw [if_pos' rfl]
      unfold tkZ
      split_ifs with ht
      · rw [chg_fin 0 ((hf _ hiN ht).2.2 k hk)]
        push_cast
        rw [count_q]
        have hle : (maxE p (b.peaks.val[i]!).1.val k.val).toRat ≤ peakQ p x k.val := by
          rw [peakQ_eq]
          exact (le_foldl_max _ _).2 _ (List.mem_map_of_mem ((mem_chosenNodes hx _).mpr ht))
        have hw0 : (0 : ℚ) ≤ (b.peaks.val[i]!).2.val := by positivity
        nlinarith
      · simp only [Int.cast_zero, zero_mul]
        have hw0 : (0 : ℚ) ≤ (b.peaks.val[i]!).2.val := by positivity
        exact mul_nonneg hw0 (mul_nonneg hC.le (peakQ_nonneg p x k.val))
    · intro m _ hm
      rw [if_neg' (fun h => hm h.symm)]; simp
    · intro hn; exact absurd (Finset.mem_range.mpr hiN) hn
  -- Each piece and the peak at most the level's largest component; the weights at most `2^scale`.
  have hpsum : ∑ q ∈ Finset.range lv.pieces.length,
      ((b.pieces.val[q]!).val : ℚ) * (2 ^ 1074 * sumQ p x (lv.pieces.val[q]!).val) ≤
      ∑ q ∈ Finset.range lv.pieces.length, ((b.pieces.val[q]!).val : ℚ) * (2 ^ 1074 * M) := by
    refine Finset.sum_le_sum fun q hq => ?_
    have hle := hM1 _ (get_mem _ _ (by have := Finset.mem_range.mp hq; omega))
    have hw0 : (0 : ℚ) ≤ (b.pieces.val[q]!).val := by positivity
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hle hC.le) hw0
  have hwq : (((b.pieces.val.map (·.val)).sum : ℕ) : ℚ) =
      ∑ q ∈ Finset.range lv.pieces.length, ((b.pieces.val[q]!).val : ℚ) := by
    rw [← hwl, hbl, list_sum_range]
  have hwk : (((b.peaks.val.map (·.2.val)).sum : ℕ) : ℚ) =
      ∑ i ∈ Finset.range b.peaks.length, ((b.peaks.val[i]!).2.val : ℚ) := by
    rw [hkl, list_sum_range]
  have htotQ : (((b.pieces.val.map (·.val)).sum : ℕ) : ℚ) +
      (((b.peaks.val.map (·.2.val)).sum : ℕ) : ℚ) ≤ 2 ^ b.scale.val := by exact_mod_cast htot
  have hpeak_part : ((takenSum p x p.node_owner.length (fun m => match lv.peak with
      | some k => objPeaks p b k.val b.peaks.length m | none => 0) : ℤ) : ℚ) ≤
      ∑ i ∈ Finset.range b.peaks.length, ((b.peaks.val[i]!).2.val : ℚ) * (2 ^ 1074 * M) := by
    cases hk : lv.peak with
    | none =>
      simp only [takenSum, mul_zero, Finset.sum_const_zero, Int.cast_zero]
      exact Finset.sum_nonneg fun i _ => mul_nonneg (by positivity) (mul_nonneg hC.le hM0)
    | some k =>
      refine le_trans (hpeaks k hk) (Finset.sum_le_sum fun i _ => ?_)
      have hw0 : (0 : ℚ) ≤ (b.peaks.val[i]!).2.val := by positivity
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hM2 k hk) hC.le) hw0
  have hsplit : takenSum p x p.node_owner.length
      (fun m => addedS p lv b.scale.val m + objC p lv b m) =
      takenSum p x p.node_owner.length (addedS p lv b.scale.val) +
        takenSum p x p.node_owner.length (objPieces p lv b lv.pieces.length) +
        takenSum p x p.node_owner.length (fun m => match lv.peak with
          | some k => objPeaks p b k.val b.peaks.length m | none => 0) := by
    unfold objC
    rw [takenSum_add, takenSum_add, add_assoc]
  rw [hsplit]
  push_cast
  rw [hadd, hpieces, hlevel]
  have hP := hpsum
  rw [← Finset.sum_mul] at hP hpeak_part
  rw [← hwq] at hP
  rw [← hwk] at hpeak_part
  have hfin2 : ((((b.pieces.val.map (·.val)).sum : ℕ) : ℚ) +
      (((b.peaks.val.map (·.2.val)).sum : ℕ) : ℚ)) * (2 ^ 1074 * M) ≤
      2 ^ b.scale.val * (2 ^ 1074 * M) :=
    mul_le_mul_of_nonneg_right htotQ (mul_nonneg hC.le hM0)
  nlinarith


/-! ## A bound, checked -/

theorem takenSum_pos {p : ChoiceProblem} {x : Choice} {N : ℕ} {O : ℕ → ℤ}
    (h : 0 < takenSum p x N O) : ∃ m < N, Taken p x m ∧ O m ≠ 0 := by
  by_contra hno
  push Not at hno
  have : takenSum p x N O = 0 := by
    unfold takenSum
    refine Finset.sum_eq_zero fun m hm => ?_
    unfold tkZ
    split_ifs with ht
    · rw [hno m (Finset.mem_range.mp hm) ht, mul_zero]
    · rw [zero_mul]
  omega

/-- A node infinite at a level, taken by a choice: its level there is not finite. -/
theorem infAt_top {p : ChoiceProblem} {c x : Choice} {lv : LevelSpec} (hl : Laid p c)
    (hx : Feasible p x) (hlv : LevelLaid p lv) {m : ℕ} (hm : m < p.node_owner.length)
    (ht : Taken p x m) (hinf : InfAt p lv m) : levelVal p x lv = ⊤ := by
  by_contra hne
  obtain ⟨hp, ha, hk⟩ := taken_fin_of_level hl hx hlv hne hm ht
  have nf : ∀ v : F64, v.isFinite = true → v.isInf = true → False := fun v hv hi => by
    rw [((Rime.Facts.finite_iff v).mp hv).2] at hi; exact absurd hi (by decide)
  rcases hinf with ⟨q, hq, hi⟩ | ⟨k, hk', hi⟩ | ⟨a, ha', hi⟩
  · exact nf _ (hp q hq) hi
  · exact nf _ (hk k hk') hi
  · exact nf _ (ha a ha') hi

set_option exponentiation.threshold 2048 in
/-- `bound_holds(…, l, fix, b)`: where it accepts, every rooted feasible choice agreeing with the
fixing and no dearer than the choice before level `l` costs at least the choice's level `l`. -/
theorem bound_holds_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (cert : BranchCert)
    (pins : Slice LevelAt) (l : Std.Usize) (fix : Slice Std.U8) (b : LeafBound)
    (hl : Laid p c) (hc : Feasible p c) (ho : ObjLaid p obj) (hpins : PinsOk p obj c pins.val)
    (hcy : CyclesOk p cert) (hlL : l.val < obj.levels.length) (hf : FixOk p fix.val)
    (hfv : FixVals fix.val p.node_owner.length) :
    bound_holds p obj c cert pins l fix b ⦃ ok => ok = true → ∀ x, Good p obj c l.val x →
      AgreesFix p fix.val x →
      levelVal p c (obj.levels.val[l.val]!) ≤ levelVal p x (obj.levels.val[l.val]!) ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  have hpl : pins.length = pins.val.length := rfl
  unfold bound_holds
  step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
  have hlv' : obj.levels.val[l.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
  have hlvl := ho l.val hlL
  rw [hlv'] at hlvl ⊢
  step with weights_ok_spec p lv b as ⟨bw, hbw⟩
  by_cases hbwt : bw = true
  swap
  · rw [if_neg' hbwt, WP.spec_ok]
    intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hbwt]
  have hw := hbw hbwt
  have hlp : l.val < pins.val.length := by rw [hpins.1]; exact hlL
  step with Slice.index_usize_spec as ⟨la, hla⟩
  have hlav : pins.val[l.val]! = la := by rw [getElem!_pos _ _ (by omega), hla]
  have hlaok : LevelAtOk p lv c 0 la := by
    have := hpins.2 l.val hlp
    rwa [hlav, hlv'] at this
  step with level_infinite_spec la (fun q' => compCnt p lv c (some q') * 2 ^ 0)
    (compCnt p lv c none * 2 ^ 0)
    (fun q' hq' => (hlaok.2.1 q' (by rw [← hlaok.1]; exact hq')).1) hlaok.2.2.1 as ⟨unp, hunp⟩
  step with initial_costs_spec p obj c hl l b unp hlL (by rw [hlv']; exact hlvl) as ⟨red, hrl, hini⟩
  rw [hlv'] at hini
  have hini' : ∀ i, ∃ v, i < p.node_owner.length →
      InitAt p lv b.scale.val unp (red.val[i]!) i v := fun i => by
    by_cases hi : i < p.node_owner.length
    · obtain ⟨v, hv⟩ := hini i hi; exact ⟨v, fun _ => hv⟩
    · exact ⟨0, fun h => absurd h hi⟩
  choose O hO using hini'
  have hrO : RedOk red.val p.node_owner.length O := ⟨hrl, fun i hi => (hO i hi).1⟩
  -- The objective's weights where the level is payable.
  apply WP.spec_bind (Pₘ := fun (red1 : alloc.vec.Vec Reduced) =>
    RedOk red1.val p.node_owner.length (fun m => O m + if unp then 0 else objC p lv b m) ∧
    ∀ m < p.node_owner.length, (red1.val[m]!).infinite = true → unp = false ∧
      ((∃ a, lv.added = some a ∧ (sumE p m a.val).isFinite = false) ∨ ObjBad p lv m))
  · by_cases hu : unp = true
    · rw [if_pos' hu, WP.spec_ok]
      refine ⟨redOk_congr (fun m _ => by rw [if_pos' hu, add_zero]) hrO, fun m hm h => ?_⟩
      rw [((hO m hm).2.1 hu).1] at h
      exact absurd h Bool.false_ne_true
    · rw [if_neg' hu]
      simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
      apply WP.spec_bind (charge_objective_holds p c hl lv hlvl b hw.2.1
        (fun e he => (hw.2.2.1 e he).1) _ O hrO)
      rintro r1 ⟨hr1, hinf1⟩
      have hu' : unp = false := Bool.eq_false_iff.mpr hu
      rw [WP.spec_ok]
      refine ⟨redOk_congr (fun m _ => by rw [if_neg' hu]) hr1, fun m hm h => ⟨hu', ?_⟩⟩
      rcases hinf1 m hm h with h1 | h1
      · exact Or.inl (((hO m hm).2.2 hu').2 h1)
      · exact Or.inr h1
  rintro red1 ⟨hr1, hinf1⟩
  apply WP.spec_bind Rime.Facts.exact_new_holds
  intro lb hlb
  simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
  apply WP.spec_bind (charge_rows_spec p obj c cert pins l (alloc.vec.Vec.deref b.duals) _ lb _ 0
    hl hc ho hpins hcy hlL.le hr1 hlb)
  rintro ⟨rok, s2, lb1⟩ hrows
  dsimp only [uncurry] at hrows ⊢
  by_cases hrok : rok = true
  swap
  · rw [if_neg' hrok, WP.spec_ok]
    intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hrok]
  obtain ⟨D, T, hr2, hh2, hf2, hv2⟩ := hrows hrok
  apply WP.spec_bind (gather_spec p fix (alloc.vec.Vec.deref ⟨s2⟩) lb1 _ _ hf hfv
    (by rw [slice_val_deref]; exact hr2) hh2)
  rintro ⟨unb, lb2⟩ ⟨hunb, G, hG, hGle⟩
  dsimp only [uncurry] at hunb hG hGle ⊢
  rw [slice_val_deref] at hunb hGle
  -- A node fixed taken costs `+∞`: every choice in the region pays an infinite level there.
  have hflag : ∀ x, Good p obj c l.val x → levelVal p x lv ≠ ⊤ →
      ∀ m < p.node_owner.length, (s2.val[m]!).infinite = true → ¬ Taken p x m := by
    intro x ⟨hx, hpin⟩ hfin m hm hinf ht
    rcases hf2 m hm hinf with h1 | h1
    · obtain ⟨-, hbad⟩ := hinf1 m hm h1
      obtain ⟨hp, ha, hk⟩ := taken_fin_of_level hl hx hlvl hfin hm ht
      rcases hbad with ⟨a, ha', hb⟩ | ⟨q, hq, hb⟩ | ⟨k, hk', hb⟩
      · rw [ha a ha'] at hb; exact nomatch hb
      · rw [hp q hq] at hb; exact nomatch hb
      · rw [hk k hk'] at hb; exact nomatch hb
    · exact h1 x ⟨hx, hpin⟩ ht
  by_cases hunbt : unb = true
  · rw [if_pos' hunbt, WP.spec_ok]
    intro _ x hgood hagree
    by_contra hlt
    have hfin : levelVal p x lv ≠ ⊤ := fun h => hlt (by rw [h]; exact le_top)
    obtain ⟨m, hm, hfm, hinf⟩ := hunb hunbt
    exact hflag x hgood hfin m hm hinf ((hagree m hm).1 hfm)
  rw [if_neg' hunbt]
  step with Rime.Facts.exact_is_finite_spec as ⟨bf, hbf⟩
  by_cases hbft : bf = true
  swap
  · rw [if_neg' hbft, WP.spec_ok]
    intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hbft]
  obtain ⟨hlbf, hlbt⟩ := hbf hbft
  have hex2 : ExactAt lb2 (0 + T + G) := Rime.Facts.exactAt_of hG ⟨hlbf, hlbt⟩
  -- Over a choice whose level is finite, the bound is at most its weighted level.
  have hchain : ∀ x, Good p obj c l.val x → AgreesFix p fix.val x → levelVal p x lv ≠ ⊤ →
      0 + T + G ≤ takenSum p x p.node_owner.length
        (fun m => O m + if unp then 0 else objC p lv b m) := by
    intro x hgood hagree hfin
    have hle := hGle hlbf hlbt x hagree (hflag x hgood hfin)
    rw [takenSum_add] at hle
    have := hv2 x hgood
    linarith
  by_cases hu : unp = true
  · rw [if_pos' hu]
    step with Rime.Facts.is_negative_exact lb2 hex2 as ⟨bn, hbn⟩
    by_cases hbnt : bn = true
    · rw [if_pos' hbnt, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' hbnt]
    step with Rime.Facts.is_zero_exact lb2 hex2 as ⟨bz, hbz⟩
    intro hok x hgood hagree
    by_contra hlt
    have hfin : levelVal p x lv ≠ ⊤ := fun h => hlt (by rw [h]; exact le_top)
    have hpos : 0 < 0 + T + G := by
      have h1 : ¬ (0 + T + G < 0) := fun h => hbnt (hbn.mpr h)
      have h2 : ¬ (0 + T + G = 0) := fun h => by
        have := hbz.mpr h
        rw [this] at hok
        exact absurd hok (by decide)
      omega
    have hsum := hchain x hgood hagree hfin
    have hO' : takenSum p x p.node_owner.length O > 0 := by
      have : takenSum p x p.node_owner.length
          (fun m => O m + if unp then 0 else objC p lv b m) = takenSum p x p.node_owner.length O :=
        takenSum_congr fun m _ _ => by rw [if_pos' hu, add_zero]
      omega
    obtain ⟨m, hm, ht, hOm⟩ := takenSum_pos hO'
    exact hfin (infAt_top hl hgood.1 hlvl hm ht (((hO m hm).2.1 hu).2 hOm))
  · rw [if_neg' hu]
    have hu' : unp = false := Bool.eq_false_iff.mpr hu
    have hsc : b.scale.val + 64 ≤ Usize.max := by
      have := hw.1
      rcases Usize.bounds_eq with e | e <;> scalar_tac
    step with level_at_spec p obj c l b.scale hl hc hlL (by rw [hlv']; exact hlvl) hsc as ⟨lat, hat⟩
    rw [hlv'] at hat
    step with level_infinite_spec lat (fun q' => compCnt p lv c (some q') * 2 ^ b.scale.val)
      (compCnt p lv c none * 2 ^ b.scale.val)
      (fun q' hq' => (hat.2.1 q' (by rw [← hat.1]; exact hq')).1) hat.2.2.1 as ⟨bi, hbi⟩
    by_cases hbit : bi = true
    · rw [if_pos' hbit, WP.spec_ok]
      intro h; exact absurd h Bool.false_ne_true
    rw [if_neg' hbit]
    have hexat := hbi (Bool.eq_false_iff.mpr hbit)
    apply WP.spec_mono (at_least_all_spec lb2 lat _ _ _ hex2 hexat)
    intro ok hok hokt x hgood hagree
    obtain ⟨hpieces, hrest⟩ := hok.mp hokt
    have hcf := compFin_of_exact hat hexat
    rw [levelVal_fin hc hl hlvl hcf]
    by_cases hfin : levelVal p x lv = ⊤
    · rw [hfin]; exact le_top
    rw [(levelVal_coe hfin).1]
    refine WithTop.coe_le_coe.mpr ?_
    have hsum := hchain x hgood hagree hfin
    have hobj := obj_bound (b := b) hl hgood.1 hlvl hw hfin
    have heq : takenSum p x p.node_owner.length (fun m => O m + if unp then 0 else objC p lv b m) =
        takenSum p x p.node_owner.length (fun m => addedS p lv b.scale.val m + objC p lv b m) :=
      takenSum_congr fun m hm _ => by rw [if_neg' hu, ((hO m hm).2.2 hu').1]
    rw [heq] at hsum
    obtain ⟨j, hj, hcj⟩ := levelQ_comp p c lv
    have hcomp : compCnt p lv c j * 2 ^ b.scale.val ≤ 0 + T + G := by
      cases j with
      | some q => exact hpieces q (by rw [hat.1]; exact hj)
      | none => exact hrest
    have hq := compCnt_q hc hl hlvl j (fun _ k hk => (hcf none trivial).2 k rfl hk)
    rw [hcj] at hq
    have hcompQ : ((compCnt p lv c j * 2 ^ b.scale.val : ℤ) : ℚ) ≤
        ((takenSum p x p.node_owner.length
          (fun m => addedS p lv b.scale.val m + objC p lv b m) : ℤ) : ℚ) := by
      exact_mod_cast le_trans hcomp hsum
    push_cast at hcompQ
    rw [hq] at hcompQ
    have hpow : (0 : ℚ) < 2 ^ 1074 * 2 ^ b.scale.val := by positivity
    have hle2 : (2 ^ 1074 * 2 ^ b.scale.val : ℚ) * levelQ p c lv ≤
        (2 ^ 1074 * 2 ^ b.scale.val) * levelQ p x lv := by
      have := le_trans hcompQ hobj
      calc (2 ^ 1074 * 2 ^ b.scale.val : ℚ) * levelQ p c lv =
          2 ^ 1074 * levelQ p c lv * 2 ^ b.scale.val := by ring
        _ ≤ _ := this
    exact le_of_mul_le_mul_left hle2 hpow


/-! ## The objective's and the certificate's layouts -/

/-- `objective_laid(p, obj)`: where it holds, every level's pieces, peak and added sum index the
problem's values. -/
theorem objective_laid_spec (p : ChoiceProblem) (obj : Objective) :
    objective_laid p obj ⦃ b => b = true → ObjLaid p obj ⦄ := by
  have hll : obj.levels.length = obj.levels.val.length := rfl
  unfold objective_laid objective_laid_loop
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => obj.levels.length - st.2.val + if st.1 then 1 else 0)
    (fun st => st.2.val ≤ obj.levels.length ∧
      (st.1 = true → ∀ j < st.2.val, LevelLaid p (obj.levels.val[j]!)))
  · rintro ⟨okb, l⟩ ⟨hl, hall⟩
    dsimp only at hl hall ⊢
    unfold objective_laid_loop.body
    cases okb
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro h; exact h.elim
    simp only [↓reduceIte]
    by_cases hlt : l.val < obj.levels.length
    swap
    · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      intro _ j hj
      exact hall rfl j (by omega)
    rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
    step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlvv⟩
    have hlv' : obj.levels.val[l.val]! = lv := by rw [getElem!_pos _ _ (by omega), hlvv]
    step with all_below_spec as ⟨ba, hba⟩
    apply WP.spec_bind (Pₘ := fun (ok2 : Bool) => ok2 = true → LevelLaid p lv)
    · by_cases hbat : ba = true
      · rw [if_pos' hbat]
        have hp : ∀ q ∈ lv.pieces.val, q.val < p.sum_width.val := by
          intro q hq; exact hba hbat q (by rw [slice_val_deref]; exact hq)
        apply WP.spec_bind (Pₘ := fun (b1 : Bool) => b1 = true →
          ∀ k, lv.peak = some k → k.val < p.max_width.val)
        · cases hk : lv.peak with
          | none =>
            rw [WP.spec_ok]
            exact fun _ k hk' => nomatch hk'
          | some k =>
            rw [WP.spec_ok]
            intro h k' hk'
            rw [← Option.some.inj hk']
            exact (UScalar.lt_equiv _ _).mp (of_decide_eq_true h)
        · intro b1 hb1
          by_cases hb1t : b1 = true
          · rw [if_pos' hb1t]
            cases ha : lv.added with
            | none =>
              rw [WP.spec_ok]
              exact fun _ => ⟨hp, hb1 hb1t, fun a ha' => by rw [ha] at ha'; exact nomatch ha'⟩
            | some a =>
              rw [WP.spec_ok]
              intro h
              refine ⟨hp, hb1 hb1t, fun a' ha' => ?_⟩
              rw [ha] at ha'
              rw [← Option.some.inj ha']
              exact (UScalar.lt_equiv _ _).mp (of_decide_eq_true h)
          · rw [if_neg' hb1t, WP.spec_ok]
            intro h; exact absurd h Bool.false_ne_true
      · rw [if_neg' hbat, WP.spec_ok]
        intro h; exact absurd h Bool.false_ne_true
    · intro ok2 hok2
      step as ⟨l1, hl1⟩
      refine ⟨by omega, fun h j hj => ?_, by split <;> omega⟩
      rcases Nat.lt_or_ge j l.val with h' | h'
      · exact hall rfl j h'
      · rw [show j = l.val by omega, hlv']
        exact hok2 h
  · exact ⟨by simp, fun _ j hj => absurd hj (by simp)⟩


/-- The node of cycle span `[start, stop)` after `j`: `j + 1`, or `start` past the span's end. -/
def nextIn (start stop j : ℕ) : ℕ := if j + 1 < stop then j + 1 else start

/-- Each node of the span `[start, stop)` of `xs` reads the class of the next, the last the
first's. -/
def CycleReads (p : ChoiceProblem) (xs : List Std.Usize) (start stop : ℕ) : Prop :=
  ∀ j, start ≤ j → j < stop →
    (p.node_owner.val[(xs[nextIn start stop j]!).val]!).val ∈ kidsOf p (xs[j]!).val

/-- Cycle `i` over raw `(indptr, nodes)` lists (shared by `BranchCert` and `SearchTree`). -/
def cycleSpanOf (indptr nodes : List Std.Usize) (i : ℕ) : List ℕ :=
  ((nodes.drop (indptr[i]!).val).take ((indptr[i + 1]!).val - (indptr[i]!).val)).map (·.val)

private theorem cycleSpanOf_get (indptr nodes : List Std.Usize) (i j : ℕ)
    (hle : (indptr[i]!).val ≤ (indptr[i + 1]!).val)
    (htop : (indptr[i + 1]!).val ≤ nodes.length)
    (hj : j < (indptr[i + 1]!).val - (indptr[i]!).val) :
    (cycleSpanOf indptr nodes i)[j]! = (nodes[(indptr[i]!).val + j]!).val := by
  unfold cycleSpanOf
  rw [getElem!_pos _ _ (by simp only [List.length_map, List.length_take, List.length_drop]; omega),
    getElem!_pos nodes _ (by omega)]
  simp only [List.getElem_map, List.getElem_take, List.getElem_drop]

private theorem cycleSpanOf_length (indptr nodes : List Std.Usize) (i : ℕ)
    (htop : (indptr[i + 1]!).val ≤ nodes.length) :
    (cycleSpanOf indptr nodes i).length = (indptr[i + 1]!).val - (indptr[i]!).val := by
  unfold cycleSpanOf
  simp only [List.length_map, List.length_take, List.length_drop]
  omega

/-- `cycles_valid`'s inner loop: every node of a cycle span reads the class of the next. -/
theorem cycles_valid_inner_spec (p : ChoiceProblem) (cycle_nodes : Slice Std.Usize)
    (hreads : ∀ n d, n.val < p.node_owner.length → reads p n d ⦃ b => b = true ↔ d.val ∈ kidsOf p n.val ⦄)
    (start stop : Std.Usize) (hss : start.val ≤ stop.val)
    (hstop : stop.val ≤ cycle_nodes.length)
    (hnodes : ∀ m ∈ cycle_nodes.val, m.val < p.node_owner.length) :
    cycles_valid_loop0_loop0 p.num_classes p.node_owner p.child_indptr p.child_classes p.roots
      p.cut_indptr p.cut_nodes p.sum_width p.sums p.max_width p.maxes cycle_nodes true start
      stop start ⦃ ok => ok = true → CycleReads p cycle_nodes.val start.val stop.val ⦄ := by
  have hcl : cycle_nodes.length = cycle_nodes.val.length := rfl
  have hol : p.node_owner.length = p.node_owner.val.length := rfl
  unfold cycles_valid_loop0_loop0
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => stop.val - st.2.val + if st.1 then 1 else 0)
    (fun st => start.val ≤ st.2.val ∧ st.2.val ≤ stop.val ∧ (st.1 = true →
      ∀ j, start.val ≤ j → j < st.2.val →
        (p.node_owner.val[(cycle_nodes.val[nextIn start.val stop.val j]!).val]!).val ∈
          kidsOf p (cycle_nodes.val[j]!).val))
  · rintro ⟨okb, j⟩ ⟨hsj, hjs, hall⟩
    dsimp only at hsj hjs hall ⊢
    unfold cycles_valid_loop0_loop0.body
    cases okb
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro h; exact h.elim
    simp only [↓reduceIte]
    by_cases hj : j.val < stop.val
    swap
    · rw [if_neg' (fun h => hj ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      intro _ j0 h0 h1
      exact hall rfl j0 h0 (by omega)
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr hj)]
    step as ⟨j1, hj1⟩
    apply WP.spec_bind (Pₘ := fun (nx : Std.Usize) => nx.val = nextIn start.val stop.val j.val)
    · unfold nextIn
      by_cases hn : j1.val < stop.val
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hn), WP.spec_ok, if_pos' (by omega)]; exact hj1
      · rw [if_neg' (fun h => hn ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok,
          if_neg' (by omega)]
    intro nx hnx
    have hnxl : nx.val < cycle_nodes.length := by
      rw [hnx]; unfold nextIn; split_ifs <;> omega
    step with Slice.index_usize_spec as ⟨n1, hn1⟩
    have hn1v : cycle_nodes.val[j.val]! = n1 := by rw [getElem!_pos _ _ (by omega), hn1]
    step with Slice.index_usize_spec as ⟨n2, hn2⟩
    have hn2v : cycle_nodes.val[nx.val]! = n2 := by rw [getElem!_pos _ _ (by omega), hn2]
    have hn1N : n1.val < p.node_owner.length :=
      hnodes n1 (by rw [← hn1v]; exact get_mem _ _ (by omega))
    have hn2N : n2.val < p.node_owner.length :=
      hnodes n2 (by rw [← hn2v]; exact get_mem _ _ (by omega))
    step with alloc.vec.Vec.index_usize_spec as ⟨o, ho⟩
    have hov : p.node_owner.val[n2.val]! = o := by rw [getElem!_pos _ _ (by omega), ho]
    step with hreads n1 o hn1N as ⟨rb, hrb⟩
    refine ⟨by omega, by omega, fun h j0 h0 h1 => ?_, by split <;> omega⟩
    rcases Nat.lt_or_ge j0 j.val with h' | h'
    · exact hall rfl j0 h0 h'
    · have hje : j0 = j.val := by omega
      rw [hje, ← hnx, hn2v, hov, hn1v]
      exact hrb.mp h
  · exact ⟨le_refl _, hss, fun _ j0 h0 h1 => absurd h1 (Nat.not_lt.mpr h0)⟩

/-- `cycles_valid(p, indptr, nodes)`: shared CSR cycle checker proved once for `BranchCert` and
`SearchTree`. -/
theorem cycles_valid_spec (p : ChoiceProblem) (cycle_indptr cycle_nodes : Slice Std.Usize)
    (hreads : ∀ n d, n.val < p.node_owner.length → reads p n d ⦃ b => b = true ↔ d.val ∈ kidsOf p n.val ⦄) :
    cycles_valid p cycle_indptr cycle_nodes ⦃ b => b = true →
      SpansOk (dims cycle_indptr) cycle_nodes.length ∧
      (∀ m ∈ cycle_nodes.val, m.val < p.node_owner.length) ∧
      ∀ i, i + 1 < cycle_indptr.length →
        cycleSpanOf cycle_indptr.val cycle_nodes.val i ≠ [] ∧
        ∀ j < (cycleSpanOf cycle_indptr.val cycle_nodes.val i).length,
          (p.node_owner.val[(cycleSpanOf cycle_indptr.val cycle_nodes.val i)[
            (j + 1) % (cycleSpanOf cycle_indptr.val cycle_nodes.val i).length]!]!).val ∈
            kidsOf p (cycleSpanOf cycle_indptr.val cycle_nodes.val i)[j]! ⦄ := by
  have hcl : cycle_nodes.length = cycle_nodes.val.length := rfl
  have hipl : cycle_indptr.length = cycle_indptr.val.length := rfl
  have hvl : (dims cycle_indptr).length = cycle_indptr.length := dims_length cycle_indptr
  unfold cycles_valid
  step with spans_ok_spec as ⟨bs, hbs⟩
  by_cases hbst : bs = true
  swap
  · rw [if_neg' hbst, WP.spec_ok]
    intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hbst]
  have hsp : SpansOk (dims cycle_indptr) cycle_nodes.length := by
    have := hbs.mp hbst
    rwa [Slice.len_val] at this
  step with all_below_spec as ⟨ba, hba⟩
  by_cases hbat : ba = true
  swap
  · rw [if_neg' hbat, WP.spec_ok]
    intro h; exact absurd h Bool.false_ne_true
  rw [if_pos' hbat]
  have hnodes : ∀ m ∈ cycle_nodes.val, m.val < p.node_owner.length := fun m hm => by
    have := hba hbat m hm
    rwa [alloc.vec.Vec.len_val] at this
  have hdg : ∀ i < cycle_indptr.length, (cycle_indptr.val[i]!).val = (dims cycle_indptr)[i]! := fun i hi => by
    unfold dims
    rw [getElem!_pos cycle_indptr.val i (by omega),
      getElem!_pos (cycle_indptr.val.map _) i (by rw [List.length_map]; omega), List.getElem_map]
  have hip : ∀ i, i + 1 < cycle_indptr.length →
      (cycle_indptr.val[i]!).val ≤ (cycle_indptr.val[i + 1]!).val ∧
        (cycle_indptr.val[i + 1]!).val ≤ cycle_nodes.length := by
    intro i hi
    rw [hdg i (by omega), hdg (i + 1) hi]
    exact ⟨spans_mono hsp i (by omega), spans_le_last hsp (i + 1) (by omega)⟩
  unfold cycles_valid_loop0
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => cycle_indptr.length - st.2.val + if st.1 then 1 else 0)
    (fun st => (st.2.val < cycle_indptr.length ∨ st.2.val = 0) ∧ (st.1 = true →
      ∀ i < st.2.val, i + 1 < cycle_indptr.length →
        cycleSpanOf cycle_indptr.val cycle_nodes.val i ≠ [] ∧
        ∀ j < (cycleSpanOf cycle_indptr.val cycle_nodes.val i).length,
          (p.node_owner.val[(cycleSpanOf cycle_indptr.val cycle_nodes.val i)[
            (j + 1) % (cycleSpanOf cycle_indptr.val cycle_nodes.val i).length]!]!).val ∈
            kidsOf p (cycleSpanOf cycle_indptr.val cycle_nodes.val i)[j]!))
  · rintro ⟨okb, k⟩ ⟨hk, hall⟩
    dsimp only at hk hall ⊢
    unfold cycles_valid_loop0.body
    cases okb
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      intro h; exact h.elim
    simp only [↓reduceIte]
    have hkm : k.val + 1 ≤ Usize.max := by rcases hk with h | h <;> scalar_tac
    step as ⟨k1, hk1⟩
    by_cases hkl : k1.val < cycle_indptr.length
    swap
    · rw [if_neg' (fun h => hkl ((lt_len_iff _ _).mp h)), WP.spec_ok]
      intro _
      refine ⟨hsp, hnodes, fun i hi => hall rfl i (by omega) hi⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hkl)]
    obtain ⟨hmono, htop⟩ := hip k.val (by omega)
    step with Slice.index_usize_spec as ⟨st, hst⟩
    have hstv : cycle_indptr.val[k.val]! = st := by rw [getElem!_pos _ _ (by omega), hst]
    step with Slice.index_usize_spec as ⟨en, hen⟩
    have henv : cycle_indptr.val[k.val + 1]! = en := by
      rw [← hk1, getElem!_pos _ _ (by omega), hen]
    rw [hstv, henv] at hmono
    rw [henv] at htop
    step with cycles_valid_inner_spec p cycle_nodes hreads st en hmono htop hnodes as ⟨ok2, hok2⟩
    apply WP.spec_bind (Pₘ := fun (ok3 : Bool) => ok3 = true → ok2 = true ∧ st.val < en.val)
    · by_cases ho2 : ok2 = true
      · rw [if_pos' ho2, WP.spec_ok]
        intro h; exact ⟨ho2, (UScalar.lt_equiv _ _).mp (of_decide_eq_true h)⟩
      · rw [if_neg' ho2, WP.spec_ok]
        intro h; exact absurd h Bool.false_ne_true
    intro ok3 hok3
    step as ⟨k2, hk2⟩
    refine ⟨Or.inl (by omega), fun h i hi hi1 => ?_, by split <;> omega⟩
    rcases Nat.lt_or_ge i k.val with h' | h'
    · exact hall rfl i h' hi1
    have hik : i = k.val := by omega
    obtain ⟨hr, hlt⟩ := hok3 h
    have hread := hok2 hr
    have hlen : (cycleSpanOf cycle_indptr.val cycle_nodes.val i).length = en.val - st.val := by
      rw [cycleSpanOf_length cycle_indptr.val cycle_nodes.val i (by rw [hik, henv]; exact htop),
        hik, hstv, henv]
    have hget : ∀ j < en.val - st.val,
        (cycleSpanOf cycle_indptr.val cycle_nodes.val i)[j]! = (cycle_nodes.val[st.val + j]!).val :=
      fun j hj => by
        have := cycleSpanOf_get cycle_indptr.val cycle_nodes.val i j
          (by rw [hik, hstv, henv]; exact hmono)
          (by rw [hik, henv]; exact htop)
          (by rw [hik, hstv, henv]; exact hj)
        have hsti : cycle_indptr.val[i]! = st := by rw [hik, hstv]
        rwa [hsti] at this
    refine ⟨fun he => by rw [he] at hlen; simp at hlen; omega, fun j hj => ?_⟩
    rw [hlen] at hj ⊢
    have hnext : st.val + (j + 1) % (en.val - st.val) = nextIn st.val en.val (st.val + j) := by
      unfold nextIn
      by_cases hj1 : j + 1 < en.val - st.val
      · rw [Nat.mod_eq_of_lt hj1, if_pos' (by omega)]; omega
      · rw [show j + 1 = en.val - st.val by omega, Nat.mod_self, if_neg' (by omega)]; omega
    rw [hget _ (Nat.mod_lt _ (by omega)), hget j hj, hnext]
    exact hread (st.val + j) (by omega) (by omega)
  · exact ⟨Or.inr rfl, fun _ i hi => absurd hi (Nat.not_lt_zero _)⟩

/-- `cycles_ok(p, cert)`: where it holds, the certificate's cycles are laid and each node reads
the next's class. -/
theorem cycles_ok_spec (p : ChoiceProblem) (c : Choice) (hl : Laid p c) (cert : BranchCert) :
    cycles_ok p cert ⦃ b => b = true → CyclesOk p cert ⦄ := by
  unfold cycles_ok
  apply WP.spec_mono (cycles_valid_spec p (alloc.vec.Vec.deref cert.cycle_indptr)
    (alloc.vec.Vec.deref cert.cycle_nodes) (fun n d hn => reads_spec p c hl n d hn))
  intro b hb hbt
  obtain ⟨hsp, hnodes, hall⟩ := hb hbt
  have hdl : (alloc.vec.Vec.deref cert.cycle_indptr).length = cert.cycle_indptr.length := by
    show (alloc.vec.Vec.deref cert.cycle_indptr).val.length = cert.cycle_indptr.val.length
    rw [slice_val_deref]
  have hnl : (alloc.vec.Vec.deref cert.cycle_nodes).length = cert.cycle_nodes.length := by
    show (alloc.vec.Vec.deref cert.cycle_nodes).val.length = cert.cycle_nodes.val.length
    rw [slice_val_deref]
  rw [deref_dims, hnl] at hsp
  rw [slice_val_deref] at hnodes
  refine ⟨hsp, hnodes, fun i hi => ?_⟩
  have h := hall i (by rwa [hdl])
  rw [slice_val_deref, slice_val_deref] at h
  exact h


/-! ## A level's tree, walked -/

/-- `x` costs at least the choice at level `l`. -/
def CostsAtLeast (p : ChoiceProblem) (obj : Objective) (c : Choice) (l : ℕ) (x : Choice) : Prop :=
  levelVal p c (obj.levels.val[l]!) ≤ levelVal p x (obj.levels.val[l]!)

/-- A stacked fixing fixes each node free, taken or untaken. -/
theorem stacked_fixVals {p : ChoiceProblem} {fix : List Std.U8} {stack : List Std.Usize}
    {second : List Bool} {depth : ℕ} (hs : Stacked p fix stack second depth) :
    FixVals fix p.node_owner.length := by
  obtain ⟨-, -, -, -, -, hfix, hfree⟩ := hs
  intro n hn
  by_cases hin : ∃ e < depth, (stack[e]!).val = n
  · obtain ⟨e, he, rfl⟩ := hin
    rw [hfix e he]
    split_ifs
    · exact Or.inr (Or.inl rfl)
    · exact Or.inr (Or.inr rfl)
  · push Not at hin
    exact Or.inl (hfree n hn hin)

/-- A node free in a stacked fixing is none of its splits. -/
theorem stacked_free_ne {p : ChoiceProblem} {fix : List Std.U8} {stack : List Std.Usize}
    {second : List Bool} {depth : ℕ} (hs : Stacked p fix stack second depth) {m : ℕ}
    (hfree : fix[m]! = FREE) : ∀ e < depth, (stack[e]!).val ≠ m := fun e he h => by
  have := hs.2.2.2.2.2.1 e he
  rw [h, hfree] at this
  split_ifs at this
  · exact free_ne_taken this
  · exact free_ne_untaken this

/-- A stacked fixing with a node free has room for one more split. -/
theorem stacked_room {p : ChoiceProblem} {fix : List Std.U8} {stack : List Std.Usize}
    {second : List Bool} {depth : ℕ} (hs : Stacked p fix stack second depth) {m : ℕ}
    (hm : m < p.node_owner.length) (hfree : fix[m]! = FREE) : depth + 1 ≤ p.node_owner.length := by
  have hne := stacked_free_ne hs hfree
  obtain ⟨-, -, -, hlt, hdist, -, -⟩ := hs
  have hcard : (Finset.range depth).card ≤ ((Finset.range p.node_owner.length).erase m).card := by
    apply Finset.card_le_card_of_injOn (fun e => (stack[e]!).val)
    · intro e he
      have he' := Finset.mem_range.mp he
      exact Finset.mem_erase.mpr ⟨hne e he', Finset.mem_range.mpr (hlt e he')⟩
    · intro e he e' he' h
      exact hdist e (Finset.mem_range.mp he) e' (Finset.mem_range.mp he') h
  rw [Finset.card_range, Finset.card_erase_of_mem (Finset.mem_range.mpr hm),
    Finset.card_range] at hcard
  omega

/-- Splitting a free node, untaken first: the fixing stays stacked, and every choice agreeing with
the old fixing or still to walk agrees with the new one or is still to walk. -/
theorem stacked_split {p : ChoiceProblem} {fix : List Std.U8} {stack stack' : List Std.Usize}
    {second second' : List Bool} {depth : ℕ} (hs : Stacked p fix stack second depth)
    {m : Std.Usize} (hm : m.val < p.node_owner.length) (hfree : fix[m.val]! = FREE)
    (hkeep : ∀ e < depth, stack'[e]! = stack[e]! ∧ second'[e]! = second[e]!)
    (htop : stack'[depth]! = m) (hsec : second'[depth]! = false) (hlen : depth < stack'.length)
    (hlen2 : stack'.length = second'.length) :
    Stacked p (fix.set m.val UNTAKEN) stack' second' (depth + 1) ∧
      ∀ x, AgreesFix p fix x ∨ Pending p stack second depth x →
        AgreesFix p (fix.set m.val UNTAKEN) x ∨ Pending p stack' second' (depth + 1) x := by
  have hne := stacked_free_ne hs hfree
  have hs0 := hs
  obtain ⟨hfl, -, -, hlt, hdist, hfix, hfreeN⟩ := hs0
  have hS : Stacked p (fix.set m.val UNTAKEN) stack' second' (depth + 1) := by
    refine ⟨by rw [List.length_set]; exact hfl, by omega, hlen2, fun e he => ?_,
      fun e he e' he' h => ?_, fun e he => ?_, fun n hn hn' => ?_⟩
    · rcases Nat.lt_or_ge e depth with h1 | h1
      · rw [(hkeep e h1).1]; exact hlt e h1
      · rw [show e = depth by omega, htop]; exact hm
    · rcases Nat.lt_or_ge e depth with h1 | h1 <;> rcases Nat.lt_or_ge e' depth with h2 | h2
      · rw [(hkeep e h1).1, (hkeep e' h2).1] at h; exact hdist e h1 e' h2 h
      · rw [(hkeep e h1).1, show e' = depth by omega, htop] at h; exact absurd h (hne e h1)
      · rw [show e = depth by omega, htop, (hkeep e' h2).1] at h; exact absurd h.symm (hne e' h2)
      · omega
    · rw [list_get!_set _ _ _ _ (by omega)]
      rcases Nat.lt_or_ge e depth with h1 | h1
      · rw [(hkeep e h1).1, (hkeep e h1).2, if_neg' (hne e h1)]; exact hfix e h1
      · rw [show e = depth by omega, htop, hsec, if_pos' rfl]; rfl
    · rw [list_get!_set _ _ _ _ (by omega)]
      have hnm : n ≠ m.val := fun h' => hn' depth (by omega) (by rw [htop, h'])
      rw [if_neg' hnm]
      exact hfreeN n hn (fun e he => by rw [← (hkeep e he).1]; exact hn' e (by omega))
  refine ⟨hS, fun x hx => ?_⟩
  have hup : ∀ d ≤ depth, AgreesUpTo p stack second d x → AgreesUpTo p stack' second' d x :=
    fun d hd h e he => by
      rw [(hkeep e (by omega)).1, (hkeep e (by omega)).2]; exact h e he
  rcases hx with hx | ⟨d, hd, hsd, hag, htk⟩
  · have hupx := (agreesFix_iff hs x).mp hx
    by_cases htm : Taken p x m.val
    · exact Or.inr ⟨depth, by omega, hsec, hup depth le_rfl hupx, by rw [htop]; exact htm⟩
    · left
      rw [agreesFix_iff hS x]
      intro e he
      rcases Nat.lt_or_ge e depth with h1 | h1
      · rw [(hkeep e h1).1, (hkeep e h1).2]; exact hupx e h1
      · rw [show e = depth by omega, htop, hsec]
        exact ⟨fun h => absurd h htm, fun h => nomatch h⟩
  · exact Or.inr ⟨d, by omega, by rw [(hkeep d hd).2]; exact hsd, hup d hd.le hag,
      by rw [(hkeep d hd).1]; exact htk⟩

/-- `free_fixings(nodes)`: every node initialized to `FREE` (shared by `walk_level` and
`check_search_cover`). -/
theorem free_fixings_spec (nodes : Std.Usize) :
    free_fixings nodes ⦃ fix =>
      fix.val = List.replicate nodes.val FREE ⦄ := by
  unfold free_fixings free_fixings_loop
  apply loop.spec_decr_nat (fun (st : alloc.vec.Vec Std.U8 × Std.Usize) => nodes.val - st.2.val)
    (fun st => st.2.val ≤ nodes.val ∧ st.1.val = List.replicate st.2.val FREE)
  · rintro ⟨f, m⟩ ⟨hm, hf⟩
    dsimp only at hm hf ⊢
    unfold free_fixings_loop.body
    by_cases hmn : m.val < nodes.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hmn)]
      have hpush : f.val.length < Usize.max := by rw [hf, List.length_replicate]; scalar_tac
      step with alloc.vec.Vec.push_spec as ⟨f1, hf1⟩
      step as ⟨m1, hm1⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hf1, hf, hm1, List.replicate_succ']
    · rw [if_neg' (fun h => hmn ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
      show f.val = List.replicate nodes.val FREE
      rw [hf, show m.val = nodes.val by omega]
  · exact ⟨Nat.zero_le _, by simp⟩

/-- What the walk still owes: none where it found a fault or closed. -/
def walkLeft (fault : Option (Std.Usize × OptimalFault)) (done : Bool) : ℕ :=
  if fault.isNone && !done then 1 else 0

theorem walkLeft_le (fault : Option (Std.Usize × OptimalFault)) (done : Bool) :
    walkLeft fault done ≤ 1 := by
  unfold walkLeft; split <;> omega

theorem walkLeft_some (f : Std.Usize × OptimalFault) (done : Bool) : walkLeft (some f) done = 0 :=
  rfl

theorem walkLeft_open : walkLeft none false = 1 := rfl

/-- `walk_level(…, l)`: where it finds no fault, every rooted feasible choice no dearer than the
choice before level `l` costs at least as much at it. -/
theorem walk_level_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (cert : BranchCert)
    (pins : Slice LevelAt) (l : Std.Usize) (hl : Laid p c) (hc : Feasible p c)
    (ho : ObjLaid p obj) (hpins : PinsOk p obj c pins.val) (hcy : CyclesOk p cert)
    (hlL : l.val < obj.levels.length) (hlc : l.val < cert.levels.length) :
    walk_level p obj c cert pins l ⦃ r => r = none → ∀ x, Good p obj c l.val x →
      CostsAtLeast p obj c l.val x ⦄ := by
  unfold walk_level
  step with alloc.vec.Vec.index_usize_spec as ⟨tree, _⟩
  apply WP.spec_bind (free_fixings_spec _)
  intro fix hfix
  rw [alloc.vec.Vec.len_val] at hfix
  apply WP.spec_bind (Pₘ := fun (r : Option (Std.Usize × OptimalFault) × Bool × Std.Usize) =>
    r.1 = none → r.2.1 = true → ∀ x, Good p obj c l.val x → CostsAtLeast p obj c l.val x)
  · unfold walk_level_loop
    apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec Std.U8 × alloc.vec.Vec Std.Usize × alloc.vec.Vec Bool × Std.Usize ×
          Option (Std.Usize × OptimalFault) × Bool × Std.Usize) =>
        2 * (tree.length - st.2.2.2.2.2.2.val) + walkLeft st.2.2.2.2.1 st.2.2.2.2.2.1)
      (fun st => Stacked p st.1.val st.2.1.val st.2.2.1.val st.2.2.2.1.val ∧
        st.2.2.2.2.2.2.val ≤ tree.length ∧ (st.2.2.2.2.1 = none →
          (st.2.2.2.2.2.1 = true → ∀ x, Good p obj c l.val x → CostsAtLeast p obj c l.val x) ∧
          (st.2.2.2.2.2.1 = false → ∀ x, Good p obj c l.val x → CostsAtLeast p obj c l.val x ∨
            AgreesFix p st.1.val x ∨ Pending p st.2.1.val st.2.2.1.val st.2.2.2.1.val x)))
    · rintro ⟨fx, sk, sc, d, flt, dn, k⟩ ⟨hS, hk, hcov⟩
      dsimp only at hS hk hcov ⊢
      unfold walk_level_loop.body
      rcases flt with _ | f
      swap
      · simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        intro h; exact nomatch h
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      rcases dn with _ | _
      swap
      · simp only [↓reduceIte, WP.spec_ok]
        intro _ _; exact (hcov rfl).1 rfl
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hcov0 := (hcov rfl).2 rfl
      by_cases hkt : k.val < tree.length
      swap
      · rw [if_neg' (fun h => hkt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        intro _ h; exact nomatch h
      rw [if_pos' ((vlt_len_iff _ _).mpr hkt)]
      have hS0 := hS
      obtain ⟨hfl, hdl, hssl, -, -, -, -⟩ := hS0
      have hskl : sk.length = sk.val.length := rfl
      have hscl : sc.length = sc.val.length := rfl
      have hfxl : fx.length = fx.val.length := rfl
      step with alloc.vec.Vec.index_usize_spec as ⟨cn, _⟩
      have hfault : ∀ f : Std.Usize × OptimalFault,
          2 * (tree.length - k.val) + walkLeft (some f) false <
            2 * (tree.length - k.val) + walkLeft none false := fun f => by
        rw [walkLeft_some, walkLeft_open]; omega
      have hnext : ∀ (k1 : Std.Usize) (dn1 : Bool), k1.val = k.val + 1 →
          2 * (tree.length - k1.val) + walkLeft none dn1 <
            2 * (tree.length - k.val) + walkLeft none false := fun k1 dn1 hk1 => by
        have := walkLeft_le none dn1
        rw [walkLeft_open]; omega
      split
      next m _ =>
        by_cases hmN : m.val < p.node_owner.length
        swap
        · rw [if_pos' (by rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val]; omega),
            WP.spec_ok]
          exact ⟨hS, hk, fun h => (nomatch h), hfault _⟩
        rw [if_neg' (fun h => by
          rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at h; omega)]
        step with alloc.vec.Vec.index_usize_spec as ⟨fm, hfm⟩
        have hfmv : fx.val[m.val]! = fm := by rw [getElem!_pos _ _ (by omega), hfm]
        by_cases hfree : fm = FREE
        swap
        · rw [if_pos' (by simpa using hfree), WP.spec_ok]
          exact ⟨hS, hk, fun h => (nomatch h), hfault _⟩
        rw [if_neg' (by simp [hfree])]
        rw [← hfmv] at hfree
        have hroom := stacked_room hS hmN hfree
        step with alloc.vec.Vec.index_mut_usize_spec as ⟨_y, back, _hy, hback⟩
        apply WP.spec_bind (Pₘ := fun (t : alloc.vec.Vec Std.U8 × alloc.vec.Vec Std.Usize ×
            alloc.vec.Vec Bool) =>
          t.1.val = fx.val.set m.val UNTAKEN ∧
            (∀ e < d.val, t.2.1.val[e]! = sk.val[e]! ∧ t.2.2.val[e]! = sc.val[e]!) ∧
            t.2.1.val[d.val]! = m ∧ t.2.2.val[d.val]! = false ∧ d.val < t.2.1.val.length ∧
            t.2.1.val.length = t.2.2.val.length)
        · by_cases hdl' : d.val < sk.length
          · rw [if_pos' ((vlt_len_iff _ _).mpr hdl')]
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨_z, back1, _hz, hback1⟩
            step with alloc.vec.Vec.index_mut_usize_spec as ⟨_w, back2, _hw, hback2⟩
            rw [hback, hback1, hback2]
            simp only [alloc.vec.Vec.set_val_eq]
            refine ⟨trivial, fun e he => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_⟩
            · rw [list_get!_set _ _ _ _ hdl', if_neg' (by omega)]
            · rw [list_get!_set _ _ _ _ (by omega), if_neg' (by omega)]
            · rw [list_get!_set _ _ _ _ hdl', if_pos' rfl]
            · rw [list_get!_set _ _ _ _ (by omega), if_pos' rfl]
            · rw [List.length_set]; exact hdl'
            · rw [List.length_set, List.length_set]; exact hssl
          · rw [if_neg' (fun h => hdl' ((vlt_len_iff _ _).mp h))]
            have hdeq : d.val = sk.val.length := by omega
            have hpush : sk.val.length < Usize.max := by scalar_tac
            step with alloc.vec.Vec.push_spec as ⟨stk1, hstk1⟩
            have hpush2 : sc.val.length < Usize.max := by rw [← hssl]; exact hpush
            step with alloc.vec.Vec.push_spec as ⟨sec1, hsec1⟩
            rw [hback, hstk1, hsec1, alloc.vec.Vec.set_val_eq]
            refine ⟨rfl, fun e he => ⟨get!_append_left _ _ _ (by omega),
              get!_append_left _ _ _ (by omega)⟩, by rw [hdeq, get!_append_last],
              by rw [hdeq, hssl, get!_append_last], by simp; omega, by simp [hssl]⟩
        · rintro ⟨fix1, stack1, second1⟩ ⟨hf1, hkeep, htop, hsec, hlen, hlen2⟩
          step as ⟨d1, hd1⟩
          step as ⟨k1, hk1⟩
          obtain ⟨hS1, hcov1⟩ := stacked_split hS hmN hfree hkeep htop hsec hlen hlen2
          refine ⟨by rw [hf1, hd1]; exact hS1, by omega,
            fun _ => ⟨fun h => (nomatch h), fun _ x hx => ?_⟩, hnext k1 false hk1⟩
          rcases hcov0 x hx with hb | hx'
          · exact Or.inl hb
          · rw [hf1, hd1]; exact Or.inr (hcov1 x hx')
      next r _ =>
        step with breaks_spec p obj c cert pins l (alloc.vec.Vec.deref fx) r hl hc ho hpins hcy
          (by unfold FixOk; rw [slice_val_deref]; exact hfl) hlL.le as ⟨b1, hb1⟩
        by_cases hb1t : b1 = true
        swap
        · rw [if_neg' hb1t, WP.spec_ok]
          exact ⟨hS, hk, fun h => (nomatch h), hfault _⟩
        rw [if_pos' hb1t]
        have hleaf : ∀ x, Good p obj c l.val x →
            CostsAtLeast p obj c l.val x ∨ Pending p sk.val sc.val d.val x := fun x hx => by
          rcases hcov0 x hx with hb | ha | hp
          · exact Or.inl hb
          · exact (hb1 hb1t x hx.1 (by rw [slice_val_deref]; exact ha) hx.2).elim
          · exact Or.inr hp
        simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
        apply WP.spec_bind (backup_spec p fx.slice (alloc.vec.Vec.deref sk) sc.slice d
          (by rw [slice_val_deref]; exact hS))
        rintro ⟨b2, s4, s5, d1⟩ ⟨hS2, -, hpend⟩
        dsimp only at hS2 hpend ⊢
        rw [slice_val_deref] at hS2 hpend
        step as ⟨k1, hk1⟩
        cases b2
        · refine ⟨hS2, by omega, fun _ => ⟨fun _ x hx => ?_, fun h => absurd h (by decide)⟩,
            hnext k1 _ hk1⟩
          rcases hleaf x hx with hb | hp
          · exact hb
          · exact absurd (hpend x hp).1 (by decide)
        · refine ⟨hS2, by omega, fun _ => ⟨fun h => absurd h (by decide), fun _ x hx => ?_⟩,
            hnext k1 _ hk1⟩
          rcases hleaf x hx with hb | hp
          · exact Or.inl hb
          · exact Or.inr (hpend x hp).2
      next b _ =>
        step with bound_holds_spec p obj c cert pins l (alloc.vec.Vec.deref fx) b hl hc ho hpins
          hcy hlL (by unfold FixOk; rw [slice_val_deref]; exact hfl)
          (by rw [slice_val_deref]; exact stacked_fixVals hS) as ⟨b2, hb2⟩
        by_cases hb2t : b2 = true
        swap
        · rw [if_neg' hb2t, WP.spec_ok]
          exact ⟨hS, hk, fun h => (nomatch h), hfault _⟩
        rw [if_pos' hb2t]
        have hleaf : ∀ x, Good p obj c l.val x →
            CostsAtLeast p obj c l.val x ∨ Pending p sk.val sc.val d.val x := fun x hx => by
          rcases hcov0 x hx with hb | ha | hp
          · exact Or.inl hb
          · exact Or.inl (hb2 hb2t x hx (by rw [slice_val_deref]; exact ha))
          · exact Or.inr hp
        simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
        apply WP.spec_bind (backup_spec p fx.slice (alloc.vec.Vec.deref sk) sc.slice d
          (by rw [slice_val_deref]; exact hS))
        rintro ⟨b3, s4, s5, d1⟩ ⟨hS2, -, hpend⟩
        dsimp only at hS2 hpend ⊢
        rw [slice_val_deref] at hS2 hpend
        step as ⟨k1, hk1⟩
        cases b3
        · refine ⟨hS2, by omega, fun _ => ⟨fun _ x hx => ?_, fun h => absurd h (by decide)⟩,
            hnext k1 _ hk1⟩
          rcases hleaf x hx with hb | hp
          · exact hb
          · exact absurd (hpend x hp).1 (by decide)
        · refine ⟨hS2, by omega, fun _ => ⟨fun h => absurd h (by decide), fun _ x hx => ?_⟩,
            hnext k1 _ hk1⟩
          rcases hleaf x hx with hb | hp
          · exact Or.inl hb
          · exact Or.inr (hpend x hp).2
    · have hS0 : Stacked p fix.val (alloc.vec.Vec.new Std.Usize).val
          (alloc.vec.Vec.new Bool).val (0#usize).val := by
        refine ⟨by rw [hfix, List.length_replicate], Nat.zero_le _, by simp,
          fun e he => absurd he (Nat.not_lt_zero _), fun e he => absurd he (Nat.not_lt_zero _),
          fun e he => absurd he (Nat.not_lt_zero _), fun n hn _ => ?_⟩
        rw [hfix, getElem!_pos _ _ (by rw [List.length_replicate]; exact hn),
          List.getElem_replicate]
      refine ⟨hS0, Nat.zero_le _, fun _ => ⟨fun h => (nomatch h), fun _ x _ => ?_⟩⟩
      exact Or.inr (Or.inl ((agreesFix_iff hS0 x).mpr fun e he => absurd he (Nat.not_lt_zero _)))
  · rintro ⟨flt, dn, k⟩ h
    rcases flt with _ | f
    · rcases dn with _ | _
      · simp
      · have hall := h rfl rfl
        by_cases hkt : k = alloc.vec.Vec.len tree
        · simpa [hkt] using hall
        · simp [hkt]
    · simp

/-- `check_optimal`'s first loop: every level's pin, the choice's level unscaled. -/
theorem pins_spec (p : ChoiceProblem) (obj : Objective) (c : Choice) (hl : Laid p c)
    (hc : Feasible p c) (ho : ObjLaid p obj) :
    check_optimal_loop0 p obj.levels c (alloc.vec.Vec.new LevelAt) 0#usize ⦃ pins =>
      PinsOk p obj c pins.val ⦄ := by
  unfold check_optimal_loop0
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec LevelAt × Std.Usize) => obj.levels.length - st.2.val)
    (fun st => st.2.val ≤ obj.levels.length ∧ st.1.val.length = st.2.val ∧
      ∀ j < st.2.val, LevelAtOk p (obj.levels.val[j]!) c 0 st.1.val[j]!)
  · rintro ⟨ps, j⟩ ⟨hj, hpl, hall⟩
    dsimp only at hj hpl hall ⊢
    unfold check_optimal_loop0.body
    by_cases hjl : j.val < obj.levels.length
    swap
    · rw [if_neg' (fun h => hjl ((vlt_len_iff _ _).mp h)), WP.spec_ok]
      exact ⟨by rw [hpl]; omega, fun j0 hj0 => hall j0 (by omega)⟩
    rw [if_pos' ((vlt_len_iff _ _).mpr hjl)]
    step with level_at_spec p obj c j 0#usize hl hc hjl (ho j.val hjl) (by scalar_tac) as
      ⟨la, hla⟩
    have hpush : ps.val.length < Usize.max := by rw [hpl]; scalar_tac
    step with alloc.vec.Vec.push_spec as ⟨ps1, hps1⟩
    step as ⟨j1, hj1⟩
    refine ⟨by omega, by rw [hps1, List.length_append, hpl, hj1]; rfl, fun j0 hj0 => ?_, by omega⟩
    rw [hps1]
    rcases Nat.lt_or_ge j0 j.val with h' | h'
    · rw [get!_append_left _ _ _ (by omega)]; exact hall j0 h'
    · have hj0 : j0 = ps.val.length := by omega
      rw [hj0, get!_append_last, hpl]
      exact hla
  · exact ⟨Nat.zero_le _, by simp, fun j hj => absurd hj (Nat.not_lt_zero _)⟩

theorem levelsAt_get (p : ChoiceProblem) (obj : Objective) (y : Choice) (j : ℕ)
    (hj : j < obj.levels.length) : (levelsAt p obj y)[j]! = levelVal p y (obj.levels.val[j]!) := by
  unfold levelsAt
  rw [getElem!_pos _ _ (by rw [List.length_map]; exact hj), List.getElem_map,
    getElem!_pos obj.levels.val j hj]

/-- `check_optimal(p, obj, c, cert)`: where it accepts a certificate for a choice `check_choice`
accepts, every rooted feasible choice prices at least as much, level by level in exact arithmetic:
no choice the problem admits is cheaper. -/
theorem check_optimal_sound (p : ChoiceProblem) (obj : Objective) (c : Choice) (cert : BranchCert)
    (hl : Laid p c) (hc : Feasible p c) :
    check_optimal p obj c cert ⦃ r => r = .Ok () → ∀ x, Feasible p x →
      LexGe (levelsAt p obj x) (levelsAt p obj c) ⦄ := by
  unfold check_optimal
  step with objective_laid_spec as ⟨bo, hbo⟩
  by_cases hbot : bo = true
  swap
  · rw [if_neg' hbot]; simp
  rw [if_pos' hbot]
  have ho := hbo hbot
  by_cases hlen : alloc.vec.Vec.len cert.levels = alloc.vec.Vec.len obj.levels
  swap
  · rw [if_neg' hlen]; simp
  rw [if_pos' hlen]
  have hlen' : cert.levels.length = obj.levels.length := by
    have := congrArg UScalar.val hlen
    rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
  step with cycles_ok_spec p c hl cert as ⟨bc, hbc⟩
  by_cases hbct : bc = true
  swap
  · rw [if_neg' hbct]; simp
  rw [if_pos' hbct]
  have hcy := hbc hbct
  apply WP.spec_bind (pins_spec p obj c hl hc ho)
  intro pins hpins
  apply WP.spec_bind (Pₘ := fun (r : Option (Std.Usize × OptimalFault) × Std.Usize) =>
    (r.1 = none ∨ 0 < r.2.val) ∧ (r.1 = none →
      ∀ j < obj.levels.length, ∀ x, Good p obj c j x → CostsAtLeast p obj c j x))
  · unfold check_optimal_loop1
    apply loop.spec_decr_nat
      (fun (st : Option (Std.Usize × OptimalFault) × Std.Usize) =>
        obj.levels.length - st.2.val + if st.1.isNone then 1 else 0)
      (fun st => st.2.val ≤ obj.levels.length ∧ (st.1 = none ∨ 0 < st.2.val) ∧ (st.1 = none →
        ∀ j < st.2.val, ∀ x, Good p obj c j x → CostsAtLeast p obj c j x))
    · rintro ⟨rj, j⟩ ⟨hj, hpos, hall⟩
      dsimp only at hj hpos hall ⊢
      unfold check_optimal_loop1.body
      rcases rj with _ | f
      swap
      · simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
          WP.spec_ok]
        exact ⟨hpos, fun h => nomatch h⟩
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      by_cases hjl : j.val < obj.levels.length
      swap
      · rw [if_neg' (fun h => hjl ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨hpos, fun _ j0 hj0 => hall rfl j0 (by omega)⟩
      rw [if_pos' ((vlt_len_iff _ _).mpr hjl)]
      step with walk_level_spec p obj c cert (alloc.vec.Vec.deref pins) j hl hc ho
        (by rw [slice_val_deref]; exact hpins) hcy hjl (by omega) as ⟨rw, hrw⟩
      step as ⟨j1, hj1⟩
      refine ⟨by omega, Or.inr (by omega), fun h j0 hj0 => ?_, by split <;> omega⟩
      rcases Nat.lt_or_ge j0 j.val with h' | h'
      · exact hall rfl j0 h'
      · rw [show j0 = j.val by omega]; exact hrw h
    · exact ⟨Nat.zero_le _, Or.inl rfl, fun _ j0 hj0 => absurd hj0 (Nat.not_lt_zero _)⟩
  · rintro ⟨rj, j⟩ ⟨hpos, hall⟩
    rcases rj with _ | ⟨at', fault⟩
    · show (ok (core.result.Result.Ok ())) ⦃ r => r = core.result.Result.Ok () →
        ∀ (x : Choice), Feasible p x → LexGe (levelsAt p obj x) (levelsAt p obj c) ⦄
      rw [WP.spec_ok]
      intro _ x hx
      apply lexGe_of (by simp [levelsAt])
      intro j0 hj0 hpre
      have hj0' : j0 < obj.levels.length := by simpa [levelsAt] using hj0
      rw [levelsAt_get p obj c j0 hj0', levelsAt_get p obj x j0 hj0']
      refine hall rfl j0 hj0' x ⟨hx, fun j hj => le_of_eq ?_⟩
      rw [← levelsAt_get p obj x j (by omega), ← levelsAt_get p obj c j (by omega)]
      exact hpre j hj
    · have hj := hpos.resolve_left (fun h => nomatch h)
      show (do
          let i2 ← j - 1#usize
          ok (core.result.Result.Err ({ level := i2, «at» := at', fault := fault } :
            OptimalRejected))) ⦃ r => r = core.result.Result.Ok () →
        ∀ (x : Choice), Feasible p x → LexGe (levelsAt p obj x) (levelsAt p obj c) ⦄
      step as ⟨i2, _⟩
      simp


/-- A choice `check_choice` accepts, with a certificate `check_optimal` accepts: no rooted feasible
choice prices below it, level by level. -/
theorem choice_optimal {p : ChoiceProblem} {obj : Objective} {c : Choice} {cert : BranchCert}
    {price : Price} (hch : check_choice p c = ok (.Ok price))
    (hopt : check_optimal p obj c cert = ok (.Ok ())) :
    ∀ x, Feasible p x → LexGe (levelsAt p obj x) (levelsAt p obj c) := by
  have h1 := check_choice_sound p c
  rw [hch, WP.spec_ok] at h1
  obtain ⟨hl, hc, -⟩ := h1 price rfl
  have h2 := check_optimal_sound p obj c cert hl hc
  rw [hopt, WP.spec_ok] at h2
  exact h2 rfl

/-! ## Calibrated work, span, and exact penalties

A fused level has one summed piece and one peak. Carry uses this construction twice.
The multiplier acts on the two analytic seconds fields, before adding the separate
exact penalty. The two fields can have different maximizing nodes.
-/

namespace Calibrated

def value (pair : F64 × F64) (extra : ℚ) : ℚ :=
  max pair.1.toRat pair.2.toRat + extra

/-- The extracted evaluator, including the IEEE rounding at both scaling sites. -/
theorem evaluator_agreement (work span scale : F64) (extra : ℚ) :
    calibrated_pair work span scale ⦃ pair =>
      value pair extra =
        max (IEEEFloat.mul work scale).toRat (IEEEFloat.mul span scale).toRat + extra ⦄ := by
  unfold calibrated_pair
  rw [WP.spec_ok]
  rfl

/-- Retained fraction after the directed margin in the linear coefficient compiler. -/
def retained : ℚ := 1 - 32 / 2 ^ 52

/-- Round-to-nearest cannot consume the directed margin in a normal binade. -/
theorem margin_le_round {q : ℚ} (hq : 0 < q)
    (hn : binary64.qmin < IEEEFloat.quantum binary64 q) :
    q * retained ≤ IEEEFloat.rounded binary64 q := by
  let u : ℚ := 2 ^ IEEEFloat.quantum binary64 q
  have hu : 0 < u := zpow_pos (by norm_num) _
  have hb : (2 : ℚ) ^ 52 * u ≤ q := by
    unfold u
    rw [IEEEFloat.two_pow_mul_zpow]
    exact IEEEFloat.two_pow_quantum_le hq hn
  have hf : (⌊q / u⌋₊ : ℚ) ≤ (IEEEFloat.rne (q / u) : ℚ) := by
    exact_mod_cast IEEEFloat.floor_le_rne (q / u)
  have hq' : q < ((IEEEFloat.rne (q / u) : ℚ) + 1) * u := by
    rw [← div_lt_iff₀ hu]
    linarith [Nat.lt_floor_add_one (q / u)]
  change q * retained ≤ (IEEEFloat.rne (q / u) : ℚ) * u
  unfold retained
  linarith

/-- Domain of a finite, nonnegative analytic component and its calibration. -/
structure Component (x s : F64) : Prop where
  valid : x.isNaN = false ∧ x.isInf = false ∧ x.sign = false
  scale : s.isNaN = false ∧ s.isInf = false ∧ s.sign = false
  positive : 0 < s.toRat
  nonnegative : 0 ≤ x.toRat
  fits : IEEEFloat.rounded binary64 (x.toRat * s.toRat) < 2 ^ (1024 : ℤ)

/-- A sum of downward coefficients is dominated by the *single* calibrated
rounding of aggregate work. The pre-scaling floors include rate division and
analytic aggregation error. Tiny coefficients may always be rounded to zero. -/
theorem coefficient_domination {x s : F64} (domain : Component x s)
    (nodes : Finset ℕ) (analytic coeff : ℕ → ℚ)
    (raw : ∑ i ∈ nodes, analytic i ≤ x.toRat)
    (directed : ∀ i ∈ nodes, coeff i ≤ analytic i * s.toRat * retained)
    (tiny : binary64.qmin < IEEEFloat.quantum binary64 (x.toRat * s.toRat) ∨
      ∀ i ∈ nodes, coeff i = 0) :
    ∑ i ∈ nodes, coeff i ≤ (IEEEFloat.mul x s).toRat := by
  have hq := mul_nonneg domain.nonnegative domain.positive.le
  have hm : IEEEFloat.mul x s = IEEEFloat.round (x.toRat * s.toRat) false := by
    obtain ⟨xn, xi, xs⟩ := domain.valid
    obtain ⟨sn, si, ss⟩ := domain.scale
    simp [IEEEFloat.mul, xn, xi, xs, sn, si, ss]
    rintro (hz | hz) <;> simp [hz, IEEEFloat.round]
  rw [hm, ((Rime.Facts.round_nonneg hq).2.2.1 domain.fits).2]
  have lower : ∑ i ∈ nodes, coeff i ≤ (x.toRat * s.toRat) * retained := by
    refine le_trans (Finset.sum_le_sum directed) ?_
    rw [← Finset.sum_mul, ← Finset.sum_mul]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right raw domain.positive.le)
      (by norm_num [retained])
  rcases tiny with hn | hz
  · rcases hq.eq_or_lt with he | hp
    · rw [← he, zero_mul] at lower
      exact le_trans lower (IEEEFloat.rounded_nonneg _)
    · exact le_trans lower (margin_le_round hp hn)
  · rw [Finset.sum_eq_zero hz]
    exact IEEEFloat.rounded_nonneg _

/-- Lifting the directed work and peak bounds through the extracted evaluator.
In chunk mode the peak floor can be zero or a dependency-path bound. -/
theorem level_domination {work span scale : F64} {pieceLo peakLo penaltyLo extra : ℚ}
    (hw : pieceLo ≤ (IEEEFloat.mul work scale).toRat)
    (hs : peakLo ≤ (IEEEFloat.mul span scale).toRat)
    (he : penaltyLo ≤ extra) :
    calibrated_pair work span scale ⦃ pair =>
      max pieceLo peakLo + penaltyLo ≤ value pair extra ⦄ := by
  apply WP.spec_mono (evaluator_agreement work span scale extra)
  intro pair hp
  rw [hp]
  exact add_le_add (max_le_max hw hs) he

/-- A checked optimum transfers to pointwise larger competitor levels,
with the returned DAG priced exactly by the incumbent arm. -/
theorem transfer {p : ChoiceProblem} {obj : Objective} {c : Choice} {cert : BranchCert}
    {price : Price} (hc : check_choice p c = ok (.Ok price))
    (ho : check_optimal p obj c cert = ok (.Ok ())) (x : Choice) (hx : Feasible p x)
    (actual : List (WithTop ℚ))
    (bound : List.Forall₂ (· ≤ ·) (levelsAt p obj x) actual) :
    LexGe actual (levelsAt p obj c) := by
  have liftLevels : ∀ {lo hi : List (WithTop ℚ)}, List.Forall₂ (· ≤ ·) lo hi →
      ∀ incumbent, LexGe lo incumbent → LexGe hi incumbent := by
    intro lo hi rel
    induction rel with
    | nil => intro _ _; exact True.intro
    | cons hle _ ih =>
      intro incumbent
      cases incumbent with
      | nil => intro _; exact True.intro
      | cons b bs =>
        simp only [LexGe]
        rintro (hlt | ⟨he, tail⟩)
        · exact Or.inl (lt_of_lt_of_le hlt hle)
        · rcases hle.eq_or_lt with eq | lt
          · exact Or.inr ⟨eq.symm.trans he, ih bs tail⟩
          · exact Or.inl (lt_of_eq_of_lt he.symm lt)
  exact liftLevels bound _ (choice_optimal hc ho x hx)

end Calibrated

end Rime.Algebra
