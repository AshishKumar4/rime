import Rime.Algebra.Choice

/-!
# A solver's extraction choice, certified optimal: what it means

The caller states an extraction problem and how a choice's price is minimized, level by level
(`Objective`: each level the largest of some summed values and a peak, plus an added sum). An
untrusted solver answers with a choice `check_choice` accepts and a branch certificate.
`check_optimal_sound` (`Rime.Algebra.OptimalCheck`): where `check_optimal` accepts it, every rooted
feasible choice (`Feasible`) prices, level by level in exact arithmetic, at least as much as the
solver's (`LexGe`): no choice the problem admits is cheaper.

This file states a choice's levels exactly, the rows every rooted feasible choice satisfies, and
why a level-by-level guarantee gives the lexicographic one.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')

namespace Rime.Algebra

open validate.kernel validate.replay validate.choice validate.optimal

/-! ## What a choice's levels are worth -/

/-- Node `n` is taken by choice `x`: its class chose it. -/
def Taken (p : ChoiceProblem) (x : Choice) (n : ℕ) : Prop :=
  chosenAt x (p.node_owner.val[n]!).val = some n

instance (p : ChoiceProblem) (x : Choice) (n : ℕ) : Decidable (Taken p x n) := by
  unfold Taken; infer_instance

/-- Node `n`'s summed value `k` and max value `k`. -/
def sumE (p : ChoiceProblem) (n k : ℕ) : F64 := (p.sums.val[n]!).val[k]!

def maxE (p : ChoiceProblem) (n k : ℕ) : F64 := (p.maxes.val[n]!).val[k]!

/-- `1` where `x` takes node `n`, else `0`. -/
def tk (p : ChoiceProblem) (x : Choice) (n : ℕ) : ℚ := if Taken p x n then 1 else 0

/-- Summed value `k` over the nodes `x` takes, where each is finite. -/
def sumQ (p : ChoiceProblem) (x : Choice) (k : ℕ) : ℚ :=
  ∑ n ∈ Finset.range p.node_owner.length, tk p x n * (sumE p n k).toRat

/-- Summed value `k` over the nodes `x` takes, exactly: infinite where one of them is. -/
def sumAt (p : ChoiceProblem) (x : Choice) (k : ℕ) : WithTop ℚ :=
  if ∃ n < p.node_owner.length, Taken p x n ∧ (sumE p n k).isInf then ⊤ else (sumQ p x k : ℚ)

/-- The nodes `x` chooses, in class order. -/
def chosenNodes (x : Choice) : List ℕ := chosenUpTo x x.chosen.length

/-- The largest of `0` and max value `k` of the nodes `x` chooses, where each is finite. -/
def peakQ (p : ChoiceProblem) (x : Choice) (k : ℕ) : ℚ :=
  (chosenNodes x).foldl (fun b m => max b (maxE p m k).toRat) 0

/-- The largest of `0` and max value `k` of the nodes `x` chooses, exactly. -/
def peakAt (p : ChoiceProblem) (x : Choice) (k : ℕ) : WithTop ℚ :=
  if ∃ m ∈ chosenNodes x, (maxE p m k).isInf then ⊤ else (peakQ p x k : ℚ)

/-- Level `lv`'s value at `x`: the largest of its pieces' sums and its peak (or `0`), plus its
added sum. -/
def levelVal (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) : WithTop ℚ :=
  (lv.pieces.val.map fun q => sumAt p x q.val).foldl max
      (match lv.peak with | some k => peakAt p x k.val | none => 0) +
    match lv.added with | some a => sumAt p x a.val | none => 0

/-- The objective's levels at `x`, in order. -/
def levelsAt (p : ChoiceProblem) (obj : Objective) (x : Choice) : List (WithTop ℚ) :=
  obj.levels.val.map (levelVal p x)

/-- `a` is lexicographically at least `b`. -/
def LexGe : List (WithTop ℚ) → List (WithTop ℚ) → Prop
  | [], _ => True
  | _, [] => True
  | a :: xs, b :: ys => b < a ∨ (a = b ∧ LexGe xs ys)

/-- Levels each at least the other's wherever the earlier ones are equal are lexicographically at
least them. -/
theorem lexGe_of : ∀ {xs ys : List (WithTop ℚ)}, xs.length = ys.length →
    (∀ l < xs.length, (∀ j < l, xs[j]! = ys[j]!) → ys[l]! ≤ xs[l]!) → LexGe xs ys
  | [], _, _, _ => trivial
  | _ :: _, [], h, _ => by simp at h
  | a :: xs, b :: ys, hlen, h => by
    have h0 : b ≤ a := by simpa using h 0 (by simp) (fun j hj => absurd hj (Nat.not_lt_zero _))
    rcases lt_or_eq_of_le h0 with hlt | heq
    · exact Or.inl hlt
    refine Or.inr ⟨heq.symm, lexGe_of (by simpa using hlen) fun l hl hpre => ?_⟩
    have := h (l + 1) (by simpa using hl) fun j hj => by
      rcases j with _ | j
      · simpa using heq.symm
      · simpa using hpre j (by omega)
    simpa using this

/-! ## Feasible choices' prices -/

/-- A feasible choice chooses exactly the nodes it takes. -/
theorem mem_chosenNodes {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) (m : ℕ) :
    m ∈ chosenNodes x ↔ Taken p x m := by
  unfold chosenNodes chosenUpTo
  rw [List.take_of_length_le (le_of_eq rfl), List.mem_filterMap]
  constructor
  · rintro ⟨o, ho, hom⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
    have hc : chosenAt x i = some m := by
      unfold chosenAt
      rw [getElem!_pos x.chosen.val i hi]
      exact hom
    obtain ⟨-, howner, -⟩ := (hx.1 i m hc)
    unfold Taken
    rw [howner]
    exact hc
  · intro h
    unfold Taken chosenAt at h
    have hi : (p.node_owner.val[m]!).val < x.chosen.val.length := by
      by_contra hge
      rw [getElem!_neg x.chosen.val _ hge] at h
      simp at h
    refine ⟨x.chosen.val[(p.node_owner.val[m]!).val], List.getElem_mem hi, ?_⟩
    rw [← getElem!_pos x.chosen.val _ hi]
    exact h

/-- The prices of the nodes a feasible choice takes. -/
theorem taken_priced {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {m : ℕ}
    (h : Taken p x m) : PricedOk p m :=
  (hx.1 _ m h).2.2.1

theorem zero64_facts : (F64.ofBits 0#64).isNaN = false ∧ (F64.ofBits 0#64).isInf = false ∧
    (F64.ofBits 0#64).toRat = 0 := by
  refine ⟨by decide, by decide, ?_⟩
  rw [Rime.Facts.toRat_count, Rime.Facts.count_zero _ (by decide)]
  simp

/-- A datum at least `+0`: no NaN, `+∞` where infinite, and worth no less than zero where finite. -/
theorem nonneg_facts {v : F64} (h : F64.ofBits 0#64 ≤ v) :
    v.isNaN = false ∧ (v.isInf = true → v.sign = false) ∧
      (v.isInf = false → 0 ≤ v.toRat) := by
  obtain ⟨hzn, hzi, hzr⟩ := zero64_facts
  change IEEEFloat.le _ v = true at h
  unfold IEEEFloat.le IEEEFloat.lt at h
  by_cases hn : v.isNaN = true
  · simp [hn] at h
  rw [Bool.not_eq_true] at hn
  refine ⟨hn, fun hi => ?_, fun hi => ?_⟩
  · simpa [hn, hzn, hzi, hi] using h
  · simp only [hn, hzn, hi, hzi, Bool.or_false, Bool.false_eq_true, ↓reduceIte, hzr] at h
    simpa using h

/-- Each entry of a sum or max value a feasible choice takes is no NaN, `+∞` where infinite, and
no less than zero where finite. -/
theorem sum_entry_facts {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {m k : ℕ}
    (h : Taken p x m) (hk : k < (p.sums.val[m]!).length) :
    (sumE p m k).isNaN = false ∧ ((sumE p m k).isInf = true → (sumE p m k).sign = false) ∧
      ((sumE p m k).isInf = false → 0 ≤ (sumE p m k).toRat) :=
  nonneg_facts ((taken_priced hx h).1 _ (by unfold sumE; exact get_mem _ _ hk))

theorem max_entry_facts {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {m k : ℕ}
    (h : Taken p x m) (hk : k < (p.maxes.val[m]!).length) :
    (maxE p m k).isNaN = false ∧ ((maxE p m k).isInf = true → (maxE p m k).sign = false) ∧
      ((maxE p m k).isInf = false → 0 ≤ (maxE p m k).toRat) :=
  nonneg_facts ((taken_priced hx h).2 _ (by unfold maxE; exact get_mem _ _ hk))

/-! ## Finite levels -/

theorem le_foldl_max {α : Type} [LinearOrder α] :
    ∀ (l : List α) (a : α), a ≤ l.foldl max a ∧ ∀ e ∈ l, e ≤ l.foldl max a
  | [], _ => ⟨le_rfl, fun _ h => absurd h (List.not_mem_nil)⟩
  | b :: l, a => by
    obtain ⟨h1, h2⟩ := le_foldl_max l (max a b)
    refine ⟨le_trans (le_max_left a b) h1, fun e he => ?_⟩
    rcases List.mem_cons.mp he with rfl | he
    · exact le_trans (le_max_right a e) h1
    · exact h2 e he

theorem foldl_max_le {α : Type} [LinearOrder α] :
    ∀ (l : List α) (a c : α), a ≤ c → (∀ e ∈ l, e ≤ c) → l.foldl max a ≤ c
  | [], _, _, ha, _ => ha
  | b :: l, a, c, ha, hl => foldl_max_le l (max a b) c
      (max_le ha (hl b List.mem_cons_self)) fun e he => hl e (List.mem_cons_of_mem _ he)

theorem foldl_max_coe : ∀ (l : List ℚ) (a : ℚ),
    (l.map WithTop.some).foldl max (WithTop.some a) = WithTop.some (l.foldl max a)
  | [], _ => rfl
  | b :: l, a => by
    have hm : max (WithTop.some a) (WithTop.some b) = WithTop.some (max a b) :=
      (WithTop.coe_max a b).symm
    rw [List.map_cons, List.foldl_cons, hm]
    exact foldl_max_coe l (max a b)

theorem sumAt_coe {p : ChoiceProblem} {x : Choice} {k : ℕ} (h : sumAt p x k ≠ ⊤) :
    sumAt p x k = (sumQ p x k : WithTop ℚ) ∧
      ∀ n < p.node_owner.length, Taken p x n → (sumE p n k).isInf = false := by
  unfold sumAt at h ⊢
  split_ifs at h ⊢ with hc
  · exact absurd rfl h
  · push Not at hc
    exact ⟨rfl, fun n hn ht => Bool.eq_false_iff.mpr (hc n hn ht)⟩

theorem peakAt_coe {p : ChoiceProblem} {x : Choice} {k : ℕ} (h : peakAt p x k ≠ ⊤) :
    peakAt p x k = (peakQ p x k : WithTop ℚ) ∧
      ∀ m ∈ chosenNodes x, (maxE p m k).isInf = false := by
  unfold peakAt at h ⊢
  split_ifs at h ⊢ with hc
  · exact absurd rfl h
  · push Not at hc
    exact ⟨rfl, fun m hm => Bool.eq_false_iff.mpr (hc m hm)⟩

theorem peakQ_eq (p : ChoiceProblem) (x : Choice) (k : ℕ) :
    peakQ p x k = ((chosenNodes x).map fun m => (maxE p m k).toRat).foldl max 0 := by
  unfold peakQ
  rw [List.foldl_map]

theorem peakQ_nonneg (p : ChoiceProblem) (x : Choice) (k : ℕ) : 0 ≤ peakQ p x k := by
  rw [peakQ_eq]
  exact (le_foldl_max _ _).1

/-- A level's pieces, peak and added sum, where they are finite: its value is the largest of the
pieces' sums and the peak (or zero), plus the added sum. -/
def levelQ (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) : ℚ :=
  (lv.pieces.val.map fun q => sumQ p x q.val).foldl max
      (match lv.peak with | some k => peakQ p x k.val | none => 0) +
    match lv.added with | some a => sumQ p x a.val | none => 0

/-- A level whose pieces', peak's and added sum's values are their rationals' is its rationals'
level. -/
theorem levelVal_eq_of {p : ChoiceProblem} {x : Choice} {lv : LevelSpec}
    (hpieces : ∀ q ∈ lv.pieces.val, sumAt p x q.val = (sumQ p x q.val : WithTop ℚ))
    (hpeak : ∀ k, lv.peak = some k → peakAt p x k.val = (peakQ p x k.val : WithTop ℚ))
    (hadded : ∀ a, lv.added = some a → sumAt p x a.val = (sumQ p x a.val : WithTop ℚ)) :
    levelVal p x lv = (levelQ p x lv : WithTop ℚ) := by
  unfold levelVal levelQ
  have hmap : (lv.pieces.val.map fun q => sumAt p x q.val) =
      (lv.pieces.val.map fun q => sumQ p x q.val).map WithTop.some := by
    rw [List.map_map]
    exact List.map_congr_left fun q hq => hpieces q hq
  have hinitq : (match lv.peak with | some k => peakAt p x k.val | none => 0) =
      WithTop.some (match lv.peak with | some k => peakQ p x k.val | none => 0) := by
    cases hk : lv.peak with
    | none => rfl
    | some k => exact hpeak k hk
  have haddq : (match lv.added with | some a => sumAt p x a.val | none => 0) =
      WithTop.some (match lv.added with | some a => sumQ p x a.val | none => 0) := by
    cases ha : lv.added with
    | none => rfl
    | some a => exact hadded a ha
  rw [hmap, hinitq, foldl_max_coe, haddq, ← WithTop.coe_add]

/-- A finite level is the rationals' level, its pieces, peak and added sum each finite. -/
theorem levelVal_coe {p : ChoiceProblem} {x : Choice} {lv : LevelSpec}
    (h : levelVal p x lv ≠ ⊤) :
    levelVal p x lv = (levelQ p x lv : WithTop ℚ) ∧
      (∀ q ∈ lv.pieces.val, sumAt p x q.val ≠ ⊤) ∧
      (∀ k, lv.peak = some k → peakAt p x k.val ≠ ⊤) ∧
      (∀ a, lv.added = some a → sumAt p x a.val ≠ ⊤) := by
  unfold levelVal at h
  obtain ⟨hF, hA⟩ := WithTop.add_ne_top.mp h
  have hinit : (match lv.peak with | some k => peakAt p x k.val | none => 0) ≠ ⊤ :=
    fun e => hF (top_le_iff.mp (e ▸ (le_foldl_max _ _).1))
  have hpieces : ∀ q ∈ lv.pieces.val, sumAt p x q.val ≠ ⊤ := fun q hq e =>
    hF (top_le_iff.mp (e ▸ (le_foldl_max _ _).2 _ (List.mem_map_of_mem hq)))
  have hpeak : ∀ k, lv.peak = some k → peakAt p x k.val ≠ ⊤ := by
    intro k hk; rw [hk] at hinit; exact hinit
  have hadded : ∀ a, lv.added = some a → sumAt p x a.val ≠ ⊤ := by
    intro a ha; rw [ha] at hA; exact hA
  refine ⟨levelVal_eq_of (fun q hq => (sumAt_coe (hpieces q hq)).1)
    (fun k hk => (peakAt_coe (hpeak k hk)).1) (fun a ha => (sumAt_coe (hadded a ha)).1),
    hpieces, hpeak, hadded⟩

theorem foldl_max_mem {α : Type} [LinearOrder α] :
    ∀ (l : List α) (a : α), l.foldl max a = a ∨ l.foldl max a ∈ l
  | [], _ => Or.inl rfl
  | b :: l, a => by
    rcases foldl_max_mem l (max a b) with h | h
    · rw [List.foldl_cons, h]
      rcases max_choice a b with hm | hm
      · exact Or.inl hm
      · exact Or.inr (by rw [hm]; exact List.mem_cons_self)
    · exact Or.inr (List.mem_cons_of_mem _ h)

/-- Component `j` of level `lv` at `x`, where finite: piece `q`'s sum (`some q`) or the rest, the
peak (zero where the level has none); each plus the added sum. -/
def compQ (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) : Option ℕ → ℚ
  | some q => sumQ p x (lv.pieces.val[q]!).val +
      match lv.added with | some a => sumQ p x a.val | none => 0
  | none => (match lv.peak with | some k => peakQ p x k.val | none => 0) +
      match lv.added with | some a => sumQ p x a.val | none => 0

/-- A level's component: one of its pieces, or the rest. -/
def CompIn (lv : LevelSpec) : Option ℕ → Prop
  | some q => q < lv.pieces.length
  | none => True

/-- Every component is at most the level. -/
theorem compQ_le_levelQ (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) (j : Option ℕ)
    (hj : CompIn lv j) : compQ p x lv j ≤ levelQ p x lv := by
  have hle := le_foldl_max (lv.pieces.val.map fun q => sumQ p x q.val)
    (match lv.peak with | some k => peakQ p x k.val | none => 0)
  cases j with
  | none =>
    simp only [compQ, levelQ]
    linarith [hle.1]
  | some q =>
    simp only [compQ, levelQ]
    have hq : q < lv.pieces.val.length := hj
    have hmem : sumQ p x (lv.pieces.val[q]!).val ∈
        lv.pieces.val.map fun q => sumQ p x q.val := by
      refine List.mem_map.mpr ⟨lv.pieces.val[q]!, ?_, rfl⟩
      rw [getElem!_pos lv.pieces.val q hq]
      exact List.getElem_mem hq
    linarith [hle.2 _ hmem]

/-- The level is one of its components. -/
theorem levelQ_comp (p : ChoiceProblem) (x : Choice) (lv : LevelSpec) :
    ∃ j, CompIn lv j ∧ compQ p x lv j = levelQ p x lv := by
  unfold levelQ
  rcases foldl_max_mem (lv.pieces.val.map fun q => sumQ p x q.val)
      (match lv.peak with | some k => peakQ p x k.val | none => 0) with h | h
  · exact ⟨none, trivial, by simp only [compQ]; rw [h]⟩
  · obtain ⟨q', hq', hqv⟩ := List.mem_map.mp h
    obtain ⟨q, hq, rfl⟩ := List.mem_iff_getElem.mp hq'
    refine ⟨some q, hq, ?_⟩
    simp only [compQ]
    rw [getElem!_pos lv.pieces.val q hq, hqv]

/-! ## Rows every rooted feasible choice satisfies -/

/-- A class takes one node at most. -/
theorem taken_unique {p : ChoiceProblem} {x : Choice} {n m : ℕ} (hn : Taken p x n)
    (hm : Taken p x m) (h : (p.node_owner.val[n]!).val = (p.node_owner.val[m]!).val) : n = m := by
  unfold Taken at hn hm
  rw [h, hm] at hn
  exact (Option.some.inj hn).symm

/-- A taken class's node is one of its own nodes. -/
theorem taken_of_chosen {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {k m : ℕ}
    (h : chosenAt x k = some m) :
    m < p.node_owner.length ∧ (p.node_owner.val[m]!).val = k ∧ Taken p x m := by
  obtain ⟨hm, ho, -, -⟩ := hx.1 k m h
  exact ⟨hm, ho, by unfold Taken; rw [ho]; exact h⟩

/-- A taken class takes one of its nodes. -/
theorem class_taken {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {k : ℕ}
    (h : (chosenAt x k).isSome) :
    ∃ m < p.node_owner.length, (p.node_owner.val[m]!).val = k ∧ Taken p x m := by
  obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp h
  obtain ⟨h1, h2, h3⟩ := taken_of_chosen hx hm
  exact ⟨m, h1, h2, h3⟩

/-- Every root's class takes a node. -/
theorem root_taken {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {r : Std.Usize}
    (hr : r ∈ p.roots.val) :
    ∃ m < p.node_owner.length, (p.node_owner.val[m]!).val = r.val ∧ Taken p x m :=
  class_taken hx (hx.2.1 r hr)

/-- A taken node's every class read takes a node. -/
theorem closure_taken {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {a d : ℕ}
    (ha : Taken p x a) (hd : d ∈ kidsOf p a) :
    ∃ m < p.node_owner.length, (p.node_owner.val[m]!).val = d ∧ Taken p x m :=
  class_taken hx ((hx.1 _ a ha).2.2.2 d hd).1

/-- No cut is taken whole. -/
theorem cut_untaken {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) {q : ℕ}
    (hq : q + 1 < p.cut_indptr.length) :
    ∃ m ∈ spanOf p.cut_indptr p.cut_nodes.val q, ¬ Taken p x m.val :=
  hx.2.2.2 q hq

/-- Nodes each reading the class of the next, the last the first's, are not all taken. -/
theorem cycle_untaken {p : ChoiceProblem} {x : Choice} (hx : Feasible p x) (L : List ℕ)
    (hne : L ≠ [])
    (hreads : ∀ j < L.length,
      (p.node_owner.val[L[(j + 1) % L.length]!]!).val ∈ kidsOf p L[j]!) :
    ∃ m ∈ L, ¬ Taken p x m := by
  by_contra hall
  push Not at hall
  have hlen : 0 < L.length := List.length_pos_of_ne_nil hne
  have htk : ∀ j < L.length, Taken p x L[j]! := fun j hj =>
    hall _ (by rw [getElem!_pos L j hj]; exact List.getElem_mem hj)
  let o : ℕ → ℕ := fun j => (p.node_owner.val[L[j % L.length]!]!).val
  have hstep : ∀ j, Reads p x (o j) (o (j + 1)) := by
    intro j
    have hj := Nat.mod_lt j hlen
    refine ⟨L[j % L.length]!, htk _ hj, ?_⟩
    have := hreads (j % L.length) hj
    rwa [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod] at this
  have hpath : ∀ j, Relation.TransGen (Reads p x) (o 0) (o (j + 1)) := by
    intro j
    induction j with
    | zero => exact .single (hstep 0)
    | succ j ih => exact ih.tail (hstep (j + 1))
  have hback := hpath (L.length - 1)
  rw [Nat.sub_add_cancel hlen] at hback
  have ho : o L.length = o 0 := by
    show (p.node_owner.val[L[L.length % L.length]!]!).val =
      (p.node_owner.val[L[0 % L.length]!]!).val
    rw [Nat.mod_self, Nat.zero_mod]
  rw [ho] at hback
  exact feasible_acyclic hx _ hback

/-! ## The peak as the checker keeps it -/

/-- `keepMax` stays at `+∞`. -/
theorem keepMax_fold_inf : ∀ (L : List F64) (b : F64), b.isInf = true → b.sign = false →
    L.foldl keepMax b = b
  | [], _, _, _ => rfl
  | x :: L, b, hi, hs => by
    have hk : keepMax b x = b := by
      unfold keepMax
      have hnlt : ¬ b < x := by
        show ¬ b.lt x = true
        unfold IEEEFloat.lt
        split_ifs <;> simp_all
      rw [if_neg' hnlt]
    rw [List.foldl_cons, hk]
    exact keepMax_fold_inf L b hi hs

/-- Keeping the larger of data none NaN and none `-∞`, from a finite start, where it ends finite:
every datum was finite, and it ends at the rationals' largest. -/
theorem keepMax_fold : ∀ (L : List F64) (b : F64), b.isNaN = false → b.isInf = false →
    (∀ x ∈ L, x.isNaN = false ∧ (x.isInf = true → x.sign = false)) →
    (L.foldl keepMax b).isInf = false →
    (∀ x ∈ L, x.isInf = false) ∧
      (L.foldl keepMax b).toRat = L.foldl (fun r x => max r x.toRat) b.toRat
  | [], _, _, _, _, _ => ⟨fun _ h => absurd h List.not_mem_nil, rfl⟩
  | x :: L, b, hbn, hbi, hL, hfin => by
    obtain ⟨hxn, hxs⟩ := hL x List.mem_cons_self
    rw [List.foldl_cons] at hfin ⊢
    by_cases hxi : x.isInf = true
    · have hk : keepMax b x = x := by
        unfold keepMax
        have hlt : b < x := by
          show b.lt x = true
          unfold IEEEFloat.lt
          simp [hbn, hxn, hbi, hxi, hxs hxi]
        rw [if_pos' hlt]
      rw [hk, keepMax_fold_inf L x hxi (hxs hxi)] at hfin
      rw [hxi] at hfin
      exact absurd hfin (by decide)
    · have hxi' : x.isInf = false := Bool.eq_false_iff.mpr hxi
      have hlt : b < x ↔ b.toRat < x.toRat := by
        show b.lt x = true ↔ _
        unfold IEEEFloat.lt
        simp [hbn, hxn, hbi, hxi']
      have hkr : (keepMax b x).toRat = max b.toRat x.toRat := by
        unfold keepMax
        by_cases h : b < x
        · rw [if_pos' h, max_eq_right (le_of_lt (hlt.mp h))]
        · rw [if_neg' h, max_eq_left (not_lt.mp fun h' => h (hlt.mpr h'))]
      have hkn : (keepMax b x).isNaN = false := by unfold keepMax; split <;> assumption
      have hki : (keepMax b x).isInf = false := by unfold keepMax; split <;> assumption
      obtain ⟨hall, hr⟩ := keepMax_fold L (keepMax b x) hkn hki
        (fun y hy => hL y (List.mem_cons_of_mem _ hy)) hfin
      refine ⟨fun y hy => ?_, by rw [hr, hkr, List.foldl_cons]⟩
      rcases List.mem_cons.mp hy with rfl | hy
      · exact hxi'
      · exact hall y hy

/-- A feasible choice's finite peak: no chosen node's value is infinite, and it is worth the
largest of `0` and theirs. -/
theorem maxOf_peakQ {p : ChoiceProblem} {c : Choice} (hc : Feasible p c) (hl : Laid p c) {k : ℕ}
    (hk : k < p.max_width.val) (h : (maxOf p c k).isInf = false) :
    (∀ m ∈ chosenNodes c, (maxE p m k).isInf = false) ∧ (maxOf p c k).toRat = peakQ p c k := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, hml, hmrows⟩ := hl
  have hmsl : p.maxes.length = p.maxes.val.length := rfl
  have hmap : maxesUpTo p c k c.chosen.length = (chosenNodes c).map fun m => maxE p m k := rfl
  obtain ⟨hzn, hzi, hzr⟩ := zero64_facts
  have hel : ∀ x ∈ (chosenNodes c).map (fun m => maxE p m k),
      x.isNaN = false ∧ (x.isInf = true → x.sign = false) := by
    intro x hx
    obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hx
    have htk := (mem_chosenNodes hc m).mp hm
    have hmN : m < p.node_owner.length := (taken_of_chosen hc htk).1
    have hrow : (p.maxes.val[m]!).length = p.max_width.val :=
      hmrows _ (get_mem _ _ (by omega))
    have hf := max_entry_facts hc htk (k := k) (by rw [hrow]; exact hk)
    exact ⟨hf.1, hf.2.1⟩
  unfold maxOf at h ⊢
  rw [hmap] at h ⊢
  obtain ⟨hall, hr⟩ := keepMax_fold _ _ hzn hzi hel h
  refine ⟨fun m hm => hall _ (List.mem_map_of_mem hm), ?_⟩
  rw [hr, hzr, List.foldl_map]
  rfl

end Rime.Algebra
