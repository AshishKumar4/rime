import Rime.Algebra.Phase

/-!
# A replayed certificate's claims hold in every model of its rules and seeds

The caller states what is to be proved: a term arena anchored to its frozen job, the seeds it
vouches for, and the claims that each source term agrees with the term extracted for it. An
equational certificate supplies only steps, citing the rows of one static rule table and the
statement's seeds, and the step proving each claim; `check_cert` recomputes every step's conclusion.
`check_cert_sound`: whatever a model of agreement makes of the statement's terms — a relation per
level that is an equivalence, coarser at each looser level and a congruence (real agreement lifted
only through operands an operator reads for their real value, given the operands' dtypes by the
statement's typing and the never-zero facts concluded of them), and facts that survive agreement up
to the level the table gives them — if every row of the table is sound in it and every seed holds in
it, every claim `check_cert` accepts holds in it at the level it reports.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel validate.replay

/-! ## Levels -/

/-- A level's place in the order of looseness. -/
def rankL : Level → ℕ
  | .Exact => 0
  | .Reorders => 1
  | .Bounded => 2
  | .TokenSymbolic => 3
  | .ChunkAlgebraic => 4

/-- The looser of two levels. -/
def joinL (a b : Level) : Level := if rankL a < rankL b then b else a

instance : Inhabited Level := ⟨.Exact⟩
instance : Inhabited Guard := ⟨.Eq⟩
instance : Inhabited Pat := ⟨.Var⟩
instance : Inhabited Head := ⟨.Union⟩
instance : Inhabited Seed := ⟨.Union .Exact⟩

theorem rankL_join_left (a b : Level) : rankL a ≤ rankL (joinL a b) := by
  unfold joinL; split <;> omega

theorem rankL_join_right (a b : Level) : rankL b ≤ rankL (joinL a b) := by
  unfold joinL; split <;> omega

theorem rankL_join_le {a b c : Level} (ha : rankL a ≤ rankL c) (hb : rankL b ≤ rankL c) :
    rankL (joinL a b) ≤ rankL c := by
  unfold joinL; split <;> omega

/-! ## The table, as lists -/

/-- Span `r` of the entries `xs` under the index array `ip`. -/
def spanOf {α : Type} (ip : alloc.vec.Vec Std.Usize) (xs : List α) (r : ℕ) : List α :=
  (xs.drop (ip.val[r]!.val)).take (ip.val[r + 1]!.val - ip.val[r]!.val)

/-- Row `r`'s pattern nodes. -/
def rowPats (t : RuleTable) (r : ℕ) : List Pat := spanOf t.pat_rows t.pats.val r

/-- Pattern node `g`'s children (row numbers). -/
def patKids (t : RuleTable) (g : ℕ) : List ℕ :=
  (spanOf t.pat_indptr t.pat_children.val g).map (·.val)

/-- Row `r`'s guards, each with its arguments (row numbers). -/
def rowGuards (t : RuleTable) (r : ℕ) : List (Guard × List ℕ) :=
  (List.range (t.guard_rows.val[r + 1]!.val - t.guard_rows.val[r]!.val)).map fun j =>
    let g := t.guard_rows.val[r]!.val + j
    (t.guards.val[g]!, (spanOf t.guard_indptr t.guard_args.val g).map (·.val))

/-- Row `r`'s head arguments (row numbers). -/
def rowHeads (t : RuleTable) (r : ℕ) : List ℕ :=
  (spanOf t.head_indptr t.head_args.val r).map (·.val)

/-- String `s` of a string table. -/
def strOf (bytes : alloc.vec.Vec Std.U8) (ip : alloc.vec.Vec Std.Usize) (s : ℕ) : List ℕ :=
  (spanOf ip bytes.val s).map (·.val)

/-- Whether a term's operator is a pattern's: a string by its bytes (each in its own table), any
other by its value. -/
def opMatches (stmt : Statement) (t : RuleTable) (got want : CheckedOp) : Prop :=
  match got, want with
  | .StrLit a, .StrLit b =>
    strOf stmt.terms.str_bytes stmt.terms.str_indptr a.val = strOf t.str_bytes t.str_indptr b.val
  | _, _ => got = want

/-- An integer atom's value. -/
def intAt (stmt : Statement) (m : ℕ) : Option ℤ :=
  match stmt.terms.ops.val[m]? with
  | some (.IntLit v) => some v.val
  | _ => none

/-- A vector of integer atoms' values. -/
def intsAt (stmt : Statement) (m : ℕ) : Option (List ℤ) :=
  match stmt.terms.ops.val[m]? with
  | some .VecEmpty => some []
  | some .VecOf => (childrenOf stmt.terms m).mapM (intAt stmt)
  | _ => none

/-- Whether a primitive holds of the atoms at `args` (egglog's `i64` arithmetic, exact). -/
def PrimHolds (stmt : Statement) : PrimId → List ℕ → Prop
  | .Add, [a, b, c] => ∃ x y z, intAt stmt a = some x ∧ intAt stmt b = some y ∧
      intAt stmt c = some z ∧ z = x + y ∧ Std.I64.min ≤ x + y ∧ x + y ≤ Std.I64.max
  | .Sub, [a, b, c] => ∃ x y z, intAt stmt a = some x ∧ intAt stmt b = some y ∧
      intAt stmt c = some z ∧ z = x - y ∧ Std.I64.min ≤ x - y ∧ x - y ≤ Std.I64.max
  | .Max, [a, b, c] => ∃ x y, intAt stmt a = some x ∧ intAt stmt b = some y ∧
      intAt stmt c = some (max x y)
  | .Le, [a, b] => ∃ x y, intAt stmt a = some x ∧ intAt stmt b = some y ∧ x ≤ y
  | .VecLength, [v, n] => ∃ xs, intsAt stmt v = some xs ∧ intAt stmt n = some xs.length
  | .VecRemove, [v, i, out] => ∃ xs k, intsAt stmt v = some xs ∧ intAt stmt i = some k ∧
      0 ≤ k ∧ k < xs.length ∧ intsAt stmt out = some (xs.eraseIdx k.toNat)
  | .VecGet, [v, i, out] => ∃ xs k, intsAt stmt v = some xs ∧ intAt stmt i = some k ∧
      0 ≤ k ∧ k < xs.length ∧ intAt stmt out = some xs[k.toNat]!
  | _, _ => False

theorem getElem!_map_of_lt {α β : Type} [Inhabited α] [Inhabited β] (f : α → β) {l : List α}
    {n : ℕ} (h : n < l.length) : (l.map f)[n]! = f l[n]! := by
  rw [getElem!_pos _ n (by simp; exact h), getElem!_pos l n h, List.getElem_map]

theorem getElem!_map_val {l : List Std.Usize} {n : ℕ} (h : n < l.length) :
    (l.map (·.val))[n]! = l[n]!.val := by
  rw [getElem!_pos _ n (by simp; exact h), getElem!_pos l n h, List.getElem_map]

/-! ## Models -/

/-- Whether a dtype kind is real: boolean, integer or float, not complex. -/
def realKind : Option DtypeKind → Bool
  | some .Bool | some .Int | some .Uint | some .Float => true
  | _ => false

/-- Whether a checked node's type is a term of a real dtype under a statement's sorting. -/
def realTy : Sorting → NodeType → Bool
  | .Term c, .Term a => realKind (kindAt c a.dtype.val)
  | _, _ => false

/-- Node `n` of the statement is a term of a real dtype by the typing of its frozen job. -/
def RealAt (stmt : Statement) (n : ℕ) : Prop :=
  match stmt.sorting with
  | .Term c => ∃ tys, TermTyped stmt.terms c tys ∧ ∃ a, tys[n]? = some (.term a) ∧
      realKind (kindAt c a.2) = true
  | .Lang _ => False

/-- Node `n` is an `integer_pow` whose frozen exponent is nonnegative (a polynomial in its base): its
second child an integer atom naming a parameter entry of the statement's contract whose `y` is at
least zero. -/
def WholeAt (stmt : Statement) (n : ℕ) : Prop :=
  ∃ c, stmt.sorting = .Term c ∧ stmt.terms.ops.val[n]? = some (.TermUnary .IntegerPow) ∧
    ∃ x q v k pc, childrenOf stmt.terms n = [x, q] ∧ intAt stmt q = some v ∧
      idx v c.params.length = some k ∧ c.params.val[k]? = some pc ∧ 0 ≤ pc.exponent.val

/-- Whether operator `op`'s result keeps its real value when operand `j` changes for one equal to it
in the reals, given whether both operands are of a real dtype (`real`), whether the operand is never
zero (`nz`) and whether `op` is an `integer_pow` with a nonnegative exponent (`whole`): only where
`op` reads no more of that operand than its real value, so neither a zero's sign nor the side of a
complex branch cut (`respects_reals`): the contracted `fadd`, `fsub`, `fmul` as `add`, `sub`,
`mul`; a derived walk's `rescale`, its exponential of the operands' difference. Not a derivation's
phase markers: a walk's step reads the state carried across tiles and its operand's role. -/
def respectsReals : CheckedOp → ℕ → Bool → Bool → Bool → Bool → Bool
  | .TermBinary p, j, real, nz, nnz, _ =>
    let zeroSafe := nz || (real && nnz)
    match p with
    | .Add | .Sub | .Mul | .Max | .Min | .Fadd | .Fsub | .Fmul | .Rescale => true
    | .Div => j != 1 || zeroSafe
    | .Pow => j == 1 || (real && zeroSafe)
    | _ => false
  | .TermUnary p, j, real, nz, nnz, whole =>
    let zeroSafe := nz || (real && nnz)
    match p with
    | .Sign | .Square | .ErfInv | .IsFinite | .OptimizationBarrier | .Neg | .Abs | .Exp | .Exp2
    | .Expm1 | .Tanh | .Logistic | .Sin | .Cos | .Erf | .Floor | .Ceil | .Round => true
    | .Log | .Log2 | .Log1p | .Sqrt => real
    | .Rsqrt => real && zeroSafe
    | .IntegerPow => zeroSafe || (j == 0 && whole)
    | _ => false
  | .TermCompare _, _, _, _, _, _ | .TermSelect, _, _, _, _, _ | .TermClamp, _, _, _, _, _
  | .TermConvert, _, _, _, _, _ | .TermShaped _, _, _, _, _, _ | .TermReduce _, _, _, _, _, _
  | .TermDot, _, _, _, _, _ => true
  | _, _, _, _, _, _ => false

/-- Operand `j` of node `n`'s operator `op`, agreeing in the reals between nodes `a` and `b`, keeps
`op`'s real value: for whether both are of a real dtype by their typing, whether `a` is never zero
by a fact of a kind the table marks `nonzero`, whether both `a` and `b` are never `-0.0` by facts
of kinds the table marks `no_neg_zero` (`holds`, the model's facts), and whether `n` is an
`integer_pow` with a nonnegative exponent. -/
def Lifts (stmt : Statement) (t : RuleTable) (holds : ℕ → List ℕ → Prop) (op : CheckedOp)
    (n j a b : ℕ) : Prop :=
  ∃ real nz nnz whole, (real = true → RealAt stmt a ∧ RealAt stmt b) ∧
    (nz = true → ∃ k, t.nonzero.val[k]! = true ∧ holds k [a]) ∧
    (nnz = true → (∃ k₁, t.no_neg_zero.val[k₁]! = true ∧ holds k₁ [a]) ∧
      (∃ k₂, t.no_neg_zero.val[k₂]! = true ∧ holds k₂ [b])) ∧
    (whole = true → WholeAt stmt n) ∧
    respectsReals op j real nz nnz whole = true

/-- A walk's phase marker (`phase_marker`): held, stepped, merged, finished. -/
def isPhase : CheckedOp → Bool
  | .TermHeld | .TermStepped | .TermMerged | .TermFinished => true
  | _ => false

/-- What a certificate's agreements and facts mean: a relation between its terms at each level —
an equivalence, coarser at each looser level, a congruence — and the facts of each kind, each
surviving agreement up to the level the table gives it. Dew's reading: `Exact` bitwise equality;
`Reorders` equality of the exact real values, lifted through an operator only where it reads no
more of each operand than its real value (`respectsReals`, for the operands' checked dtypes and
for the facts of a kind the table marks `nonzero`, which hold only of terms never zero), every
other operand agreeing bitwise; `Bounded` the rewriting through rule sets only an error measurement
admits, a congruence and no numerical bound (a claim there stands only once the final candidate's
measured error admits it). A walk's phase marker is a congruence only over identical children, at
every level: its value reads the state carried across tiles and its operand's role (summed or
peaked), not only the operand's value. A fact of a kind the table pins reads its nodes themselves (a
walk's slot, a summed or peaked role, a node's syntax), so it moves only to the identical nodes: a
sum and a maximum over one element agree bit for bit, yet each carries its own slot. -/
structure Model (stmt : Statement) (t : RuleTable) where
  agree : Level → ℕ → ℕ → Prop
  holds : ℕ → List ℕ → Prop
  refl : ∀ a, agree .Exact a a
  symm : ∀ l a b, agree l a b → agree l b a
  trans : ∀ l m a b c, agree l a b → agree m b c → agree (joinL l m) a c
  mono : ∀ l m a b, rankL l ≤ rankL m → agree l a b → agree m a b
  cong : ∀ l a b, stmt.terms.ops.val[a]? = stmt.terms.ops.val[b]? →
    List.Forall₂ (agree l) (childrenOf stmt.terms a) (childrenOf stmt.terms b) →
    (l = .Reorders → ∀ op, stmt.terms.ops.val[a]? = some op →
      ∀ j < (childrenOf stmt.terms a).length,
        agree .Exact (childrenOf stmt.terms a)[j]! (childrenOf stmt.terms b)[j]! ∨
        Lifts stmt t holds op a j (childrenOf stmt.terms a)[j]! (childrenOf stmt.terms b)[j]!) →
    (∀ op, stmt.terms.ops.val[a]? = some op → isPhase op = true →
      ∀ j < (childrenOf stmt.terms a).length,
        (childrenOf stmt.terms a)[j]! = (childrenOf stmt.terms b)[j]!) →
    agree l a b
  moves : ∀ k l xs ys, rankL l ≤ rankL t.facts.val[k]! → List.Forall₂ (agree l) xs ys →
    (t.pinned.val[k]! = true → xs = ys) → holds k xs → holds k ys

namespace Model

variable {stmt : Statement} {t : RuleTable} (M : Model stmt t)

/-- Agreement at a level holds at every looser one, the join with any other among them. -/
theorem agree_join_left {l m : Level} {a b : ℕ} (h : M.agree l a b) : M.agree (joinL l m) a b :=
  M.mono l _ a b (rankL_join_left l m) h

theorem agree_join_right {l m : Level} {a b : ℕ} (h : M.agree m a b) : M.agree (joinL l m) a b :=
  M.mono m _ a b (rankL_join_right l m) h

end Model

/-- Every seed holds in a model: a declared union at the level declared, a fact as stated. -/
def SeedsHold {stmt : Statement} {t : RuleTable} (M : Model stmt t) : Prop :=
  ∀ f < stmt.seeds.length,
    match stmt.seeds.val[f]!, (spanOf stmt.seed_indptr stmt.seed_args.val f).map (·.val) with
    | .Union l, [a, b] => M.agree l a b
    | .Union _, _ => True
    | .Fact k, args => M.holds k.val args

/-! ## The checker's small functions -/

/-- `rank`'s value. -/
def rankU : Level → Std.U8
  | .Exact => 0#u8
  | .Reorders => 1#u8
  | .Bounded => 2#u8
  | .TokenSymbolic => 3#u8
  | .ChunkAlgebraic => 4#u8

theorem rank_eq (l : Level) : rank l = ok (rankU l) := by cases l <;> rfl

theorem rankU_val (l : Level) : (rankU l).val = rankL l := by cases l <;> rfl

theorem join_eq (a b : Level) : join a b = ok (joinL a b) := by
  unfold join joinL
  simp only [rank_eq, bind_ok]
  by_cases h : rankL a < rankL b
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [rankU_val, rankU_val]; exact h)), if_pos' h]
  · rw [if_neg' (fun e => h (by have := (UScalar.lt_equiv _ _).mp e; rwa [rankU_val, rankU_val]
      at this)), if_neg' h]

/-- `same`'s loop: the entries before `j` agree. -/
def SameUpTo (a b : Slice Std.Usize) (j : Std.Usize) : Prop :=
  j.val ≤ a.length ∧ ∀ k < j.val, a.val[k]! = b.val[k]!

theorem same_spec (a b : Slice Std.Usize) : same a b ⦃ r => (r = true ↔ a.val = b.val) ⦄ := by
  unfold same
  have hal : a.length = a.val.length := rfl
  have hbl : b.length = b.val.length := rfl
  by_cases hn : a.length = b.length
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, len_eq_iff]; exact hn)]
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff]
    exact fun h => hn (by rw [hal, hbl, h])
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, not_not, len_eq_iff]; exact hn)]
  apply WP.spec_bind (Pₘ := fun (j : Std.Usize) => SameUpTo a b j ∧
    (j.val < a.length → a.val[j.val]! ≠ b.val[j.val]!))
  · unfold same_loop
    apply loop.spec_decr_nat (fun (j : Std.Usize) => a.length - j.val) (SameUpTo a b)
    · rintro j ⟨hj, hall⟩
      unfold same_loop.body
      by_cases hlt : j.val < a.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        step with Slice.index_usize_spec as ⟨y, hy⟩
        have hxa : a.val[j.val]! = x := by rw [getElem!_pos a.val j.val (by omega), hx]
        have hyb : b.val[j.val]! = y := by rw [getElem!_pos b.val j.val (by omega), hy]
        by_cases hxy : x = y
        · rw [if_pos' hxy]
          step as ⟨j1, hj1⟩
          have hinv : SameUpTo a b j1 := by
            refine ⟨by omega, fun k hk => ?_⟩
            by_cases hkj : k = j.val
            · rw [hkj, hxa, hyb, hxy]
            · exact hall k (by omega)
          exact ⟨hinv, by omega⟩
        · rw [if_neg' hxy]
          simp only [WP.spec_ok]
          exact ⟨⟨hj, hall⟩, fun _ => by rw [hxa, hyb]; exact hxy⟩
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨⟨hj, hall⟩, fun h => absurd h hlt⟩
    · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩
  · rintro j ⟨⟨hj, hall⟩, hstop⟩
    simp only [WP.spec_ok, decide_eq_true_iff]
    rw [usize_eq_iff, Slice.len_val]
    constructor
    · intro hja
      apply List.ext_getElem (by omega)
      intro k hk1 hk2
      have := hall k (by omega)
      rwa [getElem!_pos a.val k hk1, getElem!_pos b.val k hk2] at this
    · intro hab
      by_contra hne
      exact hstop (by omega) (by rw [hab])

/-! ## What a conclusion says -/

instance : Inhabited Concl := ⟨.Eq 0#usize 0#usize .Exact⟩

/-- What a conclusion says in a model, over the terms its facts' arguments are drawn from. -/
def ConclOk {stmt : Statement} {t : RuleTable} (M : Model stmt t) (args : List ℕ) :
    Concl → Prop
  | .Eq a b l => M.agree l a.val b.val
  | .Holds k s e => s.val ≤ e.val ∧ e.val ≤ args.length ∧
    M.holds k.val ((args.drop s.val).take (e.val - s.val))

/-- Every conclusion so far holds. -/
def Valid {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay) : Prop :=
  ∀ j < rp.concls.length, ConclOk M (rp.concl_args.val.map (·.val)) rp.concls.val[j]!

/-- A conclusion keeps holding as more fact arguments are appended. -/
theorem conclOk_append {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    (args more : List ℕ) (c : Concl) (h : ConclOk M args c) : ConclOk M (args ++ more) c := by
  cases c with
  | Eq a b l => exact h
  | Holds k s e =>
    obtain ⟨hse, he, hk⟩ := h
    refine ⟨hse, by simp; omega, ?_⟩
    rw [List.drop_append_of_le_length (by omega), List.take_append_of_le_length (by simp; omega)]
    exact hk

theorem agreement_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (i s : Std.Usize) (hlen : rp.concls.length = i.val) (hv : Valid M rp) :
    agreement rp i s ⦃ r => ∀ a b l, r = .Ok (a, b, l) → M.agree l a.val b.val ⦄ := by
  unfold agreement
  by_cases hs : s.val < i.val
  · rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
    have hsl : s.val < rp.concls.val.length := by
      have : rp.concls.length = rp.concls.val.length := rfl
      omega
    step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
    have hok := hv s.val (by omega)
    rw [getElem!_pos rp.concls.val s.val hsl, ← hc] at hok
    cases c with
    | Eq a b l =>
      simp only [WP.spec_ok]
      intro a' b' l' h
      cases h
      exact hok
    | Holds k s' e =>
      simp only [WP.spec_ok]
      intro a' b' l' h
      cases h
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega))]
    simp only [WP.spec_ok]
    intro a b l h
    cases h

/-- A loop step's measure dropped: a failure ends the attempt, a success moves on. -/
macro "drop_tac" : tactic => `(tactic|
  (simp only [Option.isNone_some, Option.isNone_none, Bool.false_eq_true, ↓reduceIte]; omega))

theorem u16_usize (d : Std.U16) : (UScalar.cast .Usize d).val = d.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have := d.hBounds
  rcases Usize.bounds_eq with e | e <;> scalar_tac

/-- `respects_reals(op, j, real, nonzero, no_neg_zero, whole)` is `respectsReals`. -/
theorem respects_reals_spec (op : CheckedOp) (j : Std.Usize) (real nz nnz whole : Bool) :
    respects_reals op j real nz nnz whole ⦃ b => b = respectsReals op j.val real nz nnz whole ⦄ := by
  unfold respects_reals
  cases nz <;> cases real <;> cases nnz
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
    cases op
    case TermBinary p =>
      cases p
      case Div =>
        by_cases hj : j.val = 1
        · rw [if_neg' (by simp [usize_eq_iff, hj])]
          first | (simp [respectsReals]; done) | simp [respectsReals, hj]
        · rw [if_pos' (by simpa [usize_eq_iff] using hj)]
          first | (simp [respectsReals]; done) | simp [respectsReals, hj]
      case Pow =>
        by_cases hj : j.val = 1
        · rw [if_pos' (usize_eq_iff.mpr hj)]
          first | (simp [respectsReals]; done) | simp [respectsReals, hj]
        · rw [if_neg' (fun h => hj (usize_eq_iff.mp h))]
          first | (simp [respectsReals]; done) | simp [respectsReals, hj]
      all_goals simp [respectsReals]
    case TermUnary p =>
      cases p
      case IntegerPow =>
        first
        | (simp [respectsReals]; done)
        | (by_cases hj : j.val = 0
           · have hj' : j = 0#usize := usize_eq_iff.mpr hj
             rw [if_pos' hj']
             simp [respectsReals, hj]
           · have hj' : ¬ j = 0#usize := fun h => hj (usize_eq_iff.mp h)
             rw [if_neg' hj']
             simp [respectsReals, hj])
      all_goals simp [respectsReals]
    all_goals simp [respectsReals]

/-- `real_ty(sorting, t)` is `realTy`. -/
theorem real_ty_spec (sorting : Sorting) (nt : NodeType) :
    real_ty sorting nt ⦃ b => b = realTy sorting nt ⦄ := by
  unfold real_ty
  cases sorting with
  | Lang l => cases nt <;> simp [realTy]
  | Term c =>
    cases nt
    case Term a =>
      simp only [realTy, kindAt, infoAt, lift, bind_ok]
      by_cases h : a.dtype.val < c.dtypes.length
      · have hb : (UScalar.cast .Usize a.dtype).val < c.dtypes.length := by rw [u32_usize]; exact h
        rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hb))]
        step with alloc.vec.Vec.index_usize_spec as ⟨di, hdi⟩
        have hl : a.dtype.val < c.dtypes.val.length := h
        have hget : c.dtypes.val[a.dtype.val]? = some di := by
          rw [hdi, List.getElem?_eq_getElem hl]
          simp only [u32_usize]
        rw [hget]
        cases hk : di.kind <;> simp [realKind, hk]
      · rw [if_neg' (fun e => h (by
          have := (UScalar.lt_equiv _ _).mp e; rwa [u32_usize, alloc.vec.Vec.len_val] at this))]
        have hl : c.dtypes.val.length ≤ a.dtype.val := by
          have : c.dtypes.length = c.dtypes.val.length := rfl; omega
        rw [List.getElem?_eq_none hl]
        simp [realKind]
    all_goals simp [realTy]

/-- `real_nodes(sorting, types)`: whether each node is a term of a real dtype, in node order. -/
theorem real_nodes_spec (sorting : Sorting) (types : Slice NodeType) :
    real_nodes sorting types ⦃ v => v.val = types.val.map (realTy sorting) ⦄ := by
  unfold real_nodes real_nodes_loop
  have htl : types.length = types.val.length := rfl
  have hcap : types.val.length ≤ Usize.max := types.property
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Bool × Std.Usize) => types.length - st.2.val)
    (fun st => st.2.val ≤ types.length ∧ st.1.val = (types.val.take st.2.val).map (realTy sorting))
  · rintro ⟨w, k⟩ ⟨hk, hw⟩
    dsimp only at hk hw ⊢
    unfold real_nodes_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : k.val < types.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨nt, hnt⟩
      step with real_ty_spec as ⟨b, hb⟩
      have hwl : w.val.length = k.val := by
        rw [hw, List.length_map, List.length_take]; omega
      have hpush : w.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨w1, hw1⟩
      step with Usize.add_spec as ⟨k1, hk1⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hw1, hk1, take_succ_of_lt _ _ (by omega), hw, List.map_append, hb, hnt]
      rfl
    · rename_i hge
      have hle : types.length ≤ k.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hw, List.take_of_length_le (by omega)]
  · exact ⟨by simp, by simp⟩

/-- `nonzero_at(table, replay, i, n)`: where it holds, a fact of a kind the table marks `nonzero`
holds of `n` alone. -/
theorem nonzero_at_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (i n : Std.Usize) (hi : i.val ≤ rp.concls.length) (hv : Valid M rp) :
    nonzero_at t rp i n ⦃ b => b = true → ∃ k, t.nonzero.val[k]! = true ∧ M.holds k [n.val] ⦄ := by
  unfold nonzero_at nonzero_at_loop
  have hcl : rp.concls.length = rp.concls.val.length := rfl
  have hal : rp.concl_args.length = rp.concl_args.val.length := rfl
  apply loop.spec_decr_nat
    (fun (st : RuleTable × Bool × Std.Usize) => i.val - st.2.2.val)
    (fun st => st.1 = t ∧ st.2.2.val ≤ i.val ∧
      (st.2.1 = true → ∃ k, t.nonzero.val[k]! = true ∧ M.holds k [n.val]))
  · rintro ⟨tb, found, s⟩ ⟨htb, hs, hfound⟩
    dsimp only at htb hs hfound ⊢
    subst htb
    unfold nonzero_at_loop.body
    cases found with
    | true => simpa using hfound
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hlt : s.val < i.val
      swap
      · rw [if_neg' (fun h => hlt (by scalar_tac)), WP.spec_ok]
        simp
      rw [if_pos' (by scalar_tac)]
      step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
      have hok := hv s.val (by omega)
      rw [getElem!_pos rp.concls.val s.val (by omega), ← hc] at hok
      apply WP.spec_bind (Pₘ := fun (tf : RuleTable × Bool) => tf.1 = tb ∧
        (tf.2 = true → ∃ k, tb.nonzero.val[k]! = true ∧ M.holds k [n.val]))
      · cases c with
        | Eq a b l => simp
        | Holds kind start fin =>
          obtain ⟨hse, hel, hh⟩ := hok
          simp only [lift, bind_ok]
          by_cases hk : kind.val < tb.nonzero.length
          swap
          · rw [if_neg' (fun e => hk (by
              have := (UScalar.lt_equiv _ _).mp e; rwa [u16_usize, alloc.vec.Vec.len_val] at this))]
            simp
          have hb : (UScalar.cast .Usize kind).val < tb.nonzero.length := by
            rw [u16_usize]; exact hk
          rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hb))]
          step with alloc.vec.Vec.index_usize_spec as ⟨b1, hb1⟩
          by_cases hb1t : b1 = true
          swap
          · rw [if_neg' hb1t]; simp
          rw [if_pos' hb1t]
          step with Usize.sub_spec as ⟨d, hd⟩
          by_cases hd1 : d.val = 1
          swap
          · rw [if_neg' (fun h => hd1 (usize_eq_iff.mp h))]; simp
          rw [if_pos' (usize_eq_iff.mpr hd1)]
          have hsl : start.val < rp.concl_args.length := by
            simp only [List.length_map] at hel; omega
          step with alloc.vec.Vec.index_usize_spec as ⟨a, ha⟩
          simp only [decide_eq_true_eq]
          intro han
          refine ⟨kind.val, ?_, ?_⟩
          · rw [getElem!_pos tb.nonzero.val kind.val hk, ← hb1t, hb1]
            simp only [u16_usize]
          · have hlist : (List.drop start.val (rp.concl_args.val.map (·.val))).take
                (fin.val - start.val) = [n.val] := by
              rw [show fin.val - start.val = 1 by omega,
                List.drop_eq_getElem_cons (by simp only [List.length_map]; omega)]
              simp [← ha, han]
            rw [hlist] at hh
            exact hh
      · rintro ⟨tb1, f1⟩ ⟨htb1, hf1⟩
        dsimp only at htb1 hf1
        step with Usize.add_spec as ⟨s1, hs1⟩
        exact ⟨htb1, by omega, hf1, by omega⟩
  · exact ⟨rfl, by simp, by simp⟩

/-- `no_neg_zero_at(table, replay, i, n)`: where it holds, a fact of a kind the table marks
`no_neg_zero` holds of `n` alone. -/
theorem no_neg_zero_at_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (i n : Std.Usize) (hi : i.val ≤ rp.concls.length) (hv : Valid M rp) :
    no_neg_zero_at t rp i n ⦃ b =>
      b = true → ∃ k, t.no_neg_zero.val[k]! = true ∧ M.holds k [n.val] ⦄ := by
  unfold no_neg_zero_at no_neg_zero_at_loop
  have hcl : rp.concls.length = rp.concls.val.length := rfl
  have hal : rp.concl_args.length = rp.concl_args.val.length := rfl
  apply loop.spec_decr_nat
    (fun (st : RuleTable × Bool × Std.Usize) => i.val - st.2.2.val)
    (fun st => st.1 = t ∧ st.2.2.val ≤ i.val ∧
      (st.2.1 = true → ∃ k, t.no_neg_zero.val[k]! = true ∧ M.holds k [n.val]))
  · rintro ⟨tb, found, s⟩ ⟨htb, hs, hfound⟩
    dsimp only at htb hs hfound ⊢
    subst htb
    unfold no_neg_zero_at_loop.body
    cases found with
    | true => simpa using hfound
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hlt : s.val < i.val
      swap
      · rw [if_neg' (fun h => hlt (by scalar_tac)), WP.spec_ok]
        simp
      rw [if_pos' (by scalar_tac)]
      step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
      have hok := hv s.val (by omega)
      rw [getElem!_pos rp.concls.val s.val (by omega), ← hc] at hok
      apply WP.spec_bind (Pₘ := fun (tf : RuleTable × Bool) => tf.1 = tb ∧
        (tf.2 = true → ∃ k, tb.no_neg_zero.val[k]! = true ∧ M.holds k [n.val]))
      · cases c with
        | Eq a b l => simp
        | Holds kind start fin =>
          obtain ⟨hse, hel, hh⟩ := hok
          simp only [lift, bind_ok]
          by_cases hk : kind.val < tb.no_neg_zero.length
          swap
          · rw [if_neg' (fun e => hk (by
              have := (UScalar.lt_equiv _ _).mp e; rwa [u16_usize, alloc.vec.Vec.len_val] at this))]
            simp
          have hb : (UScalar.cast .Usize kind).val < tb.no_neg_zero.length := by
            rw [u16_usize]; exact hk
          rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hb))]
          step with alloc.vec.Vec.index_usize_spec as ⟨b1, hb1⟩
          by_cases hb1t : b1 = true
          swap
          · rw [if_neg' hb1t]; simp
          rw [if_pos' hb1t]
          step with Usize.sub_spec as ⟨d, hd⟩
          by_cases hd1 : d.val = 1
          swap
          · rw [if_neg' (fun h => hd1 (usize_eq_iff.mp h))]; simp
          rw [if_pos' (usize_eq_iff.mpr hd1)]
          have hsl : start.val < rp.concl_args.length := by
            simp only [List.length_map] at hel; omega
          step with alloc.vec.Vec.index_usize_spec as ⟨a, ha⟩
          simp only [decide_eq_true_eq]
          intro han
          refine ⟨kind.val, ?_, ?_⟩
          · rw [getElem!_pos tb.no_neg_zero.val kind.val hk, ← hb1t, hb1]
            simp only [u16_usize]
          · have hlist : (List.drop start.val (rp.concl_args.val.map (·.val))).take
                (fin.val - start.val) = [n.val] := by
              rw [show fin.val - start.val = 1 by omega,
                List.drop_eq_getElem_cons (by simp only [List.length_map]; omega)]
              simp [← ha, han]
            rw [hlist] at hh
            exact hh
      · rintro ⟨tb1, f1⟩ ⟨htb1, hf1⟩
        dsimp only at htb1 hf1
        step with Usize.add_spec as ⟨s1, hs1⟩
        exact ⟨htb1, by omega, hf1, by omega⟩
  · exact ⟨rfl, by simp, by simp⟩

/-- `lifts(table, replay, i, op, j, real, whole, left, right)`: where it holds, `op` reads no more
of operand `j` than its real value, given `real` and, where it asks, a never-zero fact of `left`
or never-negative-zero facts of both `left` and `right`. -/
theorem lifts_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (i : Std.Usize) (op : CheckedOp) (j : Std.Usize) (real whole : Bool) (left right : Std.Usize)
    (hi : i.val ≤ rp.concls.length) (hv : Valid M rp) :
    lifts t rp i op j real whole left right ⦃ b => b = true → ∃ nz nnz,
      (nz = true → ∃ k, t.nonzero.val[k]! = true ∧ M.holds k [left.val]) ∧
      (nnz = true → (∃ k₁, t.no_neg_zero.val[k₁]! = true ∧ M.holds k₁ [left.val]) ∧
        (∃ k₂, t.no_neg_zero.val[k₂]! = true ∧ M.holds k₂ [right.val])) ∧
      respectsReals op j.val real nz nnz whole = true ⦄ := by
  have hnnz_branch :
      (do
        let b3 ← respects_reals op j real false true whole
        if b3 then
          let b4 ← no_neg_zero_at t rp i left
          if b4 then no_neg_zero_at t rp i right else ok false
        else ok false) ⦃ b => b = true → ∃ nz nnz,
      (nz = true → ∃ k, t.nonzero.val[k]! = true ∧ M.holds k [left.val]) ∧
      (nnz = true → (∃ k₁, t.no_neg_zero.val[k₁]! = true ∧ M.holds k₁ [left.val]) ∧
        (∃ k₂, t.no_neg_zero.val[k₂]! = true ∧ M.holds k₂ [right.val])) ∧
      respectsReals op j.val real nz nnz whole = true ⦄ := by
    step with respects_reals_spec as ⟨b3, hb3⟩
    by_cases hb3t : b3 = true
    · rw [if_pos' hb3t]
      step with no_neg_zero_at_spec M rp i left hi hv as ⟨bl, hbl⟩
      by_cases hblt : bl = true
      · rw [if_pos' hblt]
        apply WP.spec_mono (no_neg_zero_at_spec M rp i right hi hv)
        exact fun br hbr hbrt => ⟨false, true, (fun h => by cases h),
          fun _ => ⟨hbl hblt, hbr hbrt⟩, by rw [← hb3]; exact hb3t⟩
      · rw [if_neg' hblt, WP.spec_ok]
        intro h; cases h
    · rw [if_neg' hb3t, WP.spec_ok]
      intro h; cases h
  unfold lifts
  step with respects_reals_spec as ⟨b, hb⟩
  by_cases hbt : b = true
  · rw [if_pos' hbt, WP.spec_ok]
    exact fun _ => ⟨false, false, (fun h => by cases h), (fun h => by cases h),
      by rw [← hb]; exact hbt⟩
  rw [if_neg' hbt]
  step with respects_reals_spec as ⟨b1, hb1⟩
  by_cases hb1t : b1 = true
  · rw [if_pos' hb1t]
    step with nonzero_at_spec M rp i left hi hv as ⟨b2, hb2⟩
    by_cases hb2t : b2 = true
    · rw [if_pos' hb2t, WP.spec_ok]
      exact fun _ => ⟨true, false, fun _ => hb2 hb2t, (fun h => by cases h),
        by rw [← hb1]; exact hb1t⟩
    · rw [if_neg' hb2t]
      exact hnnz_branch
  · rw [if_neg' hb1t]
    exact hnnz_branch

/-- `cong_level`'s loop: unless it failed, the children before `j` agree at the level so far, and
each one agrees bit for bit, lifts through `op` for its dtypes and facts, or leaves the level
`Bounded` or looser. -/
def CongUpTo {stmt : Statement} {t : RuleTable} (M : Model stmt t) (op : CheckedOp) (n : ℕ)
    (left right : Slice Std.Usize) : Level × Option CertFault × Std.Usize → Prop
  | (level, fault, j) => fault = none → j.val ≤ left.length ∧
    (∀ k < j.val, M.agree level left.val[k]!.val right.val[k]!.val) ∧
    (∀ k < j.val, M.agree .Exact left.val[k]!.val right.val[k]!.val ∨
      Lifts stmt t M.holds op n k left.val[k]!.val right.val[k]!.val ∨
        rankL .Bounded ≤ rankL level) ∧
    (isPhase op = true → ∀ k < j.val, left.val[k]!.val = right.val[k]!.val)

/-- `phase_marker(op)`: whether `op` is a walk's phase marker. -/
theorem phase_marker_spec (op : CheckedOp) : phase_marker op ⦃ b => b = isPhase op ⦄ := by
  unfold phase_marker
  cases op <;> simp [isPhase]

theorem cong_level_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (real : Slice Bool)
    (rp : Replay) (i : Std.Usize) (op : CheckedOp) (n : ℕ) (whole : Bool)
    (left right args : Slice Std.Usize)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp) (hl : args.length = left.length)
    (hr : args.length = right.length) (hwhole : whole = true → WholeAt stmt n)
    (hreal : ∀ n < real.length, real.val[n]! = true → RealAt stmt n)
    (hlr : ∀ k < left.length, left.val[k]!.val < real.length)
    (hrr : ∀ k < right.length, right.val[k]!.val < real.length) :
    cong_level t real rp i op whole left right args ⦃ r => ∀ l, r = .Ok l →
      (∀ k < args.length, M.agree l left.val[k]!.val right.val[k]!.val) ∧
      (l = .Reorders → ∀ k < args.length, M.agree .Exact left.val[k]!.val right.val[k]!.val ∨
        Lifts stmt t M.holds op n k left.val[k]!.val right.val[k]!.val) ∧
      (isPhase op = true → ∀ k < args.length, left.val[k]!.val = right.val[k]!.val) ⦄ := by
  unfold cong_level
  have hll : left.length = left.val.length := rfl
  have hrl : right.length = right.val.length := rfl
  have hal : args.length = args.val.length := rfl
  have hrel : real.length = real.val.length := rfl
  step with phase_marker_spec op as ⟨marker, hmarker⟩
  apply WP.spec_bind (Pₘ := fun (lf : Level × Option CertFault) => lf.2 = none →
    (∀ k < args.length, M.agree lf.1 left.val[k]!.val right.val[k]!.val) ∧
    (∀ k < args.length, M.agree .Exact left.val[k]!.val right.val[k]!.val ∨
      Lifts stmt t M.holds op n k left.val[k]!.val right.val[k]!.val ∨
        rankL .Bounded ≤ rankL lf.1) ∧
    (isPhase op = true → ∀ k < args.length, left.val[k]!.val = right.val[k]!.val))
  · unfold cong_level_loop
    apply loop.spec_decr_nat
      (fun (st : Level × Option CertFault × Std.Usize) =>
        (if st.2.1.isNone then 1 else 0) + (args.length - st.2.2.val))
      (CongUpTo M op n left right)
    · rintro ⟨level, fault, j⟩ hinv
      unfold cong_level_loop.body
      cases fault with
      | some f =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
          ↓reduceIte, WP.spec_ok]
        intro h
        cases h
      | none =>
        obtain ⟨hj, hall, hexact, hphase⟩ := hinv rfl
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        by_cases hlt : j.val < args.length
        swap
        · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h)), WP.spec_ok]
          intro _
          exact ⟨fun k hk => hall k (by omega), fun k hk => hexact k (by omega),
            fun h k hk => hphase h k (by omega)⟩
        rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨s, hs⟩
        step with agreement_spec M rp i s hlen hv as ⟨r, hr⟩
        rcases r with ⟨x, y, l⟩ | f
        · have hxy := hr x y l rfl
          simp only
          -- A marker's children must be the same node.
          apply WP.spec_bind (Pₘ := fun (u : Bool) => u = false → marker = true → x = y)
          · split
            · simp only [WP.spec_ok]
              intro h _
              simpa using h
            · rename_i hm
              simp only [WP.spec_ok]
              intro _ hm'
              exact absurd hm' hm
          intro unlike hunlike
          step with Slice.index_usize_spec as ⟨lx, hlx⟩
          by_cases hx : x = lx
          swap
          · rw [if_pos' (by simpa using hx), WP.spec_ok]
            exact ⟨(fun h => by cases h), by drop_tac⟩
          rw [if_neg' (by simp [hx])]
          step with Slice.index_usize_spec as ⟨ry, hry⟩
          by_cases hy : y = ry
          swap
          · rw [if_pos' (by simpa using hy), WP.spec_ok]
            exact ⟨(fun h => by cases h), by drop_tac⟩
          rw [if_neg' (by simp [hy])]
          by_cases hu : unlike = true
          · rw [if_pos' hu, WP.spec_ok]
            exact ⟨(fun h => by cases h), by drop_tac⟩
          rw [if_neg' hu]
          have hph : isPhase op = true → x = y := fun h =>
            hunlike (Bool.eq_false_iff.mpr hu) (by rw [hmarker]; exact h)
          have hxl : left.val[j.val]!.val = x.val := by
            rw [getElem!_pos left.val j.val (by omega), ← hlx, ← hx]
          have hyr : right.val[j.val]!.val = y.val := by
            rw [getElem!_pos right.val j.val (by omega), ← hry, ← hy]
          -- The step's level joined in: every child so far agrees at the join, and each agrees
          -- bitwise, lifts through `op` or leaves the join `Bounded` or looser.
          have hstep : ∀ (hl : l ≠ .Reorders ∨ Lifts stmt t M.holds op n j.val x.val y.val),
              (∀ k < j.val + 1, M.agree (joinL level l) left.val[k]!.val right.val[k]!.val) ∧
              (∀ k < j.val + 1, M.agree .Exact left.val[k]!.val right.val[k]!.val ∨
                Lifts stmt t M.holds op n k left.val[k]!.val right.val[k]!.val ∨
                  rankL .Bounded ≤ rankL (joinL level l)) ∧
              (isPhase op = true → ∀ k < j.val + 1, left.val[k]!.val = right.val[k]!.val) := by
            intro hl
            refine ⟨fun k hk => ?_, fun k hk => ?_, fun h k hk => ?_⟩
            · by_cases hkj : k = j.val
              · rw [hkj, hxl, hyr]; exact M.agree_join_right hxy
              · exact M.agree_join_left (hall k (by omega))
            · by_cases hkj : k = j.val
              · rw [hkj, hxl, hyr]
                rcases hl with hl | hl
                · cases l
                  case Exact => exact Or.inl hxy
                  case Reorders => exact absurd rfl hl
                  all_goals exact Or.inr (Or.inr
                    (le_trans (by simp [rankL]) (rankL_join_right level _)))
                · exact Or.inr (Or.inl hl)
              · rcases hexact k (by omega) with h | h | h
                · exact Or.inl h
                · exact Or.inr (Or.inl h)
                · exact Or.inr (Or.inr (le_trans h (rankL_join_left level l)))
            · by_cases hkj : k = j.val
              · rw [hkj, hxl, hyr, hph h]
              · exact hphase h k (by omega)
          apply WP.spec_bind (Pₘ := fun b1 => (b1 = true ↔ l = .Reorders))
          · cases l <;> simp
          intro b1 hb1
          by_cases hre : l = .Reorders
          · rw [if_pos' (hb1.mpr hre)]
            have hxr : lx.val < real.length := by
              have := hlr j.val (by omega)
              rwa [getElem!_pos left.val j.val (by omega), ← hlx] at this
            have hyrl : ry.val < real.length := by
              have := hrr j.val (by omega)
              rwa [getElem!_pos right.val j.val (by omega), ← hry] at this
            step with Slice.index_usize_spec real lx hxr as ⟨b2, hb2⟩
            apply WP.spec_bind
              (Pₘ := fun b3 => b3 = true → RealAt stmt x.val ∧ RealAt stmt y.val)
            · by_cases hb2t : b2 = true
              · rw [if_pos' hb2t]
                apply WP.spec_mono (Slice.index_usize_spec real ry hyrl)
                intro b3 hb3 hb3t
                rw [hx, hy]
                refine ⟨hreal lx.val hxr ?_, hreal ry.val hyrl ?_⟩
                · rw [getElem!_pos real.val lx.val (by omega), ← hb2]; exact hb2t
                · rw [getElem!_pos real.val ry.val (by omega), ← hb3]; exact hb3t
              · rw [if_neg' hb2t, WP.spec_ok]
                intro h; cases h
            intro b3 hb3
            step with lifts_spec M rp i op j b3 whole lx ry (by omega) hv as ⟨b5, hb5⟩
            by_cases hb5t : b5 = true
            · rw [if_pos' hb5t, join_eq]
              simp only [bind_ok]
              step as ⟨j1, hj1⟩
              obtain ⟨nz, nnz, hnz, hnnz, hresp⟩ := hb5 hb5t
              have hres := hstep (Or.inr ⟨b3, nz, nnz, whole, hb3, fun h => by rw [hx]; exact hnz h,
                fun h => by rw [hx, hy]; exact hnnz h, hwhole, hresp⟩)
              refine ⟨fun _ => ⟨by omega, fun k hk => hres.1 k (by omega),
                fun k hk => hres.2.1 k (by omega), fun h k hk => hres.2.2 h k (by omega)⟩,
                by drop_tac⟩
            · rw [if_neg' hb5t, WP.spec_ok]
              exact ⟨(fun h => by cases h), by drop_tac⟩
          · rw [if_neg' (fun h => hre (hb1.mp h)), join_eq]
            simp only [bind_ok]
            step as ⟨j1, hj1⟩
            have hres := hstep (Or.inl hre)
            refine ⟨fun _ => ⟨by omega, fun k hk => hres.1 k (by omega),
              fun k hk => hres.2.1 k (by omega), fun h k hk => hres.2.2 h k (by omega)⟩,
              by drop_tac⟩
        · simp only [WP.spec_ok]
          exact ⟨(fun h => by cases h), by drop_tac⟩
    · exact fun _ => ⟨by simp, fun k hk => absurd hk (by simp), fun k hk => absurd hk (by simp),
        fun _ k hk => absurd hk (by simp)⟩
  · rintro ⟨level, fault⟩ h
    show (match fault with
      | none => ok (core.result.Result.Ok level)
      | some f => ok (core.result.Result.Err f)) ⦃ _ ⦄
    cases fault with
    | none =>
      simp only [WP.spec_ok]
      intro l hl'
      cases hl'
      obtain ⟨hall, hexact, hphase⟩ := h rfl
      refine ⟨hall, fun hre k hk => ?_, hphase⟩
      rcases hexact k hk with h' | h' | h'
      · exact Or.inl h'
      · exact Or.inr h'
      · rw [hre] at h'; simp [rankL] at h'
    | some f =>
      simp only [WP.spec_ok]
      intro l hl'
      cases hl'

/-! ## Operators -/

/-- `op_code`'s value. -/
def opCodeU : CheckedOp → Std.U8
  | .IntLit _ => 0#u8
  | .FloatLit _ => 1#u8
  | .StrLit _ => 2#u8
  | .VecEmpty => 3#u8
  | .VecOf => 4#u8
  | .TermLeaf => 5#u8
  | .TermLiteral => 6#u8
  | .TermBinary _ => 7#u8
  | .TermCompare _ => 8#u8
  | .TermUnary _ => 9#u8
  | .TermSelect => 10#u8
  | .TermClamp => 11#u8
  | .TermConvert => 12#u8
  | .TermShaped _ => 13#u8
  | .TermReduce _ => 14#u8
  | .TermDot => 15#u8
  | .TermState => 16#u8
  | .TermHeld => 17#u8
  | .TermStepped => 18#u8
  | .TermMerged => 19#u8
  | .TermFinished => 20#u8
  | .TermBundle => 21#u8
  | .TokenState => 22#u8
  | .TokenSecond => 23#u8
  | .TokenPair => 24#u8
  | .TokenValue => 25#u8
  | .TokenLiteral => 26#u8
  | .TokenZero => 27#u8
  | .TokenScalar => 28#u8
  | .TokenColumn => 29#u8
  | .TokenRow => 30#u8
  | .TokenTimes => 31#u8
  | .TokenPlus => 32#u8
  | .TokenRead => 33#u8
  | .TokenApplied => 34#u8
  | .TokenExp => 35#u8
  | .TokenExp2 => 36#u8
  | .AffineDecayed => 37#u8
  | .AffineDecayedAcross => 38#u8
  | .AffineCorrected => 39#u8
  | .AffineErasedBefore => 40#u8
  | .AffineCorrectedBefore => 41#u8
  | .AffineCoupled => 42#u8
  | .AffineReadout => 43#u8
  | .AffineApplied => 44#u8
  | .ChunkToken => 45#u8
  | .ChunkEntering => 46#u8
  | .ChunkPrefix => 47#u8
  | .ChunkDecay => 48#u8
  | .ChunkAcrossPrefix => 49#u8
  | .ChunkAcross => 50#u8
  | .ChunkLoop => 51#u8
  | .ChunkPlain => 52#u8
  | .ChunkPair => 53#u8
  | .ChunkOutputs => 54#u8
  | .ChunkState => 55#u8
  | .ChunkGram => 56#u8
  | .ChunkRows => 57#u8
  | .ChunkTimes => 58#u8
  | .ChunkMatmul => 59#u8
  | .ChunkPlus => 60#u8
  | .ChunkMinus => 61#u8
  | .ChunkSpread => 62#u8
  | .ChunkWeighed => 63#u8
  | .ChunkColumns => 64#u8
  | .ChunkApplied => 65#u8
  | .ChunkDecayed => 66#u8
  | .ChunkWritten => 67#u8
  | .ChunkSolve => 68#u8
  | .ChunkDoubled => 69#u8
  | .ChunkSubstituted => 70#u8

theorem op_code_eq (op : CheckedOp) : op_code op = ok (opCodeU op) := by
  cases op <;> rfl

/-- `op_prim`'s value. -/
def opPrimU : CheckedOp → Std.U8
  | .TermBinary p => bcode p
  | .TermCompare p => ccode p
  | .TermUnary p => ucode p
  | .TermShaped p => scode p
  | .TermReduce p => rcode p
  | _ => 0#u8

theorem op_prim_eq (op : CheckedOp) : op_prim op = ok (opPrimU op) := by
  cases op <;> simp only [op_prim, opPrimU, binary_code_eq, compare_code_eq, unary_code_eq,
    shaped_code_eq, reduce_code_eq]

/-- The operator a constructor code and a primitive code name, past the three atoms' codes. -/
def opOf (c p : ℕ) : CheckedOp :=
  match c with
  | 3 => .VecEmpty
  | 4 => .VecOf
  | 5 => .TermLeaf
  | 6 => .TermLiteral
  | 7 => .TermBinary (binaryOfCode p)
  | 8 => .TermCompare (compareOfCode p)
  | 9 => .TermUnary (unaryOfCode p)
  | 10 => .TermSelect
  | 11 => .TermClamp
  | 12 => .TermConvert
  | 13 => .TermShaped (shapedOfCode p)
  | 14 => .TermReduce (reduceOfCode p)
  | 15 => .TermDot
  | 16 => .TermState
  | 17 => .TermHeld
  | 18 => .TermStepped
  | 19 => .TermMerged
  | 20 => .TermFinished
  | 21 => .TermBundle
  | 22 => .TokenState
  | 23 => .TokenSecond
  | 24 => .TokenPair
  | 25 => .TokenValue
  | 26 => .TokenLiteral
  | 27 => .TokenZero
  | 28 => .TokenScalar
  | 29 => .TokenColumn
  | 30 => .TokenRow
  | 31 => .TokenTimes
  | 32 => .TokenPlus
  | 33 => .TokenRead
  | 34 => .TokenApplied
  | 35 => .TokenExp
  | 36 => .TokenExp2
  | 37 => .AffineDecayed
  | 38 => .AffineDecayedAcross
  | 39 => .AffineCorrected
  | 40 => .AffineErasedBefore
  | 41 => .AffineCorrectedBefore
  | 42 => .AffineCoupled
  | 43 => .AffineReadout
  | 44 => .AffineApplied
  | 45 => .ChunkToken
  | 46 => .ChunkEntering
  | 47 => .ChunkPrefix
  | 48 => .ChunkDecay
  | 49 => .ChunkAcrossPrefix
  | 50 => .ChunkAcross
  | 51 => .ChunkLoop
  | 52 => .ChunkPlain
  | 53 => .ChunkPair
  | 54 => .ChunkOutputs
  | 55 => .ChunkState
  | 56 => .ChunkGram
  | 57 => .ChunkRows
  | 58 => .ChunkTimes
  | 59 => .ChunkMatmul
  | 60 => .ChunkPlus
  | 61 => .ChunkMinus
  | 62 => .ChunkSpread
  | 63 => .ChunkWeighed
  | 64 => .ChunkColumns
  | 65 => .ChunkApplied
  | 66 => .ChunkDecayed
  | 67 => .ChunkWritten
  | 68 => .ChunkSolve
  | 69 => .ChunkDoubled
  | 70 => .ChunkSubstituted
  | _ => .VecEmpty

/-- An operator past the atoms is the one its codes name. -/
theorem opOf_codes (op : CheckedOp) (h : 3 ≤ (opCodeU op).val) :
    opOf (opCodeU op).val (opPrimU op).val = op := by
  cases op
  case IntLit => exact absurd h (by simp only [opCodeU]; decide)
  case FloatLit => exact absurd h (by simp only [opCodeU]; decide)
  case StrLit => exact absurd h (by simp only [opCodeU]; decide)
  case TermBinary p => exact congrArg CheckedOp.TermBinary (binaryOfCode_bcode p)
  case TermCompare p => exact congrArg CheckedOp.TermCompare (compareOfCode_ccode p)
  case TermUnary p => exact congrArg CheckedOp.TermUnary (unaryOfCode_ucode p)
  case TermShaped p => exact congrArg CheckedOp.TermShaped (shapedOfCode_scode p)
  case TermReduce p => exact congrArg CheckedOp.TermReduce (reduceOfCode_rcode p)
  all_goals rfl

/-- Two operators past the atoms with one constructor code and one primitive code are one. -/
theorem codes_inj {a b : CheckedOp} (ha : 3 ≤ (opCodeU a).val) (hc : opCodeU a = opCodeU b)
    (hp : opPrimU a = opPrimU b) : a = b := by
  have hb : 3 ≤ (opCodeU b).val := hc ▸ ha
  rw [← opOf_codes a ha, ← opOf_codes b hb, hc, hp]

set_option hygiene false in
/-- A comparison past the atoms: one constructor code and one primitive code make one operator. -/
macro "codes_arm" : tactic => `(tactic| (
  simp only [op_code_eq, op_prim_eq, bind_ok]
  split_ifs with hc
  · simp only [WP.spec_ok, decide_eq_true_eq]
    exact codes_inj (by simp only [opCodeU]; decide) hc
  · simp only [WP.spec_ok, Bool.false_eq_true, false_implies]))

set_option hygiene false in
/-- An atom against an operator of another constructor: their constructor codes differ. -/
macro "differ_arm" : tactic => `(tactic| (
  simp only [op_code_eq, opCodeU, bind_ok]
  rw [if_neg' (by decide)]
  simp only [WP.spec_ok, Bool.false_eq_true, false_implies]))

set_option hygiene false in
/-- Two atoms of one constructor: one value. -/
macro "atoms_arm" : tactic => `(tactic| (
  simp only [WP.spec_ok, decide_eq_true_eq]
  intro h
  rw [h]))

/-- `same_ops(a, b)` holds only of one operator. -/
theorem same_ops_sound (a b : CheckedOp) : same_ops a b ⦃ r => r = true → a = b ⦄ := by
  unfold same_ops
  cases a
  case IntLit x => cases b <;> first | atoms_arm | differ_arm
  case FloatLit x => cases b <;> first | atoms_arm | differ_arm
  case StrLit x => cases b <;> first | atoms_arm | differ_arm
  all_goals codes_arm

/-- `children(dag, n)`: node `n`'s children. -/
theorem children_spec (dag : CheckedDag) (hlay : Layout dag) (n : Std.Usize)
    (hn : n.val < dag.ops.length) :
    children dag n ⦃ ch => dims ch = childrenOf dag n.val ⦄ := by
  unfold children
  exact span_spec dag hlay n hn

/-- The certificate's step spans are well formed. -/
def StepsLaid (cert : EquationalCert) : Prop :=
  cert.step_indptr.length = cert.steps.length + 1 ∧
    SpansOk (vdims cert.step_indptr) cert.step_args.length

theorem step_args_spec (cert : EquationalCert) (h : StepsLaid cert) (i : Std.Usize)
    (hi : i.val < cert.steps.length) :
    step_args cert i ⦃ s => s.val = cert.step_args.val.slice (vdims cert.step_indptr)[i.val]!
      (vdims cert.step_indptr)[i.val + 1]! ⦄ := by
  unfold step_args
  exact spanned_spec cert.step_indptr cert.step_args h.2 i (by have := h.1; omega)

/-- Each child of a node of a well laid out DAG is a node. -/
theorem child_lt (stmt : Statement) (hlay : Layout stmt.terms) {m : ℕ}
    (hm : m < stmt.terms.ops.length) {c : ℕ} (hc : c ∈ childrenOf stmt.terms m) :
    c < stmt.terms.ops.length := by
  have := hlay.2.2.2.2 m hm c hc
  omega

/-- `whole_pow(stmt, n)`: where it holds, node `n` is an `integer_pow` with a nonnegative frozen
exponent. -/
theorem whole_pow_spec (stmt : Statement) (hlay : Layout stmt.terms) (n : Std.Usize)
    (hn : n.val < stmt.terms.ops.length) :
    whole_pow stmt n ⦃ b => b = true → WholeAt stmt n.val ⦄ := by
  unfold whole_pow
  have hopl : stmt.terms.ops.length = stmt.terms.ops.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
  have hop : stmt.terms.ops.val[n.val]? = some co := by
    rw [List.getElem?_eq_getElem (by omega), hco]
  cases hsort : stmt.sorting with
  | Lang l => simp
  | Term c =>
    cases co
    case TermUnary up =>
      cases up
      case IntegerPow =>
        simp only
        step with children_spec stmt.terms hlay n hn as ⟨ch, hch⟩
        have hchl : ch.length = ch.val.length := rfl
        by_cases h2 : ch.val.length = 2
        swap
        · rw [if_neg' (fun h => h2 (by
            have := congrArg UScalar.val h; rw [Slice.len_val] at this; simpa using this))]
          simp
        rw [if_pos' (by rw [usize_eq_iff, Slice.len_val]; exact h2)]
        step with Slice.index_usize_spec ch 1#usize (by simp; omega) as ⟨q, hq⟩
        have hkids : childrenOf stmt.terms n.val = [(ch.val[0]'(by omega)).val, q.val] := by
          rw [← hch, hq]
          apply List.ext_getElem (by simp [dims]; omega)
          intro i hi _
          simp only [dims, List.length_map] at hi
          rcases i with _ | _ | i
          · simp [dims]
          · simp [dims]
          · omega
        have hqlt : q.val < stmt.terms.ops.length :=
          child_lt stmt hlay hn (by rw [hkids]; simp)
        step with alloc.vec.Vec.index_usize_spec stmt.terms.ops q hqlt as ⟨co1, hco1⟩
        cases co1
        case IntLit v =>
          simp only
          obtain ⟨o, ho, hov⟩ := index_of_eq v (alloc.vec.Vec.len c.params)
          rw [ho, bind_ok]
          cases o with
          | none => simp
          | some k =>
            simp only [Option.map_some, alloc.vec.Vec.len_val] at hov
            have hk : k.val < c.params.length := by
              have := hov.symm; unfold idx at this
              split at this
              · rename_i hh; simp at this; omega
              · simp at this
            simp only
            step with alloc.vec.Vec.index_usize_spec c.params k hk as ⟨pc, hpc⟩
            intro hge
            have h0 : (0#i64 : Std.I64) ≤ pc.exponent := by simpa using hge
            refine ⟨c, hsort, hop, _, q.val, v.val, k.val, pc, hkids, ?_, hov.symm, ?_,
              by simpa using (IScalar.le_equiv _ _).mp h0⟩
            · unfold intAt
              rw [List.getElem?_eq_getElem (by omega), ← hco1]
            · rw [List.getElem?_eq_getElem hk, hpc]
        all_goals simp
      all_goals simp
    all_goals simp

/-- Which of the statement's nodes the replay knows to be terms of a real dtype: one flag per node,
each set only of a node `RealAt`. -/
def RealOk (stmt : Statement) (real : Slice Bool) : Prop :=
  real.length = stmt.terms.ops.length ∧ ∀ n < real.length, real.val[n]! = true → RealAt stmt n

/-- `Cong(a, b)` at step `i`: where it concludes, `a` and `b` agree at its level. -/
theorem cong_spec {t : RuleTable} (stmt : Statement) (cert : EquationalCert) (M : Model stmt t)
    (real : Slice Bool) (rp : Replay)
    (i a b : Std.Usize) (hlay : Layout stmt.terms) (hsteps : StepsLaid cert)
    (hi : i.val < cert.steps.length) (hlen : rp.concls.length = i.val) (hv : Valid M rp)
    (hreal : RealOk stmt real) :
    cong stmt cert t real rp i a b ⦃ r => ∀ c, r = .Ok c →
      ConclOk M (rp.concl_args.val.map (·.val)) c ⦄ := by
  unfold cong
  dsimp only
  have hopl : stmt.terms.ops.length = stmt.terms.ops.val.length := rfl
  split_ifs with hna hnb
  · simp only [WP.spec_ok]
    intro c h
    cases h
  · simp only [WP.spec_ok]
    intro c h
    cases h
  have ha : a.val < stmt.terms.ops.length := by
    rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at hna; omega
  have hb : b.val < stmt.terms.ops.length := by
    rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at hnb; omega
  step with children_spec stmt.terms hlay a ha as ⟨left, hleft⟩
  step with children_spec stmt.terms hlay b hb as ⟨right, hright⟩
  step with step_args_spec cert hsteps i hi as ⟨args, _⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨co1, hco1⟩
  step with same_ops_sound as ⟨same, hsame⟩
  by_cases hs : same = true
  swap
  · rw [if_neg' hs, WP.spec_ok]
    intro c h
    cases h
  rw [if_pos' hs]
  have hab : co = co1 := hsame hs
  have hll : left.length = left.val.length := rfl
  have hrl : right.length = right.val.length := rfl
  have hal : args.length = args.val.length := rfl
  by_cases hlr : left.length = right.length
  swap
  · rw [if_pos' ((len_bne_iff' left right).mpr hlr), WP.spec_ok]
    intro c h
    cases h
  rw [if_neg' (fun h => (len_bne_iff' left right).mp h hlr)]
  by_cases hal' : args.length = left.length
  swap
  · rw [if_pos' ((len_bne_iff' args left).mpr hal'), WP.spec_ok]
    intro c h
    cases h
  rw [if_neg' (fun h => (len_bne_iff' args left).mp h hal')]
  have hkid : ∀ (m : Std.Usize) (ch : Slice Std.Usize), m.val < stmt.terms.ops.length →
      dims ch = childrenOf stmt.terms m.val → ∀ k < ch.length, ch.val[k]!.val < real.length := by
    intro m ch hm hch k hk
    rw [hreal.1]
    apply child_lt stmt hlay hm
    rw [← hch, getElem!_pos ch.val k hk]
    exact List.mem_map_of_mem (List.getElem_mem hk)
  step with whole_pow_spec stmt hlay a ha as ⟨whole, hwhole⟩
  step with cong_level_spec M real rp i co a.val whole left right args hlen hv hal' (by omega)
    hwhole hreal.2 (hkid a left ha hleft) (hkid b right hb hright) as ⟨r, hr⟩
  rcases r with level | f
  · simp only [branch_ok, bind_ok, WP.spec_ok]
    intro c h
    cases h
    obtain ⟨hall, hexact, hphase⟩ := hr level rfl
    apply M.cong
    · rw [List.getElem?_eq_getElem (show a.val < stmt.terms.ops.val.length by omega),
        List.getElem?_eq_getElem (show b.val < stmt.terms.ops.val.length by omega), ← hco, ← hco1,
        hab]
    · rw [← hleft, ← hright]
      apply List.forall₂_iff_get.mpr
      refine ⟨by simp [dims]; omega, fun k hk1 hk2 => ?_⟩
      have := hall k (by simp [dims] at hk1; omega)
      simpa [dims, getElem!_pos left.val k (by simp [dims] at hk1; omega),
        getElem!_pos right.val k (by simp [dims] at hk2; omega)] using this
    · intro hre op hop k hk
      rw [List.getElem?_eq_getElem (show a.val < stmt.terms.ops.val.length by omega), ← hco] at hop
      cases hop
      rw [← hleft] at hk
      have hk2 : k < left.val.length := by simpa [dims] using hk
      rw [← hleft, ← hright, getElem!_map_val (by omega), getElem!_map_val (by omega)]
      exact hexact hre k (by omega)
    · intro op hop hph k hk
      rw [List.getElem?_eq_getElem (show a.val < stmt.terms.ops.val.length by omega), ← hco] at hop
      cases hop
      rw [← hleft] at hk
      have hk2 : k < left.val.length := by simpa [dims] using hk
      rw [← hleft, ← hright, getElem!_map_val (by omega), getElem!_map_val (by omega)]
      exact hphase hph k (by omega)
  · simp [branch_err, from_residual_err]

/-- What any one step may append to the replay's arguments: a seed's, a step's or a head's. -/
def stepRoom (stmt : Statement) (cert : EquationalCert) (t : RuleTable) : ℕ :=
  stmt.seed_args.length + cert.step_args.length + t.head_args.length

/-- A step's outcome is sound: the conclusions are kept, at most `stepRoom` arguments appended,
the replay valid, and a concluded step's conclusion holding over the replay's arguments. -/
def StepOk {stmt : Statement} (cert : EquationalCert) {t : RuleTable} (M : Model stmt t)
    (rp : Replay)
    (out : core.result.Result Concl CertFault × Replay) : Prop :=
  out.2.concls = rp.concls ∧ out.2.concl_args.length ≤ rp.concl_args.length + stepRoom stmt cert t ∧
    Valid M out.2 ∧ ∀ c, out.1 = .Ok c → ConclOk M (out.2.concl_args.val.map (·.val)) c

/-- Appending arguments keeps a replay valid. -/
theorem valid_append {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (v : alloc.vec.Vec Std.Usize) (ys : List Std.Usize) (hv : Valid M rp)
    (hvy : v.val = rp.concl_args.val ++ ys) : Valid M { rp with concl_args := v } := by
  intro j hj
  simp only [hvy, List.map_append]
  exact conclOk_append M _ _ _ (hv j hj)

/-- A fact concluded over arguments `ys` appended to the replay's holds where its kind holds of
them. -/
theorem conclOk_appended {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    (old v : alloc.vec.Vec Std.Usize) (ys : List Std.Usize) (k : Std.U16)
    (hvy : v.val = old.val ++ ys) (hk : M.holds k.val (ys.map (·.val))) :
    ConclOk M (v.val.map (·.val)) (.Holds k (alloc.vec.Vec.len old) (alloc.vec.Vec.len v)) := by
  have hvl : v.val.length = old.val.length + ys.length := by rw [hvy, List.length_append]
  have h1 : old.length = old.val.length := rfl
  have h2 : v.length = v.val.length := rfl
  simp only [ConclOk, alloc.vec.Vec.len_val]
  refine ⟨by omega, by simp, ?_⟩
  rw [h1, h2, hvl, Nat.add_sub_cancel_left, hvy, List.map_append, List.drop_left' (by simp),
    List.take_of_length_le (by simp)]
  exact hk

/-! ## Seeds -/

/-- The certificate's seed spans are well formed. -/
def SeedsLaid (stmt : Statement) : Prop :=
  stmt.seed_indptr.length = stmt.seeds.length + 1 ∧
    SpansOk (vdims stmt.seed_indptr) stmt.seed_args.length

/-- Span `r` of `xs` under `ip`, as `spanOf` and as the checker slices it. -/
theorem spanOf_eq {α : Type} [Inhabited α] (ip : alloc.vec.Vec Std.Usize) (xs : List α) (r : ℕ)
    (hr : r + 1 < ip.length) :
    spanOf ip xs r = xs.slice (vdims ip)[r]! (vdims ip)[r + 1]! := by
  have hl : (vdims ip).length = ip.val.length := by simp [vdims]
  have hipl : ip.length = ip.val.length := rfl
  rw [getElem!_pos (vdims ip) r (by omega), getElem!_pos (vdims ip) (r + 1) (by omega)]
  unfold spanOf
  rw [getElem!_pos ip.val r (by omega), getElem!_pos ip.val (r + 1) (by omega)]
  simp [vdims, List.slice]

/-- `seed`'s first loop ends. -/
theorem seed_loop0_spec (args : Slice Std.Usize) (n j : Std.Usize) (hj : j.val ≤ args.length) :
    seed_loop0 args n j ⦃ _ => True ⦄ := by
  unfold seed_loop0
  apply loop.spec_decr_nat (fun j1 : Std.Usize => args.length - j1.val)
    (fun j1 : Std.Usize => j1.val ≤ args.length)
  · intro j1 hj1
    unfold seed_loop0.body
    dsimp only
    have hcap : args.val.length ≤ Usize.max := args.property
    have hal : args.length = args.val.length := rfl
    split
    · rename_i hlt
      have hlt' : j1.val < args.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨a, _⟩
      split
      · step with Usize.add_spec as ⟨j2, hj2⟩
        exact ⟨by omega, by omega⟩
      · simp only [WP.spec_ok]
    · simp only [WP.spec_ok]
  · exact hj

/-- `seed`'s second loop appends the arguments. -/
theorem seed_loop1_spec (v : alloc.vec.Vec Std.Usize) (args : Slice Std.Usize)
    (hroom : v.length + args.length ≤ Usize.max) :
    seed_loop1 v args 0#usize ⦃ w => w.val = v.val ++ args.val ⦄ := by
  unfold seed_loop1
  have hal : args.length = args.val.length := rfl
  have hvl : v.length = v.val.length := rfl
  have hcap : args.val.length ≤ Usize.max := args.property
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Std.Usize) => args.length - st.2.val)
    (fun st => st.2.val ≤ args.length ∧ st.1.val = v.val ++ args.val.take st.2.val)
  · rintro ⟨w, k⟩ ⟨hk, hw⟩
    dsimp only at hk hw ⊢
    unfold seed_loop1.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : k.val < args.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hwl : w.val.length = v.val.length + k.val := by
        rw [hw, List.length_append, List.length_take]; omega
      have hpush : w.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨w1, hw1⟩
      step with Usize.add_spec as ⟨k1, hk1⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hw1, hk1, take_succ_of_lt _ _ (by omega), hw, List.append_assoc, ha]
    · rename_i hge
      have hle : args.length ≤ k.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hw, List.take_of_length_le (by omega)]
  · exact ⟨by simp, by simp⟩

/-- `seed(f)`: a seed's conclusion holds; a fact's arguments are appended to the replay's. -/
theorem seed_spec {t : RuleTable} (stmt : Statement) (cert : EquationalCert) (M : Model stmt t)
    (rp : Replay)
    (f : Std.Usize) (hseeds : SeedsHold M) (hlaid : SeedsLaid stmt) (hv : Valid M rp)
    (hroom : rp.concl_args.length + stmt.seed_args.length ≤ Usize.max) :
    seed stmt rp f ⦃ StepOk cert M rp ⦄ := by
  unfold seed StepOk
  dsimp only
  split_ifs with hnf
  · simp [hv]
  have hf : f.val < stmt.seeds.length := by
    rw [ge_iff_le, UScalar.le_equiv, alloc.vec.Vec.len_val] at hnf; omega
  have hipl := hlaid.1
  refine spanned_bind_spec stmt.seed_indptr stmt.seed_args hlaid.2 f (by omega) _ _ ?_
  intro args hargs
  have hspan : spanOf stmt.seed_indptr stmt.seed_args.val f.val = args.val := by
    rw [hargs, spanOf_eq _ _ _ (by omega)]
  have hal : args.length = args.val.length := rfl
  have hsl : args.length ≤ stmt.seed_args.length := by
    have : args.val.length ≤ stmt.seed_args.val.length := by rw [hargs]; simp [List.slice]
    exact this
  step with seed_loop0_spec args _ 0#usize (by simp) as ⟨j⟩
  by_cases hj : j < Slice.len args
  · rw [if_pos' hj]
    simp [hv]
  rw [if_neg' hj]
  step with alloc.vec.Vec.index_usize_spec as ⟨s, hs⟩
  have hseed := hseeds f.val hf
  have hsl' : stmt.seeds.length = stmt.seeds.val.length := rfl
  rw [getElem!_pos stmt.seeds.val f.val (by omega), ← hs, hspan] at hseed
  cases s with
  | Fact kind =>
    step with seed_loop1_spec rp.concl_args args (by omega) as ⟨v, hvv⟩
    refine ⟨?_, fun j hj => ?_, fun c hc => ?_⟩
    · have h1 : v.length = v.val.length := rfl
      have h2 : rp.concl_args.length = rp.concl_args.val.length := rfl
      have h3 : v.val.length = rp.concl_args.val.length + args.val.length := by
        rw [hvv, List.length_append]
      simp only [stepRoom]
      omega
    · rw [hvv, List.map_append]
      exact conclOk_append M _ _ _ (hv j hj)
    · cases hc
      exact conclOk_appended M rp.concl_args v args.val kind hvv hseed
  | Union l =>
    split_ifs with h2
    · have h2' : args.val.length = 2 := by
        have := congrArg UScalar.val h2; rw [Slice.len_val] at this; exact this
      step with Slice.index_usize_spec as ⟨a, ha⟩
      step with Slice.index_usize_spec as ⟨b, hb⟩
      refine ⟨Nat.le_add_right _ _, hv, fun c hc => ?_⟩
      cases hc
      have hx : args.val = [args.val[0]'(by omega), args.val[1]'(by omega)] := by
        apply List.ext_getElem (by simp; omega)
        intro n h1 h2
        match n, h2 with
        | 0, _ => rfl
        | 1, _ => rfl
      rw [hx] at hseed
      rw [ha, hb]
      exact hseed
    · simp [hv]

/-! ## Congruence of facts -/

/-- `pinned(t, k)`: where it does not hold, the table does not pin kind `k`. -/
theorem pinned_spec (t : RuleTable) (k : Std.U16) :
    pinned t k ⦃ b => t.pinned.val[k.val]! = true → b = true ⦄ := by
  unfold pinned
  simp only [lift, bind_ok]
  have hk : (UScalar.cast .Usize k).val = k.val := by
    rw [UScalar.cast_val_eq]
    apply Nat.mod_eq_of_lt
    have := k.hBounds
    rcases Usize.bounds_eq with e | e <;> scalar_tac
  by_cases hlt : k.val < t.pinned.length
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val, hk]; exact hlt))]
    step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
    rename_i h
    have hl : k.val < t.pinned.val.length := hlt
    simp only [hk] at hm
    rw [getElem!_pos t.pinned.val k.val hl] at h
    rw [hm]; exact h
  · rw [if_neg' (fun e => hlt (by
      have := (UScalar.lt_equiv _ _).mp e; rwa [alloc.vec.Vec.len_val, hk] at this))]
    simp only [WP.spec_ok]
    intro h
    have hl : ¬ k.val < t.pinned.val.length := hlt
    rw [getElem!_neg t.pinned.val k.val hl] at h
    cases h

/-- `survives(t, k, l)`: a fact of kind `k` survives agreement at `l`. -/
theorem survives_spec (t : RuleTable) (k : Std.U16) (l : Level) :
    survives t k l ⦃ b => b = true → rankL l ≤ rankL t.facts.val[k.val]! ⦄ := by
  unfold survives
  simp only [lift, bind_ok]
  have hk : (UScalar.cast .Usize k).val = k.val := by
    rw [UScalar.cast_val_eq]
    apply Nat.mod_eq_of_lt
    have := k.hBounds
    rcases Usize.bounds_eq with e | e <;> scalar_tac
  by_cases hlt : k.val < t.facts.length
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val, hk]; exact hlt))]
    simp only [rank_eq, bind_ok]
    step with alloc.vec.Vec.index_usize_spec as ⟨m, hm⟩
    simp only [decide_eq_true_eq]
    intro h
    have hl : k.val < t.facts.val.length := hlt
    simp only [hk] at hm
    rw [getElem!_pos t.facts.val k.val hl, ← hm, ← rankU_val, ← rankU_val]
    exact (UScalar.le_equiv _ _).mp h
  · rw [if_neg' (fun e => hlt (by
      have := (UScalar.lt_equiv _ _).mp e; rwa [alloc.vec.Vec.len_val, hk] at this))]
    simp only [WP.spec_ok, Bool.false_eq_true, false_implies]

/-- `fact_cong`'s loop: the arguments so far follow the replay's, and unless it failed, each
agrees, at the level so far, with the fact argument it replaces, and is that argument where the
fact is `fixed` (its kind pinned). -/
def FactUpTo {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay) (a : ℕ)
    (args : Slice Std.Usize) (fixed : Bool) :
    alloc.vec.Vec Std.Usize × Level × Option CertFault × Std.Usize → Prop
  | (v, level, fault, j) => ∃ ys : List Std.Usize, v.val = rp.concl_args.val ++ ys ∧
    ys.length = j.val ∧ j.val ≤ args.length ∧
    (fault = none → ∀ k < j.val, M.agree level rp.concl_args.val[a + k]!.val ys[k]!.val ∧
      (fixed = true → rp.concl_args.val[a + k]! = ys[k]!))

theorem fact_cong_loop_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    (rp : Replay) (i a : Std.Usize) (args : Slice Std.Usize) (fixed : Bool)
    (hlen : rp.concls.length = i.val)
    (hv : Valid M rp) (ha : a.val + args.length ≤ rp.concl_args.length)
    (hroom : rp.concl_args.length + args.length ≤ Usize.max) :
    fact_cong_loop rp.concls rp.concl_args i a args fixed .Exact none 0#usize ⦃ r =>
      ∃ ys : List Std.Usize, r.1.val = rp.concl_args.val ++ ys ∧ ys.length ≤ args.length ∧
        (r.2.2 = none → ys.length = args.length ∧
          ∀ k < args.length, M.agree r.2.1 rp.concl_args.val[a.val + k]!.val ys[k]!.val ∧
            (fixed = true → rp.concl_args.val[a.val + k]! = ys[k]!)) ⦄ := by
  unfold fact_cong_loop
  have hal : args.length = args.val.length := rfl
  have hcl : rp.concl_args.length = rp.concl_args.val.length := rfl
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Level × Option CertFault × Std.Usize) =>
      (if st.2.2.1.isNone then 1 else 0) + (args.length - st.2.2.2.val))
    (FactUpTo M rp a.val args fixed)
  · rintro ⟨v, level, fault, j⟩ ⟨ys, hvy, hyl, hj, hinv⟩
    unfold fact_cong_loop.body
    cases fault with
    | some f =>
      simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
        ↓reduceIte, WP.spec_ok]
      exact ⟨ys, hvy, by omega, fun h => by cases h⟩
    | none =>
      have hall := hinv rfl
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      by_cases hlt : j.val < args.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨ys, hvy, by omega, fun _ => ⟨by omega, fun k hk => hall k (by omega)⟩⟩
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      have hvl : v.val.length = rp.concl_args.val.length + j.val := by
        rw [hvy, List.length_append, hyl]
      have hv' : Valid M { concls := rp.concls, concl_args := v } :=
        valid_append M rp v ys hv hvy
      step with Slice.index_usize_spec as ⟨s, hs⟩
      step with agreement_spec M { concls := rp.concls, concl_args := v } i s hlen hv' as ⟨r, hr⟩
      rcases r with ⟨x, y, l⟩ | f
      · have hxy := hr x y l rfl
        simp only
        -- A pinned fact's argument must stay on its node.
        apply WP.spec_bind (Pₘ := fun (u : Bool) => u = false → fixed = true → x = y)
        · split
          · simp only [WP.spec_ok]
            intro h _
            simpa using h
          · rename_i hm
            simp only [WP.spec_ok]
            intro _ hm'
            exact absurd hm' hm
        intro moved hmoved
        step with Usize.add_spec as ⟨i3, hi3⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨x', hx'⟩
        have hpre : v.val[i3.val]! = rp.concl_args.val[a.val + j.val]! := by
          rw [hi3, hvy, List.getElem!_append_left _ _ _ (by omega)]
        by_cases hx : x = x'
        swap
        · rw [if_pos' (by simpa using hx), WP.spec_ok]
          exact ⟨⟨ys, hvy, hyl, hj, fun h => by cases h⟩, by drop_tac⟩
        rw [if_neg' (by simp [hx])]
        by_cases hu : moved = true
        · rw [if_pos' hu, WP.spec_ok]
          exact ⟨⟨ys, hvy, hyl, hj, fun h => by cases h⟩, by drop_tac⟩
        rw [if_neg' hu]
        have hfix : fixed = true → x = y := hmoved (Bool.eq_false_iff.mpr hu)
        have hpush : v.val.length < Usize.max := by omega
        step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
        rw [join_eq]
        simp only [bind_ok]
        step with Usize.add_spec as ⟨j1, hj1⟩
        refine ⟨⟨ys ++ [y], by rw [hv1, hvy, List.append_assoc], by simp; omega, by omega,
          fun _ k hk => ?_⟩, by drop_tac⟩
        by_cases hkj : k = j.val
        · rw [hkj, List.getElem!_append_right _ _ _ (by omega), show j.val - ys.length = 0 by
            omega]
          have hx'' : x' = v.val[i3.val]! := by
            rw [hx', getElem!_pos v.val i3.val (by omega)]
          rw [← hpre, ← hx'', ← hx]
          exact ⟨M.agree_join_right hxy, hfix⟩
        · rw [List.getElem!_append_left _ _ _ (by omega)]
          obtain ⟨hk1, hk2⟩ := hall k (by omega)
          exact ⟨M.agree_join_left hk1, hk2⟩
      · simp only [WP.spec_ok]
        exact ⟨⟨ys, hvy, hyl, hj, fun h => by cases h⟩, by drop_tac⟩
  · exact ⟨[], by simp, rfl, by simp, fun _ k hk => absurd hk (by simp)⟩

/-- `FactCong(s)` at step `i`: a fact argument by argument in agreement with fact `s`, at a level
the fact survives, holds; its arguments are appended to the replay's. -/
theorem fact_cong_spec {t : RuleTable} (stmt : Statement) (cert : EquationalCert) (M : Model stmt t)
    (rp : Replay)
    (i s : Std.Usize) (hsteps : StepsLaid cert) (hi : i.val < cert.steps.length)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp)
    (hroom : rp.concl_args.length + cert.step_args.length ≤ Usize.max) :
    fact_cong cert t rp i s ⦃ StepOk cert M rp ⦄ := by
  unfold fact_cong StepOk
  have hcl : rp.concl_args.length = rp.concl_args.val.length := rfl
  by_cases hsi : s.val < i.val
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega))]
    simp [hv]
  rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
  have hsl : s.val < rp.concls.val.length := by
    have : rp.concls.length = rp.concls.val.length := rfl
    omega
  step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
  have hok := hv s.val (by omega)
  rw [getElem!_pos rp.concls.val s.val hsl, ← hc] at hok
  cases c with
  | Eq _ _ _ => simp [hv]
  | Holds k a b =>
    obtain ⟨hab, hb, hk⟩ := hok
    simp only [List.length_map] at hb
    step with step_args_spec cert hsteps i hi as ⟨args, hargs⟩
    have hal : args.length = args.val.length := rfl
    have hasl : args.length ≤ cert.step_args.length := by
      have : args.val.length ≤ cert.step_args.val.length := by rw [hargs]; simp [List.slice]
      exact this
    step with Usize.sub_spec as ⟨d, hd⟩
    by_cases hne : args.length = d.val
    swap
    · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val]; exact hne)]
      simp [hv]
    rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, not_not]; exact hne)]
    step with pinned_spec t k as ⟨fixed, hfixed⟩
    step with fact_cong_loop_spec M rp i a args fixed hlen hv (by omega) (by omega) as
      ⟨v, level, fault, ys, hvy, hysl, hys⟩
    have hv' : Valid M { rp with concl_args := v } := valid_append M rp v ys hv hvy
    have hgrow : v.length ≤ rp.concl_args.length + stepRoom stmt cert t := by
      have h1 : v.length = v.val.length := rfl
      have h3 : v.val.length = rp.concl_args.val.length + ys.length := by
        rw [hvy, List.length_append]
      simp only [stepRoom]
      omega
    cases fault with
    | some f => simp [hv', hgrow]
    | none =>
      obtain ⟨hyl, hagree⟩ := hys rfl
      step with survives_spec t k level as ⟨b1, hb1⟩
      by_cases hsv : b1 = true
      swap
      · rw [if_neg' hsv]
        simp [hv', hgrow]
      rw [if_pos' hsv, WP.spec_ok]
      refine ⟨rfl, hgrow, hv', fun c hc => ?_⟩
      cases hc
      refine conclOk_appended M rp.concl_args v ys k hvy ?_
      refine M.moves k.val level _ _ (hb1 hsv) ?_ ?_ hk
      · apply List.forall₂_iff_get.mpr
        refine ⟨by simp; omega, fun n h1 h2 => ?_⟩
        simp only [List.length_take, List.length_drop, List.length_map] at h1
        have := (hagree n (by omega)).1
        simp only [List.get_eq_getElem, List.getElem_take, List.getElem_drop, List.getElem_map]
        rw [getElem!_pos rp.concl_args.val (a.val + n) (by omega),
          getElem!_pos ys n (by simp at h2; omega)] at this
        exact this
      · -- A pinned kind's fact stayed on its nodes.
        intro hp
        apply List.ext_getElem (by simp; omega)
        intro n h1 h2
        simp only [List.length_take, List.length_drop, List.length_map] at h1
        have := (hagree n (by omega)).2 (hfixed hp)
        simp only [List.getElem_take, List.getElem_drop, List.getElem_map]
        rw [getElem!_pos rp.concl_args.val (a.val + n) (by omega),
          getElem!_pos ys n (by simp at h2; omega)] at this
        exact congrArg (fun u : Std.Usize => u.val) this

/-! ## Operators against patterns -/

/-- `same_bytes`' loop: the bytes before `j` are the same. -/
theorem same_bytes_loop_spec (x y : Slice Std.U8) :
    same_bytes_loop x y 0#usize ⦃ j => j.val ≤ x.length ∧ j.val ≤ y.length ∧
      x.val.take j.val = y.val.take j.val ∧
      (j.val < x.length → j.val < y.length → x.val[j.val]! ≠ y.val[j.val]!) ⦄ := by
  unfold same_bytes_loop
  have hxl : x.length = x.val.length := rfl
  have hyl : y.length = y.val.length := rfl
  have hcap : x.val.length ≤ Usize.max := x.property
  apply loop.spec_decr_nat (fun j : Std.Usize => x.length - j.val)
    (fun j : Std.Usize => j.val ≤ x.length ∧ j.val ≤ y.length ∧
      x.val.take j.val = y.val.take j.val)
  · rintro j ⟨hjx, hjy, htake⟩
    unfold same_bytes_loop.body
    dsimp only
    by_cases hx : j.val < x.length
    swap
    · rw [if_neg' (fun h => hx ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hjx, hjy, htake, fun h => absurd h hx⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hx)]
    by_cases hy : j.val < y.length
    swap
    · rw [if_neg' (fun h => hy ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hjx, hjy, htake, fun _ h => absurd h hy⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hy)]
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with Slice.index_usize_spec as ⟨b, hb⟩
    by_cases hab : a = b
    · rw [if_pos' hab]
      step with Usize.add_spec as ⟨j1, hj1⟩
      refine ⟨by omega, by omega, ?_, by omega⟩
      rw [hj1, take_succ_of_lt _ _ (by omega), take_succ_of_lt _ _ (by omega), htake, ← ha,
        ← hb, hab]
    · rw [if_neg' hab]
      simp only [WP.spec_ok]
      refine ⟨hjx, hjy, htake, fun _ _ => ?_⟩
      rw [getElem!_pos x.val j.val (by omega), getElem!_pos y.val j.val (by omega), ← ha, ← hb]
      exact hab
  · exact ⟨by simp, by simp, by simp⟩

/-- `same_bytes(x, y)` holds only of the same bytes. -/
theorem same_bytes_spec (x y : Slice Std.U8) :
    same_bytes x y ⦃ r => r = true → x.val = y.val ⦄ := by
  unfold same_bytes
  have hxl : x.length = x.val.length := rfl
  have hyl : y.length = y.val.length := rfl
  step with same_bytes_loop_spec as ⟨j, hjx, hjy, htake, _⟩
  by_cases hjx' : j = Slice.len x
  · rw [if_pos' hjx']
    simp only [WP.spec_ok, decide_eq_true_eq]
    intro hjy'
    have h1 : j.val = x.length := by rw [hjx', Slice.len_val]
    have h2 : j.val = y.length := by rw [hjy', Slice.len_val]
    rw [← List.take_of_length_le (show x.val.length ≤ j.val by omega),
      ← List.take_of_length_le (l := y.val) (show y.val.length ≤ j.val by omega), htake]
  · rw [if_neg' hjx']
    simp only [WP.spec_ok, Bool.false_eq_true, false_implies]

/-- String `s` of `bytes` under well formed spans `indptr`, sliced. -/
theorem str_at_spec (bytes : Slice Std.U8) (indptr : Slice Std.Usize) (s : Std.U32)
    (hsp : SpansOk (indptr.val.map (·.val)) bytes.length) (hs : s.val + 1 < indptr.length) :
    str_at bytes indptr s ⦃ r => r.val =
      bytes.val.slice (indptr.val.map (·.val))[s.val]! (indptr.val.map (·.val))[s.val + 1]! ⦄ := by
  unfold str_at
  simp only [lift, bind_ok]
  have hc : (UScalar.cast .Usize s).val = s.val := u32_usize s
  have hil : indptr.length = indptr.val.length := rfl
  have hml : (indptr.val.map (·.val)).length = indptr.length := by simp
  have hget : ∀ k, k < indptr.length → (indptr.val[k]!).val = (indptr.val.map (·.val))[k]! := by
    intro k hk
    rw [getElem!_pos indptr.val k hk, getElem!_pos _ k (by rw [hml]; omega)]
    simp
  step with Slice.index_usize_spec as ⟨i1, hi1⟩
  step with Usize.add_spec as ⟨i3, hi3⟩
  step with Slice.index_usize_spec as ⟨i4, hi4⟩
  have h1 : i1.val = (indptr.val.map (·.val))[s.val]! := by
    rw [← hget s.val (by omega), getElem!_pos indptr.val s.val (by omega)]
    simp only [hi1, hc]
  have h4 : i4.val = (indptr.val.map (·.val))[s.val + 1]! := by
    rw [← hget (s.val + 1) (by omega), getElem!_pos indptr.val (s.val + 1) (by omega)]
    simp only [hi4, hi3, hc]
  have hle : i1.val ≤ i4.val := by
    rw [h1, h4]; exact spans_mono hsp _ (by rw [hml]; omega)
  have hend : i4.val ≤ bytes.length := by
    rw [h4]; exact spans_le_last hsp _ (by rw [hml]; omega)
  step as ⟨r, hr, _⟩
  rw [hr, h1, h4]

/-- An operator equal to a pattern's that is no string atom matches it. -/
theorem opMatches_of_eq (stmt : Statement) (t : RuleTable) {got want : CheckedOp}
    (h : got = want) (hs : ∀ a, got ≠ .StrLit a) : opMatches stmt t got want := by
  subst h
  cases got <;> first | exact absurd rfl (hs _) | simp [opMatches]

/-- `same_op(dag, t, got, want)`: a term's operator matches a pattern's, a string atom by its
bytes. -/
theorem same_op_spec (stmt : Statement) (t : RuleTable) (got want : CheckedOp)
    (hd : SpansOk (vdims stmt.terms.str_indptr) stmt.terms.str_bytes.length)
    (ht : SpansOk (vdims t.str_indptr) t.str_bytes.length)
    (hw : ∀ b, want = .StrLit b → b.val + 1 < t.str_indptr.length) :
    same_op stmt.terms t got want ⦃ r => r = true → opMatches stmt t got want ⦄ := by
  unfold same_op
  cases got
  case StrLit a =>
    cases want
    case StrLit b =>
      have hne := hd.1
      have hpos : 0 < stmt.terms.str_indptr.length := by
        have : (vdims stmt.terms.str_indptr).length = stmt.terms.str_indptr.length := by
          simp [vdims]
        rw [← this]; exact List.length_pos_iff.mpr hne
      step with names_str_spec (alloc.vec.Vec.deref stmt.terms.str_indptr) a
        (by rw [deref_length]; exact hpos) as ⟨n, hn⟩
      rw [deref_length] at hn
      by_cases hlt : a.val < stmt.terms.str_indptr.length - 1
      swap
      · simp [hn, hlt]
      rw [hn, decide_eq_true hlt, if_pos' rfl]
      have hb := hw b rfl
      have hdl : stmt.terms.str_indptr.length = stmt.terms.str_indptr.val.length := rfl
      have htl : t.str_indptr.length = t.str_indptr.val.length := rfl
      step with str_at_spec (alloc.vec.Vec.deref stmt.terms.str_bytes)
        (alloc.vec.Vec.deref stmt.terms.str_indptr) a (by simpa [alloc.vec.Vec.deref] using hd)
        (by simp [alloc.vec.Vec.deref]; omega) as ⟨x, hx⟩
      step with str_at_spec (alloc.vec.Vec.deref t.str_bytes) (alloc.vec.Vec.deref t.str_indptr) b
        (by simpa [alloc.vec.Vec.deref] using ht) (by simp [alloc.vec.Vec.deref]; omega) as ⟨y, hy⟩
      apply WP.spec_mono (same_bytes_spec x y)
      intro r h hr
      have hxy := h hr
      simp only [opMatches, strOf]
      rw [spanOf_eq _ _ _ (by omega), spanOf_eq _ _ _ (by omega)]
      simp only [alloc.vec.Vec.deref, Slice.from_val] at hx hy
      rw [← hx, ← hy, hxy]
    all_goals
      apply WP.spec_mono (same_ops_sound _ _)
      intro r h hr
      cases h hr
  all_goals
    apply WP.spec_mono (same_ops_sound _ _)
    intro r h hr
    exact opMatches_of_eq stmt t (h hr) (by intro a e; cases e)


/-! ## Patterns -/


/-- The table's patterns are well laid out: each row's pattern nodes a span of `pats`, each
pattern node's children a span of `pat_children`, each pattern string a table string. -/
def PatsLaid (t : RuleTable) : Prop :=
  t.pat_rows.length = t.levels.length + 1 ∧ SpansOk (vdims t.pat_rows) t.pats.length ∧
    t.pat_indptr.length = t.pats.length + 1 ∧
    SpansOk (vdims t.pat_indptr) t.pat_children.length ∧
    SpansOk (vdims t.str_indptr) t.str_bytes.length ∧
    ∀ g < t.pats.length, ∀ b, t.pats.val[g]! = .Op (.StrLit b) → b.val + 1 < t.str_indptr.length

/-- Pattern node `p` of the row at `base` binds `bound`'s node `p`: any node for a variable, an
operator's node that operator over the nodes its pattern children are bound to. -/
def BindsAt (stmt : Statement) (t : RuleTable) (base p : ℕ) (bound : List ℕ) : Prop :=
  match t.pats.val[base + p]! with
  | .Var => True
  | .Op op => (∃ got, stmt.terms.ops.val[bound[p]!]? = some got ∧ opMatches stmt t got op) ∧
    childrenOf stmt.terms bound[p]! = (patKids t (base + p)).map (bound[·]!)

/-- `pattern_node_binds`' loop: each child before `j` is the node its pattern child is bound to. -/
theorem pattern_node_binds_loop_spec (bound kids pats : Slice Std.Usize)
    (hl : kids.length = pats.length) :
    pattern_node_binds_loop bound kids pats 0#usize ⦃ j => j.val ≤ kids.length ∧
      ∀ k < j.val, pats.val[k]!.val < bound.length ∧
        kids.val[k]! = bound.val[pats.val[k]!.val]! ⦄ := by
  unfold pattern_node_binds_loop
  have hkl : kids.length = kids.val.length := rfl
  have hpl : pats.length = pats.val.length := rfl
  have hbl : bound.length = bound.val.length := rfl
  have hcap : kids.val.length ≤ Usize.max := kids.property
  apply loop.spec_decr_nat (fun j : Std.Usize => kids.length - j.val)
    (fun j : Std.Usize => j.val ≤ kids.length ∧ ∀ k < j.val, pats.val[k]!.val < bound.length ∧
      kids.val[k]! = bound.val[pats.val[k]!.val]!)
  · rintro j ⟨hj, hall⟩
    unfold pattern_node_binds_loop.body
    dsimp only
    by_cases hlt : j.val < kids.length
    swap
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
    step with Slice.index_usize_spec as ⟨q, hq⟩
    by_cases hqb : q.val < bound.length
    swap
    · rw [if_neg' (fun h => hqb ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hqb)]
    step with Slice.index_usize_spec as ⟨c, hc⟩
    step with Slice.index_usize_spec as ⟨m, hm⟩
    by_cases hcm : c = m
    · rw [if_pos' hcm]
      step with Usize.add_spec as ⟨j1, hj1⟩
      refine ⟨by omega, fun k hk => ?_, by omega⟩
      by_cases hkj : k = j.val
      · rw [hkj, getElem!_pos pats.val j.val (by omega), ← hq,
          getElem!_pos kids.val j.val (by omega), ← hc, hcm, hm,
          getElem!_pos bound.val q.val (by omega)]
        exact ⟨hqb, rfl⟩
      · exact hall k (by omega)
    · rw [if_neg' hcm]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
  · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩

/-- `pattern_node_binds(dag, t, base, p, bound)`: pattern node `p` of the row at `base` binds. -/
theorem pattern_node_binds_spec (stmt : Statement) (t : RuleTable) (hlay : Layout stmt.terms)
    (hpats : PatsLaid t) (base p : Std.Usize) (bound : Slice Std.Usize)
    (hg : base.val + p.val < t.pats.length) (hp : p.val < bound.length)
    (hm : bound.val[p.val]!.val < stmt.terms.ops.length) :
    pattern_node_binds stmt.terms t base p bound ⦃ b => b = true →
      BindsAt stmt t base.val p.val (bound.val.map (·.val)) ⦄ := by
  obtain ⟨-, -, hipl, hisp, hstr, hpstr⟩ := hpats
  have hbl : bound.length = bound.val.length := rfl
  have hpl : t.pats.length = t.pats.val.length := rfl
  unfold pattern_node_binds BindsAt
  step with Usize.add_spec as ⟨g, hgv⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨pat, hpat⟩
  rw [← hgv, getElem!_pos t.pats.val g.val (by omega), ← hpat]
  cases pat with
  | Var => simp only [WP.spec_ok, implies_true]
  | Op op =>
    step with Slice.index_usize_spec as ⟨m, hmv⟩
    have hm' : m.val < stmt.terms.ops.length := by
      rw [hmv, ← getElem!_pos bound.val p.val (by omega)]; exact hm
    step with children_spec stmt.terms hlay m hm' as ⟨kids, hkids⟩
    refine spanned_bind_spec t.pat_indptr t.pat_children hisp g (by omega) _ _ ?_
    intro pats hpats'
    step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
    have hd := hlay.2.2.2.1
    step with same_op_spec stmt t co op hd hstr (fun b hb => hpstr g.val (by omega) b
      (by rw [getElem!_pos t.pats.val g.val (by omega), ← hpat, hb])) as ⟨same, hsame⟩
    by_cases hs : same = true
    swap
    · rw [if_neg' hs]
      simp only [WP.spec_ok, Bool.false_eq_true, false_implies]
    rw [if_pos' hs]
    have hkl : kids.length = kids.val.length := rfl
    have hpl' : pats.length = pats.val.length := rfl
    by_cases hlen : kids.length = pats.length
    swap
    · rw [if_pos' ((len_bne_iff' kids pats).mpr hlen)]
      simp only [WP.spec_ok, Bool.false_eq_true, false_implies]
    rw [if_neg' (fun h => (len_bne_iff' kids pats).mp h hlen)]
    step with pattern_node_binds_loop_spec bound kids pats hlen as ⟨j, hj, hall⟩
    simp only [decide_eq_true_eq]
    intro hjk
    have hjk' : j.val = kids.length := by rw [hjk, Slice.len_val]
    have hmb : bound.val[p.val]! = m := by
      rw [getElem!_pos bound.val p.val (by omega), hmv]
    refine ⟨⟨co, ?_, hsame hs⟩, ?_⟩
    · rw [getElem!_map_val (by omega), hmb, hco,
        List.getElem?_eq_getElem (show m.val < stmt.terms.ops.val.length from hm')]
    · rw [getElem!_map_val (by omega), hmb, ← hkids]
      unfold patKids
      rw [spanOf_eq _ _ _ (by omega), ← hpats']
      apply List.ext_getElem (by simp [dims]; omega)
      intro k h1 h2
      simp only [dims, List.length_map] at h1
      have hk := hall k (by omega)
      simp only [dims, List.getElem_map]
      rw [getElem!_pos kids.val k (by omega)] at hk
      have h1' : (pats.val[k]'(by omega)).val < bound.val.length := by
        have := hk.1; rwa [getElem!_pos pats.val k (by omega)] at this
      rw [hk.2, getElem!_pos pats.val k (by omega), getElem!_map_val h1']

/-- `binds(dag, t, base, bound)`: every pattern node of the row at `base` binds `bound`. -/
theorem binds_spec (stmt : Statement) (t : RuleTable) (hlay : Layout stmt.terms)
    (hpats : PatsLaid t) (base : Std.Usize) (bound : Slice Std.Usize)
    (hg : base.val + bound.length ≤ t.pats.length) :
    binds stmt.terms t base bound ⦃ b => b = true → ∀ p < bound.length,
      bound.val[p]!.val < stmt.terms.ops.length ∧
      BindsAt stmt t base.val p (bound.val.map (·.val)) ⦄ := by
  unfold binds binds_loop
  have hbl : bound.length = bound.val.length := rfl
  have hcap : bound.val.length ≤ Usize.max := bound.property
  apply loop.spec_decr_nat
    (fun (st : Bool × Std.Usize) => (if st.1 then 1 else 0) + (bound.length - st.2.val))
    (fun (st : Bool × Std.Usize) => st.2.val ≤ bound.length ∧ (st.1 = true → ∀ p < st.2.val,
      bound.val[p]!.val < stmt.terms.ops.length ∧
      BindsAt stmt t base.val p (bound.val.map (·.val))))
  · rintro ⟨ok1, p⟩ ⟨hp, hall⟩
    dsimp only at hp hall
    unfold binds_loop.body
    dsimp only
    cases ok1 with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok, false_implies]
    | true =>
      rw [if_pos' rfl]
      by_cases hlt : p.val < bound.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        intro _ q hq
        exact hall rfl q (by omega)
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨m, hmv⟩
      have hmb : bound.val[p.val]! = m := by rw [getElem!_pos bound.val p.val (by omega), hmv]
      by_cases hmo : m.val < stmt.terms.ops.length
      · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hmo))]
        step with pattern_node_binds_spec stmt t hlay hpats base p bound (by omega) hlt
          (by rw [hmb]; exact hmo) as ⟨b, hb⟩
        step with Usize.add_spec as ⟨p1, hp1⟩
        refine ⟨by omega, fun h q hq => ?_, ?_⟩
        · by_cases hqp : q = p.val
          · rw [hqp, hmb]; exact ⟨hmo, hb h⟩
          · exact hall rfl q (by omega)
        · cases b <;> simp <;> omega
      · rw [if_neg' (fun e => hmo (by
          have := (UScalar.lt_equiv _ _).mp e; rwa [alloc.vec.Vec.len_val] at this))]
        simp only [bind_ok]
        step with Usize.add_spec as ⟨p1, hp1⟩
        exact ⟨by omega, (fun h => by cases h), by simp; omega⟩
  · exact ⟨by simp, fun _ p hp => absurd hp (by simp)⟩


/-! ## Guards -/

/-- Whether a guard cites a premise: an equality or a fact does, a primitive does not. -/
def citesG : Guard → Bool
  | .Prim _ => false
  | _ => true

theorem cites_eq (g : Guard) : cites g = ok (citesG g) := by cases g <;> simp [cites, citesG]

/-- What guard `g` asserts of its argument nodes `xs` at level `l`. -/
def GuardWant {stmt : Statement} {t : RuleTable} (M : Model stmt t) (l : Level) :
    Guard → List ℕ → Prop
  | .Eq, [x, y] => M.agree l x y
  | .Eq, _ => False
  | .Fact k, xs => M.holds k.val xs
  | .Prim p, xs => PrimHolds stmt p xs

/-- What a guard asserts at a level holds at every looser one. -/
theorem guardWant_mono {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    {l m : Level} (h : rankL l ≤ rankL m) (g : Guard) (xs : List ℕ)
    (hg : GuardWant M l g xs) : GuardWant M m g xs := by
  cases g with
  | Eq =>
    match xs, hg with
    | [x, y], hg => exact M.mono l m x y h hg
  | Fact k => exact hg
  | Prim p => exact hg

/-- `fact_premise(s, kind, want)`: conclusion `s`, before step `i`, states fact `kind` of `want`. -/
theorem fact_premise_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    (rp : Replay) (i s : Std.Usize) (kind : Std.U16) (want : Slice Std.Usize)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp) :
    fact_premise rp i s kind want ⦃ r => ∀ l, r = .Ok l →
      M.holds kind.val (want.val.map (·.val)) ⦄ := by
  unfold fact_premise
  by_cases hsi : s.val < i.val
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by omega))]
    simp
  rw [if_neg' (fun h => by have := (UScalar.le_equiv _ _).mp h; omega)]
  have hsl : s.val < rp.concls.val.length := by
    have : rp.concls.length = rp.concls.val.length := rfl
    omega
  step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
  have hok := hv s.val (by omega)
  rw [getElem!_pos rp.concls.val s.val hsl, ← hc] at hok
  cases c with
  | Eq _ _ _ => simp
  | Holds k a b =>
    obtain ⟨hab, hb, hk⟩ := hok
    simp only [List.length_map] at hb
    simp only
    by_cases hkk : k = kind
    swap
    · rw [if_neg' hkk]
      simp
    rw [if_pos' hkk]
    step with alloc.vec.Vec.index_Range_spec as ⟨s1, hs1, _⟩
    step with same_spec as ⟨b1, hb1⟩
    by_cases hsame : b1 = true
    swap
    · rw [if_neg' hsame]
      simp
    rw [if_pos' hsame, WP.spec_ok]
    intro l _
    rw [← hkk, ← (hb1.mp hsame), hs1]
    simpa [List.slice, List.map_take, List.map_drop] using hk

/-- `guard_nodes(t, g, bound)`: guard `g`'s argument nodes, its arguments' bound nodes. -/
theorem guard_nodes_spec (t : RuleTable) (g : Std.Usize) (bound : Slice Std.Usize)
    (hg : g.val + 1 < t.guard_indptr.length)
    (hsp : SpansOk (vdims t.guard_indptr) t.guard_args.length)
    (hargs : ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g.val, a.val < bound.length) :
    guard_nodes t g bound ⦃ want =>
      want.val = (spanOf t.guard_indptr t.guard_args.val g.val).map (bound.val[·.val]!) ⦄ := by
  unfold guard_nodes guard_nodes_loop
  have hipl : t.guard_indptr.length = t.guard_indptr.val.length := rfl
  have hal : t.guard_args.length = t.guard_args.val.length := rfl
  have hipv : (vdims t.guard_indptr).length = t.guard_indptr.length := by simp [vdims]
  have hget : ∀ k, k < t.guard_indptr.length →
      (t.guard_indptr.val[k]!).val = (vdims t.guard_indptr)[k]! := by
    intro k hk
    rw [getElem!_pos t.guard_indptr.val k hk, getElem!_pos (vdims t.guard_indptr) k (by omega)]
    simp [vdims]
  have hk1le : (vdims t.guard_indptr)[g.val + 1]! ≤ t.guard_args.length :=
    spans_le_last hsp _ (by omega)
  have hk01 : (vdims t.guard_indptr)[g.val]! ≤ (vdims t.guard_indptr)[g.val + 1]! :=
    spans_mono hsp _ (by omega)
  have hspan : spanOf t.guard_indptr t.guard_args.val g.val =
      (t.guard_args.val.drop (vdims t.guard_indptr)[g.val]!).take
        ((vdims t.guard_indptr)[g.val + 1]! - (vdims t.guard_indptr)[g.val]!) := by
    rw [spanOf_eq _ _ _ (by omega)]; simp [List.slice]
  step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
  have hk0v : k0.val = (vdims t.guard_indptr)[g.val]! := by
    rw [← hget g.val (by omega), getElem!_pos t.guard_indptr.val g.val (by omega), hk0]
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Std.Usize) => t.guard_args.length - st.2.val)
    (fun st => k0.val ≤ st.2.val ∧ st.2.val ≤ (vdims t.guard_indptr)[g.val + 1]! ∧
      st.1.val = ((t.guard_args.val.drop k0.val).take (st.2.val - k0.val)).map
        (bound.val[·.val]!))
  · rintro ⟨want, k⟩ ⟨hk0k, hkk1, hw⟩
    dsimp only at hk0k hkk1 hw ⊢
    unfold guard_nodes_loop.body
    step with Usize.add_spec as ⟨g1, hg1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
    have hk1v : k1.val = (vdims t.guard_indptr)[g.val + 1]! := by
      rw [← hg1, ← hget g1.val (by omega), getElem!_pos t.guard_indptr.val g1.val (by omega),
        hk1]
    by_cases hlt : k.val < k1.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨a, ha⟩
      have hamem : a ∈ spanOf t.guard_indptr t.guard_args.val g.val := by
        rw [hspan, ha, ← hk0v]
        apply List.mem_iff_getElem.mpr
        refine ⟨k.val - k0.val, by rw [List.length_take, List.length_drop]; omega, ?_⟩
        simp only [List.getElem_take, List.getElem_drop]
        congr 1; omega
      have hab := hargs a hamem
      step with Slice.index_usize_spec as ⟨m, hm⟩
      have hwl : want.val.length = k.val - k0.val := by rw [hw]; simp; omega
      have hpush : want.val.length < Usize.max := by
        have := t.guard_args.property; omega
      step with alloc.vec.Vec.push_spec as ⟨want1, hw1⟩
      step with Usize.add_spec as ⟨k2, hk2⟩
      refine ⟨by omega, by omega, ?_, by omega⟩
      rw [hw1, hk2, hw, show k.val + 1 - k0.val = (k.val - k0.val) + 1 by omega,
        take_succ_of_lt _ _ (by simp; omega), List.map_append]
      have hkk0 : k0.val + (k.val - k0.val) = k.val := by omega
      simp only [List.getElem_drop, List.map_cons, List.map_nil, hkk0]
      rw [← ha, getElem!_pos bound.val a.val (by omega), ← hm]
    · rw [if_neg' (fun e => hlt ((UScalar.lt_equiv _ _).mp e))]
      simp only [WP.spec_ok]
      rw [hw, hspan, ← hk0v, show k.val = (vdims t.guard_indptr)[g.val + 1]! by omega]
  · exact ⟨le_refl _, by show k0.val ≤ _; omega, by simp⟩

/-- `guard_level(guard, want, premises, next)` at step `i`: where it gives a level, the guard
holds of `want` at it, citing premise `next` where the guard cites one. -/
theorem guard_level_spec {t : RuleTable} (stmt : Statement) (M : Model stmt t) (rp : Replay)
    (i : Std.Usize) (hlen : rp.concls.length = i.val) (hv : Valid M rp) (guard : Guard)
    (want premises : Slice Std.Usize) (next : Std.Usize)
    (hnext : citesG guard = true → next.val < premises.length)
    (hprim : ∀ p, prim_holds stmt.terms p want ⦃ b => b = true →
      PrimHolds stmt p (want.val.map (·.val)) ⦄) :
    guard_level stmt.terms rp i guard want premises next ⦃ r => ∀ l, r = .Ok l →
      GuardWant M l guard (want.val.map (·.val)) ⦄ := by
  unfold guard_level
  have hwl : want.length = want.val.length := rfl
  cases guard with
  | Eq =>
    have hn := hnext rfl
    step with Slice.index_usize_spec as ⟨s, _⟩
    step with agreement_spec M rp i s hlen hv as ⟨r, hr⟩
    rcases r with ⟨x, y, l⟩ | f
    · have hxy := hr x y l rfl
      simp only [branch_ok, bind_ok]
      split_ifs with h2
      swap
      · simp
      have h2' : want.length = 2 := by
        have := congrArg UScalar.val h2; rwa [Slice.len_val] at this
      step with Slice.index_usize_spec as ⟨w0, hw0⟩
      by_cases hx : x = w0
      swap
      · rw [if_neg' hx]; simp
      rw [if_pos' hx]
      step with Slice.index_usize_spec as ⟨w1, hw1⟩
      by_cases hy : y = w1
      swap
      · rw [if_neg' hy]; simp
      rw [if_pos' hy, WP.spec_ok]
      intro l' hl
      cases hl
      have hx2 : want.val = [want.val[0]'(by omega), want.val[1]'(by omega)] := by
        apply List.ext_getElem (by simp; omega)
        intro n h1 h2
        match n, h2 with
        | 0, _ => rfl
        | 1, _ => rfl
      rw [hx2]
      show M.agree l (want.val[0]'(by omega)).val (want.val[1]'(by omega)).val
      rw [← hw0, ← hw1, ← hx, ← hy]
      exact hxy
    · simp [branch_err, from_residual_err]
  | Fact kind =>
    have hn := hnext rfl
    step with Slice.index_usize_spec as ⟨s, _⟩
    exact fact_premise_spec M rp i s kind want hlen hv
  | Prim p =>
    step with hprim p as ⟨b, hb⟩
    by_cases hbt : b = true
    · rw [if_pos' hbt, WP.spec_ok]
      intro l _
      exact hb hbt
    · rw [if_neg' hbt]; simp


/-- The table's guards are well laid out: each row's guards a span of `guards`, each guard's
arguments a span of `guard_args`. -/
def GuardsLaid (t : RuleTable) : Prop :=
  t.guard_rows.length = t.levels.length + 1 ∧ SpansOk (vdims t.guard_rows) t.guards.length ∧
    t.guard_indptr.length = t.guards.length + 1 ∧
    SpansOk (vdims t.guard_indptr) t.guard_args.length

/-- How many of the `n` guards from `g0` cite a premise. -/
def citesUpTo (t : RuleTable) (g0 : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => citesUpTo t g0 n + if citesG t.guards.val[g0 + n]! then 1 else 0

theorem citesUpTo_mono (t : RuleTable) (g0 : ℕ) {m n : ℕ} (h : m ≤ n) :
    citesUpTo t g0 m ≤ citesUpTo t g0 n := by
  induction n with
  | zero => simp_all
  | succ n ih =>
    rcases Nat.lt_or_eq_of_le h with h | h
    · have := ih (by omega); simp only [citesUpTo]; split <;> omega
    · rw [h]

/-- `premise_count(t, r)`: how many of row `r`'s guards cite a premise. -/
theorem premise_count_spec (t : RuleTable) (hg : GuardsLaid t) (r : Std.Usize)
    (hr : r.val < t.levels.length) :
    premise_count t r ⦃ c => c.val = citesUpTo t (vdims t.guard_rows)[r.val]!
      ((vdims t.guard_rows)[r.val + 1]! - (vdims t.guard_rows)[r.val]!) ⦄ := by
  obtain ⟨hgl, hgsp, -, -⟩ := hg
  unfold premise_count premise_count_loop
  have hipl : t.guard_rows.length = t.guard_rows.val.length := rfl
  have hipv : (vdims t.guard_rows).length = t.guard_rows.length := by simp [vdims]
  have hget : ∀ k, k < t.guard_rows.length →
      (t.guard_rows.val[k]!).val = (vdims t.guard_rows)[k]! := by
    intro k hk
    rw [getElem!_pos t.guard_rows.val k hk, getElem!_pos (vdims t.guard_rows) k (by omega)]
    simp [vdims]
  have h01 : (vdims t.guard_rows)[r.val]! ≤ (vdims t.guard_rows)[r.val + 1]! :=
    spans_mono hgsp _ (by omega)
  have h1le : (vdims t.guard_rows)[r.val + 1]! ≤ t.guards.length := spans_le_last hgsp _ (by omega)
  have hcap : t.guards.val.length ≤ Usize.max := t.guards.property
  have hgl' : t.guards.length = t.guards.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨g0, hg0⟩
  have hg0v : g0.val = (vdims t.guard_rows)[r.val]! := by
    rw [← hget r.val (by omega), getElem!_pos t.guard_rows.val r.val (by omega), hg0]
  rw [← hg0v]
  apply loop.spec_decr_nat
    (fun (st : Std.Usize × Std.Usize) => t.guards.length - st.2.val)
    (fun st => g0.val ≤ st.2.val ∧ st.2.val ≤ (vdims t.guard_rows)[r.val + 1]! ∧
      st.1.val = citesUpTo t g0.val (st.2.val - g0.val))
  · rintro ⟨count, g⟩ ⟨hgg, hg1, hc⟩
    dsimp only at hgg hg1 hc ⊢
    unfold premise_count_loop.body
    step with Usize.add_spec as ⟨r1, hr1⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
    have hev : e.val = (vdims t.guard_rows)[r.val + 1]! := by
      rw [← hr1, ← hget r1.val (by omega), getElem!_pos t.guard_rows.val r1.val (by omega), he]
    by_cases hlt : g.val < e.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨gd, hgd⟩
      rw [cites_eq]
      simp only [bind_ok]
      have hcount : (if citesG gd then count.val + 1 else count.val) ≤ Usize.max := by
        have : count.val ≤ g.val - g0.val := by
          rw [hc]
          exact le_trans (citesUpTo_mono t g0.val (le_refl _)) (by
            clear hc; induction (g.val - g0.val) with
            | zero => simp [citesUpTo]
            | succ n ih => simp only [citesUpTo]; split <;> omega)
        split <;> omega
      split
      · rename_i hcg
        step with Usize.add_spec as ⟨c1, hc1⟩
        step with Usize.add_spec as ⟨g2, hg2⟩
        refine ⟨by omega, by omega, ?_, by omega⟩
        rw [hc1, hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
          show g0.val + (g.val - g0.val) = g.val by omega,
          getElem!_pos t.guards.val g.val (by omega), ← hgd, if_pos' hcg, hc]
      · rename_i hcg
        simp only [bind_ok]
        step with Usize.add_spec as ⟨g2, hg2⟩
        refine ⟨by omega, by omega, ?_, by omega⟩
        rw [hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
          show g0.val + (g.val - g0.val) = g.val by omega,
          getElem!_pos t.guards.val g.val (by omega), ← hgd, if_neg' hcg, Nat.add_zero, hc]
    · rw [if_neg' (fun e' => hlt ((UScalar.lt_equiv _ _).mp e'))]
      simp only [WP.spec_ok]
      rw [hc, show g.val = (vdims t.guard_rows)[r.val + 1]! by omega]
  · exact ⟨le_refl _, by show g0.val ≤ _; omega, by simp [citesUpTo]⟩


/-- `guards_level`'s loop: unless it failed, the guards of row `r` before `g` hold at the level
so far, `next` counting the premises they cited. -/
def GuardsUpTo {stmt : Statement} {t : RuleTable} (M : Model stmt t) (g0 g1 : ℕ)
    (bound : Slice Std.Usize) :
    Level × Option CertFault × Std.Usize × Std.Usize → Prop
  | (level, fault, next, g) => fault = none → g0 ≤ g.val ∧ g.val ≤ g1 ∧
    next.val = citesUpTo t g0 (g.val - g0) ∧ ∀ g', g0 ≤ g' → g' < g.val →
      GuardWant M level t.guards.val[g']!
        ((spanOf t.guard_indptr t.guard_args.val g').map (fun a => (bound.val[a.val]!).val))

/-- `guards_level(r, bound, premises)` at step `i`: where it gives a level, each of row `r`'s
guards holds of the nodes `bound` binds its arguments to, at that level. -/
theorem guards_level_spec {t : RuleTable} (stmt : Statement) (M : Model stmt t)
    (rp : Replay) (i r : Std.Usize) (bound premises : Slice Std.Usize)
    (hlen : rp.concls.length = i.val) (hv : Valid M rp) (hgl : GuardsLaid t)
    (hr : r.val < t.levels.length)
    (hargs : ∀ g, (vdims t.guard_rows)[r.val]! ≤ g → g < (vdims t.guard_rows)[r.val + 1]! →
      ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g, a.val < bound.length)
    (hprem : premises.length = citesUpTo t (vdims t.guard_rows)[r.val]!
      ((vdims t.guard_rows)[r.val + 1]! - (vdims t.guard_rows)[r.val]!))
    (hbound : ∀ a ∈ bound.val, a.val < stmt.terms.ops.length)
    (hprim : ∀ p (want : Slice Std.Usize), (∀ a ∈ want.val, a.val < stmt.terms.ops.length) →
      prim_holds stmt.terms p want ⦃ b => b = true → PrimHolds stmt p (want.val.map (·.val)) ⦄) :
    guards_level stmt.terms t rp i r bound premises ⦃ res => ∀ l, res = .Ok l →
      ∀ g, (vdims t.guard_rows)[r.val]! ≤ g → g < (vdims t.guard_rows)[r.val + 1]! →
        GuardWant M l t.guards.val[g]!
          ((spanOf t.guard_indptr t.guard_args.val g).map (fun a => (bound.val[a.val]!).val))
      ⦄ := by
  obtain ⟨hgrl, hgsp, hgil, hgisp⟩ := hgl
  unfold guards_level guards_level_loop
  have hipl : t.guard_rows.length = t.guard_rows.val.length := rfl
  have hipv : (vdims t.guard_rows).length = t.guard_rows.length := by simp [vdims]
  have hget : ∀ k, k < t.guard_rows.length →
      (t.guard_rows.val[k]!).val = (vdims t.guard_rows)[k]! := by
    intro k hk
    rw [getElem!_pos t.guard_rows.val k hk, getElem!_pos (vdims t.guard_rows) k (by omega)]
    simp [vdims]
  have h01 : (vdims t.guard_rows)[r.val]! ≤ (vdims t.guard_rows)[r.val + 1]! :=
    spans_mono hgsp _ (by omega)
  have h1le : (vdims t.guard_rows)[r.val + 1]! ≤ t.guards.length :=
    spans_le_last hgsp _ (by omega)
  have hgl' : t.guards.length = t.guards.val.length := rfl
  have hcap : t.guards.val.length ≤ Usize.max := t.guards.property
  have hpl : premises.length = premises.val.length := rfl
  have hpcap : premises.val.length ≤ Usize.max := premises.property
  step with alloc.vec.Vec.index_usize_spec as ⟨g0, hg0⟩
  have hg0v : g0.val = (vdims t.guard_rows)[r.val]! := by
    rw [← hget r.val (by omega), getElem!_pos t.guard_rows.val r.val (by omega), hg0]
  rw [← hg0v] at hargs hprem ⊢
  apply WP.spec_bind (Pₘ := fun (lf : Level × Option CertFault) => lf.2 = none →
    ∀ g, g0.val ≤ g → g < (vdims t.guard_rows)[r.val + 1]! →
      GuardWant M lf.1 t.guards.val[g]!
        ((spanOf t.guard_indptr t.guard_args.val g).map (fun a => (bound.val[a.val]!).val)))
  · apply loop.spec_decr_nat
      (fun (st : Level × Option CertFault × Std.Usize × Std.Usize) =>
        (if st.2.1.isNone then 1 else 0) + (t.guards.length - st.2.2.2.val))
      (GuardsUpTo M g0.val (vdims t.guard_rows)[r.val + 1]! bound)
    · rintro ⟨level, fault, next, g⟩ hinv
      unfold guards_level_loop.body
      cases fault with
      | some f =>
        simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true,
          ↓reduceIte, WP.spec_ok]
        intro h
        cases h
      | none =>
        obtain ⟨hgg, hg1, hnext, hall⟩ := hinv rfl
        simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
        step with Usize.add_spec as ⟨r1, hr1⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
        have hev : e.val = (vdims t.guard_rows)[r.val + 1]! := by
          rw [← hr1, ← hget r1.val (by omega), getElem!_pos t.guard_rows.val r1.val (by omega),
            he]
        by_cases hlt : g.val < e.val
        swap
        · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h))]
          simp only [WP.spec_ok]
          intro _ g' h0 h1
          exact hall g' h0 (by omega)
        rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
        step with guard_nodes_spec t g bound (by omega) hgisp (hargs g.val hgg (by omega)) as
          ⟨want, hwant⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨gd, hgd⟩
        have hgd' : t.guards.val[g.val]! = gd := by
          rw [getElem!_pos t.guards.val g.val (by omega), hgd]
        have hcites : citesG gd = true → next.val < premises.length := by
          intro hc
          rw [hnext, hprem]
          have h1 : citesUpTo t g0.val (g.val - g0.val) <
              citesUpTo t g0.val (g.val - g0.val + 1) := by
            simp only [citesUpTo, show g0.val + (g.val - g0.val) = g.val by omega, hgd', hc]
            simp
          exact lt_of_lt_of_le h1 (citesUpTo_mono t g0.val (by omega))
        have hwb : ∀ a ∈ (alloc.vec.Vec.deref want).val, a.val < stmt.terms.ops.length := by
          intro a ha
          simp only [alloc.vec.Vec.deref, Slice.from_val, hwant, List.mem_map] at ha
          obtain ⟨x, hx, rfl⟩ := ha
          have hxb := hargs g.val hgg (by omega) x hx
          have hbl : bound.length = bound.val.length := rfl
          rw [getElem!_pos bound.val x.val (by omega)]
          exact hbound _ (List.getElem_mem _)
        step with guard_level_spec stmt M rp i hlen hv gd (alloc.vec.Vec.deref want) premises next
          hcites (fun p => hprim p _ hwb) as ⟨got, hgot⟩
        rcases got with l | f
        · have hl := hgot l rfl
          simp only [join_eq, cites_eq, bind_ok]
          split
          · rename_i hc
            have hn1 : next.val + 1 ≤ Usize.max := by have := hcites hc; omega
            step with Usize.add_spec as ⟨n1, hn1'⟩
            step with Usize.add_spec as ⟨g2, hg2⟩
            refine ⟨fun _ => ⟨by omega, by omega, ?_, fun g' h0 h1 => ?_⟩, by drop_tac⟩
            · rw [hn1', hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
                show g0.val + (g.val - g0.val) = g.val by omega, hgd', if_pos' hc, hnext]
            · by_cases hgg' : g' = g.val
              · rw [hgg', hgd']
                apply guardWant_mono M (rankL_join_right level l)
                simpa [alloc.vec.Vec.deref, hwant, List.map_map, Function.comp_def] using hl
              · exact guardWant_mono M (rankL_join_left level l) _ _ (hall g' h0 (by omega))
          · rename_i hc
            simp only [bind_ok]
            step with Usize.add_spec as ⟨g2, hg2⟩
            refine ⟨fun _ => ⟨by omega, by omega, ?_, fun g' h0 h1 => ?_⟩, by drop_tac⟩
            · rw [hg2, show g.val + 1 - g0.val = (g.val - g0.val) + 1 by omega, citesUpTo,
                show g0.val + (g.val - g0.val) = g.val by omega, hgd', if_neg' hc, Nat.add_zero,
                hnext]
            · by_cases hgg' : g' = g.val
              · rw [hgg', hgd']
                apply guardWant_mono M (rankL_join_right level l)
                simpa [alloc.vec.Vec.deref, hwant, List.map_map, Function.comp_def] using hl
              · exact guardWant_mono M (rankL_join_left level l) _ _ (hall g' h0 (by omega))
        · simp only [WP.spec_ok]
          exact ⟨(fun h => by cases h), by drop_tac⟩
    · exact fun _ => ⟨le_refl _, by rw [hg0v]; exact h01, by simp [citesUpTo],
        fun g' h0 h1 => absurd h1 (by omega)⟩
  · rintro ⟨level, fault⟩ h
    show (match fault with
      | none => ok (core.result.Result.Ok level)
      | some f => ok (core.result.Result.Err f)) ⦃ _ ⦄
    cases fault with
    | none =>
      simp only [WP.spec_ok]
      intro l hl
      cases hl
      exact h rfl
    | some f =>
      simp only [WP.spec_ok]
      intro l hl
      cases hl


/-! ## Primitives -/

/-- `int_of(dag, m)`: node `m`'s integer, where it is an integer atom. -/
theorem int_of_spec (stmt : Statement) (m : Std.Usize) (hm : m.val < stmt.terms.ops.length) :
    int_of stmt.terms m ⦃ o => o.map (·.val) = intAt stmt m.val ⦄ := by
  unfold int_of intAt
  step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
  rw [List.getElem?_eq_getElem (show m.val < stmt.terms.ops.val.length from hm), ← hco]
  cases co <;> simp

/-- `ints_of`'s loop: unless a child was no integer atom, the children's integers so far. -/
theorem ints_of_loop_spec (stmt : Statement) (hlay : Layout stmt.terms) (m : Std.Usize)
    (hm : m.val < stmt.terms.ops.length) (kids : Slice Std.Usize)
    (hkids : dims kids = childrenOf stmt.terms m.val) :
    ints_of_loop stmt.terms.ops stmt.terms.child_indptr stmt.terms.child_indices
      stmt.terms.str_bytes stmt.terms.str_indptr stmt.terms.root kids (alloc.vec.Vec.new Std.I64)
      true 0#usize ⦃ r => r.2 = true →
        (childrenOf stmt.terms m.val).mapM (intAt stmt) = some (r.1.val.map (·.val)) ⦄ := by
  have hkl : kids.length = kids.val.length := rfl
  have hcap : kids.val.length ≤ Usize.max := kids.property
  have hdl : (dims kids).length = kids.length := by simp [dims]
  unfold ints_of_loop
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.I64 × Bool × Std.Usize) =>
      (if st.2.1 then 1 else 0) + (kids.length - st.2.2.val))
    (fun st => st.2.2.val ≤ kids.length ∧ (st.2.1 = true → st.1.val.length = st.2.2.val ∧
      ((dims kids).take st.2.2.val).mapM (intAt stmt) = some (st.1.val.map (·.val))))
  · rintro ⟨out, ok1, j⟩ ⟨hj, hinv⟩
    dsimp only at hj hinv ⊢
    unfold ints_of_loop.body
    cases ok1 with
    | false => simp
    | true =>
      obtain ⟨hol, hmap⟩ := hinv rfl
      rw [if_pos' rfl]
      by_cases hlt : j.val < kids.length
      swap
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        intro _
        rw [← hkids, ← List.take_of_length_le (show (dims kids).length ≤ j.val by omega)]
        exact hmap
      rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
      step with Slice.index_usize_spec as ⟨c, hc⟩
      have hdc : (dims kids)[j.val]'(by omega) = c.val := by simp [dims, hc]
      have hcm : c.val < stmt.terms.ops.length := by
        apply child_lt stmt hlay hm
        rw [← hkids, ← hdc]
        exact List.getElem_mem _
      step with int_of_spec stmt c hcm as ⟨o, ho⟩
      cases o with
      | none =>
        simp only [WP.spec_ok]
        exact ⟨hj, (fun h => by cases h), by simp⟩
      | some x =>
        have hpush : out.val.length < Usize.max := by omega
        simp only
        step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
        step with Usize.add_spec as ⟨j1, hj1⟩
        refine ⟨by omega, fun _ => ⟨by rw [hout1]; simp; omega, ?_⟩, by simp; omega⟩
        rw [hj1, take_succ_of_lt _ _ (by omega), List.mapM_append, hmap, hout1, hdc]
        simp only [Option.map_some] at ho
        simp [← ho]
  · exact ⟨by simp, fun _ => ⟨by simp, by simp⟩⟩

/-- `ints_of(dag, m)`: node `m`'s integers, where it is a vector of integer atoms. -/
theorem ints_of_spec (stmt : Statement) (hlay : Layout stmt.terms) (m : Std.Usize)
    (hm : m.val < stmt.terms.ops.length) :
    ints_of stmt.terms m ⦃ o => ∀ xs, o = some xs →
      intsAt stmt m.val = some (xs.val.map (·.val)) ⦄ := by
  unfold ints_of intsAt
  step with alloc.vec.Vec.index_usize_spec as ⟨co, hco⟩
  rw [List.getElem?_eq_getElem (show m.val < stmt.terms.ops.val.length from hm), ← hco]
  cases co
  case VecOf =>
    step with children_spec stmt.terms hlay m hm as ⟨kids, hkids⟩
    step with ints_of_loop_spec stmt hlay m hm kids hkids as ⟨out, ok1, hr⟩
    by_cases h : ok1 = true
    · rw [if_pos' h, WP.spec_ok]
      intro xs hxs
      cases hxs
      exact hr h
    · rw [if_neg' h]
      simp
  all_goals simp

/-- An integer's 64-bit cast, where it is not negative. -/
theorem i64_u64 (i : Std.I64) (h : 0 ≤ i.val) : (IScalar.hcast .U64 i).val = i.val.toNat := by
  rw [IScalar.hcast_val_eq]
  have := i.hBounds
  congr 1
  apply Int.emod_eq_of_lt h
  simp only [IScalarTy.numBits, UScalarTy.numBits] at *
  omega

theorem usize_u64 (n : Std.Usize) : (UScalar.cast .U64 n).val = n.val := by
  rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (usize_lt_two64 n)

/-- `got(v, i, out)`: `out` is `v`'s element at `i`. -/
theorem got_spec (v : Slice Std.I64) (i out : Std.I64) :
    got v i out ⦃ b => b = true →
      0 ≤ i.val ∧ i.val.toNat < v.length ∧ v.val[i.val.toNat]! = out ⦄ := by
  unfold got
  simp only [lift, bind_ok]
  have hvl : v.length = v.val.length := rfl
  by_cases h0 : 0 ≤ i.val
  swap
  · rw [if_neg' (fun h => h0 (by
      have := (IScalar.le_equiv _ _).mp (ge_iff_le.mp h); simpa using this))]
    simp
  rw [if_pos' (ge_iff_le.mpr ((IScalar.le_equiv _ _).mpr (by simpa using h0)))]
  by_cases hlt : i.val.toNat < v.length
  swap
  · rw [if_neg' (fun e => hlt (by
      have := (UScalar.lt_equiv _ _).mp e; rwa [i64_u64 i h0, usize_u64, Slice.len_val] at this))]
    simp
  rw [if_pos' ((UScalar.lt_equiv _ _).mpr
    (by rw [i64_u64 i h0, usize_u64, Slice.len_val]; exact hlt))]
  have hu : (UScalar.cast .Usize (IScalar.hcast .U64 i)).val = i.val.toNat := by
    rw [UScalar.cast_val_eq, i64_u64 i h0]
    apply Nat.mod_eq_of_lt
    have := v.property
    rcases Usize.bounds_eq with e | e <;> scalar_tac
  step with Slice.index_usize_spec as ⟨e, he⟩
  simp only [decide_eq_true_eq]
  intro heq
  refine ⟨h0, hlt, ?_⟩
  rw [getElem!_pos v.val i.val.toNat (by omega), ← heq, he]
  simp only [hu]

/-- `removed`'s loop: each element of `out` before `j` is `v`'s element after the removal. -/
theorem removed_loop_spec (v out : Slice Std.I64) (at' : Std.Usize)
    (hl : out.length + 1 = v.length) :
    removed_loop v out at' 0#usize ⦃ j => j.val ≤ out.length ∧ ∀ k < j.val,
      out.val[k]! = v.val[if k < at'.val then k else k + 1]! ⦄ := by
  unfold removed_loop
  have hol : out.length = out.val.length := rfl
  have hvl : v.length = v.val.length := rfl
  have hcap : out.val.length ≤ Usize.max := out.property
  apply loop.spec_decr_nat (fun j : Std.Usize => out.length - j.val)
    (fun j : Std.Usize => j.val ≤ out.length ∧ ∀ k < j.val,
      out.val[k]! = v.val[if k < at'.val then k else k + 1]!)
  · rintro j ⟨hj, hall⟩
    unfold removed_loop.body
    dsimp only
    by_cases hlt : j.val < out.length
    swap
    · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
    rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
    step with Slice.index_usize_spec as ⟨a, ha⟩
    apply WP.spec_bind (Pₘ := fun (j1 : Std.Usize) =>
      j1.val = if j.val < at'.val then j.val else j.val + 1)
    · split
      · rename_i hja
        simp only [WP.spec_ok]
        rw [if_pos' ((UScalar.lt_equiv _ _).mp hja)]
      · rename_i hja
        step with Usize.add_spec as ⟨j1, hj1⟩
        rw [if_neg' (fun h => hja ((UScalar.lt_equiv _ _).mpr h)), hj1]
    intro j1 hj1
    have hj1v : j1.val < v.length := by split at hj1 <;> omega
    step with Slice.index_usize_spec as ⟨b, hb⟩
    by_cases hab : a = b
    · rw [if_pos' hab]
      step with Usize.add_spec as ⟨j2, hj2⟩
      refine ⟨by omega, fun k hk => ?_, by omega⟩
      by_cases hkj : k = j.val
      · rw [hkj, getElem!_pos out.val j.val (by omega), ← ha, hab, hb, ← hj1,
          getElem!_pos v.val j1.val (by omega)]
      · exact hall k (by omega)
    · rw [if_neg' hab]
      simp only [WP.spec_ok]
      exact ⟨hj, hall⟩
  · exact ⟨by simp, fun k hk => absurd hk (by simp)⟩

/-- `removed(v, i, out)`: `out` is `v` without its element at `i`. -/
theorem removed_spec (v : Slice Std.I64) (i : Std.I64) (out : Slice Std.I64) :
    removed v i out ⦃ b => b = true →
      0 ≤ i.val ∧ i.val.toNat < v.length ∧ out.val = v.val.eraseIdx i.val.toNat ⦄ := by
  unfold removed
  simp only [lift, bind_ok]
  have hvl : v.length = v.val.length := rfl
  have hol : out.length = out.val.length := rfl
  by_cases h0 : 0 ≤ i.val
  swap
  · rw [if_pos' ((IScalar.lt_equiv _ _).mpr (by simp; omega))]
    simp
  rw [if_neg' (fun h => by have := (IScalar.lt_equiv _ _).mp h; simp at this; omega)]
  by_cases hlt : i.val.toNat < v.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr
      (by rw [i64_u64 i h0, usize_u64, Slice.len_val]; omega))]
    simp
  rw [if_neg' (fun e => by
    have := (UScalar.le_equiv _ _).mp e; rw [i64_u64 i h0, usize_u64, Slice.len_val] at this
    omega)]
  step with Usize.sub_spec as ⟨vm, hvm⟩
  by_cases hl : out.length = vm.val
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val]; exact hl)]
    simp
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, not_not]; exact hl)]
  have hat : (IScalar.hcast .Usize i).val = i.val.toNat := by
    rw [IScalar.hcast_val_eq]
    have hvp : v.val.length ≤ Usize.max := v.property
    have hi : i.val < 2 ^ UScalarTy.Usize.numBits := by
      have : (i.val.toNat : ℤ) = i.val := Int.toNat_of_nonneg h0
      rcases Usize.bounds_eq with e | e <;> scalar_tac
    rw [Int.emod_eq_of_lt h0 hi]
  have hvm' : vm.val = v.val.length - 1 := by rw [hvm, Slice.len_val]
  step with removed_loop_spec v out (IScalar.hcast .Usize i) (by rw [Slice.len_val] at hvm; omega)
    as ⟨j, hj, hall⟩
  simp only [decide_eq_true_eq]
  intro hjo
  have hjo' : j.val = out.length := by rw [hjo, Slice.len_val]
  refine ⟨h0, hlt, ?_⟩
  apply List.ext_getElem (by rw [List.length_eraseIdx]; split <;> omega)
  intro k h1 h2
  have := hall k (by omega)
  rw [getElem!_pos out.val k h1, hat] at this
  rw [this, List.getElem_eraseIdx]
  split
  · rw [getElem!_pos v.val k (by omega)]
  · rw [getElem!_pos v.val (k + 1) (by simp [List.length_eraseIdx] at h2; split at h2 <;> omega)]

/-- A slice of two entries, as a list. -/
theorem slice_two {α : Type} (s : Slice α) (h : s.val.length = 2) :
    s.val = [s.val[0]'(by omega), s.val[1]'(by omega)] := by
  apply List.ext_getElem (by simp; omega)
  intro n h1 h2
  match n, h2 with
  | 0, _ => rfl
  | 1, _ => rfl

/-- A slice of three entries, as a list. -/
theorem slice_three {α : Type} (s : Slice α) (h : s.val.length = 3) :
    s.val = [s.val[0]'(by omega), s.val[1]'(by omega), s.val[2]'(by omega)] := by
  apply List.ext_getElem (by simp; omega)
  intro n h1 h2
  match n, h2 with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl

set_option hygiene false in
/-- A primitive's arity check: past it, `args` has `n` entries. -/
macro "arity" n:num : tactic => `(tactic| (
  dsimp only
  split_ifs with hlen
  swap
  · simp
  have hlen' : args.val.length = $n := by
    have := congrArg UScalar.val hlen; simp only [Slice.len_val] at this; simpa using this))

/-- `prim_holds(dag, p, args)`: primitive `p` holds of the atoms at `args`. -/
theorem prim_holds_spec (stmt : Statement) (hlay : Layout stmt.terms) (p : PrimId)
    (args : Slice Std.Usize) (hargs : ∀ a ∈ args.val, a.val < stmt.terms.ops.length) :
    prim_holds stmt.terms p args ⦃ b => b = true → PrimHolds stmt p (args.val.map (·.val)) ⦄ := by
  have hat : ∀ k (hk : k < args.val.length), (args.val[k]'hk).val < stmt.terms.ops.length :=
    fun k hk => hargs _ (List.getElem_mem hk)
  unfold prim_holds
  cases p
  case Add =>
    arity 3
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with int_of_spec stmt a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    step with Slice.index_usize_spec as ⟨a2, ha2⟩
    step with int_of_spec stmt a2 (by rw [ha2]; exact hat 2 (by omega)) as ⟨o2, ho2⟩
    rw [slice_three args hlen', ← ha0, ← ha1, ← ha2]
    rcases o0 with _ | x <;> rcases o1 with _ | y <;> rcases o2 with _ | z <;> simp
    simp only [Option.map_some] at ho0 ho1 ho2
    have hs := I64.checked_add_bv_spec x y
    simp only [arith, I64.checked_add, bind_ok]
    cases hc : core.num.checked_add_IScalar x y with
    | none => simp
    | some w =>
      simp only [hc] at hs
      simp only [WP.spec_ok, decide_eq_true_eq, PrimHolds]
      intro hw
      exact ⟨x.val, y.val, z.val, ho0.symm, ho1.symm, ho2.symm, by rw [← hw, hs.2.2.1], hs.1,
        hs.2.1⟩
  case Sub =>
    arity 3
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with int_of_spec stmt a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    step with Slice.index_usize_spec as ⟨a2, ha2⟩
    step with int_of_spec stmt a2 (by rw [ha2]; exact hat 2 (by omega)) as ⟨o2, ho2⟩
    rw [slice_three args hlen', ← ha0, ← ha1, ← ha2]
    rcases o0 with _ | x <;> rcases o1 with _ | y <;> rcases o2 with _ | z <;> simp
    simp only [Option.map_some] at ho0 ho1 ho2
    have hs := I64.checked_sub_bv_spec x y
    simp only [arith, I64.checked_sub, bind_ok]
    cases hc : core.num.checked_sub_IScalar x y with
    | none => simp
    | some w =>
      simp only [hc] at hs
      simp only [WP.spec_ok, decide_eq_true_eq, PrimHolds]
      intro hw
      exact ⟨x.val, y.val, z.val, ho0.symm, ho1.symm, ho2.symm, by rw [← hw, hs.2.2.1], hs.1,
        hs.2.1⟩
  case Max =>
    arity 3
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with int_of_spec stmt a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    step with Slice.index_usize_spec as ⟨a2, ha2⟩
    step with int_of_spec stmt a2 (by rw [ha2]; exact hat 2 (by omega)) as ⟨o2, ho2⟩
    rw [slice_three args hlen', ← ha0, ← ha1, ← ha2]
    rcases o0 with _ | x <;> rcases o1 with _ | y <;> rcases o2 with _ | z <;> simp
    simp only [Option.map_some] at ho0 ho1 ho2
    simp only [arith, PrimHolds]
    by_cases hxy : x < y
    · simp only [hxy, ↓reduceIte, bind_ok, WP.spec_ok, decide_eq_true_eq]
      intro hw
      refine ⟨x.val, y.val, ho0.symm, ho1.symm, ?_⟩
      rw [← ho2, ← hw, max_eq_right (le_of_lt ((IScalar.lt_equiv _ _).mp hxy))]
    · simp only [hxy, ↓reduceIte, bind_ok, WP.spec_ok, decide_eq_true_eq]
      intro hw
      refine ⟨x.val, y.val, ho0.symm, ho1.symm, ?_⟩
      rw [← ho2, ← hw, max_eq_left (not_lt.mp (fun h => hxy ((IScalar.lt_equiv _ _).mpr h)))]
  case Le =>
    arity 2
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with int_of_spec stmt a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    rw [slice_two args hlen', ← ha0, ← ha1]
    rcases o0 with _ | x <;> rcases o1 with _ | y <;> simp
    simp only [Option.map_some] at ho0 ho1
    simp only [PrimHolds]
    intro hxy
    exact ⟨x.val, y.val, ho0.symm, ho1.symm, (IScalar.le_equiv _ _).mp hxy⟩
  case VecLength =>
    arity 2
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with ints_of_spec stmt hlay a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    rw [slice_two args hlen', ← ha0, ← ha1]
    rcases o0 with _ | xs <;> rcases o1 with _ | n <;> simp
    simp only [Option.map_some] at ho1
    have hxs := ho0 xs rfl
    by_cases hn : 0 ≤ n.val
    swap
    · rw [if_neg' hn]
      simp
    rw [if_pos' hn]
    simp only [lift, bind_ok, WP.spec_ok, decide_eq_true_eq, PrimHolds]
    intro hl
    refine ⟨xs.val.map (·.val), hxs, ?_⟩
    have hl' : n.val.toNat = xs.val.length := by
      have := congrArg UScalar.val hl
      rw [i64_u64 n hn, usize_u64] at this
      simpa using this
    rw [← ho1]
    simp only [List.length_map]
    congr 1
    omega
  case VecRemove =>
    arity 3
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with ints_of_spec stmt hlay a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    step with Slice.index_usize_spec as ⟨a2, ha2⟩
    step with ints_of_spec stmt hlay a2 (by rw [ha2]; exact hat 2 (by omega)) as ⟨o2, ho2⟩
    rw [slice_three args hlen', ← ha0, ← ha1, ← ha2]
    rcases o0 with _ | xs <;> rcases o1 with _ | k <;> rcases o2 with _ | ys <;> simp
    simp only [Option.map_some] at ho1
    have hxs := ho0 xs rfl
    have hys := ho2 ys rfl
    apply WP.spec_mono (removed_spec _ k _)
    intro b hb hbt
    obtain ⟨hk0, hkl, hy⟩ := hb hbt
    simp only [alloc.vec.Vec.deref, Slice.length, Slice.from_val] at hkl hy
    simp only [PrimHolds]
    refine ⟨xs.val.map (·.val), k.val, hxs, ho1.symm, hk0, by simp only [List.length_map]; omega,
      ?_⟩
    rw [hys, hy, List.eraseIdx_map]
  case VecGet =>
    arity 3
    step with Slice.index_usize_spec as ⟨a0, ha0⟩
    step with ints_of_spec stmt hlay a0 (by rw [ha0]; exact hat 0 (by omega)) as ⟨o0, ho0⟩
    step with Slice.index_usize_spec as ⟨a1, ha1⟩
    step with int_of_spec stmt a1 (by rw [ha1]; exact hat 1 (by omega)) as ⟨o1, ho1⟩
    step with Slice.index_usize_spec as ⟨a2, ha2⟩
    step with int_of_spec stmt a2 (by rw [ha2]; exact hat 2 (by omega)) as ⟨o2, ho2⟩
    rw [slice_three args hlen', ← ha0, ← ha1, ← ha2]
    rcases o0 with _ | xs <;> rcases o1 with _ | k <;> rcases o2 with _ | c <;> simp
    simp only [Option.map_some] at ho1 ho2
    have hxs := ho0 xs rfl
    apply WP.spec_mono (got_spec _ k c)
    intro b hb hbt
    obtain ⟨hk0, hkl, hc⟩ := hb hbt
    simp only [alloc.vec.Vec.deref, Slice.length, Slice.from_val] at hkl hc
    simp only [PrimHolds]
    refine ⟨xs.val.map (·.val), k.val, hxs, ho1.symm, hk0, by simp only [List.length_map]; omega,
      ?_⟩
    rw [← ho2, ← hc, getElem!_map_of_lt _ hkl]


/-! ## Rules -/

/-- The table's heads are well laid out. -/
def HeadsLaid (t : RuleTable) : Prop :=
  t.heads.length = t.levels.length ∧ t.head_indptr.length = t.levels.length + 1 ∧
    SpansOk (vdims t.head_indptr) t.head_args.length

/-- Row `r`'s pattern node count. -/
def patCount (t : RuleTable) (r : ℕ) : ℕ := (vdims t.pat_rows)[r + 1]! - (vdims t.pat_rows)[r]!

/-- Row `r`'s guard and head arguments are among its pattern nodes. -/
def RowClosed (t : RuleTable) (r : ℕ) : Prop :=
  (∀ g, (vdims t.guard_rows)[r]! ≤ g → g < (vdims t.guard_rows)[r + 1]! →
    ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g, a.val < patCount t r) ∧
  ∀ a ∈ spanOf t.head_indptr t.head_args.val r, a.val < patCount t r

/-- A well formed table: its patterns, guards and heads laid out, a `nonzero`, `no_neg_zero`, and
`pinned` mark per fact kind, each row closed. -/
def TableLaid (t : RuleTable) : Prop :=
  PatsLaid t ∧ GuardsLaid t ∧ HeadsLaid t ∧ t.nonzero.length = t.facts.length ∧
    t.no_neg_zero.length = t.facts.length ∧ t.pinned.length = t.facts.length ∧
    ∀ r < t.levels.length, RowClosed t r

/-- The nodes `bound` bind row `r`'s pattern nodes: one node each, an operator's node that
operator over the nodes its pattern children are bound to. -/
def Binds (stmt : Statement) (t : RuleTable) (r : ℕ) (bound : List ℕ) : Prop :=
  bound.length = patCount t r ∧ ∀ p < bound.length, bound[p]! < stmt.terms.ops.length ∧
    BindsAt stmt t (vdims t.pat_rows)[r]! p bound

/-- Row `r` is sound in a model: wherever its pattern nodes are bound and its guards hold at a
level `l`, a union row's sides agree at the join of its level and `l`, and a fact row's fact holds
where it survives `l`. -/
def RowSound {stmt : Statement} {t : RuleTable} (M : Model stmt t) (r : ℕ) : Prop :=
  ∀ bound l, Binds stmt t r bound →
    (∀ g, (vdims t.guard_rows)[r]! ≤ g → g < (vdims t.guard_rows)[r + 1]! →
      GuardWant M l t.guards.val[g]!
        ((spanOf t.guard_indptr t.guard_args.val g).map (bound[·.val]!))) →
    match t.heads.val[r]!, (spanOf t.head_indptr t.head_args.val r).map (·.val) with
    | .Union, [a, b] => M.agree (joinL t.levels.val[r]! l) bound[a]! bound[b]!
    | .Union, _ => True
    | .Fact k, args => rankL l ≤ rankL t.facts.val[k.val]! → M.holds k.val (args.map (bound[·]!))

/-- `rule`'s loop appends each head argument's bound node. -/
theorem rule_loop_spec (v : alloc.vec.Vec Std.Usize) (bound heads : Slice Std.Usize)
    (hh : ∀ h ∈ heads.val, h.val < bound.length) (hroom : v.length + heads.length ≤ Usize.max) :
    rule_loop v bound heads 0#usize ⦃ w =>
      w.val = v.val ++ heads.val.map (bound.val[·.val]!) ⦄ := by
  unfold rule_loop
  have hhl : heads.length = heads.val.length := rfl
  have hbl : bound.length = bound.val.length := rfl
  have hvl : v.length = v.val.length := rfl
  have hcap : heads.val.length ≤ Usize.max := heads.property
  apply loop.spec_decr_nat
    (fun (st : alloc.vec.Vec Std.Usize × Std.Usize) => heads.length - st.2.val)
    (fun st => st.2.val ≤ heads.length ∧
      st.1.val = v.val ++ (heads.val.take st.2.val).map (bound.val[·.val]!))
  · rintro ⟨w, k⟩ ⟨hk, hw⟩
    dsimp only at hk hw ⊢
    unfold rule_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : k.val < heads.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨h, hh'⟩
      have hhb : h.val < bound.length := by
        rw [hh']; exact hh _ (List.getElem_mem _)
      step with Slice.index_usize_spec as ⟨b, hb⟩
      have hwl : w.val.length = v.val.length + k.val := by
        rw [hw, List.length_append, List.length_map, List.length_take]; omega
      have hpush : w.val.length < Usize.max := by omega
      step with alloc.vec.Vec.push_spec as ⟨w1, hw1⟩
      step with Usize.add_spec as ⟨k1, hk1⟩
      refine ⟨by omega, ?_, by omega⟩
      rw [hw1, hk1, take_succ_of_lt _ _ (by omega), List.map_append, hw, List.append_assoc]
      simp only [List.map_cons, List.map_nil, ← hh', hb, getElem!_pos bound.val h.val (by omega)]
    · rename_i hge
      have hle : heads.length ≤ k.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hw, List.take_of_length_le (by omega)]
  · exact ⟨by simp, by simp⟩


/-- `Rule(r, dir)` at step `i`: a sound row's conclusion, its sides swapped going backward; a fact
row's arguments are appended to the replay's. -/
theorem rule_spec {t : RuleTable} (stmt : Statement) (cert : EquationalCert) (M : Model stmt t)
    (rp : Replay)
    (i r : Std.Usize) (dir : Dir) (hlay : Layout stmt.terms) (hsteps : StepsLaid cert)
    (hi : i.val < cert.steps.length) (hlen : rp.concls.length = i.val) (hv : Valid M rp)
    (htab : TableLaid t) (hsound : ∀ r < t.levels.length, RowSound M r)
    (hroom : rp.concl_args.length + t.head_args.length ≤ Usize.max) :
    rule stmt cert t rp i r dir ⦃ StepOk cert M rp ⦄ := by
  obtain ⟨hpats, hguards, ⟨hhl, hhil, hhsp⟩, -, -, -, hrows⟩ := htab
  have hprl := hpats.1
  have hprsp := hpats.2.1
  unfold rule StepOk
  by_cases hr : r.val < t.levels.length
  swap
  · rw [if_pos' ((UScalar.le_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; omega))]
    simp [hv]
  rw [if_neg' (fun h => by
    have := (UScalar.le_equiv _ _).mp h; rw [alloc.vec.Vec.len_val] at this; omega)]
  obtain ⟨hgargs, hhargs⟩ := hrows r.val hr
  have hrl : t.pat_rows.length = t.pat_rows.val.length := rfl
  have hrv : (vdims t.pat_rows).length = t.pat_rows.length := by simp [vdims]
  have hgetr : ∀ k, k < t.pat_rows.length → (t.pat_rows.val[k]!).val = (vdims t.pat_rows)[k]! := by
    intro k hk
    rw [getElem!_pos t.pat_rows.val k hk, getElem!_pos (vdims t.pat_rows) k (by omega)]
    simp [vdims]
  have h01 : (vdims t.pat_rows)[r.val]! ≤ (vdims t.pat_rows)[r.val + 1]! :=
    spans_mono hprsp _ (by omega)
  have h1le : (vdims t.pat_rows)[r.val + 1]! ≤ t.pats.length := spans_le_last hprsp _ (by omega)
  step with step_args_spec cert hsteps i hi as ⟨args, hargs⟩
  have hal : args.length = args.val.length := rfl
  step with alloc.vec.Vec.index_usize_spec as ⟨base, hbase⟩
  have hbasev : base.val = (vdims t.pat_rows)[r.val]! := by
    rw [← hgetr r.val (by omega), getElem!_pos t.pat_rows.val r.val (by omega), hbase]
  step with Usize.add_spec as ⟨r1, hr1⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
  have hev : e.val = (vdims t.pat_rows)[r.val + 1]! := by
    rw [← hr1, ← hgetr r1.val (by omega), getElem!_pos t.pat_rows.val r1.val (by omega), he]
  step with Usize.sub_spec as ⟨np, hnp⟩
  have hnpv : np.val = patCount t r.val := by simp only [patCount]; omega
  by_cases hlt : args.length < np.val
  · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [Slice.len_val]; exact hlt))]
    simp [hv]
  rw [if_neg' (fun h => hlt (by have := (UScalar.lt_equiv _ _).mp h; rwa [Slice.len_val] at this))]
  step with Usize.sub_spec as ⟨rest, hrest⟩
  step with premise_count_spec t hguards r hr as ⟨pc, hpc⟩
  by_cases hne : rest.val = pc.val
  swap
  · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff]; exact hne)]
    simp [hv]
  rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, not_not]; exact hne)]
  step as ⟨bound, hbound, hboundl⟩
  have hbl : bound.length = np.val := by rw [hboundl]; simp
  have hblv : bound.length = bound.val.length := rfl
  step with binds_spec stmt t hlay hpats base bound (by omega) as ⟨b, hb⟩
  by_cases hbt : b = true
  swap
  · rw [if_neg' hbt]
    simp [hv]
  rw [if_pos' hbt]
  have hbinds := hb hbt
  step as ⟨prem, hprem, hpreml⟩
  have hboundv : ∀ a ∈ bound.val, a.val < stmt.terms.ops.length := by
    intro a ha
    obtain ⟨p, hp, rfl⟩ := List.mem_iff_getElem.mp ha
    have := (hbinds p (by omega)).1
    rwa [getElem!_pos bound.val p hp] at this
  step with guards_level_spec stmt M rp i r bound prem hlen hv hguards hr
    (fun g h0 h1 a ha => by rw [hbl, hnpv]; exact hgargs g h0 h1 a ha)
    (by rw [hpreml, ← hpc]; omega) hboundv
    (fun p want hw => prim_holds_spec stmt hlay p want hw) as ⟨res, hres⟩
  rcases res with level | f
  swap
  · simp [branch_err, from_residual_err, hv]
  have hgw := hres level rfl
  simp only [branch_ok, bind_ok]
  have hrow := hsound r.val hr (bound.val.map (·.val)) level
    ⟨by simp; omega, fun p hp => by
      have hp' : p < bound.val.length := by simpa using hp
      have := hbinds p (by omega)
      refine ⟨by rw [getElem!_map_val hp']; exact this.1, ?_⟩
      rw [← hbasev]; exact this.2⟩
    (fun g h0 h1 => by
      have hw := hgw g h0 h1
      have hm : (spanOf t.guard_indptr t.guard_args.val g).map ((bound.val.map (·.val))[·.val]!) =
          (spanOf t.guard_indptr t.guard_args.val g).map (fun a => (bound.val[a.val]!).val) := by
        apply List.map_congr_left
        intro a ha
        exact getElem!_map_val (by have := hgargs g h0 h1 a ha; omega)
      rw [hm]; exact hw)
  -- the row's heads
  have hhil' : t.head_indptr.length = t.head_indptr.val.length := rfl
  have hhv : (vdims t.head_indptr).length = t.head_indptr.length := by simp [vdims]
  have hgeth : ∀ k, k < t.head_indptr.length →
      (t.head_indptr.val[k]!).val = (vdims t.head_indptr)[k]! := by
    intro k hk
    rw [getElem!_pos t.head_indptr.val k hk, getElem!_pos (vdims t.head_indptr) k (by omega)]
    simp [vdims]
  step with alloc.vec.Vec.index_usize_spec as ⟨h0, hh0⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨h1, hh1⟩
  have hh0v : h0.val = (vdims t.head_indptr)[r.val]! := by
    rw [← hgeth r.val (by omega), getElem!_pos t.head_indptr.val r.val (by omega), hh0]
  have hh1v : h1.val = (vdims t.head_indptr)[r.val + 1]! := by
    rw [← hr1, ← hgeth r1.val (by omega), getElem!_pos t.head_indptr.val r1.val (by omega), hh1]
  have hh01 : h0.val ≤ h1.val := by
    rw [hh0v, hh1v]; exact spans_mono hhsp _ (by omega)
  have hh1le : h1.val ≤ t.head_args.length := by
    rw [hh1v]; exact spans_le_last hhsp _ (by omega)
  step with alloc.vec.Vec.index_Range_spec as ⟨heads, hheads, hheadsl⟩
  have hspanh : spanOf t.head_indptr t.head_args.val r.val = heads.val := by
    rw [hheads, spanOf_eq _ _ _ (by omega), hh0v, hh1v]
  have hhb : ∀ h ∈ heads.val, h.val < bound.length := by
    intro h hm
    rw [hbl, hnpv]
    exact hhargs h (by rw [hspanh]; exact hm)
  step with alloc.vec.Vec.index_usize_spec as ⟨hd, hhd⟩
  have hheadl : t.heads.length = t.heads.val.length := rfl
  have hhdv : t.heads.val[r.val]! = hd := by
    rw [getElem!_pos t.heads.val r.val (by omega), hhd]
  rw [hhdv, hspanh] at hrow
  cases hd with
  | Union =>
    by_cases h2 : heads.length = 2
    swap
    · rw [if_pos' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val]; simpa using h2)]
      simp [hv]
    rw [if_neg' (by rw [bne_iff_ne, ne_eq, usize_eq_iff, Slice.len_val, not_not]; simpa using h2)]
    have hhl2 : heads.val.length = 2 := h2
    step with Slice.index_usize_spec as ⟨x0, hx0⟩
    have hx0b : x0.val < bound.length := by rw [hx0]; exact hhb _ (List.getElem_mem _)
    step with Slice.index_usize_spec as ⟨lhs, hlhs⟩
    step with Slice.index_usize_spec as ⟨x1, hx1⟩
    have hx1b : x1.val < bound.length := by rw [hx1]; exact hhb _ (List.getElem_mem _)
    step with Slice.index_usize_spec as ⟨rhs, hrhs⟩
    step with alloc.vec.Vec.index_usize_spec as ⟨lv, hlv⟩
    rw [join_eq]
    simp only [bind_ok]
    rw [slice_two heads hhl2] at hrow
    simp only [List.map_cons, List.map_nil] at hrow
    have hlevl : t.levels.length = t.levels.val.length := rfl
    have hjoin : t.levels.val[r.val]! = lv := by
      rw [getElem!_pos t.levels.val r.val (by omega), hlv]
    rw [hjoin] at hrow
    have hl0 : (bound.val.map (·.val))[(heads.val[0]'(by omega)).val]! = lhs.val := by
      rw [← hx0, getElem!_map_val (by omega), getElem!_pos bound.val x0.val (by omega), hlhs]
    have hl1 : (bound.val.map (·.val))[(heads.val[1]'(by omega)).val]! = rhs.val := by
      rw [← hx1, getElem!_map_val (by omega), getElem!_pos bound.val x1.val (by omega), hrhs]
    rw [hl0, hl1] at hrow
    cases dir with
    | Fwd =>
      rw [WP.spec_ok]
      exact ⟨rfl, Nat.le_add_right _ _, hv, fun c hc => by cases hc; exact hrow⟩
    | Bwd =>
      rw [WP.spec_ok]
      exact ⟨rfl, Nat.le_add_right _ _, hv, fun c hc => by cases hc; exact M.symm _ _ _ hrow⟩
  | Fact kind =>
    cases dir with
    | Bwd => simp [backward, hv]
    | Fwd =>
      simp only [backward, bind_ok, Bool.false_eq_true, ↓reduceIte]
      step with survives_spec t kind level as ⟨b2, hb2⟩
      by_cases hs : b2 = true
      swap
      · rw [if_neg' hs]
        simp [hv]
      rw [if_pos' hs]
      have hhl' : heads.length ≤ t.head_args.length := by rw [hheadsl]; omega
      step with rule_loop_spec rp.concl_args bound heads hhb (by omega) as ⟨v, hvv⟩
      refine ⟨?_, valid_append M rp v _ hv hvv, fun c hc => ?_⟩
      · have h1 : v.length = v.val.length := rfl
        have h2 : rp.concl_args.length = rp.concl_args.val.length := rfl
        have h3 : v.val.length = rp.concl_args.val.length + heads.val.length := by
          rw [hvv, List.length_append, List.length_map]
        have h4 : heads.length = heads.val.length := rfl
        simp only [stepRoom]
        omega
      cases hc
      refine conclOk_appended M rp.concl_args v _ kind hvv ?_
      have hm : (heads.val.map (·.val)).map ((bound.val.map (·.val))[·]!) =
          (heads.val.map (bound.val[·.val]!)).map (·.val) := by
        rw [List.map_map, List.map_map]
        apply List.map_congr_left
        intro h hm
        simp only [Function.comp_apply]
        exact getElem!_map_val (by have := hhb h hm; omega)
      rw [← hm]
      exact hrow (hb2 hs)


/-! ## Steps -/

/-- `step(i)`: the step's outcome is sound. -/
theorem step_spec {t : RuleTable} (stmt : Statement) (cert : EquationalCert) (M : Model stmt t)
    (real : Slice Bool) (rp : Replay)
    (i : Std.Usize) (hlay : Layout stmt.terms) (hsteps : StepsLaid cert) (hseedl : SeedsLaid stmt)
    (hi : i.val < cert.steps.length) (hlen : rp.concls.length = i.val) (hv : Valid M rp)
    (htab : TableLaid t) (hsound : ∀ r < t.levels.length, RowSound M r) (hseeds : SeedsHold M)
    (hreal : RealOk stmt real)
    (hroom : rp.concl_args.length + stepRoom stmt cert t ≤ Usize.max) :
    step stmt cert t real rp i ⦃ StepOk cert M rp ⦄ := by
  unfold step
  have hsl : i.val < cert.steps.val.length := hi
  step with alloc.vec.Vec.index_usize_spec as ⟨cs, hcs⟩
  cases cs with
  | Refl a =>
    unfold StepOk
    dsimp only
    by_cases ha : a.val < stmt.terms.ops.length
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact ha)),
        WP.spec_ok]
      exact ⟨rfl, Nat.le_add_right _ _, hv, fun c hc => by cases hc; exact M.refl _⟩
    · rw [if_neg' (fun h => ha (by
        have := (UScalar.lt_equiv _ _).mp h; rwa [alloc.vec.Vec.len_val] at this))]
      simp [hv]
  | Symm s =>
    unfold StepOk
    dsimp only
    step with agreement_spec M rp i s hlen hv as ⟨r, hr⟩
    rcases r with ⟨a, b, l⟩ | f
    · simp only [branch_ok, bind_ok]
      show ok (core.result.Result.Ok (Concl.Eq b a l), rp) ⦃ _ ⦄
      rw [WP.spec_ok]
      exact ⟨rfl, Nat.le_add_right _ _, hv, fun c hc => by
        cases hc; exact M.symm _ _ _ (hr a b l rfl)⟩
    · simp [branch_err, from_residual_err, hv]
  | Trans s s' =>
    unfold StepOk
    dsimp only
    step with agreement_spec M rp i s hlen hv as ⟨r, hr⟩
    rcases r with ⟨a, b, l⟩ | f
    · simp only [branch_ok, bind_ok]
      step with agreement_spec M rp i s' hlen hv as ⟨r', hr'⟩
      rcases r' with ⟨c, d, m⟩ | f
      · simp only [branch_ok, bind_ok]
        show (if b = c then (do
            let l1 ← join l m
            ok (core.result.Result.Ok (Concl.Eq a d l1), rp))
          else ok (core.result.Result.Err CertFault.Premise, rp)) ⦃ _ ⦄
        by_cases hbc : b = c
        · rw [if_pos' hbc, join_eq]
          simp only [bind_ok]
          rw [WP.spec_ok]
          refine ⟨rfl, Nat.le_add_right _ _, hv, fun e he => ?_⟩
          cases he
          have h1 := hr a b l rfl
          have h2 := hr' c d m rfl
          rw [← hbc] at h2
          exact M.trans l m _ _ _ h1 h2
        · rw [if_neg' hbc]
          simp [hv]
      · simp [branch_err, from_residual_err, hv]
    · simp [branch_err, from_residual_err, hv]
  | Cong a b =>
    unfold StepOk
    dsimp only
    step with cong_spec stmt cert M real rp i a b hlay hsteps hi hlen hv hreal as ⟨r, hr⟩
    exact ⟨Nat.le_add_right _ _, hv, hr⟩
  | Rule r dir =>
    exact rule_spec stmt cert M rp i r dir hlay hsteps hi hlen hv htab hsound
      (by simp only [stepRoom] at hroom; omega)
  | Seed f =>
    exact seed_spec stmt cert M rp f hseeds hseedl hv (by simp only [stepRoom] at hroom; omega)
  | FactCong s =>
    exact fact_cong_spec stmt cert M rp i s hsteps hi hlen hv
      (by simp only [stepRoom] at hroom; omega)


/-! ## The table's layout -/

/-- `all_below(xs, n)`: where it holds, every index in `xs` is below `n`. -/
theorem all_below_spec (xs : Slice Std.Usize) (n : Std.Usize) :
    all_below xs n ⦃ b => b = true → ∀ a ∈ xs.val, a.val < n.val ⦄ := by
  unfold all_below
  have hxl : xs.length = xs.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (k : Std.Usize) => k.val ≤ xs.length ∧
    ∀ j < k.val, xs.val[j]!.val < n.val)
  · unfold all_below_loop
    apply loop.spec_decr_nat (fun (k : Std.Usize) => xs.length - k.val)
      (fun (k : Std.Usize) => k.val ≤ xs.length ∧ ∀ j < k.val, xs.val[j]!.val < n.val)
    · rintro k ⟨hk, hall⟩
      unfold all_below_loop.body
      by_cases hlt : k.val < xs.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hxa : xs.val[k.val]! = x := by rw [getElem!_pos xs.val k.val (by omega), hx]
        by_cases hxn : x < n
        · rw [if_pos' hxn]
          step as ⟨k1, hk1⟩
          refine ⟨by omega, fun j hj => ?_, by omega⟩
          by_cases hjk : j = k.val
          · rw [hjk, hxa]
            exact (UScalar.lt_equiv _ _).mp hxn
          · exact hall j (by omega)
        · rw [if_neg' hxn]
          simp only [WP.spec_ok]
          exact ⟨hk, hall⟩
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨hk, hall⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro k ⟨hk, hall⟩
    simp only [WP.spec_ok, decide_eq_true_iff]
    intro hkl a ha
    rw [usize_eq_iff, Slice.len_val] at hkl
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp ha
    have := hall j (by omega)
    rwa [getElem!_pos xs.val j hj] at this

/-- An entry of a vector of indices, as a number of its dimensions. -/
theorem vdims_get (v : alloc.vec.Vec Std.Usize) (k : ℕ) (hk : k < v.length) :
    (v.val[k]!).val = (vdims v)[k]! := by
  have : v.length = v.val.length := rfl
  rw [getElem!_pos v.val k (by omega), getElem!_pos (vdims v) k (by simp [vdims]; omega)]
  simp [vdims]

/-- Spans hold at least their first offset. -/
theorem spans_nonempty {ip : alloc.vec.Vec Std.Usize} {len : ℕ} (h : SpansOk (vdims ip) len) :
    1 ≤ (alloc.vec.Vec.len ip).val := by
  rw [alloc.vec.Vec.len_val]
  have hne := h.1
  have hl : (vdims ip).length = ip.val.length := List.length_map _
  have : ip.length = ip.val.length := rfl
  cases hv : vdims ip with
  | nil => exact absurd hv hne
  | cons _ _ => rw [hv] at hl; simp at hl; omega

/-- A span check that held, over a vector's entries. -/
theorem spans_of_ok {α : Type} {v : alloc.vec.Vec Std.Usize} {w : alloc.vec.Vec α} {b : Bool}
    (hb : b = true ↔ SpansOk (dims (alloc.vec.Vec.deref v)) (alloc.vec.Vec.len w).val)
    (h : b = true) : SpansOk (vdims v) w.length := by
  have := hb.mp h
  rwa [deref_dims, alloc.vec.Vec.len_val] at this

/-- `pat_strs_named(t)`: where it holds, every pattern string is one of the table's strings. -/
theorem pat_strs_named_spec (t : RuleTable) (h : 0 < t.str_indptr.length) :
    pat_strs_named t ⦃ b => b = true → ∀ g < t.pats.length, ∀ s,
      t.pats.val[g]! = .Op (.StrLit s) → s.val + 1 < t.str_indptr.length ⦄ := by
  unfold pat_strs_named pat_strs_named_loop
  have hpl : t.pats.length = t.pats.val.length := rfl
  have hcap : t.pats.val.length ≤ Usize.max := t.pats.property
  apply loop.spec_decr_nat (fun (st : Bool × Std.Usize) => t.pats.length - st.2.val)
    (fun st => st.2.val ≤ t.pats.length ∧ (st.1 = true → ∀ g < st.2.val, ∀ s,
      t.pats.val[g]! = .Op (.StrLit s) → s.val + 1 < t.str_indptr.length))
  · rintro ⟨ok1, g⟩ ⟨hg, hall⟩
    dsimp only at hg hall
    unfold pat_strs_named_loop.body
    cases ok1 with
    | false => simp
    | true =>
      have hall := hall rfl
      simp only [↓reduceIte]
      by_cases hlt : g.val < t.pats.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact fun _ g' hg' => hall g' (by omega)
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      step with alloc.vec.Vec.index_usize_spec as ⟨p, hp⟩
      have hpg : t.pats.val[g.val]! = p := by rw [getElem!_pos t.pats.val g.val (by omega), hp]
      apply WP.spec_bind (Pₘ := fun ok2 => ok2 = true → ∀ s, p = .Op (.StrLit s) →
        s.val + 1 < t.str_indptr.length)
      · cases p with
        | Var => simp
        | Op co =>
          cases co
          case StrLit s =>
            apply WP.spec_mono (names_str_spec (alloc.vec.Vec.deref t.str_indptr) s
              (by rw [deref_length]; exact h))
            intro n hn hnt s' hs'
            cases hs'
            rw [hn, deref_length] at hnt
            have := of_decide_eq_true hnt
            omega
          all_goals simp
      · intro ok2 hok2
        step as ⟨g1, hg1⟩
        refine ⟨by omega, fun hok g' hg' s hs => ?_, by omega⟩
        by_cases hgg : g' = g.val
        · rw [hgg, hpg] at hs
          exact hok2 hok s hs
        · exact hall g' (by omega) s hs
  · exact ⟨by simp, fun _ g hg => absurd hg (by simp)⟩

/-- `row_args_closed(t, r)`: where it holds, row `r` is closed. -/
theorem row_args_closed_spec (t : RuleTable) (r : Std.Usize) (hr : r.val < t.levels.length)
    (hpats : PatsLaid t) (hguards : GuardsLaid t) (hheads : HeadsLaid t) :
    row_args_closed t r ⦃ b => b = true → RowClosed t r.val ⦄ := by
  obtain ⟨hprl, hprsp, -⟩ := hpats
  obtain ⟨hgrl, hgrsp, hgil, hgisp⟩ := hguards
  obtain ⟨-, hhil, hhsp⟩ := hheads
  have hrl : t.pat_rows.length = t.pat_rows.val.length := rfl
  have hgl : t.guard_rows.length = t.guard_rows.val.length := rfl
  have hgil' : t.guard_indptr.length = t.guard_indptr.val.length := rfl
  have hgsl : t.guards.length = t.guards.val.length := rfl
  have hhl : t.head_indptr.length = t.head_indptr.val.length := rfl
  have hcap : t.guards.val.length ≤ Usize.max := t.guards.property
  have hrv : (vdims t.pat_rows).length = t.pat_rows.length := by simp [vdims]
  have hgv : (vdims t.guard_rows).length = t.guard_rows.length := by simp [vdims]
  have hgiv : (vdims t.guard_indptr).length = t.guard_indptr.length := by simp [vdims]
  have hhv : (vdims t.head_indptr).length = t.head_indptr.length := by simp [vdims]
  unfold row_args_closed
  step as ⟨r1, hr1⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
  step with alloc.vec.Vec.index_usize_spec as ⟨b0, hb0⟩
  have hev : e.val = (vdims t.pat_rows)[r.val + 1]! := by
    rw [← hr1, ← vdims_get t.pat_rows r1.val (by omega),
      getElem!_pos t.pat_rows.val r1.val (by omega), he]
  have hb0v : b0.val = (vdims t.pat_rows)[r.val]! := by
    rw [← vdims_get t.pat_rows r.val (by omega), getElem!_pos t.pat_rows.val r.val (by omega), hb0]
  have h01 : (vdims t.pat_rows)[r.val]! ≤ (vdims t.pat_rows)[r.val + 1]! :=
    spans_mono hprsp _ (by omega)
  step as ⟨np, hnp⟩
  have hnpv : np.val = patCount t r.val := by simp only [patCount]; omega
  step with alloc.vec.Vec.index_usize_spec as ⟨g0, hg0⟩
  have hg0v : g0.val = (vdims t.guard_rows)[r.val]! := by
    rw [← vdims_get t.guard_rows r.val (by omega),
      getElem!_pos t.guard_rows.val r.val (by omega), hg0]
  have hg01 : (vdims t.guard_rows)[r.val]! ≤ (vdims t.guard_rows)[r.val + 1]! :=
    spans_mono hgrsp _ (by omega)
  have hg1le : (vdims t.guard_rows)[r.val + 1]! ≤ t.guards.length :=
    spans_le_last hgrsp _ (by omega)
  apply WP.spec_bind (Pₘ := fun ok1 => ok1 = true → ∀ g, (vdims t.guard_rows)[r.val]! ≤ g →
      g < (vdims t.guard_rows)[r.val + 1]! →
      ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g, a.val < patCount t r.val)
  · unfold row_args_closed_loop
    apply loop.spec_decr_nat (fun (st : Bool × Std.Usize) => t.guards.length - st.2.val)
      (fun st => g0.val ≤ st.2.val ∧ st.2.val ≤ (vdims t.guard_rows)[r.val + 1]! ∧
        (st.1 = true → ∀ g, g0.val ≤ g → g < st.2.val →
          ∀ a ∈ spanOf t.guard_indptr t.guard_args.val g, a.val < patCount t r.val))
    · rintro ⟨ok1, g⟩ ⟨hg0g, hge, hall⟩
      dsimp only at hg0g hge hall
      unfold row_args_closed_loop.body
      cases ok1 with
      | false => simp
      | true =>
        have hall := hall rfl
        simp only [↓reduceIte]
        step as ⟨r2, hr2⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨last, hlast⟩
        have hlastv : last.val = (vdims t.guard_rows)[r.val + 1]! := by
          rw [← hr2, ← vdims_get t.guard_rows r2.val (by omega),
            getElem!_pos t.guard_rows.val r2.val (by omega), hlast]
        by_cases hlt : g.val < last.val
        swap
        · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h)), WP.spec_ok]
          intro _ g' hg' hg'1
          exact hall g' (by omega) (by omega)
        rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
        have hgi : g.val + 1 < t.guard_indptr.length := by omega
        step with alloc.vec.Vec.index_usize_spec as ⟨k0, hk0⟩
        step as ⟨g1, hg1⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨k1, hk1⟩
        have hk0v : k0.val = (vdims t.guard_indptr)[g.val]! := by
          rw [← vdims_get t.guard_indptr g.val (by omega),
            getElem!_pos t.guard_indptr.val g.val (by omega), hk0]
        have hk1v : k1.val = (vdims t.guard_indptr)[g.val + 1]! := by
          rw [← hg1, ← vdims_get t.guard_indptr g1.val (by omega),
            getElem!_pos t.guard_indptr.val g1.val (by omega), hk1]
        have hk01 : k0.val ≤ k1.val := by rw [hk0v, hk1v]; exact spans_mono hgisp _ (by omega)
        have hk1le : k1.val ≤ t.guard_args.length := by
          rw [hk1v]; exact spans_le_last hgisp _ (by omega)
        step with alloc.vec.Vec.index_Range_spec as ⟨s, hs, _⟩
        have hspan : spanOf t.guard_indptr t.guard_args.val g.val = s.val := by
          rw [hs, spanOf_eq _ _ _ (by omega), hk0v, hk1v]
        step with all_below_spec as ⟨ok2, hok2⟩
        refine ⟨by omega, by omega, fun hok g' hg' hg'1 a ha => ?_, by omega⟩
        by_cases hgg : g' = g.val
        · rw [hgg, hspan] at ha
          rw [← hnpv]
          exact hok2 hok a ha
        · exact hall g' hg' (by omega) a ha
    · refine ⟨le_refl _, ?_, fun _ g hg hg1 => ?_⟩
      · dsimp only; omega
      · dsimp only at hg1; omega
  · intro ok1 hok1
    cases ok1 with
    | false => simp
    | true =>
      have hguard := hok1 rfl
      simp only [↓reduceIte]
      step with alloc.vec.Vec.index_usize_spec as ⟨h0, hh0⟩
      step as ⟨r3, hr3⟩
      step with alloc.vec.Vec.index_usize_spec as ⟨h1, hh1⟩
      have hh0v : h0.val = (vdims t.head_indptr)[r.val]! := by
        rw [← vdims_get t.head_indptr r.val (by omega),
          getElem!_pos t.head_indptr.val r.val (by omega), hh0]
      have hh1v : h1.val = (vdims t.head_indptr)[r.val + 1]! := by
        rw [← hr3, ← vdims_get t.head_indptr r3.val (by omega),
          getElem!_pos t.head_indptr.val r3.val (by omega), hh1]
      have hh01 : h0.val ≤ h1.val := by rw [hh0v, hh1v]; exact spans_mono hhsp _ (by omega)
      have hh1le : h1.val ≤ t.head_args.length := by
        rw [hh1v]; exact spans_le_last hhsp _ (by omega)
      step with alloc.vec.Vec.index_Range_spec as ⟨hs, hhs, _⟩
      have hspanh : spanOf t.head_indptr t.head_args.val r.val = hs.val := by
        rw [hhs, spanOf_eq _ _ _ (by omega), hh0v, hh1v]
      apply WP.spec_mono (all_below_spec hs np)
      intro b hb hbt
      refine ⟨hguard, fun a ha => ?_⟩
      rw [hspanh] at ha
      rw [← hnpv]
      exact hb hbt a ha

/-- `table_laid(t)`: where it holds, the table is laid out. -/
theorem table_laid_spec (t : RuleTable) : table_laid t ⦃ b => b = true → TableLaid t ⦄ := by
  unfold table_laid
  dsimp only
  step with spans_ok_spec as ⟨b, hb⟩
  apply WP.spec_bind (Pₘ := fun ok1 => ok1 = true → PatsLaid t ∧ GuardsLaid t ∧ HeadsLaid t ∧
    t.nonzero.length = t.facts.length ∧ t.no_neg_zero.length = t.facts.length ∧
    t.pinned.length = t.facts.length)
  · by_cases hbt : b = true
    swap
    · rw [if_neg' hbt]; simp
    rw [if_pos' hbt]
    have hprsp := spans_of_ok hb hbt
    have hprl1 := spans_nonempty hprsp
    step as ⟨i2, hi2⟩
    by_cases h2 : i2 = alloc.vec.Vec.len t.levels
    swap
    · rw [if_neg' h2]; simp
    rw [if_pos' h2]
    have hprl : t.pat_rows.length = t.levels.length + 1 := by
      have h1 : i2.val = t.levels.length := by rw [h2, alloc.vec.Vec.len_val]
      have h3 := alloc.vec.Vec.len_val t.pat_rows
      clear * - hi2 h1 h3 hprl1
      scalar_tac
    step with spans_ok_spec as ⟨b1, hb1⟩
    by_cases hb1t : b1 = true
    swap
    · rw [if_neg' hb1t]; simp
    rw [if_pos' hb1t]
    have hpisp := spans_of_ok hb1 hb1t
    have hpil1 := spans_nonempty hpisp
    step as ⟨i5, hi5⟩
    by_cases h5 : i5 = alloc.vec.Vec.len t.pats
    swap
    · rw [if_neg' h5]; simp
    rw [if_pos' h5]
    have hpil : t.pat_indptr.length = t.pats.length + 1 := by
      have h1 : i5.val = t.pats.length := by rw [h5, alloc.vec.Vec.len_val]
      have h3 := alloc.vec.Vec.len_val t.pat_indptr
      clear * - hi5 h1 h3 hpil1
      scalar_tac
    step with spans_ok_spec as ⟨b2, hb2⟩
    by_cases hb2t : b2 = true
    swap
    · rw [if_neg' hb2t]; simp
    rw [if_pos' hb2t]
    have hssp := spans_of_ok hb2 hb2t
    have hsl1 := spans_nonempty hssp
    step with spans_ok_spec as ⟨b3, hb3⟩
    by_cases hb3t : b3 = true
    swap
    · rw [if_neg' hb3t]; simp
    rw [if_pos' hb3t]
    have hgrsp := spans_of_ok hb3 hb3t
    have hgrl1 := spans_nonempty hgrsp
    step as ⟨i10, hi10⟩
    by_cases h10 : i10 = alloc.vec.Vec.len t.levels
    swap
    · rw [if_neg' h10]; simp
    rw [if_pos' h10]
    have hgrl : t.guard_rows.length = t.levels.length + 1 := by
      have h1 : i10.val = t.levels.length := by rw [h10, alloc.vec.Vec.len_val]
      have h3 := alloc.vec.Vec.len_val t.guard_rows
      clear * - hi10 h1 h3 hgrl1
      scalar_tac
    step with spans_ok_spec as ⟨b4, hb4⟩
    by_cases hb4t : b4 = true
    swap
    · rw [if_neg' hb4t]; simp
    rw [if_pos' hb4t]
    have hgisp := spans_of_ok hb4 hb4t
    have hgil1 := spans_nonempty hgisp
    step as ⟨i13, hi13⟩
    by_cases h13 : i13 = alloc.vec.Vec.len t.guards
    swap
    · rw [if_neg' h13]; simp
    rw [if_pos' h13]
    have hgil : t.guard_indptr.length = t.guards.length + 1 := by
      have h1 : i13.val = t.guards.length := by rw [h13, alloc.vec.Vec.len_val]
      have h3 := alloc.vec.Vec.len_val t.guard_indptr
      clear * - hi13 h1 h3 hgil1
      scalar_tac
    by_cases h15 : alloc.vec.Vec.len t.heads = alloc.vec.Vec.len t.levels
    swap
    · rw [if_neg' h15]; simp
    rw [if_pos' h15]
    have hhl : t.heads.length = t.levels.length := by
      have := congrArg UScalar.val h15
      rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
    step with spans_ok_spec as ⟨b5, hb5⟩
    by_cases hb5t : b5 = true
    swap
    · rw [if_neg' hb5t]; simp
    rw [if_pos' hb5t]
    have hhsp := spans_of_ok hb5 hb5t
    have hhil1 := spans_nonempty hhsp
    step as ⟨i18, hi18⟩
    by_cases h18 : i18 = alloc.vec.Vec.len t.levels
    swap
    · rw [if_neg' h18]; simp
    rw [if_pos' h18]
    have hhil : t.head_indptr.length = t.levels.length + 1 := by
      have h1 : i18.val = t.levels.length := by rw [h18, alloc.vec.Vec.len_val]
      have h3 := alloc.vec.Vec.len_val t.head_indptr
      clear * - hi18 h1 h3 hhil1
      scalar_tac
    by_cases hnz : alloc.vec.Vec.len t.nonzero = alloc.vec.Vec.len t.facts
    swap
    · rw [if_neg' hnz]; simp
    rw [if_pos' hnz]
    have hnzl : t.nonzero.length = t.facts.length := by
      have := congrArg UScalar.val hnz
      rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
    by_cases hnnz : alloc.vec.Vec.len t.no_neg_zero = alloc.vec.Vec.len t.facts
    swap
    · rw [if_neg' hnnz]; simp
    rw [if_pos' hnnz]
    have hnnzl : t.no_neg_zero.length = t.facts.length := by
      have := congrArg UScalar.val hnnz
      rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
    by_cases hpn : alloc.vec.Vec.len t.pinned = alloc.vec.Vec.len t.facts
    swap
    · rw [if_neg' hpn]; simp
    rw [if_pos' hpn]
    have hpnl : t.pinned.length = t.facts.length := by
      have := congrArg UScalar.val hpn
      rwa [alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
    have hstr : 0 < t.str_indptr.length := by rw [← alloc.vec.Vec.len_val]; omega
    apply WP.spec_mono (pat_strs_named_spec t hstr)
    intro ok1 hstrs hok1
    exact ⟨⟨hprl, hprsp, hpil, hpisp, hssp, hstrs hok1⟩, ⟨hgrl, hgrsp, hgil, hgisp⟩,
      ⟨hhl, hhil, hhsp⟩, hnzl, hnnzl, hpnl⟩
  · intro ok1 hok1
    unfold table_laid_loop
    have hll : t.levels.length = t.levels.val.length := rfl
    have hcap : t.levels.val.length ≤ Usize.max := t.levels.property
    apply loop.spec_decr_nat (fun (st : Bool × Std.Usize) => t.levels.length - st.2.val)
      (fun st => st.2.val ≤ t.levels.length ∧ (st.1 = true →
        PatsLaid t ∧ GuardsLaid t ∧ HeadsLaid t ∧ t.nonzero.length = t.facts.length ∧
          t.no_neg_zero.length = t.facts.length ∧ t.pinned.length = t.facts.length ∧
          ∀ r < st.2.val, RowClosed t r))
    · rintro ⟨ok, r⟩ ⟨hr, hinv⟩
      dsimp only at hr hinv
      unfold table_laid_loop.body
      cases ok with
      | false => simp
      | true =>
        obtain ⟨hp, hg, hh, hnz, hnnz, hpn, hall⟩ := hinv rfl
        simp only [↓reduceIte]
        by_cases hlt : r.val < t.levels.length
        swap
        · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          exact fun _ => ⟨hp, hg, hh, hnz, hnnz, hpn, fun r' hr' => hall r' (by omega)⟩
        rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        step with row_args_closed_spec t r hlt hp hg hh as ⟨ok2, hok2⟩
        step as ⟨r1, hr1⟩
        refine ⟨by omega, fun hok => ⟨hp, hg, hh, hnz, hnnz, hpn, fun r' hr' => ?_⟩, by omega⟩
        by_cases hrr : r' = r.val
        · rw [hrr]; exact hok2 hok
        · exact hall r' (by omega)
    · exact ⟨by simp, fun h => by
        obtain ⟨hp, hg, hh, hnz, hnnz, hpn⟩ := hok1 h
        exact ⟨hp, hg, hh, hnz, hnnz, hpn, fun r hr => absurd hr (by simp)⟩⟩

/-! ## The certificate -/

instance : Inhabited Claim := ⟨{ source := 0#usize, extracted := 0#usize }⟩

/-- `claim_level(claim)`: where it gives a level, the claim's source and extracted terms agree at
it. -/
theorem claim_level_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (hv : Valid M rp) (claim : Claim) (proof : Std.Usize) :
    claim_level rp claim proof ⦃ o => ∀ l, o = some l →
      M.agree l claim.source.val claim.extracted.val ⦄ := by
  unfold claim_level
  dsimp only
  by_cases hs : proof.val < rp.concls.length
  swap
  · rw [if_pos' ((UScalar.le_equiv (alloc.vec.Vec.len rp.concls) proof).mpr
      (by rw [alloc.vec.Vec.len_val]; omega))]
    simp
  rw [if_neg' (fun h => by
    have := (UScalar.le_equiv (alloc.vec.Vec.len rp.concls) proof).mp h
    rw [alloc.vec.Vec.len_val] at this; omega)]
  have hsl : proof.val < rp.concls.val.length := hs
  step with alloc.vec.Vec.index_usize_spec as ⟨c, hc⟩
  have hok := hv proof.val hs
  rw [getElem!_pos rp.concls.val proof.val hsl, ← hc] at hok
  cases c with
  | Holds _ _ _ => simp
  | Eq a b l =>
    show (if a = claim.source then (if b = claim.extracted then ok (some l) else ok none)
      else ok none) ⦃ _ ⦄
    by_cases ha : a = claim.source
    swap
    · rw [if_neg' ha]; simp
    rw [if_pos' ha]
    by_cases hb : b = claim.extracted
    swap
    · rw [if_neg' hb]; simp
    rw [if_pos' hb, WP.spec_ok]
    intro l' hl
    cases hl
    rw [← ha, ← hb]
    exact hok

/-- `claims`' loop: unless a claim failed, a proof step is given for every claim and each claim
before `c` agrees at its level. -/
def ClaimsUpTo {stmt : Statement} {t : RuleTable} (M : Model stmt t) (cert : EquationalCert) :
    alloc.vec.Vec Level × Bool × Std.Usize → Prop
  | (levels, ok1, c) => c.val ≤ stmt.claims.length ∧ (ok1 = true →
    cert.proofs.length = stmt.claims.length ∧ levels.val.length = c.val ∧
    ∀ k < c.val, M.agree levels.val[k]! stmt.claims.val[k]!.source.val
      stmt.claims.val[k]!.extracted.val)

/-- `claims()`: where it gives levels, each claim's terms agree at its level. -/
theorem claims_spec {stmt : Statement} {t : RuleTable} (M : Model stmt t) (cert : EquationalCert)
    (rp : Replay) (hv : Valid M rp) :
    claims stmt cert rp ⦃ res => ∀ levels, res = .Ok levels →
      levels.val.length = stmt.claims.length ∧ ∀ k < stmt.claims.length,
        M.agree levels.val[k]! stmt.claims.val[k]!.source.val
          stmt.claims.val[k]!.extracted.val ⦄ := by
  unfold claims claims_loop
  dsimp only
  have hcl : stmt.claims.length = stmt.claims.val.length := rfl
  have hpl : cert.proofs.length = cert.proofs.val.length := rfl
  have hcap : stmt.claims.val.length ≤ Usize.max := stmt.claims.property
  apply WP.spec_bind (Pₘ := fun (r : alloc.vec.Vec Level × Bool) =>
    r.2 = true → r.1.val.length = stmt.claims.length ∧
      ∀ k < stmt.claims.length, M.agree r.1.val[k]! stmt.claims.val[k]!.source.val
        stmt.claims.val[k]!.extracted.val)
  · apply loop.spec_decr_nat
      (fun (st : alloc.vec.Vec Level × Bool × Std.Usize) =>
        (if st.2.1 then 1 else 0) + (stmt.claims.length - st.2.2.val))
      (ClaimsUpTo M cert)
    · rintro ⟨levels, ok1, c⟩ ⟨hc, hinv⟩
      unfold claims_loop.body
      cases ok1 with
      | false => simp
      | true =>
        obtain ⟨hpc, hll, hall⟩ := hinv rfl
        simp only [↓reduceIte]
        by_cases hlt : c.val < stmt.claims.length
        swap
        · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
          exact fun _ => ⟨by dsimp only; omega, fun k hk => hall k (by omega)⟩
        rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        step with alloc.vec.Vec.index_usize_spec as ⟨cl, hcl'⟩
        step with alloc.vec.Vec.index_usize_spec as ⟨pf, _⟩
        step with claim_level_spec M rp hv cl pf as ⟨o, ho⟩
        cases o with
        | none =>
          simp only [WP.spec_ok]
          exact ⟨⟨hc, fun h => by cases h⟩, by simp⟩
        | some l =>
          have hpush : levels.val.length < Usize.max := by omega
          simp only
          step with alloc.vec.Vec.push_spec as ⟨levels1, hl1⟩
          step with Usize.add_spec as ⟨c1, hc1⟩
          refine ⟨⟨by omega, fun _ => ⟨hpc, by rw [hl1]; simp; omega, fun k hk => ?_⟩⟩,
            by simp; omega⟩
          rw [hl1]
          by_cases hkc : k = c.val
          · rw [hkc, List.getElem!_append_right _ _ _ (by omega), hll, Nat.sub_self,
              List.getElem!_cons_zero, getElem!_pos stmt.claims.val c.val (by omega), ← hcl']
            exact ho l rfl
          · rw [List.getElem!_append_left _ _ _ (by omega)]
            exact hall k (by omega)
    · refine ⟨by simp, fun h => ⟨?_, by simp, fun k hk => absurd hk (by simp)⟩⟩
      have := of_decide_eq_true h
      rw [usize_eq_iff, alloc.vec.Vec.len_val, alloc.vec.Vec.len_val] at this
      exact this
  · rintro ⟨levels, ok1⟩ h
    cases ok1 with
    | true =>
      show ok (core.result.Result.Ok levels) ⦃ _ ⦄
      rw [WP.spec_ok]
      intro ls hls
      cases hls
      exact h rfl
    | false =>
      show ok (core.result.Result.Err _) ⦃ _ ⦄
      rw [WP.spec_ok]
      intro ls hls
      cases hls

/-- Appending a conclusion that holds keeps a replay valid. -/
theorem valid_push {stmt : Statement} {t : RuleTable} (M : Model stmt t) (rp : Replay)
    (c : Concl) (v : alloc.vec.Vec Concl) (hv : Valid M rp)
    (hc : ConclOk M (rp.concl_args.val.map (·.val)) c) (hvc : v.val = rp.concls.val ++ [c]) :
    Valid M { rp with concls := v } := by
  intro j hj
  have hjl : j < rp.concls.val.length + 1 := by
    have : v.length = v.val.length := rfl
    simp only at hj; rw [this, hvc, List.length_append] at hj; simpa using hj
  simp only [hvc]
  by_cases hji : j < rp.concls.val.length
  · rw [getElem!_pos _ j (by simp; omega), List.getElem_append_left hji,
      ← getElem!_pos rp.concls.val j hji]
    exact hv j hji
  · rw [getElem!_pos _ j (by simp; omega), List.getElem_append_right (by omega)]
    simp only [show j - rp.concls.val.length = 0 by omega, List.getElem_cons_zero]
    exact hc

/-- `check_cert`'s loop: unless a step failed, the steps before `i` replayed, one conclusion each,
every conclusion holding, at most `stepRoom` arguments appended per step. -/
def ReplayUpTo {stmt : Statement} (cert : EquationalCert) {t : RuleTable} (M : Model stmt t) :
    Replay × Option CertFault × Std.Usize → Prop
  | (rp, fault, i) => i.val ≤ cert.steps.length ∧ (fault = none → rp.concls.length = i.val ∧
    Valid M rp ∧ rp.concl_args.length ≤ i.val * stepRoom stmt cert t)

theorem check_cert_loop_spec {t : RuleTable} (stmt : Statement) (cert : EquationalCert)
    (M : Model stmt t) (real : alloc.vec.Vec Bool)
    (hlay : Layout stmt.terms) (hsteps : StepsLaid cert) (hseedl : SeedsLaid stmt)
    (htab : TableLaid t) (hsound : ∀ r < t.levels.length, RowSound M r) (hseeds : SeedsHold M)
    (hreal : RealOk stmt (alloc.vec.Vec.deref real))
    (hroom : cert.steps.length * stepRoom stmt cert t ≤ Usize.max) :
    check_cert_loop stmt.terms stmt.sorting stmt.seeds stmt.seed_indptr stmt.seed_args stmt.claims
      cert t real
      { concls := alloc.vec.Vec.new Concl, concl_args := alloc.vec.Vec.new Std.Usize } none 0#usize
      ⦃ r => r.1 = cert ∧ (r.2.2.1 = none → Valid M r.2.1) ⦄ := by
  unfold check_cert_loop
  have hsl : cert.steps.length = cert.steps.val.length := rfl
  have hcap : cert.steps.val.length ≤ Usize.max := cert.steps.property
  apply loop.spec_decr_nat
    (fun (st : Replay × Option CertFault × Std.Usize) =>
      (if st.2.1.isNone then 1 else 0) + (cert.steps.length - st.2.2.val))
    (ReplayUpTo cert M)
  · rintro ⟨rp, fault, i⟩ ⟨hi, hinv⟩
    unfold check_cert_loop.body
    cases fault with
    | some f => simp [core.option.Option.is_none]
    | none =>
      obtain ⟨hlen, hv, hargs⟩ := hinv rfl
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      by_cases hlt : i.val < cert.steps.length
      swap
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h)), WP.spec_ok]
        exact ⟨rfl, fun _ => hv⟩
      rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
      have hroom' : rp.concl_args.length + stepRoom stmt cert t ≤ Usize.max := by
        have : (i.val + 1) * stepRoom stmt cert t ≤ cert.steps.length * stepRoom stmt cert t :=
          Nat.mul_le_mul_right _ (by omega)
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
      step with step_spec stmt cert M (alloc.vec.Vec.deref real) rp i hlay hsteps hseedl hlt hlen hv
        htab hsound hseeds hreal hroom' as ⟨res, rp1, hstep⟩
      obtain ⟨hconcls, hgrow, hv1, hok⟩ : rp1.concls = rp.concls ∧
          rp1.concl_args.length ≤ rp.concl_args.length + stepRoom stmt cert t ∧ Valid M rp1 ∧
          ∀ c, res = .Ok c → ConclOk M (rp1.concl_args.val.map (fun x : Std.Usize => x.val)) c :=
        hstep
      rcases res with c | f
      · have hc := hok c rfl
        simp only
        have hpush : rp1.concls.val.length < Usize.max := by
          rw [hconcls]; have : rp.concls.length = rp.concls.val.length := rfl; omega
        step with alloc.vec.Vec.push_spec as ⟨v, hvv⟩
        step with Usize.add_spec as ⟨i1, hi1⟩
        refine ⟨⟨by omega, fun _ => ⟨?_, ?_, ?_⟩⟩, by drop_tac⟩
        · show v.length = i1.val
          have : v.length = v.val.length := rfl
          have h2 : rp.concls.length = rp.concls.val.length := rfl
          rw [this, hvv, List.length_append, hconcls, List.length_singleton]
          omega
        · exact valid_push M rp1 c v hv1 hc hvv
        · show rp1.concl_args.length ≤ i1.val * stepRoom stmt cert t
          rw [hi1, Nat.add_mul, Nat.one_mul]
          omega
      · simp only [WP.spec_ok]
        exact ⟨⟨hi, fun h => by cases h⟩, by drop_tac⟩
  · exact ⟨by simp, fun _ => ⟨by simp, fun j hj => absurd hj (by simp), by simp⟩⟩


/-- The statement's terms are typed as its sorting says: by JAX's rules under the frozen job's
contract, or by its language's sorts. -/
def StmtTyped (stmt : Statement) (tys : List Ty) : Prop :=
  match stmt.sorting with
  | .Term c => TermTyped stmt.terms c tys
  | .Lang l => Sorted stmt.terms l tys

/-- The real-node flags `real_nodes` computes from a typed statement's checked types set only nodes
`RealAt`, one per node. -/
theorem realOk_of_typed (stmt : Statement) (ts : alloc.vec.Vec NodeType)
    (hty : StmtTyped stmt (ts.val.map ty)) (real : alloc.vec.Vec Bool)
    (hrv : real.val = (alloc.vec.Vec.deref ts).val.map (realTy stmt.sorting)) :
    RealOk stmt (alloc.vec.Vec.deref real) := by
  have hrv' : (alloc.vec.Vec.deref real).val = ts.val.map (realTy stmt.sorting) := by
    rw [slice_val_deref, hrv, slice_val_deref]
  have htl : ts.val.length = stmt.terms.ops.length := by
    unfold StmtTyped at hty
    cases hsort : stmt.sorting with
    | Term c =>
      rw [hsort] at hty
      have := hty.1.2.1
      rwa [List.length_map] at this
    | Lang l =>
      rw [hsort] at hty
      have := hty.1.2.1
      rwa [List.length_map] at this
  have hlen : (alloc.vec.Vec.deref real).length = ts.val.length := by
    show (alloc.vec.Vec.deref real).val.length = _
    rw [hrv', List.length_map]
  refine ⟨by rw [hlen, htl], fun n hn hnr => ?_⟩
  have hn' : n < ts.val.length := by rw [← hlen]; exact hn
  rw [hrv', getElem!_pos _ n (by rw [List.length_map]; exact hn'), List.getElem_map] at hnr
  unfold RealAt
  unfold StmtTyped at hty
  cases hsort : stmt.sorting with
  | Lang l => rw [hsort] at hnr; simp [realTy] at hnr
  | Term c =>
    rw [hsort] at hnr hty
    cases hts : ts.val[n] with
    | Term a =>
      rw [hts] at hnr
      refine ⟨ts.val.map ty, hty, av a, ?_, hnr⟩
      rw [List.getElem?_map, List.getElem?_eq_getElem hn', hts]
      rfl
    | _ => rw [hts] at hnr; simp [realTy] at hnr

/-- A certificate the checker accepts proves the caller's statement: in every model where the
table's rows are sound and the statement's seeds hold, each of its claims' source and extracted
terms agree at the level the checker gives it. -/
theorem check_cert_sound {t : RuleTable} (stmt : Statement) (cert : EquationalCert)
    (M : Model stmt t) (hsound : ∀ r < t.levels.length, RowSound M r) (hseeds : SeedsHold M)
    (hroom : cert.steps.length * stepRoom stmt cert t ≤ Usize.max) :
    check_cert stmt cert t ⦃ res => ∀ levels, res = .Ok levels →
      levels.val.length = stmt.claims.length ∧ ∀ k < stmt.claims.length,
        M.agree levels.val[k]! stmt.claims.val[k]!.source.val
          stmt.claims.val[k]!.extracted.val ⦄ := by
  unfold check_cert
  step with table_laid_spec as ⟨tb, htb⟩
  by_cases htbt : tb = true
  swap
  · rw [if_neg' htbt]; simp
  rw [if_pos' htbt]
  have htab := htb htbt
  step with check_layout_spec as ⟨r, hr⟩
  rcases r with u | f
  swap
  · simp [core.result.Result.is_ok]
  have hlay : Layout stmt.terms := hr.mp ⟨u, rfl⟩
  simp only [core.result.Result.is_ok, bind_ok, ↓reduceIte]
  apply WP.spec_bind (Pₘ := fun (cl : EquationalCert × Bool) =>
    cl.1 = cert ∧ (cl.2 = true → StepsLaid cert ∧ SeedsLaid stmt))
  · step with spans_ok_spec as ⟨b2, hb2⟩
    apply WP.spec_bind (Pₘ := fun (laid : Bool) => laid = true → StepsLaid cert ∧ SeedsLaid stmt)
    · by_cases hb2t : b2 = true
      swap
      · rw [if_neg' hb2t]; simp
      rw [if_pos' hb2t]
      have hssp := spans_of_ok hb2 hb2t
      have hsl1 := spans_nonempty hssp
      step with Usize.sub_spec as ⟨i2, hi2⟩
      by_cases hseq : i2 = alloc.vec.Vec.len cert.steps
      swap
      · rw [if_neg' hseq]; simp
      rw [if_pos' hseq]
      have hsteps : StepsLaid cert := by
        refine ⟨?_, hssp⟩
        have h1 : i2.val = cert.steps.length := by rw [hseq, alloc.vec.Vec.len_val]
        have h3 := alloc.vec.Vec.len_val cert.step_indptr
        clear * - hi2 h1 h3 hsl1
        scalar_tac
      step with spans_ok_spec as ⟨b4, hb4⟩
      by_cases hb4t : b4 = true
      swap
      · rw [if_neg' hb4t]; simp
      rw [if_pos' hb4t]
      have hsdsp := spans_of_ok hb4 hb4t
      have hsdl1 := spans_nonempty hsdsp
      step with Usize.sub_spec as ⟨i6, hi6⟩
      simp only [decide_eq_true_eq]
      intro hseq2
      refine ⟨hsteps, ?_, hsdsp⟩
      have h1 : i6.val = stmt.seeds.length := by rw [hseq2, alloc.vec.Vec.len_val]
      have h3 := alloc.vec.Vec.len_val stmt.seed_indptr
      clear * - hi6 h1 h3 hsdl1
      scalar_tac
    · intro laid hlaid
      rw [WP.spec_ok]
      exact ⟨rfl, hlaid⟩
  · rintro ⟨cert1, laid⟩ ⟨hc1, hlaid⟩
    cases hc1
    show (if laid = true then _ else _) ⦃ _ ⦄
    by_cases hl : laid = true
    swap
    · rw [if_neg' hl]; simp
    rw [if_pos' hl]
    obtain ⟨hsteps, hseedl⟩ := hlaid hl
    apply WP.spec_bind (Pₘ := fun (st : Sorting × core.result.Result (alloc.vec.Vec NodeType)
        Rejected) => st.1 = stmt.sorting ∧ ∀ ts, st.2 = .Ok ts → StmtTyped stmt (ts.val.map ty))
    · unfold StmtTyped
      cases stmt.sorting with
      | Term c =>
        step with type_term_dag_spec as ⟨r, hr1, _⟩
        exact hr1
      | Lang l =>
        step with sort_dag_spec as ⟨r, hr1, _⟩
        exact hr1
    rintro ⟨s, types⟩ ⟨hs, htypes⟩
    dsimp only at hs htypes
    subst hs
    rcases types with ts | e
    swap
    · simp
    step with real_nodes_spec as ⟨real, hrealv⟩
    step with check_cert_loop_spec stmt cert1 M real hlay hsteps hseedl htab hsound hseeds
      (realOk_of_typed stmt ts (htypes ts rfl) real hrealv) hroom as
      ⟨cert2, rp, fault, i, hc2, hrp⟩
    cases hc2
    cases fault with
    | some f => simp
    | none =>
      simp only
      exact claims_spec M _ rp (hrp rfl)

/-- The RMSNorm radicand (`src/dew/nn/precision.py`'s `mean(square(x)) + eps` under `rsqrt`): where
`s` and `s'` agree in the reals, both are real by the statement's typing and `s` is never zero by a
fact of a kind the table marks `nonzero`, `rsqrt(s)` and `rsqrt(s')` over one parameter agree in the
reals in every model, as `check_cert` accepts them (`cong_level`'s `lifts`). -/
theorem rsqrt_reorders_of_nonzero {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    {a b r r' p : ℕ} (hop : stmt.terms.ops.val[a]? = some (.TermUnary .Rsqrt))
    (hopb : stmt.terms.ops.val[b]? = some (.TermUnary .Rsqrt))
    (hka : childrenOf stmt.terms a = [r, p]) (hkb : childrenOf stmt.terms b = [r', p])
    (hrr : M.agree .Reorders r r') (hreal : RealAt stmt r ∧ RealAt stmt r')
    (hnz : ∃ k, t.nonzero.val[k]! = true ∧ M.holds k [r]) :
    M.agree .Reorders a b := by
  have hp : M.agree .Reorders p p := M.mono .Exact .Reorders p p (by simp [rankL]) (M.refl p)
  apply M.cong .Reorders a b (by rw [hop, hopb])
  · rw [hka, hkb]
    exact List.Forall₂.cons hrr (List.Forall₂.cons hp List.Forall₂.nil)
  · intro _ op hop' j hj
    rw [hop] at hop'
    cases hop'
    rw [hka] at hj ⊢
    rw [hkb]
    rcases j with _ | _ | j
    · exact Or.inr ⟨true, true, false, false, fun _ => hreal, fun _ => hnz,
        (fun h => by cases h), (fun h => by cases h), rfl⟩
    · exact Or.inl (M.refl p)
    · simp at hj
  · intro op hop' hph
    rw [hop] at hop'
    cases hop'
    exact absurd hph (by decide)

/-- A real division over `no_neg_zero` divisors (e.g. unguarded softmax sums `sum(exp/exp2(...))`
whose zeros are always `+0.0` on both sides): where `num`/`num'` and `den`/`den'` agree in the
reals, both divisors are real by the statement's typing and both carry a fact of a kind the table
marks `no_neg_zero`, `div(num, den)` and `div(num', den')` over one parameter agree in the reals
in every model (`cong_level`'s `lifts`). -/
theorem div_reorders_of_no_neg_zero {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    {a b num num' den den' p : ℕ}
    (hop : stmt.terms.ops.val[a]? = some (.TermBinary .Div))
    (hopb : stmt.terms.ops.val[b]? = some (.TermBinary .Div))
    (hka : childrenOf stmt.terms a = [num, den, p])
    (hkb : childrenOf stmt.terms b = [num', den', p])
    (hnum : M.agree .Reorders num num') (hden : M.agree .Reorders den den')
    (hreal : RealAt stmt den ∧ RealAt stmt den')
    (hnnzl : ∃ k₁, t.no_neg_zero.val[k₁]! = true ∧ M.holds k₁ [den])
    (hnnzr : ∃ k₂, t.no_neg_zero.val[k₂]! = true ∧ M.holds k₂ [den']) :
    M.agree .Reorders a b := by
  have hp : M.agree .Reorders p p := M.mono .Exact .Reorders p p (by simp [rankL]) (M.refl p)
  apply M.cong .Reorders a b (by rw [hop, hopb])
  · rw [hka, hkb]
    exact List.Forall₂.cons hnum (List.Forall₂.cons hden (List.Forall₂.cons hp List.Forall₂.nil))
  · intro _ op hop' j hj
    rw [hop] at hop'
    cases hop'
    rw [hka] at hj ⊢
    rw [hkb]
    rcases j with _ | _ | _ | j
    · exact Or.inr ⟨false, false, false, false, (fun h => by cases h), (fun h => by cases h),
        (fun h => by cases h), (fun h => by cases h), rfl⟩
    · exact Or.inr ⟨true, false, true, false, fun _ => hreal, (fun h => by cases h),
        fun _ => ⟨hnnzl, hnnzr⟩, (fun h => by cases h), rfl⟩
    · exact Or.inl (M.refl p)
    · simp only [List.length_cons, List.length_nil] at hj
      omega
  · intro op hop' hph
    rw [hop] at hop'
    cases hop'
    exact absurd hph (by decide)

/-- A real square in `integer_pow` form (`x ** 2`, as `src/dew/algebra/unit_norm.py` accepts beside
`square`): where `r` and `r'` agree in the reals and `a` is an `integer_pow` with a nonnegative
frozen exponent, `a` and `b` over one parameter agree in the reals in every model, with no fact
about `r` (`+0` and `-0` squared are both `+0`). -/
theorem integer_pow_reorders_of_whole {stmt : Statement} {t : RuleTable} (M : Model stmt t)
    {a b r r' q : ℕ} (hop : stmt.terms.ops.val[a]? = some (.TermUnary .IntegerPow))
    (hopb : stmt.terms.ops.val[b]? = some (.TermUnary .IntegerPow))
    (hka : childrenOf stmt.terms a = [r, q]) (hkb : childrenOf stmt.terms b = [r', q])
    (hrr : M.agree .Reorders r r') (hwhole : WholeAt stmt a) :
    M.agree .Reorders a b := by
  have hq : M.agree .Reorders q q := M.mono .Exact .Reorders q q (by simp [rankL]) (M.refl q)
  apply M.cong .Reorders a b (by rw [hop, hopb])
  · rw [hka, hkb]
    exact List.Forall₂.cons hrr (List.Forall₂.cons hq List.Forall₂.nil)
  · intro _ op hop' j hj
    rw [hop] at hop'
    cases hop'
    rw [hka] at hj ⊢
    rw [hkb]
    rcases j with _ | _ | j
    · exact Or.inr ⟨false, false, false, true, (fun h => by cases h), (fun h => by cases h),
        (fun h => by cases h), fun _ => hwhole, rfl⟩
    · exact Or.inl (M.refl q)
    · simp at hj
  · intro op hop' hph
    rw [hop] at hop'
    cases hop'
    exact absurd hph (by decide)

end Rime.Algebra
