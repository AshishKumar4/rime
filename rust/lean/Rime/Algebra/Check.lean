import RimeAlgebra.Funs
import Rime.Algebra.Typing
import Rime.Facts.Walk

/-!
# The kernel's typing pass computes JAX's typing

`term_node_spec`: one node's check returns the type `termRule` gives it, and rejects exactly
where `termRule` gives none. `type_term_dag_spec`: the pass accepts a DAG exactly when it is
`TermTyped`, and returns its types.
-/

open Aeneas Aeneas.Std Result rime_algebra
open Rime.Canon (scalar_eq_of_val if_pos' if_neg')
open Rime.Facts (branch_ok branch_err from_residual_err)

namespace Rime.Algebra

open validate.kernel

/-- A checked result's value, or none for a rejection. -/
def okv {α E : Type} : core.result.Result α E → Option α
  | .Ok v => some v
  | .Err _ => none

@[simp] theorem okv_ok {α E : Type} (v : α) : okv (E := E) (.Ok v) = some v := rfl
@[simp] theorem okv_err {α E : Type} (e : E) : okv (α := α) (.Err e) = none := rfl

/-! ## The dtype classes and bindings, as the kernel computes them -/

@[simp] theorem is_int_eq (k : DtypeKind) : is_int k = ok (isIntK k) := by
  cases k <;> simp [is_int]
@[simp] theorem is_inexact_eq (k : DtypeKind) : is_inexact k = ok (isInexactK k) := by
  cases k <;> simp [is_inexact]
@[simp] theorem is_num_eq (k : DtypeKind) : is_num k = ok (isNumK k) := by
  cases k <;> simp [is_num]
@[simp] theorem is_any_eq (k : DtypeKind) : is_any k = ok (isAnyK k) := by
  cases k <;> simp [is_any]
@[simp] theorem is_ordered_eq (k : DtypeKind) : is_ordered k = ok (isOrderedK k) := by
  cases k <;> simp [is_ordered]
@[simp] theorem is_bool_or_int_eq (k : DtypeKind) : is_bool_or_int k = ok (isBoolOrIntK k) := by
  cases k <;> simp [is_bool_or_int]
@[simp] theorem is_float_eq (k : DtypeKind) : is_float k = ok (isFloatK k) := by
  cases k <;> simp [is_float]
@[simp] theorem is_fixed_eq (k : DtypeKind) : is_fixed k = ok (isFixedK k) := by
  cases k <;> simp [is_fixed]

@[simp] theorem binary_accepts_eq (p : BinaryPrim) (k : DtypeKind) :
    binary_accepts p k = ok (binaryAcceptsK p k) := by
  cases p <;> cases k <;> simp [binary_accepts, binaryAcceptsK]

theorem binary_kinds_ok_eq (p : BinaryPrim) (lk rk : DtypeKind) (same : Bool) :
    binary_kinds_ok p lk rk same = ok (binaryKindsOk p lk rk same) := by
  cases p <;> cases lk <;> cases rk <;> cases same <;>
    simp [binary_kinds_ok, binaryKindsOk, binaryAcceptsK]

theorem bitcast_kinds_ok_eq (o n : DtypeKind) (same : Bool) :
    bitcast_kinds_ok o n same = ok (bitcastKindsOk o n same) := by
  cases o <;> cases n <;> cases same <;> simp [bitcast_kinds_ok, bitcastKindsOk]

theorem compare_accepts_eq (p : ComparePrim) (k : DtypeKind) :
    compare_accepts p k = ok (compareAcceptsK p k) := by
  cases p <;> cases k <;> simp [compare_accepts, compareAcceptsK]

theorem unary_accepts_eq (p : UnaryPrim) (k : DtypeKind) (e : Std.I64) :
    unary_accepts p k e = ok (unaryAcceptsK p k e.val) := by
  by_cases he : e.val < 0 <;> cases p <;> cases k <;> simp [unary_accepts, unaryAcceptsK, he]

theorem reduce_accepts_eq (p : ReducePrim) (k : DtypeKind) :
    reduce_accepts p k = ok (reduceAcceptsK p k) := by
  cases p <;> cases k <;> simp [reduce_accepts, reduceAcceptsK]

/-- `unary_code`'s value. -/
def ucode : UnaryPrim → Std.U8
  | .Sign => 0#u8
  | .IntegerPow => 1#u8
  | .Square => 2#u8
  | .ErfInv => 3#u8
  | .IsFinite => 4#u8
  | .OptimizationBarrier => 5#u8
  | .BitcastConvertType => 6#u8
  | .Neg => 7#u8
  | .Abs => 8#u8
  | .Exp => 9#u8
  | .Exp2 => 10#u8
  | .Log => 11#u8
  | .Log2 => 12#u8
  | .Log1p => 13#u8
  | .Expm1 => 14#u8
  | .Sqrt => 15#u8
  | .Rsqrt => 16#u8
  | .Tanh => 17#u8
  | .Logistic => 18#u8
  | .Sin => 19#u8
  | .Cos => 20#u8
  | .Erf => 21#u8
  | .Floor => 22#u8
  | .Ceil => 23#u8
  | .Round => 24#u8
  | .Not => 25#u8

theorem unary_code_eq (p : UnaryPrim) : unary_code p = ok (ucode p) := by
  cases p <;> rfl

/-- `ucode`'s left inverse. -/
def unaryOfCode : ℕ → UnaryPrim
  | 0 => .Sign | 1 => .IntegerPow | 2 => .Square | 3 => .ErfInv | 4 => .IsFinite
  | 5 => .OptimizationBarrier | 6 => .BitcastConvertType | 7 => .Neg | 8 => .Abs | 9 => .Exp
  | 10 => .Exp2 | 11 => .Log | 12 => .Log2 | 13 => .Log1p | 14 => .Expm1 | 15 => .Sqrt
  | 16 => .Rsqrt | 17 => .Tanh | 18 => .Logistic | 19 => .Sin | 20 => .Cos | 21 => .Erf
  | 22 => .Floor | 23 => .Ceil | 24 => .Round | _ => .Not

theorem unaryOfCode_ucode (p : UnaryPrim) : unaryOfCode (ucode p).val = p := by
  cases p <;> rfl

theorem ucode_inj {p q : UnaryPrim} (h : ucode p = ucode q) : p = q := by
  rw [← unaryOfCode_ucode p, h, unaryOfCode_ucode]

instance : Inhabited UnaryPrim := ⟨.Sign⟩

/-- `binary_code`'s value. -/
def bcode : BinaryPrim → Std.U8
  | .Add => 0#u8
  | .Sub => 1#u8
  | .Mul => 2#u8
  | .Div => 3#u8
  | .Max => 4#u8
  | .Min => 5#u8
  | .Atan2 => 6#u8
  | .Rem => 7#u8
  | .Nextafter => 8#u8
  | .Pow => 9#u8
  | .And => 10#u8
  | .Or => 11#u8
  | .Xor => 12#u8
  | .Fadd => 13#u8
  | .Fsub => 14#u8
  | .Fmul => 15#u8
  | .Rescale => 16#u8

theorem binary_code_eq (p : BinaryPrim) : binary_code p = ok (bcode p) := by
  cases p <;> rfl

/-- `bcode`'s left inverse. -/
def binaryOfCode : ℕ → BinaryPrim
  | 0 => .Add
  | 1 => .Sub
  | 2 => .Mul
  | 3 => .Div
  | 4 => .Max
  | 5 => .Min
  | 6 => .Atan2
  | 7 => .Rem
  | 8 => .Nextafter
  | 9 => .Pow
  | 10 => .And
  | 11 => .Or
  | 12 => .Xor
  | 13 => .Fadd
  | 14 => .Fsub
  | 15 => .Fmul
  | _ => .Rescale

theorem binaryOfCode_bcode (p : BinaryPrim) : binaryOfCode (bcode p).val = p := by
  cases p <;> rfl

/-- `compare_code`'s value. -/
def ccode : ComparePrim → Std.U8
  | .Lt => 0#u8
  | .Le => 1#u8
  | .Eq => 2#u8
  | .Ne => 3#u8
  | .Ge => 4#u8
  | .Gt => 5#u8

theorem compare_code_eq (p : ComparePrim) : compare_code p = ok (ccode p) := by
  cases p <;> rfl

/-- `ccode`'s left inverse. -/
def compareOfCode : ℕ → ComparePrim
  | 0 => .Lt
  | 1 => .Le
  | 2 => .Eq
  | 3 => .Ne
  | 4 => .Ge
  | _ => .Gt

theorem compareOfCode_ccode (p : ComparePrim) : compareOfCode (ccode p).val = p := by
  cases p <;> rfl

/-- `shaped_code`'s value. -/
def scode : ShapedPrim → Std.U8
  | .BroadcastInDim => 0#u8
  | .Reshape => 1#u8
  | .Transpose => 2#u8
  | .Squeeze => 3#u8

theorem shaped_code_eq (p : ShapedPrim) : shaped_code p = ok (scode p) := by
  cases p <;> rfl

/-- `scode`'s left inverse. -/
def shapedOfCode : ℕ → ShapedPrim
  | 0 => .BroadcastInDim
  | 1 => .Reshape
  | 2 => .Transpose
  | _ => .Squeeze

theorem shapedOfCode_scode (p : ShapedPrim) : shapedOfCode (scode p).val = p := by
  cases p <;> rfl

/-- `reduce_code`'s value. -/
def rcode : ReducePrim → Std.U8
  | .Sum => 0#u8
  | .Max => 1#u8
  | .Min => 2#u8

theorem reduce_code_eq (p : ReducePrim) : reduce_code p = ok (rcode p) := by
  cases p <;> rfl

/-- `rcode`'s left inverse. -/
def reduceOfCode : ℕ → ReducePrim
  | 0 => .Sum
  | 1 => .Max
  | _ => .Min

theorem reduceOfCode_rcode (p : ReducePrim) : reduceOfCode (rcode p).val = p := by
  cases p <;> rfl

theorem vlt_len_iff {α : Type} (i : Std.Usize) (v : alloc.vec.Vec α) :
    i < alloc.vec.Vec.len v ↔ i.val < v.length := by
  constructor
  · intro h; have := (UScalar.lt_equiv i (alloc.vec.Vec.len v)).mp h
    rwa [alloc.vec.Vec.len_val] at this
  · intro h
    exact (UScalar.lt_equiv i (alloc.vec.Vec.len v)).mpr (by rw [alloc.vec.Vec.len_val]; exact h)

/-- `rescales`' loop: no declared exponential before `i` is `u`. -/
def Unrescaled (c : TermContract) (u : UnaryPrim) (i : Std.Usize) : Prop :=
  i.val ≤ c.rescaled.length ∧ ∀ j < i.val, c.rescaled.val[j]! ≠ u

/-- Whether the derivation declares `rescale` bound as `u`. -/
theorem rescales_spec (c : TermContract) (u : UnaryPrim) :
    rescales c u ⦃ b => b = c.rescaled.val.contains u ⦄ := by
  unfold rescales
  have hrl : c.rescaled.length = c.rescaled.val.length := rfl
  apply WP.spec_bind (Pₘ := fun (vi : alloc.vec.Vec UnaryPrim × Std.Usize) =>
    vi.1 = c.rescaled ∧ Unrescaled c u vi.2 ∧
      (vi.2.val < c.rescaled.length → c.rescaled.val[vi.2.val]! = u))
  · unfold rescales_loop
    apply loop.spec_decr_nat (fun (i : Std.Usize) => c.rescaled.length - i.val) (Unrescaled c u)
    · rintro i ⟨hi, hne⟩
      unfold rescales_loop.body
      by_cases hlt : i.val < c.rescaled.length
      · rw [if_pos' ((vlt_len_iff _ _).mpr hlt)]
        step with alloc.vec.Vec.index_usize_spec as ⟨up, hup⟩
        simp only [unary_code_eq, bind_ok]
        have hat : c.rescaled.val[i.val]! = up := by
          rw [getElem!_pos c.rescaled.val i.val (by omega), hup]
        by_cases hpu : up = u
        · rw [if_neg' (by simp [hpu])]
          simp only [WP.spec_ok]
          exact ⟨trivial, ⟨hi, hne⟩, fun _ => by rw [hat]; exact hpu⟩
        · rw [if_pos' (bne_iff_ne.mpr (fun h => hpu (ucode_inj h)))]
          step as ⟨i4, hi4⟩
          have hinv : Unrescaled c u i4 := by
            refine ⟨by omega, fun j hj => ?_⟩
            by_cases hji : j = i.val
            · rw [hji, hat]; exact hpu
            · exact hne j (by omega)
          exact ⟨hinv, by omega⟩
      · rw [if_neg' (fun h => hlt ((vlt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        exact ⟨trivial, ⟨hi, hne⟩, fun h => absurd h hlt⟩
    · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
  · rintro ⟨v, i⟩ ⟨hv, ⟨hi, hne⟩, hstop⟩
    dsimp only at hv hi hne hstop ⊢
    subst hv
    have hc : c.rescaled.val.contains u = decide (u ∈ c.rescaled.val) := by simp
    rw [hc]
    show (ok (decide (i < alloc.vec.Vec.len c.rescaled)) : Result Bool) ⦃ b =>
      b = decide (u ∈ c.rescaled.val) ⦄
    simp only [WP.spec_ok, decide_eq_decide]
    by_cases hlt : i.val < c.rescaled.length
    · have hin : u ∈ c.rescaled.val := by
        rw [← hstop hlt, getElem!_pos c.rescaled.val i.val (by omega)]
        exact List.getElem_mem _
      exact ⟨fun _ => hin, fun _ => (vlt_len_iff _ _).mpr hlt⟩
    · have hout : u ∉ c.rescaled.val := by
        intro hm
        obtain ⟨j, hj, hju⟩ := List.getElem_of_mem hm
        exact hne j (by omega) (by rw [getElem!_pos c.rescaled.val j hj]; exact hju)
      exact ⟨fun h => absurd ((vlt_len_iff _ _).mp h) hlt, fun h => absurd h hout⟩

theorem binary_binds_spec (c : TermContract) (p : BinaryPrim) (b : ParamPrim) :
    binary_binds c p b ⦃ x => x = binaryBindsP c.rescaled.val p b ⦄ := by
  cases p <;> rcases b with q | q | q | q | q | _ | _ | _ <;> (try cases q) <;>
    simp (config := { decide := true }) [binary_binds, binary_code, unary_code, binaryBindsP]
  all_goals exact WP.spec_mono (rescales_spec c _) (fun r hr => by simp [hr])

theorem compare_binds_eq (p : ComparePrim) (b : ParamPrim) :
    compare_binds p b = ok (compareBindsP p b) := by
  cases p <;> rcases b with q | q | q | q | q | _ | _ | _ <;> (try cases q) <;>
    simp (config := { decide := true }) [compare_binds, compare_code, compareBindsP]

theorem unary_binds_eq (p : UnaryPrim) (b : ParamPrim) :
    unary_binds p b = ok (unaryBindsP p b) := by
  cases p <;> rcases b with q | q | q | q | q | _ | _ | _ <;> (try cases q) <;>
    simp (config := { decide := true }) [unary_binds, unary_code, unaryBindsP]

theorem shaped_binds_eq (p : ShapedPrim) (b : ParamPrim) :
    shaped_binds p b = ok (shapedBindsP p b) := by
  cases p <;> rcases b with q | q | q | q | q | _ | _ | _ <;> (try cases q) <;>
    simp (config := { decide := true }) [shaped_binds, shaped_code, shapedBindsP]

theorem reduce_binds_eq (p : ReducePrim) (b : ParamPrim) :
    reduce_binds p b = ok (reduceBindsP p b) := by
  cases p <;> rcases b with q | q | q | q | q | _ | _ | _ <;> (try cases q) <;>
    simp (config := { decide := true }) [reduce_binds, reduce_code, reduceBindsP]

/-! ## The kernel's small checks -/

theorem len_eq_iff' {α : Type} (s : Slice α) (n : Std.Usize) :
    Slice.len s = n ↔ s.length = n.val := by
  rw [usize_eq_iff, Slice.len_val]

theorem arity_eq (ch : Slice Std.Usize) (n : Std.Usize) :
    arity ch n = ok (if ch.length = n.val then .Ok () else .Err .Arity) := by
  unfold arity
  by_cases h : ch.length = n.val
  · rw [if_pos' ((len_eq_iff' ch n).mpr h), if_pos' h]
  · rw [if_neg' (fun e => h ((len_eq_iff' ch n).mp e)), if_neg' h]

theorem side_ok_eq (v : Std.I64) :
    side_ok v = ok (if v.val = 0 ∨ v.val = 1 then .Ok () else .Err .Index) := by
  unfold side_ok
  have e0 : v = 0#i64 ↔ v.val = 0 :=
    ⟨fun e => by subst e; simp, fun e => IScalar.eq_of_val_eq (by simp [e])⟩
  have h₁ : v = 1#i64 ↔ v.val = 1 :=
    ⟨fun e => by subst e; simp, fun e => IScalar.eq_of_val_eq (by simp [e])⟩
  by_cases h0 : v.val = 0
  · rw [if_pos' (e0.mpr h0), if_pos' (Or.inl h0)]
  rw [if_neg' (fun e => h0 (e0.mp e))]
  by_cases h1 : v.val = 1
  · rw [if_pos' (h₁.mpr h1), if_pos' (Or.inr h1)]
  rw [if_neg' (fun e => h1 (h₁.mp e)), if_neg' (fun h => h.elim h0 h1)]

theorem usize_lt_two64 (x : Std.Usize) : x.val < 2 ^ 64 := by
  have h := x.hBounds
  rcases Usize.bounds_eq with e | e <;> scalar_tac

theorem index_of_eq (v : Std.I64) (len : Std.Usize) :
    ∃ o, index_of v len = ok o ∧ o.map (·.val) = idx v.val len.val := by
  unfold index_of idx
  simp only [lift, bind_ok]
  by_cases hv : 0 ≤ v.val
  · rw [if_pos' ((IScalar.le_equiv _ _).mpr (by simpa using hv))]
    have hv64 : (IScalar.hcast .U64 v).val = v.val.toNat := by
      rw [IScalar.hcast_val_eq]; have := v.hBounds; scalar_tac
    have hl64 : (UScalar.cast .U64 len).val = len.val := by
      rw [UScalar.cast_val_eq]; exact Nat.mod_eq_of_lt (usize_lt_two64 len)
    by_cases hlt : v.val < len.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [hv64, hl64]; omega))]
      refine ⟨_, rfl, ?_⟩
      rw [if_pos' ⟨hv, hlt⟩]
      simp only [Option.map_some, Option.some.injEq, UScalar.cast_val_eq, hv64]
      apply Nat.mod_eq_of_lt
      have : v.val.toNat < len.val := by omega
      have := len.hBounds
      scalar_tac
    · rw [if_neg' (fun h => hlt (by
        have := (UScalar.lt_equiv _ _).mp h; rw [hv64, hl64] at this; omega))]
      exact ⟨_, rfl, by rw [if_neg' (fun h => hlt h.2)]; rfl⟩
  · rw [if_neg' (fun h => hv (by have := (IScalar.le_equiv _ _).mp h; simpa using this))]
    exact ⟨_, rfl, by rw [if_neg' (fun h => hv h.1)]; rfl⟩

theorem u32_usize (d : Std.U32) : (UScalar.cast .Usize d).val = d.val := by
  rw [UScalar.cast_val_eq]
  apply Nat.mod_eq_of_lt
  have := d.hBounds
  rcases Usize.bounds_eq with e | e <;> scalar_tac

theorem info_of_spec (c : TermContract) (d : Std.U32) :
    info_of c d ⦃ r => r = match infoAt c d.val with | some i => .Ok i | none => .Err .Dtype ⦄ := by
  unfold info_of infoAt
  simp only [lift, bind_ok]
  by_cases h : d.val < c.dtypes.length
  · have hb : (UScalar.cast .Usize d).val < c.dtypes.length := by rw [u32_usize]; exact h
    rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hb))]
    step with alloc.vec.Vec.index_usize_spec as ⟨di, hdi⟩
    have hl : d.val < c.dtypes.val.length := h
    rw [List.getElem?_eq_getElem hl, hdi]
    simp only [u32_usize]
  · rw [if_neg' (fun e => h (by
      have := (UScalar.lt_equiv _ _).mp e; rwa [u32_usize, alloc.vec.Vec.len_val] at this))]
    have hl : c.dtypes.val.length ≤ d.val := by
      have : c.dtypes.length = c.dtypes.val.length := rfl; omega
    rw [List.getElem?_eq_none hl]
    simp only [WP.spec_ok]

theorem kind_of_spec (c : TermContract) (d : Std.U32) :
    kind_of c d ⦃ r => okv r = kindAt c d.val ⦄ := by
  unfold kind_of
  step with info_of_spec as ⟨r, hr⟩
  rw [hr]
  cases h : infoAt c d.val <;> simp [kindAt, h]

theorem bool_dtype_spec (c : TermContract) :
    bool_dtype c ⦃ r => (okv r).map (·.val) = boolDt c ⦄ := by
  unfold bool_dtype boolDt
  step with kind_of_spec as ⟨r, hr⟩
  rcases r with k | f
  · simp only [okv_ok] at hr
    rw [← hr]
    cases k <;> simp
  · simp only [okv_err] at hr
    rw [← hr]
    simp

/-- A bind of a present value, as `do` notation writes it. -/
theorem some_bind' {α β : Type} (a : α) (f : α → Option β) : (some a >>= f) = f a := rfl

theorem u32_eq_iff (a b : Std.U32) : a = b ↔ a.val = b.val :=
  ⟨fun h => by rw [h], fun h => scalar_eq_of_val h⟩

theorem mul_out_eq (p : ParamContract) : mul_out p = ok (mulOut p) := by
  obtain ⟨prim, _, _, _, _, _⟩ := p
  cases prim with
  | Binary q => cases q <;> rfl
  | _ => rfl

theorem binary_dtype_spec (c : TermContract) (p : BinaryPrim) (l r : Std.U32)
    (out : Option Std.U32) :
    binary_dtype c p l r out ⦃ x => (okv x).map (·.val) = binaryDt c p l.val r.val out ⦄ := by
  unfold binary_dtype binaryDt
  have hs : decide (l = r) = (l.val == r.val) := by
    by_cases h : l.val = r.val
    · simp [(u32_eq_iff l r).mpr h]
    · simp [h]
  step with kind_of_spec as ⟨r1, h1⟩
  rcases r1 with lk | f
  · simp only [okv_ok] at h1
    simp only [branch_ok, bind_ok]
    step with kind_of_spec as ⟨r2, h2⟩
    rcases r2 with rk | f
    · simp only [okv_ok] at h2
      simp only [branch_ok, bind_ok, ← h1, ← h2, some_bind']
      cases out with
      | none =>
        simp only [binary_kinds_ok_eq, bind_ok, hs, Option.isSome_none, Bool.false_or]
        split <;> simp
      | some d =>
        step with kind_of_spec as ⟨r3, h3⟩
        rcases r3 with dk | f
        · simp only [okv_ok] at h3
          simp only [branch_ok, bind_ok, ← h3, Option.map_some, some_bind', Option.isSome_some,
            Bool.true_or, binary_kinds_ok_eq]
          split <;> simp
        · simp only [okv_err] at h3
          simp [branch_err, from_residual_err, ← h3]
    · simp only [okv_err] at h2
      simp [branch_err, from_residual_err, ← h1, ← h2]
  · simp only [okv_err] at h1
    simp [branch_err, from_residual_err, ← h1]


theorem term_eq (o : Option (alloc.vec.Vec Std.Usize)) (d : Std.U32) :
    term o d = ok (match o with
      | none => .Err .Shape
      | some v => .Ok (.Term { dims := v, dtype := d })) := by
  cases o <;> rfl

/-- `term`'s result as numbers. -/
theorem term_ty (o : Option (alloc.vec.Vec Std.Usize)) (d : Std.U32) :
    (okv (match o with
      | none => .Err .Shape
      | some v => (.Ok (.Term { dims := v, dtype := d }) : core.result.Result NodeType Fault))).map
      ty = (o.map vdims).map fun dims => .term (dims, d.val) := by
  cases o <;> rfl

theorem names_str_spec (ip : Slice Std.Usize) (s : Std.U32) (h : 0 < ip.length) :
    names_str ip s ⦃ b => b = decide (s.val < ip.length - 1) ⦄ := by
  unfold names_str
  simp only [lift, bind_ok]
  have h1 : 1 ≤ (Slice.len ip).val := by
    rw [Slice.len_val]; omega
  step as ⟨i2, hi2⟩
  rw [Slice.len_val] at hi2
  simp only [decide_eq_decide]
  rw [UScalar.lt_equiv, u32_usize, hi2]

theorem str_atom_spec (dag : CheckedDag) (s : Std.U32) (h : 0 < dag.str_indptr.length) :
    str_atom dag s ⦃ r =>
      r = if s.val < dag.str_indptr.length - 1 then .Ok .Str else .Err .Str ⦄ := by
  unfold str_atom
  step with names_str_spec (alloc.vec.Vec.deref dag.str_indptr) s (by rw [deref_length]; exact h)
    as ⟨b, hb⟩
  rw [deref_length] at hb
  by_cases hl : s.val < dag.str_indptr.length - 1
  · rw [if_pos' (by rw [hb]; exact decide_eq_true hl), if_pos' hl]
    simp only [WP.spec_ok]
  · rw [if_neg' (by rw [hb]; exact fun e => hl (of_decide_eq_true e)), if_neg' hl]
    simp only [WP.spec_ok]

theorem convert_target_eq (p : ParamContract) :
    convert_target p = ok (match p.prim, p.out_dtype with
      | .Convert, some d => some d
      | _, _ => none) := by
  unfold convert_target
  cases p.prim <;> cases p.out_dtype <;> rfl

theorem dot_of_eq (p : ParamContract) :
    dot_of p = ok (match p.prim, p.dot with
      | .Dot, some d => some d
      | _, _ => none) := by
  unfold dot_of
  cases p.prim <;> cases p.dot <;> rfl

/-! ## Children -/

theorem int_at_spec (types : Slice NodeType) (c : Std.Usize) (h : c.val < types.length) :
    int_at types c ⦃ r => (okv r).map (·.val) = intOf (types.val.map ty)[c.val]? ⦄ := by
  unfold int_at
  step with Slice.index_usize_spec as ⟨nt, hnt⟩
  have hc : c.val < types.val.length := h
  rw [List.getElem?_map, List.getElem?_eq_getElem hc, ← hnt]
  cases nt <;> simp [ty, intOf]

theorem term_at_spec (types : Slice NodeType) (c : Std.Usize) (h : c.val < types.length) :
    term_at types c ⦃ r => (okv r).map av = termOf (types.val.map ty)[c.val]? ⦄ := by
  unfold term_at
  step with Slice.index_usize_spec as ⟨nt, hnt⟩
  have hc : c.val < types.val.length := h
  rw [List.getElem?_map, List.getElem?_eq_getElem hc, ← hnt]
  cases nt <;> simp [ty, termOf]

theorem param_at_spec (c : TermContract) (types : Slice NodeType) (ch : Std.Usize)
    (h : ch.val < types.length) :
    param_at c types ch ⦃ r => okv r = paramAt c (types.val.map ty)[ch.val]? ⦄ := by
  unfold param_at paramAt
  step with int_at_spec as ⟨r, hr⟩
  rcases r with v | f
  · simp only [okv_ok, Option.map_some] at hr
    simp only [branch_ok, bind_ok]
    obtain ⟨o, ho, hov⟩ := index_of_eq v (alloc.vec.Vec.len c.params)
    rw [ho, bind_ok]
    simp only [List.getElem?_map] at hr ⊢
    rw [← hr, some_bind']
    rw [alloc.vec.Vec.len_val] at hov
    cases o with
    | none =>
      simp only [Option.map_none] at hov
      simp [← hov]
    | some k =>
      simp only [Option.map_some] at hov
      rw [← hov, some_bind']
      have hk : k.val < c.params.val.length := by
        have := hov.symm; unfold idx at this
        split at this
        · rename_i hh; simp at this; have : c.params.length = c.params.val.length := rfl; omega
        · simp at this
      step with alloc.vec.Vec.index_usize_spec as ⟨pc, hpc⟩
      simp [hpc, List.getElem?_eq_getElem hk]
  · simp only [okv_err, Option.map_none, List.getElem?_map] at hr
    simp [branch_err, from_residual_err, ← hr]

/-! ## Abstract values -/

theorem slice_val_deref {α : Type} (v : alloc.vec.Vec α) : (alloc.vec.Vec.deref v).val = v.val :=
  Slice.from_val _ _

theorem copy_aval_spec (a : Aval) : copy_aval a ⦃ b => av b = av a ⦄ := by
  unfold copy_aval
  step with copy_dims_spec as ⟨v, hv⟩
  simp [av, vdims, hv, slice_val_deref]

/-- `copy_avals`'s loop: the abstract values before `s.2` copied. -/
def AvsCopied (avs : Slice Aval) : alloc.vec.Vec Aval × Std.Usize → Prop
  | (out, i) => i.val ≤ avs.length ∧ out.val.map av = (avs.val.take i.val).map av ∧
    out.val.length = i.val

theorem copy_avals_spec (avs : Slice Aval) :
    copy_avals avs ⦃ v => v.val.map av = avs.val.map av ⦄ := by
  unfold copy_avals copy_avals_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Aval × Std.Usize) => avs.length - s.2.val)
    (AvsCopied avs)
  · rintro ⟨out, i⟩ ⟨hi, hout, hol⟩
    dsimp only at hi hout hol ⊢
    unfold copy_avals_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < avs.length := (lt_len_iff _ _).mp hlt
      step with Slice.index_usize_spec as ⟨a, ha⟩
      step with copy_aval_spec as ⟨a1, ha1⟩
      have hpush : out.val.length < Usize.max := by
        have h1 : avs.val.length ≤ Usize.max := avs.property
        have h2 : avs.length = avs.val.length := rfl
        omega
      step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      refine ⟨⟨by omega, ?_, by rw [hout1, List.length_append, hol, hi1]; rfl⟩, by omega⟩
      rw [hout1, hi1, take_succ_of_lt _ _ hlt', List.map_append, List.map_append, hout]
      simp [ha1, ha]
    · rename_i hge
      have hle : avs.length ≤ i.val := not_lt.mp (fun h => hge ((lt_len_iff _ _).mpr h))
      simp only [WP.spec_ok]
      rw [hout, List.take_of_length_le (by have : avs.length = avs.val.length := rfl; omega)]
  · exact ⟨by simp, by simp, by simp⟩

theorem same_aval_spec (a b : Aval) : same_aval a b ⦃ r => r = decide (av a = av b) ⦄ := by
  unfold same_aval
  by_cases hd : a.dtype = b.dtype
  · rw [if_pos' hd]
    step with same_dims_spec as ⟨r, hr⟩
    rw [hr, deref_dims, deref_dims]
    simp [av, hd]
  · rw [if_neg' hd]
    simp only [WP.spec_ok]
    have : ¬ av a = av b := fun e => hd ((u32_eq_iff _ _).mpr (congrArg Prod.snd e))
    simp [this]

theorem typematch_spec (l r : Aval) :
    typematch l r ⦃ x => (okv x).map ty =
      if (vdims l.dims, l.dtype.val) = (vdims r.dims, r.dtype.val) then
        some (.term (vdims l.dims, l.dtype.val))
      else none ⦄ := by
  unfold typematch
  by_cases hd : l.dtype = r.dtype
  · rw [if_neg' (by simp [hd])]
    step with same_dims_spec as ⟨b, hb⟩
    rw [hb, deref_dims, deref_dims]
    by_cases hdims : vdims l.dims = vdims r.dims
    · rw [if_pos' (by simpa using hdims)]
      step with copy_aval_spec as ⟨a, ha⟩
      simp only [okv_ok, Option.map_some, ty]
      rw [ha]
      simp [av, hdims, hd]
    · rw [if_neg' (by simpa using hdims)]
      simp [hdims]
  · rw [if_pos' (bne_iff_ne.mpr hd)]
    have : ¬ l.dtype.val = r.dtype.val := fun e => hd ((u32_eq_iff _ _).mpr e)
    simp [this]

theorem marked_eq (c : TermContract) :
    marked c = ok (if c.markers then .Ok () else .Err .Phase) := by
  unfold marked
  cases c.markers <;> rfl

theorem shaped_spec (p : ShapedPrim) (x : Slice Std.Usize) (pc : ParamContract) :
    shaped p x pc ⦃ o => o.map vdims = shapedRule p (dims x) pc ⦄ := by
  unfold shaped shapedRule
  cases p
  · step with broadcast_in_dim_shape_spec as ⟨o, ho⟩
    rw [ho, deref_dims, deref_dims]
  · step with reshape_shape_spec as ⟨o, ho⟩
    rw [ho, deref_dims, deref_dims]
  · step with transpose_shape_spec as ⟨o, ho⟩
    rw [ho, deref_dims]
  · step with squeeze_shape_spec as ⟨o, ho⟩
    rw [ho, deref_dims]

theorem idx_lt {v : ℤ} {len k : ℕ} (h : idx v len = some k) : k < len := by
  unfold idx at h
  split at h
  · rename_i hv; simp only [Option.some.injEq] at h; omega
  · simp at h

/-! ## Vectors -/

/-- The children's types as the spec reads them. -/
abbrev kids (types : Slice NodeType) (ch : Slice Std.Usize) : List (Option Ty) :=
  (dims ch).map ((types.val.map ty)[·]?)

/-- `vec_of`'s integer loop: while every child so far is an integer, their values; once one is
not, not every child is. -/
def IntsSoFar (types : Slice NodeType) (ch : Slice Std.Usize) :
    alloc.vec.Vec Std.I64 × Bool × Std.Usize → Prop
  | (vals, ok, i) => i.val ≤ ch.length ∧
    (ok = true → ((kids types ch).take i.val).mapM intOf = some (vals.val.map (·.val))) ∧
    (ok = false → (kids types ch).mapM intOf = none) ∧ vals.val.length ≤ i.val

/-- `vec_of`'s term loop, likewise for terms. -/
def TermsSoFar (types : Slice NodeType) (ch : Slice Std.Usize) :
    alloc.vec.Vec Aval × Bool × Std.Usize → Prop
  | (avs, ok, i) => i.val ≤ ch.length ∧
    (ok = true → ((kids types ch).take i.val).mapM termOf = some (avs.val.map av)) ∧
    (ok = false → (kids types ch).mapM termOf = none) ∧ avs.val.length ≤ i.val

theorem mapM_take_succ {α β : Type} (f : α → Option β) (xs : List α) (i : ℕ) (h : i < xs.length) :
    (xs.take (i + 1)).mapM f = ((xs.take i).mapM f).bind fun ys => (f xs[i]).map (ys ++ [·]) := by
  rw [take_succ_of_lt _ _ h, List.mapM_append]
  simp only [List.mapM_cons, List.mapM_nil]
  cases (xs.take i).mapM f <;> cases f xs[i] <;> simp

theorem mapM_none_of {α β : Type} (f : α → Option β) (xs : List α) (i : ℕ) (h : i < xs.length)
    (hn : f xs[i] = none) : xs.mapM f = none := by
  rw [← List.take_append_drop i xs, List.mapM_append, List.drop_eq_getElem_cons h,
    List.mapM_cons, hn]
  cases (xs.take i).mapM f <;> simp

theorem kids_get (types : Slice NodeType) (ch : Slice Std.Usize) (i : ℕ) (h : i < ch.length)
    (hch : (ch.val[i]'h).val < types.length) :
    (kids types ch)[i]'(by simp [kids, dims]; exact h) =
      some (ty (types.val[(ch.val[i]'h).val]'hch)) := by
  simp [kids, dims]
  exact ⟨_, List.getElem?_eq_getElem hch, rfl⟩

theorem kids_length (types : Slice NodeType) (ch : Slice Std.Usize) :
    (kids types ch).length = ch.length := by
  simp [kids, dims]

theorem kids_get' (types : Slice NodeType) (ch : Slice Std.Usize) (i : Std.Usize) (x : Std.Usize)
    (nt : NodeType) (hi : i.val < ch.length) (hx : x = ch.val[i.val]'hi)
    (hb : x.val < types.length) (hnt : nt = types.val[x.val]'hb) :
    (kids types ch)[i.val]'(by rw [kids_length]; exact hi) = some (ty nt) := by
  subst hx hnt
  simp [kids, dims]
  exact ⟨_, List.getElem?_eq_getElem hb, rfl⟩

theorem vec_of_loop0_spec (types : Slice NodeType) (ch : Slice Std.Usize)
    (hch : ∀ x ∈ ch.val, x.val < types.length) :
    vec_of_loop0 types ch (alloc.vec.Vec.new Std.I64) true 0#usize ⦃ p =>
      (p.2 = true → (kids types ch).mapM intOf = some (p.1.val.map (·.val))) ∧
      (p.2 = false → (kids types ch).mapM intOf = none) ⦄ := by
  unfold vec_of_loop0
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec Std.I64 × Bool × Std.Usize) =>
      (if s.2.1 then 1 else 0) + (ch.length - s.2.2.val))
    (IntsSoFar types ch)
  · rintro ⟨vals, ok, i⟩ ⟨hi, hok, hno, hvl⟩
    dsimp only at hi hok hno hvl ⊢
    unfold vec_of_loop0.body
    cases ok with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨fun h => by simp at h, fun _ => hno rfl⟩
    | true =>
      simp only [↓reduceIte]
      by_cases hlt : i.val < ch.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hb : x.val < types.length := by rw [hx]; exact hch _ (List.getElem_mem _)
        step with Slice.index_usize_spec as ⟨nt, hnt⟩
        have hk := kids_get' types ch i x nt hlt hx hb hnt
        have hkl : i.val < (kids types ch).length := by rw [kids_length]; exact hlt
        cases nt
        case Int v =>
          have hpush : vals.val.length < Usize.max := by
            have h1 : ch.val.length ≤ Usize.max := ch.property
            have h2 : ch.length = ch.val.length := rfl
            omega
          step with alloc.vec.Vec.push_spec as ⟨vals1, hv1⟩
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun _ => ?_, fun h => by simp at h, by
            rw [hv1, List.length_append, List.length_singleton, hi1]; omega⟩, by
            have : ch.length = ch.val.length := rfl; simp; omega⟩
          rw [hi1, mapM_take_succ _ _ _ hkl, hok rfl, hk]
          simp [ty, intOf, hv1]
        all_goals
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun h => by simp at h, fun _ => ?_, by omega⟩, by simp; omega⟩
          exact mapM_none_of _ _ _ hkl (by rw [hk]; rfl)
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        refine ⟨fun _ => ?_, fun h => by simp at h⟩
        have h1 := hok rfl
        rwa [List.take_of_length_le (by rw [kids_length]; omega)] at h1
  · exact ⟨by simp, fun _ => by simp, fun h => by simp at h, by simp⟩

theorem vec_of_loop1_spec (types : Slice NodeType) (ch : Slice Std.Usize)
    (hch : ∀ x ∈ ch.val, x.val < types.length) :
    vec_of_loop1 types ch (alloc.vec.Vec.new Aval) true 0#usize ⦃ p =>
      (p.2 = true → (kids types ch).mapM termOf = some (p.1.val.map av)) ∧
      (p.2 = false → (kids types ch).mapM termOf = none) ⦄ := by
  unfold vec_of_loop1
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec Aval × Bool × Std.Usize) =>
      (if s.2.1 then 1 else 0) + (ch.length - s.2.2.val))
    (TermsSoFar types ch)
  · rintro ⟨avs, ok, i⟩ ⟨hi, hok, hno, hvl⟩
    dsimp only at hi hok hno hvl ⊢
    unfold vec_of_loop1.body
    cases ok with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact ⟨fun h => by simp at h, fun _ => hno rfl⟩
    | true =>
      simp only [↓reduceIte]
      by_cases hlt : i.val < ch.length
      · rw [if_pos' ((lt_len_iff _ _).mpr hlt)]
        step with Slice.index_usize_spec as ⟨x, hx⟩
        have hb : x.val < types.length := by rw [hx]; exact hch _ (List.getElem_mem _)
        step with Slice.index_usize_spec as ⟨nt, hnt⟩
        have hk := kids_get' types ch i x nt hlt hx hb hnt
        have hkl : i.val < (kids types ch).length := by rw [kids_length]; exact hlt
        cases nt
        case Term a =>
          step with copy_aval_spec as ⟨a1, ha1⟩
          have hpush : avs.val.length < Usize.max := by
            have h1 : ch.val.length ≤ Usize.max := ch.property
            have h2 : ch.length = ch.val.length := rfl
            omega
          step with alloc.vec.Vec.push_spec as ⟨avs1, hv1⟩
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun _ => ?_, fun h => by simp at h, by
            rw [hv1, List.length_append, List.length_singleton, hi1]; omega⟩, by
            have : ch.length = ch.val.length := rfl; simp; omega⟩
          rw [hi1, mapM_take_succ _ _ _ hkl, hok rfl, hk]
          simp [ty, termOf, hv1, ha1]
        all_goals
          step with Usize.add_spec as ⟨i1, hi1⟩
          refine ⟨⟨by omega, fun h => by simp at h, fun _ => ?_, by omega⟩, by simp; omega⟩
          exact mapM_none_of _ _ _ hkl (by rw [hk]; rfl)
      · rw [if_neg' (fun h => hlt ((lt_len_iff _ _).mp h))]
        simp only [WP.spec_ok]
        refine ⟨fun _ => ?_, fun h => by simp at h⟩
        have h1 := hok rfl
        rwa [List.take_of_length_le (by rw [kids_length]; omega)] at h1
  · exact ⟨by simp, fun _ => by simp, fun h => by simp at h, by simp⟩

theorem vec_of_spec (types : Slice NodeType) (ch : Slice Std.Usize)
    (hch : ∀ x ∈ ch.val, x.val < types.length) :
    vec_of types ch ⦃ r => (okv r).map ty = vecRule (kids types ch) ⦄ := by
  unfold vec_of
  step with core.slice.Slice.is_empty_spec as ⟨e, he⟩
  by_cases h0 : ch.length = 0
  · rw [if_pos' (by rw [he]; simpa using h0)]
    have : kids types ch = [] := List.eq_nil_of_length_eq_zero (by rw [kids_length]; exact h0)
    simp [this, vecRule, ty]
  rw [if_neg' (by rw [he]; simpa using h0)]
  have h0' : (0#usize).val < ch.length := by rw [show (0#usize).val = 0 by simp]; omega
  step with Slice.index_usize_spec as ⟨x, hx⟩
  have hb : x.val < types.length := by rw [hx]; exact hch _ (List.getElem_mem _)
  step with Slice.index_usize_spec as ⟨nt, hnt⟩
  have hk := kids_get' types ch 0#usize x nt h0' hx hb hnt
  have hk0 : (kids types ch)[0]? = some (some (ty nt)) := by
    rw [List.getElem?_eq_getElem (by rw [kids_length]; omega)]
    simpa using congrArg some hk
  obtain ⟨rest, hrest⟩ : ∃ rest, kids types ch = some (ty nt) :: rest := by
    cases hks : kids types ch with
    | nil => rw [hks] at hk0; simp at hk0
    | cons y ys =>
      rw [hks] at hk0
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hk0
      exact ⟨ys, by rw [hk0]⟩
  cases nt
  case Int v =>
    apply WP.spec_bind (vec_of_loop0_spec types ch hch)
    rintro ⟨vals, fine⟩ ⟨hok, hno⟩
    dsimp only at hok hno
    show (if fine = true then ok (core.result.Result.Ok (NodeType.Ints vals))
      else ok (core.result.Result.Err Fault.Sort)) ⦃ _ ⦄
    rw [hrest] at hok hno ⊢
    have hv : vecRule (some (ty (.Int v)) :: rest) =
        ((some (ty (.Int v)) :: rest).mapM intOf).map .ints := rfl
    cases fine with
    | true => rw [hv, hok rfl]; simp [ty]
    | false => rw [hv, hno rfl]; simp
  case Term a =>
    apply WP.spec_bind (vec_of_loop1_spec types ch hch)
    rintro ⟨avs, fine⟩ ⟨hok, hno⟩
    dsimp only at hok hno
    show (if fine = true then ok (core.result.Result.Ok (NodeType.Terms avs))
      else ok (core.result.Result.Err Fault.Sort)) ⦃ _ ⦄
    rw [hrest] at hok hno ⊢
    have hv : vecRule (some (ty (.Term a)) :: rest) =
        ((some (ty (.Term a)) :: rest).mapM termOf).map .terms := rfl
    cases fine with
    | true => rw [hv, hok rfl]; simp [ty]
    | false => rw [hv, hno rfl]; simp
  all_goals simp [hrest, vecRule, ty]

/-! ## A reduction's axes -/

/-- `axes_match`'s loop: the integers before `i` are the expected axes. -/
def AxesAgree (vs : alloc.vec.Vec Std.I64) (e : Slice Std.Usize) (i : Std.Usize) : Prop :=
  i.val ≤ vs.length ∧ ∀ j < i.val, vs.val[j]!.val = (e.val[j]!.val : ℤ)

theorem i64_u64_eq (v : Std.I64) (u : Std.Usize) (hv : 0 ≤ v.val) :
    (IScalar.hcast .U64 v).val = (UScalar.cast .U64 u).val ↔ v.val = (u.val : ℤ) := by
  have hu := usize_lt_two64 u
  have hlt : v.val < 2 ^ 64 := by scalar_tac
  rw [IScalar.hcast_val_eq, UScalar.cast_val_eq]
  simp only [UScalarTy.U64_numBits_eq]
  rw [Nat.mod_eq_of_lt hu, Int.emod_eq_of_lt hv hlt]
  constructor
  · intro h; rw [← h, Int.toNat_of_nonneg hv]
  · intro h; rw [h]; simp

theorem axes_match_spec (t : NodeType) (e : Slice Std.Usize) :
    axes_match t e ⦃ b => b = decide (AxesMatch (some (ty t)) (dims e)) ⦄ := by
  unfold axes_match AxesMatch
  cases t
  case Empty =>
    step with core.slice.Slice.is_empty_spec as ⟨b, hb⟩
    have hd : dims e = [] ↔ e.length = 0 := by simp [dims, Slice.length]
    cases b <;> simp_all [ty]
  case Ints vs =>
    simp only [ty]
    by_cases hl : vs.length = e.length
    swap
    · rw [if_pos' (by
        rw [bne_iff_ne, ne_eq, usize_eq_iff, alloc.vec.Vec.len_val, Slice.len_val]; exact hl)]
      simp only [WP.spec_ok]
      refine (decide_eq_false ?_).symm
      rintro (⟨h1, -⟩ | h2)
      · simp at h1
      · simp only [Option.some.injEq, Ty.ints.injEq] at h2
        exact hl (by have := congrArg List.length h2; simpa [dims] using this)
    rw [if_neg' (by
      rw [bne_iff_ne, ne_eq, usize_eq_iff, alloc.vec.Vec.len_val, Slice.len_val, not_not]
      exact hl)]
    apply WP.spec_bind (Pₘ := fun (i : Std.Usize) => AxesAgree vs e i ∧
      (i.val < vs.length → ¬ vs.val[i.val]!.val = (e.val[i.val]!.val : ℤ)))
    · unfold axes_match_loop
      apply loop.spec_decr_nat (fun (i : Std.Usize) => vs.length - i.val) (AxesAgree vs e)
      · rintro i ⟨hi, hag⟩
        unfold axes_match_loop.body
        by_cases hlt : i.val < vs.length
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr (by rw [alloc.vec.Vec.len_val]; exact hlt))]
          step with alloc.vec.Vec.index_usize_spec as ⟨v, hv⟩
          have hle : i.val < e.length := by omega
          by_cases hv0 : 0 ≤ v.val
          · rw [if_pos' ((IScalar.le_equiv _ _).mpr (by simpa using hv0))]
            simp only [lift, bind_ok]
            step with Slice.index_usize_spec as ⟨u, hu⟩
            by_cases heq : v.val = (u.val : ℤ)
            · rw [if_pos' (scalar_eq_of_val ((i64_u64_eq v u hv0).mpr heq))]
              step with Usize.add_spec as ⟨i1, hi1⟩
              refine ⟨⟨by omega, fun j hj => ?_⟩, by omega⟩
              by_cases hji : j = i.val
              · subst hji
                rw [getElem!_pos _ _ (by exact hlt), getElem!_pos _ _ (by exact hle), ← hv, ← hu]
                exact heq
              · exact hag j (by omega)
            · rw [if_neg' (fun h => heq ((i64_u64_eq v u hv0).mp (by rw [h])))]
              simp only [WP.spec_ok]
              refine ⟨⟨hi, hag⟩, fun _ => ?_⟩
              rw [getElem!_pos _ _ (by exact hlt), getElem!_pos _ _ (by exact hle), ← hv, ← hu]
              exact heq
          · rw [if_neg' (fun h => hv0 (by have := (IScalar.le_equiv _ _).mp h; simpa using this))]
            simp only [WP.spec_ok]
            refine ⟨⟨hi, hag⟩, fun _ => ?_⟩
            rw [getElem!_pos _ _ (by exact hlt), ← hv]
            omega
        · rw [if_neg' (fun h => hlt (by
            have := (UScalar.lt_equiv _ _).mp h; rwa [alloc.vec.Vec.len_val] at this))]
          simp only [WP.spec_ok]
          exact ⟨⟨hi, hag⟩, fun h => absurd h hlt⟩
      · exact ⟨by simp, fun j hj => absurd hj (by simp)⟩
    · rintro i ⟨⟨hi, hag⟩, hstop⟩
      simp only [WP.spec_ok]
      have hiff : i.val = vs.length ↔ vs.val.map (·.val) = (dims e).map Int.ofNat := by
        constructor
        · intro hie
          apply List.ext_getElem (by simp [dims]; exact hl)
          intro j h1 h2
          simp only [List.getElem_map, dims]
          have := hag j (by simp at h1; have : vs.length = vs.val.length := rfl; omega)
          rw [getElem!_pos _ _ (by simpa using h1), getElem!_pos _ _ (by simp at h2; exact h2)]
            at this
          exact this
        · intro h
          by_contra hne
          apply hstop (by omega)
          have h2 := congrArg (fun L => L[i.val]?) h
          simp only [List.getElem?_map, dims] at h2
          have hie : i.val < e.val.length := by
            have : vs.length = vs.val.length := rfl; have : e.length = e.val.length := rfl; omega
          have hiv : i.val < vs.val.length := by have : vs.length = vs.val.length := rfl; omega
          rw [List.getElem?_eq_getElem hiv, List.getElem?_eq_getElem hie] at h2
          rw [getElem!_pos vs.val i.val hiv, getElem!_pos e.val i.val hie]
          simpa using h2
      have hiff' : i = alloc.vec.Vec.len vs ↔ vs.val.map (·.val) = (dims e).map Int.ofNat := by
        rw [usize_eq_iff, alloc.vec.Vec.len_val]; exact hiff
      by_cases h : vs.val.map (·.val) = (dims e).map Int.ofNat
      · rw [decide_eq_true (hiff'.mpr h)]
        exact (decide_eq_true (Or.inr (by rw [h]))).symm
      · rw [decide_eq_false (fun e' => h (hiff'.mp e'))]
        refine (decide_eq_false ?_).symm
        rintro (⟨h1, -⟩ | h2)
        · simp at h1
        · simp only [Option.some.injEq, Ty.ints.injEq] at h2; exact h h2
  all_goals simp [ty]

/-! ## Bitcasts and unary primitives -/

/-- `bitcast`'s loop: the dimensions before `s.2` copied, `s.2` the last's index at most. -/
def PrefixCopied (v : alloc.vec.Vec Std.Usize) (rank : Std.Usize) :
    alloc.vec.Vec Std.Usize × Std.Usize → Prop
  | (out, i) => (i.val < rank.val ∨ i.val = 0) ∧ out.val = v.val.take i.val

theorem bitcast_loop_spec (v : alloc.vec.Vec Std.Usize) (rank : Std.Usize)
    (hr : rank.val = v.length) :
    bitcast_loop v rank (alloc.vec.Vec.new Std.Usize) 0#usize ⦃ out =>
      out.val = v.val.dropLast ⦄ := by
  unfold bitcast_loop
  apply loop.spec_decr_nat (fun (s : alloc.vec.Vec Std.Usize × Std.Usize) => rank.val - s.2.val)
    (PrefixCopied v rank)
  · rintro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout ⊢
    unfold bitcast_loop.body
    have hmax : i.val + 1 ≤ Usize.max := by
      have := rank.hBounds; have := (1#usize).hBounds; scalar_tac
    step with Usize.add_spec as ⟨i1, hi1⟩
    by_cases hlt : i1.val < rank.val
    · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hlt)]
      have hiv : i.val < v.val.length := by have : v.length = v.val.length := rfl; omega
      step with alloc.vec.Vec.index_usize_spec as ⟨x, hx⟩
      have hpush : out.val.length < Usize.max := by
        rw [hout, List.length_take]; have := v.property; omega
      step with alloc.vec.Vec.push_spec as ⟨out1, hout1⟩
      refine ⟨⟨Or.inl (by omega), ?_⟩, by omega⟩
      rw [hout1, hout, hi1, hx, take_succ_of_lt _ _ hiv]
    · rw [if_neg' (fun h => hlt ((UScalar.lt_equiv _ _).mp h))]
      simp only [WP.spec_ok]
      rw [hout, List.dropLast_eq_take]
      congr 1
      have : v.length = v.val.length := rfl
      omega
  · exact ⟨by simp, by simp⟩

theorem getLastD_vdims (v : alloc.vec.Vec Std.Usize) :
    (vdims v).getLastD 1 = if v.length = 0 then 1 else (v.val[v.length - 1]!).val := by
  have hl : v.length = v.val.length := rfl
  unfold vdims
  rcases Nat.eq_zero_or_pos v.val.length with h | h
  · have : v.val = [] := List.eq_nil_of_length_eq_zero h
    simp [this]
  · rw [if_neg' (by omega), List.getLastD_eq_getLast?, List.getLast?_map,
      List.getLast?_eq_getElem?, List.getElem?_eq_getElem (by omega),
      getElem!_pos _ _ (by omega)]
    simp

theorem decide_u32 (a b : Std.U32) : decide (a = b) = (a.val == b.val) := by
  by_cases h : a.val = b.val
  · simp [(u32_eq_iff a b).mpr h]
  · simp [h]

theorem usize_max_val : (core.num.Usize.MAX).val = Usize.max := by
  simp [core.num.Usize.MAX]

theorem bitcast_spec (c : TermContract) (x : Aval) (nd : Option Std.U32) :
    bitcast c x nd ⦃ r => (okv r).map ty = bitcastRule c (av x) nd ⦄ := by
  -- Every `av x`, the decisions' instances too, as its components: `rw` keeps them in step.
  rw [show av x = (vdims x.dims, x.dtype.val) from rfl]
  unfold bitcast bitcastRule
  cases nd with
  | none => simp
  | some d =>
    simp only [some_bind']
    step with info_of_spec as ⟨r, hr⟩
    rw [hr]
    cases ho : infoAt c x.dtype.val with
    | none => simp [branch_err, from_residual_err]
    | some oi =>
      simp only [branch_ok, bind_ok]
      step with info_of_spec as ⟨r1, hr1⟩
      rw [hr1]
      cases hn : infoAt c d.val with
      | none => simp [branch_err, from_residual_err]
      | some ni =>
        simp only [branch_ok, bind_ok, bitcast_kinds_ok_eq, decide_u32, some_bind']
        by_cases hk : bitcastKindsOk oi.kind ni.kind (x.dtype.val == d.val)
        swap
        · simp only [if_neg' hk]
          simp
        simp only [if_pos' hk]
        by_cases heq : oi.bits = ni.bits
        · rw [if_pos' heq, if_pos' (congrArg UScalar.val heq)]
          step with copy_dims_spec as ⟨v, hv⟩
          simp [term_eq, ty, av, vdims, hv, slice_val_deref]
        have heq' : oi.bits.val ≠ ni.bits.val := fun e => heq ((u32_eq_iff _ _).mpr e)
        rw [if_neg' heq, if_neg' heq']
        by_cases hgt : ni.bits.val < oi.bits.val
        · rw [if_pos' ((UScalar.lt_equiv _ _).mpr hgt), if_pos' hgt]
          by_cases hmax : x.dims.length = Usize.max
          · rw [if_pos' ((usize_eq_iff).mpr (by
              rw [alloc.vec.Vec.len_val, usize_max_val]; exact hmax))]
            simp [vdims, hmax]
          rw [if_neg' (fun e => hmax (by
            have := (usize_eq_iff).mp e; rwa [alloc.vec.Vec.len_val, usize_max_val] at this))]
          simp only [lift, bind_ok]
          have hdiv := U32.checked_div_bv_spec oi.bits ni.bits
          cases hq : U32.checked_div oi.bits ni.bits with
          | none =>
            simp only [hq] at hdiv
            simp [vdims, hmax, hdiv]
          | some q =>
            simp only [hq] at hdiv
            obtain ⟨hnz, hqv, -⟩ := hdiv
            simp only
            step with copy_dims_spec as ⟨v, hv⟩
            have hpush : v.val.length < Usize.max := by
              rw [hv, slice_val_deref]
              have := x.dims.property
              have : x.dims.length = x.dims.val.length := rfl
              omega
            step with alloc.vec.Vec.push_spec as ⟨v1, hv1⟩
            have hlen : ¬ x.dims.val.length = Usize.max := hmax
            simp [term_eq, ty, av, vdims, hv1, hv, slice_val_deref, hlen, hnz, hqv]
        · rw [if_neg' (fun h => hgt ((UScalar.lt_equiv _ _).mp h)), if_neg' hgt]
          have hlt : oi.bits.val < ni.bits.val := by omega
          apply WP.spec_bind (Pₘ := fun (last : Std.Usize) => last.val = (vdims x.dims).getLastD 1)
          · rw [getLastD_vdims]
            by_cases h0 : x.dims.length = 0
            · rw [if_pos' ((usize_eq_iff).mpr (by rw [alloc.vec.Vec.len_val]; simpa using h0)),
                if_pos' h0]
              simp
            · rw [if_neg' (fun e => h0 (by
                have := (usize_eq_iff).mp e; rw [alloc.vec.Vec.len_val] at this; simpa using this)),
                if_neg' h0]
              step as ⟨k, hk1⟩
              have hk2 : k.val < x.dims.length := by rw [hk1, alloc.vec.Vec.len_val]; omega
              step with alloc.vec.Vec.index_usize_spec as ⟨e, he⟩
              rw [he, getElem!_pos x.dims.val (x.dims.length - 1) (by
                have : x.dims.length = x.dims.val.length := rfl; omega)]
              have hkv : k.val = x.dims.length - 1 := by rw [hk1, alloc.vec.Vec.len_val]
              simp only [hkv]
          · intro last hlast
            simp only [lift, bind_ok]
            have hl64 := usize_lt_two64 last
            have hb32 : oi.bits.val < 2 ^ 32 := by scalar_tac
            have h1 : (UScalar.cast .U128 last).val = last.val := by
              rw [UScalar.cast_val_eq]; scalar_tac
            have h2 : (UScalar.cast .U128 oi.bits).val = oi.bits.val := by
              rw [UScalar.cast_val_eq]; scalar_tac
            have hov : (UScalar.cast .U128 last).val * (UScalar.cast .U128 oi.bits).val ≤
                U128.max := by
              rw [h1, h2]
              have := Nat.mul_lt_mul'' hl64 hb32
              scalar_tac
            step as ⟨m, hm⟩
            have hmv : m.val = last.val * oi.bits.val := by rw [hm, h1, h2]
            have hw : (UScalar.cast .U128 ni.bits).val = ni.bits.val := by
              rw [UScalar.cast_val_eq]; have := ni.bits.hBounds; scalar_tac
            by_cases hfit : last.val * oi.bits.val = ni.bits.val
            · have hmw : m = UScalar.cast .U128 ni.bits :=
                scalar_eq_of_val (by rw [hmv, hw]; exact hfit)
              rw [if_neg' (by rw [bne_iff_ne, ne_eq, not_not]; exact hmw)]
              rw [← hlast, if_pos' hfit]
              step with bitcast_loop_spec x.dims (alloc.vec.Vec.len x.dims) (by
                rw [alloc.vec.Vec.len_val]) as ⟨dims, hdims⟩
              simp [term_eq, ty, av, vdims, hdims, List.map_dropLast]
            · rw [if_pos' (by rw [bne_iff_ne, ne_eq]; exact fun e => hfit (by
                have := congrArg UScalar.val e; rwa [hmv, hw] at this))]
              rw [← hlast, if_neg' hfit]
              simp

theorem unary_spec (c : TermContract) (p : UnaryPrim) (x : Aval) (pc : ParamContract) :
    unary c p x pc ⦃ r => (okv r).map ty = unaryRule c p (av x) pc ⦄ := by
  unfold unary unaryRule
  step with kind_of_spec as ⟨r, hr⟩
  rcases r with k | f
  · simp only [okv_ok] at hr
    simp only [branch_ok, bind_ok, unary_accepts_eq]
    rw [show (av x).2 = x.dtype.val from rfl, ← hr, some_bind']
    by_cases ha : unaryAcceptsK p k pc.exponent.val
    · rw [if_pos' ha, if_pos' ha]
      cases p
      case IsFinite =>
        step with copy_dims_spec as ⟨v, hv⟩
        step with bool_dtype_spec as ⟨rb, hb⟩
        rcases rb with b | e
        · simp only [okv_ok, Option.map_some] at hb
          simp only [branch_ok, bind_ok, term_eq, WP.spec_ok]
          rw [← hb]
          simp [ty, av, vdims, hv, slice_val_deref]
        · simp only [okv_err, Option.map_none] at hb
          simp [branch_err, from_residual_err, ← hb]
      case Abs =>
        cases k
        case Complex =>
          step with info_of_spec as ⟨ri, hri⟩
          rw [hri]
          cases hi : infoAt c x.dtype.val with
          | none => simp [branch_err, from_residual_err, av]
          | some i =>
            simp only [branch_ok, bind_ok, av, some_bind']
            step with kind_of_spec as ⟨rk, hrk⟩
            rcases rk with kr | e
            · simp only [okv_ok] at hrk
              simp only [branch_ok, bind_ok]
              rw [← hrk]
              cases kr
              case Float =>
                step with copy_dims_spec as ⟨v, hv⟩
                simp [term_eq, ty, av, vdims, hv, slice_val_deref]
              all_goals simp
            · simp only [okv_err] at hrk
              simp [branch_err, from_residual_err, ← hrk]
        all_goals
          step with copy_dims_spec as ⟨v, hv⟩
          simp [term_eq, ty, av, vdims, hv, slice_val_deref]
      case BitcastConvertType =>
        step with bitcast_spec as ⟨rb, hb⟩
        exact hb
      all_goals
        step with copy_dims_spec as ⟨v, hv⟩
        simp [term_eq, ty, av, vdims, hv, slice_val_deref]
    · rw [if_neg' ha, if_neg' ha]
      simp
  · simp only [okv_err] at hr
    simp [branch_err, from_residual_err, av, ← hr]

end Rime.Algebra
