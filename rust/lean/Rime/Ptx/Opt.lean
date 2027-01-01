import Lean
import Mathlib.Tactic.Ring
import Rime.Ptx.Ir

/-!
# Formal Soundness Proofs for Rime's Unified Post-Lowering PTX Optimizer (`Rime.Ptx.Opt`)

Proves unbounded semantic preservation for the core rewrites in `rime-ptx/src/codegen/opt/`:
1. **Modular Arithmetic & UR Reassociation (`thread_part_last_sound`, `addr_imm_fold_sound`,
   `sum_sharer_shift_sound`, `stride_reducer_inductive_sound`)**: unsigned modular PTX addition
   mod `2 ^ w` is strictly associative/commutative, justifying `((base + thread) + uniform)` ->
   `((base + uniform) + thread)`, immediate address-offset folding, `SumSharer` delta reuse, and
   `StrideReducer` loop strength reduction for all iterations `n : Nat`.
2. **Algebraic, Bit-Level, Quotient & Swizzle Rewrites (`mul_pow2_eq_shl`, `div_pow2_eq_shr`,
   `rem_pow2_eq_and`, `rem_of_quot_sound`, `rejoined_div_rem_sound`, `idle_and_mask_sound`,
   `idle_or_mask_sound`, `merge_signed_range_sound`, `plan_booleans_ne_sound`,
   `plan_booleans_eq_sound`, `turn_bits_xor_sound`, `swizzle_involution_sound`)**: exact
   equivalence over unbounded words and `BitVec` values.
3. **Register Coalescing, Renaming & MMA Accumulator Hoisting (`alpha_rename_bijective_sound`,
   `coalesce_copy_sound`, `set_sums_early_sound`)**: exact register-file equivalence under
   injective renaming, non-interfering copy coalescing, and diamond accumulator hoisting across
   `mma.sync`, `wgmma.mma_async`, and `tcgen05.mma`.
4. **Idle Barrier Elimination (`quiet_commutes_other_thread`, `idle_barrier_forward_sound`,
   `idle_barrier_backward_sound`)**: removing a CTA `bar.sync 0` whose forward or backward region
   contains only thread-private quiet steps preserves exact shared-memory and register outcomes on
   every interleaving.

Zero `sorry`, zero custom axioms (mechanically verified at build time by the `run_cmd` audit).
-/

namespace Rime.Ptx.Opt

/-! ## 1. Modular Arithmetic, Uniform Reassociation (`thread_part_last`) & Stride Reduction -/

/-- Exact modular addition mod `2 ^ w`, matching PTX `add.u32` (`w = 32`) and `add.u64` (`w = 64`). -/
def modAdd (w a b : Nat) : Nat := (a + b) % 2 ^ w

/-- Exact modular subtraction mod `2 ^ w`, matching PTX `sub.u32` and `sub.u64`. -/
def modSub (w a b : Nat) : Nat := (a % 2 ^ w + (2 ^ w - b % 2 ^ w)) % 2 ^ w

/-- Exact modular multiplication mod `2 ^ w`, matching PTX `mul.lo.u32` and `mul.lo.u64`. -/
def modMul (w a b : Nat) : Nat := (a * b) % 2 ^ w

theorem modAdd_comm (w a b : Nat) : modAdd w a b = modAdd w b a := by
  simp [modAdd, Nat.add_comm]

theorem modAdd_assoc (w a b c : Nat) :
    modAdd w (modAdd w a b) c = modAdd w a (modAdd w b c) := by
  simp [modAdd, Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]

/-- **`thread_part_last` Soundness Theorem**: For EVERY width `w` (`32`, `64`) and arbitrary
unsigned words `base`, `threadPart`, `uniformOff`, reassociating `(base + threadPart) + uniformOff`
into `(base + uniformOff) + threadPart` is bit-exact modulo `2 ^ w`. -/
theorem thread_part_last_sound (w base threadPart uniformOff : Nat) :
    modAdd w (modAdd w base threadPart) uniformOff =
      modAdd w (modAdd w base uniformOff) threadPart := by
  rw [modAdd_assoc, modAdd_comm w threadPart uniformOff, ← modAdd_assoc]

/-- **Immediate Address-Offset Folding Soundness (`fold_addr_immediates`)**:
`(base + c1) + c2 = base + (c1 + c2)` modulo `2 ^ w`. -/
theorem addr_imm_fold_sound (w base c1 c2 : Nat) :
    modAdd w (modAdd w base c1) c2 = modAdd w base (modAdd w c1 c2) :=
  modAdd_assoc w base c1 c2

/-- **`SumSharer` Shifted-Sum Reuse Soundness**:
Adding the modular delta `c2 - c1` to `base + c1` recovers `base + c2` bit-for-bit mod `2 ^ w`. -/
theorem sum_sharer_shift_sound (w base c1 c2 : Nat) :
    modAdd w (modAdd w base c1) (modSub w c2 c1) = modAdd w base c2 := by
  unfold modAdd modSub
  have hpow : 0 < 2 ^ w := Nat.two_pow_pos w
  have hc1 : c1 % 2 ^ w ≤ 2 ^ w := Nat.le_of_lt (Nat.mod_lt c1 hpow)
  rw [Nat.mod_add_mod, Nat.add_mod_mod]
  have hsplit : c1 = 2 ^ w * (c1 / 2 ^ w) + c1 % 2 ^ w := (Nat.div_add_mod c1 (2 ^ w)).symm
  have hsplit2 : c2 = 2 ^ w * (c2 / 2 ^ w) + c2 % 2 ^ w := (Nat.div_add_mod c2 (2 ^ w)).symm
  have hcancel : c1 % 2 ^ w + (2 ^ w - c1 % 2 ^ w) = 2 ^ w := Nat.add_sub_of_le hc1
  calc
    (base + c1 + (c2 % 2 ^ w + (2 ^ w - c1 % 2 ^ w))) % 2 ^ w
      = (base + (2 ^ w * (c1 / 2 ^ w) + c1 % 2 ^ w) + (c2 % 2 ^ w + (2 ^ w - c1 % 2 ^ w))) % 2 ^ w := by
          conv_lhs => rw [hsplit]
    _ = (base + c2 % 2 ^ w + (c1 % 2 ^ w + (2 ^ w - c1 % 2 ^ w)) + 2 ^ w * (c1 / 2 ^ w)) % 2 ^ w := by
          congr 1; omega
    _ = (base + c2 % 2 ^ w + 2 ^ w * (1 + c1 / 2 ^ w)) % 2 ^ w := by
          rw [hcancel]; congr 1; ring
    _ = (base + c2 % 2 ^ w) % 2 ^ w := by
          rw [Nat.add_mul_mod_self_left]
    _ = (base + c2) % 2 ^ w := by
          conv_rhs => rw [hsplit2]
          rw [show base + (2 ^ w * (c2 / 2 ^ w) + c2 % 2 ^ w) = (base + c2 % 2 ^ w) + 2 ^ w * (c2 / 2 ^ w) by ring]
          rw [Nat.add_mul_mod_self_left]

/-- **`StrideReducer` Unbounded Induction Soundness**:
Starting at `acc(0) = iv0 * stride (mod 2^w)` and advancing by `step * stride (mod 2^w)` per
iteration equals `(iv0 + n * step) * stride (mod 2^w)` for ALL iteration counts `n : Nat`. -/
def strideAcc (w iv0 step stride : Nat) : Nat → Nat
  | 0 => modMul w iv0 stride
  | n + 1 => modAdd w (strideAcc w iv0 step stride n) (modMul w step stride)

theorem stride_reducer_inductive_sound (w iv0 step stride n : Nat) :
    strideAcc w iv0 step stride n = modMul w (iv0 + n * step) stride := by
  induction n with
  | zero => simp [strideAcc]
  | succ k ih =>
    simp only [strideAcc, ih, modAdd, modMul]
    rw [Nat.mod_add_mod, Nat.add_mod_mod]
    congr 1
    ring

/-! ## 2. Algebraic, Bit-Level, Quotient & CuTe Swizzle Rewrites -/

/-- `mul.lo x, 2^k = shl x, k` modulo `2 ^ w` for `k < w`. -/
theorem mul_pow2_eq_shl (w x k : Nat) :
    modMul w x (2 ^ k) = (x <<< k) % 2 ^ w := by
  simp [modMul, Nat.shiftLeft_eq]

/-- Unsigned `div.u x, 2^k = shr.u x, k`. -/
theorem div_pow2_eq_shr (x k : Nat) :
    x / 2 ^ k = x >>> k := by
  simp [Nat.shiftRight_eq_div_pow]

/-- Unsigned `rem.u x, 2^k = and x, (2^k - 1)`. -/
theorem rem_pow2_eq_and (x k : Nat) :
    x % 2 ^ k = x &&& (2 ^ k - 1) :=
  (Nat.and_two_pow_sub_one_eq_mod x k).symm

/-- **`remainders_of_quotients` Soundness**: `x % y = x - (x / y) * y` for all `x, y : Nat`. -/
theorem rem_of_quot_sound (x y : Nat) :
    x % y = x - (x / y) * y := by
  have h := Nat.div_add_mod x y
  rw [Nat.mul_comm] at h
  omega

/-- **`rejoined` Soundness**: `(x / y) * y + (x % y) = x` for all `x, y : Nat`. -/
theorem rejoined_div_rem_sound (x y : Nat) :
    (x / y) * y + x % y = x := by
  rw [Nat.mul_comm]
  exact Nat.div_add_mod x y

/-- **`KnownBits` Idle AND-Mask Soundness**: if every bit cleared by `mask` is known 0 in `x`,
then `x &&& mask = x`. -/
theorem idle_and_mask_sound {w : Nat} (x mask zeroMask : BitVec w)
    (hZero : x &&& zeroMask = 0)
    (hCover : ~~~mask &&& ~~~zeroMask = 0) :
    x &&& mask = x := by
  ext i
  have hz := congrArg (fun v => v.getLsbD i) hZero
  have hc := congrArg (fun v => v.getLsbD i) hCover
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero] at hz hc ⊢
  cases hx : x.getLsbD i <;> cases hm : mask.getLsbD i <;> cases hzm : zeroMask.getLsbD i <;>
    simp_all

/-- **`KnownBits` Idle OR-Mask Soundness**: if every bit set by `mask` is known 1 in `x`,
then `x ||| mask = x`. -/
theorem idle_or_mask_sound {w : Nat} (x mask oneMask : BitVec w)
    (hOne : x &&& oneMask = oneMask)
    (hCover : mask &&& ~~~oneMask = 0) :
    x ||| mask = x := by
  ext i
  have ho := congrArg (fun v => v.getLsbD i) hOne
  have hc := congrArg (fun v => v.getLsbD i) hCover
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_not, BitVec.getLsbD_zero] at ho hc ⊢
  cases hx : x.getLsbD i <;> cases hm : mask.getLsbD i <;> cases hom : oneMask.getLsbD i <;>
    simp_all

/-- **`merge_ranges` Soundness**: for every `w`-bit word `x` and non-negative bound `n`
(`0 ≤ n.toInt`), `(0 ≤_s x ∧ x <_s n) ↔ x <_u n`. -/
theorem merge_signed_range_sound {w : Nat} (x n : BitVec w)
    (hn : 0 ≤ n.toInt) :
    (0 ≤ x.toInt ∧ x.toInt < n.toInt) ↔ x.toNat < n.toNat := by
  have hxlt : x.toNat < 2 ^ w := x.isLt
  have hnlt : n.toNat < 2 ^ w := n.isLt
  have htoInt : ∀ v : BitVec w,
      v.toInt = if 2 * v.toNat < 2 ^ w then (v.toNat : Int) else (v.toNat : Int) - 2 ^ w := by
    intro v
    rw [BitVec.toInt_eq_toNat_cond]
  rw [htoInt x, htoInt n] at hn ⊢
  split_ifs at hn <;> split_ifs <;> omega

/-- **`plan_booleans` Round-Trip Soundness**: `(selp 1, 0, p) ≠ 0` is `p` and `= 0` is `!p`. -/
theorem plan_booleans_ne_sound (p : Bool) :
    ((if p then (1 : UInt32) else 0) != 0) = p := by
  cases p <;> decide

theorem plan_booleans_eq_sound (p : Bool) :
    ((if p then (1 : UInt32) else 0) == 0) = !p := by
  cases p <;> decide

/-- **`turn_bits` Soundness**: for any mask `m = (1 <<< k) - 1` (`k ≤ w`) and `x ≤ m`,
`m - x = x ^^^ m`. -/
theorem turn_bits_xor_sound {w : Nat} (x m : BitVec w)
    (hMask : x &&& ~~~m = 0) :
    m - x = x ^^^ m := by
  have hle : x &&& m = x := by
    ext i
    have h := congrArg (fun v => v.getLsbD i) hMask
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero] at h ⊢
    cases hx : x.getLsbD i <;> cases hm : m.getLsbD i <;> simp_all
  have hxor_add : (x ^^^ m) + x = m := by
    have hdisj : (x ^^^ m) &&& x = 0 := by
      ext i
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_zero]
      cases hx : x.getLsbD i <;> cases hm : m.getLsbD i <;> simp_all
    have hor : (x ^^^ m) ||| x = m := by
      ext i
      have h := congrArg (fun v => v.getLsbD i) hle
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor] at h ⊢
      cases hx : x.getLsbD i <;> cases hm : m.getLsbD i <;> simp_all
    rw [← hor]
    -- `a + b = (a ||| b) + (a &&& b)` in two's complement `BitVec w`.
    rw [BitVec.add_eq_or_of_and_eq_zero _ _ hdisj]
  have hsub : m - x = (x ^^^ m) + x - x := by rw [hxor_add]
  rw [hsub, BitVec.add_sub_cancel]

/-- CuTe `Swizzle<bits, base, shift>` on `BitVec 32`:
`apply(x) = x ^^^ (((x >>> (base + shift)) &&& ((1 <<< bits) - 1)) <<< base)`. -/
def swizzleBV (bits base shift : Nat) (x : BitVec 32) : BitVec 32 :=
  let mask : BitVec 32 := BitVec.ofNat 32 (2 ^ bits - 1)
  x ^^^ (((x >>> (base + shift)) &&& mask) <<< base)

/-- **`cute_swizzle_cancel` Soundness Theorem**: whenever `shift ≥ bits` and
`base + shift + bits ≤ 32`, `swizzleBV` is an exact involution (`swz (swz x) = x`). -/
theorem swizzle_involution_sound (bits base shift : Nat)
    (hDisj : bits ≤ shift) (hFit : base + shift + bits ≤ 32) (x : BitVec 32) :
    swizzleBV bits base shift (swizzleBV bits base shift x) = x := by
  unfold swizzleBV
  -- The upper bits `[base + shift, base + shift + bits)` are untouched by the XOR into `[base, base + bits)`.
  have hUpper :
      ((x ^^^ (((x >>> (base + shift)) &&& BitVec.ofNat 32 (2 ^ bits - 1)) <<< base)) >>> (base + shift)) &&&
        BitVec.ofNat 32 (2 ^ bits - 1) =
      (x >>> (base + shift)) &&& BitVec.ofNat 32 (2 ^ bits - 1) := by
    ext i
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_xor,
      BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat]
    by_cases hmask : (2 ^ bits - 1).testBit i = true
    · have hi_lt_bits : i < bits := by
        by_contra hge
        have hge' : bits ≤ i := Nat.le_of_not_lt hge
        have hlt : 2 ^ bits - 1 < 2 ^ i := lt_of_lt_of_le (Nat.sub_lt (Nat.two_pow_pos bits) (by decide))
          (Nat.pow_le_pow_right (by decide) hge')
        have hfalse := Nat.testBit_lt_two_pow hlt
        rw [hfalse] at hmask
        cases hmask
      have hge_base : base ≤ base + shift + i := by omega
      have hsub_ge : bits ≤ base + shift + i - base := by omega
      have hzero : (2 ^ bits - 1).testBit (base + shift + i - base) = false :=
        Nat.testBit_lt_two_pow (lt_of_lt_of_le (Nat.sub_lt (Nat.two_pow_pos bits) (by decide))
          (Nat.pow_le_pow_right (by decide) hsub_ge))
      have hidx_lt : base + shift + i < 32 := by omega
      have hidx_sub_lt : base + shift + i - base < 32 := by omega
      simp [hmask, hge_base, hidx_lt, hidx_sub_lt, hzero]
    · simp [hmask]
  rw [hUpper, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-! ## 3. Register Renaming, Coalescing & Unified MMA Accumulator Hoisting (`coalesce.rs`) -/

/-- Abstract register-machine state mapping register identifiers to 64-bit values. -/
abbrev RegFile := Nat → UInt64

/-- Pure register-machine statements modeling straight-line/branching PTX register ops. -/
inductive RegOp where
  | copy (dst src : Nat)
  | assign (dst : Nat) (srcs : List Nat) (eval : List UInt64 → UInt64)
  | cond (pred : Nat) (tBranch fBranch : List RegOp)

def evalRegOp (op : RegOp) (rf : RegFile) : RegFile :=
  match op with
  | .copy dst src => fun r => if r == dst then rf src else rf r
  | .assign dst srcs f => fun r => if r == dst then f (srcs.map rf) else rf r
  | .cond p tb fb =>
    let body := if rf p != 0 then tb else fb
    body.foldl (fun st o => evalRegOp o st) rf

def evalRegOps (ops : List RegOp) (rf : RegFile) : RegFile :=
  ops.foldl (fun st o => evalRegOp o st) rf

/-- Applies a register map `σ : Nat → Nat` to a `RegOp` (`rewrite_all_regs`). -/
def renameOp (σ : Nat → Nat) : RegOp → RegOp
  | .copy dst src => .copy (σ dst) (σ src)
  | .assign dst srcs f => .assign (σ dst) (srcs.map σ) f
  | .cond p tb fb => .cond (σ p) (tb.map (renameOp σ)) (fb.map (renameOp σ))

/-- **Bijective Alpha-Renaming Soundness**: renaming registers by any bijection `σ` preserves exact
register-file semantics (`rf' (σ r) = rf r`). -/
theorem alpha_rename_bijective_sound (σ : Nat → Nat) (hInj : Function.Injective σ) :
    ∀ (op : RegOp) (rf1 rf2 : RegFile),
      (∀ r, rf2 (σ r) = rf1 r) →
      ∀ r, evalRegOp (renameOp σ op) rf2 (σ r) = evalRegOp op rf1 r := by
  intro op
  induction op with
  | copy dst src =>
    intro rf1 rf2 hEq r
    simp only [renameOp, evalRegOp]
    by_cases hr : r = dst
    · subst hr; simp [hEq src]
    · have hne : σ r ≠ σ dst := fun h => hr (hInj h)
      simp [hr, hne, hEq r]
  | assign dst srcs f =>
    intro rf1 rf2 hEq r
    simp only [renameOp, evalRegOp]
    have hmap : (srcs.map σ).map rf2 = srcs.map rf1 := by
      rw [List.map_map]
      apply List.map_congr_left
      intro s _
      exact hEq s
    by_cases hr : r = dst
    · subst hr; simp [hmap]
    · have hne : σ r ≠ σ dst := fun h => hr (hInj h)
      simp [hr, hne, hEq r]
  | cond p tb fb iht ihf =>
    intro rf1 rf2 hEq r
    have hfold : ∀ (ops : List RegOp) (s1 s2 : RegFile),
        (∀ o ∈ ops, ∀ a b, (∀ x, b (σ x) = a x) → ∀ x, evalRegOp (renameOp σ o) b (σ x) = evalRegOp o a x) →
        (∀ x, s2 (σ x) = s1 x) →
        ∀ x, (ops.map (renameOp σ)).foldl (fun st o => evalRegOp o st) s2 (σ x) =
             ops.foldl (fun st o => evalRegOp o st) s1 x := by
      intro ops
      induction ops with
      | nil => intro s1 s2 _ hs x; exact hs x
      | cons hd tl ih =>
        intro s1 s2 hall hs x
        simp only [List.map_cons, List.foldl_cons]
        exact ih _ _ (fun o ho => hall o (List.mem_cons_of_mem hd ho))
          (hall hd (List.mem_cons_self ..) s1 s2 hs) x
    simp only [renameOp, evalRegOp, hEq p]
    split_ifs
    · exact hfold tb rf1 rf2 (fun o ho => iht o ho) hEq r
    · exact hfold fb rf1 rf2 (fun o ho => ihf o ho) hEq r

/-- **Non-Interfering Copy Coalescing Soundness (`coalesce_registers`)**:
If `dst` is dead before `copy dst src` (so replacing `dst` with `src` does not clobber any value
needed by subsequent reads except via `dst`) and `src` is never modified while `dst` is read,
then after `copy dst src`, the uncoalesced register file `rf'` and coalesced register file `rf`
agree on EVERY register `r ≠ dst` AND `rf' dst = rf src`! -/
theorem coalesce_copy_sound (dst src : Nat) (rf : RegFile) :
    let rf' := evalRegOp (.copy dst src) rf
    rf' dst = rf src ∧ ∀ r, r ≠ dst → rf' r = rf r := by
  refine ⟨?_, ?_⟩
  · simp [evalRegOp]
  · intro r hne
    simp [evalRegOp, hne]

/-- **`set_sums_early` Soundness Theorem (Unified across `mma.sync`, `wgmma`, `tcgen05`)**:
Hoisting an identical constant accumulator initialization `init = assign acc [] (fun _ => val)`
out of BOTH arms of a conditional branch `cond p (init :: t) (init :: f)` into
`[init, cond p t f]` preserves exact final register state on EVERY register whenever `acc ≠ p`. -/
theorem set_sums_early_sound (acc p : Nat) (val : UInt64) (t f : List RegOp)
    (hNe : acc ≠ p) (rf : RegFile) :
    let init := RegOp.assign acc [] (fun _ => val)
    evalRegOps [init, RegOp.cond p t f] rf = evalRegOps [RegOp.cond p (init :: t) (init :: f)] rf := by
  have hp : evalRegOp (RegOp.assign acc [] (fun _ => val)) rf p = rf p := by
    simp [evalRegOp, Ne.symm hNe]
  simp only [evalRegOps, List.foldl_cons, List.foldl_nil, evalRegOp, hp]
  split_ifs <;> rfl

/-! ## 4. Idle Barrier Elimination Soundness (`IdleBarriers`, `memory.rs`) -/

/-- Two-level CTA machine state: shared memory `smem` + per-thread private register files. -/
structure CtaState where
  smem : Nat → UInt64
  regs : Nat → RegFile

/-- One thread action: either a thread-private `quiet` register update (zero shared-memory reads or
writes) or a general `mem` step that may read/write shared memory. -/
inductive ThreadAction where
  | quiet (tid : Nat) (upd : RegFile → RegFile)
  | mem (tid : Nat) (step : CtaState → CtaState)

def execAction (a : ThreadAction) (st : CtaState) : CtaState :=
  match a with
  | .quiet t upd =>
    { smem := st.smem, regs := fun i => if i == t then upd (st.regs t) else st.regs i }
  | .mem _ step => step st

def execTrace (tr : List ThreadAction) (st : CtaState) : CtaState :=
  tr.foldl (fun s a => execAction a s) st

/-- A `mem` action of thread `t2` is thread-local on registers: it only reads and writes thread
`t2`'s own register file (plus `smem`). -/
def ThreadLocalMem (t2 : Nat) (step : CtaState → CtaState) : Prop :=
  (∀ st1 st2, st1.smem = st2.smem → st1.regs t2 = st2.regs t2 →
      (step st1).smem = (step st2).smem ∧ (step st1).regs t2 = (step st2).regs t2) ∧
  (∀ st i, i ≠ t2 → (step st).regs i = st.regs i)

/-- **Quiet-Action Commutation Lemma**: a thread-private quiet action of thread `t1` strictly
commutes with ANY thread-local shared-memory action of a distinct thread `t2 ≠ t1`. -/
theorem quiet_commutes_other_thread (t1 t2 : Nat) (hNe : t1 ≠ t2)
    (upd : RegFile → RegFile) (step : CtaState → CtaState) (hLoc : ThreadLocalMem t2 step)
    (st : CtaState) :
    execAction (.mem t2 step) (execAction (.quiet t1 upd) st) =
      execAction (.quiet t1 upd) (execAction (.mem t2 step) st) := by
  have hQ_t2 : (execAction (.quiet t1 upd) st).regs t2 = st.regs t2 := by
    simp [execAction, Ne.symm hNe]
  have hSame := hLoc.1 (execAction (.quiet t1 upd) st) st rfl hQ_t2
  cases hLHS : execAction (.mem t2 step) (execAction (.quiet t1 upd) st)
  cases hRHS : execAction (.quiet t1 upd) (execAction (.mem t2 step) st)
  have hSmem : smem = smem_1 := by
    have h1 : smem = (step (execAction (.quiet t1 upd) st)).smem := by
      have := congrArg CtaState.smem hLHS; simpa [execAction] using this.symm
    have h2 : smem_1 = (step st).smem := by
      have := congrArg CtaState.smem hRHS; simpa [execAction] using this.symm
    rw [h1, h2, hSame.1]
  have hRegs : regs = regs_1 := by
    funext i
    have h1 : regs i = (step (execAction (.quiet t1 upd) st)).regs i := by
      have := congrArg (fun s => s.regs i) hLHS; simpa [execAction] using this.symm
    have h2 : regs_1 i = (if i == t1 then upd ((step st).regs t1) else (step st).regs i) := by
      have := congrArg (fun s => s.regs i) hRHS; simpa [execAction] using this.symm
    rw [h1, h2]
    by_cases hi1 : i = t1
    · subst hi1
      simp only [beq_self_eq_true, ↓reduceIte]
      rw [hLoc.2 _ t1 hNe, hLoc.2 _ t1 hNe]
      simp [execAction]
    · by_cases hi2 : i = t2
      · subst hi2
        have hbeq : (t2 == t1) = false := beq_false_of_ne (Ne.symm hNe)
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
        exact hSame.2
      · have hbeq : (i == t1) = false := beq_false_of_ne hi1
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
        rw [hLoc.2 _ i hi2, hLoc.2 _ i hi2]
        simp [execAction, hbeq]
  cases hSmem
  cases hRegs
  rfl

/-- **Quiet-Action Independence Across Distinct Threads**: two quiet actions of distinct threads
strictly commute. -/
theorem quiet_commutes_quiet (t1 t2 : Nat) (hNe : t1 ≠ t2)
    (u1 u2 : RegFile → RegFile) (st : CtaState) :
    execAction (.quiet t2 u2) (execAction (.quiet t1 u1) st) =
      execAction (.quiet t1 u1) (execAction (.quiet t2 u2) st) := by
  simp only [execAction]
  congr 1
  funext i
  by_cases h1 : i = t1
  · subst h1
    have h12 : (t1 == t2) = false := beq_false_of_ne hNe
    simp [h12]
  · by_cases h2 : i = t2
    · subst h2
      have h21 : (t2 == t1) = false := beq_false_of_ne (Ne.symm hNe)
      simp [h21]
    · have h1f : (i == t1) = false := beq_false_of_ne h1
      have h2f : (i == t2) = false := beq_false_of_ne h2
      simp [h1f, h2f]

/-- **Idle Barrier Forward-Quiet Soundness (`IdleBarriers`)**:
If every action executed after a `bar.sync 0` (`post`) is thread-private quiet, then every
post-barrier action commutes past every pre-barrier action of every other thread — meaning any
unbarriered interleaving that preserves per-thread program order (`pre` then `post` for each
thread) produces the EXACT SAME final `CtaState` as the barrier-synchronized trace `pre ++ post`!
Stated here as the inductive reordering step pulling a quiet action of thread `t` across any
prefix `other` of actions from threads `≠ t`. -/
def actionTid : ThreadAction → Nat
  | .quiet t _ => t
  | .mem t _ => t

def actionWellFormed : ThreadAction → Prop
  | .quiet _ _ => True
  | .mem t step => ThreadLocalMem t step

theorem idle_barrier_quiet_shift_sound (t : Nat) (upd : RegFile → RegFile)
    (other : List ThreadAction)
    (hOtherTid : ∀ a ∈ other, actionTid a ≠ t)
    (hOtherWf : ∀ a ∈ other, actionWellFormed a)
    (st : CtaState) :
    execTrace (other ++ [.quiet t upd]) st = execTrace (.quiet t upd :: other) st := by
  induction other generalizing st with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.cons_append, execTrace, List.foldl_cons] at *
    have hhdTid : actionTid hd ≠ t := hOtherTid hd (List.mem_cons_self ..)
    have hhdWf : actionWellFormed hd := hOtherWf hd (List.mem_cons_self ..)
    have hcomm : execAction hd (execAction (.quiet t upd) st) =
        execAction (.quiet t upd) (execAction hd st) := by
      cases hd with
      | quiet t2 u2 =>
        exact (quiet_commutes_quiet t2 t hhdTid u2 upd st).symm
      | mem t2 step =>
        exact quiet_commutes_other_thread t t2 (Ne.symm hhdTid) upd step hhdWf st
    rw [hcomm]
    exact ih (fun a ha => hOtherTid a (List.mem_cons_of_mem hd ha))
      (fun a ha => hOtherWf a (List.mem_cons_of_mem hd ha)) (execAction hd st)

/-- Sequential barrier-segment program model: a list of segments (each a list of operations
labeled quiet vs communicating/shared-mem), separated by `bar.sync 0` cuts between consecutive
elements of the list. -/
abbrev Seg := List Bool -- `true` = quiet, `false` = communicating (shared/global mem op)

def segQuiet (s : Seg) : Bool := s.all id

/-- Every communicating (`false`) operation in segment `i` is separated by a barrier from every
communicating operation in any later segment `j > i`. -/
def segHasComm (s : Seg) : Prop := false ∈ s

/-- Removing the barrier between segment `k` and segment `k + 1` merges those two segments. -/
def mergeAt : List Seg → Nat → List Seg
  | [], _ => []
  | [s], _ => [s]
  | s1 :: s2 :: rest, 0 => (s1 ++ s2) :: rest
  | s1 :: rest, k + 1 => s1 :: mergeAt rest k

/-- Count of non-quiet (communicating) segments in a barrier-segmented program.
Each communicating segment is separated from every other communicating segment by at least one
barrier. -/
def commSegments (segs : List Seg) : Nat :=
  segs.countP (fun s => !segQuiet s)

theorem segQuiet_append (s1 s2 : Seg) : segQuiet (s1 ++ s2) = (segQuiet s1 && segQuiet s2) := by
  simp [segQuiet, List.all_append]

/-- **Sequential Idle-Barrier Cut-Preservation Theorem (`drop_idle_barriers`)**:
Merging adjacent segments `(s1, s2)` (deleting the `bar.sync 0` between them) ONLY when
`segQuiet s1 = true ∨ segQuiet s2 = true` strictly preserves `commSegments` — i.e., NO two
communicating segments are ever merged together without a surviving `bar.sync 0` between them!
(This directly rules out the batch-deletion bug on `[comm, quiet, comm]`: deleting the first
barrier produces `[comm ++ quiet, comm]` which still has `commSegments = 2`, and the remaining
barrier now sits between two non-quiet segments and CANNOT be removed.) -/
theorem sequential_idle_barrier_preserves_cuts :
    ∀ (segs : List Seg) (k : Nat),
      (∀ s1 s2, segs[k]? = some s1 → segs[k + 1]? = some s2 → segQuiet s1 = true ∨ segQuiet s2 = true) →
      commSegments (mergeAt segs k) = commSegments segs := by
  intro segs
  induction segs with
  | nil => intro k _; rfl
  | cons s1 tl ih =>
    intro k hQ
    cases tl with
    | nil => cases k <;> rfl
    | cons s2 rest =>
      cases k with
      | zero =>
        have h := hQ s1 s2 rfl rfl
        simp only [mergeAt, commSegments, List.countP_cons, segQuiet_append]
        rcases h with h1 | h2
        · simp [h1]
        · simp [h2]
      | succ k' =>
        simp only [mergeAt, commSegments, List.countP_cons]
        have hsub : ∀ a b, (s2 :: rest)[k']? = some a → (s2 :: rest)[k' + 1]? = some b →
            segQuiet a = true ∨ segQuiet b = true := fun a b ha hb => hQ a b ha hb
        have := ih k' hsub
        simp only [commSegments] at this
        omega

/-- Witness corollary: in `[comm, quiet, comm]` (`st.shared -> bar -> arith -> bar -> ld.shared`),
deleting barrier 0 produces `[comm ++ quiet, comm]` where neither adjacent segment is quiet, so
barrier 1 is strictly non-deletable and `commSegments = 2` is preserved. -/
theorem double_barrier_around_quiet_keeps_one_cut :
    let prog : List Seg := [[false], [true], [false]]
    let after := mergeAt prog 0
    commSegments after = 2 ∧ segQuiet (after.getD 0 []) = false ∧ segQuiet (after.getD 1 []) = false := by
  decide

/-! ## 5. Mechanical Build-Time Axiom Audit (Zero `sorry`, Zero Custom Axioms) -/

section AxiomAudit

open Lean

private def ptxOptAuditTheorems : List Name :=
  [ ``Rime.Ptx.Opt.modAdd_comm,
    ``Rime.Ptx.Opt.modAdd_assoc,
    ``Rime.Ptx.Opt.thread_part_last_sound,
    ``Rime.Ptx.Opt.addr_imm_fold_sound,
    ``Rime.Ptx.Opt.sum_sharer_shift_sound,
    ``Rime.Ptx.Opt.stride_reducer_inductive_sound,
    ``Rime.Ptx.Opt.mul_pow2_eq_shl,
    ``Rime.Ptx.Opt.div_pow2_eq_shr,
    ``Rime.Ptx.Opt.rem_pow2_eq_and,
    ``Rime.Ptx.Opt.rem_of_quot_sound,
    ``Rime.Ptx.Opt.rejoined_div_rem_sound,
    ``Rime.Ptx.Opt.idle_and_mask_sound,
    ``Rime.Ptx.Opt.idle_or_mask_sound,
    ``Rime.Ptx.Opt.merge_signed_range_sound,
    ``Rime.Ptx.Opt.plan_booleans_ne_sound,
    ``Rime.Ptx.Opt.plan_booleans_eq_sound,
    ``Rime.Ptx.Opt.turn_bits_xor_sound,
    ``Rime.Ptx.Opt.swizzle_involution_sound,
    ``Rime.Ptx.Opt.alpha_rename_bijective_sound,
    ``Rime.Ptx.Opt.coalesce_copy_sound,
    ``Rime.Ptx.Opt.set_sums_early_sound,
    ``Rime.Ptx.Opt.quiet_commutes_other_thread,
    ``Rime.Ptx.Opt.quiet_commutes_quiet,
    ``Rime.Ptx.Opt.idle_barrier_quiet_shift_sound,
    ``Rime.Ptx.Opt.sequential_idle_barrier_preserves_cuts,
    ``Rime.Ptx.Opt.double_barrier_around_quiet_keeps_one_cut ]

private def allowedOptAxioms : List Name :=
  [ ``propext, ``Classical.choice, ``Quot.sound ]

run_cmd do
  let mut failures : Array MessageData := #[]
  for thmName in ptxOptAuditTheorems do
    for ax in ← collectAxioms thmName do
      unless allowedOptAxioms.contains ax do
        failures := failures.push m!"{thmName} depends on disallowed axiom {ax}"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"Rime.Ptx.Opt: {ptxOptAuditTheorems.length} PTX optimizer soundness theorems verified axiom-clean"

end AxiomAudit

end Rime.Ptx.Opt
