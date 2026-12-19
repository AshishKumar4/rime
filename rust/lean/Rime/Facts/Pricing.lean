import Rime.Facts.Rates
import Rime.Layout

/-!
# The pricing never fails, and never divides by zero (`rime_facts::work`)

Every pricing function returns for every input in its domain: no index past an end, no integer
overflow, no `Vec` past `usize::MAX` elements, every loop ends, and every division is by a divisor
that is not zero (each theorem over a function that divides holds for every lawful division,
`Division.strict`, which fails on a zero divisor, among them). A function that returns
`core::result::Result` returns for every input, `Err` included; where its input is valid it returns
`Ok` (`ChainsFit`).

Rust's `Vec` fails where Aeneas's does not in two ways: a layout past `isize::MAX` bytes (a
capacity-overflow panic) and the allocator failing (an abort). Every chain list the composition of
works multiplies or adds is reserved by `chain_room`, which returns `UnrepresentableChains` rather
than ask for a layout past `isize::MAX` bytes at the target's `size_of::<Chain>()` (`ChainsFit`), and
is filled to at most what it reserved; every other `Vec` the pricing makes is reserved for, and holds
at most, the elements of a slice already in memory, or a fixed handful. That the allocator returns
the memory a valid layout asks for is assumed, not proved.
-/

set_option linter.concreteInstances false

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

-- A `?` is split on its result (`split_try`), not stepped through Aeneas's spec of `branch`.
attribute [-step] core.result.Result.Insts.CoreOpsTry.branch.step_spec

/-! ## The settled `max` and `min`, and a chain's own arithmetic -/

@[step]
theorem larger_spec (a b : F64) : F64.Insts.Rime_factsWorkSettled.larger a b ⦃ _ => True ⦄ := by
  unfold F64.Insts.Rime_factsWorkSettled.larger
  returns

@[step]
theorem smaller_spec (a b : F64) : F64.Insts.Rime_factsWorkSettled.smaller a b ⦃ _ => True ⦄ := by
  unfold F64.Insts.Rime_factsWorkSettled.smaller
  returns

@[step]
theorem copied_spec (c : work.Chain) : work.Chain.copied c ⦃ _ => True ⦄ := by
  unfold work.Chain.copied
  step*

@[step]
theorem nz32_min_spec (a b : NZ32) :
    core.num.nonzero.NonZero.Insts.CoreCmpOrd.min
      U32.Insts.CoreNumNonzeroZeroablePrimitiveNonZeroU32Inner core.cmp.OrdU32 a b ⦃ _ => True ⦄ := by
  unfold core.num.nonzero.NonZero.Insts.CoreCmpOrd.min
  simp only [liftFun2, bind_ok]
  split <;> simp

@[step]
theorem nz32_le_spec (a b : NZ32) :
    core.num.nonzero.NonZero.Insts.CoreCmpPartialOrdNonZero.le
      U32.Insts.CoreNumNonzeroZeroablePrimitiveNonZeroU32Inner core.cmp.PartialOrdU32 a b
      ⦃ _ => True ⦄ := by
  simp [core.num.nonzero.NonZero.Insts.CoreCmpPartialOrdNonZero.le, liftFun2]

@[step]
theorem chain_then_spec (c d : work.Chain) : work.Chain.then c d ⦃ _ => True ⦄ := by
  unfold work.Chain.then
  walk

@[step]
theorem chain_whole_spec (c : work.Chain) : work.Chain.whole c ⦃ _ => True ⦄ := by
  unfold work.Chain.whole
  walk

/-- `Chain::validate`: `Ok`, or `InvalidRingStages` for a copied chain of fewer than two stages. -/
@[step]
theorem chain_validate_spec (c : work.Chain) : work.Chain.validate c ⦃ _ => True ⦄ := by
  unfold work.Chain.validate
  walk

@[step]
theorem chain_times_spec (c : work.Chain) (n : F64) : work.Chain.times c n ⦃ _ => True ⦄ := by
  unfold work.Chain.times
  step*

@[step]
theorem outlasts_spec (c d : work.Chain) : work.Chain.outlasts c d ⦃ _ => True ⦄ := by
  unfold work.Chain.outlasts
  walk

/-! ## Chain lists -/

@[step]
theorem outlasted_loop_spec (kept : Slice work.Chain) (chain : work.Chain) (found : Bool)
    (i : Std.Usize) : work.outlasted_loop kept chain found i ⦃ _ => True ⦄ := by
  unfold work.outlasted_loop
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => kept.length - s.2.val) (fun _ => True)
  · rintro ⟨found, i⟩ -
    unfold work.outlasted_loop.body
    step*
  · trivial

@[step]
theorem truncate_spec {T : Type} (A : Type) (v : alloc.vec.Vec T) (n : Std.Usize) :
    alloc.vec.Vec.truncate A v n ⦃ r => r.length ≤ v.length ⦄ := by
  simp only [alloc.vec.Vec.truncate, WP.spec_ok, alloc.vec.Vec.length, alloc.vec.Vec.from_val,
    List.length_take]
  omega

@[step]
theorem without_outlasted_loop_spec (kept : alloc.vec.Vec work.Chain) (chain : work.Chain)
    (held i : Std.Usize) (h : held.val ≤ i.val) (hi : i.val ≤ kept.length) :
    work.without_outlasted_loop kept chain held i
      ⦃ r => r.1.length = kept.length ∧ r.2.val ≤ kept.length ⦄ := by
  unfold work.without_outlasted_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize × Std.Usize) => kept.length - s.2.2.val)
    (fun s => s.1.length = kept.length ∧ s.2.1.val ≤ s.2.2.val ∧ s.2.2.val ≤ kept.length)
  · rintro ⟨kept', held', i'⟩ ⟨hl, hh, hi'⟩
    simp only at hl hh hi'
    unfold work.without_outlasted_loop.body
    step*
    split
    · step*
    · step*
      obtain ⟨y, back⟩ := x
      simp only at x_post1
      subst x_post1
      step*
  · exact ⟨rfl, h, hi⟩

/-- `without_outlasted(kept, chain)` keeps at most `kept`'s chains. -/
@[step]
theorem without_outlasted_spec (kept : alloc.vec.Vec work.Chain) (chain : work.Chain) :
    work.without_outlasted kept chain ⦃ r => r.length ≤ kept.length ⦄ := by
  unfold work.without_outlasted
  step*

/-- `kept_chains(chains)` keeps at most `chains`'s chains. -/
@[step]
theorem kept_chains_spec (chains : Slice work.Chain) :
    work.kept_chains chains ⦃ r => r.length ≤ chains.length ⦄ := by
  unfold work.kept_chains work.kept_chains_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => chains.length - s.2.val)
    (fun s => s.1.length ≤ s.2.val ∧ s.2.val ≤ chains.length)
  · rintro ⟨kept, c⟩ ⟨hk, hc⟩
    simp only at hk hc
    unfold work.kept_chains_loop.body
    step*
    split
    · step*
    · step*
      simp only [alloc.vec.Vec.length, kept1_post, List.length_append, List.length_singleton] at *
      scalar_tac
  · simp; rfl

@[simp]
theorem with_capacity_length {T : Type} (n : Std.Usize) :
    (alloc.vec.Vec.with_capacity T n).length = 0 := rfl

@[simp]
theorem deref_length {T : Type} (v : alloc.vec.Vec T) : v.deref.length = v.length := by
  simp [alloc.vec.Vec.deref, alloc.vec.Vec.length]

/-- Appending a slice of chains, where both fit a `Vec`. -/
@[step]
theorem extend_chains_spec (v : alloc.vec.Vec work.Chain) (s : Slice work.Chain)
    (h : v.length + s.length ≤ Usize.max) :
    alloc.vec.Vec.extend_from_slice work.Chain.Insts.CoreCloneClone v s
      ⦃ r => r.length = v.length + s.length ⦄ := by
  unfold alloc.vec.Vec.extend_from_slice
  simp only [h, ↓reduceDIte]
  step*
  intro x _
  rfl

/-- `n` chains fit one allocation: a `usize` count of them whose bytes, at the target's
`size_of::<Chain>()`, are at most `isize::MAX` (`Layout::array`'s bound, past which `Vec` panics). -/
def ChainsFit (n : ℕ) : Prop :=
  n ≤ Usize.max ∧ ((n * (core.mem.size_of.read work.Chain).val : ℕ) : ℤ) ≤ Isize.max

theorem chainsFit_mono {n m : ℕ} (h : n ≤ m) (hm : ChainsFit m) : ChainsFit n := by
  obtain ⟨h1, h2⟩ := hm
  refine ⟨by omega, le_trans ?_ h2⟩
  exact_mod_cast Nat.mul_le_mul_right _ h

/-- `chain_room(count)`: room for `count` chains (empty, reserved for them) exactly where they fit
one allocation, and `UnrepresentableChains` where they do not or `count` is no `usize`: never
`Vec`'s capacity-overflow panic. -/
@[step]
theorem chain_room_spec (count : Option Std.Usize) :
    work.chain_room count ⦃ r =>
      OkThen (fun v => v.length = 0 ∧ ∃ n, count = some n ∧ ChainsFit n.val) r ∧
      ∀ n, count = some n → ChainsFit n.val → ∃ v, r = .Ok v ⦄ := by
  unfold work.chain_room
  rcases count with _ | n
  · simp
  simp only [core.mem.size_of, lift, bind_ok]
  have hm := Usize.checked_mul_bv_spec n (core.mem.size_of.read work.Chain)
  have hmax := isize_max_hcast
  have hle := isize_max_le_usize_max
  have hn : n.val ≤ Usize.max := by scalar_tac
  split at hm
  · rename_i bytes heq
    simp only [heq]
    obtain ⟨-, hb, -⟩ := hm
    by_cases hc : bytes ≤ IScalar.hcast .Usize core.num.Isize.MAX
    · have hc' : bytes.val ≤ (IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val := hc
      simp only [hc, ↓reduceIte, WP.spec_ok]
      refine ⟨⟨by simp [alloc.vec.Vec.with_capacity], n, rfl, hn, ?_⟩, fun _ _ _ => ⟨_, rfl⟩⟩
      rw [← hb, ← hmax]
      exact_mod_cast hc'
    · simp only [hc, ↓reduceIte, WP.spec_ok, okThen_err, true_and]
      rintro _ ⟨⟩ ⟨-, hfit⟩
      apply absurd _ hc
      show bytes.val ≤ (IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val
      have : ((bytes.val : ℕ) : ℤ) ≤ ((IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val : ℤ) := by
        rw [hb, hmax]
        exact hfit
      exact_mod_cast this
  · rename_i heq
    simp only [heq, WP.spec_ok, okThen_err, true_and]
    rintro _ ⟨⟩ ⟨-, hfit⟩
    generalize n.val * (core.mem.size_of.read work.Chain).val = p at hm hfit
    omega

@[step]
theorem chain_to_vec_spec (s : Slice work.Chain) :
    alloc.slice.Slice.to_vec work.Chain.Insts.CoreCloneClone s ⦃ v => v.length = s.length ⦄ := by
  apply WP.spec_mono (alloc.slice.Slice.to_vec_spec _ s (fun _ _ => rfl))
  intro v hv
  rw [hv]
  simp [alloc.vec.Vec.length, alloc.vec.Vec.val]

/-- `parallel_chains(left, right)`: at most both lists' chains, and `Ok` where they fit one
allocation; the list `chain_room` reserves for them is filled with exactly them. -/
@[step]
theorem parallel_chains_spec (left right : Slice work.Chain) :
    work.parallel_chains left right ⦃ r =>
      OkThen (fun v => v.length ≤ left.length + right.length) r ∧
      (ChainsFit (left.length + right.length) → ∃ v, r = .Ok v) ⦄ := by
  unfold work.parallel_chains
  step
  split
  · step with chain_to_vec_spec as ⟨v, hv⟩
    simp only [okThen_ok, hv]
    exact ⟨by omega, fun _ => ⟨_, rfl⟩⟩
  step
  split
  · step with chain_to_vec_spec as ⟨v, hv⟩
    simp only [okThen_ok, hv]
    exact ⟨by omega, fun _ => ⟨_, rfl⟩⟩
  have hs := Usize.checked_add_bv_spec (Slice.len left) (Slice.len right)
  simp only [lift, bind_ok]
  step with chain_room_spec as ⟨r, hr, hfits⟩
  split_try
  · obtain ⟨hv, n, hn, -⟩ := hr
    rw [hn] at hs
    simp only [Slice.len_val] at hs
    have h1 : val.length + left.length ≤ Usize.max := by omega
    step with extend_chains_spec as ⟨v1, hv1⟩
    have h2 : v1.length + right.length ≤ Usize.max := by omega
    step with extend_chains_spec as ⟨v2, hv2⟩
    step with kept_chains_spec as ⟨v3, hv3⟩
    simp only [okThen_ok, deref_length] at hv3 ⊢
    exact ⟨by omega, fun _ => ⟨_, rfl⟩⟩
  · refine ⟨trivial, fun hfit => ?_⟩
    split at hs
    · rename_i n hn
      have := hfits n hn (by
        have : n.val = left.length + right.length := by scalar_tac
        rw [this]; exact hfit)
      simp at this
    · exact absurd hfit.1 (by scalar_tac)

/-- The inner loop of `followed_chains`: `then`'s chains after `first`'s `i`th, appended. -/
@[step]
theorem followed_chains_inner_spec (first then_ : Slice work.Chain)
    (product : alloc.vec.Vec work.Chain) (i j : Std.Usize)
    (hi : i.val < first.length) (hj : j.val ≤ then_.length)
    (hp : product.length = i.val * then_.length + j.val)
    (h : first.length * then_.length ≤ Usize.max) :
    work.followed_chains_loop0_loop0 first then_ product i j
      ⦃ r => r.length = (i.val + 1) * then_.length ⦄ := by
  have hfull : (i.val + 1) * then_.length ≤ first.length * then_.length :=
    Nat.mul_le_mul_right _ (by omega)
  unfold work.followed_chains_loop0_loop0
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => then_.length - s.2.val)
    (fun s => s.1.length = i.val * then_.length + s.2.val ∧ s.2.val ≤ then_.length)
  · rintro ⟨product', j'⟩ ⟨hp', hj'⟩
    simp only at hp' hj'
    unfold work.followed_chains_loop0_loop0.body
    step*
    simp only [alloc.vec.Vec.length, product1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · exact ⟨hp, hj⟩

/-- The outer loop of `followed_chains`: every pair of `first`'s and `then`'s chains, in order. -/
@[step]
theorem followed_chains_outer_spec (first then_ : Slice work.Chain)
    (product : alloc.vec.Vec work.Chain) (i : Std.Usize)
    (hi : i.val ≤ first.length) (hp : product.length = i.val * then_.length)
    (h : first.length * then_.length ≤ Usize.max) :
    work.followed_chains_loop0 first then_ product i
      ⦃ r => r.length = first.length * then_.length ⦄ := by
  unfold work.followed_chains_loop0
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => first.length - s.2.val)
    (fun s => s.1.length = s.2.val * then_.length ∧ s.2.val ≤ first.length)
  · rintro ⟨product', i'⟩ ⟨hp', hi'⟩
    simp only at hp' hi'
    unfold work.followed_chains_loop0.body
    step*
  · exact ⟨hp, hi⟩

/-- `followed_chains(first, then)`: every chain of `first` followed by every one of `then`, kept;
`Ok` where every pair fits one allocation, the list `chain_room` reserves holding exactly them. -/
@[step]
theorem followed_chains_spec (first then_ : Slice work.Chain) :
    work.followed_chains first then_ ⦃ r =>
      OkThen (fun v => v.length ≤ first.length * then_.length + first.length + then_.length) r ∧
      (ChainsFit (first.length * then_.length) → ∃ v, r = .Ok v) ⦄ := by
  unfold work.followed_chains
  step
  split
  · step with chain_to_vec_spec as ⟨v, hv⟩
    simp only [okThen_ok, hv]
    exact ⟨by omega, fun _ => ⟨_, rfl⟩⟩
  step
  split
  · step with chain_to_vec_spec as ⟨v, hv⟩
    simp only [okThen_ok, hv]
    exact ⟨by omega, fun _ => ⟨_, rfl⟩⟩
  have hs := Usize.checked_mul_bv_spec (Slice.len first) (Slice.len then_)
  simp only [lift, bind_ok]
  step with chain_room_spec as ⟨r, hr, hfits⟩
  split_try
  · obtain ⟨hv, n, hn, -⟩ := hr
    rw [hn] at hs
    simp only [Slice.len_val] at hs
    have h0 : (0#usize : Std.Usize).val ≤ first.length := by simp
    have h1 : val.length = (0#usize : Std.Usize).val * then_.length := by simp [hv]
    have h2 : first.length * then_.length ≤ Usize.max := hs.1
    step with followed_chains_outer_spec as ⟨p, hp⟩
    step with kept_chains_spec as ⟨v3, hv3⟩
    simp only [okThen_ok, deref_length] at hv3 ⊢
    exact ⟨by omega, fun _ => ⟨_, rfl⟩⟩
  · refine ⟨trivial, fun hfit => ?_⟩
    split at hs
    · rename_i n hn
      have := hfits n hn (by
        have : n.val = first.length * then_.length := by scalar_tac
        rw [this]; exact hfit)
      simp at this
    · exact absurd hfit.1 (by scalar_tac)

/-! ## Buffer reads -/

@[step]
theorem read_at_spec (reads : Slice F64) (i : Std.Usize) : work.read_at reads i ⦃ _ => True ⦄ := by
  unfold work.read_at
  step*

@[step]
theorem by_buffer_add_loop_spec (left right : Slice F64) (len : Std.Usize)
    (out : alloc.vec.Vec F64) (i : Std.Usize) (hi : i.val ≤ len.val) (ho : out.length = i.val) :
    work.by_buffer_add_loop left right len out i ⦃ r => r.length = len.val ⦄ := by
  unfold work.by_buffer_add_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => len.val - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ len.val)
  · rintro ⟨out', i'⟩ ⟨ho', hi'⟩
    simp only at ho' hi'
    unfold work.by_buffer_add_loop.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · exact ⟨ho, hi⟩

@[step]
theorem by_buffer_add_spec (left right : Slice F64) :
    work.by_buffer_add left right ⦃ r => r.length = max left.length right.length ⦄ := by
  have hclone : ∀ (l : Slice F64), ∀ x ∈ l.val, core.clone.CloneF64.clone x = ok x :=
    fun _ _ _ => rfl
  unfold work.by_buffer_add
  step*
  · have hl : left.length = 0 := Eq.mp b_post ‹b = true›
    rw [right_post] at *; simp_all [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · have hr : right.length = 0 := Eq.mp b1_post ‹b1 = true›
    rw [left_post] at *; simp_all [alloc.vec.Vec.length, alloc.vec.Vec.val]
  · simp

@[step]
theorem exceeding_spec (best read : F64) : work.exceeding best read ⦃ _ => True ⦄ := by
  unfold work.exceeding
  returns

@[step]
theorem read_maximum_loop_spec (works : Slice work.Work) (i : Std.Usize) (best : F64)
    (w : Std.Usize) : work.read_maximum_loop works i best w ⦃ _ => True ⦄ := by
  unfold work.read_maximum_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => works.length - s.2.val) (fun _ => True)
  · rintro ⟨best', w'⟩ -
    unfold work.read_maximum_loop.body
    step*
  · trivial

@[step]
theorem read_maximum_spec (works : Slice work.Work) (i : Std.Usize) (h : 0 < works.length) :
    work.read_maximum works i ⦃ _ => True ⦄ := by
  unfold work.read_maximum
  step*

@[step]
theorem read_maxima_loop0_spec (works : Slice work.Work) (len w : Std.Usize)
    (h : 0 < len.val → 0 < w.val) (hw : w.val ≤ works.length) :
    work.read_maxima_loop0 works len w ⦃ r => 0 < r.val → 0 < works.length ⦄ := by
  unfold work.read_maxima_loop0
  apply loop.spec_decr_nat (fun (s : Std.Usize × Std.Usize) => works.length - s.2.val)
    (fun s => (0 < s.1.val → 0 < s.2.val) ∧ s.2.val ≤ works.length)
  · rintro ⟨len', w'⟩ ⟨h', hw'⟩
    simp only at h' hw'
    unfold work.read_maxima_loop0.body
    step*
    refine ⟨fun _ => by scalar_tac, by scalar_tac, by scalar_tac⟩
  · exact ⟨h, hw⟩

@[step]
theorem read_maxima_loop1_spec (works : Slice work.Work) (len : Std.Usize)
    (out : alloc.vec.Vec F64) (i : Std.Usize) (hl : 0 < len.val → 0 < works.length)
    (hi : i.val ≤ len.val) (ho : out.length = i.val) :
    work.read_maxima_loop1 works len out i ⦃ r => r.length = len.val ⦄ := by
  unfold work.read_maxima_loop1
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => len.val - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ len.val)
  · rintro ⟨out', i'⟩ ⟨ho', hi'⟩
    simp only at ho' hi'
    unfold work.read_maxima_loop1.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · exact ⟨ho, hi⟩

@[step]
theorem read_maxima_spec (works : Slice work.Work) : work.read_maxima works ⦃ _ => True ⦄ := by
  unfold work.read_maxima
  step*
  simp

@[step]
theorem repeated_reads_spec (reads : Slice F64) (count : F64) :
    work.repeated_reads reads count ⦃ r => r.length = reads.length ⦄ := by
  unfold work.repeated_reads work.repeated_reads_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => reads.length - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ reads.length)
  · rintro ⟨out, i⟩ ⟨ho, hi⟩
    simp only at ho hi
    unfold work.repeated_reads_loop.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · simp

@[step]
theorem repeated_chains_spec (chains : Slice work.Chain) (count : F64) :
    work.repeated_chains chains count ⦃ r => r.length = chains.length ⦄ := by
  unfold work.repeated_chains work.repeated_chains_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec work.Chain × Std.Usize) => chains.length - s.2.val)
    (fun s => s.1.length = s.2.val ∧ s.2.val ≤ chains.length)
  · rintro ⟨out, i⟩ ⟨ho, hi⟩
    simp only at ho hi
    unfold work.repeated_chains_loop.body
    step*
    simp only [alloc.vec.Vec.length, out1_post, List.length_append, List.length_singleton] at *
    scalar_tac
  · simp

/-! ## Works -/

@[step]
theorem clone_chains_spec (v : alloc.vec.Vec work.Chain) :
    alloc.vec.CloneVec.clone work.Chain.Insts.CoreCloneClone v ⦃ r => r.length = v.length ⦄ := by
  unfold alloc.vec.CloneVec.clone
  step*
  · intro x _; rfl
  · rw [← s_post]

@[step]
theorem clone_reads_spec (v : alloc.vec.Vec F64) :
    alloc.vec.CloneVec.clone core.clone.CloneF64 v ⦃ r => r.length = v.length ⦄ := by
  unfold alloc.vec.CloneVec.clone
  step*
  rw [← s_post]

@[step]
theorem work_default_spec : work.Work.Insts.CoreDefaultDefault.default ⦃ _ => True ⦄ := by
  unfold work.Work.Insts.CoreDefaultDefault.default F64.Insts.CoreDefaultDefault.default
    alloc.vec.Vec.Insts.CoreDefaultDefault.default
  returns

@[step]
theorem work_clone_spec (w : work.Work) :
    work.Work.Insts.CoreCloneClone.clone w ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.Insts.CoreCloneClone.clone
  simp only [core.clone.impls.CloneF64.clone, lift, bind_ok]
  step with clone_reads_spec as ⟨v, hv⟩
  step with clone_chains_spec as ⟨v1, hv1⟩
  simpa using hv1

@[step]
theorem joined_spec (a b : work.Work) (chains : alloc.vec.Vec work.Chain) :
    work.Work.joined a b chains ⦃ r => r.chains = chains ⦄ := by
  unfold work.Work.joined
  step*

/-- `Work::add_parallel`: both works' chains, kept; `Ok` where they fit one allocation. -/
@[step]
theorem add_parallel_spec (a b : work.Work) :
    work.Work.add_parallel a b ⦃ r =>
      OkThen (fun w => w.chains.length ≤ a.chains.length + b.chains.length) r ∧
      (ChainsFit (a.chains.length + b.chains.length) → ∃ w, r = .Ok w) ⦄ := by
  unfold work.Work.add_parallel
  step with parallel_chains_spec as ⟨r, hr, hfits⟩
  split_try
  · step with joined_spec as ⟨w, hw⟩
    simp only [okThen_ok, hw]
    simp only [deref_length] at hr
    exact ⟨hr, fun _ => ⟨_, rfl⟩⟩
  · refine ⟨trivial, fun hfit => ?_⟩
    have := hfits (by simpa only [deref_length] using hfit)
    simp at this

/-- `Work::then`: every chain of the first work followed by every one of the other's; `Ok` where
every pair fits one allocation. -/
@[step]
theorem work_then_spec (a b : work.Work) :
    work.Work.then a b ⦃ r => ChainsFit (a.chains.length * b.chains.length) → ∃ w, r = .Ok w ⦄ := by
  unfold work.Work.then
  step with followed_chains_spec as ⟨r, hr, hfits⟩
  split_try
  · step with joined_spec as ⟨w, hw⟩
    exact fun _ => ⟨_, rfl⟩
  · intro hfit
    have := hfits (by simpa only [deref_length] using hfit)
    simp at this

@[step]
theorem work_repeated_spec (w : work.Work) (count : F64) :
    work.Work.repeated w count ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.repeated
  step*
  simpa only [deref_length] using v1_post

@[step]
theorem scalars_spec (w : work.Work) : work.Work.scalars w ⦃ _ => True ⦄ := by
  unfold work.Work.scalars
  simp only [WP.spec_ok]

@[step]
theorem scalar_issued_spec (w : work.ScalarWork) : work.ScalarWork.issued w ⦃ _ => True ⦄ := by
  unfold work.ScalarWork.issued
  simp only [WP.spec_ok]

@[step]
theorem issued_spec (w : work.Work) : work.Work.issued w ⦃ _ => True ⦄ := by
  unfold work.Work.issued
  step*

/-- `Work::scaled_per_program(programs)`: every division is by the programs, a nonzero count. -/
@[step]
theorem scaled_per_program_spec [Division] [LawfulDivision] (w : work.Work) (programs : NZ64) :
    work.Work.scaled_per_program w programs ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.scaled_per_program
  step*

/-- `Work::with_scalar_field(field, value)`: the work with the field set, or `UnknownWorkField`. -/
@[step]
theorem with_scalar_field_spec (w : work.Work) (field : Str) (value : F64) :
    work.Work.with_scalar_field w field value ⦃ _ => True ⦄ := by
  unfold work.Work.with_scalar_field
  walk

/-- The chains of the first `n` works. -/
def chainsUpTo (works : List work.Work) (n : ℕ) : ℕ :=
  ((works.take n).map fun w => w.chains.length).sum

theorem chainsUpTo_succ (l : List work.Work) (n : ℕ) (hn : n < l.length) :
    chainsUpTo l (n + 1) = chainsUpTo l n + l[n].chains.length := by
  simp only [chainsUpTo, List.map_take]
  rw [List.sum_take_succ _ _ (by simpa using hn)]
  simp

theorem chainsUpTo_mono (l : List work.Work) {n m : ℕ} (h : n ≤ m) :
    chainsUpTo l n ≤ chainsUpTo l m := by
  unfold chainsUpTo
  exact ((List.take_sublist_take_left h).map _).sum_le_sum (fun _ _ => Nat.zero_le _)

/-- `Work::widened(other)`: the counts raised, the other's chains beside these; `Ok` where they fit
one allocation. -/
@[step]
theorem widened_spec (a b : work.Work) :
    work.Work.widened a b ⦃ r =>
      OkThen (fun w => w.chains.length ≤ a.chains.length + b.chains.length) r ∧
      (ChainsFit (a.chains.length + b.chains.length) → ∃ w, r = .Ok w) ⦄ := by
  unfold work.Work.widened
  step*
  split_try
  · simp only [okThen_ok]
    simp only [deref_length] at r_post
    exact ⟨r_post, fun _ => ⟨_, rfl⟩⟩
  · refine ⟨trivial, fun hfit => ?_⟩
    have := r_post1 (by simpa only [deref_length] using hfit)
    simp at this

/-- `most_works`'s loop: every work widened into the kept one; `Ok` where all their chains fit one
allocation. -/
@[step]
theorem most_works_loop_spec (works : Slice work.Work) (acc : work.Work) (most : F64)
    (next : Std.Usize) (hn : next.val ≤ works.length)
    (hv : acc.chains.length ≤ chainsUpTo works.val next.val) :
    work.most_works_loop works acc most next ⦃ r =>
      ChainsFit (chainsUpTo works.val works.length) → ∃ w, r = .Ok w ⦄ := by
  unfold work.most_works_loop
  apply loop.spec_decr_nat (fun (s : work.Work × F64 × Std.Usize) => works.length - s.2.2.val)
    (fun s => s.2.2.val ≤ works.length ∧ s.1.chains.length ≤ chainsUpTo works.val s.2.2.val)
  · rintro ⟨acc', most', next'⟩ ⟨hn', hv'⟩
    simp only at hn' hv'
    unfold work.most_works_loop.body
    step*
    · have hk := chainsUpTo_succ works.val next'.val (by scalar_tac)
      split_try
      · step*
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rw [next1_post]
        rw [w_post] at r_post
        omega
      · intro hfit
        have := r_post1 (by
          apply chainsFit_mono _ hfit
          rw [w_post]
          have := chainsUpTo_mono works.val (show next'.val + 1 ≤ works.length by scalar_tac)
          omega)
        simp at this
  · exact ⟨hn, hv⟩

/-- `most_works(works)`: the most of every count, all the works' chains beside each other; `Ok`
where they fit one allocation. -/
@[step]
theorem most_works_spec (works : Slice work.Work) :
    work.most_works works ⦃ r => ChainsFit (chainsUpTo works.val works.length) → ∃ w, r = .Ok w ⦄ := by
  unfold work.most_works
  step*
  have hne : 0 < works.length := by
    have := ‹¬b = true›; rw [b_post] at this; omega
  have h1 := chainsUpTo_succ works.val 0 hne
  have h0 : chainsUpTo works.val 0 = 0 := by simp [chainsUpTo]
  have hone : ((1#usize : Std.Usize) : ℕ) = 1 := by simp
  rw [hone, v_post, first_post, h1, h0]
  simp

/-- `multiplied(field, flops)`: a work of `flops` in `field`, or `UnknownWorkField`; its halving is
by the literal `2.0`. -/
@[step]
theorem multiplied_spec [Division] [LawfulDivision] (field : Str) (flops : F64) :
    work.multiplied field flops ⦃ _ => True ⦄ := by
  unfold work.multiplied
  walk

theorem i64_product_i128 (a b : Std.I64) :
    I128.min ≤ a.val * b.val ∧ a.val * b.val ≤ I128.max := by
  have ha := i64_bounds a
  have hb := i64_bounds b
  have : -2 ^ 127 ≤ a.val * b.val ∧ a.val * b.val < 2 ^ 127 := by constructor <;> nlinarith
  scalar_tac

/-- `depth / 256 * 192`, and what it leaves of `depth`, stay in `i64`'s range: the truncating
quotient has the dividend's sign and at most a 256th of its magnitude. -/
theorem wide_share_bounds (d : ℤ) (hd : -2 ^ 63 ≤ d ∧ d < 2 ^ 63) :
    -2 ^ 63 ≤ Int.tdiv d 256 * 192 ∧ Int.tdiv d 256 * 192 < 2 ^ 63 ∧
      -2 ^ 63 ≤ d - Int.tdiv d 256 * 192 ∧ d - Int.tdiv d 256 * 192 < 2 ^ 63 := by
  have hdm := Int.mul_tdiv_add_tmod d 256
  obtain ⟨hnn, hnp⟩ := tmod_bounds d 256 (by norm_num)
  generalize Int.tdiv d 256 = q at *
  generalize Int.tmod d 256 = r at *
  by_cases h : 0 ≤ d
  · have := hnn h
    omega
  · have := hnp (by omega)
    omega

/-- `nvfp4_product(rows_columns, depth, wide)`: for every count, its products exact in `i128`. -/
@[step]
theorem nvfp4_product_spec (rows_columns depth : Std.I64) (wide : Bool) :
    work.nvfp4_product rows_columns depth wide ⦃ _ => True ⦄ := by
  unfold work.nvfp4_product
  have hd := i64_bounds depth
  have hr := i64_bounds rows_columns
  have hw := wide_share_bounds depth.val hd
  cases wide <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> walk
  all_goals first
    | exact (i64_product_i128 _ _).1
    | exact (i64_product_i128 _ _).2
    | (subst_vars
       simp only [i64_cast_i128]
       first
         | exact (i64_product_i128 _ _).1
         | exact (i64_product_i128 _ _).2)

/-! ## Seconds on each unit -/

@[step]
theorem unit_sum_spec (u : work.UnitSeconds) : work.UnitSeconds.sum u ⦃ _ => True ⦄ := by
  unfold work.UnitSeconds.sum
  walk

@[step]
theorem max_unit_spec (u : work.UnitSeconds) : work.UnitSeconds.max_unit u ⦃ _ => True ⦄ := by
  unfold work.UnitSeconds.max_unit core.f64.F64.NEG_INFINITY
  walk

@[step]
theorem as_array_spec (u : work.UnitSeconds) : work.UnitSeconds.as_array u ⦃ _ => True ⦄ := by
  unfold work.UnitSeconds.as_array
  walk

/-- `unit_items(work, quad, unpriced, rates)`: every rate of the table one of the rates' own
(`RatesOk`), or none. -/
@[step]
theorem unit_items_spec (w : work.ScalarWork) (q u : F64) (r : work.Rates) (h : RatesOk r) :
    work.unit_items w q u r ⦃ items => ∀ p ∈ items.val, OptRateOk p.2 ⦄ := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18, h19,
    h20⟩ := h
  unfold work.unit_items
  step*
  simp_all [Array.make]

/-- `priced(items, from, to)`'s loop: each priced amount divided by its rate, which is not zero. -/
@[step]
theorem priced_loop_spec [Division] [LawfulDivision]
    (items : Std.Array (F64 × Option work.ratio.Rate) 22#usize) (upto : Std.Usize) (sum : F64)
    (i : Std.Usize) (hto : upto.val ≤ 22) (hr : ∀ p ∈ items.val, OptRateOk p.2) :
    work.priced_loop items upto sum i ⦃ _ => True ⦄ := by
  unfold work.priced_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => upto.val - s.2.val) (fun _ => True)
  · rintro ⟨sum', i'⟩ -
    unfold work.priced_loop.body
    split
    · rename_i hlt
      step*
      have hp : OptRateOk p.2 := hr p (by rw [p_post]; exact List.getElem_mem _)
      obtain ⟨amount, rate⟩ := p
      simp at hp ⊢
      split
      · step*
      · rename_i ps
        have hps : RateOk ps := hp ps rfl
        split <;> step*
  · trivial

/-- `seconds_of(items)`: each unit's seconds over the table, every division by a rate. -/
@[step]
theorem seconds_of_spec [Division] [LawfulDivision]
    (items : Std.Array (F64 × Option work.ratio.Rate) 22#usize)
    (hr : ∀ p ∈ items.val, OptRateOk p.2) : work.seconds_of items ⦃ _ => True ⦄ := by
  unfold work.seconds_of
  step*

/-- `units_seconds_scalars(work, rates)`: each unit's seconds, for every scalar work and every
rates' rates. -/
@[step]
theorem units_seconds_scalars_spec [Division] [LawfulDivision] (w : work.ScalarWork)
    (r : work.Rates) (h : RatesOk r) : work.units_seconds_scalars w r ⦃ _ => True ⦄ := by
  unfold work.units_seconds_scalars
  step*

/-- `units`' loop: one unpriced amount pushed for each item from `i` on, where they fit a `Vec`. -/
@[step]
theorem units_loop_spec (items : Std.Array (F64 × Option work.ratio.Rate) 22#usize)
    (out : alloc.vec.Vec F64) (i : Std.Usize) (hi : i.val ≤ 22)
    (h : out.length + (22 - i.val) ≤ Usize.max) :
    work.units_loop items out i ⦃ r => r.length = out.length + (22 - i.val) ⦄ := by
  unfold work.units_loop
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec F64 × Std.Usize) => 22 - s.2.val)
    (fun s => s.2.val ≤ 22 ∧ s.1.length + (22 - s.2.val) = out.length + (22 - i.val))
  · rintro ⟨out', i'⟩ ⟨hi', ho'⟩
    simp only at hi' ho'
    unfold work.units_loop.body
    have hs : (Slice.len (Array.to_slice items)).val = 22 := by simp
    step*
    obtain ⟨amount, rate⟩ := p
    simp
    split <;> step* <;>
      (simp_all only [alloc.vec.Vec.length, List.length_append, List.length_singleton]
       scalar_tac)
  · exact ⟨hi, rfl⟩

/-- `units(work, rates)`: each unit's seconds and the 22 amounts no rate prices, for every work and
every rates' rates. -/
@[step]
theorem units_spec [Division] [LawfulDivision] (w : work.Work) (r : work.Rates) (h : RatesOk r) :
    work.units w r ⦃ x => x.2.length = 22 ⦄ := by
  unfold work.units
  step*
  case h => simp only [with_capacity_length]; scalar_tac
  simp_all only [Array.to_slice, Slice.len, alloc.vec.Vec.length, with_capacity_length]

/-- `latency_bound(work, rates, target, held)`: its divisions are by the issue rate, a rate, by
`held`, which `Divisor::new` admits, and by the literal `32.0`. -/
@[step]
theorem latency_bound_spec [Division] [LawfulDivision] (w : work.Work) (r : work.Rates)
    (t : catalog.TargetSpec) (held : F64) (h : RatesOk r) :
    work.latency_bound w r t held ⦃ _ => True ⦄ := by
  unfold work.latency_bound
  walk

@[step]
theorem spanned_spec (w : work.Work) (l : Option F64) : work.spanned w l ⦃ _ => True ⦄ := by
  unfold work.spanned
  walk

@[step]
theorem step_latency_spec (t : catalog.TargetSpec) (device : Bool) :
    work.step_latency t device ⦃ _ => True ⦄ := by
  unfold work.step_latency
  walk

@[step]
theorem latencies_of_spec (t : catalog.TargetSpec) : work.Latencies.of t ⦃ _ => True ⦄ := by
  unfold work.Latencies.of
  walk

/-- `Latencies::waited(chain)`: a chain without copies waits its steps; a copied one's ring is
divided by its stages, a nonzero count. -/
@[step]
theorem latencies_waited_spec [Division] [LawfulDivision] (l : work.Latencies) (c : work.Chain) :
    work.Latencies.waited l c ⦃ _ => True ⦄ := by
  unfold work.Latencies.waited
  walk

attribute [step] wave_spec busiest_programs_spec

@[step]
theorem grouped_for_flags_spec (u : work.UnitSeconds) (is_tpu l2 : Bool) :
    work.grouped_for_flags u is_tpu l2 ⦃ _ => True ⦄ := by
  unfold work.grouped_for_flags
  walk

@[step]
theorem grouped_spec (u : work.UnitSeconds) (t : catalog.TargetSpec) :
    work.grouped u t ⦃ _ => True ⦄ := by
  unfold work.grouped
  walk

@[step]
theorem overlapped_spec (u : work.UnitSeconds) (t : catalog.TargetSpec) (waited : F64) :
    work.overlapped u t waited ⦃ _ => True ⦄ := by
  unfold work.overlapped
  walk

@[step]
theorem chained_loop_spec [Division] [LawfulDivision] (w : work.Work) (l : work.Latencies)
    (longest : F64) (i : Std.Usize) : work.chained_loop w l longest i ⦃ _ => True ⦄ := by
  unfold work.chained_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => w.chains.length - s.2.val) (fun _ => True)
  · rintro ⟨longest', i'⟩ -
    unfold work.chained_loop.body
    step*
  · trivial

@[step]
theorem chained_spec [Division] [LawfulDivision] (w : work.Work) (t : catalog.TargetSpec) :
    work.chained w t ⦃ _ => True ⦄ := by
  unfold work.chained
  step*

@[step]
theorem path_spec [Division] [LawfulDivision] (w : work.Work) (t : catalog.TargetSpec) :
    work.path w t ⦃ _ => True ⦄ := by
  unfold work.path
  flow

@[step]
theorem waited_whole_loop_spec (w : work.Work) (copied per_byte longest : F64) (i : Std.Usize) :
    work.waited_whole_loop w copied per_byte longest i ⦃ _ => True ⦄ := by
  unfold work.waited_whole_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => w.chains.length - s.2.val) (fun _ => True)
  · rintro ⟨longest', i'⟩ -
    unfold work.waited_whole_loop.body
    step*
  · trivial

@[step]
theorem waited_whole_spec (w : work.Work) (t : catalog.TargetSpec) :
    work.waited_whole w t ⦃ _ => True ⦄ := by
  unfold work.waited_whole
  flow

/-- `core_computed(work, target)`: a work's tensor and vector seconds on one of a prepared target's
cores. -/
@[step]
theorem core_computed_spec [Division] [LawfulDivision] (w : work.Work) (t : work.PricedTarget)
    (h : PricedOk t) : work.core_computed w t ⦃ _ => True ⦄ := by
  unfold work.core_computed
  flow

/-- `copy_exposed(copied, ran, target)`: the copy's seconds at a core's device rate, a rate, past
what ran. -/
@[step]
theorem copy_exposed_spec [Division] [LawfulDivision] (copied ran : F64) (t : work.PricedTarget)
    (h : PricedOk t) : work.copy_exposed copied ran t ⦃ _ => True ⦄ := by
  unfold work.copy_exposed
  walk

/-- `walked(work, target)`: a work's seconds walked on a multiprocessor of a prepared target. -/
@[step]
theorem walked_spec [Division] [LawfulDivision] (w : work.Work) (t : work.PricedTarget)
    (h : PricedOk t) : work.walked w t ⦃ _ => True ⦄ := by
  unfold work.walked
  flow

/-- `seconds(work, target)`: a work's seconds on a prepared target's device. -/
@[step]
theorem seconds_spec [Division] [LawfulDivision] (w : work.Work) (t : work.PricedTarget)
    (h : PricedOk t) : work.seconds w t ⦃ _ => True ⦄ := by
  unfold work.seconds
  flow

/-- `sharing(programs, resident, target)`, for every count and target. -/
@[step]
theorem sharing_spec (programs resident : Std.I64) (t : catalog.TargetSpec) :
    work.sharing programs resident t ⦃ _ => True ⦄ := by
  unfold work.sharing
  flow

/-- `streamed(bytes, busiest, bandwidth, multiprocessors)`: divided by the bandwidth, a rate. -/
@[step]
theorem streamed_spec [Division] [LawfulDivision] (bytes : F64) (busiest : Std.I64)
    (bandwidth : work.ratio.Rate) (m : NZ32) (h : RateOk bandwidth) :
    work.streamed bytes busiest bandwidth m ⦃ _ => True ⦄ := by
  unfold work.streamed
  flow

/-- `Serial::hidden(tensor, issue)`: divided by its consumers but one, a nonzero count. -/
@[step]
theorem hidden_spec [Division] [LawfulDivision] (s : work.Serial) (tensor issue : F64) :
    work.Serial.hidden s tensor issue ⦃ _ => True ⦄ := by
  unfold work.Serial.hidden
  flow

@[step]
theorem resident_wave_seconds_spec [Division] [LawfulDivision] (w : work.ResidentWave)
    (held : Std.I64) (h : 1 ≤ held.val) (hr : RatesOk w.at) :
    work.ResidentWave.seconds w held ⦃ _ => True ⦄ := by
  unfold work.ResidentWave.seconds
  flow

/-- `streamed_busiest(work, programs, resident, target)`: divided by the device's rate, a rate. -/
@[step]
theorem streamed_busiest_spec [Division] [LawfulDivision] (w : work.Work) (programs resident : Std.I64)
    (t : work.PricedTarget) (h : PricedOk t) :
    work.streamed_busiest w programs resident t ⦃ _ => True ⦄ := by
  unfold work.streamed_busiest
  flow

/-- `launch_seconds(work, programs, target, resident, warps, serial)`: a launch's seconds, for every
work, count, warps and serial schedule, on a prepared target. -/
theorem launch_seconds_spec [Division] [LawfulDivision] (w : work.Work) (programs : Std.I64)
    (t : work.PricedTarget) (resident : Std.I64) (warps : F64) (serial : Option work.Serial)
    (h : PricedOk t) :
    work.launch_seconds w programs t resident warps serial ⦃ _ => True ⦄ := by
  have hc : RatesOk t.core := h.2.2
  unfold work.launch_seconds
  flow
  all_goals scalar_tac

/-! ## Schedules -/

@[step]
theorem fused_pieces_spec [Division] [LawfulDivision] (f : work.FusedSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.FusedSchedule.pieces f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.pieces
  flow

@[step]
theorem fused_spanned_spec (f : work.FusedSchedule) (w : work.Work) :
    work.FusedSchedule.spanned f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.spanned
  flow

@[step]
theorem largest_of_loop_spec (rest : Slice F64) (largest : F64) (i : Std.Usize) :
    work.largest_of_loop rest largest i ⦃ _ => True ⦄ := by
  unfold work.largest_of_loop
  apply loop.spec_decr_nat (fun (s : F64 × Std.Usize) => rest.length - s.2.val) (fun _ => True)
  · rintro ⟨largest', i'⟩ -
    unfold work.largest_of_loop.body
    step*
  · trivial

@[step]
theorem largest_of_spec (first : F64) (rest : Slice F64) :
    work.largest_of first rest ⦃ _ => True ⦄ := by
  unfold work.largest_of
  step*

/-- `FusedSchedule::price(done)`, for every schedule of a prepared target and every work. -/
theorem fused_price_spec [Division] [LawfulDivision] (f : work.FusedSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.FusedSchedule.price f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.price
  step*

theorem fused_tiebreak_spec (f : work.FusedSchedule) (w : work.Work) :
    work.FusedSchedule.tiebreak f w ⦃ _ => True ⦄ := by
  simp [work.FusedSchedule.tiebreak]

theorem fused_unpriced_spec [Division] [LawfulDivision] (f : work.FusedSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.FusedSchedule.unpriced f w ⦃ _ => True ⦄ := by
  unfold work.FusedSchedule.unpriced
  flow
  all_goals scalar_tac

theorem walk_pieces_spec [Division] [LawfulDivision] (f : work.WalkSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.WalkSchedule.pieces f w ⦃ _ => True ⦄ := by
  unfold work.WalkSchedule.pieces
  flow

theorem walk_spanned_spec [Division] [LawfulDivision] (f : work.WalkSchedule) (w : work.Work) :
    work.WalkSchedule.spanned f w ⦃ _ => True ⦄ := by
  unfold work.WalkSchedule.spanned
  flow

/-- `WalkSchedule::price(done)`, for every schedule of a prepared target and every work. -/
theorem walk_price_spec [Division] [LawfulDivision] (f : work.WalkSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.WalkSchedule.price f w ⦃ _ => True ⦄ := by
  unfold work.WalkSchedule.price
  step*

theorem walk_tiebreak_spec [Division] [LawfulDivision] (f : work.WalkSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.WalkSchedule.tiebreak f w ⦃ _ => True ⦄ := by
  unfold work.WalkSchedule.tiebreak
  flow

theorem walk_unpriced_spec [Division] [LawfulDivision] (f : work.WalkSchedule) (w : work.Work)
    (h : PricedOk f.facts) : work.WalkSchedule.unpriced f w ⦃ _ => True ⦄ := by
  unfold work.WalkSchedule.unpriced
  flow

@[step]
theorem cheaper_values_loop_spec (a b : Slice F64) (within : Bool) (i : Std.Usize)
    (h : a.length = b.length) : work.cheaper_values_loop a b within i ⦃ _ => True ⦄ := by
  unfold work.cheaper_values_loop
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => a.length - s.2.val) (fun _ => True)
  · rintro ⟨within', i'⟩ -
    unfold work.cheaper_values_loop.body
    step*
  · trivial

/-- `cheaper_values(form, form_unpriced, than, than_unpriced)`, for every input. -/
theorem cheaper_values_spec (a : F64) (au : Slice F64) (b : F64) (bu : Slice F64) :
    work.cheaper_values a au b bu ⦃ _ => True ⦄ := by
  unfold work.cheaper_values
  step*

/-! ## The operation forms -/

@[step]
theorem mosaic_division_spec : work.mosaic_division ⦃ _ => True ⦄ := by
  unfold work.mosaic_division
  walk

@[step]
theorem ieee_division_spec : work.ieee_division ⦃ _ => True ⦄ := by
  unfold work.ieee_division
  walk

@[step]
theorem polynomial_form_spec (prim : Str) : work.polynomial_form prim ⦃ _ => True ⦄ := by
  unfold work.polynomial_form
  walk

@[step]
theorem kernel_form_spec (kind : work.KernelFormsKind) (prim : Str) :
    work.kernel_form kind prim ⦃ _ => True ⦄ := by
  unfold work.kernel_form
  walk

@[step]
theorem xla_form_spec (prim : Str) : work.xla_form prim ⦃ _ => True ⦄ := by
  unfold work.xla_form
  walk

@[step]
theorem conversion_form_spec (src dst : Str) : work.conversion_form src dst ⦃ _ => True ⦄ := by
  unfold work.conversion_form
  walk

@[step]
theorem software_division_work_spec (cuda : Bool) (kind : work.KernelFormsKind) :
    work.software_division_work cuda kind ⦃ _ => True ⦄ := by
  unfold work.software_division_work
  walk

@[step]
theorem tpu_passes_spec (precision : Str) : work.tpu_passes precision ⦃ _ => True ⦄ := by
  unfold work.tpu_passes
  walk

@[step]
theorem tpu_algorithm_precision_spec (preset : Str) :
    work.tpu_algorithm_precision preset ⦃ _ => True ⦄ := by
  unfold work.tpu_algorithm_precision
  walk

@[step]
theorem mode_work_field_spec (mode : Str) : work.mode_work_field mode ⦃ _ => True ⦄ := by
  unfold work.mode_work_field
  walk

end Rime.Facts
