import Rime.Facts.Rates
import Rime.Layout

/-!
# Zero-division-freedom of pricing work scaling and unit timing (`rime_facts::work`)

Each theorem holds for every lawful division (`Division.strict`, which fails on a zero divisor,
among them), proving that `Work::scaled_per_program` and `units` never divide by zero and produce
well-shaped outputs for every valid `Rates` (`RatesOk`).
-/

set_option linter.concreteInstances false

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

attribute [-step] core.result.Result.Insts.CoreOpsTry.branch.step_spec

@[simp]
theorem with_capacity_length {T : Type} (n : Std.Usize) :
    (alloc.vec.Vec.with_capacity T n).length = 0 := rfl

@[step]
private theorem clone_chains_spec (v : alloc.vec.Vec work.Chain) :
    alloc.vec.CloneVec.clone work.Chain.Insts.CoreCloneClone v ⦃ r => r.length = v.length ⦄ := by
  unfold alloc.vec.CloneVec.clone
  step*
  · intro x _; rfl
  · rw [← s_post]

@[step]
private theorem clone_reads_spec (v : alloc.vec.Vec F64) :
    alloc.vec.CloneVec.clone core.clone.CloneF64 v ⦃ r => r.length = v.length ⦄ := by
  unfold alloc.vec.CloneVec.clone
  step*
  rw [← s_post]

@[step]
private theorem scalars_spec (w : work.Work) : work.Work.scalars w ⦃ _ => True ⦄ := by
  unfold work.Work.scalars
  simp only [WP.spec_ok]

@[step]
private theorem scalar_issued_spec (w : work.ScalarWork) : work.ScalarWork.issued w ⦃ _ => True ⦄ := by
  unfold work.ScalarWork.issued
  simp only [WP.spec_ok]

/-- `Work::scaled_per_program(programs)`: every division is by the programs, a nonzero count. -/
@[step]
theorem scaled_per_program_spec [Division] [LawfulDivision] (w : work.Work) (programs : NZ64) :
    work.Work.scaled_per_program w programs ⦃ r => r.chains.length = w.chains.length ⦄ := by
  unfold work.Work.scaled_per_program
  step*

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

end Rime.Facts
