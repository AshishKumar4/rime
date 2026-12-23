import NV.Bounds.Ptx
import Mathlib.Tactic

/-!
# How far a Rime kernel or plan can be from the fastest the hardware allows

`nvgpu-lean`'s bounds (`NV.Bounds`) give, from the part's capacity facts alone, a number of cycles below which no run
of a launch (`launchBound`, `Bound.cycles_le`) or of a plan of launches one after another (`planCycles`,
`planCycles_le`) can finish: every term's work must pass its resource at no more than its capacity. Rime prices what
it emits. The theorems here bound how much slower than the fastest possible a Rime choice can run, by the ratio of
its price to that floor and NV's timing error `ε` on the family's prices:

- (A) `kernel_gap`: a kernel priced at `P` and measured within `(1 + ε)·P` runs within `(1 + ε)·(P / floor)` of any
  run that does the same work, the fastest included;
- (B) `choice_gap`: a planner's choice among candidates, priced at `P`, runs within `(1 + ε)·(P / L)` of every
  candidate's run, `L` the least of the candidates' floors;
- (C) `plan_gap`: a plan chosen by bound-priced cost, its own floor `planCycles` least among the plans, runs within
  `(1 + ε)·(P / floor)` of any plan's run.

The lower side rests on capacity facts only; `ε` enters as a hypothesis on the upper side, the timing error NV
measures for the family's prices, and nowhere else. These are conditional lemmas: they certify neither that error,
nor the emitted work a bound counts, nor that a search attains the least floor (C) takes as given.
-/

namespace Rime.Optimality

open NV.Bounds

/-- The gap: a time `T` within `(1 + ε)·P` of a price `P`, and a floor `L > 0` below another time `Topt`, puts `T`
within `(1 + ε)·(P / L)` of `Topt`. -/
theorem gap {ε P L Topt T : ℚ} (hε : 0 ≤ 1 + ε) (hP : 0 ≤ P) (hL : 0 < L) (hfloor : L ≤ Topt)
    (htime : T ≤ (1 + ε) * P) : T ≤ (1 + ε) * (P / L) * Topt := by
  have hscaled : P ≤ P / L * Topt := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hL]
    exact mul_le_mul_of_nonneg_left hfloor hP
  calc T ≤ (1 + ε) * P := htime
    _ ≤ (1 + ε) * (P / L * Topt) := mul_le_mul_of_nonneg_left hscaled hε
    _ = (1 + ε) * (P / L) * Topt := by ring

/-- (A) A kernel priced at `P` cycles and measured at `T ≤ (1 + ε)·P` runs within `(1 + ε)·(P / b.cycles)` of any run
of `Topt` cycles that does its launch's work, `b` its bound: no such run is faster than `b.cycles`. -/
theorem kernel_gap (b : Bound) {ε P : ℚ} {T Topt : ℕ} (hε : 0 ≤ 1 + ε) (hP : 0 ≤ P) (hpos : 0 < b.cycles)
    (htime : (T : ℚ) ≤ (1 + ε) * P) (hopt : ∀ t ∈ b.terms, t.demand.Met Topt) :
    (T : ℚ) ≤ (1 + ε) * (P / b.cycles) * Topt :=
  gap hε hP (by exact_mod_cast hpos) (by exact_mod_cast Bound.cycles_le b hopt) htime

/-- (B) A planner's choice `i` among candidates `s`, priced at `price i` and measured at `T ≤ (1 + ε)·price i`, runs
within `(1 + ε)·(price i / L)` of every candidate's run, `L` the least of the candidates' bounds: candidate `j`'s run of
`Topt j` cycles, doing `j`'s work, is no faster than `j`'s bound, which is no less than `L`. A candidate may be pruned
only where its bound exceeds a time some other candidate is known to meet: a measured one, or a certified upper bound
`(1 + ε)·P` of its price, never the price alone. -/
theorem choice_gap {ι : Type*} (s : Finset ι) (b : ι → Bound) (price : ι → ℚ) {i : ι} (hi : i ∈ s) {ε : ℚ}
    {T : ℕ} (Topt : ι → ℕ) (hε : 0 ≤ 1 + ε) (hP : 0 ≤ price i)
    (hL : 0 < s.inf' ⟨i, hi⟩ fun j => (b j).cycles) (htime : (T : ℚ) ≤ (1 + ε) * price i)
    (hopt : ∀ j ∈ s, ∀ t ∈ (b j).terms, t.demand.Met (Topt j)) :
    ∀ j ∈ s, (T : ℚ) ≤ (1 + ε) * (price i / ((s.inf' ⟨i, hi⟩ fun j => (b j).cycles : ℕ) : ℚ)) * Topt j := by
  intro j hj
  have hfloor : (s.inf' ⟨i, hi⟩ fun j => (b j).cycles) ≤ Topt j :=
    (Finset.inf'_le (fun j => (b j).cycles) hj).trans (Bound.cycles_le (b j) (hopt j hj))
  exact gap hε hP (by exact_mod_cast hL) (by exact_mod_cast hfloor) htime

/-- (C) A plan whose floor `planCycles launches dram` is least among the plans (`hleast`: every plan's floor is at
least it), priced at `P` and measured at `T ≤ (1 + ε)·P`, runs within `(1 + ε)·(P / floor)` of any plan's run: a
plan's launches one after another, each doing its terms' work, its DRAM traffic over their sum, take no fewer cycles
than its own floor (`planCycles_le`). -/
theorem plan_gap (launches : List Bound) (dram : Term) {ε P : ℚ} {T : ℕ} (hε : 0 ≤ 1 + ε) (hP : 0 ≤ P)
    (hpos : 0 < planCycles launches dram) (htime : (T : ℚ) ≤ (1 + ε) * P)
    (others : List Bound) (otherDram : Term) (Topt : ℕ → ℕ)
    (hleast : planCycles launches dram ≤ planCycles others otherDram)
    (h : ∀ i (hi : i < others.length), ∀ t ∈ others[i].terms, t.demand.Met (Topt i))
    (hd : otherDram.demand.Met ((List.range others.length).map Topt).sum) :
    (T : ℚ) ≤ (1 + ε) * (P / planCycles launches dram) * ((List.range others.length).map Topt).sum := by
  have hfloor := hleast.trans (planCycles_le others otherDram Topt h hd)
  exact gap hε hP (by exact_mod_cast hpos) (by exact_mod_cast hfloor) htime

end Rime.Optimality
