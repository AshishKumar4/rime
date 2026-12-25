import NV.Bounds.Ptx
import Rime.Optimality
import Mathlib.Tactic

/-!
# Little's law as a floor: what a launch's plain loads in flight bound

Rime's emitted floor (`rime_ptx::codegen::floor::emitted_floor`) charges a launch's plain global loads, beside
nvgpu-lean's capacity terms (`NV.Bounds.launchBound`), Little's law: each 32-byte sector a plain load is the first of
the launch to read is in flight, from its request to its arrival, for no fewer cycles than the part's nearest L2 hit,
and the SMs hold at most so many sectors in flight at once (their resident CTAs, each at most the sectors its warps had
in flight: the audit's `load_sectors_in_flight`).

- `flight_floor`: a run of `T` cycles in which sectors `s` are each in flight for at least `L` cycles, at most `F` of
  them in any one cycle, has `s.card · L ≤ F · T`;
- `flight_cycles_le`: that in the capacity form the floor charges: no such run beats the fewest cycles of a resource
  of `sms` copies, each serving `inflight` sectors every `L` cycles (`Capacity.minCycles`);
- `emitted_gap`: the emitted floor, the larger of the launch's capacity bound and that term, in `Optimality.kernel_gap`'s
  place: a kernel priced at `P` and measured within `(1 + ε)·P` runs within `(1 + ε)·(P / floor)` of any run that does
  its work, its loads' sectors each in flight as long as an L2 hit takes.
-/

namespace Rime.Flight

open Finset NV.Bounds

/-- **No run beats Little's law**: sector `i` of `s` in flight over the cycles `[start i, start i + lat i)` of a run of
`T` cycles, for at least `L` of them, at most `F` sectors in flight in any one cycle: `s.card · L ≤ F · T`. -/
theorem flight_floor {ι : Type*} (s : Finset ι) (start lat : ι → ℕ) {L F T : ℕ}
    (hlat : ∀ i ∈ s, L ≤ lat i) (hend : ∀ i ∈ s, start i + lat i ≤ T)
    (hcap : ∀ t ∈ range T, (s.filter fun i => start i ≤ t ∧ t < start i + lat i).card ≤ F) :
    s.card * L ≤ F * T := by
  classical
  have hcount : ∀ i ∈ s, ((range T).filter fun t => start i ≤ t ∧ t < start i + lat i).card = lat i := by
    intro i hi
    have hset : (range T).filter (fun t => start i ≤ t ∧ t < start i + lat i) = Ico (start i) (start i + lat i) := by
      ext t
      simp only [mem_filter, mem_range, mem_Ico]
      have := hend i hi
      constructor
      · exact fun h => h.2
      · exact fun h => ⟨by omega, h⟩
    rw [hset, Nat.card_Ico]
    omega
  calc s.card * L = ∑ _i ∈ s, L := by rw [sum_const, smul_eq_mul]
    _ ≤ ∑ i ∈ s, lat i := sum_le_sum hlat
    _ = ∑ i ∈ s, ((range T).filter fun t => start i ≤ t ∧ t < start i + lat i).card :=
      (sum_congr rfl hcount).symm
    _ = ∑ t ∈ range T, (s.filter fun i => start i ≤ t ∧ t < start i + lat i).card := by
      simp only [card_eq_sum_ones, sum_filter]
      exact sum_comm
    _ ≤ ∑ _t ∈ range T, F := sum_le_sum hcap
    _ = F * T := by rw [sum_const, card_range, smul_eq_mul, mul_comm]

/-- The floor's term: `sms` SMs, each holding at most `inflight` sectors in flight (`sms · inflight` in any one cycle),
each of the sectors `s` in flight for at least `L` cycles of a run of `T`: the run takes no fewer cycles than a resource
of `sms` copies, each serving `inflight` sectors every `L` cycles, needs for them (`Capacity.minCycles`). -/
theorem flight_cycles_le {ι : Type*} (s : Finset ι) (start lat : ι → ℕ) {L sms inflight T : ℕ}
    (hpos : 0 < sms * inflight) (hlat : ∀ i ∈ s, L ≤ lat i) (hend : ∀ i ∈ s, start i + lat i ≤ T)
    (hcap : ∀ t ∈ range T, (s.filter fun i => start i ≤ t ∧ t < start i + lat i).card ≤ sms * inflight) :
    (⟨sms, ⟨inflight, L⟩⟩ : Capacity).minCycles s.card ≤ T := by
  unfold Capacity.minCycles
  exact cdiv_le hpos (flight_floor s start lat hlat hend hcap)

/-- **The emitted floor's gap** (`Optimality.kernel_gap` over the floor `emitted_floor` charges): a kernel priced at `P`
cycles and measured at `T ≤ (1 + ε)·P` runs within `(1 + ε)·(P / floor)` of any run of `Topt` cycles that does its
launch's work (`b`'s terms) with its plain loads' sectors `s` each in flight for at least `L` cycles, at most
`sms · inflight` of them at once; `floor` is the larger of `b.cycles` and the loads' term, below every such run. -/
theorem emitted_gap (b : Bound) {ι : Type*} (s : Finset ι) (start lat : ι → ℕ) {L sms inflight : ℕ} {ε P : ℚ}
    {T Topt : ℕ} (hε : 0 ≤ 1 + ε) (hP : 0 ≤ P)
    (hpos : 0 < max b.cycles ((⟨sms, ⟨inflight, L⟩⟩ : Capacity).minCycles s.card))
    (htime : (T : ℚ) ≤ (1 + ε) * P) (hopt : ∀ t ∈ b.terms, t.demand.Met Topt) (hflight : 0 < sms * inflight)
    (hlat : ∀ i ∈ s, L ≤ lat i) (hend : ∀ i ∈ s, start i + lat i ≤ Topt)
    (hcap : ∀ t ∈ range Topt, (s.filter fun i => start i ≤ t ∧ t < start i + lat i).card ≤ sms * inflight) :
    (T : ℚ) ≤ (1 + ε) * (P / ((max b.cycles ((⟨sms, ⟨inflight, L⟩⟩ : Capacity).minCycles s.card) : ℕ) : ℚ)) * Topt := by
  have hfloor : max b.cycles ((⟨sms, ⟨inflight, L⟩⟩ : Capacity).minCycles s.card) ≤ Topt :=
    max_le (Bound.cycles_le b hopt) (flight_cycles_le s start lat hflight hlat hend hcap)
  exact Rime.Optimality.gap hε hP (by exact_mod_cast hpos) (by exact_mod_cast hfloor) htime

end Rime.Flight
