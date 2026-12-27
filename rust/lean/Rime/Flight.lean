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

/-- Work as counted by the PTX interpreter, with the K96 part separately
identified by the instruction tally. The width total counts each issue once. -/
def packedWork (w : Work) : ℕ :=
  (w.macs.map fun p => if p.1 = 4 then p.2 else 0).sum

def packedFloor (w : Work) (k96 : ℕ) (ordinary deep : Capacity) : ℕ :=
  max (ordinary.minCycles (packedWork w - k96)) (deep.minCycles k96)

/-- A service history for each instruction depth bounds the tally Rime
charges. Even if the two modes share hardware, allowing them to overlap
completely is a valid lower bound. -/
theorem packed_cycles_le (w : Work) (k96 : ℕ) {ordinary deep : Capacity} {T : ℕ}
    (a : Use ordinary T) (b : Use deep T)
    (ha : 0 < ordinary.instances * ordinary.rate.units)
    (hb : 0 < deep.instances * deep.rate.units)
    (total : packedWork w = a.units + k96) (issued : k96 ≤ b.units) :
    packedFloor w k96 ordinary deep ≤ T := by
  apply max_le
  · exact a.time_ge ha (by omega)
  · exact b.time_ge hb issued

/-- A checkable choice certificate. Each row is the emitted timing floor
and charged price in cycles for one candidate. The selected index is part
of the certificate, as is the common lower bound. -/
def checkedChoice (rows : List (ℕ × ℕ)) (selected price lower : ℕ) : Bool :=
  (rows[selected]?.map (·.2) == some price) && decide (0 < lower) &&
    rows.all fun row => decide (lower ≤ row.1 ∧ price ≤ row.2)

/-- Compute the least-price and lower-bound checks on the actual rows.
The time premise remains explicit: a calibrated price is not a measurement.
Only the upper side uses that premise. -/
theorem checked_choice_gap (rows : List (ℕ × ℕ)) {i P L T : ℕ} {ε : ℚ}
    (accepted : checkedChoice rows i P L = true)
    (hε : 0 ≤ 1 + ε) (htime : (T : ℚ) ≤ (1 + ε) * P) :
    (∃ floor, rows[i]? = some (floor, P)) ∧
    ∀ r ∈ rows, P ≤ r.2 ∧ ∀ opt : ℕ, r.1 ≤ opt →
      (T : ℚ) ≤ (1 + ε) * ((P : ℚ) / L) * opt := by
  simp only [checkedChoice, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at accepted
  obtain ⟨⟨index, pos⟩, checked⟩ := accepted
  constructor
  · cases lookup : rows[i]? with
    | none => simp [lookup] at index
    | some pair =>
      obtain ⟨floor, price⟩ := pair
      simp [lookup] at index
      exact ⟨floor, by rw [index]⟩
  · intro r hr
    obtain ⟨hL, hP⟩ := checked r hr
    refine ⟨hP, ?_⟩
    intro opt hop
    have le := Nat.le_trans hL hop
    exact Rime.Optimality.gap hε (by positivity) (by exact_mod_cast pos) (by exact_mod_cast le) htime

/-- An ordered plan, its external memory term, and a quote in cycles.
The plan may have any number of launches. -/
structure Candidate where
  launches : List Bound
  dram : Term
  quoted : ℕ

def Candidate.row (c : Candidate) : ℕ × ℕ :=
  let floor := planCycles c.launches c.dram
  (floor, max floor c.quoted)

/-- A checker over serial alternatives needs no assumption about
which plan minimizes work. Its rows are derived from the launches
themselves. Each competitor can have a different number of launches
and a different memory footprint. -/
theorem checked_plan_gap (plans : List Candidate) {i P L T : ℕ} {ε : ℚ}
    (accepted : checkedChoice (plans.map Candidate.row) i P L = true)
    (hε : 0 ≤ 1 + ε) (htime : (T : ℚ) ≤ (1 + ε) * P)
    (other : Candidate) (member : other ∈ plans) (times : ℕ → ℕ)
    (runs : ∀ j (hj : j < other.launches.length),
      ∀ t ∈ other.launches[j].terms, t.demand.Met (times j))
    (memory : other.dram.demand.Met ((List.range other.launches.length).map times).sum) :
    P ≤ other.row.2 ∧
      (T : ℚ) ≤ (1 + ε) * ((P : ℚ) / L) * ((List.range other.launches.length).map times).sum := by
  have choice := (checked_choice_gap _ accepted hε htime).2 other.row
    (List.mem_map.mpr ⟨other, member, rfl⟩)
  exact ⟨choice.1, choice.2 _ (planCycles_le other.launches other.dram times runs memory)⟩

/-- A launch's distinct reads before any local write either came
from an earlier launch or were already needed at entry. This still
bounds cold traffic when aliasing between launches is unknown. -/
theorem external_reads {α : Type*} [DecidableEq α]
    (required prior incoming : Finset α)
    (reads : required ⊆ prior ∪ incoming) {written : ℕ}
    (accounted : prior.card ≤ written) :
    required.card - written ≤ incoming.card := by
  have h := (Finset.card_le_card reads).trans (Finset.card_union_le prior incoming)
  omega

/-- A rewrite pipeline carrying its semantic value alongside its multi-launch
cost candidate (for example, unfused `[norm, gemm]` vs fused `[split_norm, hooked_gemm]`,
or direct `[gemm]` vs split-K `[sums, finish]`). -/
structure Pipeline (α : Type*) where
  semantics : α
  candidate : Candidate

/-- **Multi-launch equivalent rewrite pipeline optimality**: if every pipeline in
`pipelines` realizes the same semantics `target` and `checkedChoice` accepts the
selected pipeline `i` at price `P` and common lower bound `L`, then the selected
pipeline preserves `target` and runs within `(1 + ε) · (P / L)` of any competing
equivalent pipeline's execution time. -/
theorem checked_rewrite_pipeline_gap {α : Type*} (target : α)
    (pipelines : List (Pipeline α)) {i P L T : ℕ} {ε : ℚ}
    (hequiv : ∀ p ∈ pipelines, p.semantics = target)
    (accepted : checkedChoice (pipelines.map (fun p => p.candidate.row)) i P L = true)
    (hε : 0 ≤ 1 + ε) (htime : (T : ℚ) ≤ (1 + ε) * P) :
    (∃ chosen, pipelines[i]? = some chosen ∧ chosen.semantics = target) ∧
    ∀ other ∈ pipelines, ∀ times : ℕ → ℕ,
      (∀ j (hj : j < other.candidate.launches.length),
        ∀ t ∈ other.candidate.launches[j].terms, t.demand.Met (times j)) →
      other.candidate.dram.demand.Met
        ((List.range other.candidate.launches.length).map times).sum →
      P ≤ other.candidate.row.2 ∧
        (T : ℚ) ≤ (1 + ε) * ((P : ℚ) / L) *
          ((List.range other.candidate.launches.length).map times).sum := by
  have hmap : pipelines.map (fun p => p.candidate.row) =
      (pipelines.map Pipeline.candidate).map Candidate.row := by
    simp [List.map_map, Function.comp]
  rw [hmap] at accepted
  have hchoice := checked_choice_gap _ accepted hε htime
  constructor
  · obtain ⟨_, hlookup⟩ := hchoice.1
    cases hpi : pipelines[i]? with
    | none =>
      simp [List.getElem?_map, hpi] at hlookup
    | some chosen =>
      exact ⟨chosen, rfl, hequiv chosen (List.mem_of_getElem? hpi)⟩
  · intro other hmem times runs memory
    exact checked_plan_gap (pipelines.map Pipeline.candidate) accepted hε htime
      other.candidate (List.mem_map.mpr ⟨other, hmem, rfl⟩) times runs memory

end Rime.Flight
