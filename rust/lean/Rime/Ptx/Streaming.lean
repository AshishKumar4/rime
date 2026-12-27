import Rime.Ptx.Legalize
import NV.Bounds.Compulsory
import NV.Bounds.Rate

/-!
# In-flight bytes for a streaming projection

`stream_waves` sizes a grid of whole blocks per SM from the number of bytes
in flight per thread, including a single outstanding request. This bounds
coverage independently of the actual issue order. A cold load's rate and latency are
inputs from the target. The compulsory-byte bound below applies independently of the
chosen split, including to a fused implementation with no partial sums in memory.
-/

namespace Rime.Ptx

open Aeneas Aeneas.Std Result rime_ptx

private theorem ceil_ratio_le (a b n : ℕ) (hb : 0 < b) :
    ⌈(a : ℚ) / b⌉₊ ≤ n ↔ a ≤ n * b := by
  rw [Nat.ceil_le, div_le_iff₀ (by exact_mod_cast hb : (0 : ℚ) < b)]
  norm_cast

/-- The extracted planner returns the **least** wave count which covers the entire
bandwidth-delay product. A candidate can be tested with one integer comparison.
No lower count can hold enough bytes even if every request is outstanding together. -/
theorem stream_waves_spec (latency units cycles sms : Std.U32) (flight : Std.U8)
    (hc : 0 < cycles.val) (hs : 0 < sms.val) (hp : 0 < flight.val) :
    codegen.loops.stream_waves latency units cycles sms flight ⦃ w => ∀ n : ℕ,
      w.val ≤ n ↔ latency.val * units.val ≤ n * (sms.val * 256 * flight.val) * cycles.val ⦄ := by
  unfold codegen.loops.stream_waves codegen.loops.BLOCK
  simp only [lift, bind_ok]
  have hfit : (UScalar.cast .U64 latency).val * (UScalar.cast .U64 units).val ≤ U64.max := by
    rw [U32.cast_U64_val_eq, U32.cast_U64_val_eq]
    have left : latency.val ≤ 2 ^ 32 - 1 := by scalar_tac
    have right : units.val ≤ 2 ^ 32 - 1 := by scalar_tac
    exact (Nat.mul_le_mul left right).trans (by rw [U64.max_eq]; decide)
  step as ⟨demand, hd⟩
  step as ⟨window, hw⟩
  step as ⟨threads, ht⟩
  have cast : (UScalar.cast .U64 flight).val = flight.val := by scalar_tac
  have room : threads.val * (UScalar.cast .U64 flight).val ≤ U64.max := by
    have left : threads.val ≤ (2 ^ 32 - 1) * 256 := by scalar_tac
    have right : (UScalar.cast .U64 flight).val ≤ 255 := by scalar_tac
    exact (Nat.mul_le_mul left right).trans (by rw [U64.max_eq]; decide)
  step as ⟨bytes, hb⟩
  have positive : 0 < bytes.val := by
    rw [hb, cast, ht, U32.cast_U64_val_eq]
    exact Nat.mul_pos (Nat.mul_pos hs (by decide)) hp
  step as ⟨waves, h⟩
  rename_i n
  rw [h, ceil_ratio_le _ _ _ positive, hw, ceil_ratio_le _ _ _ (by scalar_tac), hd, hb, ht]
  simp only [U32.cast_U64_val_eq, cast]

/-- Among aligned widths with the same issue depth and sufficient residency,
the least covering grid for a narrower vector needs no more partial sums.
A wider vector moves an integral multiple of its elements at a time. -/
theorem narrower_grid {demand perWave narrow multiple waves wide columns : ℕ}
    (least : ∀ n, waves ≤ n ↔ demand ≤ n * (perWave * narrow))
    (covers : demand ≤ wide * (perWave * (narrow * multiple)))
    (enough : wide * (narrow * multiple) ≤ columns) :
    waves * narrow ≤ columns := by
  have h : waves ≤ wide * multiple := (least _).mpr (by
    rw [show wide * multiple * (perWave * narrow) = wide * (perWave * (narrow * multiple)) by ring]
    exact covers)
  calc
    waves * narrow ≤ wide * multiple * narrow := Nat.mul_le_mul_right _ h
    _ = wide * (narrow * multiple) := by ring
    _ ≤ columns := enough

end Rime.Ptx

namespace Rime.Optimality

open NV NV.Formal NV.PTX NV.Bounds

/-- Any consistent execution computing the projection must fetch its distinct,
output-relevant weight bytes that were not already cached. `served` accounts for
bytes presented by DRAM over the whole computation. The hypothesis about the
memory hierarchy applies only to first reads of the relevant bytes. It does not
charge every repeated instruction or assume intermediate writes reach DRAM. -/
theorem projection_floor {σ : Type} {P : Program σ} {pre : (Loc → UInt8) → Prop}
    {out : Loc → Prop} {f : (Loc → UInt8) → Loc → UInt8} {m mf : Loc → UInt8}
    (correct : Computes P pre out f) (valid : pre m)
    (weights cached served : Finset Loc) (depth columns elementBytes : ℕ)
    (size : weights.card = depth * columns * elementBytes)
    (depends : ∀ b ∈ weights, ∃ o, out o ∧ (o ≠ b ∨ f m o ≠ m o) ∧ DependsAt pre f m b o)
    (run : Candidate (withMem P m)) (ok : run.Valid) (consistent : run.exec.consistent = true)
    (done : run.Yields (.done mf)) (memory : ∀ b ∈ weights, Reads run b → b ∈ cached ∨ b ∈ served)
    {cap : Capacity} {ticks : ℕ} (service : Use cap ticks) (pos : 0 < cap.instances * cap.rate.units)
    (moved : served.card ≤ service.units) :
    cap.minCycles (depth * columns * elementBytes - cached.card) ≤ ticks := by
  classical
  have cover : weights ⊆ cached ∪ served := by
    intro b hb
    obtain ⟨o, ho, other, change⟩ := depends b hb
    exact Finset.mem_union.mpr (memory b hb (compulsory correct valid ho other change run ok consistent done))
  have bound := (Finset.card_le_card cover).trans (Finset.card_union_le cached served)
  exact service.time_ge pos (by omega)

end Rime.Optimality
