import Rime.Schedule.Protocol
import NV.PTX.Async.MBarrier

/-!
# A printed ring's counters are its protocol's slots and phases

`rime-ptx`'s ring engines (`gemm/ring.rs`: `emit_pipelined_mma_sync_k_loop`, `WsRing::consume`, `WsRing::produce`)
print each side's walk of a ring of `S` slots with two registers: the slot it is at (`%r_stage`) and its phase bit
(`%r_par`), started at zero and stepped once a step by `add 1; setp.eq S; @wrap mov 0; @wrap xor par, 1`.
`sync_check` checks that every ring a kernel prints is exactly that template: the counters written by nothing else,
every wait on the barrier of the slot `%r_stage` names, the consumers at phase `%r_par`, a producer at `%r_par ^ 1`.

Proved here, for every depth `S ≥ 1` and every step `k`:
- after `k` steps the counters hold slot `k % S` and phase `(k / S) % 2` (`walk_eq`);
- the phase a consumer's `k`-th step waits for is the one the producer's `k`-th stage completes on that slot: the
  parity of its full barrier's epoch less one, `slotCount (k + 1) S (k % S) - 1`, in `Protocol.lean`'s terms
  (`consumer_waits_the_stage_it_reads`);
- the phase a producer's `k`-th step waits for is the one the consumers' release of step `k - S` completes on that
  slot, and on the first lap the phase before the barrier's first, which a fresh mbarrier reports complete
  (`producer_waits_the_release_it_overwrites`).

With `Protocol.lean`'s ring (`ReachableInv`, `mbarrier_1bit_parity_lossless`, `next_enabled_action_progress`), whose
slots' epochs these parities read without aliasing, this is what a printed ring's waits mean.

And on `nvgpu-lean`'s mbarrier (`NV.PTX.MBarrier`, PTX ISA §9.7.15.16), whose `parityDone` is what `try_wait.parity`
returns: the bit a consumer's `k`-th wait tests returns what a valid wait for the phase `k / S` its stage completes
returns (`consumer_test_is_the_wait`), and the flipped bit a producer's tests what a valid wait for the phase `k / S - 1`
returns, the release it overwrites or, on the first lap, the phase before a fresh barrier's first
(`producer_test_is_the_wait`). A phase there completes at the last of its arrivals and not before, none pending of
its transactions (`arrive_before_the_last`, `arrive_the_last`).
-/

namespace Rime.Sync.Rings

/-- One step of a ring's slot counter and phase bit, as the templates print it:
`add.u32 s, s, 1; setp.eq.u32 w, s, S; @w mov.u32 s, 0; @w xor.b32 p, p, 1`. -/
def step (S : ℕ) (sp : ℕ × ℕ) : ℕ × ℕ :=
  if sp.1 + 1 = S then (0, (sp.2 + 1) % 2) else (sp.1 + 1, sp.2)

/-- The counters after `k` steps from their start at zero (`mov.u32 s, 0; mov.u32 p, 0`). -/
def walk (S : ℕ) : ℕ → ℕ × ℕ
  | 0 => (0, 0)
  | k + 1 => step S (walk S k)

/-- After `k` steps a ring's counters name slot `k % S` at phase `(k / S) % 2`. -/
theorem walk_eq (S k : ℕ) (hS : 0 < S) : walk S k = (k % S, (k / S) % 2) := by
  induction k with
  | zero => simp [walk]
  | succ k ih =>
    rw [walk, ih]
    unfold step
    split_ifs with hwrap
    · have hdiv : (k + 1) / S = k / S + 1 := by
        have := Nat.div_add_mod k S
        have : k + 1 = S * (k / S + 1) := by linarith
        rw [this, Nat.mul_div_cancel_left _ hS]
      have hmod : (k + 1) % S = 0 := by
        have := Nat.div_add_mod k S
        have : k + 1 = S * (k / S + 1) := by linarith
        rw [this, Nat.mul_mod_right]
      rw [hdiv, hmod]
      congr 1
      omega
    · have hlt : k % S + 1 < S := by have := Nat.mod_lt k hS; omega
      have hdiv : (k + 1) / S = k / S := by
        have h1 := Nat.div_add_mod k S
        have h2 : k + 1 = S * (k / S) + (k % S + 1) := by omega
        rw [h2, Nat.mul_add_div hS, Nat.div_eq_of_lt hlt, Nat.add_zero]
      have hmod : (k + 1) % S = k % S + 1 := by
        have h1 := Nat.div_add_mod k S
        have h2 : k + 1 = S * (k / S) + (k % S + 1) := by omega
        rw [h2, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
      rw [hdiv, hmod]

/-- A consumer's `k`-th step waits on slot `k % S`'s full barrier at the parity of the epoch the producer's `k`-th
stage completes there: that slot has had `slotCount (k + 1) S (k % S)` stages written by then, and the wait's phase
is the last of them. -/
theorem consumer_waits_the_stage_it_reads (S k : ℕ) (hS : 0 < S) :
    (walk S k).1 = k % S ∧
    (walk S k).2 = (Rime.Schedule.slotCount (k + 1) S (k % S) - 1) % 2 := by
  rw [walk_eq S k hS, Rime.Schedule.slotCount_succ_eq k S hS]
  simp

/-- A producer's `k`-th step waits on slot `k % S`'s empty barrier at the phase bit flipped (`%r_epar`): from the
second lap on, the parity of the consumers' release of the step `k - S` it overwrites, which is that slot's
`slotCount (k - S + 1) S (k % S)`-th release; on the first lap, parity 1, the phase before a fresh barrier's first. -/
theorem producer_waits_the_release_it_overwrites (S k : ℕ) (hS : 0 < S) :
    ((walk S k).2 + 1) % 2 =
      if k < S then 1 else (Rime.Schedule.slotCount (k - S + 1) S ((k - S) % S) - 1) % 2 := by
  rw [walk_eq S k hS]
  split_ifs with hk
  · simp [Nat.div_eq_of_lt hk]
  · have hle : S ≤ k := Nat.le_of_not_lt hk
    rw [Rime.Schedule.slotCount_succ_eq (k - S) S hS]
    have hdiv : k / S = (k - S) / S + 1 := by
      have := Nat.div_add_mod (k - S) S
      have h2 : k = S * ((k - S) / S + 1) + (k - S) % S := by rw [Nat.mul_add, Nat.mul_one]; omega
      conv_lhs => rw [h2]
      rw [Nat.mul_add_div hS, Nat.div_eq_of_lt (Nat.mod_lt _ hS), Nat.add_zero]
    rw [hdiv]
    dsimp only
    generalize (k - S) / S = q
    omega

/-- **A consumer's printed test is the wait for the stage it reads**: on `nvgpu-lean`'s mbarrier, the parity test
`try_wait.parity` makes at the bit a consumer's counter holds after `k` steps returns what a valid wait for phase `k / S`
of slot `k % S`'s full barrier returns, the phase the producer's `k`-th stage completes there: true once it has. -/
theorem consumer_test_is_the_wait (S k : ℕ) (hS : 0 < S) (b : NV.PTX.MBarrier) {r : Bool}
    (hwait : b.waitPhase ((k / S : ℕ) : ℤ) = .ok r) : b.parityDone (walk S k).2 = r := by
  have h := NV.PTX.MBarrier.waitPhase_parity hwait
  have hbit : ∀ q : ℕ, ((q : ℤ) % 2).toNat = q % 2 := fun q => by omega
  rw [hbit] at h
  rw [walk_eq S k hS]
  exact h

/-- **A producer's printed test is the wait for the release it overwrites**: the parity test at the flipped bit a
producer prints after `k` steps returns what a valid wait for phase `k / S - 1` of slot `k % S`'s empty barrier returns:
the consumers' release of step `k - S`, and on the first lap phase `-1`, the one before a fresh barrier's first. -/
theorem producer_test_is_the_wait (S k : ℕ) (hS : 0 < S) (b : NV.PTX.MBarrier) {r : Bool}
    (hwait : b.waitPhase (((k / S : ℕ) : ℤ) - 1) = .ok r) : b.parityDone (((walk S k).2 + 1) % 2) = r := by
  have h := NV.PTX.MBarrier.waitPhase_parity hwait
  have hbit : ∀ q : ℕ, (((q : ℤ) - 1) % 2).toNat = (q % 2 + 1) % 2 := fun q => by omega
  rw [hbit] at h
  rw [walk_eq S k hS]
  exact h

/-- **On `nvgpu-lean`'s mbarrier a phase waits for all its arrivals**: fewer than the `pending` arrivals leave it in its
phase, the rest still to come. -/
theorem arrive_before_the_last (b : NV.PTX.MBarrier) (hobs : b.observed = true) {n : ℕ} (hn : n < b.pending) :
    ∃ b' : NV.PTX.MBarrier, b.arrive n = .ok b' ∧ b'.phase = b.phase ∧ b'.pending = b.pending - n := by
  refine ⟨_, NV.PTX.MBarrier.arrive_eq hobs hn.le, ?_⟩
  unfold NV.PTX.MBarrier.settle
  have hc : ¬ (({ b with pending := b.pending - n } : NV.PTX.MBarrier).pending = 0 ∧
      ({ b with pending := b.pending - n } : NV.PTX.MBarrier).tx = 0) := fun h => by
    have h1 := h.1
    dsimp only at h1
    omega
  rw [ite_eq_right hc]
  exact ⟨rfl, rfl⟩

/-- **And completes at the last of them**, no transaction pending: the barrier moves to its next phase, which no wait
has yet observed. -/
theorem arrive_the_last (b : NV.PTX.MBarrier) (hobs : b.observed = true) (htx : b.tx = 0) :
    ∃ b' : NV.PTX.MBarrier, b.arrive b.pending = .ok b' ∧ b'.phase = b.phase + 1 ∧ b'.observed = false := by
  refine ⟨_, NV.PTX.MBarrier.arrive_eq hobs le_rfl, ?_⟩
  unfold NV.PTX.MBarrier.settle
  have hc : ({ b with pending := b.pending - b.pending } : NV.PTX.MBarrier).pending = 0 ∧
      ({ b with pending := b.pending - b.pending } : NV.PTX.MBarrier).tx = 0 := ⟨Nat.sub_self _, htx⟩
  rw [ite_eq_left hc]
  exact ⟨rfl, rfl⟩

end Rime.Sync.Rings
