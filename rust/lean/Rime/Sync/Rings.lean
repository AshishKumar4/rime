import Rime.Schedule.Protocol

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

Assumed, not proved: the printed statements' semantics as `nvgpu-lean` states them (an mbarrier's `try_wait.parity`
succeeds once the phase of that parity before the current one has completed, a fresh barrier's included), which the
refinement to `NV.PTX` states.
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
    by_cases hwrap : k % S + 1 = S
    · rw [ite_cond_eq_true _ _ (eq_true hwrap)]
      have hdiv : (k + 1) / S = k / S + 1 := by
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
    · rw [ite_cond_eq_false _ _ (eq_false hwrap)]
      have hlt : k % S + 1 < S := by have := Nat.mod_lt k hS; omega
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
    omega

end Rime.Sync.Rings
