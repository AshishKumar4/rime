import Rime.Sync.Rings

/-!
# A staged ring is two rings, and a raw slot is read before it is written again

An operand TMA cannot load (`gemm/staging.rs`) comes to its stage through a raw slot beside it: the fetching lanes
copy a step's rows there and arrive on the slot's rows barrier; the settling threads wait for it, move the rows into
the stage and arrive on the stage's full barrier, which the consumers wait for before their products, releasing the
stage's empty barrier once those have read it (`ring.rs`: `WsRing::fetch_staged`, `WsRing::settle_staged`,
`WsRing::consume_wgmma`). Two rings of `S` slots share the slot counter and phase bit of each side's walk
(`Rings.walk`): the raw slots' (filled by the fetching lanes, drained by the settling threads) and the stages' (filled
by the settling threads and, beside them, TMA, drained by the consumers). Before the fetching lanes overwrite a raw
slot they wait either for its rows to have moved on (its own empty barrier, which the settling threads arrive on) or,
where TMA loads the stage's other operands beside them, for the stage to be read (the stages' empty barrier), and the
settling threads then wait for the stage read too only in the first case. `sync_check` checks each walk is that
template.

Proved here, for every depth `S ≥ 1` and step `k`, from `Rings`:
- the settling threads' `k`-th wait on a raw slot's rows barrier is at the phase the fetching lanes' `k`-th arrival
  completes (`settle_waits_the_rows`), and the fetching lanes' `k`-th wait for a raw slot to be free is at the phase
  the release of step `k - S` completes there, passing at once on the first lap (`fetch_waits_the_slot_free`);
- step `k - S`, whose release that is, used the same raw slot (`same_slot`);
- where TMA loads beside the rows, the moves out of raw slot `k % S` at step `k - S` happen before the copies into it
  at step `k`, through the stage's barriers (`read_before_rewritten`): each settling thread moves its rows before it
  arrives on the stage's full barrier, which completes only once all have, the consumers wait for it before they
  release the stage, and the fetching lanes wait for that release before they copy.

On `nvgpu-lean`'s mbarrier (`Rings.arrive_before_the_last`, `Rings.arrive_the_last`, `NV.PTX.MBarrier.waitPhase_eq_true`)
a phase completes at the last of its arrivals and a wait returns true only once it has; the walks' tested bits are those
waits (`Rings.consumer_test_is_the_wait`, `Rings.producer_test_is_the_wait`).
-/

namespace Rime.Sync.Staged

open Rime.Sync.Rings

/-- **The settling threads wait for the rows they move**: their `k`-th wait on raw slot `k % S`'s rows barrier is at
the phase the fetching lanes' `k`-th arrival completes there. -/
theorem settle_waits_the_rows (S k : ℕ) (hS : 0 < S) :
    (walk S k).1 = k % S ∧ (walk S k).2 = (Rime.Schedule.slotCount (k + 1) S (k % S) - 1) % 2 :=
  consumer_waits_the_stage_it_reads S k hS

/-- **The fetching lanes wait for their raw slot to be free**: their `k`-th wait (on its rows moved on, or the stage
read) is at the phase the release of step `k - S` completes there, the phase before a fresh barrier's first on the
first lap. -/
theorem fetch_waits_the_slot_free (S k : ℕ) (hS : 0 < S) :
    ((walk S k).2 + 1) % 2 =
      if k < S then 1 else (Rime.Schedule.slotCount (k - S + 1) S ((k - S) % S) - 1) % 2 :=
  producer_waits_the_release_it_overwrites S k hS

/-- Step `k - S`, whose release the fetching lanes' `k`-th step waits for, used raw slot `k % S`. -/
theorem same_slot (S k : ℕ) (hk : S ≤ k) : (k - S) % S = k % S := by
  rcases Nat.eq_zero_or_pos S with rfl | hS
  · simp
  · have : k = (k - S) + S * 1 := by omega
    conv_rhs => rw [this, Nat.add_mul_mod_self_left]

/-- A staged ring's events, each of a step: a settling thread's moves out of its raw slot, its arrival on the stage's
full barrier, the consumers' wait for that barrier, their release of the stage, and the fetching lanes' wait for that
release and their copies into the raw slot. -/
inductive Event
  | moves (k : ℕ)
  | arriveFull (k : ℕ)
  | waitFull (k : ℕ)
  | release (k : ℕ)
  | waitFree (k : ℕ)
  | copies (k : ℕ)

/-- **A raw slot is read before it is written again**, where TMA loads beside the rows: under any transitive
happens-before order `hb` holding each step's program order (moves before the full arrival, the full wait before the
release, the free wait before the copies) and the barriers' (the stage complete only after every settling thread's
arrival, the free wait passing only after the release of step `k - S` it waits for), step `k - S`'s moves out of raw
slot `k % S` happen before step `k`'s copies into it. -/
theorem read_before_rewritten (S : ℕ) (hb : Event → Event → Prop) (trans : ∀ a b c, hb a b → hb b c → hb a c)
    (settled : ∀ j, hb (.moves j) (.arriveFull j)) (completes : ∀ j, hb (.arriveFull j) (.waitFull j))
    (consumed : ∀ j, hb (.waitFull j) (.release j)) (freed : ∀ j, hb (.release j) (.waitFree (j + S)))
    (fetched : ∀ k, hb (.waitFree k) (.copies k)) (k : ℕ) (hk : S ≤ k) :
    hb (.moves (k - S)) (.copies k) ∧ (k - S) % S = k % S := by
  refine ⟨?_, same_slot S k hk⟩
  have hfree : hb (.release (k - S)) (.waitFree k) := by
    have := freed (k - S)
    rwa [Nat.sub_add_cancel hk] at this
  exact trans _ _ _ (trans _ _ _ (trans _ _ _ (trans _ _ _ (settled _) (completes _)) (consumed _)) hfree)
    (fetched k)

end Rime.Sync.Staged
