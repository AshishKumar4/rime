import RimePtx.Funs
import Rime.Facts.Wave

/-!
# Into how many parts a kernel splits its longest axis (`rime_ptx::codegen::splits`)

`derive_splits` calls `rime_facts::work::waved_spans`, whose extraction and proof it shares: it takes the fewest parts of
least time.
-/

open Aeneas Aeneas.Std Result rime_ptx

namespace Rime.Ptx

/-- The time `parts` parts of `steps` steps take for each of `outputs` outputs, `wave` programs at once, where a part takes
`outputSteps` besides. -/
def splitTime (outputs steps outputSteps wave parts : ℕ) : ℕ :=
  Rime.Facts.spansPrice steps outputSteps outputs wave parts

/-- `derive_splits` never fails, and takes the fewest parts, from one to as many as there are steps, that take the least
time. Without a wave it does not split. -/
@[step]
theorem derive_splits_spec (outputs : Std.U64) (steps : Std.U32) (output_steps : Std.U64) (wave : Std.U32)
    (hfit : steps.val + output_steps.val ≤ U64.max) :
    codegen.splits.derive_splits outputs steps output_steps wave ⦃ r =>
      1 ≤ r.val ∧ r.val ≤ max 1 steps.val ∧
      (wave.val ≠ 0 →
        (∀ c, 1 ≤ c → c ≤ max 1 steps.val →
          splitTime outputs.val steps.val output_steps.val wave.val r.val
            ≤ splitTime outputs.val steps.val output_steps.val wave.val c) ∧
        (∀ c, 1 ≤ c → c < r.val →
          splitTime outputs.val steps.val output_steps.val wave.val r.val
            < splitTime outputs.val steps.val output_steps.val wave.val c)) ⦄ := by
  sorry

end Rime.Ptx
