import RimeFacts.Funs

/-!
# Target identity (`rime_facts::TargetSm`)

A target's code names it back, a code names at most the target whose code it is, and a target's ELF
SM number is its compute capability's.
-/

open Aeneas Aeneas.Std Result rime_facts

namespace Rime.Facts

/-- `TargetSm::from_u16` inverts `TargetSm::as_u16`: every target's code names it. -/
theorem from_u16_as_u16 (t : TargetSm) :
    (do let code ← TargetSm.as_u16 t; TargetSm.from_u16 code) = ok (some t) := by
  cases t <;> simp (config := { decide := true }) [TargetSm.as_u16, TargetSm.from_u16,
    TargetSm.read_discriminant, UScalar.cast]

/-- A code names at most one target, the one whose code it is: `TargetSm::from_u16` never fails, and
`as_u16` inverts it wherever it names a target. -/
theorem as_u16_from_u16 (code : Std.U16) :
    TargetSm.from_u16 code ⦃ r => ∀ t, r = some t → TargetSm.as_u16 t = ok code ⦄ := by
  unfold TargetSm.from_u16
  split <;> simp_all (config := { decide := true }) [TargetSm.as_u16, TargetSm.read_discriminant,
    UScalar.cast]

/-- A target's ELF SM number is ten times its compute capability's major plus its minor, stated
exactly where the capability is, and never overflows. -/
theorem elf_sm_number_spec (t : TargetSm) :
    TargetSm.elf_sm_number t ⦃ r => ∃ cc, TargetSm.compute_capability t = ok cc ∧
      r.map UScalar.val = cc.map fun p => p.1.val * 10 + p.2.val ⦄ := by
  cases t <;> simp only [TargetSm.elf_sm_number, TargetSm.compute_capability] <;> step* <;> simp_all

end Rime.Facts
