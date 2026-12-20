-- Bridge from `rime_xla`'s copy of `rime_facts::TargetSm` directly to the Aeneas-extracted
-- `rime_facts.TargetSm.min_ptx_isa` in `RimeFacts.Funs` (zero duplicated PTX ISA table).
module
public import Aeneas
public import Rime.Float.Model
public import RimeXla.Types
public import RimeFacts.Funs
@[expose] public section
open Aeneas Aeneas.Std Result

namespace rime_xla

/-- Exact constructor bijection from `rime_xla`'s copy of `rime_facts::TargetSm` to
`RimeFacts`'s extracted `rime_facts.TargetSm`. -/
def toRimeFactsTargetSm : rime_facts.TargetSm → _root_.rime_facts.TargetSm
  | .Sm75 => .Sm75
  | .Sm80 => .Sm80
  | .Sm86 => .Sm86
  | .Sm87 => .Sm87
  | .Sm89 => .Sm89
  | .Sm90 => .Sm90
  | .Sm90a => .Sm90a
  | .Sm100 => .Sm100
  | .Sm100a => .Sm100a
  | .Sm103 => .Sm103
  | .Sm103a => .Sm103a
  | .Sm110 => .Sm110
  | .Sm110a => .Sm110a
  | .Sm120 => .Sm120
  | .Sm120a => .Sm120a
  | .Sm121 => .Sm121
  | .Sm121a => .Sm121a
  | .TpuV2 => .TpuV2
  | .TpuV3 => .TpuV3
  | .TpuV4 => .TpuV4
  | .TpuV5e => .TpuV5e
  | .TpuV5p => .TpuV5p
  | .TpuV6e => .TpuV6e
  | .Tpu7x => .Tpu7x

/-- Delegates directly to `RimeFacts.Funs`'s extracted `rime_facts.TargetSm.min_ptx_isa`. -/
def rime_facts.TargetSm.min_ptx_isa (sm : rime_facts.TargetSm) :
    Result (Option (Std.U32 × Std.U32)) :=
  _root_.rime_facts.TargetSm.min_ptx_isa (toRimeFactsTargetSm sm)

end rime_xla
