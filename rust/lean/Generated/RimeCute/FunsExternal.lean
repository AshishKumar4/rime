-- The slice, scalar and copy operations used by the extracted layout algebra.
module
public import RimeCute.Types
public import Rime.Models.Std
@[expose] public section
open Aeneas Aeneas.Std Result

def core.num.U64.abs_diff (x y : Std.U64) : Result Std.U64 :=
  ok ⟨BitVec.ofNat _ ((x.val - y.val) + (y.val - x.val))⟩
