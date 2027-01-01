import Mathlib.Tactic.SplitIfs
import NV.Async.Tcgen05

set_option trace.split.failure true
set_option trace.Meta.Tactic.splitIf true

example {kind : NV.Async.Tcgen05.Kind} {vec d : Nat} {idesc : NV.Async.Tcgen05.IDesc}
    {form : NV.Async.Tcgen05.ScaleForm} (h : NV.Async.Tcgen05.IDesc.decodeScaled kind vec d = .ok (idesc, form)) :
    idesc.m = d / 2 ^ 27 % 4 * 128 := by
  unfold NV.Async.Tcgen05.IDesc.decodeScaled at h
  dsimp only at h
  trace_state
  split at h
  trace_state
  all_goals sorry

example {kind : NV.Async.Tcgen05.Kind} {vec d : Nat} {idesc : NV.Async.Tcgen05.IDesc}
    {form : NV.Async.Tcgen05.ScaleForm} (h : NV.Async.Tcgen05.IDesc.decodeScaled kind vec d = .ok (idesc, form)) :
    idesc.m = d / 2 ^ 27 % 4 * 128 := by
  unfold NV.Async.Tcgen05.IDesc.decodeScaled at h
  dsimp only at h
  repeat' (first | split_ifs at h | split at h)
  trace "goals after splitting:"
  trace_state
  all_goals sorry
