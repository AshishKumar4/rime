import NV.Async.Tcgen05

-- Which of the two ways `decodeScaled_shape` could close the M field's arithmetic does.
example (d : Nat) : ((d >>> 27) % 2 ^ 2) <<< 7 = d / 2 ^ 27 % 4 * 128 := by
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
  omega

example (d : Nat) : ((d >>> 27) % 2 ^ 2) <<< 7 = d / 2 ^ 27 % 4 * 128 := by
  omega
