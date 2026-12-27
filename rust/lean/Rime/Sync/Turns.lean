import Rime.Sync.Rings

/-!
# Consumers taking a ring's tiles in turns wait for the stages they read

Hopper's ping-pong GEMM (`gemm/persistent.rs`) has two consumer warpgroups take a ring's tiles in turns: the producer
walks all the tiles' steps as one ring (`Rings.walk`: its step `g` on slot `g % S`), and its tile `p` is warpgroup
`p % 2`'s turn, whose slots fill on that warpgroup's own full barriers (`ring.rs`'s `Turns::select`: `and owner, p, 1;
setp.eq; selp`). Both warpgroups free slots on the shared empty barriers. A consumer counts its turns `t = c, c + 2, …`
(`%r_citer`), carries the slot where its last turn ended and advances past the intervening turn's steps
(`turn_start` uses `rem`, a predicated `add` and `rem`), steps its slot as a ring's
(`add 1; setp.eq S; @wrap mov 0`), and keeps each slot's phase as its own bit of `%r_fpar_mask`: it waits at
`(mask >> stage) & 1` and flips that bit (`xor mask, 1 << stage`) as it leaves the slot. `sync_check` checks each side
is that template, and takes both to walk the same tiles in the same order, so the producer's tile `t` is a consumer's
turn `t`.

`turn_start`, `turn_stage`, `mask_skip` and `wait_at` apply to arbitrary turn lengths including empty
split-K slices. `SplitWalk.wait` derives the slot and phase from the work stride, split count and K depth.
For a uniform walk of `kt ≥ 1` steps per tile we also prove:
- warpgroup `c`'s `n`-th step is the producer's step `gstep kt c n`, step `n % kt` of turn `c + 2 * (n / kt)`, on slot
  `gstep kt c n % S` (`turn_stage`), whose owner is `c` and whose turn's parity selects warpgroup `c`'s barriers, and
  the phase it waits for is the parity of the stage the producer's step completes on that barrier: the barrier has had
  `filled (owner kt) S c (g + 1) (g % S)` stages completed by then, the wait's phase the last of them
  (`turn_waits_the_stage_it_reads`);
- the producer's step `j` of its tile `p` fills turn `p`'s barriers, those of its owner `p % 2`
  (`producer_fills_its_turns_barriers`);
- two of the producer's steps on one slot are a lap apart at least (`fills_a_lap_apart`), so the later waits for the
  release of the earlier or of one after it on that slot (`Rings.producer_waits_the_release_it_overwrites`), which its
  consumer gives after its wait: one warpgroup's barrier of a slot never runs a phase ahead of its waiter, which its
  one-bit parity therefore reads without aliasing.

The mask is a 32-bit register, so `S ≤ 32`, which `sync_check` requires of a consumer taking turns. On `nvgpu-lean`'s
mbarrier, the bit a turn tests returns what a valid wait for that phase returns (`turn_test_is_the_wait`).
-/

namespace Rime.Sync.Turns

/-- The warpgroup whose turn the producer's step `g` belongs to: the parity of its tile, `g / kt`. -/
def owner (kt g : ℕ) : ℕ := g / kt % 2

/-- How many of the producer's first `g` steps completed warpgroup `c`'s full barrier of slot `s`. -/
def filled (which : ℕ → ℕ) (S c g s : ℕ) : ℕ := ∑ i ∈ Finset.range g, if which i = c ∧ i % S = s then 1 else 0

/-- Warpgroup `c`'s phase mask once it has taken its steps among the producer's first `g`: bit `i % S` flipped after
each step `i` it takes. -/
def mask (which : ℕ → ℕ) (S c : ℕ) : ℕ → ℕ
  | 0 => 0
  | g + 1 => if which g = c then mask which S c g ^^^ (1 <<< (g % S)) else mask which S c g

/-- Warpgroup `c`'s `n`-th step: step `n % kt` of its turn `c + 2 * (n / kt)`, the producer's step this is. -/
def gstep (kt c n : ℕ) : ℕ := kt * (c + 2 * (n / kt)) + n % kt

/-- Warpgroup `c`'s mask after its first `n` steps, as its template flips it: the bit of each step's slot. -/
def cmask (kt S c : ℕ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => cmask kt S c n ^^^ (1 <<< (gstep kt c n % S))

/-- One step of a turn's slot counter: `add.u32 s, s, 1; setp.eq.u32 w, s, S; @w mov.u32 s, 0`. -/
def advance (S s : ℕ) : ℕ := if s + 1 = S then 0 else s + 1

theorem filled_succ (which : ℕ → ℕ) (S c g s : ℕ) :
    filled which S c (g + 1) s = filled which S c g s + if which g = c ∧ g % S = s then 1 else 0 :=
  Finset.sum_range_succ _ _

theorem owner_of (kt t j : ℕ) (hkt : 0 < kt) (hj : j < kt) : owner kt (kt * t + j) = t % 2 := by
  unfold owner
  rw [Nat.mul_add_div hkt, Nat.div_eq_of_lt hj, Nat.add_zero]

/-- The mask's bit `s` is the parity of the stages warpgroup `c`'s barrier of slot `s` has had completed. -/
theorem testBit_mask (which : ℕ → ℕ) (S c g s : ℕ) :
    (mask which S c g).testBit s = decide (filled which S c g s % 2 = 1) := by
  induction g with
  | zero => simp [mask, filled]
  | succ g ih =>
    rw [filled_succ]
    by_cases ho : which g = c
    · have hm : mask which S c (g + 1) = mask which S c g ^^^ (1 <<< (g % S)) := by simp [mask, ho]
      rw [hm, Nat.testBit_xor, Nat.one_shiftLeft, Nat.testBit_two_pow, ih]
      by_cases hs : g % S = s
      · have key : (filled which S c g s + 1) % 2 = 1 ↔ ¬ filled which S c g s % 2 = 1 := by omega
        simp [ho, hs, key]
      · simp [ho, hs]
    · have hm : mask which S c (g + 1) = mask which S c g := by simp [mask, ho]
      rw [hm, ih]
      simp [ho]

/-- Steps owned by others leave the mask as it was. -/
theorem mask_skip (which : ℕ → ℕ) (S c a d : ℕ) (h : ∀ i, a ≤ i → i < a + d → which i ≠ c) :
    mask which S c (a + d) = mask which S c a := by
  induction d with
  | zero => rfl
  | succ d ih =>
    have ho : which (a + d) ≠ c := h (a + d) (by omega) (by omega)
    show mask which S c (a + d + 1) = _
    simp only [mask, ho, ↓reduceIte]
    exact ih (fun i h1 h2 => h i h1 (by omega))

/-- A consumer's own mask, flipped at each of its steps, is the mask of the producer's steps it has taken. -/
theorem cmask_eq (kt S c n : ℕ) (hkt : 0 < kt) (hc : c < 2) :
    cmask kt S c n = mask (owner kt) S c (gstep kt c n) := by
  induction n with
  | zero =>
    have hg : gstep kt c 0 = 0 + kt * c := by simp [gstep]
    rw [hg, mask_skip]
    · simp [cmask, mask]
    · intro i _ hi
      rcases (by omega : c = 0 ∨ c = 1) with rfl | rfl
      · omega
      · have h0 : owner kt i = 0 := by
          unfold owner
          rw [Nat.div_eq_of_lt (by omega)]
        omega
  | succ n ih =>
    rw [cmask, ih]
    have hn := Nat.div_add_mod n kt
    have hj : n % kt < kt := Nat.mod_lt _ hkt
    have hown : owner kt (gstep kt c n) = c := by
      unfold gstep
      rw [owner_of kt _ _ hkt hj]
      omega
    have hstep : mask (owner kt) S c (gstep kt c n + 1) = mask (owner kt) S c (gstep kt c n) ^^^ (1 <<< (gstep kt c n % S)) := by
      simp [mask, hown]
    by_cases hb : n % kt + 1 < kt
    · have hsplit : n + 1 = kt * (n / kt) + (n % kt + 1) := by omega
      have hq : (n + 1) / kt = n / kt := by
        rw [hsplit, Nat.mul_add_div hkt, Nat.div_eq_of_lt hb, Nat.add_zero]
      have hr : (n + 1) % kt = n % kt + 1 := by
        rw [hsplit, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]
      have hg : gstep kt c (n + 1) = gstep kt c n + 1 := by
        unfold gstep
        rw [hq, hr]
        omega
      rw [hg, hstep]
    · have hlast : n % kt + 1 = kt := by omega
      have hsplit : n + 1 = kt * (n / kt + 1) + 0 := by rw [Nat.mul_add, Nat.mul_one]; omega
      have hq : (n + 1) / kt = n / kt + 1 := by
        rw [hsplit, Nat.mul_add_div hkt, Nat.zero_div, Nat.add_zero]
      have hr : (n + 1) % kt = 0 := by
        rw [hsplit, Nat.mul_add_mod, Nat.zero_mod]
      have hX : kt * (c + 2 * (n / kt + 1)) = kt * (c + 2 * (n / kt)) + kt + kt := by ring
      have hY : kt * (c + 2 * (n / kt) + 1) = kt * (c + 2 * (n / kt)) + kt := by ring
      have hg : gstep kt c (n + 1) = (gstep kt c n + 1) + kt := by
        unfold gstep
        rw [hq, hr, hX]
        omega
      rw [hg, mask_skip, hstep]
      intro i h1 h2
      have hi : kt * (c + 2 * (n / kt) + 1) + (i - (gstep kt c n + 1)) = i := by
        unfold gstep at h1 ⊢
        omega
      have hlt : i - (gstep kt c n + 1) < kt := by omega
      rw [← hi, owner_of kt _ _ hkt hlt]
      omega

/-- `(m >> s) & 1`, the template's read of a slot's phase, is the mask's bit `s`. -/
theorem shiftRight_and_one (m s : ℕ) : (m >>> s) &&& 1 = if m.testBit s then 1 else 0 := by
  rw [Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow, Nat.testBit_eq_decide_div_mod_eq]
  rcases Nat.mod_two_eq_zero_or_one (m / 2 ^ s) with h | h <;> simp [h]

/-- The previous visit ended after `done` producer steps. Skip exactly
the intervening turn, whose length may differ from the current one.
The first turn has `done = skipped = 0`. -/
theorem turn_start (S done skipped : ℕ) (hS0 : 0 < S) (hS : S ≤ 32) :
    (done % S + skipped % S) % S = (done + skipped) % S ∧ done % S + skipped % S < 2 ^ 32 := by
  have h1 := Nat.mod_lt done hS0
  have h2 := Nat.mod_lt skipped hS0
  exact ⟨(Nat.add_mod done skipped S).symm, by omega⟩

/-- The phase read at the slot of any owned step is the parity of
that step's completion, independently of the assignment of steps. -/
theorem wait_at (which : ℕ → ℕ) (S c g : ℕ) (hown : which g = c) :
    (mask which S c g >>> (g % S)) &&& 1 =
      (filled which S c (g + 1) (g % S) - 1) % 2 := by
  rw [shiftRight_and_one, testBit_mask, filled_succ]
  simp only [hown, and_self, ↓reduceIte, Nat.add_sub_cancel]
  rcases Nat.mod_two_eq_zero_or_one (filled which S c g (g % S)) with h | h <;> simp [h]

/-- A turn's slot counter, started at the slot of the turn's first step `a` and stepped `j` times, is at slot
`(a + j) % S`. -/
theorem turn_stage (S a j : ℕ) (hS : 0 < S) : (advance S)^[j] (a % S) = (a + j) % S := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [Function.iterate_succ_apply', ih, ← Nat.add_assoc]
    generalize a + j = n
    have hlt := Nat.mod_lt n hS
    unfold advance
    split_ifs with h
    · have hsplit : n + 1 = S * (n / S + 1) := by
        conv_lhs => rw [← Nat.div_add_mod n S]
        rw [Nat.add_assoc, h, Nat.mul_add, Nat.mul_one]
      rw [hsplit, Nat.mul_mod_right]
    · have hlt' : n % S + 1 < S := by omega
      rw [Nat.add_mod, Nat.mod_eq_of_lt (show 1 < S by omega), Nat.mod_eq_of_lt hlt']

/-- **Warpgroup `c`'s `n`-th step waits for the stage it reads**: the producer's step `g = gstep kt c n` it takes is
its own (`owner kt g = c`), its turn's parity selects its barriers, and the phase it reads from its mask at slot
`g % S` is the parity of the stage the producer's step `g` completes on that barrier, the
`filled (owner kt) S c (g + 1) (g % S)`-th. -/
theorem turn_waits_the_stage_it_reads (kt S c n : ℕ) (hkt : 0 < kt) (hc : c < 2) :
    owner kt (gstep kt c n) = c ∧ (c + 2 * (n / kt)) % 2 = c ∧
    (cmask kt S c n >>> (gstep kt c n % S)) &&& 1 =
      (filled (owner kt) S c (gstep kt c n + 1) (gstep kt c n % S) - 1) % 2 := by
  have hown : owner kt (gstep kt c n) = c := by
    unfold gstep
    rw [owner_of kt _ _ hkt (Nat.mod_lt _ hkt)]
    omega
  refine ⟨hown, by omega, ?_⟩
  rw [cmask_eq kt S c n hkt hc]
  exact wait_at _ _ _ _ hown

/-- **The producer fills its turn's barriers**: its step `j` of its tile `p` is turn `p`'s, owned by the warpgroup
whose barriers the parity of `p` selects. -/
theorem producer_fills_its_turns_barriers (kt p j : ℕ) (hkt : 0 < kt) (hj : j < kt) :
    owner kt (kt * p + j) = p % 2 :=
  owner_of kt p j hkt hj

/-- Two of the producer's steps on one slot are a lap apart at least. -/
theorem fills_a_lap_apart (S g₁ g₂ : ℕ) (hlt : g₁ < g₂) (hs : g₁ % S = g₂ % S) : g₁ + S ≤ g₂ := by
  have hd : S ∣ g₂ - g₁ := (Nat.modEq_iff_dvd' hlt.le).mp hs
  have := Nat.le_of_dvd (by omega) hd
  omega

/-- **The turn's printed test is the wait for the stage it reads**: on `nvgpu-lean`'s mbarrier, the parity test a
consumer's `n`-th turn makes with the bit its mask holds returns what a valid wait for the phase of the stage the producer's
step completes on that barrier returns (`turn_waits_the_stage_it_reads`): true once it has. -/
theorem turn_test_is_the_wait (kt S c n : ℕ) (hkt : 0 < kt) (hc : c < 2) (b : NV.PTX.MBarrier) {r : Bool}
    (hwait : b.waitPhase ((filled (owner kt) S c (gstep kt c n + 1) (gstep kt c n % S) - 1 : ℕ) : ℤ) = .ok r) :
    b.parityDone ((cmask kt S c n >>> (gstep kt c n % S)) &&& 1) = r := by
  have h := NV.PTX.MBarrier.waitPhase_parity hwait
  have hbit : ∀ q : ℕ, ((q : ℤ) % 2).toNat = q % 2 := fun q => by omega
  rw [hbit] at h
  rw [(turn_waits_the_stage_it_reads kt S c n hkt hc).2.2]
  exact h

/-! ## Unequal split-K turns

The work of a persistent CTA advances by the grid stride. The first
`steps % parts` splits take one additional step. An empty turn moves
neither the producer's ring nor its consumer's phase mask. -/

structure SplitWalk where
  steps : ℕ
  parts : ℕ
  cta : ℕ
  stride : ℕ

namespace SplitWalk

def lengthAt (w : SplitWalk) (work : ℕ) : ℕ :=
  w.steps / w.parts + if work % w.parts < w.steps % w.parts then 1 else 0

def length (w : SplitWalk) (t : ℕ) : ℕ := w.lengthAt (w.cta + t * w.stride)

/-- The producer's step at the start of tile `t`. -/
def start (w : SplitWalk) : ℕ → ℕ
  | 0 => 0
  | t + 1 => w.start t + w.length t

/-- The amount the printed consumer skips at the beginning of a turn.
When every work stride preserves the split, the current length suffices. -/
def skip (w : SplitWalk) (t : ℕ) : ℕ :=
  if t = 0 then 0 else if w.parts ∣ w.stride then w.length t
  else w.lengthAt (w.cta + t * w.stride - w.stride)

theorem skip_succ (w : SplitWalk) (t : ℕ) : w.skip (t + 1) = w.length t := by
  simp only [skip, Nat.succ_ne_zero, ↓reduceIte, length, Nat.succ_mul, ← Nat.add_assoc, Nat.add_sub_cancel]
  split
  · rename_i h
    have hmod := Nat.mod_eq_zero_of_dvd h
    simp only [lengthAt, Nat.add_mod (w.cta + t * w.stride) w.stride w.parts,
      hmod, Nat.add_zero, Nat.mod_mod]
  · rfl

/-- The consumer's initial slot, obtained from its last visit by
walking its own turn then advancing over the other consumer's turn. -/
def slot (w : SplitWalk) (S : ℕ) : ℕ → ℕ
  | 0 => 0
  | 1 => w.skip 1 % S
  | t + 2 => ((advance S)^[w.length t] (w.slot S t) + w.skip (t + 2) % S) % S

theorem slot_eq (w : SplitWalk) (S t : ℕ) (hs : 0 < S) (bound : S ≤ 32) :
    w.slot S t = w.start t % S := by
  induction t using Nat.twoStepInduction with
  | zero => simp [slot, start]
  | one => rw [slot, skip_succ, start, start, Nat.zero_add]
  | more t ih _ =>
    rw [slot, ih, turn_stage _ _ _ hs, skip_succ,
      (turn_start _ _ _ hs bound).1, start, start]

/-- Each real producer step belongs to the first turn whose end is
strictly past it. Empty splits can share an endpoint. -/
noncomputable def owner (w : SplitWalk) (g : ℕ) : ℕ := by
  classical
  exact if h : ∃ t, g < w.start (t + 1) then Nat.find h % 2 else 0

theorem owner_at (w : SplitWalk) (t i : ℕ) (hi : i < w.length t) :
    w.owner (w.start t + i) = t % 2 := by
  classical
  let p := fun t' => w.start t + i < w.start (t' + 1)
  have at_t : p t := by simp [p, start, hi]
  have exists_t : ∃ u, p u := ⟨t, at_t⟩
  have mono : Monotone w.start := monotone_nat_of_le_succ (by intro n; rw [start]; omega)
  have least : Nat.find exists_t = t := by
    apply Nat.le_antisymm (Nat.find_min' exists_t at_t)
    by_contra! h
    have first : p (Nat.find exists_t) := Nat.find_spec exists_t
    have early : w.start (Nat.find exists_t + 1) ≤ w.start t := mono (Nat.succ_le_of_lt h)
    unfold p at first
    exact Nat.not_lt_of_ge (early.trans (Nat.le_add_right _ i)) first
  unfold owner
  rw [dite_eq_left exists_t, least]

/-- The mask a consumer carries after `n` steps of its turn. -/
def take (S g initial : ℕ) : ℕ → ℕ
  | 0 => initial
  | i + 1 => take S g initial i ^^^ (1 <<< ((g + i) % S))

def carried (w : SplitWalk) (S c : ℕ) : ℕ → ℕ
  | 0 => 0
  | t + 1 => if t % 2 = c then take S (w.start t) (w.carried S c t) (w.length t)
             else w.carried S c t

theorem taken (w : SplitWalk) (S c t n : ℕ) (ht : t % 2 = c) (hn : n ≤ w.length t) :
    take S (w.start t) (mask w.owner S c (w.start t)) n = mask w.owner S c (w.start t + n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h := (w.owner_at t n hn).trans ht
    rw [take, ih (by omega), ← Nat.add_assoc, mask, ite_eq_left h]

theorem carried_eq (w : SplitWalk) (S c t : ℕ) :
    w.carried S c t = mask w.owner S c (w.start t) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [carried, ih, start]
    split
    · rename_i h
      exact w.taken S c t _ h le_rfl
    · rename_i h
      symm
      apply mask_skip
      intro i lo hi
      have eq := w.owner_at t (i - w.start t) (by omega)
      rw [Nat.add_sub_of_le lo] at eq
      rw [eq]
      exact h

/-- The consumer's slot and parity wait agree with the producer's
actual split schedule under NV's mbarrier semantics. -/
theorem wait (w : SplitWalk) (S t i : ℕ) (hs : 0 < S) (bound : S ≤ 32)
    (hi : i < w.length t) (b : NV.PTX.MBarrier) {r : Bool}
    (hwait : b.waitPhase ((filled w.owner S (t % 2) (w.start t + i + 1)
      ((w.start t + i) % S) - 1 : ℕ) : ℤ) = .ok r) :
    b.parityDone ((take S (w.start t) (w.carried S (t % 2) t) i >>>
      (advance S)^[i] (w.slot S t)) &&& 1) = r := by
  rw [w.slot_eq S t hs bound, turn_stage _ _ _ hs, w.carried_eq,
    w.taken _ _ _ _ rfl hi.le, wait_at _ _ _ _ (w.owner_at t i hi)]
  have h := NV.PTX.MBarrier.waitPhase_parity hwait
  have hbit : ∀ q : ℕ, ((q : ℤ) % 2).toNat = q % 2 := fun q => by omega
  rwa [hbit] at h

end SplitWalk

end Rime.Sync.Turns
