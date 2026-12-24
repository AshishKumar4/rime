import NV.Bounds.Specs
import Rime.Ptx.Attention
import Mathlib.Tactic

/-!
# What a Rime attention forward multiplies, beside NV's floor for every exact attention

`NV.Bounds.Specs.attention` charges every program of the classical attention class, `O = softmax(Q Kᵀ) V` of
`seq × dim` heads, `2 · scores · dim` multiply-adds on the tensor cores: each score a `dim`-wide dot product and each
output a sum of `dim`-wide products (`specs_attention_macs`, its term as NV states it). A Rime forward walks a head's
queries in tiles of `bq` rows, and each over the keys in tiles of `bkv`, multiplying every score of a tile it walks:
`tiledScores` scores, `(d + dv)` multiply-adds each. The theorems:

- `scores_le_tiled`: the tiles form every score of a head;
- `tiled_le`: and no more than `(Sq + bq - 1) · (Skv + bkv - 1)` of them;
- `tiled_macs_gap`: so, with heads `dim` wide, a forward's multiply-adds are within
  `((Sq + bq - 1) / Sq) · ((Skv + bkv - 1) / Skv)` of the `2 · scores · dim` NV charges every program of the class;
- `plan_macs_gap`: every forward plan `derive_attention_plan` returns walks tiles of positive extents, so the gap holds
  of its tiles;
- `causal_le`: under the causal mask a forward walks, for its query tile `i`, the tiles of keys up to that tile's last
  row (`causalKeyTiles`, as `cost::prefill_key_tiles` counts them): with `W` the queries its tiles cover, at most
  `W · (W + bq) / 2 + W · (bkv - 1)` scores a head, beside the `seq · (seq + 1) / 2` NV charges a causal head
  (`specs_attention_causal_macs`).

They count what the tiles multiply, not what an emitted kernel issues (a cut tile's masked scores are multiplied too).
-/

namespace Rime.AttentionWork

open Aeneas Aeneas.Std rime_ptx

/-- The tiles of `b` that cover `n`. -/
def tiles (n b : ℕ) : ℕ := (n + b - 1) / b

/-- The scores a forward's tiles form: each of `heads` heads' `tiles sq bq` tiles of queries over its
`tiles skv bkv` tiles of keys, every score of each. -/
def tiledScores (heads sq skv bq bkv : ℕ) : ℕ := heads * (tiles sq bq * bq) * (tiles skv bkv * bkv)

/-- The tiles of `b` cover `n`. -/
theorem le_tiles_mul (n b : ℕ) (hb : 0 < b) : n ≤ tiles n b * b := by
  unfold tiles
  have hdm := Nat.div_add_mod' (n + b - 1) b
  have hr := Nat.mod_lt (n + b - 1) hb
  generalize (n + b - 1) / b * b = m at hdm ⊢
  generalize (n + b - 1) % b = r at hdm hr
  omega

/-- And reach at most `b - 1` past it. -/
theorem tiles_mul_le (n b : ℕ) : tiles n b * b ≤ n + b - 1 := by
  unfold tiles
  have hdm := Nat.div_add_mod' (n + b - 1) b
  generalize (n + b - 1) / b * b = m at hdm ⊢
  generalize (n + b - 1) % b = r at hdm
  omega

/-- **The tiles form every score.** -/
theorem scores_le_tiled (heads sq skv bq bkv : ℕ) (hbq : 0 < bq) (hbkv : 0 < bkv) :
    heads * sq * skv ≤ tiledScores heads sq skv bq bkv := by
  unfold tiledScores
  exact Nat.mul_le_mul (Nat.mul_le_mul_left heads (le_tiles_mul sq bq hbq)) (le_tiles_mul skv bkv hbkv)

/-- **And at most a tile's rows and columns past them.** -/
theorem tiled_le (heads sq skv bq bkv : ℕ) :
    tiledScores heads sq skv bq bkv ≤ heads * (sq + bq - 1) * (skv + bkv - 1) := by
  unfold tiledScores
  exact Nat.mul_le_mul (Nat.mul_le_mul_left heads (tiles_mul_le sq bq)) (tiles_mul_le skv bkv)

/-- The multiply-adds NV charges every exact attention of the classical class on the tensor cores, among the terms of
`NV.Bounds.Specs.attention`: `2 · scores · dim`, every score of a non-causal head. -/
theorem specs_attention_macs (p : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (h : a.causal = false) :
    ∃ scope reason, (NV.Bounds.Part.macs p a.name a.tensor a.tensorField).term (2 * (a.heads * (a.seq * a.seq)) * a.dim)
      scope reason ∈ (NV.Bounds.Specs.attention p a).terms := by
  simp only [NV.Bounds.Specs.attention, h, Bool.false_eq_true, ↓reduceIte]
  exact ⟨_, _, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))⟩

/-- The multiply-adds NV charges a causal attention: `2 · scores · dim`, the lower triangle of each head's scores with its
diagonal. -/
theorem specs_attention_causal_macs (p : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (h : a.causal = true) :
    ∃ scope reason,
      (NV.Bounds.Part.macs p a.name a.tensor a.tensorField).term (2 * (a.heads * (a.seq * (a.seq + 1) / 2)) * a.dim)
        scope reason ∈ (NV.Bounds.Specs.attention p a).terms := by
  simp only [NV.Bounds.Specs.attention, h, ↓reduceIte]
  exact ⟨_, _, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))⟩

/-- **A forward's multiply-adds beside NV's floor.** Heads `dim` wide over `seq` queries and keys: the
`2 · tiledScores · dim` multiply-adds of a forward's tiles are at most
`((seq + bq - 1) / seq) · ((seq + bkv - 1) / seq)` times the `2 · heads · seq² · dim` NV charges. -/
theorem tiled_macs_gap (heads seq dim bq bkv : ℕ) (hseq : 0 < seq) :
    ((2 * tiledScores heads seq seq bq bkv * dim : ℕ) : ℚ) ≤
      ((seq + bq - 1 : ℕ) / seq : ℚ) * ((seq + bkv - 1 : ℕ) / seq : ℚ) * ((2 * (heads * (seq * seq)) * dim : ℕ) : ℚ) := by
  have hle := tiled_le heads seq seq bq bkv
  have hs : (seq : ℚ) ≠ 0 := by exact_mod_cast hseq.ne'
  have hcast : ((2 * tiledScores heads seq seq bq bkv * dim : ℕ) : ℚ)
      ≤ ((2 * (heads * (seq + bq - 1) * (seq + bkv - 1)) * dim : ℕ) : ℚ) := by
    exact_mod_cast Nat.mul_le_mul_right dim (Nat.mul_le_mul_left 2 hle)
  refine hcast.trans (le_of_eq ?_)
  push_cast
  field_simp
  ring

/-- **The gap holds of every forward plan Rime derives**: `derive_attention_plan`'s tiles have positive extents
(`AttentionPlanOk`), so they form every score, and the forward's multiply-adds are within the tiles' gap of NV's. -/
theorem plan_macs_gap (p : codegen.attention.plan.AttentionLaunchPlan)
    (req : codegen.attention.plan.AttentionPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (hok : Rime.Ptx.AttentionPlanOk p req facts) (heads seq dim : ℕ) (hseq : 0 < seq) :
    heads * seq * seq ≤ tiledScores heads seq seq p.block_q.val p.block_kv.val ∧
      ((2 * tiledScores heads seq seq p.block_q.val p.block_kv.val * dim : ℕ) : ℚ) ≤
        ((seq + p.block_q.val - 1 : ℕ) / seq : ℚ) * ((seq + p.block_kv.val - 1 : ℕ) / seq : ℚ) *
          ((2 * (heads * (seq * seq)) * dim : ℕ) : ℚ) := by
  obtain ⟨_, _, _, _, _, hbq, hbkv, _⟩ := hok
  exact ⟨scores_le_tiled heads seq seq _ _ hbq hbkv, tiled_macs_gap heads seq dim _ _ hseq⟩

/-- The tiles of keys a causal forward walks for its query tile `i`: those that hold a key of its rows, every key up to
its last row's (`cost::prefill_key_tiles`). -/
def causalKeyTiles (seq bq bkv i : ℕ) : ℕ := tiles (min seq ((i + 1) * bq)) bkv

/-- The scores a causal forward's tiles form over `heads` heads of `seq` queries and keys. -/
def causalScores (heads seq bq bkv : ℕ) : ℕ :=
  heads * (bq * bkv * ∑ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i)

/-- Twice a ramp's sum: `2 · ∑_{i < n} ((i + 1) · a + c) = n · (n + 1) · a + 2 · n · c`. -/
theorem two_sum_ramp (n a c : ℕ) : 2 * ∑ i ∈ Finset.range n, ((i + 1) * a + c) = n * (n + 1) * a + 2 * n * c := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, mul_add, ih]
    ring

/-- **A causal forward's tiles beside the triangle.** With `W = tiles seq bq · bq` the queries its tiles cover (at most
`seq + bq - 1`, `tiles_mul_le`), twice its scores are at most `heads · (W · (W + bq) + 2 · W · (bkv - 1))`. -/
theorem causal_le (heads seq bq bkv : ℕ) :
    2 * causalScores heads seq bq bkv ≤
      heads * (tiles seq bq * bq * (tiles seq bq * bq + bq) + 2 * (tiles seq bq * bq) * (bkv - 1)) := by
  unfold causalScores
  have hterm : ∀ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i * bkv ≤ (i + 1) * bq + (bkv - 1) := by
    intro i _
    unfold causalKeyTiles
    have h1 := tiles_mul_le (min seq ((i + 1) * bq)) bkv
    have h2 : min seq ((i + 1) * bq) ≤ (i + 1) * bq := min_le_right _ _
    omega
  have hsum : (∑ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i) * bkv ≤
      ∑ i ∈ Finset.range (tiles seq bq), ((i + 1) * bq + (bkv - 1)) := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum hterm
  have hramp := two_sum_ramp (tiles seq bq) bq (bkv - 1)
  calc 2 * (heads * (bq * bkv * ∑ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i))
      = heads * bq * (2 * ((∑ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i) * bkv)) := by ring
    _ ≤ heads * bq * (2 * ∑ i ∈ Finset.range (tiles seq bq), ((i + 1) * bq + (bkv - 1))) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_left 2 hsum)
    _ = heads * (tiles seq bq * bq * (tiles seq bq * bq + bq) + 2 * (tiles seq bq * bq) * (bkv - 1)) := by
        rw [hramp]
        ring

end Rime.AttentionWork
