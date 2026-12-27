import NV.Bounds.Specs
import Rime.Ptx.Attention
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Exp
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
- `forward_macs_gap`: a forward's multiply-adds (`forwardMacs`: every value part's CTA multiplies every tile's scores
  over its padded query heads, and `P · V` over its keys padded to whole steps and its part's columns) beside NV's
  `2 · scores · dim`: within `((Sq + bq - 1) / Sq) · ((Skv + bkv - 1) / Skv) · parts · (bkv · d + pvk · vpart) / (2 · bkv · dim)`
  (a factor of 1.5 for FP8 tiles of 16 keys, whose `P · V` takes 32);
- `plan_forward_macs`: the same of a forward plan with its tiles, its planned widths, its value parts and `prefillPvK`,
  against NV's term of the call;
- `causal_le`: under the causal mask a forward walks, for its query tile `i`, the tiles of keys up to that tile's last
  row (`causalKeyTiles`, as `cost::prefill_key_tiles` counts them): with `W` the queries its tiles cover, at most
  `W · (W + bq) / 2 + W · (bkv - 1)` scores a head, beside the `seq · (seq + 1) / 2` NV charges a causal head
  (`specs_attention_causal_macs`).

They count what the tiles multiply, not what an emitted kernel issues (a cut tile's masked scores are multiplied too).
-/

namespace Rime.AttentionWork

open Aeneas Aeneas.Std Result rime_ptx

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
  cases a
  subst h
  exact ⟨_, _, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))⟩

/-- The multiply-adds NV charges a causal attention: `2 · scores · dim`, the lower triangle of each head's scores with its
diagonal. -/
theorem specs_attention_causal_macs (p : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (h : a.causal = true) :
    ∃ scope reason,
      (NV.Bounds.Part.macs p a.name a.tensor a.tensorField).term (2 * (a.heads * (a.seq * (a.seq + 1) / 2)) * a.dim)
        scope reason ∈ (NV.Bounds.Specs.attention p a).terms := by
  cases a
  subst h
  exact ⟨_, _, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))⟩

/-- The multiply-adds a forward issues: each of the `parts` parts of the value head (a CTA each) multiplies every one of
its tiles' `bq × bkv` scores over `dcols` columns of the query and key heads, and `P · V` over the tile's keys padded
to `pvk` and its part's `vpart` columns. A Hopper CTA that takes every part (`hopper_value_warpgroups`) scores each
tile once, so that its multiply-adds are within these. -/
def forwardMacs (heads sq skv bq bkv pvk dcols vpart parts : ℕ) : ℕ :=
  heads * (tiles sq bq * tiles skv bkv) * (parts * (bq * (bkv * dcols + pvk * vpart)))

/-- **A forward's multiply-adds beside NV's floor**: `2 · bkv · dim · Sq · Skv` times them is at most
`(Sq + bq - 1) · (Skv + bkv - 1) · parts · (bkv · dcols + pvk · vpart)` times the `2 · heads · Sq · Skv · dim` NV charges
every exact attention, that is a ratio of `((Sq + bq - 1) / Sq) · ((Skv + bkv - 1) / Skv) · parts · (bkv · dcols +
pvk · vpart) / (2 · bkv · dim)`. -/
theorem forward_macs_gap (heads sq skv bq bkv pvk dcols vpart parts dim : ℕ) :
    2 * bkv * dim * sq * skv * forwardMacs heads sq skv bq bkv pvk dcols vpart parts ≤
      (sq + bq - 1) * (skv + bkv - 1) * (parts * (bkv * dcols + pvk * vpart)) * (2 * (heads * (sq * skv)) * dim) := by
  unfold forwardMacs
  have h := Nat.mul_le_mul (tiles_mul_le sq bq) (tiles_mul_le skv bkv)
  calc 2 * bkv * dim * sq * skv * (heads * (tiles sq bq * tiles skv bkv) * (parts * (bq * (bkv * dcols + pvk * vpart))))
      = tiles sq bq * bq * (tiles skv bkv * bkv) * (2 * dim * sq * skv * heads * (parts * (bkv * dcols + pvk * vpart))) := by
        ring
    _ ≤ (sq + bq - 1) * (skv + bkv - 1) * (2 * dim * sq * skv * heads * (parts * (bkv * dcols + pvk * vpart))) :=
        Nat.mul_le_mul_right _ h
    _ = (sq + bq - 1) * (skv + bkv - 1) * (parts * (bkv * dcols + pvk * vpart)) * (2 * (heads * (sq * skv)) * dim) := by
        ring

/-- **The gap of a forward plan Rime derives**, against NV's term of the call `a`. The call: a prefill forward of `req`
under the full mask (whose walk is every tile, as `forwardMacs` counts), its query, key and value heads `a.dim` wide,
over `a.seq` queries and keys of `batch × num_q_heads` heads, and `a` non-causal. Its plan from `derive_attention_plan`
has tiles of positive extents (`derive_attention_plan_sound`), and its multiply-adds, with its tiles, its heads as wide
as their tiles (`p.head_dim`), `valueParts` parts of `valuePart` columns and `P · V` over `prefillPvK` keys, are within
`forward_macs_gap` of the multiply-adds NV charges every exact attention of the call (`specs_attention_macs`). -/
theorem plan_forward_macs (req : codegen.attention.plan.AttentionPlanRequest) (facts : codegen.legalize.NvidiaTargetFacts)
    (p : codegen.attention.plan.AttentionLaunchPlan)
    (hplan : codegen.attention.plan.derive_attention_plan req facts = ok (.Ok p))
    (_hkind : req.kind = .PrefillForward) (_hmask : req.mask = .Full)
    (np : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (hcausal : a.causal = false)
    (hheads : req.batch.val * req.num_q_heads.val = a.heads) (hq : req.seq_q.val = a.seq) (hkv : req.seq_kv.val = a.seq)
    (_hd : req.head_dim.val = a.dim) (_hv : req.value_dim.val = a.dim) :
    0 < p.block_q.val ∧ 0 < p.block_kv.val ∧
      (∃ scope reason,
        (NV.Bounds.Part.macs np a.name a.tensor a.tensorField).term (2 * (a.heads * (a.seq * a.seq)) * a.dim) scope reason
          ∈ (NV.Bounds.Specs.attention np a).terms) ∧
      2 * p.block_kv.val * a.dim * a.seq * a.seq *
          forwardMacs (req.batch.val * req.num_q_heads.val) req.seq_q.val req.seq_kv.val p.block_q.val p.block_kv.val
            (Rime.Ptx.prefillPvK p.family false req.dtype p.block_kv.val) p.head_dim.val
            (Rime.Ptx.valuePart false p.value_dim.val) (Rime.Ptx.valueParts false p.value_dim.val) ≤
        (a.seq + p.block_q.val - 1) * (a.seq + p.block_kv.val - 1) *
          (Rime.Ptx.valueParts false p.value_dim.val *
            (p.block_kv.val * p.head_dim.val +
              Rime.Ptx.prefillPvK p.family false req.dtype p.block_kv.val * Rime.Ptx.valuePart false p.value_dim.val)) *
          (2 * (a.heads * (a.seq * a.seq)) * a.dim) := by
  have hs := Rime.Ptx.derive_attention_plan_sound req facts
  rw [hplan, WP.spec_ok] at hs
  obtain ⟨_, _, _, hok⟩ := hs
  obtain ⟨_, _, _, _, _, hbq, hbkv, _⟩ := hok
  refine ⟨hbq, hbkv, specs_attention_macs np a hcausal, ?_⟩
  rw [hheads, hq, hkv]
  exact forward_macs_gap _ _ _ _ _ _ _ _ _ _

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

/-- The output component differentiated by an output-only attention
backward. `gain` includes any fixed dropout draw and its rescaling.
Only the visible keys contribute to the denominator. -/
noncomputable def component (visible : Finset ℕ) (score gain value : ℕ → ℝ) : ℝ :=
  (∑ k ∈ visible, Real.exp (score k) * (gain k * value k)) /
    ∑ k ∈ visible, Real.exp (score k)

/-- The support test in the backward may use an interval larger than
the set admitted by the IDs or key bits. When it succeeds, any change
in the logits leaves the output unchanged, with exactly the indicated
linear map on the values. The empty row is zero by convention. -/
theorem short_component {lo hi : ℕ} (visible : Finset ℕ)
    (covers : ∀ k ∈ visible, lo ≤ k ∧ k < hi) (narrow : hi ≤ lo + 1)
    (score gain value : ℕ → ℝ) :
    component visible score gain value =
      (if lo ∈ visible then gain lo else 0) * value lo := by
  have unique : ∀ k ∈ visible, k = lo := by
    intro k hk
    obtain ⟨h₁, h₂⟩ := covers k hk
    omega
  by_cases present : lo ∈ visible
  · have eq : visible = {lo} := by
      ext k
      rw [Finset.mem_singleton]
      exact ⟨unique k, fun h => h.symm ▸ present⟩
    rw [ite_eq_left present, eq]
    simp only [component, Finset.sum_singleton]
    exact (div_eq_iff (Real.exp_ne_zero _)).mpr (mul_comm _ _)
  · have eq : visible = ∅ := by
      apply Finset.eq_empty_iff_forall_notMem.mpr
      intro k hk
      exact present ((unique k hk) ▸ hk)
    simp [component, eq]

/-- Every directional derivative of a short row is the value path
alone. The score path can include arbitrary changes of Q, K, bias
and the score transform. A log normalizer cotangent or a separate
source of normalization mass is outside this statement. -/
theorem output_only_pullback {lo hi : ℕ} (visible : Finset ℕ)
    (covers : ∀ k ∈ visible, lo ≤ k ∧ k < hi) (narrow : hi ≤ lo + 1)
    (score value : ℝ → ℕ → ℝ) (gain : ℕ → ℝ) (dy t dv : ℝ)
    (deriv : HasDerivAt (fun x => value x lo) dv t) :
    HasDerivAt (fun x => dy * component visible (score x) gain (value x))
      (dy * ((if lo ∈ visible then gain lo else 0) * dv)) t := by
  simp only [short_component visible covers narrow]
  exact (deriv.const_mul _).const_mul dy

end Rime.AttentionWork
