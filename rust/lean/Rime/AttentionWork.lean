import NV.Bounds.Specs
import Rime.Optimality
import Rime.Ptx.Attention
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic

/-!
# What a Rime attention forward or backward multiplies, and its banded causal grid remap, beside NV's floor

`NV.Bounds.Specs.attention` charges every program of the classical attention class, `O = softmax(Q Kᵀ) V` of
`seq × dim` heads, `2 · scores · dim` multiply-adds on the tensor cores (`specs_attention_macs`,
`specs_attention_causal_macs`) and `⌈scores / 32⌉` MUFU `EX2` warp instructions (`specs_attention_mufu`).
The theorems:

- `scores_le_tiled`, `tiled_le`, `forward_macs_gap`, `plan_forward_macs`: full-mask forward coverage and MAC gap;
- `causal_scores_ge_triangle`, `causal_le`, `plan_causal_forward_macs`: causal forward covers every lower-triangle
  score and bounds its MACs against `NV.Bounds.Specs.attention` (both tensor-core MACs and MUFU `EX2`);
- `backward_one_pass_macs_gap`, `backward_two_pass_vs_one_pass`, `plan_backward_macs`: 1-pass (5 contractions:
  `S, dP, dV, dK, dQ`) vs 2-pass (`BackwardDq` + `Tcgen05PairedKeys64`, 7 contractions) MAC bounds and exact `7/5`
  recomputation ratio beside NV's floor;
- `causal_bwd_ge_triangle`, `causal_bwd_le`, `causal_bwd_eq_fwd_square`: KV-stationary causal backward covers every
  lower-triangle score, satisfies the dual tile bound, and matches forward exactly on aligned square tiles;
- `band_wave_floor`, `band_cta_wave_floor`, `band_partition_exact_sum`, `remapBand_bounds`, `unmapBand_bounds`,
  `unmapBand_remapBand`, `remapBand_unmapBand`: exact wave-floor optimality, balance, and bijection of the branchless
  L2-bounded causal band remap (`surface::balanced_l2_band_partition` / `emit_causal_tile_outer_remap_banded`);
- `attention_schedule_gap`: direct composition of `Rime.Optimality.kernel_gap` with `NV.Bounds.Specs.attention`.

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

/-! ## MUFU exponentials, causal coverage, backward MACs, and whole-schedule NV optimality -/

/-- The MUFU `EX2` warp-instruction term NV charges every classical causal attention (`NV.Bounds.Specs.attention`). -/
theorem specs_attention_causal_mufu (p : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (h : a.causal = true) :
    ∃ scope reason,
      (NV.Bounds.Part.pipeOf p "MUFU" #["EX2"]).term
        (NV.Bounds.cdiv (a.heads * (a.seq * (a.seq + 1) / 2)) 32)
        scope reason ∈ (NV.Bounds.Specs.attention p a).terms := by
  cases a
  subst h
  exact ⟨_, _, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_self ..))))⟩

private theorem sum_range_add_ico (f : ℕ → ℕ) {a b : ℕ} (hab : a ≤ b) :
    (∑ q ∈ Finset.range a, f q) + (∑ q ∈ Finset.Ico a b, f q) = ∑ q ∈ Finset.range b, f q := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst ha
    simp
  | succ b ih =>
    by_cases h : a ≤ b
    · rw [Finset.sum_Ico_succ_top h, ← Nat.add_assoc, ih h, Finset.sum_range_succ]
    · have ha : a = b + 1 := by omega
      subst ha
      simp

private theorem sum_ico_le_mul (f : ℕ → ℕ) {lo hi M : ℕ}
    (hf : ∀ q ∈ Finset.Ico lo hi, f q ≤ M) :
    ∑ q ∈ Finset.Ico lo hi, f q ≤ (hi - lo) * M := by
  calc ∑ q ∈ Finset.Ico lo hi, f q
      ≤ ∑ _q ∈ Finset.Ico lo hi, M := Finset.sum_le_sum hf
    _ = (Finset.Ico lo hi).card * M := by simp [Finset.sum_const, smul_eq_mul]
    _ = (hi - lo) * M := by rw [Nat.card_Ico]

private theorem sum_ico_min_range (f : ℕ → ℕ) (seq bq m : ℕ) :
    ∑ i ∈ Finset.range m, ∑ q ∈ Finset.Ico (min seq (i * bq)) (min seq ((i + 1) * bq)), f q =
      ∑ q ∈ Finset.range (min seq (m * bq)), f q := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ, ih]
    have hle : min seq (m * bq) ≤ min seq ((m + 1) * bq) :=
      min_le_min_left seq (Nat.mul_le_mul_right bq (Nat.le_succ m))
    exact sum_range_add_ico f hle

private theorem two_mul_sum_range_succ (n : ℕ) :
    2 * ∑ q ∈ Finset.range n, (q + 1) = n * (n + 1) := by
  have h := two_sum_ramp n 1 0
  simpa using h

private theorem sum_range_sub_eq (n : ℕ) :
    ∑ k ∈ Finset.range n, (n - k) = ∑ k ∈ Finset.range n, (k + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ]
    have hshift : ∑ k ∈ Finset.range n, (n + 1 - k) = (∑ k ∈ Finset.range n, (n - k)) + n := by
      calc ∑ k ∈ Finset.range n, (n + 1 - k)
          = ∑ k ∈ Finset.range n, ((n - k) + 1) := by
            refine Finset.sum_congr rfl fun k hk => ?_
            have hk' : k < n := Finset.mem_range.mp hk
            omega
        _ = (∑ k ∈ Finset.range n, (n - k)) + ∑ _k ∈ Finset.range n, 1 := Finset.sum_add_distrib
        _ = (∑ k ∈ Finset.range n, (n - k)) + n := by simp
    rw [hshift, ih]
    omega

/-- **A causal forward covers every lower-triangle score** (`seq · (seq + 1) / 2` per head). -/
theorem causal_scores_ge_triangle (heads seq bq bkv : ℕ) (hbq : 0 < bq) (hbkv : 0 < bkv) :
    heads * (seq * (seq + 1) / 2) ≤ causalScores heads seq bq bkv := by
  unfold causalScores
  apply Nat.mul_le_mul_left heads
  have hcov : seq ≤ tiles seq bq * bq := le_tiles_mul seq bq hbq
  have hmin : min seq (tiles seq bq * bq) = seq := min_eq_left hcov
  have htri : seq * (seq + 1) / 2 = ∑ q ∈ Finset.range seq, (q + 1) := by
    have h2 := two_mul_sum_range_succ seq
    omega
  rw [htri, ← hmin, ← sum_ico_min_range (fun q => q + 1) seq bq (tiles seq bq)]
  have hstep :
      ∑ i ∈ Finset.range (tiles seq bq),
          ∑ q ∈ Finset.Ico (min seq (i * bq)) (min seq ((i + 1) * bq)), (q + 1) ≤
        ∑ i ∈ Finset.range (tiles seq bq), bq * (bkv * causalKeyTiles seq bq bkv i) := by
    refine Finset.sum_le_sum fun i _ => ?_
    have hcard :
        ∑ q ∈ Finset.Ico (min seq (i * bq)) (min seq ((i + 1) * bq)), (q + 1) ≤
          (min seq ((i + 1) * bq) - min seq (i * bq)) * min seq ((i + 1) * bq) :=
      sum_ico_le_mul (fun q => q + 1) fun q hq => by
        have := (Finset.mem_Ico.mp hq).2
        omega
    have hwidth : min seq ((i + 1) * bq) - min seq (i * bq) ≤ bq := by
      have hmul : (i + 1) * bq = i * bq + bq := by ring
      rcases le_total seq (i * bq) with hle | hle
      · have hle' : seq ≤ (i + 1) * bq := by omega
        rw [min_eq_left hle, min_eq_left hle']
        omega
      · rw [min_eq_right hle]
        have htop : min seq ((i + 1) * bq) ≤ (i + 1) * bq := min_le_right _ _
        omega
    have hkeys : min seq ((i + 1) * bq) ≤ bkv * causalKeyTiles seq bq bkv i := by
      rw [Nat.mul_comm]
      exact le_tiles_mul (min seq ((i + 1) * bq)) bkv hbkv
    exact hcard.trans (Nat.mul_le_mul hwidth hkeys)
  calc ∑ i ∈ Finset.range (tiles seq bq),
          ∑ q ∈ Finset.Ico (min seq (i * bq)) (min seq ((i + 1) * bq)), (q + 1)
      ≤ ∑ i ∈ Finset.range (tiles seq bq), bq * (bkv * causalKeyTiles seq bq bkv i) := hstep
    _ = bq * bkv * ∑ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by ring

/-- Multiply-adds issued by a causal prefill forward across its walked tiles (`causalKeyTiles`). -/
def causalForwardMacs (heads seq bq bkv pvk dcols vpart parts : ℕ) : ℕ :=
  heads * (∑ i ∈ Finset.range (tiles seq bq), causalKeyTiles seq bq bkv i) *
    (parts * (bq * (bkv * dcols + pvk * vpart)))

/-- Upper bound on causal forward MACs from `causal_le`. -/
theorem causal_forward_macs_le (heads seq bq bkv pvk dcols vpart parts : ℕ) :
    2 * bkv * causalForwardMacs heads seq bq bkv pvk dcols vpart parts ≤
      heads * (tiles seq bq * bq * (tiles seq bq * bq + bq) + 2 * (tiles seq bq * bq) * (bkv - 1)) *
        (parts * (bkv * dcols + pvk * vpart)) := by
  have h := causal_le heads seq bq bkv
  calc 2 * bkv * causalForwardMacs heads seq bq bkv pvk dcols vpart parts
      = 2 * causalScores heads seq bq bkv * (parts * (bkv * dcols + pvk * vpart)) := by
        unfold causalForwardMacs causalScores
        ring
    _ ≤ heads * (tiles seq bq * bq * (tiles seq bq * bq + bq) + 2 * (tiles seq bq * bq) * (bkv - 1)) *
          (parts * (bkv * dcols + pvk * vpart)) :=
        Nat.mul_le_mul_right _ h

/-- **Causal forward plan certification against `NV.Bounds.Specs.attention`** (`a.causal = true`):
certifies positive tile extents, links both NV's causal MACs and MUFU `EX2` terms, proves every
lower-triangle score is covered (`causal_scores_ge_triangle`), and bounds causal forward MACs. -/
theorem plan_causal_forward_macs (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (p : codegen.attention.plan.AttentionLaunchPlan)
    (hplan : codegen.attention.plan.derive_attention_plan req facts = ok (.Ok p))
    (_hkind : req.kind = .PrefillForward) (_hmask : req.mask = .Causal)
    (np : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (hcausal : a.causal = true)
    (hheads : req.batch.val * req.num_q_heads.val = a.heads) (hq : req.seq_q.val = a.seq)
    (_hkv : req.seq_kv.val = a.seq) (_hd : req.head_dim.val = a.dim) (_hv : req.value_dim.val = a.dim) :
    0 < p.block_q.val ∧ 0 < p.block_kv.val ∧
      (∃ scope reason,
        (NV.Bounds.Part.macs np a.name a.tensor a.tensorField).term
          (2 * (a.heads * (a.seq * (a.seq + 1) / 2)) * a.dim) scope reason
          ∈ (NV.Bounds.Specs.attention np a).terms) ∧
      (∃ scope reason,
        (NV.Bounds.Part.pipeOf np "MUFU" #["EX2"]).term
          (NV.Bounds.cdiv (a.heads * (a.seq * (a.seq + 1) / 2)) 32) scope reason
          ∈ (NV.Bounds.Specs.attention np a).terms) ∧
      a.heads * (a.seq * (a.seq + 1) / 2) ≤
        causalScores (req.batch.val * req.num_q_heads.val) req.seq_q.val p.block_q.val p.block_kv.val ∧
      2 * p.block_kv.val *
          causalForwardMacs (req.batch.val * req.num_q_heads.val) req.seq_q.val p.block_q.val p.block_kv.val
            (Rime.Ptx.prefillPvK p.family false req.dtype p.block_kv.val) p.head_dim.val
            (Rime.Ptx.valuePart false p.value_dim.val) (Rime.Ptx.valueParts false p.value_dim.val) ≤
        a.heads *
          (tiles a.seq p.block_q.val * p.block_q.val * (tiles a.seq p.block_q.val * p.block_q.val + p.block_q.val) +
            2 * (tiles a.seq p.block_q.val * p.block_q.val) * (p.block_kv.val - 1)) *
          (Rime.Ptx.valueParts false p.value_dim.val *
            (p.block_kv.val * p.head_dim.val +
              Rime.Ptx.prefillPvK p.family false req.dtype p.block_kv.val *
                Rime.Ptx.valuePart false p.value_dim.val)) := by
  have hs := Rime.Ptx.derive_attention_plan_sound req facts
  rw [hplan, WP.spec_ok] at hs
  obtain ⟨_, _, _, hok⟩ := hs
  obtain ⟨_, _, _, _, _, hbq, hbkv, _⟩ := hok
  refine ⟨hbq, hbkv, specs_attention_causal_macs np a hcausal, specs_attention_causal_mufu np a hcausal, ?_, ?_⟩
  · rw [hheads, hq]
    exact causal_scores_ge_triangle a.heads a.seq p.block_q.val p.block_kv.val hbq hbkv
  · rw [hheads, hq]
    exact causal_forward_macs_le a.heads a.seq p.block_q.val p.block_kv.val _ _ _ _

/-- Multiply-adds of a 1-pass attention backward (`S`, `dP`, `dV`, `dK`, `dQ`: `3·d + 2·dv` per score). -/
def backwardOnePassMacs (heads sq skv bq bkv dcols dvcols : ℕ) : ℕ :=
  tiledScores heads sq skv bq bkv * (3 * dcols + 2 * dvcols)

/-- Multiply-adds of a 2-pass attention backward (`BackwardDq`: `S, dP, dQ`; `Tcgen05PairedKeys64`/`dKV`:
`S, dP, dV, dK`), trading `+2` recomputed contractions (`S, dP`) for zero `dQ` global atomics. -/
def backwardTwoPassMacs (heads sq skv bq1 bkv1 bq2 bkv2 dcols dvcols : ℕ) : ℕ :=
  tiledScores heads sq skv bq1 bkv1 * (2 * dcols + dvcols) +
    tiledScores heads sq skv bq2 bkv2 * (2 * dcols + 2 * dvcols)

/-- **1-pass backward MACs beside NV's forward floor**: ratio `((Sq+bq-1)/Sq)·((Skv+bkv-1)/Skv)·(3d+2dv)/(2·dim)`
(exact `5/2 = 2.5×` for unpadded `d = dv = dim`). -/
theorem backward_one_pass_macs_gap (heads sq skv bq bkv dcols dvcols dim : ℕ) :
    2 * dim * sq * skv * backwardOnePassMacs heads sq skv bq bkv dcols dvcols ≤
      (sq + bq - 1) * (skv + bkv - 1) * (3 * dcols + 2 * dvcols) * (2 * (heads * (sq * skv)) * dim) := by
  unfold backwardOnePassMacs
  have h := tiled_le heads sq skv bq bkv
  calc 2 * dim * sq * skv * (tiledScores heads sq skv bq bkv * (3 * dcols + 2 * dvcols))
      = tiledScores heads sq skv bq bkv * (2 * dim * sq * skv * (3 * dcols + 2 * dvcols)) := by ring
    _ ≤ heads * (sq + bq - 1) * (skv + bkv - 1) * (2 * dim * sq * skv * (3 * dcols + 2 * dvcols)) :=
        Nat.mul_le_mul_right _ h
    _ = (sq + bq - 1) * (skv + bkv - 1) * (3 * dcols + 2 * dvcols) * (2 * (heads * (sq * skv)) * dim) := by
        ring

/-- **Exact 2-pass vs 1-pass MAC ratio** (`7 / 5 = 1.4×` when both passes match tiles and `dcols = dvcols`). -/
theorem backward_two_pass_vs_one_pass (heads sq skv bq bkv d : ℕ) :
    5 * backwardTwoPassMacs heads sq skv bq bkv bq bkv d d =
      7 * backwardOnePassMacs heads sq skv bq bkv d d := by
  unfold backwardTwoPassMacs backwardOnePassMacs
  ring

/-- **Backward plan MAC certification against `NV.Bounds.Specs.attention`** (`req.kind = .PrefillBackward`). -/
theorem plan_backward_macs (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (p : codegen.attention.plan.AttentionLaunchPlan)
    (hplan : codegen.attention.plan.derive_attention_plan req facts = ok (.Ok p))
    (_hkind : req.kind = .PrefillBackward) (_hmask : req.mask = .Full)
    (np : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (hcausal : a.causal = false)
    (hheads : req.batch.val * req.num_q_heads.val = a.heads) (hq : req.seq_q.val = a.seq)
    (hkv : req.seq_kv.val = a.seq) (_hd : req.head_dim.val = a.dim) (_hv : req.value_dim.val = a.dim) :
    0 < p.block_q.val ∧ 0 < p.block_kv.val ∧
      (∃ scope reason,
        (NV.Bounds.Part.macs np a.name a.tensor a.tensorField).term (2 * (a.heads * (a.seq * a.seq)) * a.dim)
          scope reason ∈ (NV.Bounds.Specs.attention np a).terms) ∧
      2 * a.dim * a.seq * a.seq *
          backwardOnePassMacs (req.batch.val * req.num_q_heads.val) req.seq_q.val req.seq_kv.val
            p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val ≤
        (a.seq + p.block_q.val - 1) * (a.seq + p.block_kv.val - 1) *
          (3 * p.head_dim.val + 2 * p.value_dim.val) * (2 * (a.heads * (a.seq * a.seq)) * a.dim) := by
  have hs := Rime.Ptx.derive_attention_plan_sound req facts
  rw [hplan, WP.spec_ok] at hs
  obtain ⟨_, _, _, hok⟩ := hs
  obtain ⟨_, _, _, _, _, hbq, hbkv, _⟩ := hok
  refine ⟨hbq, hbkv, specs_attention_macs np a hcausal, ?_⟩
  rw [hheads, hq, hkv]
  exact backward_one_pass_macs_gap a.heads a.seq a.seq p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val a.dim

/-- Query tiles walked by key tile `j` in KV-stationary causal backward (`cost::prefill_query_tiles`). -/
def causalQueryTiles (seq bq bkv j : ℕ) : ℕ := tiles seq bq - (j * bkv) / bq

/-- Scores formed by KV-stationary causal backward across `heads` heads of `seq` queries and keys. -/
def causalBwdScores (heads seq bq bkv : ℕ) : ℕ :=
  heads * (bq * bkv * ∑ j ∈ Finset.range (tiles seq bkv), causalQueryTiles seq bq bkv j)

/-- **KV-stationary causal backward covers every lower-triangle score** (`seq · (seq + 1) / 2` per head). -/
theorem causal_bwd_ge_triangle (heads seq bq bkv : ℕ) (hbq : 0 < bq) (hbkv : 0 < bkv) :
    heads * (seq * (seq + 1) / 2) ≤ causalBwdScores heads seq bq bkv := by
  unfold causalBwdScores
  apply Nat.mul_le_mul_left heads
  have hcov_kv : seq ≤ tiles seq bkv * bkv := le_tiles_mul seq bkv hbkv
  have hmin : min seq (tiles seq bkv * bkv) = seq := min_eq_left hcov_kv
  have htri : seq * (seq + 1) / 2 = ∑ k ∈ Finset.range seq, (seq - k) := by
    rw [sum_range_sub_eq]
    have h2 := two_mul_sum_range_succ seq
    omega
  rw [htri, ← hmin, ← sum_ico_min_range (fun k => seq - k) seq bkv (tiles seq bkv)]
  have hstep :
      ∑ j ∈ Finset.range (tiles seq bkv),
          ∑ k ∈ Finset.Ico (min seq (j * bkv)) (min seq ((j + 1) * bkv)), (seq - k) ≤
        ∑ j ∈ Finset.range (tiles seq bkv), bkv * (bq * causalQueryTiles seq bq bkv j) := by
    refine Finset.sum_le_sum fun j _ => ?_
    have hcard :
        ∑ k ∈ Finset.Ico (min seq (j * bkv)) (min seq ((j + 1) * bkv)), (seq - k) ≤
          (min seq ((j + 1) * bkv) - min seq (j * bkv)) * (seq - min seq (j * bkv)) :=
      sum_ico_le_mul (fun k => seq - k) fun k hk => by
        have := (Finset.mem_Ico.mp hk).1
        omega
    have hwidth : min seq ((j + 1) * bkv) - min seq (j * bkv) ≤ bkv := by
      have hmul : (j + 1) * bkv = j * bkv + bkv := by ring
      rcases le_total seq (j * bkv) with hle | hle
      · have hle' : seq ≤ (j + 1) * bkv := by omega
        rw [min_eq_left hle, min_eq_left hle']
        omega
      · rw [min_eq_right hle]
        have htop : min seq ((j + 1) * bkv) ≤ (j + 1) * bkv := min_le_right _ _
        omega
    have hrows : seq - min seq (j * bkv) ≤ bq * causalQueryTiles seq bq bkv j := by
      rcases le_total seq (j * bkv) with hle | hle
      · rw [min_eq_left hle]
        omega
      · rw [min_eq_right hle]
        unfold causalQueryTiles
        have hcov_q : seq ≤ tiles seq bq * bq := le_tiles_mul seq bq hbq
        have hdiv_le : (j * bkv) / bq * bq ≤ j * bkv := Nat.div_mul_le_self (j * bkv) bq
        rw [Nat.mul_comm bq, Nat.sub_mul]
        omega
    exact hcard.trans (Nat.mul_le_mul hwidth hrows)
  calc ∑ j ∈ Finset.range (tiles seq bkv),
          ∑ k ∈ Finset.Ico (min seq (j * bkv)) (min seq ((j + 1) * bkv)), (seq - k)
      ≤ ∑ j ∈ Finset.range (tiles seq bkv), bkv * (bq * causalQueryTiles seq bq bkv j) := hstep
    _ = bq * bkv * ∑ j ∈ Finset.range (tiles seq bkv), causalQueryTiles seq bq bkv j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring

/-- **Upper bound on KV-stationary causal backward scores** (`W_kv = tiles seq bkv · bkv`). -/
theorem causal_bwd_le (heads seq bq bkv : ℕ) (hbq : 0 < bq) (hbkv : 0 < bkv) :
    2 * causalBwdScores heads seq bq bkv ≤
      heads * (tiles seq bkv * bkv * (tiles seq bkv * bkv + bkv) + 4 * (tiles seq bkv * bkv) * (bq - 1)) := by
  unfold causalBwdScores
  have hcov_kv : seq ≤ tiles seq bkv * bkv := le_tiles_mul seq bkv hbkv
  have hq_ub : tiles seq bq * bq ≤ tiles seq bkv * bkv + (bq - 1) := by
    have := tiles_mul_le seq bq
    omega
  have hterm : ∀ j ∈ Finset.range (tiles seq bkv),
      causalQueryTiles seq bq bkv j * bq ≤ (tiles seq bkv - j) * bkv + 2 * (bq - 1) := by
    intro j hj
    have hj_lt : j < tiles seq bkv := Finset.mem_range.mp hj
    unfold causalQueryTiles
    rw [Nat.sub_mul]
    have hdm := Nat.div_add_mod' (j * bkv) bq
    have hmod := Nat.mod_lt (j * bkv) hbq
    have hsub : (tiles seq bkv - j) * bkv = tiles seq bkv * bkv - j * bkv := Nat.sub_mul _ _ _
    have hj_le : j * bkv ≤ tiles seq bkv * bkv := Nat.mul_le_mul_right bkv (Nat.le_of_lt hj_lt)
    omega
  have hsum : (∑ j ∈ Finset.range (tiles seq bkv), causalQueryTiles seq bq bkv j) * bq ≤
      ∑ j ∈ Finset.range (tiles seq bkv), ((tiles seq bkv - j) * bkv + 2 * (bq - 1)) := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum hterm
  have hsum_eq :
      ∑ j ∈ Finset.range (tiles seq bkv), ((tiles seq bkv - j) * bkv + 2 * (bq - 1)) =
        (∑ j ∈ Finset.range (tiles seq bkv), (tiles seq bkv - j)) * bkv +
          tiles seq bkv * (2 * (bq - 1)) := by
    rw [Finset.sum_add_distrib, ← Finset.sum_mul]
    simp [Finset.sum_const, smul_eq_mul]
  have h2sum : 2 * ∑ j ∈ Finset.range (tiles seq bkv), (tiles seq bkv - j) =
      tiles seq bkv * (tiles seq bkv + 1) := by
    rw [sum_range_sub_eq]
    exact two_mul_sum_range_succ (tiles seq bkv)
  calc 2 * (heads * (bq * bkv * ∑ j ∈ Finset.range (tiles seq bkv), causalQueryTiles seq bq bkv j))
      = heads * bkv * (2 * ((∑ j ∈ Finset.range (tiles seq bkv), causalQueryTiles seq bq bkv j) * bq)) := by ring
    _ ≤ heads * bkv * (2 * ∑ j ∈ Finset.range (tiles seq bkv), ((tiles seq bkv - j) * bkv + 2 * (bq - 1))) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_left 2 hsum)
    _ = heads * bkv * ((2 * ∑ j ∈ Finset.range (tiles seq bkv), (tiles seq bkv - j)) * bkv +
          4 * tiles seq bkv * (bq - 1)) := by
        rw [hsum_eq]
        ring
    _ = heads * (tiles seq bkv * bkv * (tiles seq bkv * bkv + bkv) + 4 * (tiles seq bkv * bkv) * (bq - 1)) := by
        rw [h2sum]
        ring

private theorem pack_lt {a b c d : ℕ} (ha : a < c) (hb : b < d) : a * d + b < c * d := by
  have h1 : (a + 1) * d ≤ c * d := Nat.mul_le_mul_right d ha
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

private theorem pack_div {a b d : ℕ} (hb : b < d) : (a * d + b) / d = a := by
  rw [Nat.mul_comm a d, Nat.mul_add_div (Nat.zero_lt_of_lt hb), Nat.div_eq_of_lt hb, Nat.add_zero]

private theorem pack_mod {a b d : ℕ} (hb : b < d) : (a * d + b) % d = b := by
  rw [Nat.mul_comm a d, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]

private theorem div_lt_of_lt_mul_right {m n d : ℕ} (h : m < n * d) : m / d < n := by
  have hdm := Nat.div_add_mod' m d
  by_contra hge
  have hle : n ≤ m / d := Nat.le_of_not_lt hge
  have hmul : n * d ≤ m / d * d := Nat.mul_le_mul_right d hle
  omega

/-- Exact tile count on aligned multiples: `tiles (n * b) b = n` for `b > 0`. -/
theorem tiles_mul_exact (n b : ℕ) (hb : 0 < b) : tiles (n * b) b = n := by
  unfold tiles
  have hsub : n * b + b - 1 = n * b + (b - 1) := by omega
  rw [hsub]
  exact pack_div (by omega)

/-- **Forward/backward causal score symmetry on aligned square tiles** (`seq = n · b`). -/
theorem causal_bwd_eq_fwd_square (heads n b : ℕ) (hb : 0 < b) :
    causalBwdScores heads (n * b) b b = causalScores heads (n * b) b b := by
  unfold causalBwdScores causalScores
  rw [tiles_mul_exact n b hb]
  have hfwd : ∑ i ∈ Finset.range n, causalKeyTiles (n * b) b b i = ∑ i ∈ Finset.range n, (i + 1) := by
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi_lt : i < n := Finset.mem_range.mp hi
    unfold causalKeyTiles
    have hle : (i + 1) * b ≤ n * b := Nat.mul_le_mul_right b hi_lt
    rw [min_eq_right hle, tiles_mul_exact (i + 1) b hb]
  have hbwd : ∑ j ∈ Finset.range n, causalQueryTiles (n * b) b b j = ∑ j ∈ Finset.range n, (n - j) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold causalQueryTiles
    rw [tiles_mul_exact n b hb, Nat.mul_div_cancel j hb]
  rw [hfwd, hbwd, sum_range_sub_eq]

/-! ## L2-bounded balanced causal band partition (`surface.rs`) wave-floor and bijection theorems -/

/-- Band count chosen by `surface::balanced_l2_band_partition`: capped by `⌊kvGroups / minK⌋`
so no band (including the final band) can drop below the SM wave floor `minK`. -/
def bandCount (kvGroups minK l2Bands : ℕ) : ℕ :=
  min (max l2Bands 1) (max (kvGroups / minK) 1)

/-- Every band in the partition holds at least `minK` KV groups (`q = kvGroups / B ≥ minK`). -/
theorem band_wave_floor (kvGroups minK l2Bands : ℕ) (hmin : 1 ≤ minK) (hle : minK ≤ kvGroups) :
    minK ≤ kvGroups / bandCount kvGroups minK l2Bands := by
  have hdiv_ge1 : 1 ≤ kvGroups / minK := Nat.div_pos hle hmin
  have hB_pos : 0 < bandCount kvGroups minK l2Bands := by
    unfold bandCount
    omega
  have hB_le : bandCount kvGroups minK l2Bands ≤ kvGroups / minK := by
    unfold bandCount
    omega
  have hmul : bandCount kvGroups minK l2Bands * minK ≤ kvGroups := by
    have h1 := Nat.mul_le_mul_right minK hB_le
    have h2 := Nat.div_mul_le_self kvGroups minK
    exact h1.trans h2
  exact (Nat.le_div_iff_mul_le hB_pos).mpr (by rw [Nat.mul_comm]; exact hmul)

/-- When `minK = ⌈minBandCtas / T⌉ ≤ kvGroups`, every band launches at least `minBandCtas` CTAs. -/
theorem band_cta_wave_floor (kvGroups minBandCtas T l2Bands : ℕ)
    (hT : 0 < T) (hmin_pos : 1 ≤ tiles minBandCtas T) (hle : tiles minBandCtas T ≤ kvGroups) :
    minBandCtas ≤ (kvGroups / bandCount kvGroups (tiles minBandCtas T) l2Bands) * T := by
  have hf := band_wave_floor kvGroups (tiles minBandCtas T) l2Bands hmin_pos hle
  exact (le_tiles_mul minBandCtas T hT).trans (Nat.mul_le_mul_right T hf)

/-- Balanced `[q+1, ..., q]` division sums to exactly `kvGroups` (`rem` bands of `q+1`, `B-rem` of `q`). -/
theorem band_partition_exact_sum (kvGroups B : ℕ) (hB : 0 < B) :
    (kvGroups % B) * (kvGroups / B + 1) + (B - kvGroups % B) * (kvGroups / B) = kvGroups := by
  have hdm := Nat.mod_add_div kvGroups B
  have hrem_le : kvGroups % B ≤ B := Nat.le_of_lt (Nat.mod_lt kvGroups hB)
  have hsub : (B - kvGroups % B) * (kvGroups / B) = B * (kvGroups / B) - (kvGroups % B) * (kvGroups / B) :=
    Nat.sub_mul _ _ _
  have hmul_le : (kvGroups % B) * (kvGroups / B) ≤ B * (kvGroups / B) :=
    Nat.mul_le_mul_right _ hrem_le
  rw [Nat.mul_add, Nat.mul_one, hsub]
  omega

/-- Forward CTA-to-`(tile, copy)` map emitted by `surface::emit_causal_tile_outer_remap_banded`. -/
def remapBand (T kvGroups B lin : ℕ) : ℕ × ℕ :=
  let q := kvGroups / B
  let rem := kvGroups % B
  let hiW := q + 1
  let hiCtas := rem * hiW * T
  if lin < hiCtas then
    let band := lin / (hiW * T)
    let remIn := lin % (hiW * T)
    (remIn / hiW, band * hiW + remIn % hiW)
  else
    let adj := lin - hiCtas
    let band := adj / (q * T)
    let remIn := adj % (q * T)
    (remIn / q, rem * hiW + band * q + remIn % q)

/-- Inverse `(tile, copy)`-to-CTA map for `remapBand`. -/
def unmapBand (T kvGroups B tile copy : ℕ) : ℕ :=
  let q := kvGroups / B
  let rem := kvGroups % B
  let hiW := q + 1
  let hiCopies := rem * hiW
  if copy < hiCopies then
    let band := copy / hiW
    let localCopy := copy % hiW
    band * (hiW * T) + tile * hiW + localCopy
  else
    let adjCopy := copy - hiCopies
    let band := adjCopy / q
    let localCopy := adjCopy % q
    rem * hiW * T + band * (q * T) + tile * q + localCopy

/-- Every CTA index `lin < kvGroups * T` maps into valid `(tile < T, copy < kvGroups)`. -/
theorem remapBand_bounds (T kvGroups B lin : ℕ)
    (hT : 0 < T) (hB : 0 < B) (hB_le : B ≤ kvGroups) (hlin : lin < kvGroups * T) :
    (remapBand T kvGroups B lin).1 < T ∧ (remapBand T kvGroups B lin).2 < kvGroups := by
  unfold remapBand
  dsimp only
  set q := kvGroups / B
  set rem := kvGroups % B
  set hiW := q + 1
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := by omega
  have hsum : rem * hiW + (B - rem) * q = kvGroups := band_partition_exact_sum kvGroups B hB
  split_ifs with hlt
  · dsimp only
    have hhiT : 0 < hiW * T := Nat.mul_pos hhiW hT
    have hband : lin / (hiW * T) < rem :=
      div_lt_of_lt_mul_right (by simpa [Nat.mul_assoc] using hlt)
    have hremIn : lin % (hiW * T) < hiW * T := Nat.mod_lt lin hhiT
    have htile : lin % (hiW * T) / hiW < T :=
      div_lt_of_lt_mul_right (by rwa [Nat.mul_comm] at hremIn)
    have hloc : lin % (hiW * T) % hiW < hiW := Nat.mod_lt _ hhiW
    have hcopy_hi : lin / (hiW * T) * hiW + lin % (hiW * T) % hiW < rem * hiW := pack_lt hband hloc
    exact ⟨htile, by omega⟩
  · dsimp only
    have hqT : 0 < q * T := Nat.mul_pos hq hT
    have htot : rem * hiW * T + (B - rem) * (q * T) = kvGroups * T := by
      have := congrArg (· * T) hsum
      simpa [Nat.add_mul, Nat.mul_assoc] using this
    have hadj : lin - rem * hiW * T < (B - rem) * (q * T) := by omega
    have hband : (lin - rem * hiW * T) / (q * T) < B - rem := div_lt_of_lt_mul_right hadj
    have hremIn : (lin - rem * hiW * T) % (q * T) < q * T := Nat.mod_lt _ hqT
    have htile : (lin - rem * hiW * T) % (q * T) / q < T :=
      div_lt_of_lt_mul_right (by rwa [Nat.mul_comm] at hremIn)
    have hloc : (lin - rem * hiW * T) % (q * T) % q < q := Nat.mod_lt _ hq
    have hcopy_lo : (lin - rem * hiW * T) / (q * T) * q + (lin - rem * hiW * T) % (q * T) % q < (B - rem) * q :=
      pack_lt hband hloc
    exact ⟨htile, by omega⟩

/-- Every valid `(tile < T, copy < kvGroups)` maps to a valid CTA index `< kvGroups * T`. -/
theorem unmapBand_bounds (T kvGroups B tile copy : ℕ)
    (hT : 0 < T) (hB : 0 < B) (hB_le : B ≤ kvGroups) (htile : tile < T) (hcopy : copy < kvGroups) :
    unmapBand T kvGroups B tile copy < kvGroups * T := by
  unfold unmapBand
  dsimp only
  set q := kvGroups / B
  set rem := kvGroups % B
  set hiW := q + 1
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := by omega
  have hsum : rem * hiW + (B - rem) * q = kvGroups := band_partition_exact_sum kvGroups B hB
  have htot : rem * hiW * T + (B - rem) * (q * T) = kvGroups * T := by
    have := congrArg (· * T) hsum
    simpa [Nat.add_mul, Nat.mul_assoc] using this
  split_ifs with hlt
  · have hband : copy / hiW < rem := div_lt_of_lt_mul_right hlt
    have hloc : copy % hiW < hiW := Nat.mod_lt copy hhiW
    have hinner : tile * hiW + copy % hiW < hiW * T := by
      rw [Nat.mul_comm hiW T]
      exact pack_lt htile hloc
    have hlin : copy / hiW * (hiW * T) + (tile * hiW + copy % hiW) < rem * (hiW * T) :=
      pack_lt hband hinner
    have : rem * (hiW * T) = rem * hiW * T := by ring
    omega
  · have hadj : copy - rem * hiW < (B - rem) * q := by omega
    have hband : (copy - rem * hiW) / q < B - rem := div_lt_of_lt_mul_right hadj
    have hloc : (copy - rem * hiW) % q < q := Nat.mod_lt _ hq
    have hinner : tile * q + (copy - rem * hiW) % q < q * T := by
      rw [Nat.mul_comm q T]
      exact pack_lt htile hloc
    have hlin : (copy - rem * hiW) / q * (q * T) + (tile * q + (copy - rem * hiW) % q) < (B - rem) * (q * T) :=
      pack_lt hband hinner
    omega

/-- Left inverse: `unmapBand (remapBand lin) = lin` (proves `remapBand` is injective: zero duplicate CTAs). -/
theorem unmapBand_remapBand (T kvGroups B lin : ℕ)
    (hT : 0 < T) (hB : 0 < B) (hB_le : B ≤ kvGroups) (hlin : lin < kvGroups * T) :
    unmapBand T kvGroups B (remapBand T kvGroups B lin).1 (remapBand T kvGroups B lin).2 = lin := by
  unfold remapBand
  dsimp only
  set q := kvGroups / B
  set rem := kvGroups % B
  set hiW := q + 1
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := by omega
  have hsum : rem * hiW + (B - rem) * q = kvGroups := band_partition_exact_sum kvGroups B hB
  split_ifs with hlt
  · dsimp only
    unfold unmapBand
    dsimp only
    simp only [show kvGroups / B = q from rfl, show kvGroups % B = rem from rfl, show q + 1 = hiW from rfl]
    have hhiT : 0 < hiW * T := Nat.mul_pos hhiW hT
    have hband : lin / (hiW * T) < rem :=
      div_lt_of_lt_mul_right (by simpa [Nat.mul_assoc] using hlt)
    have hloc : lin % (hiW * T) % hiW < hiW := Nat.mod_lt _ hhiW
    have hcopy_lt : lin / (hiW * T) * hiW + lin % (hiW * T) % hiW < rem * hiW := pack_lt hband hloc
    simp only [hcopy_lt, ↓reduceIte]
    rw [pack_div hloc, pack_mod hloc]
    have h1 := Nat.div_add_mod' (lin % (hiW * T)) hiW
    have h2 := Nat.div_add_mod' lin (hiW * T)
    omega
  · dsimp only
    unfold unmapBand
    dsimp only
    simp only [show kvGroups / B = q from rfl, show kvGroups % B = rem from rfl, show q + 1 = hiW from rfl]
    have hcopy_ge : ¬ (rem * hiW + (lin - rem * hiW * T) / (q * T) * q + (lin - rem * hiW * T) % (q * T) % q < rem * hiW) := by
      omega
    simp only [hcopy_ge, ↓reduceIte]
    have hsub_copy :
        rem * hiW + (lin - rem * hiW * T) / (q * T) * q + (lin - rem * hiW * T) % (q * T) % q - rem * hiW =
          (lin - rem * hiW * T) / (q * T) * q + (lin - rem * hiW * T) % (q * T) % q := by omega
    rw [hsub_copy]
    have hloc : (lin - rem * hiW * T) % (q * T) % q < q := Nat.mod_lt _ hq
    rw [pack_div hloc, pack_mod hloc]
    have h1 := Nat.div_add_mod' ((lin - rem * hiW * T) % (q * T)) q
    have h2 := Nat.div_add_mod' (lin - rem * hiW * T) (q * T)
    omega

/-- Right inverse: `remapBand (unmapBand tile copy) = (tile, copy)` (proves `remapBand` is surjective: zero dropped tiles). -/
theorem remapBand_unmapBand (T kvGroups B tile copy : ℕ)
    (hT : 0 < T) (hB : 0 < B) (hB_le : B ≤ kvGroups) (htile : tile < T) (hcopy : copy < kvGroups) :
    remapBand T kvGroups B (unmapBand T kvGroups B tile copy) = (tile, copy) := by
  unfold unmapBand
  dsimp only
  set q := kvGroups / B
  set rem := kvGroups % B
  set hiW := q + 1
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := by omega
  split_ifs with hlt
  · unfold remapBand
    dsimp only
    simp only [show kvGroups / B = q from rfl, show kvGroups % B = rem from rfl, show q + 1 = hiW from rfl]
    have hband : copy / hiW < rem := div_lt_of_lt_mul_right hlt
    have hloc : copy % hiW < hiW := Nat.mod_lt copy hhiW
    have hinner : tile * hiW + copy % hiW < hiW * T := by
      rw [Nat.mul_comm hiW T]
      exact pack_lt htile hloc
    have hlin_lt : copy / hiW * (hiW * T) + tile * hiW + copy % hiW < rem * hiW * T := by
      have h1 := pack_lt hband hinner
      have h2 : rem * (hiW * T) = rem * hiW * T := by ring
      omega
    simp only [hlin_lt, ↓reduceIte]
    have hassoc : copy / hiW * (hiW * T) + tile * hiW + copy % hiW =
        copy / hiW * (hiW * T) + (tile * hiW + copy % hiW) := by omega
    rw [hassoc, pack_div hinner, pack_mod hinner, pack_div hloc, pack_mod hloc, Nat.div_add_mod' copy hiW]
  · unfold remapBand
    dsimp only
    simp only [show kvGroups / B = q from rfl, show kvGroups % B = rem from rfl, show q + 1 = hiW from rfl]
    have hlin_ge : ¬ (rem * hiW * T + (copy - rem * hiW) / q * (q * T) + tile * q + (copy - rem * hiW) % q < rem * hiW * T) := by
      omega
    simp only [hlin_ge, ↓reduceIte]
    have hsub_lin :
        rem * hiW * T + (copy - rem * hiW) / q * (q * T) + tile * q + (copy - rem * hiW) % q - rem * hiW * T =
          (copy - rem * hiW) / q * (q * T) + (tile * q + (copy - rem * hiW) % q) := by omega
    have hloc : (copy - rem * hiW) % q < q := Nat.mod_lt _ hq
    have hinner : tile * q + (copy - rem * hiW) % q < q * T := by
      rw [Nat.mul_comm q T]
      exact pack_lt htile hloc
    rw [hsub_lin, pack_div hinner, pack_mod hinner, pack_div hloc, pack_mod hloc]
    have hdm := Nat.div_add_mod' (copy - rem * hiW) q
    exact Prod.ext rfl (by omega)

/-- **Whole-schedule `NV.Bounds` attention optimality gap**: any emitted attention kernel priced at `P`
cycles and measured within `(1 + ε) · P` runs within `(1 + ε) · (P / (NV.Bounds.Specs.attention np a).cycles)`
of every classical attention implementation `Topt` on GPU `np`. -/
theorem attention_schedule_gap (np : NV.Core.Params) (a : NV.Bounds.Specs.Attn)
    {ε P : ℚ} {T Topt : ℕ} (hε : 0 ≤ 1 + ε) (hP : 0 ≤ P)
    (hpos : 0 < (NV.Bounds.Specs.attention np a).cycles)
    (htime : (T : ℚ) ≤ (1 + ε) * P)
    (hopt : ∀ t ∈ (NV.Bounds.Specs.attention np a).terms, t.demand.Met Topt) :
    (T : ℚ) ≤ (1 + ε) * (P / (NV.Bounds.Specs.attention np a).cycles) * Topt :=
  Rime.Optimality.kernel_gap (NV.Bounds.Specs.attention np a) hε hP hpos htime hopt

end Rime.AttentionWork
