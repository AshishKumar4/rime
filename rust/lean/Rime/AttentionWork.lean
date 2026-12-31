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
- `causal_fwd_covers_pair`, `causal_scores_ge_triangle`, `causal_le`, `plan_causal_forward_macs`: causal forward
  covers every lower-triangle pair `k ≤ q < seq`, bounds its total scores and MACs against `NV.Bounds.Specs.attention`
  (tensor-core MACs and MUFU `EX2`);
- `backwardWidth`, `bwdMmaMults`, `bwdSplitCtas`, `tf32SplitMult`, `backwardMacs`, `backward_macs_gap`,
  `backward_two_pass_vs_one_pass`, `plan_backward_macs`: emitted backward MACs matching `cost.rs:5918-5922, 6567-6632,
  7292-7295` (excluding output-only delta, with `Rime.Ptx.backwardWalksKeys` `dQ` gating, Blackwell `M < 128`
  multipliers, `splitCtas` from `prefillSplitsKeyTile`/`hopperTwoWalk`, Hopper wide-head emitted gradient widths, and
  `SPLIT_PRODUCT_TERMS.len() = 6` split-TF32 expansion) beside NV's floor, plus the exact `7/5` logical 2-pass vs 1-pass
  baseline ratio;
- `causal_bwd_covers_pair`, `causal_bwd_ge_triangle`, `causal_bwd_le`, `causal_bwd_eq_fwd_square`: KV-stationary causal
  backward covers every lower-triangle pair `k ≤ q < seq`, bounds its total scores, and matches forward on square tiles;
- `balancedBandCount`, `balancedBandCount_bounds`, `balanced_band_cta_wave_floor`, `band_partition_exact_sum`,
  `remapBandCpk_one_eq_noBand`, `remapBandCpk_bounds`, `unmapBandCpk_bounds`, `unmapBandCpk_remapBandCpk`,
  `remapBandCpk_unmapBandCpk`, `remapGrid3D_bounds`, `unmapGrid3D_bounds`, `unmapGrid3D_remapGrid3D`,
  `remapGrid3D_unmapGrid3D`: exact band selection (`surface.rs:1064-1084`), wave-floor balance (`min_band_ctas > 0` with
  `cpk = 1`), unbanded equivalence (`B = 1`), and full 3D `(x, y, z)` bijection with `group_x`, `inner_x`, clipped final
  band, and `reverse_x` (`surface.rs:1127-1244`) over mathematical `ℕ` indices (distinct from wrapping `u32` PTX);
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

private theorem div_lt_of_lt_mul_right {m n d : ℕ} (h : m < n * d) : m / d < n := by
  have hdm := Nat.div_add_mod' m d
  by_contra hge
  have hle : n ≤ m / d := Nat.le_of_not_lt hge
  have hmul : n * d ≤ m / d * d := Nat.mul_le_mul_right d hle
  omega

/-- **Pointwise causal forward coverage**: every causal pair `k ≤ q < seq` lies in a walked query tile
`i = q / bq < tiles seq bq` and a walked key tile `k / bkv < causalKeyTiles seq bq bkv (q / bq)`. -/
theorem causal_fwd_covers_pair {seq bq bkv q k : ℕ} (hbq : 0 < bq) (hbkv : 0 < bkv)
    (hkq : k ≤ q) (hq : q < seq) :
    q / bq < tiles seq bq ∧ k / bkv < causalKeyTiles seq bq bkv (q / bq) := by
  have hq_tile : q / bq < tiles seq bq :=
    div_lt_of_lt_mul_right (lt_of_lt_of_le hq (le_tiles_mul seq bq hbq))
  have hq_lt_top : q < (q / bq + 1) * bq := by
    have hdm := Nat.div_add_mod' q bq
    have hmod := Nat.mod_lt q hbq
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have hk_lt_min : k < min seq ((q / bq + 1) * bq) := by
    rcases le_total seq ((q / bq + 1) * bq) with hle | hle
    · rw [min_eq_left hle]; omega
    · rw [min_eq_right hle]; omega
  have hk_tile : k / bkv < causalKeyTiles seq bq bkv (q / bq) := by
    unfold causalKeyTiles
    exact div_lt_of_lt_mul_right (lt_of_lt_of_le hk_lt_min (le_tiles_mul _ bkv hbkv))
  exact ⟨hq_tile, hk_tile⟩

/-- **A causal forward covers at least the lower-triangle cardinality** (`seq · (seq + 1) / 2` per head). -/
theorem causal_scores_ge_triangle (heads seq bq bkv : ℕ) (hbq : 0 < bq) (hbkv : 0 < bkv) :
    heads * (seq * (seq + 1) / 2) ≤ causalScores heads seq bq bkv := by
  unfold causalScores
  apply Nat.mul_le_mul_left heads
  have hcov : seq ≤ tiles seq bq * bq := le_tiles_mul seq bq hbq
  have hmin : min seq (tiles seq bq * bq) = seq := min_eq_left hcov
  have htri : seq * (seq + 1) / 2 = ∑ q ∈ Finset.range seq, (q + 1) := by
    have h2 := two_mul_sum_range_succ seq
    omega
  have hpart := sum_ico_min_range (fun q => q + 1) seq bq (tiles seq bq)
  rw [hmin] at hpart
  rw [htri, ← hpart]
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
      rw [Nat.mul_comm bkv]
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

/-- Whether `family` is Blackwell Datacenter `tcgen05` (`NvidiaIsaFamily::BlackwellTcgen05Tmem`). -/
def isBlackwellFamily : codegen.legalize.NvidiaIsaFamily → Bool
  | .BlackwellTcgen05Tmem => true
  | _ => false

/-- Blackwell `tcgen05` `M < 128` MMA-width multipliers `(qMmaMult, kvMmaMult, dqMmaMult)` matching
`cost.rs:6567-6569`: non-keys-first/non-pair-keys64 `block_q < 128` doubles `qMmaMult`, `block_kv < 128`
doubles `kvMmaMult`, and `Tcgen05KeysFirst` `head_cols < 128` doubles `dqMmaMult`. -/
def bwdMmaMults (isBlackwell : Bool) (blockQ blockKv headCols : ℕ)
    (bwKeysFirst bwPairKeys64 : Bool) : ℕ × ℕ × ℕ :=
  let qMult := if isBlackwell && decide (blockQ < 128) && !bwKeysFirst && !bwPairKeys64 then 2 else 1
  let kvMult := if isBlackwell && decide (blockKv < 128) then 2 else 1
  let dqMult := if bwKeysFirst && decide (headCols < 128) then 2 else qMult
  (qMult, kvMult, dqMult)

/-- Effective backward CTA-split multiplier matching `cost.rs:6485-6490, 6618` (`2` when Blackwell
splits a key tile across 2 CTAs via `splits_key_tile` or Hopper uses two-walk wide backward, else `1`). -/
def bwdSplitCtas (isBlackwell walksKeys usesCtaGroup2 keyGrads hopperTwoWalk : Bool)
    (blockKv headCols valueCols : ℕ) : ℕ :=
  let blackwellSplit := isBlackwell && !walksKeys && !usesCtaGroup2 &&
    Rime.Ptx.prefillSplitsKeyTile blockKv headCols valueCols keyGrads
  if blackwellSplit || hopperTwoWalk then 2 else 1

/-- Split-TF32 contraction multiplier matching `cost.rs:5918-5922, 6628-6631`
(`SPLIT_PRODUCT_TERMS.len() = 6` when `splitProducts && dtype == Tf32`, else `1`). -/
def tf32SplitMult (splitProducts : Bool) (dtype : codegen.ir.MmaDType) : ℕ :=
  match dtype with
  | .Tf32 => if splitProducts then 6 else 1
  | _ => 1

/-- Effective emitted backward contraction width per `(block_q * block_kv)` score matching
`cost.rs:5918-5922, 6567-6632`:
`splitMult * (qMmaMult * scoreWidths + dqMmaMult * dqWidths + kvMmaMult * keyWidths)`, where
`scoreWidths = splitCtas * dcols + dvcols * (if splitGrads then 2 else 1)`,
`keyWidths = if makesKv then effDkCols + effDvCols * (if splitGrads then 2 else 1) else 0`, and
`dqWidths = if makesDq then effDqCols else 0`.
Logical baselines set `splitMult = qMmaMult = kvMmaMult = dqMmaMult = 1` and `effDkCols = effDqCols = dcols`,
`effDvCols = dvcols`; Blackwell `M < 128` schedules, Hopper wide-head emitted widths (`hopper_bwd_emitted_grad_widths`,
e.g. `192 → 256`), and split-TF32 (`tf32SplitMult = 6`) enter via these parameters. -/
def backwardWidth (splitMult splitCtas qMmaMult kvMmaMult dqMmaMult : ℕ)
    (splitGrads makesKv makesDq : Bool)
    (dcols dvcols effDkCols effDvCols effDqCols : ℕ) : ℕ :=
  let scoreWidths := splitCtas * dcols + dvcols * (if splitGrads then 2 else 1)
  let keyWidths := if makesKv then effDkCols + effDvCols * (if splitGrads then 2 else 1) else 0
  let dqWidths := if makesDq then effDqCols else 0
  splitMult * (qMmaMult * scoreWidths + dqMmaMult * dqWidths + kvMmaMult * keyWidths)

/-- Multiply-adds of one backward pass across all tiles (`cost.rs:5918-5922, 6567-6632` contraction accounting). -/
def backwardMacs (heads sq skv bq bkv dcols dvcols effDkCols effDvCols effDqCols
    splitMult splitCtas qMmaMult kvMmaMult dqMmaMult : ℕ) (splitGrads makesKv makesDq : Bool) : ℕ :=
  tiledScores heads sq skv bq bkv *
    backwardWidth splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq
      dcols dvcols effDkCols effDvCols effDqCols

/-- Logical multiply-adds of the 5-contraction unsplit 1-pass baseline (`S, dP, dV, dK, dQ`: `3·d + 2·dv`). -/
def backwardOnePassMacs (heads sq skv bq bkv dcols dvcols : ℕ) : ℕ :=
  backwardMacs heads sq skv bq bkv dcols dvcols dcols dvcols dcols 1 1 1 1 1 false true true

/-- Logical multiply-adds of an unsplit 2-pass backward (`BackwardDq`: `S, dP, dQ`; `Tcgen05PairedKeys64`/`dKV`:
`S, dP, dV, dK`), trading `+2` recomputed contractions (`S, dP`) for zero `dQ` global atomics. -/
def backwardTwoPassMacs (heads sq skv bq1 bkv1 bq2 bkv2 dcols dvcols : ℕ) : ℕ :=
  backwardMacs heads sq skv bq1 bkv1 dcols dvcols dcols dvcols dcols 1 1 1 1 1 false false true +
    backwardMacs heads sq skv bq2 bkv2 dcols dvcols dcols dvcols dcols 1 1 1 1 1 false true false

/-- **Parameterized backward MACs beside NV's forward floor**: ratio
`((Sq+bq-1)/Sq)·((Skv+bkv-1)/Skv)·backwardWidth/(2·dim)` (`5/2` for unsplit logical 1-pass, `7/2` for `split_grads`). -/
theorem backward_macs_gap (heads sq skv bq bkv dcols dvcols effDkCols effDvCols effDqCols
    splitMult splitCtas qMmaMult kvMmaMult dqMmaMult : ℕ)
    (splitGrads makesKv makesDq : Bool) (dim : ℕ) :
    2 * dim * sq * skv *
        backwardMacs heads sq skv bq bkv dcols dvcols effDkCols effDvCols effDqCols
          splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq ≤
      (sq + bq - 1) * (skv + bkv - 1) *
        backwardWidth splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq
          dcols dvcols effDkCols effDvCols effDqCols *
        (2 * (heads * (sq * skv)) * dim) := by
  unfold backwardMacs
  have h := tiled_le heads sq skv bq bkv
  calc 2 * dim * sq * skv *
        (tiledScores heads sq skv bq bkv *
          backwardWidth splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq
            dcols dvcols effDkCols effDvCols effDqCols)
      = tiledScores heads sq skv bq bkv *
          (2 * dim * sq * skv *
            backwardWidth splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq
              dcols dvcols effDkCols effDvCols effDqCols) := by ring
    _ ≤ heads * (sq + bq - 1) * (skv + bkv - 1) *
          (2 * dim * sq * skv *
            backwardWidth splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq
              dcols dvcols effDkCols effDvCols effDqCols) :=
        Nat.mul_le_mul_right _ h
    _ = (sq + bq - 1) * (skv + bkv - 1) *
          backwardWidth splitMult splitCtas qMmaMult kvMmaMult dqMmaMult splitGrads makesKv makesDq
            dcols dvcols effDkCols effDvCols effDqCols * (2 * (heads * (sq * skv)) * dim) := by
        ring

/-- **Exact logical unsplit 2-pass vs 1-pass MAC ratio** (`7 / 5 = 1.4×` when both passes match tiles and `dcols = dvcols`). -/
theorem backward_two_pass_vs_one_pass (heads sq skv bq bkv d : ℕ) :
    5 * backwardTwoPassMacs heads sq skv bq bkv bq bkv d d =
      7 * backwardOnePassMacs heads sq skv bq bkv d d := by
  unfold backwardTwoPassMacs backwardOnePassMacs backwardMacs backwardWidth
  simp only [Bool.false_eq_true, ↓reduceIte]
  ring

/-- **Emitted backward plan MAC certification against `NV.Bounds.Specs.attention`** (`req.kind = .PrefillBackward`,
excluding output-only delta via `Rime.Ptx.deltaOfOutput true req.makes = false`, matching `cost.rs:7292-7295`).
Derives `walksKeys = Rime.Ptx.backwardWalksKeys true req.makes`, `makesKv = req.makes.key_grads`,
`makesDq = req.makes.query_grads && (walksKeys || req.makes.adds_query_grads)`, `splitMult` from `tf32SplitMult`,
`splitCtas` from `bwdSplitCtas`, and `(qMmaMult, kvMmaMult, dqMmaMult)` from `bwdMmaMults`, parameterized by the
schedule's emitted gradient widths `(effDkCols, effDvCols, effDqCols)` (`hopper_bwd_emitted_grad_widths`) and
Blackwell/Hopper/split-TF32 dispatch flags. -/
theorem plan_backward_macs (req : codegen.attention.plan.AttentionPlanRequest)
    (facts : codegen.legalize.NvidiaTargetFacts) (p : codegen.attention.plan.AttentionLaunchPlan)
    (hplan : codegen.attention.plan.derive_attention_plan req facts = ok (.Ok p))
    (_hkind : req.kind = .PrefillBackward) (_hmask : req.mask = .Full)
    (_hnotdelta : Rime.Ptx.deltaOfOutput true req.makes = false)
    (splitProducts bwKeysFirst bwPairKeys64 hopperTwoWalk : Bool)
    (effDkCols effDvCols effDqCols : ℕ)
    (np : NV.Core.Params) (a : NV.Bounds.Specs.Attn) (hcausal : a.causal = false)
    (hheads : req.batch.val * req.num_q_heads.val = a.heads) (hq : req.seq_q.val = a.seq)
    (hkv : req.seq_kv.val = a.seq) (_hd : req.head_dim.val = a.dim) (_hv : req.value_dim.val = a.dim) :
    let walksKeys := Rime.Ptx.backwardWalksKeys true req.makes
    let makesKv := req.makes.key_grads
    let makesDq := req.makes.query_grads && (walksKeys || req.makes.adds_query_grads)
    let isBw := isBlackwellFamily p.family
    let splitMult := tf32SplitMult splitProducts req.dtype
    let splitCtas := bwdSplitCtas isBw walksKeys p.uses_cta_group_2 makesKv hopperTwoWalk
      p.block_kv.val p.head_dim.val p.value_dim.val
    let mults := bwdMmaMults isBw p.block_q.val p.block_kv.val p.head_dim.val bwKeysFirst bwPairKeys64
    0 < p.block_q.val ∧ 0 < p.block_kv.val ∧
      (∃ scope reason,
        (NV.Bounds.Part.macs np a.name a.tensor a.tensorField).term (2 * (a.heads * (a.seq * a.seq)) * a.dim)
          scope reason ∈ (NV.Bounds.Specs.attention np a).terms) ∧
      2 * a.dim * a.seq * a.seq *
          backwardMacs (req.batch.val * req.num_q_heads.val) req.seq_q.val req.seq_kv.val
            p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val effDkCols effDvCols effDqCols
            splitMult splitCtas mults.1 mults.2.1 mults.2.2 req.split_grads makesKv makesDq ≤
        (a.seq + p.block_q.val - 1) * (a.seq + p.block_kv.val - 1) *
          backwardWidth splitMult splitCtas mults.1 mults.2.1 mults.2.2 req.split_grads makesKv makesDq
            p.head_dim.val p.value_dim.val effDkCols effDvCols effDqCols *
          (2 * (a.heads * (a.seq * a.seq)) * a.dim) := by
  have hs := Rime.Ptx.derive_attention_plan_sound req facts
  rw [hplan, WP.spec_ok] at hs
  obtain ⟨_, _, _, hok⟩ := hs
  obtain ⟨_, _, _, _, _, hbq, hbkv, _⟩ := hok
  dsimp only
  refine ⟨hbq, hbkv, specs_attention_macs np a hcausal, ?_⟩
  rw [hheads, hq, hkv]
  exact backward_macs_gap a.heads a.seq a.seq p.block_q.val p.block_kv.val p.head_dim.val p.value_dim.val
    effDkCols effDvCols effDqCols _ _ _ _ _ req.split_grads _ _ a.dim

/-- Query tiles walked by key tile `j` in KV-stationary causal backward (`cost::prefill_query_tiles`). -/
def causalQueryTiles (seq bq bkv j : ℕ) : ℕ := tiles seq bq - (j * bkv) / bq

/-- Scores formed by KV-stationary causal backward across `heads` heads of `seq` queries and keys. -/
def causalBwdScores (heads seq bq bkv : ℕ) : ℕ :=
  heads * (bq * bkv * ∑ j ∈ Finset.range (tiles seq bkv), causalQueryTiles seq bq bkv j)

/-- **Pointwise KV-stationary causal backward coverage**: for every causal pair `k ≤ q < seq`, key tile
`j = k / bkv < tiles seq bkv` walks a query-tile suffix `[(j * bkv) / bq .. tiles seq bq)` of length
`causalQueryTiles seq bq bkv j` that contains `q / bq`. -/
theorem causal_bwd_covers_pair {seq bq bkv q k : ℕ} (hbq : 0 < bq) (hbkv : 0 < bkv)
    (hkq : k ≤ q) (hq : q < seq) :
    k / bkv < tiles seq bkv ∧ (k / bkv * bkv) / bq ≤ q / bq ∧ q / bq < tiles seq bq := by
  have hk_tile : k / bkv < tiles seq bkv :=
    div_lt_of_lt_mul_right (lt_of_lt_of_le (by omega) (le_tiles_mul seq bkv hbkv))
  have hq_tile : q / bq < tiles seq bq :=
    div_lt_of_lt_mul_right (lt_of_lt_of_le hq (le_tiles_mul seq bq hbq))
  have hle : k / bkv * bkv ≤ q := (Nat.div_mul_le_self k bkv).trans hkq
  exact ⟨hk_tile, Nat.div_le_div_right hle, hq_tile⟩

/-- **KV-stationary causal backward covers at least the lower-triangle cardinality** (`seq · (seq + 1) / 2`). -/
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
  have hpart := sum_ico_min_range (fun k => seq - k) seq bkv (tiles seq bkv)
  rw [hmin] at hpart
  rw [htri, ← hpart]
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

/-- Forward CTA-to-`(tile, copy)` map matching `surface::emit_causal_tile_outer_remap_banded`
(arbitrary `cpk ≥ 1`, clipped final band `actualW = min (totalCopies - bandStart) bandW`, and `reverseX`). -/
def remapBandCpk (T totalCopies cpk B : ℕ) (reverseX : Bool) (lin : ℕ) : ℕ × ℕ :=
  let kvGroups := tiles totalCopies cpk
  let q := kvGroups / B
  let rem := kvGroups % B
  let hiW := (q + 1) * cpk
  let loW := q * cpk
  let hiCopies := rem * hiW
  let hiCtas := hiCopies * T
  let (bandStart, bandW, remIn) :=
    if lin < hiCtas then
      let band := lin / (hiW * T)
      (band * hiW, hiW, lin % (hiW * T))
    else
      let adj := lin - hiCtas
      let band := adj / (loW * T)
      (hiCopies + band * loW, loW, adj % (loW * T))
  let actualW := min (totalCopies - bandStart) bandW
  let rawTile := remIn / actualW
  let copy := bandStart + remIn % actualW
  let tile := if reverseX then T - 1 - rawTile else rawTile
  (tile, copy)

/-- Inverse `(tile, copy)`-to-CTA map for `remapBandCpk`. -/
def unmapBandCpk (T totalCopies cpk B : ℕ) (reverseX : Bool) (tile copy : ℕ) : ℕ :=
  let kvGroups := tiles totalCopies cpk
  let q := kvGroups / B
  let rem := kvGroups % B
  let hiW := (q + 1) * cpk
  let loW := q * cpk
  let hiCopies := rem * hiW
  let rawTile := if reverseX then T - 1 - tile else tile
  if copy < hiCopies then
    let band := copy / hiW
    let localCopy := copy % hiW
    band * (hiW * T) + rawTile * hiW + localCopy
  else
    let adjCopy := copy - hiCopies
    let band := adjCopy / loW
    let bandStart := hiCopies + band * loW
    let actualW := min (totalCopies - bandStart) loW
    let localCopy := adjCopy % loW
    hiCopies * T + band * (loW * T) + rawTile * actualW + localCopy

private theorem hi_copies_lt_total {totalCopies cpk B : ℕ}
    (hcpk : 0 < cpk) (hB : 0 < B) (hB_le : B ≤ tiles totalCopies cpk) :
    tiles totalCopies cpk % B * ((tiles totalCopies cpk / B + 1) * cpk) < totalCopies := by
  set G := tiles totalCopies cpk
  set q := G / B
  set rem := G % B
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hrem_lt : rem < B := Nat.mod_lt G hB
  have hsum : rem * (q + 1) + (B - rem) * q = G := band_partition_exact_sum G B hB
  have hlo_pos : 1 ≤ (B - rem) * q := Nat.mul_pos (by omega) hq
  have hhi_le : rem * (q + 1) + 1 ≤ G := by omega
  have hub : G * cpk ≤ totalCopies + cpk - 1 := tiles_mul_le totalCopies cpk
  have hmul : (rem * (q + 1) + 1) * cpk ≤ G * cpk := Nat.mul_le_mul_right cpk hhi_le
  have hrew : rem * ((q + 1) * cpk) + cpk = (rem * (q + 1) + 1) * cpk := by ring
  omega

private theorem rev_lt {T raw : ℕ} (reverseX : Bool) (h : raw < T) :
    (if reverseX then T - 1 - raw else raw) < T := by
  cases reverseX <;> simp <;> omega

private theorem rev_invol {T x : ℕ} (reverseX : Bool) (h : x < T) :
    (if reverseX then T - 1 - (if reverseX then T - 1 - x else x) else (if reverseX then T - 1 - x else x)) = x := by
  cases reverseX
  · simp
  · simp; omega

/-- Every CTA index `lin < totalCopies * T` maps into valid `(tile < T, copy < totalCopies)`. -/
theorem remapBandCpk_bounds (T totalCopies cpk B : ℕ) (reverseX : Bool) (lin : ℕ)
    (hT : 0 < T) (hcpk : 0 < cpk) (hB : 0 < B) (hB_le : B ≤ tiles totalCopies cpk)
    (hlin : lin < totalCopies * T) :
    (remapBandCpk T totalCopies cpk B reverseX lin).1 < T ∧
      (remapBandCpk T totalCopies cpk B reverseX lin).2 < totalCopies := by
  unfold remapBandCpk
  dsimp only
  set G := tiles totalCopies cpk
  set q := G / B
  set rem := G % B
  set hiW := (q + 1) * cpk
  set loW := q * cpk
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := Nat.mul_pos (by omega) hcpk
  have hloW : 0 < loW := Nat.mul_pos hq hcpk
  have hhi_lt : rem * hiW < totalCopies := hi_copies_lt_total hcpk hB hB_le
  by_cases hlt : lin < rem * hiW * T
  · simp only [hlt, ↓reduceIte]
    have hhiT : 0 < hiW * T := Nat.mul_pos hhiW hT
    have hband : lin / (hiW * T) < rem :=
      div_lt_of_lt_mul_right (by simpa [Nat.mul_assoc] using hlt)
    have hstart_add : lin / (hiW * T) * hiW + hiW ≤ rem * hiW := by
      have h1 : (lin / (hiW * T) + 1) * hiW ≤ rem * hiW := Nat.mul_le_mul_right hiW hband
      rw [Nat.add_mul, Nat.one_mul] at h1
      exact h1
    have hact : min (totalCopies - lin / (hiW * T) * hiW) hiW = hiW := min_eq_right (by omega)
    rw [hact]
    have hremIn : lin % (hiW * T) < hiW * T := Nat.mod_lt lin hhiT
    have hraw : lin % (hiW * T) / hiW < T :=
      div_lt_of_lt_mul_right (by rw [Nat.mul_comm T]; exact hremIn)
    have hloc : lin % (hiW * T) % hiW < hiW := Nat.mod_lt _ hhiW
    exact ⟨rev_lt reverseX hraw, by omega⟩
  · simp only [hlt, ↓reduceIte]
    have hloT : 0 < loW * T := Nat.mul_pos hloW hT
    set adj := lin - rem * hiW * T
    set band := adj / (loW * T)
    set remIn := adj % (loW * T)
    set bandStart := rem * hiW + band * loW
    set actualW := min (totalCopies - bandStart) loW
    have hdm : band * (loW * T) + remIn = adj := Nat.div_add_mod' adj (loW * T)
    have hlin_eq : bandStart * T + remIn = lin := by
      have hmul : bandStart * T = rem * hiW * T + band * (loW * T) := by
        dsimp only [bandStart]
        ring
      omega
    have hstart_lt : bandStart < totalCopies := by
      by_contra hge
      have : totalCopies * T ≤ bandStart * T := Nat.mul_le_mul_right T (Nat.le_of_not_lt hge)
      omega
    have hact_pos : 0 < actualW := by
      dsimp only [actualW]
      rcases le_total (totalCopies - bandStart) loW with hle | hle
      · rw [min_eq_left hle]; omega
      · rw [min_eq_right hle]; exact hloW
    have hrem_lo : remIn < loW * T := Nat.mod_lt adj hloT
    have hrem_tot : remIn < (totalCopies - bandStart) * T := by
      rw [Nat.sub_mul]
      omega
    have hrem_act : remIn < T * actualW := by
      rw [Nat.mul_comm T actualW]
      dsimp only [actualW]
      rcases le_total (totalCopies - bandStart) loW with hle | hle
      · rw [min_eq_left hle]; exact hrem_tot
      · rw [min_eq_right hle]; exact hrem_lo
    have hraw : remIn / actualW < T := div_lt_of_lt_mul_right hrem_act
    have hloc : remIn % actualW < actualW := Nat.mod_lt remIn hact_pos
    have hact_le : actualW ≤ totalCopies - bandStart := min_le_left _ _
    exact ⟨rev_lt reverseX hraw, by omega⟩

/-- Every valid `(tile < T, copy < totalCopies)` maps to a valid CTA index `< totalCopies * T`. -/
theorem unmapBandCpk_bounds (T totalCopies cpk B : ℕ) (reverseX : Bool) (tile copy : ℕ)
    (hT : 0 < T) (hcpk : 0 < cpk) (hB : 0 < B) (hB_le : B ≤ tiles totalCopies cpk)
    (htile : tile < T) (hcopy : copy < totalCopies) :
    unmapBandCpk T totalCopies cpk B reverseX tile copy < totalCopies * T := by
  unfold unmapBandCpk
  dsimp only
  set G := tiles totalCopies cpk
  set q := G / B
  set rem := G % B
  set hiW := (q + 1) * cpk
  set loW := q * cpk
  set rawTile := if reverseX then T - 1 - tile else tile
  have hraw : rawTile < T := rev_lt reverseX htile
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := Nat.mul_pos (by omega) hcpk
  have hloW : 0 < loW := Nat.mul_pos hq hcpk
  have hhi_lt : rem * hiW < totalCopies := hi_copies_lt_total hcpk hB hB_le
  split_ifs with hlt
  · have hband : copy / hiW < rem := div_lt_of_lt_mul_right hlt
    have hloc : copy % hiW < hiW := Nat.mod_lt copy hhiW
    have hinner : rawTile * hiW + copy % hiW < hiW * T := by
      rw [Nat.mul_comm hiW T]
      exact pack_lt hraw hloc
    have hlin : copy / hiW * (hiW * T) + (rawTile * hiW + copy % hiW) < rem * (hiW * T) :=
      pack_lt hband hinner
    have hhi_tot : rem * (hiW * T) < totalCopies * T := by
      have : rem * (hiW * T) = rem * hiW * T := by ring
      rw [this]
      exact Nat.mul_lt_mul_of_pos_right hhi_lt hT
    omega
  · set adjCopy := copy - rem * hiW
    set band := adjCopy / loW
    set bandStart := rem * hiW + band * loW
    set actualW := min (totalCopies - bandStart) loW
    have hdm : band * loW + adjCopy % loW = adjCopy := Nat.div_add_mod' adjCopy loW
    have hloc_lo : adjCopy % loW < loW := Nat.mod_lt adjCopy hloW
    have hloc_tot : adjCopy % loW < totalCopies - bandStart := by
      dsimp only [bandStart]
      omega
    have hloc_act : adjCopy % loW < actualW := by
      dsimp only [actualW]
      rcases le_total (totalCopies - bandStart) loW with hle | hle
      · rw [min_eq_left hle]; exact hloc_tot
      · rw [min_eq_right hle]; exact hloc_lo
    have hinner : rawTile * actualW + adjCopy % loW < actualW * T := by
      rw [Nat.mul_comm actualW T]
      exact pack_lt hraw hloc_act
    have hact_le_tot : actualW * T ≤ (totalCopies - bandStart) * T :=
      Nat.mul_le_mul_right T (min_le_left _ _)
    have hstart_le : bandStart * T = rem * hiW * T + band * (loW * T) := by
      dsimp only [bandStart]
      ring
    have hsub : (totalCopies - bandStart) * T = totalCopies * T - bandStart * T := Nat.sub_mul _ _ _
    have hstart_lt : bandStart < totalCopies := by
      dsimp only [bandStart]
      omega
    have : bandStart * T ≤ totalCopies * T := Nat.mul_le_mul_right T (Nat.le_of_lt hstart_lt)
    omega

/-- Left inverse: `unmapBandCpk (remapBandCpk lin) = lin` (zero duplicate CTAs for all `cpk ≥ 1`, clipped final band, `reverseX`). -/
theorem unmapBandCpk_remapBandCpk (T totalCopies cpk B : ℕ) (reverseX : Bool) (lin : ℕ)
    (hT : 0 < T) (hcpk : 0 < cpk) (hB : 0 < B) (hB_le : B ≤ tiles totalCopies cpk)
    (hlin : lin < totalCopies * T) :
    unmapBandCpk T totalCopies cpk B reverseX
      (remapBandCpk T totalCopies cpk B reverseX lin).1
      (remapBandCpk T totalCopies cpk B reverseX lin).2 = lin := by
  unfold remapBandCpk
  dsimp only
  set G := tiles totalCopies cpk
  set q := G / B
  set rem := G % B
  set hiW := (q + 1) * cpk
  set loW := q * cpk
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := Nat.mul_pos (by omega) hcpk
  have hloW : 0 < loW := Nat.mul_pos hq hcpk
  have hhi_lt : rem * hiW < totalCopies := hi_copies_lt_total hcpk hB hB_le
  by_cases hlt : lin < rem * hiW * T
  · simp only [hlt, ↓reduceIte]
    unfold unmapBandCpk
    dsimp only
    simp only [show tiles totalCopies cpk = G from rfl, show G / B = q from rfl, show G % B = rem from rfl,
      show (q + 1) * cpk = hiW from rfl, show q * cpk = loW from rfl]
    have hhiT : 0 < hiW * T := Nat.mul_pos hhiW hT
    have hband : lin / (hiW * T) < rem :=
      div_lt_of_lt_mul_right (by simpa [Nat.mul_assoc] using hlt)
    have hstart_add : lin / (hiW * T) * hiW + hiW ≤ rem * hiW := by
      have h1 : (lin / (hiW * T) + 1) * hiW ≤ rem * hiW := Nat.mul_le_mul_right hiW hband
      rw [Nat.add_mul, Nat.one_mul] at h1
      exact h1
    have hact : min (totalCopies - lin / (hiW * T) * hiW) hiW = hiW := min_eq_right (by omega)
    rw [hact]
    have hremIn : lin % (hiW * T) < hiW * T := Nat.mod_lt lin hhiT
    have hraw : lin % (hiW * T) / hiW < T :=
      div_lt_of_lt_mul_right (by rw [Nat.mul_comm T]; exact hremIn)
    have hloc : lin % (hiW * T) % hiW < hiW := Nat.mod_lt _ hhiW
    have hcopy_lt : lin / (hiW * T) * hiW + lin % (hiW * T) % hiW < rem * hiW := pack_lt hband hloc
    simp only [hcopy_lt, ↓reduceIte, rev_invol reverseX hraw]
    rw [pack_div hloc, pack_mod hloc]
    have h1 := Nat.div_add_mod' (lin % (hiW * T)) hiW
    have h2 := Nat.div_add_mod' lin (hiW * T)
    omega
  · simp only [hlt, ↓reduceIte]
    unfold unmapBandCpk
    dsimp only
    simp only [show tiles totalCopies cpk = G from rfl, show G / B = q from rfl, show G % B = rem from rfl,
      show (q + 1) * cpk = hiW from rfl, show q * cpk = loW from rfl]
    have hloT : 0 < loW * T := Nat.mul_pos hloW hT
    set adj := lin - rem * hiW * T
    set band := adj / (loW * T)
    set remIn := adj % (loW * T)
    set bandStart := rem * hiW + band * loW
    set actualW := min (totalCopies - bandStart) loW
    have hdm : band * (loW * T) + remIn = adj := Nat.div_add_mod' adj (loW * T)
    have hlin_eq : bandStart * T + remIn = lin := by
      have hmul : bandStart * T = rem * hiW * T + band * (loW * T) := by
        dsimp only [bandStart]
        ring
      omega
    have hstart_lt : bandStart < totalCopies := by
      by_contra hge
      have : totalCopies * T ≤ bandStart * T := Nat.mul_le_mul_right T (Nat.le_of_not_lt hge)
      omega
    have hact_pos : 0 < actualW := by
      dsimp only [actualW]
      rcases le_total (totalCopies - bandStart) loW with hle | hle
      · rw [min_eq_left hle]; omega
      · rw [min_eq_right hle]; exact hloW
    have hrem_lo : remIn < loW * T := Nat.mod_lt adj hloT
    have hrem_tot : remIn < (totalCopies - bandStart) * T := by
      rw [Nat.sub_mul]
      omega
    have hrem_act : remIn < T * actualW := by
      rw [Nat.mul_comm T actualW]
      dsimp only [actualW]
      rcases le_total (totalCopies - bandStart) loW with hle | hle
      · rw [min_eq_left hle]; exact hrem_tot
      · rw [min_eq_right hle]; exact hrem_lo
    have hraw : remIn / actualW < T := div_lt_of_lt_mul_right hrem_act
    have hloc_act : remIn % actualW < actualW := Nat.mod_lt remIn hact_pos
    have hloc_lo : remIn % actualW < loW := lt_of_lt_of_le hloc_act (min_le_right _ _)
    have hcopy_ge : ¬ (bandStart + remIn % actualW < rem * hiW) := by
      dsimp only [bandStart]
      omega
    simp only [hcopy_ge, ↓reduceIte, rev_invol reverseX hraw]
    have hsub_copy : bandStart + remIn % actualW - rem * hiW = band * loW + remIn % actualW := by
      dsimp only [bandStart]
      omega
    rw [hsub_copy, pack_div hloc_lo, pack_mod hloc_lo]
    have hact_def : min (totalCopies - (rem * hiW + band * loW)) loW = actualW := rfl
    rw [hact_def]
    have h1 := Nat.div_add_mod' remIn actualW
    dsimp only [adj] at hdm
    omega

/-- Right inverse: `remapBandCpk (unmapBandCpk tile copy) = (tile, copy)` (zero dropped `(tile, copy)` pairs). -/
theorem remapBandCpk_unmapBandCpk (T totalCopies cpk B : ℕ) (reverseX : Bool) (tile copy : ℕ)
    (hcpk : 0 < cpk) (hB : 0 < B) (hB_le : B ≤ tiles totalCopies cpk)
    (htile : tile < T) (hcopy : copy < totalCopies) :
    remapBandCpk T totalCopies cpk B reverseX (unmapBandCpk T totalCopies cpk B reverseX tile copy) = (tile, copy) := by
  unfold unmapBandCpk
  dsimp only
  set G := tiles totalCopies cpk
  set q := G / B
  set rem := G % B
  set hiW := (q + 1) * cpk
  set loW := q * cpk
  set rawTile := if reverseX then T - 1 - tile else tile
  have hraw : rawTile < T := rev_lt reverseX htile
  have hq : 0 < q := Nat.div_pos hB_le hB
  have hhiW : 0 < hiW := Nat.mul_pos (by omega) hcpk
  have hloW : 0 < loW := Nat.mul_pos hq hcpk
  have hhi_lt : rem * hiW < totalCopies := hi_copies_lt_total hcpk hB hB_le
  split_ifs with hlt
  · unfold remapBandCpk
    dsimp only
    simp only [show tiles totalCopies cpk = G from rfl, show G / B = q from rfl, show G % B = rem from rfl,
      show (q + 1) * cpk = hiW from rfl, show q * cpk = loW from rfl]
    have hband : copy / hiW < rem := div_lt_of_lt_mul_right hlt
    have hloc : copy % hiW < hiW := Nat.mod_lt copy hhiW
    have hinner : rawTile * hiW + copy % hiW < hiW * T := by
      rw [Nat.mul_comm hiW T]
      exact pack_lt hraw hloc
    have hlin_lt : copy / hiW * (hiW * T) + rawTile * hiW + copy % hiW < rem * hiW * T := by
      have h1 := pack_lt hband hinner
      have h2 : rem * (hiW * T) = rem * hiW * T := by ring
      omega
    simp only [hlin_lt, ↓reduceIte]
    have hassoc : copy / hiW * (hiW * T) + rawTile * hiW + copy % hiW =
        copy / hiW * (hiW * T) + (rawTile * hiW + copy % hiW) := by omega
    rw [hassoc, pack_div hinner, pack_mod hinner]
    have hstart_add : copy / hiW * hiW + hiW ≤ rem * hiW := by
      have h1 : (copy / hiW + 1) * hiW ≤ rem * hiW := Nat.mul_le_mul_right hiW hband
      rw [Nat.add_mul, Nat.one_mul] at h1
      exact h1
    have hact : min (totalCopies - copy / hiW * hiW) hiW = hiW := min_eq_right (by omega)
    rw [hact, pack_div hloc, pack_mod hloc, Nat.div_add_mod' copy hiW]
    exact Prod.ext (rev_invol reverseX htile) rfl
  · unfold remapBandCpk
    dsimp only
    simp only [show tiles totalCopies cpk = G from rfl, show G / B = q from rfl, show G % B = rem from rfl,
      show (q + 1) * cpk = hiW from rfl, show q * cpk = loW from rfl]
    set adjCopy := copy - rem * hiW
    set band := adjCopy / loW
    set bandStart := rem * hiW + band * loW
    set actualW := min (totalCopies - bandStart) loW
    have hdm : band * loW + adjCopy % loW = adjCopy := Nat.div_add_mod' adjCopy loW
    have hloc_lo : adjCopy % loW < loW := Nat.mod_lt adjCopy hloW
    have hloc_tot : adjCopy % loW < totalCopies - bandStart := by
      dsimp only [bandStart]
      omega
    have hloc_act : adjCopy % loW < actualW := by
      dsimp only [actualW]
      rcases le_total (totalCopies - bandStart) loW with hle | hle
      · rw [min_eq_left hle]; exact hloc_tot
      · rw [min_eq_right hle]; exact hloc_lo
    have hinner_act : rawTile * actualW + adjCopy % loW < actualW * T := by
      rw [Nat.mul_comm actualW T]
      exact pack_lt hraw hloc_act
    have hinner_lo : rawTile * actualW + adjCopy % loW < loW * T :=
      lt_of_lt_of_le hinner_act (Nat.mul_le_mul_right T (min_le_right _ _))
    have hlin_ge : ¬ (rem * hiW * T + band * (loW * T) + rawTile * actualW + adjCopy % loW < rem * hiW * T) := by
      omega
    simp only [hlin_ge, ↓reduceIte]
    have hsub_lin :
        rem * hiW * T + band * (loW * T) + rawTile * actualW + adjCopy % loW - rem * hiW * T =
          band * (loW * T) + (rawTile * actualW + adjCopy % loW) := by omega
    rw [hsub_lin, pack_div hinner_lo, pack_mod hinner_lo]
    have hact_eq : min (totalCopies - (rem * hiW + band * loW)) loW = actualW := rfl
    rw [hact_eq, pack_div hloc_act, pack_mod hloc_act]
    exact Prod.ext (rev_invol reverseX htile) (by dsimp only [bandStart, adjCopy] at *; omega)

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

private theorem tiles_pos {n b : ℕ} (hn : 0 < n) (hb : 0 < b) : 0 < tiles n b := by
  unfold tiles
  exact Nat.div_pos (by omega) hb

private theorem tiles_le_self {n b : ℕ} (hb : 0 < b) : tiles n b ≤ n := by
  unfold tiles
  have hmul : n ≤ n * b := Nat.le_mul_of_pos_right n hb
  have hle : n + b - 1 ≤ n * b + (b - 1) := by omega
  calc (n + b - 1) / b
      ≤ (n * b + (b - 1)) / b := Nat.div_le_div_right hle
    _ = n := pack_div (by omega)

/-- Exact band count `num_bands` selected by `surface::balanced_l2_band_partition` (`surface.rs:1064-1080`)
and `emit_causal_tile_outer_remap_banded` (`surface.rs:1150-1180`) from `(seq, maxRows, cpk, minBandCtas, T, totalCopies)`.
Supports arbitrary `cpk ≥ 1`: each KV group holds `cpk * T` logical tiles, so `minK = ceil(minBandCtas / (cpk * T))`. -/
def balancedBandCount (seq maxRows cpk minBandCtas T totalCopies : ℕ) : ℕ :=
  let cpk' := max cpk 1
  let total := max totalCopies 1
  let kvGroups := max (tiles total cpk') 1
  let l2K := max (maxRows / max seq 1) 1
  let minK := if 0 < minBandCtas then min (max (tiles minBandCtas (cpk' * max T 1)) 1) kvGroups else 1
  let bandK := min (max l2K minK) kvGroups
  let l2Bands := max (tiles kvGroups bandK) 1
  let maxBands := max (kvGroups / minK) 1
  min l2Bands maxBands

/-- `balancedBandCount` always selects a valid band count `0 < B ≤ tiles totalCopies cpk`. -/
theorem balancedBandCount_bounds (seq maxRows cpk minBandCtas T totalCopies : ℕ)
    (hcpk : 0 < cpk) (htot : 0 < totalCopies) :
    0 < balancedBandCount seq maxRows cpk minBandCtas T totalCopies ∧
      balancedBandCount seq maxRows cpk minBandCtas T totalCopies ≤ tiles totalCopies cpk := by
  unfold balancedBandCount
  dsimp only
  have hcpk_eq : max cpk 1 = cpk := max_eq_left hcpk
  have htot_eq : max totalCopies 1 = totalCopies := max_eq_left htot
  have hG_pos : 0 < tiles totalCopies cpk := tiles_pos htot hcpk
  have hG_eq : max (tiles totalCopies cpk) 1 = tiles totalCopies cpk := max_eq_left hG_pos
  rw [hcpk_eq, htot_eq, hG_eq]
  set G := tiles totalCopies cpk
  set l2K := max (maxRows / max seq 1) 1
  set minK := if 0 < minBandCtas then min (max (tiles minBandCtas (cpk * max T 1)) 1) G else 1
  set bandK := min (max l2K minK) G
  have hminK_pos : 0 < minK := by
    dsimp only [minK]
    by_cases h : 0 < minBandCtas
    · simp only [h, ↓reduceIte]; omega
    · simp only [h, ↓reduceIte]; omega
  have hbandK_pos : 0 < bandK := by
    dsimp only [bandK, l2K]
    omega
  have hl2_le : max (tiles G bandK) 1 ≤ G := by
    have := tiles_le_self (n := G) hbandK_pos
    omega
  have hmax_le : max (G / minK) 1 ≤ G := by
    have := Nat.div_le_self G minK
    omega
  omega

/-- Specializes `band_cta_wave_floor` to `balancedBandCount` for arbitrary `cpk > 0`:
the nominal band width `q * cpk * T` meets `minBandCtas` whenever
`tiles minBandCtas (cpk * T) ≤ tiles totalCopies cpk`. -/
theorem balanced_band_cta_wave_floor (seq maxRows cpk minBandCtas T totalCopies : ℕ)
    (hcpk : 0 < cpk) (hT : 0 < T) (hmin : 0 < minBandCtas) (htot : 0 < totalCopies)
    (hle : tiles minBandCtas (cpk * T) ≤ tiles totalCopies cpk) :
    minBandCtas ≤
      (tiles totalCopies cpk / balancedBandCount seq maxRows cpk minBandCtas T totalCopies) * (cpk * T) := by
  unfold balancedBandCount
  dsimp only
  have hcpk_eq : max cpk 1 = cpk := max_eq_left hcpk
  have hT_eq : max T 1 = T := max_eq_left hT
  have htot_eq : max totalCopies 1 = totalCopies := max_eq_left htot
  have hG_pos : 0 < tiles totalCopies cpk := tiles_pos htot hcpk
  have hG_eq : max (tiles totalCopies cpk) 1 = tiles totalCopies cpk := max_eq_left hG_pos
  have hcpkT_pos : 0 < cpk * T := Nat.mul_pos hcpk hT
  have hmin_pos : 0 < tiles minBandCtas (cpk * T) := tiles_pos hmin hcpkT_pos
  have hmin_eq : max (tiles minBandCtas (cpk * T)) 1 = tiles minBandCtas (cpk * T) := max_eq_left hmin_pos
  have hmin_clamp : min (tiles minBandCtas (cpk * T)) (tiles totalCopies cpk) = tiles minBandCtas (cpk * T) :=
    min_eq_left hle
  simp only [hcpk_eq, htot_eq, hG_eq, hT_eq, hmin, ↓reduceIte, hmin_eq, hmin_clamp]
  exact band_cta_wave_floor (tiles totalCopies cpk) minBandCtas (cpk * T) _ hcpkT_pos hmin_pos hle

/-- Actual (clipped) copy width of band `b < B` matching `remapBandCpk`'s `actualW`. -/
def bandActualWidth (totalCopies cpk B b : ℕ) : ℕ :=
  let kvGroups := tiles totalCopies cpk
  let q := kvGroups / B
  let rem := kvGroups % B
  let hiW := (q + 1) * cpk
  let loW := q * cpk
  let hiCopies := rem * hiW
  let bandStart := if b < rem then b * hiW else hiCopies + (b - rem) * loW
  let bandW := if b < rem then hiW else loW
  min (totalCopies - bandStart) bandW

/-- Exact ceiling division for exact multiples (`cpk ∣ totalCopies`, production GQA). -/
lemma tiles_mul_exact {cpk G : ℕ} (hcpk : 0 < cpk) : tiles (cpk * G) cpk = G := by
  unfold tiles
  have h1 : (cpk * G + cpk - 1) / cpk = (cpk * G + (cpk - 1)) / cpk := by omega
  rw [h1, Nat.mul_add_div hcpk, Nat.div_eq_of_lt (by omega), Nat.add_zero]

/-- When `cpk ∣ totalCopies` (every KV group owns `cpk` complete GQA query copies), no band
is clipped below `q * cpk` (`bandActualWidth ≥ (tiles totalCopies cpk / B) * cpk`). -/
theorem balanced_band_actual_width_unclipped (totalCopies cpk B b : ℕ)
    (hcpk : 0 < cpk) (hB : 0 < B) (hb : b < B) (hdiv : cpk ∣ totalCopies) :
    (tiles totalCopies cpk / B) * cpk ≤ bandActualWidth totalCopies cpk B b := by
  rcases hdiv with ⟨G, hG⟩
  unfold bandActualWidth
  have htiles : tiles totalCopies cpk = G := by rw [hG]; exact tiles_mul_exact hcpk
  dsimp only
  rw [htiles]
  set q := G / B
  set rem := G % B
  set hiW := (q + 1) * cpk
  set loW := q * cpk
  set hiCopies := rem * hiW
  have hsum := band_partition_exact_sum G B hB
  have htot_eq : hiCopies + (B - rem) * loW = totalCopies := by
    have h1 : (rem * (q + 1) + (B - rem) * q) * cpk = G * cpk := by rw [hsum]
    have h2 : hiCopies + (B - rem) * loW = (rem * (q + 1) + (B - rem) * q) * cpk := by
      dsimp only [hiCopies, hiW, loW]; ring
    rw [h2, h1, hG, Nat.mul_comm]
  by_cases hb_hi : b < rem
  · simp only [hb_hi, ↓reduceIte]
    have hlo_le_hi : loW ≤ hiW := Nat.mul_le_mul_right cpk (Nat.le_succ q)
    have hfit : (b + 1) * hiW ≤ hiCopies := Nat.mul_le_mul_right hiW hb_hi
    have hadd : b * hiW + hiW = (b + 1) * hiW := by ring
    omega
  · simp only [hb_hi, ↓reduceIte]
    have hstep : b - rem + 1 ≤ B - rem := by omega
    have hfit : (b - rem + 1) * loW ≤ (B - rem) * loW := Nat.mul_le_mul_right loW hstep
    have hadd : hiCopies + (b - rem) * loW + loW = hiCopies + (b - rem + 1) * loW := by ring
    omega

/-- Actual per-band CTA wave floor for production GQA (`cpk ∣ totalCopies`): every band `b < B`
launches at least `minBandCtas` actual CTAs (`bandActualWidth * T`). -/
theorem balanced_band_actual_cta_wave_floor (seq maxRows cpk minBandCtas T totalCopies b : ℕ)
    (hcpk : 0 < cpk) (hT : 0 < T) (hmin : 0 < minBandCtas) (htot : 0 < totalCopies)
    (hdiv : cpk ∣ totalCopies)
    (hle : tiles minBandCtas (cpk * T) ≤ tiles totalCopies cpk)
    (hb : b < balancedBandCount seq maxRows cpk minBandCtas T totalCopies) :
    minBandCtas ≤
      bandActualWidth totalCopies cpk
        (balancedBandCount seq maxRows cpk minBandCtas T totalCopies) b * T := by
  set B := balancedBandCount seq maxRows cpk minBandCtas T totalCopies
  have hB : 0 < B := (balancedBandCount_bounds seq maxRows cpk minBandCtas T totalCopies).1
  have hnom := balanced_band_cta_wave_floor seq maxRows cpk minBandCtas T totalCopies hcpk hT hmin htot hle
  have hact := balanced_band_actual_width_unclipped totalCopies cpk B b hcpk hB hb hdiv
  have hmul : (tiles totalCopies cpk / B) * cpk * T ≤ bandActualWidth totalCopies cpk B b * T :=
    Nat.mul_le_mul_right T hact
  rw [Nat.mul_assoc] at hmul
  exact le_trans hnom hmul

/-- Unbanded causal tile-outer remap (`l2_band = None` in `surface.rs:1221-1226`), matching `B = 1`. -/
def remapNoBand (T totalCopies : ℕ) (reverseX : Bool) (lin : ℕ) : ℕ × ℕ :=
  let rawTile := lin / totalCopies
  let copy := lin % totalCopies
  let tile := if reverseX then T - 1 - rawTile else rawTile
  (tile, copy)

/-- `B = 1` reduces `remapBandCpk` identically to the unbanded `l2_band = None` path (`surface.rs:1221-1226`). -/
theorem remapBandCpk_one_eq_noBand (T totalCopies cpk : ℕ) (reverseX : Bool) (lin : ℕ)
    (hcpk : 0 < cpk) (hlin : lin < totalCopies * T) :
    remapBandCpk T totalCopies cpk 1 reverseX lin = remapNoBand T totalCopies reverseX lin := by
  unfold remapBandCpk remapNoBand
  dsimp only
  have hlo_ge : totalCopies ≤ tiles totalCopies cpk * cpk := le_tiles_mul totalCopies cpk hcpk
  have hlin_lo : lin < tiles totalCopies cpk * cpk * T :=
    lt_of_lt_of_le hlin (Nat.mul_le_mul_right T hlo_ge)
  simp only [Nat.div_one, Nat.mod_one, Nat.zero_mul, Nat.not_lt_zero, ↓reduceIte,
    Nat.sub_zero, Nat.zero_add, Nat.div_eq_of_lt hlin_lo, Nat.mod_eq_of_lt hlin_lo,
    min_eq_left hlo_ge]

/-- Effective `(cpk, B)` selected from optional `l2Band = some (seq, maxRows, cpk, minBandCtas)`:
`none` selects unbanded `(1, 1)` (`remapBandCpk_one_eq_noBand`), while `some` invokes `balancedBandCount`. -/
def gridBandParams (T totalCopies : ℕ) (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) : ℕ × ℕ :=
  match l2Band with
  | none => (1, 1)
  | some (seq, maxRows, cpk, minBandCtas) =>
      (max cpk 1, balancedBandCount seq maxRows (max cpk 1) minBandCtas T totalCopies)

/-- `gridBandParams` always yields valid `0 < cpk`, `0 < B`, and `B ≤ tiles totalCopies cpk`. -/
theorem gridBandParams_valid (T totalCopies : ℕ) (htot : 0 < totalCopies)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) :
    let bp := gridBandParams T totalCopies l2Band
    0 < bp.1 ∧ 0 < bp.2 ∧ bp.2 ≤ tiles totalCopies bp.1 := by
  cases l2Band with
  | none =>
    dsimp only [gridBandParams]
    have hG : tiles totalCopies 1 = totalCopies := by
      simpa using tiles_mul_exact totalCopies 1 (by omega)
    exact ⟨by omega, by omega, by rw [hG]; omega⟩
  | some cfg =>
    rcases cfg with ⟨seq, maxRows, cpk, minBandCtas⟩
    dsimp only [gridBandParams]
    have hcpk : 0 < max cpk 1 := by omega
    have hb := balancedBandCount_bounds seq maxRows (max cpk 1) minBandCtas T totalCopies hcpk htot
    exact ⟨hcpk, hb.1, hb.2⟩

/-- Full 3D CTA-grid coordinate remap matching `surface::emit_causal_tile_outer_remap_banded`
(`surface.rs:1127-1244`) over mathematical `ℕ` indices (assuming launch grid products fit without
unsigned 32-bit overflow, distinct from wrapping `u32` PTX arithmetic).
Preserves `sub = x % groupX`, linearizes `(x / groupX, y, z)` (`x` innermost), applies `remapBandCpk`
with `gridBandParams` (balanced L2 banding or unbanded `B = 1`), and unpacks `((tile * innerX + innerGroup, outY, outZ), sub)`. -/
def remapGrid3D (groupX innerX T ny nz : ℕ) (reverseX : Bool)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) (x y z : ℕ) : (ℕ × ℕ × ℕ) × ℕ :=
  let gx := T * innerX
  let totalCopies := ny * nz * innerX
  let sub := x % groupX
  let x' := x / groupX
  let lin := (z * ny + y) * gx + x'
  let bp := gridBandParams T totalCopies l2Band
  let rc := remapBandCpk T totalCopies bp.1 bp.2 reverseX lin
  let innerGroup := rc.2 % innerX
  let yz := rc.2 / innerX
  let outX := rc.1 * innerX + innerGroup
  let outY := yz / nz
  let outZ := yz % nz
  ((outX, outY, outZ), sub)

/-- Inverse 3D CTA-grid map for `remapGrid3D`. -/
def unmapGrid3D (groupX innerX T ny nz : ℕ) (reverseX : Bool)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) (outX outY outZ sub : ℕ) : ℕ × ℕ × ℕ :=
  let gx := T * innerX
  let totalCopies := ny * nz * innerX
  let tile := outX / innerX
  let innerGroup := outX % innerX
  let copy := (outY * nz + outZ) * innerX + innerGroup
  let bp := gridBandParams T totalCopies l2Band
  let lin := unmapBandCpk T totalCopies bp.1 bp.2 reverseX tile copy
  let x' := lin % gx
  let zy := lin / gx
  let y := zy % ny
  let z := zy / ny
  let x := x' * groupX + sub
  (x, y, z)

private theorem div_lt_gx {groupX innerX T x : ℕ} (hx : x < groupX * T * innerX) :
    x / groupX < T * innerX := by
  refine div_lt_of_lt_mul_right ?_
  have heq : groupX * T * innerX = T * innerX * groupX := by ring
  omega

/-- Every valid 3D CTA coordinate `(x < groupX * T * innerX, y < ny, z < nz)` maps into valid
`((outX < T * innerX, outY < ny, outZ < nz), sub < groupX)`. -/
theorem remapGrid3D_bounds (groupX innerX T ny nz : ℕ) (reverseX : Bool)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) (x y z : ℕ)
    (hgroup : 0 < groupX) (hinner : 0 < innerX) (hT : 0 < T) (hny : 0 < ny) (hnz : 0 < nz)
    (hx : x < groupX * T * innerX) (hy : y < ny) (hz : z < nz) :
    let res := remapGrid3D groupX innerX T ny nz reverseX l2Band x y z
    res.1.1 < T * innerX ∧ res.1.2.1 < ny ∧ res.1.2.2 < nz ∧ res.2 < groupX := by
  dsimp only [remapGrid3D]
  set gx := T * innerX
  set totalCopies := ny * nz * innerX
  have htot : 0 < totalCopies := Nat.mul_pos (Nat.mul_pos hny hnz) hinner
  have hsub : x % groupX < groupX := Nat.mod_lt x hgroup
  have hx' : x / groupX < gx := div_lt_gx hx
  have hzy : z * ny + y < nz * ny := pack_lt hz hy
  have hlin : (z * ny + y) * gx + x / groupX < totalCopies * T := by
    have h1 := pack_lt hzy hx'
    have h2 : nz * ny * gx = totalCopies * T := by dsimp only [gx, totalCopies]; ring
    omega
  have ⟨hcpk, hB, hB_le⟩ := gridBandParams_valid T totalCopies htot l2Band
  set bp := gridBandParams T totalCopies l2Band
  set rc := remapBandCpk T totalCopies bp.1 bp.2 reverseX ((z * ny + y) * gx + x / groupX)
  have hrc : rc.1 < T ∧ rc.2 < totalCopies :=
    remapBandCpk_bounds T totalCopies bp.1 bp.2 reverseX ((z * ny + y) * gx + x / groupX) hT hcpk hB hB_le hlin
  have hig : rc.2 % innerX < innerX := Nat.mod_lt rc.2 hinner
  have hyz : rc.2 / innerX < ny * nz := div_lt_of_lt_mul_right hrc.2
  exact ⟨pack_lt hrc.1 hig, div_lt_of_lt_mul_right hyz, Nat.mod_lt _ hnz, hsub⟩

/-- Every valid logical coordinate `((outX < T * innerX, outY < ny, outZ < nz), sub < groupX)`
reconstructs a valid 3D CUDA CTA coordinate `(x < groupX * T * innerX, y < ny, z < nz)`
(certifying surjectivity of `remapGrid3D` inside the launch grid). -/
theorem unmapGrid3D_bounds (groupX innerX T ny nz : ℕ) (reverseX : Bool)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) (outX outY outZ sub : ℕ)
    (hinner : 0 < innerX) (hT : 0 < T) (hny : 0 < ny)
    (houtX : outX < T * innerX) (houtY : outY < ny) (houtZ : outZ < nz) (hsub : sub < groupX) :
    let orig := unmapGrid3D groupX innerX T ny nz reverseX l2Band outX outY outZ sub
    orig.1 < groupX * T * innerX ∧ orig.2.1 < ny ∧ orig.2.2 < nz := by
  dsimp only [unmapGrid3D]
  set gx := T * innerX
  set totalCopies := ny * nz * innerX
  have hgx : 0 < gx := Nat.mul_pos hT hinner
  have htile : outX / innerX < T := div_lt_of_lt_mul_right houtX
  have hig : outX % innerX < innerX := Nat.mod_lt outX hinner
  have hyz : outY * nz + outZ < ny * nz := pack_lt houtY houtZ
  set copy := (outY * nz + outZ) * innerX + outX % innerX
  have hcopy : copy < totalCopies := pack_lt hyz hig
  have htot : 0 < totalCopies := Nat.zero_lt_of_lt hcopy
  have ⟨hcpk, hB, hB_le⟩ := gridBandParams_valid T totalCopies htot l2Band
  set bp := gridBandParams T totalCopies l2Band
  set lin := unmapBandCpk T totalCopies bp.1 bp.2 reverseX (outX / innerX) copy
  have hlin : lin < totalCopies * T :=
    unmapBandCpk_bounds T totalCopies bp.1 bp.2 reverseX (outX / innerX) copy hT hcpk hB hB_le htile hcopy
  have hlin_grid : lin < (nz * ny) * gx := by
    have heq : nz * ny * gx = totalCopies * T := by dsimp only [gx, totalCopies]; ring
    omega
  have hx' : lin % gx < gx := Nat.mod_lt lin hgx
  have hzy : lin / gx < nz * ny := div_lt_of_lt_mul_right hlin_grid
  have hx : lin % gx * groupX + sub < groupX * T * innerX := by
    have h1 := pack_lt hx' hsub
    have heq : gx * groupX = groupX * T * innerX := by dsimp only [gx]; ring
    omega
  exact ⟨hx, Nat.mod_lt _ hny, div_lt_of_lt_mul_right hzy⟩

/-- Left inverse of full 3D grid remap: zero duplicate CTAs across `(group_x, inner_x, y, z, l2_band)`. -/
theorem unmapGrid3D_remapGrid3D (groupX innerX T ny nz : ℕ) (reverseX : Bool)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) (x y z : ℕ)
    (hinner : 0 < innerX) (hT : 0 < T) (hny : 0 < ny) (hnz : 0 < nz)
    (hx : x < groupX * T * innerX) (hy : y < ny) (hz : z < nz) :
    let res := remapGrid3D groupX innerX T ny nz reverseX l2Band x y z
    unmapGrid3D groupX innerX T ny nz reverseX l2Band res.1.1 res.1.2.1 res.1.2.2 res.2 = (x, y, z) := by
  dsimp only [remapGrid3D, unmapGrid3D]
  set gx := T * innerX
  set totalCopies := ny * nz * innerX
  have htot : 0 < totalCopies := Nat.mul_pos (Nat.mul_pos hny hnz) hinner
  have hx' : x / groupX < gx := div_lt_gx hx
  have hzy : z * ny + y < nz * ny := pack_lt hz hy
  set lin := (z * ny + y) * gx + x / groupX
  have hlin : lin < totalCopies * T := by
    have h1 := pack_lt hzy hx'
    have h2 : nz * ny * gx = totalCopies * T := by dsimp only [gx, totalCopies]; ring
    dsimp only [lin]
    omega
  have ⟨hcpk, hB, hB_le⟩ := gridBandParams_valid T totalCopies htot l2Band
  set bp := gridBandParams T totalCopies l2Band
  set rc := remapBandCpk T totalCopies bp.1 bp.2 reverseX lin
  have hig : rc.2 % innerX < innerX := Nat.mod_lt rc.2 hinner
  have hinv : unmapBandCpk T totalCopies bp.1 bp.2 reverseX rc.1 rc.2 = lin :=
    unmapBandCpk_remapBandCpk T totalCopies bp.1 bp.2 reverseX lin hT hcpk hB hB_le hlin
  rw [pack_div hig, pack_mod hig, Nat.div_add_mod' (rc.2 / innerX) nz, Nat.div_add_mod' rc.2 innerX, hinv]
  dsimp only [lin]
  rw [pack_mod hx', pack_div hx', pack_mod hy, pack_div hy, Nat.div_add_mod' x groupX]

/-- Right inverse of full 3D grid remap: zero dropped logical `(outX, outY, outZ, sub)` coordinates. -/
theorem remapGrid3D_unmapGrid3D (groupX innerX T ny nz : ℕ) (reverseX : Bool)
    (l2Band : Option (ℕ × ℕ × ℕ × ℕ)) (outX outY outZ sub : ℕ)
    (hinner : 0 < innerX)
    (houtX : outX < T * innerX) (houtY : outY < ny) (houtZ : outZ < nz) (hsub : sub < groupX) :
    let orig := unmapGrid3D groupX innerX T ny nz reverseX l2Band outX outY outZ sub
    remapGrid3D groupX innerX T ny nz reverseX l2Band orig.1 orig.2.1 orig.2.2 = ((outX, outY, outZ), sub) := by
  dsimp only [remapGrid3D, unmapGrid3D]
  set gx := T * innerX
  set totalCopies := ny * nz * innerX
  have htile : outX / innerX < T := div_lt_of_lt_mul_right houtX
  have hig : outX % innerX < innerX := Nat.mod_lt outX hinner
  have hyz : outY * nz + outZ < ny * nz := pack_lt houtY houtZ
  set copy := (outY * nz + outZ) * innerX + outX % innerX
  have hcopy : copy < totalCopies := pack_lt hyz hig
  have htot : 0 < totalCopies := Nat.zero_lt_of_lt hcopy
  have ⟨hcpk, hB, hB_le⟩ := gridBandParams_valid T totalCopies htot l2Band
  set bp := gridBandParams T totalCopies l2Band
  set lin := unmapBandCpk T totalCopies bp.1 bp.2 reverseX (outX / innerX) copy
  have hinv : remapBandCpk T totalCopies bp.1 bp.2 reverseX lin = (outX / innerX, copy) :=
    remapBandCpk_unmapBandCpk T totalCopies bp.1 bp.2 reverseX (outX / innerX) copy hcpk hB hB_le htile hcopy
  rw [pack_mod hsub, pack_div hsub, Nat.div_add_mod' (lin / gx) ny, Nat.div_add_mod' lin gx, hinv]
  dsimp only [copy]
  rw [pack_mod hig, pack_div hig, Nat.div_add_mod' outX innerX, pack_div houtZ, pack_mod houtZ]

end Rime.AttentionWork
