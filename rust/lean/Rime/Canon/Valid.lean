import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Sum
import Rime.Canon.Slices
import Rime.Layout

/-!
# A canonicalization graph's validation (`rime_canon::cert::arena_valid`)

`arena_valid` accepts exactly the well-formed CSR graphs whose canonicalization counts fit
their integer types (`ValidCsr`, `CountsFit`), and reports their size (`GraphSize`): every node's
payload and edge ranges ordered and in bounds (ranges may be shared), every edge naming a node, at
most `u32::MAX` nodes and at most `u32::MAX` children a node, and the counts canonicalization keeps
bounded within `usize` and `u64` by the graph's edge positions and payload bytes.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- Node `u`'s payload range. -/
def payloadLen (g : cert.GraphView) (u : ℕ) : ℕ := at! g.payload_ends u - at! g.payload_starts u

/-- Node `u`'s children: its edge range's length. -/
def degree (g : cert.GraphView) (u : ℕ) : ℕ := at! g.edge_ends u - at! g.edge_starts u

/-- Node `u`'s children, in edge order. -/
def kidsOf (g : cert.GraphView) (u : ℕ) : List ℕ :=
  (List.range' (at! g.edge_starts u) (degree g u)).map (at! g.edges)

theorem mem_kidsOf {g : cert.GraphView} {u c : ℕ} : c ∈ kidsOf g u ↔
    ∃ e, at! g.edge_starts u ≤ e ∧ e < at! g.edge_ends u ∧ c = at! g.edges e := by
  simp only [kidsOf, degree, List.mem_map, List.mem_range'_1]
  constructor
  · rintro ⟨e, ⟨h1, h2⟩, rfl⟩; exact ⟨e, h1, by omega, rfl⟩
  · rintro ⟨e, h1, h2, rfl⟩; exact ⟨e, ⟨h1, by omega⟩, rfl⟩

/-- Each entry of a list that is the children in some order is an edge's. -/
theorem kids_of_perm {g : cert.GraphView} {u : ℕ} {l : List Std.U32}
    (h : (l.map (·.val)).Perm (kidsOf g u)) : ∀ i < l.length, ∃ e, at! g.edge_starts u ≤ e ∧
      e < at! g.edge_ends u ∧ (l[i]!).val = at! g.edges e := by
  intro i hi
  rw [getElem!_pos l i hi]
  exact mem_kidsOf.mp (h.subset (List.mem_map.mpr ⟨_, List.getElem_mem hi, rfl⟩))

/-- Node `u`'s ranges are ordered and in bounds, and each of its edges names one of `n` nodes. -/
def NodeOk (g : cert.GraphView) (n u : ℕ) : Prop :=
  at! g.payload_starts u ≤ at! g.payload_ends u ∧ at! g.payload_ends u ≤ g.payloads.length ∧
  at! g.edge_starts u ≤ at! g.edge_ends u ∧ at! g.edge_ends u ≤ g.edges.length ∧
  ∀ i, at! g.edge_starts u ≤ i → i < at! g.edge_ends u → at! g.edges i < n

/-- A well-formed CSR graph of at most `u32::MAX` nodes. -/
structure ValidCsr (g : cert.GraphView) : Prop where
  nodes : g.kinds.length ≤ U32.max
  payload_starts : g.payload_starts.length = g.kinds.length
  payload_ends : g.payload_ends.length = g.kinds.length
  edge_starts : g.edge_starts.length = g.kinds.length
  edge_ends : g.edge_ends.length = g.kinds.length
  node : ∀ u < g.kinds.length, NodeOk g g.kinds.length u

/-- The edge positions of the first `u` nodes (a shared range counted for each). -/
abbrev edgesUpTo (g : cert.GraphView) : ℕ → ℕ := sumUpTo (degree g)

/-- The payload bytes of the first `u` nodes (likewise). -/
abbrev payloadUpTo (g : cert.GraphView) : ℕ → ℕ := sumUpTo (payloadLen g)

/-- The most children any of the first `u` nodes has. -/
def widestUpTo (g : cert.GraphView) : ℕ → ℕ
  | 0 => 0
  | u + 1 => max (widestUpTo g u) (degree g u)

/-- `count` values of `T` fit one allocation: at most `isize::MAX` bytes (`Layout::array`), past
which `Vec` panics, at the target's `size_of::<T>()`. -/
def ArrayFits (T : Type) (count : ℕ) : Prop :=
  ((count * (core.mem.size_of.read T).val : ℕ) : ℤ) ≤ Isize.max

/-- Canonicalization's buffers fit their allocations (`buffers_fit`): `n + 1` entries of each
per-node buffer and `widest` of each per-container one. -/
def BuffersFit (n widest : ℕ) : Prop :=
  n + 1 ≤ Usize.max ∧
  ArrayFits (Std.Array Std.U8 32#usize) (n + 1) ∧ ArrayFits Std.Usize (n + 1) ∧
  ArrayFits Std.U32 (n + 1) ∧ ArrayFits Bool (n + 1) ∧ ArrayFits (alloc.vec.Vec Std.U32) (n + 1) ∧
  ArrayFits (Std.Array Std.U8 32#usize) widest ∧ ArrayFits cert.EdgeSortKey widest ∧
  ArrayFits Std.U32 widest

/-- What canonicalizing `g` counts fits `usize` and `u64` (`arena_valid`'s bound), and its buffers
their allocations: at most `u32::MAX` children a node, its payload bytes within `u64`, its `4n`
node visits and `8 · usize::BITS` steps an edge position within `usize`. -/
def CountsFit (g : cert.GraphView) : Prop :=
  (∀ u < g.kinds.length, degree g u ≤ U32.max) ∧
  payloadUpTo g g.kinds.length ≤ U64.max ∧
  g.kinds.length * 4 ≤ Usize.max ∧
  edgesUpTo g g.kinds.length * (8 * System.Platform.numBits) ≤ Usize.max ∧
  BuffersFit g.kinds.length (widestUpTo g g.kinds.length)

/-! ## The loops -/

/-- What the targets check has found by edge `s.2` (from `ei`): none past `n`, or one. -/
def EdgesChecked (edges : Slice Std.U32) (n ee ei : Std.Usize) (s : Option Std.U32 × Std.Usize) :
    Prop :=
  ei.val ≤ s.2.val ∧
    (s.1 = none ↔ ∀ i, ei.val ≤ i → i < min s.2.val ee.val → at! edges i < n.val)

/-- The targets check: none past `n` among `edges[ei..ee]`, or one found. -/
@[step]
theorem arena_valid_loop0_loop0_spec (edges : Slice Std.U32) (n ee ei : Std.Usize)
    (hee : ee.val ≤ edges.length) :
    cert.arena_valid_loop0_loop0 edges n none ee ei
      ⦃ r => r = none ↔ ∀ i, ei.val ≤ i → i < ee.val → at! edges i < n.val ⦄ := by
  unfold cert.arena_valid_loop0_loop0
  apply loop.spec_decr_nat (fun (s : Option Std.U32 × Std.Usize) => ee.val - s.2.val)
    (EdgesChecked edges n ee ei)
  · rintro ⟨invalid, ei'⟩ ⟨hle, hiff⟩
    dsimp only at hle hiff ⊢
    unfold cert.arena_valid_loop0_loop0.body
    rcases invalid with _ | bad
    · simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hlt' : ei'.val < ee.val := by scalar_tac
        step as ⟨t, ht⟩
        have hval : at! edges ei'.val = t.val := by rw [ht, at!_eq _ _ (by omega)]
        simp only [lift, bind_ok]
        have hc := cast_u32_usize t
        split
        · rename_i hge
          step as ⟨ei1, hei1⟩
          refine ⟨⟨by dsimp only; omega, ?_⟩, by omega⟩
          dsimp only
          simp only [reduceCtorEq, false_iff, not_forall]
          refine ⟨ei'.val, hle, by omega, ?_⟩
          rw [hval]
          scalar_tac
        · rename_i hlt2
          step as ⟨ei1, hei1⟩
          refine ⟨⟨by dsimp only; omega, ?_⟩, by omega⟩
          dsimp only
          simp only [true_iff]
          intro i h1 h2
          by_cases hi : i < min ei'.val ee.val
          · exact (hiff.mp rfl) i h1 hi
          · have : i = ei'.val := by omega
            subst this
            rw [hval]
            scalar_tac
      · rename_i hge
        simp only [WP.spec_ok, true_iff]
        intro i h1 h2
        exact (hiff.mp rfl) i h1 (by scalar_tac)
    · simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
        WP.spec_ok, reduceCtorEq, false_iff]
      simp only [reduceCtorEq, false_iff, not_forall] at hiff
      obtain ⟨i, h1, h2, h3⟩ := hiff
      exact fun hall => h3 (hall i h1 (by omega))
  · refine ⟨le_refl _, ?_⟩
    simp only [true_iff]
    intro i h1 h2
    omega

/-- What `arena_valid`'s node loop has found by node `u` (`invalid`, `counted`, the edge
positions, payload bytes and widest container counted, `u`). -/
def Scanned (g : cert.GraphView)
    (s : Option Std.U32 × Bool × Std.Usize × Std.U64 × Std.Usize × Std.Usize) : Prop :=
  match s with
  | (invalid, counted, ep, pb, widest, u) =>
    u.val ≤ g.kinds.length ∧
    (invalid = none → counted = true →
      (∀ v < u.val, NodeOk g g.kinds.length v ∧ degree g v ≤ U32.max) ∧
      ep.val = edgesUpTo g u.val ∧ pb.val = payloadUpTo g u.val ∧ widest.val = widestUpTo g u.val) ∧
    (invalid ≠ none → ∃ v < g.kinds.length, ¬ NodeOk g g.kinds.length v) ∧
    (counted = false → ¬ CountsFit g)

/-- What `arena_valid`'s node loop ends with. -/
def ScanDone (g : cert.GraphView)
    (s : Option Std.U32 × Bool × Std.Usize × Std.U64 × Std.Usize) : Prop :=
  match s with
  | (invalid, counted, ep, pb, widest) =>
    (invalid = none → counted = true →
      (∀ v < g.kinds.length, NodeOk g g.kinds.length v ∧ degree g v ≤ U32.max) ∧
      ep.val = edgesUpTo g g.kinds.length ∧ pb.val = payloadUpTo g g.kinds.length ∧
      widest.val = widestUpTo g g.kinds.length) ∧
    (invalid ≠ none → ∃ v < g.kinds.length, ¬ NodeOk g g.kinds.length v) ∧
    (counted = false → ¬ CountsFit g)

theorem not_countsFit_of_edges (g : cert.GraphView) {u : ℕ} (hu : u < g.kinds.length)
    (h : Usize.max < edgesUpTo g (u + 1)) : ¬ CountsFit g := by
  rintro ⟨-, -, -, hfit, -⟩
  have : edgesUpTo g (u + 1) ≤ edgesUpTo g g.kinds.length :=
    sumUpTo_mono_right _ (show u + 1 ≤ g.kinds.length by omega)
  have : 1 ≤ 8 * System.Platform.numBits := by
    rcases System.Platform.numBits_eq with h | h <;> simp [h]
  have := Nat.le_mul_of_pos_right (edgesUpTo g g.kinds.length) this
  omega

theorem not_countsFit_of_payload (g : cert.GraphView) {u : ℕ} (hu : u < g.kinds.length)
    (h : U64.max < payloadUpTo g (u + 1)) : ¬ CountsFit g := by
  rintro ⟨-, hfit, -, -, -⟩
  have : payloadUpTo g (u + 1) ≤ payloadUpTo g g.kinds.length :=
    sumUpTo_mono_right _ (show u + 1 ≤ g.kinds.length by omega)
  omega

/-- `arena_valid`'s node loop: every node checked, and what it counts, unless it finds an invalid
node or a count past its bound. -/
@[step]
theorem arena_valid_loop0_spec (g : cert.GraphView)
    (hps : g.payload_starts.length = g.kinds.length) (hpe : g.payload_ends.length = g.kinds.length)
    (hes : g.edge_starts.length = g.kinds.length) (hee : g.edge_ends.length = g.kinds.length) :
    cert.arena_valid_loop0 g.payload_starts g.payload_ends g.edge_starts g.edge_ends g.edges
      (Slice.len g.kinds) (Slice.len g.payloads) (Slice.len g.edges) none true 0#usize 0#u64 0#usize
      0#usize ⦃ r => ScanDone g r ⦄ := by
  unfold cert.arena_valid_loop0
  apply loop.spec_decr_nat
    (fun (s : Option Std.U32 × Bool × Std.Usize × Std.U64 × Std.Usize × Std.Usize) =>
      g.kinds.length - s.2.2.2.2.2.val)
    (Scanned g)
  · rintro ⟨invalid, counted, ep, pb, widest, u⟩ ⟨hu, hok, hbad, hcount⟩
    dsimp only at hu hok hbad hcount ⊢
    unfold cert.arena_valid_loop0.body
    rcases invalid with _ | bad
    · simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      rcases counted with _ | _
      · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
        exact ⟨fun _ h => by simp at h, fun h => by simp at h, fun _ => hcount rfl⟩
      simp only [↓reduceIte]
      obtain ⟨hprev, hep, hpb, hwid⟩ := hok rfl rfl
      split
      · rename_i hun
        have hun' : u.val < g.kinds.length := by simpa [Slice.len] using hun
        step as ⟨ps, hps_⟩
        step as ⟨pe, hpe_⟩
        step as ⟨es, hes_⟩
        step as ⟨ee, hee_⟩
        have hps' : ps.val = at! g.payload_starts u.val := by
          rw [hps_, at!_eq _ _ (by rw [hps]; exact hun')]
        have hpe' : pe.val = at! g.payload_ends u.val := by
          rw [hpe_, at!_eq _ _ (by rw [hpe]; exact hun')]
        have hes' : es.val = at! g.edge_starts u.val := by
          rw [hes_, at!_eq _ _ (by rw [hes]; exact hun')]
        have hee' : ee.val = at! g.edge_ends u.val := by
          rw [hee_, at!_eq _ _ (by rw [hee]; exact hun')]
        have hu1 : u.val + 1 ≤ Usize.max := by scalar_tac
        -- a range out of order or past its buffer names node `u`
        have hbad : ¬ NodeOk g g.kinds.length u.val → ∀ (b : Std.U32) (u1 : Std.Usize),
            u1.val = u.val + 1 →
            Scanned g (some b, true, ep, pb, widest, u1) ∧ g.kinds.length - u1.val <
              g.kinds.length - u.val := by
          intro hno b u1 hu1'
          refine ⟨⟨by omega, fun h => by simp at h, fun _ => ⟨u.val, hun', hno⟩,
            fun h => by simp at h⟩, by omega⟩
        split
        · rename_i h1
          simp only [lift, bind_ok]
          step as ⟨u1, hu1'⟩
          exact hbad (fun hn => by have := hn.1; scalar_tac) _ u1 hu1'
        split
        · rename_i h1 h2
          simp only [lift, bind_ok]
          step as ⟨u1, hu1'⟩
          exact hbad (fun hn => by have := hn.2.1; simp only [Slice.len] at h2; scalar_tac) _ u1 hu1'
        split
        · rename_i h1 h2 h3
          simp only [lift, bind_ok]
          step as ⟨u1, hu1'⟩
          exact hbad (fun hn => by have := hn.2.2.1; scalar_tac) _ u1 hu1'
        split
        · rename_i h1 h2 h3 h4
          simp only [lift, bind_ok]
          step as ⟨u1, hu1'⟩
          exact hbad (fun hn => by have := hn.2.2.2.1; simp only [Slice.len] at h4; scalar_tac) _ u1
            hu1'
        rename_i h1 h2 h3 h4
        have hps_le : at! g.payload_starts u.val ≤ at! g.payload_ends u.val := by scalar_tac
        have hpe_le : at! g.payload_ends u.val ≤ g.payloads.length := by
          simp only [Slice.len] at h2; scalar_tac
        have hes_le : at! g.edge_starts u.val ≤ at! g.edge_ends u.val := by scalar_tac
        have hee_le : at! g.edge_ends u.val ≤ g.edges.length := by
          simp only [Slice.len] at h4; scalar_tac
        step with arena_valid_loop0_loop0_spec as ⟨inv1, hinv1⟩
        -- node `u` is well formed exactly where its edges' targets are nodes
        have hnode : inv1 = none ↔ NodeOk g g.kinds.length u.val := by
          rw [hinv1]
          simp only [NodeOk, Slice.len] at *
          constructor
          · intro h
            exact ⟨hps_le, hpe_le, hes_le, hee_le, fun i hi1 hi2 => by
              have := h i (by omega) (by omega); simpa using this⟩
          · rintro ⟨-, -, -, -, h⟩ i hi1 hi2
            have := h i (by omega) (by omega)
            simpa using this
        step as ⟨d, hd⟩
        have hdeg : d.val = degree g u.val := by simp only [degree]; omega
        step as ⟨o, ho⟩
        step as ⟨pl, hpl⟩
        have hplen : pl.val = payloadLen g u.val := by simp only [payloadLen]; omega
        step as ⟨pl64, hpl64_⟩
        have hpl64 : pl64.val = pl.val := by rw [hpl64_, cast_usize_u64]
        step as ⟨o1, ho1⟩
        have hsucc_e : edgesUpTo g (u.val + 1) = edgesUpTo g u.val + degree g u.val :=
          sumUpTo_succ _ _
        have hsucc_p : payloadUpTo g (u.val + 1) = payloadUpTo g u.val + payloadLen g u.val :=
          sumUpTo_succ _ _
        have hbadnode : inv1 ≠ none → ∃ v < g.kinds.length, ¬ NodeOk g g.kinds.length v :=
          fun h => ⟨u.val, hun', fun hn => h (hnode.mpr hn)⟩
        rcases o with _ | edges
        · -- the edge positions overflow `usize`
          dsimp only at ho ⊢
          simp only [bind_ok]
          step as ⟨u1, hu1'⟩
          refine ⟨⟨by omega, fun _ h => by simp at h, hbadnode, fun _ => ?_⟩, by omega⟩
          exact not_countsFit_of_edges g hun' (by rw [hsucc_e, ← hep, ← hdeg]; scalar_tac)
        rcases o1 with _ | bytes
        · -- the payload bytes overflow `u64`
          dsimp only at ho ho1 ⊢
          simp only [bind_ok]
          step as ⟨u1, hu1'⟩
          refine ⟨⟨by omega, fun _ h => by simp at h, hbadnode, fun _ => ?_⟩, by omega⟩
          exact not_countsFit_of_payload g hun' (by rw [hsucc_p, ← hpb, ← hplen]; scalar_tac)
        dsimp only at ho ho1 ⊢
        simp only [lift, bind_ok]
        have hm32 : (UScalar.cast .Usize core.num.U32.MAX).val = U32.max := by
          rw [cast_usize_val _ (by rw [u32_max_val]; exact u32_le_usize), u32_max_val]
        split
        · -- counted: the widest container so far
          rename_i hdle
          have hwid' : (if d > widest then ok d else ok widest : Result Std.Usize) =
              ok (if d > widest then d else widest) := by split <;> rfl
          rw [hwid']
          simp only [bind_ok]
          step as ⟨u1, hu1'⟩
          refine ⟨⟨by omega, fun hi _ => ⟨?_, ?_, ?_, ?_⟩, hbadnode, fun h => by simp at h⟩, by omega⟩
          · intro v hv
            by_cases hvu : v = u.val
            · subst hvu
              exact ⟨hnode.mp hi, by rw [← hdeg]; scalar_tac⟩
            · exact hprev v (by omega)
          · rw [hu1', hsucc_e, ← hep, ← hdeg]; scalar_tac
          · rw [hu1', hsucc_p, ← hpb, ← hplen]; scalar_tac
          · rw [hu1']
            simp only [widestUpTo, ← hwid, ← hdeg]
            split <;> scalar_tac
        · -- a container past `u32::MAX` children
          rename_i hdgt
          simp only [bind_ok]
          step as ⟨u1, hu1'⟩
          refine ⟨⟨by omega, fun _ h => by simp at h, hbadnode, fun _ => ?_⟩, by omega⟩
          rintro ⟨hdeg', -⟩
          have := hdeg' u.val hun'
          rw [← hdeg] at this
          scalar_tac
      · rename_i hge
        simp only [WP.spec_ok]
        have hun : u.val = g.kinds.length := by simp only [Slice.len] at hge; scalar_tac
        refine ⟨fun _ _ => ⟨fun v hv => hprev v (by omega), by rw [hep, hun], by rw [hpb, hun],
          by rw [hwid, hun]⟩, fun h => by simp at h, fun h => by simp at h⟩
    · simp only [core.option.Option.is_none, Option.isNone_some, Bool.false_eq_true, ↓reduceIte,
        WP.spec_ok]
      exact ⟨fun h => by simp at h, fun _ => hbad (by simp), hcount⟩
  · refine ⟨by simp, fun _ _ => ⟨fun v hv => absurd hv (by simp), rfl, rfl, rfl⟩, by simp, by simp⟩

/-! ## The layout bound -/

/-- `array_fits::<T>(count)`: whether `count` values of `T` fit one allocation. -/
@[step]
theorem array_fits_spec (T : Type) (count : Std.Usize) :
    cert.array_fits T count ⦃ b => b = true ↔ ArrayFits T count.val ⦄ := by
  unfold cert.array_fits core.mem.size_of
  simp only [lift, bind_ok]
  have hm := Usize.checked_mul_bv_spec count (core.mem.size_of.read T)
  have hmax := isize_max_hcast
  have hle := isize_max_le_usize_max
  split at hm
  · rename_i bytes heq
    simp only [heq, WP.spec_ok, decide_eq_true_eq, ArrayFits]
    obtain ⟨-, hb, -⟩ := hm
    constructor
    · intro h
      have h' : (bytes.val : ℤ) ≤ ((IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val : ℤ) := by
        exact_mod_cast h
      rw [hmax, hb] at h'
      exact_mod_cast h'
    · intro h
      show bytes.val ≤ (IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val
      have : ((bytes.val : ℕ) : ℤ) ≤ ((IScalar.hcast .Usize core.num.Isize.MAX : Std.Usize).val : ℤ) := by
        rw [hb, hmax]; exact_mod_cast h
      exact_mod_cast this
  · rename_i heq
    simp only [heq, WP.spec_ok, Bool.false_eq_true, false_iff, ArrayFits, not_le]
    have : (Usize.max : ℤ) < ((count.val * (core.mem.size_of.read T).val : ℕ) : ℤ) := by
      exact_mod_cast hm
    omega

/-- `buffers_fit(n, widest)`: whether canonicalization's buffers fit their allocations. -/
@[step]
theorem buffers_fit_spec (n widest : Std.Usize) :
    cert.buffers_fit n widest ⦃ b => b = true ↔ BuffersFit n.val widest.val ⦄ := by
  unfold cert.buffers_fit
  step as ⟨o, ho⟩
  rcases o with _ | entries
  · dsimp only at ho ⊢
    simp only [WP.spec_ok, Bool.false_eq_true, false_iff, BuffersFit, not_and]
    intro h
    scalar_tac
  · dsimp only at ho ⊢
    obtain ⟨-, he, -⟩ := ho
    have hfit : n.val + 1 ≤ Usize.max := by scalar_tac
    simp only [BuffersFit, ← he]
    step*

/-! ## The validation -/

/-- `arena_valid(g)`: `Ok` with the graph's size exactly where the graph is valid and its counts
fit. -/
@[step]
theorem arena_valid_spec (g : cert.GraphView) :
    cert.arena_valid g ⦃ r => match r with
      | .Ok size => ValidCsr g ∧ CountsFit g ∧
          size.edge_positions.val = edgesUpTo g g.kinds.length ∧
          size.payload_bytes.val = payloadUpTo g g.kinds.length
      | .Err _ => ¬ (ValidCsr g ∧ CountsFit g) ⦄ := by
  unfold cert.arena_valid cert.GraphView.node_count
  simp only [lift, bind_ok]
  have hmax32 : (UScalar.cast .Usize core.num.U32.MAX).val = U32.max := by
    rw [cast_usize_val _ (by rw [u32_max_val]; exact u32_le_usize), u32_max_val]
  split
  · rename_i hn
    simp only [WP.spec_ok]
    rintro ⟨hv, -⟩
    have := hv.nodes
    simp only [Slice.len] at hn
    scalar_tac
  rename_i hn
  have hn' : g.kinds.length ≤ U32.max := by simp only [Slice.len] at hn; scalar_tac
  split
  · rename_i h; simp only [WP.spec_ok]; rintro ⟨hv, -⟩; simp [Slice.len, hv.payload_starts] at h
  split
  · rename_i h1 h; simp only [WP.spec_ok]; rintro ⟨hv, -⟩; simp [Slice.len, hv.payload_ends] at h
  split
  · rename_i h1 h2 h; simp only [WP.spec_ok]; rintro ⟨hv, -⟩; simp [Slice.len, hv.edge_starts] at h
  split
  · rename_i h1 h2 h3 h; simp only [WP.spec_ok]; rintro ⟨hv, -⟩; simp [Slice.len, hv.edge_ends] at h
  rename_i h1 h2 h3 h4
  have hps : g.payload_starts.length = g.kinds.length := by simpa [Slice.len] using h1
  have hpe : g.payload_ends.length = g.kinds.length := by simpa [Slice.len] using h2
  have hes : g.edge_starts.length = g.kinds.length := by simpa [Slice.len] using h3
  have hee : g.edge_ends.length = g.kinds.length := by simpa [Slice.len] using h4
  apply WP.spec_bind (arena_valid_loop0_spec g hps hpe hes hee)
  rintro ⟨invalid, counted, ep, pb, widest⟩ ⟨hok, hbad, hcount⟩
  simp only [Std.uncurry_apply_pair]
  split
  · have hbits : (UScalar.cast .Usize core.num.Usize.BITS).val = System.Platform.numBits := by
      rw [cast_u32_usize]
      simp only [core.num.Usize.BITS, UScalar.ofNat, UScalar.ofNatCore_val_eq,
        UScalarTy.Usize_numBits_eq]
    have h8 : (8#usize).val * (UScalar.cast .Usize core.num.Usize.BITS).val ≤ Usize.max := by
      rw [hbits]
      simp only [Usize.max_def, Usize.numBits_def, UScalarTy.Usize_numBits_eq]
      rcases System.Platform.numBits_eq with h | h <;> simp [h]
    step with Usize.mul_spec h8 as ⟨i5, hi5⟩
    have hi5' : i5.val = 8 * System.Platform.numBits := by rw [hi5, hbits]
    have hm := Usize.checked_mul_bv_spec (Slice.len g.kinds) 4#usize
    have hm1 := Usize.checked_mul_bv_spec ep i5
    -- what fails is past `CountsFit`
    have hfail : (counted = true → ¬ (ep.val * (8 * System.Platform.numBits) ≤ Usize.max) ∨
        ¬ (g.kinds.length * 4 ≤ Usize.max) ∨ ¬ BuffersFit g.kinds.length widest.val) →
        ¬ (ValidCsr g ∧ CountsFit g) := by
      rintro h ⟨-, hc⟩
      rcases counted with _ | _
      · exact hcount rfl hc
      obtain ⟨-, hep, -, hwid⟩ := hok rfl rfl
      obtain ⟨-, -, h4, hE, hB⟩ := hc
      rcases h rfl with h | h | h
      · rw [hep] at h; exact h hE
      · exact h h4
      · rw [hwid] at h; exact h hB
    rcases hmo : Usize.checked_mul (Slice.len g.kinds) 4#usize with _ | m4
    · rw [hmo] at hm
      simp only [WP.spec_ok]
      exact hfail fun _ => Or.inr (Or.inl (by simp only [Slice.len] at hm; scalar_tac))
    rw [hmo] at hm
    rcases hmo1 : Usize.checked_mul ep i5 with _ | m1
    · rw [hmo1] at hm1
      simp only [WP.spec_ok]
      exact hfail fun _ => Or.inl (by rw [← hi5']; scalar_tac)
    rw [hmo1] at hm1
    rcases counted with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      rintro ⟨-, hc⟩
      exact hcount rfl hc
    simp only [↓reduceIte]
    obtain ⟨hnodes, hep, hpb, hwid⟩ := hok rfl rfl
    step as ⟨b, hb⟩
    split
    · rename_i hbt
      simp only [WP.spec_ok]
      have hB := hb.mp hbt
      simp only [Slice.len] at hB
      refine ⟨⟨hn', hps, hpe, hes, hee, fun u hu => (hnodes u hu).1⟩,
        ⟨fun u hu => (hnodes u hu).2, by rw [← hpb]; scalar_tac, by simp only [Slice.len] at hm; scalar_tac,
          by rw [← hep, ← hi5']; scalar_tac, by rw [← hwid]; exact hB⟩, hep, hpb⟩
    · rename_i hbf
      simp only [WP.spec_ok]
      exact hfail fun _ => Or.inr (Or.inr (fun hB => hbf (hb.mpr (by simpa [Slice.len] using hB))))
  · simp only [WP.spec_ok]
    rintro ⟨hv, -⟩
    obtain ⟨v, hv1, hv2⟩ := hbad (by simp_all)
    exact hv2 (hv.node v hv1)

end Rime.Canon
