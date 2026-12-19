import RimeCanon.Funs
import Rime.Canon.Cycle
import Rime.Canon.Preorder

/-!
# `canonicalize_graph_many` never panics

For any graph and roots: the roots checked against the node count, the graph validated
(`arena_valid`: well-formed, its counts fitting their types), the encoded bytes and root digests
bounded; past those checks, Tarjan's components, which reach a cycle, the bottom-up hashes, the
cyclic preorder and document and the roots' digests are computed without a failed index, an
overflow or an allocation past what was validated, one digest a root.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- `first_root_past`'s loop: the roots before `s.2` checked. -/
def RootsChecked (roots : Slice Std.Usize) (n : Std.Usize) : Option Std.Usize × Std.Usize → Prop
  | (past, ri) => ri.val ≤ roots.length ∧ (past = none → ∀ i < ri.val, at! roots i < n.val)

/-- `first_root_past(roots, n)`: the first root past `n` nodes, none where every root is below. -/
@[step]
theorem first_root_past_spec (roots : Slice Std.Usize) (n : Std.Usize) :
    cert.first_root_past roots n ⦃ r => match r with
      | none => ∀ i < roots.length, at! roots i < n.val
      | some _ => True ⦄ := by
  unfold cert.first_root_past cert.first_root_past_loop
  apply loop.spec_decr_nat (fun (s : Option Std.Usize × Std.Usize) => roots.length - s.2.val)
    (RootsChecked roots n)
  · rintro ⟨past, ri⟩ ⟨hri, hall⟩
    dsimp only at hri hall ⊢
    unfold cert.first_root_past_loop.body
    cases past with
    | some r0 =>
      simp [core.option.Option.is_none]
    | none =>
      have hp : (none : Option Std.Usize) = none := rfl
      simp only [core.option.Option.is_none, Option.isNone_none, ↓reduceIte]
      split
      · rename_i hlt
        have hlt' : ri.val < roots.length := by simpa [Slice.len] using hlt
        step with Slice.index_usize_spec as ⟨r, hr⟩
        have hrv : r.val = at! roots ri.val := by rw [hr, at!_eq _ _ hlt']
        apply WP.spec_bind (Pₘ := fun (p1 : Option Std.Usize) => p1 = none → r.val < n.val)
        · split
          · simp
          · rename_i hge; simp only [WP.spec_ok]; intro _; scalar_tac
        intro p1 hp1
        step with Usize.add_spec as ⟨ri1, hri1⟩
        refine ⟨⟨by omega, fun h i hi => ?_⟩, by omega⟩
        by_cases hir : i = ri.val
        · subst hir; rw [← hrv]; exact hp1 h
        · exact hall hp i (by omega)
      · rename_i hge
        have : ri.val = roots.length := by simp only [Slice.len] at hge; scalar_tac
        simp only [WP.spec_ok]
        intro i hi
        exact hall hp i (by omega)
  · exact ⟨by simp, fun _ i hi => absurd hi (by simp)⟩

/-- `scc_count`: the components, one fewer than the offsets. -/
@[step]
theorem scc_count_spec (t : cert.TarjanResult) (h : 1 ≤ t.scc_offsets.length) :
    cert.TarjanResult.scc_count t ⦃ c => c.val = t.scc_offsets.length - 1 ⦄ := by
  unfold cert.TarjanResult.scc_count
  have : (alloc.vec.Vec.len t.scc_offsets).val = t.scc_offsets.length :=
    alloc.vec.Vec.len_val _
  step with Usize.sub_spec as ⟨c, hc⟩
  rw [hc, this]

/-- The view of a vector's slice, read as a function. -/
theorem at!_deref {ty : UScalarTy} (v : alloc.vec.Vec (UScalar ty)) (i : ℕ) :
    at! (alloc.vec.Vec.deref v) i = atv! v i := by
  simp only [at!, atv!, deref_val]

theorem get!_deref {α : Type} [Inhabited α] (v : alloc.vec.Vec α) (i : ℕ) :
    get! (alloc.vec.Vec.deref v) i = v.val[i]! := by
  simp only [get!, deref_val]

/-- Tarjan's components as `compute_reaches_cycle_core` reads them. -/
theorem tarjan_layout {g : cert.GraphView} {roots : Slice Std.Usize} {t : cert.TarjanResult}
    (ht : TarjanOk g roots t) :
    CompLayout g (t.scc_offsets.length - 1) (alloc.vec.Vec.deref t.scc_offsets)
      (alloc.vec.Vec.deref t.scc_members) (alloc.vec.Vec.deref t.node_scc) := by
  have hol := ht.offsets_length
  exact {
    offsets_length := by rw [deref_length]; omega
    offsets_lt := fun i hi => by rw [at!_deref, at!_deref]; exact ht.offsets_lt i hi
    offsets_last := by
      rw [at!_deref, deref_length, ht.offsets_count]
    node_scc_length := by rw [deref_length]; exact ht.node_scc_length
    members_lt := fun j hj => by
      rw [at!_deref, ht.offsets_count] at hj
      rw [at!_deref]
      exact (ht.members j hj).1
    children_lt := fun j hj e h1 h2 => by
      rw [at!_deref, ht.offsets_count] at hj
      rw [at!_deref] at h1 h2
      rw [at!_deref]
      exact ht.reach _ (ht.members j hj).1 (ht.members j hj).2 e h1 h2 }

/-- `reaches_cycle_of(g, tarjan)`: which components reach a cycle, by the rule. -/
@[step]
theorem reaches_cycle_of_spec (g : cert.GraphView) (hg : ValidCsr g) (roots : Slice Std.Usize)
    (t : cert.TarjanResult) (ht : TarjanOk g roots t) :
    cert.reaches_cycle_of g t ⦃ r => r.length = t.scc_offsets.length - 1 ∧
      ∀ i < t.scc_offsets.length - 1, (r.val[i]! = true ↔
        CompCyclic g (alloc.vec.Vec.deref t.scc_offsets) (alloc.vec.Vec.deref t.scc_members)
          (alloc.vec.Vec.deref t.node_scc) (fun c => c < i ∧ r.val[c]! = true) i) ⦄ := by
  have hol := ht.offsets_length
  unfold cert.reaches_cycle_of
  step with scc_count_spec t hol.1 as ⟨c, hc⟩
  step with alloc.vec.from_elem_global_spec as ⟨mk, hmk, hmkl⟩
  simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
  have hl := tarjan_layout ht
  rw [← hc] at hl
  step with compute_reaches_cycle_core_spec g hg c _ _ _ mk.slice hl
    hmkl
    (fun i hi => by
      simp only [get!]
      show mk.val[i]! = false
      rw [hmk, getElem!_pos _ _ (by simp; omega)]; simp)
    as ⟨r, hrl, hr⟩
  refine ⟨by rw [← hc]; exact hrl, fun i hi => ?_⟩
  rw [← hc] at hi
  exact hr i hi

/-- `scc_slice(t, k)`: component `k`'s members. -/
@[step]
theorem scc_slice_spec (t : cert.TarjanResult) (k : Std.Usize)
    (hk : k.val + 1 < t.scc_offsets.length)
    (hle : atv! t.scc_offsets k.val ≤ atv! t.scc_offsets (k.val + 1))
    (hM : atv! t.scc_offsets (k.val + 1) ≤ t.scc_members.length) :
    cert.TarjanResult.scc_slice t k ⦃ s =>
      s.val = t.scc_members.val.slice (atv! t.scc_offsets k.val) (atv! t.scc_offsets (k.val + 1)) ∧
      s.length = atv! t.scc_offsets (k.val + 1) - atv! t.scc_offsets k.val ⦄ := by
  unfold cert.TarjanResult.scc_slice
  step as ⟨a, ha⟩
  step with Usize.add_spec as ⟨k1, hk1⟩
  step as ⟨b, hb⟩
  have hav : a.val = atv! t.scc_offsets k.val := by
    rw [ha, ← getElem!_pos t.scc_offsets.val k.val (by simp only [alloc.vec.Vec.length] at hk; omega)]
  have hbv : b.val = atv! t.scc_offsets (k.val + 1) := by
    rw [hb, ← getElem!_pos t.scc_offsets.val k1.val (by simp only [alloc.vec.Vec.length] at hk; omega),
      hk1]
  apply WP.spec_mono (alloc.vec.Vec.index_Range_spec t.scc_members { start := a, «end» := b }
    (by show a.val ≤ b.val; omega) (by show b.val ≤ _; omega))
  rintro s ⟨h1, h2⟩
  exact ⟨by rw [h1]; simp only [hav, hbv], by rw [h2]; simp only [hav, hbv]⟩

/-- A member position below the last offset lies in one component's range. -/
theorem comp_of_member {offsets : alloc.vec.Vec Std.Usize} {count : ℕ}
    (h0 : atv! offsets 0 = 0) (hlt : ∀ i < count, atv! offsets i < atv! offsets (i + 1)) {j : ℕ}
    (hj : j < atv! offsets count) :
    ∃ i < count, atv! offsets i ≤ j ∧ j < atv! offsets (i + 1) := by
  induction count with
  | zero => rw [h0] at hj; omega
  | succ c ih =>
    by_cases hc : j < atv! offsets c
    · obtain ⟨i, hi, h1, h2⟩ := ih (fun i hi => hlt i (by omega)) hc
      exact ⟨i, by omega, h1, h2⟩
    · exact ⟨c, by omega, by omega, hj⟩

/-- `scc_slice(t, k)` of Tarjan's result, `k` a component it counts: exactly the nodes `node_scc`
puts in component `k`, each once. -/
theorem scc_slice_members (g : cert.GraphView) (roots : Slice Std.Usize) (t : cert.TarjanResult)
    (ht : TarjanOk g roots t) (k : Std.Usize) (hk : k.val < t.scc_offsets.length - 1) :
    cert.TarjanResult.scc_slice t k ⦃ s =>
      (∀ i < s.length, at! s i < g.kinds.length ∧ atv! t.node_scc (at! s i) = k.val) ∧
      (∀ v < g.kinds.length, atv! t.node_scc v = k.val → ∃ i < s.length, at! s i = v) ∧
      (∀ i < s.length, ∀ j < s.length, at! s i = at! s j → i = j) ⦄ := by
  have hol := ht.offsets_length
  have hlt := ht.offsets_lt k.val hk
  have hcnt := ht.offsets_count
  have hlt' : ∀ i < t.scc_offsets.length - 1, at! (alloc.vec.Vec.deref t.scc_offsets) i <
      at! (alloc.vec.Vec.deref t.scc_offsets) (i + 1) := fun i hi => by
    rw [at!_deref, at!_deref]; exact ht.offsets_lt i hi
  have hhi : atv! t.scc_offsets (k.val + 1) ≤ t.scc_members.length := by
    have := offsets_mono hlt' (show k.val + 1 ≤ t.scc_offsets.length - 1 by omega) (le_refl _)
    rw [at!_deref, at!_deref, hcnt] at this
    exact this
  apply WP.spec_mono (scc_slice_spec t k (by omega) (le_of_lt hlt) hhi)
  rintro s ⟨hs, hsl⟩
  have hat : ∀ i < s.length, at! s i = atv! t.scc_members (atv! t.scc_offsets k.val + i) := by
    intro i hi
    show (s.val[i]!).val = (t.scc_members.val[atv! t.scc_offsets k.val + i]!).val
    rw [hs, List.getElem!_slice _ _ _ _ ⟨hhi, by omega⟩]
  refine ⟨fun i hi => ?_, fun v hv hvk => ?_, fun i hi j hj hij => ?_⟩
  · rw [hat i hi]
    have hj : atv! t.scc_offsets k.val + i < t.scc_members.length := by omega
    exact ⟨(ht.members _ hj).1, ht.members_scc k.val hk _ (by omega) (by omega)⟩
  · obtain ⟨j, hj, hjv⟩ := ht.scc_members v hv (by omega)
    obtain ⟨c, hc, h1, h2⟩ := comp_of_member ht.offsets_zero ht.offsets_lt
      (show j < atv! t.scc_offsets (t.scc_offsets.length - 1) by omega)
    have hcj := ht.members_scc c hc j h1 h2
    rw [hjv, hvk] at hcj
    subst hcj
    refine ⟨j - atv! t.scc_offsets k.val, by omega, ?_⟩
    rw [hat _ (by omega), show atv! t.scc_offsets k.val + (j - atv! t.scc_offsets k.val) = j by
      omega, hjv]
  · rw [hat i hi, hat j hj] at hij
    have := ht.members_nodup _ (by omega) _ (by omega) hij
    omega

/-- `tarjan_reachable(g, root)`, the single-root entry: Tarjan's walk from `root` alone, panic-free
on a valid graph whose counts fit (`TarjanOk` for the roots `[root]`). -/
@[step]
theorem tarjan_reachable_spec (g : cert.GraphView) (hg : ValidCsr g) (hc : CountsFit g)
    (root : Std.Usize) (hr : root.val < g.kinds.length) :
    cert.tarjan_reachable g root ⦃ t =>
      ∀ roots : Slice Std.Usize, roots.val = [root] → TarjanOk g roots t ⦄ := by
  unfold cert.tarjan_reachable
  simp only [lift, bind_ok]
  have hv : (Std.Array.to_slice (Std.Array.make 1#usize [root])).val = [root] := by
    simp [Std.Array.to_slice, Std.Array.make]
  have hroots : ∀ i < (Std.Array.to_slice (Std.Array.make 1#usize [root])).length,
      at! (Std.Array.to_slice (Std.Array.make 1#usize [root])) i < g.kinds.length := by
    intro i hi
    simp only [Slice.length, hv, List.length_singleton] at hi
    have hi0 : i = 0 := by omega
    subst hi0
    simp only [at!, hv]
    simpa using hr
  apply WP.spec_mono (tarjan_of_spec g hg hc _ hroots)
  intro t ht roots hrv
  have : roots = Std.Array.to_slice (Std.Array.make 1#usize [root]) :=
    by apply Slice.ext; exact hrv.trans hv.symm
  rw [this]
  exact ht

/-- Component sizes summed over some components: at most the members before the last. -/
theorem sumUpTo_sizes_le {off : ℕ → ℕ} {count : ℕ} (h0 : off 0 = 0)
    (hle : ∀ i < count, off i ≤ off (i + 1)) (P : ℕ → Prop) [DecidablePred P] :
    ∀ k ≤ count, sumUpTo (fun i => (if P i then 1 else 0) * (off (i + 1) - off i)) k ≤ off k := by
  intro k hk
  induction k with
  | zero => simp [h0]
  | succ k ih =>
    rw [sumUpTo_succ]
    have := ih (by omega)
    have := hle k (by omega)
    split <;> omega

/-- A node Tarjan reached in a component reaching no cycle. -/
def Acyc (node_scc : Slice Std.U32) (marked : Slice Bool) (v : ℕ) : Prop :=
  at! node_scc v < marked.length ∧ get! marked (at! node_scc v) = false

instance (node_scc : Slice Std.U32) (marked : Slice Bool) (v : ℕ) :
    Decidable (Acyc node_scc marked v) := by unfold Acyc; infer_instance

/-- A cost over the acyclic nodes in components from `k` on. -/
def acycFrom (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool) (k : ℕ)
    (f : ℕ → ℕ) : ℕ :=
  sumUpTo (fun v => if Acyc node_scc marked v ∧ k ≤ at! node_scc v then f v else 0)
    g.kinds.length

/-- Past a component reaching a cycle, the acyclic nodes' costs are as they were. -/
theorem acycFrom_cyclic (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    {k : ℕ} (hk : get! marked k = true) (f : ℕ → ℕ) :
    acycFrom g node_scc marked (k + 1) f = acycFrom g node_scc marked k f :=
  sumUpTo_congr _ fun v _ => by
    by_cases h : Acyc node_scc marked v
    · have hne : at! node_scc v ≠ k := fun he => by
        have := h.2; rw [he, hk] at this; simp at this
      by_cases h2 : k ≤ at! node_scc v
      · simp [h, show k + 1 ≤ at! node_scc v by omega, h2]
      · simp [h, show ¬ k + 1 ≤ at! node_scc v by omega, h2]
    · simp [h]

/-- Past an acyclic component, its member's cost spent. -/
theorem acycFrom_acyclic (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    {k u : ℕ} (hu : u < g.kinds.length) (hacyc : Acyc node_scc marked u)
    (hku : at! node_scc u = k) (f : ℕ → ℕ) :
    acycFrom g node_scc marked (k + 1) f + f u ≤ acycFrom g node_scc marked k f := by
  apply sumUpTo_drop hu
  · intro v _
    by_cases h : Acyc node_scc marked v
    · by_cases h2 : k + 1 ≤ at! node_scc v
      · simp [h, h2, show k ≤ at! node_scc v by omega]
      · simp [h, h2]
    · simp [h]
  · simp [hacyc, hku]

/-- The components loop's state, as the extraction threads it. -/
abbrev SState := alloc.vec.Vec (Std.Array Std.U8 32#usize) × alloc.vec.Vec Bool ×
  alloc.vec.Vec (Std.Array Std.U8 32#usize) × alloc.vec.Vec Bool ×
  alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize × Std.Usize × Std.Usize × Std.Usize ×
  Std.U64 × Std.Usize × Bool × Std.Usize

/-- The memo over the loop's vectors. -/
abbrev Memo.ofVecs (sc : alloc.vec.Vec Bool) (cache : alloc.vec.Vec (Std.Array Std.U8 32#usize))
    (dc : alloc.vec.Vec Bool) (dcache : alloc.vec.Vec (Std.Array Std.U8 32#usize))
    (we : Std.Usize) (enc : Std.U64) (cmp : Std.Usize) : Memo :=
  ⟨sc.slice, cache.slice, dc.slice, dcache.slice, we, enc, cmp⟩

/-- The components loop's invariant: components before `k` done, room for the acyclic ones left
(`A`, `B`, `C` beside), the cyclic nodes counted by their components' sizes. -/
def SccS (g : cert.GraphView) (t : cert.TarjanResult) (mk : alloc.vec.Vec Bool) (A B C N : ℕ) :
    SState → Prop
  | (dag, sc, cache, dc, dcache, acyc, cyc, wn, we, enc, cmp, _, k) =>
    k.val ≤ mk.length ∧ dag.length = g.kinds.length ∧
    MemoOk g (Memo.ofVecs sc cache dc dcache we enc cmp) ∧
    Room g (Memo.ofVecs sc cache dc dcache we enc cmp)
      (acycFrom g (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) k.val (hashBytes g) + A)
      (acycFrom g (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) k.val (degree g) + B)
      (acycFrom g (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) k.val
        (fun v => heapCost (degree g v)) + C) ∧
    wn.val + acycFrom g (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) k.val
      (fun _ => 1) + N ≤ Usize.max ∧
    cyc.val = sumUpTo (fun i => (if mk.val[i]! = true then 1 else 0) *
      (atv! t.scc_offsets (i + 1) - atv! t.scc_offsets i)) k.val ∧
    acyc.val ≤ k.val

/-- The components loop's result: its state past the last component. -/
abbrev SResult := alloc.vec.Vec (Std.Array Std.U8 32#usize) × alloc.vec.Vec Bool ×
  alloc.vec.Vec (Std.Array Std.U8 32#usize) × alloc.vec.Vec Bool ×
  alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize × Std.Usize × Std.Usize × Std.Usize ×
  Std.U64 × Std.Usize × Bool

def SccDone (g : cert.GraphView) (t : cert.TarjanResult) (mk : alloc.vec.Vec Bool)
    (A B C N : ℕ) : SResult → Prop
  | (dag, sc, cache, dc, dcache, acyc, cyc, wn, we, enc, cmp, tie) =>
    ∃ k : Std.Usize, k.val = mk.length ∧
      SccS g t mk A B C N (dag, sc, cache, dc, dcache, acyc, cyc, wn, we, enc, cmp, tie, k)

set_option maxHeartbeats 4000000 in
/-- The loop over the components in the order Tarjan closed them: each acyclic one's node
hashed, each cyclic one's size counted. -/
theorem scc_loop_spec (g : cert.GraphView) (hg : ValidCsr g) (roots : Slice Std.Usize)
    (t : cert.TarjanResult) (ht : TarjanOk g roots t) (mk : alloc.vec.Vec Bool)
    (hmkl : mk.length = t.scc_offsets.length - 1)
    (hmk : ∀ i < t.scc_offsets.length - 1, (mk.val[i]! = true ↔
      CompCyclic g (alloc.vec.Vec.deref t.scc_offsets) (alloc.vec.Vec.deref t.scc_members)
        (alloc.vec.Vec.deref t.node_scc) (fun c => c < i ∧ mk.val[c]! = true) i))
    (num : Std.Usize) (hnum : num.val = t.scc_offsets.length - 1) (A B C N : ℕ)
    (dag : alloc.vec.Vec (Std.Array Std.U8 32#usize)) (sc : alloc.vec.Vec Bool)
    (cache : alloc.vec.Vec (Std.Array Std.U8 32#usize)) (dc : alloc.vec.Vec Bool)
    (dcache : alloc.vec.Vec (Std.Array Std.U8 32#usize)) (acyc cyc wn we : Std.Usize)
    (enc : Std.U64) (cmp : Std.Usize) (tie : Bool) (k : Std.Usize)
    (hs : SccS g t mk A B C N (dag, sc, cache, dc, dcache, acyc, cyc, wn, we, enc, cmp, tie, k)) :
    cert.canonicalize_many_loop0 g.kinds g.payload_starts g.payload_ends g.payloads
      g.edge_starts g.edge_ends g.edges t.scc_offsets t.scc_members t.node_scc t.visited_nodes
      t.visited_edges mk dag sc cache dc dcache acyc cyc wn we enc cmp tie num k ⦃ r =>
      SccDone g t mk A B C N r ⦄ := by
  have hn := hg.nodes
  have hol := ht.offsets_length
  have hlay := tarjan_layout ht
  have hNSl : (alloc.vec.Vec.deref t.node_scc).length = g.kinds.length := by
    rw [deref_length]; exact ht.node_scc_length
  have hMKl : (alloc.vec.Vec.deref mk).length = t.scc_offsets.length - 1 := by
    rw [deref_length]; exact hmkl
  have hcl : Closed g (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk).length := by
    intro v hv hvc e h1 h2
    rw [hMKl] at hvc ⊢
    rw [at!_deref] at hvc ⊢
    exact ht.reach v hv hvc e h1 h2
  have hoc := ht.offsets_count
  unfold cert.canonicalize_many_loop0
  apply loop.spec_decr_nat (fun s : SState => num.val - s.2.2.2.2.2.2.2.2.2.2.2.2.val)
    (SccS g t mk A B C N)
  · rintro ⟨dag, sc, cache, dc, dcache, acyc, cyc, wn, we, enc, cmp, tie, k⟩
      ⟨hk, hdag, hmo, hroom, hwn, hcyc, hacyc⟩
    dsimp only at hk hdag hmo hroom hwn hcyc hacyc ⊢
    unfold cert.canonicalize_many_loop0.body
    split
    · rename_i hlt
      have hlt' : k.val < t.scc_offsets.length - 1 := by rw [← hnum]; scalar_tac
      have hoff := ht.offsets_lt k.val hlt'
      have hmono := offsets_mono hlay.offsets_lt
        (show k.val + 1 ≤ t.scc_offsets.length - 1 by omega) (le_refl _)
      rw [at!_deref, at!_deref, hoc] at hmono
      step with scc_slice_spec t k (by omega) (le_of_lt hoff) hmono as ⟨members, hmv, hml⟩
      have hkm : k.val < mk.val.length := by show k.val < mk.length; omega
      step as ⟨b, hb⟩
      have hb' : b = mk.val[k.val]! := by rw [hb, getElem!_pos mk.val k.val hkm]
      have hsize_acyc : mk.val[k.val]! = false →
          atv! t.scc_offsets (k.val + 1) - atv! t.scc_offsets k.val = 1 := by
        intro hf
        by_contra hne
        have h1 : CompCyclic g (alloc.vec.Vec.deref t.scc_offsets)
            (alloc.vec.Vec.deref t.scc_members) (alloc.vec.Vec.deref t.node_scc)
            (fun c => c < k.val ∧ mk.val[c]! = true) k.val := by
          left; rw [at!_deref, at!_deref]; omega
        have := (hmk k.val hlt').mpr h1
        rw [hf] at this; simp at this
      have hlenv : (Slice.len members).val =
          atv! t.scc_offsets (k.val + 1) - atv! t.scc_offsets k.val := by
        simp only [Slice.len_val]; exact hml
      have hassert : (b || (Slice.len members = 1#usize)) = true := by
        cases hbv : b
        · have hmf : mk.val[k.val]! = false := by rw [← hb', hbv]
          have h1 := hsize_acyc hmf
          simp only [Bool.false_or, decide_eq_true_eq]
          exact scalar_eq_of_val (by rw [hlenv, h1]; rfl)
        · rfl
      step
      have hsizes := sumUpTo_sizes_le (off := fun i => atv! t.scc_offsets i)
        (count := t.scc_offsets.length - 1) ht.offsets_zero
        (fun i hi => le_of_lt (ht.offsets_lt i hi)) (fun i => mk.val[i]! = true) (k.val + 1)
        (by omega)
      rw [sumUpTo_succ] at hsizes
      split
      · -- a component reaching a cycle: its size counted
        rename_i hbt
        have hmt : mk.val[k.val]! = true := by rw [← hb']; exact hbt
        have hmt' : get! (alloc.vec.Vec.deref mk) k.val = true := by rw [get!_deref]; exact hmt
        have hcycv : cyc.val + (Slice.len members).val ≤ Usize.max := by
          rw [hlenv]; simp only [hmt, ↓reduceIte, Nat.one_mul] at hsizes
          have := ht.members_length; have := u32_le_usize; omega
        step with Usize.add_spec as ⟨cyc1, hcyc1⟩
        step with Usize.add_spec as ⟨k1, hk1⟩
        refine ⟨⟨by omega, hdag, hmo, ?_, ?_, ?_, by omega⟩, by omega⟩
        · rw [hk1, acycFrom_cyclic g _ _ hmt', acycFrom_cyclic g _ _ hmt',
            acycFrom_cyclic g _ _ hmt']
          exact hroom
        · rw [hk1, acycFrom_cyclic g _ _ hmt']; exact hwn
        · rw [hk1, sumUpTo_succ, hcyc1, hlenv, hcyc]
          simp [hmt]
      · -- an acyclic component: its one node hashed
        rename_i hbf
        have hmf : mk.val[k.val]! = false := by
          rw [← hb']; simpa using hbf
        have hs1 := hsize_acyc hmf
        have hj : atv! t.scc_offsets k.val < t.scc_members.length := by omega
        have hu0 := ht.members _ hj
        have husc : at! (alloc.vec.Vec.deref t.node_scc)
            (atv! t.scc_members (atv! t.scc_offsets k.val)) = k.val := by
          rw [at!_deref]; exact ht.members_scc k.val hlt' _ (le_refl _) (by omega)
        have hacycu : Acyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk)
            (atv! t.scc_members (atv! t.scc_offsets k.val)) :=
          ⟨by rw [husc, hMKl]; exact hlt', by rw [husc, get!_deref]; exact hmf⟩
        have hdropN := acycFrom_acyclic g _ _ hu0.1 hacycu husc (fun _ => 1)
        have hacycv : acyc.val + 1 ≤ Usize.max := by
          have := ht.offsets_length; have := u32_le_usize; omega
        step with Usize.add_spec as ⟨acyc1, hacyc1⟩
        step with Usize.add_spec as ⟨wn1, hwn1⟩
        have hm0 : 0 < members.length := by omega
        step as ⟨u, hu⟩
        have huv : u.val = atv! t.scc_members (atv! t.scc_offsets k.val) := by
          rw [hu, ← getElem!_pos members.val 0 hm0, hmv,
            List.getElem!_slice _ _ _ _ ⟨hmono, by omega⟩, Nat.add_zero]
        rw [← huv] at husc hacycu
        have hun : u.val < g.kinds.length := by rw [huv]; exact hu0.1
        simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
        have hdropH := acycFrom_acyclic g _ _ hun hacycu husc (hashBytes g)
        have hdropE := acycFrom_acyclic g _ _ hun hacycu husc (degree g)
        have hdropC := acycFrom_acyclic g _ _ hun hacycu husc (fun v => heapCost (degree g v))
        have hroomH := hroom.mono
          (a' := hashBytes g u.val + (acycFrom g (alloc.vec.Vec.deref t.node_scc)
            (alloc.vec.Vec.deref mk) (k.val + 1) (hashBytes g) + A))
          (b' := degree g u.val + (acycFrom g (alloc.vec.Vec.deref t.node_scc)
            (alloc.vec.Vec.deref mk) (k.val + 1) (degree g) + B))
          (c' := heapCost (degree g u.val) + (acycFrom g (alloc.vec.Vec.deref t.node_scc)
            (alloc.vec.Vec.deref mk) (k.val + 1) (fun v => heapCost (degree g v)) + C))
          (by omega) (by omega) (by omega)
        step with hash_acyclic_spec g hg u hun (alloc.vec.Vec.deref t.node_scc)
          (alloc.vec.Vec.deref mk) dag.slice (Memo.ofVecs sc cache dc dcache we enc cmp) tie hNSl
          hcl (by rw [husc, hMKl]; exact hlt') hdag hmo
          (hroomH.mono (Nat.le_add_right _ _) (Nat.le_add_right _ _) (Nat.le_add_right _ _))
          as ⟨res, hdl1, hdo, hsp, _⟩
        obtain ⟨dag1, sc1, cache1, dc1, dcache1, we1, enc1, cmp1, tie1⟩ := res
        step with Usize.add_spec as ⟨k1, hk1⟩
        have hr' := hroomH.after hsp
        refine ⟨⟨by omega, hdl1, hsp.ok hmo, ?_, ?_, ?_, by omega⟩, by omega⟩
        · rw [hk1]; exact hr'
        · rw [hk1, hwn1]; omega
        · rw [hk1, sumUpTo_succ, hcyc]
          simp [hmf]
    · rename_i hge
      have hk' : k.val = num.val := by scalar_tac
      simp only [WP.spec_ok]
      exact ⟨k, by omega, hk, hdag, hmo, hroom, hwn, hcyc, hacyc⟩
  · exact hs

/-- The digests before `s.2` pushed. -/
def Pushed (len : ℕ) : alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize → Prop
  | (digests, r) => r.val ≤ len ∧ digests.length = r.val

/-- Without cyclic nodes, each root's digest is its bottom-up hash. -/
@[step]
theorem roots_acyclic_spec (roots : Slice Std.Usize) (dag : alloc.vec.Vec (Std.Array Std.U8 32#usize))
    (hroots : ∀ i < roots.length, at! roots i < dag.length)
    (digests : alloc.vec.Vec (Std.Array Std.U8 32#usize)) (hd : digests.length = 0) :
    cert.canonicalize_many_loop1 roots dag digests 0#usize ⦃ r => r.length = roots.length ⦄ := by
  unfold cert.canonicalize_many_loop1
  apply loop.spec_decr_nat
    (fun (s : alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize) => roots.length - s.2.val)
    (Pushed roots.length)
  · rintro ⟨ds, r⟩ ⟨hr, hdl⟩
    dsimp only at hr hdl ⊢
    unfold cert.canonicalize_many_loop1.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : r.val < roots.length := by simpa [Slice.len] using hlt
      step with Slice.index_usize_spec as ⟨root, hroot⟩
      have hrv : root.val < dag.length := by
        rw [hroot, at!_eq _ _ hlt']; exact hroots _ hlt'
      step as ⟨a, ha⟩
      have hpush : ds.val.length < Usize.max := by
        have h1 : roots.val.length ≤ Usize.max := roots.property
        have h2 : roots.length = roots.val.length := rfl
        have h3 : ds.length = ds.val.length := rfl
        omega
      step with alloc.vec.Vec.push_spec as ⟨ds1, hds1⟩
      step with Usize.add_spec as ⟨r1, hr1⟩
      refine ⟨⟨by omega, ?_⟩, by omega⟩
      simp only [alloc.vec.Vec.length, hds1, List.length_append, List.length_singleton]
      simp only [alloc.vec.Vec.length] at hdl
      omega
    · rename_i hge
      have : r.val = roots.length := by simp only [Slice.len] at hge; scalar_tac
      simp only [WP.spec_ok]
      omega
  · exact ⟨by simp, by simpa using hd⟩

/-- The roots' digests and the bytes before `s.2`, room for `69` a root left. -/
def RootsPushed (len : ℕ) :
    Std.U64 × alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize → Prop
  | (enc, digests, r) => r.val ≤ len ∧ digests.length = r.val ∧
    enc.val + 69 * (len - r.val) ≤ U64.max

/-- With cyclic nodes, each root's digest: its ordinal in the cyclic document where it reaches a
cycle, its bottom-up hash otherwise. -/
@[step]
theorem roots_cyclic_spec (roots : Slice Std.Usize) (node_scc : alloc.vec.Vec Std.U32)
    (marked : alloc.vec.Vec Bool) (dag : alloc.vec.Vec (Std.Array Std.U8 32#usize))
    (local_ord : alloc.vec.Vec Std.U32) (doc : Std.Array Std.U8 32#usize) (enc : Std.U64)
    (n : ℕ) (hns : node_scc.length = n) (hdag : dag.length = n) (hlo : local_ord.length = n)
    (hroots : ∀ i < roots.length, at! roots i < n ∧
      atv! node_scc (at! roots i) < marked.length)
    (henc : enc.val + 69 * roots.length ≤ U64.max)
    (digests : alloc.vec.Vec (Std.Array Std.U8 32#usize)) (hd : digests.length = 0) :
    cert.canonicalize_many_loop2 roots node_scc marked dag enc digests local_ord doc 0#usize
      ⦃ r => r.2.length = roots.length ⦄ := by
  unfold cert.canonicalize_many_loop2
  apply loop.spec_decr_nat
    (fun (s : Std.U64 × alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize) =>
      roots.length - s.2.2.val)
    (RootsPushed roots.length)
  · rintro ⟨e, ds, r⟩ ⟨hr, hdl, he⟩
    dsimp only at hr hdl he ⊢
    unfold cert.canonicalize_many_loop2.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : r.val < roots.length := by simpa [Slice.len] using hlt
      obtain ⟨hrn, hrm⟩ := hroots r.val hlt'
      step with Slice.index_usize_spec as ⟨root, hroot_⟩
      have hroot : root.val = at! roots r.val := by rw [hroot_, at!_eq _ _ hlt']
      rw [← hroot] at hrn hrm
      have hrn' : root.val < node_scc.length := by omega
      have hrn'' : root.val < node_scc.val.length := hrn'
      step as ⟨k, hk⟩
      simp only [lift, bind_ok]
      have hkm : (UScalar.cast .Usize k).val < marked.length := by
        rw [cast_u32_usize, hk, ← getElem!_pos node_scc.val root.val hrn']; exact hrm
      have hkm' : (UScalar.cast .Usize k).val < marked.val.length := hkm
      step as ⟨b, hb⟩
      have hpush : ds.val.length < Usize.max := by
        have h1 : roots.val.length ≤ Usize.max := roots.property
        have h2 : roots.length = roots.val.length := rfl
        have h3 : ds.length = ds.val.length := rfl
        omega
      have hroom : e.val + 69 ≤ U64.max := by
        have : 69 ≤ 69 * (roots.length - r.val) := by omega
        omega
      apply WP.spec_bind (Pₘ := fun (x : Std.U64 × alloc.vec.Vec (Std.Array Std.U8 32#usize)) =>
        x.1.val ≤ e.val + 69 ∧ x.2.length = ds.length + 1)
      · split
        · have hlr : root.val < local_ord.length := by omega
          have hlr' : root.val < local_ord.val.length := hlr
          step as ⟨o, ho⟩
          step with cyclic_root_digest_spec as ⟨h, b1, hb1, hex⟩
          step with U64.add_spec as ⟨e2, he2⟩
          step with alloc.vec.Vec.push_spec as ⟨ds2, hds2⟩
          refine ⟨by omega, by simp [alloc.vec.Vec.length, hds2]⟩
        · have hdr : root.val < dag.length := by omega
          have hdr' : root.val < dag.val.length := hdr
          step as ⟨a, ha⟩
          step with alloc.vec.Vec.push_spec as ⟨ds2, hds2⟩
          exact ⟨by omega, by simp [alloc.vec.Vec.length, hds2]⟩
      rintro ⟨e2, ds2⟩ ⟨he2, hds2⟩
      dsimp only at he2 hds2 ⊢
      step with Usize.add_spec as ⟨r1, hr1⟩
      refine ⟨⟨by omega, ?_, ?_⟩, by omega⟩
      · omega
      · have : 69 * (roots.length - r.val) = 69 * (roots.length - r1.val) + 69 := by
          rw [hr1, show roots.length - r.val = (roots.length - (r.val + 1)) + 1 by omega,
            Nat.mul_succ]
        omega
    · rename_i hge
      have : r.val = roots.length := by simp only [Slice.len] at hge; scalar_tac
      simp only [WP.spec_ok]
      omega
  · exact ⟨by simp, by simpa using hd, by simpa using henc⟩

/-! ## The budgets at the start, and what is left of them -/

theorem unspent_none {f : Slice Bool} {cost : ℕ → ℕ} {n : ℕ} (h : ∀ v < n, get! f v = false) :
    unspent f cost n = sumUpTo cost n :=
  sumUpTo_congr n fun v hv => by simp [h v hv]

theorem acycFrom_zero (g : cert.GraphView) (ns : Slice Std.U32) (mk : Slice Bool) (f : ℕ → ℕ) :
    acycFrom g ns mk 0 f = sumUpTo (fun v => if Acyc ns mk v then f v else 0) g.kinds.length :=
  sumUpTo_congr _ fun v _ => by simp

theorem acycFrom_end (g : cert.GraphView) (ns : Slice Std.U32) (mk : Slice Bool) (f : ℕ → ℕ) :
    acycFrom g ns mk mk.length f = 0 := by
  unfold acycFrom
  have h : sumUpTo (fun v => if Acyc ns mk v ∧ mk.length ≤ at! ns v then f v else 0)
      g.kinds.length = sumUpTo (fun _ => 0) g.kinds.length :=
    sumUpTo_congr _ fun v _ => by
      by_cases h : Acyc ns mk v
      · have := h.1; simp [h, show ¬ mk.length ≤ at! ns v by omega]
      · simp [h]
  rw [h, sumUpTo_const, Nat.zero_mul]

theorem acyc_cyc_disjoint (ns : Slice Std.U32) (mk : Slice Bool) (v : ℕ) :
    ¬ (Acyc ns mk v ∧ Cyc ns mk v) := by
  rintro ⟨⟨_, h1⟩, ⟨_, h2⟩⟩
  rw [h1] at h2; simp at h2

/-- The acyclic and cyclic nodes, at most all of them. -/
theorem acyc_cyc_count (g : cert.GraphView) (ns : Slice Std.U32) (mk : Slice Bool) :
    sumUpTo (fun v => if Acyc ns mk v then 1 else 0) g.kinds.length +
      countUpTo (Cyc ns mk) g.kinds.length ≤ g.kinds.length := by
  have := sum_ite2_le (Acyc ns mk) (Cyc ns mk) (fun _ => 1) g.kinds.length
    (acyc_cyc_disjoint ns mk)
  rw [sumUpTo_const, Nat.one_mul] at this
  exact this

/-- The preorder's nodes, numbered distinctly and reaching a cycle: their costs at most the cyclic
nodes'. -/
theorem order_sum_le {g : cert.GraphView} {ns : Slice Std.U32} {mk : Slice Bool} {C : ℕ}
    {lo : Slice Std.U32} {order : Slice Std.Usize}
    {cached : alloc.vec.Vec (alloc.vec.Vec Std.U32)} {cn ce : Slice Std.Usize} {L : ℕ}
    (p : Pre g ns mk C lo order cached cn ce L 0) (hn : g.kinds.length ≤ U32.max)
    (f : ℕ → ℕ) : sumUpTo (fun k => f (at! order k)) L ≤
      sumUpTo (fun v => if Cyc ns mk v then f v else 0) g.kinds.length := by
  have h := sumUpTo_comp_le (f := fun v => if Cyc ns mk v then f v else 0)
    (e := fun k => at! order k) (L := L) (n := g.kinds.length)
    (fun k hk => (p.order_ok k hk).1)
    (fun k hk k' hk' he => by
      have h1 := (p.order_ok k hk).2.1
      have h2 := (p.order_ok k' hk').2.1
      calc k = at! lo (at! order k) := h1.symm
        _ = at! lo (at! order k') := by rw [show at! order k = at! order k' from he]
        _ = k' := h2)
  refine le_trans (le_of_eq (sumUpTo_congr _ fun k hk => ?_)) h
  have hnum : Numbered lo (at! order k) := by
    simp only [Numbered]
    rw [(p.order_ok k hk).2.1]
    have h1 := countUpTo_le (Numbered lo) g.kinds.length
    rw [← p.numbered] at h1
    omega
  have hc := p.cyc _ (p.order_ok k hk).1 hnum
  simp [hc]

theorem mapM_with_length_ok {α : Type} (f : α → Result α) (hf : ∀ x, f x = ok x) :
    ∀ l : List α, List.mapM_with_length f l = ok ⟨l, rfl⟩
  | [] => rfl
  | a :: tl => by
    simp only [List.mapM_with_length, mapM_with_length_ok f hf tl, hf, bind_tc_ok, pure_tc_eq]

/-- A digest's clone is itself. -/
theorem clone_digest (a : Std.Array Std.U8 32#usize) :
    (core.clone.CloneArray 32#usize core.clone.CloneU8).clone a = ok a := by
  show Array.clone core.clone.CloneU8.clone a = ok a
  unfold Array.clone List.clone
  rw [mapM_with_length_ok core.clone.CloneU8.clone (fun _ => rfl)]
  simp

/-- `Vec::truncate(len)`: the first `len` elements. -/
@[step]
theorem truncate_spec {T : Type} (A : Type) (v : alloc.vec.Vec T) (len : Std.Usize) :
    alloc.vec.Vec.truncate A v len ⦃ v' => v'.val = v.val.take len.val ⦄ := by
  simp [alloc.vec.Vec.truncate]

/-- The cyclic nodes Tarjan's components count. -/
theorem cyc_count {g : cert.GraphView} {roots : Slice Std.Usize} {t : cert.TarjanResult}
    (ht : TarjanOk g roots t) (mk : alloc.vec.Vec Bool)
    (hmkl : mk.length = t.scc_offsets.length - 1) :
    sumUpTo (fun i => (if mk.val[i]! = true then 1 else 0) *
        (atv! t.scc_offsets (i + 1) - atv! t.scc_offsets i)) (t.scc_offsets.length - 1) =
      countUpTo (Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
        g.kinds.length := by
  rw [tarjan_count ht (fun i => mk.val[i]! = true)]
  apply sumUpTo_congr
  intro v _
  simp only [Cyc, at!_deref, get!_deref, deref_length, hmkl]

set_option maxHeartbeats 16000000 in
/-- `canonicalize_many(g, roots)` never panics, for any graph and roots: where it accepts them, one
digest a root. -/
@[step]
theorem canonicalize_many_spec (g : cert.GraphView) (roots : Slice Std.Usize) :
    cert.canonicalize_many g roots ⦃ r => match r with
      | .Ok res => res.digests.length = roots.length
      | .Err _ => True ⦄ := by
  unfold cert.canonicalize_many
  step with core.slice.Slice.is_empty_spec as ⟨b, hb⟩
  split
  · rename_i hbt
    simp only [WP.spec_ok]
    have h0 : roots.length = 0 := by simpa [hbt] using hb
    rw [h0]; rfl
  rename_i hbf
  have hR : 1 ≤ roots.length := by
    have : ¬ roots.length = 0 := by simpa [hbf] using hb
    omega
  unfold cert.GraphView.node_count
  simp only [bind_ok]
  have hnv : (Slice.len g.kinds).val = g.kinds.length := by simp [Slice.len]
  step with first_root_past_spec as ⟨o, ho⟩
  cases o with
  | some root =>
    simp only [lift, bind_ok, WP.spec_ok]
  | none =>
    simp only at ho
    have hroots : ∀ i < roots.length, at! roots i < g.kinds.length := fun i hi => by
      have := ho i hi; rw [hnv] at this; exact this
    step with arena_valid_spec as ⟨r, hr⟩
    cases r with
    | Err e =>
      simp only [Rime.Facts.branch_err, bind_ok, Rime.Facts.from_residual_err, WP.spec_ok]
    | Ok size =>
      simp only [Rime.Facts.branch_ok, bind_ok]
      obtain ⟨hg, hc, hE, hP⟩ := hr
      have hn := hg.nodes
      step with encoded_fits_spec as ⟨b1, hb1⟩
      split
      · rename_i hb1t
        have henc := hb1 hb1t
        rw [hnv, hE, hP] at henc
        step with array_fits_spec as ⟨b2, hb2⟩
        split
        · step with tarjan_of_spec g hg hc roots hroots as ⟨t, ht⟩
          have hol := ht.offsets_length
          step with reaches_cycle_of_spec g hg roots t ht as ⟨mk, hmkl, hmk⟩
          have hcd := clone_digest (Std.Array.repeat 32#usize 0#u8)
          step with alloc.vec.from_elem_global_spec as ⟨dag, hdagv, hdagl⟩
          step with alloc.vec.from_elem_global_spec as ⟨scv, hscv, hscl⟩
          step with alloc.vec.from_elem_global_spec as ⟨cachev, hcachev, hcachel⟩
          step with alloc.vec.from_elem_global_spec as ⟨dcachev, hdcachev, hdcachel⟩
          step with scc_count_spec t hol.1 as ⟨num, hnum⟩
          rw [hnv] at hdagl hscl hcachel hdcachel
          -- the budgets
          have hMKl : (alloc.vec.Vec.deref mk).length = t.scc_offsets.length - 1 := by
            rw [deref_length]; exact hmkl
          have hNSl : (alloc.vec.Vec.deref t.node_scc).length = g.kinds.length := by
            rw [deref_length]; exact ht.node_scc_length
          have hclT : Closed g (alloc.vec.Vec.deref t.node_scc)
              (alloc.vec.Vec.deref mk).length := by
            intro v hv hvc e h1 h2
            rw [hMKl] at hvc ⊢
            rw [at!_deref] at hvc ⊢
            exact ht.reach v hv hvc e h1 h2
          have hscf : ∀ v < g.kinds.length, get! scv.slice v = false := fun v hv => by
            show scv.val[v]! = false
            rw [hscv, getElem!_pos _ _ (by simp; omega)]; simp
          have hC := cyc_count ht mk hmkl
          have hbytes := bytes_fit g (Acyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
            (Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk)) hR henc
          have hedges := edges_fit g hc (Acyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
            (Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
          have hcmps := cmps_fit g hc (Acyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
            (Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
            (acyc_cyc_disjoint (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
          have hcount := acyc_cyc_count g (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk)
          have hn4 := hc.2.2.1
          have hve := ht.visited_edges
          have hvn := ht.visited_nodes
          have h0 : (0#usize : Std.Usize).val = 0 := by simp
          have hS0 : SccS g t mk
              (36 + sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                (alloc.vec.Vec.deref mk) v then docBytes g v else 0) g.kinds.length + 69 * roots.length)
              (2 * sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                (alloc.vec.Vec.deref mk) v then degree g v else 0) g.kinds.length)
              (sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                (alloc.vec.Vec.deref mk) v then heapCost (degree g v) else 0) g.kinds.length)
              (2 * countUpTo (Cyc (alloc.vec.Vec.deref t.node_scc)
                (alloc.vec.Vec.deref mk)) g.kinds.length)
              (dag, scv, cachev, scv, dcachev, 0#usize, 0#usize, t.visited_nodes, t.visited_edges,
                0#u64, 0#usize, false, 0#usize) := by
            refine ⟨by simp, hdagl, ⟨hscl, hcachel, hscl, hdcachel⟩, ⟨?_, ?_, ?_⟩, ?_, by simp,
              by simp⟩
            · simp only [memoBytes, unspent_none hscf, h0, acycFrom_zero]
              have h0e : (0#u64 : Std.U64).val = 0 := by simp
              rw [h0e]
              omega
            · simp only [unspent_none hscf, h0, acycFrom_zero]
              omega
            · simp only [unspent_none hscf, h0, acycFrom_zero]
              omega
            · simp only [h0, acycFrom_zero]
              have h1 := sumUpTo_const 1 g.kinds.length
              unfold countUpTo at hcount ⊢
              omega
          apply WP.spec_bind (scc_loop_spec g hg roots t ht mk hmkl hmk num hnum _ _ _ _ _ _ _ _ _
            _ _ _ _ _ _ _ _ hS0)
          rintro ⟨dag1, sc1, cache1, dc1, dcache1, acyc1, cyc1, wn1, we1, enc1, cmp1, tie1⟩
            ⟨kf, hkf, hk, hdag1, hmo1, hroom1, hwn1, hcyc1, hacyc1⟩
          have hkf' : kf.val = (alloc.vec.Vec.deref mk).length := by rw [deref_length]; exact hkf
          rw [hkf', acycFrom_end, acycFrom_end, acycFrom_end] at hroom1
          rw [hkf', acycFrom_end] at hwn1
          rw [hkf, hmkl, hC] at hcyc1
          simp only [Nat.zero_add] at hroom1 hwn1
          simp only [Std.uncurry_apply_pair]
          split
          · -- no cyclic node: each root's bottom-up hash
            step with roots_acyclic_spec roots dag1 (fun i hi => by rw [hdag1]; exact hroots i hi)
              (alloc.vec.Vec.with_capacity (Std.Array Std.U8 32#usize) roots.len) rfl as ⟨ds, hds⟩
            exact hds
          · -- the cyclic preorder and document
            rename_i hcne
            have hCn := countUpTo_le (Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk))
              g.kinds.length
            step with alloc.vec.from_elem_global_spec as ⟨lov, hlov, hlol⟩
            step with alloc.vec.from_elem_global_spec as ⟨ordv, hordv, hordl⟩
            simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
            rw [hnv] at hlol
            have hlonone : ∀ v < g.kinds.length, at! lov.slice v = U32.max := fun v hv => by
              show (lov.val[v]!).val = _
              rw [hlov, getElem!_pos _ _ (by simp; omega)]; simp [U32.rMax, U32.max_eq]
            have hrootsR : ∀ i < roots.length, at! roots i < g.kinds.length ∧
                at! (alloc.vec.Vec.deref t.node_scc) (at! roots i) <
                  (alloc.vec.Vec.deref mk).length := fun i hi =>
              ⟨hroots i hi, by rw [hMKl, at!_deref]; exact ht.roots_in i hi⟩
            have hroomP : Room g (Memo.ofVecs sc1 cache1 dc1 dcache1 we1 enc1 cmp1)
                (36 + sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                  (alloc.vec.Vec.deref mk) v then docBytes g v else 0) g.kinds.length +
                  69 * roots.length)
                (sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                  (alloc.vec.Vec.deref mk) v then degree g v else 0) g.kinds.length +
                  sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                  (alloc.vec.Vec.deref mk) v then degree g v else 0) g.kinds.length)
                (sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                  (alloc.vec.Vec.deref mk) v then heapCost (degree g v) else 0) g.kinds.length) :=
              hroom1.mono (le_refl _) (by omega) (le_refl _)
            apply WP.spec_bind (cyclic_preorder_spec g hg roots (alloc.vec.Vec.deref t.node_scc)
              (alloc.vec.Vec.deref mk) (alloc.vec.Vec.deref dag1) cyc1.val
              (36 + sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc)
                (alloc.vec.Vec.deref mk) v then docBytes g v else 0) g.kinds.length +
                69 * roots.length)
              (sumUpTo (fun v => if Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) v
                then degree g v else 0) g.kinds.length)
              cyc1.val hNSl hclT (by rw [deref_length]; exact hdag1) hcyc1 (by omega) hrootsR
              (Memo.ofVecs sc1 cache1 dc1 dcache1 we1 enc1 cmp1) lov.slice ordv.slice
              (alloc.vec.Vec.with_capacity (alloc.vec.Vec Std.U32) cyc1) ordv.slice ordv.slice wn1
              tie1 hmo1 hlol hlonone hordl rfl hordl hordl hroomP (by omega))
            rintro ⟨L, sc2, cache2, dc2, dcache2, lo2, ord2, ca2, cn2, ce2, wn2, we2, enc2, cmp2,
              tie2⟩ ⟨p, hmo2, hroom2, hwn2⟩
            simp only [Std.uncurry_apply_pair]
            have hLC := pre_count_le p hcyc1
            have hord2 := p.order_length
            have hca2 := p.cached_length
            have hlo2 := p.lo_length
            step with truncate_spec as ⟨order', hord'⟩
            have hord'' : order'.val = ord2.val.take L.val := hord'
            -- the order, cut to the nodes numbered
            have hordT : ∀ k < L.val, at! (alloc.vec.Vec.deref order') k = at! ord2 k := by
              intro k hk
              simp only [at!, deref_val, hord'']
              rw [getElem!_take _ hk]
            have horderL : (alloc.vec.Vec.deref order').length = L.val := by
              rw [deref_length]
              simp only [alloc.vec.Vec.length, hord'', List.length_take]
              have : ord2.val.length = cyc1.val := hord2
              omega
            -- the document over the numbered nodes
            have hnumd : ∀ k < L.val, Numbered lo2 (at! ord2 k) := fun k hk => by
              simp only [Numbered]
              rw [(p.order_ok k hk).2.1]
              have h1 := countUpTo_le (Numbered lo2) g.kinds.length
              rw [← p.numbered] at h1
              omega
            have hdoc : DocOk g (alloc.vec.Vec.deref order')
                (alloc.vec.Vec.deref ca2) (alloc.vec.Vec.deref t.node_scc)
                (alloc.vec.Vec.deref mk).length := by
              refine ⟨by rw [horderL, deref_length, hca2], fun k hk => ?_⟩
              rw [horderL] at hk
              rw [hordT k hk, get!_deref]
              obtain ⟨h1, -, h3⟩ := p.order_ok k hk
              exact ⟨h1, (p.cyc _ h1 (hnumd k hk)).1, fun hU => h3.1 hU⟩
            have hsB : sumUpTo (fun k => docBytes g (at! (alloc.vec.Vec.deref order') k))
                (alloc.vec.Vec.deref order').length =
                sumUpTo (fun k => docBytes g (at! ord2 k)) L.val := by
              rw [horderL]; exact sumUpTo_congr _ fun k hk => by rw [hordT k hk]
            have hsE : sumUpTo (fun k => degree g (at! (alloc.vec.Vec.deref order') k))
                (alloc.vec.Vec.deref order').length =
                sumUpTo (fun k => degree g (at! ord2 k)) L.val := by
              rw [horderL]; exact sumUpTo_congr _ fun k hk => by rw [hordT k hk]
            have hob := order_sum_le p hn (docBytes g)
            have hoe := order_sum_le p hn (degree g)
            have hB2 := hroom2.1
            have hE2 := hroom2.2.1
            simp only [memoBytes, preEdges] at hB2 hE2
            apply WP.spec_bind (document_digest_spec g hg _ (alloc.vec.Vec.deref ca2)
              (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk)
              (alloc.vec.Vec.deref ({ slice := lo2 } : alloc.vec.Vec Std.U32))
              (alloc.vec.Vec.deref dag1) wn2 we2 hdoc hclT hNSl
              (by rw [deref_length]; exact hlo2) (by rw [deref_length]; exact hdag1)
              (by rw [hsB]; omega) (by rw [horderL]; omega) (by rw [hsE]; omega))
            rintro ⟨⟨doc, docb⟩, wn3, we3⟩ ⟨hdb, hwn3, hwe3, _⟩
            dsimp only at hdb hwn3 hwe3 ⊢
            rw [hsB] at hdb
            have hpre : enc2.val + docb.val ≤ U64.max := by omega
            step with U64.add_spec as ⟨enc3, henc3⟩
            step with roots_cyclic_spec roots t.node_scc mk dag1 { slice := lo2 } doc enc3
              g.kinds.length ht.node_scc_length hdag1 hlo2
              (fun i hi => ⟨hroots i hi, by rw [hmkl]; exact ht.roots_in i hi⟩) (by omega)
              (alloc.vec.Vec.with_capacity (Std.Array Std.U8 32#usize) roots.len) rfl
              as ⟨encF, res, hres⟩
            exact hres
        · simp only [WP.spec_ok]
      · simp only [WP.spec_ok]

/-- `canonicalize_graph_many(g, roots)` never panics, for any graph view and roots: where it accepts
them, one digest a root. -/
@[step]
theorem canonicalize_graph_many_spec (g : cert.GraphView) (roots : Slice Std.Usize) :
    cert.canonicalize_graph_many g roots ⦃ r => match r with
      | .Ok res => res.digests.length = roots.length
      | .Err _ => True ⦄ := by
  unfold cert.canonicalize_graph_many
  exact canonicalize_many_spec g roots

/-- `canonicalize_graph(g, root)` never panics, for any graph view and root. -/
theorem canonicalize_graph_spec (g : cert.GraphView) (root : Std.Usize) :
    cert.canonicalize_graph g root ⦃ _ => True ⦄ := by
  unfold cert.canonicalize_graph
  simp only [lift, bind_ok]
  apply WP.spec_bind (canonicalize_graph_many_spec g _)
  rintro r hr
  cases r with
  | Err e =>
    simp only [Rime.Facts.branch_err, bind_ok, Rime.Facts.from_residual_err, WP.spec_ok]
  | Ok val =>
    simp only [Rime.Facts.branch_ok, bind_ok]
    simp only at hr
    have h1 : 0 < val.digests.val.length := by
      have : val.digests.length = 1 := by rw [hr]; rfl
      simp only [alloc.vec.Vec.length] at this; omega
    simp only [alloc.vec.Vec.index_slice_index]
    apply WP.spec_bind (alloc.vec.Vec.index_usize_spec val.digests 0#usize h1)
    intro _ _
    simp only [WP.spec_ok]

end Rime.Canon
