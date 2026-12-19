import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Tarjan

/-!
# Which components reach a cycle (`rime_canon::cert::compute_reaches_cycle`)

A component reaches a cycle where it is one (more than one node, or one node with an edge to itself)
or a child of one of its nodes lies in a component already marked: `compute_reaches_cycle` marks the
components in the order Tarjan closed them, each from those before it, never reading past an end.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- Node `u` has an edge to itself. -/
def SelfLoop (g : cert.GraphView) (u : ℕ) : Prop :=
  ∃ e, at! g.edge_starts u ≤ e ∧ e < at! g.edge_ends u ∧ at! g.edges e = u

/-- `has_self_loop`'s loop: by edge `s.2`, whether one names `u`. -/
def LoopSeen (g : cert.GraphView) (u : ℕ) (e0 : ℕ) : Bool × Std.Usize → Prop
  | (found, ei) => e0 ≤ ei.val ∧
    (found = true ↔ ∃ e, at! g.edge_starts u ≤ e ∧ e < min ei.val (at! g.edge_ends u) ∧
      at! g.edges e = u)

/-- `has_self_loop(g, u)`: whether `u` has an edge to itself. -/
@[step]
theorem has_self_loop_spec (g : cert.GraphView) (hg : ValidCsr g) (u : Std.Usize)
    (hu : u.val < g.kinds.length) :
    cert.has_self_loop g u ⦃ b => b = true ↔ SelfLoop g u.val ⦄ := by
  have hok := hg.node _ hu
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  unfold cert.has_self_loop cert.has_self_loop_loop
  step with Slice.index_usize_spec as ⟨e₁, he1⟩
  step with Slice.index_usize_spec as ⟨e0, he0⟩
  have he1' : e₁.val = at! g.edge_ends u.val := by rw [he1, at!_eq _ _ (by omega)]
  have he0' : e0.val = at! g.edge_starts u.val := by rw [he0, at!_eq _ _ (by omega)]
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => e₁.val - s.2.val)
    (LoopSeen g u.val e0.val)
  · rintro ⟨found, ei⟩ ⟨hle, hiff⟩
    dsimp only at hle hiff ⊢
    unfold cert.has_self_loop_loop.body
    rcases found with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte]
      split
      · rename_i hlt
        have hlt' : ei.val < at! g.edge_ends u.val := by rw [← he1']; scalar_tac
        have hie : ei.val < g.edges.length := by have := hok.2.2.2.1; omega
        step with Slice.index_usize_spec as ⟨t, ht⟩
        simp only [lift, bind_ok]
        step with Usize.add_spec as ⟨ei1, hei1⟩
        have htv : (UScalar.cast .Usize t).val = at! g.edges ei.val := by
          rw [cast_u32_usize, ht, at!_eq _ _ hie]
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        simp only [decide_eq_true_eq]
        constructor
        · intro h
          exact ⟨ei.val, by omega, by omega, by rw [← htv, h]⟩
        · rintro ⟨e, h1, h2, h3⟩
          by_cases he : e = ei.val
          · subst he; exact scalar_eq_of_val (by rw [htv, h3])
          · exfalso
            have : (false = true) := hiff.mpr ⟨e, h1, by omega, h3⟩
            exact Bool.false_ne_true this
      · rename_i hge
        have hge' : at! g.edge_ends u.val ≤ ei.val := by rw [← he1']; scalar_tac
        simp only [WP.spec_ok]
        rw [hiff]
        have : min ei.val (at! g.edge_ends u.val) = at! g.edge_ends u.val := by omega
        rw [this]
        rfl
    · simp only [↓reduceIte, WP.spec_ok, true_iff]
      obtain ⟨e, h1, h2, h3⟩ := hiff.mp rfl
      exact ⟨e, h1, by omega, h3⟩
  · refine ⟨by omega, ?_⟩
    simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
    intro e h1 h2
    omega

/-- A child, at edge positions `[lo, e)` of one of `members`' nodes, whose component is marked. -/
def MarkedChild (g : cert.GraphView) (members : Slice Std.Usize) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (j : ℕ) : Prop :=
  ∃ e, at! g.edge_starts (at! members j) ≤ e ∧ e < at! g.edge_ends (at! members j) ∧
    get! marked (at! node_scc (at! g.edges e)) = true

/-- The inner loop of `reaches_cyclic_child`: by edge `s.2` of a node, whether a child is marked. -/
def ChildSeen (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool) (u lo : ℕ) :
    Bool × Std.Usize → Prop
  | (found, ei) => lo ≤ ei.val ∧ (found = true ↔ ∃ e, lo ≤ e ∧ e < min ei.val (at! g.edge_ends u) ∧
    get! marked (at! node_scc (at! g.edges e)) = true)

/-- `reaches_cyclic_child`'s inner loop over node `u`'s edges `[ei, end)`. -/
@[step]
theorem reaches_cyclic_child_inner_spec (g : cert.GraphView) (hg : ValidCsr g)
    (node_scc : Slice Std.U32) (marked : Slice Bool) (hscc : node_scc.length = g.kinds.length)
    (u : ℕ) (hu : u < g.kinds.length) (fin ei : Std.Usize) (hfin : fin.val = at! g.edge_ends u)
    (hei : ei.val = at! g.edge_starts u)
    (hin : ∀ e, at! g.edge_starts u ≤ e → e < at! g.edge_ends u → at! node_scc (at! g.edges e) < marked.length) :
    cert.reaches_cyclic_child_loop0_loop0 g.edges node_scc marked false fin ei ⦃ b =>
      b = true ↔ ∃ e, at! g.edge_starts u ≤ e ∧ e < at! g.edge_ends u ∧
        get! marked (at! node_scc (at! g.edges e)) = true ⦄ := by
  have hok := hg.node u hu
  unfold cert.reaches_cyclic_child_loop0_loop0
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => fin.val - s.2.val)
    (ChildSeen g node_scc marked u (at! g.edge_starts u))
  · rintro ⟨found, e⟩ ⟨hle, hiff⟩
    dsimp only at hle hiff ⊢
    unfold cert.reaches_cyclic_child_loop0_loop0.body
    rcases found with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte]
      split
      · rename_i hlt
        have hlt' : e.val < at! g.edge_ends u := by rw [← hfin]; scalar_tac
        have hie : e.val < g.edges.length := by have := hok.2.2.2.1; omega
        step with Slice.index_usize_spec as ⟨t, ht⟩
        simp only [lift, bind_ok]
        have htv : (UScalar.cast .Usize t).val = at! g.edges e.val := by
          rw [cast_u32_usize, ht, at!_eq _ _ hie]
        have htn : (UScalar.cast .Usize t).val < node_scc.length := by
          rw [htv, hscc]; exact hok.2.2.2.2 _ (by omega) hlt'
        step with Slice.index_usize_spec as ⟨k, hk⟩
        have hkv : (UScalar.cast .Usize k).val = at! node_scc (at! g.edges e.val) := by
          rw [cast_u32_usize, hk, at!_eq _ _ htn, htv]
        have hkm : (UScalar.cast .Usize k).val < marked.length := by
          rw [hkv]; exact hin e.val (by omega) hlt'
        step with Slice.index_usize_spec as ⟨b, hb⟩
        step with Usize.add_spec as ⟨e₁, he1⟩
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hb, get!_eq _ _ hkm, hkv]
        constructor
        · intro h
          exact ⟨e.val, by omega, by omega, h⟩
        · rintro ⟨e', h1, h2, h3⟩
          by_cases he : e' = e.val
          · subst he; exact h3
          · exfalso
            have := hiff.mpr ⟨e', h1, by omega, h3⟩
            simp at this
      · rename_i hge
        have hge' : at! g.edge_ends u ≤ e.val := by rw [← hfin]; scalar_tac
        simp only [WP.spec_ok]
        rw [hiff]
        have : min e.val (at! g.edge_ends u) = at! g.edge_ends u := by omega
        rw [this]
    · simp only [↓reduceIte, WP.spec_ok, true_iff]
      obtain ⟨e', h1, h2, h3⟩ := hiff.mp rfl
      exact ⟨e', h1, by omega, h3⟩
  · refine ⟨by omega, ?_⟩
    simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
    intro e' h1 h2
    omega

/-- The outer loop of `reaches_cyclic_child`: by member `s.2`, whether one has a marked child. -/
def MemberSeen (g : cert.GraphView) (members : Slice Std.Usize) (node_scc : Slice Std.U32)
    (marked : Slice Bool) : Bool × Std.Usize → Prop
  | (found, mi) => mi.val ≤ members.length ∧
    (found = true ↔ ∃ j < mi.val, MarkedChild g members node_scc marked j)

/-- `reaches_cyclic_child(g, members, node_scc, marked)`: whether a child of a member lies in a
marked component. -/
@[step]
theorem reaches_cyclic_child_spec (g : cert.GraphView) (hg : ValidCsr g) (members : Slice Std.Usize)
    (node_scc : Slice Std.U32) (marked : Slice Bool) (hscc : node_scc.length = g.kinds.length)
    (hm : ∀ j < members.length, at! members j < g.kinds.length)
    (hin : ∀ j < members.length, ∀ e, at! g.edge_starts (at! members j) ≤ e → e < at! g.edge_ends (at! members j) →
      at! node_scc (at! g.edges e) < marked.length) :
    cert.reaches_cyclic_child g members node_scc marked ⦃ b =>
      b = true ↔ ∃ j < members.length, MarkedChild g members node_scc marked j ⦄ := by
  unfold cert.reaches_cyclic_child cert.reaches_cyclic_child_loop0
  apply loop.spec_decr_nat (fun (s : Bool × Std.Usize) => members.length - s.2.val)
    (MemberSeen g members node_scc marked)
  · rintro ⟨found, mi⟩ ⟨hle, hiff⟩
    dsimp only at hle hiff ⊢
    unfold cert.reaches_cyclic_child_loop0.body
    rcases found with _ | _
    · simp only [Bool.false_eq_true, ↓reduceIte]
      split
      · rename_i hlt
        have hlt' : mi.val < members.length := by simpa [Slice.len] using hlt
        step with Slice.index_usize_spec as ⟨v, hv⟩
        have hv' : v.val = at! members mi.val := by rw [hv, at!_eq _ _ hlt']
        have hvn : v.val < g.kinds.length := by rw [hv']; exact hm _ hlt'
        have hvE : v.val < g.edge_ends.length := by rw [hg.edge_ends]; exact hvn
        have hvS : v.val < g.edge_starts.length := by rw [hg.edge_starts]; exact hvn
        step with Slice.index_usize_spec as ⟨fin, hfin⟩
        step with Slice.index_usize_spec as ⟨ei, hei⟩
        have hfin' : fin.val = at! g.edge_ends v.val := by rw [hfin, at!_eq _ _ hvE]
        have hei' : ei.val = at! g.edge_starts v.val := by rw [hei, at!_eq _ _ hvS]
        step with reaches_cyclic_child_inner_spec g hg node_scc marked hscc v.val hvn fin ei hfin'
          hei' (by rw [hv']; exact hin _ hlt') as ⟨f1, hf1⟩
        step with Usize.add_spec as ⟨mi1, hmi1⟩
        refine ⟨⟨by omega, ?_⟩, by omega⟩
        rw [hf1]
        constructor
        · intro h
          exact ⟨mi.val, by omega, by unfold MarkedChild; rw [← hv']; exact h⟩
        · rintro ⟨j, hj, hmark⟩
          by_cases hjm : j = mi.val
          · subst hjm; unfold MarkedChild at hmark; rw [hv']; exact hmark
          · exfalso
            have := hiff.mpr ⟨j, by omega, hmark⟩
            simp at this
      · rename_i hge
        simp only [WP.spec_ok]
        rw [hiff]
        have : mi.val = members.length := by simp only [Slice.len] at hge; scalar_tac
        rw [this]
    · simp only [↓reduceIte, WP.spec_ok, true_iff]
      obtain ⟨j, hj, hmark⟩ := hiff.mp rfl
      exact ⟨j, by omega, hmark⟩
  · refine ⟨by simp, ?_⟩
    simp

/-- Component `i` (members `members[offsets[i]..offsets[i + 1]]`) reaches a cycle by the rule
`compute_reaches_cycle` applies, given which components are marked (`M`): it has more than one
node, or one with an edge to itself, or a member's child in a marked component. -/
def CompCyclic (g : cert.GraphView) (offsets members : Slice Std.Usize) (node_scc : Slice Std.U32)
    (M : ℕ → Prop) (i : ℕ) : Prop :=
  1 < at! offsets (i + 1) - at! offsets i ∨
  (at! offsets (i + 1) - at! offsets i = 1 ∧ SelfLoop g (at! members (at! offsets i))) ∨
  ∃ j, at! offsets i ≤ j ∧ j < at! offsets (i + 1) ∧ ∃ e, at! g.edge_starts (at! members j) ≤ e ∧
    e < at! g.edge_ends (at! members j) ∧ M (at! node_scc (at! g.edges e))

/-- What `compute_reaches_cycle_core` has marked by component `s.2`: each earlier component by the
rule over the components before it, the rest not yet. -/
def MarkedUpTo (g : cert.GraphView) (count : ℕ) (offsets members : Slice Std.Usize)
    (node_scc : Slice Std.U32) : Slice Bool × Std.Usize → Prop
  | (marked, id) => marked.length = count ∧ id.val ≤ count ∧
    (∀ i < id.val, (get! marked i = true ↔
      CompCyclic g offsets members node_scc (fun c => c < i ∧ get! marked c = true) i)) ∧
    ∀ i, id.val ≤ i → i < count → get! marked i = false

/-- The components' layout `compute_reaches_cycle_core` reads (`TarjanOk`'s, on slices). -/
structure CompLayout (g : cert.GraphView) (count : ℕ) (offsets members : Slice Std.Usize)
    (node_scc : Slice Std.U32) : Prop where
  offsets_length : count + 1 ≤ offsets.length
  offsets_lt : ∀ i < count, at! offsets i < at! offsets (i + 1)
  offsets_last : at! offsets count ≤ members.length
  node_scc_length : node_scc.length = g.kinds.length
  members_lt : ∀ j < at! offsets count, at! members j < g.kinds.length
  children_lt : ∀ j < at! offsets count, ∀ e, at! g.edge_starts (at! members j) ≤ e →
    e < at! g.edge_ends (at! members j) → at! node_scc (at! g.edges e) < count

/-- `compute_reaches_cycle_core(g, count, offsets, members, node_scc, marked)` from no component
marked: each component marked by the rule over those before it. -/
@[step]
theorem compute_reaches_cycle_core_spec (g : cert.GraphView) (hg : ValidCsr g) (count : Std.Usize)
    (offsets members : Slice Std.Usize) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (hl : CompLayout g count.val offsets members node_scc) (hml : marked.length = count.val)
    (hnone : ∀ i < count.val, get! marked i = false) :
    cert.compute_reaches_cycle_core g count offsets members node_scc marked ⦃ r =>
      r.length = count.val ∧ ∀ i < count.val, (get! r i = true ↔
        CompCyclic g offsets members node_scc (fun c => c < i ∧ get! r c = true) i) ⦄ := by
  unfold cert.compute_reaches_cycle_core cert.compute_reaches_cycle_core_loop
  apply loop.spec_decr_nat (fun (s : Slice Bool × Std.Usize) => count.val - s.2.val)
    (MarkedUpTo g count.val offsets members node_scc)
  · rintro ⟨mk, id⟩ ⟨hlen, hid, hdone, hrest⟩
    dsimp only at hlen hid hdone hrest ⊢
    unfold cert.compute_reaches_cycle_core_loop.body
    split
    · rename_i hlt
      have hlt' : id.val < count.val := by scalar_tac
      have hol := hl.offsets_length
      step as ⟨st, hst_⟩
      have hst : st.val = at! offsets id.val := by rw [hst_, at!_eq _ _ (by omega)]
      step as ⟨id1, hid1⟩
      step as ⟨en, hen_⟩
      have hen : en.val = at! offsets (id.val + 1) := by
        rw [hen_, at!_eq _ _ (by omega), hid1]
      have hslt := hl.offsets_lt id.val hlt'
      have hend : at! offsets (id.val + 1) ≤ at! offsets count.val :=
        offsets_mono hl.offsets_lt (by omega) (le_refl _)
      have hlast := hl.offsets_last
      step as ⟨sz, hsz⟩
      -- the marked components now: the earlier ones
      have hnow : ∀ c, get! mk c = true ↔ c < id.val ∧ get! mk c = true := by
        intro c
        constructor
        · intro h
          refine ⟨?_, h⟩
          by_contra hc
          by_cases hcc : c < count.val
          · rw [hrest c (by omega) hcc] at h; simp at h
          · simp only [get!] at h
            rw [getElem!_neg _ _ (by simp only [Slice.length] at hlen; omega)] at h
            simp at h
        · exact fun h => h.2
      have hmem : ∀ j, at! offsets id.val ≤ j → j < at! offsets (id.val + 1) →
          at! members j < g.kinds.length := fun j _ hj => hl.members_lt j (by omega)
      have hkid : ∀ j, at! offsets id.val ≤ j → j < at! offsets (id.val + 1) →
          ∀ e, at! g.edge_starts (at! members j) ≤ e → e < at! g.edge_ends (at! members j) →
            at! node_scc (at! g.edges e) < mk.length := fun j _ hj e h1 h2 => by
        rw [hlen]; exact hl.children_lt j (by omega) e h1 h2
      -- the update and the next component, once `cyclic` is computed by the rule
      have hfinish : ∀ b : Bool, (b = true ↔ CompCyclic g offsets members node_scc
          (fun c => c < id.val ∧ get! mk c = true) id.val) → ∀ mk1 : Slice Bool,
          mk1 = mk.set id b → MarkedUpTo g count.val offsets members node_scc (mk1, id1) ∧
            count.val - id1.val < count.val - id.val := by
        intro b hb mk1 hmk1
        have hG : ∀ c, get! mk1 c = if c = id.val then b else get! mk c := fun c => by
          rw [hmk1, get!_set _ _ _ _ (by omega)]
        refine ⟨⟨by rw [hmk1]; simp [hlen], by omega, fun i hi => ?_, fun i hi1 hi2 => ?_⟩,
          by omega⟩
        · -- component `i ≤ id`: the components before it are as they were
          have hsame : (fun c => c < i ∧ get! mk1 c = true) =
              (fun c => c < i ∧ get! mk c = true) := by
            funext c
            apply propext
            constructor
            · rintro ⟨h1, h2⟩
              rw [hG, if_neg' (show c ≠ id.val by omega)] at h2
              exact ⟨h1, h2⟩
            · rintro ⟨h1, h2⟩
              rw [hG, if_neg' (show c ≠ id.val by omega)]
              exact ⟨h1, h2⟩
          rw [hsame, hG]
          by_cases hii : i = id.val
          · subst hii; rw [if_pos' rfl]; exact hb
          · rw [if_neg' hii]; exact hdone i (by omega)
        · rw [hG, if_neg' (show i ≠ id.val by omega)]
          exact hrest i (by omega) hi2
      have hszv : sz.val = at! offsets (id.val + 1) - at! offsets id.val := by
        rw [hsz, hen, hst]
      have hsl : en.val ≤ members.length := by omega
      have hle : st.val ≤ en.val := by omega
      -- the members' slice `members[st..en]`, and a marked child of one of them
      have hat : ∀ s7 : Slice Std.Usize, s7.val = members.val.slice st.val en.val →
          ∀ j < s7.length, at! s7 j = at! members (at! offsets id.val + j) := by
        intro s7 hv j hj
        have hsl' : en.val ≤ members.val.length := hsl
        have hl7 : s7.val.length = en.val - st.val := by rw [hv, List.slice_length]; omega
        have hj' : j < s7.val.length := hj
        show (s7.val[j]!).val = (members.val[at! offsets id.val + j]!).val
        rw [hv, List.getElem!_slice _ _ _ _ ⟨hsl', by omega⟩, hst]
      have hreach : ∀ s7 : Slice Std.Usize, s7.val = members.val.slice st.val en.val →
          s7.length = en.val - st.val →
          ((∃ j < s7.length, MarkedChild g s7 node_scc mk j) ↔
            ∃ j, at! offsets id.val ≤ j ∧ j < at! offsets (id.val + 1) ∧
              ∃ e, at! g.edge_starts (at! members j) ≤ e ∧ e < at! g.edge_ends (at! members j) ∧
                (fun c => c < id.val ∧ get! mk c = true) (at! node_scc (at! g.edges e))) := by
        intro s7 hv hl7
        constructor
        · rintro ⟨j, hj, e, h1, h2, h3⟩
          rw [hat s7 hv j hj] at h1 h2
          exact ⟨at! offsets id.val + j, by omega, by omega, e, h1, h2, (hnow _).mp h3⟩
        · rintro ⟨j, h1, h2, e, h3, h4, h5⟩
          refine ⟨j - at! offsets id.val, by omega, e, ?_⟩
          rw [hat s7 hv _ (by omega), show at! offsets id.val + (j - at! offsets id.val) = j by omega]
          exact ⟨h3, h4, h5.2⟩
      have hpre : ∀ s7 : Slice Std.Usize, s7.val = members.val.slice st.val en.val →
          s7.length = en.val - st.val →
          (∀ j < s7.length, at! s7 j < g.kinds.length) ∧
          (∀ j < s7.length, ∀ e, at! g.edge_starts (at! s7 j) ≤ e → e < at! g.edge_ends (at! s7 j) →
            at! node_scc (at! g.edges e) < mk.length) := by
        intro s7 hv hl7
        refine ⟨fun j hj => ?_, fun j hj e h1 h2 => ?_⟩
        · rw [hat s7 hv j hj]; exact hmem _ (by omega) (by omega)
        · rw [hat s7 hv j hj] at h1 h2; exact hkid _ (by omega) (by omega) e h1 h2
      split
      · -- more than one node
        rename_i hgt
        simp only [bind_ok]
        step with Slice.update_spec as ⟨mk1, hmk1⟩
        exact hfinish true (by simp only [true_iff]; exact Or.inl (by scalar_tac)) mk1 hmk1
      split
      · -- one node: an edge to itself, or a marked child
        rename_i hle1 heq1
        have hone : at! offsets (id.val + 1) - at! offsets id.val = 1 := by scalar_tac
        step as ⟨m0, hm0⟩
        have hm0v : m0.val = at! members (at! offsets id.val) := by
          rw [hm0, at!_eq _ _ (by omega), hst]
        have hm0n : m0.val < g.kinds.length := by rw [hm0v]; exact hmem _ (le_refl _) (by omega)
        step with has_self_loop_spec g hg m0 hm0n as ⟨b, hb⟩
        split
        · rename_i hbt
          simp only [bind_ok]
          step with Slice.update_spec as ⟨mk1, hmk1⟩
          exact hfinish true (by
            simp only [true_iff]; exact Or.inr (Or.inl ⟨hone, by rw [← hm0v]; exact hb.mp hbt⟩))
            mk1 hmk1
        · rename_i hbf
          simp only [Std.bind_assoc]
          apply WP.spec_bind (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec
            { start := st, «end» := en } members hle hsl)
          rintro s7 ⟨hs7, hs7l⟩
          obtain ⟨hp1, hp2⟩ := hpre s7 hs7 hs7l
          apply WP.spec_bind (reaches_cyclic_child_spec g hg s7 node_scc mk hl.node_scc_length hp1 hp2)
          intro b2 hb2
          step with Slice.update_spec mk id b2 (by omega) as ⟨mk1, hmk1⟩
          refine hfinish b2 ?_ mk1 hmk1
          rw [hb2, hreach s7 hs7 hs7l]
          constructor
          · exact fun h => Or.inr (Or.inr h)
          · rintro (h | ⟨-, h⟩ | h)
            · omega
            · exact absurd (hb.mpr (by rw [hm0v]; exact h)) hbf
            · exact h
      · -- no node
        rename_i hle1 hne1
        simp only [Std.bind_assoc]
        apply WP.spec_bind (core.slice.index.SliceIndexRangeUsizeSlice.index.step_spec
          { start := st, «end» := en } members hle hsl)
        rintro s7 ⟨hs7, hs7l⟩
        obtain ⟨hp1, hp2⟩ := hpre s7 hs7 hs7l
        apply WP.spec_bind (reaches_cyclic_child_spec g hg s7 node_scc mk hl.node_scc_length hp1 hp2)
        intro b2 hb2
        step with Slice.update_spec mk id b2 (by omega) as ⟨mk1, hmk1⟩
        refine hfinish b2 ?_ mk1 hmk1
        rw [hb2, hreach s7 hs7 hs7l]
        constructor
        · exact fun h => Or.inr (Or.inr h)
        · rintro (h | ⟨h, -⟩ | h)
          · exfalso; scalar_tac
          · exfalso; apply hne1; scalar_tac
          · exact h
    · rename_i hge
      simp only [WP.spec_ok]
      have : id.val = count.val := by scalar_tac
      refine ⟨hlen, fun i hi => ?_⟩
      exact hdone i (by omega)
  · refine ⟨hml, by simp, fun i hi => absurd hi (by simp), fun i _ hi => hnone i hi⟩

end Rime.Canon
