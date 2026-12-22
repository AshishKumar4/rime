import RimeCanon.Funs
import Rime.Canon.Reaches

/-!
# Equal digests, equal structures (`canonicalize_graph_many`)

Two nodes have one structure (`SameStructure`) where a matching of the two graphs' nodes takes one
to the other: matched nodes have one kind and payload and matched children, in order or, in an
unordered container, in some order, and nodes that reach a cycle are matched one to one.

What a canonicalization hashes is its `Transcript`: the node body of every reached node that reaches
no cycle over its children's hashes, the document of those that do, and each such root's place in
it. Digests of two canonicalizations are equal only of roots of one structure, unless the two
transcripts hold two different streams of one digest (`same_of_digest`); of roots that reach no
cycle, one structure has one digest whatever the hash (`digest_of_same`).
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-! ## Structure -/

/-- Node `v` reaches a node on a cycle. -/
def ReachesCycle (g : cert.GraphView) (v : ℕ) : Prop := ∃ w, Reach g v w ∧ OnCycle g w

/-- Some root reaches node `v`. -/
abbrev Reached (g : cert.GraphView) (roots : Slice Std.Usize) (v : ℕ) : Prop :=
  Reachable (Edge g) (rootList roots) v

/-- `R` matches nodes of `g` to nodes of `g'`: of one kind and payload, their children matched in
order (an unordered container's, in some order), and one to one where they reach a cycle. -/
structure Matching (g g' : cert.GraphView) (R : ℕ → ℕ → Prop) : Prop where
  kind : ∀ a b, R a b → g.kinds.val[a]! = g'.kinds.val[b]!
  payload : ∀ a b, R a b → payloadOf g a = payloadOf g' b
  children : ∀ a b, R a b → ∃ s s', s.Perm (kidsOf g a) ∧ s'.Perm (kidsOf g' b) ∧
    (¬ Unordered g a → s = kidsOf g a ∧ s' = kidsOf g' b) ∧ List.Forall₂ R s s'
  cyclic : ∀ a b a' b', R a b → R a' b' → ReachesCycle g a → (a = a' ↔ b = b')

/-- Node `r` of `g` and node `r'` of `g'` have one structure. -/
def SameStructure (g : cert.GraphView) (r : ℕ) (g' : cert.GraphView) (r' : ℕ) : Prop :=
  ∃ R, Matching g g' R ∧ R r r'

theorem edge_iff {g : cert.GraphView} {v c : ℕ} :
    Edge g v c ↔ v < g.kinds.length ∧ c ∈ kidsOf g v := by
  rw [Edge, mem_kidsOf]
  constructor
  · rintro ⟨hv, e, h1, h2, h3⟩; exact ⟨hv, e, h1, h2, h3.symm⟩
  · rintro ⟨hv, e, h1, h2, h3⟩; exact ⟨hv, e, h1, h2, h3.symm⟩

theorem ReachesCycle.of_edge {g : cert.GraphView} {v c : ℕ} (h : Edge g v c)
    (hc : ReachesCycle g c) : ReachesCycle g v := by
  obtain ⟨w, hcw, hw⟩ := hc
  exact ⟨w, Relation.ReflTransGen.head h hcw, hw⟩

/-- A node that reaches a cycle has a child that does. -/
theorem ReachesCycle.child {g : cert.GraphView} {v : ℕ} (h : ReachesCycle g v) :
    ∃ c ∈ kidsOf g v, ReachesCycle g c := by
  obtain ⟨w, hvw, x, hwx, hxw⟩ := h
  rcases Relation.ReflTransGen.cases_head hvw with rfl | ⟨y, hvy, hyw⟩
  · exact ⟨x, (edge_iff.mp hwx).2, v, hxw, x, hwx, hxw⟩
  · exact ⟨y, (edge_iff.mp hvy).2, w, hyw, x, hwx, hxw⟩

/-! ## Lists matched entry by entry -/

theorem forall₂_of_map_eq {α β γ : Type} {f : α → γ} {f' : β → γ} {P : α → β → Prop} :
    ∀ {l : List α} {l' : List β}, l.map f = l'.map f' →
      (∀ a ∈ l, ∀ b ∈ l', f a = f' b → P a b) → List.Forall₂ P l l'
  | [], [], _, _ => .nil
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | a :: l, b :: l', h, hP => by
    simp only [List.map_cons, List.cons.injEq] at h
    exact .cons (hP a (by simp) b (by simp) h.1) (forall₂_of_map_eq h.2 fun x hx y hy =>
      hP x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy))

theorem map_eq_of_forall₂ {α β γ : Type} {f : α → γ} {f' : β → γ} {P : α → β → Prop}
    {l : List α} {l' : List β} (h : List.Forall₂ P l l')
    (hP : ∀ a ∈ l, ∀ b ∈ l', P a b → f a = f' b) : l.map f = l'.map f' := by
  induction h with
  | nil => rfl
  | cons hab _ ih =>
    rw [List.map_cons, List.map_cons, hP _ (by simp) _ (by simp) hab,
      ih fun x hx y hy => hP x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy)]

theorem forall₂_right {α β : Type} {P : α → β → Prop} {l : List α} {l' : List β}
    (h : List.Forall₂ P l l') : ∀ b ∈ l', ∃ a ∈ l, P a b := by
  induction h with
  | nil => intro b hb; simp at hb
  | cons hab _ ih =>
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hb
    · exact ⟨_, by simp, hab⟩
    · obtain ⟨a, ha, h⟩ := ih b hb
      exact ⟨a, List.mem_cons_of_mem _ ha, h⟩

/-! ## What a canonicalization hashes -/

/-- What a canonicalization knows of its graph's nodes: each one's bottom-up hash, its children in
the order they were hashed or written, a rank its children are below where it reaches no cycle, the
nodes that reach a cycle in the document's order, each one's place there, and the document's digest. -/
structure Transcript where
  hash : ℕ → Std.Array Std.U8 32#usize
  children : ℕ → List ℕ
  rank : ℕ → ℕ
  order : List ℕ
  ord : ℕ → ℕ
  doc : Std.Array Std.U8 32#usize

/-- The body node `v`'s hash is of. -/
def Transcript.node (T : Transcript) (g : cert.GraphView) (v : ℕ) : List ℕ :=
  nodeBody (g.kinds.val[v]!).val (payloadOf g v) ((T.children v).map fun c => digestBytes (T.hash c))

open Classical in
/-- How the document names child `c`: by its place where it reaches a cycle, by its hash otherwise. -/
noncomputable def Transcript.kid (T : Transcript) (g : cert.GraphView) (c : ℕ) : DocKid :=
  if ReachesCycle g c then .back (T.ord c) else .hash (digestBytes (T.hash c))

open Classical in
theorem Transcript.kid_back (T : Transcript) {g : cert.GraphView} {c : ℕ} (h : ReachesCycle g c) :
    T.kid g c = .back (T.ord c) := if_pos' h

open Classical in
theorem Transcript.kid_hash (T : Transcript) {g : cert.GraphView} {c : ℕ} (h : ¬ ReachesCycle g c) :
    T.kid g c = .hash (digestBytes (T.hash c)) := if_neg' h

/-- The document's entry for node `v`. -/
noncomputable def Transcript.entry (T : Transcript) (g : cert.GraphView) (v : ℕ) : DocNode :=
  ⟨T.ord v, (g.kinds.val[v]!).val, payloadOf g v, (T.children v).map (T.kid g)⟩

/-- The document of the nodes that reach a cycle. -/
noncomputable def Transcript.document (T : Transcript) (g : cert.GraphView) : List DocNode :=
  T.order.map (T.entry g)

/-- `T` is what canonicalizing `g`'s `roots` hashed, `digests` what it returned. -/
structure Transcript.Of (T : Transcript) (g : cert.GraphView) (roots : Slice Std.Usize)
    (digests : List (Std.Array Std.U8 32#usize)) : Prop where
  valid : ValidCsr g
  roots_lt : ∀ i < roots.length, at! roots i < g.kinds.length
  children : ∀ v, Reached g roots v → (T.children v).Perm (kidsOf g v) ∧
    (¬ Unordered g v → T.children v = kidsOf g v)
  rank : ∀ v, Reached g roots v → ¬ ReachesCycle g v → ∀ c ∈ kidsOf g v, T.rank c < T.rank v
  hash : ∀ v, Reached g roots v → ¬ ReachesCycle g v →
    DigestOf (T.hash v) cert.DOMAIN_DAG_V4 (T.node g v)
  sorted : ∀ v, Reached g roots v → ¬ ReachesCycle g v → Unordered g v →
    ((T.children v).map (hashKey g (g.kinds.val[v]!) T.hash)).Pairwise fun a b => lexLt b a = false
  count : T.order.length ≤ g.kinds.length
  listed : ∀ v ∈ T.order, Reached g roots v ∧ ReachesCycle g v
  placed : ∀ v, Reached g roots v → ReachesCycle g v → T.order[T.ord v]? = some v
  document : ∀ v, Reached g roots v → ReachesCycle g v →
    DigestOf T.doc cert.DOMAIN_CYC_DOC_V4 (docBody (T.document g))
  digest : ∀ i < roots.length,
    (ReachesCycle g (at! roots i) → DigestOf digests[i]! cert.DOMAIN_CYC_DOC_ROOT_V4
      (rootBody (digestBytes T.doc) (T.ord (at! roots i)))) ∧
    (¬ ReachesCycle g (at! roots i) → digests[i]! = T.hash (at! roots i))

theorem root_reached {g : cert.GraphView} {roots : Slice Std.Usize} {i : ℕ}
    (hi : i < roots.length) : Reached g roots (at! roots i) :=
  ⟨_, mem_rootList.mpr ⟨i, hi, rfl⟩, Relation.ReflTransGen.refl⟩

theorem reached_kid {g : cert.GraphView} {roots : Slice Std.Usize} {v c : ℕ}
    (hv : Reached g roots v) (hvn : v < g.kinds.length) (hc : c ∈ kidsOf g v) :
    Reached g roots c := hv.step (edge_iff.mpr ⟨hvn, hc⟩)

/-- Every canonicalization has a transcript. -/
theorem Canonicalized.transcript {g : cert.GraphView} {roots : Slice Std.Usize}
    {digests : alloc.vec.Vec (Std.Array Std.U8 32#usize)} (h : Canonicalized g roots digests) :
    ∃ T : Transcript, T.Of g roots digests.val := by
  classical
  obtain ⟨hg, hroots, t, mk, dag, ht, hmk, hh, hrest⟩ := h
  have hlt : ∀ v, Reached g roots v → v < g.kinds.length := fun v hv => reachable_lt hg hroots hv
  have hbound : ∀ v, Reached g roots v →
      at! (alloc.vec.Vec.deref t.node_scc) v < (alloc.vec.Vec.deref mk).length := fun v hv => by
    rw [deref_length, at!_deref, hmk.1]; exact ht.numbering.bounded v hv
  have hcyc : ∀ v, Reached g roots v →
      (Cyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) v ↔ ReachesCycle g v) := by
    intro v hv
    have h1 := marked_iff hg hroots ht (fun c => mk.val[c]! = true) hmk.2 v hv
    have h2 : get! (alloc.vec.Vec.deref mk) (at! (alloc.vec.Vec.deref t.node_scc) v) =
        mk.val[atv! t.node_scc v]! := by rw [get!_deref, at!_deref]
    rw [Cyc, h2]
    exact ⟨fun h => h1.mp h.2, fun h => ⟨hbound v hv, h1.mpr h⟩⟩
  have hacyc : ∀ v, Reached g roots v → ¬ ReachesCycle g v →
      Acyc (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) v := by
    intro v hv hn
    refine ⟨hbound v hv, ?_⟩
    cases hb : get! (alloc.vec.Vec.deref mk) (at! (alloc.vec.Vec.deref t.node_scc) v) with
    | false => rfl
    | true => exact absurd ((hcyc v hv).mp ⟨hbound v hv, hb⟩) hn
  have hkid : ∀ v, Reached g roots v → ¬ ReachesCycle g v → ∀ c ∈ kidsOf g v,
      Reached g roots c ∧ ¬ ReachesCycle g c := fun v hv hn c hc =>
    ⟨reached_kid hv (hlt v hv) hc, fun h => hn (h.of_edge (edge_iff.mpr ⟨hlt v hv, hc⟩))⟩
  -- each acyclic node's children, in the order hashed
  have hs : ∀ v, ∃ s : List ℕ, Reached g roots v → ¬ ReachesCycle g v →
      s.Perm (kidsOf g v) ∧ (¬ Unordered g v → s = kidsOf g v) ∧
      (Unordered g v → (s.map (hashKey g (g.kinds.val[v]!) (get! dag))).Pairwise
        fun a b => lexLt b a = false) ∧
      DigestOf (get! dag v) cert.DOMAIN_DAG_V4 (nodeBody (g.kinds.val[v]!).val (payloadOf g v)
        (s.map fun c => digestBytes (get! dag c))) := by
    intro v
    by_cases hv : Reached g roots v ∧ ¬ ReachesCycle g v
    · obtain ⟨hv, hn⟩ := hv
      have ha := hacyc v hv hn
      obtain ⟨s, h1, h2, h3, h4⟩ := hh v (hlt v hv) ha (by have := ha.1; rwa [deref_length] at this)
      refine ⟨s, fun _ _ => ⟨h1, h2, fun hU => h3 hU fun c hc => ?_, h4⟩⟩
      obtain ⟨hcr, hcn⟩ := hkid v hv hn c hc
      refine ⟨fun h => hcn ((hcyc c hcr).mp h), fun hpe => ?_⟩
      have hkv := pair_kids hpe
      have hk := hkid c hcr hcn _ hkv.1
      have hw := hkid c hcr hcn _ hkv.2
      exact ⟨fun h => hk.2 ((hcyc _ hk.1).mp h), fun h => hw.2 ((hcyc _ hw.1).mp h)⟩
    · exact ⟨[], fun h1 h2 => absurd ⟨h1, h2⟩ hv⟩
  choose s hs using hs
  have hrank : ∀ v, Reached g roots v → ¬ ReachesCycle g v → ∀ c ∈ kidsOf g v,
      at! (alloc.vec.Vec.deref t.node_scc) c < at! (alloc.vec.Vec.deref t.node_scc) v :=
    fun v hv hn c hc => (acyc_kid hg ht hmk (hlt v hv) (hacyc v hv hn) hc).2.2
  rcases hrest with ⟨hnone, hd⟩ | ⟨lo, order, cached, doc, N, hdoc, hd⟩
  · -- no node reaches a cycle
    have hnc : ∀ v, Reached g roots v → ¬ ReachesCycle g v := fun v hv h =>
      hnone v (hlt v hv) ((hcyc v hv).mpr h)
    exact ⟨⟨get! dag, s, at! (alloc.vec.Vec.deref t.node_scc), [], fun _ => 0, get! dag 0⟩, {
      valid := hg
      roots_lt := hroots
      children := fun v hv => ⟨(hs v hv (hnc v hv)).1, (hs v hv (hnc v hv)).2.1⟩
      rank := hrank
      hash := fun v hv hn => (hs v hv hn).2.2.2
      sorted := fun v hv hn => (hs v hv hn).2.2.1
      count := Nat.zero_le _
      listed := fun v hv => absurd hv (by simp)
      placed := fun v hv h => absurd h (hnc v hv)
      document := fun v hv h => absurd h (hnc v hv)
      digest := fun i hi => ⟨fun h => absurd h (hnc _ (root_reached hi)), fun _ => hd i hi⟩ }⟩
  · -- the reached nodes that reach a cycle are the ones numbered
    have hlisted : ∀ k < order.length, Reached g roots (at! order k) ∧
        ReachesCycle g (at! order k) := fun k hk => by
      obtain ⟨h1, -, h3⟩ := N.listed k hk
      have hr : Reached g roots (at! order k) := (ht.reached _ h1).mp (by
        have := h3.1; rwa [deref_length, at!_deref, hmk.1] at this)
      exact ⟨hr, (hcyc _ hr).mp h3⟩
    have hnum : ∀ v, Reached g roots v → ReachesCycle g v → Numbered lo v := by
      rintro v ⟨r, hr, hrv⟩
      obtain ⟨i, hi, rfl⟩ := mem_rootList.mp hr
      induction hrv with
      | refl => exact fun h => N.roots_in i hi ((hcyc _ (root_reached hi)).mpr h)
      | tail hrb hbc ih =>
        intro hc
        have hbn := (edge_iff.mp hbc).1
        obtain ⟨h1, h2⟩ := N.placed _ hbn (ih (hc.of_edge hbc))
        have hcr : Reached g roots _ := ⟨_, hr, hrb.tail hbc⟩
        refine N.closed _ h1 _ ?_ ((hcyc _ hcr).mpr hc)
        rw [h2]; exact (edge_iff.mp hbc).2
    have hdocK : ∀ c, Reached g roots c → docKid (alloc.vec.Vec.deref t.node_scc)
        (alloc.vec.Vec.deref mk) lo dag c =
        if ReachesCycle g c then .back (at! lo c) else .hash (digestBytes (get! dag c)) := by
      intro c hc
      have h1 := hcyc c hc
      rw [Cyc] at h1
      by_cases h : ReachesCycle g c
      · rw [docKid, if_pos' (h1.mpr h).2, if_pos' h]
      · rw [docKid, if_neg' fun h2 => h (h1.mp ⟨hbound c hc, h2⟩), if_neg' h]
    refine ⟨⟨get! dag, fun v => if ReachesCycle g v then docChildren g order cached (at! lo v)
        else s v, at! (alloc.vec.Vec.deref t.node_scc), (List.range order.length).map (at! order),
        at! lo, doc⟩, ?_⟩
    have hkids : ∀ v, Reached g roots v → ReachesCycle g v →
        (docChildren g order cached (at! lo v)).Perm (kidsOf g v) ∧
        (¬ Unordered g v → docChildren g order cached (at! lo v) = kidsOf g v) := by
      intro v hv hc
      obtain ⟨h1, h2⟩ := N.placed v (hlt v hv) (hnum v hv hc)
      have h3 := N.children _ h1
      rw [h2] at h3
      exact ⟨h3, fun hU => by rw [docChildren, h2, if_neg' hU]⟩
    exact {
      valid := hg
      roots_lt := hroots
      children := fun v hv => by
        dsimp only
        by_cases hc : ReachesCycle g v
        · rw [if_pos' hc]; exact hkids v hv hc
        · rw [if_neg' hc]; exact ⟨(hs v hv hc).1, (hs v hv hc).2.1⟩
      rank := hrank
      hash := fun v hv hn => by
        rw [Transcript.node]
        dsimp only
        rw [if_neg' hn]
        exact (hs v hv hn).2.2.2
      sorted := fun v hv hn => by
        dsimp only
        rw [if_neg' hn]
        exact (hs v hv hn).2.2.1
      count := by simpa using N.count
      listed := fun v hv => by
        obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hv
        exact hlisted k (List.mem_range.mp hk)
      placed := fun v hv hc => by
        obtain ⟨h1, h2⟩ := N.placed v (hlt v hv) (hnum v hv hc)
        dsimp only
        rw [List.getElem?_map, List.getElem?_range h1, Option.map_some, h2]
      document := fun _ _ _ => by
        have hnodes : (List.range order.length).map (docNode g order cached
            (alloc.vec.Vec.deref t.node_scc) (alloc.vec.Vec.deref mk) lo dag) =
            Transcript.document ⟨get! dag, fun v => if ReachesCycle g v then
              docChildren g order cached (at! lo v) else s v, at! (alloc.vec.Vec.deref t.node_scc),
              (List.range order.length).map (at! order), at! lo, doc⟩ g := by
          rw [Transcript.document, List.map_map]
          refine List.map_congr_left fun k hk => ?_
          have hk := List.mem_range.mp hk
          obtain ⟨-, h2, -⟩ := N.listed k hk
          obtain ⟨hr, hc⟩ := hlisted k hk
          have hk32 : k % 256 ^ 4 = k := Nat.mod_eq_of_lt (by
            have := N.count; have h3 := hg.nodes; rw [U32.max_eq] at h3; omega)
          rw [docNode_eq, hk32, Function.comp_apply, Transcript.entry]
          dsimp only
          rw [if_pos' hc, h2]
          congr 1
          refine List.map_congr_left fun c hcc => ?_
          exact hdocK c (reached_kid hr (hlt _ hr) ((N.children k hk).subset hcc))
        rw [← hnodes]
        exact hdoc
      digest := fun i hi => by
        have hr : Reached g roots (at! roots i) := root_reached hi
        exact ⟨fun h => (hd i hi).1 ((hcyc _ hr).mpr h),
          fun h => (hd i hi).2 fun hc => h ((hcyc _ hr).mp hc)⟩ }

/-! ## Equal digests, equal structures -/

/-- The streams a transcript's digests are of: every reached node's body that reaches no cycle, the
document of those that do, and every such root's place in it. -/
def Transcript.Stream (T : Transcript) (g : cert.GraphView) (roots : Slice Std.Usize)
    (bs : List ℕ) : Prop :=
  (∃ v, Reached g roots v ∧ ¬ ReachesCycle g v ∧
    bs = framed (cert.DOMAIN_DAG_V4.val.map (·.val)) (T.node g v)) ∨
  (∃ v, Reached g roots v ∧ ReachesCycle g v ∧
    bs = framed (cert.DOMAIN_CYC_DOC_V4.val.map (·.val)) (docBody (T.document g))) ∨
  ∃ i < roots.length, ReachesCycle g (at! roots i) ∧
    bs = framed (cert.DOMAIN_CYC_DOC_ROOT_V4.val.map (·.val))
      (rootBody (digestBytes T.doc) (T.ord (at! roots i)))

/-- No stream of one transcript has the digest of another stream of the other. -/
def NoCollision (T : Transcript) (g : cert.GraphView) (roots : Slice Std.Usize) (T' : Transcript)
    (g' : cert.GraphView) (roots' : Slice Std.Usize) : Prop :=
  ∀ x y : List Std.U8, T.Stream g roots (x.map (·.val)) → T'.Stream g' roots' (y.map (·.val)) →
    blake3.digest x = blake3.digest y → x = y

/-- A digest is a function of the domain and body it is of. -/
theorem DigestOf.unique {h h' : Std.Array Std.U8 32#usize} {d : Slice Std.U8} {b : List ℕ}
    (hd : DigestOf h d b) (hd' : DigestOf h' d b) : h = h' := by
  obtain ⟨w, hw, hs⟩ := hd
  obtain ⟨w', hw', hs'⟩ := hd'
  have hww : (w.hasher : List Std.U8) = w'.hasher :=
    List.map_injective_iff.mpr (fun x y hxy => scalar_eq_of_val hxy) (hs.trans hs'.symm)
  rw [hw, hw', hww]

/-- One digest of a stream of each transcript is of one stream. -/
theorem NoCollision.stream {T T' : Transcript} {g g' : cert.GraphView}
    {roots roots' : Slice Std.Usize} (hn : NoCollision T g roots T' g' roots')
    {h : Std.Array Std.U8 32#usize} {d d' : Slice Std.U8} {b b' : List ℕ} (hd : DigestOf h d b)
    (hd' : DigestOf h d' b') (hS : T.Stream g roots (framed (d.val.map (·.val)) b))
    (hS' : T'.Stream g' roots' (framed (d'.val.map (·.val)) b')) :
    framed (d.val.map (·.val)) b = framed (d'.val.map (·.val)) b' := by
  obtain ⟨w, hw, hs⟩ := hd
  obtain ⟨w', hw', hs'⟩ := hd'
  have hww := hn w.hasher w'.hasher (by rw [← hs] at hS; exact hS) (by rw [← hs'] at hS'; exact hS')
    (hw.symm.trans hw')
  rw [← hs, ← hs']
  exact congrArg (fun h : List Std.U8 => h.map (·.val)) hww

theorem domain_bound {d : Slice Std.U8} {n : ℕ} (h : d.length = n) (hn : n < 256 ^ 8) :
    (d.val.map (·.val)).length < 256 ^ 8 := by
  rw [List.length_map]; exact lt_of_eq_of_lt h hn

theorem payload_bound (g : cert.GraphView) (v : ℕ) : (payloadOf g v).length < 256 ^ 8 := by
  have h1 := g.payloads.val.slice_length_le (at! g.payload_starts v) (at! g.payload_ends v)
  have h2 : g.payloads.val.length ≤ Usize.max := g.payloads.property
  have h3 := usize_bound
  rw [payloadOf, List.length_map]
  omega

theorem kidsOf_length (g : cert.GraphView) (v : ℕ) : (kidsOf g v).length = degree g v := by
  simp [kidsOf]

theorem Transcript.Of.lt {T : Transcript} {g : cert.GraphView} {roots : Slice Std.Usize}
    {ds : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) {v : ℕ}
    (hv : Reached g roots v) : v < g.kinds.length := reachable_lt h.valid h.roots_lt hv

theorem Transcript.Of.kid {T : Transcript} {g : cert.GraphView} {roots : Slice Std.Usize}
    {ds : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) {v c : ℕ}
    (hv : Reached g roots v) (hc : c ∈ kidsOf g v) :
    Reached g roots c ∧ (¬ ReachesCycle g v → ¬ ReachesCycle g c) :=
  ⟨reached_kid hv (h.lt hv) hc, fun hn hcc => hn (hcc.of_edge (edge_iff.mpr ⟨h.lt hv, hc⟩))⟩

theorem Transcript.Of.children_bound {T : Transcript} {g : cert.GraphView}
    {roots : Slice Std.Usize} {ds : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) {v : ℕ}
    (hv : Reached g roots v) : (T.children v).length < 256 ^ 8 := by
  have h1 := (h.valid.node v (h.lt hv)).2.2.2.1
  have h2 : g.edges.length ≤ Usize.max := g.edges.property
  have h3 := usize_bound
  rw [(h.children v hv).1.length_eq, kidsOf_length, degree]
  omega

/-- Reached nodes of one hash that reach no cycle have one kind and payload, and children of one
hash place by place. -/
theorem node_of_hash {T T' : Transcript} {g g' : cert.GraphView} {roots roots' : Slice Std.Usize}
    {ds ds' : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) (h' : T'.Of g' roots' ds')
    (hn : NoCollision T g roots T' g' roots') {a b : ℕ} (ha : Reached g roots a)
    (hac : ¬ ReachesCycle g a) (hb : Reached g' roots' b) (hbc : ¬ ReachesCycle g' b)
    (he : T.hash a = T'.hash b) : g.kinds.val[a]! = g'.kinds.val[b]! ∧
      payloadOf g a = payloadOf g' b ∧ (T.children a).map (fun c => digestBytes (T.hash c)) =
        (T'.children b).map fun c => digestBytes (T'.hash c) := by
  have hd := h.hash a ha hac
  rw [he] at hd
  have hs := hn.stream hd (h'.hash b hb hbc) (Or.inl ⟨a, ha, hac, rfl⟩) (Or.inl ⟨b, hb, hbc, rfl⟩)
  have hdom := domain_bound domain_dag_length (by norm_num)
  have h1 := nodeBody_injective (payload_bound g a)
    (by rw [List.length_map]; exact h.children_bound ha)
    (fun x hx => by obtain ⟨c, -, rfl⟩ := List.mem_map.mp hx; exact digestBytes_length _)
    (payload_bound g' b) (by rw [List.length_map]; exact h'.children_bound hb)
    (fun x hx => by obtain ⟨c, -, rfl⟩ := List.mem_map.mp hx; exact digestBytes_length _)
    (framed_injective hdom hdom hs).2
  exact ⟨scalar_eq_of_val h1.1, h1.2.1, h1.2.2⟩

theorem ord_bound {T : Transcript} {g : cert.GraphView} {roots : Slice Std.Usize}
    {ds : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) {v : ℕ} (hv : Reached g roots v)
    (hc : ReachesCycle g v) : T.ord v < 256 ^ 4 := by
  obtain ⟨h1, -⟩ := List.getElem?_eq_some_iff.mp (h.placed v hv hc)
  have h2 := h.count
  have h3 := h.valid.nodes
  rw [U32.max_eq] at h3
  omega

/-- A transcript's document is one its schema decodes. -/
theorem document_ok {T : Transcript} {g : cert.GraphView} {roots : Slice Std.Usize}
    {ds : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) :
    (T.document g).length < 256 ^ 8 ∧ ∀ x ∈ T.document g, x.Ok := by
  constructor
  · have h2 := h.count
    have h3 := h.valid.nodes
    rw [U32.max_eq] at h3
    rw [Transcript.document, List.length_map]
    omega
  · intro x hx
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
    obtain ⟨hr, hc⟩ := h.listed v hv
    refine ⟨ord_bound h hr hc, payload_bound g v, ?_, fun k hk => ?_⟩
    · show ((T.children v).map (T.kid g)).length < _
      rw [List.length_map]; exact h.children_bound hr
    · obtain ⟨c, hcm, rfl⟩ := List.mem_map.mp hk
      have hcr := (h.kid hr ((h.children v hr).1.subset hcm)).1
      by_cases hcc : ReachesCycle g c
      · rw [T.kid_back hcc]; exact ord_bound h hcr hcc
      · rw [T.kid_hash hcc]; exact digestBytes_length _

/-- Equal digests of two canonicalizations are of roots of one structure, where no two different
streams the two hashed have one digest. -/
theorem same_of_digest {T T' : Transcript} {g g' : cert.GraphView} {roots roots' : Slice Std.Usize}
    {ds ds' : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) (h' : T'.Of g' roots' ds')
    (hn : NoCollision T g roots T' g' roots') {i j : ℕ} (hi : i < roots.length)
    (hj : j < roots'.length) (he : ds[i]! = ds'[j]!) :
    SameStructure g (at! roots i) g' (at! roots' j) := by
  have hri : Reached g roots (at! roots i) := root_reached hi
  have hrj : Reached g' roots' (at! roots' j) := root_reached hj
  have hdag := domain_bound domain_dag_length (by norm_num)
  have hroot := domain_bound domain_cyc_doc_root_length (by norm_num)
  have hdoc := domain_bound domain_cyc_doc_length (by norm_num)
  have hdl : (cert.DOMAIN_DAG_V4.val.map (·.val)).length = 16 := by
    rw [List.length_map]; exact domain_dag_length
  have hrl : (cert.DOMAIN_CYC_DOC_ROOT_V4.val.map (·.val)).length = 25 := by
    rw [List.length_map]; exact domain_cyc_doc_root_length
  -- nodes that reach no cycle matched by hash; those that do, by place in one document
  let A : ℕ → ℕ → Prop := fun a b => Reached g roots a ∧ ¬ ReachesCycle g a ∧
    Reached g' roots' b ∧ ¬ ReachesCycle g' b ∧ T.hash a = T'.hash b
  let D : ℕ → ℕ → Prop := fun a b => Reached g roots a ∧ ReachesCycle g a ∧
    Reached g' roots' b ∧ ReachesCycle g' b ∧ T.ord a = T'.ord b
  have hunord : ∀ a b, g.kinds.val[a]! = g'.kinds.val[b]! → (Unordered g a ↔ Unordered g' b) :=
    fun a b hk => by rw [Unordered, Unordered, hk]
  have hA : ∀ a b, A a b → g.kinds.val[a]! = g'.kinds.val[b]! ∧ payloadOf g a = payloadOf g' b ∧
      ∃ s s', s.Perm (kidsOf g a) ∧ s'.Perm (kidsOf g' b) ∧
        (¬ Unordered g a → s = kidsOf g a ∧ s' = kidsOf g' b) ∧ List.Forall₂ A s s' := by
    rintro a b ⟨ha, hac, hb, hbc, hab⟩
    obtain ⟨hk, hp, hc⟩ := node_of_hash h h' hn ha hac hb hbc hab
    refine ⟨hk, hp, _, _, (h.children a ha).1, (h'.children b hb).1, fun hU =>
      ⟨(h.children a ha).2 hU, (h'.children b hb).2 fun hU' => hU ((hunord a b hk).mpr hU')⟩,
      forall₂_of_map_eq hc fun c hcm d hdm hcd => ?_⟩
    have hck := h.kid ha ((h.children a ha).1.subset hcm)
    have hdk := h'.kid hb ((h'.children b hb).1.subset hdm)
    exact ⟨hck.1, hck.2 hac, hdk.1, hdk.2 hbc, digestBytes_injective hcd⟩
  by_cases hci : ReachesCycle g (at! roots i) <;> by_cases hcj : ReachesCycle g' (at! roots' j)
  · -- both reach a cycle: one document, one place
    have h1 := (h.digest i hi).1 hci
    rw [he] at h1
    have hs := hn.stream h1 ((h'.digest j hj).1 hcj) (Or.inr (Or.inr ⟨i, hi, hci, rfl⟩))
      (Or.inr (Or.inr ⟨j, hj, hcj, rfl⟩))
    obtain ⟨hdb, hord⟩ := rootBody_injective (digestBytes_length _) (digestBytes_length _)
      (ord_bound h hri hci) (ord_bound h' hrj hcj) (framed_injective hroot hroot hs).2
    have h2 := h.document _ hri hci
    rw [digestBytes_injective hdb] at h2
    have hs2 := hn.stream h2 (h'.document _ hrj hcj) (Or.inr (Or.inl ⟨_, hri, hci, rfl⟩))
      (Or.inr (Or.inl ⟨_, hrj, hcj, rfl⟩))
    have hdocs : T.document g = T'.document g' := docBody_injective (document_ok h).1
      (document_ok h).2 (document_ok h').1 (document_ok h').2 (framed_injective hdoc hdoc hs2).2
    have hentry : ∀ a b, D a b → T.entry g a = T'.entry g' b := by
      rintro a b ⟨ha, hac, hb, hbc, hab⟩
      have h3 := congrArg (fun l : List DocNode => l[T.ord a]?) hdocs
      simp only [Transcript.document, List.getElem?_map, h.placed a ha hac] at h3
      rw [hab, h'.placed b hb hbc] at h3
      simpa using h3
    refine ⟨fun a b => A a b ∨ D a b, ⟨?_, ?_, ?_, ?_⟩, Or.inr ⟨hri, hci, hrj, hcj, hord⟩⟩
    · rintro a b (hab | hab)
      · exact (hA a b hab).1
      · exact scalar_eq_of_val (congrArg DocNode.kind (hentry a b hab))
    · rintro a b (hab | hab)
      · exact (hA a b hab).2.1
      · exact congrArg DocNode.payload (hentry a b hab)
    · rintro a b (hab | hab)
      · obtain ⟨-, -, s, s', h1, h2, h3, h4⟩ := hA a b hab
        exact ⟨s, s', h1, h2, h3, h4.imp fun _ _ h => Or.inl h⟩
      · have hk := scalar_eq_of_val (congrArg DocNode.kind (hentry a b hab))
        have hc := congrArg DocNode.kids (hentry a b hab)
        obtain ⟨ha, -, hb, -, -⟩ := hab
        refine ⟨_, _, (h.children a ha).1, (h'.children b hb).1, fun hU =>
          ⟨(h.children a ha).2 hU, (h'.children b hb).2 fun hU' => hU ((hunord a b hk).mpr hU')⟩,
          forall₂_of_map_eq hc fun c hcm d hdm hcd => ?_⟩
        have hcr := (h.kid ha ((h.children a ha).1.subset hcm)).1
        have hdr := (h'.kid hb ((h'.children b hb).1.subset hdm)).1
        by_cases hcc : ReachesCycle g c <;> by_cases hdc : ReachesCycle g' d
        · rw [T.kid_back hcc, T'.kid_back hdc] at hcd
          exact Or.inr ⟨hcr, hcc, hdr, hdc, DocKid.back.inj hcd⟩
        · rw [T.kid_back hcc, T'.kid_hash hdc] at hcd; exact absurd hcd (by simp)
        · rw [T.kid_hash hcc, T'.kid_back hdc] at hcd; exact absurd hcd (by simp)
        · rw [T.kid_hash hcc, T'.kid_hash hdc] at hcd
          exact Or.inl ⟨hcr, hcc, hdr, hdc, digestBytes_injective (DocKid.hash.inj hcd)⟩
    · -- one place, one node
      rintro a b a' b' hab hab' hac
      have hD : D a b := hab.resolve_left fun hx => hx.2.1 hac
      constructor
      · rintro rfl
        have hD' : D a b' := hab'.resolve_left fun hx => hx.2.1 hac
        have h3 := h'.placed b hD.2.2.1 hD.2.2.2.1
        rw [← hD.2.2.2.2, hD'.2.2.2.2, h'.placed b' hD'.2.2.1 hD'.2.2.2.1] at h3
        exact (Option.some.inj h3).symm
      · rintro rfl
        have hD' : D a' b := hab'.resolve_left fun hx => hx.2.2.2.1 hD.2.2.2.1
        have h3 := h.placed a hD.1 hac
        rw [hD.2.2.2.2, ← hD'.2.2.2.2, h.placed a' hD'.1 hD'.2.1] at h3
        exact (Option.some.inj h3).symm
  · -- a document's place is no node's body
    have h1 := (h.digest i hi).1 hci
    rw [he, (h'.digest j hj).2 hcj] at h1
    have hs := hn.stream h1 (h'.hash _ hrj hcj) (Or.inr (Or.inr ⟨i, hi, hci, rfl⟩))
      (Or.inl ⟨_, hrj, hcj, rfl⟩)
    have h2 := congrArg List.length (framed_injective hroot hdag hs).1
    rw [hrl, hdl] at h2
    exact absurd h2 (by norm_num)
  · have h1 := (h'.digest j hj).1 hcj
    rw [← he, (h.digest i hi).2 hci] at h1
    have hs := hn.stream (h.hash _ hri hci) h1 (Or.inl ⟨_, hri, hci, rfl⟩)
      (Or.inr (Or.inr ⟨j, hj, hcj, rfl⟩))
    have h2 := congrArg List.length (framed_injective hdag hroot hs).1
    rw [hrl, hdl] at h2
    exact absurd h2 (by norm_num)
  · -- neither does: one hash
    have hab : A (at! roots i) (at! roots' j) :=
      ⟨hri, hci, hrj, hcj, by rw [← (h.digest i hi).2 hci, he, (h'.digest j hj).2 hcj]⟩
    exact ⟨A, ⟨fun a b hab => (hA a b hab).1, fun a b hab => (hA a b hab).2.1,
      fun a b hab => (hA a b hab).2.2, fun a b a' b' hab _ hac => absurd hac hab.2.1⟩, hab⟩

/-! ## One structure, one digest -/

theorem hashKey_own {g g' : cert.GraphView} {k k' : Std.U8} {f f' : ℕ → Std.Array Std.U8 32#usize}
    {c d : ℕ} (h : hashKey g k f c = hashKey g' k' f' d) : f c = f' d := by
  have hown : ∀ (r : ℕ) (p s : Std.Array Std.U8 32#usize) (e : ℕ) (o : Std.Array Std.U8 32#usize),
      (keyWords r p s e o).drop 10 = digestWords o := by
    intro r p s e o
    obtain ⟨p0, p1, p2, p3, hp⟩ := digestWords_eq p
    obtain ⟨s0, s1, s2, s3, hs⟩ := digestWords_eq s
    rw [keyWords, hp, hs]; rfl
  have hk : ∀ (g : cert.GraphView) (k : Std.U8) (f : ℕ → Std.Array Std.U8 32#usize) (c : ℕ),
      (hashKey g k f c).drop 10 = digestWords (f c) := by
    intro g k f c
    unfold hashKey
    split <;> exact hown _ _ _ _ _
  have h1 := congrArg (List.drop 10) h
  rw [hk, hk] at h1
  exact digestWords_injective h1

/-- A pair entry's children are its key and value. -/
theorem kidsOf_pair {g : cert.GraphView} {kind : Std.U8} {c : ℕ} (h : PairEntry g kind c) :
    kidsOf g c = [entryKey g c, entryValue g c] := by
  rw [kidsOf, h.2.2]; rfl

theorem entry_ordered {g : cert.GraphView} {kind : Std.U8} {c : ℕ} (h : PairEntry g kind c) :
    ¬ Unordered g c := by
  rw [Unordered, h.2.1, cert.KIND_MAP_ENTRY, cert.KIND_UNORDERED_SET, cert.KIND_UNORDERED_MAP]
  decide

/-- Of roots that reach no cycle, one structure has one digest. -/
theorem digest_of_same {T T' : Transcript} {g g' : cert.GraphView} {roots roots' : Slice Std.Usize}
    {ds ds' : List (Std.Array Std.U8 32#usize)} (h : T.Of g roots ds) (h' : T'.Of g' roots' ds')
    {i j : ℕ} (hi : i < roots.length) (hj : j < roots'.length)
    (hac : ¬ ReachesCycle g (at! roots i))
    (hs : SameStructure g (at! roots i) g' (at! roots' j)) : ds[i]! = ds'[j]! := by
  obtain ⟨R, M, hr⟩ := hs
  -- a node matched to one that reaches no cycle reaches none
  have hcyc : ∀ n a, T.rank a = n → Reached g roots a → ¬ ReachesCycle g a →
      ∀ b, R a b → ¬ ReachesCycle g' b := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro a hn ha hac b hab hbc
      obtain ⟨d, hd, hdc⟩ := hbc.child
      obtain ⟨s, s', h1, h2, -, h4⟩ := M.children a b hab
      obtain ⟨c, hc, hcd⟩ := forall₂_right h4 d (h2.mem_iff.mpr hd)
      have hck := h1.subset hc
      have hk := h.kid ha hck
      exact ih _ (by rw [← hn]; exact h.rank a ha hac c hck) c rfl hk.1 (hk.2 hac) d hcd hdc
  have hhash : ∀ n a, T.rank a = n → Reached g roots a → ¬ ReachesCycle g a →
      ∀ b, Reached g' roots' b → R a b → T.hash a = T'.hash b := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro a hn ha hac b hb hab
      have hbc := hcyc _ a rfl ha hac b hab
      have hk := M.kind a b hab
      obtain ⟨s, s', h1, h2, h3, h4⟩ := M.children a b hab
      -- matched children have one hash, and what they sort by is one
      have hkid : ∀ c ∈ kidsOf g a, ∀ d ∈ kidsOf g' b, R c d → T.hash c = T'.hash d := by
        intro c hc d hd hcd
        have hck := h.kid ha hc
        exact ih _ (by rw [← hn]; exact h.rank a ha hac c hc) c rfl hck.1 (hck.2 hac) d
          (h'.kid hb hd).1 hcd
      have hkey : ∀ c ∈ kidsOf g a, ∀ d ∈ kidsOf g' b, R c d →
          hashKey g (g.kinds.val[a]!) T.hash c = hashKey g' (g'.kinds.val[b]!) T'.hash d := by
        intro c hc d hd hcd
        have hck := h.kid ha hc
        have hdk := h'.kid hb hd
        obtain ⟨u, u', k1, k2, k3, k4⟩ := M.children c d hcd
        have hdeg : degree g c = degree g' d := by
          rw [← kidsOf_length, ← kidsOf_length, ← k1.length_eq, ← k2.length_eq, k4.length_eq]
        have hiff : PairEntry g (g.kinds.val[a]!) c ↔ PairEntry g' (g'.kinds.val[b]!) d := by
          rw [PairEntry, PairEntry, hk, M.kind c d hcd, hdeg]
        by_cases hpe : PairEntry g (g.kinds.val[a]!) c
        · have hpe' := hiff.mp hpe
          obtain ⟨rfl, rfl⟩ := k3 (entry_ordered hpe)
          have hgrand : ∀ x ∈ kidsOf g c, ∀ y ∈ kidsOf g' d, R x y → T.hash x = T'.hash y := by
            intro x hx y hy hxy
            have hxk := h.kid hck.1 hx
            refine ih _ ?_ x rfl hxk.1 (hxk.2 (hck.2 hac)) y (h'.kid hdk.1 hy).1 hxy
            rw [← hn]
            exact lt_trans (h.rank c hck.1 (hck.2 hac) x hx) (h.rank a ha hac c hc)
          have h5 := map_eq_of_forall₂ k4 hgrand
          rw [kidsOf_pair hpe, kidsOf_pair hpe'] at h5
          simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at h5
          rw [hashKey, hashKey, if_pos' hpe, if_pos' hpe', h5.1, h5.2, hkid c hc d hd hcd]
        · rw [hashKey, hashKey, if_neg' hpe, if_neg' fun hx => hpe (hiff.mpr hx), hkid c hc d hd hcd]
      have hU : Unordered g a ↔ Unordered g' b := by rw [Unordered, Unordered, hk]
      have hmap : (T.children a).map T.hash = (T'.children b).map T'.hash := by
        by_cases hu : Unordered g a
        · -- the two sorts order one multiset of keys
          have h5 : s.map (hashKey g (g.kinds.val[a]!) T.hash) =
              s'.map (hashKey g' (g'.kinds.val[b]!) T'.hash) :=
            map_eq_of_forall₂ h4 fun c hc d hd => hkey c (h1.subset hc) d (h2.subset hd)
          have h6 := sorted_keys_unique lexLt_tie (h.sorted a ha hac hu)
            (h'.sorted b hb hbc (hU.mp hu))
            ((((h.children a ha).1.trans h1.symm).map _).trans
              ((List.Perm.of_eq h5).trans ((h2.trans (h'.children b hb).1.symm).map _)))
          exact map_eq_of_forall₂ (forall₂_of_map_eq (P := fun c d => T.hash c = T'.hash d) h6
            fun c _ d _ hcd => hashKey_own hcd) fun _ _ _ _ hcd => hcd
        · obtain ⟨rfl, rfl⟩ := h3 hu
          rw [(h.children a ha).2 hu, (h'.children b hb).2 fun hx => hu (hU.mpr hx)]
          exact map_eq_of_forall₂ h4 hkid
      have hnode : T.node g a = T'.node g' b := by
        have h5 := congrArg (List.map digestBytes) hmap
        rw [List.map_map, List.map_map] at h5
        rw [Transcript.node, Transcript.node, hk, M.payload a b hab]
        exact congrArg _ h5
      have h7 := h.hash a ha hac
      rw [hnode] at h7
      exact h7.unique (h'.hash b hb hbc)
  have hri : Reached g roots (at! roots i) := root_reached hi
  have hrj : Reached g' roots' (at! roots' j) := root_reached hj
  rw [(h.digest i hi).2 hac, (h'.digest j hj).2 (hcyc _ _ rfl hri hac _ hr)]
  exact hhash _ _ rfl hri hac _ hrj hr

/-! ## The canonicalizer -/

/-- Canonicalizing two graphs' roots, each run is a `Transcript` of streams it hashed; where no two
different streams of the two have one digest, equal digests are of roots of one structure; and of
roots that reach no cycle, one structure has one digest, whatever the hash. -/
theorem canonicalize_graph_many_same (g g' : cert.GraphView) (roots roots' : Slice Std.Usize)
    (hr : 1 ≤ roots.length) (hr' : 1 ≤ roots'.length) :
    cert.canonicalize_graph_many g roots ⦃ r => cert.canonicalize_graph_many g' roots' ⦃ r' =>
      match r, r' with
      | .Ok res, .Ok res' => ∃ T T' : Transcript, T.Of g roots res.digests.val ∧
        T'.Of g' roots' res'.digests.val ∧ ∀ i < roots.length, ∀ j < roots'.length,
          (NoCollision T g roots T' g' roots' →
            res.digests.val[i]! = res'.digests.val[j]! →
            SameStructure g (at! roots i) g' (at! roots' j)) ∧
          (¬ ReachesCycle g (at! roots i) → SameStructure g (at! roots i) g' (at! roots' j) →
            res.digests.val[i]! = res'.digests.val[j]!)
      | _, _ => True ⦄ ⦄ := by
  apply WP.spec_mono (canonicalize_graph_many_spec g roots)
  intro r h
  apply WP.spec_mono (canonicalize_graph_many_spec g' roots')
  intro r' h'
  cases r with
  | Err _ => trivial
  | Ok res =>
    cases r' with
    | Err _ => trivial
    | Ok res' =>
      obtain ⟨T, hT⟩ := (h.2 hr).transcript
      obtain ⟨T', hT'⟩ := (h'.2 hr').transcript
      exact ⟨T, T', hT, hT', fun i hi j hj => ⟨fun hn he => same_of_digest hT hT' hn hi hj he,
        fun hac hs => digest_of_same hT hT' hi hj hac hs⟩⟩

end Rime.Canon
