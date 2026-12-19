import RimeCanon.Funs
import Rime.Canon.Disc

/-!
# An unordered container's children in canonical order (`sorted_unordered_children`)

Each child's sort key is built from its discriminator (when it reaches a cycle) or bottom-up hash
(a map entry's from its key's and value's), the keys sorted by the heapsort, and the children read
back in sorted order: as many as the container has, each one of its children, spending the memo's
budget and one heapsort's comparisons.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

instance : Inhabited cert.EdgeSortKey :=
  ⟨⟨0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64, 0#u64,
    0#u32, 0#u32, 0#u32, 0#u32⟩⟩

/-- The memo returned beside a key's digest or a key. -/
def Memo.ofKey {α : Type} (r : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
    Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize × α) : Memo :=
  ⟨r.1, r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1, r.2.2.2.2.2.2.1⟩

/-- The memo returned beside an unordered container's sorted children. -/
def Memo.ofSorted (r : alloc.vec.Vec Std.U32 × Slice Bool × Slice (Std.Array Std.U8 32#usize) ×
    Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize × Bool) :
    Memo :=
  ⟨r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1, r.2.2.2.2.2.2.1, r.2.2.2.2.2.2.2.1⟩

theorem Room.keep {g : cert.GraphView} {m m' : Memo} {a b c : ℕ} (hr : Room g m a b c)
    (h : Spends g m m' 0 0 0) : Room g m' a b c :=
  ⟨by have := h.bytes; have := hr.1; omega, by have := h.edges; have := hr.2.1; omega,
    by have := h.cmps; have := hr.2.2; omega⟩

/-- A sort key's digest: a node's discriminator when it reaches a cycle, its bottom-up hash
otherwise. -/
theorem disc_or_hash_spec (g : cert.GraphView) (hg : ValidCsr g) (x : Std.Usize)
    (hx : x.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (m : Memo) (cyc : Bool)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc x.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hmo : MemoOk g m) (hroom : Room g m 0 0 0) :
    (if cyc then do
        let (p, sc', cache', dc', dcache', we', enc', cmp') ←
          cert.get_cyclic_discriminator g x node_scc marked dag_hashes m.sc m.cache m.dc m.dcache
            m.we m.enc m.cmp
        ok (sc', cache', dc', dcache', we', enc', cmp', p)
      else do
        let p ← Slice.index_usize dag_hashes x
        ok (m.sc, m.cache, m.dc, m.dcache, m.we, m.enc, m.cmp, p)) ⦃ r =>
      Spends g m (Memo.ofKey r) 0 0 0 ⦄ := by
  split
  · step with get_cyclic_discriminator_spec g hg x hx node_scc marked dag_hashes m hscc hcl hm
      hdag hmo hroom as ⟨p, sc', cache', dc', dcache', we', enc', cmp', hsp, _⟩
    exact hsp
  · step with Slice.index_usize_spec as ⟨p, hp⟩
    exact Spends.refl g m

/-- A node's child count, as the key's `u32`. -/
theorem degree_u32_spec (g : cert.GraphView) (hg : ValidCsr g) (x : Std.Usize)
    (hx : x.val < g.kinds.length) :
    (do
      let a ← Slice.index_usize g.edge_ends x
      let b ← Slice.index_usize g.edge_starts x
      let d ← a - b
      ok (UScalar.cast .U32 d)) ⦃ _ => True ⦄ := by
  have hok := hg.node _ hx
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  step with Slice.index_usize_spec as ⟨a, ha⟩
  step with Slice.index_usize_spec as ⟨b, hb⟩
  have hba : b.val ≤ a.val := by
    rw [ha, hb, at!_eq _ _ (by omega), at!_eq _ _ (by omega)]; exact hok.2.2.1
  step with Usize.sub_spec as ⟨d, hd⟩

/-- A sort key keeps its child. -/
@[step]
theorem from_digests_spec (rank : Std.U32) (primary secondary : Std.Array Std.U8 32#usize)
    (extra : Std.U32) (own : Std.Array Std.U8 32#usize) (pos child : Std.U32) :
    cert.EdgeSortKey.from_digests rank primary secondary extra own pos child ⦃ k =>
      k.child = child ⦄ := by
  unfold cert.EdgeSortKey.from_digests
  step*

@[step]
theorem edge_key_same_structure_spec (a b : cert.EdgeSortKey) :
    cert.edge_key_same_structure a b ⦃ _ => True ⦄ := by
  unfold cert.edge_key_same_structure
  by_cases h1 : a.sort_rank = b.sort_rank
  swap
  · rw [if_neg' h1]; simp only [WP.spec_ok]
  rw [if_pos' h1]
  by_cases h2 : a.p0 = b.p0
  swap
  · rw [if_neg' h2]; simp only [WP.spec_ok]
  rw [if_pos' h2]
  by_cases h3 : a.p1 = b.p1
  swap
  · rw [if_neg' h3]; simp only [WP.spec_ok]
  rw [if_pos' h3]
  by_cases h4 : a.p2 = b.p2
  swap
  · rw [if_neg' h4]; simp only [WP.spec_ok]
  rw [if_pos' h4]
  by_cases h5 : a.p3 = b.p3
  swap
  · rw [if_neg' h5]; simp only [WP.spec_ok]
  rw [if_pos' h5]
  by_cases h6 : a.s0 = b.s0
  swap
  · rw [if_neg' h6]; simp only [WP.spec_ok]
  rw [if_pos' h6]
  by_cases h7 : a.s1 = b.s1
  swap
  · rw [if_neg' h7]; simp only [WP.spec_ok]
  rw [if_pos' h7]
  by_cases h8 : a.s2 = b.s2
  swap
  · rw [if_neg' h8]; simp only [WP.spec_ok]
  rw [if_pos' h8]
  by_cases h9 : a.s3 = b.s3
  swap
  · rw [if_neg' h9]; simp only [WP.spec_ok]
  rw [if_pos' h9]
  by_cases h10 : a.extra_deg = b.extra_deg
  swap
  · rw [if_neg' h10]; simp only [WP.spec_ok]
  rw [if_pos' h10]
  by_cases h11 : a.o0 = b.o0
  swap
  · rw [if_neg' h11]; simp only [WP.spec_ok]
  rw [if_pos' h11]
  by_cases h12 : a.o1 = b.o1
  swap
  · rw [if_neg' h12]; simp only [WP.spec_ok]
  rw [if_pos' h12]
  by_cases h13 : a.o2 = b.o2
  swap
  · rw [if_neg' h13]; simp only [WP.spec_ok]
  rw [if_pos' h13]
  simp only [WP.spec_ok]

/-- The key loop: the keys of the children at `[es, es + ci)` built, the memo grown from `m0`. -/
def KeysBuilt (g : cert.GraphView) (m0 : Memo) (es deg : ℕ) :
    Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
      Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize ×
      alloc.vec.Vec cert.EdgeSortKey × Std.Usize → Prop
  | (sc, cache, dc, dcache, we, enc, cmp, keys, ci) => ci.val ≤ deg ∧ keys.length = ci.val ∧
    (∀ j < ci.val, (keys.val[j]!).child.val = at! g.edges (es + j)) ∧
    Spends g m0 ⟨sc, cache, dc, dcache, we, enc, cmp⟩ 0 0 0

/-- The output loop: the children of the sorted keys before `i` listed. -/
def OutBuilt (keys : alloc.vec.Vec cert.EdgeSortKey) : Bool × alloc.vec.Vec Std.U32 × Std.Usize →
    Prop
  | (_, out, i) => i.val ≤ keys.length ∧ out.length = i.val ∧
    ∀ j < i.val, out.val[j]! = (keys.val[j]!).child

/-- `sorted_unordered_children(g, u, …)` of a node Tarjan reached: its children, as many as it has
and each one of them, from the memo's budget and one heapsort of its keys. -/
@[step]
theorem sorted_unordered_children_spec (g : cert.GraphView) (hg : ValidCsr g) (u : Std.Usize)
    (hu : u.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (m : Memo) (tie : Bool)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc u.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hmo : MemoOk g m) (hroom : Room g m 0 0 (heapCost (degree g u.val))) :
    cert.sorted_unordered_children g u node_scc marked dag_hashes m.sc m.cache m.dc m.dcache m.we
      m.enc m.cmp tie ⦃ r =>
      r.1.length = degree g u.val ∧
      (∀ i < r.1.length, ∃ e, at! g.edge_starts u.val ≤ e ∧ e < at! g.edge_ends u.val ∧
        (r.1.val[i]!).val = at! g.edges e) ∧
      Spends g m (Memo.ofSorted r) 0 0 (heapCost (degree g u.val)) ⦄ := by
  have hok := hg.node _ hu
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  have hNS := hscc
  unfold cert.sorted_unordered_children
  step with Slice.index_usize_spec as ⟨es, hes_⟩
  step with Slice.index_usize_spec as ⟨ee, hee_⟩
  step with Slice.index_usize_spec as ⟨kind, hkind⟩
  have hes : es.val = at! g.edge_starts u.val := by rw [hes_, at!_eq _ _ (by omega)]
  have hee : ee.val = at! g.edge_ends u.val := by rw [hee_, at!_eq _ _ (by omega)]
  have hesee : es.val ≤ ee.val := by rw [hes, hee]; exact hok.2.2.1
  have heel : ee.val ≤ g.edges.length := by rw [hee]; exact hok.2.2.2.1
  have hdeg : ee.val - es.val = degree g u.val := by rw [hes, hee]; rfl
  step with Usize.sub_spec as ⟨d, hd⟩
  unfold cert.sorted_unordered_children_loop0
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
      Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize ×
      alloc.vec.Vec cert.EdgeSortKey × Std.Usize) => degree g u.val - s.2.2.2.2.2.2.2.2.val)
    (KeysBuilt g m es.val (degree g u.val))
    (fun (r : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
      Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize ×
      alloc.vec.Vec cert.EdgeSortKey) => r.2.2.2.2.2.2.2.length = degree g u.val ∧
      (∀ j < degree g u.val, (r.2.2.2.2.2.2.2.val[j]!).child.val = at! g.edges (es.val + j)) ∧
      Spends g m ⟨r.1, r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1, r.2.2.2.2.2.2.1⟩
        0 0 0)
    _ _ ?_ ?_)
  rotate_left
  · -- a key a child
    rintro ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1, keys, ci⟩ ⟨hci, hkl, hkc, hsp⟩
    dsimp only at hci hkl hkc hsp ⊢
    have hmo1 := hsp.ok hmo
    have hroom1 := hroom.keep hsp
    have hroom0 : Room g ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩ 0 0 0 :=
      hroom1.mono (le_refl _) (le_refl _) (Nat.zero_le _)
    unfold cert.sorted_unordered_children_loop0.body
    step with Usize.add_spec as ⟨i, hi⟩
    split
    · rename_i hlt
      have hlt' : es.val + ci.val < ee.val := by scalar_tac
      have hie : i.val < g.edges.length := by omega
      step with Slice.index_usize_spec as ⟨child, hchild⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize child).val = at! g.edges (es.val + ci.val) := by
        rw [cast_u32_usize, hchild, at!_eq _ _ hie, hi]
      have hcn : (UScalar.cast .Usize child).val < g.kinds.length := by
        rw [hcv]; exact hok.2.2.2.2 _ (by omega) (by omega)
      have hcm : at! node_scc (UScalar.cast .Usize child).val < marked.length := by
        rw [hcv]; exact hcl _ hu hm _ (by omega) (by omega)
      have hokc := hg.node _ hcn
      have hcS : (UScalar.cast .Usize child).val < node_scc.length := by omega
      apply WP.spec_bind (Pₘ := fun (r : Slice Bool × Slice (Std.Array Std.U8 32#usize) ×
          Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize ×
          cert.EdgeSortKey) =>
        Spends g ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩ (Memo.ofKey r) 0 0 0 ∧
          r.2.2.2.2.2.2.2.child = child)
      · -- the child's key
        split
        · step with Slice.index_usize_spec as ⟨kc, hkc'⟩
          split
          · step with Slice.index_usize_spec as ⟨i2, hi2⟩
            step with Slice.index_usize_spec as ⟨i3, hi3⟩
            have hi2v : i2.val = at! g.edge_ends (UScalar.cast .Usize child).val := by
              rw [hi2, at!_eq _ _ (by omega)]
            have hi3v : i3.val = at! g.edge_starts (UScalar.cast .Usize child).val := by
              rw [hi3, at!_eq _ _ (by omega)]
            have hi32 : i3.val ≤ i2.val := by rw [hi2v, hi3v]; exact hokc.2.2.1
            step with Usize.sub_spec as ⟨i4, hi4⟩
            split
            · -- a map entry: its key's and value's digests
              rename_i h2
              have h2' : i4.val = 2 := by rw [h2]; rfl
              have hel := hokc.2.2.2.1
              have hk : i3.val < g.edges.length := by omega
              step with Slice.index_usize_spec as ⟨i5, hi5⟩
              step with Usize.add_spec as ⟨i6, hi6⟩
              have hv : i6.val < g.edges.length := by omega
              step with Slice.index_usize_spec as ⟨i7, hi7⟩
              have hkv : (UScalar.cast .Usize i5).val = at! g.edges i3.val := by
                rw [cast_u32_usize, hi5, at!_eq _ _ hk]
              have hvv : (UScalar.cast .Usize i7).val = at! g.edges i6.val := by
                rw [cast_u32_usize, hi7, at!_eq _ _ hv]
              have hkn : (UScalar.cast .Usize i5).val < g.kinds.length := by
                rw [hkv]; exact hokc.2.2.2.2 _ (by omega) (by omega)
              have hvn : (UScalar.cast .Usize i7).val < g.kinds.length := by
                rw [hvv]; exact hokc.2.2.2.2 _ (by omega) (by omega)
              have hkm : at! node_scc (UScalar.cast .Usize i5).val < marked.length := by
                rw [hkv]; exact hcl _ hcn hcm _ (by omega) (by omega)
              have hvm : at! node_scc (UScalar.cast .Usize i7).val < marked.length := by
                rw [hvv]; exact hcl _ hcn hcm _ (by omega) (by omega)
              have hkS : (UScalar.cast .Usize i5).val < node_scc.length := by omega
              have hvS : (UScalar.cast .Usize i7).val < node_scc.length := by omega
              step with Slice.index_usize_spec as ⟨i8, hi8⟩
              have hi8m : (UScalar.cast .Usize i8).val < marked.length := by
                rw [cast_u32_usize, hi8, at!_eq _ _ hkS]; exact hkm
              step with Slice.index_usize_spec as ⟨kcyc, hkcyc⟩
              step with Slice.index_usize_spec as ⟨i10, hi10⟩
              have hi10m : (UScalar.cast .Usize i10).val < marked.length := by
                rw [cast_u32_usize, hi10, at!_eq _ _ hvS]; exact hvm
              step with Slice.index_usize_spec as ⟨vcyc, hvcyc⟩
              apply WP.spec_bind (disc_or_hash_spec g hg _ hkn node_scc marked dag_hashes
                ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩ kcyc hscc hcl hkm hdag hmo1 hroom0)
              rintro ⟨sc2, cache2, dc2, dcache2, we2, enc2, cmp2, primary⟩ hsp2
              have hmo2 := hsp2.ok hmo1
              have hroom2 := hroom0.keep hsp2
              apply WP.spec_bind (disc_or_hash_spec g hg _ hvn node_scc marked dag_hashes
                ⟨sc2, cache2, dc2, dcache2, we2, enc2, cmp2⟩ vcyc hscc hcl hvm hdag hmo2 hroom2)
              rintro ⟨sc3, cache3, dc3, dcache3, we3, enc3, cmp3, secondary⟩ hsp3
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · split
                · exact degree_u32_spec g hg _ hkn
                · split
                  · exact degree_u32_spec g hg _ hvn
                  · simp only [WP.spec_ok]
              intro extra _
              step
              apply WP.spec_bind (Pₘ := fun (_ : Std.Array Std.U8 32#usize) => True)
              · split
                all_goals first
                  | simp only [WP.spec_ok]
                  | exact WP.spec_mono (Slice.index_usize_spec _ _ (by rw [hdag]; exact hcn))
                      (fun _ _ => trivial)
              intro own _
              step with from_digests_spec as ⟨key, hkey⟩
              exact ⟨hsp2.trans hsp3, hkey⟩
            · -- an entry not of two children: its own digest
              step with Slice.index_usize_spec as ⟨i5, hi5⟩
              have hi5m : (UScalar.cast .Usize i5).val < marked.length := by
                rw [cast_u32_usize, hi5, at!_eq _ _ hcS]; exact hcm
              step with Slice.index_usize_spec as ⟨ccyc, hccyc⟩
              apply WP.spec_bind (disc_or_hash_spec g hg _ hcn node_scc marked dag_hashes
                ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩ ccyc hscc hcl hcm hdag hmo1 hroom0)
              rintro ⟨sc2, cache2, dc2, dcache2, we2, enc2, cmp2, primary⟩ hsp2
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True) (by split <;> simp only [WP.spec_ok])
              intro i7 _
              apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
              · split
                · exact WP.spec_bind (Usize.sub_spec hi32) (fun _ _ => by simp only [WP.spec_ok])
                · simp only [WP.spec_ok]
              intro i8 _
              apply WP.spec_bind (Pₘ := fun (_ : Std.Array Std.U8 32#usize) => True)
              · split
                all_goals first
                  | simp only [WP.spec_ok]
                  | exact WP.spec_mono (Slice.index_usize_spec _ _ (by rw [hdag]; exact hcn))
                      (fun _ _ => trivial)
              intro own _
              step with from_digests_spec as ⟨key, hkey⟩
              exact ⟨hsp2, hkey⟩
          · -- a child of an unordered map not an entry: its own digest
            step with Slice.index_usize_spec as ⟨i5, hi5⟩
            have hi5m : (UScalar.cast .Usize i5).val < marked.length := by
              rw [cast_u32_usize, hi5, at!_eq _ _ hcS]; exact hcm
            step with Slice.index_usize_spec as ⟨ccyc, hccyc⟩
            apply WP.spec_bind (disc_or_hash_spec g hg _ hcn node_scc marked dag_hashes
              ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩ ccyc hscc hcl hcm hdag hmo1 hroom0)
            rintro ⟨sc2, cache2, dc2, dcache2, we2, enc2, cmp2, primary⟩ hsp2
            apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True) (by split <;> simp only [WP.spec_ok])
            intro i7 _
            apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
            · split
              · exact degree_u32_spec g hg _ hcn
              · simp only [WP.spec_ok]
            intro i8 _
            apply WP.spec_bind (Pₘ := fun (_ : Std.Array Std.U8 32#usize) => True)
            · split
              all_goals first
                | simp only [WP.spec_ok]
                | exact WP.spec_mono (Slice.index_usize_spec _ _ (by rw [hdag]; exact hcn))
                    (fun _ _ => trivial)
            intro own _
            step with from_digests_spec as ⟨key, hkey⟩
            exact ⟨hsp2, hkey⟩
        · -- a set's child: its own digest
          step with Slice.index_usize_spec as ⟨i5, hi5⟩
          have hi5m : (UScalar.cast .Usize i5).val < marked.length := by
            rw [cast_u32_usize, hi5, at!_eq _ _ hcS]; exact hcm
          step with Slice.index_usize_spec as ⟨ccyc, hccyc⟩
          apply WP.spec_bind (disc_or_hash_spec g hg _ hcn node_scc marked dag_hashes
            ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩ ccyc hscc hcl hcm hdag hmo1 hroom0)
          rintro ⟨sc2, cache2, dc2, dcache2, we2, enc2, cmp2, primary⟩ hsp2
          apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True) (by split <;> simp only [WP.spec_ok])
          intro i7 _
          apply WP.spec_bind (Pₘ := fun (_ : Std.U32) => True)
          · split
            · exact degree_u32_spec g hg _ hcn
            · simp only [WP.spec_ok]
          intro i8 _
          apply WP.spec_bind (Pₘ := fun (_ : Std.Array Std.U8 32#usize) => True)
          · split
            all_goals first
              | simp only [WP.spec_ok]
              | exact WP.spec_mono (Slice.index_usize_spec _ _ (by rw [hdag]; exact hcn))
                  (fun _ _ => trivial)
          intro own _
          step with from_digests_spec as ⟨key, hkey⟩
          exact ⟨hsp2, hkey⟩
      rintro ⟨sc2, cache2, dc2, dcache2, we2, enc2, cmp2, key⟩ ⟨hsp2, hkey⟩
      dsimp only [Memo.ofKey] at hsp2 hkey ⊢
      have hpush : keys.val.length < Usize.max := by
        have h1 : g.edges.val.length ≤ Usize.max := g.edges.property
        have h2 : keys.val.length = ci.val := hkl
        have h3 : ee.val ≤ g.edges.val.length := heel
        omega
      step with alloc.vec.Vec.push_spec as ⟨keys1, hkeys1⟩
      step with Usize.add_spec as ⟨ci1, hci1⟩
      refine ⟨⟨by omega, ?_, fun j hj => ?_, hsp.trans hsp2⟩, by omega⟩
      · simp only [alloc.vec.Vec.length, hkeys1, List.length_append, List.length_singleton]
        simp only [alloc.vec.Vec.length] at hkl
        omega
      · rw [hkeys1]
        by_cases hjc : j < ci.val
        · have hkl' : keys.val.length = ci.val := hkl
          rw [List.getElem!_append_left _ _ _ (by omega)]
          exact hkc j hjc
        · have hkl' : keys.val.length = ci.val := hkl
          have hj' : j = keys.val.length := by omega
          rw [hj', List.getElem!_append_right _ _ _ (le_refl _), Nat.sub_self,
            List.getElem!_cons_zero, hkey, hkl', ← hcv, cast_u32_usize]
    · rename_i hge
      have hci' : ci.val = degree g u.val := by
        have : ee.val ≤ es.val + ci.val := by scalar_tac
        omega
      simp only [WP.spec_ok]
      exact ⟨by omega, fun j hj => hkc j (by omega), hsp⟩
  · exact ⟨Nat.zero_le _, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), Spends.refl g m⟩
  -- the keys sorted, their children listed
  rintro ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1, keys⟩ ⟨hkl, hkc, hsp⟩
  dsimp only at hkl hkc hsp ⊢
  have hroom1 := hroom.keep hsp
  simp only [lift, bind_ok, alloc.vec.Vec.deref_mut]
  have hkl' : keys.slice.length = degree g u.val := hkl
  have hpreC : cmp1.val + heapCost keys.slice.length ≤ Usize.max := by
    rw [hkl']; have := hroom1.2.2; dsimp only at this; omega
  step with heapsort_spec _ edge_key_counts keys.slice cmp1 hpreC as ⟨s1, cmp2, hs1l, hcmp2, hent⟩
  unfold cert.sorted_unordered_children_loop1
  apply WP.spec_bind (loop.spec_decr_nat
    (fun (s : Bool × alloc.vec.Vec Std.U32 × Std.Usize) => degree g u.val - s.2.2.val)
    (OutBuilt ({ slice := s1 } : alloc.vec.Vec cert.EdgeSortKey))
    (fun (r : Bool × alloc.vec.Vec Std.U32) => r.2.length = degree g u.val ∧
      ∀ j < degree g u.val, r.2.val[j]! = (s1.val[j]!).child)
    _ _ ?_ ?_)
  rotate_left
  · rintro ⟨tie1, out, i⟩ ⟨hi, hol, hoc⟩
    dsimp only at hi hol hoc ⊢
    have hsl1 : ({ slice := s1 } : alloc.vec.Vec cert.EdgeSortKey).length = s1.length := rfl
    have hlen1 : (alloc.vec.Vec.len ({ slice := s1 } : alloc.vec.Vec cert.EdgeSortKey)).val =
        s1.length := by rw [alloc.vec.Vec.len_val]; rfl
    unfold cert.sorted_unordered_children_loop1.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < s1.length := by
        have : i.val < (alloc.vec.Vec.len ({ slice := s1 } : alloc.vec.Vec _)).val := hlt
        omega
      have hol' : out.val.length = i.val := hol
      apply WP.spec_bind (Pₘ := fun (_ : Bool) => True)
      · step*
      intro tie2 _
      simp only [alloc.vec.Vec.index_slice_index]
      step with alloc.vec.Vec.index_usize_spec as ⟨esk, hesk⟩
      have hesk' : esk = s1.val[i.val]! := by
        rw [hesk]; exact (getElem!_pos s1.val i.val hlt').symm
      have hpush : out.val.length < Usize.max := by
        have := s1.property; simp only [Slice.length] at hlt'; omega
      step with alloc.vec.Vec.push_spec as ⟨out1, hout⟩
      step with Usize.add_spec as ⟨i2, hi2⟩
      refine ⟨⟨by omega, ?_, fun j hj => ?_⟩, by omega⟩
      · simp only [alloc.vec.Vec.length, hout, List.length_append, List.length_singleton]
        omega
      · rw [hout]
        by_cases hji : j < i.val
        · rw [List.getElem!_append_left _ _ _ (by omega)]
          exact hoc j hji
        · have hj' : j = out.val.length := by omega
          rw [hj', List.getElem!_append_right _ _ _ (le_refl _), Nat.sub_self,
            List.getElem!_cons_zero, hesk', hol']
          rfl
    · rename_i hge
      have hi' : i.val = s1.length := by
        have : ¬ i.val < (alloc.vec.Vec.len ({ slice := s1 } : alloc.vec.Vec _)).val := hge
        omega
      simp only [WP.spec_ok]
      refine ⟨by rw [hol, hi', hs1l, hkl'], fun j hj => hoc j (by rw [hi', hs1l, hkl']; exact hj)⟩
  · exact ⟨Nat.zero_le _, rfl, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
  rintro ⟨tie2, out⟩ ⟨hol, hoc⟩
  dsimp only at hol hoc
  simp only [Std.uncurry_apply_pair, WP.spec_ok]
  refine ⟨hol, fun j hj => ?_, ?_⟩
  · -- each listed child is a sorted key's, so one of the container's
    have hjs : j < s1.length := by rw [hs1l, hkl']; rw [hol] at hj; exact hj
    obtain ⟨k, hk, hjk⟩ := hent j hjs
    have hkd : k < degree g u.val := by rw [← hkl']; exact hk
    refine ⟨es.val + k, by omega, by omega, ?_⟩
    rw [hoc j (by rw [hol] at hj; exact hj)]
    have := hkc k hkd
    simp only [get!] at hjk
    rw [hjk]
    exact this
  · simp only [Memo.ofSorted]
    have h2 : Spends g ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp1⟩
        ⟨sc1, cache1, dc1, dcache1, we1, enc1, cmp2⟩ 0 0 (heapCost (degree g u.val)) :=
      ⟨Grows.refl _, rfl, Grows.refl _, rfl, le_refl _, le_refl _, by
        simp only; rw [hkl'] at hcmp2; omega⟩
    exact (hsp.trans h2).mono (by omega) (by omega) (by omega)

end Rime.Canon
