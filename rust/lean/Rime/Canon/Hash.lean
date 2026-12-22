import RimeCanon.Funs
import Rime.Canon.Sorted

/-!
# Bottom-up hashes of the acyclic nodes (`hash_acyclic`)

A node that reaches no cycle is hashed from its kind, payload and children's hashes (an unordered
container's in canonical order): `41 + payload + 32 · degree` bytes, an edge a child and, for an
unordered container, one heapsort beside the memo's budget. What it hashes is its node body
(`nodeBody`) after `DOMAIN_DAG_V4` (`HashOf`).
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- The bytes a node's bottom-up hash encodes. -/
def hashBytes (g : cert.GraphView) (v : ℕ) : ℕ := 41 + payloadLen g v + 32 * degree g v

theorem domain_dag_length : cert.DOMAIN_DAG_V4.length = 16 := by
  simp [cert.DOMAIN_DAG_V4, Std.Array.to_slice, Slice.length]

/-- `write_child_hashes`' loop: the hashes of the children at `[from, ci)` written. -/
def HashesOf (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (children : Slice Std.U32)
    (w0 : framing.DigestWriter) (we0 : Std.Usize) (lo hi : ℕ) :
    framing.DigestWriter × Std.Usize × Std.Usize → Prop
  | (w, we, ci) => lo ≤ ci.val ∧ ci.val ≤ hi ∧
    w.bytes_written.val = w0.bytes_written.val + 32 * (ci.val - lo) ∧
    we.val = we0.val + (ci.val - lo) ∧
    stream w = stream w0 ++ (fieldsAt (hashAt dag_hashes children) lo (ci.val - lo)).flatten

/-- `write_child_hashes(w, children, from, to, dag_hashes, work_edges)`: each child's hash written
in order, 32 bytes and an edge each. -/
@[step]
theorem write_child_hashes_spec (w : framing.DigestWriter) (children : Slice Std.U32)
    (lo hi : Std.Usize) (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize)
    (hlh : lo.val ≤ hi.val) (hhi : hi.val ≤ children.length)
    (hkids : ∀ ci, lo.val ≤ ci → ci < hi.val → at! children ci < dag_hashes.length)
    (hw : w.bytes_written.val + 32 * (hi.val - lo.val) ≤ U64.max)
    (hwe : we.val + (hi.val - lo.val) ≤ Usize.max) :
    cert.write_child_hashes w children lo hi dag_hashes we ⦃ w' we' =>
      w'.bytes_written.val = w.bytes_written.val + 32 * (hi.val - lo.val) ∧
      we'.val = we.val + (hi.val - lo.val) ∧
      stream w' = stream w ++
        (fieldsAt (hashAt dag_hashes children) lo.val (hi.val - lo.val)).flatten ⦄ := by
  unfold cert.write_child_hashes cert.write_child_hashes_loop
  apply loop.spec_decr_nat
    (fun (s : framing.DigestWriter × Std.Usize × Std.Usize) => hi.val - s.2.2.val)
    (HashesOf dag_hashes children w we lo.val hi.val)
  · rintro ⟨w1, we1, ci⟩ ⟨hlo, hci, hw1, hwe1, hst1⟩
    dsimp only at hlo hci hw1 hwe1 hst1 ⊢
    unfold cert.write_child_hashes_loop.body
    split
    · rename_i hlt
      have hlt' : ci.val < hi.val := by scalar_tac
      step with Usize.add_spec as ⟨we2, hwe2⟩
      step with Slice.index_usize_spec as ⟨c, hc⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize c).val = at! children ci.val := by
        rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
      have hcd : (UScalar.cast .Usize c).val < dag_hashes.length := by
        rw [hcv]; exact hkids _ hlo hlt'
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hpw : w1.bytes_written.val + 32 ≤ U64.max := by
        have : 32 * (ci.val - lo.val) + 32 ≤ 32 * (hi.val - lo.val) := by omega
        omega
      step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
      step with Usize.add_spec as ⟨ci1, hci1⟩
      have hlast : a.val.map (·.val) = hashAt dag_hashes children (lo.val + (ci.val - lo.val)) := by
        rw [show lo.val + (ci.val - lo.val) = ci.val by omega, hashAt, ← hcv, ha,
          get!_eq _ _ hcd]
        rfl
      refine ⟨⟨by omega, by omega, by rw [hw2n, hw1, hci1]; omega, by omega, ?_⟩, by omega⟩
      rw [hw2, hst1, show ci1.val - lo.val = (ci.val - lo.val) + 1 by omega, fieldsAt_succ, hlast,
        List.append_assoc]
    · rename_i hge
      have : ci.val = hi.val := by scalar_tac
      simp only [WP.spec_ok]
      show w1.bytes_written.val = _ ∧ we1.val = _ ∧ stream w1 = _
      rw [hw1, hwe1, hst1, this]
      exact ⟨rfl, rfl, rfl⟩
  · exact ⟨le_refl _, hlh, by simp, by simp, by simp [fieldsAt]⟩

/-- `h` is node `u`'s bottom-up hash over its children's hashes `dag_hashes`: the digest, after
`DOMAIN_DAG_V4`, of its node body (`nodeBody`) — its kind, payload and its children's hashes `s`, in
edge order, an unordered container's in some order: that of what they sort by (`hashKey`) where
all are settled. -/
def HashOf (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (u : ℕ) (h : Std.Array Std.U8 32#usize) :
    Prop :=
  ∃ s : List ℕ, s.Perm (kidsOf g u) ∧ (¬ Unordered g u → s = kidsOf g u) ∧
    (Unordered g u → (∀ c ∈ kidsOf g u, Settled g (g.kinds.val[u]!) node_scc marked c) →
      (s.map (hashKey g (g.kinds.val[u]!) (get! dag_hashes))).Pairwise
        fun a b => lexLt b a = false) ∧
    DigestOf h cert.DOMAIN_DAG_V4 (nodeBody (g.kinds.val[u]!).val (payloadOf g u)
      (s.map fun c => digestBytes (get! dag_hashes c)))

/-- A pair entry's key and value are its children. -/
theorem pair_kids {g : cert.GraphView} {kind : Std.U8} {c : ℕ} (h : PairEntry g kind c) :
    entryKey g c ∈ kidsOf g c ∧ entryValue g c ∈ kidsOf g c := by
  have h2 := h.2.2
  unfold degree at h2
  exact ⟨mem_kidsOf.mpr ⟨_, le_refl _, by omega, rfl⟩, mem_kidsOf.mpr ⟨_, by omega, by omega, rfl⟩⟩

/-- A node's hash reads its children's hashes and its pair entries' keys' and values'. -/
theorem HashOf.congr {g : cert.GraphView} {node_scc : Slice Std.U32} {marked : Slice Bool}
    {dag dag' : Slice (Std.Array Std.U8 32#usize)} {u : ℕ} {h : Std.Array Std.U8 32#usize}
    (hk : ∀ c ∈ kidsOf g u, get! dag' c = get! dag c ∧
      ∀ d ∈ kidsOf g c, get! dag' d = get! dag d)
    (hh : HashOf g node_scc marked dag u h) : HashOf g node_scc marked dag' u h := by
  obtain ⟨s, hp, ho, hs, hd⟩ := hh
  have h1 : s.map (hashKey g (g.kinds.val[u]!) (get! dag')) =
      s.map (hashKey g (g.kinds.val[u]!) (get! dag)) := List.map_congr_left fun c hc => by
    have h := hk c (hp.subset hc)
    unfold hashKey
    split
    · rename_i hpe
      have hkv := pair_kids hpe
      rw [h.1, h.2 _ hkv.1, h.2 _ hkv.2]
    · rw [h.1]
  have h2 : (s.map fun c => digestBytes (get! dag' c)) = s.map fun c => digestBytes (get! dag c) :=
    List.map_congr_left fun c hc => by rw [(hk c (hp.subset hc)).1]
  exact ⟨s, hp, ho, fun hU hset => by rw [h1]; exact hs hU hset, by rw [h2]; exact hd⟩

/-- The memo returned beside the bottom-up hashes. -/
def Memo.ofHash (r : Slice (Std.Array Std.U8 32#usize) × Slice Bool ×
    Slice (Std.Array Std.U8 32#usize) × Slice Bool × Slice (Std.Array Std.U8 32#usize) ×
    Std.Usize × Std.U64 × Std.Usize × Bool) : Memo :=
  ⟨r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1, r.2.2.2.2.2.2.1, r.2.2.2.2.2.2.2.1⟩

/-- `hash_acyclic(g, u, …)` of a node Tarjan reached: its hash set (`HashOf` its children's), the
others kept, spending its bytes, edges and one heapsort beside the memo's budget. -/
@[step]
theorem hash_acyclic_spec (g : cert.GraphView) (hg : ValidCsr g) (u : Std.Usize)
    (hu : u.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (m : Memo) (tie : Bool)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc u.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hmo : MemoOk g m)
    (hroom : Room g m (hashBytes g u.val) (degree g u.val) (heapCost (degree g u.val))) :
    cert.hash_acyclic g u node_scc marked dag_hashes m.sc m.cache m.dc m.dcache m.we m.enc m.cmp
      tie ⦃ r =>
      r.1.length = g.kinds.length ∧ (∀ v, v ≠ u.val → get! r.1 v = get! dag_hashes v) ∧
      Spends g m (Memo.ofHash r) (hashBytes g u.val) (degree g u.val)
        (heapCost (degree g u.val)) ∧
      HashOf g node_scc marked dag_hashes u.val (get! r.1 u.val) ⦄ := by
  have hok := hg.node _ hu
  have hPS := hg.payload_starts
  have hPE := hg.payload_ends
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  have hdl := domain_dag_length
  have hB := hroom.1
  simp only [memoBytes] at hB
  have hhb : hashBytes g u.val = 41 + payloadLen g u.val + 32 * degree g u.val := rfl
  unfold cert.hash_acyclic
  step with new_spec as ⟨w, hw, hwn⟩
  rw [hdl] at hwn
  step with Slice.index_usize_spec as ⟨kind, hkind⟩
  have hkv : kind = g.kinds.val[u.val]! := by rw [hkind, getElem!_pos g.kinds.val u.val (by omega)]
  step with write_u8_spec as ⟨w1, hw1, hw1n⟩
  step with Slice.index_usize_spec as ⟨ps, hps_⟩
  step with Slice.index_usize_spec as ⟨pe, hpe_⟩
  have hps : ps.val = at! g.payload_starts u.val := by rw [hps_, at!_eq _ _ (by omega)]
  have hpe : pe.val = at! g.payload_ends u.val := by rw [hpe_, at!_eq _ _ (by omega)]
  have hpl : pe.val - ps.val = payloadLen g u.val := by rw [hps, hpe]; rfl
  have hpspe : ps.val ≤ pe.val := by rw [hps, hpe]; exact hok.1
  have hpeb : pe.val ≤ g.payloads.length := by rw [hpe]; exact hok.2.1
  have hpre2 : w1.bytes_written.val + 8 + (pe.val - ps.val) ≤ U64.max := by
    rw [hpl, hw1n, hwn]; omega
  step with write_range_spec as ⟨w2, hw2, hw2n⟩
  step with Slice.index_usize_spec as ⟨es, hes_⟩
  step with Slice.index_usize_spec as ⟨ee, hee_⟩
  have hes : es.val = at! g.edge_starts u.val := by rw [hes_, at!_eq _ _ (by omega)]
  have hee : ee.val = at! g.edge_ends u.val := by rw [hee_, at!_eq _ _ (by omega)]
  have hesee : es.val ≤ ee.val := by rw [hes, hee]; exact hok.2.2.1
  have heel : ee.val ≤ g.edges.length := by rw [hee]; exact hok.2.2.2.1
  have hdeg : ee.val - es.val = degree g u.val := by rw [hes, hee]; rfl
  step with Usize.sub_spec as ⟨d, hd⟩
  simp only [lift, bind_ok]
  have hd64 := cast_usize_u64 d
  have hpre3 : w2.bytes_written.val + 8 ≤ U64.max := by rw [hw2n, hpl, hw1n, hwn]; omega
  step with write_u64_spec as ⟨w3, hw3, hw3n⟩
  have hw3v : w3.bytes_written.val = 41 + payloadLen g u.val := by
    rw [hw3n, hw2n, hpl, hw1n, hwn]; omega
  -- the node's own fields, the body's head
  have hw3s : stream w3 = lenPrefixed (cert.DOMAIN_DAG_V4.val.map (·.val)) ++
      ((g.kinds.val[u.val]!).val ::
        (lenPrefixed (payloadOf g u.val) ++ le 8 (degree g u.val))) := by
    rw [hw3, hw2, hw1, hw, hd64, hd, hdeg, ← hkv, show (g.payloads.val.slice ps.val pe.val).map
      (·.val) = payloadOf g u.val by rw [hps, hpe]; rfl]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
  step with is_unordered_kind_spec as ⟨b, hb⟩
  split
  · -- an unordered container: its children's hashes in canonical order
    rename_i hbt
    have hun : Unordered g u.val := by rw [Unordered, ← hkv]; exact hb.mp hbt
    have hroom' : Room g m 0 0 (heapCost (degree g u.val)) := hroom.mono (Nat.zero_le _)
      (Nat.zero_le _) (le_refl _)
    step with sorted_unordered_children_spec g hg u hu node_scc marked dag_hashes m tie hscc hcl hm
      hdag hmo hroom'
      as ⟨sorted, sc1, cache1, dc1, dcache1, we1, enc1, cmp1, tie1, hsl, hperm, hbyhash, hsp⟩
    have hskids := kids_of_perm hperm
    have hsl' : (alloc.vec.Vec.deref sorted).length = degree g u.val := by
      rw [deref_length]; exact hsl
    have hkids : ∀ ci, (0#usize : Std.Usize).val ≤ ci →
        ci < (alloc.vec.Vec.len sorted).val → at! (alloc.vec.Vec.deref sorted) ci <
          dag_hashes.length := by
      intro ci _ hci
      simp only [alloc.vec.Vec.len_val] at hci
      obtain ⟨e, h1, h2, h3⟩ := hskids ci hci
      simp only [at!, deref_val]
      rw [h3, hdag]
      exact hok.2.2.2.2 e h1 h2
    have hlenv : (alloc.vec.Vec.len sorted).val = degree g u.val := by
      simp only [alloc.vec.Vec.len_val]; exact hsl
    have hpre4 : w3.bytes_written.val + 32 * ((alloc.vec.Vec.len sorted).val - 0) ≤ U64.max := by
      rw [hlenv, hw3v]; omega
    have hpre5 : we1.val + ((alloc.vec.Vec.len sorted).val - 0) ≤ Usize.max := by
      have h1 := hsp.edges; have h2 := hroom.2.1
      simp only [Memo.ofSorted] at h1
      rw [hlenv]; omega
    step with write_child_hashes_spec w3 (alloc.vec.Vec.deref sorted) 0#usize
      (alloc.vec.Vec.len sorted) dag_hashes we1 (by simp) (by rw [hlenv, ← hsl']) hkids
      (by simpa using hpre4) (by simpa using hpre5) as ⟨w4, we2, hw4n, hwe2, hw4⟩
    step with finalize_spec as ⟨hash, bytes, hhash, hbytes⟩
    step with Slice.update_spec as ⟨dag1, hdag1⟩
    have hpre6 : enc1.val + bytes.val ≤ U64.max := by
      have := hsp.bytes
      simp only [Memo.ofSorted, memoBytes] at this
      rw [hbytes, hw4n, hlenv, hw3v]; omega
    step with U64.add_spec as ⟨enc2, henc2⟩
    refine ⟨by rw [hdag1]; simpa using hdag,
      fun v hv => (by rw [hdag1, get!_set _ _ _ _ (by omega)]; simp [hv]), ?_, ?_⟩
    · have h2 := hsp
      simp only [Memo.ofSorted] at h2
      have hw4v : w4.bytes_written.val = 41 + payloadLen g u.val + 32 * degree g u.val := by
        rw [hw4n, hlenv, hw3v]; omega
      have hwe2v : we2.val = we1.val + degree g u.val := by rw [hwe2, hlenv]; omega
      show Spends g m ⟨sc1, cache1, dc1, dcache1, we2, enc2, cmp1⟩ _ _ _
      exact ⟨h2.sc, h2.cache, h2.dc, h2.dcache,
        by have hb := h2.bytes; simp only [memoBytes] at hb ⊢
           rw [henc2, hbytes, hw4v, hhb]; omega,
        by have he := h2.edges; dsimp only at he ⊢; rw [hwe2v]; omega,
        h2.cmps⟩
    · have hget : get! dag1 u.val = hash := by
        rw [hdag1, get!_set _ _ _ _ (by omega)]; simp
      simp only [Nat.sub_zero, hlenv] at hw4
      rw [hget]
      have hfields : fieldsAt (hashAt dag_hashes (alloc.vec.Vec.deref sorted)) 0 (degree g u.val) =
          (sorted.val.map (·.val)).map fun c => digestBytes (get! dag_hashes c) := by
        rw [← hsl', fieldsAt]
        exact (map_range_at! (alloc.vec.Vec.deref sorted)
          fun c => digestBytes (get! dag_hashes c)).trans (by rw [deref_val])
      refine ⟨sorted.val.map (·.val), hperm, fun hnu => absurd hun hnu, fun _ => hbyhash, w4, hhash,
        ?_⟩
      rw [← hfields, hw4, hw3s]
      simp only [framed, nodeBody, fieldsAt_length, List.append_assoc, List.cons_append]
  · -- an ordered node: its children's hashes in edge order
    rename_i hbf
    have hnu : ¬ Unordered g u.val := by rw [Unordered, ← hkv]; exact fun h => hbf (hb.mpr h)
    have hkids : ∀ ci, es.val ≤ ci → ci < ee.val → at! g.edges ci < dag_hashes.length :=
      fun ci h1 h2 => by
        rw [hdag]; exact hok.2.2.2.2 ci (by rw [← hes]; exact h1) (by rw [← hee]; exact h2)
    have hpre4 : w3.bytes_written.val + 32 * (ee.val - es.val) ≤ U64.max := by
      rw [hdeg, hw3v]; omega
    have hpre5 : m.we.val + (ee.val - es.val) ≤ Usize.max := by
      have := hroom.2.1; rw [hdeg]; omega
    step with write_child_hashes_spec w3 g.edges es ee dag_hashes m.we hesee heel hkids hpre4 hpre5
      as ⟨w4, we2, hw4n, hwe2, hw4⟩
    step with finalize_spec as ⟨hash, bytes, hhash, hbytes⟩
    step with Slice.update_spec as ⟨dag1, hdag1⟩
    have hpre6 : m.enc.val + bytes.val ≤ U64.max := by rw [hbytes, hw4n, hdeg, hw3v]; omega
    step with U64.add_spec as ⟨enc2, henc2⟩
    refine ⟨by rw [hdag1]; simpa using hdag,
      fun v hv => (by rw [hdag1, get!_set _ _ _ _ (by omega)]; simp [hv]), ?_, ?_⟩
    · have hw4v : w4.bytes_written.val = 41 + payloadLen g u.val + 32 * degree g u.val := by
        rw [hw4n, hdeg, hw3v]
      have hwe2v : we2.val = m.we.val + degree g u.val := by rw [hwe2, hdeg]
      show Spends g m ⟨m.sc, m.cache, m.dc, m.dcache, we2, enc2, m.cmp⟩ _ _ _
      exact ⟨Grows.refl _, rfl, Grows.refl _, rfl,
        by simp only [memoBytes]; rw [henc2, hbytes, hw4v, hhb]; omega,
        by dsimp only; rw [hwe2v]; omega,
        by dsimp only; omega⟩
    · have hget : get! dag1 u.val = hash := by
        rw [hdag1, get!_set _ _ _ _ (by omega)]; simp
      rw [hget]
      rw [hdeg, hes] at hw4
      have hfields : fieldsAt (hashAt dag_hashes g.edges) (at! g.edge_starts u.val) (degree g u.val) =
          (kidsOf g u.val).map fun c => digestBytes (get! dag_hashes c) := by
        rw [fieldsAt, kidsOf, List.map_map]; rfl
      refine ⟨kidsOf g u.val, List.Perm.refl _, fun _ => rfl, fun hun => absurd hun hnu, w4, hhash, ?_⟩
      rw [← hfields, hw4, hw3s]
      simp only [framed, nodeBody, fieldsAt_length, List.append_assoc, List.cons_append]

end Rime.Canon
