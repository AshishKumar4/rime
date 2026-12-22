import RimeCanon.Funs
import Rime.Canon.Tags

/-!
# The memo budget and discriminators (`rime_canon::cert::get_cyclic_discriminator`)

The memo state (`Memo`: the shallow tags and discriminators computed, the edges walked, the bytes
encoded and the comparisons made) moves forward a step at a time. A step `Spends` from the budget
the memo flags not yet set still hold, and at most `a` bytes, `b` edges and `c` comparisons beside;
a memo has `Room` for what may still be spent when each counter plus it stays within its type.
A discriminator spends only its own budget: `45 + payload + 127 · degree` bytes (its writer, and a
map entry's tag per child), `3 · degree` edges and a heapsort's comparisons.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- The bytes a discriminator encodes, beside its children's shallow tags, at most. -/
def discBytes (g : cert.GraphView) (v : ℕ) : ℕ := 45 + payloadLen g v + 127 * degree g v

/-- The edges a discriminator walks, at most. -/
def discEdges (g : cert.GraphView) (v : ℕ) : ℕ := 3 * degree g v

/-- The comparisons a discriminator's sort makes, at most. -/
def discCmps (g : cert.GraphView) (v : ℕ) : ℕ := heapCost (degree g v)

/-- The canonicalization's memo: shallow tags and discriminators computed, and its counters. -/
structure Memo where
  sc : Slice Bool
  cache : Slice (Std.Array Std.U8 32#usize)
  dc : Slice Bool
  dcache : Slice (Std.Array Std.U8 32#usize)
  we : Std.Usize
  enc : Std.U64
  cmp : Std.Usize

/-- The bytes the shallow tags and discriminators not yet computed may still encode. -/
def memoBytes (g : cert.GraphView) (m : Memo) : ℕ :=
  unspent m.sc (shallowCost g) g.kinds.length + unspent m.dc (discBytes g) g.kinds.length

/-- The memo's buffers, one entry a node. -/
def MemoOk (g : cert.GraphView) (m : Memo) : Prop :=
  m.sc.length = g.kinds.length ∧ m.cache.length = g.kinds.length ∧
  m.dc.length = g.kinds.length ∧ m.dcache.length = g.kinds.length

/-- Room for `a` bytes, `b` edges and `c` comparisons beside what the memo may still spend. -/
def Room (g : cert.GraphView) (m : Memo) (a b c : ℕ) : Prop :=
  m.enc.val + memoBytes g m + a ≤ U64.max ∧
  m.we.val + unspent m.dc (discEdges g) g.kinds.length + b ≤ Usize.max ∧
  m.cmp.val + unspent m.dc (discCmps g) g.kinds.length + c ≤ Usize.max

/-- From memo `m` to `m'`: the memo grown, at most `a` bytes, `b` edges and `c` comparisons spent
beside its budget. -/
structure Spends (g : cert.GraphView) (m m' : Memo) (a b c : ℕ) : Prop where
  sc : Grows m.sc m'.sc
  cache : m'.cache.length = m.cache.length
  dc : Grows m.dc m'.dc
  dcache : m'.dcache.length = m.dcache.length
  bytes : m'.enc.val + memoBytes g m' ≤ m.enc.val + memoBytes g m + a
  edges : m'.we.val + unspent m'.dc (discEdges g) g.kinds.length ≤
    m.we.val + unspent m.dc (discEdges g) g.kinds.length + b
  cmps : m'.cmp.val + unspent m'.dc (discCmps g) g.kinds.length ≤
    m.cmp.val + unspent m.dc (discCmps g) g.kinds.length + c

theorem Spends.refl (g : cert.GraphView) (m : Memo) : Spends g m m 0 0 0 :=
  ⟨Grows.refl _, rfl, Grows.refl _, rfl, le_refl _, le_refl _, le_refl _⟩

theorem Spends.trans {g : cert.GraphView} {m m' m'' : Memo} {a b c a' b' c' : ℕ}
    (h1 : Spends g m m' a b c) (h2 : Spends g m' m'' a' b' c') :
    Spends g m m'' (a + a') (b + b') (c + c') :=
  ⟨h1.sc.trans h2.sc, h2.cache.trans h1.cache, h1.dc.trans h2.dc, h2.dcache.trans h1.dcache,
    by have := h1.bytes; have := h2.bytes; omega, by have := h1.edges; have := h2.edges; omega,
    by have := h1.cmps; have := h2.cmps; omega⟩

theorem Spends.mono {g : cert.GraphView} {m m' : Memo} {a b c a' b' c' : ℕ}
    (h : Spends g m m' a b c) (ha : a ≤ a') (hb : b ≤ b') (hc : c ≤ c') : Spends g m m' a' b' c' :=
  ⟨h.sc, h.cache, h.dc, h.dcache, by have := h.bytes; omega, by have := h.edges; omega,
    by have := h.cmps; omega⟩

theorem Spends.ok {g : cert.GraphView} {m m' : Memo} {a b c : ℕ} (h : Spends g m m' a b c)
    (hm : MemoOk g m) : MemoOk g m' :=
  ⟨by rw [h.sc.1, hm.1], by rw [h.cache, hm.2.1], by rw [h.dc.1, hm.2.2.1],
    by rw [h.dcache, hm.2.2.2]⟩

/-- What is left of the room after a step. -/
theorem Room.after {g : cert.GraphView} {m m' : Memo} {a b c a' b' c' : ℕ}
    (hr : Room g m (a + a') (b + b') (c + c')) (h : Spends g m m' a b c) : Room g m' a' b' c' :=
  ⟨by have := h.bytes; have := hr.1; omega, by have := h.edges; have := hr.2.1; omega,
    by have := h.cmps; have := hr.2.2; omega⟩

theorem Room.mono {g : cert.GraphView} {m : Memo} {a b c a' b' c' : ℕ} (hr : Room g m a b c)
    (ha : a' ≤ a) (hb : b' ≤ b) (hc : c' ≤ c) : Room g m a' b' c' :=
  ⟨by have := hr.1; omega, by have := hr.2.1; omega, by have := hr.2.2; omega⟩

theorem domain_shallow_length : cert.DOMAIN_SHALLOW_V4.length = 20 := by
  simp [cert.DOMAIN_SHALLOW_V4, Std.Array.to_slice, Slice.length]

/-- The memo a discriminator returns beside its hash. -/
def Memo.ofDisc (r : Std.Array Std.U8 32#usize × Slice Bool × Slice (Std.Array Std.U8 32#usize) ×
    Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 × Std.Usize) : Memo :=
  ⟨r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2.1, r.2.2.2.2.2.2.1, r.2.2.2.2.2.2.2⟩

/-- Node `u` is an unordered container: an unordered set or map. -/
def Unordered (g : cert.GraphView) (u : ℕ) : Prop :=
  g.kinds.val[u]! = cert.KIND_UNORDERED_SET ∨ g.kinds.val[u]! = cert.KIND_UNORDERED_MAP

instance (g : cert.GraphView) (u : ℕ) : Decidable (Unordered g u) := by
  unfold Unordered; infer_instance

/-- `h` is node `u`'s discriminator over the shallow memo `(sc, cache)`: the digest, after
`DOMAIN_SHALLOW_V4`, of its node body (`nodeBody`) — its kind, payload and its children's tags: an
unordered container's (`UnorderedTag`, each a child's) in the order its sort returns, any other
node's memoized tags in edge order. -/
def DiscOf (g : cert.GraphView) (u : ℕ) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (h : Std.Array Std.U8 32#usize) : Prop :=
  ∃ kids : List (List ℕ), kids.length = degree g u ∧
    (Unordered g u → ∀ t ∈ kids, ∃ e a, at! g.edge_starts u ≤ e ∧ e < at! g.edge_ends u ∧
      t = digestBytes a ∧ UnorderedTag g (g.kinds.val[u]!) (at! g.edges e) sc cache a) ∧
    (¬ Unordered g u → kids = fieldsAt (tagAt g cache) (at! g.edge_starts u) (degree g u) ∧
      ∀ e, at! g.edge_starts u ≤ e → e < at! g.edge_ends u → get! sc (at! g.edges e) = true) ∧
    DigestOf h cert.DOMAIN_SHALLOW_V4 (nodeBody (g.kinds.val[u]!).val (payloadOf g u) kids)

/-- `get_cyclic_discriminator(g, u, …)` of a node Tarjan reached: computed once, from its own
budget. Memoized, it is the memo's entry and the memo is unchanged; otherwise it is `u`'s
discriminator (`DiscOf`), which the memo then keeps. -/
@[step]
theorem get_cyclic_discriminator_spec (g : cert.GraphView) (hg : ValidCsr g) (u : Std.Usize)
    (hu : u.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (m : Memo)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc u.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hmo : MemoOk g m) (hroom : Room g m 0 0 0) :
    cert.get_cyclic_discriminator g u node_scc marked dag_hashes m.sc m.cache m.dc m.dcache m.we
      m.enc m.cmp ⦃ r => Spends g m (Memo.ofDisc r) 0 0 0 ∧
        r.1 = get! (Memo.ofDisc r).dcache u.val ∧
        (get! m.dc u.val = true → Memo.ofDisc r = m) ∧
        (get! m.dc u.val = false → (Memo.ofDisc r).dc = m.dc.set u true ∧
          (Memo.ofDisc r).dcache = m.dcache.set u r.1 ∧
          DiscOf g u.val (Memo.ofDisc r).sc (Memo.ofDisc r).cache r.1) ⦄ := by
  obtain ⟨sc, cache, dc, dcache, we, enc, cmp⟩ := m
  obtain ⟨hsc, hcache, hdc, hdcache⟩ := hmo
  obtain ⟨hB, hW, hC⟩ := hroom
  dsimp only at hsc hcache hdc hdcache hB hW hC ⊢
  simp only [memoBytes] at hB
  have hok := hg.node _ hu
  have hPS := hg.payload_starts
  have hPE := hg.payload_ends
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  unfold cert.get_cyclic_discriminator
  step with Slice.index_usize_spec as ⟨b, hb_⟩
  have hb : b = get! dc u.val := by rw [hb_, get!_eq _ _ (by omega)]
  split
  · rename_i hbt
    step with Slice.index_usize_spec as ⟨h, hh⟩
    refine ⟨Spends.refl g _, by rw [hh, get!_eq _ _ (by omega)]; rfl, fun _ => rfl, fun hf => ?_⟩
    rw [← hb, hbt] at hf
    cases hf
  rename_i hbf
  have hbf' : get! dc u.val = false := by rw [← hb]; simpa using hbf
  have hcB := cost_le_unspent (cost := discBytes g) hu hbf'
  have hcW := cost_le_unspent (cost := discEdges g) hu hbf'
  have hcC := cost_le_unspent (cost := discCmps g) hu hbf'
  have hmB := unspent_mark (cost := discBytes g) hu (by omega) hbf'
  have hmW := unspent_mark (cost := discEdges g) hu (by omega) hbf'
  have hmC := unspent_mark (cost := discCmps g) hu (by omega) hbf'
  have hdB : discBytes g u.val = 45 + payloadLen g u.val + 127 * degree g u.val := rfl
  have hdW : discEdges g u.val = 3 * degree g u.val := rfl
  have hdC : discCmps g u.val = heapCost (degree g u.val) := rfl
  have hdl := domain_shallow_length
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
  step with Usize.sub_spec as ⟨d, hd⟩
  simp only [lift, bind_ok]
  have hdeg : ee.val - es.val = degree g u.val := by rw [hes, hee]; rfl
  have hd64 := cast_usize_u64 d
  have hpre3 : w2.bytes_written.val + 8 ≤ U64.max := by rw [hw2n, hpl, hw1n, hwn]; omega
  step with write_u64_spec as ⟨w3, hw3, hw3n⟩
  have hw3v : w3.bytes_written.val = 45 + payloadLen g u.val := by
    rw [hw3n, hw2n, hpl, hw1n, hwn]; omega
  -- the node's own fields, the body's head
  have hw3s : stream w3 = lenPrefixed (cert.DOMAIN_SHALLOW_V4.val.map (·.val)) ++
      ((g.kinds.val[u.val]!).val ::
        (lenPrefixed (payloadOf g u.val) ++ le 8 (degree g u.val))) := by
    rw [hw3, hw2, hw1, hw, hd64, hd, hdeg, ← hkv, show (g.payloads.val.slice ps.val pe.val).map
      (·.val) = payloadOf g u.val by rw [hps, hpe]; rfl]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
  have hkids : ChildrenIn g node_scc marked.length es.val ee.val :=
    ⟨by rw [hee]; exact hok.2.2.2.1, fun e h1 h2 =>
      ⟨hok.2.2.2.2 e (by rw [← hes]; exact h1) (by rw [← hee]; exact h2),
        hcl _ hu hm e (by rw [← hes]; exact h1) (by rw [← hee]; exact h2)⟩⟩
  have hdcl : (dc.set u true).length = g.kinds.length := by simp [hdc]
  have hgdc : Grows dc (dc.set u true) := ⟨by simp, fun v hv => by
    rw [get!_set _ _ _ _ (by omega)]; split <;> simp_all⟩
  step with is_unordered_kind_spec as ⟨b1, hb1⟩
  split
  · -- an unordered container: its children's tags sorted
    rename_i hb1t
    have hun : Unordered g u.val := by rw [Unordered, ← hkv]; exact hb1.mp hb1t
    have hpreW : we.val + 3 * (ee.val - es.val) ≤ Usize.max := by omega
    have hpreE : enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (ee.val - es.val) ≤
        U64.max := by omega
    step with unordered_child_tags_spec g hg kind es ee node_scc marked dag_hashes sc cache we enc
      hesee hkids hscc hcl hdag hsc hcache hpreW hpreE
      as ⟨tags, sc1, cache1, we1, enc1, htl, hext1, hwe1, henc1, htags⟩
    simp only [alloc.vec.Vec.deref_mut]
    have htl' : tags.slice.length = degree g u.val := by
      simp only [alloc.vec.Vec.length, alloc.vec.Vec.val] at htl; rw [← hdeg]; exact htl
    have hpreC : cmp.val + heapCost tags.slice.length ≤ Usize.max := by rw [htl']; omega
    step with heapsort_spec _ digestLt digest_compares digestLt_order tags.slice cmp hpreC
      as ⟨s1, cmp1, hs1l, hcmp1, hperm, _⟩
    have hent := entriesOf_of_perm hperm
    have hs2l : (alloc.vec.Vec.deref ({ slice := s1 } : alloc.vec.Vec _)).length =
        degree g u.val := by rw [deref_length, ← htl', ← hs1l]; rfl
    have hpre4 : w3.bytes_written.val +
        32 * (alloc.vec.Vec.deref ({ slice := s1 } : alloc.vec.Vec _)).length ≤ U64.max := by
      rw [hs2l, hw3v]; omega
    step with write_hashes_spec as ⟨w4, hw4n, hw4⟩
    step with finalize_spec as ⟨h, b2, hh, hb2⟩
    have hpre5 : enc1.val + b2.val ≤ U64.max := by rw [hb2, hw4n, hs2l, hw3v]; omega
    step with U64.add_spec as ⟨enc2, henc2⟩
    step with Slice.update_spec as ⟨dcache1, hdcache1⟩
    step with Slice.update_spec as ⟨dc1, hdc1⟩
    subst hdc1
    have hsv : (alloc.vec.Vec.deref ({ slice := s1 } : alloc.vec.Vec _)).val = s1.val := by
      rw [deref_val]; rfl
    refine ⟨⟨hext1.1, hext1.2.1, hgdc, by simp [Memo.ofDisc, hdcache1], ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
    · simp only [memoBytes, Memo.ofDisc]; rw [henc2, hb2, hw4n, hs2l, hw3v]; omega
    · simp only [Memo.ofDisc]; omega
    · simp only [Memo.ofDisc]; rw [htl'] at hcmp1; omega
    · simp only [Memo.ofDisc]; rw [hdcache1, get!_set _ _ _ _ (by omega)]; simp
    · intro ht; rw [hbf'] at ht; cases ht
    intro _
    refine ⟨rfl, by simp only [Memo.ofDisc]; rw [hdcache1], s1.val.map digestBytes, ?_, ?_,
      fun hnu => absurd hun hnu, w4, hh, ?_⟩
    · rw [List.length_map]; exact (show s1.length = degree g u.val by rw [hs1l, htl'])
    · intro _ t ht
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp ht
      obtain ⟨i, hi, hai⟩ := List.mem_iff_getElem.mp ha
      have hi' : i < s1.length := hi
      obtain ⟨j, hj, hij⟩ := hent i hi'
      have hj' : j < ee.val - es.val := by rw [hdeg, ← htl']; exact hj
      refine ⟨es.val + j, a, by rw [← hes]; omega, by rw [← hee]; omega, rfl, ?_⟩
      have := htags j hj'
      rw [← hkv]
      have hga : a = tags.val[j]! := by
        rw [← hai, ← getElem!_pos s1.val i hi]
        exact hij
      rw [hga]
      exact this
    · rw [hw4, hw3s, hsv]
      simp only [framed, nodeBody, List.length_map, List.append_assoc, List.cons_append]
      rw [show s1.val.length = degree g u.val from hs1l.trans htl']
  · -- an ordered node: its children's tags in edge order
    rename_i hb1f
    have hnu : ¬ Unordered g u.val := by rw [Unordered, ← hkv]; exact fun h => hb1f (hb1.mpr h)
    have hpre4 : w3.bytes_written.val + 32 * (ee.val - es.val) ≤ U64.max := by rw [hw3v]; omega
    have hpreW : we.val + (ee.val - es.val) ≤ Usize.max := by omega
    have hpreE : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max := by omega
    step with write_child_tags_spec w3 g hg es ee node_scc marked dag_hashes sc cache we enc
      hesee hkids hscc hdag hsc hcache hpre4 hpreW hpreE
      as ⟨w4, sc1, cache1, we1, enc1, hw4n, hext1, hwe1, henc1, hmk, hw4⟩
    step with finalize_spec as ⟨h, b2, hh, hb2⟩
    have hpre5 : enc1.val + b2.val ≤ U64.max := by rw [hb2, hw4n, hw3v]; omega
    step with U64.add_spec as ⟨enc2, henc2⟩
    step with Slice.update_spec as ⟨dcache1, hdcache1⟩
    step with Slice.update_spec as ⟨dc1, hdc1⟩
    subst hdc1
    rw [hdeg, hes] at hw4
    refine ⟨⟨hext1.1, hext1.2.1, hgdc, by simp [Memo.ofDisc, hdcache1], ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
    · simp only [memoBytes, Memo.ofDisc]; rw [henc2, hb2, hw4n, hw3v]; omega
    · simp only [Memo.ofDisc]; omega
    · simp only [Memo.ofDisc]; omega
    · simp only [Memo.ofDisc]; rw [hdcache1, get!_set _ _ _ _ (by omega)]; simp
    · intro ht; rw [hbf'] at ht; cases ht
    intro _
    refine ⟨rfl, by simp only [Memo.ofDisc]; rw [hdcache1],
      fieldsAt (tagAt g cache1) (at! g.edge_starts u.val) (degree g u.val),
      fieldsAt_length _ _ _, fun hun => absurd hun hnu,
      fun _ => ⟨rfl, fun e h1 h2 => hmk e (by rw [hes]; exact h1) (by rw [hee]; exact h2)⟩,
      w4, hh, ?_⟩
    · rw [hw4, hw3s]
      simp only [framed, nodeBody, fieldsAt_length, List.append_assoc, List.cons_append]

/-- A step spending from the memo's budget and `d` comparisons leaves room for the rest. -/
theorem Room.spend {g : cert.GraphView} {m m' : Memo} {a b c d : ℕ} (hr : Room g m a b c)
    (h : Spends g m m' 0 0 d) (hd : d ≤ c) : Room g m' a b (c - d) :=
  ⟨by have := h.bytes; have := hr.1; omega, by have := h.edges; have := hr.2.1; omega,
    by have := h.cmps; have := hr.2.2; omega⟩

end Rime.Canon
