import RimeCanon.Funs
import Rime.Facts.Walk
import Rime.Canon.Valid
import Rime.Canon.Digest
import Rime.Canon.Heap
import Rime.Canon.Schema

/-!
# Child tags and discriminators (`rime_canon::cert`)

The canonicalization memoizes, a node at a time, each child's shallow tag (`shallow_node_tag`) and
each cyclic-reaching node's discriminator (`get_cyclic_discriminator`): each is encoded once, at a
cost in encoded bytes, edges walked and comparisons bounded by the node's payload and children. What
the memo flags do not mark is what may still be spent (`unspent`): each counter plus it stays within
its type.

What each encodes is its schema's bytes (`Rime.Canon.Schema`), stated per emission: a memoized
entry is returned as it was, encoding nothing; any other is the digest (`DigestOf`) of its schema's
fields after its domain, which the memo then keeps (`Extends`); and a writer over children appends
each child's 32-byte field, the child's own memoized tag or bottom-up hash, in edge order.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- What the nodes `flags` does not mark may still cost, a node's cost `cost v`. -/
def unspent (flags : Slice Bool) (cost : ℕ → ℕ) (n : ℕ) : ℕ :=
  sumUpTo (fun v => if get! flags v = true then 0 else cost v) n

/-- Marking node `v` (not yet marked) spends its cost. -/
theorem unspent_mark {flags : Slice Bool} {cost : ℕ → ℕ} {n : ℕ} {v : Std.Usize}
    (hv : v.val < n) (hl : v.val < flags.length) (hnot : get! flags v.val = false) :
    unspent (flags.set v true) cost n + cost v.val = unspent flags cost n := by
  unfold unspent
  symm
  apply sumUpTo_update hv
  · simp [get!_set _ _ _ _ hl, hnot]
  · intro w _ hw
    simp [get!_set _ _ _ _ hl, hw]

/-- An unmarked node's cost is yet to be spent. -/
theorem cost_le_unspent {flags : Slice Bool} {cost : ℕ → ℕ} {n v : ℕ} (hv : v < n)
    (hnot : get! flags v = false) : cost v ≤ unspent flags cost n := by
  have := sumUpTo_ge (fun v => if get! flags v = true then 0 else cost v) hv
  simp only [hnot, Bool.false_eq_true, ↓reduceIte] at this
  exact this

/-- Marking more spends more. -/
theorem unspent_anti {f f' : Slice Bool} (cost : ℕ → ℕ) (n : ℕ)
    (h : ∀ v, get! f v = true → get! f' v = true) : unspent f' cost n ≤ unspent f cost n :=
  sumUpTo_mono n fun v _ => by
    by_cases hf : get! f v = true
    · simp [hf, h v hf]
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]; split <;> omega

/-- The memo flags `f'` mark at least what `f` does. -/
def Grows (f f' : Slice Bool) : Prop :=
  f'.length = f.length ∧ ∀ v, get! f v = true → get! f' v = true

theorem Grows.refl (f : Slice Bool) : Grows f f := ⟨rfl, fun _ h => h⟩

theorem Grows.trans {f f' f'' : Slice Bool} (h1 : Grows f f') (h2 : Grows f' f'') :
    Grows f f'' := ⟨h2.1.trans h1.1, fun v h => h2.2 v (h1.2 v h)⟩

/-- The components `node_scc` numbers below `count` (those Tarjan reached) are closed under edges. -/
def Closed (g : cert.GraphView) (node_scc : Slice Std.U32) (count : ℕ) : Prop :=
  ∀ v < g.kinds.length, at! node_scc v < count →
    ∀ e, at! g.edge_starts v ≤ e → e < at! g.edge_ends v → at! node_scc (at! g.edges e) < count

/-- The bytes `shallow_node_tag` encodes for node `v`, at most. -/
def shallowCost (g : cert.GraphView) (v : ℕ) : ℕ := 63 + payloadLen g v

theorem domain_child_tag_length : cert.DOMAIN_CHILD_TAG_V4.length = 22 := by
  simp [cert.DOMAIN_CHILD_TAG_V4, Std.Array.to_slice, Slice.length]

/-! ## What the emitters encode -/

/-- A digest's 32 bytes, as numbers. -/
def digestBytes (a : Std.Array Std.U8 32#usize) : List ℕ := a.val.map (·.val)

theorem digestBytes_length (a : Std.Array Std.U8 32#usize) : (digestBytes a).length = 32 := by
  rw [digestBytes, List.length_map, Std.Array.length_eq]; rfl

theorem digestBytes_injective {a b : Std.Array Std.U8 32#usize} (h : digestBytes a = digestBytes b) :
    a = b := by
  rw [Array.eq_iff]
  exact List.map_injective_iff.mpr (fun x y hxy => scalar_eq_of_val hxy) h

/-- A length in memory fits the 8 bytes it is written in. -/
theorem usize_bound : Usize.max < 256 ^ 8 := by
  have h1 := usize_le_u64
  rw [U64.max_eq] at h1
  omega

/-- Node `v`'s payload, as numbers. -/
def payloadOf (g : cert.GraphView) (v : ℕ) : List ℕ :=
  (g.payloads.val.slice (at! g.payload_starts v) (at! g.payload_ends v)).map (·.val)

/-- `f` of each of `[lo, lo + n)`, in order: the fields a writer appends a position at a time. -/
def fieldsAt (f : ℕ → List ℕ) (lo n : ℕ) : List (List ℕ) := (List.range' lo n).map f

theorem fieldsAt_length (f : ℕ → List ℕ) (lo n : ℕ) : (fieldsAt f lo n).length = n := by
  simp [fieldsAt]

theorem fieldsAt_succ (f : ℕ → List ℕ) (lo n : ℕ) :
    (fieldsAt f lo (n + 1)).flatten = (fieldsAt f lo n).flatten ++ f (lo + n) := by
  simp [fieldsAt, List.range'_concat]

theorem fieldsAt_congr {f f' : ℕ → List ℕ} {lo n : ℕ}
    (h : ∀ e, lo ≤ e → e < lo + n → f e = f' e) : fieldsAt f lo n = fieldsAt f' lo n := by
  unfold fieldsAt
  apply List.map_congr_left
  intro e he
  rw [List.mem_range'_1] at he
  exact h e he.1 he.2

/-- The bottom-up hash of the child `children[ci]`, its bytes. -/
def hashAt (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (children : Slice Std.U32) (ci : ℕ) :
    List ℕ :=
  digestBytes (get! dag_hashes (at! children ci))

/-- The memoized tag of the child at edge `e`, its bytes. -/
def tagAt (g : cert.GraphView) (cache : Slice (Std.Array Std.U8 32#usize)) (e : ℕ) : List ℕ :=
  digestBytes (get! cache (at! g.edges e))

/-- `h` is the digest of `body` after `domain`: what a writer that hashed exactly those bytes
finalizes to. -/
def DigestOf (h : Std.Array Std.U8 32#usize) (domain : Slice Std.U8) (body : List ℕ) : Prop :=
  ∃ w : framing.DigestWriter, h = blake3.digest w.hasher ∧
    stream w = framed (domain.val.map (·.val)) body

/-- The fields of child `v`'s shallow tag: its kind, payload and child count where its component
reaches a cycle, its bottom-up hash where not. -/
def shallowTag (g : cert.GraphView) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (v : ℕ) : ChildTag :=
  if get! marked (at! node_scc v) = true then
    .cyclic (g.kinds.val[v]!).val (payloadOf g v) (degree g v)
  else .acyclic (digestBytes (get! dag_hashes v))

/-- A shallow tag's fields have their widths, so `ChildTag.decode` recovers them. -/
theorem shallowTag_ok (g : cert.GraphView) (hg : ValidCsr g) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (dag_hashes : Slice (Std.Array Std.U8 32#usize)) {v : ℕ}
    (hv : v < g.kinds.length) : (shallowTag g node_scc marked dag_hashes v).Ok := by
  have hok := hg.node _ hv
  have hU := usize_le_u64
  have hP : g.payloads.val.length ≤ Usize.max := g.payloads.property
  have hE : g.edges.val.length ≤ Usize.max := g.edges.property
  have h8 : U64.max < 256 ^ 8 := by rw [U64.max_eq]; norm_num
  unfold shallowTag
  split
  · refine ⟨lt_of_le_of_lt ?_ h8, lt_of_le_of_lt ?_ h8⟩
    · simp only [payloadOf, List.length_map, List.slice_length]
      have := hok.2.1
      simp only [Slice.length] at this
      omega
    · simp only [degree]
      have := hok.2.2.2.1
      simp only [Slice.length] at this
      omega
  · exact digestBytes_length _

/-- The memo `(f', c')` extends `(f, c)`: it marks what `f` does and keeps each marked entry. -/
def Extends (f : Slice Bool) (c : Slice (Std.Array Std.U8 32#usize)) (f' : Slice Bool)
    (c' : Slice (Std.Array Std.U8 32#usize)) : Prop :=
  Grows f f' ∧ c'.length = c.length ∧ ∀ v, get! f v = true → get! c' v = get! c v

theorem Extends.refl (f : Slice Bool) (c : Slice (Std.Array Std.U8 32#usize)) :
    Extends f c f c := ⟨Grows.refl f, rfl, fun _ _ => rfl⟩

theorem Extends.trans {f f' f'' : Slice Bool} {c c' c'' : Slice (Std.Array Std.U8 32#usize)}
    (h1 : Extends f c f' c') (h2 : Extends f' c' f'' c'') : Extends f c f'' c'' :=
  ⟨h1.1.trans h2.1, h2.2.1.trans h1.2.1,
    fun v hv => (h2.2.2 v (h1.1.2 v hv)).trans (h1.2.2 v hv)⟩

/-- An unordered map's child that is an entry of two children. -/
def PairEntry (g : cert.GraphView) (kind : Std.U8) (ch : ℕ) : Prop :=
  kind = cert.KIND_UNORDERED_MAP ∧ g.kinds.val[ch]! = cert.KIND_MAP_ENTRY ∧ degree g ch = 2

/-- A map entry's key: its first child. -/
def entryKey (g : cert.GraphView) (ch : ℕ) : ℕ := at! g.edges (at! g.edge_starts ch)

/-- A map entry's value: its second child. -/
def entryValue (g : cert.GraphView) (ch : ℕ) : ℕ := at! g.edges (at! g.edge_starts ch + 1)

/-- What tags child `ch` of an unordered container of kind `kind`, from the shallow memo
`(sc, cache)`: a map entry of two, the digest of its key's and value's memoized tags
(`ChildTag.pair`); any other child, its own memoized tag. -/
def UnorderedTag (g : cert.GraphView) (kind : Std.U8) (ch : ℕ) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (t : Std.Array Std.U8 32#usize) : Prop :=
  (PairEntry g kind ch → get! sc (entryKey g ch) = true ∧ get! sc (entryValue g ch) = true ∧
    DigestOf t cert.DOMAIN_CHILD_TAG_V4
      (ChildTag.pair (digestBytes (get! cache (entryKey g ch)))
        (digestBytes (get! cache (entryValue g ch)))).body) ∧
  (¬ PairEntry g kind ch → get! sc ch = true ∧ t = get! cache ch)

theorem UnorderedTag.mono {g : cert.GraphView} {kind : Std.U8} {ch : ℕ} {sc sc' : Slice Bool}
    {cache cache' : Slice (Std.Array Std.U8 32#usize)} {t : Std.Array Std.U8 32#usize}
    (h : UnorderedTag g kind ch sc cache t) (he : Extends sc cache sc' cache') :
    UnorderedTag g kind ch sc' cache' t := by
  refine ⟨fun hp => ?_, fun hp => ?_⟩
  · obtain ⟨hk, hv, hd⟩ := h.1 hp
    refine ⟨he.1.2 _ hk, he.1.2 _ hv, ?_⟩
    rw [he.2.2 _ hk, he.2.2 _ hv]
    exact hd
  · obtain ⟨hc, ht⟩ := h.2 hp
    exact ⟨he.1.2 _ hc, by rw [he.2.2 _ hc]; exact ht⟩

theorem getElem!_append_lt {α : Type} [Inhabited α] {l : List α} (x : α) {i : ℕ}
    (h : i < l.length) : (l ++ [x])[i]! = l[i]! := by
  rw [getElem!_pos _ i (by simp; omega), getElem!_pos l i h]
  exact List.getElem_append_left h

theorem getElem!_append_length {α : Type} [Inhabited α] (l : List α) (x : α) :
    (l ++ [x])[l.length]! = x := by
  rw [getElem!_pos _ _ (by simp)]
  simp

/-! ## The emitters -/

/-- `shallow_node_tag(g, ch, …)`: the tag of child `ch`, encoded once (its flag then set) at most
`shallowCost` bytes. Memoized, it is the cache's entry and nothing is encoded; otherwise it is the
digest of `ch`'s shallow tag (`shallowTag`), which the cache keeps. -/
@[step]
theorem shallow_node_tag_spec (g : cert.GraphView) (hg : ValidCsr g) (ch : Std.Usize)
    (hch : ch.val < g.kinds.length) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (enc : Std.U64)
    (hscc : node_scc.length = g.kinds.length) (hm : at! node_scc ch.val < marked.length)
    (hdag : dag_hashes.length = g.kinds.length) (hsc : sc.length = g.kinds.length)
    (hcache : cache.length = g.kinds.length)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max) :
    cert.shallow_node_tag g ch node_scc marked dag_hashes sc cache enc ⦃ r =>
      r.2.1.length = g.kinds.length ∧ r.2.2.1.length = g.kinds.length ∧
      (∀ v, get! r.2.1 v = true ↔ v = ch.val ∨ get! sc v = true) ∧
      r.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length ∧
      r.1 = get! r.2.2.1 ch.val ∧ Extends sc cache r.2.1 r.2.2.1 ∧
      (get! sc ch.val = true → r = (get! cache ch.val, sc, cache, enc)) ∧
      (get! sc ch.val = false → DigestOf r.1 cert.DOMAIN_CHILD_TAG_V4
        (shallowTag g node_scc marked dag_hashes ch.val).body) ⦄ := by
  have hok := hg.node _ hch
  have hPS := hg.payload_starts
  have hPE := hg.payload_ends
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  unfold cert.shallow_node_tag
  step with Slice.index_usize_spec as ⟨b, hb_⟩
  have hb : b = get! sc ch.val := by rw [hb_, get!_eq _ _ (by omega)]
  split
  · rename_i hbt
    step with Slice.index_usize_spec as ⟨h, hh_⟩
    have hh : h = get! cache ch.val := by rw [hh_, get!_eq _ _ (by omega)]
    refine ⟨hsc, hcache, fun v => ⟨Or.inr, ?_⟩, le_refl _, hh, Extends.refl sc cache,
      fun _ => by rw [hh], fun hf => ?_⟩
    · rintro (rfl | h)
      · rw [← hb]; exact hbt
      · exact h
    · rw [← hb, hbt] at hf
      cases hf
  rename_i hbf
  have hbf' : get! sc ch.val = false := by rw [← hb]; simpa using hbf
  have hmark := unspent_mark (cost := shallowCost g) hch (by omega) hbf'
  have hdl := domain_child_tag_length
  have hpre0 : 8 + cert.DOMAIN_CHILD_TAG_V4.length ≤ U64.max := by rw [hdl, U64.max_eq]; omega
  have hplen : payloadLen g ch.val ≤ g.payloads.length := by
    simp only [payloadLen]; have := hok.2.1; omega
  have henc' : enc.val + shallowCost g ch.val ≤ U64.max :=
    le_trans (Nat.add_le_add_left (cost_le_unspent hch hbf') _) henc
  step with new_spec as ⟨w, hw, hwn⟩
  rw [hdl] at hwn
  step with Slice.index_usize_spec as ⟨i, hi⟩
  simp only [lift, bind_ok]
  have hiv : (UScalar.cast .Usize i).val = at! node_scc ch.val := by
    rw [cast_u32_usize, hi, at!_eq _ _ (by omega)]
  have hmi : (UScalar.cast .Usize i).val < marked.length := by rw [hiv]; exact hm
  step with Slice.index_usize_spec as ⟨b1, hb1_⟩
  have hb1 : b1 = get! marked (at! node_scc ch.val) := by rw [hb1_, get!_eq _ _ hmi, hiv]
  -- what the tag encodes, at most `shallowCost` bytes, then memoizes
  have hfinish : ∀ (h : Std.Array Std.U8 32#usize) (bytes : Std.U64),
      bytes.val ≤ shallowCost g ch.val →
      DigestOf h cert.DOMAIN_CHILD_TAG_V4 (shallowTag g node_scc marked dag_hashes ch.val).body →
      (do
        let encoded_bytes1 ← enc + bytes
        let shallow_cache1 ← Slice.update cache ch h
        let shallow_computed1 ← Slice.update sc ch true
        ok (h, shallow_computed1, shallow_cache1, encoded_bytes1)) ⦃ r =>
          r.2.1.length = g.kinds.length ∧ r.2.2.1.length = g.kinds.length ∧
          (∀ v, get! r.2.1 v = true ↔ v = ch.val ∨ get! sc v = true) ∧
          r.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
            enc.val + unspent sc (shallowCost g) g.kinds.length ∧
          r.1 = get! r.2.2.1 ch.val ∧ Extends sc cache r.2.1 r.2.2.1 ∧
          (get! sc ch.val = true → r = (get! cache ch.val, sc, cache, enc)) ∧
          (get! sc ch.val = false → DigestOf r.1 cert.DOMAIN_CHILD_TAG_V4
            (shallowTag g node_scc marked dag_hashes ch.val).body) ⦄ := by
    intro h bytes hbytes hdig
    have hpe : enc.val + bytes.val ≤ U64.max := by omega
    step with U64.add_spec as ⟨e₁, he1⟩
    step with Slice.update_spec as ⟨cache1, hcache1⟩
    step with Slice.update_spec as ⟨sc1, hsc1⟩
    have hiff : ∀ v, get! sc1 v = true ↔ v = ch.val ∨ get! sc v = true := fun v => by
      rw [hsc1, get!_set _ _ _ _ (by omega)]
      by_cases hv : v = ch.val <;> simp [hv]
    refine ⟨by rw [hsc1]; simp [hsc], by rw [hcache1]; simp [hcache], hiff, ?_,
      by rw [hcache1, get!_set _ _ _ _ (by omega)]; simp,
      ⟨⟨by rw [hsc1]; simp, fun v hv => (hiff v).mpr (Or.inr hv)⟩, by rw [hcache1]; simp,
        fun v hv => ?_⟩, fun ht => ?_, fun _ => hdig⟩
    · rw [hsc1]
      omega
    · have hne : v ≠ ch.val := by
        rintro rfl
        rw [hbf'] at hv
        cases hv
      rw [hcache1, get!_set _ _ _ _ (by omega)]
      simp [hne]
    · rw [hbf'] at ht
      cases ht
  split
  · -- a cyclic-reaching child: its kind, payload and child count
    rename_i hb1t
    have hcyc : get! marked (at! node_scc ch.val) = true := by rw [← hb1]; exact hb1t
    step with write_u8_spec as ⟨w1, hw1, hw1n⟩
    step with Slice.index_usize_spec as ⟨k, hk⟩
    step with write_u8_spec as ⟨w2, hw2, hw2n⟩
    step with Slice.index_usize_spec as ⟨ps, hps⟩
    step with Slice.index_usize_spec as ⟨pe, hpe⟩
    have hps' : ps.val = at! g.payload_starts ch.val := by
      rw [hps, at!_eq _ _ (by rw [hg.payload_starts]; exact hch)]
    have hpe' : pe.val = at! g.payload_ends ch.val := by
      rw [hpe, at!_eq _ _ (by rw [hg.payload_ends]; exact hch)]
    have hrange : ps.val ≤ pe.val ∧ pe.val ≤ g.payloads.length := by
      rw [hps', hpe']; exact ⟨hok.1, hok.2.1⟩
    have hpl : pe.val - ps.val = payloadLen g ch.val := by rw [hps', hpe']; rfl
    have hpre3 : w2.bytes_written.val + 8 + (pe.val - ps.val) ≤ U64.max := by
      rw [hpl, hw2n, hw1n, hwn]; simp only [shallowCost] at henc'; omega
    step with write_range_spec as ⟨w3, hw3, hw3n⟩
    step with Slice.index_usize_spec as ⟨ee, hee⟩
    step with Slice.index_usize_spec as ⟨es, hes⟩
    have hee' : ee.val = at! g.edge_ends ch.val := by
      rw [hee, at!_eq _ _ (by rw [hg.edge_ends]; exact hch)]
    have hes' : es.val = at! g.edge_starts ch.val := by
      rw [hes, at!_eq _ _ (by rw [hg.edge_starts]; exact hch)]
    have hesee : es.val ≤ ee.val := by rw [hes', hee']; exact hok.2.2.1
    step with Usize.sub_spec as ⟨d, hd⟩
    have hd64 := cast_usize_u64 d
    have hpre4 : w3.bytes_written.val + 8 ≤ U64.max := by
      rw [hw3n, hpl, hw2n, hw1n, hwn]; simp only [shallowCost] at henc'; omega
    step with write_u64_spec as ⟨w4, hw4, hw4n⟩
    step with finalize_spec as ⟨fh, fb, hfh, hfb⟩
    have hkv : k.val = (g.kinds.val[ch.val]!).val := by
      rw [hk, getElem!_pos g.kinds.val ch.val (by omega)]
    have hpv : (g.payloads.val.slice ps.val pe.val).map (·.val) = payloadOf g ch.val := by
      rw [hps', hpe']; rfl
    have hdv : (UScalar.cast .U64 d).val = degree g ch.val := by
      rw [hd64, hd, hee', hes']; rfl
    refine hfinish fh fb ?_ ⟨w4, hfh, ?_⟩
    · rw [hfb, hw4n, hw3n, hpl, hw2n, hw1n, hwn]
      simp only [shallowCost]
      omega
    · rw [hw4, hw3, hw2, hw1, hw, hkv, hpv, hdv, shallowTag, if_pos' hcyc]
      simp only [framed, ChildTag.body, List.append_assoc, List.cons_append, List.nil_append]
  · -- an acyclic child: its bottom-up hash
    rename_i hb1f
    have hacyc : ¬ get! marked (at! node_scc ch.val) = true := by rw [← hb1]; exact hb1f
    step with write_u8_spec as ⟨w1, hw1, hw1n⟩
    step with Slice.index_usize_spec as ⟨a, ha⟩
    step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
    step with finalize_spec as ⟨fh, fb, hfh, hfb⟩
    have hav : a = get! dag_hashes ch.val := by rw [ha, get!_eq _ _ (by omega)]
    refine hfinish fh fb ?_ ⟨w2, hfh, ?_⟩
    · rw [hfb, hw2n, hw1n, hwn]
      simp only [shallowCost]
      omega
    · rw [hw2, hw1, hw, hav, shallowTag, if_neg' hacyc]
      simp only [framed, ChildTag.body, digestBytes, List.append_assoc, List.singleton_append]

/-- `unordered_child_tag(g, kind, ch, …)`: a map entry's tag from its key's and value's shallow tags
(95 bytes and two edges beside them), any other child's its own (`UnorderedTag`). -/
@[step]
theorem unordered_child_tag_spec (g : cert.GraphView) (hg : ValidCsr g) (kind : Std.U8)
    (ch : Std.Usize) (hch : ch.val < g.kinds.length) (node_scc : Slice Std.U32)
    (marked : Slice Bool) (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize) (enc : Std.U64)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hm : at! node_scc ch.val < marked.length) (hdag : dag_hashes.length = g.kinds.length)
    (hsc : sc.length = g.kinds.length) (hcache : cache.length = g.kinds.length)
    (hwe : we.val + 2 ≤ Usize.max)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length + 95 ≤ U64.max) :
    cert.unordered_child_tag g kind ch node_scc marked dag_hashes sc cache we enc ⦃ r =>
      Extends sc cache r.2.1 r.2.2.1 ∧ r.2.2.2.1.val ≤ we.val + 2 ∧
      r.2.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length + 95 ∧
      UnorderedTag g kind ch.val r.2.1 r.2.2.1 r.1 ⦄ := by
  have hok := hg.node _ hch
  have hES := hg.edge_starts
  have hEE := hg.edge_ends
  have hpre0 : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max := by omega
  unfold cert.unordered_child_tag
  split
  · rename_i hkind
    step with Slice.index_usize_spec as ⟨k, hk⟩
    split
    · rename_i hkme
      step with Slice.index_usize_spec as ⟨ee, hee_⟩
      step with Slice.index_usize_spec as ⟨es, hes_⟩
      have hee : ee.val = at! g.edge_ends ch.val := by rw [hee_, at!_eq _ _ (by omega)]
      have hes : es.val = at! g.edge_starts ch.val := by rw [hes_, at!_eq _ _ (by omega)]
      have hesee : es.val ≤ ee.val := by rw [hes, hee]; exact hok.2.2.1
      step with Usize.sub_spec as ⟨d, hd⟩
      split
      · -- a map entry of two children: its key's and value's tags
        rename_i hd2
        have hd2' : d.val = 2 := by rw [hd2]; rfl
        have hpair : PairEntry g kind ch.val := ⟨hkind,
          by rw [getElem!_pos g.kinds.val ch.val (by omega), ← hk]; exact hkme,
          by simp only [degree]; omega⟩
        have hel := hok.2.2.2.1
        step with Usize.add_spec as ⟨we1, hwe1⟩
        have hkey : es.val < g.edges.length := by omega
        step with Slice.index_usize_spec as ⟨k0, hk0⟩
        simp only [lift, bind_ok]
        have hk0v : (UScalar.cast .Usize k0).val = at! g.edges es.val := by
          rw [cast_u32_usize, hk0, at!_eq _ _ hkey]
        have hk0e : (UScalar.cast .Usize k0).val = entryKey g ch.val := by rw [hk0v, hes]; rfl
        have hk0n : (UScalar.cast .Usize k0).val < g.kinds.length := by
          rw [hk0v]; exact hok.2.2.2.2 _ (by omega) (by omega)
        have hk0m : at! node_scc (UScalar.cast .Usize k0).val < marked.length := by
          rw [hk0v]; exact hcl _ hch hm _ (by omega) (by omega)
        step with shallow_node_tag_spec g hg _ hk0n node_scc marked dag_hashes sc cache enc hscc
          hk0m hdag hsc hcache hpre0 as ⟨kt, sc1, cache1, enc1, h1, h2, h3, h4, h5, h6, _, _⟩
        step with Usize.add_spec as ⟨i6, hi6⟩
        have hval : i6.val < g.edges.length := by omega
        step with Slice.index_usize_spec as ⟨k1, hk1⟩
        have hk1v : (UScalar.cast .Usize k1).val = at! g.edges i6.val := by
          rw [cast_u32_usize, hk1, at!_eq _ _ hval]
        have hk1e : (UScalar.cast .Usize k1).val = entryValue g ch.val := by
          rw [hk1v, show i6.val = at! g.edge_starts ch.val + 1 by omega]; rfl
        have hk1n : (UScalar.cast .Usize k1).val < g.kinds.length := by
          rw [hk1v]; exact hok.2.2.2.2 _ (by omega) (by omega)
        have hk1m : at! node_scc (UScalar.cast .Usize k1).val < marked.length := by
          rw [hk1v]; exact hcl _ hch hm _ (by omega) (by omega)
        have hpre1 : enc1.val + unspent sc1 (shallowCost g) g.kinds.length ≤ U64.max := by omega
        step with shallow_node_tag_spec g hg _ hk1n node_scc marked dag_hashes sc1 cache1 enc1
          hscc hk1m hdag h1 h2 hpre1 as ⟨vt, sc2, cache2, enc2, h1', h2', h3', h4', h5', h6', _, _⟩
        have hdl := domain_child_tag_length
        step with new_spec as ⟨pw, hpw, hpwn⟩
        rw [hdl] at hpwn
        step with write_u8_spec as ⟨pw1, hpw1, hpw1n⟩
        step with write_hash32_spec as ⟨pw2, hpw2, hpw2n⟩
        step with write_hash32_spec as ⟨pw3, hpw3, hpw3n⟩
        step with finalize_spec as ⟨ph, pb, hph, hpb⟩
        have hpre3 : enc2.val + pb.val ≤ U64.max := by
          rw [hpb, hpw3n, hpw2n, hpw1n, hpwn]; omega
        step with U64.add_spec as ⟨enc3, henc3⟩
        have hkm1 : get! sc1 (UScalar.cast .Usize k0).val = true := (h3 _).mpr (Or.inl rfl)
        have hkt : kt = get! cache2 (entryKey g ch.val) := by
          rw [h5, ← hk0e, h6'.2.2 _ hkm1]
        have hvt : vt = get! cache2 (entryValue g ch.val) := by rw [h5', hk1e]
        refine ⟨h6.trans h6', by omega, ?_, fun _ => ⟨by rw [← hk0e]; exact h6'.1.2 _ hkm1,
          by rw [← hk1e]; exact (h3' _).mpr (Or.inl rfl), pw3, hph, ?_⟩,
          fun hnp => absurd hpair hnp⟩
        · rw [henc3, hpb, hpw3n, hpw2n, hpw1n, hpwn]
          omega
        · rw [hpw3, hpw2, hpw1, hpw, hkt, hvt]
          simp only [framed, ChildTag.body, digestBytes, List.append_assoc,
            List.cons_append, List.nil_append]
      · rename_i hd2
        have hnp : ¬ PairEntry g kind ch.val := fun hp => hd2 (by
          have h2 := hp.2.2; simp only [degree] at h2; scalar_tac)
        step with shallow_node_tag_spec g hg ch hch node_scc marked dag_hashes sc cache enc hscc
          hm hdag hsc hcache hpre0 as ⟨ph, sc1, cache1, enc1, h1, h2, h3, h4, h5, h6, _, _⟩
        exact ⟨h6, by omega, by omega, fun hp => absurd hp hnp,
          fun _ => ⟨(h3 _).mpr (Or.inl rfl), h5⟩⟩
    · rename_i hkme
      have hnp : ¬ PairEntry g kind ch.val := fun hp => hkme (by
        rw [hk, ← getElem!_pos g.kinds.val ch.val (by omega)]; exact hp.2.1)
      step with shallow_node_tag_spec g hg ch hch node_scc marked dag_hashes sc cache enc hscc
        hm hdag hsc hcache hpre0 as ⟨ph, sc1, cache1, enc1, h1, h2, h3, h4, h5, h6, _, _⟩
      exact ⟨h6, by omega, by omega, fun hp => absurd hp hnp,
        fun _ => ⟨(h3 _).mpr (Or.inl rfl), h5⟩⟩
  · rename_i hkind
    have hnp : ¬ PairEntry g kind ch.val := fun hp => hkind hp.1
    step with shallow_node_tag_spec g hg ch hch node_scc marked dag_hashes sc cache enc hscc
      hm hdag hsc hcache hpre0 as ⟨ph, sc1, cache1, enc1, h1, h2, h3, h4, h5, h6, _, _⟩
    exact ⟨h6, by omega, by omega, fun hp => absurd hp hnp,
      fun _ => ⟨(h3 _).mpr (Or.inl rfl), h5⟩⟩

/-- `unordered_child_tags`' loop: the tags of the children at edges `[from, ei)` gathered. -/
def TagsGathered (g : cert.GraphView) (kind : Std.U8) (sc0 : Slice Bool)
    (cache0 : Slice (Std.Array Std.U8 32#usize)) (we0 : Std.Usize) (enc0 : Std.U64)
    (lo hi : ℕ) : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 ×
      alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize → Prop
  | (sc, cache, we, enc, tags, ei) => lo ≤ ei.val ∧ ei.val ≤ hi ∧ tags.length = ei.val - lo ∧
    Extends sc0 cache0 sc cache ∧
    we.val + 3 * (hi - ei.val) ≤ we0.val + 3 * (hi - lo) ∧
    enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (hi - ei.val) ≤
      enc0.val + unspent sc0 (shallowCost g) g.kinds.length + 95 * (hi - lo) ∧
    ∀ i < tags.length, UnorderedTag g kind (at! g.edges (lo + i)) sc cache (tags.val[i]!)

/-- The children at edges `[lo, hi)`: nodes Tarjan reached. -/
def ChildrenIn (g : cert.GraphView) (node_scc : Slice Std.U32) (count lo hi : ℕ) : Prop :=
  hi ≤ g.edges.length ∧ ∀ e, lo ≤ e → e < hi →
    at! g.edges e < g.kinds.length ∧ at! node_scc (at! g.edges e) < count

/-- `unordered_child_tags(g, kind, from, to, …)`: one tag a child at edges `[from, to)`, in edge
order (`UnorderedTag`), at most 95 bytes and 3 edges each beside the shallow tags' budget. -/
@[step]
theorem unordered_child_tags_spec (g : cert.GraphView) (hg : ValidCsr g) (kind : Std.U8)
    (lo hi : Std.Usize) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize) (enc : Std.U64)
    (hlh : lo.val ≤ hi.val) (hkids : ChildrenIn g node_scc marked.length lo.val hi.val)
    (hscc : node_scc.length = g.kinds.length) (hcl : Closed g node_scc marked.length)
    (hdag : dag_hashes.length = g.kinds.length) (hsc : sc.length = g.kinds.length)
    (hcache : cache.length = g.kinds.length)
    (hwe : we.val + 3 * (hi.val - lo.val) ≤ Usize.max)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (hi.val - lo.val) ≤
      U64.max) :
    cert.unordered_child_tags g kind lo hi node_scc marked dag_hashes sc cache we enc ⦃ r =>
      r.1.length = hi.val - lo.val ∧ Extends sc cache r.2.1 r.2.2.1 ∧
      r.2.2.2.1.val ≤ we.val + 3 * (hi.val - lo.val) ∧
      r.2.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length + 95 * (hi.val - lo.val) ∧
      ∀ i < hi.val - lo.val,
        UnorderedTag g kind (at! g.edges (lo.val + i)) r.2.1 r.2.2.1 (r.1.val[i]!) ⦄ := by
  unfold cert.unordered_child_tags cert.unordered_child_tags_loop
  step with Usize.sub_spec as ⟨d, hd⟩
  apply loop.spec_decr_nat
    (fun (s : Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize × Std.U64 ×
      alloc.vec.Vec (Std.Array Std.U8 32#usize) × Std.Usize) => hi.val - s.2.2.2.2.2.val)
    (TagsGathered g kind sc cache we enc lo.val hi.val)
  · rintro ⟨sc1, cache1, we1, enc1, tags, ei⟩ ⟨hlo, hhi, htl, hgr, hwe1, henc1, htags⟩
    dsimp only at hlo hhi htl hgr hwe1 henc1 htags ⊢
    unfold cert.unordered_child_tags_loop.body
    split
    · rename_i hlt
      have hlt' : ei.val < hi.val := by scalar_tac
      obtain ⟨hhe, hkid⟩ := hkids
      obtain ⟨hcn, hcm⟩ := hkid ei.val hlo hlt'
      step with Usize.add_spec as ⟨we2, hwe2⟩
      step with Slice.index_usize_spec as ⟨c, hc⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize c).val = at! g.edges ei.val := by
        rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
      have hsc1 : sc1.length = g.kinds.length := by rw [hgr.1.1, hsc]
      have hcl1 : cache1.length = g.kinds.length := by rw [hgr.2.1, hcache]
      have hpre : enc1.val + unspent sc1 (shallowCost g) g.kinds.length + 95 ≤ U64.max := by
        have : 95 ≤ 95 * (hi.val - ei.val) := by omega
        omega
      step with unordered_child_tag_spec g hg kind _ (by rw [hcv]; exact hcn) node_scc marked
        dag_hashes sc1 cache1 we2 enc1 hscc hcl (by rw [hcv]; exact hcm) hdag hsc1 hcl1
        (by omega) hpre as ⟨tag, sc2, cache2, we3, enc2, h1, h2, h3, h4⟩
      have hpush : tags.val.length < Usize.max := by
        have h1 : g.edges.val.length ≤ Usize.max := g.edges.property
        have h2 : tags.val.length = ei.val - lo.val := htl
        have h3 : hi.val ≤ g.edges.val.length := hhe
        omega
      step with alloc.vec.Vec.push_spec as ⟨tags1, htags1⟩
      step with Usize.add_spec as ⟨ei1, hei1⟩
      have htl' : tags.val.length = ei.val - lo.val := htl
      refine ⟨⟨by omega, by omega, ?_, hgr.trans h1, by omega, by omega, fun i hi => ?_⟩,
        by omega⟩
      · simp only [alloc.vec.Vec.length, htags1, List.length_append, List.length_singleton]
        omega
      · simp only [alloc.vec.Vec.length, htags1, List.length_append,
          List.length_singleton] at hi
        rw [htags1]
        rcases Nat.lt_or_ge i tags.val.length with hlt | hge
        · rw [getElem!_append_lt _ hlt]
          exact (htags i hlt).mono h1
        · have hi' : i = tags.val.length := by omega
          subst hi'
          rw [getElem!_append_length, show lo.val + tags.val.length = ei.val by omega, ← hcv]
          exact h4
    · rename_i hge
      have hei : ei.val = hi.val := by scalar_tac
      simp only [WP.spec_ok]
      refine ⟨by omega, hgr, by omega, by omega, fun i hi' => htags i (by omega)⟩
  · exact ⟨le_refl _, hlh, by rw [Nat.sub_self]; rfl, Extends.refl _ _, le_refl _, le_refl _,
      fun i hi => absurd hi (Nat.not_lt_zero i)⟩

/-- `write_child_tags`' loop: the tags of the children at edges `[from, ei)` written. -/
def TagsWritten (g : cert.GraphView) (w0 : framing.DigestWriter) (sc0 : Slice Bool)
    (cache0 : Slice (Std.Array Std.U8 32#usize)) (we0 : Std.Usize) (enc0 : Std.U64)
    (lo hi : ℕ) : framing.DigestWriter × Slice Bool × Slice (Std.Array Std.U8 32#usize) ×
      Std.Usize × Std.U64 × Std.Usize → Prop
  | (w, sc, cache, we, enc, ei) => lo ≤ ei.val ∧ ei.val ≤ hi ∧
    w.bytes_written.val = w0.bytes_written.val + 32 * (ei.val - lo) ∧
    Extends sc0 cache0 sc cache ∧ we.val = we0.val + (ei.val - lo) ∧
    enc.val + unspent sc (shallowCost g) g.kinds.length ≤
      enc0.val + unspent sc0 (shallowCost g) g.kinds.length ∧
    (∀ e, lo ≤ e → e < ei.val → get! sc (at! g.edges e) = true) ∧
    stream w = stream w0 ++ (fieldsAt (tagAt g cache) lo (ei.val - lo)).flatten

/-- `write_child_tags(w, g, from, to, …)`: the shallow tag of each child at edges `[from, to)`
written in edge order (each the memo's entry after it), 32 bytes and an edge each. -/
@[step]
theorem write_child_tags_spec (w : framing.DigestWriter) (g : cert.GraphView) (hg : ValidCsr g)
    (lo hi : Std.Usize) (node_scc : Slice Std.U32) (marked : Slice Bool)
    (dag_hashes : Slice (Std.Array Std.U8 32#usize)) (sc : Slice Bool)
    (cache : Slice (Std.Array Std.U8 32#usize)) (we : Std.Usize) (enc : Std.U64)
    (hlh : lo.val ≤ hi.val) (hkids : ChildrenIn g node_scc marked.length lo.val hi.val)
    (hscc : node_scc.length = g.kinds.length)
    (hdag : dag_hashes.length = g.kinds.length) (hsc : sc.length = g.kinds.length)
    (hcache : cache.length = g.kinds.length)
    (hw : w.bytes_written.val + 32 * (hi.val - lo.val) ≤ U64.max)
    (hwe : we.val + (hi.val - lo.val) ≤ Usize.max)
    (henc : enc.val + unspent sc (shallowCost g) g.kinds.length ≤ U64.max) :
    cert.write_child_tags w g lo hi node_scc marked dag_hashes sc cache we enc ⦃ r =>
      r.1.bytes_written.val = w.bytes_written.val + 32 * (hi.val - lo.val) ∧
      Extends sc cache r.2.1 r.2.2.1 ∧ r.2.2.2.1.val = we.val + (hi.val - lo.val) ∧
      r.2.2.2.2.val + unspent r.2.1 (shallowCost g) g.kinds.length ≤
        enc.val + unspent sc (shallowCost g) g.kinds.length ∧
      (∀ e, lo.val ≤ e → e < hi.val → get! r.2.1 (at! g.edges e) = true) ∧
      stream r.1 = stream w ++ (fieldsAt (tagAt g r.2.2.1) lo.val (hi.val - lo.val)).flatten ⦄ := by
  unfold cert.write_child_tags cert.write_child_tags_loop
  apply loop.spec_decr_nat
    (fun (s : framing.DigestWriter × Slice Bool × Slice (Std.Array Std.U8 32#usize) × Std.Usize ×
      Std.U64 × Std.Usize) => hi.val - s.2.2.2.2.2.val)
    (TagsWritten g w sc cache we enc lo.val hi.val)
  · rintro ⟨w1, sc1, cache1, we1, enc1, ei⟩ ⟨hlo, hhi, hw1, hgr, hwe1, henc1, hmk, hst1⟩
    dsimp only at hlo hw1 hgr hwe1 henc1 hhi hmk hst1 ⊢
    unfold cert.write_child_tags_loop.body
    split
    · rename_i hlt
      have hlt' : ei.val < hi.val := by scalar_tac
      obtain ⟨hhe, hkid⟩ := hkids
      obtain ⟨hcn, hcm⟩ := hkid ei.val hlo hlt'
      step with Usize.add_spec as ⟨we2, hwe2⟩
      step with Slice.index_usize_spec as ⟨c, hc⟩
      simp only [lift, bind_ok]
      have hcv : (UScalar.cast .Usize c).val = at! g.edges ei.val := by
        rw [cast_u32_usize, hc, at!_eq _ _ (by omega)]
      have hsc1 : sc1.length = g.kinds.length := by rw [hgr.1.1, hsc]
      have hcl1 : cache1.length = g.kinds.length := by rw [hgr.2.1, hcache]
      have hpre : enc1.val + unspent sc1 (shallowCost g) g.kinds.length ≤ U64.max := by omega
      step with shallow_node_tag_spec g hg _ (by rw [hcv]; exact hcn) node_scc marked dag_hashes
        sc1 cache1 enc1 hscc (by rw [hcv]; exact hcm) hdag hsc1 hcl1 hpre
        as ⟨tag, sc2, cache2, enc2, h1, h2, h3, h4, h5, h6, _, _⟩
      have hpw : w1.bytes_written.val + 32 ≤ U64.max := by
        have : 32 * (ei.val - lo.val) + 32 ≤ 32 * (hi.val - lo.val) := by omega
        omega
      step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
      step with Usize.add_spec as ⟨ei1, hei1⟩
      have hcong : fieldsAt (tagAt g cache1) lo.val (ei.val - lo.val) =
          fieldsAt (tagAt g cache2) lo.val (ei.val - lo.val) :=
        fieldsAt_congr fun e h1 h2 => by
          simp only [tagAt]
          rw [h6.2.2 _ (hmk e h1 (by omega))]
      have hlast : tag.val.map (·.val) = tagAt g cache2 (lo.val + (ei.val - lo.val)) := by
        rw [show lo.val + (ei.val - lo.val) = ei.val by omega, tagAt, ← hcv, ← h5]
        rfl
      refine ⟨⟨by omega, by omega, by rw [hw2n, hw1, hei1]; omega, hgr.trans h6, by omega,
        by omega, fun e he1 he2 => ?_, ?_⟩, by omega⟩
      · rcases Nat.lt_or_ge e ei.val with hlt | hge
        · exact h6.1.2 _ (hmk e he1 hlt)
        · have he : e = ei.val := by omega
          rw [he, ← hcv]
          exact (h3 _).mpr (Or.inl rfl)
      · rw [hw2, hst1, show ei1.val - lo.val = (ei.val - lo.val) + 1 by omega, fieldsAt_succ,
          hcong, hlast, List.append_assoc]
    · rename_i hge
      have hei : ei.val = hi.val := by scalar_tac
      simp only [WP.spec_ok]
      rw [← hei]
      exact ⟨hw1, hgr, hwe1, henc1, hmk, hst1⟩
  · exact ⟨le_refl _, hlh, by simp, Extends.refl _ _, by simp, le_refl _,
      fun e h1 h2 => absurd h2 (by omega), by simp [fieldsAt]⟩

/-- `write_hashes`' loop: the hashes before `s.2` written. -/
def HashesWritten (w0 : framing.DigestWriter) (hashes : Slice (Std.Array Std.U8 32#usize)) :
    framing.DigestWriter × Std.Usize → Prop
  | (w, i) => i.val ≤ hashes.length ∧ w.bytes_written.val = w0.bytes_written.val + 32 * i.val ∧
    stream w = stream w0 ++ ((hashes.val.take i.val).map digestBytes).flatten

/-- `write_hashes(w, hashes)`: each hash written, in order, 32 bytes each. -/
@[step]
theorem write_hashes_spec (w : framing.DigestWriter) (hashes : Slice (Std.Array Std.U8 32#usize))
    (hw : w.bytes_written.val + 32 * hashes.length ≤ U64.max) :
    cert.write_hashes w hashes ⦃ w' =>
      w'.bytes_written.val = w.bytes_written.val + 32 * hashes.length ∧
      stream w' = stream w ++ (hashes.val.map digestBytes).flatten ⦄ := by
  unfold cert.write_hashes cert.write_hashes_loop
  apply loop.spec_decr_nat (fun (s : framing.DigestWriter × Std.Usize) => hashes.length - s.2.val)
    (HashesWritten w hashes)
  · rintro ⟨w1, i⟩ ⟨hi, hw1, hst1⟩
    dsimp only at hi hw1 hst1 ⊢
    unfold cert.write_hashes_loop.body
    dsimp only
    split
    · rename_i hlt
      have hlt' : i.val < hashes.length := by simpa [Slice.len] using hlt
      step with Slice.index_usize_spec as ⟨a, ha⟩
      have hpw : w1.bytes_written.val + 32 ≤ U64.max := by
        have : 32 * i.val + 32 ≤ 32 * hashes.length := by omega
        omega
      step with write_hash32_spec as ⟨w2, hw2, hw2n⟩
      step with Usize.add_spec as ⟨i1, hi1⟩
      have htake : hashes.val.take (i.val + 1) = hashes.val.take i.val ++ [hashes.val[i.val]] := by
        rw [List.take_add_one, List.getElem?_eq_getElem hlt', Option.toList_some]
      refine ⟨⟨by omega, by rw [hw2n, hw1, hi1]; omega, ?_⟩, by omega⟩
      rw [hw2, hst1, hi1, htake, List.map_append, List.flatten_append, ha, List.append_assoc]
      simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil, List.append_nil,
        digestBytes]
    · rename_i hge
      have : i.val = hashes.length := by simp only [Slice.len] at hge; scalar_tac
      simp only [WP.spec_ok]
      refine ⟨by rw [hw1, this], ?_⟩
      rw [hst1, this]
      simp [Slice.length]
  · exact ⟨by simp, by simp, by simp⟩

/-- `is_unordered_kind(kind)`: an unordered set or map. -/
@[step]
theorem is_unordered_kind_spec (kind : Std.U8) :
    cert.is_unordered_kind kind ⦃ b =>
      b = true ↔ (kind = cert.KIND_UNORDERED_SET ∨ kind = cert.KIND_UNORDERED_MAP) ⦄ := by
  unfold cert.is_unordered_kind
  split <;> simp_all

end Rime.Canon
