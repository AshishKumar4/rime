import RimeCanon.Funs
import Rime.Canon.Doc
import Rime.Canon.Count
import Rime.Canon.Tarjan

/-!
# What canonicalization may count (`encoded_fits`, the phases' budgets)

Validation bounds each counter once from the graph's size: the bytes encoded by `encoded_fits`
(`256` a node, an edge position and a root, `4` a payload byte), the edges walked and comparisons
made by `CountsFit` (`8 · usize::BITS` an edge position), the nodes visited by `4` a node. Each
phase spends from a budget a node at a time (the memo's tags and discriminators, the bottom-up
hashes, the preorder and the document), and the budgets together fit those bounds.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- `encoded_fits(n, size, roots)`: where it holds, `256` bytes a node, an edge position and a root
and `4` a payload byte fit `u64`. -/
@[step]
theorem encoded_fits_spec (n : Std.Usize) (size : cert.GraphSize) (roots : Std.Usize) :
    cert.encoded_fits n size roots ⦃ b => b = true →
      (n.val + size.edge_positions.val + roots.val) * 256 + size.payload_bytes.val * 4 ≤
        U64.max ⦄ := by
  unfold cert.encoded_fits
  simp only [lift, bind_ok]
  have hn := cast_usize_u64 n
  have he := cast_usize_u64 size.edge_positions
  have hr := cast_usize_u64 roots
  have h1 := U64.checked_add_bv_spec (UScalar.cast .U64 n) (UScalar.cast .U64 size.edge_positions)
  split
  · simp
  rename_i items h1e
  rw [h1e] at h1
  have h2 := U64.checked_add_bv_spec items (UScalar.cast .U64 roots)
  split
  · simp
  rename_i items1 h2e
  rw [h2e] at h2
  have h3 := U64.checked_mul_bv_spec items1 256#u64
  have h4 := U64.checked_mul_bv_spec size.payload_bytes 4#u64
  split
  · simp
  rename_i fixed h3e
  rw [h3e] at h3
  split
  · simp
  rename_i payloads h4e
  rw [h4e] at h4
  have h5 := U64.checked_add_bv_spec fixed payloads
  simp only [WP.spec_ok]
  intro hs
  have h256 : (256#u64 : Std.U64).val = 256 := by simp
  have h4' : (4#u64 : Std.U64).val = 4 := by simp
  cases h5e : U64.checked_add fixed payloads
  · rw [h5e] at hs; simp [core.option.Option.is_some] at hs
  · rw [h5e] at h5
    rw [h256] at h3
    rw [h4'] at h4
    omega

/-- A heapsort of at most `u32::MAX` keys makes at most `96` comparisons a key. -/
theorem heapCost_le {d : ℕ} (hd : d ≤ U32.max) : heapCost d ≤ 96 * d := by
  have hlog : Nat.log 2 d < 32 := by
    rcases Nat.eq_zero_or_pos d with h | h
    · subst h; simp
    · apply Nat.log_lt_of_lt_pow (by omega)
      have := U32.max_eq
      rw [U32.max_eq] at hd
      omega
  unfold heapCost siftCost
  have : d / 2 * 2 ≤ d := Nat.div_mul_le_self d 2
  calc (d / 2 + d) * (2 * Nat.log 2 d + 2) ≤ (d / 2 + d) * 64 :=
        Nat.mul_le_mul_left _ (by omega)
    _ ≤ 96 * d := by omega

theorem numBits_ge : 32 ≤ System.Platform.numBits := by
  rcases System.Platform.numBits_eq with h | h <;> omega

/-- Dropping terms worth at least `d`. -/
theorem sumUpTo_drop {f g : ℕ → ℕ} {n u d : ℕ} (hu : u < n) (hle : ∀ v < n, g v ≤ f v)
    (hd : g u + d ≤ f u) : sumUpTo g n + d ≤ sumUpTo f n := by
  have h1 := sumUpTo_update (f := g) (g := fun v => if v = u then g u + d else g v) (d := d) hu
    (by simp) (fun w _ hw => by simp [hw])
  have h2 : sumUpTo (fun v => if v = u then g u + d else g v) n ≤ sumUpTo f n :=
    sumUpTo_mono n fun v hv => by
      by_cases h : v = u
      · subst h; simp; exact hd
      · simp [h]; exact hle v hv
  omega

/-- The nodes Tarjan reached in components with property `P`, counted by those components' sizes:
the members, laid out by component, are the reached nodes, each once. -/
theorem tarjan_count {g : cert.GraphView} {roots : Slice Std.Usize} {t : cert.TarjanResult}
    (ht : TarjanOk g roots t) (P : ℕ → Prop) [DecidablePred P] :
    sumUpTo (fun i => (if P i then 1 else 0) *
        (atv! t.scc_offsets (i + 1) - atv! t.scc_offsets i)) (t.scc_offsets.length - 1) =
      countUpTo (fun v => atv! t.node_scc v < t.scc_offsets.length - 1 ∧ P (atv! t.node_scc v))
        g.kinds.length := by
  have hseg := sumUpTo_segments (f := fun j => if P (atv! t.node_scc (atv! t.scc_members j))
      then 1 else 0) (off := fun i => atv! t.scc_offsets i) (seg := fun i => if P i then 1 else 0)
    (count := t.scc_offsets.length - 1) ht.offsets_zero
    (fun i hi => le_of_lt (ht.offsets_lt i hi))
    (fun i hi j h1 h2 => by simp only [ht.members_scc i hi j h1 h2])
    (t.scc_offsets.length - 1) (le_refl _)
  rw [← hseg, ht.offsets_count]
  show countUpTo (fun j => P (atv! t.node_scc (atv! t.scc_members j))) t.scc_members.length = _
  apply countUpTo_bij (fun j => atv! t.scc_members j)
  · intro j hj hp
    exact ⟨(ht.members j hj).1, (ht.members j hj).2, hp⟩
  · exact ht.members_nodup
  · rintro v hv ⟨hlt, hp⟩
    obtain ⟨j, hj, hjv⟩ := ht.scc_members v hv hlt
    exact ⟨j, hj, by rw [hjv]; exact hp, hjv⟩

/-! ## The budgets, from the validated bounds -/

theorem sum_shallowCost (g : cert.GraphView) (n : ℕ) :
    sumUpTo (shallowCost g) n = 63 * n + payloadUpTo g n := by
  unfold shallowCost
  simp only [sumUpTo_add, sumUpTo_const, payloadUpTo]

theorem sum_discBytes (g : cert.GraphView) (n : ℕ) :
    sumUpTo (discBytes g) n = 45 * n + payloadUpTo g n + 127 * edgesUpTo g n := by
  unfold discBytes
  simp only [sumUpTo_add, sumUpTo_const, sumUpTo_mul, payloadUpTo, edgesUpTo]

theorem sum_hashBytes (g : cert.GraphView) (n : ℕ) :
    sumUpTo (hashBytes g) n = 41 * n + payloadUpTo g n + 32 * edgesUpTo g n := by
  unfold hashBytes
  simp only [sumUpTo_add, sumUpTo_const, sumUpTo_mul, payloadUpTo, edgesUpTo]

theorem sum_docBytes (g : cert.GraphView) (n : ℕ) :
    sumUpTo (docBytes g) n = 21 * n + payloadUpTo g n + 33 * edgesUpTo g n := by
  unfold docBytes
  simp only [sumUpTo_add, sumUpTo_const, sumUpTo_mul, payloadUpTo, edgesUpTo]

theorem sum_discEdges (g : cert.GraphView) (n : ℕ) :
    sumUpTo (discEdges g) n = 3 * edgesUpTo g n := by
  unfold discEdges
  simp only [sumUpTo_mul, edgesUpTo]

/-- A cost over the nodes with a property, at most the cost over all. -/
theorem sum_ite_le (P : ℕ → Prop) [DecidablePred P] (f : ℕ → ℕ) (n : ℕ) :
    sumUpTo (fun v => if P v then f v else 0) n ≤ sumUpTo f n :=
  sumUpTo_mono n fun v _ => by split <;> omega

/-- Over two disjoint sets of nodes, at most the cost over all. -/
theorem sum_ite2_le (P Q : ℕ → Prop) [DecidablePred P] [DecidablePred Q] (f : ℕ → ℕ) (n : ℕ)
    (h : ∀ v, ¬ (P v ∧ Q v)) :
    sumUpTo (fun v => if P v then f v else 0) n + sumUpTo (fun v => if Q v then f v else 0) n ≤
      sumUpTo f n := by
  rw [← sumUpTo_add]
  exact sumUpTo_mono n fun v _ => by
    have := h v
    by_cases hp : P v <;> by_cases hq : Q v <;> simp_all

theorem sum_heapCost_le (g : cert.GraphView) (hc : CountsFit g) :
    sumUpTo (discCmps g) g.kinds.length ≤ 96 * edgesUpTo g g.kinds.length := by
  rw [edgesUpTo, ← sumUpTo_mul]
  exact sumUpTo_mono _ fun v hv => heapCost_le (hc.1 v hv)

/-- The bytes every phase may encode fit `u64`: the memo's tags and discriminators, the bottom-up
hashes of the acyclic nodes, the document's entries of the cyclic ones and its header, and `69`
bytes a root. -/
theorem bytes_fit (g : cert.GraphView) (acyc cyc : ℕ → Prop) [DecidablePred acyc]
    [DecidablePred cyc] {R : ℕ} (hR : 1 ≤ R)
    (henc : (g.kinds.length + edgesUpTo g g.kinds.length + R) * 256 +
      payloadUpTo g g.kinds.length * 4 ≤ U64.max) :
    sumUpTo (shallowCost g) g.kinds.length + sumUpTo (discBytes g) g.kinds.length +
      (sumUpTo (fun v => if acyc v then hashBytes g v else 0) g.kinds.length +
        (36 + sumUpTo (fun v => if cyc v then docBytes g v else 0) g.kinds.length + 69 * R)) ≤
      U64.max := by
  have h1 := sum_ite_le acyc (hashBytes g) g.kinds.length
  have h2 := sum_ite_le cyc (docBytes g) g.kinds.length
  rw [sum_hashBytes] at h1
  rw [sum_docBytes] at h2
  rw [sum_shallowCost, sum_discBytes]
  omega

/-- The edges every phase may walk fit `usize`: Tarjan's, the discriminators', the bottom-up
hashes' and, for each cyclic node, the preorder's and the document's. -/
theorem edges_fit (g : cert.GraphView) (hc : CountsFit g) (acyc cyc : ℕ → Prop)
    [DecidablePred acyc] [DecidablePred cyc] :
    edgesUpTo g g.kinds.length + sumUpTo (discEdges g) g.kinds.length +
      (sumUpTo (fun v => if acyc v then degree g v else 0) g.kinds.length +
        2 * sumUpTo (fun v => if cyc v then degree g v else 0) g.kinds.length) ≤ Usize.max := by
  have h1 := sum_ite_le acyc (degree g) g.kinds.length
  have h2 := sum_ite_le cyc (degree g) g.kinds.length
  have h3 := hc.2.2.2.1
  have hb := numBits_ge
  rw [sum_discEdges]
  simp only [edgesUpTo] at h1 h2 h3 ⊢
  have : sumUpTo (degree g) g.kinds.length * 8 * 32 ≤
      sumUpTo (degree g) g.kinds.length * (8 * System.Platform.numBits) := by
    rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (by omega)
  omega

/-- The comparisons every phase may make fit `usize`: the discriminators' sorts, and one sort of
each node's children (an acyclic node's for its hash, a cyclic node's for its preorder). -/
theorem cmps_fit (g : cert.GraphView) (hc : CountsFit g) (acyc cyc : ℕ → Prop)
    [DecidablePred acyc] [DecidablePred cyc] (hdis : ∀ v, ¬ (acyc v ∧ cyc v)) :
    sumUpTo (discCmps g) g.kinds.length +
      (sumUpTo (fun v => if acyc v then heapCost (degree g v) else 0) g.kinds.length +
        sumUpTo (fun v => if cyc v then heapCost (degree g v) else 0) g.kinds.length) ≤
      Usize.max := by
  have h1 := sum_ite2_le acyc cyc (discCmps g) g.kinds.length hdis
  have h2 := sum_heapCost_le g hc
  have h3 := hc.2.2.2.1
  have hb := numBits_ge
  simp only [discCmps] at h1 h2 ⊢
  simp only [edgesUpTo] at h2 h3
  have : sumUpTo (degree g) g.kinds.length * 8 * 32 ≤
      sumUpTo (degree g) g.kinds.length * (8 * System.Platform.numBits) := by
    rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (by omega)
  omega

end Rime.Canon
