import RimeCanon.Funs
import Rime.Canon.Recipe

/-!
# Equal keys, equal recipes (`rime_canon::recipe`, `rime_canon::keys`)

Each of the seven recipe keys is the digest of one stream, its domain and its fields
(`Rime.Canon.Recipe`), which decodes to the fields: two recipes' streams are one exactly where the
recipes state the same thing (`KeyedBy`), lists in their order, named entries and sets in any. A
recipe that names a field twice, or has a mesh axis of no size, has no key, and no other lacks one.
-/

open Aeneas Aeneas.Std Result rime_canon

namespace Rime.Canon

/-- `h` and `h'` are the digests of two streams that are one exactly where `P`. So where `P` they are
equal, and where they are equal `P`, unless two different streams, these, have one digest. -/
def KeyedBy (P : Prop) (h h' : Std.Array Std.U8 32#usize) : Prop :=
  ∃ x x' : List Std.U8, h = blake3.digest x ∧ h' = blake3.digest x' ∧ (P ↔ x = x')

theorem keyedBy_of_body {P : Prop} {h h' : Std.Array Std.U8 32#usize} {d : Slice Std.U8}
    {b b' : List ℕ} (hd : DigestOf h d b) (hd' : DigestOf h' d b') (hP : P ↔ b = b') :
    KeyedBy P h h' := by
  obtain ⟨w, hw, hs⟩ := hd
  obtain ⟨w', hw', hs'⟩ := hd'
  refine ⟨w.hasher, w'.hasher, hw, hw', hP.trans ⟨fun hb => ?_, fun hx => ?_⟩⟩
  · rw [hb] at hs
    exact vals_injective (hs.trans hs'.symm)
  · have h1 : stream w = stream w' := by unfold stream; rw [hx]
    rw [hs, hs'] at h1
    exact List.append_cancel_left h1

/-- A stream of `body` after `domain`, at most `u64::MAX` bytes. -/
def StreamFits (domain : Slice Std.U8) (body : List ℕ) : Prop :=
  8 + domain.length + body.length ≤ U64.max

theorem finish_spec {d : Slice Std.U8} {w0 w : framing.DigestWriter} {b : List ℕ}
    (h0 : stream w0 = lenPrefixed (d.val.map (·.val))) (hw : Wrote w0 b w) :
    framing.DigestWriter.finalize w ⦃ r => DigestOf r.1 d b ⦄ := by
  unfold framing.DigestWriter.finalize
  simp only [blake3.Hasher.finalize, blake3.Hash.as_bytes, bind_ok, WP.spec_ok]
  exact ⟨w, rfl, by rw [hw.1, h0]; rfl⟩

/-! ## The fields' encodings -/

theorem dHash : Delimits (fun _ : Std.Array Std.U8 32#usize => True) digestBytes :=
  ((delimits_fixed 32).comap (f := digestBytes) fun _ _ h => digestBytes_injective h).mono
    fun a _ => digestBytes_length a

theorem dU16 : Delimits (fun _ : Std.U16 => True) (fun x => le 2 x.val) :=
  ((delimits_le 2).comap (f := fun x : Std.U16 => x.val) fun _ _ h => scalar_eq_of_val h).mono
    fun x _ => by have := x.hBounds; scalar_tac

theorem dU32 : Delimits (fun _ : Std.U32 => True) (fun x => le 4 x.val) :=
  ((delimits_le 4).comap (f := fun x : Std.U32 => x.val) fun _ _ h => scalar_eq_of_val h).mono
    fun x _ => by scalar_tac

theorem dU64 : Delimits (fun _ : Std.U64 => True) (fun x => le 8 x.val) :=
  ((delimits_le 8).comap (f := fun x : Std.U64 => x.val) fun _ _ h => scalar_eq_of_val h).mono
    fun x _ => by scalar_tac

theorem dI64 : Delimits (fun _ : Std.I64 => True) (fun x => le 8 (i64Bits x)) :=
  ((delimits_le 8).comap (f := i64Bits) fun x y h =>
    (IScalar.eq_equiv_bv_eq x y).mpr (BitVec.eq_of_toNat_eq h)).mono fun x _ => by
      have h : i64Bits x < 2 ^ 64 := x.bv.isLt
      exact lt_of_lt_of_eq h (by norm_num)

theorem dStr : Delimits (fun _ : Str => True) strEnc :=
  (delimits_field.comap strBytes_injective).mono fun s _ => by
    have h : (s : Slice Std.U8).val.length ≤ Usize.max := (s : Slice Std.U8).property
    have h1 := usize_bound
    show (strBytes s).length < _
    rw [strBytes, List.length_map]
    omega

theorem dText : Delimits TextFits textEnc :=
  (delimits_field.comap textBytes_injective).mono fun s hs => by
    have h1 := usize_bound
    unfold TextFits at hs
    show (textBytes s).length < _
    rw [textBytes, List.length_map]
    omega

/-- A list in memory, each of its entries one of `ok`. -/
def ListFits {α : Type} (ok : α → Prop) (l : List α) : Prop := l.length ≤ Usize.max ∧ ∀ a ∈ l, ok a

theorem Delimits.lists {α : Type} {ok : α → Prop} {enc : α → List ℕ} (h : Delimits ok enc) :
    Delimits (ListFits ok) (listed enc) :=
  h.list.mono fun _ hl => ⟨lt_of_le_of_lt hl.1 usize_bound, hl.2⟩

theorem listFits {α : Type} {ok : α → Prop} (s : Slice α) (h : ∀ a ∈ s.val, ok a) :
    ListFits ok s.val := ⟨s.property, h⟩

/-- An entry of two texts Rust can hold. -/
def EntryFits (e : String × String) : Prop := TextFits e.1 ∧ TextFits e.2

theorem dEntry : Delimits EntryFits entryEnc := dText.pair dText

/-- An axis of a name Rust can hold. -/
def AxisFits (a : String × Std.U64) : Prop := TextFits a.1 ∧ True

theorem dAxis : Delimits AxisFits axisEnc := dText.pair dU64

theorem ByName.fits {V : Type} {ok : String × V → Prop} {l : Slice (String × V)}
    {s : List (String × V)} (h : ByName l.val s) (hl : ∀ e ∈ l.val, ok e) : ListFits ok s :=
  ⟨by rw [h.length]; exact l.property, fun e he => hl e (h.1.subset he)⟩

/-- Two lists' orders by name are one exactly where the lists are one in some order. -/
theorem ByName.same {V : Type} {l l' s s' : List (String × V)} (h : ByName l s) (h' : ByName l' s') :
    l.Perm l' ↔ s = s' :=
  ⟨h.unique h', fun hs => h.1.symm.trans (by rw [hs]; exact h'.1)⟩

theorem slice_val_inj {α : Type} {s t : Slice α} : s = t ↔ s.val = t.val :=
  ⟨fun h => by rw [h], fun h => Slice.ext _ _ h⟩

/-! ## Target artifacts, configurations and placed programs -/

def artifactBody (f : recipe.ArtifactFields) : List ℕ :=
  digestBytes f.semantic_key ++ (le 2 f.target_sm.val ++ (digestBytes f.target_facts ++
    (digestBytes f.schedule_layout ++ (digestBytes f.compiler_options ++ (le 4 f.abi_version.val ++
      (le 4 f.schema_version.val ++ (le 4 f.rules_revision.val ++ digestBytes f.assembler)))))))

theorem domain_target_artifact_length : recipe.DOMAIN_TARGET_ARTIFACT_V1.length = 20 := by
  simp [recipe.DOMAIN_TARGET_ARTIFACT_V1, Std.Array.to_slice, Slice.length]

theorem target_artifact_spec (f : recipe.ArtifactFields) :
    recipe.target_artifact f ⦃ h => DigestOf h recipe.DOMAIN_TARGET_ARTIFACT_V1 (artifactBody f) ⦄ := by
  have hd := domain_target_artifact_length
  unfold recipe.target_artifact
  apply WP.spec_bind (new_spec _ (by rw [hd]; scalar_tac))
  rintro w ⟨h0, hb⟩
  rw [hd] at hb
  have hM : (18446744073709551615 : ℕ) = U64.max := U64.max_eq.symm
  apply WP.spec_bind (wrote_hash w _ (by rw [digestBytes_length]; omega))
  intro w1 h1
  have b1 := h1.2; rw [digestBytes_length] at b1
  apply WP.spec_bind (wrote_u16 w1 _ (by rw [le_length]; omega))
  intro w2 h2
  have b2 := h2.2; rw [le_length] at b2
  apply WP.spec_bind (wrote_hash w2 _ (by rw [digestBytes_length]; omega))
  intro w3 h3
  have b3 := h3.2; rw [digestBytes_length] at b3
  apply WP.spec_bind (wrote_hash w3 _ (by rw [digestBytes_length]; omega))
  intro w4 h4
  have b4 := h4.2; rw [digestBytes_length] at b4
  apply WP.spec_bind (wrote_hash w4 _ (by rw [digestBytes_length]; omega))
  intro w5 h5
  have b5 := h5.2; rw [digestBytes_length] at b5
  apply WP.spec_bind (wrote_u32 w5 _ (by rw [le_length]; omega))
  intro w6 h6
  have b6 := h6.2; rw [le_length] at b6
  apply WP.spec_bind (wrote_u32 w6 _ (by rw [le_length]; omega))
  intro w7 h7
  have b7 := h7.2; rw [le_length] at b7
  apply WP.spec_bind (wrote_u32 w7 _ (by rw [le_length]; omega))
  intro w8 h8
  have b8 := h8.2; rw [le_length] at b8
  apply WP.spec_bind (wrote_hash w8 _ (by rw [digestBytes_length]; omega))
  intro w9 h9
  have hw : Wrote w (artifactBody f) w9 :=
    h1.trans (h2.trans (h3.trans (h4.trans (h5.trans (h6.trans (h7.trans (h8.trans h9)))))))
  apply WP.spec_bind (finish_spec h0 hw)
  rintro ⟨a, n⟩ ha
  simp only [Std.uncurry_apply_pair, WP.spec_ok]
  exact ha

theorem artifactBody_iff (f f' : recipe.ArtifactFields) : f = f' ↔ artifactBody f = artifactBody f' := by
  refine ⟨fun h => by rw [h], fun h => ?_⟩
  have h1 := (dHash.pair (dU16.pair (dHash.pair (dHash.pair (dHash.pair (dU32.pair (dU32.pair
    (dU32.pair dHash)))))))).injective
    (a := (f.semantic_key, f.target_sm, f.target_facts, f.schedule_layout, f.compiler_options,
      f.abi_version, f.schema_version, f.rules_revision, f.assembler))
    (b := (f'.semantic_key, f'.target_sm, f'.target_facts, f'.schedule_layout, f'.compiler_options,
      f'.abi_version, f'.schema_version, f'.rules_revision, f'.assembler))
    (by simp) (by simp) h
  cases f; cases f'
  simp only [Prod.mk.injEq] at h1
  simp only [recipe.ArtifactFields.mk.injEq]
  exact h1

/-- Two target artifacts' keys. -/
theorem target_artifact_keys (f f' : recipe.ArtifactFields) :
    recipe.target_artifact f ⦃ h => recipe.target_artifact f' ⦃ h' => KeyedBy (f = f') h h' ⦄ ⦄ :=
  WP.spec_mono (target_artifact_spec f) fun _ h => WP.spec_mono (target_artifact_spec f') fun _ h' =>
    keyedBy_of_body h h' (artifactBody_iff f f')

def configBody (domain : Str) (version : Std.U32) (digest : Std.Array Std.U8 32#usize) : List ℕ :=
  strEnc domain ++ (le 4 version.val ++ digestBytes digest)

theorem config_spec (domain : Str) (version : Std.U32) (digest : Std.Array Std.U8 32#usize)
    (hs : StreamFits recipe.DOMAIN_CONFIG_V1 (configBody domain version digest)) :
    recipe.config domain version digest ⦃ h =>
      DigestOf h recipe.DOMAIN_CONFIG_V1 (configBody domain version digest) ⦄ := by
  simp only [StreamFits, configBody, List.length_append] at hs
  unfold recipe.config
  apply WP.spec_bind (new_spec _ (by omega))
  rintro w ⟨h0, hb⟩
  apply WP.spec_bind (wrote_str w _ (by omega))
  intro w1 h1
  have b1 := h1.2
  apply WP.spec_bind (wrote_u32 w1 _ (by omega))
  intro w2 h2
  have b2 := h2.2
  apply WP.spec_bind (wrote_hash w2 _ (by omega))
  intro w3 h3
  apply WP.spec_bind (finish_spec h0 (h1.trans (h2.trans h3)))
  rintro ⟨a, n⟩ ha
  simp only [Std.uncurry_apply_pair, WP.spec_ok]
  exact ha

/-- Two configurations' keys. -/
theorem config_keys (domain domain' : Str) (version version' : Std.U32)
    (digest digest' : Std.Array Std.U8 32#usize)
    (hs : StreamFits recipe.DOMAIN_CONFIG_V1 (configBody domain version digest))
    (hs' : StreamFits recipe.DOMAIN_CONFIG_V1 (configBody domain' version' digest')) :
    recipe.config domain version digest ⦃ h => recipe.config domain' version' digest' ⦃ h' =>
      KeyedBy (domain = domain' ∧ version = version' ∧ digest = digest') h h' ⦄ ⦄ :=
  WP.spec_mono (config_spec domain version digest hs) fun _ h =>
    WP.spec_mono (config_spec domain' version' digest' hs') fun _ h' =>
      keyedBy_of_body h h' ⟨fun ⟨h1, h2, h3⟩ => by rw [h1, h2, h3], fun he => by
        have h1 := (dStr.pair (dU32.pair dHash)).injective (a := (domain, version, digest))
          (b := (domain', version', digest')) (by simp) (by simp) he
        simpa only [Prod.mk.injEq] using h1⟩

def placedBody (program : Std.Array Std.U8 32#usize) (devices : List Std.U32) : List ℕ :=
  digestBytes program ++ listed (fun d : Std.U32 => le 4 d.val) devices

theorem placed_program_spec (program : Std.Array Std.U8 32#usize) (devices : Slice Std.U32)
    (hs : StreamFits recipe.DOMAIN_PROGRAM_PLACED_V1 (placedBody program devices.val)) :
    recipe.placed_program program devices ⦃ h =>
      DigestOf h recipe.DOMAIN_PROGRAM_PLACED_V1 (placedBody program devices.val) ⦄ := by
  simp only [StreamFits, placedBody, List.length_append] at hs
  unfold recipe.placed_program
  apply WP.spec_bind (new_spec _ (by omega))
  rintro w ⟨h0, hb⟩
  apply WP.spec_bind (wrote_hash w _ (by omega))
  intro w1 h1
  have b1 := h1.2
  apply WP.spec_bind (write_devices_spec w1 devices (by omega))
  intro w2 h2
  apply WP.spec_bind (finish_spec h0 (h1.trans h2))
  rintro ⟨a, n⟩ ha
  simp only [Std.uncurry_apply_pair, WP.spec_ok]
  exact ha

/-- Two placed programs' keys: one exactly where the program and the devices, in their order, are. -/
theorem placed_program_keys (program program' : Std.Array Std.U8 32#usize)
    (devices devices' : Slice Std.U32)
    (hs : StreamFits recipe.DOMAIN_PROGRAM_PLACED_V1 (placedBody program devices.val))
    (hs' : StreamFits recipe.DOMAIN_PROGRAM_PLACED_V1 (placedBody program' devices'.val)) :
    recipe.placed_program program devices ⦃ h => recipe.placed_program program' devices' ⦃ h' =>
      KeyedBy (program = program' ∧ devices = devices') h h' ⦄ ⦄ :=
  WP.spec_mono (placed_program_spec program devices hs) fun _ h =>
    WP.spec_mono (placed_program_spec program' devices' hs') fun _ h' =>
      keyedBy_of_body h h' ⟨fun ⟨h1, h2⟩ => by rw [h1, h2], fun he => by
        have h1 := (dHash.pair dU32.lists).injective (a := (program, devices.val))
          (b := (program', devices'.val)) ⟨trivial, listFits devices fun _ _ => trivial⟩
          ⟨trivial, listFits devices' fun _ _ => trivial⟩ he
        simpa only [Prod.mk.injEq, slice_val_inj] using h1⟩

/-! ## Program bindings -/

def bindingBody (r : keys.ProgramBindingRecipe) (untold options : List (String × String)) : List ℕ :=
  strEnc r.program_text_digest ++ (strEnc r.in_tree_digest ++ (strEnc r.out_tree_digest ++
    (listed textEnc r.arg_types.val ++ (listed entryEnc untold ++ (listed entryEnc options ++
      listed textEnc r.hoisted_constant_digests.val)))))

/-- A program binding's recipe as Rust can hold it, its stream countable in a `u64` and its sorts'
comparisons in a `usize`. -/
structure BindingFits (r : keys.ProgramBindingRecipe) : Prop where
  args : ∀ s ∈ r.arg_types.val, TextFits s
  untold : ∀ e ∈ r.untold_attrs.val, EntryFits e
  options : ∀ e ∈ r.compiler_options.val, EntryFits e
  constants : ∀ s ∈ r.hoisted_constant_digests.val, TextFits s
  untold_sort : heapCost r.untold_attrs.val.length ≤ Usize.max
  options_sort : heapCost r.compiler_options.val.length ≤ Usize.max
  stream : StreamFits recipe.DOMAIN_PROGRAM_BINDING_V1
    (bindingBody r r.untold_attrs.val r.compiler_options.val)

/-- No attribute and no option is named twice. -/
def BindingOk (r : keys.ProgramBindingRecipe) : Prop :=
  (r.untold_attrs.val.map (·.1)).Nodup ∧ (r.compiler_options.val.map (·.1)).Nodup

/-- Two program bindings state the same: the attributes and options in any order. -/
def SameBinding (r r' : keys.ProgramBindingRecipe) : Prop :=
  r.program_text_digest = r'.program_text_digest ∧ r.in_tree_digest = r'.in_tree_digest ∧
  r.out_tree_digest = r'.out_tree_digest ∧ r.arg_types = r'.arg_types ∧
  r.untold_attrs.val.Perm r'.untold_attrs.val ∧
  r.compiler_options.val.Perm r'.compiler_options.val ∧
  r.hoisted_constant_digests = r'.hoisted_constant_digests

theorem bindingBody_iff {r r' : keys.ProgramBindingRecipe} (hf : BindingFits r) (hf' : BindingFits r')
    {u o u' o' : List (String × String)} (hu : ByName r.untold_attrs.val u)
    (ho : ByName r.compiler_options.val o) (hu' : ByName r'.untold_attrs.val u')
    (ho' : ByName r'.compiler_options.val o') :
    SameBinding r r' ↔ bindingBody r u o = bindingBody r' u' o' := by
  rw [SameBinding, hu.same hu', ho.same ho']
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7⟩
    simp only [bindingBody, h1, h2, h3, h4, h5, h6, h7]
  · intro he
    have h1 := (dStr.pair (dStr.pair (dStr.pair (dText.lists.pair (dEntry.lists.pair
      (dEntry.lists.pair dText.lists)))))).injective
      (a := (r.program_text_digest, r.in_tree_digest, r.out_tree_digest, r.arg_types.val, u, o,
        r.hoisted_constant_digests.val))
      (b := (r'.program_text_digest, r'.in_tree_digest, r'.out_tree_digest, r'.arg_types.val, u', o',
        r'.hoisted_constant_digests.val))
      ⟨trivial, trivial, trivial, listFits _ hf.args, hu.fits hf.untold, ho.fits hf.options,
        listFits _ hf.constants⟩
      ⟨trivial, trivial, trivial, listFits _ hf'.args, hu'.fits hf'.untold, ho'.fits hf'.options,
        listFits _ hf'.constants⟩ he
    simpa only [Prod.mk.injEq, slice_val_inj] using h1

theorem program_binding_spec (r : keys.ProgramBindingRecipe) (hf : BindingFits r) :
    recipe.program_binding r ⦃ k => match k with
      | .Ok h => BindingOk r ∧ ∃ u o, ByName r.untold_attrs.val u ∧ ByName r.compiler_options.val o ∧
        DigestOf h recipe.DOMAIN_PROGRAM_BINDING_V1 (bindingBody r u o)
      | .Err _ => ¬ BindingOk r ⦄ := by
  have hs := hf.stream
  simp only [StreamFits, bindingBody, List.length_append] at hs
  unfold recipe.program_binding
  apply WP.spec_bind (new_spec _ (by omega))
  rintro w ⟨h0, hb⟩
  apply WP.spec_bind (wrote_str w _ (by omega))
  intro w1 h1
  have b1 := h1.2
  apply WP.spec_bind (wrote_str w1 _ (by omega))
  intro w2 h2
  have b2 := h2.2
  apply WP.spec_bind (wrote_str w2 _ (by omega))
  intro w3 h3
  have b3 := h3.2
  apply WP.spec_bind (write_texts_spec w3 _ hf.args (by omega))
  intro w4 h4
  have b4 := h4.2
  apply WP.spec_bind (write_entries_spec w4 _ hf.untold hf.untold_sort (by omega))
  rintro ⟨e1, w5⟩ h5
  simp only [Std.uncurry_apply_pair]
  cases e1 with
  | some n =>
    simp only [WP.spec_ok]
    exact fun hok => h5 hok.1
  | none =>
    obtain ⟨u, hu, h5⟩ := h5
    have b5 := h5.2
    rw [listed_length_perm _ hu.1] at b5
    dsimp only at h5 b5 ⊢
    apply WP.spec_bind (write_entries_spec w5 _ hf.options hf.options_sort (by omega))
    rintro ⟨e2, w6⟩ h6
    simp only [Std.uncurry_apply_pair]
    cases e2 with
    | some n =>
      simp only [WP.spec_ok]
      exact fun hok => h6 hok.2
    | none =>
      obtain ⟨o, ho, h6⟩ := h6
      have b6 := h6.2
      rw [listed_length_perm _ ho.1] at b6
      dsimp only at h6 b6 ⊢
      apply WP.spec_bind (write_texts_spec w6 _ hf.constants (by omega))
      intro w7 h7
      apply WP.spec_bind (finish_spec h0
        (h1.trans (h2.trans (h3.trans (h4.trans (h5.trans (h6.trans h7)))))))
      rintro ⟨a, n⟩ ha
      simp only [Std.uncurry_apply_pair, WP.spec_ok]
      exact ⟨⟨hu.nodup, ho.nodup⟩, u, o, hu, ho, ha⟩

/-- Two program bindings' keys: each has one exactly where it names nothing twice, and they are one
exactly where the recipes state the same. -/
theorem program_binding_keys (r r' : keys.ProgramBindingRecipe) (hf : BindingFits r)
    (hf' : BindingFits r') :
    recipe.program_binding r ⦃ k => recipe.program_binding r' ⦃ k' => match k, k' with
      | .Ok h, .Ok h' => BindingOk r ∧ BindingOk r' ∧ KeyedBy (SameBinding r r') h h'
      | .Err _, _ => ¬ BindingOk r
      | .Ok _, .Err _ => ¬ BindingOk r' ⦄ ⦄ := by
  apply WP.spec_mono (program_binding_spec r hf)
  intro k hk
  apply WP.spec_mono (program_binding_spec r' hf')
  intro k' hk'
  cases k with
  | Err _ => exact hk
  | Ok h =>
    cases k' with
    | Err _ => exact hk'
    | Ok h' =>
      obtain ⟨h1, u, o, hu, ho, hd⟩ := hk
      obtain ⟨h1', u', o', hu', ho', hd'⟩ := hk'
      exact ⟨h1, h1', keyedBy_of_body hd hd' (bindingBody_iff hf hf' hu ho hu' ho')⟩

/-! ## Rung programs and records -/

/-- No axis is named twice, and each has a size. -/
def MeshOk (mesh : Slice (String × Std.U64)) : Prop :=
  (mesh.val.map (·.1)).Nodup ∧ ∀ a ∈ mesh.val, a.2.val ≠ 0

def rungBody (r : keys.RungProgramRecipe) (versions env : List (String × String)) : List ℕ :=
  le 4 r.record_version.val ++ (strEnc r.traced_digest ++ (listed textEnc r.code_digests.val ++
    (listed (fun s => le 8 (i64Bits s)) r.splits.val ++ (listed axisEnc r.mesh_shape.val ++
      (strEnc r.target_key ++ (listed entryEnc versions ++ (listed entryEnc env ++
        strEnc r.remat_policy)))))))

/-- As `BindingFits`, of a rung program's recipe. -/
structure RungFits (r : keys.RungProgramRecipe) : Prop where
  code : ∀ s ∈ r.code_digests.val, TextFits s
  mesh : ∀ a ∈ r.mesh_shape.val, AxisFits a
  versions : ∀ e ∈ r.runtime_versions.val, EntryFits e
  env : ∀ e ∈ r.allocator_env.val, EntryFits e
  mesh_sort : heapCost r.mesh_shape.val.length ≤ Usize.max
  versions_sort : heapCost r.runtime_versions.val.length ≤ Usize.max
  env_sort : heapCost r.allocator_env.val.length ≤ Usize.max
  stream : StreamFits recipe.DOMAIN_RUNG_PROGRAM_V1
    (rungBody r r.runtime_versions.val r.allocator_env.val)

def RungOk (r : keys.RungProgramRecipe) : Prop :=
  MeshOk r.mesh_shape ∧ (r.runtime_versions.val.map (·.1)).Nodup ∧
    (r.allocator_env.val.map (·.1)).Nodup

/-- Two rung programs state the same: the mesh axes in their order, the runtime versions and
allocator variables in any. -/
def SameRung (r r' : keys.RungProgramRecipe) : Prop :=
  r.record_version = r'.record_version ∧ r.traced_digest = r'.traced_digest ∧
  r.code_digests = r'.code_digests ∧ r.splits = r'.splits ∧ r.mesh_shape = r'.mesh_shape ∧
  r.target_key = r'.target_key ∧ r.runtime_versions.val.Perm r'.runtime_versions.val ∧
  r.allocator_env.val.Perm r'.allocator_env.val ∧ r.remat_policy = r'.remat_policy

theorem rungBody_iff {r r' : keys.RungProgramRecipe} (hf : RungFits r) (hf' : RungFits r')
    {v e v' e' : List (String × String)} (hv : ByName r.runtime_versions.val v)
    (he : ByName r.allocator_env.val e) (hv' : ByName r'.runtime_versions.val v')
    (he' : ByName r'.allocator_env.val e') :
    SameRung r r' ↔ rungBody r v e = rungBody r' v' e' := by
  rw [SameRung, hv.same hv', he.same he']
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
    simp only [rungBody, h1, h2, h3, h4, h5, h6, h7, h8, h9]
  · intro hb
    have h1 := (dU32.pair (dStr.pair (dText.lists.pair (dI64.lists.pair (dAxis.lists.pair
      (dStr.pair (dEntry.lists.pair (dEntry.lists.pair dStr)))))))).injective
      (a := (r.record_version, r.traced_digest, r.code_digests.val, r.splits.val, r.mesh_shape.val,
        r.target_key, v, e, r.remat_policy))
      (b := (r'.record_version, r'.traced_digest, r'.code_digests.val, r'.splits.val,
        r'.mesh_shape.val, r'.target_key, v', e', r'.remat_policy))
      ⟨trivial, trivial, listFits _ hf.code, listFits _ fun _ _ => trivial, listFits _ hf.mesh,
        trivial, hv.fits hf.versions, he.fits hf.env, trivial⟩
      ⟨trivial, trivial, listFits _ hf'.code, listFits _ fun _ _ => trivial, listFits _ hf'.mesh,
        trivial, hv'.fits hf'.versions, he'.fits hf'.env, trivial⟩ hb
    simpa only [Prod.mk.injEq, slice_val_inj] using h1

theorem rung_program_spec (r : keys.RungProgramRecipe) (hf : RungFits r) :
    recipe.rung_program r ⦃ k => match k with
      | .Ok h => RungOk r ∧ ∃ v e, ByName r.runtime_versions.val v ∧ ByName r.allocator_env.val e ∧
        DigestOf h recipe.DOMAIN_RUNG_PROGRAM_V1 (rungBody r v e)
      | .Err _ => ¬ RungOk r ⦄ := by
  have hs := hf.stream
  simp only [StreamFits, rungBody, List.length_append] at hs
  unfold recipe.rung_program
  apply WP.spec_bind (new_spec _ (by omega))
  rintro w ⟨h0, hb⟩
  apply WP.spec_bind (wrote_u32 w _ (by omega))
  intro w1 h1
  have b1 := h1.2
  apply WP.spec_bind (wrote_str w1 _ (by omega))
  intro w2 h2
  have b2 := h2.2
  apply WP.spec_bind (write_texts_spec w2 _ hf.code (by omega))
  intro w3 h3
  have b3 := h3.2
  apply WP.spec_bind (write_splits_spec w3 _ (by omega))
  intro w4 h4
  have b4 := h4.2
  apply WP.spec_bind (write_mesh_spec w4 _ (fun a ha => (hf.mesh a ha).1) hf.mesh_sort (by omega))
  rintro ⟨m, w5⟩ h5
  simp only [Std.uncurry_apply_pair]
  cases m with
  | Err f =>
    simp only [Rime.Facts.branch_err, bind_ok, Rime.Facts.from_residual_err, WP.spec_ok]
    exact fun hok => h5 hok.1
  | Ok _ =>
    simp only [Rime.Facts.branch_ok, bind_ok]
    obtain ⟨hm1, hm2, h5⟩ := h5
    dsimp only at h5
    have b5 := h5.2
    apply WP.spec_bind (wrote_str w5 _ (by omega))
    intro w6 h6
    have b6 := h6.2
    apply WP.spec_bind (write_entries_spec w6 _ hf.versions hf.versions_sort (by omega))
    rintro ⟨e1, w7⟩ h7
    simp only [Std.uncurry_apply_pair]
    cases e1 with
    | some n =>
      simp only [WP.spec_ok]
      exact fun hok => h7 hok.2.1
    | none =>
      obtain ⟨v, hv, h7⟩ := h7
      have b7 := h7.2
      rw [listed_length_perm _ hv.1] at b7
      dsimp only at h7 b7 ⊢
      apply WP.spec_bind (write_entries_spec w7 _ hf.env hf.env_sort (by omega))
      rintro ⟨e2, w8⟩ h8
      simp only [Std.uncurry_apply_pair]
      cases e2 with
      | some n =>
        simp only [WP.spec_ok]
        exact fun hok => h8 hok.2.2
      | none =>
        obtain ⟨e, he, h8⟩ := h8
        have b8 := h8.2
        rw [listed_length_perm _ he.1] at b8
        dsimp only at h8 b8 ⊢
        apply WP.spec_bind (wrote_str w8 _ (by omega))
        intro w9 h9
        apply WP.spec_bind (finish_spec h0 (h1.trans (h2.trans (h3.trans (h4.trans (h5.trans
          (h6.trans (h7.trans (h8.trans h9)))))))))
        rintro ⟨a, n⟩ ha
        simp only [Std.uncurry_apply_pair, WP.spec_ok]
        exact ⟨⟨⟨hm1, hm2⟩, hv.nodup, he.nodup⟩, v, e, hv, he, ha⟩

/-- Two rung programs' keys. -/
theorem rung_program_keys (r r' : keys.RungProgramRecipe) (hf : RungFits r) (hf' : RungFits r') :
    recipe.rung_program r ⦃ k => recipe.rung_program r' ⦃ k' => match k, k' with
      | .Ok h, .Ok h' => RungOk r ∧ RungOk r' ∧ KeyedBy (SameRung r r') h h'
      | .Err _, _ => ¬ RungOk r
      | .Ok _, .Err _ => ¬ RungOk r' ⦄ ⦄ := by
  apply WP.spec_mono (rung_program_spec r hf)
  intro k hk
  apply WP.spec_mono (rung_program_spec r' hf')
  intro k' hk'
  cases k with
  | Err _ => exact hk
  | Ok h =>
    cases k' with
    | Err _ => exact hk'
    | Ok h' =>
      obtain ⟨h1, v, e, hv, he, hd⟩ := hk
      obtain ⟨h1', v', e', hv', he', hd'⟩ := hk'
      exact ⟨h1, h1', keyedBy_of_body hd hd' (rungBody_iff hf hf' hv he hv' he')⟩

def recordBody (r : keys.RungRecordRecipe) (limits : List (List ℕ)) : List ℕ :=
  digestBytes r.program ++ (listed lenPrefixed limits ++ listed textEnc r.xla_flags.val)

/-- As `BindingFits`, of a rung record's recipe. -/
structure RecordFits (r : keys.RungRecordRecipe) : Prop where
  limits : ∀ s ∈ r.device_limits.val, TextFits s
  flags : ∀ s ∈ r.xla_flags.val, TextFits s
  limits_sort : heapCost r.device_limits.val.length ≤ Usize.max
  stream : StreamFits recipe.DOMAIN_RUNG_RECORD_V1
    (digestBytes r.program ++ (listed textEnc r.device_limits.val ++ listed textEnc r.xla_flags.val))

/-- Two rung records state the same: the device limits as a set, the flags in their order. -/
def SameRecord (r r' : keys.RungRecordRecipe) : Prop :=
  r.program = r'.program ∧ (∀ s, s ∈ r.device_limits.val ↔ s ∈ r'.device_limits.val) ∧
    r.xla_flags = r'.xla_flags

theorem setOf_length {l : List String} {D : List (List ℕ)} (h : SetOf l D) : D.length ≤ l.length := by
  have hne : D.Nodup := h.1.imp fun {a b} hab he => by
    rw [he, lexLt_irrefl] at hab
    exact absurd hab (by decide)
  have h1 : D ⊆ l.map textBytes := fun t ht => by
    obtain ⟨s, hs, he⟩ := (h.2 t).mp ht
    exact List.mem_map.mpr ⟨s, hs, he⟩
  have h2 := (List.subperm_of_subset hne h1).length_le
  rwa [List.length_map] at h2

theorem setOf_fits {l : Slice String} (hl : ∀ s ∈ l.val, TextFits s) {D : List (List ℕ)}
    (h : SetOf l.val D) : ListFits (fun f : List ℕ => f.length < 256 ^ 8) D := by
  refine ⟨le_trans (setOf_length h) l.property, fun t ht => ?_⟩
  obtain ⟨s, hs, rfl⟩ := (h.2 t).mp ht
  have h1 := usize_bound
  have h2 := hl s hs
  unfold TextFits at h2
  rw [textBytes, List.length_map]
  omega

theorem rung_record_spec (r : keys.RungRecordRecipe) (hf : RecordFits r) :
    recipe.rung_record r ⦃ h => ∃ D, SetOf r.device_limits.val D ∧
      DigestOf h recipe.DOMAIN_RUNG_RECORD_V1 (recordBody r D) ⦄ := by
  have hs := hf.stream
  simp only [StreamFits, List.length_append] at hs
  unfold recipe.rung_record
  apply WP.spec_bind (new_spec _ (by omega))
  rintro w ⟨h0, hb⟩
  dsimp only
  apply WP.spec_bind (wrote_hash w _ (by omega))
  intro w1 h1
  have b1 := h1.2
  apply WP.spec_bind (write_text_set_spec w1 _ hf.limits hf.limits_sort (by omega))
  rintro w2 ⟨D, hD, h2, b2⟩
  apply WP.spec_bind (write_texts_spec w2 _ hf.flags (by omega))
  intro w3 h3
  apply WP.spec_bind (finish_spec h0 (h1.trans (h2.trans h3)))
  rintro ⟨a, n⟩ ha
  simp only [Std.uncurry_apply_pair, WP.spec_ok]
  exact ⟨D, hD, ha⟩

/-- Two rung records' keys. -/
theorem rung_record_keys (r r' : keys.RungRecordRecipe) (hf : RecordFits r) (hf' : RecordFits r') :
    recipe.rung_record r ⦃ h => recipe.rung_record r' ⦃ h' => KeyedBy (SameRecord r r') h h' ⦄ ⦄ := by
  apply WP.spec_mono (rung_record_spec r hf)
  rintro h ⟨D, hD, hd⟩
  apply WP.spec_mono (rung_record_spec r' hf')
  rintro h' ⟨D', hD', hd'⟩
  refine keyedBy_of_body hd hd' ⟨fun ⟨h1, h2, h3⟩ => ?_, fun he => ?_⟩
  · rw [recordBody, recordBody, h1, h3, hD.unique hD' h2]
  · have h1 := (dHash.pair (delimits_field.lists.pair dText.lists)).injective
      (a := (r.program, D, r.xla_flags.val)) (b := (r'.program, D', r'.xla_flags.val))
      ⟨trivial, setOf_fits hf.limits hD, listFits _ hf.flags⟩
      ⟨trivial, setOf_fits hf'.limits hD', listFits _ hf'.flags⟩ he
    simp only [Prod.mk.injEq] at h1
    refine ⟨h1.1, hD.same (by rw [h1.2.1]; exact hD'), slice_val_inj.mpr h1.2.2⟩

/-! ## Ahead-of-time artifacts -/

def aheadBody (r : keys.AheadArtifactRecipe) : List ℕ :=
  strEnc r.generation ++ (le 4 r.device_count.val ++ (listed axisEnc r.mesh_shape.val ++
    (strEnc r.build_target_digest ++ (digestBytes r.program ++
      (optional digestBytes r.kernel_bundle_digest ++ (optional strEnc r.topology_digest ++
        listed textEnc r.xla_flags.val))))))

/-- As `BindingFits`, of an ahead-of-time artifact's recipe. -/
structure AheadFits (r : keys.AheadArtifactRecipe) : Prop where
  mesh : ∀ a ∈ r.mesh_shape.val, AxisFits a
  flags : ∀ s ∈ r.xla_flags.val, TextFits s
  mesh_sort : heapCost r.mesh_shape.val.length ≤ Usize.max
  stream : StreamFits recipe.DOMAIN_AHEAD_ARTIFACT_V1 (aheadBody r)

theorem aheadBody_iff {r r' : keys.AheadArtifactRecipe} (hf : AheadFits r) (hf' : AheadFits r') :
    r = r' ↔ aheadBody r = aheadBody r' := by
  refine ⟨fun h => by rw [h], fun h => ?_⟩
  have h1 := (dStr.pair (dU32.pair (dAxis.lists.pair (dStr.pair (dHash.pair (dHash.option.pair
    (dStr.option.pair dText.lists))))))).injective
    (a := (r.generation, r.device_count, r.mesh_shape.val, r.build_target_digest, r.program,
      r.kernel_bundle_digest, r.topology_digest, r.xla_flags.val))
    (b := (r'.generation, r'.device_count, r'.mesh_shape.val, r'.build_target_digest, r'.program,
      r'.kernel_bundle_digest, r'.topology_digest, r'.xla_flags.val))
    ⟨trivial, trivial, listFits _ hf.mesh, trivial, trivial, fun _ _ => trivial, fun _ _ => trivial,
      listFits _ hf.flags⟩
    ⟨trivial, trivial, listFits _ hf'.mesh, trivial, trivial, fun _ _ => trivial, fun _ _ => trivial,
      listFits _ hf'.flags⟩ h
  simp only [Prod.mk.injEq, ← slice_val_inj] at h1
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := h1
  cases r; cases r'
  simp only [keys.AheadArtifactRecipe.mk.injEq]
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩

theorem ahead_artifact_spec (r : keys.AheadArtifactRecipe) (hf : AheadFits r) :
    recipe.ahead_artifact r ⦃ k => match k with
      | .Ok h => MeshOk r.mesh_shape ∧ DigestOf h recipe.DOMAIN_AHEAD_ARTIFACT_V1 (aheadBody r)
      | .Err _ => ¬ MeshOk r.mesh_shape ⦄ := by
  have hs := hf.stream
  simp only [StreamFits, aheadBody, List.length_append] at hs
  unfold recipe.ahead_artifact
  apply WP.spec_bind (new_spec _ (by omega))
  rintro w ⟨h0, hb⟩
  apply WP.spec_bind (wrote_str w _ (by omega))
  intro w1 h1
  have b1 := h1.2
  apply WP.spec_bind (wrote_u32 w1 _ (by omega))
  intro w2 h2
  have b2 := h2.2
  apply WP.spec_bind (write_mesh_spec w2 _ (fun a ha => (hf.mesh a ha).1) hf.mesh_sort (by omega))
  rintro ⟨m, w3⟩ h3
  simp only [Std.uncurry_apply_pair]
  cases m with
  | Err f =>
    simp only [Rime.Facts.branch_err, bind_ok, Rime.Facts.from_residual_err, WP.spec_ok]
    exact fun hok => h3 hok
  | Ok _ =>
    simp only [Rime.Facts.branch_ok, bind_ok]
    obtain ⟨hm1, hm2, h3⟩ := h3
    dsimp only at h3
    have b3 := h3.2
    apply WP.spec_bind (wrote_str w3 _ (by omega))
    intro w4 h4
    have b4 := h4.2
    apply WP.spec_bind (wrote_hash w4 _ (by omega))
    intro w5 h5
    have b5 := h5.2
    apply WP.spec_bind (write_optional_hash_spec w5 _ (by omega))
    intro w6 h6
    have b6 := h6.2
    apply WP.spec_bind (write_optional_text_spec w6 _ (by omega))
    intro w7 h7
    have b7 := h7.2
    apply WP.spec_bind (write_texts_spec w7 _ hf.flags (by omega))
    intro w8 h8
    apply WP.spec_bind (finish_spec h0 (h1.trans (h2.trans (h3.trans (h4.trans (h5.trans
      (h6.trans (h7.trans h8))))))))
    rintro ⟨a, n⟩ ha
    simp only [Std.uncurry_apply_pair, WP.spec_ok]
    exact ⟨⟨hm1, hm2⟩, ha⟩

/-- Two ahead-of-time artifacts' keys. -/
theorem ahead_artifact_keys (r r' : keys.AheadArtifactRecipe) (hf : AheadFits r)
    (hf' : AheadFits r') :
    recipe.ahead_artifact r ⦃ k => recipe.ahead_artifact r' ⦃ k' => match k, k' with
      | .Ok h, .Ok h' => MeshOk r.mesh_shape ∧ MeshOk r'.mesh_shape ∧ KeyedBy (r = r') h h'
      | .Err _, _ => ¬ MeshOk r.mesh_shape
      | .Ok _, .Err _ => ¬ MeshOk r'.mesh_shape ⦄ ⦄ := by
  apply WP.spec_mono (ahead_artifact_spec r hf)
  intro k hk
  apply WP.spec_mono (ahead_artifact_spec r' hf')
  intro k' hk'
  cases k with
  | Err _ => exact hk
  | Ok h =>
    cases k' with
    | Err _ => exact hk'
    | Ok h' => exact ⟨hk.1, hk'.1, keyedBy_of_body hk.2 hk'.2 (aheadBody_iff hf hf')⟩

/-! ## Lexical references in typed region closures

Each child digest is followed by its capture operands in first-use order.
A local operand is resolved in the *parent's* binder order. A nonlocal
operand is forwarded through that parent's closure, preserving its aval.
-/

def slotBytes (ref : Bool × Std.U32) : List ℕ :=
  (if ref.1 then 2 else 1) :: le 4 ref.2.val

/-- Both branches of the production writer emit the tag and four slot bytes. -/
theorem write_slot_spec (w : framing.DigestWriter) (capture : Bool) (slot : Std.U32)
    (room : w.bytes_written.val + 5 ≤ U64.max) :
    region.write_slot w capture slot ⦃ w' => Wrote w (slotBytes (capture, slot)) w' ⦄ := by
  unfold region.write_slot
  cases capture <;> simp only [Bool.false_eq_true, ↓reduceIte, bind_ok] <;>
    apply WP.spec_bind (wrote_u8 w _ (by omega)) <;>
    intro w1 h1 <;>
    apply WP.spec_mono (wrote_u32 w1 slot (by rw [h1.2, le_length, List.length_singleton]; omega)) <;>
    intro w2 h2 <;> exact h1.trans h2

theorem dSlot : Delimits (fun _ => True) slotBytes := by
  rintro ⟨a, i⟩ ⟨b, j⟩ x y _ _ h
  simp only [slotBytes, List.cons_append, List.cons.injEq] at h
  have e : a = b := by
    have ht := h.1
    cases a <;> cases b <;> simp_all
  obtain ⟨rfl, rfl⟩ := dU32 i j x y trivial trivial h.2
  exact ⟨by rw [e], rfl⟩

/-- For a fixed closed child, the digest followed by its vector of locally
bound captures distinguishes changes in order, repeated uses, and binder slots. -/
theorem closed_capture_identity (digest : Std.Array Std.U8 32#usize)
    (xs ys : List Std.U32) (hx : xs.length < 256 ^ 8) (hy : ys.length < 256 ^ 8) :
    digestBytes digest ++ listed slotBytes (xs.map (fun i => (false, i))) =
      digestBytes digest ++ listed slotBytes (ys.map (fun i => (false, i))) ↔ xs = ys := by
  constructor
  · intro h
    have eq := dSlot.list.injective
      (a := xs.map (fun i => (false, i))) (b := ys.map (fun i => (false, i)))
      ⟨by simpa using hx, fun _ _ => trivial⟩
      ⟨by simpa using hy, fun _ _ => trivial⟩ (List.append_cancel_left h)
    simpa [List.map_map, Function.comp_def] using congrArg (List.map Prod.snd) eq
  · rintro rfl
    rfl

/-- Alpha-renaming both the capture operands and the enclosing environment
does not change their resolved slot stream at any nesting depth. -/
theorem rename_operands {α β : Type} (rename : α → β)
    (bind : α → Bool × Std.U32) (bind' : β → Bool × Std.U32)
    (agree : ∀ v, bind' (rename v) = bind v) (uses : List α) :
    listed slotBytes ((uses.map rename).map bind') = listed slotBytes (uses.map bind) := by
  simp only [List.map_map, Function.comp_def, agree]

end Rime.Canon
