import Rime.Canon.Frame

/-!
# The canonicalization's production schemas, decoded

Each digest the canonicalization takes hashes one fixed schema after its domain
(`lenPrefixed domain`): a child tag (a bottom-up hash, a cyclic node's own fields, or a map entry's
two tags), a node body (a discriminator's or bottom-up hash's: kind, payload, then its children's
32-byte digests), the cyclic document (its node count, then each node's ordinal, kind, payload and
children, each a back-reference ordinal or a bottom-up hash) and a cyclic root (the document's
digest and an ordinal). For each, the fields are decoded from the bytes, so equal streams have
equal fields; no property of the hash is assumed.
-/

namespace Rime.Canon

/-- Splits off `k` bytes. -/
def takeBytes (k : ℕ) (bs : List ℕ) : Option (List ℕ × List ℕ) :=
  if k ≤ bs.length then some (bs.take k, bs.drop k) else none

theorem takeBytes_append {l : List ℕ} {k : ℕ} (h : l.length = k) (rest : List ℕ) :
    takeBytes k (l ++ rest) = some (l, rest) := by
  subst h
  simp [takeBytes]

/-- Splits off `k` 32-byte digests. -/
def takeHashes : ℕ → List ℕ → Option (List (List ℕ) × List ℕ)
  | 0, bs => some ([], bs)
  | k + 1, bs => match takeBytes 32 bs with
    | some (h, r) => match takeHashes k r with
      | some (hs, r') => some (h :: hs, r')
      | none => none
    | none => none

theorem takeHashes_flatten {hs : List (List ℕ)} (h32 : ∀ h ∈ hs, h.length = 32)
    (rest : List ℕ) : takeHashes hs.length (hs.flatten ++ rest) = some (hs, rest) := by
  induction hs with
  | nil => rfl
  | cons h hs ih =>
    simp only [List.length_cons, List.flatten_cons, List.append_assoc, takeHashes]
    rw [takeBytes_append (h32 h (by simp))]
    dsimp only
    rw [ih (fun h' hh' => h32 h' (by simp [hh']))]

/-! ## Node bodies (discriminators and bottom-up hashes) -/

/-- A node's kind, payload and child count, then its children's 32-byte digests. -/
def nodeBody (kind : ℕ) (payload : List ℕ) (kids : List (List ℕ)) : List ℕ :=
  kind :: (lenPrefixed payload ++ (le 8 kids.length ++ kids.flatten))

def decodeNode : List ℕ → Option (ℕ × List ℕ × List (List ℕ))
  | [] => none
  | kind :: rest => match takeField rest with
    | some (payload, r1) => match takeLe 8 r1 with
      | some (deg, r2) => match takeHashes deg r2 with
        | some (kids, []) => some (kind, payload, kids)
        | _ => none
      | none => none
    | none => none

theorem decodeNode_nodeBody {kind : ℕ} {payload : List ℕ} {kids : List (List ℕ)}
    (hp : payload.length < 256 ^ 8) (hk : kids.length < 256 ^ 8)
    (h32 : ∀ h ∈ kids, h.length = 32) :
    decodeNode (nodeBody kind payload kids) = some (kind, payload, kids) := by
  simp only [nodeBody, decodeNode, takeField_lenPrefixed hp, takeLe_le hk]
  rw [← List.append_nil kids.flatten, takeHashes_flatten h32]

theorem nodeBody_injective {k k' : ℕ} {p p' : List ℕ} {ks ks' : List (List ℕ)}
    (hp : p.length < 256 ^ 8) (hk : ks.length < 256 ^ 8) (h32 : ∀ h ∈ ks, h.length = 32)
    (hp' : p'.length < 256 ^ 8) (hk' : ks'.length < 256 ^ 8) (h32' : ∀ h ∈ ks', h.length = 32)
    (heq : nodeBody k p ks = nodeBody k' p' ks') : k = k' ∧ p = p' ∧ ks = ks' := by
  have h := decodeNode_nodeBody (kind := k) hp hk h32
  rw [heq, decodeNode_nodeBody hp' hk' h32'] at h
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  exact ⟨h.1.symm, h.2.1.symm, h.2.2.symm⟩

/-! ## Child tags -/

/-- A child's tag fields: its bottom-up hash, its own fields where it reaches a cycle, or a map
entry's key and value tags. -/
inductive ChildTag
  | acyclic (h : List ℕ)
  | cyclic (kind : ℕ) (payload : List ℕ) (deg : ℕ)
  | pair (kt vt : List ℕ)
  deriving DecidableEq

def ChildTag.body : ChildTag → List ℕ
  | .acyclic h => 0 :: h
  | .cyclic kind payload deg => 1 :: kind :: (lenPrefixed payload ++ le 8 deg)
  | .pair kt vt => 2 :: (kt ++ vt)

/-- The fields' widths. -/
def ChildTag.Ok : ChildTag → Prop
  | .acyclic h => h.length = 32
  | .cyclic _ payload deg => payload.length < 256 ^ 8 ∧ deg < 256 ^ 8
  | .pair kt vt => kt.length = 32 ∧ vt.length = 32

def ChildTag.decode : List ℕ → Option ChildTag
  | 0 :: rest => if rest.length = 32 then some (.acyclic rest) else none
  | 1 :: kind :: rest => match takeField rest with
    | some (payload, r1) => match takeLe 8 r1 with
      | some (deg, []) => some (.cyclic kind payload deg)
      | _ => none
    | none => none
  | 2 :: rest => if rest.length = 64 then some (.pair (rest.take 32) (rest.drop 32)) else none
  | _ => none

theorem ChildTag.decode_body (x : ChildTag) (h : x.Ok) : ChildTag.decode x.body = some x := by
  cases x with
  | acyclic hh => simp [ChildTag.body, ChildTag.decode, show hh.length = 32 from h]
  | cyclic kind payload deg =>
    obtain ⟨hp, hd⟩ := h
    simp only [ChildTag.body, ChildTag.decode, takeField_lenPrefixed hp]
    rw [← List.append_nil (le 8 deg), takeLe_le hd]
  | pair kt vt =>
    obtain ⟨h1, h2⟩ := h
    simp [ChildTag.body, ChildTag.decode, h1, h2, List.take_left' h1, List.drop_left' h1]

theorem ChildTag.body_injective {x y : ChildTag} (hx : x.Ok) (hy : y.Ok)
    (heq : x.body = y.body) : x = y := by
  have h := ChildTag.decode_body x hx
  rw [heq, ChildTag.decode_body y hy] at h
  exact (Option.some.inj h).symm

/-! ## The cyclic document -/

/-- A document node's child: a back-reference to a cyclic node's ordinal, or a bottom-up hash. -/
inductive DocKid
  | back (ord : ℕ)
  | hash (h : List ℕ)
  deriving DecidableEq

def DocKid.body : DocKid → List ℕ
  | .back ord => 1 :: le 4 ord
  | .hash h => 0 :: h

def DocKid.Ok : DocKid → Prop
  | .back ord => ord < 256 ^ 4
  | .hash h => h.length = 32

def takeKid : List ℕ → Option (DocKid × List ℕ)
  | 1 :: rest => match takeLe 4 rest with
    | some (ord, r) => some (.back ord, r)
    | none => none
  | 0 :: rest => match takeBytes 32 rest with
    | some (h, r) => some (.hash h, r)
    | none => none
  | _ => none

theorem takeKid_body (x : DocKid) (h : x.Ok) (rest : List ℕ) :
    takeKid (x.body ++ rest) = some (x, rest) := by
  cases x with
  | back ord => simp [DocKid.body, takeKid, takeLe_le (show ord < 256 ^ 4 from h)]
  | hash hh => simp [DocKid.body, takeKid, takeBytes_append (show hh.length = 32 from h)]

def takeKids : ℕ → List ℕ → Option (List DocKid × List ℕ)
  | 0, bs => some ([], bs)
  | k + 1, bs => match takeKid bs with
    | some (x, r) => match takeKids k r with
      | some (xs, r') => some (x :: xs, r')
      | none => none
    | none => none

theorem takeKids_body {xs : List DocKid} (h : ∀ x ∈ xs, x.Ok) (rest : List ℕ) :
    takeKids xs.length ((xs.map DocKid.body).flatten ++ rest) = some (xs, rest) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons, List.map_cons, List.flatten_cons, List.append_assoc, takeKids]
    rw [takeKid_body x (h x (by simp))]
    dsimp only
    rw [ih (fun y hy => h y (by simp [hy]))]

/-- A document node: its ordinal, kind, payload and children. -/
structure DocNode where
  ord : ℕ
  kind : ℕ
  payload : List ℕ
  kids : List DocKid
  deriving DecidableEq

def DocNode.body (x : DocNode) : List ℕ :=
  le 4 x.ord ++ x.kind :: (lenPrefixed x.payload ++ (le 8 x.kids.length ++
    (x.kids.map DocKid.body).flatten))

def DocNode.Ok (x : DocNode) : Prop :=
  x.ord < 256 ^ 4 ∧ x.payload.length < 256 ^ 8 ∧ x.kids.length < 256 ^ 8 ∧ ∀ k ∈ x.kids, k.Ok

def takeDocNode (bs : List ℕ) : Option (DocNode × List ℕ) :=
  match takeLe 4 bs with
  | some (ord, kind :: r1) => match takeField r1 with
    | some (payload, r2) => match takeLe 8 r2 with
      | some (m, r3) => match takeKids m r3 with
        | some (kids, r4) => some (⟨ord, kind, payload, kids⟩, r4)
        | none => none
      | none => none
    | none => none
  | _ => none

theorem takeDocNode_body (x : DocNode) (h : x.Ok) (rest : List ℕ) :
    takeDocNode (x.body ++ rest) = some (x, rest) := by
  obtain ⟨ord, kind, payload, kids⟩ := x
  obtain ⟨ho, hp, hk, hkids⟩ := h
  simp only [DocNode.body, takeDocNode, List.append_assoc, List.cons_append, takeLe_le ho,
    takeField_lenPrefixed hp, takeLe_le hk, takeKids_body hkids]

def takeDocNodes : ℕ → List ℕ → Option (List DocNode × List ℕ)
  | 0, bs => some ([], bs)
  | k + 1, bs => match takeDocNode bs with
    | some (x, r) => match takeDocNodes k r with
      | some (xs, r') => some (x :: xs, r')
      | none => none
    | none => none

theorem takeDocNodes_body {xs : List DocNode} (h : ∀ x ∈ xs, x.Ok) (rest : List ℕ) :
    takeDocNodes xs.length ((xs.map DocNode.body).flatten ++ rest) = some (xs, rest) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons, List.map_cons, List.flatten_cons, List.append_assoc,
      takeDocNodes]
    rw [takeDocNode_body x (h x (by simp))]
    dsimp only
    rw [ih (fun y hy => h y (by simp [hy]))]

/-- The cyclic document's body: its node count, then each node. -/
def docBody (nodes : List DocNode) : List ℕ :=
  le 8 nodes.length ++ (nodes.map DocNode.body).flatten

def decodeDoc (bs : List ℕ) : Option (List DocNode) :=
  match takeLe 8 bs with
  | some (cnt, r) => match takeDocNodes cnt r with
    | some (nodes, []) => some nodes
    | _ => none
  | none => none

theorem decodeDoc_body {nodes : List DocNode} (hn : nodes.length < 256 ^ 8)
    (h : ∀ x ∈ nodes, x.Ok) : decodeDoc (docBody nodes) = some nodes := by
  simp only [docBody, decodeDoc, takeLe_le hn]
  rw [← List.append_nil (List.map DocNode.body nodes).flatten, takeDocNodes_body h]

theorem docBody_injective {xs ys : List DocNode} (hxn : xs.length < 256 ^ 8)
    (hx : ∀ x ∈ xs, x.Ok) (hyn : ys.length < 256 ^ 8) (hy : ∀ y ∈ ys, y.Ok)
    (heq : docBody xs = docBody ys) : xs = ys := by
  have h := decodeDoc_body hxn hx
  rw [heq, decodeDoc_body hyn hy] at h
  exact (Option.some.inj h).symm

/-! ## Cyclic roots and domains -/

/-- A cyclic root's body: the document's digest and the root's ordinal. -/
def rootBody (doc : List ℕ) (ord : ℕ) : List ℕ := doc ++ le 4 ord

theorem rootBody_injective {d d' : List ℕ} {o o' : ℕ} (hd : d.length = 32) (hd' : d'.length = 32)
    (ho : o < 256 ^ 4) (ho' : o' < 256 ^ 4) (heq : rootBody d o = rootBody d' o') :
    d = d' ∧ o = o' := by
  have h1 : takeBytes 32 (rootBody d o) = some (d, le 4 o) := takeBytes_append hd _
  rw [heq, rootBody, takeBytes_append hd'] at h1
  simp only [Option.some.injEq, Prod.mk.injEq] at h1
  obtain ⟨hdd, hle⟩ := h1
  refine ⟨hdd.symm, ?_⟩
  have := congrArg unle hle
  rwa [unle_le_of_lt ho', unle_le_of_lt ho, eq_comm] at this

/-- A digest's stream: its domain, length-prefixed, then its body. -/
def framed (domain body : List ℕ) : List ℕ := lenPrefixed domain ++ body

/-- Streams of different domains differ; of one domain, their bodies are equal. -/
theorem framed_injective {d d' b b' : List ℕ} (hd : d.length < 256 ^ 8) (hd' : d'.length < 256 ^ 8)
    (heq : framed d b = framed d' b') : d = d' ∧ b = b' := by
  have h := takeField_lenPrefixed hd b
  rw [show lenPrefixed d ++ b = framed d b from rfl, heq, framed,
    takeField_lenPrefixed hd' b'] at h
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  exact ⟨h.1.symm, h.2.symm⟩

end Rime.Canon
