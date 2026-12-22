import Rime.Canon.Schema

/-!
# Encodings that say where they end

An encoding delimits itself (`Delimits`) where, whatever follows two encodings, equal bytes are of
equal values and of equal rests. Integers of a fixed width, length-prefixed fields and digests do;
pairs, options and counted lists of what does do too, so a schema built of these is injective.
-/

namespace Rime.Canon

/-- Equal bytes that begin with encodings of two values of `ok` are of one value and one rest. -/
def Delimits {α : Type} (ok : α → Prop) (enc : α → List ℕ) : Prop :=
  ∀ a b x y, ok a → ok b → enc a ++ x = enc b ++ y → a = b ∧ x = y

theorem Delimits.injective {α : Type} {ok : α → Prop} {enc : α → List ℕ} (h : Delimits ok enc)
    {a b : α} (ha : ok a) (hb : ok b) (he : enc a = enc b) : a = b :=
  (h a b [] [] ha hb (by rw [he])).1

theorem Delimits.mono {α : Type} {ok ok' : α → Prop} {enc : α → List ℕ} (h : Delimits ok enc)
    (hi : ∀ a, ok' a → ok a) : Delimits ok' enc :=
  fun a b x y ha hb he => h a b x y (hi a ha) (hi b hb) he

theorem delimits_le (k : ℕ) : Delimits (fun n => n < 256 ^ k) (le k) := by
  intro a b x y ha hb h
  have h1 := takeLe_le ha x
  rw [h, takeLe_le hb y] at h1
  simp only [Option.some.injEq, Prod.mk.injEq] at h1
  exact ⟨h1.1.symm, h1.2.symm⟩

theorem delimits_field : Delimits (fun f : List ℕ => f.length < 256 ^ 8) lenPrefixed := by
  intro a b x y ha hb h
  have h1 := takeField_lenPrefixed ha x
  rw [h, takeField_lenPrefixed hb y] at h1
  simp only [Option.some.injEq, Prod.mk.injEq] at h1
  exact ⟨h1.1.symm, h1.2.symm⟩

theorem delimits_fixed (n : ℕ) : Delimits (fun f : List ℕ => f.length = n) id := by
  intro a b x y ha hb h
  exact List.append_inj h (ha.trans hb.symm)

theorem Delimits.comap {α β : Type} {ok : α → Prop} {enc : α → List ℕ} (h : Delimits ok enc)
    {f : β → α} (hf : Function.Injective f) : Delimits (fun b => ok (f b)) (fun b => enc (f b)) := by
  intro a b x y ha hb he
  obtain ⟨h1, h2⟩ := h _ _ x y ha hb he
  exact ⟨hf h1, h2⟩

theorem Delimits.pair {α β : Type} {ok1 : α → Prop} {ok2 : β → Prop} {e1 : α → List ℕ}
    {e2 : β → List ℕ} (h1 : Delimits ok1 e1) (h2 : Delimits ok2 e2) :
    Delimits (fun p : α × β => ok1 p.1 ∧ ok2 p.2) (fun p => e1 p.1 ++ e2 p.2) := by
  rintro ⟨a, b⟩ ⟨a', b'⟩ x y ⟨ha, hb⟩ ⟨ha', hb'⟩ h
  simp only [List.append_assoc] at h
  obtain ⟨rfl, h'⟩ := h1 a a' _ _ ha ha' h
  obtain ⟨rfl, h''⟩ := h2 b b' _ _ hb hb' h'
  exact ⟨rfl, h''⟩

/-- Whether there is a value, then it. -/
def optional {α : Type} (enc : α → List ℕ) : Option α → List ℕ
  | none => [0]
  | some a => 1 :: enc a

theorem Delimits.option {α : Type} {ok : α → Prop} {enc : α → List ℕ} (h : Delimits ok enc) :
    Delimits (fun o => ∀ a, o = some a → ok a) (optional enc) := by
  rintro (_ | a) (_ | b) x y ha hb he
  · simp only [optional, List.cons_append, List.nil_append, List.cons.injEq, true_and] at he
    exact ⟨rfl, he⟩
  · simp [optional] at he
  · simp [optional] at he
  · simp only [optional, List.cons_append, List.cons.injEq, true_and] at he
    obtain ⟨rfl, h2⟩ := h a b x y (ha a rfl) (hb b rfl) he
    exact ⟨rfl, h2⟩

/-- How many values there are, then each. -/
def listed {α : Type} (enc : α → List ℕ) (l : List α) : List ℕ :=
  le 8 l.length ++ (l.map enc).flatten

theorem Delimits.list {α : Type} {ok : α → Prop} {enc : α → List ℕ} (h : Delimits ok enc) :
    Delimits (fun l : List α => l.length < 256 ^ 8 ∧ ∀ a ∈ l, ok a) (listed enc) := by
  have key : ∀ (l l' : List α) (x y : List ℕ), l.length = l'.length → (∀ a ∈ l, ok a) →
      (∀ a ∈ l', ok a) → (l.map enc).flatten ++ x = (l'.map enc).flatten ++ y → l = l' ∧ x = y := by
    intro l
    induction l with
    | nil =>
      intro l' x y hl _ _ he
      cases l' with
      | nil => exact ⟨rfl, by simpa using he⟩
      | cons _ _ => simp at hl
    | cons a l ih =>
      intro l' x y hl ha hb he
      cases l' with
      | nil => simp at hl
      | cons b l' =>
        simp only [List.map_cons, List.flatten_cons, List.append_assoc] at he
        obtain ⟨rfl, he1⟩ := h a b _ _ (ha a (by simp)) (hb b (by simp)) he
        obtain ⟨rfl, he2⟩ := ih l' x y (by simpa using hl)
          (fun c hc => ha c (List.mem_cons_of_mem _ hc))
          (fun c hc => hb c (List.mem_cons_of_mem _ hc)) he1
        exact ⟨rfl, he2⟩
  rintro l l' x y ⟨hl, ha⟩ ⟨hl', hb⟩ he
  simp only [listed, List.append_assoc] at he
  obtain ⟨hlen, he1⟩ := delimits_le 8 _ _ _ _ hl hl' he
  exact key l l' x y hlen ha hb he1

/-- A list's encoding is as long in any order. -/
theorem listed_length_perm {α : Type} (enc : α → List ℕ) {l l' : List α} (h : l.Perm l') :
    (listed enc l).length = (listed enc l').length := by
  simp only [listed, List.length_append, le_length, (h.map enc).flatten.length_eq]

end Rime.Canon
