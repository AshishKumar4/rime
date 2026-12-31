import Lean
import NV.Formal.Cand
import NV.Formal.RunEvents
import Rime.Semantics.GraphToTiled

/-!
# Layer 2 Refinement: `TiledProgram -> NV.PTX` (`Rime.Semantics.TiledToPtx`)

Formalizes the concrete lowering from device-agnostic `TiledProg UInt64` (`elementwise2d`,
`rowReduce`, `rmsNorm`, `gemm2d`) into executable multi-CTA `NV.Formal.Program`s over pinned
`NV.Formal.Outcomes` (`nvgpu-lean`), and proves `RefinesTiledToPtx` directly against the PTX
memory consistency model (`NV.PTX.Execution.consistent`, `NV.Uniform`, `Candidate.IsFinal`):

- **Byte-exact PTX load/store lowering (`ldWordReq`, `stWordReq`, `ptxStep`, `buildPtxProgram`):**
  every CTA `(rx, ry, rz)` evaluates `prog.gridRemap.eval`, resolves its tile window from
  `prog.tileMaps`, lowers every owned element's input reads into 4-byte global `ld.weak` requests,
  computes the element result in registers, and lowers the output write into 4-byte global
  `st.weak` requests.
- **Master NV-memory-model theorems (`buildPtx_exists_done`, `buildPtx_done_exact`,
  `buildPtx_no_fault`, `buildPtx_no_unsupported`):**
  for ANY multi-CTA lowered task schedule whose 8-byte aligned global read and write addresses
  satisfy read/write disjointness and pairwise write/write disjointness:
  1. Non-vacuous progress: `∃ m', NV.Formal.Outcomes P (.done m')`,
  2. Exact global memory agreement: EVERY consistent `.done m'` writes the exact `UInt64` value
     at every owned `writeAddr` (via `NV.Formal.Candidate.source` + `Candidate.IsFinal`),
  3. Zero faults (`¬ NV.Formal.Outcomes P (.fault msg)`), and
  4. Zero unsupported outcomes (`¬ NV.Formal.Outcomes P (.unsupported msg)`, via global 4-byte
     alignment proving `NV.Uniform`).
- **Per-family Layer 2 theorems + full end-to-end `StableHLO/RimeGraph -> NV.SASS` composition:**
  `lowerElementwise_refines_ptx`, `lowerRowReduce_refines_ptx`, `lowerRmsNorm_refines_ptx`,
  `lowerGemm_refines_ptx`, `graph_to_sass_elementwise_equiv`, `graph_to_sass_rmsnorm_equiv`,
  and `graph_to_sass_gemm_equiv`.
-/

namespace Rime.Semantics

open NV NV.PTX NV.Formal

/-! ## 1. 32-bit/64-bit little-endian byte bridge (`NV.wordBytes` ↔ `Rime.Semantics.readLeNat`) -/

/-- Combine low and high 32-bit words into one `UInt64`. -/
def combineU32 (lo hi : UInt32) : UInt64 :=
  UInt64.ofNat (lo.toNat + 2 ^ 32 * hi.toNat)

/-- Low 32-bit word of a `UInt64`. -/
def loU32 (v : UInt64) : UInt32 := v.toUInt32

/-- High 32-bit word of a `UInt64`. -/
def hiU32 (v : UInt64) : UInt32 := (v >>> 32).toUInt32

theorem combineU32_lo_hi (v : UInt64) : combineU32 (loU32 v) (hiU32 v) = v := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  have hv : v.toNat < 2 ^ 64 := v.toNat_lt
  have hlo : (loU32 v).toNat = v.toNat % 2 ^ 32 := by
    rw [loU32, UInt64.toNat_toUInt32]
  have hhi : (hiU32 v).toNat = v.toNat / 2 ^ 32 := by
    rw [hiU32, UInt64.toNat_toUInt32, UInt64.toNat_shiftRight]
    simp only [Nat.shiftRight_eq_div_pow]
    have hdiv : v.toNat / 2 ^ 32 < 2 ^ 32 := by omega
    exact Nat.mod_eq_of_lt hdiv
  simp only [combineU32, UInt64.toNat_toBitVec]
  rw [hlo, hhi]
  have hrec : v.toNat % 2 ^ 32 + 2 ^ 32 * (v.toNat / 2 ^ 32) = v.toNat := by
    rw [Nat.add_comm]; exact Nat.div_add_mod v.toNat (2 ^ 32)
  rw [hrec]; simp only [UInt64.ofNat, UInt64.toNat, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt hv

theorem readLeNat_add (mem : GlobalMem) (addr a b : Nat) :
    readLeNat mem addr (a + b) = readLeNat mem addr a + 256 ^ a * readLeNat mem (addr + a) b := by
  induction a generalizing addr with
  | zero => simp [readLeNat]
  | succ a ih =>
    have hadd : addr + 1 + a = addr + (a + 1) := by omega
    rw [show a + 1 + b = (a + b).succ by omega]
    simp only [readLeNat, ih (addr + 1), hadd, Nat.pow_succ]
    ring

theorem readLeNat_four_lt (mem : GlobalMem) (addr : Nat) : readLeNat mem addr 4 < 2 ^ 32 := by
  have h0 : (mem addr).toNat < 256 := (mem _).toNat_lt
  have h1 : (mem (addr + 1)).toNat < 256 := (mem _).toNat_lt
  have h2 : (mem (addr + 1 + 1)).toNat < 256 := (mem _).toNat_lt
  have h3 : (mem (addr + 1 + 1 + 1)).toNat < 256 := (mem _).toNat_lt
  simp only [readLeNat]
  omega

/-- Initial NV memory lifting flat global byte memory `initG` to `Loc → UInt8`. -/
def initLocMem (initG : GlobalMem) : NV.Loc → UInt8 :=
  fun l => if l.space == .global && l.owner == 0 then initG l.addr else 0

theorem readLeNat_eq_leNat_initBytes (initG : GlobalMem) (addr k : Nat) :
    NV.leNat (NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := addr }, k)) =
      readLeNat initG addr k := by
  induction k generalizing addr with
  | zero => simp [NV.initBytes, NV.leNat, readLeNat]
  | succ k ih =>
    have hstep :
        NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := addr }, k + 1) =
          initG addr :: NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := addr + 1 }, k) := by
      simp only [NV.initBytes, initLocMem, List.range_succ_eq_map, List.map_cons, List.map_map,
        Nat.add_zero, beq_self_eq_true, Bool.and_self, ↓reduceIte]
      congr 1
      apply List.map_congr_left
      intro i _
      simp only [Function.comp_def]
      congr 1
      omega
    rw [hstep, NV.leNat, List.foldr_cons, readLeNat]
    exact congrArg (fun x => (initG addr).toNat + 256 * x) (ih (addr + 1))

theorem readLeNat_of_wordBytes {mem : GlobalMem} {addr : Nat} {w : UInt32}
    (hb : ∀ j < 4, mem (addr + j) = (NV.wordBytes w).getD j 0) :
    readLeNat mem addr 4 = w.toNat := by
  have h0 := hb 0 (by omega)
  have h1 := hb 1 (by omega)
  have h2 := hb 2 (by omega)
  have h3 := hb 3 (by omega)
  have hw := w.toNat_lt
  simp only [Nat.add_zero, NV.wordBytes, List.getD_cons_zero, List.getD_cons_succ] at h0 h1 h2 h3
  simp only [readLeNat, h0, h1, h2, h3, Nat.toUInt8, UInt8.toNat_ofNat']
  omega

theorem readLeNat_eight_of_words {mem : GlobalMem} {addr : Nat} {v : UInt64}
    (hlo : ∀ j < 4, mem (addr + j) = (NV.wordBytes (loU32 v)).getD j 0)
    (hhi : ∀ j < 4, mem (addr + 4 + j) = (NV.wordBytes (hiU32 v)).getD j 0) :
    UInt64.ofNat (readLeNat mem addr 8) = v := by
  have h8 : readLeNat mem addr 8 = readLeNat mem addr 4 + 2 ^ 32 * readLeNat mem (addr + 4) 4 := by
    simpa [show (256 ^ 4 : Nat) = 2 ^ 32 by decide] using readLeNat_add mem addr 4 4
  rw [h8, readLeNat_of_wordBytes hlo, readLeNat_of_wordBytes hhi]
  exact combineU32_lo_hi v

/-- Reads a single 64-bit little-endian word from `initG` at byte address `addr`. -/
def readU64 (initG : GlobalMem) (addr : Nat) : UInt64 :=
  UInt64.ofNat (readLeNat initG addr 8)

theorem combineU32_from_initG (initG : GlobalMem) (addr : Nat) :
    combineU32
      (UInt32.ofNat (readLeNat initG addr 4))
      (UInt32.ofNat (readLeNat initG (addr + 4) 4)) =
      readU64 initG addr := by
  have hlo := readLeNat_four_lt initG addr
  have hhi := readLeNat_four_lt initG (addr + 4)
  have h8 : readLeNat initG addr 8 = readLeNat initG addr 4 + 2 ^ 32 * readLeNat initG (addr + 4) 4 := by
    simpa [show (256 ^ 4 : Nat) = 2 ^ 32 by decide] using readLeNat_add initG addr 4 4
  simp only [combineU32, readU64, h8, UInt32.ofNat, UInt32.toNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hlo, Nat.mod_eq_of_lt hhi]

/-! ## 2. Concrete PTX 32-bit global load/store thread machine over `NV.Formal.Program` -/

/-- Plain 4-byte weak global `ld.global.u32` request at byte address `addr`. -/
def ldWordReq (addr : Nat) : NV.Req :=
  { space := .global, op := .ld, bytes := 4, sem := .weak, scope := .thread, proxy := .generic,
    addrs := #[some (UInt64.ofNat addr)], data := #[] }

/-- Plain 4-byte weak global `st.global.u32` request writing `w` at byte address `addr`. -/
def stWordReq (addr : Nat) (w : UInt32) : NV.Req :=
  { space := .global, op := .st, bytes := 4, sem := .weak, scope := .thread, proxy := .generic,
    addrs := #[some (UInt64.ofNat addr)], data := #[w] }

theorem ldWordReq_pieces (addr : Nat) :
    (ldWordReq addr).pieces = [{ write := false, off := 0, size := 4, rmwRead := false }] := by
  simp [ldWordReq, NV.Req.pieces, NV.Req.granule, NV.Req.strong]

theorem stWordReq_pieces (addr : Nat) (w : UInt32) :
    (stWordReq addr w).pieces = [{ write := true, off := 0, size := 4, rmwRead := false }] := by
  simp [stWordReq, NV.Req.pieces, NV.Req.granule, NV.Req.strong]

theorem ldWordReq_readLen (addr : Nat) : (ldWordReq addr).readLen = 4 := by
  rw [NV.Req.readLen, ldWordReq_pieces]; rfl

theorem stWordReq_readLen (addr : Nat) (w : UInt32) : (stWordReq addr w).readLen = 0 := by
  rw [NV.Req.readLen, stWordReq_pieces]; rfl

theorem ldWordReq_unsupported (addr : Nat) (rd : Nat → List UInt8) :
    (ldWordReq addr).unsupported rd = false := by
  simp [NV.Req.unsupported, ldWordReq, NV.MemOp.writes]

theorem stWordReq_unsupported (addr : Nat) (w : UInt32) (rd : Nat → List UInt8) :
    (stWordReq addr w).unsupported rd = false := by
  simp [NV.Req.unsupported, stWordReq]

theorem ldWordReq_resp_word (addr : Nat) (rd : Nat → List UInt8) (hlen : (rd 0).length = 4) :
    ((ldWordReq addr).resp rd).getD 0 0 = UInt32.ofNat (NV.leNat (rd 0)) := by
  cases h : rd 0 with
  | nil => simp [h] at hlen
  | cons b0 bs0 =>
    cases bs0 with
    | nil => simp [h] at hlen
    | cons b1 bs1 =>
      cases bs1 with
      | nil => simp [h] at hlen
      | cons b2 bs2 =>
        cases bs2 with
        | nil => simp [h] at hlen
        | cons b3 bs3 =>
          cases bs3 with
          | nil =>
            simp [NV.Req.resp, NV.Req.laneResp, ldWordReq, NV.MemOp.returns, NV.words, NV.toWords, h]
          | cons _ _ => simp [h] at hlen

theorem stWordReq_written (addr : Nat) (w : UInt32) (rd : List UInt8) :
    (stWordReq addr w).written 0 { write := true, off := 0, size := 4, rmwRead := false } rd =
      some (NV.wordBytes w) := by
  have h1 : (stWordReq addr w).operands 0 = [w] := by
    simp [NV.Req.operands, stWordReq, NV.words]
  have h2 : (stWordReq addr w).storeBytes 0 = NV.wordBytes w := by
    rw [NV.Req.storeBytes, h1]
    simp [NV.toBytes, NV.wordBytes, stWordReq]
  have hwr : (stWordReq addr w).written 0 { write := true, off := 0, size := 4, rmwRead := false } rd =
      some ((stWordReq addr w).storeSlice 0 0 4) := rfl
  rw [hwr, NV.Req.storeSlice_eq, h2]
  have hlen : (NV.wordBytes w).length = 4 := by simp [NV.wordBytes]
  simp [List.extract, hlen]

/-- One lowered output-element task inside a CTA: reads `reads` (64-bit global addresses),
evaluates `compute` in registers, and stores the 64-bit result to `writeAddr`. -/
structure LoweredTask where
  reads : List Nat
  compute : List UInt64 → UInt64
  writeAddr : Nat

/-- Execution phase of a single `LoweredTask` on a PTX thread. -/
inductive TaskPhase where
  | loadLo (remReads : List Nat) (acc : List UInt64)
  | loadHi (addr : Nat) (remReads : List Nat) (lo : UInt32) (acc : List UInt64)
  | storeLo (val : UInt64)
  | storeHi (val : UInt64)

/-- Thread state executing a CTA's lowered task list. -/
structure PtxState where
  cur : Option (LoweredTask × TaskPhase)
  rest : List LoweredTask

/-- Concrete PTX step function emitting weak 32-bit global loads/stores and exiting cleanly. -/
def ptxStep : PtxState → NV.Effect PtxState
  | ⟨none, []⟩ => .exit
  | ⟨none, t :: ts⟩ => .next ⟨some (t, .loadLo t.reads []), ts⟩
  | ⟨some (t, .loadLo [] acc), ts⟩ => .next ⟨some (t, .storeLo (t.compute acc.reverse)), ts⟩
  | ⟨some (t, .loadLo (a :: as) acc), ts⟩ =>
    .mem (fun _ => ldWordReq a) ⟨none, ts⟩
      (fun resp _ => ⟨some (t, .loadHi a as (resp.getD 0 0) acc), ts⟩)
  | ⟨some (t, .loadHi a as lo acc), ts⟩ =>
    .mem (fun _ => ldWordReq (a + 4)) ⟨none, ts⟩
      (fun resp _ => ⟨some (t, .loadLo as (combineU32 lo (resp.getD 0 0) :: acc)), ts⟩)
  | ⟨some (t, .storeLo v), ts⟩ =>
    .mem (fun _ => stWordReq t.writeAddr (loU32 v)) ⟨none, ts⟩
      (fun _ _ => ⟨some (t, .storeHi v), ts⟩)
  | ⟨some (t, .storeHi v), ts⟩ =>
    .mem (fun _ => stWordReq (t.writeAddr + 4) (hiU32 v)) ⟨none, ts⟩
      (fun _ _ => ⟨none, ts⟩)

/-- Concrete `NV.Formal.Program` for a grid of CTAs executing `ctaTasks`. -/
def buildPtxProgram (ctaTasks : List (List LoweredTask)) (initG : GlobalMem) :
    NV.Formal.Program PtxState where
  step := ptxStep
  agents := ctaTasks.zipIdx.map fun (tasks, tid) =>
    { init := ⟨none, tasks⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
  mem := initLocMem initG

/-! ## 3. Canonical runs, event shape, and master `NV.Formal.Outcomes` refinement theorem -/

/-- Exact well-formedness contract on a multi-CTA lowered task schedule:
1. Every read and write address is 8-byte aligned and within 64-bit address space (`a + 8 < 2^64`).
2. Read/write disjointness: no read address equals any write address across any CTAs/tasks.
3. Pairwise write/write disjointness: every write address occurs at most once across all CTAs/tasks. -/
structure TasksWellFormed (ctaTasks : List (List LoweredTask)) : Prop where
  reads_aligned : ∀ tasks ∈ ctaTasks, ∀ t ∈ tasks, ∀ a ∈ t.reads, a % 8 = 0 ∧ a + 8 < 2 ^ 64
  writes_aligned : ∀ tasks ∈ ctaTasks, ∀ t ∈ tasks, t.writeAddr % 8 = 0 ∧ t.writeAddr + 8 < 2 ^ 64
  read_write_disjoint : ∀ tasks1 ∈ ctaTasks, ∀ t1 ∈ tasks1, ∀ a ∈ t1.reads,
    ∀ tasks2 ∈ ctaTasks, ∀ t2 ∈ tasks2, a ≠ t2.writeAddr
  writes_nodup : (ctaTasks.flatMap (fun ts => ts.map LoweredTask.writeAddr)).Nodup

private theorem ptxStep_ne_fault (s : PtxState) (msg : String) : ptxStep s ≠ .fault msg := by
  rcases s with ⟨cur, rest⟩
  cases cur with
  | none => cases rest <;> simp [ptxStep]
  | some p =>
    rcases p with ⟨_, ph⟩
    cases ph with
    | loadLo rs _ => cases rs <;> simp [ptxStep]
    | loadHi _ _ _ _ | storeLo _ | storeHi _ => simp [ptxStep]

private theorem ptxStep_ne_reg (s s' : PtxState) (wb : PtxState → PtxState) :
    ptxStep s ≠ .reg s' wb := by
  rcases s with ⟨cur, rest⟩
  cases cur with
  | none => cases rest <;> simp [ptxStep]
  | some p =>
    rcases p with ⟨_, ph⟩
    cases ph with
    | loadLo rs _ => cases rs <;> simp [ptxStep]
    | loadHi _ _ _ _ | storeLo _ | storeHi _ => simp [ptxStep]

private theorem ptxStep_ne_sync (s s' : PtxState) (op : NV.SyncOp) : ptxStep s ≠ .sync op s' := by
  rcases s with ⟨cur, rest⟩
  cases cur with
  | none => cases rest <;> simp [ptxStep]
  | some p =>
    rcases p with ⟨_, ph⟩
    cases ph with
    | loadLo rs _ => cases rs <;> simp [ptxStep]
    | loadHi _ _ _ _ | storeLo _ | storeHi _ => simp [ptxStep]

private theorem ptxStep_ne_collect (s s' : PtxState) (op : NV.Collective) (m : UInt32)
    (c : Array UInt32) (wb : NV.Resp → PtxState → PtxState) :
    ptxStep s ≠ .collect op m c s' wb := by
  rcases s with ⟨cur, rest⟩
  cases cur with
  | none => cases rest <;> simp [ptxStep]
  | some p =>
    rcases p with ⟨_, ph⟩
    cases ph with
    | loadLo rs _ => cases rs <;> simp [ptxStep]
    | loadHi _ _ _ _ | storeLo _ | storeHi _ => simp [ptxStep]

private theorem ptxStep_ne_async (s s' : PtxState) (op : PtxState → NV.Async.Op)
    (wb : NV.Resp → PtxState → PtxState) :
    ptxStep s ≠ .async op s' wb := by
  rcases s with ⟨cur, rest⟩
  cases cur with
  | none => cases rest <;> simp [ptxStep]
  | some p =>
    rcases p with ⟨_, ph⟩
    cases ph with
    | loadLo rs _ => cases rs <;> simp [ptxStep]
    | loadHi _ _ _ _ | storeLo _ | storeHi _ => simp [ptxStep]

private theorem ptxStep_mem_supported {s s' : PtxState} {rf : PtxState → NV.Req}
    {wb : Array UInt32 → PtxState → PtxState} (hs : ptxStep s = .mem rf s' wb)
    (read : Nat → List UInt8) : (rf s').unsupported read = false := by
  rcases s with ⟨cur, rest⟩
  cases cur with
  | none => cases rest <;> simp [ptxStep] at hs
  | some p =>
    rcases p with ⟨_, ph⟩
    cases ph with
    | loadLo rs _ =>
      cases rs with
      | nil => simp [ptxStep] at hs
      | cons _ _ =>
        simp only [ptxStep, Effect.mem.injEq] at hs
        rcases hs with ⟨hrf, -, -⟩; subst hrf; exact ldWordReq_unsupported _ _
    | loadHi _ _ _ _ =>
      simp only [ptxStep, Effect.mem.injEq] at hs
      rcases hs with ⟨hrf, -, -⟩; subst hrf; exact ldWordReq_unsupported _ _
    | storeLo _ =>
      simp only [ptxStep, Effect.mem.injEq] at hs
      rcases hs with ⟨hrf, -, -⟩; subst hrf; exact stWordReq_unsupported _ _ _
    | storeHi _ =>
      simp only [ptxStep, Effect.mem.injEq] at hs
      rcases hs with ⟨hrf, -, -⟩; subst hrf; exact stWordReq_unsupported _ _ _

/-- Every `ptxStep` run never ends in `.fault` or `.unsupported`. -/
theorem ptxStep_run_no_fault_or_unsupported {s : PtxState} {acts : List Act} {e : End}
    (h : Run ptxStep s acts e) : e = .exit ∨ e = .stop := by
  induction h with
  | exit _ => exact .inl rfl
  | fault hf => exact absurd hf (ptxStep_ne_fault _ _)
  | stop => exact .inr rfl
  | next _ _ ih => exact ih
  | reg _ _ ih => exact ih
  | mem _ _ _ _ ih => exact ih
  | memUnsupported hs _ hunsup =>
    exact absurd hunsup (by rw [ptxStep_mem_supported hs]; decide)
  | sync hs _ => exact absurd hs (ptxStep_ne_sync _ _ _)
  | collect hs _ => exact absurd hs (ptxStep_ne_collect _ _ _ _ _ _)
  | collectFail hs => exact absurd hs (ptxStep_ne_collect _ _ _ _ _ _)
  | async hs _ _ => exact absurd hs (ptxStep_ne_async _ _ _ _)
  | asyncFail hs _ => exact absurd hs (ptxStep_ne_async _ _ _ _)

/-- Every action produced by `Run ptxStep` is a `.mem` action for either `ldWordReq` on a task's
read address (`a` or `a + 4`) or `stWordReq` on a task's write address (`w` or `w + 4`). -/
def ActFromTasks (tasks : List LoweredTask) (act : Act) : Prop :=
  (∃ t ∈ tasks, ∃ a ∈ t.reads, ∃ rd,
    (act = .mem (ldWordReq a) rd ∨ act = .mem (ldWordReq (a + 4)) rd) ∧ (rd 0).length = 4) ∨
  (∃ t ∈ tasks, ∃ w rd,
    act = .mem (stWordReq t.writeAddr w) rd ∨ act = .mem (stWordReq (t.writeAddr + 4) w) rd)

private theorem ptxStep_run_acts_from_tasks {s : PtxState} {allTasks : List LoweredTask}
    {acts : List Act} {e : End} (h : Run ptxStep s acts e)
    (hrest : ∀ t ∈ s.rest, t ∈ allTasks)
    (hcur : ∀ t ph, s.cur = some (t, ph) → t ∈ allTasks ∧
      (match ph with
       | .loadLo rem _ => ∀ a ∈ rem, a ∈ t.reads
       | .loadHi a rem _ _ => a ∈ t.reads ∧ ∀ x ∈ rem, x ∈ t.reads
       | .storeLo _ | .storeHi _ => True)) :
    ∀ act ∈ acts, ActFromTasks allTasks act := by
  induction h with
  | exit _ => intro _ hmem; cases hmem
  | fault hf => exact absurd hf (ptxStep_ne_fault _ _)
  | stop => intro _ hmem; cases hmem
  | @next s s' _ _ hs _ ih =>
    rcases s with ⟨cur, rest⟩
    cases cur with
    | none =>
      cases rest with
      | nil => simp [ptxStep] at hs
      | cons t ts =>
        simp only [ptxStep, Effect.next.injEq] at hs
        subst hs
        exact ih (fun x hx => hrest x (List.mem_cons_of_mem t hx))
          (fun t' ph' hq => by
            simp only [Option.some.injEq, Prod.mk.injEq] at hq
            rcases hq with ⟨rfl, rfl⟩
            exact ⟨hrest t (by simp), fun _ ha => ha⟩)
    | some p =>
      rcases p with ⟨t, ph⟩
      cases ph with
      | loadLo rs acc =>
        cases rs with
        | nil =>
          simp only [ptxStep, Effect.next.injEq] at hs
          subst hs
          exact ih hrest (fun t' ph' hq => by
            simp only [Option.some.injEq, Prod.mk.injEq] at hq
            rcases hq with ⟨rfl, rfl⟩
            exact ⟨(hcur t (.loadLo [] acc) rfl).1, trivial⟩)
        | cons _ _ => simp [ptxStep] at hs
      | loadHi _ _ _ _ | storeLo _ | storeHi _ => simp [ptxStep] at hs
  | reg hs _ _ => exact absurd hs (ptxStep_ne_reg _ _ _)
  | @mem s s' rf wb read _ _ hs hlen _ _ ih =>
    rcases s with ⟨cur, rest⟩
    cases cur with
    | none => cases rest <;> simp [ptxStep] at hs
    | some p =>
      rcases p with ⟨t, ph⟩
      cases ph with
      | loadLo rs acc =>
        cases rs with
        | nil => simp [ptxStep] at hs
        | cons a as =>
          simp only [ptxStep, Effect.mem.injEq] at hs
          rcases hs with ⟨hrf, hs', hwb⟩
          subst hrf hs' hwb
          obtain ⟨ht, hrem⟩ := hcur t (.loadLo (a :: as) acc) rfl
          have hlen0 : (read 0).length = 4 := by
            simpa [ldWordReq_readLen] using hlen 0 (by simp [NV.Req.active, ldWordReq])
          intro act hact
          rcases List.mem_cons.mp hact with rfl | htail
          · exact .inl ⟨t, ht, a, hrem a (by simp), read, .inl rfl, hlen0⟩
          · exact ih hrest (fun t' ph' hq => by
              simp only [Option.some.injEq, Prod.mk.injEq] at hq
              rcases hq with ⟨rfl, rfl⟩
              exact ⟨ht, hrem a (by simp), fun x hx => hrem x (List.mem_cons_of_mem a hx)⟩) act htail
      | loadHi a as lo acc =>
        simp only [ptxStep, Effect.mem.injEq] at hs
        rcases hs with ⟨hrf, hs', hwb⟩
        subst hrf hs' hwb
        obtain ⟨ht, ha, hrem⟩ := hcur t (.loadHi a as lo acc) rfl
        have hlen0 : (read 0).length = 4 := by
          simpa [ldWordReq_readLen] using hlen 0 (by simp [NV.Req.active, ldWordReq])
        intro act hact
        rcases List.mem_cons.mp hact with rfl | htail
        · exact .inl ⟨t, ht, a, ha, read, .inr rfl, hlen0⟩
        · exact ih hrest (fun t' ph' hq => by
            simp only [Option.some.injEq, Prod.mk.injEq] at hq
            rcases hq with ⟨rfl, rfl⟩
            exact ⟨ht, hrem⟩) act htail
      | storeLo v =>
        simp only [ptxStep, Effect.mem.injEq] at hs
        rcases hs with ⟨hrf, hs', hwb⟩
        subst hrf hs' hwb
        obtain ⟨ht, _⟩ := hcur t (.storeLo v) rfl
        intro act hact
        rcases List.mem_cons.mp hact with rfl | htail
        · exact .inr ⟨t, ht, loU32 v, read, .inl rfl⟩
        · exact ih hrest (fun t' ph' hq => by
            simp only [Option.some.injEq, Prod.mk.injEq] at hq
            rcases hq with ⟨rfl, rfl⟩
            exact ⟨ht, trivial⟩) act htail
      | storeHi v =>
        simp only [ptxStep, Effect.mem.injEq] at hs
        rcases hs with ⟨hrf, hs', hwb⟩
        subst hrf hs' hwb
        obtain ⟨ht, _⟩ := hcur t (.storeHi v) rfl
        intro act hact
        rcases List.mem_cons.mp hact with rfl | htail
        · exact .inr ⟨t, ht, hiU32 v, read, .inr rfl⟩
        · exact ih hrest (fun _ _ hq => by cases hq) act htail
  | memUnsupported hs _ hunsup =>
    exact absurd hunsup (by rw [ptxStep_mem_supported hs]; decide)
  | sync hs _ => exact absurd hs (ptxStep_ne_sync _ _ _)
  | collect hs _ => exact absurd hs (ptxStep_ne_collect _ _ _ _ _ _)
  | collectFail hs => exact absurd hs (ptxStep_ne_collect _ _ _ _ _ _)
  | async hs _ _ => exact absurd hs (ptxStep_ne_async _ _ _ _)
  | asyncFail hs _ => exact absurd hs (ptxStep_ne_async _ _ _ _)

/-- Single global 4-byte `actEvents` helper valid for ANY CTA ID (global space always has owner 0). -/
theorem actEvents_global_one {σ : Type} (P : Program σ) {ag : Agent σ} {r : Req}
    {a : Nat} (ha : r.addrs = #[some (UInt64.ofNat a)]) (hlt : a < 2 ^ 64)
    (hs : r.space = .global) (c : Nat → Nat) (read : Nat → List UInt8) :
    P.actEvents ag c (.mem r read) =
      r.laneEvents 0 ag.tid (c ag.tid) { space := .global, owner := 0, addr := a } (read 0) := by
  simp only [Program.actEvents, ha, Array.size_singleton, List.range_one, List.flatMap_cons,
    List.flatMap_nil, List.append_nil, Nat.add_zero]
  have hloc : ag.loc r 0 = some { space := .global, owner := 0, addr := a } := by
    simp [Agent.loc, ha, hs, NV.Formal.ofNat_toNat hlt]
  rw [hloc]

/-- Concrete single read event emitted by `ldWordReq addr`. -/
def ldEv (tid seq addr : Nat) (bs : List UInt8) : Ev :=
  { e := { thread := tid, kind := .read, scope := .thread, acquire := false, release := false,
           reduction := false, proxy := .generic },
    seq := seq,
    loc := { space := .global, owner := 0, addr := addr },
    size := 4,
    rmwRead := false,
    val := bs }

/-- Concrete single write event emitted by `stWordReq addr w`. -/
def stEv (tid seq addr : Nat) (w : UInt32) : Ev :=
  { e := { thread := tid, kind := .write, scope := .thread, acquire := false, release := false,
           reduction := false, proxy := .generic },
    seq := seq,
    loc := { space := .global, owner := 0, addr := addr },
    size := 4,
    rmwRead := false,
    val := NV.wordBytes w }

theorem actEvents_ldWord {σ : Type} (P : Program σ) (ag : Agent σ) (c : Nat → Nat)
    {a : Nat} (hlt : a < 2 ^ 64) (rd : Nat → List UInt8) (hlen : (rd 0).length = 4) :
    P.actEvents ag c (.mem (ldWordReq a) rd) = [ldEv ag.tid (c ag.tid) a (rd 0)] := by
  rw [actEvents_global_one P rfl hlt rfl c rd]
  rw [NV.Formal.one_events (ldWordReq_pieces a)]
  have htake : (rd 0).take 4 = rd 0 := List.take_of_length_le (by omega)
  simp [NV.Formal.oneEv, ldEv, ldWordReq, NV.Req.event, NV.Req.eventScope, NV.Req.acquires,
    NV.Req.releases, NV.Req.isRed, List.extract, htake]

theorem actEvents_stWord {σ : Type} (P : Program σ) (ag : Agent σ) (c : Nat → Nat)
    {a : Nat} (hlt : a < 2 ^ 64) (w : UInt32) (rd : Nat → List UInt8) :
    P.actEvents ag c (.mem (stWordReq a w) rd) = [stEv ag.tid (c ag.tid) a w] := by
  rw [actEvents_global_one P rfl hlt rfl c rd]
  rw [NV.Formal.one_events (stWordReq_pieces a w)]
  have hwr : (stWordReq a w).written 0 { write := true, off := 0, size := 4, rmwRead := false } (rd 0) =
      some (NV.wordBytes w) := by
    simp only [NV.Req.written, stWordReq, NV.Req.storeSlice_eq, NV.Req.storeBytes, NV.Req.operands,
      NV.words, NV.toBytes, List.extract]
    simp [NV.wordBytes]
  simp only [NV.Formal.oneEv, stEv, hwr, Option.getD_some]
  simp [stWordReq, NV.Req.event, NV.Req.eventScope, NV.Req.acquires,
    NV.Req.releases, NV.Req.isRed]

private theorem mem_of_mem_zipIdx {α : Type} {l : List α} {x : α} {i k : Nat}
    (h : (x, i) ∈ l.zipIdx k) : x ∈ l := by
  induction l generalizing k with
  | nil => cases h
  | cons a as ih =>
    simp only [List.zipIdx_cons, List.mem_cons] at h
    rcases h with h0 | ht
    · cases h0; exact .head _
    · exact .tail _ (ih ht)

/-- Every action in `acts` appears in `agentEvents` at some counter `ctr`. -/
private theorem mem_agentEvents_of_mem_acts {σ : Type} (P : Program σ) (ag : Agent σ)
    (acts : List Act) (ctr : Nat → Nat) {act : Act} (hact : act ∈ acts) :
    ∃ c', ∀ ev ∈ P.actEvents ag c' act, ev ∈ P.agentEvents ag ctr acts := by
  induction acts generalizing ctr with
  | nil => cases hact
  | cons a as ih =>
    rcases List.mem_cons.mp hact with rfl | htail
    · exact ⟨ctr, fun ev hev => List.mem_append_left _ hev⟩
    · rcases ih _ htail with ⟨c', hc'⟩
      exact ⟨c', fun ev hev => List.mem_append_right _ (hc' ev hev)⟩

/-- Every event produced by any candidate of `buildPtxProgram ctaTasks initG` is either a 4-byte
aligned global read at some task's read address (`a` or `a + 4`) or a 4-byte aligned global write
at some task's write address (`w` or `w + 4`). -/
theorem buildPtx_event_shape {ctaTasks : List (List LoweredTask)} (hwf : TasksWellFormed ctaTasks)
    (initG : GlobalMem) (c : Candidate (buildPtxProgram ctaTasks initG)) {ev : Ev} (hev : ev ∈ c.evs) :
    (ev.e.isRead = true ∧ ev.e.isWrite = false ∧ ev.loc.space = .global ∧ ev.loc.owner = 0 ∧
      ev.size = 4 ∧ ev.loc.addr % 4 = 0 ∧
      ∃ tasks ∈ ctaTasks, ∃ t ∈ tasks, ∃ a ∈ t.reads, ev.loc.addr = a ∨ ev.loc.addr = a + 4) ∨
    (ev.e.isWrite = true ∧ ev.e.isRead = false ∧ ev.loc.space = .global ∧ ev.loc.owner = 0 ∧
      ev.size = 4 ∧ ev.loc.addr % 4 = 0 ∧
      ∃ tasks ∈ ctaTasks, ∃ t ∈ tasks, ev.loc.addr = t.writeAddr ∨ ev.loc.addr = t.writeAddr + 4) := by
  have hev' : ev ∈ (buildPtxProgram ctaTasks initG).events c.runs := c.perm.subset hev
  simp only [Program.events, List.mem_flatMap, List.mem_append] at hev'
  rcases hev' with ⟨⟨ag, acts, en⟩, hzip, hmem⟩
  have hrun : Run ptxStep ag.init acts en := c.runs_ok _ hzip
  have hag_mem : ag ∈ (buildPtxProgram ctaTasks initG).agents := (List.of_mem_zip hzip).1
  simp only [buildPtxProgram, List.mem_map] at hag_mem
  rcases hag_mem with ⟨⟨tasks, tid⟩, htasks_zip, rfl⟩
  have htasks_mem : tasks ∈ ctaTasks := mem_of_mem_zipIdx htasks_zip
  have hacts_ok : ∀ act ∈ acts, ActFromTasks tasks act :=
    ptxStep_run_acts_from_tasks hrun (fun _ ht => ht) (fun _ _ hq => by cases hq)
  have hplain : ∀ act ∈ acts, act.plain = true := by
    intro act ha
    rcases hacts_ok act ha with ⟨_, _, _, _, _, h1 | h1, _⟩ | ⟨_, _, _, _, h1 | h1⟩ <;>
      simp [h1, Act.plain]
  rw [Program.asyncEvents_plain _ _ _ _ _ hplain] at hmem
  rcases hmem with hmem | hnil
  · have hact_mem : ∃ act ∈ acts, ∃ ctr, ev ∈ (buildPtxProgram ctaTasks initG).actEvents
        { init := ⟨none, tasks⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
        ctr act := by
      clear hrun hplain hzip
      generalize hctr : (fun _ : Nat => 0) = ctr at hmem
      clear hctr
      induction acts generalizing ctr with
      | nil => simp [Program.agentEvents] at hmem
      | cons a as ih =>
        simp only [Program.agentEvents, List.mem_append] at hmem
        rcases hmem with ha | htail
        · exact ⟨a, by simp, ctr, ha⟩
        · rcases ih (fun x hx => hacts_ok x (List.mem_cons_of_mem a hx)) _ htail with ⟨b, hb, ctr', hevb⟩
          exact ⟨b, List.mem_cons_of_mem a hb, ctr', hevb⟩
    rcases hact_mem with ⟨act, hact_in, ctr, hev_act⟩
    rcases hacts_ok act hact_in with
      ⟨t, ht, a, ha, rd, hact_eq, hlen⟩ | ⟨t, ht, w, rd, hact_eq⟩
    · obtain ⟨hmod, hlt⟩ := hwf.reads_aligned tasks htasks_mem t ht a ha
      rcases hact_eq with rfl | rfl
      · rw [actEvents_ldWord _ _ ctr (by omega) rd hlen] at hev_act
        simp only [List.mem_singleton] at hev_act; subst hev_act
        exact .inl ⟨rfl, rfl, rfl, rfl, rfl, by simp only [ldEv]; omega, tasks, htasks_mem, t, ht, a, ha, .inl rfl⟩
      · rw [actEvents_ldWord _ _ ctr (by omega) rd hlen] at hev_act
        simp only [List.mem_singleton] at hev_act; subst hev_act
        exact .inl ⟨rfl, rfl, rfl, rfl, rfl, by simp only [ldEv]; omega, tasks, htasks_mem, t, ht, a, ha, .inr rfl⟩
    · obtain ⟨hmod, hlt⟩ := hwf.writes_aligned tasks htasks_mem t ht
      rcases hact_eq with rfl | rfl
      · rw [actEvents_stWord _ _ ctr (by omega) w rd] at hev_act
        simp only [List.mem_singleton] at hev_act; subst hev_act
        exact .inr ⟨rfl, rfl, rfl, rfl, rfl, by simp only [stEv]; omega, tasks, htasks_mem, t, ht, .inl rfl⟩
      · rw [actEvents_stWord _ _ ctr (by omega) w rd] at hev_act
        simp only [List.mem_singleton] at hev_act; subst hev_act
        exact .inr ⟨rfl, rfl, rfl, rfl, rfl, by simp only [stEv]; omega, tasks, htasks_mem, t, ht, .inr rfl⟩
  · cases hnil

/-- Every candidate execution of a well-formed `buildPtxProgram` is `Uniform` (every access is an
aligned 4-byte global word, so overlapping accesses have identical `(loc, size)` keys). -/
theorem buildPtx_uniform {ctaTasks : List (List LoweredTask)} (hwf : TasksWellFormed ctaTasks)
    (initG : GlobalMem) (c : Candidate (buildPtxProgram ctaTasks initG)) : NV.Uniform c.evs := by
  intro a ha b hb hov
  rw [NV.overlaps_iff] at hov
  rcases buildPtx_event_shape hwf initG c ha with ⟨_, _, hasp, haow, hasz, hamod, _⟩ | ⟨_, _, hasp, haow, hasz, hamod, _⟩ <;>
  rcases buildPtx_event_shape hwf initG c hb with ⟨_, _, hbsp, hbow, hbsz, hbmod, _⟩ | ⟨_, _, hbsp, hbow, hbsz, hbmod, _⟩ <;>
  · have haddr : a.loc.addr = b.loc.addr := by omega
    simp only [Ev.key, Prod.mk.injEq]
    refine ⟨?_, by omega⟩
    cases h1 : a.loc; cases h2 : b.loc
    simp_all

/-- Zero faults for `buildPtxProgram`. -/
theorem buildPtx_no_fault (ctaTasks : List (List LoweredTask)) (initG : GlobalMem) (msg : String) :
    ¬ NV.Formal.Outcomes (buildPtxProgram ctaTasks initG) (.fault msg) := by
  rintro ⟨c, _, _, ⟨re, hre, hfault⟩⟩
  rcases List.mem_iff_getElem.mp hre with ⟨idx, hidx, heq⟩
  have hag_len : idx < (buildPtxProgram ctaTasks initG).agents.length := by rw [← c.length]; exact hidx
  have hpair : ((buildPtxProgram ctaTasks initG).agents[idx], re) ∈
      (buildPtxProgram ctaTasks initG).agents.zip c.runs := by
    rw [List.mem_iff_getElem]
    exact ⟨idx, by simp only [List.length_zip, c.length, Nat.min_self]; exact hag_len, by simp [heq]⟩
  have hEnd := ptxStep_run_no_fault_or_unsupported (c.runs_ok _ hpair)
  rw [hfault] at hEnd
  rcases hEnd with h1 | h1 <;> cases h1

/-- Zero unsupported outcomes for `buildPtxProgram` under `TasksWellFormed`. -/
theorem buildPtx_no_unsupported {ctaTasks : List (List LoweredTask)} (hwf : TasksWellFormed ctaTasks)
    (initG : GlobalMem) (msg : String) :
    ¬ NV.Formal.Outcomes (buildPtxProgram ctaTasks initG) (.unsupported msg) := by
  rintro ⟨c, _, _, hunsup⟩
  rcases hunsup with ⟨re, hre, hu⟩ | ⟨hnu, _⟩
  · rcases List.mem_iff_getElem.mp hre with ⟨idx, hidx, heq⟩
    have hag_len : idx < (buildPtxProgram ctaTasks initG).agents.length := by rw [← c.length]; exact hidx
    have hpair : ((buildPtxProgram ctaTasks initG).agents[idx], re) ∈
        (buildPtxProgram ctaTasks initG).agents.zip c.runs := by
      rw [List.mem_iff_getElem]
      exact ⟨idx, by simp only [List.length_zip, c.length, Nat.min_self]; exact hag_len, by simp [heq]⟩
    have hEnd := ptxStep_run_no_fault_or_unsupported (c.runs_ok _ hpair)
    rw [hu] at hEnd
    rcases hEnd with h1 | h1 <;> cases h1
  · exact hnu (buildPtx_uniform hwf initG c)

/-- In any consistent execution of a well-formed `buildPtxProgram`, NO write event shares a key with
ANY read event, so by `Candidate.source`, EVERY read event returns the initial bytes `initG`. -/
theorem buildPtx_read_returns_init {ctaTasks : List (List LoweredTask)} (hwf : TasksWellFormed ctaTasks)
    (initG : GlobalMem) (c : Candidate (buildPtxProgram ctaTasks initG))
    (hc : c.exec.consistent = true) {r : Fin c.evs.length} (hr : c.evs[r].e.isRead = true) :
    c.evs[r].val = NV.initBytes (initLocMem initG) c.evs[r].key := by
  rcases Candidate.source c hc hr with ⟨_, hval⟩ | ⟨w, _, _, hw_write, hkey⟩
  · exact hval
  · exfalso
    rcases buildPtx_event_shape hwf initG c (List.getElem_mem r.isLt) with
      ⟨_, _, _, _, _, _, ts1, hts1, t1, ht1, a, ha, hr_addr⟩ | ⟨_, hrf, _⟩
    · rcases buildPtx_event_shape hwf initG c (List.getElem_mem w.isLt) with
        ⟨_, hwf', _⟩ | ⟨_, _, _, _, _, _, ts2, hts2, t2, ht2, hw_addr⟩
      · have hw_is : c.evs[w.val].e.isWrite = true := hw_write
        rw [hw_is] at hwf'; cases hwf'
      · have haddr_eq : c.evs[w.val].loc.addr = c.evs[r.val].loc.addr := congrArg (fun k => k.1.addr) hkey
        have ha_al := (hwf.reads_aligned ts1 hts1 t1 ht1 a ha).1
        have hw_al := (hwf.writes_aligned ts2 hts2 t2 ht2).1
        have hne := hwf.read_write_disjoint ts1 hts1 t1 ht1 a ha ts2 hts2 t2 ht2
        rcases hr_addr with h1 | h1 <;> rcases hw_addr with h2 | h2 <;> omega
    · have hr' : c.evs[r.val].e.isRead = true := hr
      rw [hr'] at hrf; cases hrf

/-- Canonical action list for one task reading directly from `initG`. -/
def canonicalReadActs (initG : GlobalMem) : List Nat → List Act
  | [] => []
  | a :: as =>
    .mem (ldWordReq a) (fun _ => NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4)) ::
    .mem (ldWordReq (a + 4)) (fun _ => NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a + 4 }, 4)) ::
    canonicalReadActs initG as

/-- Canonical action list for one `LoweredTask` reading from `initG` and storing its computed value. -/
def canonicalTaskActs (initG : GlobalMem) (t : LoweredTask) : List Act :=
  let v := t.compute (t.reads.map (readU64 initG))
  canonicalReadActs initG t.reads ++
    [ .mem (stWordReq t.writeAddr (loU32 v)) (fun _ => []),
      .mem (stWordReq (t.writeAddr + 4) (hiU32 v)) (fun _ => []) ]

/-- Canonical action list for a CTA's task list. -/
def canonicalTasksActs (initG : GlobalMem) (tasks : List LoweredTask) : List Act :=
  tasks.flatMap (canonicalTaskActs initG)

/-- Forward soundness: `canonicalTasksActs initG tasks` is a valid exiting `Run ptxStep`. -/
theorem canonicalTasksActs_run (initG : GlobalMem) (tasks : List LoweredTask) :
    Run ptxStep ⟨none, tasks⟩ (canonicalTasksActs initG tasks) .exit := by
  induction tasks with
  | nil => exact Run.exit rfl
  | cons t ts ih =>
    simp only [canonicalTasksActs, List.flatMap_cons]
    refine Run.next rfl ?_
    have hloop : ∀ (rs : List Nat) (acc : List UInt64),
        Run ptxStep ⟨some (t, .loadLo rs acc), ts⟩
          (canonicalReadActs initG rs ++
            [ .mem (stWordReq t.writeAddr (loU32 (t.compute (acc.reverse ++ rs.map (readU64 initG))))) (fun _ => []),
              .mem (stWordReq (t.writeAddr + 4) (hiU32 (t.compute (acc.reverse ++ rs.map (readU64 initG))))) (fun _ => []) ] ++
            ts.flatMap (canonicalTaskActs initG))
          .exit := by
      intro rs
      induction rs with
      | nil =>
        intro acc
        simp only [canonicalReadActs, List.nil_append, List.map_nil, List.append_nil, List.cons_append]
        refine Run.next rfl ?_
        refine Run.mem (rf := fun _ => stWordReq t.writeAddr (loU32 (t.compute acc.reverse)))
          rfl (fun _ _ => by simp [stWordReq_readLen]) (stWordReq_unsupported _ _ _) ?_
        refine Run.mem (rf := fun _ => stWordReq (t.writeAddr + 4) (hiU32 (t.compute acc.reverse)))
          rfl (fun _ _ => by simp [stWordReq_readLen]) (stWordReq_unsupported _ _ _) ih
      | cons a as ihr =>
        intro acc
        simp only [canonicalReadActs, List.cons_append]
        have hlen_lo : ∀ l, (ldWordReq a).active l →
            (NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4)).length =
              (ldWordReq a).readLen := fun _ _ => by simp [NV.initBytes, ldWordReq_readLen]
        have hlen_hi : ∀ l, (ldWordReq (a + 4)).active l →
            (NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a + 4 }, 4)).length =
              (ldWordReq (a + 4)).readLen := fun _ _ => by simp [NV.initBytes, ldWordReq_readLen]
        refine Run.mem (rf := fun _ => ldWordReq a) rfl hlen_lo (ldWordReq_unsupported a _) ?_
        refine Run.mem (rf := fun _ => ldWordReq (a + 4)) rfl hlen_hi (ldWordReq_unsupported (a + 4) _) ?_
        have hresp_lo : ((ldWordReq a).resp fun _ =>
            NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4)).getD 0 0 =
            UInt32.ofNat (readLeNat initG a 4) := by
          rw [ldWordReq_resp_word a _ (by simp [NV.initBytes]), readLeNat_eq_leNat_initBytes]
        have hresp_hi : ((ldWordReq (a + 4)).resp fun _ =>
            NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a + 4 }, 4)).getD 0 0 =
            UInt32.ofNat (readLeNat initG (a + 4) 4) := by
          rw [ldWordReq_resp_word (a + 4) _ (by simp [NV.initBytes]), readLeNat_eq_leNat_initBytes]
        rw [hresp_lo, hresp_hi, combineU32_from_initG]
        simpa [List.reverse_cons, List.append_assoc] using ihr (readU64 initG a :: acc)
    simpa [canonicalTaskActs, List.append_assoc] using hloop t.reads []

/-- Backward exactness: any exiting `Run ptxStep ⟨none, tasks⟩ acts .exit` whose in-range reads
return `initG` emits BOTH stores `(loU32, hiU32)` for every `t ∈ tasks`, AND every store in `acts`
has the exact canonical `(loU32, hiU32)` word of its owning task! -/
theorem exit_run_canonical_stores {initG : GlobalMem} {tasks : List LoweredTask}
    {acts : List Act} (hrun : Run ptxStep ⟨none, tasks⟩ acts .exit)
    (hreads_lt : ∀ t ∈ tasks, ∀ a ∈ t.reads, a + 8 < 2 ^ 64)
    (hreads : ∀ a rd, a < 2 ^ 64 → Act.mem (ldWordReq a) rd ∈ acts → (rd 0).length = 4 →
      rd 0 = NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4)) :
    (∀ t ∈ tasks,
      (∃ rd, Act.mem (stWordReq t.writeAddr (loU32 (t.compute (t.reads.map (readU64 initG))))) rd ∈ acts) ∧
      (∃ rd, Act.mem (stWordReq (t.writeAddr + 4) (hiU32 (t.compute (t.reads.map (readU64 initG))))) rd ∈ acts)) ∧
    (∀ r rd, Act.mem r rd ∈ acts → r.op = .st →
      ∃ t ∈ tasks,
        r = stWordReq t.writeAddr (loU32 (t.compute (t.reads.map (readU64 initG)))) ∨
        r = stWordReq (t.writeAddr + 4) (hiU32 (t.compute (t.reads.map (readU64 initG))))) := by
  induction tasks generalizing acts with
  | nil =>
    have hstep0 : ptxStep ⟨none, []⟩ = .exit := rfl
    rcases Run.of_exit hstep0 hrun with ⟨rfl, _⟩
    exact ⟨fun _ ht => (by cases ht), fun _ _ hm _ => (by cases hm)⟩
  | cons t ts ih =>
    have hstep0 : ptxStep ⟨none, t :: ts⟩ = .next ⟨some (t, .loadLo t.reads []), ts⟩ := rfl
    rcases Run.of_next hstep0 hrun with ⟨_, hst⟩ | hrun1
    · cases hst
    have ht_lt : ∀ a ∈ t.reads, a + 8 < 2 ^ 64 := hreads_lt t (by simp)
    have hloop : ∀ (rs : List Nat) (acc : List UInt64) (acts' : List Act),
        (∀ a ∈ rs, a + 8 < 2 ^ 64) →
        Run ptxStep ⟨some (t, .loadLo rs acc), ts⟩ acts' .exit →
        (∀ a rd, a < 2 ^ 64 → Act.mem (ldWordReq a) rd ∈ acts' → (rd 0).length = 4 →
          rd 0 = NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4)) →
        ∃ tail, Run ptxStep ⟨none, ts⟩ tail .exit ∧ (∀ x ∈ tail, x ∈ acts') ∧
          (∃ rd, Act.mem (stWordReq t.writeAddr
            (loU32 (t.compute (acc.reverse ++ rs.map (readU64 initG))))) rd ∈ acts') ∧
          (∃ rd, Act.mem (stWordReq (t.writeAddr + 4)
            (hiU32 (t.compute (acc.reverse ++ rs.map (readU64 initG))))) rd ∈ acts') ∧
          (∀ r rd, Act.mem r rd ∈ acts' → r.op = .st →
            Act.mem r rd ∈ tail ∨
            r = stWordReq t.writeAddr (loU32 (t.compute (acc.reverse ++ rs.map (readU64 initG)))) ∨
            r = stWordReq (t.writeAddr + 4) (hiU32 (t.compute (acc.reverse ++ rs.map (readU64 initG))))) := by
      intro rs
      induction rs with
      | nil =>
        intro acc acts' _ hr' _
        let v := t.compute acc.reverse
        have hsn : ptxStep ⟨some (t, .loadLo [] acc), ts⟩ = .next ⟨some (t, .storeLo v), ts⟩ := rfl
        rcases Run.of_next hsn hr' with ⟨_, hst⟩ | hr1
        · cases hst
        have hsm1 : ptxStep ⟨some (t, .storeLo v), ts⟩ =
            .mem (fun _ => stWordReq t.writeAddr (loU32 v)) ⟨none, ts⟩
              (fun _ _ => ⟨some (t, .storeHi v), ts⟩) := rfl
        rcases Run.of_mem hsm1 hr1 with ⟨_, hst⟩ | ⟨_, _, _, _, hu⟩ | ⟨rd1, acts1, rfl, _, _, hr2⟩
        · cases hst
        · simp [stWordReq_unsupported] at hu
        have hsm2 : ptxStep ⟨some (t, .storeHi v), ts⟩ =
            .mem (fun _ => stWordReq (t.writeAddr + 4) (hiU32 v)) ⟨none, ts⟩
              (fun _ _ => ⟨none, ts⟩) := rfl
        rcases Run.of_mem hsm2 hr2 with ⟨_, hst⟩ | ⟨_, _, _, _, hu⟩ | ⟨rd2, acts2, rfl, _, _, hr3⟩
        · cases hst
        · simp [stWordReq_unsupported] at hu
        refine ⟨acts2, hr3, fun x hx => List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hx),
          ⟨rd1, by simp [v]⟩, ⟨rd2, by simp [v]⟩, ?_⟩
        intro r rd hmem _
        rcases List.mem_cons.mp hmem with h1 | htail1
        · cases h1; exact .inr (.inl (by simp [v]))
        · rcases List.mem_cons.mp htail1 with h2 | htail2
          · cases h2; exact .inr (.inr (by simp [v]))
          · exact .inl htail2
      | cons a as ihr =>
        intro acc acts' hrs_lt hr' hrd'
        have ha_lt := hrs_lt a (by simp)
        have hsm1 : ptxStep ⟨some (t, .loadLo (a :: as) acc), ts⟩ =
            .mem (fun _ => ldWordReq a) ⟨none, ts⟩
              (fun resp _ => ⟨some (t, .loadHi a as (resp.getD 0 0) acc), ts⟩) := rfl
        rcases Run.of_mem hsm1 hr' with ⟨_, hst⟩ | ⟨_, _, _, _, hu⟩ | ⟨rd1, acts1, rfl, hlen1, _, hr2⟩
        · cases hst
        · simp [ldWordReq_unsupported] at hu
        have hsm2 : ptxStep ⟨some (t, .loadHi a as (((ldWordReq a).resp rd1).getD 0 0) acc), ts⟩ =
            .mem (fun _ => ldWordReq (a + 4)) ⟨none, ts⟩
              (fun resp _ => ⟨some (t, .loadLo as (combineU32 (((ldWordReq a).resp rd1).getD 0 0) (resp.getD 0 0) :: acc)), ts⟩) := rfl
        rcases Run.of_mem hsm2 hr2 with ⟨_, hst⟩ | ⟨_, _, _, _, hu⟩ | ⟨rd2, acts2, rfl, hlen2, _, hr3⟩
        · cases hst
        · simp [ldWordReq_unsupported] at hu
        have hlen1' : (rd1 0).length = 4 := by
          simpa [ldWordReq_readLen] using hlen1 0 (by simp [ldWordReq, NV.Req.active])
        have hlen2' : (rd2 0).length = 4 := by
          simpa [ldWordReq_readLen] using hlen2 0 (by simp [ldWordReq, NV.Req.active])
        have h1 := hrd' a rd1 (by omega) (by simp) hlen1'
        have h2 := hrd' (a + 4) rd2 (by omega) (by simp) hlen2'
        have hresp1 : ((ldWordReq a).resp rd1).getD 0 0 = UInt32.ofNat (readLeNat initG a 4) := by
          rw [ldWordReq_resp_word a rd1 hlen1', h1, readLeNat_eq_leNat_initBytes]
        have hresp2 : ((ldWordReq (a + 4)).resp rd2).getD 0 0 = UInt32.ofNat (readLeNat initG (a + 4) 4) := by
          rw [ldWordReq_resp_word (a + 4) rd2 hlen2', h2, readLeNat_eq_leNat_initBytes]
        rw [hresp1, hresp2, combineU32_from_initG] at hr3
        rcases ihr (readU64 initG a :: acc) acts2 (fun x hx => hrs_lt x (List.mem_cons_of_mem a hx)) hr3
          (fun x rx hxlt hmem hxl => hrd' x rx hxlt (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hmem)) hxl) with
          ⟨tail, htail_run, htail_sub, hst1, hst2, hall_st⟩
        refine ⟨tail, htail_run, fun x hx => List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (htail_sub x hx)), ?_, ?_, ?_⟩
        · rcases hst1 with ⟨rd, hmem⟩
          exact ⟨rd, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (by simpa [List.reverse_cons, List.append_assoc] using hmem))⟩
        · rcases hst2 with ⟨rd, hmem⟩
          exact ⟨rd, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (by simpa [List.reverse_cons, List.append_assoc] using hmem))⟩
        · intro r rd hmem hst_op
          rcases List.mem_cons.mp hmem with h1' | htl1
          · cases h1'; simp [ldWordReq] at hst_op
          · rcases List.mem_cons.mp htl1 with h2' | htl2
            · cases h2'; simp [ldWordReq] at hst_op
            · rcases hall_st r rd htl2 hst_op with ht' | hs1 | hs2
              · exact .inl ht'
              · exact .inr (.inl (by simpa [List.reverse_cons, List.append_assoc] using hs1))
              · exact .inr (.inr (by simpa [List.reverse_cons, List.append_assoc] using hs2))
    rcases hloop t.reads [] acts ht_lt hrun1 hreads with ⟨tail, htail_run, htail_sub, hst_lo, hst_hi, hall_st⟩
    obtain ⟨ih_emit, ih_only⟩ := ih htail_run
      (fun u hu => hreads_lt u (List.mem_cons_of_mem t hu))
      (fun a rd halt hmem hlen => hreads a rd halt (htail_sub _ hmem) hlen)
    refine ⟨?_, ?_⟩
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu_ts
      · simpa using ⟨hst_lo, hst_hi⟩
      · rcases ih_emit u hu_ts with ⟨⟨r1, hm1⟩, ⟨r2, hm2⟩⟩
        exact ⟨⟨r1, htail_sub _ hm1⟩, ⟨r2, htail_sub _ hm2⟩⟩
    · intro r rd hmem hst_op
      rcases hall_st r rd hmem hst_op with ht' | hs1 | hs2
      · rcases ih_only r rd ht' hst_op with ⟨u, hu, hu_eq⟩
        exact ⟨u, List.mem_cons_of_mem t hu, hu_eq⟩
      · exact ⟨t, by simp, .inl (by simpa using hs1)⟩
      · exact ⟨t, by simp, .inr (by simpa using hs2)⟩

/-- Helper: if `(ctaTasks.flatMap (fun ts => ts.map writeAddr)).Nodup`, then two tasks with equal
`writeAddr` must compute the same value (in fact be the exact same task). -/
private theorem task_eq_of_writeAddr_eq {ctaTasks : List (List LoweredTask)}
    (hnd : (ctaTasks.flatMap (fun ts => ts.map LoweredTask.writeAddr)).Nodup)
    {ts1 ts2 : List LoweredTask} (h1 : ts1 ∈ ctaTasks) (h2 : ts2 ∈ ctaTasks)
    {t1 t2 : LoweredTask} (ht1 : t1 ∈ ts1) (ht2 : t2 ∈ ts2)
    (heq : t1.writeAddr = t2.writeAddr) : t1 = t2 := by
  have hflat : ∀ (l : List LoweredTask), (l.map LoweredTask.writeAddr).Nodup →
      ∀ a ∈ l, ∀ b ∈ l, a.writeAddr = b.writeAddr → a = b := by
    intro l
    induction l with
    | nil => intro _ _ ha; cases ha
    | cons x xs ih =>
      intro hnd' a ha b hb hab
      rcases List.nodup_cons.mp hnd' with ⟨hnot, hnd_xs⟩
      rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
      · rfl
      · exfalso; exact hnot (List.mem_map.mpr ⟨b, hb', hab.symm⟩)
      · exfalso; exact hnot (List.mem_map.mpr ⟨a, ha', hab⟩)
      · exact ih hnd_xs a ha' b hb' hab
  have hstep : ∀ (ls : List (List LoweredTask)), (ls.flatMap (fun ts => ts.map LoweredTask.writeAddr)).Nodup →
      ∀ a ∈ ls, ∀ b ∈ ls, ∀ x ∈ a, ∀ y ∈ b, x.writeAddr = y.writeAddr → x = y := by
    intro ls
    induction ls with
    | nil => intro _ _ ha; cases ha
    | cons hd tl ih =>
      intro hnd' a ha b hb x hx y hy hxy
      simp only [List.flatMap_cons, List.nodup_append] at hnd'
      rcases hnd' with ⟨hnd_hd, hnd_tl, hdisj⟩
      rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
      · exact hflat _ hnd_hd x hx y hy hxy
      · exfalso
        exact hdisj x.writeAddr (List.mem_map.mpr ⟨x, hx, rfl⟩)
          y.writeAddr (List.mem_flatMap.mpr ⟨b, hb', List.mem_map.mpr ⟨y, hy, rfl⟩⟩) hxy
      · exfalso
        exact hdisj y.writeAddr (List.mem_map.mpr ⟨y, hy, rfl⟩)
          x.writeAddr (List.mem_flatMap.mpr ⟨a, ha', List.mem_map.mpr ⟨x, hx, rfl⟩⟩) hxy.symm
      · exact ih hnd_tl a ha' b hb' x hx y hy hxy
  exact hstep ctaTasks hnd ts1 h1 ts2 h2 t1 ht1 t2 ht2 heq

set_option maxHeartbeats 800000 in
/-- **Progress Theorem (`buildPtx_exists_done`)**:
Every well-formed `buildPtxProgram ctaTasks initG` admits a consistent `.done m'` outcome under
`NV.Formal.Outcomes` (`rf = co = sc = Rel.empty`, `dep = readPo`). -/
theorem buildPtx_exists_done {ctaTasks : List (List LoweredTask)} (hwf : TasksWellFormed ctaTasks)
    (initG : GlobalMem) :
    ∃ m', NV.Formal.Outcomes (buildPtxProgram ctaTasks initG) (.done m') := by
  let P := buildPtxProgram ctaTasks initG
  let runs : List (List Act × End) := ctaTasks.map fun ts => (canonicalTasksActs initG ts, .exit)
  have hlen : runs.length = P.agents.length := by simp [runs, P, buildPtxProgram]
  have hzip_eq : P.agents.zip runs = ctaTasks.zipIdx.map fun (ts, tid) =>
      ({ init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } },
        (canonicalTasksActs initG ts, .exit)) := by
    simp only [P, buildPtxProgram, runs]
    have h1 : ∀ (l : List (List LoweredTask)) (k : Nat),
        (l.zipIdx k |>.map fun (ts, tid) =>
          ({ init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } } : Agent PtxState)).zip
          (l.map fun ts => (canonicalTasksActs initG ts, End.exit)) =
        (l.zipIdx k).map fun (ts, tid) =>
          ({ init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } },
            (canonicalTasksActs initG ts, End.exit)) := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons _ xs ih => intro k; simp [List.zipIdx_cons, ih (k + 1)]
    exact h1 ctaTasks 0
  have hruns_ok : ∀ p ∈ P.agents.zip runs, Run P.step p.1.init p.2.1 p.2.2 := by
    intro p hp
    rw [hzip_eq, List.mem_map] at hp
    rcases hp with ⟨⟨ts, _⟩, _, rfl⟩
    exact canonicalTasksActs_run initG ts
  let evs : List Ev := P.events runs
  have hjoined : P.joined runs = [] := by
    simp only [Program.joined, hzip_eq, List.flatMap_map, List.flatMap_eq_nil_iff]
    intro ⟨ts, _⟩ _
    have hact_ok := ptxStep_run_acts_from_tasks (canonicalTasksActs_run initG ts) (fun _ hx => hx) (fun _ _ hq => by cases hq)
    simp only [List.filterMap_eq_nil_iff]
    intro act hact
    rcases hact_ok act hact with ⟨_, _, _, _, _, h1 | h1, _⟩ | ⟨_, _, _, _, h1 | h1⟩ <;> simp [h1]
  let c : Candidate P :=
    { runs := runs
      length := hlen
      runs_ok := hruns_ok
      evs := evs
      perm := List.Perm.refl _
      rf := Rel.empty
      co := Rel.empty
      sc := Rel.empty
      collects := Program.collectsOk_nil P hjoined
      dep := readPo evs
      dep_ok := fun _ _ hd => NV.Formal.semDep_readPo P hd }
  have hshape : ∀ v ∈ evs,
      (v.e.kind = .read ∨ v.e.kind = .write) ∧ v.e.scope = .thread ∧
      v.e.acquire = false ∧ v.e.release = false ∧ v.e.reduction = false ∧
      v.e.proxy = .generic ∧ v.rmwRead = false ∧ v.after = [] ∧
      v.loc.space = .global ∧ v.loc.owner = 0 ∧ v.size = 4 ∧ v.loc.addr % 4 = 0 ∧
      (v.e.kind = .read → v.val = NV.initBytes P.mem v.key) := by
    intro v hv
    simp only [evs, Program.events, hzip_eq, List.flatMap_map, List.mem_flatMap, List.mem_append] at hv
    rcases hv with ⟨⟨ts, tid⟩, hts_zip, hv_mem⟩
    have hts : ts ∈ ctaTasks := mem_of_mem_zipIdx hts_zip
    have hact_ok := ptxStep_run_acts_from_tasks (canonicalTasksActs_run initG ts) (fun _ hx => hx) (fun _ _ hq => by cases hq)
    have hplain : ∀ act ∈ canonicalTasksActs initG ts, act.plain = true := by
      intro act ha
      rcases hact_ok act ha with ⟨_, _, _, _, _, h1 | h1, _⟩ | ⟨_, _, _, _, h1 | h1⟩ <;> simp [h1, Act.plain]
    rw [Program.asyncEvents_plain _ _ _ _ _ hplain] at hv_mem
    rcases hv_mem with hv_mem | hnil
    · have hact_in_aux : ∀ (l : List Act) (ctr : Nat → Nat),
          v ∈ P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } } ctr l →
          ∃ act ∈ l, ∃ c', v ∈ P.actEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } } c' act := by
        intro l
        induction l with
        | nil => intro _ hm; simp [Program.agentEvents] at hm
        | cons a as ih =>
          intro ctr hm
          simp only [Program.agentEvents, List.mem_append] at hm
          rcases hm with ha | htail
          · exact ⟨a, by simp, ctr, ha⟩
          · rcases ih _ htail with ⟨b, hb, c', hb'⟩
            exact ⟨b, List.mem_cons_of_mem a hb, c', hb'⟩
      rcases hact_in_aux _ _ hv_mem with ⟨act, hact_mem, ctr, hv_act⟩
      simp only [canonicalTasksActs, List.mem_flatMap] at hact_mem
      rcases hact_mem with ⟨t, ht, hact_t⟩
      simp only [canonicalTaskActs, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hact_t
      rcases hact_t with hread_t | hst_lo | hst_hi
      · have hread_form_aux : ∀ (rs : List Nat), act ∈ canonicalReadActs initG rs →
            ∃ a ∈ rs,
              act = .mem (ldWordReq a) (fun _ => NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4)) ∨
              act = .mem (ldWordReq (a + 4)) (fun _ => NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a + 4 }, 4)) := by
          intro rs
          induction rs with
          | nil => intro h0; simp [canonicalReadActs] at h0
          | cons a as ihr =>
            intro h0
            simp only [canonicalReadActs, List.mem_cons] at h0
            rcases h0 with rfl | rfl | htail
            · exact ⟨a, by simp, .inl rfl⟩
            · exact ⟨a, by simp, .inr rfl⟩
            · rcases ihr htail with ⟨b, hb, heq⟩
              exact ⟨b, List.mem_cons_of_mem a hb, heq⟩
        rcases hread_form_aux t.reads hread_t with ⟨a, ha, rfl | rfl⟩
        · obtain ⟨hmod, hlt⟩ := hwf.reads_aligned ts hts t ht a ha
          rw [actEvents_ldWord P _ ctr (by omega) _ (by simp [NV.initBytes])] at hv_act
          simp only [List.mem_singleton] at hv_act; subst hv_act
          exact ⟨.inl rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by simp only [ldEv]; omega, fun _ => rfl⟩
        · obtain ⟨hmod, hlt⟩ := hwf.reads_aligned ts hts t ht a ha
          rw [actEvents_ldWord P _ ctr (by omega) _ (by simp [NV.initBytes])] at hv_act
          simp only [List.mem_singleton] at hv_act; subst hv_act
          exact ⟨.inl rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by simp only [ldEv]; omega, fun _ => rfl⟩
      · subst hst_lo
        obtain ⟨hmod, hlt⟩ := hwf.writes_aligned ts hts t ht
        rw [actEvents_stWord P _ ctr (by omega)] at hv_act
        simp only [List.mem_singleton] at hv_act; subst hv_act
        exact ⟨.inr rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by simp only [stEv]; omega, fun h => by cases h⟩
      · subst hst_hi
        obtain ⟨hmod, hlt⟩ := hwf.writes_aligned ts hts t ht
        rw [actEvents_stWord P _ ctr (by omega)] at hv_act
        simp only [List.mem_singleton] at hv_act; subst hv_act
        exact ⟨.inr rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by simp only [stEv]; omega, fun h => by cases h⟩
    · cases hnil
  have hflat : evs = ctaTasks.zipIdx.flatMap fun (ts, tid) =>
      P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
        (fun _ => 0) (canonicalTasksActs initG ts) := by
    simp only [evs, Program.events, hzip_eq, List.flatMap_map]
    apply List.flatMap_congr
    intro ⟨ts, _⟩ _
    have hact_ok := ptxStep_run_acts_from_tasks (canonicalTasksActs_run initG ts) (fun _ hx => hx) (fun _ _ hq => by cases hq)
    have hplain : ∀ act ∈ canonicalTasksActs initG ts, act.plain = true := by
      intro act ha
      rcases hact_ok act ha with ⟨_, _, _, _, _, h1 | h1, _⟩ | ⟨_, _, _, _, h1 | h1⟩ <;> simp [h1, Act.plain]
    rw [Program.asyncEvents_plain _ _ _ _ _ hplain, List.append_nil]
  have hts_inj : ∀ i j : Fin evs.length, evs[i].e.thread = evs[j].e.thread →
      evs[i].seq = evs[j].seq → i = j := by
    have hnodup : (evs.map fun v => (v.e.thread, v.seq)).Nodup := by
      rw [hflat, List.map_flatMap]
      apply NV.Formal.nodup_flatMap
      · intro ⟨ts, tid⟩ hmem
        have hts : ts ∈ ctaTasks := mem_of_mem_zipIdx hmem
        have hact_ok := ptxStep_run_acts_from_tasks (canonicalTasksActs_run initG ts) (fun _ hx => hx) (fun _ _ hq => by cases hq)
        have hthr_act : ∀ (b : Act) (c' : Nat → Nat) (v : Ev), ActFromTasks ts b →
            v ∈ P.actEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } } c' b →
            v.e.thread = tid := by
          intro b c' v hb hv'
          rcases hb with ⟨t, ht, a, ha, rd, rfl | rfl, hlen⟩ | ⟨t, ht, _, rd, rfl | rfl⟩
          · rw [actEvents_ldWord P _ c' (by have := (hwf.reads_aligned ts hts t ht a ha).2; omega) rd hlen] at hv'
            simp only [List.mem_singleton] at hv'; subst hv'; rfl
          · rw [actEvents_ldWord P _ c' (by have := (hwf.reads_aligned ts hts t ht a ha).2; omega) rd hlen] at hv'
            simp only [List.mem_singleton] at hv'; subst hv'; rfl
          · rw [actEvents_stWord P _ c' (by have := (hwf.writes_aligned ts hts t ht).2; omega)] at hv'
            simp only [List.mem_singleton] at hv'; subst hv'; rfl
          · rw [actEvents_stWord P _ c' (by have := (hwf.writes_aligned ts hts t ht).2; omega)] at hv'
            simp only [List.mem_singleton] at hv'; subst hv'; rfl
        have h1 : ∀ (acts : List Act) (ctr : Nat → Nat),
            (∀ act ∈ acts, ActFromTasks ts act) →
            ((P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } } ctr acts).map
              fun v => (v.e.thread, v.seq)).Pairwise fun x y => x.1 = y.1 ∧ x.2 < y.2 := by
          intro acts
          induction acts with
          | nil => intro _ _; simp [Program.agentEvents]
          | cons act rest ih =>
            intro ctr hok
            simp only [Program.agentEvents, List.map_append, List.pairwise_append]
            refine ⟨?_, ih _ (fun x hx => hok x (List.mem_cons_of_mem act hx)), ?_⟩
            · rcases hok act (by simp) with ⟨t, ht, a, ha, rd, rfl | rfl, hlen⟩ | ⟨t, ht, _, rd, rfl | rfl⟩
              · rw [actEvents_ldWord P _ ctr (by have := (hwf.reads_aligned ts hts t ht a ha).2; omega) rd hlen]; simp
              · rw [actEvents_ldWord P _ ctr (by have := (hwf.reads_aligned ts hts t ht a ha).2; omega) rd hlen]; simp
              · rw [actEvents_stWord P _ ctr (by have := (hwf.writes_aligned ts hts t ht).2; omega)]; simp
              · rw [actEvents_stWord P _ ctr (by have := (hwf.writes_aligned ts hts t ht).2; omega)]; simp
            · intro p hp q hq
              simp only [List.mem_map] at hp hq
              rcases hp with ⟨vp, hvp, rfl⟩; rcases hq with ⟨vq, hvq, rfl⟩
              have hlt_seq := NV.Formal.seq_lt P { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
                ctr [act] rest (by simpa [Program.agentEvents] using hvp) hvq
              have hp_t : vp.e.thread = tid := hthr_act act ctr vp (hok act (by simp)) hvp
              have hq_t : vq.e.thread = tid := by
                let ag : Agent PtxState := { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
                have hwalk : ∀ (rs : List Act) (c' : Nat → Nat),
                    (∀ x ∈ rs, ActFromTasks ts x) → vq ∈ P.agentEvents ag c' rs → vq.e.thread = tid := by
                  intro rs
                  induction rs with
                  | nil => intro _ _ hv0; simp [Program.agentEvents] at hv0
                  | cons r0 rs0 ihr0 =>
                    intro c' hok0 hv0
                    simp only [Program.agentEvents, List.mem_append] at hv0
                    rcases hv0 with h0 | ht0
                    · exact hthr_act r0 c' vq (hok0 r0 (by simp)) h0
                    · exact ihr0 _ (fun x hx => hok0 x (List.mem_cons_of_mem r0 hx)) ht0
                exact hwalk rest _ (fun x hx => hok x (List.mem_cons_of_mem act hx)) hvq
              exact ⟨by rw [hp_t, hq_t], hlt_seq (by rw [hp_t, hq_t])⟩
        exact (h1 _ _ hact_ok).imp fun h => by intro heq; have := congrArg Prod.snd heq; omega
      · exact (NV.Formal.zipIdx_lt ctaTasks 0).imp_of_mem fun hx hy hlt => by
          intro p hp q hq heq
          simp only [List.mem_map] at hp hq
          rcases hp with ⟨vp, hvp, rfl⟩; rcases hq with ⟨vq, hvq, rfl⟩
          have hthr_any : ∀ (ts' : List LoweredTask) (tid' : Nat) (v : Ev),
              ts' ∈ ctaTasks →
              v ∈ P.agentEvents { init := ⟨none, ts'⟩, tid := tid', lanes := 1, place := { cta := tid', cluster := 0, gpu := 0 } }
                (fun _ => 0) (canonicalTasksActs initG ts') →
              v.e.thread = tid' := by
            intro ts' tid' v hts' hv'
            have hok' := ptxStep_run_acts_from_tasks (canonicalTasksActs_run initG ts') (fun _ hx => hx) (fun _ _ hq => by cases hq)
            have hwalk_any : ∀ (l : List Act) (c' : Nat → Nat), (∀ x ∈ l, ActFromTasks ts' x) →
                v ∈ P.agentEvents { init := ⟨none, ts'⟩, tid := tid', lanes := 1, place := { cta := tid', cluster := 0, gpu := 0 } } c' l →
                v.e.thread = tid' := by
              intro l
              induction l with
              | nil => intro _ _ hv0; simp [Program.agentEvents] at hv0
              | cons a0 as0 iha =>
                intro c' hok0 hv0
                simp only [Program.agentEvents, List.mem_append] at hv0
                rcases hv0 with ha0 | htl0
                · rcases hok0 a0 (by simp) with ⟨t', ht', a', ha', rd', rfl | rfl, hlen'⟩ | ⟨t', ht', w', rd', rfl | rfl⟩
                  · rw [actEvents_ldWord P _ c' (by have := (hwf.reads_aligned ts' hts' t' ht' a' ha').2; omega) rd' hlen'] at ha0
                    simp only [List.mem_singleton] at ha0; subst ha0; rfl
                  · rw [actEvents_ldWord P _ c' (by have := (hwf.reads_aligned ts' hts' t' ht' a' ha').2; omega) rd' hlen'] at ha0
                    simp only [List.mem_singleton] at ha0; subst ha0; rfl
                  · rw [actEvents_stWord P _ c' (by have := (hwf.writes_aligned ts' hts' t' ht').2; omega)] at ha0
                    simp only [List.mem_singleton] at ha0; subst ha0; rfl
                  · rw [actEvents_stWord P _ c' (by have := (hwf.writes_aligned ts' hts' t' ht').2; omega)] at ha0
                    simp only [List.mem_singleton] at ha0; subst ha0; rfl
                · exact iha _ (fun x hx => hok0 x (List.mem_cons_of_mem a0 hx)) htl0
            exact hwalk_any _ _ hok' hv'
          have ht1 := hthr_any _ _ vp (mem_of_mem_zipIdx hx) hvp
          have ht2 := hthr_any _ _ vq (mem_of_mem_zipIdx hy) hvq
          have := congrArg Prod.fst heq
          omega
    intro i j ht hs
    have hi : i.val < (evs.map fun v => (v.e.thread, v.seq)).length := by simp [i.isLt]
    have hj : j.val < (evs.map fun v => (v.e.thread, v.seq)).length := by simp [j.isLt]
    have heq_map : (evs.map fun v => (v.e.thread, v.seq))[i.val]'hi =
        (evs.map fun v => (v.e.thread, v.seq))[j.val]'hj := by
      simp only [List.getElem_map]
      exact Prod.ext ht hs
    exact Fin.ext ((List.Nodup.getElem_inj_iff hnodup).mp heq_map)
  have hcons : c.exec.consistent = true := by
    have his : ∀ a b : Fin evs.length, c.exec.issue a b = false := by
      intro a b
      have ha_af : evs[b.val].after = [] := (hshape evs[b.val] (List.getElem_mem b.isLt)).2.2.2.2.2.2.2.1
      simp [c, Candidate.exec, toExec, ha_af]
    have hrmw : ∀ a b : Fin evs.length, c.exec.rmw a b = false := by
      intro a b
      have ha_r : evs[a.val].rmwRead = false := (hshape evs[a.val] (List.getElem_mem a.isLt)).2.2.2.2.2.2.1
      simp [c, Candidate.exec, toExec, ha_r]
    have hbar : ∀ a b : Fin evs.length, c.exec.bar a b = false := by
      intro a b
      rcases (hshape evs[a.val] (List.getElem_mem a.isLt)).1 with hk | hk <;>
        simp [c, Candidate.exec, toExec, hk]
    have hpo_irref : ∀ a : Fin evs.length, c.exec.po a a = false := by
      intro a; simp [c, Candidate.exec, toExec]
    have hpo_trans : ∀ a b d : Fin evs.length, c.exec.po a b = true → c.exec.po b d = true → c.exec.po a d = true := by
      intro a b d hab hbd
      rw [Candidate.po_iff] at hab hbd ⊢
      exact ⟨hab.1.trans hbd.1, Nat.lt_trans hab.2 hbd.2⟩
    have htc_po : ∀ a b : Fin evs.length, Rel.tc c.exec.po a b = true → c.exec.po a b = true := by
      intro a b h
      rw [Rel.tc_iff_transGen] at h
      induction h with
      | single h1 => exact h1
      | tail _ h2 ih => exact hpo_trans _ _ _ ih h2
    have hord_sub_po : ∀ a b : Fin evs.length, c.exec.order a b = true → c.exec.po a b = true := by
      intro a b h
      simp only [Execution.order, Rel.get_union, his a b, Bool.or_false] at h
      exact h
    have hpoWF : c.exec.poWF = true := by
      simp only [Execution.poWF, Execution.strictOrder, Rel.irreflexive_iff, Rel.subset_iff,
        Rel.get_comp, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies,
        Rel.acyclic]
      refine ⟨⟨⟨⟨hpo_irref, fun a d ⟨b, hab, hbd⟩ => hpo_trans a b d hab hbd⟩, ?_⟩, ?_⟩, ?_⟩
      · intro a b hab
        rw [Candidate.po_iff] at hab
        have hth : evs[a.val].e.thread = evs[b.val].e.thread := hab.1
        simp [c, Execution.sameThread, Execution.thr, Candidate.exec, toExec, hth]
      · intro a b
        by_cases heq : a = b
        · simp [heq]
        · by_cases hth : evs[a.val].e.thread = evs[b.val].e.thread
          · have hne : evs[a].seq ≠ evs[b].seq := fun hs => heq (hts_inj a b hth hs)
            rcases lt_or_gt_of_ne hne with hlt | hgt
            · have hp : c.exec.po a b = true := (Candidate.po_iff c).2 ⟨hth, hlt⟩
              simp [hp]
            · have hp : c.exec.po b a = true := (Candidate.po_iff c).2 ⟨hth.symm, hgt⟩
              simp [hp]
          · simp [c, Execution.sameThread, Execution.thr, Candidate.exec, toExec, hth]
      · intro a
        cases htc : Rel.tc c.exec.order a a with
        | false => rfl
        | true =>
          have hpo_aa := htc_po a a (Rel.tc_mono hord_sub_po htc)
          exact absurd hpo_aa (by rw [hpo_irref a]; decide)
    have hrfWF : c.exec.rfWF = true := by
      simp only [Execution.rfWF, Rel.subset_iff, Bool.and_eq_true, List.all_eq_true,
        List.mem_finRange, true_implies]
      refine ⟨fun a b h => by simp [c, Candidate.exec, toExec, Rel.empty] at h, ?_⟩
      intro r
      have hfilt : (List.finRange evs.length).filter (fun w => c.exec.rf w r) = [] := by
        simp [c, Candidate.exec, toExec, Rel.empty]
      rw [hfilt]
      by_cases hr : c.exec.reads r = true
      · simp only [hr, Bool.not_true, Bool.false_or, beq_iff_eq]
        have hrk : evs[r.val].e.kind = .read := by
          simpa [Candidate.reads_iff, Event.isRead] using hr
        have hval : evs[r.val].val = NV.initBytes P.mem evs[r.val].key :=
          (hshape evs[r.val] (List.getElem_mem r.isLt)).2.2.2.2.2.2.2.2.2.2.2.2 hrk
        have hm : evs[r.val] ∈ evs := List.getElem_mem r.isLt
        have hlt := List.idxOf_lt_length_of_mem (List.mem_map_of_mem (f := Ev.key) hm)
        have hget : Option.map Ev.key evs[NV.code evs evs[r.val]]? = some evs[r.val].key := by
          rw [← List.getElem?_map, NV.code, List.getElem?_eq_getElem hlt, List.getElem_idxOf hlt]
        simpa [c, Candidate.exec, toExec, hget] using hval
      · simp [hr]
    have hwrites_uniq : ∀ a b : Fin evs.length,
        c.exec.writes a = true → c.exec.writes b = true →
        (c.exec.ev a).addr = (c.exec.ev b).addr → a = b := by
      intro a b hwa hwb haddr
      have hkey : evs[a].key = evs[b].key := (Candidate.addr_iff c).1 haddr
      have hwnodup : ((evs.filter (fun v => v.e.isWrite)).map Ev.key).Nodup := by
        have hw_keys_agent : ∀ (ts : List LoweredTask) (tid : Nat) (ctr : Nat → Nat),
            ts ∈ ctaTasks →
            ((P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
              ctr (canonicalTasksActs initG ts)).filter (fun v => v.e.isWrite)).map Ev.key =
            ts.flatMap fun t =>
              [ ({ space := .global, owner := 0, addr := t.writeAddr }, 4),
                ({ space := .global, owner := 0, addr := t.writeAddr + 4 }, 4) ] := by
          intro ts tid ctr hts
          have hgen : ∀ (l : List LoweredTask) (c0 : Nat → Nat), (∀ t ∈ l, t ∈ ts) →
              ((P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
                c0 (l.flatMap (canonicalTaskActs initG))).filter (fun v => v.e.isWrite)).map Ev.key =
              l.flatMap fun t =>
                [ ({ space := .global, owner := 0, addr := t.writeAddr }, 4),
                  ({ space := .global, owner := 0, addr := t.writeAddr + 4 }, 4) ] := by
            intro l
            induction l with
            | nil => intro _ _; simp [Program.agentEvents]
            | cons t rest ihl =>
              intro c0 hsub
              have ht := hsub t (by simp)
              obtain ⟨_, hlt⟩ := hwf.writes_aligned ts hts t ht
              simp only [List.flatMap_cons, canonicalTaskActs, NV.Formal.agentEvents_app,
                List.filter_append, List.map_append]
              have hreads_empty : ∀ (rs : List Nat) (c1 : Nat → Nat), (∀ a ∈ rs, a ∈ t.reads) →
                  (P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
                    c1 (canonicalReadActs initG rs)).filter (fun v => v.e.isWrite) = [] := by
                intro rs
                induction rs with
                | nil => intro _ _; simp [canonicalReadActs, Program.agentEvents]
                | cons a as ihr =>
                  intro c1 hrs
                  obtain ⟨_, halt⟩ := hwf.reads_aligned ts hts t ht a (hrs a (by simp))
                  simp only [canonicalReadActs, Program.agentEvents, List.filter_append]
                  rw [actEvents_ldWord P _ _ (by omega) _ (by simp [NV.initBytes]),
                      actEvents_ldWord P _ _ (by omega) _ (by simp [NV.initBytes])]
                  have hld_nw : ∀ (s a' : Nat) (bs : List UInt8), (ldEv tid s a' bs).e.isWrite = false :=
                    fun _ _ _ => rfl
                  simp only [List.filter_cons, List.filter_nil, hld_nw, Bool.false_eq_true, ↓reduceIte,
                    List.nil_append]
                  exact ihr _ (fun x hx => hrs x (List.mem_cons_of_mem a hx))
              rw [hreads_empty t.reads c0 (fun _ h => h), List.map_nil, List.nil_append]
              simp only [Program.agentEvents, List.append_nil, List.filter_append, List.map_append]
              rw [actEvents_stWord P _ _ (by omega), actEvents_stWord P _ _ (by omega)]
              have hst_w : ∀ (s a' : Nat) (w : UInt32), (stEv tid s a' w).e.isWrite = true :=
                fun _ _ _ => rfl
              simp only [List.filter_cons, List.filter_nil, hst_w, ↓reduceIte, List.map_cons,
                List.map_nil, List.cons_append, List.nil_append]
              simp only [stEv, Ev.key]
              congr 2
              exact ihl _ (fun x hx => hsub x (List.mem_cons_of_mem t hx))
          exact hgen ts ctr (fun _ h => h)
        have hflat_keys : (evs.filter (fun v => v.e.isWrite)).map Ev.key =
            (ctaTasks.flatMap fun ts => ts.map LoweredTask.writeAddr).flatMap fun w =>
              [ ({ space := .global, owner := 0, addr := w }, 4),
                ({ space := .global, owner := 0, addr := w + 4 }, 4) ] := by
          rw [hflat, List.filter_flatMap, List.map_flatMap]
          have h1 : ∀ (l : List (List LoweredTask)) (k : Nat), (∀ ts ∈ l, ts ∈ ctaTasks) →
              (l.zipIdx k).flatMap (fun (ts, tid) =>
                ((P.agentEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } }
                  (fun _ => 0) (canonicalTasksActs initG ts)).filter (fun v => v.e.isWrite)).map Ev.key) =
              (l.flatMap fun ts => ts.map LoweredTask.writeAddr).flatMap fun w =>
                [ ({ space := .global, owner := 0, addr := w }, 4),
                  ({ space := .global, owner := 0, addr := w + 4 }, 4) ] := by
            intro l
            induction l with
            | nil => intro _ _; rfl
            | cons x xs ih =>
              intro k hsub
              simp only [List.zipIdx_cons, List.flatMap_cons]
              rw [hw_keys_agent x k (fun _ => 0) (hsub x (by simp)),
                  ih (k + 1) (fun y hy => hsub y (List.mem_cons_of_mem x hy)),
                  List.flatMap_append, List.flatMap_map]
          exact h1 ctaTasks 0 (fun _ h => h)
        rw [hflat_keys]
        have h_all_mod : ∀ w ∈ ctaTasks.flatMap (fun ts => ts.map LoweredTask.writeAddr), w % 8 = 0 := by
          intro w hw
          simp only [List.mem_flatMap, List.mem_map] at hw
          rcases hw with ⟨ts, hts, t, ht, rfl⟩
          exact (hwf.writes_aligned ts hts t ht).1
        have hnodup_pairs : ∀ (ws : List Nat), ws.Nodup → (∀ w ∈ ws, w % 8 = 0) →
            (ws.flatMap fun w =>
              [ (({ space := Space.global, owner := 0, addr := w } : NV.Loc), 4),
                (({ space := Space.global, owner := 0, addr := w + 4 } : NV.Loc), 4) ]).Nodup := by
          intro ws
          induction ws with
          | nil => intro _ _; simp
          | cons w rest ihw =>
            intro hnd hmod
            rcases List.nodup_cons.mp hnd with ⟨hnotin, hnd_rest⟩
            simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.nodup_cons]
            refine ⟨?_, ?_, ihw hnd_rest (fun x hx => hmod x (List.mem_cons_of_mem w hx))⟩
            · intro hmem
              rcases List.mem_cons.mp hmem with heq | hrest_mem
              · simp at heq
              · simp only [List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hrest_mem
                rcases hrest_mem with ⟨u, hu, heq | heq⟩
                · simp only [Prod.mk.injEq, Loc.mk.injEq, and_true, true_and] at heq
                  exact hnotin (heq ▸ hu)
                · simp only [Prod.mk.injEq, Loc.mk.injEq, and_true, true_and] at heq
                  have hm1 := hmod w (by simp)
                  have hm2 := hmod u (List.mem_cons_of_mem w hu)
                  omega
            · intro hrest_mem
              simp only [List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false] at hrest_mem
              rcases hrest_mem with ⟨u, hu, heq | heq⟩
              · simp only [Prod.mk.injEq, Loc.mk.injEq, and_true, true_and] at heq
                have hm1 := hmod w (by simp)
                have hm2 := hmod u (List.mem_cons_of_mem w hu)
                omega
              · simp only [Prod.mk.injEq, Loc.mk.injEq, and_true, true_and] at heq
                have : w = u := by omega
                exact hnotin (this ▸ hu)
        exact hnodup_pairs _ hwf.writes_nodup h_all_mod
      by_contra hne
      have hdup : ¬ ((evs.filter (fun v => v.e.isWrite)).map Ev.key).Nodup := by
        have hcnt : 2 ≤ (evs.filter (fun v => v.e.isWrite)).countP (fun v => v.key == evs[a].key) := by
          have h1 : ∀ (l : List Ev) (key : NV.Loc × Nat),
              (l.filter (fun v => v.e.isWrite)).countP (fun v => v.key == key) =
              l.countP (fun v => v.e.isWrite && (v.key == key)) := by
            intro l key
            induction l with
            | nil => rfl
            | cons x xs ihx =>
              cases hx : x.e.isWrite with
              | false =>
                simp only [List.filter_cons, List.countP_cons, hx, Bool.false_and,
                  Bool.false_eq_true, ↓reduceIte, ihx]
                omega
              | true =>
                simp only [List.filter_cons, List.countP_cons, hx, Bool.true_and, ↓reduceIte, ihx]
          rw [h1 evs evs[a].key]
          have hge : ∀ (l : List Ev) (p : Ev → Bool) (i j : Fin l.length),
              i ≠ j → p l[i] = true → p l[j] = true → 2 ≤ l.countP p := by
            intro l p
            induction l with
            | nil => intro i; exact Fin.elim0 i
            | cons x xs ihl =>
              intro i j hij hi hj
              rcases i with ⟨iv, ilt⟩; rcases j with ⟨jv, jlt⟩
              cases iv with
              | zero =>
                cases jv with
                | zero => exact absurd rfl hij
                | succ jv' =>
                  simp only [Fin.getElem_fin, List.getElem_cons_zero] at hi
                  simp only [Fin.getElem_fin, List.getElem_cons_succ] at hj
                  have hj_lt : jv' < xs.length := Nat.lt_of_succ_lt_succ jlt
                  have h1 : 1 ≤ xs.countP p := List.countP_pos_iff.mpr ⟨xs[jv']'hj_lt, List.getElem_mem hj_lt, hj⟩
                  rw [List.countP_cons, hi]; simp only [↓reduceIte]; omega
              | succ iv' =>
                cases jv with
                | zero =>
                  simp only [Fin.getElem_fin, List.getElem_cons_succ] at hi
                  simp only [Fin.getElem_fin, List.getElem_cons_zero] at hj
                  have hi_lt : iv' < xs.length := Nat.lt_of_succ_lt_succ ilt
                  have h1 : 1 ≤ xs.countP p := List.countP_pos_iff.mpr ⟨xs[iv']'hi_lt, List.getElem_mem hi_lt, hi⟩
                  rw [List.countP_cons, hj]; simp only [↓reduceIte]; omega
                | succ jv' =>
                  have hi_lt : iv' < xs.length := Nat.lt_of_succ_lt_succ ilt
                  have hj_lt : jv' < xs.length := Nat.lt_of_succ_lt_succ jlt
                  have hij' : (⟨iv', hi_lt⟩ : Fin xs.length) ≠ ⟨jv', hj_lt⟩ := by
                    intro heq; exact hij (Fin.ext (congrArg Nat.succ (congrArg Fin.val heq)))
                  have h2 := ihl ⟨iv', hi_lt⟩ ⟨jv', hj_lt⟩ hij' hi hj
                  rw [List.countP_cons]; cases p x <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
          have hwa' : evs[a.val].e.isWrite = true := hwa
          have hwb' : evs[b.val].e.isWrite = true := hwb
          have hkey' : evs[b.val].key = evs[a.val].key := hkey.symm
          exact hge evs (fun v => v.e.isWrite && (v.key == evs[a].key)) a b hne
            (by simp [hwa'])
            (by simp [hwb', hkey'])
        intro hnd
        have hle1_aux : ∀ (ls : List (NV.Loc × Nat)), ls.Nodup → ls.countP (fun k => k == evs[a].key) ≤ 1 := by
          intro ls
          induction ls with
          | nil => intro _; simp
          | cons k ks ihk =>
            intro hnd'
            rcases List.nodup_cons.mp hnd' with ⟨hnot, hnd_ks⟩
            by_cases hkeq : k = evs[a].key
            · subst hkeq
              have hzero : ks.countP (fun x => x == evs[a].key) = 0 := by
                rw [List.countP_eq_zero]
                intro x hx
                simp only [beq_iff_eq]
                intro heqx
                exact hnot (heqx ▸ hx)
              rw [List.countP_cons, beq_self_eq_true]; simp only [↓reduceIte, hzero]; omega
            · have hne_b : (k == evs[a].key) = false := beq_eq_false_iff_ne.mpr hkeq
              rw [List.countP_cons, hne_b]; simp only [Bool.false_eq_true, ↓reduceIte]
              exact ihk hnd_ks
        have hle1 := hle1_aux _ hnd
        have hmap_cnt : ((evs.filter (fun v => v.e.isWrite)).map Ev.key).countP (fun k => k == evs[a].key) =
            (evs.filter (fun v => v.e.isWrite)).countP (fun v => v.key == evs[a].key) := by
          rw [List.countP_map]; rfl
        omega
      exact hdup hwnodup
    have hcoWF : c.exec.coWF = true := by
      simp only [Execution.coWF, Execution.strictOrder, Rel.irreflexive_iff, Rel.subset_iff,
        Rel.get_comp, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies]
      refine ⟨⟨⟨fun a => by simp [c, Candidate.exec, toExec, Rel.empty],
               fun a b ⟨_, h, _⟩ => by simp [c, Candidate.exec, toExec, Rel.empty] at h⟩,
               fun a b h => by simp [c, Candidate.exec, toExec, Rel.empty] at h⟩, ?_⟩
      intro a b
      by_cases heq : a = b
      · simp [heq]
      · by_cases hcond : c.exec.writes a && c.exec.writes b && ((c.exec.ev a).addr == (c.exec.ev b).addr) && c.exec.strongR a b
        · simp only [Bool.and_eq_true, beq_iff_eq] at hcond
          exact absurd (hwrites_uniq a b hcond.1.1.1 hcond.1.1.2 hcond.1.2) heq
        · simp [hcond]
    have hscWF : c.exec.scWF = true := by
      simp only [Execution.scWF, Execution.strictOrder, Rel.irreflexive_iff, Rel.subset_iff,
        Rel.get_comp, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies]
      refine ⟨⟨⟨fun a => by simp [c, Candidate.exec, toExec, Rel.empty],
               fun a b ⟨_, h, _⟩ => by simp [c, Candidate.exec, toExec, Rel.empty] at h⟩,
               fun a b h => by simp [c, Candidate.exec, toExec, Rel.empty] at h⟩, ?_⟩
      intro a b
      rcases (hshape evs[a.val] (List.getElem_mem a.isLt)).1 with hk | hk <;>
        simp [c, Candidate.exec, toExec, Event.isFenceSC, hk]
    have hdep_sub_po : ∀ a b : Fin evs.length, c.exec.dep a b = true → c.exec.po a b = true := by
      intro a b h
      have ha_r : evs[a].rmwRead = false := (hshape evs[a.val] (List.getElem_mem a.isLt)).2.2.2.2.2.2.1
      simp only [c, Candidate.exec, toExec, Rel.get_union, Rel.get_ofFn, readPo, ha_r,
        Bool.false_and, Bool.false_or, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
      exact (Candidate.po_iff c).2 ⟨h.1.2, h.2⟩
    have hrmwWF : c.exec.rmwWF = true := by
      simp only [Execution.rmwWF, Rel.subset_iff, Bool.and_eq_true, List.all_eq_true,
        List.mem_finRange, true_implies]
      refine ⟨⟨fun a b h => (by rw [hrmw a b] at h; cases h), fun a b => by simp [hrmw a b]⟩, hdep_sub_po⟩
    have hbarWF : c.exec.barWF = true := by
      simp only [Execution.barWF, List.all_eq_true, List.mem_finRange, true_implies]
      intro a b; simp [hbar a b]
    have hnoThinAir : c.exec.noThinAir = true := by
      simp only [Execution.noThinAir, Rel.acyclic, Rel.irreflexive_iff]
      intro a
      cases htc : Rel.tc (c.exec.rf ∪ c.exec.dep) a a with
      | false => rfl
      | true =>
        have hsub : ∀ x y, (c.exec.rf ∪ c.exec.dep) x y = true → c.exec.po x y = true := by
          intro x y h
          simp only [Rel.get_union, Bool.or_eq_true] at h
          rcases h with hrf | hdep
          · simp [c, Candidate.exec, toExec, Rel.empty] at hrf
          · exact hdep_sub_po x y hdep
        have hpo_aa := htc_po a a (Rel.tc_mono hsub htc)
        exact absurd hpo_aa (by rw [hpo_irref a]; decide)
    have hatomicity : c.exec.atomicity = true := by
      simp only [Execution.atomicity, Rel.isEmpty_iff, Rel.get_inter]
      intro a b; simp [hrmw a b]
    have hobs_false : ∀ a b : Fin evs.length, c.exec.observation a b = false := by
      intro a b
      have ha_r : evs[a.val].rmwRead = false := (hshape evs[a.val] (List.getElem_mem a.isLt)).2.2.2.2.2.2.1
      simp [Execution.observation, Execution.strong, c, Candidate.exec, toExec, ha_r, Rel.empty]
    have hsync_false : ∀ a b : Fin evs.length, c.exec.sync a b = false := by
      intro a b
      cases h : c.exec.sync a b with
      | false => rfl
      | true =>
        simp only [Execution.sync, Execution.strong, Rel.get_union, Rel.get_inter,
          hbar a b, Bool.or_false, Bool.and_eq_true] at h
        rcases Rel.get_comp.mp h.1 with ⟨_, hleft, _⟩
        rcases Rel.get_comp.mp hleft with ⟨_, _, htc⟩
        rcases Rel.tc_first htc with ⟨_, hobs⟩
        rw [hobs_false] at hobs; cases hobs
    have hcauseBase_sub_po : ∀ a b : Fin evs.length, c.exec.causeBase a b = true → c.exec.po a b = true := by
      intro a b h
      simp only [Execution.causeBase, Rel.get_union, Bool.or_eq_true] at h
      rcases h with h1 | h2
      · exact htc_po a b (Rel.tc_mono hord_sub_po h1)
      · rcases Rel.get_comp.mp h2 with ⟨_, _, htc2⟩
        rcases Rel.tc_first htc2 with ⟨_, hsc_sync⟩
        rcases Rel.get_comp.mp hsc_sync with ⟨_, hleft, _⟩
        simp only [Rel.get_union, hsync_false, Bool.or_false] at hleft
        simp [c, Candidate.exec, toExec, Rel.empty] at hleft
    have hcause_sub_po : ∀ a b : Fin evs.length, c.exec.cause a b = true → c.exec.po a b = true := by
      intro a b h
      rcases Rel.get_comp.mp h with ⟨m, hm, hppcb⟩
      have ham : a = m := by
        simp only [Rel.get_opt, hobs_false, Bool.or_false, beq_iff_eq] at hm
        exact hm
      subst ham
      have hno_pf : ∀ f e : Fin evs.length, c.exec.proxyFenceOps f e = false := by
        intro f e
        rcases (hshape evs[f.val] (List.getElem_mem f.isLt)).1 with hk | hk <;>
          simp [c, Execution.proxyFenceOps, Candidate.exec, toExec, Event.proxyFenced, hk]
      have hno_af : ∀ e : Fin evs.length, (c.exec.ev e).isAliasFence = false := by
        intro e
        rcases (hshape evs[e.val] (List.getElem_mem e.isLt)).1 with hk | hk <;>
          simp [c, Candidate.exec, toExec, Event.isAliasFence, hk]
      simp only [Execution.proxyPreservedCauseBase, Rel.get_union, Rel.get_inter,
        Bool.or_eq_true, Bool.and_eq_true] at hppcb
      rcases hppcb with ((((((((h1 | h2) | h3) | h4) | h5) | h6) | h7) | h8) | h9)
      · rcases Rel.get_comp.mp h1.1 with ⟨x, hx, hxb⟩
        rcases Rel.get_comp.mp hx with ⟨y, hy, hyx⟩
        simp only [Rel.get_dom, Bool.and_eq_true, beq_iff_eq] at hy hxb
        rcases hy with ⟨rfl, _⟩; rcases hxb with ⟨rfl, _⟩
        exact hcauseBase_sub_po _ _ hyx
      · exact hcauseBase_sub_po _ _ h2.1.1.1
      · rcases Rel.get_comp.mp h3.1 with ⟨_, h3a, _⟩
        rcases Rel.get_comp.mp h3a with ⟨_, h3b, _⟩
        simp [hno_pf] at h3b
      · rcases Rel.get_comp.mp h4.1 with ⟨_, _, h4b⟩
        simp [hno_pf] at h4b
      · rcases Rel.get_comp.mp h5.1 with ⟨_, _, h5b⟩
        simp [hno_pf] at h5b
      · rcases Rel.get_comp.mp h6.1 with ⟨_, h6a, _⟩
        rcases Rel.get_comp.mp h6a with ⟨_, h6b, _⟩
        rcases Rel.get_comp.mp h6b with ⟨_, _, h6c⟩
        simp [hno_af] at h6c
      · rcases Rel.get_comp.mp h7.1 with ⟨_, h7a, _⟩
        rcases Rel.get_comp.mp h7a with ⟨_, h7b, _⟩
        rcases Rel.get_comp.mp h7b with ⟨_, _, h7c⟩
        simp [hno_af] at h7c
      · rcases Rel.get_comp.mp h8.1 with ⟨_, h8a, _⟩
        rcases Rel.get_comp.mp h8a with ⟨_, h8b, _⟩
        rcases Rel.get_comp.mp h8b with ⟨_, _, h8c⟩
        simp [hno_af] at h8c
      · rcases Rel.get_comp.mp h9.1 with ⟨_, h9a, _⟩
        rcases Rel.get_comp.mp h9a with ⟨_, h9b, _⟩
        rcases Rel.get_comp.mp h9b with ⟨_, _, h9c⟩
        simp [hno_af] at h9c
    have hfr_false : ∀ r w : Fin evs.length, c.exec.fr r w = false := by
      intro r w
      cases h : c.exec.fr r w with
      | false => rfl
      | true =>
        simp only [Execution.fr, Rel.get_union, Bool.or_eq_true] at h
        rcases h with hcomp | hcond
        · rcases Rel.get_comp.mp hcomp with ⟨_, hrf, _⟩
          simp [Rel.get_inv, c, Candidate.exec, toExec, Rel.empty] at hrf
        · simp only [Bool.and_eq_true, Execution.sameLocation, Rel.get_ofFn, beq_iff_eq] at hcond
          have hkey : evs[r.val].key = evs[w.val].key := (Candidate.addr_iff c).1 hcond.1.2.2
          rcases buildPtx_event_shape hwf initG c (List.getElem_mem r.isLt) with
            ⟨_, _, _, _, _, _, ts1, hts1, t1, ht1, a, ha, hr_addr⟩ | ⟨_, hrf, _⟩
          · rcases buildPtx_event_shape hwf initG c (List.getElem_mem w.isLt) with
              ⟨_, hwf', _⟩ | ⟨_, _, _, _, _, _, ts2, hts2, t2, ht2, hw_addr⟩
            · have hww : evs[w.val].e.isWrite = true := hcond.1.1.2
              rw [hww] at hwf'; cases hwf'
            · have haddr_eq : evs[r.val].loc.addr = evs[w.val].loc.addr := congrArg (fun k => k.1.addr) hkey
              have ha_al := (hwf.reads_aligned ts1 hts1 t1 ht1 a ha).1
              have hw_al := (hwf.writes_aligned ts2 hts2 t2 ht2).1
              have hne := hwf.read_write_disjoint ts1 hts1 t1 ht1 a ha ts2 hts2 t2 ht2
              rcases hr_addr with h1 | h1 <;> rcases hw_addr with h2 | h2 <;> omega
          · have hrr : evs[r.val].e.isRead = true := hcond.1.1.1
            rw [hrr] at hrf; cases hrf
    have hcom_false : ∀ a b : Fin evs.length, c.exec.com a b = false := by
      intro a b
      have htc_e : Rel.tc (Rel.empty : Rel evs.length) a b = false := by
        cases h : Rel.tc (Rel.empty : Rel evs.length) a b with
        | false => rfl
        | true => rcases Rel.tc_first h with ⟨_, hv⟩; simp [Rel.empty] at hv
      have hco_e : c.exec.co = Rel.empty := rfl
      have hrf_e : c.exec.rf = Rel.empty := rfl
      rw [Execution.com, hco_e, hrf_e]
      simp only [Rel.get_union, hfr_false a b, htc_e, Bool.or_false]
      simp [Rel.empty]
    have hcoherence : c.exec.coherence = true := by
      simp only [Execution.coherence, Rel.subset_iff, Rel.get_inter, Bool.and_eq_true]
      intro a b h
      rcases h with ⟨hpath, hloc⟩
      rcases Rel.get_comp.mp hpath with ⟨x, hx, hxb⟩
      rcases Rel.get_comp.mp hx with ⟨y, hy, hyx⟩
      simp only [Rel.get_dom, Bool.and_eq_true, beq_iff_eq] at hy hxb
      rcases hy with ⟨hay, hy2⟩; rcases hxb with ⟨hxb_eq, hxb2⟩
      rw [← hay, hxb_eq] at hyx
      rw [hxb_eq] at hxb2
      simp only [Execution.sameLocation, Rel.get_ofFn, Bool.and_eq_true, beq_iff_eq] at hloc
      have hab : a = b := hwrites_uniq a b hy2 hxb2 hloc.2
      subst hab
      exact absurd (hcause_sub_po a a hyx) (by rw [hpo_irref a]; decide)
    have hcausality : c.exec.causality = true := by
      simp only [Execution.causality, Rel.irreflexive_iff]
      intro a
      cases h : (Rel.opt c.exec.com ⨾ c.exec.cause) a a with
      | false => rfl
      | true =>
        rcases Rel.get_comp.mp h with ⟨m, hm, hma⟩
        simp only [Rel.get_opt, hcom_false, Bool.or_false, beq_iff_eq] at hm
        subst hm
        exact absurd (hcause_sub_po a a hma) (by rw [hpo_irref a]; decide)
    have hseqCst : c.exec.seqCst = true := by
      simp only [Execution.seqCst, Rel.subset_iff, Rel.get_inter, Bool.and_eq_true]
      intro a b h
      rcases h with ⟨hpath, _⟩
      rcases Rel.get_comp.mp hpath with ⟨_, hx, _⟩
      rcases Rel.get_comp.mp hx with ⟨_, hy, _⟩
      rcases (hshape evs[a.val] (List.getElem_mem a.isLt)).1 with hk | hk <;>
        simp [Rel.get_dom, c, Candidate.exec, toExec, Event.isFenceSC, hk] at hy
    simp [Execution.consistent, Execution.wellFormed, hpoWF, hrfWF, hcoWF, hscWF, hrmwWF, hbarWF,
      hnoThinAir, hatomicity, hcoherence, hcausality, hseqCst]
  let m' : NV.Loc → UInt8 := fun l =>
    match evs.find? (fun v => v.covers l) with
    | some v => v.val.getD (l.addr - v.loc.addr) 0
    | none => P.mem l
  refine ⟨m', c, ?_, hcons, ?_⟩
  · refine ⟨?_, ?_⟩
    · intro v hv hbk
      rcases (hshape v hv).1 with hk | hk <;> simp [Ev.barKey, Ev.arrives, Ev.waits, hk] at hbk
    · rintro ⟨re, hre, hst⟩
      simp only [c, runs, List.mem_map] at hre
      rcases hre with ⟨_, _, rfl⟩
      cases hst
  · refine ⟨?_, buildPtx_uniform hwf initG c, ?_⟩
    · intro re hre
      simp only [c, runs, List.mem_map] at hre
      rcases hre with ⟨_, _, rfl⟩
      rfl
    · intro l
      cases hfind : evs.find? (fun v => v.covers l) with
      | none =>
        right
        refine ⟨fun i => Bool.eq_false_iff.mpr (List.find?_eq_none.mp hfind evs[i.val] (List.getElem_mem i.isLt)),
          by simp [m', hfind, P]⟩
      | some v =>
        left
        have hv_mem : v ∈ evs := List.mem_of_find?_eq_some hfind
        have hv_cov : v.covers l = true := List.find?_some (p := fun (v : Ev) => v.covers l) hfind
        rcases List.mem_iff_getElem.mp hv_mem with ⟨i, hi, rfl⟩
        exact ⟨⟨i, hi⟩, hv_cov, fun _ => by simp [c, Rel.empty], by simp [m', hfind, c]⟩

/-- **Master Refinement Theorem (`buildPtx_done_exact`)**:
In EVERY consistent `.done m'` outcome of `buildPtxProgram ctaTasks initG`, for every task `t` in
`ctaTasks`, the 8 little-endian bytes at `t.writeAddr` in `globalMemOf m'` equal
`t.compute (t.reads.map (readU64 initG))`! -/
theorem buildPtx_done_exact {ctaTasks : List (List LoweredTask)} (hwf : TasksWellFormed ctaTasks)
    (initG : GlobalMem) {m' : NV.Loc → UInt8}
    (hout : NV.Formal.Outcomes (buildPtxProgram ctaTasks initG) (.done m')) :
    ∀ tasks ∈ ctaTasks, ∀ t ∈ tasks,
      UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) =
        t.compute (t.reads.map (readU64 initG)) := by
  rcases hout with ⟨c, _, hc, hexits, _, hfinal⟩
  let P := buildPtxProgram ctaTasks initG
  -- Helper: for ANY `(ag, re) ∈ P.agents.zip c.runs` whose agent owns `ts ∈ ctaTasks`, every
  -- in-range read action in `re.1` returned `initG`'s initial bytes!
  have hagent_reads : ∀ ag re, (ag, re) ∈ P.agents.zip c.runs →
      ∀ a rd, a < 2 ^ 64 → Act.mem (ldWordReq a) rd ∈ re.1 → (rd 0).length = 4 →
      rd 0 = NV.initBytes (initLocMem initG) ({ space := .global, owner := 0, addr := a }, 4) := by
    intro ag re hpair a rd halt hmem hlen
    rcases mem_agentEvents_of_mem_acts P ag re.1 (fun _ => 0) hmem with ⟨ctr, hctr⟩
    have hev_ag : ldEv ag.tid (ctr ag.tid) a (rd 0) ∈ P.agentEvents ag (fun _ => 0) re.1 :=
      hctr _ (by rw [actEvents_ldWord P ag ctr halt rd hlen]; simp)
    have hev_ev : ldEv ag.tid (ctr ag.tid) a (rd 0) ∈ P.events c.runs := by
      simp only [Program.events, List.mem_flatMap, List.mem_append]
      exact ⟨(ag, re), hpair, .inl hev_ag⟩
    have hev_c : ldEv ag.tid (ctr ag.tid) a (rd 0) ∈ c.evs := c.perm.symm.subset hev_ev
    rcases Candidate.index c hev_c with ⟨ri, hri⟩
    have hval := buildPtx_read_returns_init hwf initG c hc (r := ri) (by rw [hri]; rfl)
    simpa [hri, ldEv, Ev.key] using hval
  -- Helper: EVERY write event in `c.evs` has exact canonical `val` matching its unique owning task!
  have hwrite_ev_val : ∀ ev ∈ c.evs, ev.e.isWrite = true →
      ∃ tasks ∈ ctaTasks, ∃ t ∈ tasks,
        (ev.loc = { space := .global, owner := 0, addr := t.writeAddr } ∧
          ev.val = NV.wordBytes (loU32 (t.compute (t.reads.map (readU64 initG))))) ∨
        (ev.loc = { space := .global, owner := 0, addr := t.writeAddr + 4 } ∧
          ev.val = NV.wordBytes (hiU32 (t.compute (t.reads.map (readU64 initG))))) := by
    intro ev hev hwr
    have hev' : ev ∈ P.events c.runs := c.perm.subset hev
    simp only [Program.events, List.mem_flatMap, List.mem_append] at hev'
    rcases hev' with ⟨⟨ag, acts, en⟩, hzip, hmem⟩
    have hre_exit : en = .exit := hexits (acts, en) (List.of_mem_zip hzip).2
    subst hre_exit
    have hag_mem : ag ∈ P.agents := (List.of_mem_zip hzip).1
    simp only [P, buildPtxProgram, List.mem_map] at hag_mem
    rcases hag_mem with ⟨⟨ts, tid⟩, hts_zip, rfl⟩
    have hts : ts ∈ ctaTasks := mem_of_mem_zipIdx hts_zip
    have hrun : Run ptxStep ⟨none, ts⟩ acts .exit := c.runs_ok _ hzip
    have hacts_ok := ptxStep_run_acts_from_tasks hrun (fun _ hx => hx) (fun _ _ hq => by cases hq)
    have hplain : ∀ act ∈ acts, act.plain = true := by
      intro act ha
      rcases hacts_ok act ha with ⟨_, _, _, _, _, h1 | h1, _⟩ | ⟨_, _, _, _, h1 | h1⟩ <;> simp [h1, Act.plain]
    rw [Program.asyncEvents_plain _ _ _ _ _ hplain] at hmem
    rcases hmem with hmem | hnil
    · have hact_in : ∃ act ∈ acts, ∃ ctr,
          ev ∈ P.actEvents { init := ⟨none, ts⟩, tid := tid, lanes := 1, place := { cta := tid, cluster := 0, gpu := 0 } } ctr act := by
        clear hrun hplain hzip
        generalize hctr : (fun _ : Nat => 0) = ctr at hmem
        clear hctr
        induction acts generalizing ctr with
        | nil => simp [Program.agentEvents] at hmem
        | cons a as ih =>
          simp only [Program.agentEvents, List.mem_append] at hmem
          rcases hmem with ha | htail
          · exact ⟨a, by simp, ctr, ha⟩
          · rcases ih (fun x hx => hacts_ok x (List.mem_cons_of_mem a hx)) _ htail with ⟨b, hb, ctr', hb'⟩
            exact ⟨b, List.mem_cons_of_mem a hb, ctr', hb'⟩
      rcases hact_in with ⟨act, hact_mem, ctr, hev_act⟩
      rcases hacts_ok act hact_mem with
        ⟨t', ht', a', ha', rd, hact_eq, hlen⟩ | ⟨t', ht', w, rd, hact_eq⟩
      · exfalso
        obtain ⟨_, hlt⟩ := hwf.reads_aligned ts hts t' ht' a' ha'
        rcases hact_eq with rfl | rfl <;>
        · rw [actEvents_ldWord P _ ctr (by omega) rd hlen] at hev_act
          simp only [List.mem_singleton] at hev_act; subst hev_act
          simp [ldEv, Event.isWrite] at hwr
      · obtain ⟨_, honly⟩ := exit_run_canonical_stores hrun
          (fun u hu a ha => (hwf.reads_aligned ts hts u hu a ha).2)
          (hagent_reads _ _ hzip)
        rcases hact_eq with rfl | rfl
        · rcases honly (stWordReq t'.writeAddr w) rd hact_mem rfl with ⟨u, hu, heq | heq⟩
          · obtain ⟨_, hult⟩ := hwf.writes_aligned ts hts u hu
            rw [heq, actEvents_stWord P _ ctr (by omega)] at hev_act
            simp only [List.mem_singleton] at hev_act; subst hev_act
            exact ⟨ts, hts, u, hu, .inl ⟨rfl, rfl⟩⟩
          · obtain ⟨_, hult⟩ := hwf.writes_aligned ts hts u hu
            rw [heq, actEvents_stWord P _ ctr (by omega)] at hev_act
            simp only [List.mem_singleton] at hev_act; subst hev_act
            exact ⟨ts, hts, u, hu, .inr ⟨rfl, rfl⟩⟩
        · rcases honly (stWordReq (t'.writeAddr + 4) w) rd hact_mem rfl with ⟨u, hu, heq | heq⟩
          · obtain ⟨_, hult⟩ := hwf.writes_aligned ts hts u hu
            rw [heq, actEvents_stWord P _ ctr (by omega)] at hev_act
            simp only [List.mem_singleton] at hev_act; subst hev_act
            exact ⟨ts, hts, u, hu, .inl ⟨rfl, rfl⟩⟩
          · obtain ⟨_, hult⟩ := hwf.writes_aligned ts hts u hu
            rw [heq, actEvents_stWord P _ ctr (by omega)] at hev_act
            simp only [List.mem_singleton] at hev_act; subst hev_act
            exact ⟨ts, hts, u, hu, .inr ⟨rfl, rfl⟩⟩
    · cases hnil
  intro tasks htasks t ht
  obtain ⟨ht_mod, ht_lt⟩ := hwf.writes_aligned tasks htasks t ht
  rcases List.mem_iff_getElem.mp htasks with ⟨idx, hidx, rfl⟩
  have hag_len : idx < P.agents.length := by simp [P, buildPtxProgram, hidx]
  have hrun_len : idx < c.runs.length := by rw [c.length]; exact hag_len
  let ag := P.agents[idx]
  let re := c.runs[idx]
  have hpair : (ag, re) ∈ P.agents.zip c.runs := by
    rw [List.mem_iff_getElem]
    exact ⟨idx, by simp only [P, List.length_zip, c.length, Nat.min_self]; exact hag_len, by simp [ag, re]⟩
  have hre_exit : re.2 = .exit := hexits re (List.getElem_mem hrun_len)
  have hag_init : ag.init = ⟨none, ctaTasks[idx]⟩ := by
    simp [ag, P, buildPtxProgram, List.getElem_zipIdx]
  have hrun : Run ptxStep ⟨none, ctaTasks[idx]⟩ re.1 .exit := by
    have hr := c.runs_ok (ag, re) hpair
    simpa [P, buildPtxProgram, hag_init, hre_exit] using hr
  obtain ⟨hemit, _⟩ := exit_run_canonical_stores hrun
    (fun u hu a ha => (hwf.reads_aligned ctaTasks[idx] (List.getElem_mem hidx) u hu a ha).2)
    (hagent_reads ag re hpair)
  obtain ⟨⟨rd_lo, hmem_lo⟩, ⟨rd_hi, hmem_hi⟩⟩ := hemit t ht
  let v := t.compute (t.reads.map (readU64 initG))
  -- Both `stEv ... t.writeAddr (loU32 v)` and `stEv ... (t.writeAddr + 4) (hiU32 v)` exist in `c.evs`!
  rcases mem_agentEvents_of_mem_acts P ag re.1 (fun _ => 0) hmem_lo with ⟨c_lo, hc_lo⟩
  have hev_lo : stEv ag.tid (c_lo ag.tid) t.writeAddr (loU32 v) ∈ c.evs := by
    apply c.perm.symm.subset
    simp only [Program.events, List.mem_flatMap, List.mem_append]
    exact ⟨(ag, re), hpair, .inl (hc_lo _ (by rw [actEvents_stWord P ag c_lo (by omega)]; exact List.mem_singleton.mpr rfl))⟩
  rcases mem_agentEvents_of_mem_acts P ag re.1 (fun _ => 0) hmem_hi with ⟨c_hi, hc_hi⟩
  have hev_hi : stEv ag.tid (c_hi ag.tid) (t.writeAddr + 4) (hiU32 v) ∈ c.evs := by
    apply c.perm.symm.subset
    simp only [Program.events, List.mem_flatMap, List.mem_append]
    exact ⟨(ag, re), hpair, .inl (hc_hi _ (by rw [actEvents_stWord P ag c_hi (by omega)]; exact List.mem_singleton.mpr rfl))⟩
  apply readLeNat_eight_of_words
  · intro j hj
    let L : NV.Loc := { space := .global, owner := 0, addr := t.writeAddr + j }
    rcases hfinal L with ⟨i, hcov, _, hmL⟩ | ⟨hnone, _⟩
    · have hcov' := NV.covers_iff.mp hcov
      have hi_wr : c.evs[i.val].e.isWrite = true := hcov'.1
      rcases hwrite_ev_val c.evs[i.val] (List.getElem_mem i.isLt) hi_wr with ⟨ts', hts', t', ht', h1 | h2⟩
      · have hmod' := (hwf.writes_aligned ts' hts' t' ht').1
        have hloc_addr : c.evs[i.val].loc.addr = t'.writeAddr := by rw [h1.1]
        have hsz : c.evs[i.val].size = 4 := by
          rcases buildPtx_event_shape hwf initG c (List.getElem_mem i.isLt) with ⟨_, hwf', _⟩ | ⟨_, _, _, _, hs, _⟩
          · rw [hi_wr] at hwf'; cases hwf'
          · exact hs
        have hcov_lo : c.evs[i.val].loc.addr ≤ L.addr := hcov'.2.2.2.1
        have hcov_hi : L.addr < c.evs[i.val].loc.addr + c.evs[i.val].size := hcov'.2.2.2.2
        have haddr_eq : t.writeAddr = t'.writeAddr := by simp only [L] at hcov_lo hcov_hi; omega
        have ht_eq : t = t' := task_eq_of_writeAddr_eq hwf.writes_nodup (List.getElem_mem hidx) hts' ht ht' haddr_eq
        subst ht_eq
        simpa [globalMemOf, L, h1.1, h1.2, Nat.add_sub_cancel_left] using hmL
      · exfalso
        have hmod' := (hwf.writes_aligned ts' hts' t' ht').1
        have hloc_addr : c.evs[i.val].loc.addr = t'.writeAddr + 4 := by rw [h2.1]
        have hsz : c.evs[i.val].size = 4 := by
          rcases buildPtx_event_shape hwf initG c (List.getElem_mem i.isLt) with ⟨_, hwf', _⟩ | ⟨_, _, _, _, hs, _⟩
          · rw [hi_wr] at hwf'; cases hwf'
          · exact hs
        have hcov_lo : c.evs[i.val].loc.addr ≤ L.addr := hcov'.2.2.2.1
        have hcov_hi : L.addr < c.evs[i.val].loc.addr + c.evs[i.val].size := hcov'.2.2.2.2
        simp only [L] at hcov_lo hcov_hi; omega
    · exfalso
      rcases Candidate.index c hev_lo with ⟨i, hi⟩
      have hcov_i := hnone i
      rw [hi] at hcov_i
      have htrue : (stEv ag.tid (c_lo ag.tid) t.writeAddr (loU32 v)).covers L = true := by
        rw [NV.covers_iff]; exact ⟨rfl, rfl, rfl, by simp only [stEv, L]; omega, by simp only [stEv, L]; omega⟩
      rw [htrue] at hcov_i; cases hcov_i
  · intro j hj
    let L : NV.Loc := { space := .global, owner := 0, addr := t.writeAddr + 4 + j }
    rcases hfinal L with ⟨i, hcov, _, hmL⟩ | ⟨hnone, _⟩
    · have hcov' := NV.covers_iff.mp hcov
      have hi_wr : c.evs[i.val].e.isWrite = true := hcov'.1
      rcases hwrite_ev_val c.evs[i.val] (List.getElem_mem i.isLt) hi_wr with ⟨ts', hts', t', ht', h1 | h2⟩
      · exfalso
        have hmod' := (hwf.writes_aligned ts' hts' t' ht').1
        have hloc_addr : c.evs[i.val].loc.addr = t'.writeAddr := by rw [h1.1]
        have hsz : c.evs[i.val].size = 4 := by
          rcases buildPtx_event_shape hwf initG c (List.getElem_mem i.isLt) with ⟨_, hwf', _⟩ | ⟨_, _, _, _, hs, _⟩
          · rw [hi_wr] at hwf'; cases hwf'
          · exact hs
        have hcov_lo : c.evs[i.val].loc.addr ≤ L.addr := hcov'.2.2.2.1
        have hcov_hi : L.addr < c.evs[i.val].loc.addr + c.evs[i.val].size := hcov'.2.2.2.2
        simp only [L] at hcov_lo hcov_hi; omega
      · have hmod' := (hwf.writes_aligned ts' hts' t' ht').1
        have hloc_addr : c.evs[i.val].loc.addr = t'.writeAddr + 4 := by rw [h2.1]
        have hsz : c.evs[i.val].size = 4 := by
          rcases buildPtx_event_shape hwf initG c (List.getElem_mem i.isLt) with ⟨_, hwf', _⟩ | ⟨_, _, _, _, hs, _⟩
          · rw [hi_wr] at hwf'; cases hwf'
          · exact hs
        have hcov_lo : c.evs[i.val].loc.addr ≤ L.addr := hcov'.2.2.2.1
        have hcov_hi : L.addr < c.evs[i.val].loc.addr + c.evs[i.val].size := hcov'.2.2.2.2
        have haddr_eq : t.writeAddr = t'.writeAddr := by simp only [L] at hcov_lo hcov_hi; omega
        have ht_eq : t = t' := task_eq_of_writeAddr_eq hwf.writes_nodup (List.getElem_mem hidx) hts' ht ht' haddr_eq
        subst ht_eq
        simpa [globalMemOf, L, h2.1, h2.2, Nat.add_sub_cancel_left] using hmL
    · exfalso
      rcases Candidate.index c hev_hi with ⟨i, hi⟩
      have hcov_i := hnone i
      rw [hi] at hcov_i
      have htrue : (stEv ag.tid (c_hi ag.tid) (t.writeAddr + 4) (hiU32 v)).covers L = true := by
        rw [NV.covers_iff]; exact ⟨rfl, rfl, rfl, by simp only [stEv, L]; omega, by simp only [stEv, L]; omega⟩
      rw [htrue] at hcov_i; cases hcov_i

/-! ## 4. Lowering `TiledProg` (`elementwise2d`, `rowReduce`, `rmsNorm`, `gemm2d`) into `NV.Formal.Program` -/

/-- Element byte address of `(buf, idx)` under `layout`. -/
def elemAddr (layout : BufferLayout) (buf : BufferId) (idx : Nat) : Nat :=
  layout.base buf + idx * layout.elemBytes buf

/-- 64-bit aligned disjoint buffer layout contract over a set of `(buf, size)` pairs:
every buffer has `elemBytes = 8`, 8-byte aligned base, fits inside 64-bit virtual address space,
and distinct buffers have strictly disjoint element addresses! -/
structure DisjointLayout64 (layout : BufferLayout) (bufSize : BufferId → Nat) : Prop where
  word64 : ∀ b, layout.elemBytes b = 8
  base_aligned : ∀ b, layout.base b % 8 = 0
  in_u64 : ∀ b idx, idx < bufSize b → elemAddr layout b idx + 8 < 2 ^ 64
  disjoint_bufs : ∀ b1 i1 b2 i2, b1 ≠ b2 → i1 < bufSize b1 → i2 < bufSize b2 →
    elemAddr layout b1 i1 ≠ elemAddr layout b2 i2

theorem disjointLayout64_addr_mod (h : DisjointLayout64 layout bufSize) (b idx : Nat) :
    elemAddr layout b idx % 8 = 0 := by
  have hb := h.base_aligned b
  have he := h.word64 b
  simp only [elemAddr, he]
  omega

theorem disjointLayout64_addr_inj (h : DisjointLayout64 layout bufSize) {b1 i1 b2 i2 : Nat}
    (h1 : i1 < bufSize b1) (h2 : i2 < bufSize b2)
    (heq : elemAddr layout b1 i1 = elemAddr layout b2 i2) : b1 = b2 ∧ i1 = i2 := by
  by_cases hb : b1 = b2
  · subst hb
    refine ⟨rfl, ?_⟩
    have he := h.word64 b1
    simp only [elemAddr, he] at heq
    omega
  · exact absurd heq (h.disjoint_bufs b1 i1 b2 i2 hb h1 h2)

theorem projectWordMem_eq_readU64 {layout : BufferLayout} {bufSize : BufferId → Nat}
    (h : DisjointLayout64 layout bufSize) (mem : GlobalMem) (b idx : Nat) :
    projectWordMem layout mem b idx = readU64 mem (elemAddr layout b idx) := by
  simp [projectWordMem, readU64, elemAddr, h.word64 b]

/-- Collects all global read addresses of a `HookExpr` at `(r, c)` in fixed DFS order. -/
def collectHookReads (layout : BufferLayout) (primaryBuf : BufferId) (sideBufs : List BufferId)
    (cols r c : Nat) : HookExpr UInt64 → List Nat
  | .lane => [elemAddr layout primaryBuf (ravel2 cols r c)]
  | .side slot idx =>
    let b := sideBufs.getD slot 0
    match idx with
    | .scalar => [elemAddr layout b 0]
    | .row => [elemAddr layout b r]
    | .col => [elemAddr layout b c]
    | .element => [elemAddr layout b (ravel2 cols r c)]
  | .const _ => []
  | .unary _ a => collectHookReads layout primaryBuf sideBufs cols r c a
  | .binary _ a b =>
    collectHookReads layout primaryBuf sideBufs cols r c a ++
    collectHookReads layout primaryBuf sideBufs cols r c b
  | .select p a b =>
    collectHookReads layout primaryBuf sideBufs cols r c p ++
    collectHookReads layout primaryBuf sideBufs cols r c a ++
    collectHookReads layout primaryBuf sideBufs cols r c b

/-- Evaluates a `HookExpr` purely from the stream of loaded `UInt64` words produced by
`collectHookReads`, returning `(value, remainingWords)`. -/
def evalHookStream (ops : ValueOps UInt64) : HookExpr UInt64 → List UInt64 → UInt64 × List UInt64
  | .lane, v :: vs => (v, vs)
  | .lane, [] => (ops.zero, [])
  | .side _ _, v :: vs => (v, vs)
  | .side _ _, [] => (ops.zero, [])
  | .const v, vs => (v, vs)
  | .unary op a, vs =>
    let (va, vs1) := evalHookStream ops a vs
    (ops.unary op va, vs1)
  | .binary op a b, vs =>
    let (va, vs1) := evalHookStream ops a vs
    let (vb, vs2) := evalHookStream ops b vs1
    (ops.binary op va vb, vs2)
  | .select p a b, vs =>
    let (vp, vs1) := evalHookStream ops p vs
    let (va, vs2) := evalHookStream ops a vs1
    let (vb, vs3) := evalHookStream ops b vs2
    (if ops.isTruthy vp then va else vb, vs3)

theorem evalHookStream_eq_evalHook {layout : BufferLayout} {bufSize : BufferId → Nat}
    (hlay : DisjointLayout64 layout bufSize) (ops : ValueOps UInt64) (initG : GlobalMem)
    (primaryBuf : BufferId) (sideBufs : List BufferId) (cols r c : Nat)
    (hook : HookExpr UInt64) (rest : List UInt64) :
    evalHookStream ops hook
      ((collectHookReads layout primaryBuf sideBufs cols r c hook).map (readU64 initG) ++ rest) =
      (evalHook ops (projectWordMem layout initG) primaryBuf sideBufs cols r c hook, rest) := by
  induction hook generalizing rest with
  | lane =>
    simp [collectHookReads, evalHookStream, evalHook, projectWordMem_eq_readU64 hlay]
  | side slot idx =>
    cases idx <;> simp [collectHookReads, evalHookStream, evalHook, projectWordMem_eq_readU64 hlay]
  | const v =>
    simp [collectHookReads, evalHookStream, evalHook]
  | unary op a iha =>
    simp only [collectHookReads, evalHookStream, evalHook]
    rw [iha rest]
  | binary op a b iha ihb =>
    simp only [collectHookReads, List.map_append, List.append_assoc, evalHookStream, evalHook]
    rw [iha ((collectHookReads layout primaryBuf sideBufs cols r c b).map (readU64 initG) ++ rest)]
    rw [ihb rest]
  | select p a b ihp iha ihb =>
    simp only [collectHookReads, List.map_append, List.append_assoc, evalHookStream, evalHook]
    rw [ihp ((collectHookReads layout primaryBuf sideBufs cols r c a).map (readU64 initG) ++
             ((collectHookReads layout primaryBuf sideBufs cols r c b).map (readU64 initG) ++ rest))]
    rw [iha ((collectHookReads layout primaryBuf sideBufs cols r c b).map (readU64 initG) ++ rest)]
    rw [ihb rest]

/-- Lowering helper: all valid 2D coordinates `(r, c)` inside a CTA tile `[r0, r0+s0) × [c0, c0+s1)`
clipped to `[0, rows) × [0, cols)`. -/
def tileCoords2d (rows cols r0 s0 c0 s1 : Nat) : List (Nat × Nat) :=
  ((List.range s0).filterMap fun dr =>
    let r := r0 + dr
    if r < rows then some r else none).flatMap fun r =>
    (List.range s1).filterMap fun dc =>
      let c := c0 + dc
      if c < cols then some (r, c) else none

theorem mem_tileCoords2d {rows cols r0 s0 c0 s1 : Nat} {p : Nat × Nat} :
    p ∈ tileCoords2d rows cols r0 s0 c0 s1 ↔
      p.1 < rows ∧ r0 ≤ p.1 ∧ p.1 < r0 + s0 ∧ p.2 < cols ∧ c0 ≤ p.2 ∧ p.2 < c0 + s1 := by
  rcases p with ⟨r, c⟩
  simp only [tileCoords2d, List.mem_flatMap, List.mem_filterMap, List.mem_range]
  constructor
  · rintro ⟨r', ⟨dr, hdr, hrm⟩, dc, hdc, hcm⟩
    split at hrm
    · simp only [Option.some.injEq] at hrm; subst hrm
      split at hcm
      · simp only [Option.some.injEq, Prod.mk.injEq] at hcm
        rcases hcm with ⟨rfl, rfl⟩
        omega
      · cases hcm
    · cases hrm
  · rintro ⟨hr, hr_lo, hr_hi, hc, hc_lo, hc_hi⟩
    refine ⟨r, ⟨r - r0, by omega, by simp [show r0 + (r - r0) = r by omega, hr]⟩,
      c - c0, by omega, by simp [show c0 + (c - c0) = c by omega, hc]⟩

private theorem pairwise_filterMap_of_inj {α β : Type} {R : β → β → Prop} {l : List α}
    {f : α → Option β} (hnd : l.Nodup)
    (hstep : ∀ a1 a2 b1 b2, a1 ≠ a2 → f a1 = some b1 → f a2 = some b2 → R b1 b2) :
    (l.filterMap f).Pairwise R := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    rcases List.nodup_cons.mp hnd with ⟨hnot, hnd'⟩
    cases hfx : f x with
    | none => simp only [List.filterMap_cons, hfx]; exact ih hnd'
    | some b =>
      simp only [List.filterMap_cons, hfx, List.pairwise_cons]
      refine ⟨?_, ih hnd'⟩
      intro b' hb'
      rcases List.mem_filterMap.mp hb' with ⟨y, hy, hfy⟩
      have hne : x ≠ y := fun h => hnot (h ▸ hy)
      exact hstep x y b b' hne hfx hfy

theorem nodup_tileCoords2d (rows cols r0 s0 c0 s1 : Nat) :
    (tileCoords2d rows cols r0 s0 c0 s1).Nodup := by
  unfold tileCoords2d
  apply NV.Formal.nodup_flatMap
  · intro r _
    apply pairwise_filterMap_of_inj List.nodup_range
    intro dc1 dc2 b1 b2 hne h1 h2
    dsimp only at h1 h2
    split at h1
    · split at h2
      · simp only [Option.some.injEq] at h1 h2
        subst h1 h2
        intro heq
        have := (Prod.mk.inj heq).2
        omega
      · cases h2
    · cases h1
  · apply pairwise_filterMap_of_inj List.nodup_range
    intro dr1 dr2 r1 r2 hne h1 h2
    dsimp only at h1 h2
    split at h1
    · split at h2
      · simp only [Option.some.injEq] at h1 h2
        subst h1 h2
        intro p hp q hq heq
        subst heq
        simp only [List.mem_filterMap, List.mem_range] at hp hq
        rcases hp with ⟨dc1, _, hp1⟩; rcases hq with ⟨dc2, _, hq1⟩
        dsimp only at hp1 hq1
        split at hp1
        · split at hq1
          · simp only [Option.some.injEq] at hp1 hq1
            have := (Prod.mk.inj (hp1.trans hq1.symm)).1
            omega
          · cases hq1
        · cases hp1
      · cases h2
    · cases h1

/-- Lowering helper: all valid 1D row indices `r ∈ [r0, r0+s0) ∩ [0, rows)`. -/
def tileCoords1d (rows r0 s0 : Nat) : List Nat :=
  (List.range s0).filterMap fun dr =>
    let r := r0 + dr
    if r < rows then some r else none

theorem mem_tileCoords1d {rows r0 s0 r : Nat} :
    r ∈ tileCoords1d rows r0 s0 ↔ r < rows ∧ r0 ≤ r ∧ r < r0 + s0 := by
  simp only [tileCoords1d, List.mem_filterMap, List.mem_range]
  constructor
  · rintro ⟨dr, hdr, hrm⟩
    split at hrm
    · simp only [Option.some.injEq] at hrm; subst hrm; omega
    · cases hrm
  · rintro ⟨hr, hlo, hhi⟩
    exact ⟨r - r0, by omega, by simp [show r0 + (r - r0) = r by omega, hr]⟩

theorem nodup_tileCoords1d (rows r0 s0 : Nat) : (tileCoords1d rows r0 s0).Nodup := by
  unfold tileCoords1d
  apply pairwise_filterMap_of_inj List.nodup_range
  intro d1 d2 b1 b2 hne h1 h2
  dsimp only at h1 h2
  split at h1 <;> split at h2 <;> simp_all; omega

/-- Fold a list of `UInt64` values matching `sumRange ops (fun j => xs.getD j ops.zero) xs.length`. -/
def foldSumU64 (ops : ValueOps UInt64) (xs : List UInt64) : UInt64 :=
  sumRange ops (fun j => xs.getD j ops.zero) xs.length

/-- Fold a list of `UInt64` values matching `rowReduce ops isMax (fun j => xs.getD j ops.zero) xs.length 0`. -/
def foldRowReduceU64 (ops : ValueOps UInt64) (isMax : Bool) (xs : List UInt64) : UInt64 :=
  if isMax then
    match xs.length with
    | 0 => ops.zero
    | n + 1 =>
      (List.range n).foldl (fun acc j => ops.binary .max acc (xs.getD (j + 1) ops.zero)) (xs.getD 0 ops.zero)
  else
    foldSumU64 ops xs

/-- Concrete `TiledProg UInt64 -> List (List LoweredTask)` lowering for all 4 families
(`elementwise2d`, `rowReduce`, `rmsNorm`, `gemm2d`), driven directly by `tp.gridRemap` and `tp.tileMaps`. -/
def lowerTiledToTasks (ops : ValueOps UInt64) (layout : BufferLayout) (tp : TiledProg UInt64) :
    List (List LoweredTask) :=
  (gridCoords tp.gridX tp.gridY tp.gridZ).map fun raw =>
    let logical := tp.gridRemap.eval tp.gridX tp.gridY tp.gridZ raw.1 raw.2.1 raw.2.2
    match tp.op with
    | .elementwise2d primaryBuf sideBufs outBuf rows cols _ _ hook _ =>
      match tp.findTileMap outBuf with
      | some tm =>
        (tileCoords2d rows cols (tm.axisOrigin logical 0) (tm.axisStep 0)
                                (tm.axisOrigin logical 1) (tm.axisStep 1)).map fun (r, c) =>
          { reads := collectHookReads layout primaryBuf sideBufs cols r c hook
            compute := fun ws => (evalHookStream ops hook ws).1
            writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
      | none => []
    | .rowReduce srcBuf outBuf rows cols _ kind =>
      match tp.findTileMap outBuf with
      | some tm =>
        let rs := tileCoords1d rows (tm.axisOrigin logical 0) (tm.axisStep 0)
        match kind with
        | .sum =>
          rs.map fun r =>
            { reads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
              compute := fun ws => foldRowReduceU64 ops false ws
              writeAddr := elemAddr layout outBuf r }
        | .max =>
          rs.map fun r =>
            { reads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
              compute := fun ws => foldRowReduceU64 ops true ws
              writeAddr := elemAddr layout outBuf r }
        | .rmsNorm weightView invView eps =>
          rs.flatMap fun r =>
            let rowReads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
            let outTasks := (List.range cols).map fun c =>
              match weightView with
              | none =>
                { reads := rowReads
                  compute := fun ws =>
                    let meanSq := ops.binary .div (sumRange ops (fun j =>
                      let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                    let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
                    ops.binary .mul (ws.getD c ops.zero) inv
                  writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
              | some wb =>
                { reads := elemAddr layout wb c :: rowReads
                  compute := fun ws =>
                    let w := ws.getD 0 ops.zero
                    let rowWs := ws.drop 1
                    let meanSq := ops.binary .div (sumRange ops (fun j =>
                      let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                    let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
                    ops.binary .mul (ops.binary .mul (rowWs.getD c ops.zero) inv) w
                  writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
            let invTasks := match invView with
              | none => []
              | some ib =>
                [{ reads := rowReads
                   compute := fun ws =>
                     let meanSq := ops.binary .div (sumRange ops (fun j =>
                       let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                     ops.unary .rsqrt (ops.binary .add meanSq eps)
                   writeAddr := elemAddr layout ib r }]
            outTasks ++ invTasks
      | none => []
    | .gemm2d aBuf bBuf outBuf m n k _ _ tileK =>
      match tp.findTileMap outBuf with
      | some tm =>
        let numTiles := (k + tileK - 1) / tileK
        (tileCoords2d m n (tm.axisOrigin logical 0) (tm.axisStep 0)
                          (tm.axisOrigin logical 1) (tm.axisStep 1)).map fun (r, c) =>
          { reads :=
              ((List.range k).map fun kk => elemAddr layout aBuf (ravel2 k r kk)) ++
              ((List.range k).map fun kk => elemAddr layout bBuf (ravel2 n kk c))
            compute := fun ws =>
              let aAt := fun kk => ws.getD kk ops.zero
              let bAt := fun kk => ws.getD (k + kk) ops.zero
              sumRange ops (fun t =>
                sumRange ops (fun j =>
                  let kk := t * tileK + j
                  if kk < k then ops.binary .mul (aAt kk) (bAt kk) else ops.zero) tileK) numTiles
            writeAddr := elemAddr layout outBuf (ravel2 n r c) }
      | none => []

/-- Exact PTX outcome semantics of a lowered `TiledProg UInt64` directly over `NV.Formal.Outcomes`. -/
def loweredPtxOutcomes (ops : ValueOps UInt64) (layout : BufferLayout) (tp : TiledProg UInt64)
    (initG : GlobalMem) (o : NV.Formal.Outcome) : Prop :=
  NV.Formal.Outcomes (buildPtxProgram (lowerTiledToTasks ops layout tp) initG) o

/-- Helper: every `HookExpr` read address falls inside either `primaryBuf` or some `sideBufs`
buffer within `bufSize`. -/
def HookReadsInBounds (primaryBuf : BufferId) (sideBufs : List BufferId)
    (rows cols : Nat) (bufSize : BufferId → Nat) : HookExpr UInt64 → Prop
  | .lane => rows * cols ≤ bufSize primaryBuf
  | .side slot idx =>
    let b := sideBufs.getD slot 0
    match idx with
    | .scalar => 0 < bufSize b
    | .row => rows ≤ bufSize b
    | .col => cols ≤ bufSize b
    | .element => rows * cols ≤ bufSize b
  | .const _ => True
  | .unary _ a => HookReadsInBounds primaryBuf sideBufs rows cols bufSize a
  | .binary _ a b =>
    HookReadsInBounds primaryBuf sideBufs rows cols bufSize a ∧
    HookReadsInBounds primaryBuf sideBufs rows cols bufSize b
  | .select p a b =>
    HookReadsInBounds primaryBuf sideBufs rows cols bufSize p ∧
    HookReadsInBounds primaryBuf sideBufs rows cols bufSize a ∧
    HookReadsInBounds primaryBuf sideBufs rows cols bufSize b

/-- Helper: no `HookExpr` leaf reads from `outBuf`. -/
def HookDisjointOut (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId) :
    HookExpr UInt64 → Prop
  | .lane => primaryBuf ≠ outBuf
  | .side slot _ => sideBufs.getD slot 0 ≠ outBuf
  | .const _ => True
  | .unary _ a => HookDisjointOut primaryBuf sideBufs outBuf a
  | .binary _ a b => HookDisjointOut primaryBuf sideBufs outBuf a ∧ HookDisjointOut primaryBuf sideBufs outBuf b
  | .select p a b =>
    HookDisjointOut primaryBuf sideBufs outBuf p ∧
    HookDisjointOut primaryBuf sideBufs outBuf a ∧
    HookDisjointOut primaryBuf sideBufs outBuf b

private theorem collectHookReads_spec {layout : BufferLayout} {bufSize : BufferId → Nat}
    {primaryBuf outBuf : BufferId} {sideBufs : List BufferId} {rows cols r c : Nat}
    (hr : r < rows) (hc : c < cols) {hook : HookExpr UInt64}
    (hin : HookReadsInBounds primaryBuf sideBufs rows cols bufSize hook)
    (hdisj : HookDisjointOut primaryBuf sideBufs outBuf hook) :
    ∀ a ∈ collectHookReads layout primaryBuf sideBufs cols r c hook,
      ∃ b idx, b ≠ outBuf ∧ idx < bufSize b ∧ a = elemAddr layout b idx := by
  induction hook with
  | lane =>
    intro a ha
    simp only [collectHookReads, List.mem_singleton] at ha; subst ha
    exact ⟨primaryBuf, ravel2 cols r c, hdisj, lt_of_lt_of_le (ravel2_lt hr hc) hin, rfl⟩
  | side slot idx =>
    intro a ha
    cases idx with
    | scalar =>
      simp only [collectHookReads, List.mem_singleton] at ha; subst ha
      exact ⟨sideBufs.getD slot 0, 0, hdisj, hin, rfl⟩
    | row =>
      simp only [collectHookReads, List.mem_singleton] at ha; subst ha
      exact ⟨sideBufs.getD slot 0, r, hdisj, lt_of_lt_of_le hr hin, rfl⟩
    | col =>
      simp only [collectHookReads, List.mem_singleton] at ha; subst ha
      exact ⟨sideBufs.getD slot 0, c, hdisj, lt_of_lt_of_le hc hin, rfl⟩
    | element =>
      simp only [collectHookReads, List.mem_singleton] at ha; subst ha
      exact ⟨sideBufs.getD slot 0, ravel2 cols r c, hdisj, lt_of_lt_of_le (ravel2_lt hr hc) hin, rfl⟩
  | const _ => intro _ ha; cases ha
  | unary _ a iha => exact iha hin hdisj
  | binary _ a b iha ihb =>
    intro x hx
    simp only [collectHookReads, List.mem_append] at hx
    rcases hx with h1 | h2
    · exact iha hin.1 hdisj.1 x h1
    · exact ihb hin.2 hdisj.2 x h2
  | select p a b ihp iha ihb =>
    intro x hx
    simp only [collectHookReads, List.mem_append] at hx
    rcases hx with (h1 | h2) | h3
    · exact ihp hin.1 hdisj.1 x h1
    · exact iha hin.2.1 hdisj.2.1 x h2
    · exact ihb hin.2.2 hdisj.2.2 x h3

private theorem nodup_gridCoords (gx gy gz : Nat) : (gridCoords gx gy gz).Nodup := by
  unfold gridCoords
  apply NV.Formal.nodup_flatMap
  · intro rx _
    apply NV.Formal.nodup_flatMap
    · intro ry _
      exact List.Nodup.map (fun a b h => by simpa using h) List.nodup_range
    · exact List.nodup_range.imp fun hne _ hp _ hq heq => by
        simp only [List.mem_map] at hp hq
        rcases hp with ⟨_, _, rfl⟩; rcases hq with ⟨_, _, rfl⟩
        exact hne (by simpa using congrArg (fun p => p.2.1) heq)
  · exact List.nodup_range.imp fun hne _ hp _ hq heq => by
      simp only [List.mem_flatMap, List.mem_map] at hp hq
      rcases hp with ⟨_, _, _, _, rfl⟩; rcases hq with ⟨_, _, _, _, rfl⟩
      exact hne (by simpa using congrArg Prod.fst heq)

private theorem gridRemap_inj_on_grid (remap : GridRemap) (gx gy gz : Nat)
    {p1 p2 : Nat × Nat × Nat} (hp1 : p1 ∈ gridCoords gx gy gz) (hp2 : p2 ∈ gridCoords gx gy gz)
    (heq : remap.eval gx gy gz p1.1 p1.2.1 p1.2.2 = remap.eval gx gy gz p2.1 p2.2.1 p2.2.2) :
    p1 = p2 := by
  rcases p1 with ⟨x1, y1, z1⟩; rcases p2 with ⟨x2, y2, z2⟩
  rcases mem_gridCoords.mp hp1 with ⟨hx1, hy1, hz1⟩
  rcases mem_gridCoords.mp hp2 with ⟨hx2, hy2, hz2⟩
  have h1 := (gridRemap_bijective remap gx gy gz).1 x1 y1 z1 hx1 hy1 hz1
  have h2 := (gridRemap_bijective remap gx gy gz).1 x2 y2 z2 hx2 hy2 hz2
  have hinv := congrArg (fun q => remap.inv gx gy gz q.1 q.2.1 q.2.2) heq
  rw [h1, h2] at hinv
  exact hinv

private theorem sumRange_congr_u64 (ops : ValueOps UInt64) {f g : Nat → UInt64} {n : Nat}
    (h : ∀ j < n, f j = g j) : sumRange ops f n = sumRange ops g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumRange]
    rw [ih (fun j hj => h j (Nat.lt_succ_of_lt hj)), h n (Nat.lt_succ_self n)]

private theorem nodup_map_on {α β : Type} {f : α → β} {l : List α} (hnd : l.Nodup)
    (hinj : ∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) : (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    rcases List.nodup_cons.mp hnd with ⟨hnot, hnd'⟩
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hnd' (fun a ha b hb => hinj a (List.mem_cons_of_mem x ha) b (List.mem_cons_of_mem x hb))⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨y, hy, hyx⟩
    exact hnot ((hinj y (List.mem_cons_of_mem x hy) x (by simp) hyx) ▸ hy)

private theorem gridRemap_inv_in_grid (remap : GridRemap) {gx gy gz lx ly lz : Nat}
    (hlx : lx < gx) (hly : ly < gy) (hlz : lz < gz) :
    remap.inv gx gy gz lx ly lz ∈ gridCoords gx gy gz := by
  rw [mem_gridCoords]
  cases hrm : remap with
  | identity => simp [GridRemap.inv]; exact ⟨hlx, hly, hlz⟩
  | swizzleGroup grp =>
    have hb := unswizzle2d_bounds (grp := max grp 1) hlx hly
    simp [GridRemap.inv]; exact ⟨hb.1, hb.2, hlz⟩
  | causalBandPartition grp lf =>
    dsimp only [GridRemap.inv]
    by_cases hcond : lf = true ∧ gx > 0
    · simp only [hcond, and_self, ↓reduceIte]
      have hb := unswizzle2d_bounds (grp := max grp 1) (by omega : gx - 1 - lx < gx) hly
      exact ⟨hb.1, hb.2, hlz⟩
    · simp only [hcond, ↓reduceIte]
      have hb := unswizzle2d_bounds (grp := max grp 1) hlx hly
      exact ⟨hb.1, hb.2, hlz⟩

private theorem div_lt_ceilDiv' {x a b : Nat} (hx : x < a) (hb : 0 < b) : x / b < ceilDiv a b := by
  have h1 := Nat.div_add_mod (a + b - 1) b
  have h2 := Nat.mod_lt (a + b - 1) hb
  unfold ceilDiv; rw [Nat.div_lt_iff_lt_mul hb]; rw [Nat.mul_comm] at h1; omega

private theorem nodup_tiled_2d_addrs {layout : BufferLayout} {bufSize : BufferId → Nat}
    (hlay : DisjointLayout64 layout bufSize) (outBuf : BufferId)
    (rows cols tileM tileN : Nat) (remap : GridRemap)
    (hout_sz : rows * cols ≤ bufSize outBuf) :
    ((gridCoords (ceilDiv rows tileM) (ceilDiv cols tileN) 1).flatMap fun raw =>
      let lg := remap.eval (ceilDiv rows tileM) (ceilDiv cols tileN) 1 raw.1 raw.2.1 raw.2.2
      (tileCoords2d rows cols (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map
        fun p => elemAddr layout outBuf (ravel2 cols p.1 p.2)).Nodup := by
  apply NV.Formal.nodup_flatMap
  · intro raw _
    apply nodup_map_on (nodup_tileCoords2d _ _ _ _ _ _)
    intro ⟨r1, c1⟩ h1 ⟨r2, c2⟩ h2 heq
    rcases mem_tileCoords2d.mp h1 with ⟨hr1, _, _, hc1, _, _⟩
    rcases mem_tileCoords2d.mp h2 with ⟨hr2, _, _, hc2, _, _⟩
    have hrav := (disjointLayout64_addr_inj hlay
      (lt_of_lt_of_le (ravel2_lt hr1 hc1) hout_sz)
      (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz) heq).2
    rcases ravel2_inj hc1 hc2 hrav with ⟨rfl, rfl⟩
    rfl
  · refine (nodup_gridCoords (ceilDiv rows tileM) (ceilDiv cols tileN) 1).imp_of_mem ?_
    intro raw1 raw2 hraw1 hraw2 hne a ha1 b hb2 hab
    subst hab
    simp only [List.mem_map] at ha1 hb2
    rcases ha1 with ⟨⟨r1, c1⟩, hrc1, rfl⟩
    rcases hb2 with ⟨⟨r2, c2⟩, hrc2, haddr_eq⟩
    rcases mem_tileCoords2d.mp hrc1 with ⟨hr1, hr1_lo, hr1_hi, hc1, hc1_lo, hc1_hi⟩
    rcases mem_tileCoords2d.mp hrc2 with ⟨hr2, hr2_lo, hr2_hi, hc2, hc2_lo, hc2_hi⟩
    have hrav := (disjointLayout64_addr_inj hlay
      (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz)
      (lt_of_lt_of_le (ravel2_lt hr1 hc1) hout_sz) haddr_eq).2
    rcases ravel2_inj hc2 hc1 hrav with ⟨rfl, rfl⟩
    set lg1 := remap.eval (ceilDiv rows tileM) (ceilDiv cols tileN) 1 raw1.1 raw1.2.1 raw1.2.2
    set lg2 := remap.eval (ceilDiv rows tileM) (ceilDiv cols tileN) 1 raw2.1 raw2.2.1 raw2.2.2
    rcases mem_gridCoords.mp hraw1 with ⟨hx1, hy1, hz1⟩
    rcases mem_gridCoords.mp hraw2 with ⟨hx2, hy2, hz2⟩
    rcases gridRemap_bounds remap hx1 hy1 hz1 with ⟨_, _, hz1'⟩
    rcases gridRemap_bounds remap hx2 hy2 hz2 with ⟨_, _, hz2'⟩
    change lg1.2.2 < 1 at hz1'; change lg2.2.2 < 1 at hz2'
    have hlx_eq : lg1.1 = lg2.1 := by
      by_contra hneq
      rcases lt_or_gt_of_ne hneq with hlt | hgt
      · have : (lg1.1 + 1) * tileM ≤ lg2.1 * tileM := Nat.mul_le_mul_right tileM hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (lg2.1 + 1) * tileM ≤ lg1.1 * tileM := Nat.mul_le_mul_right tileM hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hly_eq : lg1.2.1 = lg2.2.1 := by
      by_contra hneq
      rcases lt_or_gt_of_ne hneq with hlt | hgt
      · have : (lg1.2.1 + 1) * tileN ≤ lg2.2.1 * tileN := Nat.mul_le_mul_right tileN hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (lg2.2.1 + 1) * tileN ≤ lg1.2.1 * tileN := Nat.mul_le_mul_right tileN hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hlg_eq : lg1 = lg2 := Prod.ext hlx_eq (Prod.ext hly_eq (by omega))
    exact hne (gridRemap_inj_on_grid remap _ _ _ hraw1 hraw2 hlg_eq)

private theorem nodup_tiled_1d_addrs {layout : BufferLayout} {bufSize : BufferId → Nat}
    (hlay : DisjointLayout64 layout bufSize) (outBuf : BufferId)
    (rows tileM : Nat) (remap : GridRemap) (hout_sz : rows ≤ bufSize outBuf) :
    ((gridCoords (ceilDiv rows tileM) 1 1).flatMap fun raw =>
      let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
      (tileCoords1d rows (lg.1 * tileM) tileM).map
        fun r => elemAddr layout outBuf r).Nodup := by
  apply NV.Formal.nodup_flatMap
  · intro raw _
    apply nodup_map_on (nodup_tileCoords1d _ _ _)
    intro r1 h1 r2 h2 heq
    rcases mem_tileCoords1d.mp h1 with ⟨hr1, _, _⟩
    rcases mem_tileCoords1d.mp h2 with ⟨hr2, _, _⟩
    exact (disjointLayout64_addr_inj hlay (lt_of_lt_of_le hr1 hout_sz) (lt_of_lt_of_le hr2 hout_sz) heq).2
  · refine (nodup_gridCoords (ceilDiv rows tileM) 1 1).imp_of_mem ?_
    intro raw1 raw2 hraw1 hraw2 hne a ha1 b hb2 hab
    subst hab
    simp only [List.mem_map] at ha1 hb2
    rcases ha1 with ⟨r1, hr1, rfl⟩; rcases hb2 with ⟨r2, hr2, haddr_eq⟩
    rcases mem_tileCoords1d.mp hr1 with ⟨hr1_lt, hr1_lo, hr1_hi⟩
    rcases mem_tileCoords1d.mp hr2 with ⟨hr2_lt, hr2_lo, hr2_hi⟩
    have hr_eq := (disjointLayout64_addr_inj hlay
      (lt_of_lt_of_le hr2_lt hout_sz) (lt_of_lt_of_le hr1_lt hout_sz) haddr_eq).2
    subst hr_eq
    set lg1 := remap.eval (ceilDiv rows tileM) 1 1 raw1.1 raw1.2.1 raw1.2.2
    set lg2 := remap.eval (ceilDiv rows tileM) 1 1 raw2.1 raw2.2.1 raw2.2.2
    rcases mem_gridCoords.mp hraw1 with ⟨hx1, hy1, hz1⟩
    rcases mem_gridCoords.mp hraw2 with ⟨hx2, hy2, hz2⟩
    rcases gridRemap_bounds remap hx1 hy1 hz1 with ⟨_, hy1', hz1'⟩
    rcases gridRemap_bounds remap hx2 hy2 hz2 with ⟨_, hy2', hz2'⟩
    change lg1.2.1 < 1 at hy1'; change lg2.2.1 < 1 at hy2'
    change lg1.2.2 < 1 at hz1'; change lg2.2.2 < 1 at hz2'
    have hlx_eq : lg1.1 = lg2.1 := by
      by_contra hneq
      rcases lt_or_gt_of_ne hneq with hlt | hgt
      · have : (lg1.1 + 1) * tileM ≤ lg2.1 * tileM := Nat.mul_le_mul_right tileM hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (lg2.1 + 1) * tileM ≤ lg1.1 * tileM := Nat.mul_le_mul_right tileM hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hlg_eq : lg1 = lg2 := Prod.ext hlx_eq (Prod.ext (by omega) (by omega))
    exact hne (gridRemap_inj_on_grid remap _ _ _ hraw1 hraw2 hlg_eq)

/-! ## 5. Per-Family Layer 2 Refinement Theorems (`RefinesTiledToPtx`) -/

/-- **Layer 2 Witness 1 — Hooked 2D Elementwise (`lowerElementwise_refines_ptx`)**:
Multi-CTA lowered PTX `NV.Formal.Program` for `lowerElementwiseToTiled` satisfies
`RefinesTiledToPtx` over `NV.Formal.Outcomes` for ALL `[rows, cols]`, ALL `[tileM, tileN]`,
ALL `HookExpr`s, and ALL `GridRemap`s! -/
theorem lowerElementwise_refines_ptx (ops : ValueOps UInt64) (layout : BufferLayout)
    (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
    (hpo : primaryBuf ≠ outBuf)
    (rows cols tileM tileN : Nat) (hook : HookExpr UInt64) (remap : GridRemap)
    (hc : 0 < cols) (htm : 0 < tileM) (htn : 0 < tileN)
    (hout_sz : rows * cols ≤ bufSize outBuf)
    (hin_bounds : HookReadsInBounds primaryBuf sideBufs rows cols bufSize hook)
    (hdisj_out : HookDisjointOut primaryBuf sideBufs outBuf hook) :
    let tp := lowerElementwiseToTiled name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap
    RefinesTiledToPtx ops layout tp (fun _ => rows * cols) (fun _ => True)
      (loweredPtxOutcomes ops layout tp) := by
  intro tp
  have hwf_tm := lowerElementwiseToTiled_wf name primaryBuf sideBufs outBuf hpo rows cols tileM tileN hook remap
  have htm_out : tp.findTileMap outBuf = some
      { viewId := outBuf, globalShape := [rows, cols],
        mappings := [{ axis := 0, source := .grid .x, step := tileM },
                     { axis := 1, source := .grid .y, step := tileN }] } := hwf_tm.2
  have h01 : ((0 : Nat) == 1) = false := by decide
  have htasks_eq : lowerTiledToTasks ops layout tp =
      (gridCoords (ceilDiv rows tileM) (ceilDiv cols tileN) 1).map fun raw =>
        let lg := remap.eval (ceilDiv rows tileM) (ceilDiv cols tileN) 1 raw.1 raw.2.1 raw.2.2
        (tileCoords2d rows cols (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map fun (r, c) =>
          { reads := collectHookReads layout primaryBuf sideBufs cols r c hook
            compute := fun ws => (evalHookStream ops hook ws).1
            writeAddr := elemAddr layout outBuf (ravel2 cols r c) } := by
    unfold lowerTiledToTasks
    rw [show tp.gridX = ceilDiv rows tileM from rfl,
        show tp.gridY = ceilDiv cols tileN from rfl,
        show tp.gridZ = 1 from rfl,
        show tp.gridRemap = remap from rfl,
        show tp.op = TiledOp.elementwise2d primaryBuf sideBufs outBuf rows cols tileM tileN hook .store from rfl]
    apply List.map_congr_left
    intro raw _
    dsimp only
    rw [htm_out]
    simp only [ViewTileMap.axisOrigin, ViewTileMap.axisStep, List.find?,
      beq_self_eq_true, h01, GridAxis.coord]
  have htasks_wf : TasksWellFormed (lowerTiledToTasks ops layout tp) := by
    rw [htasks_eq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro tasks hts t ht a ha
      simp only [List.mem_map] at hts
      rcases hts with ⟨raw, _, rfl⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨⟨r, c⟩, hrc, rfl⟩
      rcases mem_tileCoords2d.mp hrc with ⟨hr, _, _, hc_lt, _, _⟩
      rcases collectHookReads_spec hr hc_lt hin_bounds hdisj_out a ha with ⟨b, idx, _, hidx, rfl⟩
      exact ⟨disjointLayout64_addr_mod hlay b idx, hlay.in_u64 b idx hidx⟩
    · intro tasks hts t ht
      simp only [List.mem_map] at hts
      rcases hts with ⟨raw, _, rfl⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨⟨r, c⟩, hrc, rfl⟩
      rcases mem_tileCoords2d.mp hrc with ⟨hr, _, _, hc_lt, _, _⟩
      exact ⟨disjointLayout64_addr_mod hlay outBuf _, hlay.in_u64 outBuf _ (lt_of_lt_of_le (ravel2_lt hr hc_lt) hout_sz)⟩
    · intro ts1 hts1 t1 ht1 a ha ts2 hts2 t2 ht2
      simp only [List.mem_map] at hts1 hts2
      rcases hts1 with ⟨_, _, rfl⟩; rcases hts2 with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht1 ht2
      rcases ht1 with ⟨⟨r1, c1⟩, hrc1, rfl⟩; rcases ht2 with ⟨⟨r2, c2⟩, hrc2, rfl⟩
      rcases mem_tileCoords2d.mp hrc1 with ⟨hr1, _, _, hc1, _, _⟩
      rcases mem_tileCoords2d.mp hrc2 with ⟨hr2, _, _, hc2, _, _⟩
      rcases collectHookReads_spec hr1 hc1 hin_bounds hdisj_out a ha with ⟨b, idx, hne, hidx, rfl⟩
      exact hlay.disjoint_bufs b idx outBuf (ravel2 cols r2 c2) hne hidx (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz)
    · have hflat_eq :
          ((gridCoords (ceilDiv rows tileM) (ceilDiv cols tileN) 1).map fun raw =>
            let lg := remap.eval (ceilDiv rows tileM) (ceilDiv cols tileN) 1 raw.1 raw.2.1 raw.2.2
            (tileCoords2d rows cols (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map fun (r, c) =>
              ({ reads := collectHookReads layout primaryBuf sideBufs cols r c hook
                 compute := fun ws => (evalHookStream ops hook ws).1
                 writeAddr := elemAddr layout outBuf (ravel2 cols r c) } : LoweredTask)).flatMap
            (fun ts => ts.map LoweredTask.writeAddr) =
          (gridCoords (ceilDiv rows tileM) (ceilDiv cols tileN) 1).flatMap fun raw =>
            let lg := remap.eval (ceilDiv rows tileM) (ceilDiv cols tileN) 1 raw.1 raw.2.1 raw.2.2
            (tileCoords2d rows cols (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map
              fun p => elemAddr layout outBuf (ravel2 cols p.1 p.2) := by
        rw [List.flatMap_map]
        apply List.flatMap_congr
        intro raw _
        rw [List.map_map]
        rfl
      rw [hflat_eq]
      exact nodup_tiled_2d_addrs hlay outBuf rows cols tileM tileN remap hout_sz
  refine ⟨fun initG _ => buildPtx_exists_done htasks_wf initG, ?_,
    fun initG msg _ => buildPtx_no_fault _ initG msg,
    fun initG msg _ => buildPtx_no_unsupported htasks_wf initG msg⟩
  intro initG m' _ hout b idx hb hidx
  have hb_eq : b = outBuf := List.mem_singleton.mp hb
  subst b
  rw [projectWordMem_eq_readU64 hlay, denoteTiledProg_eval_wf ops tp hwf_tm]
  let r := idx / cols
  let c := idx % cols
  have hr : r < rows := (Nat.div_lt_iff_lt_mul hc).mpr (by simpa [Nat.mul_comm] using hidx)
  have hclt : c < cols := Nat.mod_lt idx hc
  have hlx : r / tileM < ceilDiv rows tileM := div_lt_ceilDiv' hr htm
  have hly : c / tileN < ceilDiv cols tileN := div_lt_ceilDiv' hclt htn
  have hrm := Nat.div_add_mod r tileM; have hrm' := Nat.mod_lt r htm
  have hcm := Nat.div_add_mod c tileN; have hcm' := Nat.mod_lt c htn
  have hown : ctaOwns tp.op (r / tileM, c / tileN, 0) outBuf idx := by
    simp only [tp, lowerElementwiseToTiled, ctaOwns]
    refine ⟨trivial, hidx, by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega,
      by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega⟩
  have hex : ∃ lx ly lz, lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧ ctaOwns tp.op (lx, ly, lz) outBuf idx :=
    ⟨r / tileM, c / tileN, 0, hlx, hly, Nat.zero_lt_one, hown⟩
  simp only [hex, ↓reduceIte, ctaCompute, tp, lowerElementwiseToTiled]
  have hbij := (gridRemap_bijective remap (ceilDiv rows tileM) (ceilDiv cols tileN) 1).2
    (r / tileM) (c / tileN) 0 hlx hly Nat.zero_lt_one
  let raw := remap.inv (ceilDiv rows tileM) (ceilDiv cols tileN) 1 (r / tileM) (c / tileN) 0
  have hraw_in := gridRemap_inv_in_grid remap hlx hly Nat.zero_lt_one
  let t : LoweredTask :=
    { reads := collectHookReads layout primaryBuf sideBufs cols r c hook
      compute := fun ws => (evalHookStream ops hook ws).1
      writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
  have hts_in : (tileCoords2d rows cols ((r / tileM) * tileM) tileM ((c / tileN) * tileN) tileN).map
      (fun (r', c') =>
        { reads := collectHookReads layout primaryBuf sideBufs cols r' c' hook
          compute := fun ws => (evalHookStream ops hook ws).1
          writeAddr := elemAddr layout outBuf (ravel2 cols r' c') : LoweredTask }) ∈
      lowerTiledToTasks ops layout tp := by
    rw [htasks_eq, List.mem_map]
    exact ⟨raw, hraw_in, by dsimp only; rw [hbij]⟩
  have ht_in : t ∈ _ := by
    rw [List.mem_map]
    refine ⟨(r, c), mem_tileCoords2d.mpr ?_, rfl⟩
    exact ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega,
           hclt, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩
  have hdone := buildPtx_done_exact htasks_wf initG hout _ hts_in t ht_in
  have hrav : ravel2 cols r c = idx := ravel2_unravel2
  rw [← hrav]
  change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
  rw [hdone]
  have hev_s := evalHookStream_eq_evalHook hlay ops initG primaryBuf sideBufs cols r c hook []
  simp only [List.append_nil] at hev_s
  exact congrArg Prod.fst hev_s

/-- **Layer 2 Witness 2 — Row Reduction Sum/Max (`lowerRowReduce_refines_ptx`)**:
Multi-CTA lowered PTX `NV.Formal.Program` for `lowerRowReduceToTiled` satisfies `RefinesTiledToPtx`
over `NV.Formal.Outcomes` for ALL `[rows, cols]`, ALL `tileM`, `isMax ∈ {false, true}`, and ALL `GridRemap`s! -/
theorem lowerRowReduce_refines_ptx (ops : ValueOps UInt64) (layout : BufferLayout)
    (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (srcBuf outBuf : BufferId) (hne : srcBuf ≠ outBuf)
    (rows cols tileM : Nat) (isMax : Bool) (remap : GridRemap)
    (htm : 0 < tileM)
    (hsrc_sz : rows * cols ≤ bufSize srcBuf) (hout_sz : rows ≤ bufSize outBuf) :
    let tp := lowerRowReduceToTiled name srcBuf outBuf rows cols tileM isMax remap
    RefinesTiledToPtx ops layout tp (fun _ => rows) (fun _ => True)
      (loweredPtxOutcomes ops layout tp) := by
  intro tp
  have hwf_tm := @lowerRowReduceToTiled_wf UInt64 name srcBuf outBuf hne rows cols tileM isMax remap
  have htm_out : tp.findTileMap outBuf = some
      { viewId := outBuf, globalShape := [rows],
        mappings := [{ axis := 0, source := .grid .x, step := tileM }] } := by
    cases isMax <;> exact hwf_tm.2
  have htasks_eq : lowerTiledToTasks ops layout tp =
      (gridCoords (ceilDiv rows tileM) 1 1).map fun (raw : Nat × Nat × Nat) =>
        let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
        (tileCoords1d rows (lg.1 * tileM) tileM).map fun r =>
          { reads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
            compute := fun ws => foldRowReduceU64 ops isMax ws
            writeAddr := elemAddr layout outBuf r } := by
    unfold lowerTiledToTasks
    rw [show tp.gridX = ceilDiv rows tileM from rfl,
        show tp.gridY = 1 from rfl,
        show tp.gridZ = 1 from rfl,
        show tp.gridRemap = remap from rfl,
        show tp.op = TiledOp.rowReduce srcBuf outBuf rows cols tileM (if isMax then .max else .sum) from rfl]
    apply List.map_congr_left
    intro raw _
    dsimp only
    rw [htm_out]
    cases isMax <;> simp only [↓reduceIte, ViewTileMap.axisOrigin, ViewTileMap.axisStep,
      List.find?, beq_self_eq_true, GridAxis.coord]
  have htasks_wf : TasksWellFormed (lowerTiledToTasks ops layout tp) := by
    rw [htasks_eq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro tasks hts t ht a ha
      simp only [List.mem_map] at hts
      rcases hts with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨r, hr, rfl⟩
      rcases mem_tileCoords1d.mp hr with ⟨hr_lt, _, _⟩
      simp only [List.mem_map, List.mem_range] at ha
      rcases ha with ⟨c, hc, rfl⟩
      exact ⟨disjointLayout64_addr_mod hlay srcBuf _, hlay.in_u64 srcBuf _ (lt_of_lt_of_le (ravel2_lt hr_lt hc) hsrc_sz)⟩
    · intro tasks hts t ht
      simp only [List.mem_map] at hts
      rcases hts with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨r, hr, rfl⟩
      rcases mem_tileCoords1d.mp hr with ⟨hr_lt, _, _⟩
      exact ⟨disjointLayout64_addr_mod hlay outBuf r, hlay.in_u64 outBuf r (lt_of_lt_of_le hr_lt hout_sz)⟩
    · intro ts1 hts1 t1 ht1 a ha ts2 hts2 t2 ht2
      simp only [List.mem_map] at hts1 hts2
      rcases hts1 with ⟨_, _, rfl⟩; rcases hts2 with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht1 ht2
      rcases ht1 with ⟨r1, hr1, rfl⟩; rcases ht2 with ⟨r2, hr2, rfl⟩
      rcases mem_tileCoords1d.mp hr1 with ⟨hr1_lt, _, _⟩
      rcases mem_tileCoords1d.mp hr2 with ⟨hr2_lt, _, _⟩
      simp only [List.mem_map, List.mem_range] at ha
      rcases ha with ⟨c, hc, rfl⟩
      exact hlay.disjoint_bufs srcBuf (ravel2 cols r1 c) outBuf r2 hne
        (lt_of_lt_of_le (ravel2_lt hr1_lt hc) hsrc_sz) (lt_of_lt_of_le hr2_lt hout_sz)
    · have hflat_eq :
          ((gridCoords (ceilDiv rows tileM) 1 1).map fun raw =>
            let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
            (tileCoords1d rows (lg.1 * tileM) tileM).map fun r =>
              ({ reads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
                 compute := fun ws => foldRowReduceU64 ops isMax ws
                 writeAddr := elemAddr layout outBuf r } : LoweredTask)).flatMap
            (fun ts => ts.map LoweredTask.writeAddr) =
          (gridCoords (ceilDiv rows tileM) 1 1).flatMap fun raw =>
            let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
            (tileCoords1d rows (lg.1 * tileM) tileM).map fun r => elemAddr layout outBuf r := by
        rw [List.flatMap_map]
        apply List.flatMap_congr
        intro raw _
        rw [List.map_map]
        rfl
      rw [hflat_eq]
      exact nodup_tiled_1d_addrs hlay outBuf rows tileM remap hout_sz
  refine ⟨fun initG _ => buildPtx_exists_done htasks_wf initG, ?_,
    fun initG msg _ => buildPtx_no_fault _ initG msg,
    fun initG msg _ => buildPtx_no_unsupported htasks_wf initG msg⟩
  intro initG m' _ hout b r hb hr
  have hb_eq : b = outBuf := List.mem_singleton.mp hb
  subst b
  rw [projectWordMem_eq_readU64 hlay, denoteTiledProg_eval_wf ops tp hwf_tm]
  have hlx : r / tileM < ceilDiv rows tileM := div_lt_ceilDiv' hr htm
  have hrm := Nat.div_add_mod r tileM; have hrm' := Nat.mod_lt r htm
  have hown : ctaOwns tp.op (r / tileM, 0, 0) outBuf r := by
    cases isMax <;> simp only [tp, lowerRowReduceToTiled, ↓reduceIte, ctaOwns] <;>
      exact ⟨trivial, hr, by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega⟩
  have hex : ∃ lx ly lz, lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧ ctaOwns tp.op (lx, ly, lz) outBuf r :=
    ⟨r / tileM, 0, 0, hlx, Nat.zero_lt_one, Nat.zero_lt_one, hown⟩
  simp only [hex, ↓reduceIte]
  have hbij := (gridRemap_bijective remap (ceilDiv rows tileM) 1 1).2 (r / tileM) 0 0 hlx Nat.zero_lt_one Nat.zero_lt_one
  let raw := remap.inv (ceilDiv rows tileM) 1 1 (r / tileM) 0 0
  have hraw_in := gridRemap_inv_in_grid remap hlx Nat.zero_lt_one Nat.zero_lt_one
  let rowReads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
  let ws := rowReads.map (readU64 initG)
  have hws_len : ws.length = cols := by simp [ws, rowReads]
  have hws_get : ∀ j < cols, ws.getD j ops.zero = projectWordMem layout initG srcBuf (ravel2 cols r j) := by
    intro j hj
    have hj' : j < ws.length := by rw [hws_len]; exact hj
    rw [List.getD_eq_getElem _ _ hj']
    simp [ws, rowReads, projectWordMem_eq_readU64 hlay]
  cases isMax with
  | false =>
    let t : LoweredTask := { reads := rowReads, compute := fun xs => foldRowReduceU64 ops false xs, writeAddr := elemAddr layout outBuf r }
    have hts_in : (tileCoords1d rows ((r / tileM) * tileM) tileM).map
        (fun r' => { reads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r' c)
                     compute := fun xs => foldRowReduceU64 ops false xs
                     writeAddr := elemAddr layout outBuf r' : LoweredTask }) ∈ lowerTiledToTasks ops layout tp := by
      rw [htasks_eq, List.mem_map]
      exact ⟨raw, hraw_in, by dsimp only; rw [hbij]⟩
    have ht_in : t ∈ _ := List.mem_map.mpr ⟨r, mem_tileCoords1d.mpr ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩, rfl⟩
    have hdone := buildPtx_done_exact htasks_wf initG hout _ hts_in t ht_in
    change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
    rw [hdone]
    simp only [t, tp, lowerRowReduceToTiled, ctaCompute, foldRowReduceU64, foldSumU64, rowReduce,
      Bool.false_eq_true, ↓reduceIte, hws_len]
    exact sumRange_congr_u64 ops fun j hj => by simpa [ravel2] using hws_get j hj
  | true =>
    let t : LoweredTask := { reads := rowReads, compute := fun xs => foldRowReduceU64 ops true xs, writeAddr := elemAddr layout outBuf r }
    have hts_in : (tileCoords1d rows ((r / tileM) * tileM) tileM).map
        (fun r' => { reads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r' c)
                     compute := fun xs => foldRowReduceU64 ops true xs
                     writeAddr := elemAddr layout outBuf r' : LoweredTask }) ∈ lowerTiledToTasks ops layout tp := by
      rw [htasks_eq, List.mem_map]
      exact ⟨raw, hraw_in, by dsimp only; rw [hbij]⟩
    have ht_in : t ∈ _ := List.mem_map.mpr ⟨r, mem_tileCoords1d.mpr ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩, rfl⟩
    have hdone := buildPtx_done_exact htasks_wf initG hout _ hts_in t ht_in
    change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
    rw [hdone]
    simp only [t, tp, lowerRowReduceToTiled, ctaCompute, foldRowReduceU64, rowReduce, ↓reduceIte, hws_len]
    cases hcols : cols with
    | zero => rfl
    | succ n =>
      have h0 : ws.getD 0 ops.zero = projectWordMem layout initG srcBuf (r * (n + 1) + 0) := by
        simpa [ravel2, hcols] using hws_get 0 (by omega)
      rw [h0]
      have hfold : ∀ (l : List Nat) (acc : UInt64), (∀ j ∈ l, j < n) →
          l.foldl (fun a j => ops.binary .max a (ws.getD (j + 1) ops.zero)) acc =
          l.foldl (fun a j => ops.binary .max a (projectWordMem layout initG srcBuf (r * (n + 1) + (j + 1)))) acc := by
        intro l
        induction l with
        | nil => intro _ _; rfl
        | cons x xs ih =>
          intro acc hlt
          simp only [List.foldl_cons]
          have hx := hws_get (x + 1) (by have := hlt x (by simp); omega)
          simp only [ravel2, hcols] at hx
          rw [hx]
          exact ih _ (fun y hy => hlt y (List.mem_cons_of_mem x hy))
      exact hfold (List.range n) _ (fun j hj => List.mem_range.mp hj)

set_option maxHeartbeats 800000 in
/-- **Layer 2 Witness 3 — 2D RMSNorm (`lowerRmsNorm_refines_ptx`)**:
Multi-CTA lowered PTX `NV.Formal.Program` for `lowerRmsNormToTiled` (with optional weight and
optional `inv_rms`) satisfies `RefinesTiledToPtx` over `NV.Formal.Outcomes` for ALL `[rows, cols]`,
ALL `tileM`, and ALL `GridRemap`s! -/
theorem lowerRmsNorm_refines_ptx (ops : ValueOps UInt64) (layout : BufferLayout)
    (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (srcBuf outBuf : BufferId) (weightView invView : Option BufferId)
    (rows cols tileM : Nat) (eps : UInt64) (remap : GridRemap)
    (hc : 0 < cols) (htm : 0 < tileM)
    (hso : srcBuf ≠ outBuf)
    (hsi : ∀ ib, invView = some ib → srcBuf ≠ ib)
    (hoi : ∀ ib, invView = some ib → outBuf ≠ ib)
    (hwo : ∀ wb, weightView = some wb → wb ≠ outBuf)
    (hwi : ∀ wb ib, weightView = some wb → invView = some ib → wb ≠ ib)
    (hsrc_sz : rows * cols ≤ bufSize srcBuf) (hout_sz : rows * cols ≤ bufSize outBuf)
    (hw_sz : ∀ wb, weightView = some wb → cols ≤ bufSize wb)
    (hinv_sz : ∀ ib, invView = some ib → rows ≤ bufSize ib) :
    let tp := lowerRmsNormToTiled name srcBuf outBuf weightView invView rows cols tileM eps remap
    RefinesTiledToPtx ops layout tp (fun b => if b = outBuf then rows * cols else rows)
      (fun _ => True) (loweredPtxOutcomes ops layout tp) := by
  intro tp
  have hwf_tm := lowerRmsNormToTiled_wf name srcBuf outBuf hso weightView invView rows cols tileM eps remap
  have htm_out : tp.findTileMap outBuf = some
      { viewId := outBuf, globalShape := [rows, cols],
        mappings := [{ axis := 0, source := .grid .x, step := tileM }] } := hwf_tm.2
  have htasks_eq : lowerTiledToTasks ops layout tp =
      (gridCoords (ceilDiv rows tileM) 1 1).map fun (raw : Nat × Nat × Nat) =>
        let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
        (tileCoords1d rows (lg.1 * tileM) tileM).flatMap fun r =>
          let rowReads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
          let outTasks : List LoweredTask := (List.range cols).map fun c =>
            match weightView with
            | none =>
              { reads := rowReads
                compute := fun ws =>
                  let meanSq := ops.binary .div (sumRange ops (fun j =>
                    let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                  let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
                  ops.binary .mul (ws.getD c ops.zero) inv
                writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
            | some wb =>
              { reads := elemAddr layout wb c :: rowReads
                compute := fun ws =>
                  let w := ws.getD 0 ops.zero
                  let rowWs := ws.drop 1
                  let meanSq := ops.binary .div (sumRange ops (fun j =>
                    let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                  let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
                  ops.binary .mul (ops.binary .mul (rowWs.getD c ops.zero) inv) w
                writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
          let invTasks : List LoweredTask := match invView with
            | none => []
            | some ib =>
              [{ reads := rowReads
                 compute := fun ws =>
                   let meanSq := ops.binary .div (sumRange ops (fun j =>
                     let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                   ops.unary .rsqrt (ops.binary .add meanSq eps)
                 writeAddr := elemAddr layout ib r }]
          outTasks ++ invTasks := by
    unfold lowerTiledToTasks
    rw [show tp.gridX = ceilDiv rows tileM from rfl,
        show tp.gridY = 1 from rfl,
        show tp.gridZ = 1 from rfl,
        show tp.gridRemap = remap from rfl,
        show tp.op = TiledOp.rowReduce srcBuf outBuf rows cols tileM (.rmsNorm weightView invView eps) from rfl]
    apply List.map_congr_left
    intro raw _
    dsimp only
    rw [htm_out]
    simp only [ViewTileMap.axisOrigin, ViewTileMap.axisStep, List.find?,
      beq_self_eq_true, GridAxis.coord]
  have hrow_tasks_info : ∀ (r : Nat) (hr : r < rows),
      let rowReads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
      let outTasks : List LoweredTask := (List.range cols).map fun c =>
        match weightView with
        | none =>
          { reads := rowReads
            compute := fun ws =>
              let meanSq := ops.binary .div (sumRange ops (fun j =>
                let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
              let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
              ops.binary .mul (ws.getD c ops.zero) inv
            writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
        | some wb =>
          { reads := elemAddr layout wb c :: rowReads
            compute := fun ws =>
              let w := ws.getD 0 ops.zero
              let rowWs := ws.drop 1
              let meanSq := ops.binary .div (sumRange ops (fun j =>
                let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
              let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
              ops.binary .mul (ops.binary .mul (rowWs.getD c ops.zero) inv) w
            writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
      let invTasks : List LoweredTask := match invView with
        | none => []
        | some ib =>
          [{ reads := rowReads
             compute := fun ws =>
               let meanSq := ops.binary .div (sumRange ops (fun j =>
                 let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
               ops.unary .rsqrt (ops.binary .add meanSq eps)
             writeAddr := elemAddr layout ib r }]
      (∀ t ∈ outTasks ++ invTasks,
        (∀ a ∈ t.reads,
          (∃ c < cols, a = elemAddr layout srcBuf (ravel2 cols r c)) ∨
          (∃ wb, weightView = some wb ∧ ∃ c < cols, a = elemAddr layout wb c)) ∧
        ((∃ c < cols, t.writeAddr = elemAddr layout outBuf (ravel2 cols r c)) ∨
         (∃ ib, invView = some ib ∧ t.writeAddr = elemAddr layout ib r))) := by
    intro r _ rowReads outTasks invTasks t ht
    rcases List.mem_append.mp ht with h_out | h_inv
    · simp only [outTasks, List.mem_map, List.mem_range] at h_out
      rcases h_out with ⟨c, hc_lt, rfl⟩
      cases hwb : weightView with
      | none =>
        refine ⟨fun a ha => ?_, .inl ⟨c, hc_lt, rfl⟩⟩
        simp only [rowReads, List.mem_map, List.mem_range] at ha
        rcases ha with ⟨j, hj, rfl⟩
        exact .inl ⟨j, hj, rfl⟩
      | some wb =>
        refine ⟨fun a ha => ?_, .inl ⟨c, hc_lt, rfl⟩⟩
        rcases List.mem_cons.mp ha with rfl | ha'
        · exact .inr ⟨wb, rfl, c, hc_lt, rfl⟩
        · simp only [rowReads, List.mem_map, List.mem_range] at ha'
          rcases ha' with ⟨j, hj, rfl⟩
          exact .inl ⟨j, hj, rfl⟩
    · cases invView with
      | none => simp [invTasks] at h_inv
      | some ib =>
        simp only [invTasks, List.mem_singleton] at h_inv; subst h_inv
        refine ⟨fun a ha => ?_, .inr ⟨ib, rfl, rfl⟩⟩
        simp only [rowReads, List.mem_map, List.mem_range] at ha
        rcases ha with ⟨j, hj, rfl⟩
        exact .inl ⟨j, hj, rfl⟩
  have htasks_wf : TasksWellFormed (lowerTiledToTasks ops layout tp) := by
    rw [htasks_eq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro tasks hts t ht a ha
      simp only [List.mem_map] at hts
      rcases hts with ⟨_, _, rfl⟩
      simp only [List.mem_flatMap] at ht
      rcases ht with ⟨r, hr, ht_r⟩
      rcases mem_tileCoords1d.mp hr with ⟨hr_lt, _, _⟩
      rcases (hrow_tasks_info r hr_lt t ht_r).1 a ha with ⟨c, hc_lt, rfl⟩ | ⟨wb, hwb, c, hc_lt, rfl⟩
      · exact ⟨disjointLayout64_addr_mod hlay srcBuf _, hlay.in_u64 srcBuf _ (lt_of_lt_of_le (ravel2_lt hr_lt hc_lt) hsrc_sz)⟩
      · exact ⟨disjointLayout64_addr_mod hlay wb c, hlay.in_u64 wb c (lt_of_lt_of_le hc_lt (hw_sz wb hwb))⟩
    · intro tasks hts t ht
      simp only [List.mem_map] at hts
      rcases hts with ⟨_, _, rfl⟩
      simp only [List.mem_flatMap] at ht
      rcases ht with ⟨r, hr, ht_r⟩
      rcases mem_tileCoords1d.mp hr with ⟨hr_lt, _, _⟩
      rcases (hrow_tasks_info r hr_lt t ht_r).2 with ⟨c, hc_lt, heq⟩ | ⟨ib, hib, heq⟩
      · rw [heq]; exact ⟨disjointLayout64_addr_mod hlay outBuf _, hlay.in_u64 outBuf _ (lt_of_lt_of_le (ravel2_lt hr_lt hc_lt) hout_sz)⟩
      · rw [heq]; exact ⟨disjointLayout64_addr_mod hlay ib r, hlay.in_u64 ib r (lt_of_lt_of_le hr_lt (hinv_sz ib hib))⟩
    · intro ts1 hts1 t1 ht1 a ha ts2 hts2 t2 ht2
      simp only [List.mem_map] at hts1 hts2
      rcases hts1 with ⟨_, _, rfl⟩; rcases hts2 with ⟨_, _, rfl⟩
      simp only [List.mem_flatMap] at ht1 ht2
      rcases ht1 with ⟨r1, hr1, ht1_r⟩; rcases ht2 with ⟨r2, hr2, ht2_r⟩
      rcases mem_tileCoords1d.mp hr1 with ⟨hr1_lt, _, _⟩
      rcases mem_tileCoords1d.mp hr2 with ⟨hr2_lt, _, _⟩
      rcases (hrow_tasks_info r1 hr1_lt t1 ht1_r).1 a ha with ⟨c1, hc1_lt, rfl⟩ | ⟨wb, hwb, c1, hc1_lt, rfl⟩ <;>
      rcases (hrow_tasks_info r2 hr2_lt t2 ht2_r).2 with ⟨c2, hc2_lt, heq⟩ | ⟨ib, hib, heq⟩ <;>
      rw [heq]
      · exact hlay.disjoint_bufs srcBuf _ outBuf _ hso (lt_of_lt_of_le (ravel2_lt hr1_lt hc1_lt) hsrc_sz) (lt_of_lt_of_le (ravel2_lt hr2_lt hc2_lt) hout_sz)
      · exact hlay.disjoint_bufs srcBuf _ ib _ (hsi ib hib) (lt_of_lt_of_le (ravel2_lt hr1_lt hc1_lt) hsrc_sz) (lt_of_lt_of_le hr2_lt (hinv_sz ib hib))
      · exact hlay.disjoint_bufs wb _ outBuf _ (hwo wb hwb) (lt_of_lt_of_le hc1_lt (hw_sz wb hwb)) (lt_of_lt_of_le (ravel2_lt hr2_lt hc2_lt) hout_sz)
      · exact hlay.disjoint_bufs wb _ ib _ (hwi wb ib hwb hib) (lt_of_lt_of_le hc1_lt (hw_sz wb hwb)) (lt_of_lt_of_le hr2_lt (hinv_sz ib hib))
    · -- Write addresses for each row `r`: `outBuf[r, 0..cols]` + optional `ib[r]`, pairwise distinct across all rows and CTAs!
      let rowAddrs : Nat → List Nat := fun r =>
        ((List.range cols).map fun c => elemAddr layout outBuf (ravel2 cols r c)) ++
        (match invView with | none => [] | some ib => [elemAddr layout ib r])
      have hflat_eq :
          ((gridCoords (ceilDiv rows tileM) 1 1).map fun raw =>
            let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
            (tileCoords1d rows (lg.1 * tileM) tileM).flatMap fun r =>
              let rowReads := (List.range cols).map fun c => elemAddr layout srcBuf (ravel2 cols r c)
              let outTasks : List LoweredTask := (List.range cols).map fun c =>
                match weightView with
                | none =>
                  { reads := rowReads
                    compute := fun ws =>
                      let meanSq := ops.binary .div (sumRange ops (fun j =>
                        let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                      let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
                      ops.binary .mul (ws.getD c ops.zero) inv
                    writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
                | some wb =>
                  { reads := elemAddr layout wb c :: rowReads
                    compute := fun ws =>
                      let w := ws.getD 0 ops.zero
                      let rowWs := ws.drop 1
                      let meanSq := ops.binary .div (sumRange ops (fun j =>
                        let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                      let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
                      ops.binary .mul (ops.binary .mul (rowWs.getD c ops.zero) inv) w
                    writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
              let invTasks : List LoweredTask := match invView with
                | none => []
                | some ib =>
                  [{ reads := rowReads
                     compute := fun ws =>
                       let meanSq := ops.binary .div (sumRange ops (fun j =>
                         let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
                       ops.unary .rsqrt (ops.binary .add meanSq eps)
                     writeAddr := elemAddr layout ib r }]
              outTasks ++ invTasks).flatMap (fun ts => ts.map LoweredTask.writeAddr) =
          (gridCoords (ceilDiv rows tileM) 1 1).flatMap fun raw =>
            let lg := remap.eval (ceilDiv rows tileM) 1 1 raw.1 raw.2.1 raw.2.2
            (tileCoords1d rows (lg.1 * tileM) tileM).flatMap rowAddrs := by
        rw [List.flatMap_map]
        apply List.flatMap_congr
        intro raw _
        rw [List.map_flatMap]
        apply List.flatMap_congr
        intro r _
        simp only [rowAddrs, List.map_append, List.map_map]
        congr 1
        · cases weightView <;> rfl
        · cases invView <;> rfl
      rw [hflat_eq]
      have hrow_nd : ∀ r < rows, (rowAddrs r).Nodup := by
        intro r hr
        simp only [rowAddrs, List.nodup_append]
        refine ⟨?_, ?_, ?_⟩
        · apply nodup_map_on List.nodup_range
          intro c1 hc1 c2 hc2 heq
          have h1 := List.mem_range.mp hc1; have h2 := List.mem_range.mp hc2
          have hrav := (disjointLayout64_addr_inj hlay
            (lt_of_lt_of_le (ravel2_lt hr h1) hout_sz)
            (lt_of_lt_of_le (ravel2_lt hr h2) hout_sz) heq).2
          exact (ravel2_inj h1 h2 hrav).2
        · cases invView <;> simp
        · intro a ha b hb heq; subst heq
          simp only [List.mem_map, List.mem_range] at ha
          rcases ha with ⟨c, hc_lt, rfl⟩
          cases invView with
          | none => cases hb
          | some ib =>
            simp only [List.mem_singleton] at hb
            exact hlay.disjoint_bufs outBuf (ravel2 cols r c) ib r (hoi ib rfl)
              (lt_of_lt_of_le (ravel2_lt hr hc_lt) hout_sz) (lt_of_lt_of_le hr (hinv_sz ib rfl)) hb
      have hrow_disj : ∀ r1 r2, r1 < rows → r2 < rows → r1 ≠ r2 →
          ∀ a ∈ rowAddrs r1, ∀ b ∈ rowAddrs r2, a ≠ b := by
        intro r1 r2 hr1 hr2 hne a ha b hb
        simp only [rowAddrs, List.mem_append, List.mem_map, List.mem_range] at ha hb
        rcases ha with ⟨c1, hc1, rfl⟩ | ha2 <;> rcases hb with ⟨c2, hc2, rfl⟩ | hb2
        · intro heq
          have hrav := (disjointLayout64_addr_inj hlay
            (lt_of_lt_of_le (ravel2_lt hr1 hc1) hout_sz) (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz) heq).2
          exact hne (ravel2_inj hc1 hc2 hrav).1
        · cases invView with
          | none => cases hb2
          | some ib =>
            simp only [List.mem_singleton] at hb2; subst hb2
            exact hlay.disjoint_bufs outBuf _ ib _ (hoi ib rfl)
              (lt_of_lt_of_le (ravel2_lt hr1 hc1) hout_sz) (lt_of_lt_of_le hr2 (hinv_sz ib rfl))
        · cases invView with
          | none => cases ha2
          | some ib =>
            simp only [List.mem_singleton] at ha2; subst ha2
            exact hlay.disjoint_bufs ib _ outBuf _ (hoi ib rfl).symm
              (lt_of_lt_of_le hr1 (hinv_sz ib rfl)) (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz)
        · cases invView with
          | none => cases ha2
          | some ib =>
            simp only [List.mem_singleton] at ha2 hb2; subst ha2 hb2
            intro heq
            exact hne (disjointLayout64_addr_inj hlay (lt_of_lt_of_le hr1 (hinv_sz ib rfl))
              (lt_of_lt_of_le hr2 (hinv_sz ib rfl)) heq).2
      apply NV.Formal.nodup_flatMap
      · intro raw _
        apply NV.Formal.nodup_flatMap
        · intro r hr; exact hrow_nd r (mem_tileCoords1d.mp hr).1
        · exact (nodup_tileCoords1d rows _ tileM).imp_of_mem fun {r1 r2} hr1 hr2 hne =>
            hrow_disj r1 r2 (mem_tileCoords1d.mp hr1).1 (mem_tileCoords1d.mp hr2).1 hne
      · refine (nodup_gridCoords (ceilDiv rows tileM) 1 1).imp_of_mem ?_
        intro raw1 raw2 hraw1 hraw2 hne a ha b hb
        simp only [List.mem_flatMap] at ha hb
        rcases ha with ⟨r1, hr1, ha1⟩; rcases hb with ⟨r2, hr2, hb2⟩
        rcases mem_tileCoords1d.mp hr1 with ⟨hr1_lt, hr1_lo, hr1_hi⟩
        rcases mem_tileCoords1d.mp hr2 with ⟨hr2_lt, hr2_lo, hr2_hi⟩
        have hr_ne : r1 ≠ r2 := by
          intro hreq; subst hreq
          set lg1 := remap.eval (ceilDiv rows tileM) 1 1 raw1.1 raw1.2.1 raw1.2.2
          set lg2 := remap.eval (ceilDiv rows tileM) 1 1 raw2.1 raw2.2.1 raw2.2.2
          rcases mem_gridCoords.mp hraw1 with ⟨hx1, hy1, hz1⟩
          rcases mem_gridCoords.mp hraw2 with ⟨hx2, hy2, hz2⟩
          rcases gridRemap_bounds remap hx1 hy1 hz1 with ⟨_, hy1', hz1'⟩
          rcases gridRemap_bounds remap hx2 hy2 hz2 with ⟨_, hy2', hz2'⟩
          change lg1.2.1 < 1 at hy1'; change lg2.2.1 < 1 at hy2'
          change lg1.2.2 < 1 at hz1'; change lg2.2.2 < 1 at hz2'
          have hlx_eq : lg1.1 = lg2.1 := by
            by_contra hneq
            rcases lt_or_gt_of_ne hneq with hlt | hgt
            · have : (lg1.1 + 1) * tileM ≤ lg2.1 * tileM := Nat.mul_le_mul_right tileM hlt
              rw [Nat.add_mul, Nat.one_mul] at this; omega
            · have : (lg2.1 + 1) * tileM ≤ lg1.1 * tileM := Nat.mul_le_mul_right tileM hgt
              rw [Nat.add_mul, Nat.one_mul] at this; omega
          exact hne (gridRemap_inj_on_grid remap _ _ _ hraw1 hraw2 (Prod.ext hlx_eq (Prod.ext (by omega) (by omega))))
        exact hrow_disj r1 r2 hr1_lt hr2_lt hr_ne a ha1 b hb2
  refine ⟨fun initG _ => buildPtx_exists_done htasks_wf initG, ?_,
    fun initG msg _ => buildPtx_no_fault _ initG msg,
    fun initG msg _ => buildPtx_no_unsupported htasks_wf initG msg⟩
  intro initG m' _ hout b idx hb hidx
  rw [projectWordMem_eq_readU64 hlay, denoteTiledProg_eval_wf ops tp hwf_tm]
  by_cases hbo : b = outBuf
  · subst b
    simp only [↓reduceIte] at hidx
    let r := idx / cols
    let c := idx % cols
    have hr : r < rows := (Nat.div_lt_iff_lt_mul hc).mpr (by simpa [Nat.mul_comm] using hidx)
    have hclt : c < cols := Nat.mod_lt idx hc
    have hlx : r / tileM < ceilDiv rows tileM := div_lt_ceilDiv' hr htm
    have hrm := Nat.div_add_mod r tileM; have hrm' := Nat.mod_lt r htm
    have hown : ctaOwns tp.op (r / tileM, 0, 0) outBuf idx := by
      simp only [tp, lowerRmsNormToTiled, ctaOwns]
      exact .inl ⟨trivial, hidx, by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega⟩
    have hex : ∃ lx ly lz, lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧ ctaOwns tp.op (lx, ly, lz) outBuf idx :=
      ⟨r / tileM, 0, 0, hlx, Nat.zero_lt_one, Nat.zero_lt_one, hown⟩
    simp only [hex, ↓reduceIte, ctaCompute]
    have hbij := (gridRemap_bijective remap (ceilDiv rows tileM) 1 1).2 (r / tileM) 0 0 hlx Nat.zero_lt_one Nat.zero_lt_one
    let raw := remap.inv (ceilDiv rows tileM) 1 1 (r / tileM) 0 0
    have hraw_in := gridRemap_inv_in_grid remap hlx Nat.zero_lt_one Nat.zero_lt_one
    let rowReads := (List.range cols).map fun j => elemAddr layout srcBuf (ravel2 cols r j)
    let rowWs := rowReads.map (readU64 initG)
    have hws_get : ∀ j < cols, rowWs.getD j ops.zero = projectWordMem layout initG srcBuf (ravel2 cols r j) := by
      intro j hj
      have hj' : j < rowWs.length := by simp [rowWs, rowReads, hj]
      rw [List.getD_eq_getElem _ _ hj']
      simp [rowWs, rowReads, projectWordMem_eq_readU64 hlay]
    have hrav : ravel2 cols r c = idx := ravel2_unravel2
    rw [← hrav]
    cases hwb : weightView with
    | none =>
      let t : LoweredTask :=
        { reads := rowReads
          compute := fun ws =>
            let meanSq := ops.binary .div (sumRange ops (fun j =>
              let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
            let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
            ops.binary .mul (ws.getD c ops.zero) inv
          writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
      have hts_in : ∃ ts ∈ lowerTiledToTasks ops layout tp, t ∈ ts := by
        rw [htasks_eq]
        refine ⟨_, List.mem_map.mpr ⟨raw, hraw_in, rfl⟩, ?_⟩
        dsimp only; rw [hbij]
        simp only [List.mem_flatMap, List.mem_append, hwb, List.mem_map, List.mem_range]
        exact ⟨r, mem_tileCoords1d.mpr ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩,
          .inl ⟨c, hclt, rfl⟩⟩
      rcases hts_in with ⟨ts, hts, ht⟩
      have hdone := buildPtx_done_exact htasks_wf initG hout ts hts t ht
      change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
      rw [hdone]
      simp only [t, tp, lowerRmsNormToTiled, rmsNormElem, rmsInvElem, hwb, Option.map_none]
      have hsum : sumRange ops (fun j => let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols =
          sumRange ops (fun j => let x := projectWordMem layout initG srcBuf (r * cols + j); ops.binary .mul x x) cols :=
        sumRange_congr_u64 ops fun j hj => by simpa [ravel2] using congrArg (fun x => ops.binary .mul x x) (hws_get j hj)
      have hxc : rowWs.getD c ops.zero = projectWordMem layout initG srcBuf (r * cols + c) := by
        simpa [ravel2] using hws_get c hclt
      change ops.binary .mul (rowWs.getD c ops.zero)
        (ops.unary .rsqrt (ops.binary .add (ops.binary .div
          (sumRange ops (fun j => let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)) eps)) = _
      rw [hsum, hxc]
    | some wb =>
      let t : LoweredTask :=
        { reads := elemAddr layout wb c :: rowReads
          compute := fun ws =>
            let w := ws.getD 0 ops.zero
            let rws := ws.drop 1
            let meanSq := ops.binary .div (sumRange ops (fun j =>
              let x := rws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
            let inv := ops.unary .rsqrt (ops.binary .add meanSq eps)
            ops.binary .mul (ops.binary .mul (rws.getD c ops.zero) inv) w
          writeAddr := elemAddr layout outBuf (ravel2 cols r c) }
      have hts_in : ∃ ts ∈ lowerTiledToTasks ops layout tp, t ∈ ts := by
        rw [htasks_eq]
        refine ⟨_, List.mem_map.mpr ⟨raw, hraw_in, rfl⟩, ?_⟩
        dsimp only; rw [hbij]
        simp only [List.mem_flatMap, List.mem_append, hwb, List.mem_map, List.mem_range]
        exact ⟨r, mem_tileCoords1d.mpr ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩,
          .inl ⟨c, hclt, rfl⟩⟩
      rcases hts_in with ⟨ts, hts, ht⟩
      have hdone := buildPtx_done_exact htasks_wf initG hout ts hts t ht
      change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
      rw [hdone]
      simp only [t, tp, lowerRmsNormToTiled, rmsNormElem, rmsInvElem, hwb, Option.map_some, List.map_cons,
        List.getD_cons_zero, List.drop_succ_cons, List.drop_zero]
      have hsum : sumRange ops (fun j => let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols =
          sumRange ops (fun j => let x := projectWordMem layout initG srcBuf (r * cols + j); ops.binary .mul x x) cols :=
        sumRange_congr_u64 ops fun j hj => by simpa [ravel2] using congrArg (fun x => ops.binary .mul x x) (hws_get j hj)
      have hxc : rowWs.getD c ops.zero = projectWordMem layout initG srcBuf (r * cols + c) := by
        simpa [ravel2] using hws_get c hclt
      have hwc : readU64 initG (elemAddr layout wb c) = projectWordMem layout initG wb c :=
        (projectWordMem_eq_readU64 hlay initG wb c).symm
      change ops.binary .mul (ops.binary .mul (rowWs.getD c ops.zero)
        (ops.unary .rsqrt (ops.binary .add (ops.binary .div
          (sumRange ops (fun j => let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)) eps)))
        (readU64 initG (elemAddr layout wb c)) = _
      rw [hsum, hxc, hwc]
  · -- `b = ib` for `invView = some ib`
    simp only [hbo, ↓reduceIte] at hidx
    cases hib : invView with
    | none =>
      simp only [tp, lowerRmsNormToTiled, hib, Option.toList, List.mem_singleton] at hb
      exact absurd hb hbo
    | some ib =>
      simp only [tp, lowerRmsNormToTiled, hib, Option.toList, List.mem_cons, List.mem_singleton] at hb
      rcases hb with h1 | h2
      · exact absurd h1 hbo
      · subst h2
        have hr : idx < rows := hidx
        have hlx : idx / tileM < ceilDiv rows tileM := div_lt_ceilDiv' hr htm
        have hrm := Nat.div_add_mod idx tileM; have hrm' := Nat.mod_lt idx htm
        have hown : ctaOwns tp.op (idx / tileM, 0, 0) ib idx := by
          simp only [tp, lowerRmsNormToTiled, hib, ctaOwns]
          exact .inr ⟨trivial, hr, by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega⟩
        have hex : ∃ lx ly lz, lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧ ctaOwns tp.op (lx, ly, lz) ib idx :=
          ⟨idx / tileM, 0, 0, hlx, Nat.zero_lt_one, Nat.zero_lt_one, hown⟩
        simp only [hex, ↓reduceIte, ctaCompute]
        have hbij := (gridRemap_bijective remap (ceilDiv rows tileM) 1 1).2 (idx / tileM) 0 0 hlx Nat.zero_lt_one Nat.zero_lt_one
        let raw := remap.inv (ceilDiv rows tileM) 1 1 (idx / tileM) 0 0
        have hraw_in := gridRemap_inv_in_grid remap hlx Nat.zero_lt_one Nat.zero_lt_one
        let rowReads := (List.range cols).map fun j => elemAddr layout srcBuf (ravel2 cols idx j)
        let rowWs := rowReads.map (readU64 initG)
        have hws_get : ∀ j < cols, rowWs.getD j ops.zero = projectWordMem layout initG srcBuf (ravel2 cols idx j) := by
          intro j hj
          have hj' : j < rowWs.length := by simp [rowWs, rowReads, hj]
          rw [List.getD_eq_getElem _ _ hj']
          simp [rowWs, rowReads, projectWordMem_eq_readU64 hlay]
        let t : LoweredTask :=
          { reads := rowReads
            compute := fun ws =>
              let meanSq := ops.binary .div (sumRange ops (fun j =>
                let x := ws.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)
              ops.unary .rsqrt (ops.binary .add meanSq eps)
            writeAddr := elemAddr layout ib idx }
        have hts_in : ∃ ts ∈ lowerTiledToTasks ops layout tp, t ∈ ts := by
          rw [htasks_eq]
          refine ⟨_, List.mem_map.mpr ⟨raw, hraw_in, rfl⟩, ?_⟩
          dsimp only; rw [hbij]
          simp only [List.mem_flatMap, List.mem_append, hib, List.mem_singleton]
          exact ⟨idx, mem_tileCoords1d.mpr ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩, .inr rfl⟩
        rcases hts_in with ⟨ts, hts, ht⟩
        have hdone := buildPtx_done_exact htasks_wf initG hout ts hts t ht
        change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
        rw [hdone]
        simp only [t, tp, lowerRmsNormToTiled, hib, hbo, ↓reduceIte, rmsInvElem]
        have hsum : sumRange ops (fun j => let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols =
            sumRange ops (fun j => let x := projectWordMem layout initG srcBuf (idx * cols + j); ops.binary .mul x x) cols :=
          sumRange_congr_u64 ops fun j hj => by simpa [ravel2] using congrArg (fun x => ops.binary .mul x x) (hws_get j hj)
        change ops.unary .rsqrt (ops.binary .add (ops.binary .div
          (sumRange ops (fun j => let x := rowWs.getD j ops.zero; ops.binary .mul x x) cols) (ops.ofNat cols)) eps) = _
        rw [hsum]

set_option maxHeartbeats 800000 in
/-- **Layer 2 Witness 4 — Tiled-K 2D GEMM (`lowerGemm_refines_ptx`)**:
Multi-CTA lowered PTX `NV.Formal.Program` for `lowerGemmToTiled` satisfies `RefinesTiledToPtx`
over `NV.Formal.Outcomes` for ALL `[M, N, K]`, ALL `[tileM, tileN, tileK]`, and ALL `GridRemap`s! -/
theorem lowerGemm_refines_ptx (ops : ValueOps UInt64) (layout : BufferLayout)
    (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (aBuf bBuf outBuf : BufferId)
    (hab : aBuf ≠ bBuf) (hao : aBuf ≠ outBuf) (hbo : bBuf ≠ outBuf)
    (m n k tileM tileN tileK : Nat) (remap : GridRemap)
    (hn : 0 < n) (htm : 0 < tileM) (htn : 0 < tileN)
    (ha_sz : m * k ≤ bufSize aBuf) (hb_sz : k * n ≤ bufSize bBuf) (hout_sz : m * n ≤ bufSize outBuf) :
    let tp : TiledProg UInt64 := lowerGemmToTiled name aBuf bBuf outBuf m n k tileM tileN tileK remap
    RefinesTiledToPtx ops layout tp (fun _ => m * n) (fun _ => True)
      (loweredPtxOutcomes ops layout tp) := by
  intro tp
  have hwf_tm := @lowerGemmToTiled_wf UInt64 name aBuf bBuf outBuf hab hao hbo m n k tileM tileN tileK remap
  have htm_out : tp.findTileMap outBuf = some
      { viewId := outBuf, globalShape := [m, n],
        mappings := [{ axis := 0, source := .grid .x, step := tileM },
                     { axis := 1, source := .grid .y, step := tileN }] } := hwf_tm.2.2
  have h01 : ((0 : Nat) == 1) = false := by decide
  have htasks_eq : lowerTiledToTasks ops layout tp =
      (gridCoords (ceilDiv m tileM) (ceilDiv n tileN) 1).map fun raw =>
        let lg := remap.eval (ceilDiv m tileM) (ceilDiv n tileN) 1 raw.1 raw.2.1 raw.2.2
        let numTiles := (k + tileK - 1) / tileK
        (tileCoords2d m n (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map fun (r, c) =>
          { reads :=
              ((List.range k).map fun kk => elemAddr layout aBuf (ravel2 k r kk)) ++
              ((List.range k).map fun kk => elemAddr layout bBuf (ravel2 n kk c))
            compute := fun ws =>
              let aAt := fun kk => ws.getD kk ops.zero
              let bAt := fun kk => ws.getD (k + kk) ops.zero
              sumRange ops (fun ti =>
                sumRange ops (fun j =>
                  let kk := ti * tileK + j
                  if kk < k then ops.binary .mul (aAt kk) (bAt kk) else ops.zero) tileK) numTiles
            writeAddr := elemAddr layout outBuf (ravel2 n r c) } := by
    unfold lowerTiledToTasks
    rw [show tp.gridX = ceilDiv m tileM from rfl,
        show tp.gridY = ceilDiv n tileN from rfl,
        show tp.gridZ = 1 from rfl,
        show tp.gridRemap = remap from rfl,
        show tp.op = TiledOp.gemm2d aBuf bBuf outBuf m n k tileM tileN tileK from rfl]
    apply List.map_congr_left
    intro raw _
    dsimp only
    rw [htm_out]
    simp only [ViewTileMap.axisOrigin, ViewTileMap.axisStep, List.find?,
      beq_self_eq_true, h01, GridAxis.coord]
  have htasks_wf : TasksWellFormed (lowerTiledToTasks ops layout tp) := by
    rw [htasks_eq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro tasks hts t ht a ha
      simp only [List.mem_map] at hts
      rcases hts with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨⟨r, c⟩, hrc, rfl⟩
      rcases mem_tileCoords2d.mp hrc with ⟨hr, _, _, hc_lt, _, _⟩
      simp only [List.mem_append, List.mem_map, List.mem_range] at ha
      rcases ha with ⟨kk, hkk, rfl⟩ | ⟨kk, hkk, rfl⟩
      · exact ⟨disjointLayout64_addr_mod hlay aBuf _, hlay.in_u64 aBuf _ (lt_of_lt_of_le (ravel2_lt hr hkk) ha_sz)⟩
      · exact ⟨disjointLayout64_addr_mod hlay bBuf _, hlay.in_u64 bBuf _ (lt_of_lt_of_le (ravel2_lt hkk hc_lt) hb_sz)⟩
    · intro tasks hts t ht
      simp only [List.mem_map] at hts
      rcases hts with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨⟨r, c⟩, hrc, rfl⟩
      rcases mem_tileCoords2d.mp hrc with ⟨hr, _, _, hc_lt, _, _⟩
      exact ⟨disjointLayout64_addr_mod hlay outBuf _, hlay.in_u64 outBuf _ (lt_of_lt_of_le (ravel2_lt hr hc_lt) hout_sz)⟩
    · intro ts1 hts1 t1 ht1 a ha ts2 hts2 t2 ht2
      simp only [List.mem_map] at hts1 hts2
      rcases hts1 with ⟨_, _, rfl⟩; rcases hts2 with ⟨_, _, rfl⟩
      simp only [List.mem_map] at ht1 ht2
      rcases ht1 with ⟨⟨r1, c1⟩, hrc1, rfl⟩; rcases ht2 with ⟨⟨r2, c2⟩, hrc2, rfl⟩
      rcases mem_tileCoords2d.mp hrc1 with ⟨hr1, _, _, hc1, _, _⟩
      rcases mem_tileCoords2d.mp hrc2 with ⟨hr2, _, _, hc2, _, _⟩
      simp only [List.mem_append, List.mem_map, List.mem_range] at ha
      rcases ha with ⟨kk, hkk, rfl⟩ | ⟨kk, hkk, rfl⟩
      · exact hlay.disjoint_bufs aBuf _ outBuf _ hao
          (lt_of_lt_of_le (ravel2_lt hr1 hkk) ha_sz) (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz)
      · exact hlay.disjoint_bufs bBuf _ outBuf _ hbo
          (lt_of_lt_of_le (ravel2_lt hkk hc1) hb_sz) (lt_of_lt_of_le (ravel2_lt hr2 hc2) hout_sz)
    · have hflat_eq :
          ((gridCoords (ceilDiv m tileM) (ceilDiv n tileN) 1).map fun raw =>
            let lg := remap.eval (ceilDiv m tileM) (ceilDiv n tileN) 1 raw.1 raw.2.1 raw.2.2
            let numTiles := (k + tileK - 1) / tileK
            (tileCoords2d m n (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map fun (r, c) =>
              ({ reads :=
                   ((List.range k).map fun kk => elemAddr layout aBuf (ravel2 k r kk)) ++
                   ((List.range k).map fun kk => elemAddr layout bBuf (ravel2 n kk c))
                 compute := fun ws =>
                   let aAt := fun kk => ws.getD kk ops.zero
                   let bAt := fun kk => ws.getD (k + kk) ops.zero
                   sumRange ops (fun ti =>
                     sumRange ops (fun j =>
                       let kk := ti * tileK + j
                       if kk < k then ops.binary .mul (aAt kk) (bAt kk) else ops.zero) tileK) numTiles
                 writeAddr := elemAddr layout outBuf (ravel2 n r c) } : LoweredTask)).flatMap
            (fun ts => ts.map LoweredTask.writeAddr) =
          (gridCoords (ceilDiv m tileM) (ceilDiv n tileN) 1).flatMap fun raw =>
            let lg := remap.eval (ceilDiv m tileM) (ceilDiv n tileN) 1 raw.1 raw.2.1 raw.2.2
            (tileCoords2d m n (lg.1 * tileM) tileM (lg.2.1 * tileN) tileN).map
              fun p => elemAddr layout outBuf (ravel2 n p.1 p.2) := by
        rw [List.flatMap_map]
        apply List.flatMap_congr
        intro raw _
        rw [List.map_map]
        rfl
      rw [hflat_eq]
      exact nodup_tiled_2d_addrs hlay outBuf m n tileM tileN remap hout_sz
  refine ⟨fun initG _ => buildPtx_exists_done htasks_wf initG, ?_,
    fun initG msg _ => buildPtx_no_fault _ initG msg,
    fun initG msg _ => buildPtx_no_unsupported htasks_wf initG msg⟩
  intro initG m' _ hout b idx hb hidx
  have hb_eq : b = outBuf := List.mem_singleton.mp hb
  subst b
  rw [projectWordMem_eq_readU64 hlay, denoteTiledProg_eval_wf ops tp hwf_tm]
  let r := idx / n
  let c := idx % n
  have hr : r < m := (Nat.div_lt_iff_lt_mul hn).mpr (by simpa [Nat.mul_comm] using hidx)
  have hclt : c < n := Nat.mod_lt idx hn
  have hlx : r / tileM < ceilDiv m tileM := div_lt_ceilDiv' hr htm
  have hly : c / tileN < ceilDiv n tileN := div_lt_ceilDiv' hclt htn
  have hrm := Nat.div_add_mod r tileM; have hrm' := Nat.mod_lt r htm
  have hcm := Nat.div_add_mod c tileN; have hcm' := Nat.mod_lt c htn
  have hown : ctaOwns tp.op (r / tileM, c / tileN, 0) outBuf idx := by
    simp only [tp, lowerGemmToTiled, ctaOwns]
    refine ⟨trivial, hidx, by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega,
      by rw [Nat.mul_comm]; omega, by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega⟩
  have hex : ∃ lx ly lz, lx < tp.gridX ∧ ly < tp.gridY ∧ lz < tp.gridZ ∧ ctaOwns tp.op (lx, ly, lz) outBuf idx :=
    ⟨r / tileM, c / tileN, 0, hlx, hly, Nat.zero_lt_one, hown⟩
  simp only [hex, ↓reduceIte, ctaCompute, tp, lowerGemmToTiled]
  have hbij := (gridRemap_bijective remap (ceilDiv m tileM) (ceilDiv n tileN) 1).2
    (r / tileM) (c / tileN) 0 hlx hly Nat.zero_lt_one
  let raw := remap.inv (ceilDiv m tileM) (ceilDiv n tileN) 1 (r / tileM) (c / tileN) 0
  have hraw_in := gridRemap_inv_in_grid remap hlx hly Nat.zero_lt_one
  let numTiles := (k + tileK - 1) / tileK
  let abReads :=
    ((List.range k).map fun kk => elemAddr layout aBuf (ravel2 k r kk)) ++
    ((List.range k).map fun kk => elemAddr layout bBuf (ravel2 n kk c))
  let t : LoweredTask :=
    { reads := abReads
      compute := fun ws =>
        let aAt := fun kk => ws.getD kk ops.zero
        let bAt := fun kk => ws.getD (k + kk) ops.zero
        sumRange ops (fun ti =>
          sumRange ops (fun j =>
            let kk := ti * tileK + j
            if kk < k then ops.binary .mul (aAt kk) (bAt kk) else ops.zero) tileK) numTiles
      writeAddr := elemAddr layout outBuf (ravel2 n r c) }
  have hts_in : ∃ ts ∈ lowerTiledToTasks ops layout tp, t ∈ ts := by
    rw [htasks_eq]
    refine ⟨_, List.mem_map.mpr ⟨raw, hraw_in, rfl⟩, ?_⟩
    dsimp only; rw [hbij]
    simp only [List.mem_map]
    refine ⟨(r, c), mem_tileCoords2d.mpr ?_, rfl⟩
    exact ⟨hr, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega,
           hclt, by rw [Nat.mul_comm]; omega, by rw [Nat.mul_comm]; omega⟩
  rcases hts_in with ⟨ts, hts, ht⟩
  have hdone := buildPtx_done_exact htasks_wf initG hout ts hts t ht
  have hrav : ravel2 n r c = idx := ravel2_unravel2
  rw [← hrav]
  change UInt64.ofNat (readLeNat (globalMemOf m') t.writeAddr 8) = _
  rw [hdone]
  let ws := abReads.map (readU64 initG)
  have ha_get : ∀ kk < k, ws.getD kk ops.zero = projectWordMem layout initG aBuf (ravel2 k r kk) := by
    intro kk hkk
    have hlt : kk < ws.length := by simp [ws, abReads]; omega
    rw [List.getD_eq_getElem _ _ hlt]
    simp only [ws, abReads, List.map_append]
    rw [List.getElem_append_left (by simp [hkk])]
    simp only [List.getElem_map, List.getElem_range]
    exact (projectWordMem_eq_readU64 hlay initG aBuf (ravel2 k r kk)).symm
  have hb_get : ∀ kk < k, ws.getD (k + kk) ops.zero = projectWordMem layout initG bBuf (ravel2 n kk c) := by
    intro kk hkk
    have hlt : k + kk < ws.length := by simp [ws, abReads]; omega
    rw [List.getD_eq_getElem _ _ hlt]
    simp only [ws, abReads, List.map_append]
    rw [List.getElem_append_right (by simp)]
    simp only [List.length_map, List.length_range, Nat.add_sub_cancel_left, List.getElem_map, List.getElem_range]
    exact (projectWordMem_eq_readU64 hlay initG bBuf (ravel2 n kk c)).symm
  change sumRange ops (fun ti =>
    sumRange ops (fun j =>
      let kk := ti * tileK + j
      if kk < k then ops.binary .mul (ws.getD kk ops.zero) (ws.getD (k + kk) ops.zero) else ops.zero) tileK) numTiles = _
  apply sumRange_congr_u64 ops
  intro ti _
  apply sumRange_congr_u64 ops
  intro j _
  by_cases hkk : ti * tileK + j < k
  · simp only [hkk, ↓reduceIte]
    rw [ha_get _ hkk, hb_get _ hkk]
  · simp [hkk]

/-! ## 6. Concrete End-to-End `StableHLO/RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` Theorems -/

/-- **End-to-End Elementwise Equivalence (`graph_to_sass_elementwise_equiv`)**:
Instantiates `end_to_end_pipeline_equivalence` across Layer 1 (`lowerElementwise_refines_graph`),
Layer 2 (`lowerElementwise_refines_ptx` over `NV.Formal.Outcomes`), and Layer 3 (`RefinesPtxToSass`)! -/
theorem graph_to_sass_elementwise_equiv (ops : ValueOps UInt64) (layout : BufferLayout)
    (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (primaryBuf : BufferId) (sideBufs : List BufferId) (outBuf : BufferId)
    (hpo : primaryBuf ≠ outBuf)
    (rows cols tileM tileN : Nat) (hook : HookExpr UInt64) (remap : GridRemap)
    (hc : 0 < cols) (htm : 0 < tileM) (htn : 0 < tileN)
    (hout_sz : rows * cols ≤ bufSize outBuf)
    (hin_bounds : HookReadsInBounds primaryBuf sideBufs rows cols bufSize hook)
    (hdisj_out : HookDisjointOut primaryBuf sideBufs outBuf hook)
    (sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (h3 : RefinesPtxToSass (fun _ => True)
      (loweredPtxOutcomes ops layout (lowerElementwiseToTiled name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap))
      sassOutcomes) :
    let g : RimeGraph UInt64 :=
      ⟨[⟨outBuf, .fusedCustom (primaryBuf :: sideBufs)
          (fun env i => evalHook ops env primaryBuf sideBufs cols (i / cols) (i % cols) hook)⟩],
        [outBuf]⟩
    (∀ initG, ∃ m, sassOutcomes initG (.done m)) ∧
    (∀ initG m, sassOutcomes initG (.done m) →
      ∀ idx < rows * cols,
        projectWordMem layout (globalMemOf m) outBuf idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) outBuf idx) ∧
    (∀ initG msg, ¬ sassOutcomes initG (.fault msg)) ∧
    (∀ initG msg, ¬ sassOutcomes initG (.unsupported msg)) := by
  let tp := lowerElementwiseToTiled name primaryBuf sideBufs outBuf rows cols tileM tileN hook remap
  have h1 := lowerElementwise_refines_graph ops name primaryBuf sideBufs outBuf hpo rows cols tileM tileN hook remap hc htm htn
  have h2 := lowerElementwise_refines_ptx ops layout bufSize hlay name primaryBuf sideBufs outBuf hpo rows cols tileM tileN hook remap hc htm htn hout_sz hin_bounds hdisj_out
  have hfull := end_to_end_pipeline_equivalence ops layout
    ⟨[⟨outBuf, .fusedCustom (primaryBuf :: sideBufs)
        (fun env i => evalHook ops env primaryBuf sideBufs cols (i / cols) (i % cols) hook)⟩],
      [outBuf]⟩ tp (fun _ => rows * cols)
    (fun _ => True) (loweredPtxOutcomes ops layout tp) sassOutcomes (fun _ hb => hb) h1 h2 h3
  exact ⟨fun initG => hfull.1 initG trivial,
    fun initG m hm idx hidx => hfull.2.1 initG m trivial hm outBuf idx (by simp) hidx,
    fun initG msg => hfull.2.2.1 initG msg trivial,
    fun initG msg => hfull.2.2.2 initG msg trivial⟩

/-- **End-to-End RMSNorm Equivalence (`graph_to_sass_rmsnorm_equiv`)**:
Instantiates `end_to_end_pipeline_equivalence` across Layer 1 (`lowerRmsNorm_refines_graph`),
Layer 2 (`lowerRmsNorm_refines_ptx` over `NV.Formal.Outcomes`), and Layer 3 (`RefinesPtxToSass`)! -/
theorem graph_to_sass_rmsnorm_equiv (ops : ValueOps UInt64) (layout : BufferLayout)
    (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (srcBuf outBuf : BufferId) (weightView : Option BufferId)
    (rows cols tileM : Nat) (eps : UInt64) (remap : GridRemap)
    (hc : 0 < cols) (htm : 0 < tileM)
    (hso : srcBuf ≠ outBuf)
    (hwo : ∀ wb, weightView = some wb → wb ≠ outBuf)
    (hsrc_sz : rows * cols ≤ bufSize srcBuf) (hout_sz : rows * cols ≤ bufSize outBuf)
    (hw_sz : ∀ wb, weightView = some wb → cols ≤ bufSize wb)
    (sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (h3 : RefinesPtxToSass (fun _ => True)
      (loweredPtxOutcomes ops layout (lowerRmsNormToTiled name srcBuf outBuf weightView none rows cols tileM eps remap))
      sassOutcomes) :
    let g : RimeGraph UInt64 := ⟨[⟨outBuf, .rmsNorm srcBuf weightView cols eps⟩], [outBuf]⟩
    (∀ initG, ∃ m, sassOutcomes initG (.done m)) ∧
    (∀ initG m, sassOutcomes initG (.done m) →
      ∀ idx < rows * cols,
        projectWordMem layout (globalMemOf m) outBuf idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) outBuf idx) ∧
    (∀ initG msg, ¬ sassOutcomes initG (.fault msg)) ∧
    (∀ initG msg, ¬ sassOutcomes initG (.unsupported msg)) := by
  let tp := lowerRmsNormToTiled name srcBuf outBuf weightView none rows cols tileM eps remap
  have h1 := lowerRmsNorm_refines_graph ops name srcBuf outBuf hso weightView none rows cols tileM eps remap hc htm
  have h2 := lowerRmsNorm_refines_ptx ops layout bufSize hlay name srcBuf outBuf weightView none
    rows cols tileM eps remap hc htm hso (fun _ h => by cases h) (fun _ h => by cases h)
    hwo (fun _ _ _ h => by cases h) hsrc_sz hout_sz hw_sz (fun _ h => by cases h)
  have h2' : RefinesTiledToPtx ops layout tp (fun _ => rows * cols) (fun _ => True)
      (loweredPtxOutcomes ops layout tp) := by
    refine ⟨h2.1, ?_, h2.2.2.1, h2.2.2.2⟩
    intro initG m' hv hm b idx hb hidx
    have hbe : b = outBuf := List.mem_singleton.mp hb
    subst b
    exact h2.2.1 initG m' hv hm outBuf idx hb (by simpa using hidx)
  have hfull := end_to_end_pipeline_equivalence ops layout
    ⟨[⟨outBuf, .rmsNorm srcBuf weightView cols eps⟩], [outBuf]⟩ tp (fun _ => rows * cols)
    (fun _ => True) (loweredPtxOutcomes ops layout tp) sassOutcomes (fun _ hb => hb) h1 h2' h3
  exact ⟨fun initG => hfull.1 initG trivial,
    fun initG m hm idx hidx => hfull.2.1 initG m trivial hm outBuf idx (by simp) hidx,
    fun initG msg => hfull.2.2.1 initG msg trivial,
    fun initG msg => hfull.2.2.2 initG msg trivial⟩

/-- **End-to-End GEMM Equivalence (`graph_to_sass_gemm_equiv`)**:
Instantiates `end_to_end_pipeline_equivalence` across Layer 1 (`lowerGemm_refines_graph`),
Layer 2 (`lowerGemm_refines_ptx` over `NV.Formal.Outcomes`), and Layer 3 (`RefinesPtxToSass`)! -/
theorem graph_to_sass_gemm_equiv (ops : ValueOps UInt64) (hmon : AddMonoidOps ops)
    (layout : BufferLayout) (bufSize : BufferId → Nat) (hlay : DisjointLayout64 layout bufSize)
    (name : String) (aBuf bBuf outBuf : BufferId)
    (hab : aBuf ≠ bBuf) (hao : aBuf ≠ outBuf) (hbo : bBuf ≠ outBuf)
    (m n k tileM tileN tileK : Nat) (remap : GridRemap)
    (hn : 0 < n) (htm : 0 < tileM) (htn : 0 < tileN) (htk : 0 < tileK)
    (ha_sz : m * k ≤ bufSize aBuf) (hb_sz : k * n ≤ bufSize bBuf) (hout_sz : m * n ≤ bufSize outBuf)
    (sassOutcomes : GlobalMem → NV.Formal.Outcome → Prop)
    (h3 : RefinesPtxToSass (fun _ => True)
      (loweredPtxOutcomes ops layout (lowerGemmToTiled name aBuf bBuf outBuf m n k tileM tileN tileK remap))
      sassOutcomes) :
    let g : RimeGraph UInt64 := ⟨[⟨outBuf, .dot2d aBuf bBuf n k⟩], [outBuf]⟩
    (∀ initG, ∃ m', sassOutcomes initG (.done m')) ∧
    (∀ initG m', sassOutcomes initG (.done m') →
      ∀ idx < m * n,
        projectWordMem layout (globalMemOf m') outBuf idx =
          denoteNodes ops g.nodes (projectWordMem layout initG) outBuf idx) ∧
    (∀ initG msg, ¬ sassOutcomes initG (.fault msg)) ∧
    (∀ initG msg, ¬ sassOutcomes initG (.unsupported msg)) := by
  let tp : TiledProg UInt64 := lowerGemmToTiled name aBuf bBuf outBuf m n k tileM tileN tileK remap
  have h1 := lowerGemm_refines_graph hmon name aBuf bBuf outBuf hab hao hbo m n k tileM tileN tileK remap hn htm htn htk
  have h2 := lowerGemm_refines_ptx ops layout bufSize hlay name aBuf bBuf outBuf hab hao hbo m n k tileM tileN tileK remap hn htm htn ha_sz hb_sz hout_sz
  have hfull := end_to_end_pipeline_equivalence ops layout
    ⟨[⟨outBuf, .dot2d aBuf bBuf n k⟩], [outBuf]⟩ tp (fun _ => m * n)
    (fun _ => True) (loweredPtxOutcomes ops layout tp) sassOutcomes (fun _ hb => hb) h1 h2 h3
  exact ⟨fun initG => hfull.1 initG trivial,
    fun initG m' hm idx hidx => hfull.2.1 initG m' trivial hm outBuf idx (by simp) hidx,
    fun initG msg => hfull.2.2.1 initG msg trivial,
    fun initG msg => hfull.2.2.2 initG msg trivial⟩

/-! ## Mechanical Zero-Axiom Audit (runs at `lake build Rime` time) -/

section TiledToPtxAxiomAudit
open Lean

private def tiledToPtxAuditTheorems : List Name :=
  [ ``Rime.Semantics.combineU32_lo_hi,
    ``Rime.Semantics.buildPtx_uniform,
    ``Rime.Semantics.buildPtx_no_fault,
    ``Rime.Semantics.buildPtx_no_unsupported,
    ``Rime.Semantics.buildPtx_read_returns_init,
    ``Rime.Semantics.buildPtx_exists_done,
    ``Rime.Semantics.buildPtx_done_exact,
    ``Rime.Semantics.lowerElementwise_refines_ptx,
    ``Rime.Semantics.lowerRowReduce_refines_ptx,
    ``Rime.Semantics.lowerRmsNorm_refines_ptx,
    ``Rime.Semantics.lowerGemm_refines_ptx,
    ``Rime.Semantics.graph_to_sass_elementwise_equiv,
    ``Rime.Semantics.graph_to_sass_rmsnorm_equiv,
    ``Rime.Semantics.graph_to_sass_gemm_equiv ]

private def allowedTiledToPtxAxioms : List Name :=
  [ ``propext, ``Classical.choice, ``Quot.sound ]

run_cmd do
  let mut failures : Array MessageData := #[]
  for thmName in tiledToPtxAuditTheorems do
    for ax in ← collectAxioms thmName do
      unless allowedTiledToPtxAxioms.contains ax do
        failures := failures.push m!"{thmName} depends on disallowed axiom {ax}"
  unless failures.isEmpty do
    throwError MessageData.joinSep failures.toList "\n"
  logInfo m!"Rime.Semantics.TiledToPtx: {tiledToPtxAuditTheorems.length} Layer-2 & end-to-end theorems verified axiom-clean"

end TiledToPtxAxiomAudit

end Rime.Semantics

