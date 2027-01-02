//! Mamba's selective scan on the channel walk (`WalkKind::Selective`): a thread a channel, its `N` states in its
//! registers; a token's step `delta_t` (its `dt`, or `softplus(dt + bias)`, zero past the row), its decays `exp(delta_t
//! A_n)` (zero at a packed document's first token), its writes `delta_t x_t B_{t,n}` and its output `C_t . h_t + D x_t`.
//! A turn's B and C rows are staged in shared memory, a state's tokens adjacent (`emit_stage_rows`), and each state
//! walks the turn's tokens in turn, the tokens' values the turn's registers.
//!
//! The backward recomputes each turn's states a state at a time from the checkpoint its walk forward left, and walks
//! them back: a state's cotangent `q_t = dy_t C_{t,n} + a_{t+1} q_{t+1}`; B's gradient `q_t delta_t x_t` and C's `dy_t
//! h_t`, summed over the program's channels (a warp's by halving exchanges, `emit_halving`, its warps' through shared
//! memory into the block's partials, which `WalkStage::Reduce` sums over the blocks in order: no atomics, the same
//! bits every run); the step's `x_t sum_n q_t B + sum_n A q_t a_t h_{t-1}`; the write's `delta_t sum_n q_t B + D dy_t`;
//! and each span's shares of the rates' `sum_t delta_t q_t a_t h_{t-1}`, the skip's `sum_t dy_t x_t` and the bias's
//! (the step's gradient through its softplus, `sigmoid(dt + bias)`), which the caller sums over the spans.
//!
//! A forked scan (`WalkSlots`) reads each token's pair of its forks table with its step: a document's first token
//! takes a state up from its table slot (`%rd_fl{i}`) before its update, or opens from zero states (a load of zero,
//! its decay zero), and a storing document's last token leaves the state in its held slot (`%rd_fs{i}`) after it.
//! Walked back, a storing token first takes up its held slot's gradient, and a document's first token adds its
//! entering states' cotangent to its slot's gradient (`%rd_fg{i}`) and carries none to the token before it.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_cute::SmemStorage;

use super::*;
use crate::codegen::recurrence::gates::{GATE_LAW_F32, LN_2_BITS, emit_sigmoid, emit_softplus};
use crate::codegen::recurrence::lanes::{emit_exchange, emit_mask_ptr};

/// A selective walk's registers a token of its turn as ptxas allocates its walk back, the walk's peak: its step, its
/// write `delta x`, its output's cotangent, the two sums its gradients gather, a state's decay, entering state and
/// halved B and C gradient, and its three predicates (whether it lies in the row, in the call, and opens a
/// document: `emit_tokens`), which past a thread's seven predicate registers ptxas holds in general ones; eleven
/// values, which ptxas's unrolled walk of the states holds at 24 registers a token (measured on sm_90a and sm_103a
/// at 16 states, `ptxas_xla_cert`'s selective cases: 453 registers at a turn of 16, 257 at 8).
const TURN_VALUES: u32 = 24;

/// A forked walk's further registers a token of its turn (`WalkSlots`): its table addresses, the slot it loads, its
/// gradient's and the held slot it stores, a pair each, and its two predicates (whether it takes states up and
/// whether it leaves them).
const FORKED_VALUES: u32 = 8;

/// The tokens of a turn whose B and C rows a walk back holds at once (`WalkBody::chunk`).
const CHUNK: u32 = 4;

/// A thread's rates, carries and rate gradients, skip and bias with their gradients,
/// a chunk's B and C rows, and the walk's scalars. In reverse the entering
/// states stay live across staging as well. The forked reverse walk also
/// pipelines slot loads across the unrolled states. Count each stream once a state:
/// the replayed input (`emit_taken`), its accumulated gradient (`emit_taken_bar`)
/// and a held output's incoming gradient (`emit_left_bar`).
fn held(spec: &ChannelWalkSpec, backward: bool) -> u32 {
    let slot_loads = if backward && spec.slots().is_some() { 2 + u32::from(spec.held() > 0) } else { 0 };
    (3 + u32::from(backward) + slot_loads) * spec.width() + 4 + 2 * CHUNK + WALK_SCALARS
}

/// Both directions agree on the spans. A reverse turn can be shorter than the
/// forward's, which it divides, so its checkpoints still lie inside the span.
pub(super) fn turns(spec: &ChannelWalkSpec, facts: NvidiaTargetFacts, backward: bool) -> (u32, u32, u32) {
    let slots = if spec.slots().is_some() { FORKED_VALUES } else { 0 };
    let fits = |reverse| {
        let room = facts.thread_registers.saturating_sub(held(spec, reverse)) / (TURN_VALUES + slots);
        1 << room.max(1).ilog2()
    };
    let forward = spec.seq_len.min(fits(false)).next_power_of_two();
    let turn = if backward { fits(true).min(forward) } else { forward };
    (forward, turn, held(spec, false) + (TURN_VALUES + slots) * forward)
}

/// The partial rows a backward program writes a turn: its tokens' B and C gradients, `turn 2N` values, a thread's
/// each.
pub(super) fn partial_rows(layout: &WalkLayout, states: u32) -> u32 {
    (layout.turn * 2 * states).div_ceil(layout.threads)
}

/// Ampere and Ada schedule neighbouring B and C loads across the reductions in
/// the straight-line reverse walk. The peak at two tokens and 32 states
/// includes 40 registers per token. Keep the rate gradients beside the
/// rows when that live set fills a thread, preserving the span geometry.
fn rates_beside(spec: &ChannelWalkSpec, layout: &WalkLayout, facts: NvidiaTargetFacts) -> bool {
    matches!(facts.family, crate::codegen::legalize::ProductPath::MmaSync(false))
        && spec.slots().is_none()
        && layout.turns > 1
        && held(spec, true) + 40 * layout.turn > facts.thread_registers
}

/// The shared memory a selective launch takes (`WalkSmem`): a turn's staged rows, `[rows, N, turn]` fp32 (B the
/// forward's summary's, C the backward's, both the walks'); after them the backward walk's warps' halved B and C
/// gradients, `[warps, N, 2 turn]`, and as many rows of its rates' gradients, `[rates, threads]`, as the rest of the
/// device's shared memory holds where its threads keep them beside their rows (`rates_beside`).
pub(super) fn smem(
    spec: &ChannelWalkSpec, facts: NvidiaTargetFacts, layout: &WalkLayout, backward: bool, stage: WalkStage,
) -> Result<WalkSmem, RecurrencePlanError> {
    let states = spec.width();
    let rows = match stage {
        WalkStage::Summary => 1,
        WalkStage::Walk => 2,
        WalkStage::Join | WalkStage::Reduce => 0,
    };
    let walks_back = backward && stage == WalkStage::Walk;
    let run = states.checked_mul(layout.turn).ok_or(RecurrencePlanError::SmemBudgetExceeded)?;
    let mut storage = SmemStorage::new(4)?;
    storage.tile(rows, run, 4)?;
    let warps = if walks_back { layout.threads / 32 } else { 0 };
    let reduced_off = storage.tile(2 * warps, run, 4)?;
    let rates = if walks_back && rates_beside(spec, layout, facts) {
        (facts.max_smem_bytes.saturating_sub(storage.bytes()) / (4 * layout.threads)).min(states)
    } else {
        0
    };
    let rates_off = storage.tile(rates, layout.threads, 4)?;
    Ok(WalkSmem { reduced_off, rates_off, rates, bytes: storage.bytes() })
}

/// A decay's and the step's exponential, the hardware's (mamba_ssm's `exp2f` of a scaled argument).
const EX2: Alu = Alu::Ex2FtzF32;

fn names(prefix: &str, count: u32) -> Vec<String> {
    (0..count).map(|i| format!("{prefix}{i}")).collect()
}

/// One halving of a pair of values across lanes `offset` apart: a lane whose bit `offset` is set keeps the upper
/// (`high`), its partner the lower (`low`), each the pair's sum over the two, into `low`'s register.
fn emit_pair_halving(body: &mut Vec<Line>, low: &str, high: &str, offset: u32) {
    let bit = format!("%p_b{}", offset.trailing_zeros());
    body.emit(Line::scalar(Alu::SelpF32, "%f_send", [vreg_op(low), vreg_op(high), vreg_op(&bit)]));
    body.emit(Line::scalar(Alu::SelpF32, low, [vreg_op(high), vreg_op(low), vreg_op(&bit)]));
    emit_exchange(body, "%f_send", "%f_recv", offset);
    body.emit(Line::scalar(Alu::AddF32, low, [vreg_op(low), vreg_op("%f_recv")]));
}

/// `values` (a power of two of them, a lane's each) summed over the warp by halving at each of `offsets` in turn:
/// each halving keeps half of a lane's values, each the sum over the lanes it has met, and once one is left each
/// further offset adds its partner's. The registers left, a lane's share: values `base..` (`emit_lane_bits`).
fn emit_halving(body: &mut Vec<Line>, values: &[String], offsets: &[u32]) -> Vec<String> {
    let mut held = values.to_vec();
    for &offset in offsets {
        if held.len() >= 2 {
            let half = held.len() / 2;
            for (low, high) in held[..half].iter().zip(&held[half..]) {
                emit_pair_halving(body, low, high, offset);
            }
            held.truncate(half);
        } else {
            emit_exchange(body, &held[0], "%f_recv", offset);
            body.emit(Line::scalar(Alu::AddF32, &held[0], [vreg_op(&held[0]), vreg_op("%f_recv")]));
        }
    }
    held
}

impl WalkBody<'_> {
    fn states(&self) -> u32 {
        self.spec.width()
    }

    fn biased(&self) -> bool {
        matches!(self.spec.kind, WalkKind::Selective { biased: true, .. })
    }

    fn rows_dtype(&self) -> ReductionIoDType {
        match self.spec.kind {
            WalkKind::Selective { rows_dtype, .. } => rows_dtype,
            WalkKind::Diagonal | WalkKind::Wkv4 => self.spec.io_dtype,
        }
    }

    /// A selective walk's per-state registers under `prefix`, its channel's (`cells`).
    fn state_names(&self, prefix: &str) -> Vec<String> {
        self.cells(prefix).concat()
    }

    /// The thread's channel's rates into `%f_A`, times `log2(e)` (its decays' `ex2` reads them so); where `skip`,
    /// its skip `%f_D`; and its step's bias `%f_bias` where the step is biased.
    fn emit_parameters(&self, body: &mut Vec<Line>, skip: bool) {
        let rates = self.state_names("%f_A");
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_c"), imm((4 * self.states()) as u64), vreg_op(&Part::Rates.register())]));
        emit_f32_run(body, false, &rates, "%p_live");
        for rate in &rates {
            body.emit(Line::scalar(Alu::MulF32, &rate, [vreg_op(&rate), ins::Operand::Imm(ins::Imm::F32(LOG2_E_BITS))]));
        }
        let channel = |body: &mut Vec<Line>, part: Part, dst: &str| {
            body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_c"), imm(4), vreg_op(&part.register())]));
            body.emit(Line::scalar(Alu::MovF32, &dst, [ins::Operand::Imm(ins::Imm::F32(0))]));
            body.emit(Line::guarded("%p_live", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr::from("%rd_ptr") }));
        };
        if skip {
            channel(body, Part::Skip, "%f_D");
        }
        if self.biased() {
            channel(body, Part::Bias, "%f_bias");
        }
    }

    /// The turn's tokens from `%r_tk`: `%p_t{i}` whether token `i` lies in the row, `%p_l{i}` and the channel live,
    /// `%p_f{i}` whether it opens a document from zero states (where the walk has them); its step `%f_dl{i}`, zero
    /// past the row (its decay one, its write zero); where `writes`, its write `%f_u{i} = delta x` and, `skipped`,
    /// its output's skip `%f_y{i} = D x`; where `pulled`, its output's cotangent `%f_dy{i}`; a forked walk's
    /// slots (`emit_forks`).
    fn emit_tokens(&self, body: &mut Vec<Line>, writes: bool, skipped: bool, pulled: bool) {
        let spec = self.spec;
        let channels = spec.channels;
        for i in 0..self.layout.turn {
            let (inside, live, step) = (format!("%p_t{i}"), format!("%p_l{i}"), format!("%f_dl{i}"));
            body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_tk"), imm(i as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, &inside, [vreg_op("%r_t"), vreg_op("%r_T")]));
            body.emit(Line::scalar(Alu::AndPred, &live, [vreg_op(&inside), vreg_op("%p_live")]));
            emit_token_ptr(body, Part::Gates.register(), "%r_t", channels, "%rd_c", spec.gate_dtype.element_bytes());
            emit_lanes_load(body, std::slice::from_ref(&step), spec.gate_dtype, &live);
            if self.biased() {
                body.emit(Line::scalar(Alu::AddF32, "%f_z", [vreg_op(&step), vreg_op("%f_bias")]));
                emit_softplus(body, "%f_z", &step, EX2);
            }
            body.emit(Line::guarded(&inside, true, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from(&step[..]), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0))] }));
            if writes {
                emit_token_ptr(body, Part::Writes.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_load(body, &["%f_x".to_string()], spec.io_dtype, &live);
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_u{i}"), [vreg_op(&step), vreg_op("%f_x")]));
                if skipped {
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_y{i}"), [vreg_op("%f_D"), vreg_op("%f_x")]));
                }
            }
            if pulled {
                emit_token_ptr(body, Part::OutputsBar.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_load(body, &[format!("%f_dy{i}")], spec.io_dtype, &live);
            }
            if spec.has_starts {
                emit_mask_ptr(body, Part::Starts.register(), "%r_t");
                body.emit(Line::scalar(Alu::MovU32, "%r_first", [imm(0)]));
                body.emit(Line::guarded(&inside, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_first".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::SetpNeU32, &format!("%p_f{i}"), [vreg_op("%r_first"), imm(0)]));
            }
            if let Some(slots) = spec.slots() {
                self.emit_forks(body, slots, i);
            }
        }
    }

    /// Token `i`'s pair of the forks table (`WalkSlots`; -1 and zero past the row): `%p_f{i}` also where its
    /// document opens from zero states (a load of zero, or past the table); `%p_lt{i}` where the live channel takes
    /// its states up from a table slot, `%rd_fl{i}` the slot's (the given states' or the held ones') and, backward,
    /// `%rd_fg{i}` its gradient's; `%p_sv{i}` where it leaves its states in a held slot, `%rd_fs{i}` the slot's (the
    /// held states', or backward their gradient's). A slot past the table loads zero states and stores nothing.
    fn emit_forks(&self, body: &mut Vec<Line>, slots: WalkSlots, i: u32) {
        let WalkSlots { given, held } = slots;
        let (inside, live, first) = (format!("%p_t{i}"), format!("%p_l{i}"), format!("%p_f{i}"));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_row")]));
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm(8), vreg_op(&Part::Forks.register())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_fl", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_fs", [imm(0)]));
        body.emit(Line::guarded(&inside, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_fl".into(), "%r_fs".into()], addr: ins::Addr::from("%rd_ptr") }));
        // A table slot, one-based over the given states then the held ones; a document's first token loading
        // none (zero, or past the table) opens from zero states, its decay zero.
        body.emit(Line::scalar(Alu::SubU32, "%r_x", [vreg_op("%r_fl"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_y", [vreg_op("%r_x"), imm((given + held) as u64)]));
        let opens = if self.spec.has_starts { "%p_x".to_string() } else { first.clone() };
        body.emit(Line::scalar(Alu::SetpGeS32, &opens, [vreg_op("%r_fl"), imm(0)]));
        body.emit(Line::scalar(Alu::NotPred, &format!("%p_lt{i}"), [vreg_op("%p_y")]));
        body.emit(Line::scalar(Alu::AndPred, &opens, [vreg_op(&opens), vreg_op(&format!("%p_lt{i}"))]));
        if self.spec.has_starts {
            body.emit(Line::scalar(Alu::OrPred, &first, [vreg_op(&first), vreg_op("%p_x")]));
        }
        body.emit(Line::scalar(Alu::AndPred, &format!("%p_lt{i}"), [vreg_op("%p_y"), vreg_op(&live)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_y", [vreg_op("%r_x"), imm(given as u64)]));
        body.emit(Line::guarded("%p_y", true, Typed::Scalar { op: Alu::SubU32, dst: ins::Reg::from("%r_x"), srcs: vec![vreg_op("%r_x"), imm(given as u64)] }));
        body.emit(Line::scalar(Alu::SelpU32, "%r_y", [imm(given as u64), imm(held as u64), vreg_op("%p_y")]));
        self.emit_slot_offset(body, "%r_y", Some("%r_x"));
        let mut tables = vec![(Part::Given, Part::Held, format!("%rd_fl{i}"))];
        if self.backward {
            tables.push((Part::GivenBar, Part::HeldBar, format!("%rd_fg{i}")));
        }
        for (given_part, held_part, address) in tables {
            if held > 0 {
                body.emit(Line::scalar(Alu::SelpB64, "%rd_k", [vreg_op(&given_part.register()), vreg_op(&held_part.register()), vreg_op("%p_y")]));
                body.emit(Line::scalar(Alu::AddU64, &address, [vreg_op("%rd_el"), vreg_op("%rd_k")]));
            } else {
                body.emit(Line::scalar(Alu::AddU64, &address, [vreg_op("%rd_el"), vreg_op(&given_part.register())]));
            }
        }
        if held > 0 {
            body.emit(Line::scalar(Alu::SubU32, "%r_x", [vreg_op("%r_fs"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_sv{i}"), [vreg_op("%r_x"), imm(held as u64)]));
            body.emit(Line::scalar(Alu::AndPred, &format!("%p_sv{i}"), [vreg_op(&format!("%p_sv{i}")), vreg_op(&live)]));
            self.emit_slot_offset(body, &held.to_string(), Some("%r_x"));
            let stored = if self.backward { Part::HeldBar } else { Part::Held };
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_fs{i}"), [vreg_op("%rd_el"), vreg_op(&stored.register())]));
        }
    }

    /// `%rd_el`: the bytes to the thread's channel's first state in slot `slot` (a u32 register; None, the first)
    /// of its row's `rows` slots (a u32 register or immediate) of a `[B, rows, N, C]` fp32 table, its later states
    /// a row of channels apart each (`slot_state`).
    fn emit_slot_offset(&self, body: &mut Vec<Line>, rows: &str, slot: Option<&str>) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), vreg_op(rows)]));
        if let Some(slot) = slot {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op(&slot)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
        }
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(u64::from(self.spec.channels) * u64::from(self.states()))]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_c")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_el", [vreg_op("%rd_el"), imm(2)]));
    }

    /// The bytes from a channel's first state in a slot to its state `n`: `n` rows of the table's channels.
    fn slot_state(&self, n: u32) -> u64 {
        4 * u64::from(n) * u64::from(self.spec.channels)
    }

    /// `part`'s `count` slots of the thread's channel zero (`[B, count, N, C]` fp32, `zeros` the channel's zero
    /// states, a state's each), a slot at a time: a forked walk's held states before a document stores one, or the
    /// backward's sums of the given and held states' gradients.
    fn emit_slots_zeroed(&self, body: &mut Vec<Line>, part: Part, count: u32, zeros: &[Vec<String>], tag: &str) {
        if count == 0 {
            return;
        }
        self.emit_slot_offset(body, &count.to_string(), None);
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_el"), vreg_op(&part.register())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
        if count > 1 {
            body.emit(Line::Label(format!("L_Z{tag}")));
        }
        for (n, zero) in (0..self.states()).zip(zeros) {
            body.emit(Line::guarded("%p_live", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&zero[0])], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: (self.slot_state(n)) as i64 } }));
        }
        if count > 1 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(u64::from(self.spec.channels) * u64::from(4 * self.states()))]));
            body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_more", [vreg_op("%r_s"), imm(count as u64)]));
            body.emit(Line::guarded("%p_more", false, Typed::Bra { target: format!("L_Z{tag}") }));
        }
    }

    /// A forked walk's state `h` (state `n`) at token `i`, before its update: taken up from its table slot where the
    /// token opens a document entering one (`emit_forks`).
    fn emit_taken(&self, body: &mut Vec<Line>, h: &str, n: u32, i: u32) {
        if self.spec.slots().is_some() {
            body.emit(Line::guarded(&format!("%p_lt{i}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![h.into()], addr: ins::Addr { base: vreg_op(&format!("%rd_fl{i}")), offset: (self.slot_state(n)) as i64 } }));
        }
    }

    /// A forked walk's state `h` (state `n`) at token `i`, after its update: left in its held slot where the token
    /// closes a storing document.
    fn emit_left(&self, body: &mut Vec<Line>, h: &str, n: u32, i: u32) {
        if self.spec.held() > 0 {
            body.emit(Line::guarded(&format!("%p_sv{i}"), false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(h)], addr: ins::Addr { base: vreg_op(&format!("%rd_fs{i}")), offset: (self.slot_state(n)) as i64 } }));
        }
    }

    /// The walk back's cotangent `q` of state `n` at token `i`, before the token: a storing document's last token's
    /// takes up its held slot's gradient, every later document entering it walked back already.
    fn emit_left_bar(&self, body: &mut Vec<Line>, q: &str, n: u32, i: u32) {
        if self.spec.held() > 0 {
            body.emit(Line::guarded(&format!("%p_sv{i}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr { base: vreg_op(&format!("%rd_fs{i}")), offset: (self.slot_state(n)) as i64 } }));
            body.emit(Line::guarded(&format!("%p_sv{i}"), false, Typed::Scalar { op: Alu::AddF32, dst: q.into(), srcs: vec![vreg_op(q), vreg_op("%f_v")] }));
        }
    }

    /// The walk back's carry `q` of state `n` past token `i`, its entering state's cotangent: a document's first
    /// token taking its states up from a table slot adds it to the slot's gradient and carries none to the token
    /// before it, another document's.
    fn emit_taken_bar(&self, body: &mut Vec<Line>, q: &str, n: u32, i: u32) {
        if self.spec.slots().is_some() {
            let at = ins::Addr { base: vreg_op(&format!("%rd_fg{i}")), offset: self.slot_state(n) as i64 };
            body.emit(Line::guarded(&format!("%p_lt{i}"), false, Typed::read(ins::Space::Global, PtxTy::F32, at.clone(), &["%f_v"])));
            body.emit(Line::guarded(&format!("%p_lt{i}"), false, Typed::Scalar { op: Alu::AddF32, dst: "%f_v".into(), srcs: vec![vreg_op("%f_v"), vreg_op(q)] }));
            body.emit(Line::guarded(&format!("%p_lt{i}"), false, Typed::write(ins::Space::Global, PtxTy::F32, at, &["%f_v"])));
            body.emit(Line::guarded(&format!("%p_lt{i}"), false, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from(&q[..]), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0))] }));
        }
    }

    /// `dst`: token `i`'s decay of state `n`, `exp(delta_t A_n)`, zero where it opens a document from zero states.
    fn emit_decay(&self, body: &mut Vec<Line>, dst: &str, n: u32, i: u32) {
        body.emit(Line::scalar(Alu::MulF32, dst, [vreg_op(&format!("%f_dl{i}")), vreg_op(&format!("%f_A0_{n}"))]));
        body.emit(Line::scalar(EX2, dst, [vreg_op(dst)]));
        if self.spec.has_starts || self.spec.slots().is_some() {
            body.emit(Line::guarded(&format!("%p_f{i}"), false, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from(&dst[..]), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0))] }));
        }
    }

    /// The turn's rows of `parts` (B, C) from `%r_tk` staged in shared memory, `[parts, N, turn]` fp32, a state's
    /// tokens adjacent, zero past the row: each transfer a thread's element of a part's run of `turn N` adjacent in
    /// memory (`stage_transfers` a thread). Its loads issued first, then its stores behind a barrier the turn
    /// before's readers have passed, and ahead of one its readers wait at.
    fn emit_stage_rows(&self, body: &mut Vec<Line>, parts: &[Part]) {
        let (states, turn, threads) = (self.states(), self.layout.turn, self.layout.threads);
        let dtype = self.rows_dtype();
        let run = states * turn;
        let total = run * parts.len() as u32;
        for r in 0..total.div_ceil(threads) {
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm((r * threads) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_s{r}"), [vreg_op("%r_e"), imm(total as u64)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_a", [vreg_op("%r_e"), imm(run as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_x", [vreg_op("%r_e"), imm(run as u64)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_y", [vreg_op("%r_x"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_n", [vreg_op("%r_x"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_tk"), vreg_op("%r_y")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_x", [vreg_op("%r_t"), vreg_op("%r_T")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_x", [vreg_op("%p_x"), vreg_op(&format!("%p_s{r}"))]));
            // The part's element `(row + tk) N + (t N + n)`.
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op("%r_tk")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_row")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_x")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
            match parts {
                [only] => body.emit(Line::scalar(Alu::MovU64, "%rd_k", [vreg_op(&only.register())])),
                [first, second] => {
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_y", [vreg_op("%r_a"), imm(0)]));
                    body.emit(Line::scalar(Alu::SelpB64, "%rd_k", [vreg_op(&second.register()), vreg_op(&first.register()), vreg_op("%p_y")]));
                }
                _ => unreachable!("a selective walk stages B, C or both"),
            }
            body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm((dtype.element_bytes()) as u64), vreg_op("%rd_k")]));
            emit_lanes_load(body, &[format!("%f_st{r}")], dtype, "%p_x");
            // Its place `(part N + n) turn + t`.
            body.emit(Line::scalar(Alu::MulLoU32, "%r_x", [vreg_op("%r_n"), imm(turn as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_x", [vreg_op("%r_x"), vreg_op("%r_y")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_x", [vreg_op("%r_a"), imm(run as u64), vreg_op("%r_x")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_x", [vreg_op("%r_x"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, &format!("%r_ss{r}"), [vreg_op("%r_x"), vreg_op("%r_smem")]));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        for r in 0..total.div_ceil(threads) {
            body.emit(Line::guarded(&format!("%p_s{r}"), false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_st{r}"))], addr: ins::Addr::from(format!("%r_ss{r}").as_str()) }));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    /// `dsts`, staged part `part`'s state `n`'s tokens from `first` (`emit_stage_rows`), in the widest transfers
    /// the turn's alignment takes.
    fn emit_staged(&self, body: &mut Vec<Line>, part: u32, n: u32, first: u32, dsts: &[String]) {
        let turn = self.layout.turn;
        let base = (part * self.states() * turn + n * turn + first) * 4;
        let width = [4, 2, 1].into_iter().find(|width| turn.is_multiple_of(*width) && dsts.len().is_multiple_of(*width as usize));
        let width = width.unwrap_or(1) as usize;
        for (at, chunk) in dsts.chunks(width).enumerate() {
            let offset = base as usize + at * width * 4;
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_smem", offset as u32), chunk)));
        }
    }

    /// The turn's B values of state `n` (or a chunk's, `first` on) into `%f_b`.
    fn b_names(&self, first: u32, count: u32) -> Vec<String> {
        (first..first + count).map(|i| format!("%f_b{i}")).collect()
    }

    fn c_names(&self, first: u32, count: u32) -> Vec<String> {
        (first..first + count).map(|i| format!("%f_c{i}")).collect()
    }

    /// The tokens of a chunk of staged values a transfer moves: four, or the turn where shorter.
    fn chunk(&self) -> u32 {
        self.layout.turn.min(CHUNK)
    }

    /// Each span's map to the scratch's maps: each state's decay `prod a_t` (rows `n`) and its last state from zero
    /// (rows `N + n`), its tokens past the row changing neither.
    pub(super) fn emit_selective_summary(&self, body: &mut Vec<Line>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let (decay, state) = (self.state_names("%f_m"), self.state_names("%f_h"));
        self.emit_smem(body);
        self.emit_parameters(body, false);
        for (m, h) in decay.iter().zip(&state) {
            body.emit(Line::scalar(Alu::MovF32, &m, [ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits()))]));
            body.emit(Line::scalar(Alu::MovF32, &h, [ins::Operand::Imm(ins::Imm::F32(0))]));
        }
        self.emit_turns(body, "S", self.layout.turns, |body| {
            self.emit_stage_rows(body, &[Part::Inputs]);
            self.emit_tokens(body, true, false, false);
            for (n, (m, h)) in (0..states).zip(decay.iter().zip(&state)) {
                self.emit_staged(body, 0, n, 0, &self.b_names(0, turn));
                for i in 0..turn {
                    self.emit_decay(body, "%f_e", n, i);
                    body.emit(Line::scalar(Alu::MulF32, &m, [vreg_op(&m), vreg_op("%f_e")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_w", [vreg_op(&format!("%f_u{i}")), vreg_op(&format!("%f_b{i}"))]));
                    body.emit(Line::scalar(Alu::FmaF32, h, [vreg_op("%f_e"), vreg_op(h), vreg_op("%f_w")]));
                }
            }
        });
        self.emit_maps(body, &decay, &state);
    }

    /// The backward's map of each span to the scratch's maps: each state's decay `prod a_t` (rows `n`) and its
    /// carry out from zero (rows `N + n`), from its last token `q = dy_t C_{t,n} + c`, `c = a_t q`.
    pub(super) fn emit_selective_carry_summary(&self, body: &mut Vec<Line>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let (decay, carry) = (self.state_names("%f_m"), self.state_names("%f_q"));
        self.emit_smem(body);
        self.emit_parameters(body, false);
        for (m, q) in decay.iter().zip(&carry) {
            body.emit(Line::scalar(Alu::MovF32, &m, [ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits()))]));
            body.emit(Line::scalar(Alu::MovF32, &q, [ins::Operand::Imm(ins::Imm::F32(0))]));
        }
        self.emit_turns_back(body, "R", None, |body| {
            self.emit_stage_rows(body, &[Part::Reads]);
            self.emit_tokens(body, false, false, true);
            for (n, (m, q)) in (0..states).zip(decay.iter().zip(&carry)) {
                self.emit_staged(body, 0, n, 0, &self.c_names(0, turn));
                for i in (0..turn).rev() {
                    body.emit(Line::scalar(Alu::FmaF32, q, [vreg_op(&format!("%f_dy{i}")), vreg_op(&format!("%f_c{i}")), vreg_op(q)]));
                    self.emit_decay(body, "%f_e", n, i);
                    body.emit(Line::scalar(Alu::MulF32, q, [vreg_op(q), vreg_op("%f_e")]));
                    body.emit(Line::scalar(Alu::MulF32, &m, [vreg_op(&m), vreg_op("%f_e")]));
                }
            }
        });
        self.emit_maps(body, &decay, &carry);
    }

    /// A summary's map to the scratch's maps, rows `n` its decays and `N + n` its states.
    fn emit_maps(&self, body: &mut Vec<Line>, decay: &[String], state: &[String]) {
        let states = self.states();
        for (n, (m, h)) in decay.iter().zip(state).enumerate() {
            let n = n as u32;
            self.emit_scratch_ptr(body, Scratch::Maps, MAP_ROWS * states, n, None);
            emit_scratch_lanes(body, true, "%rd_sp", std::slice::from_ref(m));
            self.emit_scratch_ptr(body, Scratch::Maps, MAP_ROWS * states, states + n, None);
            emit_scratch_lanes(body, true, "%rd_sp", std::slice::from_ref(h));
        }
    }

    /// Each token's output from the span's entering states, `C_t . h_t + D x_t` in `x`'s dtype, and those entering
    /// states to `entering` (the backward's); a row of one span's last, the final states. A forked row opens from
    /// zero states, its held slots zero until a document stores them.
    pub(super) fn emit_selective_walk(&self, body: &mut Vec<Line>) {
        let spec = self.spec;
        let (states, turn) = (self.states(), self.layout.turn);
        let cells = self.cells("%f_h");
        let state = cells.concat();
        self.emit_smem(body);
        self.emit_parameters(body, true);
        self.emit_entering(body, &cells, false);
        if spec.slots().is_some() {
            self.emit_slots_zeroed(body, Part::Held, spec.held(), &cells, "H");
        } else {
            self.emit_entering_ptr(body, Part::Entering.register(), states);
            self.emit_cells_run(body, true, &cells, "%p_live");
        }
        self.emit_turns(body, "W", self.layout.turns, |body| {
            self.emit_stage_rows(body, &[Part::Inputs, Part::Reads]);
            self.emit_tokens(body, true, true, false);
            for (n, h) in (0..states).zip(&state) {
                self.emit_staged(body, 0, n, 0, &self.b_names(0, turn));
                self.emit_staged(body, 1, n, 0, &self.c_names(0, turn));
                for i in 0..turn {
                    self.emit_taken(body, h, n, i);
                    self.emit_decay(body, "%f_e", n, i);
                    body.emit(Line::scalar(Alu::MulF32, "%f_w", [vreg_op(&format!("%f_u{i}")), vreg_op(&format!("%f_b{i}"))]));
                    body.emit(Line::scalar(Alu::FmaF32, h, [vreg_op("%f_e"), vreg_op(h), vreg_op("%f_w")]));
                    self.emit_left(body, h, n, i);
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_y{i}"), [vreg_op(&format!("%f_c{i}")), vreg_op(h), vreg_op(&format!("%f_y{i}"))]));
                }
            }
            for i in 0..turn {
                body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_tk"), imm(i as u64)]));
                emit_token_ptr(body, Part::Tokens.register(), "%r_t", spec.channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_store(body, &[format!("%f_y{i}")], spec.io_dtype, &format!("%p_l{i}"));
            }
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            self.emit_cells_run(body, true, &cells, "%p_live");
        }
    }

    /// The lane's bits `%p_b0..%p_b4`, and `%r_red`: its share of its warp's halved B and C gradients in shared
    /// memory, `[warps, N, 2 turn]` after the staged rows: a lane's `2 turn / 2^S` values from `base = (lane >>
    /// (5 - S)) 2 turn / 2^S`, the halvings `S = min(5, log2(2 turn))` leaving a lane the values whose index's top
    /// bits are its own top `S`, which the lanes sharing those bits all hold and the first of them stores
    /// (`%p_red`).
    fn emit_lane_bits(&self, body: &mut Vec<Line>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let values = 2 * turn;
        let halvings = values.ilog2().min(5);
        body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
        for bit in 0..5 {
            body.emit(Line::scalar(Alu::AndB32, "%r_x", [vreg_op("%r_lane"), imm((1 << bit) as u64)]));
            body.emit(Line::scalar(Alu::SetpNeU32, &format!("%p_b{bit}"), [vreg_op("%r_x"), imm(0)]));
        }
        // A lane past its group's first holds its group's sums again (the halvings past them butterflies): the
        // group's first alone stores them (`%p_red`).
        if halvings < 5 {
            body.emit(Line::scalar(Alu::AndB32, "%r_x", [vreg_op("%r_lane"), imm(((1u32 << (5 - halvings)) - 1) as u64)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_red", [vreg_op("%r_x"), imm(0)]));
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_x", [vreg_op("%r_lane"), imm((5 - halvings) as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_x", [vreg_op("%r_x"), imm((values >> halvings) as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_x", [vreg_op("%r_warp"), imm((states * values) as u64), vreg_op("%r_x")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_x", [vreg_op("%r_x"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_red", [vreg_op("%r_x"), vreg_op("%r_smem")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_red", [vreg_op("%r_red"), imm(self.smem.reduced_off as u64)]));
    }

    /// Each token's gradients from its span's last: a walk forward from the entering states leaves each turn's in
    /// the program's checkpoints, then each turn from the last recomputes a state's tokens from its checkpoint and
    /// walks them back (the module's), B's and C's gradients halved over the warp into shared memory, each token's
    /// write's and step's written, and the turn's B and C gradients summed over the warps into the block's partials;
    /// a row of one span's carries out, the entering states' cotangent, and the span's shares of the rates', the
    /// skip's and the bias's gradients. A forked row (`WalkSlots`) walks forward from zero states, taking each
    /// document's up from the table the forward read, and its walk back sums the given and held states' gradients,
    /// zero until a document adds to them.
    pub(super) fn emit_selective_walk_back(&self, body: &mut Vec<Line>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let (cells, carries) = (self.cells("%f_h"), self.cells("%f_q"));
        let (state, carry, rates_bar) = (cells.concat(), carries.concat(), self.state_names("%f_da"));
        self.emit_smem(body);
        self.emit_lane_bits(body);
        self.emit_parameters(body, true);
        for d in rates_bar.iter().map(String::as_str).chain(["%f_dD", "%f_dbias"]) {
            body.emit(Line::scalar(Alu::MovF32, &d, [ins::Operand::Imm(ins::Imm::F32(0))]));
        }
        let shared = self.smem.rates;
        let address = |n: u32| ("%r_da", n * self.layout.threads * 4);
        if shared > 0 {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_da", [vreg_op("%r_tid"), imm(4), vreg_op("%r_smem")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_da"), imm(self.smem.rates_off as u64)]));
            for (n, value) in (0..shared).zip(&rates_bar) {
                body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, address(n), &[value])));
            }
        }
        self.emit_entering(body, &cells, false);
        if let Some(slots) = self.spec.slots() {
            self.emit_slots_zeroed(body, Part::GivenBar, slots.given, &cells, "G");
            self.emit_slots_zeroed(body, Part::HeldBar, slots.held, &cells, "H");
        }
        let later = [8, 4, 2, 1];
        let chunk = self.chunk();
        self.replay(body, &cells, &carries, |body| {
            self.emit_stage_rows(body, &[Part::Inputs]);
            self.emit_tokens(body, true, false, false);
            for (n, h) in (0..states).zip(&state) {
                self.emit_staged(body, 0, n, 0, &self.b_names(0, turn));
                for i in 0..turn {
                    self.emit_taken(body, h, n, i);
                    self.emit_decay(body, "%f_e", n, i);
                    body.emit(Line::scalar(Alu::MulF32, "%f_w", [vreg_op(&format!("%f_u{i}")), vreg_op(&format!("%f_b{i}"))]));
                    body.emit(Line::scalar(Alu::FmaF32, h, [vreg_op("%f_e"), vreg_op(h), vreg_op("%f_w")]));
                }
            }
        }, |body| {
            self.emit_stage_rows(body, &[Part::Inputs, Part::Reads]);
            self.emit_tokens(body, true, false, true);
            for i in 0..turn {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_s1_{i}"), [ins::Operand::Imm(ins::Imm::F32(0))]));
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_s2_{i}"), [ins::Operand::Imm(ins::Imm::F32(0))]));
            }
            for (n, (q, rate_bar)) in (0..states).zip(carry.iter().zip(&rates_bar)) {
                let rate = format!("%f_A0_{n}");
                if n < shared {
                    body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, address(n), &[rate_bar])));
                }
                // Replay supplied this turn's entering cells before the token loads.
                body.emit(Line::scalar(Alu::MovF32, "%f_hr", [vreg_op(&state[n as usize])]));
                for first in (0..turn).step_by(chunk as usize) {
                    self.emit_staged(body, 0, n, first, &self.b_names(first, chunk));
                    for i in first..first + chunk {
                        self.emit_taken(body, "%f_hr", n, i);
                        self.emit_decay(body, &format!("%f_a{i}"), n, i);
                        body.emit(Line::scalar(Alu::MovF32, &format!("%f_hp{i}"), [vreg_op("%f_hr")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_w", [vreg_op(&format!("%f_u{i}")), vreg_op(&format!("%f_b{i}"))]));
                        body.emit(Line::scalar(Alu::FmaF32, "%f_hr", [vreg_op(&format!("%f_a{i}")), vreg_op("%f_hr"), vreg_op("%f_w")]));
                    }
                }
                // Walked back: the state's cotangent, its gradients' terms, and B's and C's halved once.
                for first in (0..turn).step_by(chunk as usize).rev() {
                    self.emit_staged(body, 0, n, first, &self.b_names(first, chunk));
                    self.emit_staged(body, 1, n, first, &self.c_names(first, chunk));
                    for i in (first..first + chunk).rev() {
                        let held = self.emit_replayed(body, i);
                        self.emit_left_bar(body, q, n, i);
                        body.emit(Line::scalar(Alu::FmaF32, "%f_qt", [vreg_op(&format!("%f_dy{i}")), vreg_op(&format!("%f_c{i}")), vreg_op(q)]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_ah", [vreg_op(&format!("%f_a{i}")), vreg_op(&format!("%f_hp{i}"))]));
                        body.emit(Line::scalar(Alu::MulF32, &format!("%f_kv{i}"), [vreg_op("%f_qt"), vreg_op(&format!("%f_u{i}"))]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_vc", [vreg_op(&format!("%f_dy{i}")), vreg_op(&held)]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op("%f_qt"), vreg_op("%f_ah")]));
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s1_{i}"), [vreg_op("%f_qt"), vreg_op(&format!("%f_b{i}")), vreg_op(&format!("%f_s1_{i}"))]));
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s2_{i}"), [vreg_op(&rate), vreg_op("%f_dg"), vreg_op(&format!("%f_s2_{i}"))]));
                        body.emit(Line::scalar(Alu::FmaF32, &rate_bar, [vreg_op(&format!("%f_dl{i}")), vreg_op("%f_dg"), vreg_op(&rate_bar)]));
                        body.emit(Line::scalar(Alu::MulF32, q, [vreg_op(&format!("%f_a{i}")), vreg_op("%f_qt")]));
                        self.emit_taken_bar(body, q, n, i);
                        emit_pair_halving(body, &format!("%f_kv{i}"), "%f_vc", 16);
                    }
                }
                if n < shared {
                    body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, address(n), &[rate_bar])));
                }
                let kept = emit_halving(body, &names("%f_kv", turn), &later);
                let elected = ((2 * turn).ilog2() < 5).then_some("%p_red");
                for (j, value) in kept.iter().enumerate() {
                    let offset = (n * 2 * turn + j as u32) * 4;
                    body.emit(Line::predicated(elected, Typed::write(ins::Space::Shared, PtxTy::F32, ("%r_red", offset), &[value])));
                }
            }
            self.emit_token_gradients(body);
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            self.emit_partials(body);
        });
        if self.layout.spans == 1 && self.spec.slots().is_none() {
            self.emit_row_ptr(body, Part::Row.register());
            self.emit_cells_run(body, true, &carries, "%p_live");
        }
        if shared > 0 {
            for (n, value) in (0..shared).zip(&rates_bar) {
                body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, address(n), &[value])));
            }
        }
        self.emit_entering_ptr(body, Part::RatesBar.register(), states);
        emit_f32_run(body, true, &rates_bar, "%p_live");
        let mut shares = vec![(Part::SkipBar, "%f_dD")];
        if self.biased() {
            shares.push((Part::BiasBar, "%f_dbias"));
        }
        for (part, share) in shares {
            self.emit_entering_ptr(body, part.register(), 1);
            body.emit(Line::guarded("%p_live", false, Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", &[share])));
        }
    }

    /// The state token `i` leaves as the replay formed it (`%f_hp`, `%f_hr`), which C's gradient reads: the next
    /// token's entering one, or the turn's last; where the next token takes another document's states up from the
    /// table (`%p_lt`), its own formed again, `a_i h_{i-1} + delta_i x_i B_i`, as the replay rounded it.
    fn emit_replayed(&self, body: &mut Vec<Line>, i: u32) -> String {
        if i + 1 == self.layout.turn {
            return "%f_hr".to_string();
        }
        let next = format!("%f_hp{}", i + 1);
        if self.spec.slots().is_none() {
            return next;
        }
        let taken = format!("%p_lt{}", i + 1);
        body.emit(Line::scalar(Alu::MovF32, "%f_hn", [vreg_op(&next)]));
        body.emit(Line::guarded(&taken, false, Typed::Scalar { op: Alu::MulF32, dst: "%f_w".into(), srcs: vec![vreg_op(&format!("%f_u{i}")), vreg_op(&format!("%f_b{i}"))] }));
        body.emit(Line::guarded(&taken, false, Typed::Scalar { op: Alu::FmaF32, dst: "%f_hn".into(), srcs: vec![vreg_op(&format!("%f_a{i}")), vreg_op(&format!("%f_hp{i}")), vreg_op("%f_w")] }));
        "%f_hn".to_string()
    }

    /// Each token's write's gradient `delta_t s1 + D dy_t` in `x`'s dtype and its step's `x_t s1 + s2 ln(2)` (through
    /// the softplus, `sigmoid(dt + bias)`, where biased) in `dt`'s, of its sums over the states `s1 = sum_n q B` and
    /// `s2 = sum_n A log2(e) q a h_{t-1}`; the skip's `dy_t x_t` and, biased, the bias's added to the span's.
    fn emit_token_gradients(&self, body: &mut Vec<Line>) {
        let spec = self.spec;
        let channels = spec.channels;
        for i in 0..self.layout.turn {
            let live = format!("%p_l{i}");
            body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_tk"), imm(i as u64)]));
            emit_token_ptr(body, Part::Writes.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
            emit_lanes_load(body, &["%f_x".to_string()], spec.io_dtype, &live);
            body.emit(Line::scalar(Alu::MulF32, "%f_w", [vreg_op("%f_D"), vreg_op(&format!("%f_dy{i}"))]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_w", [vreg_op(&format!("%f_dl{i}")), vreg_op(&format!("%f_s1_{i}")), vreg_op("%f_w")]));
            emit_token_ptr(body, Part::Tokens.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
            emit_lanes_store(body, &["%f_w".to_string()], spec.io_dtype, &live);
            body.emit(Line::scalar(Alu::MulF32, "%f_z", [vreg_op(&format!("%f_s2_{i}")), ins::Operand::Imm(ins::Imm::F32(LN_2_BITS))]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_z", [vreg_op("%f_x"), vreg_op(&format!("%f_s1_{i}")), vreg_op("%f_z")]));
            if self.biased() {
                emit_token_ptr(body, Part::Gates.register(), "%r_t", channels, "%rd_c", spec.gate_dtype.element_bytes());
                emit_lanes_load(body, &["%f_t0".to_string()], spec.gate_dtype, &live);
                body.emit(Line::scalar(Alu::AddF32, "%f_t0", [vreg_op("%f_t0"), vreg_op("%f_bias")]));
                emit_sigmoid(body, "%f_t0", EX2);
                body.emit(Line::scalar(Alu::MulF32, "%f_z", [vreg_op("%f_z"), vreg_op("%f_t0")]));
                body.emit(Line::guarded(&live, true, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from("%f_z"), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0))] }));
                body.emit(Line::scalar(Alu::AddF32, "%f_dbias", [vreg_op("%f_dbias"), vreg_op("%f_z")]));
            }
            body.emit(Line::scalar(Alu::FmaF32, "%f_dD", [vreg_op(&format!("%f_dy{i}")), vreg_op("%f_x"), vreg_op("%f_dD")]));
            emit_token_ptr(body, Part::GatesBar.register(), "%r_t", channels, "%rd_c", spec.gate_dtype.element_bytes());
            emit_lanes_store(body, &["%f_z".to_string()], spec.gate_dtype, &live);
        }
    }

    /// The turn's B and C gradients summed over the warps' halved shares in order, into the program's partial rows
    /// of turn `%r_k` (`[B spans blocks, turns rows, threads]`): value `o = tid + r threads` of the turn's `turn 2N`,
    /// token `o / 2N`'s `o % 2N`th (B's `N`, then C's), zero past them, so every row is written whole.
    fn emit_partials(&self, body: &mut Vec<Line>) {
        let (states, turn, threads) = (self.states(), self.layout.turn, self.layout.threads);
        let (values, total, rows) = (2 * turn, 2 * turn * states, partial_rows(self.layout, states));
        let red = self.smem.reduced_off;
        for r in 0..rows {
            body.emit(Line::scalar(Alu::AddU32, "%r_o", [vreg_op("%r_tid"), imm((r * threads) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_o", [vreg_op("%r_o"), imm(total as u64)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_i", [vreg_op("%r_o"), imm((2 * states) as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_x", [vreg_op("%r_o"), imm((2 * states) as u64)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_y", [vreg_op("%r_x"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_n", [vreg_op("%r_x"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_y", [vreg_op("%r_y"), imm(turn as u64), vreg_op("%r_i")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_x", [vreg_op("%r_n"), imm(values as u64), vreg_op("%r_y")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_x", [vreg_op("%r_x"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_x", [vreg_op("%r_x"), vreg_op("%r_smem")]));
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0))]));
            for w in 0..threads / 32 {
                body.emit(Line::scalar(Alu::MovF32, "%f_v", [ins::Operand::Imm(ins::Imm::F32(0))]));
                body.emit(Line::guarded("%p_o", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr { base: vreg_op("%r_x"), offset: (red + w * states * values * 4) as i64 } }));
                body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_v")]));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_k", [vreg_op("%r_k"), imm(u64::from(rows) * self.layout.row_bytes())]));
            self.emit_scratch_ptr(body, Scratch::Partials, u64::from(self.layout.turns) * u64::from(rows), r, None);
            body.emit(Line::scalar(Alu::AddU64, "%rd_sp", [vreg_op("%rd_sp"), vreg_op("%rd_k")]));
            emit_scratch_lanes(body, true, "%rd_sp", &["%f_sum".to_string()]);
        }
    }

    /// Each token's B and C gradients of turn `%r_blk` of the program's span: each value of
    /// the turn's partial rows summed over the row's blocks in order, in B's and C's dtype.
    pub(super) fn emit_selective_reduce(&self, body: &mut Vec<Line>) {
        let (states, turn, threads) = (self.states(), self.layout.turn, self.layout.threads);
        let (total, rows) = (2 * turn * states, partial_rows(self.layout, states));
        let row_bytes = self.layout.row_bytes();
        let program_bytes = u64::from(self.layout.turns) * u64::from(rows) * row_bytes;
        for r in 0..rows {
            body.emit(Line::scalar(Alu::AddU32, "%r_o", [vreg_op("%r_tid"), imm((r * threads) as u64)]));
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
            // One block a row reads its one partial straight, no back edge that no launch takes.
            let looped = self.layout.blocks > 1;
            if looped {
                body.emit(Line::Label(format!("L_P{r}")));
            }
            // Block `%r_s`'s program `(b spans + span) blocks + s`, its turn's row `r`.
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), imm(self.layout.spans as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_span")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(self.layout.blocks as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_s")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(program_bytes)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_k", [vreg_op("%r_blk"), imm(u64::from(rows) * row_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_lane")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(u64::from(r) * row_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sp", [vreg_op(&Scratch::Partials.register()), vreg_op("%rd_el")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_sp") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_v")]));
            if looped {
                body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_more", [vreg_op("%r_s"), imm(self.layout.blocks as u64)]));
                body.emit(Line::guarded("%p_more", false, Typed::Bra { target: format!("L_P{r}") }));
            }
            // Its token `t0 + k turn + o / 2N` and its value `o % 2N`, B's or C's.
            body.emit(Line::scalar(Alu::DivU32, "%r_i", [vreg_op("%r_o"), imm((2 * states) as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_x", [vreg_op("%r_o"), imm((2 * states) as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_t", [vreg_op("%r_blk"), imm(turn as u64), vreg_op("%r_t0")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), vreg_op("%r_i")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_o", [vreg_op("%r_o"), imm(total as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_x", [vreg_op("%r_t"), vreg_op("%r_T")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_o", [vreg_op("%p_o"), vreg_op("%p_x")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k", [vreg_op("%r_x"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_n", [vreg_op("%r_x"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op("%r_t")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_row")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(states as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_n")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
            body.emit(Line::scalar(Alu::SelpB64, "%rd_k", [vreg_op(Part::InputsBar.register()), vreg_op(Part::ReadsBar.register()), vreg_op("%p_k")]));
            body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm((self.rows_dtype().element_bytes()) as u64), vreg_op("%rd_k")]));
            emit_lanes_store(body, &["%f_sum".to_string()], self.rows_dtype(), "%p_o");
        }
    }

    /// A selective walk's registers beside the walk's own (`registers`).
    pub(super) fn selective_registers(
        &self,
        pred: &mut Vec<String>,
        u32_: &mut Vec<String>,
        u64_: &mut Vec<String>,
        f32_: &mut Vec<String>,
    ) {
        let turn = self.layout.turn;
        if self.spec.slots().is_some() {
            for prefix in ["%p_lt", "%p_sv"] {
                pred.extend(names(prefix, turn));
            }
            for prefix in ["%rd_fl", "%rd_fg", "%rd_fs"] {
                u64_.extend(names(prefix, turn));
            }
            u32_.extend(["%r_fl", "%r_fs"].map(String::from));
            f32_.push("%f_hn".into());
        }
        for prefix in ["%f_dl", "%f_u", "%f_y", "%f_dy", "%f_s1_", "%f_s2_", "%f_a", "%f_hp", "%f_kv", "%f_b", "%f_c"] {
            f32_.extend(names(prefix, turn));
        }
        for prefix in ["%f_A", "%f_da"] {
            f32_.extend(self.state_names(prefix));
        }
        f32_.extend(
            [
                "%f_D", "%f_bias", "%f_dD", "%f_dbias", "%f_e", "%f_x", "%f_z", "%f_t0", "%f_qt", "%f_ah",
                "%f_vc", "%f_dg", "%f_send", "%f_recv", "%f_sum", "%f_v", "%f_hr",
            ]
            .map(String::from),
        );
        for prefix in ["%p_t", "%p_l", "%p_f"] {
            pred.extend(names(prefix, turn));
        }
        let transfers = (2 * self.states() * turn).div_ceil(self.layout.threads);
        pred.extend(names("%p_s", transfers));
        u32_.extend(names("%r_ss", transfers));
        f32_.extend(names("%f_st", transfers));
        pred.extend(names("%p_b", 5));
        pred.extend(["%p_x", "%p_y", "%p_o", "%p_k", "%p_red"].map(String::from));
        f32_.extend(GATE_LAW_F32.map(String::from));
        u32_.extend(
            ["%r_da", "%r_smem", "%r_lane", "%r_warp", "%r_red", "%r_e", "%r_a", "%r_x", "%r_y", "%r_n", "%r_o", "%r_i"]
                .map(String::from),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::run_channel_walk;
    use super::*;
    use crate::codegen::machine::launch::{bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, s32_bytes};

    fn bf16(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(x))
    }

    fn spec(batch: u32, seq_len: u32, channels: u32, states: u32, has_starts: bool, biased: bool) -> ChannelWalkSpec {
        ChannelWalkSpec {
            target_sm: TargetSm::Sm103a,
            kind: WalkKind::Selective { states, biased, rows_dtype: ReductionIoDType::Bf16, slots: None },
            io_dtype: ReductionIoDType::Bf16,
            gate_dtype: ReductionIoDType::Bf16,
            gate_group: 1,
            batch,
            seq_len,
            channels,
            has_starts,
            uses_pdl: false,
            span_tokens: 0,
        }
    }

    /// A forked scan's table (`WalkSlots`): its tokens' forks pairs `[B, T, 2]`, its given and held slots.
    struct Forks<'a> {
        pairs: &'a [i32],
        given: usize,
        held: usize,
    }

    /// A selective scan's operands, `[B, T, C]`, `[C, N]`, `[B, T, N]`, `[C]` and `[B, C, N]` row-major (a forked
    /// scan's `state` its given states, `[B, given, N, C]`).
    struct Scan<'a> {
        shape: (usize, usize, usize, usize),
        x: &'a [f32],
        dt: &'a [f32],
        rates: &'a [f32],
        b: &'a [f32],
        c: &'a [f32],
        skip: &'a [f32],
        bias: Option<&'a [f32]>,
        state: &'a [f32],
        starts: Option<&'a [i32]>,
        forks: Option<Forks<'a>>,
        dy: &'a [f32],
        dfinal: &'a [f32],
    }

    /// The scan in float64 a token at a time: `[y, final, dx, ddt, dA, dB, dC, dD, dbias, dstate, held, dheld]`,
    /// the parameters' gradients summed over every row and token; a forked scan's `dstate` its given states', and
    /// its held states and their gradients `[B, held, N, C]` (none unforked).
    fn reference(scan: &Scan) -> [Vec<f64>; 12] {
        let (rows, length, channels, states) = scan.shape;
        let softplus = |z: f64| z.max(0.0) + (-z.abs()).exp().ln_1p();
        let n_tok = rows * length * channels;
        let (given, held) = scan.forks.as_ref().map_or((1, 0), |forks| (forks.given, forks.held));
        let (mut y, mut dx, mut ddt) = (vec![0.0; n_tok], vec![0.0; n_tok], vec![0.0; n_tok]);
        let (mut fin, mut dstate) = (vec![0.0; rows * channels * states], vec![0.0; rows * given * channels * states]);
        let (mut held_out, mut dheld_out) = (vec![0.0; rows * held * channels * states], vec![0.0; rows * held * channels * states]);
        let (mut db, mut dc) = (vec![0.0; rows * length * states], vec![0.0; rows * length * states]);
        let (mut da, mut dd, mut dbias) = (vec![0.0; channels * states], vec![0.0; channels], vec![0.0; channels]);
        for b in 0..rows {
            for ch in 0..channels {
                let tok = |t: usize| (b * length + t) * channels + ch;
                let row = |t: usize, n: usize| (b * length + t) * states + n;
                // The channel's state `n` in slot `at` of a row's `rows_of` (`[B, rows_of, N, C]`).
                let slot = |rows_of: usize, at: usize, n: usize| ((b * rows_of + at) * states + n) * channels + ch;
                let pre = |t: usize| f64::from(scan.dt[tok(t)]) + scan.bias.map_or(0.0, |bias| f64::from(bias[ch]));
                let delta = |t: usize| if scan.bias.is_some() { softplus(pre(t)) } else { pre(t) };
                // A forked token's pair: the table slot its document loads (-1 none) and the held slot it stores.
                let pair = |t: usize| scan.forks.as_ref().map_or((-1, 0), |forks| (forks.pairs[(b * length + t) * 2], forks.pairs[(b * length + t) * 2 + 1]));
                let tabled = |load: i32| load >= 1 && load as usize <= given + held;
                let opens = |t: usize| {
                    let load = pair(t).0;
                    scan.starts.is_some_and(|starts| starts[b * length + t] != 0) || (load >= 0 && !tabled(load))
                };
                let decay = |t: usize, n: usize| {
                    if opens(t) { 0.0 } else { (delta(t) * f64::from(scan.rates[ch * states + n])).exp() }
                };
                let mut table = vec![vec![0.0f64; states]; held];
                let mut h: Vec<f64> = if scan.forks.is_some() {
                    vec![0.0; states]
                } else {
                    let at = (b * channels + ch) * states;
                    scan.state[at..at + states].iter().map(|v| f64::from(*v)).collect()
                };
                // Each token's entering states (its document's taken up) and the states it leaves.
                let (mut entering, mut left) = (Vec::with_capacity(length), Vec::with_capacity(length));
                for t in 0..length {
                    let (load, store) = pair(t);
                    if tabled(load) {
                        let at = load as usize - 1;
                        h = if at < given {
                            (0..states).map(|n| f64::from(scan.state[slot(given, at, n)])).collect()
                        } else {
                            table[at - given].clone()
                        };
                    }
                    entering.push(h.clone());
                    let x = f64::from(scan.x[tok(t)]);
                    let mut out = f64::from(scan.skip[ch]) * x;
                    for (n, h) in h.iter_mut().enumerate() {
                        *h = decay(t, n) * *h + delta(t) * x * f64::from(scan.b[row(t, n)]);
                        out += f64::from(scan.c[row(t, n)]) * *h;
                    }
                    y[tok(t)] = out;
                    left.push(h.clone());
                    if store >= 1 && store as usize <= held {
                        table[store as usize - 1] = h.clone();
                    }
                }
                let at = (b * channels + ch) * states;
                fin[at..at + states].copy_from_slice(&h);
                for (s, states_of) in table.iter().enumerate() {
                    for (n, value) in states_of.iter().enumerate() {
                        held_out[slot(held, s, n)] = *value;
                    }
                }
                let mut q: Vec<f64> = scan.dfinal[at..at + states].iter().map(|v| f64::from(*v)).collect();
                let mut dtable = vec![vec![0.0f64; states]; held];
                for t in (0..length).rev() {
                    let (load, store) = pair(t);
                    if store >= 1 && store as usize <= held {
                        for (q, d) in q.iter_mut().zip(&dtable[store as usize - 1]) {
                            *q += d;
                        }
                    }
                    let (x, dy) = (f64::from(scan.x[tok(t)]), f64::from(scan.dy[tok(t)]));
                    let (mut s1, mut s2) = (0.0, 0.0);
                    for (n, q) in q.iter_mut().enumerate() {
                        let (bn, cn, a) = (f64::from(scan.b[row(t, n)]), f64::from(scan.c[row(t, n)]), decay(t, n));
                        let qt = dy * cn + *q;
                        let dg = qt * a * entering[t][n];
                        db[row(t, n)] += qt * delta(t) * x;
                        dc[row(t, n)] += dy * left[t][n];
                        s1 += qt * bn;
                        s2 += f64::from(scan.rates[ch * states + n]) * dg;
                        da[ch * states + n] += delta(t) * dg;
                        *q = a * qt;
                    }
                    dx[tok(t)] = delta(t) * s1 + f64::from(scan.skip[ch]) * dy;
                    let ddelta = x * s1 + s2;
                    let step = if scan.bias.is_some() { ddelta / (1.0 + (-pre(t)).exp()) } else { ddelta };
                    ddt[tok(t)] = step;
                    dbias[ch] += step;
                    dd[ch] += dy * x;
                    if tabled(load) {
                        let at = load as usize - 1;
                        for (n, q) in q.iter_mut().enumerate() {
                            let sum = if at < given { &mut dstate[slot(given, at, n)] } else { &mut dtable[at - given][n] };
                            *sum += *q;
                            *q = 0.0;
                        }
                    }
                }
                if scan.forks.is_none() {
                    dstate[at..at + states].copy_from_slice(&q);
                }
                for (s, sums) in dtable.iter().enumerate() {
                    for (n, sum) in sums.iter().enumerate() {
                        dheld_out[slot(held, s, n)] = *sum;
                    }
                }
            }
        }
        [y, fin, dx, ddt, da, db, dc, dd, dbias, dstate, held_out, dheld_out]
    }

    /// The spans' shares of a `[B, spans, C, cells]` gradient summed into `[C, cells]`.
    fn summed(shares: &[f32], rows: usize, spans: usize, per_row: usize) -> Vec<f32> {
        let mut total = vec![0.0f32; per_row];
        assert_eq!(shares.len(), rows * spans * per_row);
        for (i, share) in shares.iter().enumerate() {
            total[i % per_row] += share;
        }
        total
    }

    #[test]
    fn a_selective_walk_over_spans_documents_and_a_biased_step_is_the_float64_scan() {
        // Mamba's scan in bf16, forward and backward on the PTX machine: over a row of spans with packed documents
        // and a biased step (`softplus(dt + bias)`); a row shorter than a turn of sixteen states; and three warps of
        // five states, whose B and C partial rows end past the turn's values. Each value float64's within fp32's
        // walk of bf16 inputs and its rounding: the bf16 outputs a hundredth of their largest, the fp32 a
        // thousandth; the parameters' gradients the spans' shares summed.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut spanned = 0;
        for (rows, length, channels, states, starts, biased) in
            [(2usize, 40usize, 64usize, 4usize, true, true), (1, 3, 32, 16, false, false), (2, 33, 96, 5, true, false)]
        {
            let walk = spec(rows as u32, length as u32, channels as u32, states as u32, starts, biased);
            let n = rows * length * channels;
            let cells = rows * channels * states;
            let x: Vec<f32> = (0..n).map(|i| bf16((((i * 7 + 3) % 23) as f32 - 11.0) * 0.05)).collect();
            let dt: Vec<f32> = (0..n)
                .map(|i| bf16(if biased { (((i * 5 + 1) % 17) as f32 - 12.0) * 0.25 } else { ((i * 5 + 1) % 13) as f32 * 0.02 + 0.01 }))
                .collect();
            let rates: Vec<f32> = (0..channels * states).map(|i| -1.0 - ((i * 3) % 8) as f32 * 0.5).collect();
            let b: Vec<f32> = (0..rows * length * states).map(|i| bf16((((i * 11 + 2) % 19) as f32 - 9.0) * 0.1)).collect();
            let c: Vec<f32> = (0..rows * length * states).map(|i| bf16((((i * 13 + 7) % 17) as f32 - 8.0) * 0.1)).collect();
            let skip: Vec<f32> = (0..channels).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
            let bias: Vec<f32> = (0..channels).map(|i| ((i % 7) as f32 - 4.0) * 0.4).collect();
            let state: Vec<f32> = (0..cells).map(|i| (((i * 3 + 2) % 11) as f32 - 5.0) * 0.1).collect();
            let docs: Vec<i32> = (0..rows * length).map(|i| i32::from(i % length % 13 == 5)).collect();
            let dy: Vec<f32> = (0..n).map(|i| bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.03)).collect();
            let dfinal: Vec<f32> = (0..cells).map(|i| (((i * 13 + 4) % 19) as f32 - 9.0) * 0.02).collect();
            let scan = Scan {
                shape: (rows, length, channels, states),
                x: &x,
                dt: &dt,
                rates: &rates,
                b: &b,
                c: &c,
                skip: &skip,
                bias: biased.then_some(&bias[..]),
                state: &state,
                starts: starts.then_some(&docs[..]),
                forks: None,
                dy: &dy,
                dfinal: &dfinal,
            };
            let want = reference(&scan);
            let mut head = vec![bf16_bytes(&x), bf16_bytes(&dt), f32_bytes(&rates), bf16_bytes(&b), bf16_bytes(&c), f32_bytes(&skip)];
            let mut tail = Vec::new();
            if biased {
                tail.push(f32_bytes(&bias));
            }
            if starts {
                tail.push(s32_bytes(&docs));
            }
            let spans = derive_walk_layout(&walk, b300, false).unwrap().spans as usize;
            let operands = head.iter().cloned().chain([f32_bytes(&state)]).chain(tail.iter().cloned()).collect();
            let (forward, layout) =
                run_channel_walk(&walk, b300, false, operands, vec![n * 2, cells * 4, rows * spans * channels * states * 4]);
            spanned += usize::from(layout.spans > 1);
            head.push(forward[2].clone());
            let operands = head.into_iter().chain(tail).chain([bf16_bytes(&dy), f32_bytes(&dfinal)]).collect();
            let mut results = vec![
                n * 2,
                n * 2,
                rows * spans * channels * states * 4,
                rows * length * states * 2,
                rows * length * states * 2,
                rows * spans * channels * 4,
                cells * 4,
            ];
            if biased {
                results.push(rows * spans * channels * 4);
            }
            let (backward, back_layout) = run_channel_walk(&walk, b300, true, operands, results);
            assert_eq!((back_layout.spans, back_layout.tokens), (layout.spans, layout.tokens));
            let shared = |bytes: &[u8], per_row: usize| summed(&read_f32s(bytes), rows, spans, per_row);
            let mut got: Vec<(&str, Vec<f32>, f64)> = vec![
                ("y", read_bf16s(&forward[0]), 1e-2),
                ("final", read_f32s(&forward[1]), 1e-3),
                ("dx", read_bf16s(&backward[0]), 1e-2),
                ("ddt", read_bf16s(&backward[1]), 1e-2),
                ("dA", shared(&backward[2], channels * states), 1e-3),
                ("dB", read_bf16s(&backward[3]), 1e-2),
                ("dC", read_bf16s(&backward[4]), 1e-2),
                ("dD", shared(&backward[5], channels), 1e-3),
                ("dbias", if biased { shared(&backward[7], channels) } else { Vec::new() }, 1e-3),
                ("dstate", read_f32s(&backward[6]), 1e-3),
            ];
            if !biased {
                got.retain(|(name, _, _)| *name != "dbias");
            }
            let names = ["y", "final", "dx", "ddt", "dA", "dB", "dC", "dD", "dbias", "dstate"];
            for (name, got, tol) in &got {
                let want = &want[names.iter().position(|known| known == name).unwrap()];
                assert_eq!(got.len(), want.len(), "{name}");
                let scale = want.iter().fold(1.0f64, |most, v| most.max(v.abs()));
                for (i, (g, r)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (f64::from(*g) - r).abs() <= tol * scale,
                        "{rows}x{length}x{channels}x{states}: {name}[{i}] {g} != {r}"
                    );
                }
            }
        }
        assert!(spanned >= 1, "a row walked in spans");
    }

    #[test]
    fn a_forked_selective_walk_is_the_float64_scan_of_its_documents_in_place() {
        // A forked scan in bf16 (`WalkSlots`), forward and backward on the PTX machine, each row one span from zero
        // states over several turns and a tail. The first row's documents enter a given state, the held state an
        // earlier one stores (twice, siblings) and another's; the second's open from zero states, from a given
        // state, from a held one in a one-token document that stores its own, and from a slot past the table
        // (zero states). Then a row shorter than a turn over two blocks of sixteen states, two documents entering
        // one given state and storing none. Each value float64's within fp32's walk of bf16 inputs and its
        // rounding: the bf16 outputs a hundredth of their largest, the fp32 a thousandth; the given and held
        // states' gradients each document's entering states' cotangent summed.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        // (row, token, load, store): -1 and zero elsewhere.
        let first: &[(usize, usize, i32, i32)] = &[
            (0, 0, 1, 0), (0, 9, -1, 1), (0, 10, 3, 0), (0, 20, -1, 2), (0, 21, 3, 0), (0, 30, 4, 0),
            (1, 0, 0, 0), (1, 4, -1, 1), (1, 5, 2, 0), (1, 17, 3, 2), (1, 18, 4, 0), (1, 30, 9, 0),
        ];
        let second: &[(usize, usize, i32, i32)] = &[(0, 0, 1, 0), (0, 3, 1, 0)];
        for (rows, length, channels, states, biased, (given, held), marks) in
            [(2usize, 37usize, 40usize, 4usize, true, (2usize, 2usize), first), (1, 5, 160, 16, false, (1, 0), second)]
        {
            let slots = WalkSlots { given: given as u32, held: held as u32 };
            let mut walk = spec(rows as u32, length as u32, channels as u32, states as u32, false, biased);
            walk.kind = WalkKind::Selective { states: states as u32, biased, rows_dtype: ReductionIoDType::Bf16, slots: Some(slots) };
            let n = rows * length * channels;
            let cells = rows * channels * states;
            let x: Vec<f32> = (0..n).map(|i| bf16((((i * 7 + 3) % 23) as f32 - 11.0) * 0.05)).collect();
            let dt: Vec<f32> = (0..n)
                .map(|i| bf16(if biased { (((i * 5 + 1) % 17) as f32 - 12.0) * 0.25 } else { ((i * 5 + 1) % 13) as f32 * 0.02 + 0.01 }))
                .collect();
            let rates: Vec<f32> = (0..channels * states).map(|i| -1.0 - ((i * 3) % 8) as f32 * 0.5).collect();
            let b: Vec<f32> = (0..rows * length * states).map(|i| bf16((((i * 11 + 2) % 19) as f32 - 9.0) * 0.1)).collect();
            let c: Vec<f32> = (0..rows * length * states).map(|i| bf16((((i * 13 + 7) % 17) as f32 - 8.0) * 0.1)).collect();
            let skip: Vec<f32> = (0..channels).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
            let bias: Vec<f32> = (0..channels).map(|i| ((i % 7) as f32 - 4.0) * 0.4).collect();
            let table: Vec<f32> = (0..rows * given * channels * states).map(|i| (((i * 3 + 2) % 11) as f32 - 5.0) * 0.1).collect();
            let mut pairs = vec![0i32; rows * length * 2];
            for pair in pairs.chunks_mut(2) {
                pair[0] = -1;
            }
            for &(row, token, load, store) in marks {
                pairs[(row * length + token) * 2] = load;
                pairs[(row * length + token) * 2 + 1] = store;
            }
            let dy: Vec<f32> = (0..n).map(|i| bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.03)).collect();
            let dfinal: Vec<f32> = (0..cells).map(|i| (((i * 13 + 4) % 19) as f32 - 9.0) * 0.02).collect();
            let scan = Scan {
                shape: (rows, length, channels, states),
                x: &x,
                dt: &dt,
                rates: &rates,
                b: &b,
                c: &c,
                skip: &skip,
                bias: biased.then_some(&bias[..]),
                state: &table,
                starts: None,
                forks: Some(Forks { pairs: &pairs, given, held }),
                dy: &dy,
                dfinal: &dfinal,
            };
            let want = reference(&scan);
            let head = vec![bf16_bytes(&x), bf16_bytes(&dt), f32_bytes(&rates), bf16_bytes(&b), bf16_bytes(&c), f32_bytes(&skip), f32_bytes(&table)];
            let tail: Vec<Vec<u8>> = biased.then(|| f32_bytes(&bias)).into_iter().chain([s32_bytes(&pairs)]).collect();
            let held_bytes = rows * held * channels * states * 4;
            let mut results = vec![n * 2, cells * 4];
            if held > 0 {
                results.push(held_bytes);
            }
            let operands = head.iter().cloned().chain(tail.iter().cloned()).collect();
            let (forward, layout) = run_channel_walk(&walk, b300, false, operands, results);
            assert_eq!(layout.spans, 1, "a forked row walks in one span");
            assert!(layout.turns > 1 || length < layout.turn as usize, "{layout:?}");
            let mut operands = head;
            operands.extend(forward.get(2).cloned());
            let operands = operands.into_iter().chain(tail).chain([bf16_bytes(&dy), f32_bytes(&dfinal)]).collect();
            let mut results = vec![
                n * 2,
                n * 2,
                rows * channels * states * 4,
                rows * length * states * 2,
                rows * length * states * 2,
                rows * channels * 4,
                rows * given * channels * states * 4,
            ];
            if biased {
                results.push(rows * channels * 4);
            }
            if held > 0 {
                results.push(held_bytes);
            }
            let (backward, _) = run_channel_walk(&walk, b300, true, operands, results);
            let shared = |bytes: &[u8], per_row: usize| summed(&read_f32s(bytes), rows, 1, per_row);
            let mut got: Vec<(&str, Vec<f32>, f64)> = vec![
                ("y", read_bf16s(&forward[0]), 1e-2),
                ("final", read_f32s(&forward[1]), 1e-3),
                ("dx", read_bf16s(&backward[0]), 1e-2),
                ("ddt", read_bf16s(&backward[1]), 1e-2),
                ("dA", shared(&backward[2], channels * states), 1e-3),
                ("dB", read_bf16s(&backward[3]), 1e-2),
                ("dC", read_bf16s(&backward[4]), 1e-2),
                ("dD", shared(&backward[5], channels), 1e-3),
                ("dstate", read_f32s(&backward[6]), 1e-3),
            ];
            if biased {
                got.push(("dbias", shared(&backward[7], channels), 1e-3));
            }
            if held > 0 {
                got.push(("held", read_f32s(&forward[2]), 1e-3));
                got.push(("dheld", read_f32s(backward.last().unwrap()), 1e-3));
            }
            let names = ["y", "final", "dx", "ddt", "dA", "dB", "dC", "dD", "dbias", "dstate", "held", "dheld"];
            for (name, got, tol) in &got {
                let want = &want[names.iter().position(|known| known == name).unwrap()];
                assert_eq!(got.len(), want.len(), "{name}");
                let scale = want.iter().fold(1.0f64, |most, v| most.max(v.abs()));
                assert!(want.iter().any(|v| *v != 0.0), "{name} is all zero");
                for (i, (g, r)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (f64::from(*g) - r).abs() <= tol * scale,
                        "forked {rows}x{length}x{channels}x{states}: {name}[{i}] {g} != {r}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_forked_reverse_launch_addresses_all_the_turns_of_a_long_row() {
        // At two tokens per reverse turn this row needs 65536 reductions.
        let mut scan = spec(2, 131_072, 256, 16, false, true);
        scan.kind = WalkKind::Selective {
            states: 16,
            biased: true,
            rows_dtype: ReductionIoDType::Bf16,
            slots: Some(WalkSlots { given: 2, held: 1 }),
        };
        let facts = NvidiaTargetFacts::for_sm(scan.target_sm).unwrap();
        let walk = plan_channel_walk_with_facts(scan, facts, true).unwrap();
        let reduction = walk.launches.iter().find(|launch| launch.stage == WalkStage::Reduce).unwrap();
        let [x, y, z] = reduction.kernel.formal_abi.grid_rules.map(|axis| match axis {
            GridDimRule::Fixed(size) => size,
            other => panic!("a walk lays a fixed grid: {other:?}"),
        });
        assert!(x <= CUDA_MAX_GRID_X && y <= CUDA_MAX_GRID_YZ && z <= CUDA_MAX_GRID_YZ);
        assert_eq!(u64::from(x) * u64::from(y) * u64::from(z), u64::from(scan.batch) * u64::from(walk.layout.turns));
    }

    #[test]
    fn a_selective_walk_at_a_training_shape_certifies_on_its_whole_grid() {
        // Mamba-1 2.8B's scan (5120 channels, 16 states) over eight 2048-token rows, its biased step and packed
        // documents, over one 4096-token row, which walks in spans, and over one forked 4096-token row of a
        // decision tree's documents (a given state and 64 held), one span: forward and backward, each launch's
        // scratch proven on its grid whole (`machine::affine`), each on a thread of its own.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut forked = spec(1, 4096, 5120, 16, false, true);
        let slots = Some(WalkSlots { given: 1, held: 64 });
        forked.kind = WalkKind::Selective { states: 16, biased: true, rows_dtype: ReductionIoDType::Bf16, slots };
        let walks = [spec(8, 2048, 5120, 16, true, true), spec(1, 4096, 5120, 16, true, true), forked];
        let spanned: Vec<bool> = walks.iter().map(|walk| derive_walk_layout(walk, b300, false).unwrap().spans > 1).collect();
        assert_eq!(spanned, [false, true, false], "the batch fills the part in one span, the one row in several");
        std::thread::scope(|scope| {
            for backward in [false, true] {
                for (walk, spanned) in walks.into_iter().zip(spanned.iter().copied()) {
                    scope.spawn(move || {
                        let emitted = emit_channel_walk_with_facts(walk, b300, backward).unwrap();
                        let mut stages = if spanned {
                            vec![WalkStage::Summary, WalkStage::Join, WalkStage::Walk]
                        } else {
                            vec![WalkStage::Walk]
                        };
                        if backward {
                            stages.push(WalkStage::Reduce);
                        }
                        let got: Vec<WalkStage> = emitted.launches.iter().map(|launch| launch.stage).collect();
                        assert_eq!(got, stages, "{:?}", emitted.layout);
                    });
                }
            }
        });
    }
}
