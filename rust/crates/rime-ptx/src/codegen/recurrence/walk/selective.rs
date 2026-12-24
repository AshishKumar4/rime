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

use super::*;
use crate::codegen::recurrence::lanes::emit_mask_ptr;

/// A selective walk's values a token of its turn, a thread's registers at its walk back's peak: its step, its write
/// `delta x`, its output's cotangent, the two sums its gradients gather, and a state's decay, entering state and
/// halved B and C gradient.
const TURN_VALUES: u32 = 8;

/// A thread's registers beside its turn's (`TURN_VALUES`): its rates, its states' carries and its rates' gradient a
/// state each, its skip, its bias and their gradients, and the walk's scalars.
fn held(states: u32) -> u32 {
    3 * states + 4 + WALK_SCALARS
}

/// The turn of a selective walk of `states` states, both directions': the most tokens, a power of two, whose values
/// (`TURN_VALUES`) a thread's registers hold beside its own (`held`).
pub(super) fn turn(states: u32, facts: NvidiaTargetFacts) -> u32 {
    let room = facts.thread_registers.saturating_sub(held(states)) / TURN_VALUES;
    if room >= 2 { 1 << room.ilog2() } else { 1 }
}

/// A thread's registers at a selective walk's peak, which its residency reads.
pub(super) fn registers(states: u32, turn: u32) -> u32 {
    TURN_VALUES * turn + held(states)
}

/// The partial rows a backward program writes a turn: its tokens' B and C gradients, `turn 2N` values, a thread's
/// each.
pub(super) fn partial_rows(layout: &WalkLayout, states: u32) -> u32 {
    (layout.turn * 2 * states).div_ceil(layout.threads)
}

/// A turn's staged rows' bytes, `[rows, N, turn]` fp32.
fn staged_bytes(layout: &WalkLayout, states: u32, rows: u32) -> u32 {
    rows * states * layout.turn * 4
}

/// The shared memory a selective launch takes: a turn's staged rows (B the forward's summary's, C the backward's,
/// both the walks'), and the backward walk's warps' halved B and C gradients after them, `[warps, N, 2 turn]` fp32.
pub(super) fn smem_bytes(layout: &WalkLayout, states: u32, backward: bool, stage: WalkStage) -> u32 {
    match (stage, backward) {
        (WalkStage::Summary, _) => staged_bytes(layout, states, 1),
        (WalkStage::Walk, false) => staged_bytes(layout, states, 2),
        (WalkStage::Walk, true) => staged_bytes(layout, states, 2) + layout.threads / 32 * states * 2 * layout.turn * 4,
        (WalkStage::Join | WalkStage::Reduce, _) => 0,
    }
}

/// `-log2(e)`, a logistic's `exp(-z) = 2^(-z log2 e)`.
const NEG_LOG2_E_BITS: u32 = 0xbfb8_aa3b;
/// `ln(2)`, a `lg2`'s natural logarithm and the rates' `A = A log2(e) ln(2)`.
const LN_2_BITS: u32 = 0x3f31_7218;
const ONE: &str = "0f3f800000";
const ZERO: &str = "0f00000000";

fn names(prefix: &str, count: u32) -> Vec<String> {
    (0..count).map(|i| format!("{prefix}{i}")).collect()
}

/// A shuffle of `src` to the lane `offset` across into `dst`, through the transfers' words.
fn emit_exchange(body: &mut Vec<String>, src: &str, dst: &str, offset: u32) {
    body.push(format!("mov.b32 %b_shfl_in, {src};"));
    body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {offset}, 31, 0xffffffff;"));
    body.push(format!("mov.b32 {dst}, %b_shfl_out;"));
}

/// One halving of a pair of values across lanes `offset` apart: a lane whose bit `offset` is set keeps the upper
/// (`high`), its partner the lower (`low`), each the pair's sum over the two, into `low`'s register.
fn emit_pair_halving(body: &mut Vec<String>, low: &str, high: &str, offset: u32) {
    let bit = format!("%p_b{}", offset.trailing_zeros());
    body.push(format!("selp.f32 %f_send, {low}, {high}, {bit};"));
    body.push(format!("selp.f32 {low}, {high}, {low}, {bit};"));
    emit_exchange(body, "%f_send", "%f_recv", offset);
    body.push(format!("add.f32 {low}, {low}, %f_recv;"));
}

/// `values` (a power of two of them, a lane's each) summed over the warp by halving at each of `offsets` in turn:
/// each halving keeps half of a lane's values, each the sum over the lanes it has met, and once one is left each
/// further offset adds its partner's. The registers left, a lane's share: values `base..` (`emit_lane_bits`).
fn emit_halving(body: &mut Vec<String>, values: &[String], offsets: &[u32]) -> Vec<String> {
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
            body.push(format!("add.f32 {0}, {0}, %f_recv;", held[0]));
        }
    }
    held
}

/// `dst = softplus(src)`, `src` kept: `max(src, 0) + log1p(e)` of `e = exp(-|src|)` in `(0, 1]`, the `log1p` as `ln(1 +
/// e) e / ((1 + e) - 1)`, which undoes the rounding of `1 + e`, or `e` where it rounds to one.
fn emit_softplus(body: &mut Vec<String>, src: &str, dst: &str) {
    body.push(format!("abs.f32 %f_t0, {src};"));
    body.push(format!("mul.f32 %f_t0, %f_t0, 0f{NEG_LOG2_E_BITS:08x};"));
    body.push("ex2.approx.ftz.f32 %f_t0, %f_t0;".into());
    body.push(format!("add.f32 %f_t1, %f_t0, {ONE};"));
    body.push("lg2.approx.ftz.f32 %f_t2, %f_t1;".into());
    body.push(format!("mul.f32 %f_t2, %f_t2, 0f{LN_2_BITS:08x};"));
    body.push(format!("sub.f32 %f_t3, %f_t1, {ONE};"));
    body.push("div.approx.f32 %f_t3, %f_t0, %f_t3;".into());
    body.push("mul.f32 %f_t2, %f_t2, %f_t3;".into());
    body.push(format!("setp.eq.f32 %p_w, %f_t1, {ONE};"));
    body.push("selp.f32 %f_t2, %f_t0, %f_t2, %p_w;".into());
    body.push(format!("max.f32 %f_t0, {src}, {ZERO};"));
    body.push(format!("add.f32 {dst}, %f_t0, %f_t2;"));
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
            WalkKind::Diagonal => self.spec.io_dtype,
        }
    }

    /// A selective walk's per-state registers under `prefix`, its channel's (`cells`).
    fn state_names(&self, prefix: &str) -> Vec<String> {
        self.cells(prefix).concat()
    }

    /// `%r_smem`: the launch's shared memory.
    fn emit_smem(&self, body: &mut Vec<String>) {
        body.push(format!("mov.u64 %rd_el, {SMEM_SYMBOL};"));
        body.push("cvt.u32.u64 %r_smem, %rd_el;".into());
    }

    /// The thread's channel's rates into `%f_A`, times `log2(e)` (its decays' `ex2` reads them so); where `skip`,
    /// its skip `%f_D`; and its step's bias `%f_bias` where the step is biased.
    fn emit_parameters(&self, body: &mut Vec<String>, skip: bool) {
        let rates = self.state_names("%f_A");
        body.push(format!("mad.lo.u64 %rd_ptr, %rd_c, {}, {};", 4 * self.states(), Part::Rates.register()));
        emit_f32_run(body, false, &rates, "%p_live");
        for rate in &rates {
            body.push(format!("mul.f32 {rate}, {rate}, 0f{LOG2_E_BITS:08x};"));
        }
        let channel = |body: &mut Vec<String>, part: Part, dst: &str| {
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_c, 4, {};", part.register()));
            body.push(format!("mov.f32 {dst}, {ZERO};"));
            body.push(format!("@%p_live ld.global.f32 {dst}, [%rd_ptr];"));
        };
        if skip {
            channel(body, Part::Skip, "%f_D");
        }
        if self.biased() {
            channel(body, Part::Bias, "%f_bias");
        }
    }

    /// The turn's tokens from `%r_tk`: `%p_t{i}` whether token `i` lies in the row, `%p_l{i}` and the channel live,
    /// `%p_f{i}` whether it opens a document (where the walk has them); its step `%f_dl{i}`, zero past the row (its
    /// decay one, its write zero); where `writes`, its write `%f_u{i} = delta x` and, `skipped`, its output's skip
    /// `%f_y{i} = D x`; where `pulled`, its output's cotangent `%f_dy{i}`.
    fn emit_tokens(&self, body: &mut Vec<String>, writes: bool, skipped: bool, pulled: bool) {
        let spec = self.spec;
        let channels = spec.channels;
        for i in 0..self.layout.turn {
            let (inside, live, step) = (format!("%p_t{i}"), format!("%p_l{i}"), format!("%f_dl{i}"));
            body.push(format!("add.u32 %r_t, %r_tk, {i};"));
            body.push(format!("setp.lt.u32 {inside}, %r_t, %r_T;"));
            body.push(format!("and.pred {live}, {inside}, %p_live;"));
            emit_token_ptr(body, Part::Gates.register(), "%r_t", channels, "%rd_c", spec.gate_dtype.element_bytes());
            emit_lanes_load(body, std::slice::from_ref(&step), spec.gate_dtype, &live);
            if self.biased() {
                body.push(format!("add.f32 %f_z, {step}, %f_bias;"));
                emit_softplus(body, "%f_z", &step);
            }
            body.push(format!("@!{inside} mov.f32 {step}, {ZERO};"));
            if writes {
                emit_token_ptr(body, Part::Writes.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_load(body, &["%f_x".to_string()], spec.io_dtype, &live);
                body.push(format!("mul.f32 %f_u{i}, {step}, %f_x;"));
                if skipped {
                    body.push(format!("mul.f32 %f_y{i}, %f_D, %f_x;"));
                }
            }
            if pulled {
                emit_token_ptr(body, Part::OutputsBar.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_load(body, &[format!("%f_dy{i}")], spec.io_dtype, &live);
            }
            if spec.has_starts {
                emit_mask_ptr(body, Part::Starts.register(), "%r_t");
                body.push("mov.u32 %r_first, 0;".into());
                body.push(format!("@{inside} ld.global.u32 %r_first, [%rd_ptr];"));
                body.push(format!("setp.ne.u32 %p_f{i}, %r_first, 0;"));
            }
        }
    }

    /// `dst`: token `i`'s decay of state `n`, `exp(delta_t A_n)`, zero where it opens a document.
    fn emit_decay(&self, body: &mut Vec<String>, dst: &str, n: u32, i: u32) {
        body.push(format!("mul.f32 {dst}, %f_dl{i}, %f_A0_{n};"));
        body.push(format!("ex2.approx.ftz.f32 {dst}, {dst};"));
        if self.spec.has_starts {
            body.push(format!("@%p_f{i} mov.f32 {dst}, {ZERO};"));
        }
    }

    /// The turn's rows of `parts` (B, C) from `%r_tk` staged in shared memory, `[parts, N, turn]` fp32, a state's
    /// tokens adjacent, zero past the row: each transfer a thread's element of a part's run of `turn N` adjacent in
    /// memory (`stage_transfers` a thread). Its loads issued first, then its stores behind a barrier the turn
    /// before's readers have passed, and ahead of one its readers wait at.
    fn emit_stage_rows(&self, body: &mut Vec<String>, parts: &[Part]) {
        let (states, turn, threads) = (self.states(), self.layout.turn, self.layout.threads);
        let dtype = self.rows_dtype();
        let run = states * turn;
        let total = run * parts.len() as u32;
        for r in 0..total.div_ceil(threads) {
            body.push(format!("add.u32 %r_e, %r_tid, {};", r * threads));
            body.push(format!("setp.lt.u32 %p_s{r}, %r_e, {total};"));
            body.push(format!("div.u32 %r_a, %r_e, {run};"));
            body.push(format!("rem.u32 %r_x, %r_e, {run};"));
            body.push(format!("div.u32 %r_y, %r_x, {states};"));
            body.push(format!("rem.u32 %r_n, %r_x, {states};"));
            body.push("add.u32 %r_t, %r_tk, %r_y;".into());
            body.push("setp.lt.u32 %p_x, %r_t, %r_T;".into());
            body.push(format!("and.pred %p_x, %p_x, %p_s{r};"));
            // The part's element `(row + tk) N + (t N + n)`.
            body.push("cvt.u64.u32 %rd_el, %r_tk;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {states};"));
            body.push("cvt.u64.u32 %rd_k, %r_x;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            match parts {
                [only] => body.push(format!("mov.u64 %rd_k, {};", only.register())),
                [first, second] => {
                    body.push("setp.ne.u32 %p_y, %r_a, 0;".into());
                    body.push(format!("selp.b64 %rd_k, {}, {}, %p_y;", second.register(), first.register()));
                }
                _ => unreachable!("a selective walk stages B, C or both"),
            }
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {}, %rd_k;", dtype.element_bytes()));
            emit_lanes_load(body, &[format!("%f_st{r}")], dtype, "%p_x");
            // Its place `(part N + n) turn + t`.
            body.push(format!("mul.lo.u32 %r_x, %r_n, {turn};"));
            body.push("add.u32 %r_x, %r_x, %r_y;".into());
            body.push(format!("mad.lo.u32 %r_x, %r_a, {run}, %r_x;"));
            body.push("shl.b32 %r_x, %r_x, 2;".into());
            body.push(format!("add.u32 %r_ss{r}, %r_x, %r_smem;"));
        }
        body.push("bar.sync 0;".into());
        for r in 0..total.div_ceil(threads) {
            body.push(format!("@%p_s{r} st.shared.f32 [%r_ss{r}], %f_st{r};"));
        }
        body.push("bar.sync 0;".into());
    }

    /// `dsts`, staged part `part`'s state `n`'s tokens from `first` (`emit_stage_rows`), in the widest transfers
    /// the turn's alignment takes.
    fn emit_staged(&self, body: &mut Vec<String>, part: u32, n: u32, first: u32, dsts: &[String]) {
        let turn = self.layout.turn;
        let base = (part * self.states() * turn + n * turn + first) * 4;
        let width = [4, 2, 1].into_iter().find(|width| turn.is_multiple_of(*width) && dsts.len().is_multiple_of(*width as usize));
        let width = width.unwrap_or(1) as usize;
        for (at, chunk) in dsts.chunks(width).enumerate() {
            let offset = base as usize + at * width * 4;
            match chunk {
                [one] => body.push(format!("ld.shared.f32 {one}, [%r_smem+{offset}];")),
                _ => body.push(format!("ld.shared.v{}.f32 {{{}}}, [%r_smem+{offset}];", chunk.len(), chunk.join(", "))),
            }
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
        self.layout.turn.min(4)
    }

    /// Each span's map to the scratch's maps: each state's decay `prod a_t` (rows `n`) and its last state from zero
    /// (rows `N + n`), its tokens past the row changing neither.
    pub(super) fn emit_selective_summary(&self, body: &mut Vec<String>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let (decay, state) = (self.state_names("%f_m"), self.state_names("%f_h"));
        self.emit_smem(body);
        self.emit_parameters(body, false);
        for (m, h) in decay.iter().zip(&state) {
            body.push(format!("mov.f32 {m}, {ONE};"));
            body.push(format!("mov.f32 {h}, {ZERO};"));
        }
        self.emit_turns(body, "S", |body| {
            self.emit_stage_rows(body, &[Part::Inputs]);
            self.emit_tokens(body, true, false, false);
            for (n, (m, h)) in (0..states).zip(decay.iter().zip(&state)) {
                self.emit_staged(body, 0, n, 0, &self.b_names(0, turn));
                for i in 0..turn {
                    self.emit_decay(body, "%f_e", n, i);
                    body.push(format!("mul.f32 {m}, {m}, %f_e;"));
                    body.push(format!("mul.f32 %f_w, %f_u{i}, %f_b{i};"));
                    body.push(format!("fma.rn.f32 {h}, %f_e, {h}, %f_w;"));
                }
            }
        });
        self.emit_maps(body, &decay, &state);
    }

    /// The backward's map of each span to the scratch's maps: each state's decay `prod a_t` (rows `n`) and its
    /// carry out from zero (rows `N + n`), from its last token `q = dy_t C_{t,n} + c`, `c = a_t q`.
    pub(super) fn emit_selective_carry_summary(&self, body: &mut Vec<String>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let (decay, carry) = (self.state_names("%f_m"), self.state_names("%f_q"));
        self.emit_smem(body);
        self.emit_parameters(body, false);
        for (m, q) in decay.iter().zip(&carry) {
            body.push(format!("mov.f32 {m}, {ONE};"));
            body.push(format!("mov.f32 {q}, {ZERO};"));
        }
        self.emit_turns_back(body, "R", |body| {
            self.emit_stage_rows(body, &[Part::Reads]);
            self.emit_tokens(body, false, false, true);
            for (n, (m, q)) in (0..states).zip(decay.iter().zip(&carry)) {
                self.emit_staged(body, 0, n, 0, &self.c_names(0, turn));
                for i in (0..turn).rev() {
                    body.push(format!("fma.rn.f32 {q}, %f_dy{i}, %f_c{i}, {q};"));
                    self.emit_decay(body, "%f_e", n, i);
                    body.push(format!("mul.f32 {q}, {q}, %f_e;"));
                    body.push(format!("mul.f32 {m}, {m}, %f_e;"));
                }
            }
        });
        self.emit_maps(body, &decay, &carry);
    }

    /// A summary's map to the scratch's maps, rows `n` its decays and `N + n` its states.
    fn emit_maps(&self, body: &mut Vec<String>, decay: &[String], state: &[String]) {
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
    /// states to `entering` (the backward's); a row of one span's last, the final states.
    pub(super) fn emit_selective_walk(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        let (states, turn) = (self.states(), self.layout.turn);
        let cells = self.cells("%f_h");
        let state = cells.concat();
        self.emit_smem(body);
        self.emit_parameters(body, true);
        self.emit_entering(body, &cells, false);
        self.emit_entering_ptr(body, Part::Entering.register(), states);
        self.emit_cells_run(body, true, &cells, "%p_live");
        self.emit_turns(body, "W", |body| {
            self.emit_stage_rows(body, &[Part::Inputs, Part::Reads]);
            self.emit_tokens(body, true, true, false);
            for (n, h) in (0..states).zip(&state) {
                self.emit_staged(body, 0, n, 0, &self.b_names(0, turn));
                self.emit_staged(body, 1, n, 0, &self.c_names(0, turn));
                for i in 0..turn {
                    self.emit_decay(body, "%f_e", n, i);
                    body.push(format!("mul.f32 %f_w, %f_u{i}, %f_b{i};"));
                    body.push(format!("fma.rn.f32 {h}, %f_e, {h}, %f_w;"));
                    body.push(format!("fma.rn.f32 %f_y{i}, %f_c{i}, {h}, %f_y{i};"));
                }
            }
            for i in 0..turn {
                body.push(format!("add.u32 %r_t, %r_tk, {i};"));
                emit_token_ptr(body, Part::Tokens.register(), "%r_t", spec.channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_store(body, &[format!("%f_y{i}")], spec.io_dtype, &format!("%p_l{i}"));
            }
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            self.emit_cells_run(body, true, &cells, "%p_live");
        }
    }

    /// `%rd_sp`: state `n`'s checkpoint of turn `%r_k` (`[B spans blocks, turns N, threads]`, rows `k N + n`).
    fn emit_checkpoint_ptr(&self, body: &mut Vec<String>, n: u32) {
        let states = self.states();
        body.push(format!("mul.wide.u32 %rd_k, %r_k, {};", u64::from(states) * self.layout.row_bytes()));
        self.emit_scratch_ptr(body, Scratch::Checkpoints, self.layout.turns * states, n, None);
        body.push("add.u64 %rd_sp, %rd_sp, %rd_k;".into());
    }

    /// The lane's bits `%p_b0..%p_b4`, and `%r_red`: its share of its warp's halved B and C gradients in shared
    /// memory, `[warps, N, 2 turn]` after the staged rows: a lane's `2 turn / 2^S` values from `base = (lane >>
    /// (5 - S)) 2 turn / 2^S`, the halvings `S = min(5, log2(2 turn))` leaving a lane the values whose index's top
    /// bits are its own top `S`, which the lanes sharing those bits all hold and the first of them stores
    /// (`%p_red`).
    fn emit_lane_bits(&self, body: &mut Vec<String>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let values = 2 * turn;
        let halvings = values.ilog2().min(5);
        body.push("and.b32 %r_lane, %r_tid, 31;".into());
        body.push("shr.u32 %r_warp, %r_tid, 5;".into());
        for bit in 0..5 {
            body.push(format!("and.b32 %r_x, %r_lane, {};", 1 << bit));
            body.push(format!("setp.ne.u32 %p_b{bit}, %r_x, 0;"));
        }
        // A lane past its group's first holds its group's sums again (the halvings past them butterflies): the
        // group's first alone stores them (`%p_red`).
        if halvings < 5 {
            body.push(format!("and.b32 %r_x, %r_lane, {};", (1u32 << (5 - halvings)) - 1));
            body.push("setp.eq.u32 %p_red, %r_x, 0;".into());
        }
        body.push(format!("shr.u32 %r_x, %r_lane, {};", 5 - halvings));
        body.push(format!("mul.lo.u32 %r_x, %r_x, {};", values >> halvings));
        body.push(format!("mad.lo.u32 %r_x, %r_warp, {}, %r_x;", states * values));
        body.push("shl.b32 %r_x, %r_x, 2;".into());
        body.push("add.u32 %r_red, %r_x, %r_smem;".into());
        body.push(format!("add.u32 %r_red, %r_red, {};", staged_bytes(self.layout, states, 2)));
    }

    /// Each token's gradients from its span's last: a walk forward from the entering states leaves each turn's in
    /// the program's checkpoints, then each turn from the last recomputes a state's tokens from its checkpoint and
    /// walks them back (the module's), B's and C's gradients halved over the warp into shared memory, each token's
    /// write's and step's written, and the turn's B and C gradients summed over the warps into the block's partials;
    /// a row of one span's carries out, the entering states' cotangent, and the span's shares of the rates', the
    /// skip's and the bias's gradients.
    pub(super) fn emit_selective_walk_back(&self, body: &mut Vec<String>) {
        let (states, turn) = (self.states(), self.layout.turn);
        let (cells, carries) = (self.cells("%f_h"), self.cells("%f_q"));
        let (state, carry, rates_bar) = (cells.concat(), carries.concat(), self.state_names("%f_da"));
        self.emit_smem(body);
        self.emit_lane_bits(body);
        self.emit_parameters(body, true);
        for d in rates_bar.iter().map(String::as_str).chain(["%f_dD", "%f_dbias"]) {
            body.push(format!("mov.f32 {d}, {ZERO};"));
        }
        self.emit_entering(body, &cells, false);
        self.emit_turns(body, "F", |body| {
            for (n, h) in (0..states).zip(&state) {
                self.emit_checkpoint_ptr(body, n);
                emit_scratch_lanes(body, true, "%rd_sp", std::slice::from_ref(h));
            }
            self.emit_stage_rows(body, &[Part::Inputs]);
            self.emit_tokens(body, true, false, false);
            for (n, h) in (0..states).zip(&state) {
                self.emit_staged(body, 0, n, 0, &self.b_names(0, turn));
                for i in 0..turn {
                    self.emit_decay(body, "%f_e", n, i);
                    body.push(format!("mul.f32 %f_w, %f_u{i}, %f_b{i};"));
                    body.push(format!("fma.rn.f32 {h}, %f_e, {h}, %f_w;"));
                }
            }
        });
        self.emit_entering(body, &carries, true);
        let later = [8, 4, 2, 1];
        let chunk = self.chunk();
        self.emit_turns_back(body, "B", |body| {
            self.emit_stage_rows(body, &[Part::Inputs, Part::Reads]);
            self.emit_tokens(body, true, false, true);
            for i in 0..turn {
                body.push(format!("mov.f32 %f_s1_{i}, {ZERO};"));
                body.push(format!("mov.f32 %f_s2_{i}, {ZERO};"));
            }
            for (n, (q, rate_bar)) in (0..states).zip(carry.iter().zip(&rates_bar)) {
                let rate = format!("%f_A0_{n}");
                // The turn's states recomputed from its checkpoint: each token's decay and entering state.
                self.emit_checkpoint_ptr(body, n);
                emit_scratch_lanes(body, false, "%rd_sp", &["%f_hr".to_string()]);
                for first in (0..turn).step_by(chunk as usize) {
                    self.emit_staged(body, 0, n, first, &self.b_names(first, chunk));
                    for i in first..first + chunk {
                        self.emit_decay(body, &format!("%f_a{i}"), n, i);
                        body.push(format!("mov.f32 %f_hp{i}, %f_hr;"));
                        body.push(format!("mul.f32 %f_w, %f_u{i}, %f_b{i};"));
                        body.push(format!("fma.rn.f32 %f_hr, %f_a{i}, %f_hr, %f_w;"));
                    }
                }
                // Walked back: the state's cotangent, its gradients' terms, and B's and C's halved once.
                for first in (0..turn).step_by(chunk as usize).rev() {
                    self.emit_staged(body, 0, n, first, &self.b_names(first, chunk));
                    self.emit_staged(body, 1, n, first, &self.c_names(first, chunk));
                    for i in (first..first + chunk).rev() {
                        body.push(format!("fma.rn.f32 %f_qt, %f_dy{i}, %f_c{i}, {q};"));
                        body.push(format!("mul.f32 %f_ah, %f_a{i}, %f_hp{i};"));
                        body.push(format!("fma.rn.f32 %f_ht, %f_u{i}, %f_b{i}, %f_ah;"));
                        body.push(format!("mul.f32 %f_kv{i}, %f_qt, %f_u{i};"));
                        body.push(format!("mul.f32 %f_vc, %f_dy{i}, %f_ht;"));
                        body.push("mul.f32 %f_dg, %f_qt, %f_ah;".into());
                        body.push(format!("fma.rn.f32 %f_s1_{i}, %f_qt, %f_b{i}, %f_s1_{i};"));
                        body.push(format!("fma.rn.f32 %f_s2_{i}, {rate}, %f_dg, %f_s2_{i};"));
                        body.push(format!("fma.rn.f32 {rate_bar}, %f_dl{i}, %f_dg, {rate_bar};"));
                        body.push(format!("mul.f32 {q}, %f_a{i}, %f_qt;"));
                        emit_pair_halving(body, &format!("%f_kv{i}"), "%f_vc", 16);
                    }
                }
                let kept = emit_halving(body, &names("%f_kv", turn), &later);
                let elected = if (2 * turn).ilog2() < 5 { "@%p_red " } else { "" };
                for (j, value) in kept.iter().enumerate() {
                    let offset = (n * 2 * turn + j as u32) * 4;
                    body.push(format!("{elected}st.shared.f32 [%r_red+{offset}], {value};"));
                }
            }
            self.emit_token_gradients(body);
            body.push("bar.sync 0;".into());
            self.emit_partials(body);
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            self.emit_cells_run(body, true, &carries, "%p_live");
        }
        self.emit_entering_ptr(body, Part::RatesBar.register(), states);
        emit_f32_run(body, true, &rates_bar, "%p_live");
        let mut shares = vec![(Part::SkipBar, "%f_dD")];
        if self.biased() {
            shares.push((Part::BiasBar, "%f_dbias"));
        }
        for (part, share) in shares {
            self.emit_entering_ptr(body, part.register(), 1);
            body.push(format!("@%p_live st.global.f32 [%rd_ptr], {share};"));
        }
    }

    /// Each token's write's gradient `delta_t s1 + D dy_t` in `x`'s dtype and its step's `x_t s1 + s2 ln(2)` (through
    /// the softplus, `sigmoid(dt + bias)`, where biased) in `dt`'s, of its sums over the states `s1 = sum_n q B` and
    /// `s2 = sum_n A log2(e) q a h_{t-1}`; the skip's `dy_t x_t` and, biased, the bias's added to the span's.
    fn emit_token_gradients(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        let channels = spec.channels;
        for i in 0..self.layout.turn {
            let live = format!("%p_l{i}");
            body.push(format!("add.u32 %r_t, %r_tk, {i};"));
            emit_token_ptr(body, Part::Writes.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
            emit_lanes_load(body, &["%f_x".to_string()], spec.io_dtype, &live);
            body.push(format!("mul.f32 %f_w, %f_D, %f_dy{i};"));
            body.push(format!("fma.rn.f32 %f_w, %f_dl{i}, %f_s1_{i}, %f_w;"));
            emit_token_ptr(body, Part::Tokens.register(), "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
            emit_lanes_store(body, &["%f_w".to_string()], spec.io_dtype, &live);
            body.push(format!("mul.f32 %f_z, %f_s2_{i}, 0f{LN_2_BITS:08x};"));
            body.push(format!("fma.rn.f32 %f_z, %f_x, %f_s1_{i}, %f_z;"));
            if self.biased() {
                emit_token_ptr(body, Part::Gates.register(), "%r_t", channels, "%rd_c", spec.gate_dtype.element_bytes());
                emit_lanes_load(body, &["%f_t0".to_string()], spec.gate_dtype, &live);
                body.push("add.f32 %f_t0, %f_t0, %f_bias;".into());
                body.push(format!("mul.f32 %f_t0, %f_t0, 0f{NEG_LOG2_E_BITS:08x};"));
                body.push("ex2.approx.ftz.f32 %f_t0, %f_t0;".into());
                body.push(format!("add.f32 %f_t0, %f_t0, {ONE};"));
                body.push("rcp.approx.ftz.f32 %f_t0, %f_t0;".into());
                body.push("mul.f32 %f_z, %f_z, %f_t0;".into());
                body.push(format!("@!{live} mov.f32 %f_z, {ZERO};"));
                body.push("add.f32 %f_dbias, %f_dbias, %f_z;".into());
            }
            body.push(format!("fma.rn.f32 %f_dD, %f_dy{i}, %f_x, %f_dD;"));
            emit_token_ptr(body, Part::GatesBar.register(), "%r_t", channels, "%rd_c", spec.gate_dtype.element_bytes());
            emit_lanes_store(body, &["%f_z".to_string()], spec.gate_dtype, &live);
        }
    }

    /// The turn's B and C gradients summed over the warps' halved shares in order, into the program's partial rows
    /// of turn `%r_k` (`[B spans blocks, turns rows, threads]`): value `o = tid + r threads` of the turn's `turn 2N`,
    /// token `o / 2N`'s `o % 2N`th (B's `N`, then C's), zero past them, so every row is written whole.
    fn emit_partials(&self, body: &mut Vec<String>) {
        let (states, turn, threads) = (self.states(), self.layout.turn, self.layout.threads);
        let (values, total, rows) = (2 * turn, 2 * turn * states, partial_rows(self.layout, states));
        let red = staged_bytes(self.layout, states, 2);
        for r in 0..rows {
            body.push(format!("add.u32 %r_o, %r_tid, {};", r * threads));
            body.push(format!("setp.lt.u32 %p_o, %r_o, {total};"));
            body.push(format!("div.u32 %r_i, %r_o, {};", 2 * states));
            body.push(format!("rem.u32 %r_x, %r_o, {};", 2 * states));
            body.push(format!("div.u32 %r_y, %r_x, {states};"));
            body.push(format!("rem.u32 %r_n, %r_x, {states};"));
            body.push(format!("mad.lo.u32 %r_y, %r_y, {turn}, %r_i;"));
            body.push(format!("mad.lo.u32 %r_x, %r_n, {values}, %r_y;"));
            body.push("shl.b32 %r_x, %r_x, 2;".into());
            body.push("add.u32 %r_x, %r_x, %r_smem;".into());
            body.push(format!("mov.f32 %f_sum, {ZERO};"));
            for w in 0..threads / 32 {
                body.push(format!("mov.f32 %f_v, {ZERO};"));
                body.push(format!("@%p_o ld.shared.f32 %f_v, [%r_x+{}];", red + w * states * values * 4));
                body.push("add.f32 %f_sum, %f_sum, %f_v;".into());
            }
            body.push(format!("mul.wide.u32 %rd_k, %r_k, {};", u64::from(rows) * self.layout.row_bytes()));
            self.emit_scratch_ptr(body, Scratch::Partials, self.layout.turns * rows, r, None);
            body.push("add.u64 %rd_sp, %rd_sp, %rd_k;".into());
            emit_scratch_lanes(body, true, "%rd_sp", &["%f_sum".to_string()]);
        }
    }

    /// Each token's B and C gradients of turn `%r_blk` (the grid's third axis) of the program's span: each value of
    /// the turn's partial rows summed over the row's blocks in order, in B's and C's dtype.
    pub(super) fn emit_selective_reduce(&self, body: &mut Vec<String>) {
        let (states, turn, threads) = (self.states(), self.layout.turn, self.layout.threads);
        let (total, rows) = (2 * turn * states, partial_rows(self.layout, states));
        let row_bytes = self.layout.row_bytes();
        let program_bytes = u64::from(self.layout.turns * rows) * row_bytes;
        for r in 0..rows {
            body.push(format!("add.u32 %r_o, %r_tid, {};", r * threads));
            body.push(format!("mov.f32 %f_sum, {ZERO};"));
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_P{r}:"));
            // Block `%r_s`'s program `(b spans + span) blocks + s`, its turn's row `r`.
            body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", self.layout.spans));
            body.push("cvt.u64.u32 %rd_k, %r_span;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", self.layout.blocks));
            body.push("cvt.u64.u32 %rd_k, %r_s;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {program_bytes};"));
            body.push(format!("mul.wide.u32 %rd_k, %r_blk, {};", u64::from(rows) * row_bytes));
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_lane;".into());
            body.push(format!("add.u64 %rd_el, %rd_el, {};", u64::from(r) * row_bytes));
            body.push(format!("add.u64 %rd_sp, {}, %rd_el;", Scratch::Partials.register()));
            body.push("ld.global.f32 %f_v, [%rd_sp];".into());
            body.push("add.f32 %f_sum, %f_sum, %f_v;".into());
            body.push("add.u32 %r_s, %r_s, 1;".into());
            body.push(format!("setp.lt.u32 %p_more, %r_s, {};", self.layout.blocks));
            body.push(format!("@%p_more bra L_P{r};"));
            // Its token `t0 + k turn + o / 2N` and its value `o % 2N`, B's or C's.
            body.push(format!("div.u32 %r_i, %r_o, {};", 2 * states));
            body.push(format!("rem.u32 %r_x, %r_o, {};", 2 * states));
            body.push(format!("mad.lo.u32 %r_t, %r_blk, {turn}, %r_t0;"));
            body.push("add.u32 %r_t, %r_t, %r_i;".into());
            body.push(format!("setp.lt.u32 %p_o, %r_o, {total};"));
            body.push("setp.lt.u32 %p_x, %r_t, %r_T;".into());
            body.push("and.pred %p_o, %p_o, %p_x;".into());
            body.push(format!("setp.lt.u32 %p_k, %r_x, {states};"));
            body.push(format!("rem.u32 %r_n, %r_x, {states};"));
            body.push("cvt.u64.u32 %rd_el, %r_t;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {states};"));
            body.push("cvt.u64.u32 %rd_k, %r_n;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push(format!(
                "selp.b64 %rd_k, {}, {}, %p_k;",
                Part::InputsBar.register(),
                Part::ReadsBar.register()
            ));
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {}, %rd_k;", self.rows_dtype().element_bytes()));
            emit_lanes_store(body, &["%f_sum".to_string()], self.rows_dtype(), "%p_o");
        }
    }

    /// A selective walk's registers beside the walk's own (`registers`).
    pub(super) fn selective_registers(&self, pred: &mut Vec<String>, u32_: &mut Vec<String>, f32_: &mut Vec<String>) {
        let turn = self.layout.turn;
        for prefix in ["%f_dl", "%f_u", "%f_y", "%f_dy", "%f_s1_", "%f_s2_", "%f_a", "%f_hp", "%f_kv", "%f_b", "%f_c"] {
            f32_.extend(names(prefix, turn));
        }
        for prefix in ["%f_A", "%f_da"] {
            f32_.extend(self.state_names(prefix));
        }
        f32_.extend(
            [
                "%f_D", "%f_bias", "%f_dD", "%f_dbias", "%f_e", "%f_x", "%f_z", "%f_t0", "%f_t1", "%f_t2", "%f_t3",
                "%f_qt", "%f_ah", "%f_ht", "%f_vc", "%f_dg", "%f_send", "%f_recv", "%f_sum", "%f_v", "%f_hr",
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
        pred.extend(["%p_x", "%p_y", "%p_o", "%p_k", "%p_w", "%p_red"].map(String::from));
        u32_.extend(
            ["%r_smem", "%r_lane", "%r_warp", "%r_red", "%r_e", "%r_a", "%r_x", "%r_y", "%r_n", "%r_o", "%r_i"]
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
            kind: WalkKind::Selective { states, biased, rows_dtype: ReductionIoDType::Bf16 },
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

    /// A selective scan's operands, `[B, T, C]`, `[C, N]`, `[B, T, N]`, `[C]` and `[B, C, N]` row-major.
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
        dy: &'a [f32],
        dfinal: &'a [f32],
    }

    /// The scan in float64 a token at a time: `[y, final, dx, ddt, dA, dB, dC, dD, dbias, dstate]`, the parameters'
    /// gradients summed over every row and token.
    fn reference(scan: &Scan) -> [Vec<f64>; 10] {
        let (rows, length, channels, states) = scan.shape;
        let softplus = |z: f64| z.max(0.0) + (-z.abs()).exp().ln_1p();
        let n_tok = rows * length * channels;
        let (mut y, mut dx, mut ddt) = (vec![0.0; n_tok], vec![0.0; n_tok], vec![0.0; n_tok]);
        let (mut fin, mut dstate) = (vec![0.0; rows * channels * states], vec![0.0; rows * channels * states]);
        let (mut db, mut dc) = (vec![0.0; rows * length * states], vec![0.0; rows * length * states]);
        let (mut da, mut dd, mut dbias) = (vec![0.0; channels * states], vec![0.0; channels], vec![0.0; channels]);
        for b in 0..rows {
            for ch in 0..channels {
                let tok = |t: usize| (b * length + t) * channels + ch;
                let row = |t: usize, n: usize| (b * length + t) * states + n;
                let pre = |t: usize| f64::from(scan.dt[tok(t)]) + scan.bias.map_or(0.0, |bias| f64::from(bias[ch]));
                let delta = |t: usize| if scan.bias.is_some() { softplus(pre(t)) } else { pre(t) };
                let first = |t: usize| scan.starts.is_some_and(|starts| starts[b * length + t] != 0);
                let decay = |t: usize, n: usize| {
                    if first(t) { 0.0 } else { (delta(t) * f64::from(scan.rates[ch * states + n])).exp() }
                };
                let at = (b * channels + ch) * states;
                let mut h: Vec<f64> = scan.state[at..at + states].iter().map(|v| f64::from(*v)).collect();
                let mut hs = vec![h.clone()];
                for t in 0..length {
                    let x = f64::from(scan.x[tok(t)]);
                    let mut out = f64::from(scan.skip[ch]) * x;
                    for (n, h) in h.iter_mut().enumerate() {
                        *h = decay(t, n) * *h + delta(t) * x * f64::from(scan.b[row(t, n)]);
                        out += f64::from(scan.c[row(t, n)]) * *h;
                    }
                    y[tok(t)] = out;
                    hs.push(h.clone());
                }
                fin[at..at + states].copy_from_slice(&h);
                let mut q: Vec<f64> = scan.dfinal[at..at + states].iter().map(|v| f64::from(*v)).collect();
                for t in (0..length).rev() {
                    let (x, dy) = (f64::from(scan.x[tok(t)]), f64::from(scan.dy[tok(t)]));
                    let (mut s1, mut s2) = (0.0, 0.0);
                    for (n, q) in q.iter_mut().enumerate() {
                        let (bn, cn, a) = (f64::from(scan.b[row(t, n)]), f64::from(scan.c[row(t, n)]), decay(t, n));
                        let qt = dy * cn + *q;
                        let dg = qt * a * hs[t][n];
                        db[row(t, n)] += qt * delta(t) * x;
                        dc[row(t, n)] += dy * hs[t + 1][n];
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
                }
                dstate[at..at + states].copy_from_slice(&q);
            }
        }
        [y, fin, dx, ddt, da, db, dc, dd, dbias, dstate]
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
            [(2usize, 40usize, 64usize, 4usize, true, true), (1, 7, 32, 16, false, false), (2, 33, 96, 5, true, false)]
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
    fn a_selective_walk_at_a_training_shape_certifies_on_its_whole_grid() {
        // Mamba-1 2.8B's scan (5120 channels, 16 states) over eight 2048-token rows, its biased step and packed
        // documents, and over one 4096-token row, which walks in spans: forward and backward, each launch's scratch
        // proven on its grid whole (`machine::affine`), each on a thread of its own.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let walks = [spec(8, 2048, 5120, 16, true, true), spec(1, 4096, 5120, 16, true, true)];
        let spanned: Vec<bool> = walks.iter().map(|walk| derive_walk_layout(walk, b300, false).unwrap().spans > 1).collect();
        assert_eq!(spanned, [false, true], "the batch fills the part in one span, the one row in several");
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
