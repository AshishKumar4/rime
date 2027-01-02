//! Stage 4 channel walks (`sm_80`..`sm_120a`): the recurrences whose state is a value a channel, each channel
//! walking a row's tokens in order. The diagonal recurrence `h_t = a_t h_{t-1} + x_t`, `a_t = exp(g_t)`, each
//! token's output its state (HGRN's, fla's `chunk_hgrn`; RG-LRU's and MinGRU's carry), a packed document's first
//! token from a zero state (`starts`, its decay zero). A program is a row, a span of its tokens and a block of
//! channels, each thread `vec` adjacent channels (the conv's lanes, `lanes`), walking its span a turn of tokens at
//! a time: a turn's loads issued together, then its states in order.
//!
//! A row of one span walks from its entering state in one launch. Over more, a launch summarises each span as its
//! affine map, its decay `prod a_t` and its last state from zero; a launch joins each row's maps in order, a
//! program a row and a block of channels, for each span's entering state and the final one; and a launch walks
//! each span from its own, writing its outputs and that entering state (`entering`, the backward's residual). The
//! backward mirrors it from the last token, a token's state's cotangent `q_t = dy_t + a_{t+1} q_{t+1}`, `dx_t =
//! q_t`, `dg_t = (q_t h_{t-1}) a_t` and `dstate = a_0 q_0`: its summaries take each span's decay and carry out from
//! zero, `a_{t0} q_{t0}`, its join each span's carry in, and its walk back recomputes each turn's states from that
//! turn's entering cells. The prefix stops at the last turn's entry, kept in registers. A decay may
//! serve a group of adjacent channels (`gate_group`, a head's), its gradient its channels' shares summed in the walk
//! back (`grouped`).
//!
//! Mamba's selective scan (`WalkKind::Selective`, `selective`) walks the same spans with each channel's `N` states
//! in its thread's registers: `h_t = exp(delta_t A) h_{t-1} + delta_t x_t B_t`, `y_t = C_t . h_t + D x_t`, its
//! states the walk's cells (a channel's `N`, `ChannelWalkSpec::width`), each a diagonal recurrence of its own, so
//! the summary, the join and the scratch are the diagonal's a cell at a time. A forked scan (`WalkSlots`) walks its
//! documents in place, each row one span from zero states: a document's first token takes its states up from its
//! table slot, a given state or one an earlier document left, and a storing document's last token leaves its states
//! in its held slot; the backward adds each token's entering states' cotangent to the slot it took them from and
//! carries none to the token before, and a storing document's last token takes up its held slot's.
//!
//! Every launch walks the same whole turns, a token past the row's (the last span's) its decay one and its write
//! and its output's gradient zero; a launch's scratch rows are its program's, written by unguarded vector stores,
//! so each scratch address is affine in the program and every program writes its rows whole (`machine::affine`).
//! Every value is fp32, a token's decay one `ex2`, each state one `fma`.

mod grouped;
mod selective;
mod wkv4;

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalScratchSpec, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::lanes::{
    LaneLaunch, TRANSFER, at, emit_el_ptr, emit_lanes_fetch, emit_lanes_load, emit_lanes_store,
    emit_lanes_widen, emit_scratch_lanes, emit_token_ptr, emit_turn_base_el, lane_names,
    lane_registers, plan_lane_kernel,
};
use crate::codegen::recurrence::plan::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, RecurrencePlanError};
use crate::codegen::recurrence::{PlannedRecurrenceKernel, finalize_planned_recurrence_kernel};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::io_to_buffer_dtype;
use crate::codegen::tma::BufferDType;

/// Which recurrence a channel walk runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkKind {
    /// `h_t = exp(g_t) h_{t-1} + x_t`, each token's output its state.
    Diagonal,
    /// Normalized RWKV4 weights. A channel reads a key and a value, and holds
    /// the numerator and denominator in the frame of its largest decayed key.
    Wkv4,
    /// Mamba's selective scan (mamba_ssm's `selective_scan_fn`): a channel's `states` states `h_t = exp(delta_t
    /// A) h_{t-1} + delta_t x_t B_t`, its output `y_t = C_t . h_t + D x_t`, of `A [C, states]`, `B` and `C [B, T,
    /// states]` in `rows_dtype` and the skip `D [C]`, both fp32; its step `delta_t` the channel's `dt` (`g`'s
    /// place) or, `biased`, `softplus(dt + bias)` of a fp32 `bias [C]`; forked (`slots`), its documents' states a
    /// table's.
    Selective { states: u32, biased: bool, rows_dtype: ReductionIoDType, slots: Option<WalkSlots> },
}

/// A forked selective scan's table of states (`WalkKind::Selective`'s `slots`), each row's documents walked in place
/// in one span from zero states. A document's first token takes its states up from one-based table slot `load`,
/// the `given` states (`F32 [B, given, N, C]`, the call's state's place) then the `held` ones (`F32 [B, held, N,
/// C]`), and a storing document's last token leaves its states in held slot `store`: each token's pair of the forks
/// table (`S32 [B, T, 2]`, the call's last operand before the backward's cotangents; -1 and zero at every other
/// token). A load of zero takes zero states (its decay zero, as a packed document's first token), and a slot past
/// the table loads zero states and stores nothing. The held states, zero but where a document stores, are the
/// forward's result after the final states and the backward's operand after the given ones; the backward returns
/// the given states' gradient in the entering state's place and the held ones' after its results. A held slot is
/// stored by at most one document of a row, which later documents alone enter (`dew.layout.Forks`: a parent laid
/// before its children), so the backward reads each held slot as the forward left it, and the held slot's gradient
/// is whole when the walk back reaches the document storing it. A slot holds its states a row of channels each
/// (`N` before `C`): a walk takes a document's states up and leaves them a state at a time, as it walks them, so a
/// warp's channels read and write each state's side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkSlots {
    pub given: u32,
    pub held: u32,
}

/// Complete specification of a channel walk, forward or backward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelWalkSpec {
    pub target_sm: TargetSm,
    pub kind: WalkKind,
    /// The writes' dtype (`x`), the outputs' and the writes' gradient's.
    pub io_dtype: ReductionIoDType,
    /// The log decays' dtype (`g`, a selective scan's step `dt`) and their gradient's.
    pub gate_dtype: ReductionIoDType,
    /// The adjacent channels one log decay serves, `g [B, T, C / gate_group]` (a head's channels sharing its
    /// decay; one, each channel its own), and the backward's `dg` alike, each decay's gradient its channels' shares
    /// summed (`grouped`). A selective scan's step is a channel's, one.
    pub gate_group: u32,
    pub batch: u32,
    pub seq_len: u32,
    pub channels: u32,
    /// `starts: S32[B, T]`: a packed document's first token (nonzero), its state from zero.
    pub has_starts: bool,
    pub uses_pdl: bool,
    /// The tokens a span walks, whose entering states the forward leaves (`entering [B, spans, C]`): zero, as
    /// many as fill the target's multiprocessors (`derive_walk_layout`); else those, whole turns of the forward's.
    pub span_tokens: u32,
}

impl ChannelWalkSpec {
    /// A channel's states, the cells its thread walks of each channel it holds: one, four for a
    /// normalized walk (`wkv4::CARRY`), or a selective scan's `states`.
    pub fn width(&self) -> u32 {
        match self.kind {
            WalkKind::Diagonal => 1,
            WalkKind::Wkv4 => wkv4::CARRY.len() as u32,
            WalkKind::Selective { states, .. } => states,
        }
    }

    fn selective(&self) -> bool {
        matches!(self.kind, WalkKind::Selective { .. })
    }

    /// The cells a turn's checkpoint holds of a channel (`entering [B, turns, cells, C]` of a normalized
    /// walk's): identical to `width()`.
    pub fn checkpoint_cells(&self) -> u32 {
        self.width()
    }

    /// A forked selective scan's table (`WalkSlots`), None elsewhere.
    pub fn slots(&self) -> Option<WalkSlots> {
        match self.kind {
            WalkKind::Selective { slots, .. } => slots,
            WalkKind::Diagonal | WalkKind::Wkv4 => None,
        }
    }

    /// The held slots a forked scan's documents store their states in, which its table holds past the given ones.
    fn held(&self) -> u32 {
        self.slots().map_or(0, |slots| slots.held)
    }
}

/// A channel walk's program layout (`derive_walk_layout`): `threads` a program, `vec` adjacent channels a thread,
/// the channels in `blocks` blocks of `threads vec`, every row's tokens in `spans` spans of `tokens`, each `turns`
/// turns of `turn` tokens. A grouped backward's (`grouped::grouping`) block holds `groups` whole decay groups
/// (its threads past them idle), or, `parts` past one, a part of one group; elsewhere `groups` is zero and `parts`
/// one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkLayout {
    pub threads: u32,
    pub vec: u32,
    pub blocks: u32,
    pub tokens: u32,
    pub spans: u32,
    pub turn: u32,
    pub turns: u32,
    pub groups: u32,
    pub parts: u32,
}

impl WalkLayout {
    /// The last turn starts from the live registers left by replay. If
    /// just the original input remains, the diagonal walk needs only the
    /// thread's one vector of cells to retain it across the turn.
    fn checkpoint_turns(&self, spec: &ChannelWalkSpec) -> u32 {
        match spec.kind {
            WalkKind::Wkv4 => 0,
            WalkKind::Diagonal if self.turns == 2 => 0,
            _ => self.turns - 1,
        }
    }

    /// The bytes of a program's scratch row: its block's channels, fp32.
    fn row_bytes(&self) -> u64 {
        u64::from(self.threads) * u64::from(self.vec) * 4
    }
}

/// A walk's scalar registers at its peak: addresses, counters and the transfers' temporaries.
const WALK_SCALARS: u32 = 40;

/// The warps of a walk's widest program, which a grouped backward's whole groups fill (`grouped::grouping`).
const WALK_WARPS: u32 = 4;

/// A thread's share of the register file at three eighths of the multiprocessor's resident threads, the residency
/// a walk's loads want in flight.
fn resident_share(facts: NvidiaTargetFacts) -> u32 {
    facts.block_registers / (facts.resident_threads * 3 / 8).max(1)
}

/// The registers a thread holds in whole units: a warp's 256, eight a thread.
const REGISTER_UNIT: u32 = 8;

/// A walk's turn on `facts` at `threads` a program and `vec` channels a thread, each token loading `loads` values a
/// channel: the most tokens, a power of two, whose loads a thread's share of the register file holds beside its
/// `scalars`, that share the resident one (`resident_share`), at most its program's in whole units
/// (`REGISTER_UNIT`), as ptxas allocates them.
fn walk_turn(facts: NvidiaTargetFacts, threads: u32, vec: u32, loads: u32, scalars: u32) -> u32 {
    let budget = resident_share(facts).min(facts.block_registers / threads / REGISTER_UNIT * REGISTER_UNIT);
    let room = budget.saturating_sub(scalars) / (loads * vec);
    if room >= 2 { 1 << room.ilog2() } else { 1 }
}

/// The program layout of `spec` on `facts` (`WalkLayout`), the backward's where `backward`: `vec` the narrowest
/// adjacent channels a thread whose warp's transfer fills an L1 line (two 16-bit channels, one fp32) and which
/// divides the channels, else one; a program whole warps, at most four, as few as the channels take; a turn the
/// most tokens, a power of two, whose loads (the writes and decays, and the backward's output gradients) a
/// thread's share of the register file holds beside its scalars; as many spans a row as fill the target's
/// multiprocessors at that residency, each whole turns, or the spans of `spec.span_tokens` where it states them
/// (another target's layout, whose turns are this one's: they read the family's register file, not its count).
/// A selective scan's thread holds one channel. The registers left beside its states determine both turns
/// (`selective::turns`). A forked scan's row is one span of its whole turns (`WalkSlots`): its documents' table
/// read and written in token order. A grouped backward lays its programs on its decay groups
/// (`grouped::grouping`), the forward's spans and tokens its own.
pub fn derive_walk_layout(
    spec: &ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<WalkLayout, RecurrencePlanError> {
    let (rows, length, channels) = (spec.batch, spec.seq_len, spec.channels);
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let selective = spec.selective();
    if rows == 0
        || length == 0
        || channels == 0
        || spec.width() == 0
        || spec.gate_group == 0
        || !channels.is_multiple_of(spec.gate_group)
        || (spec.kind != WalkKind::Diagonal && spec.gate_group != 1)
        || spec.slots().is_some_and(|slots| slots.given == 0)
    {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if spec.kind == WalkKind::Wkv4 {
        return wkv4::layout(spec, facts);
    }
    let filling = (128 / (32 * spec.io_dtype.element_bytes())).max(1);
    let vec = if !selective && channels.is_multiple_of(filling) { filling } else { 1 };
    let threads = channels.div_ceil(vec).div_ceil(32).clamp(1, WALK_WARPS) * 32;
    let blocks = channels.div_ceil(threads * vec);
    // The rows lie along the grid's first axis, a row's spans along its second and their blocks along its third.
    if blocks > CUDA_MAX_GRID_YZ || rows > CUDA_MAX_GRID_X {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let (forward_turn, turn, registers) = if selective {
        selective::turns(spec, facts, backward)
    } else {
        // The forward's turn sets both directions' spans and their tokens: the backward's turn, a power of two
        // no wider (it loads the output gradients too), divides them, so its spans' entering states are the
        // forward's (`Part::Entering`).
        let forward_turn = length.min(walk_turn(facts, threads, vec, 2, WALK_SCALARS)).next_power_of_two();
        let turn = if backward { walk_turn(facts, threads, vec, 3, WALK_SCALARS).min(forward_turn) } else { forward_turn };
        (forward_turn, turn, 2 * vec * forward_turn + WALK_SCALARS)
    };
    let resident = (facts.block_registers / (threads * registers)).clamp(1, (facts.resident_threads / threads).max(1));
    // A grouped backward's programs (`grouped::grouping`), each direction's spans laid as its reduction takes them.
    let grouping = (!selective && spec.gate_group > 1).then(|| grouped::grouping(spec, facts, vec, forward_turn));
    // The reduction needs one program per turn. Long spans use the wider X
    // dimension for turns whenever the rows fit on Z. Keep whole forward turns.
    let turn_limit = if rows <= CUDA_MAX_GRID_YZ { CUDA_MAX_GRID_X } else { CUDA_MAX_GRID_YZ };
    let reduced_turn = match &grouping {
        _ if selective => turn,
        Some(Ok(parted)) if parted.parts > 1 => parted.turn,
        _ => u32::MAX,
    };
    let most = turn_limit.saturating_mul(reduced_turn) / forward_turn * forward_turn;
    let tokens = if spec.slots().is_some() {
        let whole = length.checked_next_multiple_of(forward_turn).ok_or(RecurrencePlanError::InvalidDimensions)?;
        if spec.span_tokens != 0 && spec.span_tokens != whole {
            return Err(RecurrencePlanError::InvalidDimensions);
        }
        whole
    } else if spec.span_tokens == 0 {
        let wanted = facts.multiprocessors.max(1).saturating_mul(resident);
        let spans_wanted = wanted.div_ceil(blocks.saturating_mul(rows)).max(1);
        let fewest = length.div_ceil(CUDA_MAX_GRID_YZ);
        let least = length.div_ceil(spans_wanted).max(fewest);
        least.checked_next_multiple_of(forward_turn).ok_or(RecurrencePlanError::InvalidDimensions)?.min(most)
    } else if spec.span_tokens.is_multiple_of(forward_turn) {
        spec.span_tokens
    } else {
        return Err(RecurrencePlanError::InvalidDimensions);
    };
    let spans = length.div_ceil(tokens);
    // A row's spans lie along the grid's second axis; a token's position is a `u32` register: the last span's
    // furthest, past the row, too.
    if spans > CUDA_MAX_GRID_YZ || tokens > most || u64::from(spans) * u64::from(tokens) > u64::from(u32::MAX) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let layout = WalkLayout { threads, vec, blocks, tokens, spans, turn, turns: tokens / turn, groups: 0, parts: 1 };
    match grouping {
        Some(grouping) if backward => Ok(grouping?.laid(layout)),
        _ => Ok(layout),
    }
}

/// A channel walk's scratch buffers' bytes (`walk_scratch`), each a row a program's of its block's `threads vec`
/// channels, fp32, a lane past the channels zero, a cell's (a channel's state `n` of `width`, `width` rows where
/// one stands): each span's map, `[B spans blocks, MAP_ROWS width, threads vec]`, its decays and the forward's
/// last states from zero or the backward's carries out from zero; each span's entering values, `[B blocks spans,
/// width, threads vec]` (a join program's spans in turn), the forward's states or the backward's carries in; the
/// backward's earlier states, `[B spans blocks, checkpoint_turns width, threads vec]`; and a
/// selective scan's backward's partial sums of B's and C's gradients over each block's channels, `[B spans blocks,
/// turns rows, threads]` (`selective::partial_rows`), or a grouped backward's parts' sums of their decay's gradient,
/// `[B spans blocks, turns rows, threads vec]` (`grouped::partial_rows`). A buffer a walk takes none of is zero
/// bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkScratch {
    pub maps_bytes: u64,
    pub states_bytes: u64,
    pub checkpoints_bytes: u64,
    pub partials_bytes: u64,
}

impl WalkScratch {
    /// The nonzero buffers' bytes in order: the composite's scratch buffers.
    pub fn buffers(&self) -> Vec<u64> {
        [self.maps_bytes, self.states_bytes, self.checkpoints_bytes, self.partials_bytes]
            .into_iter()
            .filter(|bytes| *bytes != 0)
            .collect()
    }
}

/// The scratch a walk of `layout` takes (`WalkScratch`), every size checked.
pub fn walk_scratch(spec: &ChannelWalkSpec, layout: &WalkLayout, backward: bool) -> Result<WalkScratch, RecurrencePlanError> {
    let programs = u64::from(spec.batch) * u64::from(layout.spans) * u64::from(layout.blocks);
    let rows_bytes = |rows: u64| {
        programs.checked_mul(rows).and_then(|n| n.checked_mul(layout.row_bytes())).ok_or(RecurrencePlanError::InvalidDimensions)
    };
    let celled = |rows: u32| rows_bytes(u64::from(rows) * u64::from(spec.width()));
    let joined = layout.spans > 1;
    let partials = match spec.kind {
        WalkKind::Selective { states, .. } if backward => u64::from(layout.turns) * u64::from(selective::partial_rows(layout, states)),
        WalkKind::Diagonal if layout.parts > 1 => u64::from(layout.turns) * u64::from(grouped::partial_rows(layout)),
        _ => 0,
    };
    Ok(WalkScratch {
        maps_bytes: if joined { celled(MAP_ROWS)? } else { 0 },
        states_bytes: if joined { celled(1)? } else { 0 },
        checkpoints_bytes: if backward { celled(layout.checkpoint_turns(spec))? } else { 0 },
        partials_bytes: rows_bytes(partials)?,
    })
}

/// A summary's map rows a span and a cell: its decay `prod a_t`, then the forward's last state from zero or the
/// backward's carry out from zero; a span's map the decays of its cells, then their states.
const MAP_ROWS: u32 = 2;

/// A walk launch's role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkStage {
    /// Each span's map (`WalkScratch::maps_bytes`).
    Summary,
    /// Each row's maps in order: each span's entering values and the row's final value (`WalkScratch::states_bytes`).
    Join,
    /// Each span's tokens from its entering values: the outputs (forward) or the gradients (backward).
    Walk,
    /// A selective scan's backward's gradients of B and C, each token's partial sums over the blocks in order; a
    /// grouped backward's decays' gradients, each token's over a group's parts (`WalkScratch::partials_bytes`).
    Reduce,
}

/// A walk launch and its bindings to the composite's operands, results and scratch buffers (indices into each),
/// its kernel's buffers in that order.
#[derive(Debug, Clone)]
pub struct WalkLaunch<K> {
    pub stage: WalkStage,
    pub kernel: K,
    pub operands: Vec<u32>,
    pub results: Vec<u32>,
    pub scratch: Vec<u32>,
}

/// A channel walk's launches in order, and its scratch.
#[derive(Debug, Clone)]
pub struct ChannelWalk<K> {
    pub launches: Vec<WalkLaunch<K>>,
    pub scratch: WalkScratch,
    pub layout: WalkLayout,
}

/// A buffer a walk launch reads or writes, by its part in the composite (`operand_parts`, `result_parts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// `x [B, T, C]` (the writes).
    Writes,
    /// A normalized walk's key gradient in the key's storage dtype.
    KeysBar,
    /// `g [B, T, C / G]` (the log decays; a selective scan's step `dt`).
    Gates,
    /// `A [C, N]` fp32, a selective scan's rates.
    Rates,
    /// `B [B, T, N]`, a selective scan's writes' rows.
    Inputs,
    /// `C [B, T, N]`, a selective scan's reads' rows.
    Reads,
    /// `D [C]` fp32, a selective scan's skip or a normalized walk's log decay.
    Skip,
    /// `bias [C]` fp32, a biased step's bias or a normalized walk's current-token bonus.
    Bias,
    /// `state [B, C, width]` fp32 (the states entering).
    State,
    /// `given [B, given, N, C]` fp32, a forked scan's given states (`WalkSlots`), in the state's place.
    Given,
    /// `held [B, held, N, C]` fp32, a forked scan's held states: the forward's result, the backward's operand.
    Held,
    /// `forks [B, T, 2]` S32, a forked scan's tokens' table slot loaded and held slot stored.
    Forks,
    /// `entering [B, spans, C, width]` fp32, each span's entering states: the forward's result, written as its
    /// walk reads them, and the backward's operand in the state's place, its walk's states recomputed from it.
    Entering,
    /// `starts [B, T]` S32 where the walk has them.
    Starts,
    /// `dy [B, T, C]` (the outputs' cotangent).
    OutputsBar,
    /// `dfinal [B, C, width]` fp32 (the final states' cotangent), the backward's last operand.
    FinalBar,
    /// `y [B, T, C]`, the forward's first result; or `dx`, the backward's.
    Tokens,
    /// `final [B, C, width]` fp32, the forward's; or `dstate`, the backward's.
    Row,
    /// `dg [B, T, C / G]`, each decay's gradient, its channels' shares summed (a selective scan's `ddt`, its step's).
    GatesBar,
    /// `dA [B, spans, C, N]` fp32, each span's share of the rates' gradient.
    RatesBar,
    /// `dB [B, T, N]` in B's dtype.
    InputsBar,
    /// `dC [B, T, N]` in C's dtype.
    ReadsBar,
    /// `dD [B, spans, C]` fp32, each span's share of the skip's gradient.
    SkipBar,
    /// `dbias [B, spans, C]` fp32, each span's share of the step's bias's gradient.
    BiasBar,
    /// `dgiven [B, given, N, C]` fp32, a forked scan's given states' gradient, in `dstate`'s place.
    GivenBar,
    /// `dheld [B, held, N, C]` fp32, a forked scan's held states' gradient, its walk back's sums.
    HeldBar,
}

/// The composite's operands in order: the diagonal's `[x, g, state, starts?]` forward and `[x, g, entering,
/// starts?, dy, dfinal]` backward; the selective scan's `[x, dt, A, B, C, D, state, bias?, starts?]` forward and,
/// backward, the entering states in the state's place and `dy` and `dfinal` after. A forked scan's (`WalkSlots`)
/// given states take the state's place in both, the backward's held ones after them, and its forks table follows
/// the starts.
fn operand_parts(spec: &ChannelWalkSpec, backward: bool) -> Vec<Part> {
    let entering = match (spec.slots(), backward) {
        (Some(_), _) => Part::Given,
        (None, true) => Part::Entering,
        (None, false) => Part::State,
    };
    let mut parts = match spec.kind {
        WalkKind::Diagonal => vec![Part::Writes, Part::Gates, entering],
        WalkKind::Wkv4 => vec![Part::Writes, Part::Gates, Part::Skip, Part::Bias, entering],
        WalkKind::Selective { biased, .. } => {
            let mut parts = vec![Part::Writes, Part::Gates, Part::Rates, Part::Inputs, Part::Reads, Part::Skip, entering];
            parts.extend((backward && spec.held() > 0).then_some(Part::Held));
            parts.extend(biased.then_some(Part::Bias));
            parts
        }
    };
    parts.extend(spec.has_starts.then_some(Part::Starts));
    parts.extend(spec.slots().map(|_| Part::Forks));
    if backward {
        parts.extend([Part::OutputsBar, Part::FinalBar]);
    }
    parts
}

/// The composite's results in order: the diagonal's `[y, final, entering]` forward and `[dx, dg, dstate]` backward;
/// the selective scan's `[y, final, entering]` forward and `[dx, ddt, dA, dB, dC, dD, dstate, dbias?]` backward. A
/// forked scan's forward returns its held states in the entering states' place (where it holds any), and its
/// backward its given states' gradient in `dstate`'s and its held ones' last.
fn result_parts(spec: &ChannelWalkSpec, backward: bool) -> Vec<Part> {
    let held = spec.held() > 0;
    match (spec.kind, backward) {
        (_, false) if spec.slots().is_some() => [Part::Tokens, Part::Row].into_iter().chain(held.then_some(Part::Held)).collect(),
        (_, false) => vec![Part::Tokens, Part::Row, Part::Entering],
        (WalkKind::Diagonal, true) => vec![Part::Tokens, Part::GatesBar, Part::Row],
        (WalkKind::Wkv4, true) => vec![Part::KeysBar, Part::GatesBar, Part::SkipBar, Part::BiasBar, Part::Row],
        (WalkKind::Selective { biased, slots, .. }, true) => {
            let mut parts = vec![
                Part::Tokens,
                Part::GatesBar,
                Part::RatesBar,
                Part::InputsBar,
                Part::ReadsBar,
                Part::SkipBar,
                if slots.is_some() { Part::GivenBar } else { Part::Row },
            ];
            parts.extend(biased.then_some(Part::BiasBar));
            parts.extend(held.then_some(Part::HeldBar));
            parts
        }
    }
}

impl Part {
    fn param(self) -> &'static str {
        match self {
            Part::Writes => "p_x",
            Part::KeysBar => "p_dkey",
            Part::Gates => "p_g",
            Part::Rates => "p_a",
            Part::Inputs => "p_b",
            Part::Reads => "p_c",
            Part::Skip => "p_d",
            Part::Bias => "p_bias",
            Part::State => "p_state",
            Part::Given => "p_given",
            Part::Held => "p_held",
            Part::Forks => "p_forks",
            Part::Entering => "p_entering",
            Part::Starts => "p_starts",
            Part::OutputsBar => "p_dy",
            Part::FinalBar => "p_dfinal",
            Part::Tokens => "p_out",
            Part::Row => "p_row",
            Part::GatesBar => "p_dg",
            Part::RatesBar => "p_da",
            Part::InputsBar => "p_db",
            Part::ReadsBar => "p_dc",
            Part::SkipBar => "p_dd",
            Part::BiasBar => "p_dbias",
            Part::GivenBar => "p_dgiven",
            Part::HeldBar => "p_dheld",
        }
    }

    fn register(self) -> &'static str {
        match self {
            Part::Writes => "%rd_x",
            Part::KeysBar => "%rd_dkey",
            Part::Gates => "%rd_g",
            Part::Rates => "%rd_a",
            Part::Inputs => "%rd_b",
            Part::Reads => "%rd_cr",
            Part::Skip => "%rd_d",
            Part::Bias => "%rd_bias",
            Part::State => "%rd_state",
            Part::Given => "%rd_given",
            Part::Held => "%rd_held",
            Part::Forks => "%rd_forks",
            Part::Entering => "%rd_entering",
            Part::Starts => "%rd_starts",
            Part::OutputsBar => "%rd_dy",
            Part::FinalBar => "%rd_dfinal",
            Part::Tokens => "%rd_out",
            Part::Row => "%rd_row_out",
            Part::GatesBar => "%rd_dg",
            Part::RatesBar => "%rd_da",
            Part::InputsBar => "%rd_db",
            Part::ReadsBar => "%rd_dc",
            Part::SkipBar => "%rd_dd",
            Part::BiasBar => "%rd_dbias",
            Part::GivenBar => "%rd_dgiven",
            Part::HeldBar => "%rd_dheld",
        }
    }

    /// Its index among the composite's operands (`operand_parts`), an operand's; or among its results
    /// (`result_parts`), a result's.
    fn binding(self, spec: &ChannelWalkSpec, backward: bool) -> u32 {
        let (operands, results) = (operand_parts(spec, backward), result_parts(spec, backward));
        let at = operands.iter().position(|part| *part == self).or_else(|| results.iter().position(|part| *part == self));
        at.expect("a launch's part is the composite's") as u32
    }

    fn buffer(self, spec: &ChannelWalkSpec, layout: &WalkLayout) -> FormalBufferSpec {
        let d_any = DimConstraint::AnyPos;
        let (rows, tokens, channels, spans) = (
            DimConstraint::Fixed(spec.batch.into()),
            DimConstraint::Fixed(spec.seq_len.into()),
            DimConstraint::Fixed(spec.channels.into()),
            DimConstraint::Fixed(layout.spans.into()),
        );
        let (width, cells) = (spec.width(), DimConstraint::Fixed(spec.width().into()));
        let shaped = |dtype: BufferDType, dims: &[DimConstraint]| {
            let mut all = [d_any; 5];
            all[..dims.len()].copy_from_slice(dims);
            FormalBufferSpec { dtype_mask: dtype_bit(dtype), rank: Some(dims.len() as u8), dims: all, same_dtype_as_arg: None }
        };
        let tokened = |dtype: ReductionIoDType, width: u32| shaped(io_to_buffer_dtype(dtype), &[rows, tokens, DimConstraint::Fixed(width.into())]);
        // A row's (and each span's) states: a channel's value, or a selective scan's `N`.
        let celled = |leading: &[DimConstraint]| {
            let mut dims = leading.to_vec();
            dims.push(channels);
            if spec.selective() {
                dims.push(cells);
            }
            shaped(BufferDType::F32, &dims)
        };
        let rows_dtype = match spec.kind {
            WalkKind::Selective { rows_dtype, .. } => rows_dtype,
            WalkKind::Diagonal | WalkKind::Wkv4 => spec.io_dtype,
        };
        // A forked scan's table of `count` slots a row, each its states a row of channels (`WalkSlots`).
        let slotted = |count: u32| shaped(BufferDType::F32, &[rows, DimConstraint::Fixed(count.into()), cells, channels]);
        let given = spec.slots().map_or(0, |slots| slots.given);
        match self {
            Part::OutputsBar | Part::Tokens if spec.kind == WalkKind::Wkv4 => tokened(wkv4::output_dtype(spec), spec.channels),
            Part::Writes | Part::KeysBar | Part::OutputsBar | Part::Tokens => tokened(spec.io_dtype, spec.channels),
            Part::Gates | Part::GatesBar => tokened(spec.gate_dtype, spec.channels / spec.gate_group),
            Part::Rates => shaped(BufferDType::F32, &[channels, cells]),
            Part::Inputs | Part::Reads | Part::InputsBar | Part::ReadsBar => tokened(rows_dtype, width),
            Part::Skip | Part::Bias => shaped(BufferDType::F32, &[channels]),
            Part::State | Part::FinalBar | Part::Row if spec.kind == WalkKind::Wkv4 => {
                shaped(BufferDType::F32, &[rows, cells, channels])
            }
            Part::Entering if spec.kind == WalkKind::Wkv4 => shaped(BufferDType::F32, &[
                rows,
                DimConstraint::Fixed(layout.turns.into()),
                DimConstraint::Fixed(spec.checkpoint_cells().into()),
                channels,
            ]),
            Part::SkipBar | Part::BiasBar if spec.kind == WalkKind::Wkv4 => shaped(BufferDType::F32, &[rows, channels]),
            Part::State | Part::FinalBar | Part::Row => celled(&[rows]),
            Part::Entering | Part::RatesBar => celled(&[rows, spans]),
            Part::SkipBar | Part::BiasBar => shaped(BufferDType::F32, &[rows, spans, channels]),
            Part::Starts => shaped(BufferDType::S32, &[rows, tokens]),
            Part::Given | Part::GivenBar => slotted(given),
            Part::Held | Part::HeldBar => slotted(spec.held()),
            Part::Forks => shaped(BufferDType::S32, &[rows, tokens, DimConstraint::Fixed(2)]),
        }
    }
}

/// A scratch buffer a launch takes, by its part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scratch {
    Maps,
    States,
    Checkpoints,
    Partials,
}

impl Scratch {
    fn param(self) -> &'static str {
        match self {
            Scratch::Maps => "p_maps",
            Scratch::States => "p_states",
            Scratch::Checkpoints => "p_checkpoints",
            Scratch::Partials => "p_partials",
        }
    }

    fn register(self) -> &'static str {
        match self {
            Scratch::Maps => "%rd_maps",
            Scratch::States => "%rd_states",
            Scratch::Checkpoints => "%rd_checkpoints",
            Scratch::Partials => "%rd_partials",
        }
    }

    fn bytes(self, scratch: &WalkScratch) -> u64 {
        match self {
            Scratch::Maps => scratch.maps_bytes,
            Scratch::States => scratch.states_bytes,
            Scratch::Checkpoints => scratch.checkpoints_bytes,
            Scratch::Partials => scratch.partials_bytes,
        }
    }

    /// Its index among the composite's scratch buffers, the nonzero ones in order (`WalkScratch::buffers`).
    fn binding(self, scratch: &WalkScratch) -> u32 {
        let before: &[u64] = match self {
            Scratch::Maps => &[],
            Scratch::States => &[scratch.maps_bytes],
            Scratch::Checkpoints => &[scratch.maps_bytes, scratch.states_bytes],
            Scratch::Partials => &[scratch.maps_bytes, scratch.states_bytes, scratch.checkpoints_bytes],
        };
        before.iter().filter(|bytes| **bytes != 0).count() as u32
    }
}

/// A launch's buffers: the operands it reads, the results it writes, the scratch it reads (`false`) or writes.
struct Buffers {
    args: Vec<Part>,
    rets: Vec<Part>,
    scratch: Vec<(Scratch, bool)>,
    grid: [u32; 3],
}

/// The buffers of `stage`'s launch of `spec` over `layout`.
fn stage_buffers(spec: &ChannelWalkSpec, layout: &WalkLayout, backward: bool, stage: WalkStage) -> Buffers {
    if spec.kind == WalkKind::Wkv4 {
        return Buffers {
            args: operand_parts(spec, backward),
            rets: result_parts(spec, backward),
            scratch: Vec::new(),
            grid: [spec.batch, 1, layout.blocks],
        };
    }
    let joined = layout.spans > 1;
    let starts = spec.has_starts.then_some(Part::Starts);
    // A forked scan's walks (one span a row) read its table and leave its held states or their gradient.
    let forked = spec.slots().is_some();
    let held = spec.held() > 0;
    let forks = forked.then_some(Part::Forks);
    // The tokens' parts a launch walks: `x` where it walks the states (a backward's summary walks its carry
    // alone), the decays and, a selective scan's, the rates, the rows its states read (B where they are walked,
    // C where they are read: the forward's walk and the backward's) and the skip where the outputs are, and the
    // step's bias.
    let walked = |states: bool, read: bool| -> Vec<Part> {
        let mut parts: Vec<Part> = states.then_some(Part::Writes).into_iter().chain([Part::Gates]).collect();
        if let WalkKind::Selective { biased, .. } = spec.kind {
            parts.push(Part::Rates);
            parts.extend(states.then_some(Part::Inputs));
            parts.extend(read.then_some(Part::Reads));
            parts.extend((states && read).then_some(Part::Skip));
            parts.extend(biased.then_some(Part::Bias));
        }
        parts
    };
    // Those, each span's entering state (`entering`, the backward's, or the call's `state` where the forward is
    // one span), the documents and the backward's output gradients.
    let reads = |states: bool, read: bool, entering: Option<Part>, extra: &[Part]| -> Vec<Part> {
        walked(states, read)
            .into_iter()
            .chain(entering)
            .chain(starts)
            .chain(forks)
            .chain(backward.then_some(Part::OutputsBar))
            .chain(extra.iter().copied())
            .collect()
    };
    // A backward walk's gradients: the writes' and the decays' (a grouped backward's parts' leave through their
    // partials, `WalkStage::Reduce`), and a selective scan's span's shares of its rates', its skip's and its step's
    // bias's (B's and C's leave through its partials).
    let parted = layout.parts > 1;
    let pulled = |row: bool| -> Vec<Part> {
        let mut parts: Vec<Part> = [Part::Tokens].into_iter().chain((!parted).then_some(Part::GatesBar)).collect();
        if let WalkKind::Selective { biased, .. } = spec.kind {
            parts.extend([Part::RatesBar, Part::SkipBar]);
            parts.extend(biased.then_some(Part::BiasBar));
        }
        parts.extend(row.then_some(Part::Row));
        parts
    };
    let intermediates = (layout.checkpoint_turns(spec) != 0)
        .then_some((Scratch::Checkpoints, true))
        .into_iter()
        .chain((spec.selective() || parted).then_some((Scratch::Partials, true)));
    let spread = [spec.batch, layout.spans, layout.blocks];
    let rowwise = [spec.batch, 1, layout.blocks];
    let selective = spec.selective();
    match (backward, stage) {
        // The forward's summary walks the states (B, not C); the backward's its carries, which C reads.
        (_, WalkStage::Summary) => Buffers {
            args: reads(!backward, backward && selective, None, &[]),
            rets: Vec::new(),
            scratch: vec![(Scratch::Maps, true)],
            grid: spread,
        },
        (false, WalkStage::Join) => Buffers {
            args: vec![Part::State],
            rets: vec![Part::Row],
            scratch: vec![(Scratch::Maps, false), (Scratch::States, true)],
            grid: rowwise,
        },
        (true, WalkStage::Join) => Buffers {
            args: vec![Part::FinalBar],
            rets: vec![Part::Row],
            scratch: vec![(Scratch::Maps, false), (Scratch::States, true)],
            grid: rowwise,
        },
        (false, WalkStage::Walk) if joined => Buffers {
            args: reads(true, true, None, &[]),
            rets: vec![Part::Tokens, Part::Entering],
            scratch: vec![(Scratch::States, false)],
            grid: spread,
        },
        (false, WalkStage::Walk) if forked => Buffers {
            args: reads(true, true, Some(Part::Given), &[]),
            rets: [Part::Tokens, Part::Row].into_iter().chain(held.then_some(Part::Held)).collect(),
            scratch: Vec::new(),
            grid: spread,
        },
        (false, WalkStage::Walk) => Buffers {
            args: reads(true, true, Some(Part::State), &[]),
            rets: vec![Part::Tokens, Part::Row, Part::Entering],
            scratch: Vec::new(),
            grid: spread,
        },
        (true, WalkStage::Walk) if joined => Buffers {
            args: reads(true, true, Some(Part::Entering), &[]),
            rets: pulled(false),
            scratch: std::iter::once((Scratch::States, false)).chain(intermediates).collect(),
            grid: spread,
        },
        (true, WalkStage::Walk) if forked => Buffers {
            args: reads(true, true, Some(Part::Given), &[Part::FinalBar])
                .into_iter()
                .chain(held.then_some(Part::Held))
                .collect(),
            rets: pulled(false).into_iter().chain([Part::GivenBar]).chain(held.then_some(Part::HeldBar)).collect(),
            scratch: intermediates.collect(),
            grid: spread,
        },
        (true, WalkStage::Walk) => Buffers {
            args: reads(true, true, Some(Part::Entering), &[Part::FinalBar]),
            rets: pulled(true),
            scratch: intermediates.collect(),
            grid: spread,
        },
        // Each turn of each span a program, its tokens' B and C gradients summed over the blocks, or its decays'
        // gradients over their groups' parts.
        (_, WalkStage::Reduce) => Buffers {
            args: Vec::new(),
            rets: if selective { vec![Part::InputsBar, Part::ReadsBar] } else { vec![Part::GatesBar] },
            scratch: vec![(Scratch::Partials, false)],
            grid: reduce_axes(layout, [spec.batch, layout.spans, layout.turns]),
        },
    }
}

/// The grid shape and the coordinates a reduction reads use the same permutation.
fn reduce_axes<T>(layout: &WalkLayout, mut axes: [T; 3]) -> [T; 3] {
    if layout.turns > CUDA_MAX_GRID_YZ {
        axes.swap(0, 2);
    }
    axes
}

/// The stages of a walk of `spec` over `layout`: one walk, or the summary, the join and the walk; a selective
/// scan's backward, and a grouped one's whose groups span blocks, then its reduction.
fn stages(spec: &ChannelWalkSpec, layout: &WalkLayout, backward: bool) -> Vec<WalkStage> {
    let mut stages = if layout.spans > 1 {
        vec![WalkStage::Summary, WalkStage::Join, WalkStage::Walk]
    } else {
        vec![WalkStage::Walk]
    };
    stages.extend((backward && (spec.selective() || layout.parts > 1)).then_some(WalkStage::Reduce));
    stages
}

/// A walk launch's shared memory (`SMEM_SYMBOL`), one reservation its plan and its body read. A selective scan
/// stages a turn's rows from its start (`selective::smem`); its backward walk keeps its warps' halved B and C
/// gradients from `reduced_off` and `rates` rows of its rates' gradients beside them from `rates_off`. A grouped
/// backward's walk stages its shares from the start and their sums from `reduced_off` (`grouped::smem`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct WalkSmem {
    reduced_off: u32,
    rates_off: u32,
    rates: u32,
    bytes: u32,
}

/// A planned walk launch: its plan, its shared memory, its buffers and its bindings.
struct PlannedStage {
    planned: PlannedRecurrenceKernel,
    smem: WalkSmem,
    buffers: Buffers,
    operands: Vec<u32>,
    results: Vec<u32>,
    scratch: Vec<u32>,
}

/// Plans `stage`'s launch of `spec`: its name, parameters, buffers, scratch and fixed grid, legalized.
fn plan_stage(
    spec: &ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    layout: &WalkLayout,
    scratch: &WalkScratch,
    backward: bool,
    stage: WalkStage,
) -> Result<PlannedStage, RecurrencePlanError> {
    let buffers = stage_buffers(spec, layout, backward, stage);
    let role = match stage {
        WalkStage::Summary => "summary",
        WalkStage::Join => "join",
        WalkStage::Walk => "walk",
        WalkStage::Reduce => "reduce",
    };
    let kind = match spec.kind {
        WalkKind::Diagonal => "diagonal".to_string(),
        WalkKind::Wkv4 => "wkv4".to_string(),
        WalkKind::Selective { states, biased, rows_dtype, .. } => {
            format!("selective{}_s{states}_{}", if biased { "_biased" } else { "" }, rows_dtype.tag())
        }
    };
    let mut kernel_name = format!(
        "rime_rec_{kind}_{}{role}_{}_g{}_t{}_v{}_n{}x{}_r{}_l{}_c{}",
        if backward { "bwd_" } else { "" },
        spec.io_dtype.tag(),
        spec.gate_dtype.tag(),
        layout.threads,
        layout.vec,
        layout.turns,
        layout.turn,
        spec.batch,
        spec.seq_len,
        spec.channels,
    );
    if spec.gate_group > 1 {
        kernel_name.push_str(&format!("_gg{}", spec.gate_group));
    }
    for (flag, tag) in [(spec.has_starts, "_starts"), (spec.uses_pdl, "_pdl")] {
        if flag {
            kernel_name.push_str(tag);
        }
    }
    if let Some(WalkSlots { given, held }) = spec.slots() {
        kernel_name.push_str(&format!("_slots{given}x{held}"));
    }
    kernel_name.push('_');
    kernel_name.push_str(&spec.target_sm.to_string());
    let short_kind = match spec.kind {
        WalkKind::Diagonal => "diag",
        WalkKind::Wkv4 => "wkv4",
        WalkKind::Selective { .. } => "sel",
    };
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rec_{short_kind}_{}{}",
            if backward { "bwd_" } else { "" },
            spec.io_dtype.tag()
        ),
        &kernel_name,
    );

    let mut abi = crate::codegen::recurrence::KernelAbiBuilder::default();
    let mut operands = Vec::new();
    let mut results = Vec::new();
    for part in &buffers.args {
        abi.push_device_arg(part.param(), part.buffer(spec, layout));
        operands.push(part.binding(spec, backward));
    }
    for part in &buffers.rets {
        abi.push_ret(part.param(), part.buffer(spec, layout));
        results.push(part.binding(spec, backward));
    }
    let mut scratch_bindings = Vec::new();
    for (buffer, writes) in &buffers.scratch {
        abi.push_scratch(buffer.param(), FormalScratchSpec::fixed(16, buffer.bytes(scratch), !writes, *writes));
        scratch_bindings.push(buffer.binding(scratch));
    }
    for (name, value) in [("p_batch", spec.batch), ("p_seq", spec.seq_len), ("p_channels", spec.channels)] {
        abi.push_scalar_u32(name, ScalarParamRule::Fixed(value));
    }
    let smem = match spec.kind {
        WalkKind::Selective { .. } => selective::smem(spec, facts, layout, backward, stage)?,
        WalkKind::Diagonal => grouped::smem(layout, stage)?,
        WalkKind::Wkv4 => WalkSmem::default(),
    };
    let (params, formal_abi) = abi.build_abi(layout.threads, buffers.grid.map(GridDimRule::Fixed), smem.bytes);
    let launch =
        LaneLaunch { dtype: spec.io_dtype.to_mma_dtype(), threads: layout.threads, smem_bytes: smem.bytes, uses_pdl: spec.uses_pdl };
    let planned = plan_lane_kernel(spec.target_sm, facts, launch, kernel_name, params, formal_abi)?;
    Ok(PlannedStage { planned, smem, buffers, operands, results, scratch: scratch_bindings })
}

/// A walk's layout, scratch and each launch planned.
type PlannedWalk = (WalkLayout, WalkScratch, Vec<(WalkStage, PlannedStage)>);

/// The walk's layout, scratch and each launch planned.
fn planned_walk(spec: &ChannelWalkSpec, facts: NvidiaTargetFacts, backward: bool) -> Result<PlannedWalk, RecurrencePlanError> {
    let layout = derive_walk_layout(spec, facts, backward)?;
    let scratch = walk_scratch(spec, &layout, backward)?;
    let launches = stages(spec, &layout, backward)
        .into_iter()
        .map(|stage| plan_stage(spec, facts, &layout, &scratch, backward, stage).map(|planned| (stage, planned)))
        .collect::<Result<_, _>>()?;
    Ok((layout, scratch, launches))
}

/// Plans a channel walk of `spec` on `facts`, its forward or its backward, without emitting PTX: its launches in
/// order, each legalized with its bindings, and its scratch.
pub fn plan_channel_walk_with_facts(
    spec: ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<ChannelWalk<PlannedRecurrenceKernel>, RecurrencePlanError> {
    let (layout, scratch, launches) = planned_walk(&spec, facts, backward)?;
    let launches = launches
        .into_iter()
        .map(|(stage, planned)| WalkLaunch {
            stage,
            kernel: planned.planned,
            operands: planned.operands,
            results: planned.results,
            scratch: planned.scratch,
        })
        .collect();
    Ok(ChannelWalk { launches, scratch, layout })
}

/// Emits a channel walk of `spec` on `facts`, its forward (`x [B, T, C]`, `g [B, T, C / gate_group]`, `state [B,
/// C]` fp32 and the optional `starts [B, T]` to `y [B, T, C]` in `x`'s dtype, `final [B, C]` fp32 and each span's
/// entering state `entering [B, spans, C]` fp32) or its backward (`x`, `g`, the forward's `entering`, the
/// optional `starts`, `dy [B, T, C]` and `dfinal [B, C]` fp32 to `dx` in `x`'s dtype, `dg [B, T, C / gate_group]`
/// in `g`'s and `dstate [B, C]` fp32): its launches in order, each certified with its bindings, and its scratch. A
/// selective scan's composites (`operand_parts`, `result_parts`) carry its states a channel's `N` each, `[B, C, N]`
/// and `[B, spans, C, N]`.
pub fn emit_channel_walk_with_facts(
    spec: ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<ChannelWalk<GeneratedKernel>, EmitError<RecurrencePlanError>> {
    let (layout, scratch, launches) = planned_walk(&spec, facts, backward)?;
    let mut emitted = Vec::with_capacity(launches.len());
    for (stage, planned) in launches {
        let body = WalkBody { spec: &spec, layout: &layout, smem: planned.smem, buffers: &planned.buffers, backward };
        let (body, reg_decls) = body.emit(stage);
        let shared = (planned.planned.formal_abi.smem_bytes != 0).then(|| SMEM_SYMBOL.to_string());
        let kernel = finalize_planned_recurrence_kernel(
            Emitter::ChannelWalk,
            facts,
            planned.planned,
            1,
            shared,
            reg_decls,
            body,
        )?;
        emitted.push(WalkLaunch {
            stage,
            kernel,
            operands: planned.operands,
            results: planned.results,
            scratch: planned.scratch,
        });
    }
    Ok(ChannelWalk { launches: emitted, scratch, layout })
}

/// `log2(e)`, a decay's `exp(g) = 2^(g log2 e)`.
const LOG2_E_BITS: u32 = 0x3fb8_aa3b;

/// Zero, fp32.
const ZERO: &str = "0f00000000";

/// A launch's shared memory, where it takes any (`WalkSmem`).
const SMEM_SYMBOL: &str = "smem_walk";

/// fp32 `regs` adjacent at `%rd_ptr` loaded (zero where `pred` fails) or stored (where it holds), in the widest
/// transfers their run's alignment takes: a thread's run starts at a multiple of its own bytes, so its widest
/// transfer is the largest power of two of fp32 (at most four) dividing its length.
fn emit_f32_run(body: &mut Vec<String>, store: bool, regs: &[String], pred: &str) {
    let width = [4, 2, 1].into_iter().find(|width| regs.len().is_multiple_of(*width)).unwrap_or(1);
    for (at, chunk) in regs.chunks(width).enumerate() {
        let (shape, list) = match chunk.len() {
            1 => (String::new(), chunk[0].clone()),
            n => (format!(".v{n}"), format!("{{{}}}", chunk.join(", "))),
        };
        let offset = if at == 0 { String::new() } else { format!("+{}", at * width * 4) };
        if store {
            body.push(format!("@{pred} st.global{shape}.f32 [%rd_ptr{offset}], {list};"));
        } else {
            for reg in chunk {
                body.emit(Line::scalar(Alu::MovF32, &reg, [vreg_op(ZERO)]));
            }
            body.push(format!("@{pred} ld.global{shape}.f32 {list}, [%rd_ptr{offset}];"));
        }
    }
}

/// A walk launch's body being emitted.
struct WalkBody<'a> {
    spec: &'a ChannelWalkSpec,
    layout: &'a WalkLayout,
    smem: WalkSmem,
    buffers: &'a Buffers,
    backward: bool,
}

impl WalkBody<'_> {
    fn lane(&self, prefix: &str) -> Vec<String> {
        (0..self.layout.vec).map(|v| format!("{prefix}{v}")).collect()
    }

    /// `%r_smem`: the launch's shared memory.
    fn emit_smem(&self, body: &mut Vec<String>) {
        body.push(format!("mov.u64 %rd_el, {SMEM_SYMBOL};"));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_el")]));
    }

    /// The thread's cells under `prefix`, a row each state's, its channels' lanes: the diagonal's one row, its
    /// lanes (`lane`); a selective scan's `N`, its one channel's state each.
    fn cells(&self, prefix: &str) -> Vec<Vec<String>> {
        match self.spec.kind {
            WalkKind::Diagonal | WalkKind::Wkv4 => vec![self.lane(prefix)],
            WalkKind::Selective { states, .. } => {
                (0..states).map(|n| (0..self.layout.vec).map(|v| format!("{prefix}{v}_{n}")).collect()).collect()
            }
        }
    }

    /// The thread's cells `cells` loaded from (zero where `pred` fails) or stored to (where it holds) a `[.., C,
    /// width]` fp32 tensor at `%rd_ptr`: its channels' states adjacent, channel by channel (`emit_f32_run`).
    fn emit_cells_run(&self, body: &mut Vec<String>, store: bool, cells: &[Vec<String>], pred: &str) {
        let run: Vec<String> =
            (0..self.layout.vec as usize).flat_map(|v| cells.iter().map(move |row| row[v].clone())).collect();
        emit_f32_run(body, store, &run, pred);
    }

    fn emit(&self, stage: WalkStage) -> (Vec<String>, Vec<crate::codegen::ir::PtxRegDecl>) {
        let mut body = Vec::with_capacity(512);
        let selective = self.spec.selective();
        body.push(format!("// Stage 4 channel walk: {:?} {stage:?}", self.spec.kind));
        if self.spec.uses_pdl {
            body.emit(Line::instruction(Typed::DependencyWait));
        }
        self.emit_program(&mut body, stage);
        match (stage, self.backward, selective) {
            (WalkStage::Walk, _, _) if self.spec.kind == WalkKind::Wkv4 => self.emit_wkv4(&mut body),
            (WalkStage::Join, _, _) => self.emit_join(&mut body),
            (WalkStage::Summary, false, false) => self.emit_summary(&mut body),
            (WalkStage::Summary, true, false) => self.emit_carry_summary(&mut body),
            (WalkStage::Walk, false, false) => self.emit_walk(&mut body),
            (WalkStage::Walk, true, false) => self.emit_walk_back(&mut body),
            (WalkStage::Summary, false, true) => self.emit_selective_summary(&mut body),
            (WalkStage::Summary, true, true) => self.emit_selective_carry_summary(&mut body),
            (WalkStage::Walk, false, true) => self.emit_selective_walk(&mut body),
            (WalkStage::Walk, true, true) => self.emit_selective_walk_back(&mut body),
            (WalkStage::Reduce, _, false) => self.emit_group_reduce(&mut body),
            (WalkStage::Reduce, _, true) => self.emit_selective_reduce(&mut body),
        }
        if self.spec.uses_pdl {
            body.emit(Line::instruction(Typed::LaunchDependents));
        }
        body.emit(Line::instruction(Typed::Ret));
        (body, self.registers())
    }

    /// The program's pointers, scalars, row, span and block; `%r_t0` its span's first token, `%rd_row` `b T`; the
    /// thread's first channel `%r_c` (`%rd_c`, a grouped backward's its groups': `emit_grouped_program`), `%p_live`
    /// whether it lies in the call; `%rd_prog` the program's place among the programs, `(b spans + span) blocks +
    /// blk`, and `%rd_lane` its thread's lanes' bytes into a scratch row. Nothing branches before the scratch is
    /// reached, so its addresses are affine in the program.
    fn emit_program(&self, body: &mut Vec<String>, stage: WalkStage) {
        let layout = self.layout;
        for part in self.buffers.args.iter().chain(&self.buffers.rets) {
            body.push(format!("ld.param.u64 {}, [{}];", part.register(), part.param()));
            body.push(format!("cvta.to.global.u64 {0}, {0};", part.register()));
        }
        for (buffer, _) in &self.buffers.scratch {
            body.push(format!("ld.param.u64 {}, [{}];", buffer.register(), buffer.param()));
            body.push(format!("cvta.to.global.u64 {0}, {0};", buffer.register()));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_B".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_T".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_seq".into()), offset: 0 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_C".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_channels".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
        let axes = ["x", "y", "z"];
        let axes = if stage == WalkStage::Reduce { reduce_axes(layout, axes) } else { axes };
        for (reg, axis) in ["%r_b", "%r_span", "%r_blk"].into_iter().zip(axes) {
            body.push(format!("mov.u32 {reg}, %ctaid.{axis};"));
        }
        body.emit(Line::scalar(Alu::MulLoU32, "%r_t0", [vreg_op("%r_span"), imm(layout.tokens as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row", [vreg_op("%r_b"), vreg_op("%r_T")]));
        if layout.groups > 0 {
            self.emit_grouped_program(body);
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_c", [vreg_op("%r_blk"), imm(layout.threads as u64), vreg_op("%r_tid")]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_c", [vreg_op("%r_c"), imm(layout.vec as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_c"), vreg_op("%r_C")]));
        }
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_c", [vreg_op("%r_c")]));
        super::emit_program_offset(body, layout.spans, layout.blocks, layout.vec);
    }

    /// `%rd_ptr`: a `[B, C, width]` fp32 row's first cell at the program's row and the thread's first channel.
    fn emit_row_ptr(&self, body: &mut Vec<String>, base: &str) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), imm(self.spec.channels as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_c")]));
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm((4 * self.spec.width()) as u64), vreg_op(base)]));
    }

    /// `%rd_sp`: the thread's lanes of row `row` (an immediate) of the program's `rows` rows in `scratch`, laid as
    /// `WalkScratch` lays it, the program `%rd_prog`'s (`spread`) or, a join program's spans in turn, span `span`
    /// (a u32 register) of the row's block's (`[B blocks spans, rows]`).
    fn emit_scratch_ptr(&self, body: &mut Vec<String>, scratch: Scratch, rows: impl Into<u64>, row: u32, span: Option<&str>) {
        let row_bytes = self.layout.row_bytes();
        let program_bytes = rows.into() * row_bytes;
        match span {
            None => body.push(format!("mul.lo.u64 %rd_el, %rd_prog, {program_bytes};")),
            Some(span) => {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), imm(self.layout.blocks as u64)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_blk")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(self.layout.spans as u64)]));
                body.push(format!("cvt.u64.u32 %rd_k, {span};"));
                body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
                body.push(format!("mul.lo.u64 %rd_el, %rd_el, {program_bytes};"));
            }
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_lane")]));
        if row != 0 {
            body.push(format!("add.u64 %rd_el, %rd_el, {};", u64::from(row) * row_bytes));
        }
        body.push(format!("add.u64 %rd_sp, {}, %rd_el;", scratch.register()));
    }

    /// `%rd_sp`: a summary's map row `row` of span `span` (a u32 register) of the row's block, as a join reads it.
    fn emit_map_ptr(&self, body: &mut Vec<String>, rows: u32, row: u32, span: &str) {
        let row_bytes = self.layout.row_bytes();
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), imm(self.layout.spans as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op(span)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(self.layout.blocks as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_blk")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
        body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", u64::from(rows) * row_bytes));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_lane")]));
        if row != 0 {
            body.push(format!("add.u64 %rd_el, %rd_el, {};", u64::from(row) * row_bytes));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_sp", [vreg_op("%rd_maps"), vreg_op("%rd_el")]));
    }

    /// Token `%r_t` of the turn: `%p_tok` whether it lies in the row, `%p_ld` and the thread's channels live.
    fn emit_token(&self, body: &mut Vec<String>, offset: u32) {
        body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_tk"), imm(offset as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tok", [vreg_op("%r_t"), vreg_op("%r_T")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_tok"), vreg_op("%p_live")]));
    }

    /// Issues all `0..turn` loads for one `[B, T, stride]` stream into `dsts` (`lanes × turn`),
    /// hoisting `%rd_el = (%rd_row + %r_tk) * stride + channel` once and batching 16-bit transfers
    /// across `TRANSFER` (`%b_v0..%b_v3`) before widening so transfers overlap with zero extra regs.
    fn emit_turn_stream_loads(
        &self,
        body: &mut Vec<String>,
        base: &str,
        dsts: &[Vec<String>],
        stride: u32,
        channel: &str,
        dtype: ReductionIoDType,
    ) {
        let turn = self.layout.turn as usize;
        let eb = dtype.element_bytes();
        emit_turn_base_el(body, "%r_tk", stride, channel);
        if dtype == ReductionIoDType::F32 {
            for i in 0..turn {
                self.emit_token(body, i as u32);
                emit_el_ptr(body, base, eb);
                emit_lanes_fetch(body, &TRANSFER, &at(dsts, i), dtype, "%p_ld");
                if i + 1 < turn {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(stride as u64)]));
                }
            }
            return;
        }
        let words_per_tok = dsts.len().div_ceil(2);
        let batch = (TRANSFER.len() / words_per_tok).max(1);
        for start in (0..turn).step_by(batch) {
            let end = (start + batch).min(turn);
            for (slot, i) in (start..end).enumerate() {
                self.emit_token(body, i as u32);
                emit_el_ptr(body, base, eb);
                let words = &TRANSFER[slot * words_per_tok..(slot + 1) * words_per_tok];
                emit_lanes_fetch(body, words, &at(dsts, i), dtype, "%p_ld");
                if i + 1 < turn {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(stride as u64)]));
                }
            }
            for (slot, i) in (start..end).enumerate() {
                let words = &TRANSFER[slot * words_per_tok..(slot + 1) * words_per_tok];
                emit_lanes_widen(body, words, &at(dsts, i), dtype);
            }
        }
    }

    /// Walks `Part::Starts` across `0..turn` with hoisted `%rd_el = %rd_row + %r_tk`, loading each
    /// token's document-start flag into `%r_first` (`0` past `%r_T`) and invoking `on_token(body, i)`.
    fn emit_turn_starts(&self, body: &mut Vec<String>, mut on_token: impl FnMut(&mut Vec<String>, u32)) {
        let turn = self.layout.turn;
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op("%r_tk")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_row")]));
        for i in 0..turn {
            self.emit_token(body, i);
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, 4, {};", Part::Starts.register()));
            body.emit(Line::scalar(Alu::MovU32, "%r_first", [imm(0)]));
            body.emit(Line::guarded("%p_tok", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_first".into()], addr: ins::Addr::from("%rd_ptr") }));
            on_token(body, i);
            if i + 1 < turn {
                body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(1)]));
            }
        }
    }

    /// Each token of the turn from `%r_tk`: loads decays (`as_`), then overlaps `x` and `dy`
    /// global transfers with hoisted `%rd_el`. When `has_starts` is set, starts masking runs
    /// right after gate loads so `%rd_starts` and start predicates stay disjoint from `x`/`dy`.
    fn emit_turn_loads(&self, body: &mut Vec<String>, xs: Option<&[Vec<String>]>, as_: &[Vec<String>], dys: Option<&[Vec<String>]>) {
        let spec = self.spec;
        let (channels, turn) = (spec.channels, self.layout.turn as usize);
        let emit_decay = |body: &mut Vec<String>, i: usize, has_starts: bool| {
            for a in at(as_, i) {
                body.push(format!("mul.f32 {a}, {a}, 0f{LOG2_E_BITS:08x};"));
                body.push(format!("ex2.approx.ftz.f32 {a}, {a};"));
                if has_starts {
                    body.push(format!("selp.f32 {a}, {ZERO}, {a}, %p_first;"));
                }
            }
        };
        self.emit_turn_gate_loads(body, as_);
        if spec.has_starts {
            self.emit_turn_starts(body, |body, i| {
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_first", [vreg_op("%r_first"), imm(0)]));
                emit_decay(body, i as usize, true);
            });
        }
        if let Some(xs) = xs {
            self.emit_turn_stream_loads(body, "%rd_x", xs, channels, "%rd_c", spec.io_dtype);
        }
        if let Some(dys) = dys {
            self.emit_turn_stream_loads(body, "%rd_dy", dys, channels, "%rd_c", spec.io_dtype);
        }
        if !spec.has_starts {
            for i in 0..turn {
                emit_decay(body, i, false);
            }
        }
    }

    /// Loads the turn's log decays into `as_` (`vec × turn`): channel-wise (`gate_group == 1`)
    /// or group-wise (`gate_group > 1`, hoisting `div.u32` once per lane instead of per token).
    fn emit_turn_gate_loads(&self, body: &mut Vec<String>, as_: &[Vec<String>]) {
        let spec = self.spec;
        let group = spec.gate_group;
        if group == 1 {
            self.emit_turn_stream_loads(body, "%rd_g", as_, spec.channels, "%rd_c", spec.gate_dtype);
            return;
        }
        let g_stride = spec.channels / group;
        let shared = group.is_multiple_of(self.layout.vec);
        if shared {
            body.push(format!("div.u32 %r_gc, %r_c, {group}; cvt.u64.u32 %rd_gc, %r_gc;"));
            self.emit_turn_stream_loads(body, "%rd_g", &as_[..1], g_stride, "%rd_gc", spec.gate_dtype);
            for lane in &as_[1..] {
                for (dst, src) in lane.iter().zip(&as_[0]) {
                    body.push(format!("mov.f32 {dst}, {src};"));
                }
            }
        } else {
            for (v, lane) in as_.iter().enumerate() {
                if v == 0 {
                    body.push(format!("div.u32 %r_gc, %r_c, {group}; cvt.u64.u32 %rd_gc, %r_gc;"));
                } else {
                    body.push(format!("add.u32 %r_gc, %r_c, {v}; div.u32 %r_gc, %r_gc, {group}; cvt.u64.u32 %rd_gc, %r_gc;"));
                }
                self.emit_turn_stream_loads(body, "%rd_g", std::slice::from_ref(lane), g_stride, "%rd_gc", spec.gate_dtype);
            }
        }
    }

    /// `%r_tk`: turn `%r_k`'s first token, `t0 + k turn`.
    fn emit_turn_start(&self, body: &mut Vec<String>) {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tk", [vreg_op("%r_k"), imm(self.layout.turn as u64), vreg_op("%r_t0")]));
    }

    /// A forward loop over `turns` whole turns, `%r_k` from zero.
    fn emit_turns(&self, body: &mut Vec<String>, tag: &str, turns: u32, inner: impl Fn(&mut Vec<String>)) {
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        if turns == 1 {
            self.emit_turn_start(body);
            inner(body);
            return;
        }
        body.emit(Line::Label(format!("L_{tag}")));
        self.emit_turn_start(body);
        inner(body);
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_more", [vreg_op("%r_k"), imm(turns as u64)]));
        body.emit(Line::guarded("%p_more", false, Typed::Bra { target: format!("L_{tag}") }));
    }

    /// A turn's entering cells at `%r_k`, in the same lane that replays
    /// them. Scratch rows contain whole cells across all lanes of a CTA.
    fn checkpoint(&self, body: &mut Vec<String>, cells: &[Vec<String>], save: bool) {
        let turns = self.layout.checkpoint_turns(self.spec);
        if turns == 0 {
            for (current, saved) in cells.iter().flatten().zip(self.cells("%f_m").into_iter().flatten()) {
                let (dst, src) = if save { (&saved, current) } else { (current, &saved) };
                body.push(format!("mov.f32 {dst}, {src};"));
            }
            return;
        }
        let width = u64::from(self.spec.width());
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_k", [vreg_op("%r_k"), imm(width * self.layout.row_bytes())]));
        for (n, lanes) in cells.iter().enumerate() {
            self.emit_scratch_ptr(body, Scratch::Checkpoints, u64::from(turns) * width, n as u32, None);
            body.emit(Line::scalar(Alu::AddU64, "%rd_sp", [vreg_op("%rd_sp"), vreg_op("%rd_k")]));
            emit_scratch_lanes(body, save, "%rd_sp", lanes);
        }
    }

    /// Advance only to the entering state of the last turn. That state
    /// stays live for the first reverse iteration. Earlier ones are
    /// restored after the reverse loop decrements its turn number.
    fn replay(
        &self, body: &mut Vec<String>, cells: &[Vec<String>], carries: &[Vec<String>],
        advance: impl Fn(&mut Vec<String>), reverse: impl Fn(&mut Vec<String>),
    ) {
        if self.layout.turns > 1 {
            self.emit_turns(body, "F", self.layout.turns - 1, |body| {
                self.checkpoint(body, cells, true);
                advance(body);
            });
        }
        self.emit_entering(body, carries, true);
        self.emit_turns_back(body, "B", Some(cells), reverse);
    }

    /// A reverse loop over the span's turns, with the replayed states where needed.
    fn emit_turns_back(
        &self, body: &mut Vec<String>, tag: &str, restore: Option<&[Vec<String>]>, inner: impl Fn(&mut Vec<String>),
    ) {
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm((self.layout.turns - 1) as u64)]));
        if self.layout.turns == 1 {
            self.emit_turn_start(body);
            inner(body);
            return;
        }
        body.emit(Line::Label(format!("L_{tag}")));
        self.emit_turn_start(body);
        inner(body);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_k"), imm(0)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}E") }));
        body.emit(Line::scalar(Alu::SubU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        if let Some(cells) = restore {
            self.checkpoint(body, cells, false);
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}") }));
        body.emit(Line::Label(format!("L_{tag}E")));
    }

    fn turn_names(&self, prefix: &str) -> Vec<Vec<String>> {
        lane_names(prefix, self.layout.vec, self.layout.turn)
    }

    /// Each span's map to the scratch's maps, rows 0 and 1: its decay `prod a_t` (from one) and its last state from
    /// zero (`h = a_t h + x_t`), its tokens past the row changing neither.
    fn emit_summary(&self, body: &mut Vec<String>) {
        let (xs, as_) = (self.turn_names("%f_x"), self.turn_names("%f_a"));
        let (decay, state) = (self.lane("%f_m"), self.lane("%f_h"));
        for (m, h) in decay.iter().zip(&state) {
            body.emit(Line::scalar(Alu::MovF32, m, [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
            body.push(format!("mov.f32 {h}, {ZERO};"));
        }
        self.emit_turns(body, "S", self.layout.turns, |body| {
            self.emit_turn_loads(body, Some(&xs[..]), &as_, None);
            for i in 0..self.layout.turn as usize {
                for v in 0..self.layout.vec as usize {
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                    body.push(format!("mul.f32 {0}, {0}, {1};", decay[v], as_[v][i]));
                }
            }
        });
        self.emit_scratch_ptr(body, Scratch::Maps, MAP_ROWS, 0, None);
        emit_scratch_lanes(body, true, "%rd_sp", &decay);
        self.emit_scratch_ptr(body, Scratch::Maps, MAP_ROWS, 1, None);
        emit_scratch_lanes(body, true, "%rd_sp", &state);
    }

    /// The backward's map of each span to the scratch's maps, rows 0 and 1: its decay `prod a_t` and its carry out
    /// from zero, `a_{t0} q_{t0}`, from its last token, `q = dy_t + c`, `c = a_t q`; the forward's states it needs
    /// none of (`Part::Entering`).
    fn emit_carry_summary(&self, body: &mut Vec<String>) {
        let (as_, dys) = (self.turn_names("%f_a"), self.turn_names("%f_d"));
        let (decay, carry) = (self.lane("%f_m"), self.lane("%f_q"));
        for (m, c) in decay.iter().zip(&carry) {
            body.emit(Line::scalar(Alu::MovF32, m, [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
            body.push(format!("mov.f32 {c}, {ZERO};"));
        }
        self.emit_turns_back(body, "R", None, |body| {
            self.emit_turn_loads(body, None, &as_, Some(&dys[..]));
            for i in (0..self.layout.turn as usize).rev() {
                for v in 0..self.layout.vec as usize {
                    body.push(format!("add.f32 {0}, {0}, {1};", carry[v], dys[v][i]));
                    body.push(format!("mul.f32 {0}, {0}, {1};", carry[v], as_[v][i]));
                    body.push(format!("mul.f32 {0}, {0}, {1};", decay[v], as_[v][i]));
                }
            }
        });
        self.emit_scratch_ptr(body, Scratch::Maps, MAP_ROWS, 0, None);
        emit_scratch_lanes(body, true, "%rd_sp", &decay);
        self.emit_scratch_ptr(body, Scratch::Maps, MAP_ROWS, 1, None);
        emit_scratch_lanes(body, true, "%rd_sp", &carry);
    }

    /// Each row's spans' maps in order, a program a row and a block: the forward's each span's entering states to
    /// the states, from the states entering the call, then the row's final states; the backward's each span's
    /// carries in, from the final states' cotangent, the last span's first, then the entering states' cotangent.
    /// A cell at a time, its map's decay and state rows (`MAP_ROWS`).
    fn emit_join(&self, body: &mut Vec<String>) {
        let width = self.spec.width();
        let (value, decay, written) = (self.cells("%f_h"), self.cells("%f_m"), self.cells("%f_r"));
        let entering = if self.backward { Part::FinalBar } else { Part::State };
        self.emit_row_ptr(body, entering.register());
        self.emit_cells_run(body, false, &value, "%p_live");
        let (first, step) = if self.backward { (self.layout.spans - 1, "sub") } else { (0, "add") };
        body.push(format!("mov.u32 %r_s, {first};"));
        body.emit(Line::Label("L_J".into()));
        for (n, (value, (decay, written))) in value.iter().zip(decay.iter().zip(&written)).enumerate() {
            let n = n as u32;
            self.emit_scratch_ptr(body, Scratch::States, width, n, Some("%r_s"));
            emit_scratch_lanes(body, true, "%rd_sp", value);
            self.emit_map_ptr(body, MAP_ROWS * width, n, "%r_s");
            emit_scratch_lanes(body, false, "%rd_sp", decay);
            self.emit_map_ptr(body, MAP_ROWS * width, width + n, "%r_s");
            emit_scratch_lanes(body, false, "%rd_sp", written);
            for ((value, decay), written) in value.iter().zip(decay).zip(written) {
                body.push(format!("fma.rn.f32 {value}, {decay}, {value}, {written};"));
            }
        }
        if self.backward {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_s"), imm(0)]));
        } else {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_s"), imm((self.layout.spans - 1) as u64)]));
        }
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_JE".into() }));
        body.push(format!("{step}.u32 %r_s, %r_s, 1;"));
        body.emit(Line::instruction(Typed::Bra { target: "L_J".into() }));
        body.emit(Line::Label("L_JE".into()));
        self.emit_row_ptr(body, Part::Row.register());
        self.emit_cells_run(body, true, &value, "%p_live");
    }

    /// The span's entering cells into `cells`: the forward's states, the join's (`WalkScratch` states) or the
    /// call's where the row is one span, and the backward's, the forward's entering states (`Part::Entering`), a
    /// forked row's zero; or (`carry`) the backward's carries in, the join's or the final states' cotangent where
    /// the row is one span.
    fn emit_entering(&self, body: &mut Vec<String>, cells: &[Vec<String>], carry: bool) {
        if self.spec.slots().is_some() && !carry {
            // A forked row opens from zero states, its documents taking theirs up from the table (`WalkSlots`).
            for cell in cells.concat() {
                body.push(format!("mov.f32 {cell}, {ZERO};"));
            }
        } else if self.backward && !carry {
            self.emit_entering_ptr(body, Part::Entering.register(), self.spec.width());
            self.emit_cells_run(body, false, cells, "%p_live");
        } else if self.layout.spans > 1 {
            for (n, lanes) in cells.iter().enumerate() {
                self.emit_scratch_ptr(body, Scratch::States, self.spec.width(), n as u32, Some("%r_span"));
                emit_scratch_lanes(body, false, "%rd_sp", lanes);
            }
        } else {
            let part = if carry { Part::FinalBar } else { Part::State };
            self.emit_row_ptr(body, part.register());
            self.emit_cells_run(body, false, cells, "%p_live");
        }
    }

    /// `%rd_ptr`: the program's span's first value at its row and the thread's first channel in a `[B, spans, C,
    /// cells]` fp32 tensor at `base` (`entering`, `width` cells; a selective scan's span's shares of its
    /// gradients).
    fn emit_entering_ptr(&self, body: &mut Vec<String>, base: &str, cells: u32) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), imm(self.layout.spans as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_span")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(self.spec.channels as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_c")]));
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm((4 * cells) as u64), vreg_op(base)]));
    }

    /// Each token's state from the span's entering one, written in `x`'s dtype, and that entering state to
    /// `entering` (the backward's); a row of one span's last, the final state.
    fn emit_walk(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        let (xs, as_) = (self.turn_names("%f_x"), self.turn_names("%f_a"));
        let state = self.lane("%f_h");
        self.emit_entering(body, std::slice::from_ref(&state), false);
        self.emit_entering_ptr(body, Part::Entering.register(), 1);
        emit_lanes_store(body, &state, ReductionIoDType::F32, "%p_live");
        self.emit_turns(body, "W", self.layout.turns, |body| {
            let turn = self.layout.turn as usize;
            self.emit_turn_loads(body, Some(&xs[..]), &as_, None);
            emit_turn_base_el(body, "%r_tk", spec.channels, "%rd_c");
            for i in 0..turn {
                for v in 0..self.layout.vec as usize {
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                }
                self.emit_token(body, i as u32);
                emit_el_ptr(body, Part::Tokens.register(), spec.io_dtype.element_bytes());
                emit_lanes_store(body, &state, spec.io_dtype, "%p_ld");
                if i + 1 < turn {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(spec.channels as u64)]));
                }
            }
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            emit_lanes_store(body, &state, ReductionIoDType::F32, "%p_live");
        }
    }

    /// Each token's gradients from its span's last. Replay the entering state of each turn, reconstruct the
    /// states of its tokens and walk them back: `q = dy_t + c` its write's gradient, `(q h_{t-1}) a_t` its decay's (a
    /// grouped backward's its group's sum, `grouped`), `c = a_t q` carried on, from the span's carry in; a row of one
    /// span's carry out, the entering state's cotangent.
    fn emit_walk_back(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        let (vec, turn) = (self.layout.vec as usize, self.layout.turn as usize);
        let (xs, as_, dys) = (self.turn_names("%f_x"), self.turn_names("%f_a"), self.turn_names("%f_d"));
        let (state, carry, grad) = (self.lane("%f_h"), self.lane("%f_q"), self.lane("%f_r"));
        let grouped = self.layout.groups > 0;
        if grouped {
            self.emit_group_places(body);
        }
        self.emit_entering(body, std::slice::from_ref(&state), false);
        self.replay(body, std::slice::from_ref(&state), std::slice::from_ref(&carry), |body| {
            self.emit_turn_loads(body, Some(&xs[..]), &as_, None);
            for i in 0..turn {
                for v in 0..vec {
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                }
            }
        }, |body| {
            self.emit_turn_loads(body, Some(&xs[..]), &as_, Some(&dys[..]));
            // The turn's states recomputed, each token's entering one where its write was.
            for i in 0..turn {
                for v in 0..vec {
                    body.push(format!("mov.f32 %f_w, {};", state[v]));
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                    body.push(format!("mov.f32 {}, %f_w;", xs[v][i]));
                }
            }
            if !grouped {
                emit_turn_base_el(body, "%r_tk", spec.channels, "%rd_c");
                if turn > 1 {
                    body.push(format!("add.u64 %rd_el, %rd_el, {};", u64::from((turn - 1) as u32) * u64::from(spec.channels)));
                }
            }
            for i in (0..turn).rev() {
                for v in 0..vec {
                    body.push(format!("add.f32 {0}, {0}, {1};", carry[v], dys[v][i]));
                    body.push(format!("mul.f32 {}, {}, {};", grad[v], carry[v], xs[v][i]));
                    body.push(format!("mul.f32 {0}, {0}, {1};", grad[v], as_[v][i]));
                }
                self.emit_token(body, i as u32);
                if grouped {
                    emit_token_ptr(body, Part::Tokens.register(), "%r_t", spec.channels, "%rd_c", spec.io_dtype.element_bytes());
                } else {
                    emit_el_ptr(body, Part::Tokens.register(), spec.io_dtype.element_bytes());
                }
                emit_lanes_store(body, &carry, spec.io_dtype, "%p_ld");
                if grouped {
                    self.emit_share(body, &grad, i as u32);
                } else {
                    emit_el_ptr(body, "%rd_dg", spec.gate_dtype.element_bytes());
                    emit_lanes_store(body, &grad, spec.gate_dtype, "%p_ld");
                    if i > 0 {
                        body.emit(Line::scalar(Alu::SubU64, "%rd_el", [vreg_op("%rd_el"), imm(spec.channels as u64)]));
                    }
                }
                for v in 0..vec {
                    body.push(format!("mul.f32 {0}, {0}, {1};", carry[v], as_[v][i]));
                }
            }
            if grouped {
                self.emit_group_sums(body);
            }
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            emit_lanes_store(body, &carry, ReductionIoDType::F32, "%p_live");
        }
    }

    fn registers(&self) -> Vec<crate::codegen::ir::PtxRegDecl> {
        let mut f32_names: Vec<String> = ["%f_w"].map(String::from).to_vec();
        for prefix in ["%f_h", "%f_m", "%f_q", "%f_r"] {
            f32_names.extend(self.cells(prefix).concat());
        }
        let mut u32_names: Vec<String> = [
            "%r_B", "%r_T", "%r_C", "%r_tid", "%r_b", "%r_span", "%r_blk", "%r_t0", "%r_c", "%r_k", "%r_tk", "%r_t",
            "%r_s", "%r_first", "%r_gc",
        ]
        .map(String::from)
        .to_vec();
        let mut pred_names: Vec<String> =
            ["%p_live", "%p_tok", "%p_ld", "%p_first", "%p_more", "%p_done"].map(String::from).to_vec();
        let mut u64_names: Vec<String> =
            ["%rd_row", "%rd_c", "%rd_gc", "%rd_prog", "%rd_lane", "%rd_el", "%rd_k", "%rd_ptr", "%rd_sp"]
                .map(String::from)
                .to_vec();
        if self.layout.groups > 0 {
            self.group_registers(&mut pred_names, &mut u32_names, &mut f32_names);
        }
        if self.spec.kind == WalkKind::Wkv4 {
            self.wkv_registers(&mut pred_names, &mut u32_names, &mut f32_names);
        } else if self.spec.selective() {
            self.selective_registers(&mut pred_names, &mut u32_names, &mut u64_names, &mut f32_names);
        } else {
            for names in [self.turn_names("%f_x"), self.turn_names("%f_a"), self.turn_names("%f_d")] {
                f32_names.extend(names.concat());
            }
        }
        for part in self.buffers.args.iter().chain(&self.buffers.rets) {
            u64_names.push(part.register().into());
        }
        for (buffer, _) in &self.buffers.scratch {
            u64_names.push(buffer.register().into());
        }
        lane_registers(pred_names, u32_names, u64_names, f32_names)
    }
}

/// A channel walk's launches run on the PTX machine on `facts`: its forward (`operands` the composite's,
/// `[x, g, state, starts?]`) or its backward (`[x, g, state, starts?, dy, dfinal]`), each launch's buffers bound as
/// the composite binds them through one set of scratch buffers; the composite's results in order.
#[cfg(test)]
pub(crate) fn run_channel_walk(
    spec: &ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
    operands: Vec<Vec<u8>>,
    result_bytes: Vec<usize>,
) -> (Vec<Vec<u8>>, WalkLayout) {
    use crate::codegen::machine::launch::{ParamVal, run_ptx_grid_3d};
    let walk = emit_channel_walk_with_facts(*spec, facts, backward).unwrap();
    let mut results: Vec<Vec<u8>> = result_bytes.iter().map(|bytes| vec![0xAA; *bytes]).collect();
    let mut scratch: Vec<Vec<u8>> = walk.scratch.buffers().iter().map(|bytes| vec![0xAA; *bytes as usize]).collect();
    for launch in &walk.launches {
        let kernel = &launch.kernel;
        let grid = kernel.formal_abi.grid_rules.map(|rule| match rule {
            GridDimRule::Fixed(extent) => extent,
            other => panic!("a channel walk lies on a fixed grid: {other:?}"),
        });
        let mut buffers: Vec<Vec<u8>> = Vec::new();
        let mut params: Vec<(&str, ParamVal)> = Vec::new();
        let names: Vec<&str> = kernel.module.kernels[0].params.iter().map(|param| param.name.as_str()).collect();
        let (args, rets) = (launch.operands.len(), launch.results.len());
        for (at, index) in launch.operands.iter().enumerate() {
            params.push((names[at], ParamVal::Buf(buffers.len())));
            buffers.push(operands[*index as usize].clone());
        }
        for (at, index) in launch.results.iter().enumerate() {
            params.push((names[args + at], ParamVal::Buf(buffers.len())));
            buffers.push(results[*index as usize].clone());
        }
        for (at, index) in launch.scratch.iter().enumerate() {
            params.push((names[args + rets + at], ParamVal::Buf(buffers.len())));
            buffers.push(scratch[*index as usize].clone());
        }
        params.extend([
            ("p_batch", ParamVal::U32(spec.batch)),
            ("p_seq", ParamVal::U32(spec.seq_len)),
            ("p_channels", ParamVal::U32(spec.channels)),
        ]);
        let ran = run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &params, buffers);
        for (at, index) in launch.results.iter().enumerate() {
            results[*index as usize].clone_from(&ran.buffers[args + at]);
        }
        for (at, index) in launch.scratch.iter().enumerate() {
            scratch[*index as usize].clone_from(&ran.buffers[args + rets + at]);
        }
    }
    (results, walk.layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::machine::launch::{bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, s32_bytes};

    fn bf16(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(x))
    }

    fn spec(batch: u32, seq_len: u32, channels: u32, has_starts: bool) -> ChannelWalkSpec {
        ChannelWalkSpec {
            target_sm: TargetSm::Sm103a,
            kind: WalkKind::Diagonal,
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

    /// The diagonal recurrence's outputs, final state and, of the cotangents `dy` and `dfinal`, the gradients of
    /// `x`, `g` (each decay's, its group's channels' shares summed) and the entering state, in float64 a token at a
    /// time, a log decay serving `group` adjacent channels.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        (rows, length, channels): (usize, usize, usize),
        group: usize,
        x: &[f32],
        g: &[f32],
        state: &[f32],
        starts: Option<&[i32]>,
        dy: &[f32],
        dfinal: &[f32],
    ) -> [Vec<f64>; 5] {
        let decay = |at: usize, t: usize| -> f64 {
            if starts.is_some_and(|starts| starts[at / channels / length * length + t] != 0) {
                0.0
            } else {
                f64::from(g[at / channels * (channels / group) + at % channels / group]).exp()
            }
        };
        let (mut y, mut fin) = (vec![0.0; x.len()], vec![0.0; state.len()]);
        let (mut dx, mut dg, mut dstate) = (vec![0.0; x.len()], vec![0.0; g.len()], vec![0.0; state.len()]);
        for b in 0..rows {
            for c in 0..channels {
                let at = |t: usize| (b * length + t) * channels + c;
                let mut h = f64::from(state[b * channels + c]);
                let mut entering = vec![0.0; length];
                for t in 0..length {
                    entering[t] = h;
                    h = decay(at(t), t) * h + f64::from(x[at(t)]);
                    y[at(t)] = h;
                }
                fin[b * channels + c] = h;
                let mut carry = f64::from(dfinal[b * channels + c]);
                for t in (0..length).rev() {
                    let q = f64::from(dy[at(t)]) + carry;
                    dx[at(t)] = q;
                    dg[at(t) / channels * (channels / group) + c / group] += q * entering[t] * decay(at(t), t);
                    carry = decay(at(t), t) * q;
                }
                dstate[b * channels + c] = carry;
            }
        }
        [y, fin, dx, dg, dstate]
    }

    #[test]
    fn a_walk_spans_the_tokens_another_targets_layout_states_and_refuses_a_span_it_cannot_lay() {
        // RG-LRU's 2560 channels over four 2048-token rows on a PCIe H100 (114 multiprocessors), given the span
        // the catalog part's 132 derive: both directions planned at it, whole turns; a span not whole turns, and
        // a row of every u32 token, refused, not wrapped.
        let catalog = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let pcie = NvidiaTargetFacts { multiprocessors: 114, ..catalog };
        let mut walk = ChannelWalkSpec { target_sm: TargetSm::Sm90a, ..spec(4, 2048, 2560, true) };
        let stated = derive_walk_layout(&walk, catalog, false).unwrap();
        assert_ne!(stated.tokens, derive_walk_layout(&walk, pcie, false).unwrap().tokens);
        walk.span_tokens = stated.tokens;
        for backward in [false, true] {
            let layout = derive_walk_layout(&walk, pcie, backward).unwrap();
            assert_eq!((layout.tokens, layout.spans), (stated.tokens, stated.spans));
            assert_eq!(layout.turns * layout.turn, layout.tokens);
        }
        walk.span_tokens = stated.tokens + 1;
        assert_eq!(derive_walk_layout(&walk, pcie, false), Err(RecurrencePlanError::InvalidDimensions));
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for widest in [spec(256, u32::MAX, 2048, false), spec(1, u32::MAX, 32, false)] {
            assert_eq!(derive_walk_layout(&widest, b300, false), Err(RecurrencePlanError::InvalidDimensions));
        }
    }

    #[test]
    fn a_diagonal_walk_over_spans_documents_and_a_row_shorter_than_a_turn_is_the_float64_recurrence() {
        // HGRN's carry in bf16, its writes and log decays drawn, an entering state, packed documents, a row of
        // spans and one shorter than a turn: forward and backward on the PTX machine, each value float64's within
        // fp32's walk of bf16 inputs and its rounding to bf16; the backward from the forward's entering states. The
        // rest share a log decay among channels, its gradient their shares summed: a head's 32, its lanes' one
        // load; three, a decay a lane; a hundred, a block's two groups and its threads past them idle; 512, a
        // block's eight warps; and 2560, a group's parts over two blocks summed in a reduction of their own.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut spanned = 0;
        for (rows, length, channels, starts, group, span_tokens) in [
            (2usize, 200usize, 96usize, true, 1usize, 0),
            (1, 3, 64, false, 1, 0),
            (1, 7, 64, false, 1, 0),
            (3, 64, 32, true, 1, 0),
            (2, 200, 96, true, 32, 0),
            (1, 90, 96, false, 3, 48),
            (2, 50, 200, true, 100, 0),
            (1, 33, 1024, true, 512, 0),
            (1, 40, 2560, false, 2560, 0),
        ] {
            let walk = ChannelWalkSpec {
                gate_group: group as u32, span_tokens,
                ..spec(rows as u32, length as u32, channels as u32, starts)
            };
            let n = rows * length * channels;
            let x: Vec<f32> = (0..n).map(|i| bf16((((i * 7 + 3) % 23) as f32 - 11.0) * 0.05)).collect();
            let g: Vec<f32> = (0..n / group).map(|i| bf16(-(((i * 5 + 1) % 13) as f32) * 0.04)).collect();
            let state: Vec<f32> = (0..rows * channels).map(|i| (((i * 3 + 2) % 11) as f32 - 5.0) * 0.1).collect();
            let docs: Vec<i32> = (0..rows * length).map(|i| i32::from(i % length % 37 == 5)).collect();
            let dy: Vec<f32> = (0..n).map(|i| bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.03)).collect();
            let dfinal: Vec<f32> = (0..rows * channels).map(|i| (((i * 13 + 4) % 19) as f32 - 9.0) * 0.02).collect();
            let want =
                reference((rows, length, channels), group, &x, &g, &state, starts.then_some(&docs[..]), &dy, &dfinal);
            let mut operands = vec![bf16_bytes(&x), bf16_bytes(&g), f32_bytes(&state)];
            if starts {
                operands.push(s32_bytes(&docs));
            }
            let spans = derive_walk_layout(&walk, b300, false).unwrap().spans as usize;
            let entering_bytes = rows * spans * channels * 4;
            let (forward, layout) = run_channel_walk(
                &walk,
                b300,
                false,
                operands.clone(),
                vec![n * 2, rows * channels * 4, entering_bytes],
            );
            spanned += usize::from(layout.spans > 1);
            // The backward's operands: the state's place the forward's entering states, then the cotangents.
            operands[2].clone_from(&forward[2]);
            operands.extend([bf16_bytes(&dy), f32_bytes(&dfinal)]);
            let (backward, back_layout) =
                run_channel_walk(&walk, b300, true, operands, vec![n * 2, n / group * 2, rows * channels * 4]);
            if back_layout.turns <= 2 {
                let scratch = walk_scratch(&walk, &back_layout, true).unwrap();
                assert_eq!(scratch.checkpoints_bytes, 0, "{scratch:?}");
            }
            assert_eq!((back_layout.spans, back_layout.tokens), (layout.spans, layout.tokens));
            assert!(layout.tokens.is_multiple_of(back_layout.turn), "{layout:?} {back_layout:?}");
            let got = [
                read_bf16s(&forward[0]),
                read_f32s(&forward[1]),
                read_bf16s(&backward[0]),
                read_bf16s(&backward[1]),
                read_f32s(&backward[2]),
            ];
            for (name, (got, want)) in ["y", "final", "dx", "dg", "dstate"].iter().zip(got.iter().zip(&want)) {
                let scale = want.iter().fold(1.0f64, |most, v| most.max(v.abs()));
                for (i, (g, r)) in got.iter().zip(want).enumerate() {
                    assert!((f64::from(*g) - r).abs() <= 1e-2 * scale, "{rows}x{length}x{channels}: {name}[{i}] {g} != {r}");
                }
            }
        }
        assert!(spanned >= 1, "a row walked in spans");
    }

    #[test]
    fn a_diagonal_walk_at_a_training_shape_certifies_on_its_whole_grid() {
        // RG-LRU's carry over 4096-token rows of 2560 channels, forward and backward, its decays a channel's, a
        // head's of 128 and one serving them all, whose backward sums its parts' partials in a launch of its own:
        // each launch's scratch proven on its grid whole by its addresses' affine form (`machine::affine`).
        // Each walk certified on a thread of its own: the six take every core, not one after another.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let grouped = |group| ChannelWalkSpec { gate_group: group, ..spec(8, 4096, 2560, true) };
        std::thread::scope(|scope| {
            for (each, launches) in [(grouped(1), [3, 3]), (grouped(128), [3, 3]), (grouped(2560), [3, 4])] {
                for (backward, launches) in [false, true].into_iter().zip(launches) {
                    scope.spawn(move || {
                        let walk = emit_channel_walk_with_facts(each, b300, backward).unwrap();
                        assert_eq!(walk.launches.len(), launches, "{:?}", walk.layout);
                    });
                }
            }
        });
    }
}
