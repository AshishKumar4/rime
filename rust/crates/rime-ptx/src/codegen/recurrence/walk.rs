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
//! zero, `a_{t0} q_{t0}`, its join each span's carry in, and its walk back recomputes each turn's states from the
//! checkpoint its walk forward from the span's entering state (the forward's) left in the scratch. A decay may
//! serve a group of adjacent channels (`gate_group`, a head's), its gradient written a channel's.
//!
//! Every launch walks the same whole turns, a token past the row's (the last span's) its decay one and its write
//! and its output's gradient zero; a launch's scratch rows are its program's, written by unguarded vector stores,
//! so each scratch address is affine in the program and every program writes its rows whole (`machine::affine`).
//! Every value is fp32, a token's decay one `ex2`, each state one `fma`.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::lanes::{
    LaneLaunch, emit_lanes_load, emit_lanes_store, emit_scratch_lanes, emit_token_ptr, lane_names, lane_registers,
    plan_lane_kernel,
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
}

/// Complete specification of a channel walk, forward or backward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelWalkSpec {
    pub target_sm: TargetSm,
    pub kind: WalkKind,
    /// The writes' dtype (`x`), the outputs' and the writes' gradient's.
    pub io_dtype: ReductionIoDType,
    /// The log decays' dtype (`g`) and their gradient's.
    pub gate_dtype: ReductionIoDType,
    /// The adjacent channels one log decay serves, `g [B, T, C / gate_group]` (a head's channels sharing its
    /// decay; one, each channel its own); the backward's `dg` stays a channel's, `[B, T, C]`.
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

/// A channel walk's program layout (`derive_walk_layout`): `threads` a program, `vec` adjacent channels a thread,
/// the channels in `blocks` blocks of `threads vec`, every row's tokens in `spans` spans of `tokens`, each `turns`
/// turns of `turn` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkLayout {
    pub threads: u32,
    pub vec: u32,
    pub blocks: u32,
    pub tokens: u32,
    pub spans: u32,
    pub turn: u32,
    pub turns: u32,
}

impl WalkLayout {
    /// The bytes of a program's scratch row: its block's channels, fp32.
    fn row_bytes(&self) -> u64 {
        u64::from(self.threads) * u64::from(self.vec) * 4
    }
}

/// A walk's scalar registers at its peak: addresses, counters and the transfers' temporaries.
const WALK_SCALARS: u32 = 40;

/// The program layout of `spec` on `facts` (`WalkLayout`), the backward's where `backward`: `vec` the narrowest
/// adjacent channels a thread whose warp's transfer fills an L1 line (two 16-bit channels, one fp32) and which
/// divides the channels, else one; a program whole warps, at most four, as few as the channels take; a turn the
/// most tokens, a power of two, whose loads (the writes and decays, and the backward's output gradients) a
/// thread's share of the register file holds beside its scalars; as many spans a row as fill the target's
/// multiprocessors at that residency, each whole turns, or the spans of `spec.span_tokens` where it states them
/// (another target's layout, whose turns are this one's: they read the family's register file, not its count).
pub fn derive_walk_layout(
    spec: &ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<WalkLayout, RecurrencePlanError> {
    let (rows, length, channels) = (spec.batch, spec.seq_len, spec.channels);
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if rows == 0 || length == 0 || channels == 0 || spec.gate_group == 0 || !channels.is_multiple_of(spec.gate_group) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let filling = (128 / (32 * spec.io_dtype.element_bytes())).max(1);
    let vec = if channels.is_multiple_of(filling) { filling } else { 1 };
    let threads = channels.div_ceil(vec).div_ceil(32).clamp(1, 4) * 32;
    let blocks = channels.div_ceil(threads * vec);
    // The rows lie along the grid's first axis, a row's spans along its second and their blocks along its third.
    if blocks > CUDA_MAX_GRID_YZ || rows > CUDA_MAX_GRID_X {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    // A thread's share of the register file at three eighths of the multiprocessor's resident threads (the
    // residency a walk's loads want in flight); a turn's token a register a channel for each value it loads.
    let budget = facts.block_registers / (facts.resident_threads * 3 / 8).max(1);
    let turn_of = |loads: u32| {
        let room = budget.saturating_sub(WALK_SCALARS) / (loads * vec);
        if room >= 2 { 1 << room.ilog2() } else { 1 }
    };
    // The forward's turn sets both directions' spans and their tokens: the backward's turn, a power of two no
    // wider (it loads the output gradients too), divides them, so its spans' entering states are the forward's
    // (`Part::Entering`).
    let forward_turn = turn_of(2);
    let turn = if backward { turn_of(3) } else { forward_turn };
    let registers = 2 * vec * forward_turn + WALK_SCALARS;
    let resident = (facts.block_registers / (threads * registers)).clamp(1, (facts.resident_threads / threads).max(1));
    let tokens = if spec.span_tokens == 0 {
        let wanted = facts.multiprocessors.max(1).saturating_mul(resident);
        let spans_wanted = wanted.div_ceil(blocks.saturating_mul(rows)).max(1);
        let fewest = length.div_ceil(CUDA_MAX_GRID_YZ);
        let least = length.div_ceil(spans_wanted).max(fewest);
        least.checked_next_multiple_of(forward_turn).ok_or(RecurrencePlanError::InvalidDimensions)?
    } else if spec.span_tokens.is_multiple_of(forward_turn) {
        spec.span_tokens
    } else {
        return Err(RecurrencePlanError::InvalidDimensions);
    };
    let spans = length.div_ceil(tokens);
    // A row's spans lie along the grid's second axis; a token's position is a `u32` register: the last span's
    // furthest, past the row, too.
    if spans > CUDA_MAX_GRID_YZ || u64::from(spans) * u64::from(tokens) > u64::from(u32::MAX) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok(WalkLayout { threads, vec, blocks, tokens, spans, turn, turns: tokens / turn })
}

/// A channel walk's scratch buffers' bytes (`walk_scratch`), each a row a program's of its block's `threads vec`
/// channels, fp32, a lane past the channels zero: each span's map, `[B spans blocks, MAP_ROWS, threads vec]`, its
/// decay and the forward's last state from zero or the backward's carry out from zero; each span's entering value,
/// `[B blocks spans, threads vec]` (a join program's spans in turn), the forward's state or the backward's carry
/// in; and the backward's checkpoints, `[B spans blocks, turns, threads vec]`, each turn's entering state. A
/// buffer a walk takes none of is zero bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkScratch {
    pub maps_bytes: u64,
    pub states_bytes: u64,
    pub checkpoints_bytes: u64,
}

impl WalkScratch {
    /// The nonzero buffers' bytes in order: the composite's scratch buffers.
    pub fn buffers(&self) -> Vec<u64> {
        [self.maps_bytes, self.states_bytes, self.checkpoints_bytes].into_iter().filter(|bytes| *bytes != 0).collect()
    }
}

/// The scratch a walk of `layout` takes (`WalkScratch`), every size checked.
pub fn walk_scratch(spec: &ChannelWalkSpec, layout: &WalkLayout, backward: bool) -> Result<WalkScratch, RecurrencePlanError> {
    let programs = u64::from(spec.batch) * u64::from(layout.spans) * u64::from(layout.blocks);
    let bytes = |rows: u64| {
        programs.checked_mul(rows).and_then(|n| n.checked_mul(layout.row_bytes())).ok_or(RecurrencePlanError::InvalidDimensions)
    };
    let joined = layout.spans > 1;
    Ok(WalkScratch {
        maps_bytes: if joined { bytes(u64::from(MAP_ROWS))? } else { 0 },
        states_bytes: if joined { bytes(1)? } else { 0 },
        checkpoints_bytes: if backward { bytes(u64::from(layout.turns))? } else { 0 },
    })
}

/// A summary's map rows a span: its decay `prod a_t`, then the forward's last state from zero or the backward's
/// carry out from zero.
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

/// A buffer a walk launch reads or writes, by its part in the composite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// `x [B, T, C]` (the writes), operand 0.
    Writes,
    /// `g [B, T, C]` (the log decays), operand 1.
    Gates,
    /// `state [B, C]` fp32 (the state entering), the forward's operand 2.
    State,
    /// `entering [B, spans, C]` fp32, each span's entering state: the forward's result 2, written as its walk
    /// reads it, and the backward's operand 2, its walk's states recomputed from it.
    Entering,
    /// `starts [B, T]` S32, operand 3 where the walk has them.
    Starts,
    /// `dy [B, T, C]` (the outputs' cotangent), the backward's operand after the starts.
    OutputsBar,
    /// `dfinal [B, C]` fp32 (the final state's cotangent), the backward's last operand.
    FinalBar,
    /// `y [B, T, C]`, the forward's result 0; or `dx`, the backward's.
    Tokens,
    /// `final [B, C]` fp32, the forward's result 1; or `dstate`, the backward's result 2.
    Row,
    /// `dg [B, T, C]`, each channel's share of its decay's gradient, the backward's result 1.
    GatesBar,
}

impl Part {
    fn param(self) -> &'static str {
        match self {
            Part::Writes => "p_x",
            Part::Gates => "p_g",
            Part::State => "p_state",
            Part::Entering => "p_entering",
            Part::Starts => "p_starts",
            Part::OutputsBar => "p_dy",
            Part::FinalBar => "p_dfinal",
            Part::Tokens => "p_out",
            Part::Row => "p_row",
            Part::GatesBar => "p_dg",
        }
    }

    fn register(self) -> &'static str {
        match self {
            Part::Writes => "%rd_x",
            Part::Gates => "%rd_g",
            Part::State => "%rd_state",
            Part::Entering => "%rd_entering",
            Part::Starts => "%rd_starts",
            Part::OutputsBar => "%rd_dy",
            Part::FinalBar => "%rd_dfinal",
            Part::Tokens => "%rd_out",
            Part::Row => "%rd_row_out",
            Part::GatesBar => "%rd_dg",
        }
    }

    /// Its index among the composite's operands, an operand's; or among its results, a result's: the forward's
    /// `y`, `final` and `entering`, the backward's `dx`, `dg` and `dstate`.
    fn binding(self, spec: &ChannelWalkSpec, backward: bool) -> u32 {
        let starts = u32::from(spec.has_starts);
        match self {
            Part::Writes | Part::Tokens => 0,
            Part::Gates | Part::GatesBar => 1,
            Part::State | Part::Entering => 2,
            Part::Starts => 3,
            Part::OutputsBar => 3 + starts,
            Part::FinalBar => 4 + starts,
            Part::Row => 1 + u32::from(backward),
        }
    }

    fn buffer(self, spec: &ChannelWalkSpec, layout: &WalkLayout) -> FormalBufferSpec {
        let d_any = DimConstraint::AnyPos;
        let (rows, tokens, channels) =
            (DimConstraint::Fixed(spec.batch.into()), DimConstraint::Fixed(spec.seq_len.into()), DimConstraint::Fixed(spec.channels.into()));
        let tokened = |dtype: ReductionIoDType, width: u32| FormalBufferSpec {
            dtype_mask: dtype_bit(io_to_buffer_dtype(dtype)),
            rank: Some(3),
            dims: [rows, tokens, DimConstraint::Fixed(width.into()), d_any, d_any],
            same_dtype_as_arg: None,
        };
        let row = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(2),
            dims: [rows, channels, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        };
        match self {
            Part::Writes | Part::OutputsBar | Part::Tokens => tokened(spec.io_dtype, spec.channels),
            Part::Gates => tokened(spec.gate_dtype, spec.channels / spec.gate_group),
            Part::GatesBar => tokened(spec.gate_dtype, spec.channels),
            Part::State | Part::FinalBar | Part::Row => row,
            Part::Entering => FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::F32),
                rank: Some(3),
                dims: [rows, DimConstraint::Fixed(layout.spans.into()), channels, d_any, d_any],
                same_dtype_as_arg: None,
            },
            Part::Starts => FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::S32),
                rank: Some(2),
                dims: [rows, tokens, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            },
        }
    }
}

/// A scratch buffer a launch takes, by its part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scratch {
    Maps,
    States,
    Checkpoints,
}

impl Scratch {
    fn param(self) -> &'static str {
        match self {
            Scratch::Maps => "p_maps",
            Scratch::States => "p_states",
            Scratch::Checkpoints => "p_checkpoints",
        }
    }

    fn register(self) -> &'static str {
        match self {
            Scratch::Maps => "%rd_maps",
            Scratch::States => "%rd_states",
            Scratch::Checkpoints => "%rd_checkpoints",
        }
    }

    fn bytes(self, scratch: &WalkScratch) -> u64 {
        match self {
            Scratch::Maps => scratch.maps_bytes,
            Scratch::States => scratch.states_bytes,
            Scratch::Checkpoints => scratch.checkpoints_bytes,
        }
    }

    /// Its index among the composite's scratch buffers, the nonzero ones in order (`WalkScratch::buffers`).
    fn binding(self, scratch: &WalkScratch) -> u32 {
        let before: &[u64] = match self {
            Scratch::Maps => &[],
            Scratch::States => &[scratch.maps_bytes],
            Scratch::Checkpoints => &[scratch.maps_bytes, scratch.states_bytes],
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
    let joined = layout.spans > 1;
    let starts = spec.has_starts.then_some(Part::Starts);
    // The parts a launch reads: `x` where it walks the states (a backward's summary walks its carry alone), the
    // decays, each span's entering state (`entering`, the backward's, or the call's `state` where the forward is
    // one span), the documents and the backward's output gradients.
    let reads = |writes: bool, entering: Option<Part>, extra: &[Part]| -> Vec<Part> {
        writes
            .then_some(Part::Writes)
            .into_iter()
            .chain([Part::Gates])
            .chain(entering)
            .chain(starts)
            .chain(backward.then_some(Part::OutputsBar))
            .chain(extra.iter().copied())
            .collect()
    };
    let spread = [spec.batch, layout.spans, layout.blocks];
    let rowwise = [spec.batch, 1, layout.blocks];
    match (backward, stage) {
        (_, WalkStage::Summary) => {
            Buffers { args: reads(!backward, None, &[]), rets: Vec::new(), scratch: vec![(Scratch::Maps, true)], grid: spread }
        }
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
            args: reads(true, None, &[]),
            rets: vec![Part::Tokens, Part::Entering],
            scratch: vec![(Scratch::States, false)],
            grid: spread,
        },
        (false, WalkStage::Walk) => Buffers {
            args: reads(true, Some(Part::State), &[]),
            rets: vec![Part::Tokens, Part::Row, Part::Entering],
            scratch: Vec::new(),
            grid: spread,
        },
        (true, WalkStage::Walk) if joined => Buffers {
            args: reads(true, Some(Part::Entering), &[]),
            rets: vec![Part::Tokens, Part::GatesBar],
            scratch: vec![(Scratch::States, false), (Scratch::Checkpoints, true)],
            grid: spread,
        },
        (true, WalkStage::Walk) => Buffers {
            args: reads(true, Some(Part::Entering), &[Part::FinalBar]),
            rets: vec![Part::Tokens, Part::GatesBar, Part::Row],
            scratch: vec![(Scratch::Checkpoints, true)],
            grid: spread,
        },
    }
}

/// The stages of a walk of `layout`: one walk, or the summary, the join and the walk.
fn stages(layout: &WalkLayout) -> &'static [WalkStage] {
    if layout.spans > 1 { &[WalkStage::Summary, WalkStage::Join, WalkStage::Walk] } else { &[WalkStage::Walk] }
}

/// A planned walk launch: its plan, its buffers and its bindings.
struct PlannedStage {
    planned: PlannedRecurrenceKernel,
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
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let role = match stage {
        WalkStage::Summary => "summary",
        WalkStage::Join => "join",
        WalkStage::Walk => "walk",
    };
    let mut kernel_name = format!(
        "rime_rec_diagonal_{}{role}_{}_g{}_t{}_v{}_n{}x{}_r{}_l{}_c{}",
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
    kernel_name.push('_');
    kernel_name.push_str(arch);

    let mut params = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut operands = Vec::new();
    let mut results = Vec::new();
    for part in &buffers.args {
        params.push(PtxParam { name: part.param().into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(part.buffer(spec, layout));
        operands.push(part.binding(spec, backward));
    }
    for part in &buffers.rets {
        params.push(PtxParam { name: part.param().into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(part.buffer(spec, layout));
        results.push(part.binding(spec, backward));
    }
    let mut scratch_specs = Vec::new();
    let mut scratch_bindings = Vec::new();
    for (index, (buffer, writes)) in buffers.scratch.iter().enumerate() {
        params.push(PtxParam { name: buffer.param().into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::Scratch(index as u8));
        scalar_rules.push(ScalarParamRule::Any);
        scratch_specs.push(FormalScratchSpec::fixed(16, buffer.bytes(scratch), !writes, *writes));
        scratch_bindings.push(buffer.binding(scratch));
    }
    for (name, value) in [("p_batch", spec.batch), ("p_seq", spec.seq_len), ("p_channels", spec.channels)] {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::Fixed(value));
    }
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs,
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [layout.threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: buffers.grid.map(GridDimRule::Fixed),
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let launch = LaneLaunch {
        dtype: spec.io_dtype.to_mma_dtype(),
        threads: layout.threads,
        smem_bytes: 0,
        uses_pdl: spec.uses_pdl,
    };
    let planned = plan_lane_kernel(spec.target_sm, facts, launch, kernel_name, params, formal_abi)?;
    Ok(PlannedStage { planned, buffers, operands, results, scratch: scratch_bindings })
}

/// A walk's layout, scratch and each launch planned.
type PlannedWalk = (WalkLayout, WalkScratch, Vec<(WalkStage, PlannedStage)>);

/// The walk's layout, scratch and each launch planned.
fn planned_walk(spec: &ChannelWalkSpec, facts: NvidiaTargetFacts, backward: bool) -> Result<PlannedWalk, RecurrencePlanError> {
    let layout = derive_walk_layout(spec, facts, backward)?;
    let scratch = walk_scratch(spec, &layout, backward)?;
    let launches = stages(&layout)
        .iter()
        .map(|&stage| plan_stage(spec, facts, &layout, &scratch, backward, stage).map(|planned| (stage, planned)))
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
/// optional `starts`, `dy [B, T, C]` and `dfinal [B, C]` fp32 to `dx` in `x`'s dtype, `dg [B, T, C]` in `g`'s and
/// `dstate [B, C]` fp32): its launches in order, each certified with its bindings, and its scratch.
pub fn emit_channel_walk_with_facts(
    spec: ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<ChannelWalk<GeneratedKernel>, EmitError<RecurrencePlanError>> {
    let (layout, scratch, launches) = planned_walk(&spec, facts, backward)?;
    let mut emitted = Vec::with_capacity(launches.len());
    for (stage, planned) in launches {
        let body = WalkBody { spec: &spec, layout: &layout, buffers: &planned.buffers, backward };
        let (body, reg_decls) = body.emit(stage);
        let kernel = finalize_planned_recurrence_kernel(
            Emitter::ChannelWalk,
            facts,
            planned.planned,
            1,
            None,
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

/// A walk launch's body being emitted.
struct WalkBody<'a> {
    spec: &'a ChannelWalkSpec,
    layout: &'a WalkLayout,
    buffers: &'a Buffers,
    backward: bool,
}

impl WalkBody<'_> {
    fn lane(&self, prefix: &str) -> Vec<String> {
        (0..self.layout.vec).map(|v| format!("{prefix}{v}")).collect()
    }

    fn emit(&self, stage: WalkStage) -> (Vec<String>, Vec<crate::codegen::ir::PtxRegDecl>) {
        let mut body = Vec::with_capacity(512);
        body.push(format!("// Stage 4 channel walk: the diagonal recurrence's {stage:?}"));
        if self.spec.uses_pdl {
            body.push("griddepcontrol.wait;".into());
        }
        self.emit_program(&mut body);
        match (stage, self.backward) {
            (WalkStage::Summary, false) => self.emit_summary(&mut body),
            (WalkStage::Summary, true) => self.emit_carry_summary(&mut body),
            (WalkStage::Join, _) => self.emit_join(&mut body),
            (WalkStage::Walk, false) => self.emit_walk(&mut body),
            (WalkStage::Walk, true) => self.emit_walk_back(&mut body),
        }
        if self.spec.uses_pdl {
            body.push("griddepcontrol.launch_dependents;".into());
        }
        body.push("ret;".into());
        (body, self.registers())
    }

    /// The program's pointers, scalars, row, span and block; `%r_t0` its span's first token, `%rd_row` `b T`; the
    /// thread's first channel `%r_c` (`%rd_c`), `%p_live` whether it lies in the call; `%rd_prog` the program's place
    /// among the programs, `(b spans + span) blocks + blk`, and `%rd_lane` its thread's lanes' bytes into a scratch
    /// row. Nothing branches before the scratch is reached, so its addresses are affine in the program.
    fn emit_program(&self, body: &mut Vec<String>) {
        let layout = self.layout;
        for part in self.buffers.args.iter().chain(&self.buffers.rets) {
            body.push(format!("ld.param.u64 {}, [{}];", part.register(), part.param()));
            body.push(format!("cvta.to.global.u64 {0}, {0};", part.register()));
        }
        for (buffer, _) in &self.buffers.scratch {
            body.push(format!("ld.param.u64 {}, [{}];", buffer.register(), buffer.param()));
            body.push(format!("cvta.to.global.u64 {0}, {0};", buffer.register()));
        }
        body.push("ld.param.u32 %r_B, [p_batch];".into());
        body.push("ld.param.u32 %r_T, [p_seq];".into());
        body.push("ld.param.u32 %r_C, [p_channels];".into());
        body.push("mov.u32 %r_tid, %tid.x;".into());
        body.push("mov.u32 %r_b, %ctaid.x;".into());
        body.push("mov.u32 %r_span, %ctaid.y;".into());
        body.push("mov.u32 %r_blk, %ctaid.z;".into());
        body.push(format!("mul.lo.u32 %r_t0, %r_span, {};", layout.tokens));
        body.push("mul.wide.u32 %rd_row, %r_b, %r_T;".into());
        body.push(format!("mad.lo.u32 %r_c, %r_blk, {}, %r_tid;", layout.threads));
        body.push(format!("mul.lo.u32 %r_c, %r_c, {};", layout.vec));
        body.push("setp.lt.u32 %p_live, %r_c, %r_C;".into());
        body.push("cvt.u64.u32 %rd_c, %r_c;".into());
        body.push(format!("mul.wide.u32 %rd_prog, %r_b, {};", layout.spans));
        body.push("cvt.u64.u32 %rd_el, %r_span;".into());
        body.push("add.u64 %rd_prog, %rd_prog, %rd_el;".into());
        body.push(format!("mul.lo.u64 %rd_prog, %rd_prog, {};", layout.blocks));
        body.push("cvt.u64.u32 %rd_el, %r_blk;".into());
        body.push("add.u64 %rd_prog, %rd_prog, %rd_el;".into());
        body.push(format!("mul.wide.u32 %rd_lane, %r_tid, {};", layout.vec * 4));
    }

    /// `%rd_ptr`: a `[B, C]` fp32 row's element at the program's row and the thread's first channel.
    fn emit_row_ptr(&self, body: &mut Vec<String>, base: &str) {
        body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", self.spec.channels));
        body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
        body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, 4, {base};"));
    }

    /// `%rd_sp`: the thread's lanes of row `row` (an immediate) of the program's `rows` rows in `scratch`, laid as
    /// `WalkScratch` lays it, the program `%rd_prog`'s (`spread`) or, a join program's spans in turn, span `span`
    /// (a u32 register) of the row's block's (`[B blocks spans, rows]`).
    fn emit_scratch_ptr(&self, body: &mut Vec<String>, scratch: Scratch, rows: u32, row: u32, span: Option<&str>) {
        let row_bytes = self.layout.row_bytes();
        match span {
            None => body.push(format!("mul.lo.u64 %rd_el, %rd_prog, {};", u64::from(rows) * row_bytes)),
            Some(span) => {
                body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", self.layout.blocks));
                body.push("cvt.u64.u32 %rd_k, %r_blk;".into());
                body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
                body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", self.layout.spans));
                body.push(format!("cvt.u64.u32 %rd_k, {span};"));
                body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
                body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", u64::from(rows) * row_bytes));
            }
        }
        body.push("add.u64 %rd_el, %rd_el, %rd_lane;".into());
        if row != 0 {
            body.push(format!("add.u64 %rd_el, %rd_el, {};", u64::from(row) * row_bytes));
        }
        body.push(format!("add.u64 %rd_sp, {}, %rd_el;", scratch.register()));
    }

    /// `%rd_sp`: a summary's map row `row` of span `span` (a u32 register) of the row's block, as a join reads it.
    fn emit_map_ptr(&self, body: &mut Vec<String>, rows: u32, row: u32, span: &str) {
        let row_bytes = self.layout.row_bytes();
        body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", self.layout.spans));
        body.push(format!("cvt.u64.u32 %rd_k, {span};"));
        body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
        body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", self.layout.blocks));
        body.push("cvt.u64.u32 %rd_k, %r_blk;".into());
        body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
        body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", u64::from(rows) * row_bytes));
        body.push("add.u64 %rd_el, %rd_el, %rd_lane;".into());
        if row != 0 {
            body.push(format!("add.u64 %rd_el, %rd_el, {};", u64::from(row) * row_bytes));
        }
        body.push("add.u64 %rd_sp, %rd_maps, %rd_el;".into());
    }

    /// Token `%r_t` of the turn: `%p_tok` whether it lies in the row, `%p_ld` and the thread's channels live.
    fn emit_token(&self, body: &mut Vec<String>, offset: u32) {
        body.push(format!("add.u32 %r_t, %r_tk, {offset};"));
        body.push("setp.lt.u32 %p_tok, %r_t, %r_T;".into());
        body.push("and.pred %p_ld, %p_tok, %p_live;".into());
    }

    /// Each token of the turn from `%r_tk`: its writes into `xs` (where given) and its decays `exp(g_t)` into `as_`
    /// (zero at a document's first token, one past the row), and its outputs' cotangent into `dys` (where given).
    fn emit_turn_loads(&self, body: &mut Vec<String>, xs: Option<&[Vec<String>]>, as_: &[Vec<String>], dys: Option<&[Vec<String>]>) {
        let spec = self.spec;
        let (channels, turn) = (spec.channels, self.layout.turn as usize);
        let at = |names: &[Vec<String>], i: usize| -> Vec<String> { names.iter().map(|lane| lane[i].clone()).collect() };
        for i in 0..turn {
            self.emit_token(body, i as u32);
            if let Some(xs) = xs {
                emit_token_ptr(body, "%rd_x", "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_load(body, &at(xs, i), spec.io_dtype, "%p_ld");
            }
            let gates = at(as_, i);
            self.emit_gate_loads(body, &gates);
            for a in &gates {
                body.push(format!("mul.f32 {a}, {a}, 0f{LOG2_E_BITS:08x};"));
                body.push(format!("ex2.approx.ftz.f32 {a}, {a};"));
            }
            if spec.has_starts {
                body.push("cvt.u64.u32 %rd_el, %r_t;".into());
                body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
                body.push("mad.lo.u64 %rd_ptr, %rd_el, 4, %rd_starts;".into());
                body.push("mov.u32 %r_first, 0;".into());
                body.push("@%p_tok ld.global.u32 %r_first, [%rd_ptr];".into());
                body.push("setp.ne.u32 %p_first, %r_first, 0;".into());
                for a in &gates {
                    body.push(format!("selp.f32 {a}, 0f00000000, {a}, %p_first;"));
                }
            }
            if let Some(dys) = dys {
                emit_token_ptr(body, "%rd_dy", "%r_t", channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_load(body, &at(dys, i), spec.io_dtype, "%p_ld");
            }
        }
    }

    /// Token `%r_t`'s log decays into `gates`, a lane each: a channel's own, or its group's (`gate_group`), one load
    /// serving a thread's lanes where its group holds them all.
    fn emit_gate_loads(&self, body: &mut Vec<String>, gates: &[String]) {
        let spec = self.spec;
        let (group, bytes) = (spec.gate_group, spec.gate_dtype.element_bytes());
        if group == 1 {
            emit_token_ptr(body, "%rd_g", "%r_t", spec.channels, "%rd_c", bytes);
            emit_lanes_load(body, gates, spec.gate_dtype, "%p_ld");
            return;
        }
        let shared = group.is_multiple_of(self.layout.vec);
        for (v, gate) in gates.iter().enumerate() {
            if shared && v > 0 {
                body.push(format!("mov.f32 {gate}, {};", gates[0]));
                continue;
            }
            body.push(format!("add.u32 %r_gc, %r_c, {v};"));
            body.push(format!("div.u32 %r_gc, %r_gc, {group};"));
            body.push("cvt.u64.u32 %rd_gc, %r_gc;".into());
            emit_token_ptr(body, "%rd_g", "%r_t", spec.channels / group, "%rd_gc", bytes);
            emit_lanes_load(body, std::slice::from_ref(gate), spec.gate_dtype, "%p_ld");
        }
    }

    /// `%r_tk`: turn `%r_k`'s first token, `t0 + k turn`.
    fn emit_turn_start(&self, body: &mut Vec<String>) {
        body.push(format!("mad.lo.u32 %r_tk, %r_k, {}, %r_t0;", self.layout.turn));
    }

    /// A forward loop over the span's turns, `%r_k` from zero, around `inner`.
    fn emit_turns(&self, body: &mut Vec<String>, tag: &str, inner: impl Fn(&mut Vec<String>)) {
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}:"));
        self.emit_turn_start(body);
        inner(body);
        body.push("add.u32 %r_k, %r_k, 1;".into());
        body.push(format!("setp.lt.u32 %p_more, %r_k, {};", self.layout.turns));
        body.push(format!("@%p_more bra L_{tag};"));
    }

    /// A reverse loop over the span's turns, `%r_k` from the last, around `inner`.
    fn emit_turns_back(&self, body: &mut Vec<String>, tag: &str, inner: impl Fn(&mut Vec<String>)) {
        body.push(format!("mov.u32 %r_k, {};", self.layout.turns - 1));
        body.push(format!("L_{tag}:"));
        self.emit_turn_start(body);
        inner(body);
        body.push("setp.eq.u32 %p_done, %r_k, 0;".into());
        body.push(format!("@%p_done bra L_{tag}E;"));
        body.push("sub.u32 %r_k, %r_k, 1;".into());
        body.push(format!("bra L_{tag};"));
        body.push(format!("L_{tag}E:"));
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
            body.push(format!("mov.f32 {m}, 0f3f800000;"));
            body.push(format!("mov.f32 {h}, 0f00000000;"));
        }
        self.emit_turns(body, "S", |body| {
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
            body.push(format!("mov.f32 {m}, 0f3f800000;"));
            body.push(format!("mov.f32 {c}, 0f00000000;"));
        }
        self.emit_turns_back(body, "R", |body| {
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

    /// Each row's spans' maps in order, a program a row and a block: the forward's each span's entering state to the
    /// states, from the state entering the call, then the row's final state; the backward's each span's carry in,
    /// from the final state's cotangent, the last span's first, then the entering state's cotangent.
    fn emit_join(&self, body: &mut Vec<String>) {
        let vec = self.layout.vec;
        let (value, decay, written) = (self.lane("%f_h"), self.lane("%f_m"), self.lane("%f_r"));
        let entering = if self.backward { Part::FinalBar } else { Part::State };
        self.emit_row_ptr(body, entering.register());
        emit_lanes_load(body, &value, ReductionIoDType::F32, "%p_live");
        let (first, step) = if self.backward { (self.layout.spans - 1, "sub") } else { (0, "add") };
        body.push(format!("mov.u32 %r_s, {first};"));
        body.push("L_J:".into());
        self.emit_scratch_ptr(body, Scratch::States, 1, 0, Some("%r_s"));
        emit_scratch_lanes(body, true, "%rd_sp", &value);
        self.emit_map_ptr(body, MAP_ROWS, 0, "%r_s");
        emit_scratch_lanes(body, false, "%rd_sp", &decay);
        self.emit_map_ptr(body, MAP_ROWS, 1, "%r_s");
        emit_scratch_lanes(body, false, "%rd_sp", &written);
        for v in 0..vec as usize {
            body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", value[v], decay[v], written[v]));
        }
        if self.backward {
            body.push("setp.eq.u32 %p_done, %r_s, 0;".into());
        } else {
            body.push(format!("setp.eq.u32 %p_done, %r_s, {};", self.layout.spans - 1));
        }
        body.push("@%p_done bra L_JE;".into());
        body.push(format!("{step}.u32 %r_s, %r_s, 1;"));
        body.push("bra L_J;".into());
        body.push("L_JE:".into());
        self.emit_row_ptr(body, Part::Row.register());
        emit_lanes_store(body, &value, ReductionIoDType::F32, "%p_live");
    }

    /// The span's entering value into `value`: the forward's state, the join's (`WalkScratch` states) or the call's
    /// where the row is one span, and the backward's, the forward's entering states (`Part::Entering`); or
    /// (`carry`) the backward's carry in, the join's or the final state's cotangent where the row is one span.
    fn emit_entering(&self, body: &mut Vec<String>, value: &[String], carry: bool) {
        if self.backward && !carry {
            self.emit_entering_ptr(body);
            emit_lanes_load(body, value, ReductionIoDType::F32, "%p_live");
        } else if self.layout.spans > 1 {
            self.emit_scratch_ptr(body, Scratch::States, 1, 0, Some("%r_span"));
            emit_scratch_lanes(body, false, "%rd_sp", value);
        } else {
            let part = if carry { Part::FinalBar } else { Part::State };
            self.emit_row_ptr(body, part.register());
            emit_lanes_load(body, value, ReductionIoDType::F32, "%p_live");
        }
    }

    /// `%rd_ptr`: the program's span's entering state at its row and the thread's first channel in `entering [B,
    /// spans, C]`.
    fn emit_entering_ptr(&self, body: &mut Vec<String>) {
        body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", self.layout.spans));
        body.push("cvt.u64.u32 %rd_k, %r_span;".into());
        body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
        body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", self.spec.channels));
        body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
        body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, 4, {};", Part::Entering.register()));
    }

    /// Each token's state from the span's entering one, written in `x`'s dtype, and that entering state to
    /// `entering` (the backward's); a row of one span's last, the final state.
    fn emit_walk(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        let (xs, as_) = (self.turn_names("%f_x"), self.turn_names("%f_a"));
        let state = self.lane("%f_h");
        self.emit_entering(body, &state, false);
        self.emit_entering_ptr(body);
        emit_lanes_store(body, &state, ReductionIoDType::F32, "%p_live");
        self.emit_turns(body, "W", |body| {
            self.emit_turn_loads(body, Some(&xs[..]), &as_, None);
            for i in 0..self.layout.turn as usize {
                for v in 0..self.layout.vec as usize {
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                }
                self.emit_token(body, i as u32);
                emit_token_ptr(body, Part::Tokens.register(), "%r_t", spec.channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_store(body, &state, spec.io_dtype, "%p_ld");
            }
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            emit_lanes_store(body, &state, ReductionIoDType::F32, "%p_live");
        }
    }

    /// Each token's gradients from its span's last: a walk forward from the entering state leaves each turn's
    /// entering state in the program's checkpoints, then each turn from the last recomputes its states from its
    /// checkpoint and walks them back, `q = dy_t + c` its write's gradient, `(q h_{t-1}) a_t` its decay's,
    /// `c = a_t q` carried on, from the span's carry in; a row of one span's carry out, the entering state's
    /// cotangent.
    fn emit_walk_back(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        let (vec, turn) = (self.layout.vec as usize, self.layout.turn as usize);
        let (xs, as_, dys) = (self.turn_names("%f_x"), self.turn_names("%f_a"), self.turn_names("%f_d"));
        let (state, carry, grad) = (self.lane("%f_h"), self.lane("%f_q"), self.lane("%f_r"));
        self.emit_entering(body, &state, false);
        let checkpoint = |body: &mut Vec<String>| {
            body.push(format!("mul.wide.u32 %rd_k, %r_k, {};", self.layout.row_bytes()));
            self.emit_scratch_ptr(body, Scratch::Checkpoints, self.layout.turns, 0, None);
            body.push("add.u64 %rd_sp, %rd_sp, %rd_k;".into());
        };
        self.emit_turns(body, "F", |body| {
            checkpoint(body);
            emit_scratch_lanes(body, true, "%rd_sp", &state);
            self.emit_turn_loads(body, Some(&xs[..]), &as_, None);
            for i in 0..turn {
                for v in 0..vec {
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                }
            }
        });
        self.emit_entering(body, &carry, true);
        self.emit_turns_back(body, "B", |body| {
            checkpoint(body);
            emit_scratch_lanes(body, false, "%rd_sp", &state);
            self.emit_turn_loads(body, Some(&xs[..]), &as_, Some(&dys[..]));
            // The turn's states recomputed, each token's entering one where its write was.
            for i in 0..turn {
                for v in 0..vec {
                    body.push(format!("mov.f32 %f_w, {};", state[v]));
                    body.push(format!("fma.rn.f32 {0}, {1}, {0}, {2};", state[v], as_[v][i], xs[v][i]));
                    body.push(format!("mov.f32 {}, %f_w;", xs[v][i]));
                }
            }
            for i in (0..turn).rev() {
                for v in 0..vec {
                    body.push(format!("add.f32 {0}, {0}, {1};", carry[v], dys[v][i]));
                    body.push(format!("mul.f32 {}, {}, {};", grad[v], carry[v], xs[v][i]));
                    body.push(format!("mul.f32 {0}, {0}, {1};", grad[v], as_[v][i]));
                }
                self.emit_token(body, i as u32);
                emit_token_ptr(body, Part::Tokens.register(), "%r_t", spec.channels, "%rd_c", spec.io_dtype.element_bytes());
                emit_lanes_store(body, &carry, spec.io_dtype, "%p_ld");
                emit_token_ptr(body, "%rd_dg", "%r_t", spec.channels, "%rd_c", spec.gate_dtype.element_bytes());
                emit_lanes_store(body, &grad, spec.gate_dtype, "%p_ld");
                for v in 0..vec {
                    body.push(format!("mul.f32 {0}, {0}, {1};", carry[v], as_[v][i]));
                }
            }
        });
        if self.layout.spans == 1 {
            self.emit_row_ptr(body, Part::Row.register());
            emit_lanes_store(body, &carry, ReductionIoDType::F32, "%p_live");
        }
    }

    fn registers(&self) -> Vec<crate::codegen::ir::PtxRegDecl> {
        let mut f32_names: Vec<String> = ["%f_w"].map(String::from).to_vec();
        for names in [self.turn_names("%f_x"), self.turn_names("%f_a"), self.turn_names("%f_d")] {
            f32_names.extend(names.concat());
        }
        for prefix in ["%f_h", "%f_m", "%f_q", "%f_r"] {
            f32_names.extend(self.lane(prefix));
        }
        let u32_names: Vec<String> = [
            "%r_B", "%r_T", "%r_C", "%r_tid", "%r_b", "%r_span", "%r_blk", "%r_t0", "%r_c", "%r_k", "%r_tk", "%r_t",
            "%r_s", "%r_first", "%r_gc",
        ]
        .map(String::from)
        .to_vec();
        let pred_names: Vec<String> =
            ["%p_live", "%p_tok", "%p_ld", "%p_first", "%p_more", "%p_done"].map(String::from).to_vec();
        let mut u64_names: Vec<String> =
            ["%rd_row", "%rd_c", "%rd_gc", "%rd_prog", "%rd_lane", "%rd_el", "%rd_k", "%rd_ptr", "%rd_sp"]
                .map(String::from)
                .to_vec();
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
    /// `x`, `g` (each channel's share of its group's) and the entering state, in float64 a token at a time, a log
    /// decay serving `group` adjacent channels.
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
        let (mut dx, mut dg, mut dstate) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![0.0; state.len()]);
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
                    dg[at(t)] = q * entering[t] * decay(at(t), t);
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
        // fp32's walk of bf16 inputs and its rounding to bf16; the backward from the forward's entering states. Two
        // share a log decay among channels: a head's 32, its lanes' one load, and three, a decay a lane.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut spanned = 0;
        for (rows, length, channels, starts, group) in
            [(2usize, 200usize, 96usize, true, 1usize), (1, 7, 64, false, 1), (3, 64, 32, true, 1), (2, 200, 96, true, 32),
             (1, 90, 96, false, 3)]
        {
            let mut walk = spec(rows as u32, length as u32, channels as u32, starts);
            walk.gate_group = group as u32;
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
                run_channel_walk(&walk, b300, true, operands, vec![n * 2, n * 2, rows * channels * 4]);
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
        // RG-LRU's carry over 4096-token rows of 2560 channels, forward and backward: each launch's scratch proven
        // on its grid whole by its addresses' affine form (`machine::affine`).
        // Each walk certified on a thread of its own: the four take every core, not one after another.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut grouped = spec(8, 4096, 2560, true);
        grouped.gate_group = 128;
        std::thread::scope(|scope| {
            for backward in [false, true] {
                for each in [spec(8, 4096, 2560, true), grouped] {
                    scope.spawn(move || {
                        let walk = emit_channel_walk_with_facts(each, b300, backward).unwrap();
                        assert_eq!(walk.launches.len(), 3, "{:?}", walk.layout);
                    });
                }
            }
        });
    }
}
