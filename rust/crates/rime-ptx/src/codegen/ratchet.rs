//! The kernels known to break an overlap rule, a list that can only shrink (`#![forbid(unsafe_code)]`).
//!
//! [`certify_kernel`](crate::codegen::certify::certify_kernel) refuses a kernel that breaks an
//! [`OverlapRule`] unless its emitter, ISA family and that rule are listed here. A kernel that keeps every
//! rule must not be listed: the tests emit a witness for each entry and fail once it passes. So a fixed
//! emitter cannot regress, and a new one cannot start out serial.

use crate::codegen::legalize::NvidiaIsaFamily;
use crate::codegen::pipeline::OverlapRule;

/// Which emitter made a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Emitter {
    Gemm,
    PersistentGemm,
    GroupedGmm,
    GroupedTgmm,
    LinearCe,
    LinearCeMerge,
    Syrk,
    ChainedGemm,
    BatchedGemm,
    SplitKGemv,
    SplitKGemvMerge,
    AttentionForward,
    AttentionBackward,
    Decode,
    DecodeMerge,
    QsaForward,
    QsaBackward,
    Recurrence,
    RecurrenceStep,
    RecurrenceStepBackward,
    ChunkForwardWeighted,
    ChunkForwardState,
    ChunkForwardOutput,
    ChunkBackwardWeighted,
    ChunkBackwardDqDh,
    ChunkBackwardWyKey,
    Conv1d,
    Conv1dBackward,
    ChannelWalk,
    Reduction,
    RowNorm,
    RowNormBackward,
    RowChain,
    Swiglu,
    MhcCollapsedNorm,
    MhcStreamMix,
    Sinkhorn,
    MixedSources,
    BlockQuantize,
    Router,
    GatherRow,
    TopKMask,
    PrefixScan,
    Loops,
    Sort,
}

/// Rules an emitter's kernels of one ISA family are known to break.
/// All Stage 4 GEMM, MoE, attention, recurrence, and row emitters pass all 5 overlap rules with
/// zero exemptions.
pub const KNOWN_DEFECTS: &[(Emitter, NvidiaIsaFamily, OverlapRule)] = &[];

/// Whether `emitter`'s kernels for `family` are known to break `rule`.
pub fn is_known(emitter: Emitter, family: NvidiaIsaFamily, rule: OverlapRule) -> bool {
    KNOWN_DEFECTS.contains(&(emitter, family, rule))
}
