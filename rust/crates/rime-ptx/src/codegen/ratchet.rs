//! The kernels known to break an overlap rule, a list that can only shrink (`#![forbid(unsafe_code)]`).
//!
//! [`certify_kernel`](crate::codegen::certify::certify_kernel) refuses a kernel that breaks an
//! [`OverlapRule`] unless its emitter, ISA family and that rule are listed here. A kernel that keeps every
//! rule must not be listed: the tests emit a witness for each entry and fail once it passes. So a fixed
//! emitter cannot regress, and a new one cannot start out serial.

use crate::codegen::legalize::NvidiaIsaFamily::{
    self, AmpereAdaMmaSync, BlackwellConsumerMmaTma, BlackwellTcgen05Tmem, HopperWgmmaTma,
};
use crate::codegen::pipeline::OverlapRule::{
    self, CoalescedStores, LiveBuffers, LoadsInFlight, NeededWaits, ReleaseBeforeStore,
};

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
    HookEpilogue,
    HookEpilogueVjp,
    AttentionForward,
    AttentionBackward,
    Decode,
    DecodeMerge,
    QsaForward,
    QsaBackward,
    Recurrence,
    RecurrenceStep,
    RecurrenceStepBackward,
    ChunkBackwardDqDh,
    ChunkBackwardWyKey,
    Conv1d,
    Conv1dBackward,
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
}

use Emitter::*;

/// Rules an emitter's kernels of one ISA family are known to break.
pub const KNOWN_DEFECTS: &[(Emitter, NvidiaIsaFamily, OverlapRule)] = &[
    (Gemm, BlackwellTcgen05Tmem, CoalescedStores),
    (PersistentGemm, AmpereAdaMmaSync, NeededWaits),
    (PersistentGemm, AmpereAdaMmaSync, LoadsInFlight),
    (PersistentGemm, AmpereAdaMmaSync, LiveBuffers),
    (PersistentGemm, HopperWgmmaTma, NeededWaits),
    (PersistentGemm, HopperWgmmaTma, LoadsInFlight),
    (PersistentGemm, HopperWgmmaTma, LiveBuffers),
    (PersistentGemm, BlackwellTcgen05Tmem, NeededWaits),
    (PersistentGemm, BlackwellTcgen05Tmem, LoadsInFlight),
    (PersistentGemm, BlackwellTcgen05Tmem, LiveBuffers),
    (PersistentGemm, BlackwellTcgen05Tmem, ReleaseBeforeStore),
    (PersistentGemm, BlackwellTcgen05Tmem, CoalescedStores),
    (PersistentGemm, BlackwellConsumerMmaTma, NeededWaits),
    (PersistentGemm, BlackwellConsumerMmaTma, LoadsInFlight),
    (PersistentGemm, BlackwellConsumerMmaTma, LiveBuffers),
    (GroupedGmm, AmpereAdaMmaSync, LiveBuffers),
    (GroupedGmm, HopperWgmmaTma, NeededWaits),
    (GroupedGmm, HopperWgmmaTma, LoadsInFlight),
    (GroupedGmm, BlackwellTcgen05Tmem, NeededWaits),
    (GroupedGmm, BlackwellTcgen05Tmem, LoadsInFlight),
    (GroupedGmm, BlackwellTcgen05Tmem, LiveBuffers),
    (GroupedGmm, BlackwellTcgen05Tmem, ReleaseBeforeStore),
    (GroupedGmm, BlackwellTcgen05Tmem, CoalescedStores),
    (GroupedGmm, BlackwellConsumerMmaTma, NeededWaits),
    (GroupedGmm, BlackwellConsumerMmaTma, LoadsInFlight),
    (GroupedGmm, BlackwellConsumerMmaTma, LiveBuffers),
    (GroupedTgmm, AmpereAdaMmaSync, LiveBuffers),
    (GroupedTgmm, HopperWgmmaTma, LiveBuffers),
    (GroupedTgmm, BlackwellTcgen05Tmem, LiveBuffers),
    (GroupedTgmm, BlackwellTcgen05Tmem, ReleaseBeforeStore),
    (GroupedTgmm, BlackwellTcgen05Tmem, CoalescedStores),
    (GroupedTgmm, BlackwellConsumerMmaTma, LiveBuffers),
    (ChainedGemm, BlackwellTcgen05Tmem, CoalescedStores),
    (BatchedGemm, BlackwellTcgen05Tmem, CoalescedStores),
    (RecurrenceStep, AmpereAdaMmaSync, CoalescedStores),
    (RecurrenceStep, HopperWgmmaTma, CoalescedStores),
    (RecurrenceStep, BlackwellTcgen05Tmem, CoalescedStores),
    (RecurrenceStep, BlackwellConsumerMmaTma, CoalescedStores),
    (RecurrenceStepBackward, AmpereAdaMmaSync, CoalescedStores),
    (RecurrenceStepBackward, HopperWgmmaTma, CoalescedStores),
    (RecurrenceStepBackward, BlackwellTcgen05Tmem, CoalescedStores),
    (RecurrenceStepBackward, BlackwellConsumerMmaTma, CoalescedStores),
];

/// Whether `emitter`'s kernels for `family` are known to break `rule`.
pub fn is_known(emitter: Emitter, family: NvidiaIsaFamily, rule: OverlapRule) -> bool {
    KNOWN_DEFECTS.contains(&(emitter, family, rule))
}
