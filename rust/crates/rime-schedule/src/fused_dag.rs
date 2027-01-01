//! Canonical, `BufferId`-free logical producer->consumer fusion DAG (`TiledFusedDag`) and
//! single-source `build_tiled_fused_program` lowering onto [`TiledProgram`].
//!
//! Shared across Stage 5 (`rime-xla` `rime.tiled_fused`) and Stage 6 (`rime-pjrt`):
//! - Deterministic binary codec (`encode` / `decode`, magic `"RTFD"`, version `1`) with zero
//!   `HashMap` iteration order dependencies so BLAKE3 cache keys are bit-exact across runs.
//! - Lowers cross-template producer->consumer chains (`Gemm -> [Elementwise] -> Gemm` with SMEM
//!   or Blackwell TS `MemorySpace::Tmem` handoffs, `RowReduce -> Gemm`, `Gemm -> Elementwise`,
//!   and `Attention -> Elementwise / Gemm`) onto one verified [`TiledProgram`].

use std::collections::BTreeMap;

use crate::ir::{
    KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, ScalarDType, ScheduleOp, Scope,
    TargetCapabilities, TensorView,
};
use crate::physical_layout::{PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember};
use crate::plan::checked_tmem_alloc_ncols;
use crate::tile_graph::{
    ChunkDecayMode, DrainMode, FlashAttentionConfig, GridAxis, GridRemap, ReduceKind,
    RowReduceMode, SinksKind, TileDimMap, TileIndexSource, TileOpAttachment, TiledProgram,
    TiledProgramError, ViewTileMap, build_tiled_bhsd_flash_attention_fwd,
    rhs_tile_and_global_shape, validate_tiled_program,
};

/// Magic prefix for canonical [`TiledFusedDag`] wire payloads (`"RTFD"`).
pub const MAGIC_TILED_FUSED_DAG: &[u8; 4] = b"RTFD";
/// Current wire schema version for [`TiledFusedDag`] (`v2` adds `Attention::lse_log2`; `v1` decodes with `lse_log2 = false`).
pub const TILED_FUSED_DAG_VERSION: u32 = 2;

/// External tensor input slot of a [`TiledFusedDag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedTensorSlot {
    pub dtype: ScalarDType,
    pub shape: Vec<u64>,
}

/// Reference to either an external DAG input or an earlier stage's result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedValueRef {
    ExternalInput(u32),
    StageOutput { stage: u32, output: u32 },
}

/// Output slot exported by a [`TiledFusedDag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedOutputSlot {
    pub source: FusedValueRef,
    pub dtype: ScalarDType,
    pub shape: Vec<u64>,
    pub escapes: bool,
}

/// Recurrence family kind inside [`FusedStageKind::Recurrence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedRecurrenceKind {
    ChunkO,
    ChunkH,
    StepStaged,
    ShortConv,
}

/// Decay schedule kind inside [`FusedStageKind::Recurrence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedDecayKind {
    None,
    PerHead,
    PerKeyDim,
}

/// Chunk readout mode inside [`FusedStageKind::Recurrence`] (matching `schema.rs` `READOUT_NAMES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedReadout {
    After,
    Before,
    Apart,
}

/// Backend-agnostic, `BufferId`-free logical stage kind in a [`TiledFusedDag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FusedStageKind {
    Attention {
        heads_q: u32,
        heads_kv: u32,
        head_dim: u32,
        value_dim: u32,
        scale_bits: u32,
        causal: bool,
        softcap_bits: u32,
        window_left: Option<u32>,
        window_right: Option<u32>,
        has_bias: bool,
        has_mask: bool,
        has_sinks: bool,
        has_seg_ids: bool,
        bshd: bool,
        lse_log2: bool,
    },
    Recurrence {
        kind: FusedRecurrenceKind,
        chunk_size: u32,
        heads_k: u32,
        heads_v: u32,
        head_dim: u32,
        value_dim: u32,
        decay: FusedDecayKind,
        delta_rule: bool,
        has_write_gate: bool,
        has_chunks: bool,
        has_own: bool,
        score_tape: bool,
        query_tape: bool,
        readout: FusedReadout,
        ranks: u32,
        wide: bool,
        whole: bool,
        step_exponents: bool,
    },
    Gemm {
        m: u64,
        n: u64,
        k: u64,
        batch: u64,
        transpose_a: bool,
        transpose_b: bool,
        accum_dtype: ScalarDType,
        /// `0` = auto (`1 | 2` from `TargetCapabilities`), else explicit `1` or `2`.
        cta_group: u8,
    },
    RowReduce {
        mode: RowReduceMode,
        has_weight: bool,
    },
    Elementwise {
        /// Canonical verified `rime-schedule::hook_ir` / `rime-ptx::hooks::Program` text.
        hook_program: String,
    },
}

/// One topologically ordered logical stage inside a [`TiledFusedDag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedStage {
    pub kind: FusedStageKind,
    pub operands: Vec<FusedValueRef>,
    pub result_dtypes: Vec<ScalarDType>,
    pub result_shapes: Vec<Vec<u64>>,
}

/// Materialization & cross-CTA reduction policy on a producer->consumer [`FusedBridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BridgePlacement {
    /// Intermediate stays strictly on-chip (SMEM or TMEM), never written to GMEM.
    OnChipOnly,
    /// Intermediate stays on-chip for the consumer AND also materializes to a GMEM output.
    OnChipAndMaterialize,
    /// Producer tiles reduce across the CTA grid via `DrainMode::ReduceAdd`.
    ReduceAcrossGrid,
}

/// Preferred on-chip memory space for a producer->consumer [`FusedBridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BridgeSpace {
    /// Automatically selects Blackwell `Tmem` (`Tcgen05A::TmemAddr`) when legal, else `Smem`.
    #[default]
    Auto,
    /// Stage bridge tile in shared memory (`MemorySpace::Smem`).
    Smem,
    /// Stage bridge tile in Blackwell tensor memory (`MemorySpace::Tmem`).
    Tmem,
}

/// Explicit typed producer->consumer handoff edge in a [`TiledFusedDag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedBridge {
    pub producer_stage: u32,
    pub producer_output: u32,
    pub consumer_stage: u32,
    pub consumer_operand: u32,
    /// Preserves exact rounding boundary between producer and consumer (e.g. `Bf16` vs `F32`).
    pub handoff_dtype: ScalarDType,
    pub placement: BridgePlacement,
    pub space: BridgeSpace,
}

/// Canonical logical DAG lowered into one unified [`TiledProgram`] by [`build_tiled_fused_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledFusedDag {
    pub version: u32,
    pub inputs: Vec<FusedTensorSlot>,
    pub outputs: Vec<FusedOutputSlot>,
    pub stages: Vec<FusedStage>,
    pub bridges: Vec<FusedBridge>,
    pub accurate: bool,
}

fn bad_dag(detail: impl Into<String>) -> TiledProgramError {
    TiledProgramError::InvalidGridRemap(detail.into())
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}
fn push_shape(out: &mut Vec<u8>, shape: &[u64]) {
    push_u32(out, shape.len() as u32);
    for &d in shape {
        push_u64(out, d);
    }
}
fn dtype_tag(dt: ScalarDType) -> u8 {
    match dt {
        ScalarDType::F32 => 0,
        ScalarDType::F16 => 1,
        ScalarDType::Bf16 => 2,
        ScalarDType::F8E4M3 => 3,
        ScalarDType::F8E5M2 => 4,
        ScalarDType::F4E2M1 => 5,
        ScalarDType::I32 => 6,
        ScalarDType::U32 => 7,
        ScalarDType::I8 => 8,
        ScalarDType::F64 => 9,
        ScalarDType::Bool => 10,
    }
}
fn tag_dtype(tag: u8) -> Result<ScalarDType, String> {
    match tag {
        0 => Ok(ScalarDType::F32),
        1 => Ok(ScalarDType::F16),
        2 => Ok(ScalarDType::Bf16),
        3 => Ok(ScalarDType::F8E4M3),
        4 => Ok(ScalarDType::F8E5M2),
        5 => Ok(ScalarDType::F4E2M1),
        6 => Ok(ScalarDType::I32),
        7 => Ok(ScalarDType::U32),
        8 => Ok(ScalarDType::I8),
        9 => Ok(ScalarDType::F64),
        10 => Ok(ScalarDType::Bool),
        other => Err(format!("unknown ScalarDType tag {other}")),
    }
}
fn push_ref(out: &mut Vec<u8>, r: FusedValueRef) {
    match r {
        FusedValueRef::ExternalInput(i) => {
            out.push(0);
            push_u32(out, i);
        }
        FusedValueRef::StageOutput { stage, output } => {
            out.push(1);
            push_u32(out, stage);
            push_u32(out, output);
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "cursor overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err("unexpected EOF in TiledFusedDag".into());
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(format!("invalid bool byte {b}")),
        }
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn checked_count(&mut self, min_elem_bytes: usize) -> Result<usize, String> {
        let n = usize::try_from(self.u32()?).map_err(|_| "count overflow".to_owned())?;
        let rem = self.bytes.len().saturating_sub(self.pos);
        if n > rem / min_elem_bytes.max(1) {
            return Err(format!("count {n} exceeds remaining {rem} wire bytes"));
        }
        Ok(n)
    }
    fn opt_u32(&mut self) -> Result<Option<u32>, String> {
        if self.bool()? { Ok(Some(self.u32()?)) } else { Ok(None) }
    }
    fn string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.u32()?).map_err(|_| "string length overflow".to_owned())?;
        let b = self.take(len)?;
        std::str::from_utf8(b).map(str::to_owned).map_err(|e| e.to_string())
    }
    fn shape(&mut self) -> Result<Vec<u64>, String> {
        let n = self.checked_count(8)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u64()?);
        }
        Ok(out)
    }
    fn val_ref(&mut self) -> Result<FusedValueRef, String> {
        match self.u8()? {
            0 => Ok(FusedValueRef::ExternalInput(self.u32()?)),
            1 => Ok(FusedValueRef::StageOutput { stage: self.u32()?, output: self.u32()? }),
            t => Err(format!("unknown FusedValueRef tag {t}")),
        }
    }
}

impl TiledFusedDag {
    /// Validates structural, topological, type, and bridge invariants.
    pub fn validate(&self) -> Result<(), TiledProgramError> {
        if self.version != 1 && self.version != TILED_FUSED_DAG_VERSION {
            return Err(bad_dag(format!(
                "unsupported TiledFusedDag version {} (expected 1 or {})",
                self.version, TILED_FUSED_DAG_VERSION
            )));
        }
        if self.stages.is_empty() || self.outputs.is_empty() {
            return Err(bad_dag("TiledFusedDag requires at least one stage and one output"));
        }
        for (i, inp) in self.inputs.iter().enumerate() {
            if inp.shape.is_empty() || inp.shape.contains(&0) {
                return Err(bad_dag(format!("input {i} has empty or zero dimension")));
            }
        }
        let check_ref = |r: FusedValueRef, max_stage: usize| -> Result<(), TiledProgramError> {
            match r {
                FusedValueRef::ExternalInput(i) => {
                    if (i as usize) >= self.inputs.len() {
                        return Err(bad_dag(format!("ExternalInput({i}) out of bounds")));
                    }
                }
                FusedValueRef::StageOutput { stage, output } => {
                    let s = stage as usize;
                    if s >= max_stage {
                        return Err(bad_dag(format!(
                            "StageOutput({stage},{output}) violates topological order (< {max_stage})"
                        )));
                    }
                    if (output as usize) >= self.stages[s].result_dtypes.len() {
                        return Err(bad_dag(format!(
                            "StageOutput({stage},{output}) out of bounds"
                        )));
                    }
                }
            }
            Ok(())
        };
        for (si, st) in self.stages.iter().enumerate() {
            if st.result_dtypes.is_empty() || st.result_dtypes.len() != st.result_shapes.len() {
                return Err(bad_dag(format!("stage {si} result dtypes/shapes mismatch")));
            }
            for (ri, rsh) in st.result_shapes.iter().enumerate() {
                if rsh.is_empty() || rsh.contains(&0) {
                    return Err(bad_dag(format!("stage {si} result {ri} has empty or zero dim")));
                }
            }
            match &st.kind {
                FusedStageKind::Gemm { m, n, k, batch, cta_group, .. } => {
                    if *m == 0 || *n == 0 || *k == 0 || *batch == 0 {
                        return Err(bad_dag(format!("stage {si}: Gemm dimensions must be positive")));
                    }
                    if *cta_group != 1 && *cta_group != 2 {
                        return Err(bad_dag(format!("stage {si}: Gemm cta_group must be 1 or 2")));
                    }
                    if st.operands.len() != 2 || st.result_dtypes.len() != 1 {
                        return Err(bad_dag(format!("stage {si}: Gemm expects 2 operands and 1 result")));
                    }
                }
                FusedStageKind::Attention { heads_q, heads_kv, head_dim, value_dim, lse_log2, .. } => {
                    if *heads_q == 0 || *heads_kv == 0 || *head_dim == 0 || *value_dim == 0 {
                        return Err(bad_dag(format!("stage {si}: Attention dims must be positive")));
                    }
                    if self.version == 1 && *lse_log2 {
                        return Err(bad_dag(format!(
                            "stage {si}: Attention lse_log2=true requires TiledFusedDag version {TILED_FUSED_DAG_VERSION}"
                        )));
                    }
                }
                FusedStageKind::Recurrence { chunk_size, heads_k, heads_v, head_dim, value_dim, ranks, .. } => {
                    if *chunk_size == 0 || *heads_k == 0 || *heads_v == 0 || *head_dim == 0 || *value_dim == 0 || *ranks == 0 {
                        return Err(bad_dag(format!("stage {si}: Recurrence dims must be positive")));
                    }
                }
                FusedStageKind::RowReduce { has_weight, .. } => {
                    if st.operands.len() != 1 + usize::from(*has_weight) || st.result_dtypes.len() != 1 {
                        return Err(bad_dag(format!("stage {si}: RowReduce operand/result arity mismatch")));
                    }
                }
                FusedStageKind::Elementwise { .. } => {
                    if st.operands.is_empty() || st.result_dtypes.len() != 1 {
                        return Err(bad_dag(format!("stage {si}: Elementwise expects >=1 operand and 1 result")));
                    }
                }
            }
            for (oi, &op_ref) in st.operands.iter().enumerate() {
                check_ref(op_ref, si)?;
                if let FusedValueRef::StageOutput { stage: ps, output: po } = op_ref {
                    let matches = self.bridges.iter().filter(|b| {
                        b.producer_stage == ps
                            && b.producer_output == po
                            && b.consumer_stage == si as u32
                            && b.consumer_operand == oi as u32
                    }).count();
                    if matches != 1 {
                        return Err(bad_dag(format!(
                            "stage {si} operand {oi} reading stage {ps} output {po} requires exactly 1 FusedBridge (got {matches})"
                        )));
                    }
                }
            }
        }
        let mut seen_bridge_dst = std::collections::BTreeSet::new();
        for (bi, b) in self.bridges.iter().enumerate() {
            let ps = b.producer_stage as usize;
            let cs = b.consumer_stage as usize;
            if ps >= cs || cs >= self.stages.len() {
                return Err(bad_dag(format!("bridge {bi} violates producer < consumer < stages")));
            }
            if (b.producer_output as usize) >= self.stages[ps].result_dtypes.len()
                || (b.consumer_operand as usize) >= self.stages[cs].operands.len()
            {
                return Err(bad_dag(format!("bridge {bi} endpoint index out of bounds")));
            }
            if !seen_bridge_dst.insert((b.consumer_stage, b.consumer_operand)) {
                return Err(bad_dag(format!("duplicate FusedBridge for consumer ({}, {})", b.consumer_stage, b.consumer_operand)));
            }
            let expected = FusedValueRef::StageOutput {
                stage: b.producer_stage,
                output: b.producer_output,
            };
            if self.stages[cs].operands[b.consumer_operand as usize] != expected {
                return Err(bad_dag(format!("bridge {bi} does not match consumer operand ref")));
            }
        }
        for (oi, out) in self.outputs.iter().enumerate() {
            check_ref(out.source, self.stages.len())?;
            if out.shape.is_empty() || out.shape.contains(&0) {
                return Err(bad_dag(format!("output {oi} has empty or zero dimension")));
            }
            if !out.escapes {
                return Err(bad_dag(format!("output {oi} has escapes=false (non-escaping slots belong only in bridges)")));
            }
            let (src_dt, src_sh) = match out.source {
                FusedValueRef::ExternalInput(i) => (self.inputs[i as usize].dtype, &self.inputs[i as usize].shape),
                FusedValueRef::StageOutput { stage, output } => (
                    self.stages[stage as usize].result_dtypes[output as usize],
                    &self.stages[stage as usize].result_shapes[output as usize],
                ),
            };
            if out.dtype != src_dt {
                return Err(bad_dag(format!(
                    "output {oi} dtype {:?} disagrees with source dtype {src_dt:?}",
                    out.dtype
                )));
            }
            if out.shape != *src_sh {
                let prod_out: u64 = out.shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).unwrap_or(0);
                let prod_src: u64 = src_sh.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).unwrap_or(0);
                if prod_out != prod_src {
                    return Err(bad_dag(format!(
                        "output {oi} shape {:?} disagrees with source shape {src_sh:?}",
                        out.shape
                    )));
                }
            }
        }
        Ok(())
    }

    /// Deterministically encodes this DAG into canonical bytes (`"RTFD"` + version + fields).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(MAGIC_TILED_FUSED_DAG);
        push_u32(&mut out, self.version);
        out.push(u8::from(self.accurate));
        push_u32(&mut out, self.inputs.len() as u32);
        for inp in &self.inputs {
            out.push(dtype_tag(inp.dtype));
            push_shape(&mut out, &inp.shape);
        }
        push_u32(&mut out, self.outputs.len() as u32);
        for slot in &self.outputs {
            push_ref(&mut out, slot.source);
            out.push(dtype_tag(slot.dtype));
            push_shape(&mut out, &slot.shape);
            out.push(u8::from(slot.escapes));
        }
        push_u32(&mut out, self.stages.len() as u32);
        for st in &self.stages {
            match &st.kind {
                FusedStageKind::Attention {
                    heads_q, heads_kv, head_dim, value_dim, scale_bits, causal, softcap_bits,
                    window_left, window_right, has_bias, has_mask, has_sinks, has_seg_ids, bshd,
                    lse_log2,
                } => {
                    out.push(0);
                    for v in [*heads_q, *heads_kv, *head_dim, *value_dim, *scale_bits, *softcap_bits] {
                        push_u32(&mut out, v);
                    }
                    out.push(u8::from(*causal));
                    for opt in [*window_left, *window_right] {
                        out.push(u8::from(opt.is_some()));
                        if let Some(w) = opt {
                            push_u32(&mut out, w);
                        }
                    }
                    for b in [*has_bias, *has_mask, *has_sinks, *has_seg_ids, *bshd] {
                        out.push(u8::from(b));
                    }
                    if self.version >= 2 {
                        out.push(u8::from(*lse_log2));
                    }
                }
                FusedStageKind::Recurrence {
                    kind, chunk_size, heads_k, heads_v, head_dim, value_dim, decay, delta_rule,
                    has_write_gate, has_chunks, has_own, score_tape, query_tape, readout, ranks,
                    wide, whole, step_exponents,
                } => {
                    out.push(1);
                    out.push(match kind {
                        FusedRecurrenceKind::ChunkO => 0,
                        FusedRecurrenceKind::ChunkH => 1,
                        FusedRecurrenceKind::StepStaged => 2,
                        FusedRecurrenceKind::ShortConv => 3,
                    });
                    for v in [*chunk_size, *heads_k, *heads_v, *head_dim, *value_dim, *ranks] {
                        push_u32(&mut out, v);
                    }
                    out.push(match decay {
                        FusedDecayKind::None => 0,
                        FusedDecayKind::PerHead => 1,
                        FusedDecayKind::PerKeyDim => 2,
                    });
                    out.push(match readout {
                        FusedReadout::After => 0,
                        FusedReadout::Before => 1,
                        FusedReadout::Apart => 2,
                    });
                    for b in [
                        *delta_rule, *has_write_gate, *has_chunks, *has_own,
                        *score_tape, *query_tape, *wide, *whole, *step_exponents,
                    ] {
                        out.push(u8::from(b));
                    }
                }
                FusedStageKind::Gemm {
                    m, n, k, batch, transpose_a, transpose_b, accum_dtype, cta_group,
                } => {
                    out.push(2);
                    for v in [*m, *n, *k, *batch] {
                        push_u64(&mut out, v);
                    }
                    out.push(u8::from(*transpose_a));
                    out.push(u8::from(*transpose_b));
                    out.push(dtype_tag(*accum_dtype));
                    out.push(*cta_group);
                }
                FusedStageKind::RowReduce { mode, has_weight } => {
                    out.push(3);
                    match *mode {
                        RowReduceMode::Sum => out.push(0),
                        RowReduceMode::Max => out.push(1),
                        RowReduceMode::Mean => out.push(2),
                        RowReduceMode::RmsNorm { eps_bits } => {
                            out.push(3);
                            push_u32(&mut out, eps_bits);
                        }
                        RowReduceMode::LayerNorm { eps_bits } => {
                            out.push(4);
                            push_u32(&mut out, eps_bits);
                        }
                        RowReduceMode::Softmax => out.push(5),
                    }
                    out.push(u8::from(*has_weight));
                }
                FusedStageKind::Elementwise { hook_program } => {
                    out.push(4);
                    push_str(&mut out, hook_program);
                }
            }
            push_u32(&mut out, st.operands.len() as u32);
            for &op in &st.operands {
                push_ref(&mut out, op);
            }
            push_u32(&mut out, st.result_dtypes.len() as u32);
            for &dt in &st.result_dtypes {
                out.push(dtype_tag(dt));
            }
            for sh in &st.result_shapes {
                push_shape(&mut out, sh);
            }
        }
        push_u32(&mut out, self.bridges.len() as u32);
        for b in &self.bridges {
            for v in [b.producer_stage, b.producer_output, b.consumer_stage, b.consumer_operand] {
                push_u32(&mut out, v);
            }
            out.push(dtype_tag(b.handoff_dtype));
            out.push(match b.placement {
                BridgePlacement::OnChipOnly => 0,
                BridgePlacement::OnChipAndMaterialize => 1,
                BridgePlacement::ReduceAcrossGrid => 2,
            });
            out.push(match b.space {
                BridgeSpace::Auto => 0,
                BridgeSpace::Smem => 1,
                BridgeSpace::Tmem => 2,
            });
        }
        out
    }

    /// Decodes canonical `"RTFD"` bytes produced by [`Self::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut c = Cursor { bytes, pos: 0 };
        if c.take(4)? != MAGIC_TILED_FUSED_DAG {
            return Err("invalid TiledFusedDag magic".into());
        }
        let version = c.u32()?;
        if version != 1 && version != TILED_FUSED_DAG_VERSION {
            return Err(format!("unsupported TiledFusedDag version {version}"));
        }
        let accurate = c.bool()?;
        let n_in = c.checked_count(5)?;
        let mut inputs = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            inputs.push(FusedTensorSlot { dtype: tag_dtype(c.u8()?)?, shape: c.shape()? });
        }
        let n_out = c.checked_count(11)?;
        let mut outputs = Vec::with_capacity(n_out);
        for _ in 0..n_out {
            outputs.push(FusedOutputSlot {
                source: c.val_ref()?,
                dtype: tag_dtype(c.u8()?)?,
                shape: c.shape()?,
                escapes: c.bool()?,
            });
        }
        let n_st = c.checked_count(9)?;
        let mut stages = Vec::with_capacity(n_st);
        for _ in 0..n_st {
            let kind = match c.u8()? {
                0 => FusedStageKind::Attention {
                    heads_q: c.u32()?,
                    heads_kv: c.u32()?,
                    head_dim: c.u32()?,
                    value_dim: c.u32()?,
                    scale_bits: c.u32()?,
                    softcap_bits: c.u32()?,
                    causal: c.bool()?,
                    window_left: c.opt_u32()?,
                    window_right: c.opt_u32()?,
                    has_bias: c.bool()?,
                    has_mask: c.bool()?,
                    has_sinks: c.bool()?,
                    has_seg_ids: c.bool()?,
                    bshd: c.bool()?,
                    lse_log2: if version >= 2 { c.bool()? } else { false },
                },
                1 => FusedStageKind::Recurrence {
                    kind: match c.u8()? {
                        0 => FusedRecurrenceKind::ChunkO,
                        1 => FusedRecurrenceKind::ChunkH,
                        2 => FusedRecurrenceKind::StepStaged,
                        3 => FusedRecurrenceKind::ShortConv,
                        t => return Err(format!("unknown FusedRecurrenceKind tag {t}")),
                    },
                    chunk_size: c.u32()?,
                    heads_k: c.u32()?,
                    heads_v: c.u32()?,
                    head_dim: c.u32()?,
                    value_dim: c.u32()?,
                    ranks: c.u32()?,
                    decay: match c.u8()? {
                        0 => FusedDecayKind::None,
                        1 => FusedDecayKind::PerHead,
                        2 => FusedDecayKind::PerKeyDim,
                        t => return Err(format!("unknown FusedDecayKind tag {t}")),
                    },
                    readout: match c.u8()? {
                        0 => FusedReadout::After,
                        1 => FusedReadout::Before,
                        2 => FusedReadout::Apart,
                        t => return Err(format!("unknown FusedReadout tag {t}")),
                    },
                    delta_rule: c.bool()?,
                    has_write_gate: c.bool()?,
                    has_chunks: c.bool()?,
                    has_own: c.bool()?,
                    score_tape: c.bool()?,
                    query_tape: c.bool()?,
                    wide: c.bool()?,
                    whole: c.bool()?,
                    step_exponents: c.bool()?,
                },
                2 => FusedStageKind::Gemm {
                    m: c.u64()?,
                    n: c.u64()?,
                    k: c.u64()?,
                    batch: c.u64()?,
                    transpose_a: c.bool()?,
                    transpose_b: c.bool()?,
                    accum_dtype: tag_dtype(c.u8()?)?,
                    cta_group: c.u8()?,
                },
                3 => {
                    let mode = match c.u8()? {
                        0 => RowReduceMode::Sum,
                        1 => RowReduceMode::Max,
                        2 => RowReduceMode::Mean,
                        3 => RowReduceMode::RmsNorm { eps_bits: c.u32()? },
                        4 => RowReduceMode::LayerNorm { eps_bits: c.u32()? },
                        5 => RowReduceMode::Softmax,
                        t => return Err(format!("unknown RowReduceMode tag {t}")),
                    };
                    FusedStageKind::RowReduce { mode, has_weight: c.bool()? }
                }
                4 => FusedStageKind::Elementwise { hook_program: c.string()? },
                t => return Err(format!("unknown FusedStageKind tag {t}")),
            };
            let n_ops = c.checked_count(5)?;
            let mut operands = Vec::with_capacity(n_ops);
            for _ in 0..n_ops {
                operands.push(c.val_ref()?);
            }
            let n_res = c.checked_count(5)?;
            let mut result_dtypes = Vec::with_capacity(n_res);
            for _ in 0..n_res {
                result_dtypes.push(tag_dtype(c.u8()?)?);
            }
            let mut result_shapes = Vec::with_capacity(n_res);
            for _ in 0..n_res {
                result_shapes.push(c.shape()?);
            }
            stages.push(FusedStage { kind, operands, result_dtypes, result_shapes });
        }
        let n_br = c.checked_count(19)?;
        let mut bridges = Vec::with_capacity(n_br);
        for _ in 0..n_br {
            bridges.push(FusedBridge {
                producer_stage: c.u32()?,
                producer_output: c.u32()?,
                consumer_stage: c.u32()?,
                consumer_operand: c.u32()?,
                handoff_dtype: tag_dtype(c.u8()?)?,
                placement: match c.u8()? {
                    0 => BridgePlacement::OnChipOnly,
                    1 => BridgePlacement::OnChipAndMaterialize,
                    2 => BridgePlacement::ReduceAcrossGrid,
                    t => return Err(format!("unknown BridgePlacement tag {t}")),
                },
                space: match c.u8()? {
                    0 => BridgeSpace::Auto,
                    1 => BridgeSpace::Smem,
                    2 => BridgeSpace::Tmem,
                    t => return Err(format!("unknown BridgeSpace tag {t}")),
                },
            });
        }
        if c.pos != bytes.len() {
            return Err(format!("trailing {} bytes in TiledFusedDag", bytes.len() - c.pos));
        }
        let dag = Self { version, inputs, outputs, stages, bridges, accurate };
        dag.validate().map_err(|e| format!("decoded TiledFusedDag invalid: {e:?}"))?;
        Ok(dag)
    }
}

/// Lowers a validated [`TiledFusedDag`] onto one certified [`TiledProgram`].
///
/// Dispatches each producer->consumer chain onto on-chip SMEM or Blackwell TS `MemorySpace::Tmem`
/// bridges (`tmem_lhs_bindings`) with optional GMEM materialization (`OnChipAndMaterialize`) or
/// grid reduction (`ReduceAcrossGrid`), then statically certifies the result via
/// [`validate_tiled_program`].
pub fn build_tiled_fused_program(
    name: impl Into<String>,
    dag: &TiledFusedDag,
    caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    dag.validate()?;
    let name = name.into();
    let prog = match dag.stages.as_slice() {
        [
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
        ] => build_gemm_chain_program(&name, dag, None, caps)?,
        [
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
            FusedStage { kind: FusedStageKind::Elementwise { hook_program }, .. },
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
        ] => build_gemm_chain_program(&name, dag, Some(hook_program.as_str()), caps)?,
        [
            FusedStage { kind: FusedStageKind::RowReduce { mode, has_weight }, .. },
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
        ] => build_row_reduce_gemm_program(&name, dag, *mode, *has_weight, caps)?,
        [
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
            FusedStage { kind: FusedStageKind::Elementwise { hook_program }, .. },
        ] => build_gemm_epilogue_program(&name, dag, hook_program, caps)?,
        [
            FusedStage { kind: FusedStageKind::Attention { .. }, .. },
            FusedStage { kind: FusedStageKind::Elementwise { hook_program }, .. },
        ] => build_attention_post_program(&name, dag, hook_program, caps)?,
        [
            FusedStage { kind: FusedStageKind::Attention { .. }, .. },
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
        ] => build_attention_gemm_program(&name, dag, caps)?,
        [
            FusedStage { kind: FusedStageKind::Recurrence { .. }, .. },
            FusedStage { kind: FusedStageKind::Gemm { .. }, .. },
        ] => build_recurrence_gemm_program(&name, dag, caps)?,
        _ => {
            return Err(bad_dag(format!(
                "unsupported TiledFusedDag stage topology ({} stages)",
                dag.stages.len()
            )));
        }
    };
    validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Resolves `val_ref` as `FusedValueRef::ExternalInput(idx)` and returns `(idx, &slot)`.
fn expect_ext<'a>(
    dag: &'a TiledFusedDag,
    val_ref: FusedValueRef,
    label: &str,
) -> Result<(usize, &'a FusedTensorSlot), TiledProgramError> {
    let FusedValueRef::ExternalInput(idx) = val_ref else {
        return Err(bad_dag(format!("{label} must bind an ExternalInput, got {val_ref:?}")));
    };
    let i = idx as usize;
    let slot = dag.inputs.get(i).ok_or_else(|| bad_dag(format!("{label}: input {idx} out of bounds")))?;
    Ok((i, slot))
}

/// Resolves the unique `FusedBridge` feeding `(consumer_stage, consumer_operand)` from
/// `(producer_stage, producer_output)`.
fn expect_bridge<'a>(
    dag: &'a TiledFusedDag,
    ps: u32,
    po: u32,
    cs: u32,
    co: u32,
    label: &str,
) -> Result<&'a FusedBridge, TiledProgramError> {
    dag.bridges
        .iter()
        .find(|b| b.producer_stage == ps && b.producer_output == po && b.consumer_stage == cs && b.consumer_operand == co)
        .ok_or_else(|| bad_dag(format!("{label}: missing bridge ({ps},{po}) -> ({cs},{co})")))
}

/// Validates and unpacks a supported `FusedStageKind::Gemm` (`batch=1`, `!transpose_a`,
/// `accum_dtype=F32`, `cta_group=1`, positive dims).
fn resolve_gemm(stage: &FusedStage, label: &str) -> Result<(u64, u64, u64, bool), TiledProgramError> {
    let FusedStageKind::Gemm {
        m, n, k, batch, transpose_a, transpose_b, accum_dtype, cta_group,
    } = stage.kind
    else {
        return Err(bad_dag(format!("{label}: expected Gemm stage")));
    };
    if m == 0 || n == 0 || k == 0 || batch != 1 || transpose_a || accum_dtype != ScalarDType::F32 || cta_group != 1 {
        return Err(bad_dag(format!(
            "{label}: requires positive m/n/k, batch=1, !transpose_a, accum_dtype=F32, cta_group=1"
        )));
    }
    Ok((m, n, k, transpose_b))
}

/// Rejects `BridgeSpace::Tmem` when the current builder lowers strictly through SMEM.
fn reject_tmem_bridge(bridge: &FusedBridge, label: &str) -> Result<(), TiledProgramError> {
    if bridge.space == BridgeSpace::Tmem {
        return Err(bad_dag(format!("{label}: BridgeSpace::Tmem is unsupported for this chain/target")));
    }
    Ok(())
}

/// Verifies every declared `dag.inputs` / `dag.outputs` slot is bound bijectively, matches the
/// actual bound GMEM view's dtype and global shape (`ViewTileMap::global_shape` or `view.shape`),
/// and reorders GMEM input/output views inside `views` to match `dag.inputs` (`0..n_in`) and
/// `dag.outputs` (`0..n_out`) 1:1 while preserving every `TensorView.id`.
fn finish_gmem_order(
    views: &mut Vec<TensorView>,
    tile_maps: &[ViewTileMap],
    dag: &TiledFusedDag,
    input_bindings: &[(usize, u32)],
    output_bindings: &[(usize, u32)],
) -> Result<(), TiledProgramError> {
    let n_inputs = dag.inputs.len();
    let n_outputs = dag.outputs.len();
    let mut in_by_slot: Vec<Option<u32>> = vec![None; n_inputs];
    for &(ext_idx, vid) in input_bindings {
        if ext_idx >= n_inputs || in_by_slot[ext_idx].replace(vid).is_some() {
            return Err(bad_dag(format!("duplicate or out-of-range ExternalInput({ext_idx}) binding")));
        }
    }
    let in_order: Vec<u32> = in_by_slot
        .into_iter()
        .enumerate()
        .map(|(i, v)| v.ok_or_else(|| bad_dag(format!("ExternalInput({i}) is unused by DAG"))))
        .collect::<Result<_, _>>()?;

    let mut out_by_slot: Vec<Option<u32>> = vec![None; n_outputs];
    for &(out_idx, vid) in output_bindings {
        if out_idx >= n_outputs || out_by_slot[out_idx].replace(vid).is_some() {
            return Err(bad_dag(format!("duplicate or out-of-range output({out_idx}) binding")));
        }
    }
    let out_order: Vec<u32> = out_by_slot
        .into_iter()
        .enumerate()
        .map(|(i, v)| v.ok_or_else(|| bad_dag(format!("declared output({i}) is unbound"))))
        .collect::<Result<_, _>>()?;

    fn gshape_of<'a>(v: &'a TensorView, tile_maps: &'a [ViewTileMap]) -> &'a [u64] {
        tile_maps
            .iter()
            .find(|t| t.view_id == v.id)
            .map_or(v.shape.as_slice(), |t| t.global_shape.as_slice())
    }
    let old = std::mem::take(views);
    let mut by_id: BTreeMap<u32, TensorView> = old.into_iter().map(|v| (v.id, v)).collect();
    for (slot_i, vid) in in_order.into_iter().enumerate() {
        let v = by_id.remove(&vid).ok_or_else(|| bad_dag(format!("missing GMEM input view {vid}")))?;
        if v.space != MemorySpace::Gmem || v.is_output {
            return Err(bad_dag(format!("view {vid} is not a GMEM input")));
        }
        let decl = &dag.inputs[slot_i];
        let gs = gshape_of(&v, tile_maps);
        if v.dtype != decl.dtype || gs != decl.shape.as_slice() {
            return Err(bad_dag(format!(
                "input {slot_i} declared ({:?}, {:?}) disagrees with bound view ({:?}, {:?})",
                decl.dtype, decl.shape, v.dtype, gs
            )));
        }
        views.push(v);
    }
    for (slot_i, vid) in out_order.into_iter().enumerate() {
        let v = by_id.remove(&vid).ok_or_else(|| bad_dag(format!("missing GMEM output view {vid}")))?;
        if v.space != MemorySpace::Gmem || !v.is_output {
            return Err(bad_dag(format!("view {vid} is not a GMEM output")));
        }
        let decl = &dag.outputs[slot_i];
        let gs = gshape_of(&v, tile_maps);
        if v.dtype != decl.dtype || gs != decl.shape.as_slice() {
            return Err(bad_dag(format!(
                "output {slot_i} declared ({:?}, {:?}) disagrees with bound view ({:?}, {:?})",
                decl.dtype, decl.shape, v.dtype, gs
            )));
        }
        views.push(v);
    }
    for (_, v) in by_id {
        if v.space == MemorySpace::Gmem {
            return Err(bad_dag(format!("unbound GMEM view {} left in schedule", v.id)));
        }
        views.push(v);
    }
    Ok(())
}

/// Maps `dag.outputs` onto a fixed set of produced `(source, view_id)` pairs, checking that every
/// declared output matches one produced result (in any declared order) and no source is duplicated.
fn match_declared_outputs(
    dag: &TiledFusedDag,
    produced: &[(FusedValueRef, u32)],
) -> Result<Vec<(usize, u32)>, TiledProgramError> {
    let mut bindings = Vec::with_capacity(dag.outputs.len());
    for (out_idx, out) in dag.outputs.iter().enumerate() {
        let Some(&(_, vid)) = produced.iter().find(|&&(src, _)| src == out.source) else {
            return Err(bad_dag(format!(
                "declared output {out_idx} references unsupported/unmaterialized source {:?}",
                out.source
            )));
        };
        bindings.push((out_idx, vid));
    }
    Ok(bindings)
}

/// Lowers `Gemm1(A[M,K1] @ W1[K1,N1]) -> [Elementwise(hook)] -> Gemm2(H[M,N1] @ W2[N1,N2])`
/// with the intermediate `H[tm, N1]` kept strictly on-chip (Blackwell TS `Tmem` when eligible,
/// else swizzled `Smem`), supporting `OnChipAndMaterialize` and `ReduceAcrossGrid`.
fn build_gemm_chain_program(
    name: &str,
    dag: &TiledFusedDag,
    mid_hook: Option<&str>,
    caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    let g1_idx = 0usize;
    let g2_idx = if mid_hook.is_some() { 2usize } else { 1usize };
    let (m, n1, k1, tb1) = resolve_gemm(&dag.stages[g1_idx], "GemmChain stage 0")?;
    let (m2, n2, k2, tb2) = resolve_gemm(&dag.stages[g2_idx], "GemmChain stage 2")?;
    if m != m2 || n1 != k2 {
        return Err(bad_dag("Gemm chain requires matching M and N1 == K2"));
    }
    let (a_in, a_slot) = expect_ext(dag, dag.stages[g1_idx].operands[0], "Gemm1 A")?;
    let (w1_in, w1_slot) = expect_ext(dag, dag.stages[g1_idx].operands[1], "Gemm1 W1")?;
    let (w2_in, w2_slot) = expect_ext(dag, dag.stages[g2_idx].operands[1], "Gemm2 W2")?;
    let (mid_src, ew_in_dt) = if mid_hook.is_some() {
        let br_ew = expect_bridge(dag, 0, 0, 1, 0, "GemmChain G1->EW")?;
        reject_tmem_bridge(br_ew, "GemmChain G1->EW")?;
        if br_ew.placement != BridgePlacement::OnChipOnly {
            return Err(bad_dag("GemmChain G1->EW requires OnChipOnly bridge"));
        }
        if dag.stages[1].operands.len() != 1 {
            return Err(bad_dag("GemmChain intermediate Elementwise currently supports 1 operand"));
        }
        (FusedValueRef::StageOutput { stage: 1, output: 0 }, Some(br_ew.handoff_dtype))
    } else {
        (FusedValueRef::StageOutput { stage: 0, output: 0 }, None)
    };
    let FusedValueRef::StageOutput { stage: mid_ps, output: mid_po } = mid_src else { unreachable!() };
    let bridge_in_g2 = expect_bridge(dag, mid_ps, mid_po, g2_idx as u32, 0, "GemmChain -> G2 LHS")?;
    let a_dt = a_slot.dtype;
    if w1_slot.dtype != a_dt {
        return Err(bad_dag("GemmChain W1 dtype must match A dtype"));
    }
    let h_dt = bridge_in_g2.handoff_dtype;
    if w2_slot.dtype != h_dt {
        return Err(bad_dag("GemmChain W2 dtype must match bridge handoff_dtype"));
    }
    let y_src = FusedValueRef::StageOutput { stage: g2_idx as u32, output: 0 };
    let out_slot = dag
        .outputs
        .iter()
        .find(|o| o.source == y_src)
        .ok_or_else(|| bad_dag("GemmChain must declare final Gemm2 output"))?;
    let out_dt = out_slot.dtype;
    if out_slot.shape != [m, n2] {
        return Err(bad_dag("GemmChain output shape must match [M, N2]"));
    }
    let want_mid_out = dag.outputs.iter().any(|o| o.source == mid_src);
    if want_mid_out && bridge_in_g2.placement != BridgePlacement::OnChipAndMaterialize {
        return Err(bad_dag("GemmChain mid output declared without OnChipAndMaterialize bridge"));
    }
    if !want_mid_out && bridge_in_g2.placement == BridgePlacement::OnChipAndMaterialize {
        return Err(bad_dag("OnChipAndMaterialize bridge requires matching declared mid output"));
    }
    if bridge_in_g2.placement == BridgePlacement::ReduceAcrossGrid && out_dt != ScalarDType::F32 {
        return Err(bad_dag("ReduceAcrossGrid requires F32 output dtype"));
    }

    let tm: u64 = if caps.max_tmem_columns > 0 && m >= 128 && m.is_multiple_of(128) {
        128
    } else if m >= 64 && m.is_multiple_of(64) {
        64
    } else {
        m.min(64)
    };
    let tn1 = n1;
    let materialize_mid = want_mid_out;
    // When materializing `H`, keep one CTA per M-tile (`gy = 1`) so only one CTA writes `mid_g`
    // (avoiding duplicate Y writers rejected by `tile_graph.rs`) and step `N2` inside the CTA.
    let tn2 = if materialize_mid { n2.min(128) } else { n2.min(64) };
    let tk1 = if caps.max_tmem_columns > 0 && k1 <= 128 && n1 <= 64 {
        k1
    } else {
        k1.min(64)
    };
    if !n1.is_multiple_of(16) || !k1.is_multiple_of(16) || !n2.is_multiple_of(8) {
        return Err(bad_dag("Gemm chain requires K1%16==0, N1%16==0, N2%8==0"));
    }
    let gx = u32::try_from(m.div_ceil(tm)).map_err(|_| bad_dag("grid X overflow"))?;
    let n2_tiles = n2.div_ceil(tn2);
    let n2_in_loop = materialize_mid && n2_tiles > 1;
    let gy = if n2_in_loop {
        1u32
    } else {
        u32::try_from(n2_tiles).map_err(|_| bad_dag("grid Y overflow"))?
    };
    let threads = 128u32;

    let a_bytes = a_dt.byte_size_of(tm * tk1);
    let w1_bytes = a_dt.byte_size_of(tk1 * tn1);
    let w2_bytes = h_dt.byte_size_of(tn1 * tn2);
    let h_f32_bytes = ScalarDType::F32.byte_size_of(tm * tn1);
    let h_dt_bytes = h_dt.byte_size_of(tm * tn1);
    let ew_pre_bytes = ew_in_dt
        .filter(|&edt| edt != ScalarDType::F32)
        .map_or(0u64, |edt| edt.byte_size_of(tm * tn1));
    let ts_smem_est = a_bytes
        + w1_bytes
        + h_f32_bytes
        + ew_pre_bytes
        + h_dt_bytes
        + w2_bytes
        + 4096;

    let use_tmem_ts = !n2_in_loop
        && k1 == tk1
        && caps.max_tmem_columns > 0
        && tm == 128
        && matches!(h_dt, ScalarDType::Bf16 | ScalarDType::F16)
        && matches!(bridge_in_g2.space, BridgeSpace::Auto | BridgeSpace::Tmem)
        && n1 <= 128
        && tn2 <= 128
        && ts_smem_est <= caps.max_smem_bytes;
    if bridge_in_g2.space == BridgeSpace::Tmem && !use_tmem_ts {
        return Err(bad_dag("GemmChain: BridgeSpace::Tmem requested but shape/target/options cannot lower TS TMEM"));
    }

    let (w1_shape, w1_gshape) = rhs_tile_and_global_shape(tb1, tk1, tn1, k1, n1);
    let (w2_shape, w2_gshape) = rhs_tile_and_global_shape(tb2, tn1, tn2, n1, n2);
    if a_slot.shape != [m, k1] || w1_slot.shape != w1_gshape || w2_slot.shape != w2_gshape {
        return Err(bad_dag("GemmChain input tensor shape mismatch with stage dimensions"));
    }

    let mut views = vec![
        TensorView::row_major(0, a_dt, vec![tm, tk1], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, a_dt, w1_shape.clone(), &["k", "n"], MemorySpace::Gmem, false),
        TensorView::row_major(2, h_dt, w2_shape.clone(), &["k", "n"], MemorySpace::Gmem, false),
        TensorView::row_major(3, out_dt, vec![tm, tn2], &["m", "n"], MemorySpace::Gmem, true),
        TensorView::row_major(4, a_dt, vec![tm, tk1], &["m", "k"], MemorySpace::Smem, false),
        TensorView::row_major(5, a_dt, w1_shape, &["k", "n"], MemorySpace::Smem, false),
    ];

    let mut ops = Vec::new();
    let mut atts = BTreeMap::new();

    let mid_g_id = materialize_mid.then(|| {
        let id = views.len() as u32;
        views.push(TensorView::row_major(id, h_dt, vec![tm, tn1], &["m", "n"], MemorySpace::Gmem, true));
        id
    });

    if use_tmem_ts {
        let h_f32_s = views.len() as u32;
        views.push(TensorView::row_major(h_f32_s, ScalarDType::F32, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
        let h_cast_s = views.len() as u32;
        views.push(TensorView::row_major(h_cast_s, h_dt, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
        let h_tmem = views.len() as u32;
        views.push(TensorView::row_major(h_tmem, h_dt, vec![tm, tn1], &["m", "n"], MemorySpace::Tmem, false));
        let w2_s = views.len() as u32;
        views.push(TensorView::row_major(w2_s, h_dt, w2_shape, &["k", "n"], MemorySpace::Smem, false));
        let o_tmem = views.len() as u32;
        views.push(TensorView::row_major(o_tmem, ScalarDType::F32, vec![tm, tn2], &["m", "n"], MemorySpace::Tmem, false));

        let cols_stage1 = checked_tmem_alloc_ncols(tn1 as u32)
            .map_err(|e| bad_dag(format!("TMEM stage-1 alloc overflow: {e}")))?;
        let cols_stage2 = checked_tmem_alloc_ncols((tn1 / 2) as u32 + tn2 as u32)
            .map_err(|e| bad_dag(format!("TMEM stage-2 alloc overflow: {e}")))?;
        let h_f32_tmem = views.len() as u32;
        views.push(TensorView::row_major(h_f32_tmem, ScalarDType::F32, vec![tm, tn1], &["m", "n"], MemorySpace::Tmem, false));

        // Reuse TMEM columns across non-overlapping stage-1 (`h_f32_tmem`) and stage-2
        // (`h_tmem + o_tmem`) lifetimes so peak TMEM allocation equals `max(tn1, tn1/2 + tn2)`.
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: cols_stage1, cta_group: 1, role: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: w1_bytes, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 2, dst: w2_s, ring: None, slot: 0, bytes: w2_bytes, role: 0, multicast_mask: 0 });
        let p1_op = ops.len();
        ops.push(ScheduleOp::Product { lhs: 4, rhs: 5, acc: h_f32_tmem, m: tm as u32, n: tn1 as u32, k: tk1 as u32, cta_group: 1, role: 0 });
        if tb1 {
            atts.insert(p1_op, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        }
        ops.push(ScheduleOp::AsyncCopy { src: h_f32_tmem, dst: h_f32_s, ring: None, slot: 0, bytes: h_f32_bytes, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: cols_stage1, cta_group: 1, role: 0 });
        let ew_src = if let Some(edt) = ew_in_dt
            && edt != ScalarDType::F32
        {
            let h_pre_ew = views.len() as u32;
            views.push(TensorView::row_major(h_pre_ew, edt, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
            ops.push(ScheduleOp::elementwise(vec![h_f32_s], h_pre_ew, 0));
            h_pre_ew
        } else {
            h_f32_s
        };
        let ew_op = ops.len();
        ops.push(ScheduleOp::Elementwise { inputs: vec![ew_src], output: h_cast_s, role: 0, accurate_subnormal_lift: false, fast_flush_approx: false });
        if let Some(hook) = mid_hook {
            atts.insert(ew_op, TileOpAttachment::Hook { program_canonical: hook.to_owned() });
        }
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        if let Some(mg) = mid_g_id {
            ops.push(ScheduleOp::AsyncCopy { src: h_cast_s, dst: mg, ring: None, slot: 0, bytes: h_dt_bytes, role: 0, multicast_mask: 0 });
        }
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 1, columns: cols_stage2, cta_group: 1, role: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: h_cast_s, dst: h_tmem, ring: None, slot: 0, bytes: h_dt_bytes, role: 0, multicast_mask: 0 });
        let p2_op = ops.len();
        ops.push(ScheduleOp::Product { lhs: h_tmem, rhs: w2_s, acc: o_tmem, m: tm as u32, n: tn2 as u32, k: tn1 as u32, cta_group: 1, role: 0 });
        if tb2 {
            atts.insert(p2_op, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        }
        let drain_op = ops.len();
        ops.push(ScheduleOp::AsyncCopy {
            src: o_tmem,
            dst: 3,
            ring: None,
            slot: 0,
            bytes: out_dt.byte_size_of(tm * tn2),
            role: 0,
            multicast_mask: 0,
        });
        if bridge_in_g2.placement == BridgePlacement::ReduceAcrossGrid {
            atts.insert(drain_op, TileOpAttachment::Drain(DrainMode::ReduceAdd));
        } else {
            atts.insert(drain_op, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
        }
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 1, columns: cols_stage2, cta_group: 1, role: 0 });
    } else {
        let h_partial = views.len() as u32;
        views.push(TensorView::row_major(h_partial, ScalarDType::F32, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
        let h_state = views.len() as u32;
        views.push(TensorView::row_major(h_state, ScalarDType::F32, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
        let h_scan = views.len() as u32;
        views.push(TensorView::row_major(h_scan, ScalarDType::F32, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
        let h_mid = views.len() as u32;
        views.push(TensorView::row_major(h_mid, h_dt, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
        let w2_s = views.len() as u32;
        views.push(TensorView::row_major(w2_s, h_dt, w2_shape, &["k", "n"], MemorySpace::Smem, false));
        let o_s = views.len() as u32;
        views.push(TensorView::row_major(o_s, ScalarDType::F32, vec![tm, tn2], &["m", "n"], MemorySpace::Smem, false));

        let k1_tiles = k1.div_ceil(tk1);
        ops.push(ScheduleOp::GenericStore { dst: h_state, space: MemorySpace::Smem, role: 0 });
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        if !n2_in_loop {
            ops.push(ScheduleOp::AsyncCopy { src: 2, dst: w2_s, ring: None, slot: 0, bytes: w2_bytes, role: 0, multicast_mask: 0 });
        }
        ops.push(ScheduleOp::LoopStart { trip_count_hint: k1_tiles, role: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 4, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
        ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 5, ring: None, slot: 0, bytes: w1_bytes, role: 0, multicast_mask: 0 });
        let p1_op = ops.len();
        ops.push(ScheduleOp::Product { lhs: 4, rhs: 5, acc: h_partial, m: tm as u32, n: tn1 as u32, k: tk1 as u32, cta_group: 1, role: 0 });
        if tb1 {
            atts.insert(p1_op, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        }
        ops.push(ScheduleOp::ScanStep { state: h_state, input: h_partial, output: h_scan, role: 0 });
        ops.push(ScheduleOp::LoopEnd { role: 0 });

        let ew_src = if let Some(edt) = ew_in_dt
            && edt != ScalarDType::F32
        {
            let h_pre_ew = views.len() as u32;
            views.push(TensorView::row_major(h_pre_ew, edt, vec![tm, tn1], &["m", "n"], MemorySpace::Smem, false));
            ops.push(ScheduleOp::elementwise(vec![h_state], h_pre_ew, 0));
            h_pre_ew
        } else {
            h_state
        };
        let ew_op = ops.len();
        ops.push(ScheduleOp::Elementwise { inputs: vec![ew_src], output: h_mid, role: 0, accurate_subnormal_lift: false, fast_flush_approx: false });
        if let Some(hook) = mid_hook {
            atts.insert(ew_op, TileOpAttachment::Hook { program_canonical: hook.to_owned() });
        }
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
        if let Some(mg) = mid_g_id {
            ops.push(ScheduleOp::AsyncCopy { src: h_mid, dst: mg, ring: None, slot: 0, bytes: h_dt_bytes, role: 0, multicast_mask: 0 });
        }
        if n2_in_loop {
            ops.push(ScheduleOp::LoopStart { trip_count_hint: n2_tiles, role: 0 });
            ops.push(ScheduleOp::AsyncCopy { src: 2, dst: w2_s, ring: None, slot: 0, bytes: w2_bytes, role: 0, multicast_mask: 0 });
        }
        push_proj_product_and_drain(
            &mut ops, &mut atts, (h_mid, w2_s, o_s, 3), (tm as u32, tn2 as u32, tn1 as u32), tb2, bridge_in_g2.placement, out_dt,
        )?;
        if n2_in_loop {
            ops.push(ScheduleOp::LoopEnd { role: 0 });
        }
    }

    let n2_src = if n2_in_loop { TileIndexSource::Loop(0) } else { TileIndexSource::Grid(GridAxis::Y) };
    let mut tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![m, k1],
            mappings: if use_tmem_ts {
                vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm }]
            } else {
                vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm },
                    TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk1 },
                ]
            },
        },
        ViewTileMap {
            view_id: 1,
            global_shape: w1_gshape,
            mappings: if use_tmem_ts {
                vec![]
            } else {
                vec![TileDimMap { axis: usize::from(tb1), source: TileIndexSource::Loop(0), step: tk1 }]
            },
        },
        ViewTileMap {
            view_id: 2,
            global_shape: w2_gshape,
            mappings: vec![TileDimMap { axis: usize::from(!tb2), source: n2_src, step: tn2 }],
        },
        ViewTileMap {
            view_id: 3,
            global_shape: vec![m, n2],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm },
                TileDimMap { axis: 1, source: n2_src, step: tn2 },
            ],
        },
    ];
    let mut produced = vec![(y_src, 3u32)];
    if let Some(mg) = mid_g_id {
        tile_maps.push(ViewTileMap {
            view_id: mg,
            global_shape: vec![m, n1],
            mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm }],
        });
        produced.push((mid_src, mg));
    }
    let out_bindings = match_declared_outputs(dag, &produced)?;
    finish_gmem_order(&mut views, &tile_maps, dag, &[(a_in, 0), (w1_in, 1), (w2_in, 2)], &out_bindings)?;

    let mut sched = KernelSchedule::uniform_single_role(
        name, KernelFamily::Gemm, LaunchVariant::Main, [gx, gy, 1], threads, views, ops,
    );
    if dag.accurate {
        sched.precision = crate::ir::PrecisionMode::Accurate;
    }
    Ok(TiledProgram { schedule: sched, grid_remap: GridRemap::Identity, tile_maps, op_attachments: atts, physical_layout: None })
}

fn push_proj_product_and_drain(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    (lhs, rhs, acc, out_g): (u32, u32, u32, u32),
    (m, n, k): (u32, u32, u32),
    transpose_b: bool,
    placement: BridgePlacement,
    out_dt: ScalarDType,
) -> Result<(), TiledProgramError> {
    let p_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group: 1, role: 0 });
    if transpose_b {
        atts.insert(p_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    }
    if placement == BridgePlacement::ReduceAcrossGrid || out_dt == ScalarDType::F32 {
        if placement == BridgePlacement::ReduceAcrossGrid && out_dt != ScalarDType::F32 {
            return Err(bad_dag("ReduceAcrossGrid projection drain requires F32 output dtype"));
        }
        let y_copy = ops.len();
        ops.push(ScheduleOp::AsyncCopy {
            src: acc, dst: out_g, ring: None, slot: 0,
            bytes: ScalarDType::F32.byte_size_of(u64::from(m) * u64::from(n)),
            role: 0, multicast_mask: 0,
        });
        if placement == BridgePlacement::ReduceAcrossGrid {
            atts.insert(y_copy, TileOpAttachment::Drain(DrainMode::ReduceAdd));
        }
    } else {
        ops.push(ScheduleOp::elementwise(vec![acc], out_g, 0));
    }
    Ok(())
}

/// Lowers `RowReduce(RmsNorm) -> Gemm(X_norm[M,K] @ W[K,N])` keeping `X_norm` strictly on-chip.
fn build_row_reduce_gemm_program(
    name: &str,
    dag: &TiledFusedDag,
    mode: RowReduceMode,
    has_weight: bool,
    caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    if dag.accurate {
        return Err(bad_dag("RowReduce -> Gemm does not yet support accurate=true"));
    }
    let RowReduceMode::RmsNorm { eps_bits } = mode else {
        return Err(bad_dag("RowReduce -> Gemm currently lowers RowReduceMode::RmsNorm"));
    };
    let (m, n, k, tb) = resolve_gemm(&dag.stages[1], "RowReduce -> Gemm stage 1")?;
    let bridge = expect_bridge(dag, 0, 0, 1, 0, "RowReduce -> Gemm")?;
    reject_tmem_bridge(bridge, "RowReduce -> Gemm")?;
    if bridge.placement == BridgePlacement::OnChipAndMaterialize {
        return Err(bad_dag("RowReduce -> Gemm does not support OnChipAndMaterialize"));
    }
    let (x_in, x_slot) = expect_ext(dag, dag.stages[0].operands[0], "RowReduce X")?;
    let gamma_in = if has_weight {
        let (gi, gs) = expect_ext(dag, dag.stages[0].operands[1], "RowReduce gamma")?;
        if gs.dtype != x_slot.dtype || gs.shape != [k] {
            return Err(bad_dag("RowReduce gamma dtype/shape mismatch"));
        }
        Some(gi)
    } else {
        None
    };
    let (w_in, w_slot) = expect_ext(dag, dag.stages[1].operands[1], "RowReduce -> Gemm W")?;
    let x_dt = x_slot.dtype;
    let norm_dt = bridge.handoff_dtype;
    // Choose the widest legal `(tm, tn)` tile whose aligned physical SMEM (including 128B per-view
    // alignment and control/barrier tail) fits `caps.max_smem_bytes`.
    let round128 = |b: u64| b.div_ceil(128) * 128;
    let row_reduce_gemm_fits = |tm: u64, tn: u64| -> bool {
        let can_tmem = caps.max_tmem_columns > 0
            && tm == 128
            && matches!(norm_dt, ScalarDType::Bf16 | ScalarDType::F16)
            && k.is_multiple_of(16)
            && tn.is_multiple_of(8)
            && tn <= 128
            && u32::try_from(tn)
                .ok()
                .and_then(|c| checked_tmem_alloc_ncols(c).ok())
                .is_some_and(|cols| cols <= caps.max_tmem_columns);
        let mut smem = round128(x_dt.byte_size_of(tm * k))
            .saturating_add(round128(norm_dt.byte_size_of(tm * k)))
            .saturating_add(round128(norm_dt.byte_size_of(k * tn)))
            .saturating_add(128);
        if has_weight {
            smem = smem.saturating_add(round128(x_dt.byte_size_of(k)));
        }
        if !can_tmem {
            smem = smem.saturating_add(round128(ScalarDType::F32.byte_size_of(tm * tn)));
        }
        smem <= caps.max_smem_bytes
    };
    let mut tile_candidates: Vec<(u64, u64)> = Vec::new();
    if caps.max_tmem_columns > 0 && m >= 128 && m.is_multiple_of(128) {
        if n >= 128 && n.is_multiple_of(128) {
            tile_candidates.push((128, 128));
        }
        for &cn_cap in &[64u64, 32, 16, 8] {
            let cn = n.min(cn_cap);
            if cn > 0 && !tile_candidates.contains(&(128, cn)) {
                tile_candidates.push((128, cn));
            }
        }
    }
    let mut m_choices: Vec<u64> = Vec::new();
    for &cm_cap in &[64u64, 32, 16, 8, 4, 2, 1] {
        let cm = m.min(cm_cap);
        if cm > 0 && !m_choices.contains(&cm) {
            m_choices.push(cm);
        }
    }
    let mut n_choices: Vec<u64> = Vec::new();
    for &cn_cap in &[64u64, 32, 16, 8, 4, 2, 1] {
        let cn = n.min(cn_cap);
        if cn > 0 && !n_choices.contains(&cn) {
            n_choices.push(cn);
        }
    }
    let mut smem_candidates: Vec<(u64, u64)> = Vec::with_capacity(m_choices.len() * n_choices.len());
    for &cm in &m_choices {
        for &cn in &n_choices {
            smem_candidates.push((cm, cn));
        }
    }
    smem_candidates.sort_by(|&(am, an), &(bm, bn)| {
        let a_tc = am.is_multiple_of(16) && an.is_multiple_of(8);
        let b_tc = bm.is_multiple_of(16) && bn.is_multiple_of(8);
        b_tc.cmp(&a_tc)
            .then_with(|| (bm * bn).cmp(&(am * an)))
            .then_with(|| bm.cmp(&am))
            .then_with(|| bn.cmp(&an))
    });
    for cand in smem_candidates {
        if !tile_candidates.contains(&cand) {
            tile_candidates.push(cand);
        }
    }
    let (tm, tn) = tile_candidates
        .into_iter()
        .find(|&(cm, cn)| row_reduce_gemm_fits(cm, cn))
        .ok_or_else(|| {
            bad_dag(format!(
                "RowReduce -> Gemm ({m}x{k}x{n}) exceeds SMEM budget ({} B) for all legal tiles",
                caps.max_smem_bytes
            ))
        })?;
    let (w_shape, w_gshape) = rhs_tile_and_global_shape(tb, k, tn, k, n);
    if x_slot.shape != [m, k] || w_slot.dtype != norm_dt || w_slot.shape != w_gshape {
        return Err(bad_dag("RowReduce -> Gemm input shape/dtype mismatch"));
    }
    let y_src = FusedValueRef::StageOutput { stage: 1, output: 0 };
    if dag.outputs.len() != 1 || dag.outputs[0].source != y_src || dag.outputs[0].shape != [m, n] {
        return Err(bad_dag("RowReduce -> Gemm expects single [M, N] output from stage 1"));
    }
    let out_dt = dag.outputs[0].dtype;
    if bridge.placement == BridgePlacement::ReduceAcrossGrid && out_dt != ScalarDType::F32 {
        return Err(bad_dag("ReduceAcrossGrid projection drain requires F32 output dtype"));
    }
    let gx = u32::try_from(m.div_ceil(tm)).map_err(|_| bad_dag("grid X overflow"))?;
    let gy = u32::try_from(n.div_ceil(tn)).map_err(|_| bad_dag("grid Y overflow"))?;
    let use_tmem = caps.max_tmem_columns > 0
        && tm == 128
        && matches!(norm_dt, ScalarDType::Bf16 | ScalarDType::F16)
        && k.is_multiple_of(16)
        && tn.is_multiple_of(8)
        && tn <= 128;

    let mut views = vec![
        TensorView::row_major(0, x_dt, vec![tm, k], &["m", "k"], MemorySpace::Gmem, false),
    ];
    let gamma_g = has_weight.then(|| {
        let id = views.len() as u32;
        views.push(TensorView::row_major(id, x_dt, vec![k], &["k"], MemorySpace::Gmem, false));
        id
    });
    let w_g = views.len() as u32;
    views.push(TensorView::row_major(w_g, norm_dt, w_shape.clone(), &["k", "n"], MemorySpace::Gmem, false));
    let out_g = views.len() as u32;
    views.push(TensorView::row_major(out_g, out_dt, vec![tm, tn], &["m", "n"], MemorySpace::Gmem, true));
    let x_s = views.len() as u32;
    views.push(TensorView::row_major(x_s, x_dt, vec![tm, k], &["m", "k"], MemorySpace::Smem, false));
    let gamma_s = has_weight.then(|| {
        let id = views.len() as u32;
        views.push(TensorView::row_major(id, x_dt, vec![k], &["k"], MemorySpace::Smem, false));
        id
    });
    let xn_s = views.len() as u32;
    views.push(TensorView::row_major(xn_s, norm_dt, vec![tm, k], &["m", "k"], MemorySpace::Smem, false));
    let w_s = views.len() as u32;
    views.push(TensorView::row_major(w_s, norm_dt, w_shape, &["k", "n"], MemorySpace::Smem, false));
    let o_acc = views.len() as u32;
    views.push(TensorView::row_major(
        o_acc,
        ScalarDType::F32,
        vec![tm, tn],
        &["m", "n"],
        if use_tmem { MemorySpace::Tmem } else { MemorySpace::Smem },
        false,
    ));

    let mut ops = Vec::new();
    let tmem_cols = if use_tmem {
        let cols = checked_tmem_alloc_ncols(tn as u32)
            .map_err(|e| bad_dag(format!("RowReduce -> Gemm TMEM alloc overflow: {e}")))?;
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: cols, cta_group: 1, role: 0 });
        Some(cols)
    } else {
        None
    };
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: x_s, ring: None, slot: 0, bytes: x_dt.byte_size_of(tm * k), role: 0, multicast_mask: 0 });
    if let (Some(gg), Some(gs)) = (gamma_g, gamma_s) {
        ops.push(ScheduleOp::AsyncCopy { src: gg, dst: gs, ring: None, slot: 0, bytes: x_dt.byte_size_of(k), role: 0, multicast_mask: 0 });
    }
    ops.push(ScheduleOp::AsyncCopy { src: w_g, dst: w_s, ring: None, slot: 0, bytes: norm_dt.byte_size_of(k * tn), role: 0, multicast_mask: 0 });
    let mut atts = BTreeMap::new();
    let red_op = ops.len();
    ops.push(ScheduleOp::Reduce { src: x_s, dst: xn_s, axis: 1, role: 0 });
    atts.insert(red_op, TileOpAttachment::Reduce(ReduceKind::RmsNorm {
        eps_bits,
        weight_view: gamma_s,
        inv_view: None,
    }));
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    if let Some(cols) = tmem_cols {
        let p_idx = ops.len();
        ops.push(ScheduleOp::Product { lhs: xn_s, rhs: w_s, acc: o_acc, m: tm as u32, n: tn as u32, k: k as u32, cta_group: 1, role: 0 });
        if tb {
            atts.insert(p_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        }
        let drain_op = ops.len();
        ops.push(ScheduleOp::AsyncCopy {
            src: o_acc,
            dst: out_g,
            ring: None,
            slot: 0,
            bytes: out_dt.byte_size_of(tm * tn),
            role: 0,
            multicast_mask: 0,
        });
        if bridge.placement == BridgePlacement::ReduceAcrossGrid {
            atts.insert(drain_op, TileOpAttachment::Drain(DrainMode::ReduceAdd));
        } else {
            atts.insert(drain_op, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
        }
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: cols, cta_group: 1, role: 0 });
    } else {
        push_proj_product_and_drain(
            &mut ops, &mut atts, (xn_s, w_s, o_acc, out_g), (tm as u32, tn as u32, k as u32), tb, bridge.placement, out_dt,
        )?;
    }

    let tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: vec![m, k], mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm }] },
        ViewTileMap { view_id: w_g, global_shape: w_gshape, mappings: vec![TileDimMap { axis: usize::from(!tb), source: TileIndexSource::Grid(GridAxis::Y), step: tn }] },
        ViewTileMap {
            view_id: out_g,
            global_shape: vec![m, n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn },
            ],
        },
    ];
    let mut in_bindings = vec![(x_in, 0u32), (w_in, w_g)];
    if let (Some(gi), Some(gg)) = (gamma_in, gamma_g) {
        in_bindings.push((gi, gg));
    }
    finish_gmem_order(&mut views, &tile_maps, dag, &in_bindings, &[(0, out_g)])?;
    let sched = KernelSchedule::uniform_single_role(
        name, KernelFamily::Gemm, LaunchVariant::Main, [gx, gy, 1], 128, views, ops,
    );
    Ok(TiledProgram { schedule: sched, grid_remap: GridRemap::Identity, tile_maps, op_attachments: atts, physical_layout: None })
}

/// Lowers `Gemm -> Elementwise(hook)` epilogue fusion on top of `build_tiled_gemm_program`.
fn build_gemm_epilogue_program(
    name: &str,
    dag: &TiledFusedDag,
    hook_program: &str,
    caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    let (m, n, k, tb) = resolve_gemm(&dag.stages[0], "Gemm -> Elementwise stage 0")?;
    let bridge = expect_bridge(dag, 0, 0, 1, 0, "Gemm -> Elementwise")?;
    reject_tmem_bridge(bridge, "Gemm -> Elementwise")?;
    if bridge.placement != BridgePlacement::OnChipOnly {
        return Err(bad_dag("Gemm -> Elementwise requires OnChipOnly bridge"));
    }
    if dag.stages[1].operands.len() != 1 {
        return Err(bad_dag("Gemm -> Elementwise currently supports unary (0-side) hook epilogues"));
    }
    let (a_in, a_slot) = expect_ext(dag, dag.stages[0].operands[0], "Gemm A")?;
    let (b_in, b_slot) = expect_ext(dag, dag.stages[0].operands[1], "Gemm B")?;
    let a_dt = a_slot.dtype;
    let (_, b_gshape) = rhs_tile_and_global_shape(tb, k.min(64), n.min(64), k, n);
    if a_slot.shape != [m, k] || b_slot.dtype != a_dt || b_slot.shape != b_gshape {
        return Err(bad_dag("Gemm -> Elementwise input shape/dtype mismatch"));
    }
    let y_src = FusedValueRef::StageOutput { stage: 1, output: 0 };
    if dag.outputs.len() != 1 || dag.outputs[0].source != y_src || dag.outputs[0].shape != [m, n] {
        return Err(bad_dag("Gemm -> Elementwise expects single [M, N] output from stage 1"));
    }
    let out_dt = dag.outputs[0].dtype;
    let tm = if caps.max_tmem_columns > 0 && m >= 128 && m.is_multiple_of(128) { 128 } else { m.min(64) } as u32;
    let tn = n.min(64) as u32;
    let tk = k.min(64) as u32;
    let mut prog = crate::tile_graph::build_tiled_gemm_program(
        name, (m, n, k), (tm, tn, tk), a_dt, MemorySpace::Smem, 128, GridRemap::Identity, 1,
    )?;
    if tb {
        for v in prog.schedule.views.iter_mut().filter(|v| v.id == 1 || v.id == 4) {
            v.shape.swap(0, 1);
        }
        if let Some(tm_b) = prog.tile_maps.iter_mut().find(|t| t.view_id == 1) {
            tm_b.global_shape.swap(0, 1);
            for d in &mut tm_b.mappings {
                d.axis = 1 - d.axis;
            }
        }
        if let Some(p_idx) = prog.schedule.ops.iter().position(|o| matches!(o, ScheduleOp::Product { .. })) {
            prog.op_attachments.insert(p_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
        }
    }
    if let Some(v) = prog.schedule.views.iter_mut().find(|v| v.id == 2) {
        v.dtype = out_dt;
    }
    if let Some(&ScheduleOp::AsyncCopy { src, dst, .. }) = prog.schedule.ops.last() {
        let last_idx = prog.schedule.ops.len() - 1;
        // Honor declared `bridge.handoff_dtype` rounding before entering the epilogue hook.
        let hook_in = if bridge.handoff_dtype != ScalarDType::F32 {
            let round_id = prog.schedule.views.iter().map(|v| v.id).max().unwrap_or(0) + 1;
            prog.schedule.views.push(TensorView::row_major(
                round_id, bridge.handoff_dtype, vec![u64::from(tm), u64::from(tn)], &["m", "n"], MemorySpace::Smem, false,
            ));
            prog.schedule.ops[last_idx] = ScheduleOp::elementwise(vec![src], round_id, 0);
            let hook_idx = prog.schedule.ops.len();
            prog.schedule.ops.push(ScheduleOp::elementwise(vec![round_id], dst, 0));
            prog.op_attachments.insert(hook_idx, TileOpAttachment::Hook { program_canonical: hook_program.to_owned() });
            round_id
        } else {
            prog.schedule.ops[last_idx] = ScheduleOp::elementwise(vec![src], dst, 0);
            prog.op_attachments.insert(last_idx, TileOpAttachment::Hook { program_canonical: hook_program.to_owned() });
            src
        };
        let _ = hook_in;
    }
    finish_gmem_order(&mut prog.schedule.views, &prog.tile_maps, dag, &[(a_in, 0), (b_in, 1)], &[(0, 2)])?;
    if dag.accurate {
        prog.schedule.precision = crate::ir::PrecisionMode::Accurate;
    }
    Ok(prog)
}

/// Lowers `Attention -> Elementwise(hook)` keeping the attention output tile on-chip.
fn build_attention_post_program(
    name: &str,
    dag: &TiledFusedDag,
    hook_program: &str,
    _caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    if dag.accurate {
        return Err(bad_dag("Attention -> Elementwise does not yet support accurate=true"));
    }
    let FusedStageKind::Attention {
        heads_q, heads_kv, head_dim, value_dim, scale_bits, causal, softcap_bits,
        window_left, window_right, has_bias, has_mask, has_sinks, has_seg_ids, bshd: false,
        lse_log2,
    } = dag.stages[0].kind
    else {
        return Err(bad_dag("Attention -> Elementwise currently expects BHSD Attention stage"));
    };
    if head_dim != value_dim || has_bias || has_mask || has_sinks || has_seg_ids {
        return Err(bad_dag("Attention -> Elementwise expects plain equal-dim Q/K/V"));
    }
    let bridge = expect_bridge(dag, 0, 0, 1, 0, "Attention -> Elementwise")?;
    reject_tmem_bridge(bridge, "Attention -> Elementwise")?;
    if bridge.placement != BridgePlacement::OnChipOnly {
        return Err(bad_dag("Attention -> Elementwise requires OnChipOnly bridge"));
    }
    if dag.stages[0].operands.len() != 3 || dag.stages[1].operands.len() != 1 {
        return Err(bad_dag("Attention -> Elementwise expects 3 Q/K/V operands and unary hook"));
    }
    let (q_in, q_slot) = expect_ext(dag, dag.stages[0].operands[0], "Attention Q")?;
    let (k_in, k_slot) = expect_ext(dag, dag.stages[0].operands[1], "Attention K")?;
    let (v_in, v_slot) = expect_ext(dag, dag.stages[0].operands[2], "Attention V")?;
    let (q_sh, k_sh, v_sh) = (&q_slot.shape, &k_slot.shape, &v_slot.shape);
    if q_sh.len() != 4 || k_sh.len() != 4 || v_sh != k_sh || k_slot.dtype != q_slot.dtype || v_slot.dtype != q_slot.dtype {
        return Err(bad_dag("Attention inputs must be matching rank-4 [B, H, S, D]"));
    }
    if q_sh[0] != k_sh[0] || q_sh[1] != u64::from(heads_q) || k_sh[1] != u64::from(heads_kv) || q_sh[3] != u64::from(head_dim) || k_sh[3] != u64::from(head_dim) {
        return Err(bad_dag("Attention Q/K/V shapes disagree with stage metadata"));
    }
    let y_src = FusedValueRef::StageOutput { stage: 1, output: 0 };
    let lse_src = FusedValueRef::StageOutput { stage: 0, output: 1 };
    let out_slot = dag
        .outputs
        .iter()
        .find(|o| o.source == y_src)
        .ok_or_else(|| bad_dag("Attention -> Elementwise must declare stage 1 output"))?;
    let export_lse = dag.outputs.iter().any(|o| o.source == lse_src);
    let cfg = FlashAttentionConfig {
        batch: q_sh[0],
        num_q_heads: u64::from(heads_q),
        num_kv_heads: u64::from(heads_kv),
        seq_q: q_sh[2],
        seq_kv: k_sh[2],
        head_dim: u64::from(head_dim),
        tile_q: (q_sh[2].min(64)) as u32,
        tile_kv: (k_sh[2].min(64)) as u32,
        io_dtype: q_slot.dtype,
        out_dtype: bridge.handoff_dtype,
        scale_bits,
        softcap_bits,
        causal,
        window_left: window_left.map(|w| w as i32),
        window_right: window_right.map(|w| w as i32),
        bias: None,
        mask: None,
        sinks: SinksKind::None,
        has_segment_ids: false,
        has_q_start: false,
        lse_log2,
    };
    let mut prog = build_tiled_bhsd_flash_attention_fwd(
        name, cfg, MemorySpace::Smem, 128, GridRemap::Identity,
    )?;
    let gmem_outs: Vec<u32> = prog
        .schedule
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Gmem && v.is_output)
        .map(|v| v.id)
        .collect();
    if gmem_outs.len() != 2 {
        return Err(bad_dag("expected [O, LSE] outputs from build_tiled_bhsd_flash_attention_fwd"));
    }
    let (o_g, lse_g) = (gmem_outs[0], gmem_outs[1]);
    if let Some(v) = prog.schedule.views.iter_mut().find(|v| v.id == o_g) {
        v.dtype = out_slot.dtype;
    }
    // Rewrite final `O` GMEM copy into an on-chip hooked `Elementwise` drain and strip `lse_g`
    // when undeclared in `dag.outputs`.
    let old_ops = std::mem::take(&mut prog.schedule.ops);
    let old_atts = std::mem::take(&mut prog.op_attachments);
    for (idx, op) in old_ops.into_iter().enumerate() {
        if !export_lse && matches!(op, ScheduleOp::AsyncCopy { dst, .. } if dst == lse_g) {
            continue;
        }
        let new_idx = prog.schedule.ops.len();
        if let ScheduleOp::AsyncCopy { src, dst, .. } = op
            && dst == o_g
        {
            prog.schedule.ops.push(ScheduleOp::Elementwise {
                inputs: vec![src],
                output: dst,
                role: 0,
                accurate_subnormal_lift: false,
                fast_flush_approx: false,
            });
            prog.op_attachments.insert(new_idx, TileOpAttachment::Hook { program_canonical: hook_program.to_owned() });
        } else {
            prog.schedule.ops.push(op);
            if let Some(att) = old_atts.get(&idx) {
                prog.op_attachments.insert(new_idx, att.clone());
            }
        }
    }
    if !export_lse {
        prog.schedule.views.retain(|v| v.id != lse_g);
        prog.tile_maps.retain(|t| t.view_id != lse_g);
    }
    let mut produced = vec![(y_src, o_g)];
    if export_lse {
        produced.push((lse_src, lse_g));
    }
    let out_bindings = match_declared_outputs(dag, &produced)?;
    finish_gmem_order(&mut prog.schedule.views, &prog.tile_maps, dag, &[(q_in, 0), (k_in, 1), (v_in, 2)], &out_bindings)?;
    Ok(prog)
}

/// Appends `W_o` projection loop (`n_tiles >= 1`) over `o_cast_s [m_tile, k_dim] @ W_o -> y_g`,
/// contracting across heads via `DrainMode::ReduceAdd` when `reduce_heads` is set.
#[allow(clippy::too_many_arguments)]
fn push_head_proj_n_loop(
    ops: &mut Vec<ScheduleOp>,
    atts: &mut BTreeMap<usize, TileOpAttachment>,
    (w_g, w_s, o_cast_s, y_s, y_g): (u32, u32, u32, u32, u32),
    (m_tile, tn, k_dim): (u32, u32, u32),
    n_tiles: u64,
    w_bytes: u64,
    transpose_b: bool,
    reduce_heads: bool,
    w_preloaded: bool,
    out_dt: ScalarDType,
) -> Result<(), TiledProgramError> {
    let placement = if reduce_heads {
        BridgePlacement::ReduceAcrossGrid
    } else {
        BridgePlacement::OnChipOnly
    };
    if n_tiles > 1 {
        ops.push(ScheduleOp::LoopStart { trip_count_hint: n_tiles, role: 0 });
    }
    if !w_preloaded {
        ops.push(ScheduleOp::AsyncCopy { src: w_g, dst: w_s, ring: None, slot: 0, bytes: w_bytes, role: 0, multicast_mask: 0 });
    }
    push_proj_product_and_drain(ops, atts, (o_cast_s, w_s, y_s, y_g), (m_tile, tn, k_dim), transpose_b, placement, out_dt)?;
    if n_tiles > 1 {
        ops.push(ScheduleOp::LoopEnd { role: 0 });
    }
    Ok(())
}

/// Builds tile-map & tensor shape for a flattened `[B*S, N]` or rank-3 `[B, S, N]` projection output.
fn build_proj_output_view_and_map(
    out_slot: &FusedOutputSlot,
    view_id: u32,
    (batch, seq_len, n): (u64, u64, u64),
    (tile_s, tn): (u64, u64),
    n_tiles: u64,
) -> Result<(TensorView, ViewTileMap), TiledProgramError> {
    let mut mappings = Vec::with_capacity(3);
    if out_slot.shape.len() == 3 {
        if out_slot.shape != [batch, seq_len, n] {
            return Err(bad_dag("rank-3 projection output shape mismatch"));
        }
        if batch > 1 {
            mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
        }
        mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tile_s });
        if n_tiles > 1 {
            mappings.push(TileDimMap { axis: 2, source: TileIndexSource::Loop(0), step: tn });
        }
        Ok((
            TensorView::row_major(view_id, out_slot.dtype, vec![1, tile_s, tn], &["b", "s", "n"], MemorySpace::Gmem, true),
            ViewTileMap { view_id, global_shape: vec![batch, seq_len, n], mappings },
        ))
    } else if out_slot.shape.len() == 2 {
        if out_slot.shape != [batch * seq_len, n] {
            return Err(bad_dag("rank-2 projection output shape mismatch"));
        }
        if batch > 1 && !seq_len.is_multiple_of(tile_s) {
            return Err(bad_dag("ragged multi-batch projection output requires rank-3 [B, S, N] shape"));
        }
        if batch > 1 {
            mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: seq_len });
        }
        mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tile_s });
        if n_tiles > 1 {
            mappings.push(TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tn });
        }
        Ok((
            TensorView::row_major(view_id, out_slot.dtype, vec![tile_s, tn], &["bs", "n"], MemorySpace::Gmem, true),
            ViewTileMap { view_id, global_shape: vec![batch * seq_len, n], mappings },
        ))
    } else {
        Err(bad_dag("projection output must be rank 2 [B*S, N] or rank 3 [B, S, N]"))
    }
}

/// Lowers production multi-head BHSD/BSHD `Attention -> Gemm(O @ W_o)` keeping normalized head
/// outputs `O_h [tq, D]` strictly on-chip (GQA, causal, softcap, sliding window, bias, mask,
/// sinks, segment IDs, optional escaping `LSE`), contracting multi-head `W_o [Hq*D, N]` via
/// `DrainMode::ReduceAdd` across heads and reusing `O_h` across all `N` tiles.
///
/// GMEM input order: `[Q, K, V, bias?, mask?, sinks?, q_seg?, kv_seg?, W_o]`.
/// GMEM output order: `[Y, LSE?]` (`Y` is `[B*Sq, N]` or `[B, Sq, N]`).
fn build_attention_gemm_program(
    name: &str,
    dag: &TiledFusedDag,
    caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    if dag.accurate {
        return Err(bad_dag("Attention -> Gemm does not yet support accurate=true"));
    }
    let FusedStageKind::Attention {
        heads_q, heads_kv, head_dim, value_dim, scale_bits, causal, softcap_bits,
        window_left, window_right, has_bias, has_mask, has_sinks, has_seg_ids, bshd, lse_log2,
    } = dag.stages[0].kind
    else {
        unreachable!()
    };
    let (m, n, k, tb) = resolve_gemm(&dag.stages[1], "Attention -> Gemm stage 1")?;
    let bridge = expect_bridge(dag, 0, 0, 1, 0, "Attention -> Gemm")?;
    reject_tmem_bridge(bridge, "Attention -> Gemm")?;
    if bridge.placement == BridgePlacement::OnChipAndMaterialize {
        return Err(bad_dag("Attention -> Gemm does not support OnChipAndMaterialize"));
    }
    if heads_q == 0 || heads_kv == 0 || !heads_q.is_multiple_of(heads_kv) || head_dim != value_dim {
        return Err(bad_dag("Attention -> Gemm requires valid GQA heads and head_dim == value_dim"));
    }
    let d64 = u64::from(head_dim);
    if u64::from(heads_q) * d64 != k {
        return Err(bad_dag("Attention -> Gemm requires Gemm K == heads_q * value_dim"));
    }
    let expected_attn_ops =
        3 + usize::from(has_bias) + usize::from(has_mask) + usize::from(has_sinks) + 2 * usize::from(has_seg_ids);
    if dag.stages[0].operands.len() != expected_attn_ops {
        return Err(bad_dag("Attention -> Gemm stage 0 operand count mismatch"));
    }
    let (q_in, q_slot) = expect_ext(dag, dag.stages[0].operands[0], "Attention Q")?;
    let (k_in, k_slot) = expect_ext(dag, dag.stages[0].operands[1], "Attention K")?;
    let (v_in, v_slot) = expect_ext(dag, dag.stages[0].operands[2], "Attention V")?;
    let (w_in, w_slot) = expect_ext(dag, dag.stages[1].operands[1], "Attention -> Gemm W_o")?;
    let (q_sh, k_sh, v_sh) = (&q_slot.shape, &k_slot.shape, &v_slot.shape);
    if q_sh.len() != 4 || k_sh.len() != 4 || v_sh != k_sh || k_slot.dtype != q_slot.dtype || v_slot.dtype != q_slot.dtype {
        return Err(bad_dag("Attention -> Gemm requires matching rank-4 Q/K/V"));
    }
    let (batch, seq_q, seq_kv) = if bshd {
        if q_sh[2] != u64::from(heads_q) || k_sh[2] != u64::from(heads_kv) || q_sh[3] != d64 || k_sh[3] != d64 || q_sh[0] != k_sh[0] {
            return Err(bad_dag("BSHD Q/K shape mismatch"));
        }
        (q_sh[0], q_sh[1], k_sh[1])
    } else {
        if q_sh[1] != u64::from(heads_q) || k_sh[1] != u64::from(heads_kv) || q_sh[3] != d64 || k_sh[3] != d64 || q_sh[0] != k_sh[0] {
            return Err(bad_dag("BHSD Q/K shape mismatch"));
        }
        (q_sh[0], q_sh[2], k_sh[2])
    };
    if batch * seq_q != m {
        return Err(bad_dag("Attention -> Gemm requires Gemm M == B * Sq"));
    }
    let io_dt = q_slot.dtype;
    let h_dt = bridge.handoff_dtype;
    let (_, w_gshape) = rhs_tile_and_global_shape(tb, d64, n.min(64), k, n);
    if w_slot.dtype != h_dt || w_slot.shape != w_gshape {
        return Err(bad_dag("Attention -> Gemm W_o shape/dtype mismatch"));
    }

    // Resolve optional auxiliary input specs from stage 0 operands in schema order.
    let mut cur_op = 3usize;
    let mut aux_ext_indices = Vec::new();
    let bias = if has_bias {
        let (bi, s) = expect_ext(dag, dag.stages[0].operands[cur_op], "Attention bias")?;
        cur_op += 1;
        aux_ext_indices.push(bi);
        if s.shape.len() != 4 {
            return Err(bad_dag("Attention bias must be rank 4"));
        }
        Some((s.shape[0], s.shape[1], s.dtype))
    } else {
        None
    };
    let mask = if has_mask {
        let (mi, s) = expect_ext(dag, dag.stages[0].operands[cur_op], "Attention mask")?;
        cur_op += 1;
        aux_ext_indices.push(mi);
        if s.shape.len() != 4 {
            return Err(bad_dag("Attention mask must be rank 4"));
        }
        Some((s.shape[0], s.shape[1], s.dtype))
    } else {
        None
    };
    let sinks = if has_sinks {
        let (si, s) = expect_ext(dag, dag.stages[0].operands[cur_op], "Attention sinks")?;
        cur_op += 1;
        aux_ext_indices.push(si);
        if s.shape.len() == 1 {
            SinksKind::PerHead
        } else {
            SinksKind::PerQuery
        }
    } else {
        SinksKind::None
    };
    if has_seg_ids {
        let (qsi, _) = expect_ext(dag, dag.stages[0].operands[cur_op], "Attention q_seg")?;
        let (kvsi, _) = expect_ext(dag, dag.stages[0].operands[cur_op + 1], "Attention kv_seg")?;
        aux_ext_indices.push(qsi);
        aux_ext_indices.push(kvsi);
    }

    let y_src = FusedValueRef::StageOutput { stage: 1, output: 0 };
    let lse_src = FusedValueRef::StageOutput { stage: 0, output: 1 };
    let y_out_slot = dag
        .outputs
        .iter()
        .find(|o| o.source == y_src)
        .ok_or_else(|| bad_dag("Attention -> Gemm must declare stage 1 output"))?;
    let export_lse = dag.outputs.iter().any(|o| o.source == lse_src);

    // Build decreasing legal `(tile_q, tile_kv, tile_n)` candidates and select the largest tile
    // whose lifetime-checked physical SMEM overlay fits `caps.max_smem_bytes` (never accepting an
    // over-budget layout). Overlaying dead KV-loop views (`q_s`/`o_s`, `s_s`/`pv_s`/`y_s`, and
    // `acc_s`/`w_s`) lets `D=128, 128Q x 64K x 64N` fit in <= 232,448 B on Blackwell (`tcgen05`)
    // and `D=256` fit cleanly in <= 232,448 B without spilling.
    let mut tn_cands: Vec<u32> = Vec::with_capacity(3);
    for cap_n in [64u64, 32, 16] {
        let cand_tn = n.min(cap_n) as u32;
        if cand_tn > 0 && !tn_cands.contains(&cand_tn) {
            tn_cands.push(cand_tn);
        }
    }
    let mut qk_cands: Vec<(u32, u32)> = Vec::with_capacity(12);
    let mut push_qk = |tq: u32, tkv: u32| {
        if tq > 0 && tkv > 0 && !qk_cands.contains(&(tq, tkv)) {
            qk_cands.push((tq, tkv));
        }
    };
    if caps.max_tmem_columns > 0
        && seq_q >= 128
        && seq_q.is_multiple_of(128)
        && matches!(io_dt, ScalarDType::Bf16 | ScalarDType::F16)
        && matches!(h_dt, ScalarDType::Bf16 | ScalarDType::F16)
        && d64.is_multiple_of(16)
    {
        for cap_kv in [64u64, 32, 16] {
            push_qk(128, seq_kv.min(cap_kv) as u32);
        }
    }
    for (cap_q, cap_kv) in [
        (64u64, 64u64),
        (64, 32),
        (64, 16),
        (32, 32),
        (32, 16),
        (16, 16),
    ] {
        push_qk(seq_q.min(cap_q) as u32, seq_kv.min(cap_kv) as u32);
    }

    let mut chosen: Option<TiledProgram> = None;
    let mut smallest_smem: u64 = u64::MAX;
    'cand: for &(cand_tq, cand_tkv) in &qk_cands {
        for &cand_tn in &tn_cands {
            let tq64 = u64::from(cand_tq);
            let tn64 = u64::from(cand_tn);
            let n_tiles = n.div_ceil(tn64);
            let (w_shape, _) = rhs_tile_and_global_shape(tb, d64, tn64, k, n);
            let w_bytes = h_dt.byte_size_of(d64 * tn64);
            let cfg = FlashAttentionConfig {
                batch,
                num_q_heads: u64::from(heads_q),
                num_kv_heads: u64::from(heads_kv),
                seq_q,
                seq_kv,
                head_dim: d64,
                tile_q: cand_tq,
                tile_kv: cand_tkv,
                io_dtype: io_dt,
                out_dtype: h_dt,
                scale_bits,
                softcap_bits,
                causal,
                window_left: window_left.map(|w| w as i32),
                window_right: window_right.map(|w| w as i32),
                bias,
                mask,
                sinks,
                has_segment_ids: has_seg_ids,
                has_q_start: false,
                lse_log2,
            };
            let mut prog = build_tiled_bhsd_flash_attention_fwd(
                name, cfg, MemorySpace::Smem, 128, GridRemap::Identity,
            )?;

            // For BSHD inputs, permute Q/K/V views & tile_maps axes `1 <-> 2` and update bound axes.
            if bshd {
                for vid in 0..3u32 {
                    if let Some(v) = prog.schedule.views.iter_mut().find(|v| v.id == vid) {
                        v.shape.swap(1, 2);
                        v.dim_names.swap(1, 2);
                    }
                    if let Some(tm) = prog.tile_maps.iter_mut().find(|t| t.view_id == vid) {
                        tm.global_shape.swap(1, 2);
                        for dm in &mut tm.mappings {
                            if dm.axis == 1 {
                                dm.axis = 2;
                            } else if dm.axis == 2 {
                                dm.axis = 1;
                            }
                        }
                    }
                }
                for att in prog.op_attachments.values_mut() {
                    match att {
                        TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
                            kv_bounds_from,
                            score_cfg,
                            ..
                        }) => {
                            if let Some((_, ax)) = kv_bounds_from {
                                *ax = 1;
                            }
                            if let Some((_, ax)) = &mut score_cfg.q_bounds_from {
                                *ax = 1;
                            }
                        }
                        TileOpAttachment::Reduce(ReduceKind::FlashSoftmaxFinalize {
                            q_bounds_from: Some((_, ax)),
                            ..
                        }) => {
                            *ax = 1;
                        }
                        _ => {}
                    }
                }
            }

            let gmem_ins: Vec<u32> = prog
                .schedule
                .views
                .iter()
                .filter(|v| v.space == MemorySpace::Gmem && !v.is_output)
                .map(|v| v.id)
                .collect();
            let gmem_outs: Vec<u32> = prog
                .schedule
                .views
                .iter()
                .filter(|v| v.space == MemorySpace::Gmem && v.is_output)
                .map(|v| v.id)
                .collect();
            if gmem_outs.len() != 2 || gmem_ins.len() != 3 + aux_ext_indices.len() {
                return Err(bad_dag("unexpected GMEM view count from build_tiled_bhsd_flash_attention_fwd"));
            }
            let (o_g, lse_g) = (gmem_outs[0], gmem_outs[1]);

            let (y_view, y_tm) = build_proj_output_view_and_map(
                y_out_slot, o_g, (batch, seq_q, n), (tq64, tn64), n_tiles,
            )?;
            if let Some(v) = prog.schedule.views.iter_mut().find(|v| v.id == o_g) {
                *v = y_view;
            }
            if let Some(tm) = prog.tile_maps.iter_mut().find(|t| t.view_id == o_g) {
                *tm = y_tm;
            }
            if !export_lse {
                prog.schedule.views.retain(|v| v.id != lse_g);
                prog.tile_maps.retain(|t| t.view_id != lse_g);
            }

            let next_id = prog.schedule.views.iter().map(|v| v.id).max().unwrap_or(0) + 1;
            let (w_g, w_s, y_s) = (next_id, next_id + 1, next_id + 2);
            let mut w_maps = Vec::with_capacity(2);
            if heads_q > 1 {
                w_maps.push(TileDimMap {
                    axis: usize::from(tb),
                    source: TileIndexSource::Grid(GridAxis::Y),
                    step: d64,
                });
            }
            if n_tiles > 1 {
                w_maps.push(TileDimMap {
                    axis: usize::from(!tb),
                    source: TileIndexSource::Loop(0),
                    step: tn64,
                });
            }
            prog.schedule.views.push(TensorView::row_major(w_g, h_dt, w_shape.clone(), &["k", "n"], MemorySpace::Gmem, false));
            prog.tile_maps.push(ViewTileMap { view_id: w_g, global_shape: w_gshape.clone(), mappings: w_maps });
            prog.schedule.views.push(TensorView::row_major(w_s, h_dt, w_shape, &["k", "n"], MemorySpace::Smem, false));
            prog.schedule.views.push(TensorView::row_major(y_s, ScalarDType::F32, vec![tq64, tn64], &["q", "n"], MemorySpace::Smem, false));

            let old_ops = std::mem::take(&mut prog.schedule.ops);
            let old_atts = std::mem::take(&mut prog.op_attachments);
            let mut o_s_id = None;
            let mut q_s_id = None;
            let mut s_s_id = None;
            let mut pv_s_id = None;
            let mut acc_s_id = None;
            for (idx, op) in old_ops.into_iter().enumerate() {
                match op {
                    ScheduleOp::Product { lhs, acc, .. } => {
                        if q_s_id.is_none() {
                            q_s_id = Some(lhs);
                            s_s_id = Some(acc);
                        } else {
                            pv_s_id = Some(acc);
                        }
                    }
                    ScheduleOp::ScanStep { state, .. } => {
                        acc_s_id = Some(state);
                    }
                    ScheduleOp::AsyncCopy { src, dst, .. } if dst == o_g => {
                        o_s_id = Some(src);
                        continue;
                    }
                    ScheduleOp::AsyncCopy { dst, .. } if !export_lse && dst == lse_g => {
                        continue;
                    }
                    _ => {}
                }
                let new_idx = prog.schedule.ops.len();
                prog.schedule.ops.push(op);
                if let Some(att) = old_atts.get(&idx) {
                    prog.op_attachments.insert(new_idx, att.clone());
                }
            }
            let (Some(q_s), Some(s_s), Some(pv_s), Some(acc_s), Some(o_s)) =
                (q_s_id, s_s_id, pv_s_id, acc_s_id, o_s_id)
            else {
                return Err(bad_dag("missing FlashAttention intermediate views for Attention -> Gemm"));
            };
            prog.schedule.ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
            push_head_proj_n_loop(
                &mut prog.schedule.ops,
                &mut prog.op_attachments,
                (w_g, w_s, o_s, y_s, o_g),
                (cand_tq, cand_tn, head_dim),
                n_tiles,
                w_bytes,
                tb,
                heads_q > 1 || bridge.placement == BridgePlacement::ReduceAcrossGrid,
                false,
                y_out_slot.dtype,
            )?;

            let mut in_bindings = vec![(q_in, gmem_ins[0]), (k_in, gmem_ins[1]), (v_in, gmem_ins[2]), (w_in, w_g)];
            for (ai, &ext_idx) in aux_ext_indices.iter().enumerate() {
                in_bindings.push((ext_idx, gmem_ins[3 + ai]));
            }
            let mut produced = vec![(y_src, o_g)];
            if export_lse {
                produced.push((lse_src, lse_g));
            }
            let out_bindings = match_declared_outputs(dag, &produced)?;
            finish_gmem_order(&mut prog.schedule.views, &prog.tile_maps, dag, &in_bindings, &out_bindings)?;

            let view_bytes = |vid: u32| -> u64 {
                prog.schedule.views.iter().find(|v| v.id == vid).map_or(0, TensorView::bytes)
            };
            let layout = PhysicalSmemLayout {
                slabs: vec![
                    SmemOverlaySlab {
                        name: "attn_q_o".into(),
                        align_bytes: 128,
                        members: vec![
                            SmemSlabMember { region: SmemRegion::View(q_s), byte_offset: 0, extent: view_bytes(q_s) },
                            SmemSlabMember { region: SmemRegion::View(o_s), byte_offset: 0, extent: view_bytes(o_s) },
                        ],
                    },
                    SmemOverlaySlab {
                        name: "attn_s_pv_y".into(),
                        align_bytes: 128,
                        members: vec![
                            SmemSlabMember { region: SmemRegion::View(s_s), byte_offset: 0, extent: view_bytes(s_s) },
                            SmemSlabMember { region: SmemRegion::View(pv_s), byte_offset: 0, extent: view_bytes(pv_s) },
                            SmemSlabMember { region: SmemRegion::View(y_s), byte_offset: 0, extent: view_bytes(y_s) },
                        ],
                    },
                    SmemOverlaySlab {
                        name: "attn_acc_w".into(),
                        align_bytes: 128,
                        members: vec![
                            SmemSlabMember { region: SmemRegion::View(acc_s), byte_offset: 0, extent: view_bytes(acc_s) },
                            SmemSlabMember { region: SmemRegion::View(w_s), byte_offset: 0, extent: view_bytes(w_s) },
                        ],
                    },
                ],
                compact_tail_packing: true,
            };
            let plan = crate::ir::validate_schedule_op_contracts_with_attachments_and_layout(
                &prog.schedule,
                &prog.op_attachments,
                Some(&layout),
                None,
            )
            .map_err(|e| bad_dag(format!("Attention -> Gemm overlay invalid: {e:?}")))?;
            let phys_bytes = plan
                .physical_smem_bytes
                .ok_or_else(|| bad_dag("Attention -> Gemm overlay missing resolved physical bytes"))?;
            // Reserve 256 B headroom for Blackwell TMEM-address / control cells emitted by lowering.
            let needed = phys_bytes.saturating_add(256);
            smallest_smem = smallest_smem.min(needed);
            if needed <= caps.max_smem_bytes {
                prog.physical_layout = Some(layout);
                chosen = Some(prog);
                break 'cand;
            }
        }
    }
    chosen.ok_or_else(|| {
        bad_dag(format!(
            "Attention -> Gemm requires at least {smallest_smem} B physical SMEM (exceeds target limit {} B)",
            caps.max_smem_bytes
        ))
    })
}

/// Lowers production `rime.recurrence_chunk_o` (`schema.rs:855-879, 1759-1777`) -> `Gemm(O @ W_o)`
/// in parallel across `(chunk, head_v, batch)` CTAs (`grid = [NC, Hv, B]`), reading entering
/// `h_chunks [B, Hv, NC, Dk, Dv]`, computing `round(Q * 2^g) @ H + O_intra` (or full-FP32
/// `H`/scores products when `whole=true`, matching standalone `chunk_fwd.rs`), optionally
/// exporting `scores`/`qg` tapes, and contracting multi-head `W_o [Hv*Dv, N]` on-chip.
fn build_recurrence_gemm_program(
    name: &str,
    dag: &TiledFusedDag,
    _caps: &TargetCapabilities,
) -> Result<TiledProgram, TiledProgramError> {
    if dag.accurate {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm does not yet support accurate=true"));
    }
    let FusedStageKind::Recurrence {
        kind: FusedRecurrenceKind::ChunkO,
        chunk_size,
        heads_k,
        heads_v,
        head_dim,
        value_dim,
        decay,
        delta_rule: _,
        has_write_gate,
        has_chunks,
        has_own,
        score_tape,
        query_tape,
        readout,
        ranks,
        wide,
        whole,
        step_exponents,
    } = dag.stages[0].kind
    else {
        return Err(bad_dag("Recurrence -> Gemm currently lowers FusedRecurrenceKind::ChunkO"));
    };
    if has_write_gate
        || has_chunks
        || has_own
        || step_exponents
        || wide
        || readout != FusedReadout::After
        || ranks != 1
        || matches!(decay, FusedDecayKind::PerKeyDim)
    {
        return Err(bad_dag(
            "Recurrence(ChunkO) -> Gemm currently expects After readout, ranks=1, wide=false, None/PerHead decay without chunks/own/write_gate",
        ));
    }
    let (m, n, k, tb) = resolve_gemm(&dag.stages[1], "Recurrence(ChunkO) -> Gemm stage 1")?;
    let bridge = expect_bridge(dag, 0, 0, 1, 0, "Recurrence(ChunkO) -> Gemm")?;
    reject_tmem_bridge(bridge, "Recurrence(ChunkO) -> Gemm")?;
    if bridge.placement == BridgePlacement::OnChipAndMaterialize {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm does not support OnChipAndMaterialize"));
    }
    if heads_k == 0 || heads_v == 0 || !heads_v.is_multiple_of(heads_k) || chunk_size == 0 {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm requires valid GQA heads and chunk_size > 0"));
    }
    let (dk64, dv64, c64) = (u64::from(head_dim), u64::from(value_dim), u64::from(chunk_size));
    if u64::from(heads_v) * dv64 != k {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm requires Gemm K == heads_v * value_dim"));
    }
    let gated = decay == FusedDecayKind::PerHead;
    if dag.stages[0].operands.len() != 4 + usize::from(gated) {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm stage 0 expects [q, k, v_new, h_chunks, decay?]"));
    }
    let (q_in, q_slot) = expect_ext(dag, dag.stages[0].operands[0], "ChunkO q")?;
    let (k_in, k_slot) = expect_ext(dag, dag.stages[0].operands[1], "ChunkO k")?;
    let (v_in, v_slot) = expect_ext(dag, dag.stages[0].operands[2], "ChunkO v_new")?;
    let (h_in, h_slot) = expect_ext(dag, dag.stages[0].operands[3], "ChunkO h_chunks")?;
    let g_in_opt = if gated {
        let (gi, gs) = expect_ext(dag, dag.stages[0].operands[4], "ChunkO decay")?;
        if gs.dtype != ScalarDType::F32 {
            return Err(bad_dag("ChunkO decay must be F32"));
        }
        Some((gi, gs))
    } else {
        None
    };
    let (w_in, w_slot) = expect_ext(dag, dag.stages[1].operands[1], "ChunkO -> Gemm W_o")?;
    let q_sh = &q_slot.shape;
    if q_sh.len() != 4 || q_sh[2] != u64::from(heads_k) || q_sh[3] != dk64 {
        return Err(bad_dag("Recurrence(ChunkO) q must be [B, T, Hk, Dk]"));
    }
    let (batch, seq_len) = (q_sh[0], q_sh[1]);
    if batch * seq_len != m || !seq_len.is_multiple_of(c64) {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm requires M == B * T and T % chunk_size == 0"));
    }
    let num_chunks = seq_len / c64;
    let io_dt = q_slot.dtype;
    let h_in_dt = h_slot.dtype;
    let h_dt = bridge.handoff_dtype;
    if k_slot.dtype != io_dt
        || v_slot.dtype != io_dt
        || k_slot.shape != *q_sh
        || v_slot.shape != [batch, seq_len, u64::from(heads_v), dv64]
        || h_slot.shape != [batch, u64::from(heads_v), num_chunks, dk64, dv64]
    {
        return Err(bad_dag("Recurrence(ChunkO) input shape/dtype mismatch"));
    }
    if let Some((_, gs)) = g_in_opt
        && gs.shape != [batch, seq_len, u64::from(heads_v)]
    {
        return Err(bad_dag("Recurrence(ChunkO) decay shape must be [B, T, Hv]"));
    }
    if whole && h_in_dt != ScalarDType::F32 {
        return Err(bad_dag("Recurrence(ChunkO) whole=true requires F32 h_chunks"));
    }
    let gqa_group = heads_v / heads_k;
    let tn = n.min(64) as u32;
    let tn64 = u64::from(tn);
    let n_tiles = n.div_ceil(tn64);
    let (w_shape, w_gshape) = rhs_tile_and_global_shape(tb, dv64, tn64, k, n);
    if w_slot.dtype != h_dt || w_slot.shape != w_gshape {
        return Err(bad_dag("Recurrence(ChunkO) -> Gemm W_o shape/dtype mismatch"));
    }

    let y_src = FusedValueRef::StageOutput { stage: 1, output: 0 };
    let y_out_slot = dag
        .outputs
        .iter()
        .find(|o| o.source == y_src)
        .ok_or_else(|| bad_dag("Recurrence(ChunkO) -> Gemm must declare stage 1 output"))?;
    let mut rec_res_idx = 1u32;
    let scores_src = score_tape.then(|| {
        let r = FusedValueRef::StageOutput { stage: 0, output: rec_res_idx };
        rec_res_idx += 1;
        r
    });
    let qg_src = query_tape.then(|| {
        let r = FusedValueRef::StageOutput { stage: 0, output: rec_res_idx };
        rec_res_idx += 1;
        r
    });
    let _ = rec_res_idx;

    let gx = u32::try_from(num_chunks).map_err(|_| bad_dag("chunk grid X overflow"))?;
    let gz = u32::try_from(batch).map_err(|_| bad_dag("batch grid Z overflow"))?;
    let mk_bthd_maps = |h_cnt: u32, div: u32| -> Vec<TileDimMap> {
        let mut ms = Vec::with_capacity(3);
        if batch > 1 {
            ms.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
        }
        ms.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: c64 });
        if h_cnt > 1 {
            let src = if div > 1 {
                TileIndexSource::GridDiv { axis: GridAxis::Y, div }
            } else {
                TileIndexSource::Grid(GridAxis::Y)
            };
            ms.push(TileDimMap { axis: 2, source: src, step: 1 });
        }
        ms
    };

    let mut views = Vec::new();
    let mut tile_maps = Vec::new();
    fn push_view(
        views: &mut Vec<TensorView>,
        dt: ScalarDType,
        shape: Vec<u64>,
        names: &[&str],
        space: MemorySpace,
        is_out: bool,
    ) -> u32 {
        let id = views.len() as u32;
        views.push(TensorView::row_major(id, dt, shape, names, space, is_out));
        id
    }

    let q_g = push_view(&mut views, io_dt, vec![1, c64, 1, dk64], &["b", "c", "hk", "dk"], MemorySpace::Gmem, false);
    let k_g = push_view(&mut views, io_dt, vec![1, c64, 1, dk64], &["b", "c", "hk", "dk"], MemorySpace::Gmem, false);
    let v_g = push_view(&mut views, io_dt, vec![1, c64, 1, dv64], &["b", "c", "hv", "dv"], MemorySpace::Gmem, false);
    let h_g = push_view(&mut views, h_in_dt, vec![1, 1, 1, dk64, dv64], &["b", "hv", "nc", "dk", "dv"], MemorySpace::Gmem, false);
    tile_maps.push(ViewTileMap { view_id: q_g, global_shape: vec![batch, seq_len, u64::from(heads_k), dk64], mappings: mk_bthd_maps(heads_k, gqa_group) });
    tile_maps.push(ViewTileMap { view_id: k_g, global_shape: vec![batch, seq_len, u64::from(heads_k), dk64], mappings: mk_bthd_maps(heads_k, gqa_group) });
    tile_maps.push(ViewTileMap { view_id: v_g, global_shape: vec![batch, seq_len, u64::from(heads_v), dv64], mappings: mk_bthd_maps(heads_v, 1) });
    let mut h_maps = Vec::with_capacity(3);
    if batch > 1 {
        h_maps.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 });
    }
    if heads_v > 1 {
        h_maps.push(TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: 1 });
    }
    if num_chunks > 1 {
        h_maps.push(TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: 1 });
    }
    tile_maps.push(ViewTileMap { view_id: h_g, global_shape: vec![batch, u64::from(heads_v), num_chunks, dk64, dv64], mappings: h_maps });

    let g_g = gated.then(|| {
        let id = push_view(&mut views, ScalarDType::F32, vec![1, c64, 1], &["b", "c", "hv"], MemorySpace::Gmem, false);
        tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, seq_len, u64::from(heads_v)], mappings: mk_bthd_maps(heads_v, 1) });
        id
    });
    let w_g = push_view(&mut views, h_dt, w_shape.clone(), &["dv", "n"], MemorySpace::Gmem, false);
    let mut w_maps = Vec::with_capacity(2);
    if heads_v > 1 {
        w_maps.push(TileDimMap { axis: usize::from(tb), source: TileIndexSource::Grid(GridAxis::Y), step: dv64 });
    }
    if n_tiles > 1 {
        w_maps.push(TileDimMap { axis: usize::from(!tb), source: TileIndexSource::Loop(0), step: tn64 });
    }
    tile_maps.push(ViewTileMap { view_id: w_g, global_shape: w_gshape, mappings: w_maps });

    let y_g = views.len() as u32;
    let (y_view, y_tm) = build_proj_output_view_and_map(
        y_out_slot, y_g, (batch, seq_len, n), (c64, tn64), n_tiles,
    )?;
    views.push(y_view);
    tile_maps.push(y_tm);
    let scores_dt = if whole { ScalarDType::F32 } else { io_dt };
    let scores_g = score_tape.then(|| {
        let id = push_view(&mut views, scores_dt, vec![1, c64, 1, c64], &["b", "c", "hv", "c2"], MemorySpace::Gmem, true);
        tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, seq_len, u64::from(heads_v), c64], mappings: mk_bthd_maps(heads_v, 1) });
        id
    });
    let qg_g = query_tape.then(|| {
        let id = push_view(&mut views, io_dt, vec![1, c64, 1, dk64], &["b", "c", "hv", "dk"], MemorySpace::Gmem, true);
        tile_maps.push(ViewTileMap { view_id: id, global_shape: vec![batch, seq_len, u64::from(heads_v), dk64], mappings: mk_bthd_maps(heads_v, 1) });
        id
    });

    // Staged SMEM tiles. When `whole=true`, keep `h_s` and `s_dec_s` in F32 straight into the
    // products (matching standalone `chunk_fwd.rs` / `chunk_bwd.rs:451-456`); when `whole=false`,
    // narrow `h_s` to `io_dt` and compute `qg_s = round_io(Q * exp2(g))` BEFORE `qg_s @ h_s`
    // (matching standalone `chunk_fwd.rs:3174-3180,3221-3229`).
    let prod_dt = if whole { ScalarDType::F32 } else { io_dt };
    let q_s = push_view(&mut views, io_dt, vec![c64, dk64], &["c", "dk"], MemorySpace::Smem, false);
    let k_s = push_view(&mut views, io_dt, vec![c64, dk64], &["c", "dk"], MemorySpace::Smem, false);
    let v_s = push_view(&mut views, io_dt, vec![c64, dv64], &["c", "dv"], MemorySpace::Smem, false);
    let v_prod_s = (prod_dt != io_dt).then(|| push_view(&mut views, prod_dt, vec![c64, dv64], &["c", "dv"], MemorySpace::Smem, false));
    let h_raw_s = (h_in_dt != prod_dt).then(|| push_view(&mut views, h_in_dt, vec![dk64, dv64], &["dk", "dv"], MemorySpace::Smem, false));
    let h_s = push_view(&mut views, prod_dt, vec![dk64, dv64], &["dk", "dv"], MemorySpace::Smem, false);
    let g_s = gated.then(|| push_view(&mut views, ScalarDType::F32, vec![c64], &["c"], MemorySpace::Smem, false));
    let qg_s = (gated || query_tape || prod_dt != io_dt)
        .then(|| push_view(&mut views, prod_dt, vec![c64, dk64], &["c", "dk"], MemorySpace::Smem, false));
    let o_inter_s = push_view(&mut views, ScalarDType::F32, vec![c64, dv64], &["c", "dv"], MemorySpace::Smem, false);
    let s_raw_s = push_view(&mut views, ScalarDType::F32, vec![c64, c64], &["c", "c2"], MemorySpace::Smem, false);
    let s_dec_s = push_view(&mut views, scores_dt, vec![c64, c64], &["c", "c2"], MemorySpace::Smem, false);
    let o_intra_s = push_view(&mut views, ScalarDType::F32, vec![c64, dv64], &["c", "dv"], MemorySpace::Smem, false);
    let o_s = push_view(&mut views, ScalarDType::F32, vec![c64, dv64], &["c", "dv"], MemorySpace::Smem, false);
    let o_cast_s = push_view(&mut views, h_dt, vec![c64, dv64], &["c", "dv"], MemorySpace::Smem, false);
    let w_s = push_view(&mut views, h_dt, w_shape, &["dv", "n"], MemorySpace::Smem, false);
    let y_s = push_view(&mut views, ScalarDType::F32, vec![c64, tn64], &["c", "n"], MemorySpace::Smem, false);

    let one_bits = 1.0f32.to_bits();
    let w_bytes = h_dt.byte_size_of(dv64 * tn64);
    let w_preloaded = n_tiles == 1;
    let mut ops = vec![
        ScheduleOp::AsyncCopy { src: q_g, dst: q_s, ring: None, slot: 0, bytes: io_dt.byte_size_of(c64 * dk64), role: 0, multicast_mask: 0 },
        ScheduleOp::AsyncCopy { src: k_g, dst: k_s, ring: None, slot: 0, bytes: io_dt.byte_size_of(c64 * dk64), role: 0, multicast_mask: 0 },
        ScheduleOp::AsyncCopy { src: v_g, dst: v_s, ring: None, slot: 0, bytes: io_dt.byte_size_of(c64 * dv64), role: 0, multicast_mask: 0 },
    ];
    if let Some(hr) = h_raw_s {
        ops.push(ScheduleOp::AsyncCopy { src: h_g, dst: hr, ring: None, slot: 0, bytes: h_in_dt.byte_size_of(dk64 * dv64), role: 0, multicast_mask: 0 });
    } else {
        ops.push(ScheduleOp::AsyncCopy { src: h_g, dst: h_s, ring: None, slot: 0, bytes: prod_dt.byte_size_of(dk64 * dv64), role: 0, multicast_mask: 0 });
    }
    if let (Some(gg), Some(gs)) = (g_g, g_s) {
        ops.push(ScheduleOp::AsyncCopy { src: gg, dst: gs, ring: None, slot: 0, bytes: ScalarDType::F32.byte_size_of(c64), role: 0, multicast_mask: 0 });
    }
    if w_preloaded {
        ops.push(ScheduleOp::AsyncCopy { src: w_g, dst: w_s, ring: None, slot: 0, bytes: w_bytes, role: 0, multicast_mask: 0 });
    }
    if let Some(hr) = h_raw_s {
        ops.push(ScheduleOp::elementwise(vec![hr], h_s, 0));
    }
    if let Some(vp) = v_prod_s {
        ops.push(ScheduleOp::elementwise(vec![v_s], vp, 0));
    }
    let mut atts = BTreeMap::new();
    let q_for_inter = if let Some(qgs) = qg_s {
        if gated || query_tape {
            atts.insert(ops.len(), TileOpAttachment::Reduce(ReduceKind::ChunkDecay { g_view: g_s, starts_view: None, seq_bounds_from: None, scale_bits: one_bits, mode: ChunkDecayMode::RowForward, base2: true }));
            ops.push(ScheduleOp::Reduce { src: q_s, dst: qgs, axis: 1, role: 0 });
            if let Some(qgg) = qg_g {
                if prod_dt == io_dt {
                    ops.push(ScheduleOp::AsyncCopy { src: qgs, dst: qgg, ring: None, slot: 0, bytes: io_dt.byte_size_of(c64 * dk64), role: 0, multicast_mask: 0 });
                } else {
                    ops.push(ScheduleOp::elementwise(vec![qgs], qgg, 0));
                }
            }
        } else {
            ops.push(ScheduleOp::elementwise(vec![q_s], qgs, 0));
        }
        qgs
    } else {
        q_s
    };
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    ops.push(ScheduleOp::Product { lhs: q_for_inter, rhs: h_s, acc: o_inter_s, m: chunk_size, n: value_dim, k: head_dim, cta_group: 1, role: 0 });

    let qk_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: q_s, rhs: k_s, acc: s_raw_s, m: chunk_size, n: chunk_size, k: head_dim, cta_group: 1, role: 0 });
    atts.insert(qk_idx, TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true });
    atts.insert(ops.len(), TileOpAttachment::Reduce(ReduceKind::ChunkDecay { g_view: g_s, starts_view: None, seq_bounds_from: None, scale_bits: one_bits, mode: ChunkDecayMode::CausalIntra, base2: true }));
    ops.push(ScheduleOp::Reduce { src: s_raw_s, dst: s_dec_s, axis: 1, role: 0 });
    if let Some(sg) = scores_g {
        ops.push(ScheduleOp::AsyncCopy { src: s_dec_s, dst: sg, ring: None, slot: 0, bytes: scores_dt.byte_size_of(c64 * c64), role: 0, multicast_mask: 0 });
    }
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    ops.push(ScheduleOp::Product {
        lhs: s_dec_s,
        rhs: v_prod_s.unwrap_or(v_s),
        acc: o_intra_s,
        m: chunk_size,
        n: value_dim,
        k: chunk_size,
        cta_group: 1,
        role: 0,
    });
    ops.push(ScheduleOp::elementwise(vec![o_inter_s, o_intra_s], o_s, 0));
    ops.push(ScheduleOp::elementwise(vec![o_s], o_cast_s, 0));
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });

    push_head_proj_n_loop(
        &mut ops,
        &mut atts,
        (w_g, w_s, o_cast_s, y_s, y_g),
        (chunk_size, tn, value_dim),
        n_tiles,
        w_bytes,
        tb,
        heads_v > 1 || bridge.placement == BridgePlacement::ReduceAcrossGrid,
        w_preloaded,
        y_out_slot.dtype,
    )?;

    let mut in_bindings = vec![(q_in, q_g), (k_in, k_g), (v_in, v_g), (h_in, h_g), (w_in, w_g)];
    if let (Some((gi, _)), Some(gg)) = (g_in_opt, g_g) {
        in_bindings.push((gi, gg));
    }
    let mut produced = vec![(y_src, y_g)];
    if let (Some(src), Some(sg)) = (scores_src, scores_g) {
        produced.push((src, sg));
    }
    if let (Some(src), Some(qgg)) = (qg_src, qg_g) {
        produced.push((src, qgg));
    }
    let out_bindings = match_declared_outputs(dag, &produced)?;
    finish_gmem_order(&mut views, &tile_maps, dag, &in_bindings, &out_bindings)?;

    let sched = KernelSchedule::uniform_single_role(
        name, KernelFamily::Recurrence, LaunchVariant::Main, [gx, heads_v, gz], 128, views, ops,
    );
    Ok(TiledProgram { schedule: sched, grid_remap: GridRemap::Identity, tile_maps, op_attachments: atts, physical_layout: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_caps(has_tmem: bool) -> TargetCapabilities {
        TargetCapabilities {
            max_smem_bytes: 232_448,
            max_tmem_columns: if has_tmem { 512 } else { 0 },
            max_cluster_ctas: 2,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 8,
            supports_tma: true,
            supports_cta_group_2: has_tmem,
        }
    }

    #[test]
    fn tiled_fused_dag_codec_and_builders_roundtrip_and_certify() {
        let dag = TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 64] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 64] },
            ],
            outputs: vec![FusedOutputSlot {
                source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                dtype: ScalarDType::F32,
                shape: vec![128, 64],
                escapes: true,
            }],
            stages: vec![
                FusedStage {
                    kind: FusedStageKind::Gemm {
                        m: 128, n: 64, k: 64, batch: 1,
                        transpose_a: false, transpose_b: false,
                        accum_dtype: ScalarDType::F32, cta_group: 1,
                    },
                    operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)],
                    result_dtypes: vec![ScalarDType::Bf16],
                    result_shapes: vec![vec![128, 64]],
                },
                FusedStage {
                    kind: FusedStageKind::Gemm {
                        m: 128, n: 64, k: 64, batch: 1,
                        transpose_a: false, transpose_b: false,
                        accum_dtype: ScalarDType::F32, cta_group: 1,
                    },
                    operands: vec![
                        FusedValueRef::StageOutput { stage: 0, output: 0 },
                        FusedValueRef::ExternalInput(2),
                    ],
                    result_dtypes: vec![ScalarDType::F32],
                    result_shapes: vec![vec![128, 64]],
                },
            ],
            bridges: vec![FusedBridge {
                producer_stage: 0,
                producer_output: 0,
                consumer_stage: 1,
                consumer_operand: 0,
                handoff_dtype: ScalarDType::Bf16,
                placement: BridgePlacement::OnChipOnly,
                space: BridgeSpace::Auto,
            }],
            accurate: false,
        };
        let bytes = dag.encode();
        let decoded = TiledFusedDag::decode(&bytes).unwrap();
        assert_eq!(dag, decoded);
        assert_eq!(bytes, decoded.encode());

        let b300 = test_caps(true);
        let prog_bw = build_tiled_fused_program("fused_mlp_bw", &dag, &b300).unwrap();
        assert!(prog_bw.schedule.views.iter().any(|v| v.space == MemorySpace::Tmem));

        let h100 = test_caps(false);
        let prog_hp = build_tiled_fused_program("fused_mlp_hp", &dag, &h100).unwrap();
        assert!(prog_hp.schedule.views.iter().all(|v| v.space != MemorySpace::Tmem));

        // Malformed 13-byte wire prefix requesting u32::MAX inputs must fail without allocating.
        let mut oom_probe = Vec::new();
        oom_probe.extend_from_slice(MAGIC_TILED_FUSED_DAG);
        oom_probe.extend_from_slice(&TILED_FUSED_DAG_VERSION.to_le_bytes());
        oom_probe.push(0);
        oom_probe.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(TiledFusedDag::decode(&oom_probe).is_err());

        // RowReduce -> Gemm without a bridge must return Err cleanly (no index panic).
        let unbridged_rms = TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![64, 32] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
            ],
            outputs: vec![FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::F32, shape: vec![64, 32], escapes: true }],
            stages: vec![
                FusedStage { kind: FusedStageKind::RowReduce { mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() }, has_weight: false }, operands: vec![FusedValueRef::ExternalInput(0)], result_dtypes: vec![ScalarDType::Bf16], result_shapes: vec![vec![64, 32]] },
                FusedStage { kind: FusedStageKind::Gemm { m: 64, n: 32, k: 32, batch: 1, transpose_a: false, transpose_b: false, accum_dtype: ScalarDType::F32, cta_group: 1 }, operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)], result_dtypes: vec![ScalarDType::F32], result_shapes: vec![vec![64, 32]] },
            ],
            bridges: vec![],
            accurate: false,
        };
        assert!(build_tiled_fused_program("bad_unbridged", &unbridged_rms, &h100).is_err());

        // Zero M, cta_group=2, non-F32 accum, unsatisfied TMEM bridge, and escapes=false must fail.
        let mut bad_zero = dag.clone();
        if let FusedStageKind::Gemm { ref mut m, .. } = bad_zero.stages[0].kind {
            *m = 0;
        }
        assert!(build_tiled_fused_program("bad_zero", &bad_zero, &h100).is_err());

        let mut bad_cg2 = dag.clone();
        if let FusedStageKind::Gemm { ref mut cta_group, .. } = bad_cg2.stages[0].kind {
            *cta_group = 2;
        }
        assert!(build_tiled_fused_program("bad_cg2", &bad_cg2, &b300).is_err());

        let mut bad_tmem = dag.clone();
        bad_tmem.bridges[0].space = BridgeSpace::Tmem;
        assert!(build_tiled_fused_program("bad_tmem_h100", &bad_tmem, &h100).is_err());

        // OnChipAndMaterialize with N2=128 and N2=192 keeps one CTA owner per M-tile (`gy == 1`).
        let mk_g = |m, n, k, operands, out_dt| FusedStage {
            kind: FusedStageKind::Gemm {
                m, n, k, batch: 1, transpose_a: false, transpose_b: false,
                accum_dtype: ScalarDType::F32, cta_group: 1,
            },
            operands,
            result_dtypes: vec![out_dt],
            result_shapes: vec![vec![m, n]],
        };
        for n2 in [128u64, 192u64] {
            let mat_dag = TiledFusedDag {
                version: TILED_FUSED_DAG_VERSION,
                inputs: vec![
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, 32] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, 32] },
                    FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![32, n2] },
                ],
                outputs: vec![
                    FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::Bf16, shape: vec![128, n2], escapes: true },
                    FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 0, output: 0 }, dtype: ScalarDType::Bf16, shape: vec![128, 32], escapes: true },
                ],
                stages: vec![
                    mk_g(128, 32, 32, vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1)], ScalarDType::Bf16),
                    mk_g(128, n2, 32, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2)], ScalarDType::Bf16),
                ],
                bridges: vec![FusedBridge {
                    producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
                    handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipAndMaterialize, space: BridgeSpace::Auto,
                }],
                accurate: false,
            };
            let mat_prog = build_tiled_fused_program("fused_mat", &mat_dag, &b300).unwrap();
            assert_eq!(mat_prog.schedule.grid[1], 1, "OnChipAndMaterialize n2={n2} must have 1 CTA owner per M-tile");
        }

        // RTFD v1/v2 compatibility and representation-sensitive encoding for `Attention.lse_log2`.
        let mk_attn_v = |version: u32, lse_log2: bool| TiledFusedDag {
            version,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 1, 8, 8] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 1, 8, 8] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![1, 1, 8, 8] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![8, 8] },
            ],
            outputs: vec![
                FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 1, output: 0 }, dtype: ScalarDType::F32, shape: vec![8, 8], escapes: true },
                FusedOutputSlot { source: FusedValueRef::StageOutput { stage: 0, output: 1 }, dtype: ScalarDType::F32, shape: vec![1, 1, 8], escapes: true },
            ],
            stages: vec![
                FusedStage {
                    kind: FusedStageKind::Attention {
                        heads_q: 1, heads_kv: 1, head_dim: 8, value_dim: 8,
                        scale_bits: 0.25f32.to_bits(), causal: false, softcap_bits: 0,
                        window_left: None, window_right: None,
                        has_bias: false, has_mask: false, has_sinks: false, has_seg_ids: false,
                        bshd: false, lse_log2,
                    },
                    operands: vec![FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), FusedValueRef::ExternalInput(2)],
                    result_dtypes: vec![ScalarDType::Bf16, ScalarDType::F32],
                    result_shapes: vec![vec![1, 1, 8, 8], vec![1, 1, 8]],
                },
                mk_g(8, 8, 8, vec![FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(3)], ScalarDType::F32),
            ],
            bridges: vec![FusedBridge {
                producer_stage: 0, producer_output: 0, consumer_stage: 1, consumer_operand: 0,
                handoff_dtype: ScalarDType::Bf16, placement: BridgePlacement::OnChipOnly, space: BridgeSpace::Smem,
            }],
            accurate: false,
        };
        let v1_nat = mk_attn_v(1, false);
        let v1_bytes = v1_nat.encode();
        let v1_dec = TiledFusedDag::decode(&v1_bytes).unwrap();
        assert_eq!(v1_dec, v1_nat, "v1 wire must decode with lse_log2=false");
        assert!(mk_attn_v(1, true).validate().is_err(), "v1 must reject lse_log2=true");
        let v2_nat = mk_attn_v(2, false);
        let v2_l2 = mk_attn_v(2, true);
        assert_eq!(TiledFusedDag::decode(&v2_nat.encode()).unwrap(), v2_nat);
        assert_eq!(TiledFusedDag::decode(&v2_l2.encode()).unwrap(), v2_l2);
        assert_ne!(v2_nat.encode(), v2_l2.encode(), "lse_log2 must distinguish canonical RTFD v2 keys");

        // BF16 M=N=128 RMSNorm -> GEMM (no gamma) must derive fitting tiles from target SMEM:
        // K=304 narrows to 128x64 (TMEM), K=640 narrows to 64x32 (SMEM, 212,992 B <= 232,448 B),
        // and impossible K exceeding SMEM for all tiles returns Err instead of overflowing.
        let mk_rms_dag = |k: u64| TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs: vec![
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![128, k] },
                FusedTensorSlot { dtype: ScalarDType::Bf16, shape: vec![k, 128] },
            ],
            outputs: vec![FusedOutputSlot {
                source: FusedValueRef::StageOutput { stage: 1, output: 0 },
                dtype: ScalarDType::Bf16,
                shape: vec![128, 128],
                escapes: true,
            }],
            stages: vec![
                FusedStage {
                    kind: FusedStageKind::RowReduce {
                        mode: RowReduceMode::RmsNorm { eps_bits: 1e-6f32.to_bits() },
                        has_weight: false,
                    },
                    operands: vec![FusedValueRef::ExternalInput(0)],
                    result_dtypes: vec![ScalarDType::Bf16],
                    result_shapes: vec![vec![128, k]],
                },
                mk_g(
                    128,
                    128,
                    k,
                    vec![
                        FusedValueRef::StageOutput { stage: 0, output: 0 },
                        FusedValueRef::ExternalInput(1),
                    ],
                    ScalarDType::Bf16,
                ),
            ],
            bridges: vec![FusedBridge {
                producer_stage: 0,
                producer_output: 0,
                consumer_stage: 1,
                consumer_operand: 0,
                handoff_dtype: ScalarDType::Bf16,
                placement: BridgePlacement::OnChipOnly,
                space: BridgeSpace::Smem,
            }],
            accurate: false,
        };
        let rms_k304_prog =
            build_tiled_fused_program("rms_gemm_bf16_k304", &mk_rms_dag(304), &b300)
                .expect("BF16 M=N=128 K=304 RMS->GEMM must select a fitting tile within Blackwell SMEM");
        assert_eq!(rms_k304_prog.schedule.grid[1], 2, "must pick tn=64 (grid_y=2) when 128x128 overflows SMEM");
        assert!(
            rms_k304_prog.schedule.checked_total_smem_bytes().unwrap() <= b300.max_smem_bytes,
            "selected tile SMEM must fit target max_smem_bytes"
        );
        let rms_k640_prog =
            build_tiled_fused_program("rms_gemm_bf16_k640", &mk_rms_dag(640), &b300)
                .expect("BF16 M=N=128 K=640 RMS->GEMM must derive fitting 64x32 tile");
        assert_eq!(rms_k640_prog.schedule.grid, [2, 4, 1], "K=640 must select 64x32 (grid [2,4,1])");
        assert!(
            rms_k640_prog.schedule.checked_total_smem_bytes().unwrap() <= b300.max_smem_bytes,
            "64x32 SMEM must fit Blackwell 232,448 B ceiling"
        );
        assert!(
            build_tiled_fused_program("rms_gemm_bf16_k100k", &mk_rms_dag(100_000), &b300).is_err(),
            "impossible K exceeding SMEM for all tiles must return Err instead of an overflowing tile"
        );
    }
}
