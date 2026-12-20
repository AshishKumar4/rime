//! Stage 5.2 in-process XLA:GPU bridge for the Stage 4 `rows` direct PTX kernel family
//! (`#![forbid(unsafe_code)]`).
//!
//! Routes `stablehlo.composite` calls (`rime.row_norm_fwd`, `rime.row_norm_bwd`, `rime.swiglu`,
//! `rime.mhc_collapsed_norm`, `rime.mhc_stream_mix`, `rime.sinkhorn`, `rime.mixed_sources`,
//! `rime.router`, `rime.gather_row`) through `rime-ptx`'s hardware-derived `rows` emitters and
//! certifies every operand, result, scalar parameter, alias, and launch geometry against the
//! emitted [`FormalKernelAbi`] via [`validate_stage4_launch_against_abi`] before returning a
//! [`CompileKernelResponse`] for `xla::gpu::CustomKernelThunk`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{
    FormalParamRole, GridDimRule, ScalarParamRule, validate_stage4_launch_against_abi,
};
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    GateActivation, GateForm, GatherRowKind, GatherRowSpec, MhcCollapsedNormSpec, MhcStreamMixSpec,
    MixedSourcesKind, MixedSourcesSpec, ResidualMode, RouterSpec, RowHardwareFacts, RowNormEpilogue,
    RowNormKind, RowNormSpec, RowSpecError, SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec,
    emit_gather_row_ptx, emit_mhc_collapsed_norm_ptx, emit_mhc_stream_mix_ptx,
    emit_mixed_sources_ptx, emit_router_ptx, emit_row_norm_bwd_ptx, emit_row_norm_fwd_ptx,
    emit_sinkhorn_ptx, emit_swiglu_ptx,
};
use rime_ptx::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};

use crate::compile::{assemble_or_wrap_ptx, compute_kernel_digest};
use crate::plan::{PlanOutcome, driver_ptx_supports_target};
use crate::wire::{
    AttrValue, CompileKernelRequest, CompileKernelResponse, Dtype, KernelArgBinding, OutputAlias,
    RegionPlanRequest, RegionPlanResponse, TensorDesc,
};
use crate::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

/// Binary magic header for encoded Stage 4 `rows` kernel plans in `HloCustomCallInstruction`.
pub const MAGIC_STAGE4_ROWS_PLAN: &[u8; 4] = b"RXS4";

pub const COMPOSITE_ROW_NORM_FWD: &str = "rime.row_norm_fwd";
pub const COMPOSITE_ROW_NORM_BWD: &str = "rime.row_norm_bwd";
pub const COMPOSITE_SWIGLU: &str = "rime.swiglu";
pub const COMPOSITE_MHC_COLLAPSED_NORM: &str = "rime.mhc_collapsed_norm";
pub const COMPOSITE_MHC_STREAM_MIX: &str = "rime.mhc_stream_mix";
pub const COMPOSITE_SINKHORN: &str = "rime.sinkhorn";
pub const COMPOSITE_MIXED_SOURCES: &str = "rime.mixed_sources";
pub const COMPOSITE_ROUTER: &str = "rime.router";
pub const COMPOSITE_GATHER_ROW: &str = "rime.gather_row";

/// Returns whether `composite_name` belongs to the Stage 4 `rows` XLA composite family.
pub fn is_rows_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_ROW_NORM_FWD
            | COMPOSITE_ROW_NORM_BWD
            | COMPOSITE_SWIGLU
            | COMPOSITE_MHC_COLLAPSED_NORM
            | COMPOSITE_MHC_STREAM_MIX
            | COMPOSITE_SINKHORN
            | COMPOSITE_MIXED_SOURCES
            | COMPOSITE_ROUTER
            | COMPOSITE_GATHER_ROW
    )
}

/// Canonical serialized Stage 4 `rows` kernel plan carried inside `backend_config` (`"RXS4"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage4RowsPlan {
    RowNorm {
        spec: RowNormSpec,
        backward: bool,
        eps_bits: u32,
    },
    Swiglu {
        spec: SwigluSpec,
    },
    MhcCollapsedNorm {
        spec: MhcCollapsedNormSpec,
        eps_bits: u32,
    },
    MhcStreamMix {
        spec: MhcStreamMixSpec,
    },
    Sinkhorn {
        spec: SinkhornSpec,
        eps_bits: u32,
    },
    MixedSources {
        spec: MixedSourcesSpec,
        eps_bits: u32,
    },
    Router {
        spec: RouterSpec,
    },
    GatherRow {
        spec: GatherRowSpec,
    },
}

impl Stage4RowsPlan {
    pub const fn composite_name(self) -> &'static str {
        match self {
            Self::RowNorm { backward: false, .. } => COMPOSITE_ROW_NORM_FWD,
            Self::RowNorm { backward: true, .. } => COMPOSITE_ROW_NORM_BWD,
            Self::Swiglu { .. } => COMPOSITE_SWIGLU,
            Self::MhcCollapsedNorm { .. } => COMPOSITE_MHC_COLLAPSED_NORM,
            Self::MhcStreamMix { .. } => COMPOSITE_MHC_STREAM_MIX,
            Self::Sinkhorn { .. } => COMPOSITE_SINKHORN,
            Self::MixedSources { .. } => COMPOSITE_MIXED_SOURCES,
            Self::Router { .. } => COMPOSITE_ROUTER,
            Self::GatherRow { .. } => COMPOSITE_GATHER_ROW,
        }
    }

    pub const fn target_sm(self) -> TargetSm {
        match self {
            Self::RowNorm { spec, .. } => spec.target_sm,
            Self::Swiglu { spec } => spec.target_sm,
            Self::MhcCollapsedNorm { spec, .. } => spec.target_sm,
            Self::MhcStreamMix { spec } => spec.target_sm,
            Self::Sinkhorn { spec, .. } => spec.target_sm,
            Self::MixedSources { spec, .. } => spec.target_sm,
            Self::Router { spec } => spec.target_sm,
            Self::GatherRow { spec } => spec.target_sm,
        }
    }

    pub const fn uses_pdl(self) -> bool {
        match self {
            Self::RowNorm { spec, .. } => spec.uses_pdl,
            Self::Swiglu { spec } => spec.uses_pdl,
            Self::MhcCollapsedNorm { spec, .. } => spec.uses_pdl,
            Self::MhcStreamMix { spec } => spec.uses_pdl,
            Self::Sinkhorn { spec, .. } => spec.uses_pdl,
            Self::MixedSources { spec, .. } => spec.uses_pdl,
            Self::Router { spec } => spec.uses_pdl,
            Self::GatherRow { spec } => spec.uses_pdl,
        }
    }

    pub const fn eps_bits(self) -> Option<u32> {
        match self {
            Self::RowNorm {
                backward: false,
                eps_bits,
                ..
            }
            | Self::MhcCollapsedNorm {
                spec: MhcCollapsedNormSpec { backward: false, .. },
                eps_bits,
            }
            | Self::Sinkhorn { eps_bits, .. }
            | Self::MixedSources { eps_bits, .. } => Some(eps_bits),
            _ => None,
        }
    }

    fn emit_kernel(self) -> Result<GeneratedKernel, RowSpecError> {
        match self {
            Self::RowNorm {
                spec,
                backward: false,
                ..
            } => emit_row_norm_fwd_ptx(spec),
            Self::RowNorm {
                spec,
                backward: true,
                ..
            } => emit_row_norm_bwd_ptx(spec),
            Self::Swiglu { spec } => emit_swiglu_ptx(spec),
            Self::MhcCollapsedNorm { spec, .. } => emit_mhc_collapsed_norm_ptx(spec),
            Self::MhcStreamMix { spec } => emit_mhc_stream_mix_ptx(spec),
            Self::Sinkhorn { spec, .. } => emit_sinkhorn_ptx(spec),
            Self::MixedSources { spec, .. } => emit_mixed_sources_ptx(spec),
            Self::Router { spec } => emit_router_ptx(spec),
            Self::GatherRow { spec } => emit_gather_row_ptx(spec),
        }
    }

    pub fn encode(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(MAGIC_STAGE4_ROWS_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm().as_u16().to_le_bytes());
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        match self {
            Self::RowNorm {
                spec,
                backward,
                eps_bits,
            } => {
                out.push(1);
                out.push(u8::from(backward));
                out.push(match spec.kind {
                    RowNormKind::RmsNorm => 0,
                    RowNormKind::LayerNorm => 1,
                });
                out.push(io_dtype_to_u8(spec.io_dtype));
                out.push(match spec.residual {
                    ResidualMode::None => 0,
                    ResidualMode::Add => 1,
                    ResidualMode::Injected => 2,
                });
                out.push(match spec.gate_form {
                    GateForm::None => 0,
                    GateForm::GateAfter => 1,
                    GateForm::GateAfterRounded => 2,
                    GateForm::GateFirst => 3,
                    GateForm::GateFirstRounded => 4,
                });
                out.push(match spec.gate_activation {
                    GateActivation::Silu => 0,
                    GateActivation::Sigmoid => 1,
                });
                out.push(match spec.epilogue {
                    RowNormEpilogue::Plain => 0,
                    RowNormEpilogue::RowQuantizeFp8E4M3 => 1,
                });
                let flags: u16 = (u16::from(spec.has_weight))
                    | (u16::from(spec.has_bias) << 1)
                    | (u16::from(spec.weight_offset) << 2)
                    | (u16::from(spec.after_cast) << 3)
                    | (u16::from(spec.inverse_rounded) << 4)
                    | (u16::from(spec.weight_first) << 5)
                    | (u16::from(spec.has_stream_cotangent) << 6)
                    | (u16::from(spec.accurate) << 7)
                    | (u16::from(spec.uses_pdl) << 8);
                out.extend_from_slice(&flags.to_le_bytes());
                push_u32(&mut out, spec.weight_period);
                push_u32(&mut out, spec.inject_group_size);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, spec.row_width_hint);
                push_u32(&mut out, eps_bits);
            }
            Self::Swiglu { spec } => {
                out.push(2);
                out.push(io_dtype_to_u8(spec.io_dtype));
                out.push(match spec.layout {
                    SwigluLayout::Apart => 0,
                    SwigluLayout::Packed => 1,
                });
                let flags: u8 = u8::from(spec.backward)
                    | (u8::from(spec.accurate) << 1)
                    | (u8::from(spec.uses_pdl) << 2);
                out.push(flags);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, spec.row_width_hint);
            }
            Self::MhcCollapsedNorm { spec, eps_bits } => {
                out.push(3);
                out.push(io_dtype_to_u8(spec.io_dtype));
                let flags: u8 = u8::from(spec.has_weight)
                    | (u8::from(spec.weight_offset) << 1)
                    | (u8::from(spec.after_cast) << 2)
                    | (u8::from(spec.backward) << 3)
                    | (u8::from(spec.has_read_cotangent) << 4)
                    | (u8::from(spec.accurate) << 5)
                    | (u8::from(spec.uses_pdl) << 6);
                out.push(flags);
                push_u32(&mut out, spec.streams);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, spec.row_width_hint);
                push_u32(&mut out, eps_bits);
            }
            Self::MhcStreamMix { spec } => {
                out.push(4);
                out.push(io_dtype_to_u8(spec.io_dtype));
                out.push(match spec.kind {
                    StreamMixKind::MemoryBlend => 0,
                    StreamMixKind::MhcResidualMix => 1,
                });
                let flags: u8 = u8::from(spec.backward) | (u8::from(spec.uses_pdl) << 1);
                out.push(flags);
                push_u32(&mut out, spec.streams);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, spec.row_width_hint);
            }
            Self::Sinkhorn { spec, eps_bits } => {
                out.push(5);
                out.push(io_dtype_to_u8(spec.io_dtype));
                let flags: u8 = u8::from(spec.backward)
                    | (u8::from(spec.accurate) << 1)
                    | (u8::from(spec.uses_pdl) << 2);
                out.push(flags);
                push_u32(&mut out, spec.dim);
                push_u32(&mut out, spec.iters);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, eps_bits);
            }
            Self::MixedSources { spec, eps_bits } => {
                out.push(6);
                out.push(io_dtype_to_u8(spec.io_dtype));
                out.push(match spec.kind {
                    MixedSourcesKind::Anchored => 0,
                    MixedSourcesKind::Mixture => 1,
                });
                let flags: u8 = u8::from(spec.scaled)
                    | (u8::from(spec.has_known) << 1)
                    | (u8::from(spec.has_valid) << 2)
                    | (u8::from(spec.shifted) << 3)
                    | (u8::from(spec.accurate) << 4)
                    | (u8::from(spec.uses_pdl) << 5);
                out.push(flags);
                push_u32(&mut out, spec.sources);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, spec.row_width_hint);
                push_u32(&mut out, eps_bits);
            }
            Self::Router { spec } => {
                out.push(7);
                let flags: u8 = u8::from(spec.renormalize)
                    | (u8::from(spec.emit_counts) << 1)
                    | (u8::from(spec.accurate) << 2)
                    | (u8::from(spec.uses_pdl) << 3);
                out.push(flags);
                push_u32(&mut out, spec.top_k);
                push_u32(&mut out, spec.threads_per_block);
            }
            Self::GatherRow { spec } => {
                out.push(8);
                out.push(io_dtype_to_u8(spec.io_dtype));
                out.push(match spec.kind {
                    GatherRowKind::GatherSum => 0,
                    GatherRowKind::GatherDot => 1,
                });
                let flags: u8 = u8::from(spec.has_weights)
                    | (u8::from(spec.has_initial) << 1)
                    | (u8::from(spec.uses_pdl) << 2);
                out.push(flags);
                push_u32(&mut out, spec.routes);
                push_u32(&mut out, spec.threads_per_block);
                push_u32(&mut out, spec.row_width_hint);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes)?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let tag = cur.read_u8()?;
        let plan = match tag {
            1 => {
                let backward = cur.read_bool()?;
                let kind = match cur.read_u8()? {
                    0 => RowNormKind::RmsNorm,
                    1 => RowNormKind::LayerNorm,
                    v => return Err(XlaError::Wire(format!("unknown RowNormKind {v}"))),
                };
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let residual = match cur.read_u8()? {
                    0 => ResidualMode::None,
                    1 => ResidualMode::Add,
                    2 => ResidualMode::Injected,
                    v => return Err(XlaError::Wire(format!("unknown ResidualMode {v}"))),
                };
                let gate_form = match cur.read_u8()? {
                    0 => GateForm::None,
                    1 => GateForm::GateAfter,
                    2 => GateForm::GateAfterRounded,
                    3 => GateForm::GateFirst,
                    4 => GateForm::GateFirstRounded,
                    v => return Err(XlaError::Wire(format!("unknown GateForm {v}"))),
                };
                let gate_activation = match cur.read_u8()? {
                    0 => GateActivation::Silu,
                    1 => GateActivation::Sigmoid,
                    v => return Err(XlaError::Wire(format!("unknown GateActivation {v}"))),
                };
                let epilogue = match cur.read_u8()? {
                    0 => RowNormEpilogue::Plain,
                    1 => RowNormEpilogue::RowQuantizeFp8E4M3,
                    v => return Err(XlaError::Wire(format!("unknown RowNormEpilogue {v}"))),
                };
                let flags = cur.read_u16()?;
                if (flags >> 9) != 0 {
                    return Err(XlaError::Wire(format!("unknown RowNorm flags {flags:#x}")));
                }
                let weight_period = cur.read_u32()?;
                let inject_group_size = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::RowNorm {
                    spec: RowNormSpec {
                        target_sm,
                        kind,
                        io_dtype,
                        residual,
                        gate_form,
                        gate_activation,
                        epilogue,
                        has_weight: (flags & 1) != 0,
                        has_bias: (flags & (1 << 1)) != 0,
                        weight_offset: (flags & (1 << 2)) != 0,
                        after_cast: (flags & (1 << 3)) != 0,
                        inverse_rounded: (flags & (1 << 4)) != 0,
                        weight_first: (flags & (1 << 5)) != 0,
                        has_stream_cotangent: (flags & (1 << 6)) != 0,
                        accurate: (flags & (1 << 7)) != 0,
                        uses_pdl: (flags & (1 << 8)) != 0,
                        weight_period,
                        inject_group_size,
                        threads_per_block,
                        row_width_hint,
                    },
                    backward,
                    eps_bits,
                }
            }
            2 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let layout = match cur.read_u8()? {
                    0 => SwigluLayout::Apart,
                    1 => SwigluLayout::Packed,
                    v => return Err(XlaError::Wire(format!("unknown SwigluLayout {v}"))),
                };
                let flags = cur.read_u8()?;
                if (flags >> 3) != 0 {
                    return Err(XlaError::Wire(format!("unknown Swiglu flags {flags:#x}")));
                }
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                Self::Swiglu {
                    spec: SwigluSpec {
                        target_sm,
                        io_dtype,
                        layout,
                        backward: (flags & 1) != 0,
                        accurate: (flags & (1 << 1)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                }
            }
            3 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let flags = cur.read_u8()?;
                if (flags >> 7) != 0 {
                    return Err(XlaError::Wire(format!("unknown MhcCollapsed flags {flags:#x}")));
                }
                let streams = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::MhcCollapsedNorm {
                    spec: MhcCollapsedNormSpec {
                        target_sm,
                        io_dtype,
                        streams,
                        has_weight: (flags & 1) != 0,
                        weight_offset: (flags & (1 << 1)) != 0,
                        after_cast: (flags & (1 << 2)) != 0,
                        backward: (flags & (1 << 3)) != 0,
                        has_read_cotangent: (flags & (1 << 4)) != 0,
                        accurate: (flags & (1 << 5)) != 0,
                        uses_pdl: (flags & (1 << 6)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    eps_bits,
                }
            }
            4 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let kind = match cur.read_u8()? {
                    0 => StreamMixKind::MemoryBlend,
                    1 => StreamMixKind::MhcResidualMix,
                    v => return Err(XlaError::Wire(format!("unknown StreamMixKind {v}"))),
                };
                let flags = cur.read_u8()?;
                if (flags >> 2) != 0 {
                    return Err(XlaError::Wire(format!("unknown MhcStreamMix flags {flags:#x}")));
                }
                let streams = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                Self::MhcStreamMix {
                    spec: MhcStreamMixSpec {
                        target_sm,
                        io_dtype,
                        kind,
                        streams,
                        backward: (flags & 1) != 0,
                        uses_pdl: (flags & (1 << 1)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                }
            }
            5 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let flags = cur.read_u8()?;
                if (flags >> 3) != 0 {
                    return Err(XlaError::Wire(format!("unknown Sinkhorn flags {flags:#x}")));
                }
                let dim = cur.read_u32()?;
                let iters = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::Sinkhorn {
                    spec: SinkhornSpec {
                        target_sm,
                        io_dtype,
                        dim,
                        iters,
                        backward: (flags & 1) != 0,
                        accurate: (flags & (1 << 1)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                    },
                    eps_bits,
                }
            }
            6 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let kind = match cur.read_u8()? {
                    0 => MixedSourcesKind::Anchored,
                    1 => MixedSourcesKind::Mixture,
                    v => return Err(XlaError::Wire(format!("unknown MixedSourcesKind {v}"))),
                };
                let flags = cur.read_u8()?;
                if (flags >> 6) != 0 {
                    return Err(XlaError::Wire(format!("unknown MixedSources flags {flags:#x}")));
                }
                let sources = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::MixedSources {
                    spec: MixedSourcesSpec {
                        target_sm,
                        io_dtype,
                        kind,
                        sources,
                        scaled: (flags & 1) != 0,
                        has_known: (flags & (1 << 1)) != 0,
                        has_valid: (flags & (1 << 2)) != 0,
                        shifted: (flags & (1 << 3)) != 0,
                        accurate: (flags & (1 << 4)) != 0,
                        uses_pdl: (flags & (1 << 5)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    eps_bits,
                }
            }
            7 => {
                let flags = cur.read_u8()?;
                if (flags >> 4) != 0 {
                    return Err(XlaError::Wire(format!("unknown Router flags {flags:#x}")));
                }
                let top_k = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                Self::Router {
                    spec: RouterSpec {
                        target_sm,
                        top_k,
                        renormalize: (flags & 1) != 0,
                        emit_counts: (flags & (1 << 1)) != 0,
                        accurate: (flags & (1 << 2)) != 0,
                        uses_pdl: (flags & (1 << 3)) != 0,
                        threads_per_block,
                    },
                }
            }
            8 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let kind = match cur.read_u8()? {
                    0 => GatherRowKind::GatherSum,
                    1 => GatherRowKind::GatherDot,
                    v => return Err(XlaError::Wire(format!("unknown GatherRowKind {v}"))),
                };
                let flags = cur.read_u8()?;
                if (flags >> 3) != 0 {
                    return Err(XlaError::Wire(format!("unknown GatherRow flags {flags:#x}")));
                }
                let routes = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                Self::GatherRow {
                    spec: GatherRowSpec {
                        target_sm,
                        io_dtype,
                        kind,
                        routes,
                        has_weights: (flags & 1) != 0,
                        has_initial: (flags & (1 << 1)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                }
            }
            v => return Err(XlaError::Wire(format!("unknown Stage4RowsPlan tag {v}"))),
        };
        cur.finish()?;
        Ok(plan)
    }
}

struct PlanCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PlanCursor<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, XlaError> {
        let mut cur = Self { bytes, pos: 0 };
        let magic = cur.read_exact::<4>()?;
        if &magic != MAGIC_STAGE4_ROWS_PLAN {
            return Err(XlaError::Wire("bad Stage4RowsPlan magic".into()));
        }
        let ver = cur.read_u32()?;
        if ver != RIME_XLA_ABI_VERSION {
            return Err(XlaError::Wire(format!(
                "unsupported Stage4RowsPlan ABI version {ver} (expected {RIME_XLA_ABI_VERSION})"
            )));
        }
        Ok(cur)
    }

    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], XlaError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or_else(|| XlaError::Wire("Stage4RowsPlan cursor overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| XlaError::Wire("truncated Stage4RowsPlan".into()))?;
        self.pos = end;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, XlaError> {
        Ok(self.read_exact::<1>()?[0])
    }

    fn read_bool(&mut self) -> Result<bool, XlaError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(XlaError::Wire(format!("invalid bool byte {v} in Stage4RowsPlan"))),
        }
    }

    fn read_u16(&mut self) -> Result<u16, XlaError> {
        Ok(u16::from_le_bytes(self.read_exact::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, XlaError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn finish(self) -> Result<(), XlaError> {
        if self.pos != self.bytes.len() {
            return Err(XlaError::Wire(format!(
                "{} trailing bytes in Stage4RowsPlan",
                self.bytes.len() - self.pos
            )));
        }
        Ok(())
    }
}

fn io_dtype_to_u8(dt: ReductionIoDType) -> u8 {
    match dt {
        ReductionIoDType::F32 => 0,
        ReductionIoDType::Bf16 => 1,
        ReductionIoDType::F16 => 2,
    }
}

fn io_dtype_from_u8(v: u8) -> Result<ReductionIoDType, XlaError> {
    match v {
        0 => Ok(ReductionIoDType::F32),
        1 => Ok(ReductionIoDType::Bf16),
        2 => Ok(ReductionIoDType::F16),
        other => Err(XlaError::Wire(format!("unknown ReductionIoDType tag {other}"))),
    }
}

fn wire_dtype_to_buffer_dtype(dt: Dtype) -> Result<BufferDType, XlaError> {
    match dt {
        Dtype::Bf16 => Ok(BufferDType::Bf16),
        Dtype::F16 => Ok(BufferDType::F16),
        Dtype::F32 => Ok(BufferDType::F32),
        Dtype::F64 => Ok(BufferDType::F64),
        Dtype::F8E4M3Fn => Ok(BufferDType::F8E4M3Fn),
        Dtype::F8E5M2 => Ok(BufferDType::F8E5M2),
        Dtype::S32 => Ok(BufferDType::S32),
        Dtype::U32 => Ok(BufferDType::U32),
        Dtype::S64 => Ok(BufferDType::S64),
        Dtype::U64 => Ok(BufferDType::U64),
        Dtype::Pred => Err(XlaError::Verification(
            "PRED buffer dtype unsupported in Stage 4 FormalKernelAbi".into(),
        )),
    }
}

fn wire_dtype_to_io_dtype(dt: Dtype) -> Option<ReductionIoDType> {
    match dt {
        Dtype::F32 => Some(ReductionIoDType::F32),
        Dtype::Bf16 => Some(ReductionIoDType::Bf16),
        Dtype::F16 => Some(ReductionIoDType::F16),
        _ => None,
    }
}

fn row_major_layout(rank: usize) -> Vec<u32> {
    (0..rank).rev().map(|d| d as u32).collect()
}

fn is_row_major(rank: usize, layout: &[u32]) -> bool {
    layout.len() == rank && layout.iter().enumerate().all(|(i, &ax)| ax as usize == rank - 1 - i)
}

fn tensor_to_buffer_contract(desc: &TensorDesc, require_layout: bool) -> Result<BufferContract, XlaError> {
    if desc.dims.is_empty() || desc.dims.len() > 4 {
        return Err(XlaError::Verification(format!(
            "Stage 4 rows requires tensor rank 1..=4, got rank {}",
            desc.dims.len()
        )));
    }
    if require_layout && !is_row_major(desc.dims.len(), &desc.minor_to_major) {
        return Err(XlaError::UnsupportedLayout(format!(
            "Stage 4 rows requires contiguous row-major layout {:?}, got {:?}",
            row_major_layout(desc.dims.len()),
            desc.minor_to_major
        )));
    }
    let dtype = wire_dtype_to_buffer_dtype(desc.dtype)?;
    let mut dims = [1u64; 4];
    for (i, &d) in desc.dims.iter().enumerate() {
        dims[i] = d;
    }
    Ok(BufferContract {
        dtype,
        rank: desc.dims.len() as u8,
        dims,
    })
}

struct AttrMap<'a> {
    composite: &'a str,
    entries: BTreeMap<&'a str, &'a AttrValue>,
}

impl<'a> AttrMap<'a> {
    fn build(composite: &'a str, raw: &'a [(String, AttrValue)]) -> Result<Self, XlaError> {
        let mut entries = BTreeMap::new();
        for (k, v) in raw {
            if entries.insert(k.as_str(), v).is_some() {
                return Err(XlaError::InvalidContract {
                    composite: composite.into(),
                    detail: format!("duplicate attribute {k:?}"),
                });
            }
        }
        Ok(Self { composite, entries })
    }

    fn take_bool(&mut self, key: &str, default: bool) -> Result<bool, XlaError> {
        match self.entries.remove(key) {
            None => Ok(default),
            Some(AttrValue::Bool(v)) => Ok(*v),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be boolean"),
            }),
        }
    }

    fn take_u32(&mut self, key: &str, default: u32) -> Result<u32, XlaError> {
        match self.entries.remove(key) {
            None => Ok(default),
            Some(AttrValue::I64(v)) => u32::try_from(*v).map_err(|_| XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} value {v} out of u32 range"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be integer"),
            }),
        }
    }

    fn take_f32(&mut self, key: &str, default: f32) -> Result<f32, XlaError> {
        match self.entries.remove(key) {
            None => Ok(default),
            Some(AttrValue::F64(v)) if v.is_finite() => Ok(*v as f32),
            Some(AttrValue::I64(v)) => Ok(*v as f32),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be finite float"),
            }),
        }
    }

    fn take_str(&mut self, key: &str) -> Result<Option<&'a str>, XlaError> {
        match self.entries.remove(key) {
            None => Ok(None),
            Some(AttrValue::Str(s)) => Ok(Some(s.as_str())),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be string"),
            }),
        }
    }

    fn ensure_empty(self) -> Result<(), String> {
        if let Some((unknown, _)) = self.entries.into_iter().next() {
            return Err(format!("unrecognized attribute {unknown:?}"));
        }
        Ok(())
    }
}

fn width_hint_from(operands: &[TensorDesc], divisor: u64, explicit: u32) -> u32 {
    if explicit > 0 {
        return explicit;
    }
    let cols = operands
        .first()
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0);
    let logical = if divisor > 1 { cols / divisor } else { cols };
    logical.min(u32::MAX as u64) as u32
}

fn build_rows_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<Stage4RowsPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let first_io = req
        .operands
        .first()
        .and_then(|t| wire_dtype_to_io_dtype(t.dtype));
    let threads = attrs.take_u32("threads_per_block", 0)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;

    let plan = match req.composite_name.as_str() {
        COMPOSITE_ROW_NORM_FWD | COMPOSITE_ROW_NORM_BWD => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for row_norm".into()));
            };
            let backward = req.composite_name == COMPOSITE_ROW_NORM_BWD;
            let kind = match attrs.take_str("kind")?.unwrap_or("rmsnorm") {
                "rmsnorm" => RowNormKind::RmsNorm,
                "layernorm" => RowNormKind::LayerNorm,
                other => return Ok(Err(format!("unsupported row_norm kind {other:?}"))),
            };
            let residual = match attrs.take_str("residual")?.unwrap_or("none") {
                "none" => ResidualMode::None,
                "add" | "stream" => ResidualMode::Add,
                "injected" => ResidualMode::Injected,
                other => return Ok(Err(format!("unsupported residual mode {other:?}"))),
            };
            let gate_form = match attrs.take_str("gate_form")?.unwrap_or("none") {
                "none" => GateForm::None,
                "gate_after" => GateForm::GateAfter,
                "gate_after_rounded" => GateForm::GateAfterRounded,
                "gate_first" => GateForm::GateFirst,
                "gate_first_rounded" => GateForm::GateFirstRounded,
                other => return Ok(Err(format!("unsupported gate_form {other:?}"))),
            };
            let gate_activation = match attrs.take_str("gate_activation")?.unwrap_or("silu") {
                "silu" => GateActivation::Silu,
                "sigmoid" => GateActivation::Sigmoid,
                other => return Ok(Err(format!("unsupported gate_activation {other:?}"))),
            };
            let epilogue = match attrs.take_str("epilogue")?.unwrap_or("plain") {
                "plain" => RowNormEpilogue::Plain,
                "fp8_e4m3" | "row_quantize_fp8_e4m3" => RowNormEpilogue::RowQuantizeFp8E4M3,
                other => return Ok(Err(format!("unsupported epilogue {other:?}"))),
            };
            let hint = width_hint_from(&req.operands, 1, attrs.take_u32("row_width_hint", 0)?);
            let spec = RowNormSpec {
                target_sm,
                kind,
                io_dtype,
                residual,
                gate_form,
                gate_activation,
                epilogue,
                has_weight: attrs.take_bool("has_weight", true)?,
                has_bias: attrs.take_bool("has_bias", false)?,
                weight_offset: attrs.take_bool("weight_offset", false)?,
                after_cast: attrs.take_bool("after_cast", false)?,
                inverse_rounded: attrs.take_bool("inverse_rounded", false)?,
                weight_first: attrs.take_bool("weight_first", false)?,
                weight_period: attrs.take_u32("weight_period", 1)?,
                inject_group_size: attrs.take_u32("inject_group_size", 1)?,
                has_stream_cotangent: attrs.take_bool("has_stream_cotangent", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: hint,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::RowNorm {
                spec,
                backward,
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_SWIGLU => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for swiglu".into()));
            };
            let layout = match attrs.take_str("layout")?.unwrap_or("apart") {
                "apart" => SwigluLayout::Apart,
                "packed" => SwigluLayout::Packed,
                other => return Ok(Err(format!("unsupported swiglu layout {other:?}"))),
            };
            let div = if matches!(layout, SwigluLayout::Packed) { 2 } else { 1 };
            let hint = width_hint_from(&req.operands, div, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::Swiglu {
                spec: SwigluSpec {
                    target_sm,
                    io_dtype,
                    layout,
                    backward: attrs.take_bool("backward", false)?,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
            }
        }
        COMPOSITE_MHC_COLLAPSED_NORM => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for mhc_collapsed_norm".into()));
            };
            let streams = attrs.take_u32("streams", 4)?;
            let hint = width_hint_from(
                &req.operands,
                u64::from(streams.max(1)),
                attrs.take_u32("row_width_hint", 0)?,
            );
            let spec = MhcCollapsedNormSpec {
                target_sm,
                io_dtype,
                streams,
                has_weight: attrs.take_bool("has_weight", true)?,
                weight_offset: attrs.take_bool("weight_offset", false)?,
                after_cast: attrs.take_bool("after_cast", false)?,
                backward: attrs.take_bool("backward", false)?,
                has_read_cotangent: attrs.take_bool("has_read_cotangent", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: hint,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::MhcCollapsedNorm {
                spec,
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_MHC_STREAM_MIX => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for mhc_stream_mix".into()));
            };
            let kind = match attrs.take_str("kind")?.unwrap_or("mhc_residual_mix") {
                "memory_blend" => StreamMixKind::MemoryBlend,
                "mhc_residual_mix" => StreamMixKind::MhcResidualMix,
                other => return Ok(Err(format!("unsupported mhc_stream_mix kind {other:?}"))),
            };
            let streams = attrs.take_u32("streams", 4)?;
            let hint = width_hint_from(
                &req.operands,
                u64::from(streams.max(1)),
                attrs.take_u32("row_width_hint", 0)?,
            );
            Stage4RowsPlan::MhcStreamMix {
                spec: MhcStreamMixSpec {
                    target_sm,
                    io_dtype,
                    kind,
                    streams,
                    backward: attrs.take_bool("backward", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
            }
        }
        COMPOSITE_SINKHORN => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for sinkhorn".into()));
            };
            let spec = SinkhornSpec {
                target_sm,
                io_dtype,
                dim: attrs.take_u32("dim", 4)?,
                iters: attrs.take_u32("iters", 20)?,
                backward: attrs.take_bool("backward", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::Sinkhorn {
                spec,
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_MIXED_SOURCES => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for mixed_sources".into()));
            };
            let kind = match attrs.take_str("kind")?.unwrap_or("anchored") {
                "anchored" => MixedSourcesKind::Anchored,
                "mixture" => MixedSourcesKind::Mixture,
                other => return Ok(Err(format!("unsupported mixed_sources kind {other:?}"))),
            };
            let sources = attrs.take_u32("sources", 2)?;
            let hint = width_hint_from(
                &req.operands,
                u64::from(sources.max(1)),
                attrs.take_u32("row_width_hint", 0)?,
            );
            let spec = MixedSourcesSpec {
                target_sm,
                io_dtype,
                kind,
                sources,
                scaled: attrs.take_bool("scaled", false)?,
                has_known: attrs.take_bool("has_known", false)?,
                has_valid: attrs.take_bool("has_valid", false)?,
                shifted: attrs.take_bool("shifted", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: hint,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::MixedSources {
                spec,
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_ROUTER => Stage4RowsPlan::Router {
            spec: RouterSpec {
                target_sm,
                top_k: attrs.take_u32("top_k", 2)?,
                renormalize: attrs.take_bool("renormalize", true)?,
                emit_counts: attrs.take_bool("emit_counts", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
            },
        },
        COMPOSITE_GATHER_ROW => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for gather_row".into()));
            };
            let kind = match attrs.take_str("kind")?.unwrap_or("gather_sum") {
                "gather_sum" => GatherRowKind::GatherSum,
                "gather_dot" => GatherRowKind::GatherDot,
                other => return Ok(Err(format!("unsupported gather_row kind {other:?}"))),
            };
            let hint = width_hint_from(&req.operands, 1, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::GatherRow {
                spec: GatherRowSpec {
                    target_sm,
                    io_dtype,
                    kind,
                    routes: attrs.take_u32("routes", 2)?,
                    has_weights: attrs.take_bool("has_weights", true)?,
                    has_initial: attrs.take_bool("has_initial", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
            }
        }
        other => return Ok(Err(format!("unsupported rows composite {other:?}"))),
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok(plan))
}

fn evaluate_formal_abi_launch(
    generated: &GeneratedKernel,
    target_sm: TargetSm,
    operands: &[TensorDesc],
    results: &[TensorDesc],
    output_aliases: &[OutputAlias],
    eps_bits: Option<u32>,
    require_finalized_layout: bool,
) -> Result<([u32; 3], Vec<KernelArgBinding>), XlaError> {
    let abi = &generated.formal_abi;
    let arg_contracts = operands
        .iter()
        .map(|t| tensor_to_buffer_contract(t, require_finalized_layout))
        .collect::<Result<Vec<_>, _>>()?;
    let ret_contracts = results
        .iter()
        .map(|t| tensor_to_buffer_contract(t, require_finalized_layout))
        .collect::<Result<Vec<_>, _>>()?;

    if arg_contracts.len() != abi.arg_specs.len() || ret_contracts.len() != abi.ret_specs.len() {
        return Err(XlaError::Verification(format!(
            "tensor arity ({}, {}) != formal ABI ({}, {})",
            arg_contracts.len(),
            ret_contracts.len(),
            abi.arg_specs.len(),
            abi.ret_specs.len()
        )));
    }

    let mut grid = [1u32; 3];
    for (axis, rule) in abi.grid_rules.iter().enumerate() {
        let dim_u64 = match *rule {
            GridDimRule::Fixed(n) => u64::from(n),
            GridDimRule::EqArgDim { arg, dim } => arg_contracts[arg as usize].dims[dim as usize],
            GridDimRule::CeilDivArgDim { arg, dim, div, mul } => arg_contracts[arg as usize].dims
                [dim as usize]
                .div_ceil(u64::from(div))
                .checked_mul(u64::from(mul))
                .ok_or_else(|| XlaError::Verification(format!("grid[{axis}] overflow")))?,
            GridDimRule::EqRetDim { ret, dim } => ret_contracts[ret as usize].dims[dim as usize],
        };
        grid[axis] = u32::try_from(dim_u64).map_err(|_| {
            XlaError::Verification(format!("grid[{axis}]={dim_u64} exceeds u32 CUDA grid limit"))
        })?;
    }

    let mut abi_bindings = Vec::with_capacity(abi.param_roles.len());
    let mut wire_bindings = Vec::with_capacity(abi.param_roles.len());
    let mut eps_remaining = eps_bits;
    for (role, rule) in abi.param_roles.iter().zip(&abi.scalar_rules) {
        match *role {
            FormalParamRole::DeviceArg(idx) => {
                abi_bindings.push(KernelParamBinding::DeviceArg(idx));
                wire_bindings.push(KernelArgBinding::Operand(u32::from(idx)));
            }
            FormalParamRole::DeviceRet(idx) => {
                abi_bindings.push(KernelParamBinding::DeviceRet(idx));
                wire_bindings.push(KernelArgBinding::Result(u32::from(idx)));
            }
            FormalParamRole::ScalarU32 => {
                let raw = eval_u64_scalar_rule(*rule, &arg_contracts)?;
                let val = u32::try_from(raw).map_err(|_| {
                    XlaError::Verification(format!("u32 scalar param value {raw} exceeds u32::MAX"))
                })?;
                abi_bindings.push(KernelParamBinding::ScalarU32(val));
                wire_bindings.push(KernelArgBinding::ScalarU32(val));
            }
            FormalParamRole::ScalarU64 => {
                let val = eval_u64_scalar_rule(*rule, &arg_contracts)?;
                abi_bindings.push(KernelParamBinding::ScalarU64(val));
                wire_bindings.push(KernelArgBinding::ScalarU64(val));
            }
            FormalParamRole::ScalarF32 => {
                let bits = eps_remaining.take().ok_or_else(|| {
                    XlaError::Verification("missing required f32 scalar parameter (eps)".into())
                })?;
                abi_bindings.push(KernelParamBinding::ScalarF32Bits(bits));
                wire_bindings.push(KernelArgBinding::ScalarF32Bits(bits));
            }
            FormalParamRole::ScalarF64 | FormalParamRole::TmaInput(_) | FormalParamRole::TmaOutput(_) => {
                return Err(XlaError::Verification(format!(
                    "unsupported Stage 4 rows param role {role:?}"
                )));
            }
        }
    }

    let mut aliases_u8 = Vec::with_capacity(output_aliases.len());
    for a in output_aliases {
        let arg_i = u8::try_from(a.operand_index).map_err(|_| {
            XlaError::Verification(format!("alias operand_index {} > 255", a.operand_index))
        })?;
        let ret_i = u8::try_from(a.result_index).map_err(|_| {
            XlaError::Verification(format!("alias result_index {} > 255", a.result_index))
        })?;
        aliases_u8.push((arg_i, ret_i));
    }

    validate_stage4_launch_against_abi(
        abi,
        &abi_bindings,
        target_sm,
        &arg_contracts,
        &ret_contracts,
        grid,
        abi.required_block,
        abi.required_cluster,
        abi.smem_bytes,
        Some(&aliases_u8),
    )
    .map_err(XlaError::Verification)?;

    Ok((grid, wire_bindings))
}

fn eval_u64_scalar_rule(
    rule: ScalarParamRule,
    arg_contracts: &[BufferContract],
) -> Result<u64, XlaError> {
    match rule {
        ScalarParamRule::EqArgDim { arg, dim } => Ok(arg_contracts[arg as usize].dims[dim as usize]),
        ScalarParamRule::EqArgDiv { arg, dim, div }
        | ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
            let d = arg_contracts[arg as usize].dims[dim as usize];
            if div == 0 || !d.is_multiple_of(u64::from(div)) {
                return Err(XlaError::Verification(format!(
                    "arg {arg} dim {dim} ({d}) not divisible by {div}"
                )));
            }
            Ok(d / u64::from(div))
        }
        ScalarParamRule::Any => Err(XlaError::Verification(
            "unbound integer scalar parameter with ScalarParamRule::Any".into(),
        )),
    }
}

/// Plans one Stage 4 `rows` `stablehlo.composite` request inside XLA:GPU's HLO pass.
pub fn plan_rows_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    if req.composite_version != 1 {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported {} version {}",
            req.composite_name, req.composite_version
        )));
    }
    if req.has_inplace_accumulator {
        return Ok(PlanOutcome::Declined(
            "Stage 4 rows composites do not accept an external in-place accumulator".into(),
        ));
    }
    let Some(target_sm) = req.target.to_target_sm() else {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        )));
    };
    if RowHardwareFacts::for_sm(target_sm).is_err() {
        return Ok(PlanOutcome::Declined(format!(
            "target {target_sm} unsupported by Stage 4 rows planner"
        )));
    }
    if !driver_ptx_supports_target(
        target_sm,
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
    ) {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }

    let plan = match build_rows_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let generated = match plan.emit_kernel() {
        Ok(g) => g,
        Err(err) => return Ok(PlanOutcome::Declined(format!("Stage 4 rows spec rejected: {err:?}"))),
    };
    // Certify full FormalKernelAbi contracts eagerly at plan time so XLA never lowers a composite
    // whose operand/result shapes or dtypes would fail after LayoutAssignment.
    if let Err(err) = evaluate_formal_abi_launch(
        &generated,
        target_sm,
        &req.operands,
        &req.results,
        &[],
        plan.eps_bits(),
        false,
    ) {
        return Ok(PlanOutcome::Declined(format!("Stage 4 rows ABI contract declined: {err}")));
    }

    let operand_layouts = req
        .operands
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect::<Vec<_>>();
    let result_layouts = req
        .results
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect::<Vec<_>>();
    let backend_config = plan.encode();
    let mut dw = DigestWriter::new(b"rime.xla.plan.stage4_rows.v1");
    dw.write_u16(target_sm.as_u16());
    dw.write_str(RIME_XLA_CUSTOM_CALL_TARGET);
    dw.write_bytes(&backend_config);
    for l in &operand_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    for l in &result_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    Ok(PlanOutcome::Accepted(RegionPlanResponse {
        plan_digest: dw.finalize().0,
        custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
        operand_layouts,
        result_layouts,
        output_aliases: Vec::new(),
        backend_config,
    }))
}

/// Compiles a planned Stage 4 `rows` `"__rime$kernel"` custom call after XLA `LayoutAssignment`.
pub fn compile_rows_kernel(req: &CompileKernelRequest) -> Result<CompileKernelResponse, XlaError> {
    let target_sm = req.target.to_target_sm().ok_or_else(|| {
        XlaError::Verification(format!(
            "unsupported CUDA target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ))
    })?;
    let plan = Stage4RowsPlan::decode(&req.backend_config)?;
    if plan.target_sm() != target_sm {
        return Err(XlaError::Verification(format!(
            "Stage 4 rows plan target {} != compile request target {target_sm}",
            plan.target_sm()
        )));
    }
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_target(
            target_sm,
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
        )
    {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }
    let generated = plan.emit_kernel().map_err(|err| {
        XlaError::Verification(format!(
            "Stage 4 rows PTX emission failed for {}: {err:?}",
            plan.composite_name()
        ))
    })?;
    let entry_symbol = generated
        .module
        .kernels
        .first()
        .map(|k| k.name.clone())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| XlaError::Verification("Stage 4 rows emitter returned empty PTX module".into()))?;
    let (grid_dims, arg_bindings) = evaluate_formal_abi_launch(
        &generated,
        target_sm,
        &req.operands,
        &req.results,
        &req.output_aliases,
        plan.eps_bits(),
        true,
    )?;

    let (payload, metrics) = assemble_or_wrap_ptx(generated.ptx_text, target_sm, &entry_symbol, req)?;
    let block_dims = generated.formal_abi.required_block;
    let raw_cluster = generated.formal_abi.required_cluster;
    let cluster_dims = if raw_cluster == [1, 1, 1] {
        [0, 0, 0]
    } else {
        raw_cluster
    };
    let shared_memory_bytes = generated.formal_abi.smem_bytes;
    let zeroed_output_indices = Vec::new();
    let use_pdl = plan.uses_pdl();
    let kernel_digest = compute_kernel_digest(
        target_sm,
        &entry_symbol,
        &payload,
        grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        &arg_bindings,
        &zeroed_output_indices,
        use_pdl,
    );
    Ok(CompileKernelResponse {
        kernel_digest,
        entry_symbol,
        payload,
        grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        arg_bindings,
        zeroed_output_indices,
        use_pdl,
        metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{ArchSuffix, CompiledKernelPayload, DeviceTarget};

    fn b300_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 2032,
            smem_per_block_optin: 232_448,
            l2_bytes: 132_120_576,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64], with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if with_layout {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    fn plan_and_compile(
        name: &str,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(&str, AttrValue)>,
    ) -> CompileKernelResponse {
        let target = b300_target();
        let req = RegionPlanRequest {
            composite_name: name.into(),
            composite_version: 1,
            target,
            operands: operands.clone(),
            results: results.clone(),
            attrs: attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            has_inplace_accumulator: false,
        };
        let plan = match plan_region(&req).expect("plan_region ok") {
            PlanOutcome::Accepted(plan) => plan,
            PlanOutcome::Declined(why) => panic!("expected {name} to be accepted, declined: {why}"),
        };
        let fin_ops = operands
            .into_iter()
            .zip(&plan.operand_layouts)
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let fin_rets = results
            .into_iter()
            .zip(&plan.result_layouts)
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let creq = CompileKernelRequest {
            backend_config: plan.backend_config,
            target,
            operands: fin_ops,
            results: fin_rets,
            output_aliases: plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        };
        compile_kernel(&creq).expect("compile_kernel ok")
    }

    #[test]
    fn stage4_rows_composites_plan_verify_abi_and_emit_ptx_with_scalar_args() {
        // 1. RMSNorm forward (BF16 [512, 2560], weight BF16 [2560] -> y BF16 [512, 2560], rstd F32 [512])
        let norm = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            vec![tensor(Dtype::Bf16, &[512, 2560], false), tensor(Dtype::Bf16, &[2560], false)],
            vec![tensor(Dtype::Bf16, &[512, 2560], false), tensor(Dtype::F32, &[512], false)],
            vec![("kind", AttrValue::Str("rmsnorm".into())), ("eps", AttrValue::F64(1e-6))],
        );
        assert!(norm.entry_symbol.starts_with("rime_rows_rmsnorm_fwd_bf16"));
        assert_eq!(norm.grid_dims, [512, 1, 1]);
        assert!(norm.arg_bindings.contains(&KernelArgBinding::ScalarU32(512)));
        assert!(norm.arg_bindings.contains(&KernelArgBinding::ScalarU32(2560)));
        assert!(norm.arg_bindings.contains(&KernelArgBinding::ScalarF32Bits(1e-6f32.to_bits())));
        assert!(matches!(norm.payload, CompiledKernelPayload::Ptx(ref p) if p.contains(&norm.entry_symbol)));

        // 2. Zero-copy packed SwiGLU forward (BF16 [256, 4096] -> [256, 2048])
        let swiglu = plan_and_compile(
            COMPOSITE_SWIGLU,
            vec![tensor(Dtype::Bf16, &[256, 4096], false)],
            vec![tensor(Dtype::Bf16, &[256, 2048], false)],
            vec![("layout", AttrValue::Str("packed".into()))],
        );
        assert!(swiglu.entry_symbol.starts_with("rime_rows_swiglu_packed_fwd_bf16"));
        assert_eq!(
            swiglu.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Result(0),
                KernelArgBinding::ScalarU32(256),
                KernelArgBinding::ScalarU32(2048),
            ]
        );

        // 3. Sinkhorn forward (F32 [64, 16] -> [64, 16], dim=4, iters=20)
        let sinkhorn = plan_and_compile(
            COMPOSITE_SINKHORN,
            vec![tensor(Dtype::F32, &[64, 16], false)],
            vec![tensor(Dtype::F32, &[64, 16], false)],
            vec![("dim", AttrValue::I64(4)), ("iters", AttrValue::I64(20)), ("eps", AttrValue::F64(1e-5))],
        );
        assert!(sinkhorn.entry_symbol.contains("sinkhorn"));
        assert!(sinkhorn.arg_bindings.contains(&KernelArgBinding::ScalarU32(64)));
        assert!(sinkhorn.arg_bindings.contains(&KernelArgBinding::ScalarF32Bits(1e-5f32.to_bits())));

        // 4. MoE TopKRouter (F32 [128, 64] -> weights [128, 8], indices [128, 8], scores [128, 64])
        let router = plan_and_compile(
            COMPOSITE_ROUTER,
            vec![tensor(Dtype::F32, &[128, 64], false)],
            vec![
                tensor(Dtype::F32, &[128, 8], false),
                tensor(Dtype::S32, &[128, 8], false),
                tensor(Dtype::F32, &[128, 64], false),
            ],
            vec![("top_k", AttrValue::I64(8)), ("renormalize", AttrValue::Bool(true))],
        );
        assert!(router.entry_symbol.contains("router"));
        assert!(router.arg_bindings.contains(&KernelArgBinding::ScalarU32(128)));
        assert!(router.arg_bindings.contains(&KernelArgBinding::ScalarU32(64)));

        // 5. CompileKernelResponse wire roundtrip preserves mixed buffer + scalar bindings!
        let wire_bytes = norm.encode().expect("encode ok");
        let decoded = CompileKernelResponse::decode(&wire_bytes).expect("decode ok");
        assert_eq!(decoded, norm);
    }

    #[test]
    fn stage4_rows_rejects_col_major_layout_and_mismatched_target() {
        let target = b300_target();
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target,
            operands: vec![tensor(Dtype::Bf16, &[32, 128], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 64], false)],
            attrs: vec![("layout".into(), AttrValue::Str("packed".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
            panic!("expected accepted");
        };
        // Column-major `[0, 1]` must be refused at compile time.
        let bad_layout = CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target,
            operands: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![32, 128],
                minor_to_major: vec![0, 1],
            }],
            results: vec![tensor(Dtype::Bf16, &[32, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad_layout), Err(XlaError::UnsupportedLayout(_))));
        // Mismatched compile target (H100 vs planned B300) must also fail verification.
        let mut h100 = b300_target();
        h100.sm_major = 9;
        h100.sm_minor = 0;
        let bad_target = CompileKernelRequest {
            backend_config: plan.backend_config,
            target: h100,
            operands: vec![tensor(Dtype::Bf16, &[32, 128], true)],
            results: vec![tensor(Dtype::Bf16, &[32, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad_target), Err(XlaError::Verification(_))));
    }
}
