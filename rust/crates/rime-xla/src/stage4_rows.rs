//! Stage 5.2 in-process XLA:GPU bridge for the Stage 4 `rows` direct PTX kernel family
//! (`#![forbid(unsafe_code)]`).
//!
//! Routes `stablehlo.composite` calls (`rime.row_norm_fwd`, `rime.row_norm_bwd`, `rime.swiglu`,
//! `rime.mhc_collapsed_norm`, `rime.mhc_stream_mix`, `rime.sinkhorn`, `rime.mixed_sources`,
//! `rime.block_quantize`, `rime.router`, `rime.gather_row`) through `rime-ptx`'s hardware-derived
//! `rows` emitters and certifies every operand, result, scalar parameter, alias, and launch
//! geometry against the emitted [`FormalKernelAbi`] via [`validate_stage4_launch_against_abi`]
//! before returning a [`CompileKernelResponse`] for `xla::gpu::CustomKernelThunk`.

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
    BlockQuantFormat, BlockQuantizeSpec, GateActivation, GateForm, GatherRowKind, GatherRowSpec,
    MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec, ResidualMode,
    RouterSpec, RowHardwareFacts, RowNormEpilogue, RowNormKind, RowNormSpec, RowSpecError,
    SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec, emit_block_quantize_ptx_with_facts,
    emit_gather_row_ptx_with_facts, emit_mhc_collapsed_norm_ptx_with_facts,
    emit_mhc_stream_mix_ptx_with_facts, emit_mixed_sources_ptx_with_facts,
    emit_router_ptx_with_facts, emit_row_norm_bwd_ptx_with_facts, emit_row_norm_fwd_ptx_with_facts,
    emit_sinkhorn_ptx_with_facts, emit_swiglu_ptx_with_facts,
};
use rime_ptx::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};
use rime_ptx::leaf::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z};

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
pub const COMPOSITE_BLOCK_QUANTIZE: &str = "rime.block_quantize";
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
            | COMPOSITE_BLOCK_QUANTIZE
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
    BlockQuantize {
        spec: BlockQuantizeSpec,
        tensor_scale_bits: Option<u32>,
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
            Self::BlockQuantize { .. } => COMPOSITE_BLOCK_QUANTIZE,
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
            Self::BlockQuantize { spec, .. } => spec.target_sm,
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
            Self::BlockQuantize { spec, .. } => spec.uses_pdl,
            Self::Router { spec } => spec.uses_pdl,
            Self::GatherRow { spec } => spec.uses_pdl,
        }
    }

    pub const fn scalar_f32_bits(self) -> Option<u32> {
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
            Self::BlockQuantize {
                tensor_scale_bits, ..
            } => tensor_scale_bits,
            _ => None,
        }
    }

    fn emit_kernel_with_facts(self, facts: RowHardwareFacts) -> Result<GeneratedKernel, RowSpecError> {
        match self {
            Self::RowNorm {
                spec,
                backward: false,
                ..
            } => emit_row_norm_fwd_ptx_with_facts(spec, facts),
            Self::RowNorm {
                spec,
                backward: true,
                ..
            } => emit_row_norm_bwd_ptx_with_facts(spec, facts),
            Self::Swiglu { spec } => emit_swiglu_ptx_with_facts(spec, facts),
            Self::MhcCollapsedNorm { spec, .. } => emit_mhc_collapsed_norm_ptx_with_facts(spec, facts),
            Self::MhcStreamMix { spec } => emit_mhc_stream_mix_ptx_with_facts(spec, facts),
            Self::Sinkhorn { spec, .. } => emit_sinkhorn_ptx_with_facts(spec, facts),
            Self::MixedSources { spec, .. } => emit_mixed_sources_ptx_with_facts(spec, facts),
            Self::BlockQuantize { spec, .. } => emit_block_quantize_ptx_with_facts(spec, facts),
            Self::Router { spec } => emit_router_ptx_with_facts(spec, facts),
            Self::GatherRow { spec } => emit_gather_row_ptx_with_facts(spec, facts),
        }
    }

    pub fn encode(self, max_smem_bytes: u32, sm_count: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(72);
        out.extend_from_slice(MAGIC_STAGE4_ROWS_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm().as_u16().to_le_bytes());
        out.extend_from_slice(&max_smem_bytes.to_le_bytes());
        out.extend_from_slice(&sm_count.to_le_bytes());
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
            Self::BlockQuantize {
                spec,
                tensor_scale_bits,
            } => {
                out.push(9);
                out.push(io_dtype_to_u8(spec.io_dtype));
                out.push(match spec.format {
                    BlockQuantFormat::MxFp8 => 0,
                    BlockQuantFormat::NvFp4 => 1,
                });
                let flags: u8 = u8::from(spec.transpose)
                    | (u8::from(spec.tiled_scales) << 1)
                    | (u8::from(spec.fused_gated_swiglu) << 2)
                    | (u8::from(spec.keep_activation) << 3)
                    | (u8::from(spec.accurate) << 4)
                    | (u8::from(spec.uses_pdl) << 5);
                out.push(flags);
                push_u32(&mut out, spec.threads_per_block);
                match tensor_scale_bits {
                    Some(bits) => {
                        out.push(1);
                        push_u32(&mut out, bits);
                    }
                    None => out.push(0),
                }
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<(Self, u32, u32), XlaError> {
        let mut cur = PlanCursor::new(bytes)?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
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
            9 => {
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let format = match cur.read_u8()? {
                    0 => BlockQuantFormat::MxFp8,
                    1 => BlockQuantFormat::NvFp4,
                    v => return Err(XlaError::Wire(format!("unknown BlockQuantFormat {v}"))),
                };
                let flags = cur.read_u8()?;
                if (flags >> 6) != 0 {
                    return Err(XlaError::Wire(format!("unknown BlockQuantize flags {flags:#x}")));
                }
                let threads_per_block = cur.read_u32()?;
                let has_tscale = cur.read_bool()?;
                if has_tscale != matches!(format, BlockQuantFormat::NvFp4) {
                    return Err(XlaError::Wire(
                        "BlockQuantize tensor_scale presence disagrees with format".into(),
                    ));
                }
                let tensor_scale_bits = if has_tscale {
                    let bits = cur.read_u32()?;
                    if !f32::from_bits(bits).is_finite() {
                        return Err(XlaError::Wire(
                            "BlockQuantize tensor_scale must be finite f32".into(),
                        ));
                    }
                    Some(bits)
                } else {
                    None
                };
                Self::BlockQuantize {
                    spec: BlockQuantizeSpec {
                        target_sm,
                        io_dtype,
                        format,
                        transpose: (flags & 1) != 0,
                        tiled_scales: (flags & (1 << 1)) != 0,
                        fused_gated_swiglu: (flags & (1 << 2)) != 0,
                        keep_activation: (flags & (1 << 3)) != 0,
                        accurate: (flags & (1 << 4)) != 0,
                        uses_pdl: (flags & (1 << 5)) != 0,
                        threads_per_block,
                    },
                    tensor_scale_bits,
                }
            }
            v => return Err(XlaError::Wire(format!("unknown Stage4RowsPlan tag {v}"))),
        };
        cur.finish()?;
        Ok((plan, max_smem_bytes, sm_count))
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
        Dtype::U8 => Ok(BufferDType::U8),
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

fn driver_ptx_supports_version(
    driver_major: u16,
    driver_minor: u16,
    req_major: u32,
    req_minor: u32,
) -> bool {
    if driver_major == 0 && driver_minor == 0 {
        return true;
    }
    (u32::from(driver_major), u32::from(driver_minor)) >= (req_major, req_minor)
}

fn check_tensor_byte_span(desc: &TensorDesc) -> Result<(), XlaError> {
    let mut bytes = desc.dtype.byte_width() as u64;
    for &d in &desc.dims {
        if d == 0 {
            return Err(XlaError::Verification(
                "Stage 4 rows requires strictly positive tensor extents".into(),
            ));
        }
        bytes = bytes.checked_mul(d).ok_or_else(|| {
            XlaError::Verification(format!(
                "Stage 4 rows tensor byte size overflow for dims {:?}",
                desc.dims
            ))
        })?;
    }
    if bytes > i64::MAX as u64 {
        return Err(XlaError::Verification(format!(
            "Stage 4 rows tensor byte span {bytes} exceeds i64::MAX"
        )));
    }
    Ok(())
}

fn tensor_to_buffer_contract(desc: &TensorDesc, require_layout: bool) -> Result<BufferContract, XlaError> {
    if desc.dims.is_empty() || desc.dims.len() > 4 {
        return Err(XlaError::Verification(format!(
            "Stage 4 rows requires tensor rank 1..=4, got rank {}",
            desc.dims.len()
        )));
    }
    check_tensor_byte_span(desc)?;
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
            Some(AttrValue::F64(v)) if v.is_finite() && (*v as f32).is_finite() => Ok(*v as f32),
            Some(AttrValue::I64(v)) => Ok(*v as f32),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be finite float"),
            }),
        }
    }

    fn take_req_f32(&mut self, key: &str) -> Result<f32, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::F64(v)) if v.is_finite() && (*v as f32).is_finite() => Ok(*v as f32),
            Some(AttrValue::I64(v)) => Ok(*v as f32),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required float attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be finite float"),
            }),
        }
    }

    fn take_req_bool(&mut self, key: &str) -> Result<bool, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::Bool(v)) => Ok(*v),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required boolean attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be boolean"),
            }),
        }
    }

    fn take_req_u32(&mut self, key: &str) -> Result<u32, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::I64(v)) => u32::try_from(*v).map_err(|_| XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} value {v} out of u32 range"),
            }),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required integer attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be integer"),
            }),
        }
    }

    fn take_req_str(&mut self, key: &str) -> Result<&'a str, XlaError> {
        match self.entries.remove(key) {
            Some(AttrValue::Str(s)) => Ok(s.as_str()),
            None => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("missing required string attribute {key:?}"),
            }),
            Some(_) => Err(XlaError::InvalidContract {
                composite: self.composite.into(),
                detail: format!("attribute {key:?} must be string"),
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
            let kind = match attrs.take_req_str("kind")? {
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
            let layout = match attrs.take_req_str("layout")? {
                "apart" => SwigluLayout::Apart,
                "packed" => SwigluLayout::Packed,
                other => return Ok(Err(format!("unsupported swiglu layout {other:?}"))),
            };
            let backward = attrs.take_req_bool("backward")?;
            let div = if matches!(layout, SwigluLayout::Packed) { 2 } else { 1 };
            let hint = width_hint_from(&req.operands, div, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::Swiglu {
                spec: SwigluSpec {
                    target_sm,
                    io_dtype,
                    layout,
                    backward,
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
            let streams = attrs.take_req_u32("streams")?;
            let backward = attrs.take_req_bool("backward")?;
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
                backward,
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
            let kind = match attrs.take_req_str("kind")? {
                "memory_blend" => StreamMixKind::MemoryBlend,
                "mhc_residual_mix" | "mhc" => StreamMixKind::MhcResidualMix,
                other => return Ok(Err(format!("unsupported mhc_stream_mix kind {other:?}"))),
            };
            let streams = attrs.take_req_u32("streams")?;
            let backward = attrs.take_req_bool("backward")?;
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
                    backward,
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
                dim: attrs.take_req_u32("dim")?,
                iters: attrs.take_req_u32("iters")?,
                backward: attrs.take_req_bool("backward")?,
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
            let kind = match attrs.take_req_str("kind")? {
                "anchored" => MixedSourcesKind::Anchored,
                "mixture" => MixedSourcesKind::Mixture,
                other => return Ok(Err(format!("unsupported mixed_sources kind {other:?}"))),
            };
            let sources = attrs.take_req_u32("sources")?;
            let scaled = attrs.take_req_bool("scaled")?;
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
                scaled,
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
        COMPOSITE_BLOCK_QUANTIZE => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for block_quantize".into()));
            };
            let format = match attrs.take_req_str("format")? {
                "mxfp8" => BlockQuantFormat::MxFp8,
                "nvfp4" => BlockQuantFormat::NvFp4,
                other => return Ok(Err(format!("unsupported block_quantize format {other:?}"))),
            };
            let tensor_scale_bits = match format {
                BlockQuantFormat::MxFp8 => None,
                BlockQuantFormat::NvFp4 => Some(attrs.take_req_f32("tensor_scale")?.to_bits()),
            };
            Stage4RowsPlan::BlockQuantize {
                spec: BlockQuantizeSpec {
                    target_sm,
                    io_dtype,
                    format,
                    transpose: attrs.take_bool("transpose", false)?,
                    tiled_scales: attrs.take_bool("tiled_scales", false)?,
                    fused_gated_swiglu: attrs.take_bool("fused_gated_swiglu", false)?,
                    keep_activation: attrs.take_bool("keep_activation", false)?,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                },
                tensor_scale_bits,
            }
        }
        COMPOSITE_ROUTER => Stage4RowsPlan::Router {
            spec: RouterSpec {
                target_sm,
                top_k: attrs.take_req_u32("top_k")?,
                renormalize: attrs.take_req_bool("renormalize")?,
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
            let kind = match attrs.take_req_str("kind")? {
                "gather_sum" => GatherRowKind::GatherSum,
                "gather_dot" => GatherRowKind::GatherDot,
                other => return Ok(Err(format!("unsupported gather_row kind {other:?}"))),
            };
            let routes = attrs.take_req_u32("routes")?;
            let hint = width_hint_from(&req.operands, 1, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::GatherRow {
                spec: GatherRowSpec {
                    target_sm,
                    io_dtype,
                    kind,
                    routes,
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
    scalar_f32_bits: Option<u32>,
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

    let grid_caps = [CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z];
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
        let val = u32::try_from(dim_u64).map_err(|_| {
            XlaError::Verification(format!("grid[{axis}]={dim_u64} exceeds u32 CUDA grid limit"))
        })?;
        if val == 0 || val > grid_caps[axis] {
            return Err(XlaError::Verification(format!(
                "grid[{axis}]={val} outside CUDA hardware range [1, {}]",
                grid_caps[axis]
            )));
        }
        grid[axis] = val;
    }

    let mut abi_bindings = Vec::with_capacity(abi.param_roles.len());
    let mut wire_bindings = Vec::with_capacity(abi.param_roles.len());
    let mut f32_remaining = scalar_f32_bits;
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
                let bits = f32_remaining.take().ok_or_else(|| {
                    XlaError::Verification("missing required f32 scalar parameter".into())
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
    let Ok(mut facts) = RowHardwareFacts::for_sm(target_sm) else {
        return Ok(PlanOutcome::Declined(format!(
            "target {target_sm} unsupported by Stage 4 rows planner"
        )));
    };
    if req.target.smem_per_block_optin > 0 {
        facts.max_smem_bytes = facts.max_smem_bytes.min(req.target.smem_per_block_optin);
    }
    if req.target.sm_count > 0 {
        facts.multiprocessors = req.target.sm_count.clamp(1, 4096);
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
    let generated = match plan.emit_kernel_with_facts(facts) {
        Ok(g) => g,
        Err(err) => return Ok(PlanOutcome::Declined(format!("Stage 4 rows spec rejected: {err:?}"))),
    };
    if req.target.smem_per_block_optin > 0
        && generated.formal_abi.smem_bytes > req.target.smem_per_block_optin
    {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 rows kernel SMEM {} B exceeds target smem_per_block_optin {} B",
            generated.formal_abi.smem_bytes, req.target.smem_per_block_optin
        )));
    }
    let (ptx_maj, ptx_min) = generated.module.ptx_version;
    if !driver_ptx_supports_version(
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
        ptx_maj,
        ptx_min,
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }
    // Certify full FormalKernelAbi contracts eagerly at plan time so XLA never lowers a composite
    // whose operand/result shapes or dtypes would fail after LayoutAssignment.
    if let Err(err) = evaluate_formal_abi_launch(
        &generated,
        target_sm,
        &req.operands,
        &req.results,
        &[],
        plan.scalar_f32_bits(),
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
    let backend_config = plan.encode(facts.max_smem_bytes, facts.multiprocessors);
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
    let (plan, planned_max_smem, planned_sm_count) = Stage4RowsPlan::decode(&req.backend_config)?;
    if plan.target_sm() != target_sm {
        return Err(XlaError::Verification(format!(
            "Stage 4 rows plan target {} != compile request target {target_sm}",
            plan.target_sm()
        )));
    }
    let mut facts = RowHardwareFacts::for_sm(target_sm).map_err(|err| {
        XlaError::Verification(format!("target {target_sm} unsupported by Stage 4 rows: {err:?}"))
    })?;
    if planned_max_smem == 0 || planned_max_smem > facts.max_smem_bytes {
        return Err(XlaError::Verification(format!(
            "planned max_smem_bytes {planned_max_smem} outside [1, {}] for {target_sm}",
            facts.max_smem_bytes
        )));
    }
    facts.max_smem_bytes = planned_max_smem;
    if planned_sm_count == 0 || planned_sm_count > 4096 {
        return Err(XlaError::Verification(format!(
            "planned sm_count {planned_sm_count} outside [1, 4096] for {target_sm}"
        )));
    }
    facts.multiprocessors = planned_sm_count;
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
    let generated = plan.emit_kernel_with_facts(facts).map_err(|err| {
        XlaError::Verification(format!(
            "Stage 4 rows PTX emission failed for {}: {err:?}",
            plan.composite_name()
        ))
    })?;
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && generated.formal_abi.smem_bytes > smem_limit {
        return Err(XlaError::Verification(format!(
            "Stage 4 rows kernel SMEM {} B exceeds target smem_per_block_optin {} B",
            generated.formal_abi.smem_bytes, smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = generated.module.ptx_version;
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_version(
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
            ptx_maj,
            ptx_min,
        )
    {
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }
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
        plan.scalar_f32_bits(),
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
            vec![("layout", AttrValue::Str("packed".into())), ("backward", AttrValue::Bool(false))],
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
            vec![
                ("dim", AttrValue::I64(4)),
                ("iters", AttrValue::I64(20)),
                ("backward", AttrValue::Bool(false)),
                ("eps", AttrValue::F64(1e-5)),
            ],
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
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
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

    #[test]
    fn stage4_rows_enforces_emitted_ptx_version_smem_limit_grid_cap_and_explicit_semantic_attrs() {
        // 1. P0 witness: sm_90a with driver PTX 8.4 cannot JIT emitted `.version 8.6` PTX, while
        //    unconstrained AOT `(0, 0)` and driver `(8, 6)` succeed.
        let mut sm90a_84 = b300_target();
        sm90a_84.sm_major = 9;
        sm90a_84.sm_minor = 0;
        sm90a_84.driver_ptx_major = 8;
        sm90a_84.driver_ptx_minor = 4;
        let swiglu_req = |t: DeviceTarget| RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: t,
            operands: vec![tensor(Dtype::Bf16, &[64, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[64, 128], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&swiglu_req(sm90a_84)), Ok(PlanOutcome::Declined(_))));
        let mut sm90a_aot = sm90a_84;
        sm90a_aot.driver_ptx_major = 0;
        sm90a_aot.driver_ptx_minor = 0;
        let PlanOutcome::Accepted(aot_plan) = plan_region(&swiglu_req(sm90a_aot)).unwrap() else {
            panic!("expected unconstrained AOT sm_90a swiglu to be accepted");
        };
        let bad_compile_ptx = CompileKernelRequest {
            backend_config: aot_plan.backend_config.clone(),
            target: sm90a_84,
            operands: vec![tensor(Dtype::Bf16, &[64, 256], true)],
            results: vec![tensor(Dtype::Bf16, &[64, 128], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad_compile_ptx), Err(XlaError::Verification(_))));
        let ok_aot_compile = CompileKernelRequest {
            target: sm90a_aot,
            ..bad_compile_ptx
        };
        assert!(compile_kernel(&ok_aot_compile).is_ok());

        // 2. P0 witness: B300 Sinkhorn backward dim=8, iters=20 under smem_per_block_optin=163840
        //    natively plans 64 threads + 4 checkpoints (stride 5) = 151552 B <= 163840 B and compiles
        //    identically; a full-budget (232448 B -> 204800 B) plan is rejected on the 163840 B target;
        //    and truly insufficient SMEM (32768 B < 43008 B min base workspace) is declined.
        let mut tight_b300 = b300_target();
        tight_b300.smem_per_block_optin = 163_840;
        let sink_req = |t: DeviceTarget| RegionPlanRequest {
            composite_name: COMPOSITE_SINKHORN.into(),
            composite_version: 1,
            target: t,
            operands: vec![tensor(Dtype::F32, &[64, 64], false), tensor(Dtype::F32, &[64, 64], false)],
            results: vec![tensor(Dtype::F32, &[64, 64], false)],
            attrs: vec![
                ("dim".into(), AttrValue::I64(8)),
                ("iters".into(), AttrValue::I64(20)),
                ("backward".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(tight_sink_plan) = plan_region(&sink_req(tight_b300)).unwrap() else {
            panic!("expected feasible B300 H8/I20 Sinkhorn backward at 163840 B to be accepted");
        };
        let tight_sink_ok = compile_kernel(&CompileKernelRequest {
            backend_config: tight_sink_plan.backend_config,
            target: tight_b300,
            operands: vec![tensor(Dtype::F32, &[64, 64], true), tensor(Dtype::F32, &[64, 64], true)],
            results: vec![tensor(Dtype::F32, &[64, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(tight_sink_ok.block_dims, [64, 1, 1]);
        assert_eq!(tight_sink_ok.shared_memory_bytes, 151_552);

        let PlanOutcome::Accepted(full_sink_plan) = plan_region(&sink_req(b300_target())).unwrap() else {
            panic!("expected full B300 sinkhorn backward to be accepted");
        };
        let full_on_tight = CompileKernelRequest {
            backend_config: full_sink_plan.backend_config,
            target: tight_b300,
            operands: vec![tensor(Dtype::F32, &[64, 64], true), tensor(Dtype::F32, &[64, 64], true)],
            results: vec![tensor(Dtype::F32, &[64, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&full_on_tight), Err(XlaError::Verification(_))));

        let mut impossible_b300 = b300_target();
        impossible_b300.smem_per_block_optin = 32_768;
        assert!(matches!(plan_region(&sink_req(impossible_b300)), Ok(PlanOutcome::Declined(_))));

        // Wide BF16 RMSNorm (width=16384 -> 32768 B staged) autosizes to streaming under 8192 B optin SMEM.
        let mut tiny_smem = b300_target();
        tiny_smem.smem_per_block_optin = 8192;
        let norm_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_FWD.into(),
            composite_version: 1,
            target: tiny_smem,
            operands: vec![tensor(Dtype::Bf16, &[32, 16384], false), tensor(Dtype::Bf16, &[16384], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 16384], false), tensor(Dtype::F32, &[32], false)],
            attrs: vec![("kind".into(), AttrValue::Str("rmsnorm".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(norm_plan) = plan_region(&norm_req).unwrap() else {
            panic!("expected wide RMSNorm to autosize to streaming under tight SMEM");
        };
        let norm_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: norm_plan.backend_config,
            target: tiny_smem,
            operands: vec![tensor(Dtype::Bf16, &[32, 16384], true), tensor(Dtype::Bf16, &[16384], true)],
            results: vec![tensor(Dtype::Bf16, &[32, 16384], true), tensor(Dtype::F32, &[32], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert!(norm_compiled.shared_memory_bytes <= 8192);

        // 3. P0 witness: grid_x = 2^31 exceeds CUDA_MAX_GRID_X (2^31 - 1) and is declined.
        let huge_grid_req = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![tensor(Dtype::Bf16, &[2_147_483_648, 2], false)],
            results: vec![tensor(Dtype::Bf16, &[2_147_483_648, 1], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&huge_grid_req), Ok(PlanOutcome::Declined(_))));

        // 4. P1 witness: omitting semantic attrs (`kind`, `scaled`) fails with InvalidContract rather
        //    than silently selecting divergent math vs `codegen_py.rs`.
        let mix_ops = |with_layout: bool| {
            vec![
                tensor(Dtype::Bf16, &[16, 256], with_layout),
                tensor(Dtype::F32, &[16, 16], with_layout),
                tensor(Dtype::F32, &[16, 4], with_layout),
                tensor(Dtype::Bf16, &[16, 64], with_layout),
            ]
        };
        let omit_mix_kind = RegionPlanRequest {
            composite_name: COMPOSITE_MHC_STREAM_MIX.into(),
            composite_version: 1,
            target: b300_target(),
            operands: mix_ops(false),
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![("streams".into(), AttrValue::I64(4)), ("backward".into(), AttrValue::Bool(false))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&omit_mix_kind), Err(XlaError::InvalidContract { .. })));

        // Explicit `kind="memory_blend"` vs `kind="mhc_residual_mix"` produce distinct compiled symbols.
        let mut blend_req = omit_mix_kind.clone();
        blend_req.attrs.push(("kind".into(), AttrValue::Str("memory_blend".into())));
        let mut res_req = omit_mix_kind;
        res_req.attrs.push(("kind".into(), AttrValue::Str("mhc_residual_mix".into())));
        let PlanOutcome::Accepted(p_blend) = plan_region(&blend_req).unwrap() else {
            panic!("expected memory_blend accepted");
        };
        let PlanOutcome::Accepted(p_res) = plan_region(&res_req).unwrap() else {
            panic!("expected mhc_residual_mix accepted");
        };
        assert_ne!(p_blend.plan_digest, p_res.plan_digest);
        let fin_ops = mix_ops(true);
        let fin_rets = vec![tensor(Dtype::Bf16, &[16, 256], true)];
        let k_blend = compile_kernel(&CompileKernelRequest {
            backend_config: p_blend.backend_config,
            target: b300_target(),
            operands: fin_ops.clone(),
            results: fin_rets.clone(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        let k_res = compile_kernel(&CompileKernelRequest {
            backend_config: p_res.backend_config,
            target: b300_target(),
            operands: fin_ops,
            results: fin_rets,
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_ne!(k_blend.entry_symbol, k_res.entry_symbol);
    }

    #[test]
    fn stage4_block_quantize_mxfp8_nvfp4_and_validation() {
        let b300 = b300_target();
        // 1. MXFP8 row-major BF16 [128, 256] -> codes F8E4M3Fn [128, 256] + scales U8 [128, 8].
        let mx_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], false)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], false),
                tensor(Dtype::U8, &[128, 8], false),
            ],
            attrs: vec![("format".into(), AttrValue::Str("mxfp8".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(mx_plan) = plan_region(&mx_req).unwrap() else {
            panic!("expected MXFP8 block_quantize accepted");
        };
        let mx_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: mx_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], true)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], true),
                tensor(Dtype::U8, &[128, 8], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(mx_compiled.arg_bindings.len(), 5);
        assert_eq!(mx_compiled.arg_bindings[3], KernelArgBinding::ScalarU32(128));
        assert_eq!(mx_compiled.arg_bindings[4], KernelArgBinding::ScalarU32(256));

        // 2. MXFP8 fused gated SwiGLU + kept activation + Blackwell 128×4 tiled scales.
        let fused_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 512], false)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], false),
                tensor(Dtype::U8, &[1, 2, 32, 16], false),
                tensor(Dtype::Bf16, &[128, 256], false),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("fused_gated_swiglu".into(), AttrValue::Bool(true)),
                ("keep_activation".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(fused_plan) = plan_region(&fused_req).unwrap() else {
            panic!("expected fused gated MXFP8 tiled block_quantize accepted");
        };
        let fused_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: fused_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 512], true)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], true),
                tensor(Dtype::U8, &[1, 2, 32, 16], true),
                tensor(Dtype::Bf16, &[128, 256], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(fused_compiled.arg_bindings.len(), 6);
        assert_eq!(fused_compiled.arg_bindings[4], KernelArgBinding::ScalarU32(128));
        assert_eq!(fused_compiled.arg_bindings[5], KernelArgBinding::ScalarU32(256));

        // 3. NVFP4 Blackwell sm_103a with explicit tensor_scale bound as ScalarF32Bits.
        let tscale: f32 = 0.25;
        let fp4_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], false)],
            results: vec![
                tensor(Dtype::U8, &[128, 128], false),
                tensor(Dtype::F8E4M3Fn, &[128, 16], false),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("nvfp4".into())),
                ("tensor_scale".into(), AttrValue::F64(f64::from(tscale))),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(fp4_plan) = plan_region(&fp4_req).unwrap() else {
            panic!("expected NVFP4 block_quantize accepted on B300");
        };
        let fp4_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: fp4_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], true)],
            results: vec![
                tensor(Dtype::U8, &[128, 128], true),
                tensor(Dtype::F8E4M3Fn, &[128, 16], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(fp4_compiled.arg_bindings.len(), 6);
        assert_eq!(
            fp4_compiled.arg_bindings[5],
            KernelArgBinding::ScalarF32Bits(tscale.to_bits())
        );

        // 4. Rejections: missing format, missing tensor_scale on nvfp4, unexpected tensor_scale on
        //    mxfp8, and nvfp4 on Hopper sm_90a.
        let mut no_fmt = mx_req.clone();
        no_fmt.attrs.clear();
        assert!(matches!(plan_region(&no_fmt), Err(XlaError::InvalidContract { .. })));

        let mut no_tscale = fp4_req.clone();
        no_tscale.attrs = vec![("format".into(), AttrValue::Str("nvfp4".into()))];
        assert!(matches!(plan_region(&no_tscale), Err(XlaError::InvalidContract { .. })));

        let mut bad_mx = mx_req;
        bad_mx.attrs.push(("tensor_scale".into(), AttrValue::F64(1.0)));
        assert!(matches!(plan_region(&bad_mx), Ok(PlanOutcome::Declined(_))));

        let mut hopper_fp4 = fp4_req;
        hopper_fp4.target = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            arch_suffix: ArchSuffix::Accelerated,
            driver_ptx_major: 8,
            driver_ptx_minor: 6,
            ..b300
        };
        assert!(matches!(plan_region(&hopper_fp4), Ok(PlanOutcome::Declined(_))));
    }
}
