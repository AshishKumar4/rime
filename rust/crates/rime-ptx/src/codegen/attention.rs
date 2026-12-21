//! Unified All-NVIDIA direct PTX FlashAttention code generator (`rime-ptx::codegen::attention`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) lowering ONE legalized `AttentionCodegenSpec`
//! through `legalize_nvidia_request` into target-native tensor-core PTX across ALL NVIDIA GPU
//! families (`sm_100a`/`sm_103a`, `sm_90a`, `sm_120a`, `sm_80`/`sm_86`/`sm_89`).
//!
//! Architectural invariants:
//! - Preserves Attention's own dependent `QK^T -> online softmax -> PV` forward schedule and
//!   `D_i + rematerialized P -> dV, dK, dQ` backward schedule (same vocabulary as GEMM, NOT one
//!   shared mainloop).
//! - Exact element-space coordinates (`q_row = ctaid.x * block_q`), GQA KV-head mapping
//!   (`kv_bh = bh / gqa_ratio`), exact Causal & SlidingWindow masking, per-stage `mbarrier` rings
//!   with ring-wrap parity toggling, full-tile `QK^T` + online softmax + `PV` pipelines, and
//!   full-tile `(bh, q_row, col)` `O` + `LSE` global epilogue stores.
//! - Passes EVERY variant through `legalize_nvidia_request` with derived SMEM, TMEM, register,
//!   and barrier budgets.

use rime_facts::TargetSm;

use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxModule, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, align_up, audit_kernel_ir, checked_align_up,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_idesc,
    encode_tcgen05_idesc_major, encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets,
    swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{
    IsaLegalityError, IsaRequest, LegalizedIsaPlan, NvidiaIsaFamily, legalize_nvidia_request,
};
use crate::codegen::tma::{
    check_tma_swizzle_row, emit_smem_ld_addr, emit_tma_3d_atoms as emit_tma_3d_tile_atoms,
    emit_tma_3d_atoms_offset, target_supports_tma, tma_atom_bytes, tma_atom_subtile_offset,
};

/// Forward vs backward attention lowering pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionDirection {
    Forward,
    BackwardDkvDq,
}

/// Masking mode for attention score tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionMask {
    Full,
    Causal,
    SlidingWindow { window_size: u32 },
}

/// Unified FlashAttention lowering specification shared across ALL NVIDIA generations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionCodegenSpec {
    pub symbol: String,
    pub target_sm: TargetSm,
    pub direction: AttentionDirection,
    pub dtype: MmaDType,
    pub block_q: u32,
    pub block_kv: u32,
    pub head_dim: u32,
    pub stages: u32,
    pub cluster_ctas: u32,
    pub allow_nonportable_cluster: bool,
    pub uses_cta_group_2: bool,
    pub uses_pdl: bool,
    pub mask: AttentionMask,
    pub softcap: bool,
    pub gqa_ratio: u32,
    pub swizzle: SwizzleMode,
}

/// Complete certified PTX artifact for Attention forward or backward.
pub type GeneratedAttentionKernel = GeneratedKernel;

/// Caps TMA swizzle mode to the largest span `<= swizzle` that evenly divides `local_elems` inner
/// bytes (used on `P`/`dS` tiles and 2-CTA `V` column splits where `local_elems < head_dim`).
pub(super) fn effective_local_swizzle(
    dtype: MmaDType,
    local_elems: u32,
    swizzle: SwizzleMode,
) -> SwizzleMode {
    let local_bytes = dtype.checked_tile_bytes(local_elems).unwrap_or(0);
    let mut candidate = swizzle;
    loop {
        match candidate {
            SwizzleMode::B128 => {
                if local_bytes >= 128 && local_bytes.is_multiple_of(128) {
                    return SwizzleMode::B128;
                }
                candidate = SwizzleMode::B64;
            }
            SwizzleMode::B64 => {
                if local_bytes >= 64 && local_bytes.is_multiple_of(64) {
                    return SwizzleMode::B64;
                }
                candidate = SwizzleMode::B32;
            }
            SwizzleMode::B32 => {
                if local_bytes >= 32 && local_bytes.is_multiple_of(32) {
                    return SwizzleMode::B32;
                }
                return SwizzleMode::None;
            }
            SwizzleMode::None => return SwizzleMode::None,
        }
    }
}

impl AttentionCodegenSpec {
    /// Derives exact SMEM, TMEM, and thread budgets from `(target_sm, block_q, block_kv, head_dim, stages)`.
    pub fn to_isa_request(&self) -> Result<(IsaRequest, u32, u32, u32, bool), IsaLegalityError> {
        let is_blackwell_dc = matches!(self.target_sm, TargetSm::Sm100a | TargetSm::Sm103a);
        let is_hopper = matches!(self.target_sm, TargetSm::Sm90a);
        let is_bwd = matches!(self.direction, AttentionDirection::BackwardDkvDq);
        if is_bwd && self.uses_cta_group_2 {
            return Err(IsaLegalityError::CtaGroup2UnsupportedOnTarget);
        }
        let cta_div = if is_blackwell_dc && self.uses_cta_group_2 {
            2u32
        } else {
            1u32
        };
        if !self.block_q.is_multiple_of(cta_div)
            || !self.block_kv.is_multiple_of(cta_div)
            || !self.head_dim.is_multiple_of(cta_div)
        {
            return Err(IsaLegalityError::TileAlignmentInvalid {
                tile_m: self.block_q,
                tile_n: self.block_kv,
                tile_k: self.head_dim,
            });
        }
        let local_q = self.block_q / cta_div;
        let local_kv = self.block_kv / cta_div;
        let local_d = self.head_dim / cta_div;

        let q_bytes = local_q
            .checked_mul(self.head_dim)
            .and_then(|e| self.dtype.checked_tile_bytes(e))
            .and_then(|b| checked_align_up(b, 1024))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let pv_k = if is_blackwell_dc && !is_bwd {
            checked_align_up(self.block_kv, self.dtype.tcgen05_k())
                .ok_or(IsaLegalityError::ArithmeticOverflow)?
        } else {
            self.block_kv
        };
        let k_stage_bytes = local_kv
            .checked_mul(self.head_dim)
            .and_then(|e| self.dtype.checked_tile_bytes(e))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let v_stage_bytes = pv_k
            .checked_mul(local_d)
            .and_then(|e| self.dtype.checked_tile_bytes(e))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let kv_stage_bytes = k_stage_bytes
            .checked_add(v_stage_bytes)
            .and_then(|b| checked_align_up(b, 1024))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let p_bytes_aligned = local_q
            .checked_mul(pv_k)
            .and_then(|e| self.dtype.checked_tile_bytes(e))
            .and_then(|b| checked_align_up(b, 1024))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        // Forward: only Blackwell DC stages `P` in SMEM. Backward: ALL families stage `K, V, Q, dO, P, dS`.
        let smem_bytes = if is_bwd {
            let kv_aligned = self
                .block_kv
                .checked_mul(self.head_dim)
                .and_then(|e| self.dtype.checked_tile_bytes(e))
                .and_then(|b| checked_align_up(b, 1024))
                .ok_or(IsaLegalityError::ArithmeticOverflow)?;
            1024u32
                .checked_add(kv_aligned.checked_mul(2).ok_or(IsaLegalityError::ArithmeticOverflow)?)
                .and_then(|v| v.checked_add(q_bytes.checked_mul(2)?))
                .and_then(|v| v.checked_add(p_bytes_aligned.checked_mul(2)?))
                .ok_or(IsaLegalityError::ArithmeticOverflow)?
        } else {
            let p_stage_bytes = if is_blackwell_dc { p_bytes_aligned } else { 0 };
            let trailer_bytes = self
                .stages
                .checked_mul(16)
                .and_then(|v| v.checked_add(128))
                .and_then(|v| checked_align_up(v, 1024))
                .ok_or(IsaLegalityError::ArithmeticOverflow)?;
            kv_stage_bytes
                .checked_mul(self.stages)
                .and_then(|v| v.checked_add(q_bytes))
                .and_then(|v| v.checked_add(p_stage_bytes))
                .and_then(|v| v.checked_add(trailer_bytes))
                .ok_or(IsaLegalityError::ArithmeticOverflow)?
        };

        let uses_tma = target_supports_tma(self.target_sm);
        if uses_tma {
            check_tma_swizzle_row(self.target_sm, self.dtype, self.head_dim, self.swizzle)?;
            if is_blackwell_dc || is_bwd {
                let p_swz = effective_local_swizzle(self.dtype, pv_k, self.swizzle);
                check_tma_swizzle_row(self.target_sm, self.dtype, pv_k, p_swz)?;
            }
            if is_blackwell_dc {
                let v_swz = effective_local_swizzle(self.dtype, local_d, self.swizzle);
                check_tma_swizzle_row(self.target_sm, self.dtype, local_d, v_swz)?;
            }
        }
        if is_blackwell_dc {
            // Blackwell FlashAttention stages softmax probabilities `P` as BF16/F16/FP8/TF32;
            // block-scaled FP4 requires explicit per-16/32-element scale generation.
            if self.dtype.is_block_scaled_fp4() {
                return Err(IsaLegalityError::UnsupportedDTypeForTarget);
            }
            let bwd_kv_invalid =
                is_bwd && (self.block_kv != 64 && self.block_kv != 128);
            // 1-CTA supports Layout D (`M=128`) and Layout F (`M=64`); 2-CTA requires Layout A (`block_q=256`, `local_q=128`)
            // so each thread owns one complete row for online softmax without cross-warp Layout B folding.
            let valid_local_q =
                local_q == 128 || (local_q == 64 && !self.uses_cta_group_2);
            if !valid_local_q
                || !self.block_kv.is_multiple_of(16)
                || self.block_kv > 256
                || !self.head_dim.is_multiple_of(16)
                || self.head_dim > 256
                || bwd_kv_invalid
            {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.block_q,
                    tile_n: self.block_kv,
                    tile_k: self.head_dim,
                });
            }
        } else {
            // Hopper WGMMA and Ampere/Ada/SM120 `mma.sync` require 16-bit BF16/F16 with `block_q = 64`
            // (and `block_kv = 64` on backward where `dV = P^T @ dO` and `dK = dS^T @ Q` have M = block_kv).
            if !matches!(self.dtype, MmaDType::Bf16 | MmaDType::F16) {
                return Err(IsaLegalityError::UnsupportedDTypeForTarget);
            }
            let max_kv = if is_hopper { 256 } else { 128 };
            // Register-resident KV-stationary backward holds stationary `dK` + `dV` alongside live
            // `(S, dP)` or `dQ` (`3 * (head_dim / 2)` FP32 regs + scalar/addr regs <= 255/thread).
            let max_head_dim = if is_bwd { 128 } else { 256 };
            if self.block_q != 64
                || (is_bwd && self.block_kv != 64)
                || self.block_kv < 16
                || !self.block_kv.is_multiple_of(16)
                || self.block_kv > max_kv
                || self.head_dim < 16
                || !self.head_dim.is_multiple_of(16)
                || self.head_dim > max_head_dim
            {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.block_q,
                    tile_n: self.block_kv,
                    tile_k: self.head_dim,
                });
            }
        }

        // Blackwell datacenter keeps both S (block_kv cols) and O/dK/dV (head_dim cols) in TMEM.
        let tmem_columns = if is_blackwell_dc {
            let base_cols = match self.direction {
                AttentionDirection::Forward => self
                    .block_kv
                    .checked_add(self.head_dim)
                    .ok_or(IsaLegalityError::ArithmeticOverflow)?,
                AttentionDirection::BackwardDkvDq => self
                    .head_dim
                    .checked_mul(2)
                    .and_then(|v| v.checked_add(self.block_kv.max(self.head_dim)))
                    .ok_or(IsaLegalityError::ArithmeticOverflow)?,
            };
            base_cols
                .checked_next_power_of_two()
                .ok_or(IsaLegalityError::ArithmeticOverflow)?
                .max(32)
        } else {
            0
        };

        // Hopper forward uses 256 threads (1 producer WG + 1 consumer WG); Hopper backward,
        // Blackwell DC (`tcgen05`, 128 TMEM lanes), and Ampere/Ada/SM120 (`4 warps × 16`) use 128 threads.
        let threads_per_block = if is_hopper && !is_bwd { 256 } else { 128 };

        let req = IsaRequest {
            target_sm: self.target_sm,
            mma_dtype: self.dtype,
            tile_m: self.block_q,
            tile_n: self.block_kv,
            tile_k: self.head_dim,
            stages: self.stages,
            smem_bytes,
            tmem_columns,
            threads_per_block,
            cluster_ctas: self.cluster_ctas,
            allow_nonportable_cluster: self.allow_nonportable_cluster,
            uses_tma,
            uses_mma: true,
            uses_cta_group_2: self.uses_cta_group_2,
            uses_clc: false,
            uses_pdl: self.uses_pdl,
        };
        Ok((req, smem_bytes, tmem_columns, threads_per_block, uses_tma))
    }
}

/// Legalizes `spec` through `legalize_nvidia_request` and emits native FlashAttention PTX.
pub fn emit_attention_ptx(spec: &AttentionCodegenSpec) -> Result<GeneratedAttentionKernel, String> {
    if spec.gqa_ratio == 0 {
        return Err("gqa_ratio must be >= 1".to_string());
    }
    if spec.stages == 0 {
        return Err("stages must be >= 1".to_string());
    }
    if matches!(spec.mask, AttentionMask::SlidingWindow { window_size: 0 }) {
        return Err("sliding window_size must be >= 1".to_string());
    }
    if matches!(spec.direction, AttentionDirection::BackwardDkvDq) && spec.cluster_ctas > 1 {
        return Err("Attention backward does not support cluster_ctas > 1".to_string());
    }
    let (req, smem_bytes, tmem_columns, threads_per_block, uses_tma) = spec
        .to_isa_request()
        .map_err(|e| format!("Attention ISA request derivation failed: {e:?}"))?;
    let plan = legalize_nvidia_request(req)
        .map_err(|e| format!("Attention QK ISA legality rejected {:?}: {e:?}", spec.target_sm))?;
    // Legalize PV (`[block_q, head_dim, pv_k]`) and backward dV/dK (`[block_kv, head_dim, block_q]`)
    // separately so small `block_kv` on narrow dtypes (e.g. F8E4M3 `tc_k = 32`) is never missed.
    let pv_k = if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && matches!(spec.direction, AttentionDirection::Forward)
    {
        align_up(spec.block_kv, spec.dtype.tcgen05_k())
    } else {
        spec.block_kv
    };
    let pv_req = IsaRequest {
        tile_m: spec.block_q,
        tile_n: spec.head_dim,
        tile_k: pv_k,
        ..req
    };
    legalize_nvidia_request(pv_req)
        .map_err(|e| format!("Attention PV ISA legality rejected {:?}: {e:?}", spec.target_sm))?;
    if matches!(spec.direction, AttentionDirection::BackwardDkvDq) {
        let dk_dv_req = IsaRequest {
            tile_m: spec.block_kv,
            tile_n: spec.head_dim,
            tile_k: spec.block_q,
            ..req
        };
        legalize_nvidia_request(dk_dv_req)
            .map_err(|e| format!("Attention dK/dV ISA legality rejected {:?}: {e:?}", spec.target_sm))?;
    }

    let kernel = match (spec.direction, plan.family) {
        (AttentionDirection::Forward, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            build_blackwell_tcgen05_attn_kernel(spec, &plan, tmem_columns, threads_per_block)
        }
        (AttentionDirection::Forward, NvidiaIsaFamily::HopperWgmmaTma) => {
            build_hopper_wgmma_attn_kernel(spec, threads_per_block)
        }
        (AttentionDirection::Forward, NvidiaIsaFamily::BlackwellConsumerMmaTma) => {
            build_mma_sync_attn_kernel(spec, threads_per_block, true)
        }
        (AttentionDirection::Forward, NvidiaIsaFamily::AmpereAdaMmaSync) => {
            build_mma_sync_attn_kernel(spec, threads_per_block, false)
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            crate::codegen::attention_bwd::build_blackwell_tcgen05_attn_bwd_kernel(
                spec,
                tmem_columns,
                threads_per_block,
            )
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::HopperWgmmaTma) => {
            crate::codegen::attention_bwd::build_hopper_wgmma_attn_bwd_kernel(spec)
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::BlackwellConsumerMmaTma) => {
            crate::codegen::attention_bwd::build_mma_sync_attn_bwd_kernel(
                spec,
                threads_per_block,
                true,
            )
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::AmpereAdaMmaSync) => {
            crate::codegen::attention_bwd::build_mma_sync_attn_bwd_kernel(
                spec,
                threads_per_block,
                false,
            )
        }
    };

    audit_kernel_ir(&kernel)?;
    let cta_div = plan.cta_group_size;
    let (prologue_tx_bytes, stage_tx_bytes) = if uses_tma {
        match spec.direction {
            AttentionDirection::Forward => {
                let q_tx = u64::from(
                    spec.dtype
                        .checked_tile_bytes((spec.block_q / cta_div) * spec.head_dim)
                        .unwrap_or(0),
                );
                let kv_tx = if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                    u64::from(
                        spec.dtype
                            .checked_tile_bytes((spec.block_kv / cta_div) * spec.head_dim)
                            .unwrap_or(0)
                            + spec.dtype
                                .checked_tile_bytes(spec.block_kv * (spec.head_dim / cta_div))
                                .unwrap_or(0),
                    )
                } else {
                    u64::from(
                        2 * spec
                            .dtype
                            .checked_tile_bytes(spec.block_kv * spec.head_dim)
                            .unwrap_or(0),
                    )
                };
                (Some(q_tx), kv_tx)
            }
            AttentionDirection::BackwardDkvDq => {
                let kv_tx = u64::from(
                    2 * spec
                        .dtype
                        .checked_tile_bytes(spec.block_kv * spec.head_dim)
                        .unwrap_or(0),
                );
                let q_tx = u64::from(
                    2 * spec
                        .dtype
                        .checked_tile_bytes(spec.block_q * spec.head_dim)
                        .unwrap_or(0),
                );
                (Some(kv_tx), q_tx)
            }
        }
    } else {
        (None, 0)
    };
    let tma_loads = if uses_tma {
        let atom_d = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_dim);
        match spec.direction {
            AttentionDirection::Forward => {
                if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                    let local_q = spec.block_q / cta_div;
                    let local_kv = spec.block_kv / cta_div;
                    let v_inner = spec.head_dim / cta_div;
                    let v_swz = effective_local_swizzle(spec.dtype, v_inner, spec.swizzle);
                    let atom_v = tma_atom_bytes(spec.dtype, v_swz, v_inner);
                    vec![
                        ("%rd_tmap_q".into(), u64::from(local_q) * u64::from(atom_d)),
                        ("%rd_tmap_k".into(), u64::from(local_kv) * u64::from(atom_d)),
                        ("%rd_tmap_v".into(), u64::from(spec.block_kv) * u64::from(atom_v)),
                    ]
                } else {
                    vec![
                        ("%rd_tmap_q".into(), u64::from(spec.block_q) * u64::from(atom_d)),
                        ("%rd_tmap_k".into(), u64::from(spec.block_kv) * u64::from(atom_d)),
                        ("%rd_tmap_v".into(), u64::from(spec.block_kv) * u64::from(atom_d)),
                    ]
                }
            }
            AttentionDirection::BackwardDkvDq => vec![
                ("%rd_tmap_k".into(), u64::from(spec.block_kv) * u64::from(atom_d)),
                ("%rd_tmap_v".into(), u64::from(spec.block_kv) * u64::from(atom_d)),
                ("%rd_tmap_q".into(), u64::from(spec.block_q) * u64::from(atom_d)),
                ("%rd_tmap_do".into(), u64::from(spec.block_q) * u64::from(atom_d)),
            ],
        }
    } else {
        Vec::new()
    };
    let protocol_audit = crate::codegen::ir::EmittedProtocolAudit {
        target_sm: spec.target_sm,
        family: rime_schedule::ir::KernelFamily::Attention,
        stages: spec.stages,
        consumers: 1,
        in_flight: 0,
        stage_tx_bytes,
        prologue_tx_bytes,
        tma_loads,
        smem_bytes,
        threads_per_block,
        cluster_ctas: spec.cluster_ctas,
        cta_group: plan.cta_group_size as u8,
        tmem_columns,
        requires_proxy_fence: uses_tma,
        requires_wgmma_wait_group: matches!(plan.family, NvidiaIsaFamily::HopperWgmmaTma),
        requires_tcgen05_tmem: matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem),
        requires_tma: uses_tma,
    };
    crate::codegen::ir::audit_emitted_protocol(&kernel, &protocol_audit)?;
    let module = PtxModule {
        ptx_version: plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module.emit_text()?;
    let ptx_blake3 = crate::codegen::abi::compute_ptx_blake3(&ptx_text);
    let formal_abi = build_attention_formal_abi(
        spec,
        &plan,
        smem_bytes,
        threads_per_block,
        uses_tma,
        ptx_blake3,
    )?;
    crate::codegen::abi::verify_ptx_header_matches_abi(&ptx_text, &spec.symbol, &formal_abi)?;
    Ok(GeneratedAttentionKernel {
        plan,
        smem_bytes,
        tmem_columns,
        threads_per_block,
        uses_tma,
        formal_abi,
        module,
        ptx_text,
    })
}

fn build_attention_formal_abi(
    spec: &AttentionCodegenSpec,
    plan: &LegalizedIsaPlan,
    smem_bytes: u32,
    threads_per_block: u32,
    uses_tma: bool,
    ptx_blake3: [u8; 32],
) -> Result<crate::codegen::abi::FormalKernelAbi, String> {
    use crate::codegen::abi::{
        AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
        ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
    };
    use crate::codegen::tma::BufferDType;

    let in_mask = mma_dtype_mask(spec.dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let gqa = spec.gqa_ratio.max(1);
    let q_spec = FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(3),
        dims: [
            DimConstraint::MultipleOf(gqa),
            d_any,
            DimConstraint::LogicalFixed(spec.head_dim),
            d_any,
        ],
        same_dtype_as_arg: None,
    };
    let k_spec = FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(3),
        dims: [
            DimConstraint::DivArgDim {
                arg: 0,
                dim: 0,
                div: gqa as u16,
            },
            d_any,
            DimConstraint::EqArgDim { arg: 0, dim: 2 },
            d_any,
        ],
        same_dtype_as_arg: Some(0),
    };
    let v_spec = FormalBufferSpec {
        dtype_mask: in_mask,
        rank: Some(3),
        dims: [
            DimConstraint::EqArgDim { arg: 1, dim: 0 },
            DimConstraint::EqArgDim { arg: 1, dim: 1 },
            DimConstraint::EqArgDim { arg: 0, dim: 2 },
            d_any,
        ],
        same_dtype_as_arg: Some(0),
    };

    let mut param_roles = if uses_tma {
        vec![
            FormalParamRole::TmaInput(0),
            FormalParamRole::TmaInput(1),
            FormalParamRole::TmaInput(2),
        ]
    } else {
        vec![
            FormalParamRole::DeviceArg(0),
            FormalParamRole::DeviceArg(1),
            FormalParamRole::DeviceArg(2),
        ]
    };
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];
    let (arg_specs, ret_specs, allowed_aliases, grid_rules, required_cluster) = match spec.direction
    {
        AttentionDirection::Forward => {
            param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
            scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
            (
                vec![q_spec, k_spec, v_spec],
                vec![
                    FormalBufferSpec {
                        dtype_mask: f32_mask,
                        rank: Some(3),
                        dims: [
                            DimConstraint::EqArgDim { arg: 0, dim: 0 },
                            DimConstraint::EqArgDim { arg: 0, dim: 1 },
                            DimConstraint::Fixed(spec.head_dim),
                            d_any,
                        ],
                        same_dtype_as_arg: None,
                    },
                    FormalBufferSpec {
                        dtype_mask: f32_mask,
                        rank: Some(2),
                        dims: [
                            DimConstraint::EqArgDim { arg: 0, dim: 0 },
                            DimConstraint::EqArgDim { arg: 0, dim: 1 },
                            d_any,
                            d_any,
                        ],
                        same_dtype_as_arg: None,
                    },
                ],
                Vec::new(),
                [
                    GridDimRule::CeilDivArgDim {
                        arg: 0,
                        dim: 1,
                        div: spec.block_q,
                        mul: plan.cta_group_size,
                    },
                    GridDimRule::EqArgDim { arg: 0, dim: 0 },
                    GridDimRule::Fixed(1),
                ],
                [spec.cluster_ctas.max(1), 1, 1],
            )
        }
        AttentionDirection::BackwardDkvDq => {
            param_roles.push(if uses_tma {
                FormalParamRole::TmaInput(3)
            } else {
                FormalParamRole::DeviceArg(3)
            });
            param_roles.extend([
                FormalParamRole::DeviceArg(4),
                FormalParamRole::DeviceArg(5),
                FormalParamRole::DeviceRet(0),
                FormalParamRole::DeviceRet(1),
                FormalParamRole::DeviceRet(2),
            ]);
            scalar_rules.extend([ScalarParamRule::Any; 6]);
            let do_spec = FormalBufferSpec {
                dtype_mask: in_mask,
                rank: Some(3),
                dims: [
                    DimConstraint::EqArgDim { arg: 0, dim: 0 },
                    DimConstraint::EqArgDim { arg: 0, dim: 1 },
                    DimConstraint::EqArgDim { arg: 0, dim: 2 },
                    d_any,
                ],
                same_dtype_as_arg: Some(0),
            };
            let lse_spec = FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [
                    DimConstraint::EqArgDim { arg: 0, dim: 0 },
                    DimConstraint::EqArgDim { arg: 0, dim: 1 },
                    d_any,
                    d_any,
                ],
                same_dtype_as_arg: None,
            };
            let dq_spec = FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [
                    DimConstraint::EqArgDim { arg: 0, dim: 0 },
                    DimConstraint::EqArgDim { arg: 0, dim: 1 },
                    DimConstraint::Fixed(spec.head_dim),
                    d_any,
                ],
                same_dtype_as_arg: None,
            };
            let dkv_spec = FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [
                    DimConstraint::EqArgDim { arg: 1, dim: 0 },
                    DimConstraint::EqArgDim { arg: 1, dim: 1 },
                    DimConstraint::Fixed(spec.head_dim),
                    d_any,
                ],
                same_dtype_as_arg: None,
            };
            (
                vec![q_spec, k_spec, v_spec, do_spec, lse_spec, lse_spec, dq_spec],
                vec![dq_spec, dkv_spec, dkv_spec],
                vec![AliasRule {
                    arg_index: 6,
                    ret_index: 0,
                    required: true,
                }],
                [
                    GridDimRule::CeilDivArgDim {
                        arg: 1,
                        dim: 1,
                        div: spec.block_kv,
                        mul: 1,
                    },
                    GridDimRule::EqArgDim { arg: 1, dim: 0 },
                    GridDimRule::Fixed(1),
                ],
                [1, 1, 1],
            )
        }
    };

    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        ScalarParamRule::Any,
    ]);
    if spec.softcap {
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut tma_expectations = Vec::new();
    if uses_tma {
        match spec.direction {
            AttentionDirection::Forward => {
                if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                    let cta_div = plan.cta_group_size;
                    let local_q = spec.block_q / cta_div;
                    let local_kv = spec.block_kv / cta_div;
                    let v_inner = spec.head_dim / cta_div;
                    let v_swz = effective_local_swizzle(spec.dtype, v_inner, spec.swizzle);
                    tma_expectations.push(derive_expected_tma_spec(
                        0, 3, local_q, spec.head_dim, spec.dtype, spec.swizzle,
                    )?);
                    tma_expectations.push(derive_expected_tma_spec(
                        1, 3, local_kv, spec.head_dim, spec.dtype, spec.swizzle,
                    )?);
                    tma_expectations.push(derive_expected_tma_spec(
                        2, 3, spec.block_kv, v_inner, spec.dtype, v_swz,
                    )?);
                } else {
                    tma_expectations.push(derive_expected_tma_spec(
                        0, 3, spec.block_q, spec.head_dim, spec.dtype, spec.swizzle,
                    )?);
                    tma_expectations.push(derive_expected_tma_spec(
                        1, 3, spec.block_kv, spec.head_dim, spec.dtype, spec.swizzle,
                    )?);
                    tma_expectations.push(derive_expected_tma_spec(
                        2, 3, spec.block_kv, spec.head_dim, spec.dtype, spec.swizzle,
                    )?);
                }
            }
            AttentionDirection::BackwardDkvDq => {
                tma_expectations.push(derive_expected_tma_spec(
                    0, 3, spec.block_q, spec.head_dim, spec.dtype, spec.swizzle,
                )?);
                tma_expectations.push(derive_expected_tma_spec(
                    1, 3, spec.block_kv, spec.head_dim, spec.dtype, spec.swizzle,
                )?);
                tma_expectations.push(derive_expected_tma_spec(
                    2, 3, spec.block_kv, spec.head_dim, spec.dtype, spec.swizzle,
                )?);
                tma_expectations.push(derive_expected_tma_spec(
                    3, 3, spec.block_q, spec.head_dim, spec.dtype, spec.swizzle,
                )?);
            }
        }
    }

    Ok(FormalKernelAbi {
        param_roles,
        scalar_rules,
        tma_expectations,
        arg_specs,
        ret_specs,
        allowed_aliases,
        required_block: [threads_per_block, 1, 1],
        required_cluster,
        grid_rules,
        smem_bytes,
        subbyte_fp4: spec.dtype.is_block_scaled_fp4(),
        ptx_blake3,
    })
}

pub(super) fn attention_params(spec: &AttentionCodegenSpec, uses_tma: bool) -> Vec<PtxParam> {
    let mut params = if uses_tma {
        vec![
            PtxParam { name: "tmap_q".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "tmap_k".into(), kind: PtxParamKind::TensorMap },
            PtxParam { name: "tmap_v".into(), kind: PtxParamKind::TensorMap },
        ]
    } else {
        vec![
            PtxParam { name: "ptr_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "ptr_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "ptr_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        ]
    };
    match spec.direction {
        AttentionDirection::Forward => {
            params.push(PtxParam { name: "ptr_o".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "ptr_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        }
        AttentionDirection::BackwardDkvDq => {
            if uses_tma {
                params.push(PtxParam { name: "tmap_do".into(), kind: PtxParamKind::TensorMap });
            } else {
                params.push(PtxParam { name: "ptr_do".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            params.push(PtxParam { name: "ptr_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "ptr_d_row".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "ptr_dq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "ptr_dk".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            params.push(PtxParam { name: "ptr_dv".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        }
    }
    params.extend([
        PtxParam { name: "seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "seq_kv".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "scale_log2e".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
    ]);
    if spec.softcap {
        params.push(PtxParam { name: "softcap_val".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    }
    params
}

#[allow(clippy::too_many_arguments)]
fn emit_tma_3d_atoms(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    dst_reg: &str,
    tmap_reg: &str,
    row_reg: &str,
    bh_reg: &str,
    bar_expr: &str,
    rows: u32,
) {
    emit_tma_3d_tile_atoms(
        body,
        spec.dtype,
        spec.swizzle,
        spec.head_dim,
        rows,
        dst_reg,
        tmap_reg,
        row_reg,
        bh_reg,
        bar_expr,
    );
}

/// Emits exact `(q_tok, kv_tok)` validity predicate `%p_mask` covering `seq_q`, `seq_kv`, Causal, and SlidingWindow.
pub(super) fn emit_score_mask_pred(body: &mut Vec<String>, spec: &AttentionCodegenSpec, q_tok: &str, kv_tok: &str) {
    body.push(format!("setp.lt.u32 %p_mask, {kv_tok}, %r_seq_kv;"));
    body.push(format!("setp.lt.u32 %p_m2, {q_tok}, %r_seq_q;"));
    body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
    match spec.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push(format!("setp.le.u32 %p_m2, {kv_tok}, {q_tok};"));
            body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push(format!("setp.le.u32 %p_m2, {kv_tok}, {q_tok};"));
            body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
            // Since `kv_tok <= q_tok` is already gated into `%p_mask`, `q_tok - kv_tok` is non-negative
            // and wrap-free for every `window_size: u32` (including near `u32::MAX`).
            body.push(format!("sub.u32 %r_win_hi, {q_tok}, {kv_tok};"));
            body.push(format!("setp.lt.u32 %p_m2, %r_win_hi, {window_size};"));
            body.push("and.pred %p_mask, %p_mask, %p_m2;".into());
        }
    }
}

/// Emits KV loop start & end token bounds `%r_kv` / `%r_kv_end` (early-skipping fully masked tiles).
fn emit_kv_loop_bounds(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.push("mov.u32 %r_kv, 0;".into());
    body.push("mov.u32 %r_kv_end, %r_seq_kv;".into());
    match spec.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push(format!("add.u32 %r_q_last, %r_q_row_base, {};", spec.block_q));
            body.push("setp.lt.u32 %p_m2, %r_q_last, %r_q_row_base;".into());
            body.push("@!%p_m2 min.u32 %r_kv_end, %r_kv_end, %r_q_last;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push(format!("add.u32 %r_q_last, %r_q_row_base, {};", spec.block_q));
            body.push("setp.lt.u32 %p_m2, %r_q_last, %r_q_row_base;".into());
            body.push("@!%p_m2 min.u32 %r_kv_end, %r_kv_end, %r_q_last;".into());
            // Start at max(0, q_row_base + 1 - window_size) rounded down to block_kv.
            body.push(format!("setp.ge.u32 %p_m2, %r_q_row_base, {window_size};"));
            body.push(format!("sub.u32 %r_win_hi, %r_q_row_base, {window_size};"));
            body.push("add.u32 %r_win_hi, %r_win_hi, 1;".into());
            body.push("selp.u32 %r_kv, %r_win_hi, 0, %p_m2;".into());
            let mask_align = !(spec.block_kv - 1);
            if spec.block_kv.is_power_of_two() {
                body.push(format!("and.b32 %r_kv, %r_kv, {mask_align};"));
            } else {
                body.push(format!("div.u32 %r_kv, %r_kv, {};", spec.block_kv));
                body.push(format!("mul.lo.u32 %r_kv, %r_kv, {};", spec.block_kv));
            }
        }
    }
}

/// Shared full-tile 2-row online softmax + O rescale + register-resident `P` packing for both
/// Hopper RS-mode `wgmma.m64nNk16` and Ampere/Ada/SM120 `mma.sync.m16n8k16` (identical Table-139
/// 4-lane per-row fragment layout: each thread holds `row0 = %r_q_tok` and `row1 = %r_q_tok1`).
fn emit_two_row_online_softmax_and_pack_p(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    s_groups: u32,
    o_groups: u32,
    pv_steps: u32,
) {
    let pack_op = match spec.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    body.extend([
        "// Full-tile 2-row online softmax (row0 = %r_q_tok, row1 = %r_q_tok1).".into(),
        "shl.b32 %r_kv_col, %r_col_lane, 1;".into(),
        "mov.f32 %f_row_max0, 0fFF800000;".into(),
        "mov.f32 %f_row_max1, 0fFF800000;".into(),
    ]);
    for g in 0..s_groups {
        let base_col = g * 8;
        let r0 = g * 4;
        for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
            let col_off = base_col + col_delta;
            body.push("add.u32 %r_kv_tok, %r_kv, %r_kv_col;".into());
            if col_off > 0 {
                body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
            }
            for (q_reg, s_idx, max_reg) in [
                ("%r_q_tok", top_r, "%f_row_max0"),
                ("%r_q_tok1", bot_r, "%f_row_max1"),
            ] {
                body.push(format!("mul.f32 %f_s{s_idx}, %f_s{s_idx}, %f_scale;"));
                if spec.softcap {
                    body.push(format!("div.approx.f32 %f_tmp, %f_s{s_idx}, %f_cap;"));
                    body.push("tanh.approx.f32 %f_tmp, %f_tmp;".into());
                    body.push(format!("mul.f32 %f_s{s_idx}, %f_tmp, %f_cap;"));
                }
                emit_score_mask_pred(body, spec, q_reg, "%r_kv_tok");
                body.push(format!(
                    "selp.f32 %f_s{s_idx}, %f_s{s_idx}, 0fFF800000, %p_mask;"
                ));
                body.push(format!("max.f32 {max_reg}, {max_reg}, %f_s{s_idx};"));
            }
        }
    }
    for (row_max, m_reg, m_new, alpha_reg, all_masked_p) in [
        ("%f_row_max0", "%f_m0", "%f_m0_new", "%f_alpha0", "%p_all_masked0"),
        ("%f_row_max1", "%f_m1", "%f_m1_new", "%f_alpha1", "%p_all_masked1"),
    ] {
        for delta in [2u32, 1u32] {
            body.push(format!("mov.b32 %b_shfl_in, {row_max};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
            body.push(format!("max.f32 {row_max}, {row_max}, %f_shfl;"));
        }
        body.push(format!("max.f32 {m_new}, {m_reg}, {row_max};"));
        body.push(format!("setp.eq.f32 {all_masked_p}, {m_new}, 0fFF800000;"));
        body.push(format!("sub.f32 {alpha_reg}, {m_reg}, {m_new};"));
        body.push(format!(
            "selp.f32 {alpha_reg}, 0f00000000, {alpha_reg}, {all_masked_p};"
        ));
        body.push(format!("ex2.approx.f32 {alpha_reg}, {alpha_reg};"));
        body.push(format!("mov.f32 {m_reg}, {m_new};"));
    }
    for g in 0..o_groups {
        let r0 = g * 4;
        body.push(format!("mul.f32 %f_o{r0}, %f_o{r0}, %f_alpha0;"));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_alpha0;", r0 + 1, r0 + 1));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_alpha1;", r0 + 2, r0 + 2));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_alpha1;", r0 + 3, r0 + 3));
    }
    body.extend([
        "mov.f32 %f_row_sum0, 0f00000000;".into(),
        "mov.f32 %f_row_sum1, 0f00000000;".into(),
    ]);
    for step in 0..pv_steps {
        let g0 = step * 2;
        let g1 = g0 + 1;
        let p_base = step * 4;
        for (pair_idx, g) in [g0, g1].into_iter().enumerate() {
            let r0 = g * 4;
            for (is_bot, r_even, r_odd) in [(false, r0, r0 + 1), (true, r0 + 2, r0 + 3)] {
                let (m_reg, sum_reg, all_masked_p) = if is_bot {
                    ("%f_m1", "%f_row_sum1", "%p_all_masked1")
                } else {
                    ("%f_m0", "%f_row_sum0", "%p_all_masked0")
                };
                for r in [r_even, r_odd] {
                    body.push(format!("sub.f32 %f_s{r}, %f_s{r}, {m_reg};"));
                    body.push(format!(
                        "selp.f32 %f_s{r}, 0fFF800000, %f_s{r}, {all_masked_p};"
                    ));
                    body.push(format!("ex2.approx.f32 %f_s{r}, %f_s{r};"));
                    body.push(format!("add.f32 {sum_reg}, {sum_reg}, %f_s{r};"));
                }
                let p_idx = p_base + (pair_idx as u32) * 2 + u32::from(is_bot);
                body.push(format!("{pack_op} %r_p{p_idx}, %f_s{r_odd}, %f_s{r_even};"));
            }
        }
    }
    for (row_sum, l_reg, alpha_reg) in [
        ("%f_row_sum0", "%f_l0", "%f_alpha0"),
        ("%f_row_sum1", "%f_l1", "%f_alpha1"),
    ] {
        for delta in [2u32, 1u32] {
            body.push(format!("mov.b32 %b_shfl_in, {row_sum};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
            body.push(format!("add.f32 {row_sum}, {row_sum}, %f_shfl;"));
        }
        body.push(format!("fma.rn.f32 {l_reg}, {l_reg}, {alpha_reg}, {row_sum};"));
    }
}

/// Shared full-tile 2-row `LSE` + normalized `O` epilogue for Hopper `wgmma` and `mma.sync`.
fn emit_two_row_o_epilogue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    o_groups: u32,
    lbl_prefix: &str,
) {
    body.extend([
        "setp.eq.f32 %p_zero_l, %f_l0, 0f00000000;".into(),
        "selp.f32 %f_l_safe, 0f3f800000, %f_l0, %p_zero_l;".into(),
        "rcp.approx.f32 %f_inv_l0, %f_l_safe;".into(),
        "setp.eq.f32 %p_zero_l, %f_l1, 0f00000000;".into(),
        "selp.f32 %f_l_safe, 0f3f800000, %f_l1, %p_zero_l;".into(),
        "rcp.approx.f32 %f_inv_l1, %f_l_safe;".into(),
        "setp.eq.u32 %p_lse_w, %r_col_lane, 0;".into(),
    ]);
    emit_lse_store_regs(body, "%r_q_tok", "%f_m0", "%f_l0", &format!("{lbl_prefix}_SKIP_LSE0"));
    emit_lse_store_regs(body, "%r_q_tok1", "%f_m1", "%f_l1", &format!("{lbl_prefix}_SKIP_LSE1"));
    body.extend([
        "ld.param.u64 %rd_out, [ptr_o];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "mul.wide.u32 %rd_bh_off, %r_bid_bh, %r_seq_q;".into(),
        format!("mul.lo.u64 %rd_bh_off, %rd_bh_off, {};", spec.head_dim * 4),
        "add.u64 %rd_out, %rd_out, %rd_bh_off;".into(),
        "shl.b32 %r_col_base, %r_col_lane, 1;".into(),
    ]);
    for g in 0..o_groups {
        let c_base = g * 8;
        let r0 = g * 4;
        for (dr, r_even, r_odd, inv_l) in [
            (0u32, r0, r0 + 1, "%f_inv_l0"),
            (8u32, r0 + 2, r0 + 3, "%f_inv_l1"),
        ] {
            let lbl = format!("{lbl_prefix}_O_{g}_{dr}");
            body.extend([
                format!("add.u32 %r_row_cur, %r_q_tok, {dr};"),
                "setp.lt.u32 %p_in_q, %r_row_cur, %r_seq_q;".into(),
                format!("@!%p_in_q bra {lbl};"),
                format!("mul.wide.u32 %rd_off, %r_row_cur, {};", spec.head_dim),
                format!("add.u32 %r_col_cur, %r_col_base, {c_base};"),
                "cvt.u64.u32 %rd_tmp, %r_col_cur;".into(),
                "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
                "shl.b64 %rd_off, %rd_off, 2;".into(),
                "add.u64 %rd_ptr, %rd_out, %rd_off;".into(),
                format!("mul.f32 %f_out, %f_o{r_even}, {inv_l};"),
                "st.global.f32 [%rd_ptr], %f_out;".into(),
                format!("mul.f32 %f_out, %f_o{r_odd}, {inv_l};"),
                "st.global.f32 [%rd_ptr + 4], %f_out;".into(),
                format!("{lbl}:"),
            ]);
        }
    }
}

/// Emits GQA KV head index `%r_bid_kv = %r_bid_bh / gqa_ratio`.
fn emit_gqa_kv_head(body: &mut Vec<String>, gqa_ratio: u32) {
    if gqa_ratio == 1 {
        body.push("mov.u32 %r_bid_kv, %r_bid_bh;".into());
    } else if gqa_ratio.is_power_of_two() {
        body.push(format!(
            "shr.u32 %r_bid_kv, %r_bid_bh, {};",
            gqa_ratio.trailing_zeros()
        ));
    } else {
        body.push(format!("div.u32 %r_bid_kv, %r_bid_bh, {gqa_ratio};"));
    }
}

/// Emits stage-to-bar offset & wrap-only phase parity update for a `stages`-slot mbarrier ring.
fn emit_ring_advance(body: &mut Vec<String>, stages: u32, label_prefix: &str) {
    if stages == 1 {
        body.push("xor.b32 %r_phase, %r_phase, 1;".into());
    } else {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push(format!("@!%p_wrap bra L_{label_prefix}_NO_WRAP;"));
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("xor.b32 %r_phase, %r_phase, 1;".into());
        body.push(format!("L_{label_prefix}_NO_WRAP:"));
    }
}

/// Emits per-row `LSE[bid_bh, q_row] = m + log2(l)` store when `%p_lse_w` holds and `q_row < seq_q`.
fn emit_lse_store_regs(
    body: &mut Vec<String>,
    q_row_reg: &str,
    m_reg: &str,
    l_reg: &str,
    label_skip: &str,
) {
    body.push(format!("setp.lt.u32 %p_in_q, {q_row_reg}, %r_seq_q;"));
    body.push("and.pred %p_in_q, %p_in_q, %p_lse_w;".into());
    body.push(format!("@!%p_in_q bra {label_skip};"));
    body.push(format!("lg2.approx.f32 %f_log_l, {l_reg};"));
    body.push(format!("add.f32 %f_lse, {m_reg}, %f_log_l;"));
    body.push("ld.param.u64 %rd_lse, [ptr_lse];".into());
    body.push("cvta.to.global.u64 %rd_lse, %rd_lse;".into());
    body.push("mul.wide.u32 %rd_off, %r_bid_bh, %r_seq_q;".into());
    body.push(format!("cvt.u64.u32 %rd_tmp, {q_row_reg};"));
    body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    body.push("add.u64 %rd_lse, %rd_lse, %rd_off;".into());
    body.push("st.global.f32 [%rd_lse], %f_lse;".into());
    body.push(format!("{label_skip}:"));
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`): full-tile `tcgen05.mma` `QK^T -> TMEM S` ->
/// 2-pass per-row online softmax + swizzled `P[local_q, block_kv]` SMEM staging ->
/// `tcgen05.mma` `PV -> TMEM O` with exact 1-CTA / 2-CTA partitioning and warp-uniform TMEM IO.
fn build_blackwell_tcgen05_attn_kernel(
    spec: &AttentionCodegenSpec,
    plan: &LegalizedIsaPlan,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    let cta_group = plan.cta_group_size;
    let cta_mod = if cta_group == 2 { "cta_group::2" } else { "cta_group::1" };
    let local_q = spec.block_q / cta_group;
    let local_kv = spec.block_kv / cta_group;
    let local_d = spec.head_dim / cta_group;
    let tc_kind = spec.dtype.tcgen05_kind();
    let tc_k = spec.dtype.tcgen05_k();
    let pv_k = align_up(spec.block_kv, tc_k);
    let raw_q_bytes = spec
        .dtype
        .checked_tile_bytes(local_q * spec.head_dim)
        .unwrap_or(0);
    let q_bytes = align_up(raw_q_bytes, 1024);
    let k_tile_bytes = spec
        .dtype
        .checked_tile_bytes(local_kv * spec.head_dim)
        .unwrap_or(0);
    let v_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * local_d)
        .unwrap_or(0);
    let v_stage_bytes = spec
        .dtype
        .checked_tile_bytes(pv_k * local_d)
        .unwrap_or(0);
    let kv_tx_bytes = k_tile_bytes + v_tile_bytes;
    let kv_stage_stride = align_up(k_tile_bytes + v_stage_bytes, 1024);
    let header_bytes = align_up(8 + spec.stages * 8 + 80, 1024);
    let q_off = header_bytes;
    let kv_base = q_off + q_bytes;
    let p_off = kv_base + kv_stage_stride * spec.stages;
    let qk_bar_off = 8 + spec.stages * 8;
    let pv_bar_off = qk_bar_off + 8;
    let tmem_slot_off = align_up(pv_bar_off + 16, 64);

    let p_swz = effective_local_swizzle(spec.dtype, pv_k, spec.swizzle);
    let v_swz = effective_local_swizzle(spec.dtype, local_d, spec.swizzle);
    let idesc_qk = encode_tcgen05_idesc(spec.dtype, spec.block_q, spec.block_kv);
    // `V` is loaded `[block_kv, local_d]` into `[pv_k, local_d]` (zero-padded tail when
    // `block_kv % tc_k != 0`), MN-major (`N = head_dim` contiguous, `K = pv_k` strided).
    let idesc_pv = encode_tcgen05_idesc_major(spec.dtype, spec.block_q, spec.head_dim, false, true);
    let (lbo, sbo) = swizzle_lbo_sbo(spec.swizzle);
    let (p_lbo, p_sbo) = swizzle_lbo_sbo(p_swz);
    let (v_lbo, v_sbo) = swizzle_mn_major_lbo_sbo(v_swz, pv_k);
    let q_desc_hi = encode_tcgen05_smem_desc(0, lbo, sbo, 0, spec.swizzle);
    let kv_desc_hi = encode_tcgen05_smem_desc(0, lbo, sbo, 0, spec.swizzle);
    let p_desc_hi = encode_tcgen05_smem_desc(0, p_lbo, p_sbo, 0, p_swz);
    let v_desc_hi = encode_tcgen05_smem_desc(0, v_lbo, v_sbo, 0, v_swz);
    let qk_steps = (spec.head_dim / tc_k).max(1);
    let pv_steps = (pv_k / tc_k).max(1);
    let d_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_dim);
    let p_atom_bytes = tma_atom_bytes(spec.dtype, p_swz, pv_k);
    let v_atom_bytes = tma_atom_bytes(spec.dtype, v_swz, local_d);
    let p_row_bytes = spec.dtype.checked_tile_bytes(pv_k).unwrap_or(0);
    let tc_k_bytes = spec.dtype.checked_tile_bytes(tc_k).unwrap_or(16);
    let s_col_chunks = (spec.block_kv / 8).max(1);
    let p_pad_chunks = pv_k / 8;
    let o_col_chunks = (spec.head_dim / 8).max(1);
    let chunk8_bytes = spec.dtype.checked_tile_bytes(8).unwrap_or(16);

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bid_q, %ctaid.x;".into(),
        "mov.u32 %r_bid_bh, %ctaid.y;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
    ]);
    if cta_group == 2 {
        // Two peer CTAs in a cluster cooperate on ONE `block_q` tile (`cluster_q = %ctaid.x >> 1`),
        // so both peers compute identical `%r_q_row_base` and identical Causal/SlidingWindow KV bounds
        // (deadlock-free across `barrier.cluster`), while splitting `Q` rows via `peer * local_q`.
        body.extend([
            "shr.u32 %r_bid_q, %r_bid_q, 1;".into(),
            format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q),
            "mov.u32 %r_ctarank, %cluster_ctarank;".into(),
            "and.b32 %r_peer, %r_ctarank, 1;".into(),
            "setp.eq.u32 %p_leader, %r_peer, 0;".into(),
            format!("mad.lo.u32 %r_q_cta_base, %r_peer, {local_q}, %r_q_row_base;"),
            format!("mul.lo.u32 %r_k_cta_off, %r_peer, {local_kv};"),
            format!("mul.lo.u32 %r_v_col_base, %r_peer, {local_d};"),
        ]);
    } else {
        body.extend([
            format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q),
            "mov.u32 %r_ctarank, 0;".into(),
            "mov.u32 %r_peer, 0;".into(),
            "setp.eq.u32 %p_leader, %r_ctarank, 0;".into(),
            "mov.u32 %r_q_cta_base, %r_q_row_base;".into(),
            "mov.u32 %r_k_cta_off, 0;".into(),
            "mov.u32 %r_v_col_base, 0;".into(),
        ]);
    }
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        "mov.u64 %rd_tmap_q, tmap_q;".into(),
        "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
    ]);
    emit_gqa_kv_head(&mut body, spec.gqa_ratio);
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + 0], 1;".into(),
    ]);
    for s in 0..spec.stages {
        let off = 8 + s * 8;
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], 1;"
        ));
    }
    body.extend([
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {qk_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {pv_bar_off}], 1;"),
        "setp.lt.u32 %p_alloc, %r_tid, 32;".into(),
        "@!%p_alloc bra L_ATTN_AFTER_ALLOC;".into(),
        format!(
            "tcgen05.alloc.{cta_mod}.sync.aligned.shared::cta.b32 [%r_smem32 + {tmem_slot_off}], {tmem_columns};"
        ),
        format!("tcgen05.relinquish_alloc_permit.{cta_mod}.sync.aligned;"),
        "L_ATTN_AFTER_ALLOC:".into(),
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
    ]);
    if cta_group == 2 {
        body.extend([
            "fence.mbarrier_init.release.cluster;".into(),
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push("bar.sync 0;".into());
    }
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem, [%r_smem32 + {tmem_slot_off}];"),
        // Per-warp TMEM datapath row offset: `lane_base = warp * 32`, encoded in bits [22:16] (`warp << 21`).
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into(),
        format!("add.u32 %r_tmem_o, %r_tmem, {};", spec.block_kv),
        format!("add.u32 %r_tmem_o_row, %r_tmem_row, {};", spec.block_kv),
    ]);
    // Exact PTX ISA §9.7.16.4.2 TMEM lane -> local Q row mapping (Layout D/A `128` vs Layout F `64`).
    emit_tcgen05_local_row_map(
        &mut body,
        local_q,
        "%r_tid",
        "%r_warp",
        "%r_local_q",
        "%p_active_warp",
        "%r_lane",
    );
    body.extend([
        // Load CTA's local Q slice `[local_q, head_dim]` once via TMA.
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
        format!("@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + 0], {raw_q_bytes};"),
    ]);
    emit_tma_3d_atoms(
        &mut body,
        spec,
        "%r_q_addr",
        "%rd_tmap_q",
        "%r_q_cta_base",
        "%r_bid_bh",
        "%r_smem32 + 0",
        local_q,
    );
    body.extend([
        "mov.u32 %r_phase, 0;".into(),
        "mov.u32 %r_mma_phase, 0;".into(),
        "L_WAIT_Q:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + 0], 0;".into(),
        "@!%p_done bra L_WAIT_Q;".into(),
        "add.u32 %r_q_tok, %r_q_cta_base, %r_local_q;".into(),
        "mov.f32 %f_m, 0fFF800000;".into(),
        "mov.f32 %f_l, 0f00000000;".into(),
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_first_kv, %r_tid, %r_tid;".into(),
    ]);
    if cta_group == 2 {
        body.extend([
            "and.pred %p_issue, %p_w0, %p_leader;".into(),
            "and.b32 %r_pair_base, %r_ctarank, 0xfffffffe;".into(),
            "mov.u32 %r_peer, 3;".into(),
            "shl.b32 %r_peer, %r_peer, %r_pair_base;".into(),
            "cvt.u16.u32 %rh_mcast, %r_peer;".into(),
        ]);
    } else {
        body.push("mov.pred %p_issue, %p_w0;".into());
    }
    body.extend([
        "mov.u32 %r_stage, 0;".into(),
    ]);
    emit_kv_loop_bounds(&mut body, spec);
    body.extend([
        "L_KV_LOOP:".into(),
        "setp.ge.u32 %p_kv_end, %r_kv, %r_kv_end;".into(),
        "@%p_kv_end bra L_KV_DRAIN;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        format!("add.u32 %r_v_addr, %r_k_addr, {k_tile_bytes};"),
        "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
        "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
        "add.u32 %r_k_kv_row, %r_kv, %r_k_cta_off;".into(),
        format!(
            "@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], {kv_tx_bytes};"
        ),
    ]);
    emit_tma_3d_atoms(
        &mut body,
        spec,
        "%r_k_addr",
        "%rd_tmap_k",
        "%r_k_kv_row",
        "%r_bid_kv",
        "%r_kv_bar",
        local_kv,
    );
    emit_tma_3d_atoms_offset(
        &mut body,
        spec.dtype,
        v_swz,
        local_d,
        pv_k,
        "%r_v_addr",
        "%rd_tmap_v",
        (cta_group == 2).then_some("%r_v_col_base"),
        "%r_v_col_cur",
        "%r_kv",
        "%r_bid_kv",
        "%r_kv_bar",
    );
    body.extend([
        "L_WAIT_KV:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_kv_bar], %r_phase;".into(),
        "@!%p_done bra L_WAIT_KV;".into(),
    ]);
    if pv_k > spec.block_kv {
        // Explicitly zero-fill padded tail rows `block_kv..pv_k` of every `V` TMA atom in SMEM so
        // PV `tcgen05.mma` never reads past the `block_kv` rows loaded by TMA.
        let v_row_bytes = spec.dtype.checked_tile_bytes(local_d).unwrap_or(0);
        let num_v_atoms = v_row_bytes.checked_div(v_atom_bytes).unwrap_or(1);
        let pad_rows = pv_k - spec.block_kv;
        let pad_words = (pad_rows * v_atom_bytes) / 4;
        body.push("mov.u32 %r_swz, 0;".into());
        for atom in 0..num_v_atoms {
            let tail_off = atom * pv_k * v_atom_bytes + spec.block_kv * v_atom_bytes;
            let mut w = 0u32;
            while w < pad_words {
                let byte_off = tail_off + w * 4;
                body.extend([
                    format!("setp.lt.u32 %p_in_q, %r_tid, {};", (pad_words - w).min(threads_per_block)),
                    "shl.b32 %r_p_off, %r_tid, 2;".into(),
                    format!("add.u32 %r_p_off, %r_p_off, {byte_off};"),
                    "add.u32 %r_p_off, %r_v_addr, %r_p_off;".into(),
                    "@%p_in_q st.shared.u32 [%r_p_off], %r_swz;".into(),
                ]);
                w += threads_per_block;
            }
        }
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }
    if cta_group == 2 {
        body.extend([
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push("// 1-CTA: local KV tile ready".into());
    }
    body.extend([
        format!("mov.u32 %r_idesc_qk, {idesc_qk};"),
    ]);
    for step in 0..qk_steps {
        let q_step_off = tma_atom_subtile_offset(local_q, d_atom_bytes, tc_k_bytes, step);
        let k_step_off = tma_atom_subtile_offset(local_kv, d_atom_bytes, tc_k_bytes, step);
        let acc_pred = if step == 0 { "%p_acc_zero" } else { "%p_acc_one" };
        body.extend([
            format!("add.u32 %r_step_a, %r_q_addr, {q_step_off};"),
            format!("add.u32 %r_step_b, %r_k_addr, {k_step_off};"),
            format!("mov.u64 %rd_desc_q, {q_desc_hi};"),
            format!("mov.u64 %rd_desc_k, {kv_desc_hi};"),
            "cvt.u64.u32 %rd_tmp, %r_step_a;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_desc_q, %rd_desc_q, %rd_tmp;".into(),
            "cvt.u64.u32 %rd_tmp, %r_step_b;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_desc_k, %rd_desc_k, %rd_tmp;".into(),
            format!(
                "@%p_issue tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem], %rd_desc_q, %rd_desc_k, %r_idesc_qk, {acc_pred};"
            ),
        ]);
    }
    body.extend([
        if cta_group == 2 {
            format!(
                "@%p_issue tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_smem32 + {qk_bar_off}], %rh_mcast;"
            )
        } else {
            format!(
                "@%p_issue tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.b64 [%r_smem32 + {qk_bar_off}];"
            )
        },
        "L_WAIT_QK:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {qk_bar_off}], %r_mma_phase;"),
        "@!%p_done bra L_WAIT_QK;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        // Full-tile per-row online softmax over ALL `block_kv` TMEM S columns; all 4 warps execute
        // `.sync.aligned` TMEM IO warp-convergently, predicating SMEM `P` writes on `%p_active_warp`.
        "mov.f32 %f_row_max, 0fFF800000;".into(),
    ]);
    // Pass 1: load each 8-column TMEM S chunk, scale/softcap/mask, reduce rowmax, write back to TMEM S.
    for chunk in 0..s_col_chunks {
        let col_base = chunk * 8;
        body.extend([
            format!("add.u32 %r_tmem_col, %r_tmem_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
        ]);
        for c in 0..8u32 {
            let col_idx = col_base + c;
            body.push(format!("mul.f32 %f_s{c}, %f_s{c}, %f_scale;"));
            if spec.softcap {
                body.push(format!("div.approx.f32 %f_tmp, %f_s{c}, %f_cap;"));
                body.push("tanh.approx.f32 %f_tmp, %f_tmp;".into());
                body.push(format!("mul.f32 %f_s{c}, %f_tmp, %f_cap;"));
            }
            body.push(format!("add.u32 %r_kv_tok, %r_kv, {col_idx};"));
            emit_score_mask_pred(&mut body, spec, "%r_q_tok", "%r_kv_tok");
            body.push(format!("selp.f32 %f_s{c}, %f_s{c}, 0fFF800000, %p_mask;"));
            body.push(format!("max.f32 %f_row_max, %f_row_max, %f_s{c};"));
        }
        body.extend([
            "tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tmem_col], {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7};".into(),
            "tcgen05.wait::st.sync.aligned;".into(),
        ]);
    }
    body.extend([
        "max.f32 %f_m_new, %f_m, %f_row_max;".into(),
        "setp.eq.f32 %p_all_masked, %f_m_new, 0fFF800000;".into(),
        "sub.f32 %f_alpha, %f_m, %f_m_new;".into(),
        "selp.f32 %f_alpha, 0f00000000, %f_alpha, %p_all_masked;".into(),
        "ex2.approx.f32 %f_alpha, %f_alpha;".into(),
        "mov.f32 %f_m, %f_m_new;".into(),
        // Rescale ALL TMEM O accumulator columns (`0..head_dim`) on this warp's TMEM row.
        "@%p_first_kv bra L_BW_SKIP_O_RESCALE;".into(),
    ]);
    for chunk in 0..o_col_chunks {
        let col_off = chunk * 8;
        body.extend([
            format!("add.u32 %r_tmem_col, %r_tmem_o_row, {col_off};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
        ]);
        for i in 0..8 {
            body.push(format!("mul.f32 %f_o{i}, %f_o{i}, %f_alpha;"));
        }
        body.extend([
            "tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tmem_col], {%f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7};".into(),
            "tcgen05.wait::st.sync.aligned;".into(),
        ]);
    }
    body.extend([
        "L_BW_SKIP_O_RESCALE:".into(),
        format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
        "mov.f32 %f_row_sum, 0f00000000;".into(),
    ]);
    // Pass 2: exp2(S - m), accumulate rowsum, and write full TMA-swizzled `P[local_q, block_kv]` to SMEM.
    for chunk in 0..s_col_chunks {
        let col_base = chunk * 8;
        let col_byte = chunk * chunk8_bytes;
        body.extend([
            format!("add.u32 %r_tmem_col, %r_tmem_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0, %f_s1, %f_s2, %f_s3, %f_s4, %f_s5, %f_s6, %f_s7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
        ]);
        for c in 0..8u32 {
            body.push(format!("sub.f32 %f_s{c}, %f_s{c}, %f_m;"));
            body.push(format!("selp.f32 %f_s{c}, 0fFF800000, %f_s{c}, %p_all_masked;"));
            body.push(format!("ex2.approx.f32 %f_s{c}, %f_s{c};"));
            body.push(format!("add.f32 %f_row_sum, %f_row_sum, %f_s{c};"));
        }
        match spec.dtype {
            MmaDType::Bf16 | MmaDType::F16 => {
                let pack_op = if spec.dtype == MmaDType::F16 {
                    "cvt.rn.f16x2.f32"
                } else {
                    "cvt.rn.bf16x2.f32"
                };
                emit_smem_ld_addr(
                    &mut body,
                    "%r_p_off",
                    "%r_p_addr",
                    "%r_local_q",
                    "0",
                    local_q,
                    p_row_bytes,
                    p_atom_bytes,
                    col_byte,
                    true,
                    p_swz,
                    "%r_swz",
                );
                body.extend([
                    format!("{pack_op} %r_p0, %f_s1, %f_s0;"),
                    format!("{pack_op} %r_p1, %f_s3, %f_s2;"),
                    format!("{pack_op} %r_p2, %f_s5, %f_s4;"),
                    format!("{pack_op} %r_p3, %f_s7, %f_s6;"),
                    "@%p_active_warp st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                ]);
            }
            MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
                let fp8_op = if spec.dtype == MmaDType::F8E4M3 {
                    "cvt.rn.satfinite.e4m3x2.f32"
                } else {
                    "cvt.rn.satfinite.e5m2x2.f32"
                };
                emit_smem_ld_addr(
                    &mut body,
                    "%r_p_off",
                    "%r_p_addr",
                    "%r_local_q",
                    "0",
                    local_q,
                    p_row_bytes,
                    p_atom_bytes,
                    col_byte,
                    true,
                    p_swz,
                    "%r_swz",
                );
                body.extend([
                    format!("{fp8_op} %h_p0, %f_s1, %f_s0;"),
                    format!("{fp8_op} %h_p1, %f_s3, %f_s2;"),
                    format!("{fp8_op} %h_p2, %f_s5, %f_s4;"),
                    format!("{fp8_op} %h_p3, %f_s7, %f_s6;"),
                    "@%p_active_warp st.shared.v4.b16 [%r_p_off], {%h_p0, %h_p1, %h_p2, %h_p3};".into(),
                ]);
            }
            MmaDType::Tf32 => {
                for half in 0..2u32 {
                    let s0 = half * 4;
                    emit_smem_ld_addr(
                        &mut body,
                        "%r_p_off",
                        "%r_p_addr",
                        "%r_local_q",
                        "0",
                        local_q,
                        p_row_bytes,
                        p_atom_bytes,
                        col_byte + half * 16,
                        true,
                        p_swz,
                        "%r_swz",
                    );
                    body.push(format!(
                        "@%p_active_warp st.shared.v4.f32 [%r_p_off], {{%f_s{}, %f_s{}, %f_s{}, %f_s{}}};",
                        s0,
                        s0 + 1,
                        s0 + 2,
                        s0 + 3
                    ));
                }
            }
            MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
        }
    }
    // Explicitly zero-fill padded PV tail columns `block_kv..pv_k` in SMEM `P` when `pv_k > block_kv`.
    for chunk in s_col_chunks..p_pad_chunks {
        let col_byte = chunk * chunk8_bytes;
        match spec.dtype {
            MmaDType::Bf16 | MmaDType::F16 => {
                emit_smem_ld_addr(
                    &mut body,
                    "%r_p_off",
                    "%r_p_addr",
                    "%r_local_q",
                    "0",
                    local_q,
                    p_row_bytes,
                    p_atom_bytes,
                    col_byte,
                    true,
                    p_swz,
                    "%r_swz",
                );
                body.extend([
                    "mov.b32 %r_p0, 0;".into(),
                    "@%p_active_warp st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p0, %r_p0, %r_p0};".into(),
                ]);
            }
            MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
                emit_smem_ld_addr(
                    &mut body,
                    "%r_p_off",
                    "%r_p_addr",
                    "%r_local_q",
                    "0",
                    local_q,
                    p_row_bytes,
                    p_atom_bytes,
                    col_byte,
                    true,
                    p_swz,
                    "%r_swz",
                );
                body.extend([
                    "mov.b16 %h_p0, 0;".into(),
                    "@%p_active_warp st.shared.v4.b16 [%r_p_off], {%h_p0, %h_p0, %h_p0, %h_p0};".into(),
                ]);
            }
            MmaDType::Tf32 => {
                body.push("mov.f32 %f_s0, 0f00000000;".into());
                for half in 0..2u32 {
                    emit_smem_ld_addr(
                        &mut body,
                        "%r_p_off",
                        "%r_p_addr",
                        "%r_local_q",
                        "0",
                        local_q,
                        p_row_bytes,
                        p_atom_bytes,
                        col_byte + half * 16,
                        true,
                        p_swz,
                        "%r_swz",
                    );
                    body.push("@%p_active_warp st.shared.v4.f32 [%r_p_off], {%f_s0, %f_s0, %f_s0, %f_s0};".into());
                }
            }
            MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
        }
    }
    body.extend([
        "fma.rn.f32 %f_l, %f_l, %f_alpha, %f_row_sum;".into(),
        "not.pred %p_pv_acc0, %p_first_kv;".into(),
        format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
    ]);
    if cta_group == 2 {
        body.extend([
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push("bar.sync 0;".into());
    }
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mov.u32 %r_idesc_pv, {idesc_pv};"),
    ]);
    let v_k_step_bytes = tc_k * v_atom_bytes;
    for step in 0..pv_steps {
        let p_step_off = tma_atom_subtile_offset(local_q, p_atom_bytes, tc_k_bytes, step);
        let v_step_off = step * v_k_step_bytes;
        let pv_acc_pred = if step == 0 { "%p_pv_acc0" } else { "%p_acc_one" };
        body.extend([
            format!("add.u32 %r_step_a, %r_p_addr, {p_step_off};"),
            format!("add.u32 %r_step_b, %r_v_addr, {v_step_off};"),
            format!("mov.u64 %rd_desc_p, {p_desc_hi};"),
            format!("mov.u64 %rd_desc_v, {v_desc_hi};"),
            "cvt.u64.u32 %rd_tmp, %r_step_a;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_desc_p, %rd_desc_p, %rd_tmp;".into(),
            "cvt.u64.u32 %rd_tmp, %r_step_b;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_desc_v, %rd_desc_v, %rd_tmp;".into(),
            format!(
                "@%p_issue tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_o], %rd_desc_p, %rd_desc_v, %r_idesc_pv, {pv_acc_pred};"
            ),
        ]);
    }
    body.push("setp.lt.u32 %p_first_kv, %r_tid, 0;".into());
    body.extend([
        if cta_group == 2 {
            format!(
                "@%p_issue tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_smem32 + {pv_bar_off}], %rh_mcast;"
            )
        } else {
            format!(
                "@%p_issue tcgen05.commit.{cta_mod}.mbarrier::arrive::one.shared::cluster.b64 [%r_smem32 + {pv_bar_off}];"
            )
        },
        "L_WAIT_PV:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {pv_bar_off}], %r_mma_phase;"),
        "@!%p_done bra L_WAIT_PV;".into(),
        "xor.b32 %r_mma_phase, %r_mma_phase, 1;".into(),
        format!("add.u32 %r_kv, %r_kv, {};", spec.block_kv),
    ]);
    emit_ring_advance(&mut body, spec.stages, "BW");
    if cta_group == 2 {
        body.extend([
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push("bar.sync 0;".into());
    }
    body.extend([
        "bra L_KV_LOOP;".into(),
        "L_KV_DRAIN:".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        // All 4 warps run `tcgen05.ld` warp-convergently; global O/LSE stores require `%p_active_warp & (%r_q_tok < %r_seq_q)`.
        "setp.eq.f32 %p_zero_l, %f_l, 0f00000000;".into(),
        "selp.f32 %f_l_safe, 0f3f800000, %f_l, %p_zero_l;".into(),
        "rcp.approx.f32 %f_inv_l, %f_l_safe;".into(),
        "mov.pred %p_lse_w, %p_active_warp;".into(),
    ]);
    emit_lse_store_regs(&mut body, "%r_q_tok", "%f_m", "%f_l", "L_BW_SKIP_LSE");
    body.extend([
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "and.pred %p_in_q, %p_in_q, %p_active_warp;".into(),
        "ld.param.u64 %rd_out, [ptr_o];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "mul.wide.u32 %rd_off, %r_bid_bh, %r_seq_q;".into(),
        "cvt.u64.u32 %rd_tmp, %r_q_tok;".into(),
        "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_off, %rd_off, {};", spec.head_dim * 4),
        "add.u64 %rd_out, %rd_out, %rd_off;".into(),
    ]);
    for c in 0..8u32 {
        body.push(format!("mov.f32 %f_o{c}, 0f00000000;"));
    }
    for chunk in 0..o_col_chunks {
        let col_base = chunk * 8;
        body.extend([
            format!("@%p_first_kv bra L_BW_STORE_O_{chunk};"),
            format!("add.u32 %r_tmem_col, %r_tmem_o_row, {col_base};"),
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7}, [%r_tmem_col];".into(),
            "tcgen05.wait::ld.sync.aligned;".into(),
            format!("L_BW_STORE_O_{chunk}:"),
        ]);
        for c in 0..8u32 {
            let byte_off = (col_base + c) * 4;
            body.push(format!("mul.f32 %f_o{c}, %f_o{c}, %f_inv_l;"));
            body.push(format!("@%p_in_q st.global.f32 [%rd_out + {byte_off}], %f_o{c};"));
        }
    }
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
    ]);
    if cta_group == 2 {
        body.extend([
            "barrier.cluster.arrive.release.aligned;".into(),
            "barrier.cluster.wait.acquire.aligned;".into(),
        ]);
    } else {
        body.push("bar.sync 0;".into());
    }
    body.extend([
        "@!%p_alloc bra L_ATTN_EXIT;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem, {tmem_columns};"),
        "L_ATTN_EXIT:".into(),
    ]);
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reqnctapercluster = if spec.cluster_ctas > 1 {
        Some([spec.cluster_ctas, 1, 1])
    } else {
        None
    };

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_alloc",
                    "%p_active_warp",
                    "%p_done",
                    "%p_kv_end",
                    "%p_acc_zero",
                    "%p_acc_one",
                    "%p_mask",
                    "%p_m2",
                    "%p_all_masked",
                    "%p_wrap",
                    "%p_zero_l",
                    "%p_lse_w",
                    "%p_in_q",
                    "%p_leader",
                    "%p_issue",
                    "%p_first_kv",
                    "%p_pv_acc0",
                ],
            ),
            PtxRegDecl::named(PtxType::U16, &["%rh_mcast"]),
            PtxRegDecl::named(PtxType::B16, &["%h_p0", "%h_p1", "%h_p2", "%h_p3"]),
            PtxRegDecl::named(
                PtxType::B32,
                &[
                    "%r_p0",
                    "%r_p1",
                    "%r_p2",
                    "%r_p3",
                    "%r_tmem",
                    "%r_tmem_o",
                    "%r_idesc_qk",
                    "%r_idesc_pv",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_warp",
                    "%r_lane",
                    "%r_local_q",
                    "%r_bid_q",
                    "%r_bid_bh",
                    "%r_bid_kv",
                    "%r_q_row_base",
                    "%r_q_cta_base",
                    "%r_k_cta_off",
                    "%r_k_kv_row",
                    "%r_v_col_base",
                    "%r_v_col_cur",
                    "%r_q_last",
                    "%r_win_hi",
                    "%r_q_tok",
                    "%r_kv_tok",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_kv_end",
                    "%r_smem32",
                    "%r_tmem_row",
                    "%r_tmem_o_row",
                    "%r_tmem_col",
                    "%r_q_addr",
                    "%r_phase",
                    "%r_mma_phase",
                    "%r_kv",
                    "%r_stage",
                    "%r_kv_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_p_addr",
                    "%r_p_off",
                    "%r_swz",
                    "%r_ctarank",
                    "%r_pair_base",
                    "%r_peer",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B64,
                &["%rd_desc_q", "%rd_desc_k", "%rd_desc_p", "%rd_desc_v"],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_tmp",
                    "%rd_lse",
                    "%rd_out",
                    "%rd_off",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_o", 8),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_cap",
                    "%f_m",
                    "%f_l",
                    "%f_l_safe",
                    "%f_tmp",
                    "%f_row_max",
                    "%f_row_sum",
                    "%f_m_new",
                    "%f_alpha",
                    "%f_inv_l",
                    "%f_log_l",
                    "%f_lse",
                ],
            ),
        ],
        body,
    }
}

/// Hopper (`sm_90a`): warp-specialized `setmaxnreg` + TMA Q/K/V ring + `wgmma.mma_async` QK
/// (SS K-major) -> full-tile 2-row online softmax -> register-resident RS-mode `PV` WGMMA
/// (MN-major `V` with `imm-trans-b = 1`, zero SMEM `P` staging).
fn build_hopper_wgmma_attn_kernel(spec: &AttentionCodegenSpec, threads_per_block: u32) -> PtxKernel {
    let raw_q_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_dim)
        .unwrap_or(0);
    let q_bytes = align_up(raw_q_bytes, 1024);
    let kv_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_dim)
        .unwrap_or(0);
    let kv_stage_stride = align_up(2 * kv_tile_bytes, 1024);
    let q_off = align_up(8 + spec.stages * 16, 1024);
    let kv_base = q_off + q_bytes;
    let (lbo, sbo) = swizzle_lbo_sbo(spec.swizzle);
    let desc_base = encode_smem_matrix_desc(0, lbo, sbo, 0, spec.swizzle);
    // `V` is loaded `[block_kv, head_dim]` (MN-major: `N = head_dim` contiguous, `K = block_kv`
    // strided), so `PV` WGMMA uses `imm-trans-b = 1` with MN-major LBO/SBO spanning multi-atom `N`.
    let (v_lbo, v_sbo) = swizzle_mn_major_lbo_sbo(spec.swizzle, spec.block_kv);
    let desc_v_base = encode_smem_matrix_desc(0, v_lbo, v_sbo, 0, spec.swizzle);
    let dtype_ptx = spec.dtype.ptx_elem();
    let wk = spec.dtype.wgmma_k();
    let qk_steps = (spec.head_dim / wk).max(1);
    let pv_steps = (spec.block_kv / wk).max(1);
    let wgmma_n = spec.block_kv;
    let o_n = spec.head_dim;
    let s_groups = (wgmma_n / 8).max(2);
    let s_regs = s_groups * 4;
    let o_regs = (o_n / 2).max(4);
    let o_groups = o_regs / 4;
    let p_regs = pv_steps * 4;
    let wgmma_tail_zero = "0, 1, 1, 0, 0;";
    let wgmma_tail_acc = "1, 1, 1, 0, 0;";
    let s_reg_list = (0..s_regs)
        .map(|i| format!("%f_s{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let o_reg_list = (0..o_regs)
        .map(|i| format!("%f_o{i}"))
        .collect::<Vec<_>>()
        .join(", ");

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bid_q, %ctaid.x;".into(),
        "mov.u32 %r_bid_bh, %ctaid.y;".into(),
        format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_wg, %r_tid, 7;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        "mov.u64 %rd_tmap_q, tmap_q;".into(),
        "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
    ]);
    emit_gqa_kv_head(&mut body, spec.gqa_ratio);
    if spec.softcap {
        // Fold `log2(e)` into `%f_cap` once in the prologue so `(s * log2e) / (cap * log2e) == s / cap`
        // and `tanh(s / cap) * (cap * log2e)` directly feeds `ex2.approx.f32` with zero inner-loop tax.
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + 0], 1;".into(),
    ]);
    let empty_bar_base = 8 + spec.stages * 8;
    for s in 0..spec.stages {
        let full_off = 8 + s * 8;
        let empty_off = empty_bar_base + s * 8;
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {full_off}], 1;"
        ));
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {empty_off}], 128;"
        ));
    }
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets((threads_per_block / 128).max(2), 1);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
    ]);
    emit_kv_loop_bounds(&mut body, spec);
    body.extend([
        "setp.eq.u32 %p_prod, %r_wg, 0;".into(),
        "@!%p_prod bra L_H_CONSUMER;".into(),
        // Producer warpgroup (`wg == 0`): shed registers (`setmaxnreg.dec`), immediately retire all
        // non-issuer threads (`tid != 0`) so delayed producer warps can never stall on a recycled
        // `empty_bar` parity, then let thread 0 issue TMA Q once and drive the `stages`-deep KV ring.
        // Exits cleanly via `L_H_PROD_EXIT: ret;` with zero control-flow rejoin into consumer.
        format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"),
        "@!%p_w0 bra L_H_PROD_EXIT;".into(),
        format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + 0], {raw_q_bytes};"
        ),
    ]);
    emit_tma_3d_atoms(
        &mut body,
        spec,
        "%r_q_addr",
        "%rd_tmap_q",
        "%r_q_row_base",
        "%r_bid_bh",
        "%r_smem32 + 0",
        spec.block_q,
    );
    body.extend([
        "mov.u32 %r_iter, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_phase, 0;".into(),
        "L_H_PROD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kv, %r_kv_end;".into(),
        "@%p_done bra L_H_PROD_EXIT;".into(),
        "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_empty_bar, %r_kv_bar, {empty_bar_base};"),
        "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
        format!("setp.lt.u32 %p_prefill, %r_iter, {};", spec.stages),
        "@%p_prefill bra L_H_PROD_ISSUE;".into(),
        "L_H_SPIN_EMPTY:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_empty_bar], %r_phase;".into(),
        "@!%p_arr bra L_H_SPIN_EMPTY;".into(),
        "L_H_PROD_ISSUE:".into(),
        format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        format!("add.u32 %r_v_addr, %r_k_addr, {kv_tile_bytes};"),
        format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], {};",
            2 * kv_tile_bytes
        ),
    ]);
    emit_tma_3d_atoms(
        &mut body,
        spec,
        "%r_k_addr",
        "%rd_tmap_k",
        "%r_kv",
        "%r_bid_kv",
        "%r_kv_bar",
        spec.block_kv,
    );
    emit_tma_3d_atoms(
        &mut body,
        spec,
        "%r_v_addr",
        "%rd_tmap_v",
        "%r_kv",
        "%r_bid_kv",
        "%r_kv_bar",
        spec.block_kv,
    );
    body.push("L_H_PROD_NEXT:".into());
    if spec.stages == 1 {
        body.extend([
            "setp.ge.u32 %p_not_pre, %r_iter, 1;".into(),
            "@%p_not_pre xor.b32 %r_phase, %r_phase, 1;".into(),
        ]);
    } else {
        body.extend([
            "add.u32 %r_stage, %r_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
            "@%p_wrap mov.u32 %r_stage, 0;".into(),
            format!("setp.ge.u32 %p_not_pre, %r_iter, {};", spec.stages),
            "and.pred %p_flip, %p_wrap, %p_not_pre;".into(),
            "@%p_flip xor.b32 %r_phase, %r_phase, 1;".into(),
        ]);
    }
    body.extend([
        "add.u32 %r_iter, %r_iter, 1;".into(),
        format!("add.u32 %r_kv, %r_kv, {};", spec.block_kv),
        "bra L_H_PROD_LOOP;".into(),
        "L_H_PROD_EXIT:".into(),
        "ret;".into(),
        // Consumer warpgroup (`wg == 1`): claim derived launch-pool registers (`setmaxnreg.inc`),
        // wait on Q TMA once, then pipeline WGMMA `QK^T` -> online softmax -> RS `PV` across stages.
        "L_H_CONSUMER:".into(),
        format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"),
        "L_H_WAIT_Q:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_smem32 + 0], 0;".into(),
        "@!%p_arr bra L_H_WAIT_Q;".into(),
        "mov.f32 %f_m0, 0fFF800000;".into(),
        "mov.f32 %f_l0, 0f00000000;".into(),
        "mov.f32 %f_m1, 0fFF800000;".into(),
        "mov.f32 %f_l1, 0f00000000;".into(),
    ]);
    for i in 0..o_regs {
        body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
    }
    // Consumer warpgroup row coordinates: wgmma Table-139 (`warp = (tid - 128) >> 5`, `group = lane >> 2`),
    // holding TWO independent Q rows per thread (`%r_q_tok` and `%r_q_tok1 = %r_q_tok + 8`).
    body.extend([
        "and.b32 %r_cons_tid, %r_tid, 127;".into(),
        "shr.u32 %r_cons_warp, %r_cons_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_q, %r_cons_warp, 16, %r_group;".into(),
        "add.u32 %r_q_tok, %r_q_row_base, %r_local_q;".into(),
        "add.u32 %r_q_tok1, %r_q_tok, 8;".into(),
        "mov.u32 %r_phase, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "L_H_KV_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kv, %r_kv_end;".into(),
        "@%p_done bra L_H_EXIT;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        format!("add.u32 %r_v_addr, %r_k_addr, {kv_tile_bytes};"),
        "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_empty_bar, %r_kv_bar, {empty_bar_base};"),
        "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
        "L_H_WAIT:".into(),
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_kv_bar], %r_phase;".into(),
        "@!%p_arr bra L_H_WAIT;".into(),
        "wgmma.fence.sync.aligned;".into(),
    ]);
    let d_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_dim);
    let wk_bytes = spec.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let v_wk_bytes = wk * d_atom_bytes;
    for step in 0..qk_steps {
        let q_step_off = tma_atom_subtile_offset(spec.block_q, d_atom_bytes, wk_bytes, step);
        let k_step_off = tma_atom_subtile_offset(spec.block_kv, d_atom_bytes, wk_bytes, step);
        let tail = if step == 0 { wgmma_tail_zero } else { wgmma_tail_acc };
        body.extend([
            format!("add.u32 %r_step_a, %r_q_addr, {q_step_off};"),
            format!("add.u32 %r_step_b, %r_k_addr, {k_step_off};"),
            format!("mov.u64 %rd_dq, {desc_base};"),
            "cvt.u64.u32 %rd_tmp, %r_step_a;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_dq, %rd_dq, %rd_tmp;".into(),
            format!("mov.u64 %rd_dk, {desc_base};"),
            "cvt.u64.u32 %rd_tmp, %r_step_b;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_dk, %rd_dk, %rd_tmp;".into(),
            format!(
                "wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wk}.f32.{dtype_ptx}.{dtype_ptx} {{{s_reg_list}}}, %rd_dq, %rd_dk, {tail}"
            ),
        ]);
    }
    body.extend([
        "wgmma.commit_group.sync.aligned;".into(),
        "wgmma.wait_group.sync.aligned 0;".into(),
    ]);
    emit_two_row_online_softmax_and_pack_p(&mut body, spec, s_groups, o_groups, pv_steps);
    // Register-resident RS-mode `PV` WGMMA with MN-major `V` (`imm-trans-b = 1`).
    body.push("wgmma.fence.sync.aligned;".into());
    for step in 0..pv_steps {
        let p_base = step * 4;
        let v_step_off = step * v_wk_bytes;
        body.extend([
            format!("add.u32 %r_step_b, %r_v_addr, {v_step_off};"),
            format!("mov.u64 %rd_dk, {desc_v_base};"),
            "cvt.u64.u32 %rd_tmp, %r_step_b;".into(),
            "shr.u64 %rd_tmp, %rd_tmp, 4;".into(),
            "or.b64 %rd_dk, %rd_dk, %rd_tmp;".into(),
            format!(
                "wgmma.mma_async.sync.aligned.m64n{o_n}k{wk}.f32.{dtype_ptx}.{dtype_ptx} {{{o_reg_list}}}, {{%r_p{}, %r_p{}, %r_p{}, %r_p{}}}, %rd_dk, 1, 1, 1, 1;",
                p_base,
                p_base + 1,
                p_base + 2,
                p_base + 3,
            ),
        ]);
    }
    body.extend([
        "wgmma.commit_group.sync.aligned;".into(),
        "wgmma.wait_group.sync.aligned 0;".into(),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into(),
        format!("add.u32 %r_kv, %r_kv, {};", spec.block_kv),
    ]);
    emit_ring_advance(&mut body, spec.stages, "H");
    body.extend([
        "bra L_H_KV_LOOP;".into(),
        "L_H_EXIT:".into(),
    ]);
    emit_two_row_o_epilogue(&mut body, spec, o_groups, "L_H");
    body.push("L_H_DONE:".into());
    if spec.uses_pdl {
        body.push("bar.sync 1, 128;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_prod",
                    "%p_done",
                    "%p_arr",
                    "%p_prefill",
                    "%p_not_pre",
                    "%p_flip",
                    "%p_mask",
                    "%p_m2",
                    "%p_all_masked0",
                    "%p_all_masked1",
                    "%p_wrap",
                    "%p_zero_l",
                    "%p_lse_w",
                    "%p_in_q",
                ],
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", p_regs),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_bid_q",
                    "%r_bid_bh",
                    "%r_bid_kv",
                    "%r_q_row_base",
                    "%r_q_last",
                    "%r_win_hi",
                    "%r_cons_tid",
                    "%r_cons_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_local_q",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_wg",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_kv_end",
                    "%r_smem32",
                    "%r_q_addr",
                    "%r_kv",
                    "%r_iter",
                    "%r_phase",
                    "%r_stage",
                    "%r_kv_bar",
                    "%r_empty_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_step_a",
                    "%r_step_b",
                    "%r_col_base",
                    "%r_row_cur",
                    "%r_col_cur",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_dq",
                    "%rd_dk",
                    "%rd_tmp",
                    "%rd_lse",
                    "%rd_out",
                    "%rd_bh_off",
                    "%rd_off",
                    "%rd_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_o", o_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_cap",
                    "%f_m0",
                    "%f_l0",
                    "%f_m1",
                    "%f_l1",
                    "%f_l_safe",
                    "%f_tmp",
                    "%f_row_max0",
                    "%f_row_max1",
                    "%f_row_sum0",
                    "%f_row_sum1",
                    "%f_shfl",
                    "%f_m0_new",
                    "%f_m1_new",
                    "%f_alpha0",
                    "%f_alpha1",
                    "%f_inv_l0",
                    "%f_inv_l1",
                    "%f_out",
                    "%f_log_l",
                    "%f_lse",
                ],
            ),
            PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        ],
        body,
    }
}

/// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) and Consumer Blackwell (`sm_120a`) full-tile register-resident
/// `mma.sync` FlashAttention-2 (zero SMEM `P` staging, shared 2-row online softmax + `O`/`LSE` epilogue).
fn build_mma_sync_attn_kernel(
    spec: &AttentionCodegenSpec,
    threads_per_block: u32,
    uses_tma: bool,
) -> PtxKernel {
    let mk = spec.dtype.mma_sync_k();
    let raw_q_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_q * spec.head_dim)
        .unwrap_or(0);
    let q_bytes = align_up(raw_q_bytes, 1024);
    let kv_tile_bytes = spec
        .dtype
        .checked_tile_bytes(spec.block_kv * spec.head_dim)
        .unwrap_or(0);
    let kv_stage_stride = align_up(2 * kv_tile_bytes, 1024);
    let q_off = align_up(8 + spec.stages * 16, 1024);
    let kv_base = q_off + q_bytes;
    let q_row_bytes = spec.dtype.checked_tile_bytes(spec.head_dim).unwrap_or(0);
    let qk_steps = (spec.head_dim / mk).max(1);
    let pv_steps = (spec.block_kv / mk).max(1);
    let s_groups = (spec.block_kv / 8).max(2);
    let s_regs = s_groups * 4;
    let o_n_tiles = (spec.head_dim / 8).max(1);
    let o_regs = o_n_tiles * 4;
    let p_regs = pv_steps * 4;

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bid_q, %ctaid.x;".into(),
        "mov.u32 %r_bid_bh, %ctaid.y;".into(),
        format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {};", spec.block_q),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_q, %r_warp, 16, %r_group;".into(),
        "add.u32 %r_q_tok, %r_q_row_base, %r_local_q;".into(),
        "add.u32 %r_q_tok1, %r_q_tok, 8;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
    ]);
    emit_gqa_kv_head(&mut body, spec.gqa_ratio);
    if spec.softcap {
        body.push("ld.param.f32 %f_cap, [softcap_val];".into());
        body.push("mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into());
    }
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {q_off};"),
        "mov.f32 %f_m0, 0fFF800000;".into(),
        "mov.f32 %f_l0, 0f00000000;".into(),
        "mov.f32 %f_m1, 0fFF800000;".into(),
        "mov.f32 %f_l1, 0f00000000;".into(),
    ]);
    for i in 0..o_regs {
        body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
    }
    if uses_tma {
        body.extend([
            "mov.u64 %rd_tmap_q, tmap_q;".into(),
            "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
            "mov.u64 %rd_tmap_k, tmap_k;".into(),
            "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
            "mov.u64 %rd_tmap_v, tmap_v;".into(),
            "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
            "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + 0], 1;".into(),
        ]);
        for s in 0..spec.stages {
            let off = 8 + s * 8;
            body.push(format!(
                "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], 1;"
            ));
        }
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            "bar.sync 0;".into(),
            format!("@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + 0], {raw_q_bytes};"),
        ]);
        emit_tma_3d_atoms(
            &mut body,
            spec,
            "%r_q_addr",
            "%rd_tmap_q",
            "%r_q_row_base",
            "%r_bid_bh",
            "%r_smem32 + 0",
            spec.block_q,
        );
        body.extend([
            "L_SM120_WAIT_Q:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_smem32 + 0], 0;".into(),
            "@!%p_arr bra L_SM120_WAIT_Q;".into(),
            "mov.u32 %r_phase, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
        ]);
    } else {
        // Ampere/Ada full-tile 16B-chunk `cp.async.cg` load of Q tile into SMEM[q_off].
        let q_chunks = raw_q_bytes / 16;
        body.extend([
            "ld.param.u64 %rd_q, [ptr_q];".into(),
            "cvta.to.global.u64 %rd_q, %rd_q;".into(),
            "ld.param.u64 %rd_k, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k, %rd_k;".into(),
            "ld.param.u64 %rd_v, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v, %rd_v;".into(),
            "mul.wide.u32 %rd_bh_off, %r_bid_bh, %r_seq_q;".into(),
            format!("mul.lo.u64 %rd_bh_off, %rd_bh_off, {q_row_bytes};"),
            "add.u64 %rd_q, %rd_q, %rd_bh_off;".into(),
            "mul.wide.u32 %rd_bh_off, %r_bid_kv, %r_seq_kv;".into(),
            format!("mul.lo.u64 %rd_bh_off, %rd_bh_off, {q_row_bytes};"),
            "add.u64 %rd_k, %rd_k, %rd_bh_off;".into(),
            "add.u64 %rd_v, %rd_v, %rd_bh_off;".into(),
            "mov.u32 %r_cp, %r_tid;".into(),
            "L_CP_Q:".into(),
            format!("setp.ge.u32 %p_cp_done, %r_cp, {q_chunks};"),
            "@%p_cp_done bra L_CP_Q_DONE;".into(),
            "shl.b32 %r_cp_bytes, %r_cp, 4;".into(),
            format!("div.u32 %r_cp_row, %r_cp_bytes, {q_row_bytes};"),
            format!("rem.u32 %r_cp_col, %r_cp_bytes, {q_row_bytes};"),
            "add.u32 %r_g_row, %r_q_row_base, %r_cp_row;".into(),
            "setp.lt.u32 %p_cp_in, %r_g_row, %r_seq_q;".into(),
            "selp.u32 %r_g_row, %r_g_row, 0, %p_cp_in;".into(),
            "selp.u32 %r_src_size, 16, 0, %p_cp_in;".into(),
            format!("mul.wide.u32 %rd_off, %r_g_row, {q_row_bytes};"),
            "cvt.u64.u32 %rd_tmp, %r_cp_col;".into(),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
            "add.u64 %rd_ptr, %rd_q, %rd_off;".into(),
            "add.u32 %r_dst, %r_q_addr, %r_cp_bytes;".into(),
            "cp.async.cg.shared.global [%r_dst], [%rd_ptr], 16, %r_src_size;".into(),
            format!("add.u32 %r_cp, %r_cp, {threads_per_block};"),
            "bra L_CP_Q;".into(),
            "L_CP_Q_DONE:".into(),
            "cp.async.commit_group;".into(),
            "cp.async.wait_group 0;".into(),
            "bar.sync 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
        ]);
    }

    emit_kv_loop_bounds(&mut body, spec);
    body.extend([
        "L_MMA_KV_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kv, %r_kv_end;".into(),
        "@%p_done bra L_MMA_EXIT;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_stage, {kv_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {kv_base};"),
        format!("add.u32 %r_v_addr, %r_k_addr, {kv_tile_bytes};"),
    ]);
    if uses_tma {
        body.extend([
            "mad.lo.u32 %r_kv_bar, %r_stage, 8, %r_smem32;".into(),
            "add.u32 %r_kv_bar, %r_kv_bar, 8;".into(),
            format!(
                "@%p_w0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_kv_bar], {};",
                2 * kv_tile_bytes
            ),
        ]);
        emit_tma_3d_atoms(
            &mut body,
            spec,
            "%r_k_addr",
            "%rd_tmap_k",
            "%r_kv",
            "%r_bid_kv",
            "%r_kv_bar",
            spec.block_kv,
        );
        emit_tma_3d_atoms(
            &mut body,
            spec,
            "%r_v_addr",
            "%rd_tmap_v",
            "%r_kv",
            "%r_bid_kv",
            "%r_kv_bar",
            spec.block_kv,
        );
        body.extend([
            "L_SM120_WAIT:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_arr, [%r_kv_bar], %r_phase;".into(),
            "@!%p_arr bra L_SM120_WAIT;".into(),
        ]);
    } else {
        let kv_chunks = kv_tile_bytes / 16;
        body.extend([
            "mov.u32 %r_cp, %r_tid;".into(),
            "L_CP_KV:".into(),
            format!("setp.ge.u32 %p_cp_done, %r_cp, {kv_chunks};"),
            "@%p_cp_done bra L_CP_KV_DONE;".into(),
            "shl.b32 %r_cp_bytes, %r_cp, 4;".into(),
            format!("div.u32 %r_cp_row, %r_cp_bytes, {q_row_bytes};"),
            format!("rem.u32 %r_cp_col, %r_cp_bytes, {q_row_bytes};"),
            "add.u32 %r_g_row, %r_kv, %r_cp_row;".into(),
            "setp.lt.u32 %p_cp_in, %r_g_row, %r_seq_kv;".into(),
            "selp.u32 %r_g_row, %r_g_row, 0, %p_cp_in;".into(),
            "selp.u32 %r_src_size, 16, 0, %p_cp_in;".into(),
            format!("mul.wide.u32 %rd_off, %r_g_row, {q_row_bytes};"),
            "cvt.u64.u32 %rd_tmp, %r_cp_col;".into(),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
            "add.u64 %rd_ptr, %rd_k, %rd_off;".into(),
            "add.u32 %r_dst, %r_k_addr, %r_cp_bytes;".into(),
            "cp.async.cg.shared.global [%r_dst], [%rd_ptr], 16, %r_src_size;".into(),
            "add.u64 %rd_ptr, %rd_v, %rd_off;".into(),
            "add.u32 %r_dst, %r_v_addr, %r_cp_bytes;".into(),
            "cp.async.cg.shared.global [%r_dst], [%rd_ptr], 16, %r_src_size;".into(),
            format!("add.u32 %r_cp, %r_cp, {threads_per_block};"),
            "bra L_CP_KV;".into(),
            "L_CP_KV_DONE:".into(),
            "cp.async.commit_group;".into(),
            "cp.async.wait_group 0;".into(),
            "bar.sync 0;".into(),
        ]);
    }
    let mma_op = |a_regs: &str, d0: &str, d1: &str, d2: &str, d3: &str, c0: &str, c1: &str, c2: &str, c3: &str| {
        spec.dtype.mma_sync_instruction(
            &format!("{{{d0}, {d1}, {d2}, {d3}}}"),
            a_regs,
            "{%r_b0, %r_b1}",
            &format!("{{{c0}, {c1}, {c2}, {c3}}}"),
            "%r_sfa",
            "%r_sfb",
        )
    };
    body.extend([
        // Bit-exact `ldmatrix` lane offsets:
        // - `Q` (`m8n8.x4`): row = `warp*16 + (lane & 15)`, col_bytes = `(lane & 16)`
        // - `K` (`m8n8.x2`): row = `n_tile*8 + (lane & 7)`, col_bytes = `(lane & 8) << 1`
        // - `V` (`m8n8.x2.trans`): row = `step*16 + (lane & 15)` (`%r_lm_arow`), col_bytes = `n_tile * 16`
        "and.b32 %r_lm_arow, %r_lane, 15;".into(),
        "and.b32 %r_lm_acol, %r_lane, 16;".into(),
        "and.b32 %r_lm_brow, %r_lane, 7;".into(),
        "and.b32 %r_lm_bcol, %r_lane, 8;".into(),
        "shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into(),
        "mad.lo.u32 %r_q_warp_row, %r_warp, 16, %r_lm_arow;".into(),
    ]);
    for i in 0..s_regs {
        body.push(format!("mov.f32 %f_s{i}, 0f00000000;"));
    }
    // Full-tile `QK^T` across ALL `qk_steps = head_dim / 16` and ALL `s_groups = block_kv / 8` N-tiles.
    let mk_bytes = spec.dtype.checked_tile_bytes(mk).unwrap_or(32);
    let n8_bytes = spec.dtype.checked_tile_bytes(8).unwrap_or(16);
    let d_atom_bytes = tma_atom_bytes(spec.dtype, spec.swizzle, spec.head_dim);
    for step in 0..qk_steps {
        let k_byte = step * mk_bytes;
        emit_smem_ld_addr(
            &mut body,
            "%r_ld_a",
            "%r_q_addr",
            "%r_q_warp_row",
            "%r_lm_acol",
            spec.block_q,
            q_row_bytes,
            d_atom_bytes,
            k_byte,
            uses_tma,
            spec.swizzle,
            "%r_swz",
        );
        body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld_a];".into());
        for g in 0..s_groups {
            let k_row_off = g * 8;
            let s0 = format!("%f_s{}", g * 4);
            let s1 = format!("%f_s{}", g * 4 + 1);
            let s2 = format!("%f_s{}", g * 4 + 2);
            let s3 = format!("%f_s{}", g * 4 + 3);
            if k_row_off == 0 {
                body.push("mov.u32 %r_k_row, %r_lm_brow;".into());
            } else {
                body.push(format!("add.u32 %r_k_row, %r_lm_brow, {k_row_off};"));
            }
            emit_smem_ld_addr(
                &mut body,
                "%r_ld_b",
                "%r_k_addr",
                "%r_k_row",
                "%r_lm_bcol",
                spec.block_kv,
                q_row_bytes,
                d_atom_bytes,
                k_byte,
                uses_tma,
                spec.swizzle,
                "%r_swz",
            );
            body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_b0, %r_b1}, [%r_ld_b];".into());
            body.push(mma_op(
                "{%r_a0, %r_a1, %r_a2, %r_a3}",
                &s0,
                &s1,
                &s2,
                &s3,
                &s0,
                &s1,
                &s2,
                &s3,
            ));
        }
    }
    // Shared full-tile 2-row online softmax packing `P` directly into `%r_p[0..p_regs]` (zero SMEM P!).
    emit_two_row_online_softmax_and_pack_p(&mut body, spec, s_groups, o_n_tiles, pv_steps);
    // Register-resident `P @ V` across `pv_steps = block_kv / 16` and `o_n_tiles = head_dim / 8`.
    for step in 0..pv_steps {
        let p_base = step * 4;
        let p_regs_arg = format!(
            "{{%r_p{}, %r_p{}, %r_p{}, %r_p{}}}",
            p_base,
            p_base + 1,
            p_base + 2,
            p_base + 3
        );
        let v_row_base = step * mk;
        if v_row_base == 0 {
            body.push("mov.u32 %r_v_row, %r_lm_arow;".into());
        } else {
            body.push(format!("add.u32 %r_v_row, %r_lm_arow, {v_row_base};"));
        }
        for n_tile in 0..o_n_tiles {
            let n_col_byte = n_tile * n8_bytes;
            let d0 = format!("%f_o{}", n_tile * 4);
            let d1 = format!("%f_o{}", n_tile * 4 + 1);
            let d2 = format!("%f_o{}", n_tile * 4 + 2);
            let d3 = format!("%f_o{}", n_tile * 4 + 3);
            emit_smem_ld_addr(
                &mut body,
                "%r_ld_b",
                "%r_v_addr",
                "%r_v_row",
                "0",
                spec.block_kv,
                q_row_bytes,
                d_atom_bytes,
                n_col_byte,
                uses_tma,
                spec.swizzle,
                "%r_swz",
            );
            body.extend([
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r_b0, %r_b1}, [%r_ld_b];".into(),
                mma_op(&p_regs_arg, &d0, &d1, &d2, &d3, &d0, &d1, &d2, &d3),
            ]);
        }
    }
    body.push("bar.sync 0;".into());
    if uses_tma {
        emit_ring_advance(&mut body, spec.stages, "SM120");
    } else if spec.stages > 1 {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    }
    body.extend([
        format!("add.u32 %r_kv, %r_kv, {};", spec.block_kv),
        "bra L_MMA_KV_LOOP;".into(),
        "L_MMA_EXIT:".into(),
    ]);
    emit_two_row_o_epilogue(&mut body, spec, o_n_tiles, "L_MMA");
    body.push("bar.sync 0;".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, uses_tma),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (spec.cluster_ctas > 1).then_some([spec.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_done",
                    "%p_arr",
                    "%p_mask",
                    "%p_m2",
                    "%p_all_masked0",
                    "%p_all_masked1",
                    "%p_wrap",
                    "%p_cp_done",
                    "%p_cp_in",
                    "%p_zero_l",
                    "%p_lse_w",
                    "%p_in_q",
                ],
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", p_regs),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_lane",
                    "%r_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_bid_q",
                    "%r_bid_bh",
                    "%r_bid_kv",
                    "%r_q_row_base",
                    "%r_q_last",
                    "%r_win_hi",
                    "%r_local_q",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_kv_end",
                    "%r_smem32",
                    "%r_q_addr",
                    "%r_kv",
                    "%r_phase",
                    "%r_stage",
                    "%r_kv_bar",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_cp",
                    "%r_cp_bytes",
                    "%r_cp_row",
                    "%r_cp_col",
                    "%r_g_row",
                    "%r_src_size",
                    "%r_dst",
                    "%r_lm_arow",
                    "%r_lm_acol",
                    "%r_lm_brow",
                    "%r_lm_bcol",
                    "%r_q_warp_row",
                    "%r_k_row",
                    "%r_ld_a",
                    "%r_ld_b",
                    "%r_swz",
                    "%r_v_row",
                    "%r_col_base",
                    "%r_row_cur",
                    "%r_col_cur",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1"],
            ),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_smem",
                    "%rd_tmap_q",
                    "%rd_tmap_k",
                    "%rd_tmap_v",
                    "%rd_q",
                    "%rd_k",
                    "%rd_v",
                    "%rd_bh_off",
                    "%rd_lse",
                    "%rd_out",
                    "%rd_off",
                    "%rd_tmp",
                    "%rd_ptr",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_o", o_regs),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_cap",
                    "%f_m0",
                    "%f_l0",
                    "%f_m1",
                    "%f_l1",
                    "%f_l_safe",
                    "%f_tmp",
                    "%f_row_max0",
                    "%f_row_max1",
                    "%f_row_sum0",
                    "%f_row_sum1",
                    "%f_shfl",
                    "%f_m0_new",
                    "%f_m1_new",
                    "%f_alpha0",
                    "%f_alpha1",
                    "%f_inv_l0",
                    "%f_inv_l1",
                    "%f_out",
                    "%f_log_l",
                    "%f_lse",
                ],
            ),
            PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        ],
        body,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::ir::audit_kernel_ir;

    #[test]
    fn emits_and_audits_attention_across_all_nvidia_families() {
        let cases = [
            (
                TargetSm::Sm100a,
                AttentionDirection::Forward,
                2,
                true,
                true,
                true,
                2,
                AttentionMask::Causal,
                "tcgen05.mma.cta_group::2",
            ),
            (
                TargetSm::Sm103a,
                AttentionDirection::BackwardDkvDq,
                1,
                false,
                true,
                false,
                2,
                AttentionMask::SlidingWindow { window_size: 256 },
                "tcgen05.mma.cta_group::1",
            ),
            (
                TargetSm::Sm90a,
                AttentionDirection::Forward,
                1,
                false,
                false,
                true,
                2,
                AttentionMask::Causal,
                "wgmma.mma_async.sync.aligned",
            ),
            (
                TargetSm::Sm120a,
                AttentionDirection::Forward,
                1,
                false,
                false,
                false,
                1,
                AttentionMask::SlidingWindow { window_size: 128 },
                "cp.async.bulk.tensor.3d",
            ),
            (
                TargetSm::Sm89,
                AttentionDirection::Forward,
                1,
                false,
                false,
                true,
                1,
                AttentionMask::Causal,
                "cp.async.cg.shared.global",
            ),
        ];
        for (sm, direction, cluster_ctas, g2, pdl, softcap, stages, mask, needle) in cases {
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_attn_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                direction,
                dtype: MmaDType::Bf16,
                block_q: if g2 { 256 } else { 64 },
                block_kv: 64,
                head_dim: 64,
                stages,
                cluster_ctas,
                allow_nonportable_cluster: false,
                uses_cta_group_2: g2,
                uses_pdl: pdl,
                mask,
                softcap,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
            };
            let generated = emit_attention_ptx(&spec).unwrap();
            for k in &generated.module.kernels {
                audit_kernel_ir(k).unwrap();
            }
            assert!(generated.ptx_text.contains(needle));
            if direction == AttentionDirection::BackwardDkvDq {
                assert!(generated.ptx_text.contains("red.global.add.f32"));
                assert!(generated.ptx_text.contains("[ptr_d_row]"));
                assert!(generated.ptx_text.contains("[ptr_dk]"));
                assert!(generated.ptx_text.contains("[ptr_dv]"));
                assert!(generated.ptx_text.contains("[ptr_dq]"));
                assert!(generated.ptx_text.contains("[ptr_lse]"));
            } else if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
                assert!(generated.ptx_text.contains("shl.b32 %r_tmem_row, %r_warp, 21;"));
                assert!(generated.ptx_text.contains("st.shared.v4.b32 [%r_p_off]"));
                assert!(generated.ptx_text.contains("ld.param.u64 %rd_lse, [ptr_lse];"));
                if g2 {
                    assert!(generated.ptx_text.contains("shr.u32 %r_bid_q, %r_bid_q, 1;"));
                }
            } else {
                assert!(generated.ptx_text.contains("shfl.sync.bfly.b32"));
                assert!(generated.ptx_text.contains("cvt.rn.bf16x2.f32 %r_p0"));
                assert!(generated.ptx_text.contains("ld.param.u64 %rd_lse, [ptr_lse];"));
            }
            assert!(generated.ptx_text.contains(&format!(".target {}", sm.ptx_arch_name().unwrap())));
        }

        // Verify real FlashAttention backward across ALL 4 NVIDIA architectures (Blackwell, Hopper, SM120, Ampere/Ada).
        for (sm, expected_mma) in [
            (TargetSm::Sm100a, "tcgen05.mma.cta_group::1"),
            (TargetSm::Sm90a, "wgmma.mma_async.sync.aligned"),
            (TargetSm::Sm120a, "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"),
            (TargetSm::Sm89, "cp.async.cg.shared.global"),
        ] {
            let bwd = AttentionCodegenSpec {
                symbol: format!("rime_attn_bwd_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: 64,
                block_kv: 64,
                head_dim: 64,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Causal,
                softcap: true,
                gqa_ratio: 4,
                swizzle: SwizzleMode::B128,
            };
            let gen_bwd = emit_attention_ptx(&bwd).unwrap();
            for k in &gen_bwd.module.kernels {
                audit_kernel_ir(k).unwrap();
            }
            assert!(gen_bwd.ptx_text.contains(expected_mma));
            assert!(gen_bwd.ptx_text.contains("red.global.add.f32"));
            assert!(gen_bwd.ptx_text.contains("[ptr_d_row]"));
            assert!(gen_bwd.ptx_text.contains("[ptr_dk]"));
            assert!(gen_bwd.ptx_text.contains("[ptr_dv]"));
        }

        // Verify multi-atom TMA splitting for production Llama-3 `head_dim=128` BF16 with `B128` swizzle.
        let d128 = AttentionCodegenSpec {
            symbol: "rime_attn_d128_sm90a".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 128,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 4,
            swizzle: SwizzleMode::B128,
        };
        let gen128 = emit_attention_ptx(&d128).unwrap();
        assert!(gen128.ptx_text.contains("{0, %r_q_row_base, %r_bid_bh}"));
        assert!(gen128.ptx_text.contains("{64, %r_q_row_base, %r_bid_bh}"));
        assert!(gen128.ptx_text.contains("{64, %r_kv, %r_bid_kv}"));

        // Verify Blackwell FP8 `block_kv=16` pads PV contraction `pv_k=32` with explicit zero fill
        // in both P and V SMEM instead of contracting uninitialized tail lanes.
        let fp8_bkv16 = AttentionCodegenSpec {
            symbol: "rime_attn_fp8_bkv16_sm100a".into(),
            target_sm: TargetSm::Sm100a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::F8E4M3,
            block_q: 128,
            block_kv: 16,
            head_dim: 128,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
        };
        let gen_fp8_16 = emit_attention_ptx(&fp8_bkv16).unwrap();
        for k in &gen_fp8_16.module.kernels {
            audit_kernel_ir(k).unwrap();
        }
        assert!(gen_fp8_16.ptx_text.contains("@%p_in_q st.shared.u32 [%r_p_off], %r_swz;"));
        assert!(gen_fp8_16.ptx_text.contains("mov.b16 %h_p0, 0;"));
    }

    #[test]
    fn hopper_attention_producer_ring_single_issuer_and_bwd_cluster_rejected() {
        let fwd_spec = AttentionCodegenSpec {
            symbol: "hopper_attn_ring_retire".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
        };
        let emitted = emit_attention_ptx(&fwd_spec).expect("Hopper full attention emits");
        let kernel = &emitted.module.kernels[0];
        let trace = crate::codegen::ir::hopper_sim::simulate_hopper_producer_ring(
            kernel,
            2,
            &[("seq_q", 64), ("seq_kv", 192)],
        )
        .expect("all 128 producer lanes terminate without recycled-barrier deadlock");
        assert_eq!(trace.tid0_tx_count, 4); // 1 prologue Q + 3 KV tiles
        assert_eq!(trace.tid0_tma_count, 7); // 1 Q + 3 * (K + V)
        assert_eq!(trace.tid0_empty_polls, 1); // 3rd tile polls empty[0] once
        assert_eq!(trace.non_issuer_empty_polls, 0);
        assert_eq!(trace.retired_non_issuers, 127);

        // Mutation 1: widening ONLY the post-dec issuer predicate from tid==0 to wg==0 lets all
        // 128 producer lanes issue TMA/expect_tx (after mbarrier.init ran single-threaded).
        let mut multi_lane = kernel.clone();
        let dec_pos = multi_lane
            .body
            .iter()
            .position(|l| l.starts_with("setmaxnreg.dec."))
            .expect("producer setmaxnreg.dec");
        multi_lane
            .body
            .insert(dec_pos + 1, "setp.eq.u32 %p_w0, %r_wg, 0;".into());
        let multi_err = crate::codegen::ir::hopper_sim::simulate_hopper_producer_ring(
            &multi_lane,
            2,
            &[("seq_q", 64), ("seq_kv", 192)],
        )
        .expect_err("widening post-dec %p_w0 must fail on non-issuer transaction");
        assert!(
            multi_err.contains("mbarrier.arrive.expect_tx"),
            "expected non-issuer expect_tx error, got: {multi_err}"
        );

        // Mutation 2: restoring the pre-fix post-poll skip causes delayed warps to deadlock on
        // recycled empty_bar[0] phase 0 across 3 KV tiles on 2 stages.
        let mut pre_fix = kernel.clone();
        pre_fix.body.retain(|l| l != "@!%p_w0 bra L_H_PROD_EXIT;");
        let q_tx_pos = pre_fix
            .body
            .iter()
            .position(|l| l.starts_with("mbarrier.arrive.expect_tx."))
            .expect("prologue Q expect_tx");
        pre_fix.body[q_tx_pos] = format!("@%p_w0 {}", pre_fix.body[q_tx_pos]);
        let loop_pos = pre_fix
            .body
            .iter()
            .position(|l| l == "L_H_PROD_LOOP:")
            .expect("L_H_PROD_LOOP");
        for line in &mut pre_fix.body[q_tx_pos + 1..loop_pos] {
            if line.starts_with("cp.async.bulk.tensor.") {
                *line = format!("@%p_w0 {line}");
            }
        }
        let issue_pos = pre_fix
            .body
            .iter()
            .position(|l| l == "L_H_PROD_ISSUE:")
            .expect("L_H_PROD_ISSUE");
        pre_fix
            .body
            .insert(issue_pos + 1, "@!%p_w0 bra L_H_PROD_NEXT;".into());
        let err = crate::codegen::ir::hopper_sim::simulate_hopper_producer_ring(
            &pre_fix,
            2,
            &[("seq_q", 64), ("seq_kv", 192)],
        )
        .expect_err("delayed non-issuing warps must deadlock when polling empty_bar");
        assert!(err.contains("deadlock"), "expected deadlock, got: {err}");

        // Backward attention must reject cluster_ctas > 1 consistently.
        let mut bwd_clustered = fwd_spec;
        bwd_clustered.direction = AttentionDirection::BackwardDkvDq;
        bwd_clustered.cluster_ctas = 2;
        assert!(emit_attention_ptx(&bwd_clustered).is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::codegen::legalize::{
        kani_any_nvidia_target_and_facts, legalize_nvidia_request_with_facts,
    };

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_attention_spec_to_isa_request_and_legalizer_no_panic_or_overflow() {
        let (target_sm, dtype, swizzle, facts) = kani_any_nvidia_target_and_facts();
        let direction = if kani::any::<bool>() {
            AttentionDirection::Forward
        } else {
            AttentionDirection::BackwardDkvDq
        };
        let mask = match kani::any::<u8>() % 3 {
            0 => AttentionMask::Full,
            1 => AttentionMask::Causal,
            _ => AttentionMask::SlidingWindow {
                window_size: kani::any(),
            },
        };
        let spec = AttentionCodegenSpec {
            symbol: String::new(),
            target_sm,
            direction,
            dtype,
            block_q: kani::any(),
            block_kv: kani::any(),
            head_dim: kani::any(),
            stages: kani::any(),
            cluster_ctas: kani::any(),
            allow_nonportable_cluster: kani::any(),
            uses_cta_group_2: kani::any(),
            uses_pdl: kani::any(),
            mask,
            softcap: kani::any(),
            gqa_ratio: kani::any(),
            swizzle,
        };
        let legalized = spec
            .to_isa_request()
            .and_then(|(req, smem, tmem, threads, _)| {
                legalize_nvidia_request_with_facts(req, facts)
                    .map(|plan| (plan, smem, tmem, threads))
            });
        if let Ok((plan, smem, tmem, threads)) = legalized {
            assert!(smem <= plan.max_smem_bytes);
            assert!(tmem <= plan.max_tmem_columns);
            assert!(threads >= 32 && threads <= 1024 && threads % 32 == 0);
            if matches!(direction, AttentionDirection::BackwardDkvDq) {
                assert!(!spec.uses_cta_group_2);
                if !matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                    assert!(spec.head_dim <= 128);
                    assert_eq!(spec.block_kv, 64);
                }
            }
            if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                assert!(!spec.dtype.is_block_scaled_fp4());
                assert!(tmem >= 32 && tmem.is_power_of_two());
            } else {
                assert_eq!(tmem, 0);
                assert!(matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16));
            }
        } else if target_sm == TargetSm::Sm100a
            && direction == AttentionDirection::Forward
            && dtype == MmaDType::Bf16
            && spec.block_q == 128
            && spec.block_kv == 64
            && spec.head_dim == 128
            && spec.stages == 2
            && spec.cluster_ctas == 2
            && !spec.allow_nonportable_cluster
            && spec.uses_cta_group_2
            && spec.uses_pdl
            && swizzle == SwizzleMode::B128
        {
            panic!("valid Blackwell 2-CTA BF16 FlashAttention spec must legalize (non-vacuity witness)");
        } else if target_sm == TargetSm::Sm100a
            && direction == AttentionDirection::BackwardDkvDq
            && dtype == MmaDType::Bf16
            && spec.block_q == 128
            && spec.block_kv == 64
            && spec.head_dim == 128
            && spec.stages == 2
            && spec.cluster_ctas == 1
            && !spec.allow_nonportable_cluster
            && !spec.uses_cta_group_2
            && !spec.uses_pdl
            && swizzle == SwizzleMode::B128
        {
            panic!("valid Blackwell 1-CTA BF16 FlashAttention backward spec must legalize (non-vacuity witness)");
        }
    }
}
