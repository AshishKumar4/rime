//! Unified All-NVIDIA direct PTX GEMM code generator (`rime-ptx::codegen::gemm`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) lowering ONE legalized `GemmCodegenSpec` through
//! `legalize_nvidia_request` into target-native tensor-core PTX across ALL NVIDIA GPU families:
//! - `sm_100a` / `sm_103a` (`BlackwellTcgen05Tmem`): `tcgen05.mma` + TMEM + 1/2-CTA + TMA + PDL
//! - `sm_90a` (`HopperWgmmaTma`): warp-specialized `setmaxnreg` + TMA + `wgmma.mma_async` + `mbarrier`
//! - `sm_120a` (`BlackwellConsumerMmaTma`): TMA + `mbarrier` + `ldmatrix` + `mma.sync` (99 KiB SMEM)
//! - `sm_80` / `sm_86` / `sm_89` (`AmpereAdaMmaSync`): `cp.async.cg` + `ldmatrix` + `mma.sync`
//!
//! Zero unmodeled side-door paths: EVERY emitted kernel passes `legalize_nvidia_request` first
//! and derives exact SMEM, TMEM, thread-block, and cluster budgets mechanically from `spec`.

pub mod bilinear;
pub mod epilogue;
pub mod gemv;
pub mod grouped;
pub mod hooked;
pub mod linear_ce;
pub mod persistent;
pub mod plan;
pub mod ring;
pub mod specialized;
pub(crate) mod staging;
pub(crate) mod weight_only;

pub use bilinear::{
    BilinearBasisMode, BilinearGemmPlan, BilinearGemmSpec, BilinearProductStep,
    BilinearQuadrantSource, BilinearStage, EmittedBilinearGemm, emit_bilinear_gemm_kernels,
    plan_bilinear_gemm,
};

pub use gemv::{
    SplitKGemvSpec, emit_splitk_gemv_merge_ptx, emit_splitk_gemv_merge_ptx_with_facts,
    emit_splitk_gemv_ptx, emit_splitk_gemv_ptx_hooked, emit_splitk_gemv_ptx_with_facts,
    plan_splitk_gemv_hooked, plan_splitk_gemv_merge_with_facts, plan_splitk_gemv_with_facts,
};
pub use specialized::{
    BatchedGemmSpec, ChainedGemmSpec, SyrkSpec, emit_batched_gemm_ptx,
    emit_batched_gemm_ptx_with_facts, emit_chained_gemm_ptx, emit_chained_gemm_ptx_with_facts,
    emit_syrk_ptx, emit_syrk_ptx_with_facts, plan_batched_gemm_with_facts,
    plan_chained_gemm_with_facts, plan_syrk_with_facts,
};
pub use epilogue::{
    GemmEpilogueScales, PlannedGemmKernel, derive_gemm_plan_for_layout, validate_gemm_round_pre_act,
};
pub use grouped::{
    GroupedCall, GroupedGemmSpec, emit_grouped_gmm_ptx, emit_grouped_gmm_ptx_called, emit_grouped_gmm_ptx_with_facts,
    emit_grouped_tgmm_pair, emit_grouped_tgmm_ptx, emit_grouped_tgmm_ptx_called, emit_grouped_tgmm_ptx_overwrite,
    emit_grouped_tgmm_ptx_with_facts, plan_grouped_gmm_called, plan_grouped_gmm_with_facts, plan_grouped_tgmm_called,
    plan_grouped_tgmm_pair, plan_grouped_tgmm_with_facts,
};
pub use linear_ce::{
    LinearCeSpec, emit_linear_ce_fwd_ptx, emit_linear_ce_fwd_ptx_with_facts,
    emit_linear_ce_merge_ptx, emit_linear_ce_merge_ptx_with_facts, plan_linear_ce_fwd_with_facts,
    plan_linear_ce_merge_with_facts,
};
pub use hooked::{Hooks, Packing, Plane, Read, Stored};
pub use persistent::{
    SplitPair, Stage4GemmSpec, emit_stage4_gemm_pair, emit_stage4_gemm_pair_for,
    emit_stage4_gemm_ptx, emit_stage4_gemm_ptx_hooked, emit_stage4_gemm_ptx_overwrite,
    emit_stage4_gemm_ptx_with_facts, emit_stage4_gemm_residual2_with_facts,
    plan_stage4_gemm_hooked, plan_stage4_gemm_pair, plan_stage4_gemm_pair_for,
    plan_stage4_gemm_residual2, plan_stage4_gemm_with_facts,
};
pub use plan::{
    GEMM_MAX_STAGES, GemmEpilogue, GemmGatherMode,
    GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanError,
    GemmPlanRequest, GemmReads, GemmScaleMode, RawOperand, derive_blackwell_tmem_turns, derive_gemm_plan,
    derive_gemm_swizzle, derive_gemm_swizzle_for_tile,
    derive_gemm_tma_box_mn, derive_planar_snake_band,
    derive_tcgen05_halves_swizzle, next_tmem_pow2,
    validate_gemm_epilogue_and_scales,
};

impl GemmKernelKind {
    /// Canonical parser shared by `rime-py` and `rime-xla` Stage 4 GEMM entry points.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "dense" => Ok(Self::Dense),
            "gmm" | "grouped_gmm" => Ok(Self::GroupedGmm),
            "tgmm" | "grouped_tgmm" => Ok(Self::GroupedTgmm),
            "gemv" | "splitk_gemv" => Ok(Self::SplitKGemv),
            "gemv_merge" | "splitk_gemv_merge" => Ok(Self::SplitKGemvMerge),
            "linear_ce" | "linear_ce_fwd" => Ok(Self::LinearCe),
            "linear_ce_merge" => Ok(Self::LinearCeMerge),
            other => Err(format!("unknown GemmKernelKind {other:?}")),
        }
    }
}

impl GemmOutputDType {
    /// Canonical parser shared by `rime-py` and `rime-xla` Stage 4 GEMM entry points.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "f32" | "float32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "float16" => Ok(Self::F16),
            "f8e4m3" | "fp8_e4m3" | "f8e4m3fn" | "float8_e4m3fn" => Ok(Self::F8E4M3),
            "mxfp8" => Ok(Self::MxFp8),
            "nvfp4" => Ok(Self::NvFp4),
            other => Err(format!("unknown GemmOutputDType {other:?}")),
        }
    }
}

impl GemmEpilogue {
    /// Canonical parser shared by `rime-py` and `rime-xla` Stage 4 GEMM entry points.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "plain" | "none" => Ok(Self::Plain),
            "bias" => Ok(Self::Bias),
            "residual" | "residual_add" => Ok(Self::ResidualAdd),
            "bias_residual" | "bias_residual_add" => Ok(Self::BiasResidualAdd),
            "silu" => Ok(Self::Silu),
            "gelu" => Ok(Self::Gelu),
            "relu_sq" | "relusq" => Ok(Self::ReluSq),
            "swiglu" | "swiglu_packed" => Ok(Self::SwigluPacked),
            "geglu" | "geglu_packed" => Ok(Self::GegluPacked),
            other => Err(format!("unknown GemmEpilogue {other:?}")),
        }
    }
}

impl GemmScaleMode {
    /// Canonical parser shared by `rime-py` and `rime-xla` Stage 4 GEMM entry points.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "none" | "unscaled" => Ok(Self::None),
            "step_scales" | "step_scales_1x128" | "step128" => Ok(Self::StepScales1x128),
            "mxfp8" | "block_scaled_mxfp8" => Ok(Self::BlockScaledMxFp8),
            "nvfp4" | "block_scaled_nvfp4" => Ok(Self::BlockScaledNvFp4),
            "mxfp8_w" | "weight_only_mxfp8" => Ok(Self::WeightOnlyMxFp8),
            "nvfp4_w" | "weight_only_nvfp4" => Ok(Self::WeightOnlyNvFp4),
            other => Err(format!("unknown GemmScaleMode {other:?}")),
        }
    }
}

impl GemmGatherMode {
    /// Canonical parser shared by `rime-py` and `rime-xla` Stage 4 GEMM entry points.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "rows" | "gathered_rows" => Ok(Self::GatheredRows),
            "steps" | "gathered_steps" => Ok(Self::GatheredSteps),
            "both" | "gathered_both" => Ok(Self::GatheredBoth),
            other => Err(format!("unknown GemmGatherMode {other:?}")),
        }
    }
}

use rime_facts::TargetSm;

use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode, checked_align_up};
use crate::codegen::legalize::{
    IsaLegalityError, IsaRequest, LegalizedIsaPlan, NvidiaTargetFacts, legalize_nvidia_request,
};
use crate::codegen::tma::{check_tma_swizzle_row, target_supports_tma};

/// Unified GEMM lowering specification shared across ALL NVIDIA generations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemmCodegenSpec {
    pub symbol: String,
    pub target_sm: TargetSm,
    pub dtype: MmaDType,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub cluster_ctas: u32,
    pub allow_nonportable_cluster: bool,
    pub uses_cta_group_2: bool,
    pub uses_pdl: bool,
    pub swizzle: SwizzleMode,
}

impl GemmCodegenSpec {
    /// Derives SMEM, TMEM, and thread counts mechanically from `(target_sm, tile, stages, cta_group)`.
    pub fn to_isa_request(&self) -> Result<(IsaRequest, u32, u32, u32, bool), IsaLegalityError> {
        let cta_div = if self.uses_cta_group_2 { 2 } else { 1 };
        if !self.tile_m.is_multiple_of(cta_div) || !self.tile_n.is_multiple_of(cta_div) {
            return Err(IsaLegalityError::TileAlignmentInvalid {
                tile_m: self.tile_m,
                tile_n: self.tile_n,
                tile_k: self.tile_k,
            });
        }
        let a_elems = (self.tile_m / cta_div)
            .checked_mul(self.tile_k)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let b_elems = (self.tile_n / cta_div)
            .checked_mul(self.tile_k)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let a_stage_bytes = self
            .dtype
            .checked_tile_bytes(a_elems)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let b_stage_bytes = self
            .dtype
            .checked_tile_bytes(b_elems)
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let stage_bytes = a_stage_bytes
            .checked_add(b_stage_bytes)
            .and_then(|s| checked_align_up(s, 1024))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;
        let trailer_bytes = plan::gemm_stage_trailer_bytes(self.stages);
        let smem_bytes = stage_bytes
            .checked_mul(self.stages)
            .and_then(|v| v.checked_add(trailer_bytes))
            .ok_or(IsaLegalityError::ArithmeticOverflow)?;

        let is_blackwell_dc = matches!(self.target_sm, TargetSm::Sm100a | TargetSm::Sm103a);
        let is_hopper = matches!(self.target_sm, TargetSm::Sm90a);
        let uses_tma = target_supports_tma(self.target_sm);
        if uses_tma {
            check_tma_swizzle_row(self.target_sm, self.dtype, self.tile_k, self.swizzle)?;
        }
        let tmem_columns = if is_blackwell_dc {
            // Single source of truth shared with Stage 4 persistent GEMM (`single_turn_tmem_cols`):
            // reserves 4 A-scale cols + `ceil(tile_n/32)` rounded to 4-col `x4` chunks (`8` for `<=128`,
            // `12` for `129..=256`, covering `tile_n = 192 / 248 / 256` without overflowing 256 cols).
            let scale_cols = if self.dtype.is_block_scaled_fp4() {
                if self.tile_n > 128 { 12 } else { 8 }
            } else {
                0
            };
            plan::single_turn_tmem_cols(self.tile_n, scale_cols).map_err(|e| match e {
                GemmPlanError::TmemBudgetExceeded => IsaLegalityError::TmemExceedsBudget {
                    need: self.tile_n.saturating_add(scale_cols),
                    max: 512,
                },
                _ => IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.tile_m,
                    tile_n: self.tile_n,
                    tile_k: self.tile_k,
                },
            })?
        } else {
            0
        };
        let threads_per_block = if is_hopper {
            // Warp-specialized: 1 producer warpgroup (128) + `tile_m / 64` consumer warpgroups (128 each).
            // Reject tiles that exceed Hopper's single-WGMMA width (`tile_m > 128` or `tile_n > 256`)
            // rather than silently clamping and dropping elements.
            if self.tile_m == 0 || !self.tile_m.is_multiple_of(64) || self.tile_m > 128 || self.tile_n > 256 {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.tile_m,
                    tile_n: self.tile_n,
                    tile_k: self.tile_k,
                });
            }
            let consumer_wgs = self.tile_m / 64;
            128 * (1 + consumer_wgs)
        } else if is_blackwell_dc {
            // 3-role warp-specialized tcgen05 (256 threads: 4 epilogue + TMA + MMA warps).
            let local_m = self.tile_m / cta_div;
            let fp4_m_invalid = self.dtype.is_block_scaled_fp4() && local_m != 128;
            // 1-CTA supports Layout D (`M=128`) and Layout F (`M=64`); 2-CTA uses Layout A (`M=256`, `local_m=128`).
            let valid_local_m =
                local_m == 128 || (local_m == 64 && !self.uses_cta_group_2);
            let n_align = if self.uses_cta_group_2 { 16 } else { 8 };
            if !valid_local_m
                || fp4_m_invalid
                || self.tile_n == 0
                || !self.tile_n.is_multiple_of(n_align)
            {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.tile_m,
                    tile_n: self.tile_n,
                    tile_k: self.tile_k,
                });
            }
            256
        } else {
            // 4 consumer warps (128 threads) on Ampere/Ada, plus 1 TMA producer warp (160 threads) on sm_120a.
            if self.tile_m < 32
                || !self.tile_m.is_multiple_of(32)
                || self.tile_n < 16
                || !self.tile_n.is_multiple_of(16)
                || (self.tile_m as u64)
                    .checked_mul(self.tile_n as u64)
                    .is_none_or(|area| area > 192 * 128)
            {
                return Err(IsaLegalityError::TileAlignmentInvalid {
                    tile_m: self.tile_m,
                    tile_n: self.tile_n,
                    tile_k: self.tile_k,
                });
            }
            if uses_tma { 160 } else { 128 }
        };

        let req = IsaRequest {
            target_sm: self.target_sm,
            mma_dtype: self.dtype,
            tile_m: self.tile_m,
            tile_n: self.tile_n,
            tile_k: self.tile_k,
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

/// Legalizes `spec` through the certifying ISA legalizer and emits native PTX through the single
/// shared Stage 4 dense GEMM emitter family.
pub fn emit_gemm_ptx(spec: &GemmCodegenSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    let (req, smem_bytes, tmem_columns, threads_per_block, uses_tma) =
        spec.to_isa_request().map_err(GemmPlanError::Legalize)?;
    let plan = legalize_nvidia_request(req).map_err(GemmPlanError::Legalize)?;

    let kernel = persistent::build_legacy_dense_gemm_kernel(
        spec,
        &plan,
        smem_bytes,
        tmem_columns,
        threads_per_block,
        uses_tma,
    );

    let formal_abi = build_gemm_formal_abi(
        spec,
        &plan,
        smem_bytes,
        threads_per_block,
        uses_tma,
    )
    .map_err(EmitError::<GemmPlanError>::Internal)?;
    let mut generated =
        certify_kernel(Emitter::Gemm, facts, plan, tmem_columns, kernel, formal_abi)?;
    generated.prefers_mma_throughput = spec.target_sm == TargetSm::Sm80
        && spec.dtype == MmaDType::Bf16
        && spec.tile_m == 64
        && spec.tile_n == 64
        && spec.tile_k == 32
        && spec.stages == 2;
    Ok(generated)
}

fn build_gemm_formal_abi(
    spec: &GemmCodegenSpec,
    plan: &LegalizedIsaPlan,
    smem_bytes: u32,
    threads_per_block: u32,
    uses_tma: bool,
) -> Result<crate::codegen::abi::FormalKernelAbi, String> {
    use crate::codegen::abi::{
        DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
        ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
    };
    use crate::codegen::tma::BufferDType;

    let in_mask = mma_dtype_mask(spec.dtype);
    let d_any = DimConstraint::AnyPos;
    let cta_div = plan.cta_group_size;
    let bw_a_peers = plan::blackwell_a_mcast_peers_of(plan.family, cta_div, spec.cluster_ctas);
    let local_m = spec.tile_m / cta_div;
    let a_box_m = local_m / bw_a_peers;
    let local_n = spec.tile_n / cta_div;
    let (param_roles, tma_expectations) = if uses_tma {
        (
            vec![
                FormalParamRole::TmaInput(0),
                FormalParamRole::TmaInput(1),
                FormalParamRole::DeviceRet(0),
                FormalParamRole::ScalarU32,
                FormalParamRole::ScalarU32,
            ],
            vec![
                derive_expected_tma_spec(0, 2, a_box_m, spec.tile_k, spec.dtype, spec.swizzle)?,
                derive_expected_tma_spec(1, 2, local_n, spec.tile_k, spec.dtype, spec.swizzle)?,
            ],
        )
    } else {
        (
            vec![
                FormalParamRole::DeviceArg(0),
                FormalParamRole::DeviceArg(1),
                FormalParamRole::DeviceRet(0),
                FormalParamRole::ScalarU32,
                FormalParamRole::ScalarU32,
            ],
            Vec::new(),
        )
    };
    Ok(FormalKernelAbi {
        param_roles,
        scalar_rules: vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::EqArgLogicalDiv {
                arg: 0,
                dim: 1,
                div: spec.tile_k,
            },
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ],
        tma_expectations,
        arg_specs: vec![
            FormalBufferSpec {
                dtype_mask: in_mask,
                rank: Some(2),
                dims: [
                    DimConstraint::MultipleOf(spec.tile_m),
                    DimConstraint::LogicalMultipleOf(spec.tile_k),
                    d_any,
                    d_any,
                    d_any,
                ],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: in_mask,
                rank: Some(2),
                dims: [
                    DimConstraint::MultipleOf(spec.tile_n),
                    DimConstraint::EqArgDim { arg: 0, dim: 1 },
                    d_any,
                    d_any,
                    d_any,
                ],
                same_dtype_as_arg: Some(0),
            },
        ],
        ret_specs: vec![FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(2),
            dims: [
                DimConstraint::EqArgDim { arg: 0, dim: 0 },
                DimConstraint::EqArgDim { arg: 1, dim: 0 },
                d_any,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        }],
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads_per_block, 1, 1],
    required_cluster: [spec.cluster_ctas.max(1), 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim {
            arg: 1,
            dim: 0,
            div: spec.tile_n,
            mul: plan.cta_group_size,
        },
        GridDimRule::CeilDivArgDim {
            arg: 0,
            dim: 0,
            div: spec.tile_m,
            mul: 1,
        },
        GridDimRule::Fixed(1),
    ],
    smem_bytes,
    subbyte_fp4: spec.dtype.is_block_scaled_fp4(),
    starts: Default::default(), ptx_blake3: [0u8; 32], })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::ir::{
        KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
    };
    use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
    use crate::codegen::reduction::ReductionIoDType;

    /// Dew's NvFp4 weights as they lie (OCP's natural order: a word's eight E2M1 codes, code `i` at bits `4i`,
    /// each 16 depths of a row one E4M3 scale, a grouped W's by its matrix where `grouped`): their packing, and
    /// the program that makes each weight `e2m1(code) * scale[(group,) row, depth / 16]` in BF16.
    fn nvfp4_natural(grouped: bool) -> (Packing, crate::codegen::hooks::Program) {
        nvfp4_scaled(grouped, None)
    }

    /// `nvfp4_natural`'s weights, each scale times `by` where given (Dew's decoded values, which owe 2^8):
    /// `e2m1(code) * (scale * by)`.
    fn nvfp4_scaled(grouped: bool, by: Option<f32>) -> (Packing, crate::codegen::hooks::Program) {
        let packing = Packing { group: 16, words: 2, planes: [Some(Plane { bits: 4, words: 1, offset: 0 }), None] };
        (packing, super::staging::test_nvfp4_read_program(16, grouped, None, by))
    }

    /// `codes` (an E2M1 code a byte, rows of whole words' depths) packed as `nvfp4_natural` lays them.
    fn nvfp4_words(codes: &[u8]) -> Vec<u8> {
        codes
            .chunks(8)
            .map(|eight| eight.iter().enumerate().fold(0_u32, |word, (at, code)| word | (u32::from(code & 15) << (4 * at))))
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    /// An E2M1 code's value.
    fn e2m1(code: u8) -> f32 {
        let value = [0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        if code & 8 == 0 { value } else { -value }
    }

    #[test]
    fn emits_all_four_nvidia_families_cleanly() {
        let cases = [
            (
                TargetSm::Sm100a,
                256,
                64,
                32,
                2,
                2,
                true,
                true,
                "tcgen05.mma.cta_group::2",
            ),
            (
                TargetSm::Sm103a,
                64,
                64,
                32,
                2,
                1,
                false,
                true,
                "tcgen05.mma.cta_group::1",
            ),
            (
                TargetSm::Sm90a,
                64,
                64,
                32,
                2,
                1,
                false,
                false,
                "wgmma.mma_async.sync.aligned",
            ),
            (
                TargetSm::Sm120a,
                64,
                64,
                32,
                2,
                1,
                false,
                false,
                "cp.async.bulk.tensor.2d",
            ),
            (
                TargetSm::Sm89,
                64,
                64,
                32,
                2,
                1,
                false,
                false,
                "cp.async.cg.shared.global",
            ),
        ];
        for (sm, m, n, k, stages, cluster, g2, pdl, needle) in cases {
            let spec = GemmCodegenSpec {
                symbol: format!("rime_gemm_{}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                dtype: MmaDType::Bf16,
                tile_m: m,
                tile_n: n,
                tile_k: k,
                stages,
                cluster_ctas: cluster,
                allow_nonportable_cluster: false,
                uses_cta_group_2: g2,
                uses_pdl: pdl,
                swizzle: if matches!(
                    sm,
                    TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a
                ) {
                    SwizzleMode::B64
                } else {
                    SwizzleMode::None
                },
            };
            let generated = emit_gemm_ptx(&spec).unwrap();
            for k in &generated.module.kernels {
                crate::codegen::ir::audit_kernel_ir(k).unwrap();
            }
            assert!(
                generated.ptx_text.contains(needle),
                "expected {needle} in PTX for {sm:?}:\n{}",
                generated.ptx_text
            );
            assert!(generated.ptx_text.contains(&format!(".target {}", sm.ptx_arch_name().unwrap())));
        }

        // Block-scaled FP4 (`NvFp4` & `MxFp4`) on both `sm_100a` (tcgen05) and `sm_120a` (mma.sync,
        // exercising both direct `m_atoms=4, k_subtiles=1` and double-buffered `m_atoms=2, k_subtiles=2`
        // unit-scale paths).
        for (sm, dtype, tile_m, tile_k, swizzle, needle) in [
            (
                TargetSm::Sm100a,
                MmaDType::NvFp4,
                128,
                64,
                SwizzleMode::B32,
                "kind::mxf4nvf4.block_scale.scale_vec::4X",
            ),
            (
                TargetSm::Sm100a,
                MmaDType::MxFp4,
                128,
                64,
                SwizzleMode::B32,
                "kind::mxf4.block_scale.scale_vec::2X",
            ),
            (
                TargetSm::Sm120a,
                MmaDType::NvFp4,
                128,
                64,
                SwizzleMode::None,
                "kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
            ),
            (
                TargetSm::Sm120a,
                MmaDType::MxFp4,
                128,
                64,
                SwizzleMode::None,
                "kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0",
            ),
            (
                TargetSm::Sm120a,
                MmaDType::NvFp4,
                64,
                128,
                SwizzleMode::None,
                "kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
            ),
            (
                TargetSm::Sm120a,
                MmaDType::MxFp4,
                64,
                128,
                SwizzleMode::None,
                "kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0",
            ),
        ] {
            let fp4 = GemmCodegenSpec {
                symbol: format!("rime_gemm_fp4_{}_{tile_m}_{tile_k}", sm.ptx_arch_name().unwrap()),
                target_sm: sm,
                dtype,
                tile_m,
                tile_n: 64,
                tile_k,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle,
            };
            let generated = emit_gemm_ptx(&fp4).unwrap();
            for k in &generated.module.kernels {
                crate::codegen::ir::audit_kernel_ir(k).unwrap();
            }
            assert!(
                generated.ptx_text.contains(needle),
                "missing {needle} in:\n{}",
                generated.ptx_text
            );
        }

        // Negative witness: Hopper WGMMA / Blackwell tcgen05 MUST reject SwizzleMode::None on >16B
        // rows and reject swizzles wider than `k_row_bytes` (which would mismatch hardware SBO).
        for (sm, bad_swizzle) in [
            (TargetSm::Sm90a, SwizzleMode::None),
            (TargetSm::Sm100a, SwizzleMode::None),
            (TargetSm::Sm90a, SwizzleMode::B128),
            (TargetSm::Sm100a, SwizzleMode::B128),
        ] {
            let bad = GemmCodegenSpec {
                symbol: "rime_gemm_bad_swz".into(),
                target_sm: sm,
                dtype: MmaDType::Bf16,
                tile_m: 64,
                tile_n: 64,
                tile_k: 32, // 64B row: incompatible with None (>16B) and B128 (<128B)
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle: bad_swizzle,
            };
            assert!(emit_gemm_ptx(&bad).is_err());
        }
    }

    #[test]
    fn stage4_gemm_planner_preserves_measured_blackwell_hopper_and_moe_policies() {
        // Blackwell B200/B300: 2-CTA 256×128 on large dense, 1-CTA on GatheredRows, 2 TMEM turns on N=128.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let dense_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::BiasResidualAdd,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 4096,
            n: 2560,
            k: 5120,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: true,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let p_dense = derive_gemm_plan(dense_req, b300).unwrap();
        assert!(p_dense.uses_cta_group_2 && p_dense.cluster_ctas == 2);
        assert_eq!(p_dense.tile_m, 256);
        assert_eq!(p_dense.tile_n, 256);
        assert_eq!(p_dense.tmem_turns, 2);
        assert_eq!(p_dense.tmem_columns, 512);
        assert!(p_dense.grid_block_n >= 1);
        // Smaller dense shapes keep 2-CTA 256×128 (4x8=32 tiles, 2-CTA clusters <= 74 -> 1 turn, 128 cols).
        let p_dense_med = derive_gemm_plan(GemmPlanRequest { m: 1024, n: 1024, ..dense_req }, b300).unwrap();
        assert!(p_dense_med.uses_cta_group_2 && p_dense_med.cluster_ctas == 2);
        assert_eq!((p_dense_med.tile_m, p_dense_med.tile_n, p_dense_med.tmem_turns, p_dense_med.tmem_columns), (256, 128, 1, 128));

        // Blackwell block-scaled NVFP4 with N=256 falls back cleanly to 1 TMEM turn (512 cols).
        let (turns256, cols256) = derive_blackwell_tmem_turns(256, true, 512).unwrap();
        assert_eq!((turns256, cols256), (1, 512));
        let (turns128, cols128) = derive_blackwell_tmem_turns(128, false, 512).unwrap();
        assert_eq!((turns128, cols128), (2, 256));

        // GatheredRows disables 2-CTA cluster multicast cleanly.
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            gather_mode: GemmGatherMode::GatheredRows,
            groups: 256,
            ..dense_req
        };
        let p_gmm = derive_gemm_plan(gmm_req, b300).unwrap();
        assert!(!p_gmm.uses_cta_group_2 && p_gmm.cluster_ctas == 1);

        // GatheredSteps forces `grid_block_n == 1` and derives split-K over tokens (`m`) on underfilled waves.
        let tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            gather_mode: GemmGatherMode::GatheredSteps,
            epilogue: GemmEpilogue::Plain,
            output_dtype: GemmOutputDType::F32,
            m: 4096,
            n: 128,
            k: 128,
            groups: 4,
            ..dense_req
        };
        let p_tgmm = derive_gemm_plan(tgmm_req, b300).unwrap();
        assert_eq!(p_tgmm.grid_block_n, 1);
        assert!(p_tgmm.splits >= 2);

        // Hopper persistent selects ping-pong (`tile_m = 64` per WG, `warpgroups = 2`).
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let p_h100 = derive_gemm_plan(dense_req, h100).unwrap();
        assert!(p_h100.pingpong && p_h100.warpgroups == 2 && p_h100.tile_m == 64);

        // CLC rejected on Hopper cleanly.
        let bad_clc = GemmPlanRequest { uses_clc: true, ..dense_req };
        assert_eq!(
            derive_gemm_plan(bad_clc, h100).unwrap_err(),
            GemmPlanError::ClcUnsupportedOnTarget
        );
    }

    fn base_stage4_req() -> GemmPlanRequest {
        GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 512,
            n: 256,
            k: 256,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: true,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        }
    }

    /// A's binding in `kernel`: its map of `[rows, cols]` 16-bit elements where TMA loads it (`tmap_a`), else its
    /// buffer (`p_a`); buffer 0 either way.
    fn a_bound(kernel: &GeneratedKernel, rows: u32, cols: u32) -> (&'static str, crate::codegen::machine::launch::ParamVal) {
        use crate::codegen::machine::launch::ParamVal;
        match kernel.module.kernels[0].params.iter().position(|param| param.name == "tmap_a") {
            Some(index) => {
                let map = kernel.formal_abi.tma_expectations.iter().find(|map| usize::from(map.param_index) == index).unwrap();
                let (box_cols, box_rows) = (map.box_dim[0], map.box_dim[1]);
                ("tmap_a", ParamVal::Tma2d { buf: 0, rows, cols, box_rows, box_cols, elem_bytes: 2 })
            }
            None => ("p_a", ParamVal::Buf(0)),
        }
    }

    /// Output binding in `kernel`: swizzled `tmap_out` when TMA stores the output, else `p_out`.
    fn out_bound(
        kernel: &GeneratedKernel,
        buf: usize,
        rows: u32,
        cols: u32,
        elem_bytes: u32,
    ) -> (&'static str, crate::codegen::machine::launch::ParamVal) {
        use crate::codegen::machine::launch::ParamVal;
        match kernel.module.kernels[0].params.iter().position(|param| param.name == "tmap_out") {
            Some(index) => (
                "tmap_out",
                ParamVal::Writable(Box::new(tma_in_bound(kernel, index, buf, rows, cols, elem_bytes))),
            ),
            None => ("p_out", ParamVal::Buf(buf)),
        }
    }

    fn tma_in_bound(
        kernel: &GeneratedKernel,
        idx: usize,
        buf: usize,
        rows: u32,
        cols: u32,
        elem_bytes: u32,
    ) -> crate::codegen::machine::launch::ParamVal {
        crate::codegen::machine::launch::swizzled_tma2d_param(
            &kernel.formal_abi,
            idx,
            buf,
            (rows, cols),
            elem_bytes,
        )
    }

    fn buf2(
        dtype: crate::codegen::tma::BufferDType,
        d0: u64,
        d1: u64,
    ) -> crate::codegen::tma::BufferContract {
        crate::codegen::tma::BufferContract {
            dtype,
            rank: 2,
            dims: [d0, d1, 1, 1, 1],
        }
    }

    fn buf1(
        dtype: crate::codegen::tma::BufferDType,
        d0: u64,
    ) -> crate::codegen::tma::BufferContract {
        crate::codegen::tma::BufferContract {
            dtype,
            rank: 1,
            dims: [d0, 1, 1, 1, 1],
        }
    }

    fn buf3(
        dtype: crate::codegen::tma::BufferDType,
        d0: u64,
        d1: u64,
        d2: u64,
    ) -> crate::codegen::tma::BufferContract {
        crate::codegen::tma::BufferContract {
            dtype,
            rank: 3,
            dims: [d0, d1, d2, 1, 1],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn derive_tma_2d_descriptor(
        rows: u64,
        cols: u64,
        row_major: bool,
        tile_rows: u32,
        tile_cols: u32,
        dtype: MmaDType,
        target: TargetSm,
        swizzle: SwizzleMode,
    ) -> Result<crate::codegen::tma::TmaTiledSpec, crate::codegen::tma::TmaSpecError> {
        let (tma_cols, tma_tile_cols) = if dtype.is_block_scaled_fp4() {
            (cols / 2, tile_cols / 2)
        } else {
            (cols, tile_cols)
        };
        crate::codegen::tma::derive_tma_2d_plan_with_swizzle(
            [rows, tma_cols],
            row_major,
            [tile_rows, tma_tile_cols],
            crate::codegen::abi::mma_dtype_to_tma_dtype(dtype),
            target,
            Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(swizzle)),
        )
        .map(|p| p.spec)
    }

    #[test]
    fn abi_witness_grouped_gmm_and_tgmm_exact_contracts() {
        use crate::codegen::abi::validate_stage4_launch_against_abi;
        use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};

        let base = base_stage4_req();
        // Exact ungathered TGMM repro: BF16 N=K=128, G=2 across both M_tok=64 (whole) and
        // M_tok=1024 (split) must reject undersized dW[1,..], mismatched X[64,..], and arbitrary p_groups.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        for (m_tok, splits) in [(64u32, false), (1024u32, true)] {
            let tgmm_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                gather_mode: GemmGatherMode::None,
                output_dtype: GemmOutputDType::F32,
                m: m_tok,
                n: 128,
                k: 128,
                groups: 2,
                uses_pdl: false,
                ..base
            };
            let plan_t = derive_gemm_plan(tgmm_req, facts).unwrap();
            assert_eq!(plan_t.splits > 1, splits);
            let pinned_t = GemmPlanRequest {
                requested_tile_m: plan_t.tile_m,
                requested_tile_n: plan_t.tile_n,
                requested_tile_k: plan_t.tile_k,
                ..tgmm_req
            };
            let tgmm = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80,
            req: pinned_t,
            b_kn: false,
            b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            let valid_t_binds = vec![
                Kpb::DeviceArg(0),
                Kpb::DeviceArg(1),
                Kpb::DeviceArg(2),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(2),
                Kpb::ScalarU32(128),
                Kpb::ScalarU32(128),
                Kpb::ScalarU32(m_tok),
                Kpb::ScalarU32(m_tok),
            ];
            let valid_t_args = vec![
                buf2(Bt::Bf16, u64::from(m_tok), 128),
                buf2(Bt::Bf16, u64::from(m_tok), 128),
                buf1(Bt::S32, 3),
            ];
            let valid_t_rets = vec![buf3(Bt::F32, 2, 128, 128)];
            if splits {
                assert_eq!(tgmm.formal_abi.zeroed_ret_indices, vec![0]);
            } else {
                assert!(tgmm.formal_abi.zeroed_ret_indices.is_empty());
            }
            let grid_t = [plan_t.active_ctas, 1, 1];
            validate_stage4_launch_against_abi(
                &tgmm.formal_abi,
                &valid_t_binds,
                TargetSm::Sm80,
                &valid_t_args,
                &valid_t_rets,
                grid_t,
                [128, 1, 1],
                [1, 1, 1],
                tgmm.smem_bytes,
                Some(&[]),
            )
            .unwrap();
            // Reject undersized dW[1,128,128].
            assert!(
                validate_stage4_launch_against_abi(
                    &tgmm.formal_abi,
                    &valid_t_binds,
                    TargetSm::Sm80,
                    &valid_t_args,
                    &[buf3(Bt::F32, 1, 128, 128)],
                    grid_t,
                    [128, 1, 1],
                    [1, 1, 1],
                    tgmm.smem_bytes,
                    Some(&[]),
                )
                .is_err()
            );
            // Reject ungathered X[m_tok/2,128] != dY[m_tok,128].
            let short_m = m_tok / 2;
            let mut short_x_binds = valid_t_binds.clone();
            short_x_binds[8] = Kpb::ScalarU32(short_m);
            assert!(
                validate_stage4_launch_against_abi(
                    &tgmm.formal_abi,
                    &short_x_binds,
                    TargetSm::Sm80,
                    &[
                        buf2(Bt::Bf16, u64::from(m_tok), 128),
                        buf2(Bt::Bf16, u64::from(short_m), 128),
                        buf1(Bt::S32, 3),
                    ],
                    &valid_t_rets,
                    grid_t,
                    [128, 1, 1],
                    [1, 1, 1],
                    tgmm.smem_bytes,
                    Some(&[]),
                )
                .is_err()
            );
            // Reject arbitrary p_groups != offsets.len() - 1.
            for bad_g in [1u32, 3u32] {
                let mut bad_binds = valid_t_binds.clone();
                bad_binds[4] = Kpb::ScalarU32(bad_g);
                assert!(
                    validate_stage4_launch_against_abi(
                        &tgmm.formal_abi,
                        &bad_binds,
                        TargetSm::Sm80,
                        &valid_t_args,
                        &valid_t_rets,
                        grid_t,
                        [128, 1, 1],
                        [1, 1, 1],
                        tgmm.smem_bytes,
                        Some(&[]),
                    )
                    .is_err()
                );
            }
        }

        // Split-K TGMM (`splits >= 2`) reduces in-kernel directly into `dW[G, N, K]` with
        // `zeroed_ret_indices == [0]` when `!accumulate` and rejects legacy `[splits * G, N, K]`.
        let split_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            gather_mode: GemmGatherMode::GatheredSteps,
            output_dtype: GemmOutputDType::F32,
            m: 4096,
            n: 128,
            k: 128,
            groups: 4,
            uses_pdl: false,
            ..base
        };
        let plan_sp = derive_gemm_plan(split_req, facts).unwrap();
        assert!(plan_sp.splits >= 2);
        let pinned_sp = GemmPlanRequest {
            requested_tile_m: plan_sp.tile_m,
            requested_tile_n: plan_sp.tile_n,
            requested_tile_k: plan_sp.tile_k,
            ..split_req
        };
        let tgmm_sp = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req: pinned_sp,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert_eq!(tgmm_sp.formal_abi.zeroed_ret_indices, vec![0]);
        let sp_binds = vec![
            Kpb::DeviceArg(0),
            Kpb::DeviceArg(1),
            Kpb::DeviceArg(2),
            Kpb::DeviceArg(3),
            Kpb::DeviceRet(0),
            Kpb::ScalarU32(4),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(256),
        ];
        let sp_args = vec![
            buf2(Bt::Bf16, 128, 128),
            buf2(Bt::Bf16, 256, 128),
            buf1(Bt::S32, 5),
            buf1(Bt::S32, 128),
        ];
        assert!(
            validate_stage4_launch_against_abi(
                &tgmm_sp.formal_abi,
                &sp_binds,
                TargetSm::Sm80,
                &sp_args,
                &[buf3(Bt::F32, u64::from(plan_sp.splits * 4), 128, 128)],
                [plan_sp.active_ctas, 1, 1],
                [128, 1, 1],
                [1, 1, 1],
                tgmm_sp.smem_bytes,
                Some(&[]),
            )
            .is_err()
        );
        validate_stage4_launch_against_abi(
            &tgmm_sp.formal_abi,
            &sp_binds,
            TargetSm::Sm80,
            &sp_args,
            &[buf3(Bt::F32, 4, 128, 128)],
            [plan_sp.active_ctas, 1, 1],
            [128, 1, 1],
            [1, 1, 1],
            tgmm_sp.smem_bytes,
            Some(&[]),
        )
        .unwrap();

        // GMM must enforce `offsets.dim[0] == W.dim[0] + 1` (not loose `AtLeast(2)`).
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            m: 128,
            n: 128,
            k: 128,
            groups: 2,
            uses_pdl: false,
            ..base
        };
        let gmm_spec = GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req: gmm_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let plan_g = plan_grouped_gmm_with_facts(gmm_spec, facts).unwrap().launch_plan.unwrap();
        let gmm = emit_grouped_gmm_ptx(gmm_spec).unwrap();
        let gmm_binds = vec![
            Kpb::DeviceArg(0),
            Kpb::DeviceArg(1),
            Kpb::DeviceArg(2),
            Kpb::DeviceRet(0),
            Kpb::ScalarU32(2),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(128),
        ];
        validate_stage4_launch_against_abi(
            &gmm.formal_abi,
            &gmm_binds,
            TargetSm::Sm80,
            &[buf2(Bt::Bf16, 128, 128), buf3(Bt::Bf16, 2, 128, 128), buf1(Bt::S32, 3)],
            &[buf2(Bt::Bf16, 128, 128)],
            [plan_g.active_ctas, 1, 1],
            [plan_g.threads_per_block, 1, 1],
            [1, 1, 1],
            gmm.smem_bytes,
            Some(&[]),
        )
        .unwrap();
        for bad_off in [2u64, 4u64] {
            assert!(
                validate_stage4_launch_against_abi(
                    &gmm.formal_abi,
                    &gmm_binds,
                    TargetSm::Sm80,
                    &[buf2(Bt::Bf16, 128, 128), buf3(Bt::Bf16, 2, 128, 128), buf1(Bt::S32, bad_off)],
                    &[buf2(Bt::Bf16, 128, 128)],
                    [plan_g.active_ctas, 1, 1],
                    [plan_g.threads_per_block, 1, 1],
                    [1, 1, 1],
                    gmm.smem_bytes,
                    Some(&[]),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn abi_witness_nvfp4_runtime_k_alignment_and_native_scale_extent() {
        use crate::codegen::abi::validate_stage4_launch_against_abi;
        use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};

        let base = base_stage4_req();
        let req = GemmPlanRequest {
            dtype: MmaDType::NvFp4,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            output_dtype: GemmOutputDType::Bf16,
            m: 128,
            n: 128,
            k: 256,
            persistent: false,
            uses_pdl: false,
            ..base
        };
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let plan = plan_stage4_gemm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
        let (box_m, box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);
        let grid = [128u32.div_ceil(plan.tile_n) * plan.cluster_ctas, 128u32.div_ceil(plan.tile_m), 1];
        let k = emit_stage4_gemm_ptx(spec).unwrap();
        let tma_a = derive_tma_2d_descriptor(
            128, 256, true, box_m, plan.tile_k, MmaDType::NvFp4, TargetSm::Sm100a, plan.swizzle,
        )
        .unwrap();
        let tma_b = derive_tma_2d_descriptor(
            128, 256, true, box_n, plan.tile_k, MmaDType::NvFp4, TargetSm::Sm100a, plan.swizzle,
        )
        .unwrap();
        let out_bind = if let Some(exp) = k.formal_abi.tma_expectations.iter().find(|t| t.param_index == 4) {
            let tma_out = crate::codegen::tma::derive_tma_2d_plan_with_swizzle(
                [128, 128],
                true,
                [exp.box_dim[1], exp.box_dim[0]],
                exp.data_type,
                TargetSm::Sm100a,
                Some(exp.swizzle),
            )
            .unwrap()
            .spec;
            Kpb::TmaOutput { ret_index: 0, spec: tma_out }
        } else {
            Kpb::DeviceRet(0)
        };
        let binds = vec![
            Kpb::TmaInput { arg_index: 0, spec: tma_a },
            Kpb::TmaInput { arg_index: 1, spec: tma_b },
            Kpb::DeviceArg(2),
            Kpb::DeviceArg(3),
            out_bind,
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(128),
            Kpb::ScalarU32(256),
        ];
        // Both packed U8[128,128] and native F4E2M1Fn[128,256] must require sfa/sfb [*, 16].
        let a = buf2(Bt::F4E2M1Fn, 128, 256);
        let scales = buf2(Bt::U8, 128, 16);
        let measured = crate::codegen::floor::Evidence::of(
            &k, &[a, a, scales, scales], &[buf2(Bt::Bf16, 128, 128)], &[],
        ).unwrap();
        let macs = u64::from(plan.tile_m) * u64::from(plan.tile_n) * 256
            * u64::from(grid[0]) * u64::from(grid[1]);
        assert_eq!(measured.work.macs.get(&4), Some(&macs));
        let limits = rime_facts::bounds::SkuBounds::for_sku("b200").unwrap();
        let cap = limits.tensor_macs_4.as_ref().unwrap().capacity;
        let active = rime_facts::bounds::Capacity { instances: measured.shape.ctas.into(), ..cap };
        assert!(measured.bound.terms.iter().any(|term| matches!(term.demand,
            rime_facts::bounds::Demand::Rate(cap, n) if cap == active && n == u128::from(macs)
        )));
        // The same product in two narrower tiles. Check both possible
        // selections against the launch prices and the rival's floor.
        let narrow = GemmPlanRequest { requested_tile_n: 64, ..req };
        let other = Stage4GemmSpec { req: narrow, ..spec };
        let tiled = plan_stage4_gemm_with_facts(other, facts).unwrap().launch_plan.unwrap();
        let alternate = crate::codegen::floor::Evidence::of(
            &emit_stage4_gemm_ptx(other).unwrap(), &[a, a, scales, scales], &[buf2(Bt::Bf16, 128, 128)], &[],
        ).unwrap();
        let price = |request, launch| {
            let secs = crate::codegen::cost::gemm_product_seconds(
                request, launch, &facts, false, super::hooked::Hooks::default(), false,
            ).unwrap().unwrap();
            (secs * limits.clock_mhz as f64 * 1e6).ceil() as u128
        };
        let choices = [(&measured, price(&req, &plan)), (&alternate, price(&narrow, &tiled))];
        let floors = choices.map(|(e, _)| e.bound.cycles().unwrap());
        let [first, second] = [0, 1].map(|i| choices[i].1.max(floors[i]));
        let best = usize::from(second < first);
        let choice = crate::codegen::floor::certify_choice(&choices, best).unwrap();
        assert_eq!((choice.lower, choice.price), (floors[0].min(floors[1]), first.min(second)));
        assert!(crate::codegen::floor::certify_choice(&choices, 1 - best).is_err());
        for (in_dt, in_k) in [(Bt::U8, 128u64), (Bt::F4E2M1Fn, 256u64)] {
            validate_stage4_launch_against_abi(
                &k.formal_abi,
                &binds,
                TargetSm::Sm100a,
                &[buf2(in_dt, 128, in_k), buf2(in_dt, 128, in_k), buf2(Bt::U8, 128, 16), buf2(Bt::U8, 128, 16)],
                &[buf2(Bt::Bf16, 128, 128)],
                grid,
                k.formal_abi.required_block,
                k.formal_abi.required_cluster,
                k.smem_bytes,
                Some(&[]),
            )
            .unwrap();
        }
        // Native F4E2M1Fn[128,256] with 32 scales (2x bug) must fail.
        assert!(
            validate_stage4_launch_against_abi(
                &k.formal_abi,
                &binds,
                TargetSm::Sm100a,
                &[
                    buf2(Bt::F4E2M1Fn, 128, 256),
                    buf2(Bt::F4E2M1Fn, 128, 256),
                    buf2(Bt::U8, 128, 32),
                    buf2(Bt::U8, 128, 32),
                ],
                &[buf2(Bt::Bf16, 128, 128)],
                grid,
                k.formal_abi.required_block,
                k.formal_abi.required_cluster,
                k.smem_bytes,
                Some(&[]),
            )
            .is_err()
        );
        // Runtime K=96 (U8[128,48], 6 scale bytes) would misalign/overread ld.global.u32 -> must fail.
        let tma_a96 = derive_tma_2d_descriptor(
            128, 96, true, box_m, plan.tile_k, MmaDType::NvFp4, TargetSm::Sm100a, plan.swizzle,
        )
        .unwrap();
        let tma_b96 = derive_tma_2d_descriptor(
            128, 96, true, box_n, plan.tile_k, MmaDType::NvFp4, TargetSm::Sm100a, plan.swizzle,
        )
        .unwrap();
        let mut binds96 = binds;
        binds96[0] = Kpb::TmaInput { arg_index: 0, spec: tma_a96 };
        binds96[1] = Kpb::TmaInput { arg_index: 1, spec: tma_b96 };
        binds96[7] = Kpb::ScalarU32(96);
        assert!(
            validate_stage4_launch_against_abi(
                &k.formal_abi,
                &binds96,
                TargetSm::Sm100a,
                &[buf2(Bt::U8, 128, 48), buf2(Bt::U8, 128, 48), buf2(Bt::U8, 128, 6), buf2(Bt::U8, 128, 6)],
                &[buf2(Bt::Bf16, 128, 128)],
                grid,
                k.formal_abi.required_block,
                [1, 1, 1],
                k.smem_bytes,
                Some(&[]),
            )
            .is_err()
        );
    }

    #[test]
    fn behavioral_witness_stage4_unaligned_k65_dense_and_gmm() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
            s32_bytes,
        };

        let base = base_stage4_req();
        // 1. Dense BF16 M=32, N=32, K=65 (130-byte rows -> misaligned for 16B cp.async.cg!):
        // executes REAL emitted PTX on ptx_eval (strict 16B cp.async.cg alignment assertions) vs f64.
        let m = 32usize;
        let n = 32usize;
        for k_dim in [64usize, 65usize] {
            let req = GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                m: m as u32,
                n: n as u32,
                k: k_dim as u32,
                persistent: false,
                uses_pdl: false,
                ..base
            };
            let spec = Stage4GemmSpec { target_sm: TargetSm::Sm80, req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
            let plan = plan_stage4_gemm_with_facts(spec, NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap()).unwrap().launch_plan.unwrap();
            let kern = emit_stage4_gemm_ptx(spec).unwrap();
            let a_vals: Vec<f32> = (0..m * k_dim)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)))
                .collect();
            let b_vals: Vec<f32> = (0..n * k_dim)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)))
                .collect();
            let res = run_ptx_grid(
                &kern.ptx_text,
                [(n as u32).div_ceil(plan.tile_n), (m as u32).div_ceil(plan.tile_m)],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                ],
                vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), vec![0u8; m * n * 4]],
            );
            let got = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let mut ref_acc = 0.0f64;
                    for kk in 0..k_dim {
                        ref_acc += (a_vals[r * k_dim + kk] as f64) * (b_vals[c * k_dim + kk] as f64);
                    }
                    let err = (got[r * n + c] as f64 - ref_acc).abs();
                    assert!(err < 1e-4, "dense K={k_dim} ({r},{c}): got {} ref {ref_acc}", got[r * n + c]);
                }
            }
        }

        // 2. Ragged MoE GMM with K=65 (130 B rows), GatheredRows, 2 ragged groups, and accumulate=true
        // with zero A + nonzero acc_in (proves aligned fallback, gather bounds, and explicit acc_in).
        let k_dim = 65usize;
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            gather_mode: GemmGatherMode::GatheredRows,
            output_dtype: GemmOutputDType::F32,
            accumulate: true,
            m: 32,
            n: 32,
            k: k_dim as u32,
            groups: 2,
            uses_pdl: false,
            ..base
        };
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let gmm_spec = GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req: gmm_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let plan_g = plan_grouped_gmm_with_facts(gmm_spec, facts).unwrap().launch_plan.unwrap();
        let gmm = emit_grouped_gmm_ptx(gmm_spec).unwrap();
        let a_zero = vec![0.0f32; 16 * k_dim];
        let w_vals: Vec<f32> = (0..2 * 32 * k_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 13) as f32 - 6.0) * 0.25)))
            .collect();
        let offsets = [0i32, 13, 32];
        let gather: Vec<i32> = (0..32).map(|t| (t * 3 + 1) % 16).collect();
        let acc_in: Vec<f32> = (0..32 * 32).map(|i| ((i % 23) as f32 - 11.0) * 0.5).collect();
        let res = run_ptx_grid(
            &gmm.ptx_text,
            [plan_g.active_ctas, 1],
            gmm.threads_per_block,
            gmm.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_gather", ParamVal::Buf(3)),
                ("p_acc_in", ParamVal::Buf(4)),
                ("p_out", ParamVal::Buf(5)),
                ("p_groups", ParamVal::U32(2)),
                ("p_n", ParamVal::U32(32)),
                ("p_k", ParamVal::U32(k_dim as u32)),
                ("p_m_src", ParamVal::U32(16)),
                ("p_m_out", ParamVal::U32(32)),
            ],
            vec![
                bf16_bytes(&a_zero),
                bf16_bytes(&w_vals),
                s32_bytes(&offsets),
                s32_bytes(&gather),
                f32_bytes(&acc_in),
                vec![0u8; 32 * 32 * 4],
            ],
        );
        let got = read_f32s(&res.buffers[5]);
        assert_eq!(got, acc_in, "zero-product GMM with accumulate=true must preserve acc_in exactly");
    }

    #[test]
    fn behavioral_witness_stage4_dense_f8e4m3_residual_and_accumulate() {
        use crate::codegen::abi::validate_stage4_launch_against_abi;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f32_to_bf16, f32_to_e4m3fn_satfinite,
            run_ptx_grid,
        };
        use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};

        let base = base_stage4_req();
        let (m, n, k_dim) = (32usize, 32usize, 32usize);

        // 1. `output_dtype=F8E4M3` + `epilogue=ResidualAdd` on exact 1-byte E4M3 residual buffer:
        // any 4x `ld.global.f32` read immediately trips ptx_eval's global bounds check!
        let res_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F8E4M3,
            epilogue: GemmEpilogue::ResidualAdd,
            m: m as u32,
            n: n as u32,
            k: k_dim as u32,
            persistent: false,
            uses_pdl: false,
            ..base
        };
        let res_spec = Stage4GemmSpec { target_sm: TargetSm::Sm89,
        req: res_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let res_plan = plan_stage4_gemm_with_facts(res_spec, NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap()).unwrap().launch_plan.unwrap();
        let kern_res = emit_stage4_gemm_ptx(res_spec)
        .unwrap();
        let a_vals: Vec<f32> = (0..m * k_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let b_vals: Vec<f32> = (0..n * k_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.125)))
            .collect();
        let res_bytes: Vec<u8> = (0..m * n)
            .map(|i| f32_to_e4m3fn_satfinite((((i * 7 + 1) % 15) as f32 - 7.0) * 0.5))
            .collect();
        let run_res = run_ptx_grid(
            &kern_res.ptx_text,
            [(n as u32).div_ceil(res_plan.tile_n), (m as u32).div_ceil(res_plan.tile_m)],
            kern_res.threads_per_block,
            kern_res.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_residual", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k_dim as u32)),
            ],
            vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), res_bytes.clone(), vec![0u8; m * n]],
        );
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k_dim {
                    acc += a_vals[r * k_dim + kk] * b_vals[c * k_dim + kk];
                }
                let expected = f32_to_e4m3fn_satfinite(acc + e4m3fn_to_f32(res_bytes[r * n + c]));
                assert_eq!(run_res.buffers[3][r * n + c], expected, "F8E4M3 residual mismatch at ({r},{c})");
            }
        }

        // 2. `output_dtype=F8E4M3` + `accumulate=true` binds explicit `p_acc_in` + optional alias
        // and preserves nonzero `acc_in` when `A = 0` (never silently dropped for FP8!).
        let acc_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F8E4M3,
            epilogue: GemmEpilogue::Plain,
            accumulate: true,
            m: m as u32,
            n: n as u32,
            k: k_dim as u32,
            persistent: false,
            uses_pdl: false,
            ..base
        };
        let acc_spec = Stage4GemmSpec { target_sm: TargetSm::Sm89,
        req: acc_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let acc_plan = plan_stage4_gemm_with_facts(acc_spec, NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap()).unwrap().launch_plan.unwrap();
        let acc_grid = [(n as u32).div_ceil(acc_plan.tile_n), (m as u32).div_ceil(acc_plan.tile_m), 1];
        let kern_acc = emit_stage4_gemm_ptx(acc_spec)
        .unwrap();
        let acc_binds = vec![
            Kpb::DeviceArg(0),
            Kpb::DeviceArg(1),
            Kpb::DeviceArg(2),
            Kpb::DeviceRet(0),
            Kpb::ScalarU32(m as u32),
            Kpb::ScalarU32(n as u32),
            Kpb::ScalarU32(k_dim as u32),
        ];
        // Accepts both non-aliased and aliased (arg 2 -> ret 0) explicit `p_acc_in`.
        for aliases in [&[][..], &[(2u8, 0u8)][..]] {
            validate_stage4_launch_against_abi(
                &kern_acc.formal_abi,
                &acc_binds,
                TargetSm::Sm89,
                &[buf2(Bt::Bf16, 32, 32), buf2(Bt::Bf16, 32, 32), buf2(Bt::F8E4M3Fn, 32, 32)],
                &[buf2(Bt::F8E4M3Fn, 32, 32)],
                acc_grid,
                [128, 1, 1],
                [1, 1, 1],
                kern_acc.smem_bytes,
                Some(aliases),
            )
            .unwrap();
        }
        let a_zero = vec![0.0f32; m * k_dim];
        let run_acc = run_ptx_grid(
            &kern_acc.ptx_text,
            [acc_grid[0], acc_grid[1]],
            kern_acc.threads_per_block,
            kern_acc.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_acc_in", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k_dim as u32)),
            ],
            vec![bf16_bytes(&a_zero), bf16_bytes(&b_vals), res_bytes.clone(), vec![0u8; m * n]],
        );
        assert_eq!(run_acc.buffers[3], res_bytes, "zero-product F8E4M3 accumulate=true must preserve acc_in");
    }

    #[test]
    fn behavioral_witness_stage4_tgmm_splitk_accumulate_once() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
            s32_bytes,
        };

        let base = base_stage4_req();
        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            gather_mode: GemmGatherMode::None,
            output_dtype: GemmOutputDType::F32,
            accumulate: true,
            m: 512,
            n: 32,
            k: 32,
            groups: 2,
            uses_pdl: false,
            ..base
        };
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let plan = derive_gemm_plan(req, facts).unwrap();
        let splits = plan.splits as usize;
        assert!(splits >= 2, "expected split-K tgmm, got splits={splits}");
        let kern = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80, req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
        // Its cotangent one buffer: no kernel gradient takes B in parts.
        assert!(emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80, req, b_kn: false, b_parts: 2, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).is_err());
        assert!(kern.formal_abi.zeroed_ret_indices.is_empty());
        assert_eq!(kern.formal_abi.allowed_aliases.len(), 1);
        assert!(kern.formal_abi.allowed_aliases[0].required);

        let (m_tok, n_dim, k_dim, groups) = (16usize, 32usize, 32usize, 2usize);
        let offsets = [0i32, 3, 16]; // group 0 has 3 < splits tokens; group 1 has 13 tokens
        let acc_in: Vec<f32> = (0..groups * n_dim * k_dim)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.25)
            .collect();
        let x_vals: Vec<f32> = (0..m_tok * k_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 3) % 11) as f32 - 5.0) * 0.25)))
            .collect();
        let dy_nonzero: Vec<f32> = (0..m_tok * n_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 13) as f32 - 6.0) * 0.25)))
            .collect();

        for (tag, dy_vals) in [("zero_dy", vec![0.0f32; m_tok * n_dim]), ("nonzero_dy", dy_nonzero)] {
            // Split-K `accumulate=true` aliases `p_dw` in-place onto `p_acc_in` (`Buf(3)`),
            // reducing all splits directly into `[G, N, K]` via `red.global.add.f32` so `acc_in`
            // is added exactly ONCE (never doubled!).
            let res = run_ptx_grid(
                &kern.ptx_text,
                [plan.active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_dy", ParamVal::Buf(0)),
                    ("p_x", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_acc_in", ParamVal::Buf(3)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                vec![
                    bf16_bytes(&dy_vals),
                    bf16_bytes(&x_vals),
                    s32_bytes(&offsets),
                    f32_bytes(&acc_in),
                ],
            );
            let dw_out = read_f32s(&res.buffers[3]);
            let stride_g = n_dim * k_dim;
            for g in 0..groups {
                let t0 = offsets[g] as usize;
                let t1 = offsets[g + 1] as usize;
                for r in 0..n_dim {
                    for c in 0..k_dim {
                        let got = dw_out[g * stride_g + r * k_dim + c] as f64;
                        let mut expected = acc_in[g * stride_g + r * k_dim + c] as f64;
                        for t in t0..t1 {
                            expected += (dy_vals[t * n_dim + r] as f64) * (x_vals[t * k_dim + c] as f64);
                        }
                        let err = (got - expected).abs();
                        assert!(
                            err < 1e-4,
                            "split-K tgmm ({tag}) g={g} ({r},{c}): got={got} expected={expected}"
                        );
                    }
                }
            }
        }
    }

    /// A `tgmm` kernel's operand parameters: `dY` `[rows[0], n]` (buffer 0) and `X` `[rows[1], k]` (buffer 1),
    /// each element `elem_bytes`, each its TMA map where the kernel loads it by TMA (its expectation's box), else its
    /// address.
    fn tgmm_operands(
        kernel: &GeneratedKernel,
        rows: [usize; 2],
        [n, k]: [usize; 2],
        elem_bytes: u32,
    ) -> Vec<(&'static str, crate::codegen::machine::launch::ParamVal)> {
        use crate::codegen::machine::launch::ParamVal;

        let params = &kernel.module.kernels[0].params;
        let map = |name: &str, buf: usize, rows: usize, cols: usize| {
            let index = params.iter().position(|param| param.name == name).unwrap();
            let expected = kernel.formal_abi.tma_expectations.iter()
                .find(|expected| usize::from(expected.param_index) == index)
                .unwrap_or_else(|| panic!("no map for {name}"));
            ParamVal::Tma2d {
                buf,
                rows: rows as u32,
                cols: cols as u32,
                box_rows: expected.box_dim[1],
                box_cols: expected.box_dim[0],
                elem_bytes,
            }
        };
        params.iter()
            .filter_map(|param| match param.name.as_str() {
                "tmap_a" => Some(("tmap_a", map("tmap_a", 0, rows[0], n))),
                "tmap_b" => Some(("tmap_b", map("tmap_b", 1, rows[1], k))),
                "p_dy" => Some(("p_dy", ParamVal::Buf(0))),
                "p_x" => Some(("p_x", ParamVal::Buf(1))),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_tgmm_loads_each_operand_as_it_can_behavioral_ptx_eval() {
        // Row 20208: a `tgmm`'s operand whose rows TMA cannot load as they lie (`X` 12 columns, 24 bytes a row; `dY`
        // 100, 200 bytes; rows a table gathers) is copied as it lies into its MN-major atoms by the staging threads
        // (an element at a time, or a 16-byte `cp.async` a piece), beside the other that TMA loads: every group's
        // `dY^T X` is exact past ragged bounds, an empty group, a table's entry naming no row, the operands' last
        // columns and a split of a group's rows, on Blackwell (one CTA and a pair) and on Hopper.
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
        };

        let m_tok = 200usize;
        let (m_a, m_src) = (220usize, 230usize);
        let offsets = [0i32, 37, 37, 130, 200];
        let groups = offsets.len() - 1;
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        let table = |rows: usize, step: usize, absent: usize| -> Vec<i32> {
            (0..m_tok).map(|t| if t == absent { -1 } else { ((t * step + 3) % rows) as i32 }).collect()
        };
        let (table_a, table_x) = (table(m_a, 7, 5), table(m_src, 11, 17));
        for (target_sm, n, k, gather_mode, splits, loads) in [
            (TargetSm::Sm100a, 128usize, 12usize, GemmGatherMode::None, 1u32, "_mnb"),
            (TargetSm::Sm100a, 128, 10, GemmGatherMode::None, 1, "_mnb"),
            (TargetSm::Sm100a, 128, 260, GemmGatherMode::None, 2, "_mnb"),
            (TargetSm::Sm100a, 100, 64, GemmGatherMode::None, 2, "_mna"),
            (TargetSm::Sm100a, 128, 64, GemmGatherMode::GatheredSteps, 1, "_mn"),
            (TargetSm::Sm100a, 256, 128, GemmGatherMode::GatheredSteps, 2, "_mn"),
            (TargetSm::Sm100a, 128, 64, GemmGatherMode::GatheredBoth, 1, "_mn"),
            (TargetSm::Sm90a, 128, 12, GemmGatherMode::None, 1, "_mnb"),
            (TargetSm::Sm90a, 128, 64, GemmGatherMode::GatheredSteps, 2, "_mnb"),
            (TargetSm::Sm90a, 100, 64, GemmGatherMode::GatheredRows, 1, "_mna"),
        ] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let req = test_tgmm_f32_req(m_tok, n, k, groups, gather_mode, splits);
            let spec = test_grouped_spec(target_sm, req);
            let case = format!("{target_sm:?} {n}x{k} {gather_mode:?} sp={splits}");
            let kern = emit_grouped_tgmm_ptx_with_facts(spec, facts).unwrap_or_else(|e| panic!("{case}: {e:?}"));
            let name = &kern.module.kernels[0].name;
            assert!(name.starts_with("rime_tgmm_bf16_"), "{case}: {name}");
            assert_eq!(
                kern.formal_abi.tma_expectations.len(),
                usize::from(!loads.contains('a')) + usize::from(!loads.contains('b')),
                "{case}: TMA expectation count"
            );
            if (loads.contains('a') && !(n * 2).is_multiple_of(16) && (n * 2).is_multiple_of(4))
                || (loads.contains('b') && !(k * 2).is_multiple_of(16) && (k * 2).is_multiple_of(4))
            {
                let stmts = kern.module.kernels[0].body.stmts().unwrap();
                assert!(
                    stmts.iter().any(|s| matches!(
                        s,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::CpAsync { bytes: 4 | 8, .. },
                            ..
                        }
                    )),
                    "{case}: expected 4B/8B cp.async.ca instruction"
                );
            }
            let plan = derive_gemm_plan(req, facts).unwrap();
            assert_eq!(plan.uses_tma, !loads.contains('a'), "{case}: dY by TMA");
            assert_eq!(plan.b_uses_tma, !loads.contains('b'), "{case}: X by TMA");
            let [gather_a, gather_b] = plan::tgmm_gathers(gather_mode);
            let a_rows = if gather_a { m_a } else { m_tok };
            let x_rows = if gather_b { m_src } else { m_tok };
            let (dy, x) = (draw(a_rows * n, 1), draw(x_rows * k, 2));
            let a_row = |t: usize| if gather_a { usize::try_from(table_a[t]).ok() } else { Some(t) };
            let x_row = |t: usize| if gather_b { usize::try_from(table_x[t]).ok() } else { Some(t) };
            let GridDimRule::Fixed(grid_x) = kern.formal_abi.grid_rules[0] else { panic!("{case}: a fixed grid") };
            let mut params = tgmm_operands(&kern, [a_rows, x_rows], [n, k], 2);
            params.extend([
                ("p_offsets", ParamVal::Buf(2)),
                ("p_dw", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_m_tok", ParamVal::U32(m_tok as u32)),
                ("p_m_src", ParamVal::U32(x_rows as u32)),
            ]);
            if gather_a {
                params.extend([("p_gather_a", ParamVal::Buf(4)), ("p_m_a", ParamVal::U32(m_a as u32))]);
            }
            if gather_b {
                params.push(("p_gather", ParamVal::Buf(5)));
            }
            let res = run_ptx_grid(
                &kern.ptx_text,
                [grid_x, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &params,
                vec![
                    bf16_bytes(&dy),
                    bf16_bytes(&x),
                    s32_bytes(&offsets),
                    f32_bytes(&vec![0.0f32; groups * n * k]),
                    s32_bytes(&table_a),
                    s32_bytes(&table_x),
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for g in 0..groups {
                let (t0, t1) = (offsets[g] as usize, offsets[g + 1] as usize);
                for r in (0..n).step_by(3) {
                    for c in 0..k {
                        let want: f64 = (t0..t1)
                            .filter_map(|t| Some(f64::from(dy[a_row(t)? * n + r]) * f64::from(x[x_row(t)? * k + c])))
                            .sum();
                        let got = f64::from(out[(g * n + r) * k + c]);
                        assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{case} g={g} ({r},{c}): {got} != {want}");
                    }
                }
            }
        }
    }

    fn test_tgmm_f32_req(
        m_tok: usize,
        n: usize,
        k: usize,
        groups: usize,
        gather_mode: GemmGatherMode,
        splits: u32,
    ) -> GemmPlanRequest {
        GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            output_dtype: GemmOutputDType::F32,
            gather_mode,
            m: m_tok as u32,
            n: n as u32,
            k: k as u32,
            groups: groups as u32,
            uses_pdl: false,
            requested_splits: splits,
            ..base_stage4_req()
        }
    }

    fn test_grouped_spec(
        target_sm: TargetSm,
        req: GemmPlanRequest,
    ) -> GroupedGemmSpec {
        GroupedGemmSpec {
            target_sm,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        }
    }

    fn assert_mn_major_tgmm_cases(target_sm: TargetSm, tag: &str, cases: &[(usize, usize, u32)]) {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
        };
        let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
        facts.multiprocessors = 2;
        let m_tok = 200usize;
        let offsets = [0i32, 37, 37, 130, 200];
        let groups = offsets.len() - 1;
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        for &(n_dim, k_dim, splits) in cases {
            let req = test_tgmm_f32_req(m_tok, n_dim, k_dim, groups, GemmGatherMode::None, splits);
            let spec = test_grouped_spec(target_sm, req);
            let kern = emit_grouped_tgmm_ptx_with_facts(spec, facts).unwrap();
            let plan = plan_grouped_tgmm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
            let tile_k = plan.tile_k;
            let boxes = [kern.formal_abi.tma_expectations[0].box_dim, kern.formal_abi.tma_expectations[1].box_dim];
            assert_eq!([boxes[0][1], boxes[1][1]], [tile_k, tile_k], "{tag} {n_dim}x{k_dim}: {boxes:?}");
            let (dy, x) = (draw(m_tok * n_dim, 1), draw(m_tok * k_dim, 2));
            let res = run_ptx_grid(
                &kern.ptx_text,
                [plan.active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    &tgmm_operands(&kern, [m_tok; 2], [n_dim, k_dim], 2)[..],
                    &[
                        ("p_offsets", ParamVal::Buf(2)),
                        ("p_dw", ParamVal::Buf(3)),
                        ("p_groups", ParamVal::U32(groups as u32)),
                        ("p_n", ParamVal::U32(n_dim as u32)),
                        ("p_k", ParamVal::U32(k_dim as u32)),
                        ("p_m_tok", ParamVal::U32(m_tok as u32)),
                        ("p_m_src", ParamVal::U32(m_tok as u32)),
                    ][..],
                ]
                .concat(),
                vec![
                    bf16_bytes(&dy),
                    bf16_bytes(&x),
                    s32_bytes(&offsets),
                    f32_bytes(&vec![0.0f32; groups * n_dim * k_dim]),
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for g in 0..groups {
                let (t0, t1) = (offsets[g] as usize, offsets[g + 1] as usize);
                for r in (0..n_dim).step_by(7) {
                    for c in (0..k_dim).step_by(5) {
                        let want: f64 = (t0..t1).map(|t| dy[t * n_dim + r] as f64 * x[t * k_dim + c] as f64).sum();
                        let got = out[(g * n_dim + r) * k_dim + c] as f64;
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "{tag} MN-major tgmm {n_dim}x{k_dim} sp={splits} g={g} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_blackwell_tgmm_loads_its_rows_as_they_lie_and_zeroes_each_steps_rows_past_its_part_behavioral_ptx_eval() {
        // Row 20063: an unscaled `tgmm` whose rows `dY [T, N]` and `X [T, K]` lie whole 16-byte pieces apart loads
        // them by TMA as they lie (`TgmmLoads::MnMajor`: its tensor maps' boxes `tile_k` rows deep), and each step's
        // rows past its part of the group are zeroed: every group's `dY^T X` is exact past ragged bounds, an empty
        // group, the operand's last row and a split of a group's rows, over one atom of `X` and two of `dY`, on one
        // CTA and on a pair (a cluster of two, each loading its half of the tile's columns).
        assert_mn_major_tgmm_cases(
            TargetSm::Sm100a,
            "Blackwell",
            &[(128, 64, 1), (128, 128, 2), (256, 128, 1), (256, 128, 2)],
        );
    }

    #[test]
    fn a_hooked_tgmm_stages_mn_major_and_keeps_tma_on_unhooked_operand_behavioral_ptx_eval() {
        use crate::codegen::gemm::grouped::emit_grouped_tgmm_ptx_called;
        use crate::codegen::gemm::hooked::{Hooks, Read, Stored};
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
        };

        let mut b = Builder::new(1);
        let x_lane = b.lane(0).unwrap();
        let inv = b.side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Broadcast }).unwrap();
        let w = b.side(Dtype::F32, Index { group: false, row: Axis::Broadcast, col: Axis::EACH }).unwrap();
        let scaled = b.binary(Binary::Mul, x_lane, inv).unwrap();
        let normed = b.binary(Binary::Mul, scaled, w).unwrap();
        b.output(normed, Dtype::Bf16).unwrap();
        let prog = b.finish().unwrap();

        let m_tok = 96usize;
        let offsets = [0i32, 29, 29, 96];
        let groups = offsets.len() - 1;
        let draw_bf16 = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };

        for (target_sm, hook_a, n_dim, k_dim) in [
            (TargetSm::Sm100a, true, 132usize, 64usize),
            (TargetSm::Sm100a, false, 128usize, 68usize),
            (TargetSm::Sm90a, true, 132usize, 64usize),
        ] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let req = test_tgmm_f32_req(m_tok, n_dim, k_dim, groups, GemmGatherMode::None, 1);
            let spec = test_grouped_spec(target_sm, req);
            let read = Read { stored: Stored::Elements(MmaDType::Bf16), program: &prog };
            let hooks = if hook_a {
                Hooks { a: Some(read), ..Hooks::default() }
            } else {
                Hooks { b: Some(read), ..Hooks::default() }
            };
            let kern = emit_grouped_tgmm_ptx_called(spec, facts, hooks).unwrap();
            assert_eq!(kern.formal_abi.tma_expectations.len(), 1, "{target_sm:?} hook_a={hook_a}");
            assert_eq!(
                kern.formal_abi.tma_expectations[0].param_index,
                if hook_a { 1 } else { 0 },
                "{target_sm:?} hook_a={hook_a}"
            );
            let plan = super::plan::derive_gemm_plan_for_b(req, facts, false, hooks.reads()).unwrap();

            let (dy, x) = (draw_bf16(m_tok * n_dim, 1), draw_bf16(m_tok * k_dim, 2));
            let inv_vals: Vec<f32> = (0..m_tok).map(|t| 0.5 + 0.01 * (t % 17) as f32).collect();
            let hooked_cols = if hook_a { n_dim } else { k_dim };
            let w_vals: Vec<f32> = (0..hooked_cols).map(|c| 0.75 + 0.02 * (c % 11) as f32).collect();
            let side_pfx = if hook_a { "p_hook_a" } else { "p_hook_b" };
            let res = run_ptx_grid(
                &kern.ptx_text,
                [plan.active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    &tgmm_operands(&kern, [m_tok; 2], [n_dim, k_dim], 2)[..],
                    &[
                        ("p_offsets", ParamVal::Buf(2)),
                        ("p_dw", ParamVal::Buf(3)),
                        (&format!("{side_pfx}0"), ParamVal::Buf(4)),
                        (&format!("{side_pfx}1"), ParamVal::Buf(5)),
                        ("p_groups", ParamVal::U32(groups as u32)),
                        ("p_n", ParamVal::U32(n_dim as u32)),
                        ("p_k", ParamVal::U32(k_dim as u32)),
                        ("p_m_tok", ParamVal::U32(m_tok as u32)),
                        ("p_m_src", ParamVal::U32(m_tok as u32)),
                    ][..],
                ]
                .concat(),
                vec![
                    bf16_bytes(&dy),
                    bf16_bytes(&x),
                    s32_bytes(&offsets),
                    f32_bytes(&vec![0.0f32; groups * n_dim * k_dim]),
                    f32_bytes(&inv_vals),
                    f32_bytes(&w_vals),
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for g in 0..groups {
                let (t0, t1) = (offsets[g] as usize, offsets[g + 1] as usize);
                for r in (0..n_dim).step_by(7) {
                    for c in (0..k_dim).step_by(5) {
                        let want: f64 = (t0..t1)
                            .map(|t| {
                                let a = if hook_a {
                                    bf16_to_f32(f32_to_bf16(dy[t * n_dim + r] * inv_vals[t] * w_vals[r]))
                                } else {
                                    dy[t * n_dim + r]
                                };
                                let b = if hook_a {
                                    x[t * k_dim + c]
                                } else {
                                    bf16_to_f32(f32_to_bf16(x[t * k_dim + c] * inv_vals[t] * w_vals[c]))
                                };
                                a as f64 * b as f64
                            })
                            .sum();
                        let got = out[(g * n_dim + r) * k_dim + c] as f64;
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "hooked MN-major tgmm {target_sm:?} hook_a={hook_a} g={g} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_direct_grid_can_fill_a_wave_even_when_fp32_scratch_uses_wider_tiles() {
        let target_sm = TargetSm::Sm90a;
        let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
        for (m, k, n) in [(128, 4096, 6144), (256, 12288, 4096)] {
            let spec = Stage4GemmSpec {
                target_sm, req: GemmPlanRequest { m, n, k, ..base_stage4_req() },
                b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let hooks = Hooks::default();
            let direct = plan_stage4_gemm_hooked(spec, facts, hooks).unwrap().launch_plan.unwrap();
            let ctas = m.div_ceil(direct.tile_m) * n.div_ceil(direct.tile_n) * direct.cluster_ctas.max(1);
            assert!(
                ctas <= facts.multiprocessors && 2 * ctas > facts.multiprocessors,
                "H100 {m}x{k}x{n}: ctas={ctas} sms={} plan={direct:?}",
                facts.multiprocessors
            );
            let auto_pair = plan_stage4_gemm_pair(spec, facts, hooks).unwrap();
            assert!(
                auto_pair.as_ref().is_none_or(|p| !p.zero_scratch),
                "H100 {m}x{k}x{n}: wave-filling direct grid must never emit atomic+memset split pair",
            );
            let pinned = Stage4GemmSpec { req: GemmPlanRequest { requested_splits: 2, ..spec.req }, ..spec };
            let pair = plan_stage4_gemm_pair(pinned, facts, hooks).unwrap().unwrap();
            assert_eq!(pair.sums.launch_plan.unwrap().splits, 2);
        }
        // Cover a persistent split with the two consumer warpgroups
        // alternating between tiles and bulk reductions at the output.
        let req = GemmPlanRequest {
            m: 128, n: 6144, k: 4096, output_dtype: GemmOutputDType::F32,
            requested_tile_m: 64, requested_tile_n: 256, requested_tile_k: 128,
            requested_splits: 8, ..base_stage4_req()
        };
        emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm, req, b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false, round_pre_act: false,
        }).unwrap();
    }

    /// A bf16 product of 64 rows by 2048 columns over a depth of 4096 is 16 tiles on a B300's 148 processors: its kernel
    /// cannot add parts of the depth into a bf16 output, so the depth splits through FP32 sums a finish takes the
    /// output from, both launches planned as they are emitted; and an epilogue's program, which takes the depth whole in
    /// one launch, runs in the finish. A product of 16384 rows fills the device whole, one asking for its depth whole takes
    /// it so, and an FP32 output without an epilogue adds its parts itself.
    #[test]
    fn a_narrow_product_splits_its_depth_through_fp32_sums_a_finish_takes() {
        use crate::codegen::hooks::{Builder, Dtype, Unary};
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let narrow = GemmPlanRequest { m: 64, n: 2048, k: 32768, epilogue: GemmEpilogue::Silu, ..base_stage4_req() };
        let spec = |req| Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let mut b = Builder::new(1);
        let lane = b.lane(0).unwrap();
        let act = b.unary(Unary::Silu, lane).unwrap();
        b.output(act, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();
        let hooked = Hooks { epilogue: Some(&program), ..Hooks::default() };
        for (req, hooks) in [(narrow, Hooks::default()), (GemmPlanRequest { epilogue: GemmEpilogue::Plain, ..narrow }, hooked)] {
            let planned = plan_stage4_gemm_pair(spec(req), b300, hooks).unwrap().expect("a split pair");
            let emitted = emit_stage4_gemm_pair(spec(req), b300, hooks).unwrap().expect("a split pair");
            let splits = planned.sums.launch_plan.unwrap().splits;
            assert!(splits > 1, "{:?}", planned.sums.launch_plan);
            assert_planned_gemm_matches_emitted("sums", &planned.sums, &emitted.sums);
            assert_planned_gemm_matches_emitted("finish", &planned.finish, &emitted.finish);
            let planes = if emitted.zero_scratch { 1 } else { u64::from(splits) };
            assert_eq!(emitted.scratch_bytes, planes * 64 * 2048 * 4);
        }
        for req in [
            GemmPlanRequest { m: 16384, n: 4096, ..narrow },
            GemmPlanRequest { requested_splits: 1, ..narrow },
        ] {
            assert!(plan_stage4_gemm_pair(spec(req), b300, Hooks::default()).unwrap().is_none(), "{req:?}");
        }
        let plain_f32 = GemmPlanRequest { output_dtype: GemmOutputDType::F32, epilogue: GemmEpilogue::Plain, ..narrow };
        assert!(
            plan_stage4_gemm_pair(spec(plain_f32), b300, Hooks::default())
                .unwrap()
                .is_none_or(|p| p.pair_mode() == crate::codegen::cost::PairMode::Ordered),
            "plain F32 must never emit an atomic split pair"
        );
    }

    /// A split pair's two launches run (row: two-launch split-K): a bf16 product of 128 rows by 128 columns over a depth of
    /// 256 in two parts whose FP32 sums add into a buffer of zeros, then their finish: a SwiGLU pair rounded to bf16
    /// before its activation, and a biased output scaled by B's columns and added to the bf16 output it accumulates into.
    /// Each output is the whole product's.
    #[test]
    fn a_split_pairs_finish_takes_the_epilogue_from_its_parts_sums_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, run_ptx_grid_3d,
        };
        use crate::codegen::tma::BufferDType;

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let (m, n, k) = (128usize, 128usize, 256usize);
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count).map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.0625))).collect()
        };
        let (a, b) = (draw(m * k, 1), draw(n * k, 2));
        let sum = |r: usize, c: usize| -> f64 { (0..k).map(|p| f64::from(a[r * k + p]) * f64::from(b[c * k + p])).sum() };
        let bf16 = |value: f64| f64::from(bf16_to_f32(f32_to_bf16(value as f32)));
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let (bias, column_scales) = (draw(n, 3), draw(n, 4));
        for gated in [true, false] {
            let req = GemmPlanRequest {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                epilogue: if gated { GemmEpilogue::SwigluPacked } else { GemmEpilogue::Bias },
                accumulate: !gated,
                persistent: false,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 64,
                requested_tile_k: 64,
                requested_stages: 2,
                requested_splits: 2,
                ..base_stage4_req()
            };
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm100a,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales { has_b_column_scales: !gated, ..GemmEpilogueScales::default() },
                input_tiled_scales: false,
                round_pre_act: gated,
            };
            let pair = emit_stage4_gemm_pair(spec, facts, Hooks::default()).unwrap().expect("a split pair");
            let out_n = if gated { n / 2 } else { n };
            let acc_in = draw(m * out_n, 5);
            let operands = [buf2(BufferDType::Bf16, m as u64, k as u64), buf2(BufferDType::Bf16, n as u64, k as u64)];
            let sums = &pair.sums;
            let grid = sums.formal_abi.eval_launch(TargetSm::Sm100a, &operands, &[], &[], None).unwrap().grid();
            assert_eq!(grid[2], 2, "{grid:?}");
            let params: Vec<(&str, ParamVal)> = sums.module.kernels[0].params.iter().enumerate()
                .map(|(index, param)| {
                    let tma = |buf: usize, rows: usize| {
                        let expected = sums.formal_abi.tma_expectations.iter()
                            .find(|expected| usize::from(expected.param_index) == index)
                            .unwrap_or_else(|| panic!("no map for {}", param.name));
                        ParamVal::Tma2d {
                            buf,
                            rows: rows as u32,
                            cols: k as u32,
                            box_rows: expected.box_dim[1],
                            box_cols: expected.box_dim[0],
                            elem_bytes: 2,
                        }
                    };
                    let bound = match param.name.as_str() {
                        "tmap_a" => tma(0, m),
                        "tmap_b" => tma(1, n),
                        "p_out" => ParamVal::Buf(2),
                        "p_m" => ParamVal::U32(m as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("unexpected sums parameter {other}"),
                    };
                    (param.name.as_str(), bound)
                })
                .collect();
            let summed = run_ptx_grid_3d(
                &sums.ptx_text,
                grid,
                sums.threads_per_block,
                sums.smem_bytes,
                &params,
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
            );
            let finish = &pair.finish;
            let mut arguments = operands.to_vec();
            if !gated {
                arguments.extend([buf1(BufferDType::F32, n as u64), buf1(BufferDType::F32, n as u64)]);
                arguments.push(buf2(BufferDType::Bf16, m as u64, out_n as u64));
            }
            let output = [buf2(BufferDType::Bf16, m as u64, out_n as u64)];
            let grid = finish.formal_abi.eval_launch(TargetSm::Sm100a, &arguments, &output, &[], None).unwrap().grid();
            let params: Vec<(&str, ParamVal)> = finish.module.kernels[0].params.iter()
                .map(|param| {
                    let bound = match param.name.as_str() {
                        "p_sums" => ParamVal::Buf(0),
                        "p_out" => ParamVal::Buf(1),
                        "p_b_col_scales" => ParamVal::Buf(2),
                        "p_bias" => ParamVal::Buf(3),
                        "p_acc_in" => ParamVal::Buf(4),
                        "p_m" => ParamVal::U32(m as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("unexpected finish parameter {other}"),
                    };
                    (param.name.as_str(), bound)
                })
                .collect();
            let finished = run_ptx_grid_3d(
                &finish.ptx_text,
                grid,
                finish.threads_per_block,
                finish.smem_bytes,
                &params,
                vec![
                    summed.buffers[2].clone(),
                    vec![0u8; m * out_n * 2],
                    f32_bytes(&column_scales),
                    f32_bytes(&bias),
                    bf16_bytes(&acc_in),
                ],
            );
            let out = read_bf16s(&finished.buffers[1]);
            for r in 0..m {
                for c in 0..out_n {
                    let want = if gated {
                        let (gate, up) = (bf16(sum(r, c)), bf16(sum(r, c + out_n)));
                        bf16(bf16(silu(gate)) * up)
                    } else {
                        let scaled = sum(r, c) * f64::from(column_scales[c]) + f64::from(bias[c]);
                        bf16(scaled + f64::from(acc_in[r * out_n + c]))
                    };
                    let got = f64::from(out[r * out_n + c]);
                    assert!((got - want).abs() <= 1e-2 * want.abs().max(1.0), "{gated} ({r}, {c}): {got} != {want}");
                }
            }
        }
    }

    /// A split pair's finish quantizes its output's blocks as the whole kernel does: a product of 128 rows by 128 columns
    /// over a depth of 256, MXFP8 or NVFP4 out, its scales in rows or in Blackwell's tiles, its two parts' FP32 sums (exact:
    /// sixteenths of sixteenths) through a finish whose warps quantize each block, and the depth taken whole by one launch.
    /// Their codes and scales are the same bytes.
    #[test]
    fn a_split_pairs_finish_quantizes_its_blocks_as_the_whole_product_does_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, run_ptx_grid_3d};
        use crate::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let (m, n, k) = (128usize, 128usize, 256usize);
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count).map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.0625))).collect()
        };
        let (a, b) = (draw(m * k, 1), draw(n * k, 2));
        let operands = [buf2(BufferDType::Bf16, m as u64, k as u64), buf2(BufferDType::Bf16, n as u64, k as u64)];
        // Every launch's buffers: A, B, the FP32 sums, the codes and the scales.
        let (sums_at, codes_at, scales_at) = (2usize, 3usize, 4usize);
        for output_dtype in [GemmOutputDType::MxFp8, GemmOutputDType::NvFp4] {
            for tiled_scales in [false, true] {
                let fp4 = output_dtype == GemmOutputDType::NvFp4;
                let block = if fp4 { 16 } else { 32 };
                let (code_cols, scale_cols) = (if fp4 { n / 2 } else { n }, n / block);
                let codes = buf2(BufferDType::U8, m as u64, code_cols as u64);
                let scale_dtype = if fp4 { BufferDType::F8E4M3Fn } else { BufferDType::F8E8M0Fnu };
                let scales = if tiled_scales {
                    BufferContract { dtype: scale_dtype, rank: 4, dims: [(m / 128) as u64, (n / (4 * block)) as u64, 32, 16, 1] }
                } else {
                    buf2(scale_dtype, m as u64, scale_cols as u64)
                };
                let spec = |requested_splits| Stage4GemmSpec {
                    target_sm: TargetSm::Sm100a,
                    req: GemmPlanRequest {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        output_dtype,
                        tiled_scales,
                        persistent: false,
                        uses_pdl: false,
                        requested_tile_m: 128,
                        requested_tile_n: 64,
                        requested_tile_k: 64,
                        requested_stages: 2,
                        requested_splits,
                        ..base_stage4_req()
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                if output_dtype == GemmOutputDType::MxFp8 && !tiled_scales {
                    // A 16-column tile cannot quantize a 32-column
                    // block alone. The finish sees every column.
                    let mut automatic = spec(0);
                    automatic.req.requested_tile_n = 16;
                    for (depth, tile) in [(4096, 64), (256, 0)] {
                        automatic.req.k = depth;
                        automatic.req.requested_tile_k = tile;
                        assert!(plan_stage4_gemm_with_facts(automatic, facts).is_err());
                        emit_stage4_gemm_pair(automatic, facts, Hooks::default()).unwrap().unwrap();
                    }
                }
                // A launch of `kernel` over `buffers`, its parameters bound by name (`out`, the buffer its `p_out` is).
                let run = |kernel: &GeneratedKernel, rets: &[BufferContract], out: usize, buffers: Vec<Vec<u8>>| {
                    // An NVFP4 output's tensor scale, 1, its one free scalar.
                    let free: Vec<KernelParamBinding> = kernel.module.kernels[0].params.iter()
                        .filter(|param| param.name == "p_out_tscale")
                        .map(|_| KernelParamBinding::ScalarF32Bits(1.0f32.to_bits()))
                        .collect();
                    let grid = kernel.formal_abi.eval_launch(TargetSm::Sm100a, &operands, rets, &free, None).unwrap().grid();
                    let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter().enumerate()
                        .map(|(index, param)| {
                            let tma = |buf: usize, rows: usize| {
                                let expected = kernel.formal_abi.tma_expectations.iter()
                                    .find(|expected| usize::from(expected.param_index) == index)
                                    .unwrap_or_else(|| panic!("no map for {}", param.name));
                                ParamVal::Tma2d {
                                    buf,
                                    rows: rows as u32,
                                    cols: k as u32,
                                    box_rows: expected.box_dim[1],
                                    box_cols: expected.box_dim[0],
                                    elem_bytes: 2,
                                }
                            };
                            let bound = match param.name.as_str() {
                                "tmap_a" => tma(0, m),
                                "tmap_b" => tma(1, n),
                                "p_sums" => ParamVal::Buf(sums_at),
                                "p_out" => ParamVal::Buf(out),
                                "p_out_scales" => ParamVal::Buf(scales_at),
                                "p_out_tscale" => ParamVal::F32(1.0),
                                "p_m" => ParamVal::U32(m as u32),
                                "p_n" => ParamVal::U32(n as u32),
                                "p_k" => ParamVal::U32(k as u32),
                                other => panic!("unexpected parameter {other}"),
                            };
                            (param.name.as_str(), bound)
                        })
                        .collect();
                    run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &params, buffers)
                };
                let fresh = |sums: Vec<u8>| {
                    vec![bf16_bytes(&a), bf16_bytes(&b), sums, vec![0u8; m * code_cols], vec![0u8; m * scale_cols]]
                };
                assert!(plan_stage4_gemm_pair(spec(1), facts, Hooks::default()).unwrap().is_none());
                let whole = emit_stage4_gemm_ptx_with_facts(spec(1), facts).unwrap();
                let alone = run(&whole, &[codes, scales], codes_at, fresh(Vec::new()));
                let pair = emit_stage4_gemm_pair(spec(2), facts, Hooks::default()).unwrap().expect("a split pair");
                let summed = run(&pair.sums, &[], sums_at, fresh(vec![0u8; m * n * 4]));
                let finished = run(&pair.finish, &[codes, scales], codes_at, fresh(summed.buffers[sums_at].clone()));
                let label = format!("{output_dtype:?} tiled={tiled_scales}");
                assert_eq!(finished.buffers[codes_at], alone.buffers[codes_at], "{label}: codes");
                assert_eq!(finished.buffers[scales_at], alone.buffers[scales_at], "{label}: scales");
                assert!(alone.buffers[scales_at].iter().any(|scale| *scale != 0), "{label}: no scale was stored");
            }
            // Wide N=512 on Sm103a reaches `grid.y = 2` exact-count quantized finish (`col_blocks > 1`).
            let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let wide_pair = emit_stage4_gemm_pair(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req: GemmPlanRequest {
                        m: 128,
                        n: 512,
                        k: 256,
                        output_dtype,
                        tiled_scales: false,
                        persistent: false,
                        uses_pdl: false,
                        requested_tile_m: 128,
                        requested_tile_n: 64,
                        requested_tile_k: 64,
                        requested_stages: 2,
                        requested_splits: 2,
                        ..base_stage4_req()
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                sm103,
                Hooks::default(),
            )
            .unwrap()
            .expect("wide quantized split pair");
            assert_eq!(wide_pair.finish.formal_abi.grid_rules[1], crate::codegen::abi::GridDimRule::Fixed(2));
        }
    }

    #[test]
    fn ordered_split_pair_reduces_planes_deterministically_without_memset_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid_3d,
        };
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let make = |sm, m, n, k, out_dt, ep, splits| Stage4GemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                m,
                n,
                k,
                output_dtype: out_dt,
                epilogue: ep,
                persistent: true,
                uses_pdl: false,
                requested_splits: splits,
                ..base_stage4_req()
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };

        // 1. Underfilled H100 shapes admit ordered partial-plane SplitPair under deterministic=true
        //    (explicit `K=256/tile64=4` lifting the `k_tiles >= 8` cliff, plus automatic selection on
        //    deeper BF16 and plain F32), with zero memset and zero atomics; explicit
        //    `requested_splits=1` stays unsplit.
        let p256 = emit_stage4_gemm_pair_for(
            make(TargetSm::Sm90a, 256, 384, 256, GemmOutputDType::Bf16, GemmEpilogue::Plain, 4),
            h100,
            Hooks::default(),
            true,
        )
        .unwrap()
        .expect("256x384x256 H100 deterministic requested_splits=4 must emit ordered SplitPair");
        let assert_no_atomics = |k: &GeneratedKernel| {
            let stmts = k.module.kernels[0].body.stmts().expect("typed sums PTX");
            assert!(
                !stmts.iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::RedGlobal { .. }
                            | crate::codegen::inst::PtxInst::TmaReduceAdd { .. },
                        ..
                    }
                )),
                "ordered sums must emit zero atomics or TMA reductions"
            );
        };
        assert!(
            !p256.zero_scratch
                && !p256.sums.formal_abi.scratch_specs[0].needs_initialized
                && p256.sums.formal_abi.scratch_specs[0].unique_writes
        );
        assert_no_atomics(&p256.sums);
        assert_eq!(p256.scratch_bytes, 4 * 256 * 384 * 4);

        // Distinct split counts (`sp3` vs `sp4`) and pinned Hopper stage counts (`stages=2` vs
        // `stages=3` when each CTA runs >= 3 single-step work items) must emit distinct symbols
        // and honor valid pinned `requested_stages=3` instead of capping Hopper at 2.
        let mut h100_4sm = h100;
        h100_4sm.multiprocessors = 4;
        let sym_spec = |splits, stages| {
            let base = make(TargetSm::Sm90a, 256, 384, 256, GemmOutputDType::Bf16, GemmEpilogue::Plain, splits);
            Stage4GemmSpec {
                req: GemmPlanRequest {
                    requested_tile_m: 64,
                    requested_tile_n: 64,
                    requested_tile_k: 64,
                    requested_stages: stages,
                    ..base.req
                },
                ..base
            }
        };
        let p_sp3 = plan_stage4_gemm_pair_for(sym_spec(3, 2), h100_4sm, Hooks::default(), true)
            .unwrap()
            .expect("sp3 ordered pair");
        let p_sp4_st2 = plan_stage4_gemm_pair_for(sym_spec(4, 2), h100_4sm, Hooks::default(), true)
            .unwrap()
            .expect("sp4 st2 ordered pair");
        let p_sp4_st3_plan = plan_stage4_gemm_pair_for(sym_spec(4, 3), h100_4sm, Hooks::default(), true)
            .unwrap()
            .expect("Hopper max_steps=1 with max_cta_steps>=3 must honor pinned requested_stages=3");
        assert_eq!(p_sp4_st3_plan.sums.launch_plan.unwrap().stages, 3);
        assert_ne!(p_sp3.sums.kernel_name, p_sp4_st2.sums.kernel_name);
        assert_ne!(p_sp4_st2.sums.kernel_name, p_sp4_st3_plan.sums.kernel_name);
        let p_sp4_st3_emit = emit_stage4_gemm_pair_for(sym_spec(4, 3), h100_4sm, Hooks::default(), true)
            .unwrap()
            .expect("Hopper max_steps=1 stages=3 must pass protocol audit");
        assert_eq!(p_sp4_st3_emit.sums.module.kernels[0].name, p_sp4_st3_plan.sums.kernel_name);

        let p8192 = plan_stage4_gemm_pair_for(
            make(TargetSm::Sm90a, 128, 128, 8192, GemmOutputDType::Bf16, GemmEpilogue::Plain, 0),
            h100,
            Hooks::default(),
            true,
        )
        .unwrap()
        .expect("128x128x8192 H100 deterministic must auto-select ordered SplitPair");
        assert!(!p8192.zero_scratch);

        let p64 = emit_stage4_gemm_pair_for(
            make(TargetSm::Sm90a, 64, 128, 8192, GemmOutputDType::Bf16, GemmEpilogue::Plain, 0),
            h100,
            Hooks::default(),
            true,
        )
        .unwrap()
        .expect("64x128x8192 H100 deterministic must select ordered SplitPair");
        assert!(!p64.zero_scratch);
        let p64_splits = p64.scratch_bytes / (64 * 128 * 4);
        assert!(p64_splits > 1 && p64.scratch_bytes == p64_splits * 64 * 128 * 4);

        let pf32 = plan_stage4_gemm_pair_for(
            make(TargetSm::Sm90a, 64, 128, 8192, GemmOutputDType::F32, GemmEpilogue::Plain, 0),
            h100,
            Hooks::default(),
            true,
        )
        .unwrap()
        .expect("plain F32 under deterministic=true must also admit ordered SplitPair");
        assert!(!pf32.zero_scratch);
        assert!(
            plan_stage4_gemm_pair_for(
                make(TargetSm::Sm90a, 64, 128, 8192, GemmOutputDType::Bf16, GemmEpilogue::Plain, 1),
                h100,
                Hooks::default(),
                true,
            )
            .unwrap()
            .is_none(),
            "explicit requested_splits=1 must remain unsplit under deterministic=true",
        );

        // 2. End-to-end PTX evaluation on BOTH Hopper (Sm90a) and Blackwell (Sm100a) with DIRTY
        //    non-zero scratch (proving zero-memset soundness across normal splits AND oversplit
        //    empty splits `S=4 > k_tiles=2`), covering plain F32, plain BF16 (vec4), and SwiGLU.
        for sm in [TargetSm::Sm90a, TargetSm::Sm100a] {
            let mut facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            facts.multiprocessors = 4;
            let run_ordered = |kernel: &GeneratedKernel, m: usize, n: usize, k: usize, out_idx: usize, acc_idx: Option<usize>, bufs: Vec<Vec<u8>>| {
                let grid = [
                    match kernel.formal_abi.grid_rules[0] {
                        crate::codegen::abi::GridDimRule::Fixed(v) => v,
                        _ => m as u32,
                    },
                    match kernel.formal_abi.grid_rules[1] {
                        crate::codegen::abi::GridDimRule::Fixed(v) => v,
                        _ => 1,
                    },
                    match kernel.formal_abi.grid_rules[2] {
                        crate::codegen::abi::GridDimRule::Fixed(v) => v,
                        _ => 1,
                    },
                ];
                let params: Vec<(&str, ParamVal)> = kernel
                    .module
                    .kernels[0]
                    .params
                    .iter()
                    .enumerate()
                    .map(|(index, p)| {
                        let val = match p.name.as_str() {
                            "tmap_a" => tma_in_bound(kernel, index, 0, m as u32, k as u32, 2),
                            "tmap_b" => tma_in_bound(kernel, index, 1, n as u32, k as u32, 2),
                            "p_sums" => ParamVal::Buf(2),
                            "p_acc_in" => ParamVal::Buf(acc_idx.expect("acc_idx")),
                            "p_out" => ParamVal::Buf(out_idx),
                            "p_m" => ParamVal::U32(m as u32),
                            "p_n" => ParamVal::U32(n as u32),
                            "p_k" => ParamVal::U32(k as u32),
                            other => panic!("unexpected param {other}"),
                        };
                        (p.name.as_str(), val)
                    })
                    .collect();
                run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &params, bufs)
            };

            let assert_has_v4_store = |k: &GeneratedKernel| {
                let stmts = k.module.kernels[0].body.stmts().expect("typed sums PTX");
                assert!(
                    stmts.iter().any(|s| matches!(
                        s,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::Store {
                                space: crate::codegen::inst::Space::Global,
                                src,
                                ..
                            },
                            ..
                        } if src.len() == 4
                    )),
                    "Hopper ordered sums must coalesce into 16B st.global.v4.b32"
                );
            };
            let cancel_inputs = |m: usize, n: usize, k: usize| {
                let mut a = vec![0.0f32; m * k];
                let mut b = vec![0.0f32; n * k];
                for r in 0..m {
                    a[r * k] = 4096.0;
                    a[r * k + 64] = 1.0;
                    a[r * k + 128] = -4096.0;
                    a[r * k + 192] = 1.0;
                }
                for c in 0..n {
                    b[c * k] = 4096.0;
                    b[c * k + 64] = 1.0;
                    b[c * k + 128] = 4096.0;
                    b[c * k + 192] = 1.0;
                }
                (bf16_bytes(&a), bf16_bytes(&b))
            };

            // 0. Pinned Hopper 2×1 cluster B-multicast ordered split pair (`M=512, N=64, K=256`,
            //    `tile=256×64×64`, `S=4`, `stages=3` -> 8 work items across 2 clusters = 4 steps/cluster):
            //    must admit `stages=3` (cluster stride = `active_ctas / cluster_ctas = 2`, not 4),
            //    emit 16B `st.global.v4.b32` with zero atomics, and produce bit-exact `[2^24, 1, -2^24, 1] -> 1.0`.
            if sm == TargetSm::Sm90a {
                let (m, n, k, splits) = (512usize, 64usize, 256usize, 4u32);
                let base_spec = make(sm, m as u32, n as u32, k as u32, GemmOutputDType::F32, GemmEpilogue::Plain, splits);
                let mcast_spec = Stage4GemmSpec {
                    req: GemmPlanRequest {
                        requested_tile_m: 256,
                        requested_tile_n: 64,
                        requested_tile_k: 64,
                        requested_stages: 3,
                        ..base_spec.req
                    },
                    ..base_spec
                };
                let planned = plan_stage4_gemm_pair_for(mcast_spec, facts, Hooks::default(), true)
                    .unwrap()
                    .expect("Hopper 2x1 cluster ordered pair with stages=3 must plan");
                let lp = planned.sums.launch_plan.unwrap();
                assert_eq!((lp.tile_m, lp.cluster_ctas, lp.stages, lp.active_ctas), (256, 2, 3, 4));
                let pair = emit_stage4_gemm_pair_for(mcast_spec, facts, Hooks::default(), true)
                    .unwrap()
                    .expect("Hopper 2x1 cluster ordered pair must emit");
                assert_no_atomics(&pair.sums);
                assert_has_v4_store(&pair.sums);
                let (a_bytes, b_bytes) = cancel_inputs(m, n, k);
                let dirty_sums = vec![0x7fu8; pair.scratch_bytes as usize];
                let sums_res = run_ordered(&pair.sums, m, n, k, 2, None, vec![a_bytes.clone(), b_bytes.clone(), dirty_sums]);
                let fin_res = run_ordered(
                    &pair.finish, m, n, k, 3, None,
                    vec![a_bytes, b_bytes, sums_res.buffers[2].clone(), vec![0u8; m * n * 4]],
                );
                let got = read_f32s(&fin_res.buffers[3]);
                for (idx, &val) in got.iter().enumerate() {
                    assert_eq!(val.to_bits(), 1.0f32.to_bits(), "Hopper 2x1 ordered idx={idx}: got={val}");
                }
            }

            // 1. Order-sensitive cancellation witness across 4 splits (`K=256`, `tile_k=64`):
            //    planes hold `[2^24, 1.0, -2^24, 1.0]`. Exact ascending FP32 reduction evaluates
            //    `(((2^24 + 1) + -2^24) + 1) = 1.0`, whereas pairwise/descending orders yield
            //    `2.0` or `0.0`. Also exercises `accumulate=true` aliased (`p_acc_in == p_out`)
            //    and disjoint (`p_acc_in != p_out`) finish buffers with exact bit equality.
            for (accumulate, aliased) in [(false, false), (true, true), (true, false)] {
                let (m, n, k, splits) = (64usize, 64usize, 256usize, 4u32);
                let base_spec = make(sm, m as u32, n as u32, k as u32, GemmOutputDType::F32, GemmEpilogue::Plain, splits);
                let spec = Stage4GemmSpec {
                    req: GemmPlanRequest {
                        accumulate,
                        requested_tile_m: 64,
                        requested_tile_n: 64,
                        requested_tile_k: 64,
                        requested_stages: 0,
                        ..base_spec.req
                    },
                    ..base_spec
                };
                let pair = emit_stage4_gemm_pair_for(spec, facts, Hooks::default(), true)
                    .unwrap()
                    .expect("ordered split pair");
                assert!(!pair.zero_scratch);
                assert_eq!(pair.pair_mode(), crate::codegen::cost::PairMode::Ordered);
                assert_no_atomics(&pair.sums);
                if sm == TargetSm::Sm90a {
                    assert_has_v4_store(&pair.sums);
                }
                assert_eq!(pair.scratch_bytes, (splits as u64) * (m as u64) * (n as u64) * 4);
                let (a_bytes, b_bytes) = cancel_inputs(m, n, k);
                let init: Vec<f32> = (0..m * n).map(|i| if accumulate { ((i % 7) as f32) * 0.5 } else { 0.0 }).collect();
                let dirty_sums = vec![0x7fu8; pair.scratch_bytes as usize];
                let sums_res = run_ordered(
                    &pair.sums, m, n, k, 2, None,
                    vec![a_bytes.clone(), b_bytes.clone(), dirty_sums],
                );
                let (fin_out_idx, acc_idx, fin_bufs) = if !accumulate {
                    (3, None, vec![a_bytes, b_bytes, sums_res.buffers[2].clone(), vec![0u8; m * n * 4]])
                } else if aliased {
                    (3, Some(3), vec![a_bytes, b_bytes, sums_res.buffers[2].clone(), f32_bytes(&init)])
                } else {
                    (4, Some(3), vec![a_bytes, b_bytes, sums_res.buffers[2].clone(), f32_bytes(&init), vec![0u8; m * n * 4]])
                };
                let fin_res = run_ordered(&pair.finish, m, n, k, fin_out_idx, acc_idx, fin_bufs);
                let got = read_f32s(&fin_res.buffers[fin_out_idx]);
                for idx in 0..m * n {
                    // Ascending order: (((2^24 + 1) + -2^24) + 1) = 1.0 (+ init if accumulate).
                    let want = 1.0f32 + init[idx];
                    assert_eq!(
                        got[idx].to_bits(), want.to_bits(),
                        "{sm:?} acc={accumulate} aliased={aliased} idx={idx}: got={} want={want}",
                        got[idx],
                    );
                }
            }

            // 2. Empty-split (`K=128`, `tile_k=64`, `splits=4` -> 2 empty planes) + BF16 & SwiGLU
            //    finish over dirty unzeroed scratch, verifying all elements (no stride sampling).
            for (m, n, k, out_dt, ep, splits) in [
                (64usize, 64usize, 128usize, GemmOutputDType::Bf16, GemmEpilogue::Plain, 4u32),
                (64, 128, 128, GemmOutputDType::Bf16, GemmEpilogue::SwigluPacked, 4),
            ] {
                let base_spec = make(sm, m as u32, n as u32, k as u32, out_dt, ep, splits);
                let spec = Stage4GemmSpec {
                    req: GemmPlanRequest {
                        requested_tile_m: 64,
                        requested_tile_n: if ep.is_gated_packed() { 128 } else { 64 },
                        requested_tile_k: 64,
                        requested_stages: 0,
                        ..base_spec.req
                    },
                    ..base_spec
                };
                let pair = emit_stage4_gemm_pair_for(spec, facts, Hooks::default(), true)
                    .unwrap()
                    .expect("ordered split pair");
                let a: Vec<f32> = (0..m * k)
                    .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.125)))
                    .collect();
                let b: Vec<f32> = (0..n * k)
                    .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.125)))
                    .collect();
                let out_cols = if ep.is_gated_packed() { n / 2 } else { n };
                let out_eb = out_dt.element_bytes() as usize;
                let dirty_sums = vec![0x7fu8; pair.scratch_bytes as usize];
                let sums_res = run_ordered(&pair.sums, m, n, k, 2, None, vec![bf16_bytes(&a), bf16_bytes(&b), dirty_sums]);
                let fin_res = run_ordered(&pair.finish, m, n, k, 3, None, vec![bf16_bytes(&a), bf16_bytes(&b), sums_res.buffers[2].clone(), vec![0u8; m * out_cols * out_eb]]);
                let got = read_bf16s(&fin_res.buffers[3]);
                for r in 0..m {
                    for c in 0..out_cols {
                        let dot = |col: usize| -> f32 {
                            (0..k).map(|kk| a[r * k + kk] * b[col * k + kk]).sum()
                        };
                        if ep.is_gated_packed() {
                            let g = f64::from(dot(c));
                            let u = f64::from(dot(c + out_cols));
                            let want = (g / (1.0 + (-g).exp())) * u;
                            let gval = f64::from(got[r * out_cols + c]);
                            assert!(
                                (gval - want).abs() <= 2e-2 * want.abs().max(1.0),
                                "{sm:?} SwiGLU ({r},{c}): got={gval} want={want}",
                            );
                        } else {
                            let want = bf16_to_f32(f32_to_bf16(dot(c)));
                            assert_eq!(
                                got[r * out_cols + c].to_bits(), want.to_bits(),
                                "{sm:?} BF16 empty-split ({r},{c}): got={} want={want}",
                                got[r * out_cols + c],
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_hopper_tile_of_128_rows_asked_for_is_one_tile_both_warpgroups_multiply_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid,
        };
        use crate::codegen::tma::BufferDType;

        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        facts.multiprocessors = 2;
        let (m, n, k) = (200usize, 320usize, 96usize);
        let req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_n: 256,
            ..base_stage4_req()
        };
        let (plan, _) = derive_gemm_plan_for_layout(req, facts, (true, 1), GemmReads::NONE).unwrap();
        assert!(!plan.pingpong && plan.tile_m == 128 && plan.tile_n == 256 && plan.warpgroups == 2, "{plan:?}");
        let spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req,
            b_kn: true,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let kernel = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        let (a, b) = (draw(m * k, 1), draw(k * n, 2));
        let (mu, nu, ku) = (m as u64, n as u64, k as u64);
        let args = [buf2(BufferDType::Bf16, mu, ku), buf2(BufferDType::Bf16, ku, nu)];
        let grid = kernel.formal_abi.eval_launch(TargetSm::Sm90a, &args, &[buf2(BufferDType::F32, mu, nu)], &[], None)
            .unwrap_or_else(|error| panic!("{error:?}"))
            .grid();
        let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter().enumerate()
            .map(|(index, param)| {
                let tma = |buf: usize, rows: usize, cols: usize, eb: u32| {
                    let expected = kernel.formal_abi.tma_expectations.iter()
                        .find(|expected| usize::from(expected.param_index) == index)
                        .unwrap_or_else(|| panic!("no map for {}", param.name));
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma2d {
                            buf,
                            rows: rows as u32,
                            cols: cols as u32,
                            box_rows: expected.box_dim[1],
                            box_cols: expected.box_dim[0],
                            elem_bytes: eb,
                        }),
                        expected.swizzle,
                    )
                };
                let bound = match param.name.as_str() {
                    "tmap_a" => tma(0, m, k, 2),
                    "tmap_b" => tma(1, k, n, 2),
                    "tmap_out" => tma(2, m, n, 4),
                    "p_a" => ParamVal::Buf(0),
                    "p_b" => ParamVal::Buf(1),
                    "p_out" => ParamVal::Buf(2),
                    "p_m" => ParamVal::U32(m as u32),
                    "p_n" => ParamVal::U32(n as u32),
                    "p_k" => ParamVal::U32(k as u32),
                    other => panic!("unexpected parameter {other}"),
                };
                (param.name.as_str(), bound)
            })
            .collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [grid[0], grid[1]],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &params,
            vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
        );
        let out = read_f32s(&res.buffers[2]);
        for r in 0..m {
            for c in 0..n {
                let want: f64 = (0..k).map(|i| f64::from(a[r * k + i]) * f64::from(b[i * n + c])).sum();
                let got = f64::from(out[r * n + c]);
                assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "({r}, {c}): {got} != {want}");
            }
        }
    }

    #[test]
    fn a_hopper_products_left_in_flight_free_each_slot_a_step_late_and_sum_exactly_behavioral_ptx_eval() {
        // A Hopper dense product's consumers leave each step's products in flight while the next step's issue, freeing
        // a slot once the products that read it have landed, a step late, and the walk's last after its loop. Over a
        // ring of three slots and seven steps (the last part of one), across tiles a CTA takes in turn: ping-pong tiles
        // of 64 rows (its own tile), and tiles of 128 both consumer warpgroups multiply (asked for), on B N-minor.
        // Every product is exact past the tails of M, N and K.
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid,
        };
        use crate::codegen::tma::BufferDType;

        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        facts.multiprocessors = 2;
        let (m, n, k) = (200usize, 320usize, 200usize);
        for asked in [0, 128] {
            let req = GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                uses_pdl: false,
                requested_tile_m: asked,
                requested_tile_n: 128,
                requested_tile_k: 32,
                requested_stages: 3,
                ..base_stage4_req()
            };
            let (plan, _) = derive_gemm_plan_for_layout(req, facts, (true, 1), GemmReads::NONE).unwrap();
            assert!(plan.pingpong == (asked == 0) && plan.stages == 3 && plan.warpgroups == 2, "{plan:?}");
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req,
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let kernel = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
            let draw = |count: usize, salt: usize| -> Vec<f32> {
                (0..count)
                    .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125)))
                    .collect()
            };
            let (a, b) = (draw(m * k, 1), draw(k * n, 2));
            let (mu, nu, ku) = (m as u64, n as u64, k as u64);
            let args = [buf2(BufferDType::Bf16, mu, ku), buf2(BufferDType::Bf16, ku, nu)];
            let grid = kernel.formal_abi.eval_launch(TargetSm::Sm90a, &args, &[buf2(BufferDType::F32, mu, nu)], &[], None)
                .unwrap_or_else(|error| panic!("{error:?}"))
                .grid();
            let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter().enumerate()
                .map(|(index, param)| {
                    let tma = |buf: usize, rows: usize, cols: usize, eb: u32| {
                        let expected = kernel.formal_abi.tma_expectations.iter()
                            .find(|expected| usize::from(expected.param_index) == index)
                            .unwrap_or_else(|| panic!("no map for {}", param.name));
                        ParamVal::Swizzled(
                            Box::new(ParamVal::Tma2d {
                                buf,
                                rows: rows as u32,
                                cols: cols as u32,
                                box_rows: expected.box_dim[1],
                                box_cols: expected.box_dim[0],
                                elem_bytes: eb,
                            }),
                            expected.swizzle,
                        )
                    };
                    let bound = match param.name.as_str() {
                        "tmap_a" => tma(0, m, k, 2),
                        "tmap_b" => tma(1, k, n, 2),
                        "tmap_out" => tma(2, m, n, 4),
                        "p_a" => ParamVal::Buf(0),
                        "p_b" => ParamVal::Buf(1),
                        "p_out" => ParamVal::Buf(2),
                        "p_m" => ParamVal::U32(m as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("unexpected parameter {other}"),
                    };
                    (param.name.as_str(), bound)
                })
                .collect();
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid[0], grid[1]],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k).map(|i| f64::from(a[r * k + i]) * f64::from(b[i * n + c])).sum();
                    let got = f64::from(out[r * n + c]);
                    assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{asked} ({r}, {c}): {got} != {want}");
                }
            }
        }
    }

    #[test]
    fn a_hopper_tgmm_loads_its_rows_as_they_lie_and_zeroes_each_steps_rows_past_its_part_behavioral_ptx_eval() {
        // Row 20063 on Hopper: a `tgmm`'s rows loaded by TMA as they lie and read by `wgmma` transposed, each step's
        // rows past its part zeroed by its threads: every group's `dY^T X` exact past ragged bounds, an empty group,
        // the operand's last row and a split of a group's rows.
        assert_mn_major_tgmm_cases(TargetSm::Sm90a, "Hopper", &[(128, 64, 1), (128, 128, 2)]);
    }

    #[test]
    fn grouped_tgmm_block_scaled_ragged_boundary_poison_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, f32_bytes, read_f32s, run_ptx_grid, s32_bytes,
        };

        let mut b200_small = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        b200_small.multiprocessors = 16;
        let base = base_stage4_req();

        let decode_e4m3 = |b: u8| -> f64 {
            let sign = (b & 0x80) != 0;
            let exp = (b >> 3) & 0xF;
            let man = b & 0x7;
            if exp == 0xF && man == 0x7 {
                return f64::NAN;
            }
            let mag = if exp == 0 {
                (man as f64) * 2.0f64.powi(-9)
            } else {
                (1.0 + (man as f64) / 8.0) * 2.0f64.powi((exp as i32) - 7)
            };
            if sign { -mag } else { mag }
        };
        let decode_e2m1 = |nib: u8| -> f64 {
            const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = MAG[(nib & 0x7) as usize];
            if (nib & 0x8) != 0 { -v } else { v }
        };
        let decode_ue8m0 = |b: u8| -> f64 {
            if b == 0xFF {
                f64::NAN
            } else if b == 0x00 {
                2.0f64.powi(-127)
            } else {
                2.0f64.powi((b as i32) - 127)
            }
        };

        // 1. MXFP8 `grouped_tgmm` with `offsets = [0, 3, 3, 37, 64, 128]` (5 groups; group 4
        //    `[64, 128)` poisoned with E4M3 NaN `0x7F` tokens and UE8M0 `0xFF` scales; group 1
        //    `[3, 3)` empty) at `splits = 1` AND `splits = 2` (both `!accumulate` and `accumulate`).
        //    Also tests `offsets = [0, 3, 3, 37, 64]` with NaN tokens in `[0, 3)` and `[37, 64)`
        //    confirming clean group 2 `[3, 37)` matches exact f64 truth with zero NaN leakage.
        {
            let (m_tok, n_dim, k_dim) = (128usize, 128usize, 64usize);
            let kblks = m_tok / 32;
            let codes = [0x38u8, 0x3C, 0x40, 0xB8, 0xBC, 0x30]; // 1.0, 1.5, 2.0, -1.0, -1.5, 0.5
            let mut dy = vec![0u8; n_dim * m_tok];
            let mut x = vec![0u8; k_dim * m_tok];
            let mut sfa = vec![0x7Fu8; n_dim * kblks];
            let mut sfb = vec![0x7Fu8; k_dim * kblks];
            for r in 0..n_dim {
                for t in 0..m_tok {
                    dy[r * m_tok + t] = if t >= 64 {
                        0x7F // E4M3FN NaN in neighbor group 4
                    } else {
                        codes[(r * 3 + t * 5) % codes.len()]
                    };
                }
                for kb in 0..kblks {
                    sfa[r * kblks + kb] = if kb >= 2 { 0xFF } else { 0x7E + ((r + kb) % 3) as u8 };
                }
            }
            for c in 0..k_dim {
                for t in 0..m_tok {
                    x[c * m_tok + t] = if t >= 64 {
                        0xFF // -NaN in neighbor group 4
                    } else {
                        codes[(c * 7 + t * 3 + 1) % codes.len()]
                    };
                }
                for kb in 0..kblks {
                    sfb[c * kblks + kb] = if kb >= 2 { 0xFF } else { 0x7E + ((c + kb + 1) % 3) as u8 };
                }
            }
            let offsets = [0i32, 3, 3, 37, 64, 128];
            let groups = 5usize;
            for (req_splits, accumulate) in [(1u32, false), (2u32, true)] {
                let req = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedTgmm,
                    dtype: MmaDType::F8E4M3,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::BlockScaledMxFp8,
                    m: m_tok as u32,
                    n: n_dim as u32,
                    k: k_dim as u32,
                    groups: groups as u32,
                    accumulate,
                    persistent: true,
                    uses_pdl: false,
                    requested_splits: req_splits,
                    ..base
                };
                let kern = emit_grouped_tgmm_ptx_with_facts(
                    GroupedGemmSpec {
                        target_sm: TargetSm::Sm100a,
                        req,
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    b200_small,
                )
                .unwrap();
                let tma_a = kern.formal_abi.tma_expectations[0];
                let tma_b = kern.formal_abi.tma_expectations[1];
                let init_dw: Vec<f32> = if accumulate {
                    (0..groups * n_dim * k_dim)
                        .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
                        .collect()
                } else {
                    vec![0.0f32; groups * n_dim * k_dim]
                };
                let mut params = vec![
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: n_dim as u32,
                            cols: m_tok as u32,
                            box_rows: tma_a.box_dim[1],
                            box_cols: tma_a.box_dim[0],
                            elem_bytes: 1,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: k_dim as u32,
                            cols: m_tok as u32,
                            box_rows: tma_b.box_dim[1],
                            box_cols: tma_b.box_dim[0],
                            elem_bytes: 1,
                        },
                    ),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_sfa", ParamVal::Buf(3)),
                    ("p_sfb", ParamVal::Buf(4)),
                    ("p_dw", ParamVal::Buf(5)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ];
                if accumulate {
                    params.push(("p_acc_in", ParamVal::Buf(5)));
                }
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [b200_small.multiprocessors, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &params,
                    vec![
                        dy.clone(),
                        x.clone(),
                        s32_bytes(&offsets),
                        sfa.clone(),
                        sfb.clone(),
                        f32_bytes(&init_dw),
                    ],
                );
                let out = read_f32s(&res.buffers[5]);
                // Check clean groups 0 (`[0, 3)`), 1 (`[3, 3)` empty), 2 (`[3, 37)`), 3 (`[37, 64)`).
                for g in 0..4usize {
                    let t0 = offsets[g] as usize;
                    let t1 = offsets[g + 1] as usize;
                    for r in [0usize, 17, 63, 127] {
                        for c in [0usize, 13, 31, 63] {
                            let idx = (g * n_dim + r) * k_dim + c;
                            let got = out[idx] as f64;
                            let mut want = init_dw[idx] as f64;
                            for t in t0..t1 {
                                let av = decode_e4m3(dy[r * m_tok + t])
                                    * decode_ue8m0(sfa[r * kblks + t / 32]);
                                let bv = decode_e4m3(x[c * m_tok + t])
                                    * decode_ue8m0(sfb[c * kblks + t / 32]);
                                want += av * bv;
                            }
                            assert!(
                                got.is_finite() && (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "MXFP8 tgmm ragged sp={req_splits} acc={accumulate} g={g} ({r},{c}): got={got} want={want}"
                            );
                        }
                    }
                }
            }
        }

        // 1b. Non-power-of-two `requested_tile_k = 96` MXFP8 TGMM with `offsets = [0, 32, 224]`
        //     and `requested_splits = 2`: power-of-two bitmask alignment `(32+95)&!95 == 32` would
        //     drop group 0 (`[0, 32)`) completely; behavioral `ptx_eval` verifies group 0 == 32.0
        //     and group 1 == 192.0 (`2 * 96` spanning both splits) on all-one data (`0x38` E4M3FN, `0x7F` UE8M0).
        {
            let (m_tok, n_dim, k_dim) = (224usize, 128usize, 64usize);
            let kblks = m_tok / 32;
            let dy = vec![0x38u8; n_dim * m_tok];
            let x = vec![0x38u8; k_dim * m_tok];
            let sfa = vec![0x7Fu8; n_dim * kblks];
            let sfb = vec![0x7Fu8; k_dim * kblks];
            let offsets = [0i32, 32, 224];
            let groups = 2usize;
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::F8E4M3,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                m: m_tok as u32,
                n: n_dim as u32,
                k: k_dim as u32,
                groups: groups as u32,
                accumulate: false,
                persistent: true,
                uses_pdl: false,
                requested_tile_k: 96,
                requested_splits: 2,
                ..base
            };
            let kern = emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: TargetSm::Sm100a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                b200_small,
            )
            .unwrap();
            let tma_a = kern.formal_abi.tma_expectations[0];
            let tma_b = kern.formal_abi.tma_expectations[1];
            let res = run_ptx_grid(
                &kern.ptx_text,
                [b200_small.multiprocessors, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: n_dim as u32,
                            cols: m_tok as u32,
                            box_rows: tma_a.box_dim[1],
                            box_cols: tma_a.box_dim[0],
                            elem_bytes: 1,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: k_dim as u32,
                            cols: m_tok as u32,
                            box_rows: tma_b.box_dim[1],
                            box_cols: tma_b.box_dim[0],
                            elem_bytes: 1,
                        },
                    ),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_sfa", ParamVal::Buf(3)),
                    ("p_sfb", ParamVal::Buf(4)),
                    ("p_dw", ParamVal::Buf(5)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                vec![
                    dy,
                    x,
                    s32_bytes(&offsets),
                    sfa,
                    sfb,
                    f32_bytes(&vec![0.0f32; groups * n_dim * k_dim]),
                ],
            );
            let out = read_f32s(&res.buffers[5]);
            for (g, want) in [(0usize, 32.0f32), (1usize, 192.0f32)] {
                for r in [0usize, 63, 127] {
                    for c in [0usize, 31, 63] {
                        let got = out[(g * n_dim + r) * k_dim + c];
                        assert!(
                            (got - want).abs() <= 1e-2,
                            "MXFP8 tgmm tile_k=96 sp=2 g={g} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }
        }

        // 2. NVFP4 `grouped_tgmm` with `offsets = [0, 3, 3, 37, 64]` (odd nibble boundaries at 3
        //    and 37! Block 3 `[48, 64)` belongs purely to group 3 and is poisoned with `0xFF`
        //    UE4M3 NaN scales; group 2 `[3, 37)` must match clean f64 truth with zero NaNs and
        //    group 1 `[3, 3)` must stay exact 0.0) at both `splits = 1` and `splits = 2`.
        {
            let (m_tok, n_dim, k_dim) = (64usize, 128usize, 64usize);
            let m_bytes = m_tok / 2;
            let kblks = m_tok / 16; // 4 blocks of 16 tokens
            let nibs = [0x2u8, 0x3, 0x4, 0xA, 0xB, 0x1]; // 1.0, 1.5, 2.0, -1.0, -1.5, 0.5
            let mut dy = vec![0u8; n_dim * m_bytes];
            let mut x = vec![0u8; k_dim * m_bytes];
            let mut sfa = vec![0x38u8; n_dim * kblks]; // 0x38 = +1.0 in UE4M3
            let mut sfb = vec![0x38u8; k_dim * kblks];
            for r in 0..n_dim {
                for b in 0..m_bytes {
                    let lo = nibs[(r * 3 + (2 * b) * 5) % nibs.len()];
                    let hi = nibs[(r * 3 + (2 * b + 1) * 5) % nibs.len()];
                    dy[r * m_bytes + b] = (lo & 0xF) | ((hi & 0xF) << 4);
                }
                sfa[r * kblks + 3] = 0x7F; // NaN scale in group 3's private block [48, 64)
            }
            for c in 0..k_dim {
                for b in 0..m_bytes {
                    let lo = nibs[(c * 5 + (2 * b) * 3 + 1) % nibs.len()];
                    let hi = nibs[(c * 5 + (2 * b + 1) * 3 + 1) % nibs.len()];
                    x[c * m_bytes + b] = (lo & 0xF) | ((hi & 0xF) << 4);
                }
                sfb[c * kblks + 3] = 0xFF; // NaN scale in group 3's private block [48, 64)
            }
            let offsets = [0i32, 3, 3, 37, 64];
            let groups = 4usize;
            for req_splits in [1u32, 2u32] {
                let req = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedTgmm,
                    dtype: MmaDType::NvFp4,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::BlockScaledNvFp4,
                    m: m_tok as u32,
                    n: n_dim as u32,
                    k: k_dim as u32,
                    groups: groups as u32,
                    accumulate: false,
                    persistent: true,
                    uses_pdl: false,
                    requested_splits: req_splits,
                    ..base
                };
                let kern = emit_grouped_tgmm_ptx_with_facts(
                    GroupedGemmSpec {
                        target_sm: TargetSm::Sm100a,
                        req,
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    b200_small,
                )
                .unwrap();
                let tma_a = kern.formal_abi.tma_expectations[0];
                let tma_b = kern.formal_abi.tma_expectations[1];
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [b200_small.multiprocessors, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &[
                        (
                            "tmap_a",
                            ParamVal::Tma2d {
                                buf: 0,
                                rows: n_dim as u32,
                                cols: m_bytes as u32,
                                box_rows: tma_a.box_dim[1],
                                box_cols: tma_a.box_dim[0],
                                elem_bytes: 1,
                            },
                        ),
                        (
                            "tmap_b",
                            ParamVal::Tma2d {
                                buf: 1,
                                rows: k_dim as u32,
                                cols: m_bytes as u32,
                                box_rows: tma_b.box_dim[1],
                                box_cols: tma_b.box_dim[0],
                                elem_bytes: 1,
                            },
                        ),
                        ("p_offsets", ParamVal::Buf(2)),
                        ("p_sfa", ParamVal::Buf(3)),
                        ("p_sfb", ParamVal::Buf(4)),
                        ("p_dw", ParamVal::Buf(5)),
                        ("p_groups", ParamVal::U32(groups as u32)),
                        ("p_n", ParamVal::U32(n_dim as u32)),
                        ("p_k", ParamVal::U32(k_dim as u32)),
                        ("p_m_tok", ParamVal::U32(m_tok as u32)),
                        ("p_m_src", ParamVal::U32(m_tok as u32)),
                    ],
                    vec![
                        dy.clone(),
                        x.clone(),
                        s32_bytes(&offsets),
                        sfa.clone(),
                        sfb.clone(),
                        vec![0u8; groups * n_dim * k_dim * 4],
                    ],
                );
                let out = read_f32s(&res.buffers[5]);
                // Groups 0 (`[0, 3)`), 1 (`[3, 3)` empty), and 2 (`[3, 37)`) never touch block 3
                // `[48, 64)` and must match exact f64 truth despite odd nibble boundaries at 3/37.
                for g in 0..3usize {
                    let t0 = offsets[g] as usize;
                    let t1 = offsets[g + 1] as usize;
                    for r in [0usize, 15, 64, 127] {
                        for c in [0usize, 11, 32, 63] {
                            let idx = (g * n_dim + r) * k_dim + c;
                            let got = out[idx] as f64;
                            let mut want = 0.0f64;
                            for t in t0..t1 {
                                let an = (dy[r * m_bytes + (t >> 1)] >> ((t & 1) * 4)) & 0xF;
                                let bn = (x[c * m_bytes + (t >> 1)] >> ((t & 1) * 4)) & 0xF;
                                want += decode_e2m1(an) * decode_e2m1(bn);
                            }
                            assert!(
                                got.is_finite() && (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "NVFP4 tgmm ragged sp={req_splits} g={g} ({r},{c}): got={got} want={want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn behavioral_witness_swiglu_concatenated_halves_and_blackwell_tail24() {
        use crate::codegen::abi::validate_stage4_launch_against_abi;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
        };
        use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};

        let base = base_stage4_req();
        // 1. Exact concatenated-halves `[gate | up]` semantics on REAL emitted dense + GMM kernels:
        // 32 gate cols = 1.0 followed by 32 up cols = 2.0 must yield constant `silu(1.0) * 2.0`
        // across ALL 32 output cols (adjacent-pair indexing would fail every column!).
        let (m, n, k_dim) = (32usize, 64usize, 32usize);
        let ldo = n / 2;
        let mut a_const = vec![0.0f32; m * k_dim];
        for r in 0..m {
            a_const[r * k_dim] = 1.0;
        }
        let mut b_const = vec![0.0f32; n * k_dim];
        for c in 0..ldo {
            b_const[c * k_dim] = 1.0; // gate = 1.0
            b_const[(ldo + c) * k_dim] = 2.0; // up = 2.0
        }
        let expected_const = (1.0f64 / (1.0 + (-1.0f64).exp())) * 2.0;

        // Also test distinct per-column gates and ups to catch any permutation across warps/atoms.
        let mut b_dist = vec![0.0f32; n * k_dim];
        for c in 0..ldo {
            b_dist[c * k_dim] = bf16_to_f32(f32_to_bf16((c as f32 - 15.0) * 0.125));
            b_dist[(ldo + c) * k_dim] = bf16_to_f32(f32_to_bf16((c as f32 + 1.0) * 0.25));
        }

        let dense_sw_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                epilogue: GemmEpilogue::SwigluPacked,
                output_dtype: GemmOutputDType::F32,
                m: m as u32,
                n: n as u32,
                k: k_dim as u32,
                persistent: false,
                uses_pdl: false,
                ..base
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let dense_sw_plan = plan_stage4_gemm_with_facts(dense_sw_spec, NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap()).unwrap().launch_plan.unwrap();
        let dense_sw = emit_stage4_gemm_ptx(dense_sw_spec).unwrap();
        for (tag, b_mat) in [("const_halves", &b_const), ("distinct_halves", &b_dist)] {
            let res = run_ptx_grid(
                &dense_sw.ptx_text,
                [(n as u32).div_ceil(dense_sw_plan.tile_n), (m as u32).div_ceil(dense_sw_plan.tile_m)],
                dense_sw.threads_per_block,
                dense_sw.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                ],
                vec![bf16_bytes(&a_const), bf16_bytes(b_mat), vec![0u8; m * ldo * 4]],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..ldo {
                    let g = b_mat[c * k_dim] as f64;
                    let u = b_mat[(ldo + c) * k_dim] as f64;
                    let want = if tag == "const_halves" {
                        expected_const
                    } else {
                        (g / (1.0 + (-g).exp())) * u
                    };
                    let err = (out[r * ldo + c] as f64 - want).abs();
                    assert!(err < 1e-4, "dense swiglu {tag} ({r},{c}): got {} want {want}", out[r * ldo + c]);
                }
            }
        }

        // Same concatenated-halves check on REAL emitted MoE GMM (`emit_grouped_gmm_ptx`).
        let gmm_sw_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            epilogue: GemmEpilogue::SwigluPacked,
            output_dtype: GemmOutputDType::F32,
            m: m as u32,
            n: n as u32,
            k: k_dim as u32,
            groups: 1,
            uses_pdl: false,
            ..base
        };
        let facts80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let plan_gsw = derive_gemm_plan(gmm_sw_req, facts80).unwrap();
        let gmm_sw = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req: gmm_sw_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        let res_g = run_ptx_grid(
            &gmm_sw.ptx_text,
            [plan_gsw.active_ctas, 1],
            gmm_sw.threads_per_block,
            gmm_sw.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k_dim as u32)),
                ("p_m_src", ParamVal::U32(m as u32)),
                ("p_m_out", ParamVal::U32(m as u32)),
            ],
            vec![bf16_bytes(&a_const), bf16_bytes(&b_dist), s32_bytes(&[0, m as i32]), vec![0u8; m * ldo * 4]],
        );
        let out_g = read_f32s(&res_g.buffers[3]);
        for r in 0..m {
            for c in 0..ldo {
                let g = b_dist[c * k_dim] as f64;
                let u = b_dist[(ldo + c) * k_dim] as f64;
                let want = (g / (1.0 + (-g).exp())) * u;
                assert!((out_g[r * ldo + c] as f64 - want).abs() < 1e-4);
            }
        }

        // 2. Exact Blackwell tail-8 SwiGLU repro: sm_100a M=128, N=48, K=64, tile 128x24, swiglu.
        // Executes REAL emitted Blackwell `tcgen05` + TMA + TMEM `x8`/`x4` PTX on `ptx_eval`
        // across BOTH N-tiles (cols 0..12 and cols 12..24) against exact f64 `silu(gate) * up`!
        let bw_req = GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            m: 128,
            n: 48,
            k: 64,
            persistent: false,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_n: 24,
            ..base
        };
        let facts100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let plan_bw = derive_gemm_plan(bw_req, facts100).unwrap();
        let (box_m, box_n) = derive_gemm_tma_box_mn(plan_bw, bw_req.epilogue);
        assert_eq!((box_m, box_n), (128, 12));
        let bw_k = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm100a, req: bw_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
        let tma_a = derive_tma_2d_descriptor(
            128, 64, true, box_m, plan_bw.tile_k, MmaDType::Bf16, TargetSm::Sm100a, plan_bw.swizzle,
        )
        .unwrap();
        let tma_b = derive_tma_2d_descriptor(
            48, 64, true, box_n, plan_bw.tile_k, MmaDType::Bf16, TargetSm::Sm100a, plan_bw.swizzle,
        )
        .unwrap();
        validate_stage4_launch_against_abi(
            &bw_k.formal_abi,
            &[
                Kpb::TmaInput { arg_index: 0, spec: tma_a },
                Kpb::TmaInput { arg_index: 1, spec: tma_b },
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(128),
                Kpb::ScalarU32(48),
                Kpb::ScalarU32(64),
            ],
            TargetSm::Sm100a,
            &[buf2(Bt::Bf16, 128, 64), buf2(Bt::Bf16, 48, 64)],
            &[buf2(Bt::Bf16, 128, 24)],
            [2, 1, 1],
            bw_k.formal_abi.required_block,
            [1, 1, 1],
            bw_k.smem_bytes,
            Some(&[]),
        )
        .unwrap();
        let bw_a: Vec<f32> = (0..128 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 3) % 17) as f32 - 8.0) * 0.125)))
            .collect();
        let bw_b: Vec<f32> = (0..48 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 5) % 19) as f32 - 9.0) * 0.125)))
            .collect();
        let bw_res = run_ptx_grid(
            &bw_k.ptx_text,
            [2, 1],
            bw_k.threads_per_block,
            bw_k.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 0,
                        rows: 128,
                        cols: 64,
                        box_rows: box_m,
                        box_cols: plan_bw.tile_k,
                        elem_bytes: 2,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: 48,
                        cols: 64,
                        box_rows: box_n,
                        box_cols: plan_bw.tile_k,
                        elem_bytes: 2,
                    },
                ),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(128)),
                ("p_n", ParamVal::U32(48)),
                ("p_k", ParamVal::U32(64)),
            ],
            vec![bf16_bytes(&bw_a), bf16_bytes(&bw_b), vec![0u8; 128 * 24 * 2]],
        );
        let bw_out = crate::codegen::machine::launch::read_bf16s(&bw_res.buffers[2]);
        for r in 0..128usize {
            for c in 0..24usize {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for kk in 0..64usize {
                    let av = bw_a[r * 64 + kk] as f64;
                    g_acc += av * (bw_b[c * 64 + kk] as f64);
                    u_acc += av * (bw_b[(24 + c) * 64 + kk] as f64);
                }
                let want = (g_acc / (1.0 + (-g_acc).exp())) * u_acc;
                let got = bw_out[r * 24 + c] as f64;
                let tol = 0.05 * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "Blackwell tcgen05 tile_n=24 SwiGLU mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }
    }

    #[test]
    fn scheduling_and_planner_parity_witness_hopper_sm120_and_mxfp8() {
        use crate::codegen::abi::{validate_runtime_buffers, validate_stage4_launch_against_abi};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };
        use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};

        let base = base_stage4_req();

        // 1. Hopper non-persistent odd N-tile count (`256x128x192`, `stages=2`, `grid=(1,2,1)`):
        // cluster divides grid (`cluster=(1,1,1)`), AND executing the REAL emitted Hopper PTX with
        // adversarial delayed non-issuing producer warps (`tid 1..127` held until `tid 0` + consumers
        // finish all 3 K-tiles across 2 stages) completes with exact f64 output and ONLY `tid == 0`
        // polling `empty_bars`; mutating the retire branch into the pre-fix path deadlocks!
        let h_req = GemmPlanRequest {
            m: 256,
            n: 128,
            k: 192,
            persistent: false,
            uses_pdl: false,
            requested_stages: 2,
            ..base
        };
        let h_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let h_spec = Stage4GemmSpec { target_sm: TargetSm::Sm90a, req: h_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let h_plan = plan_stage4_gemm_with_facts(h_spec, h_facts).unwrap().launch_plan.unwrap();
        assert_eq!(h_plan.cluster_ctas, 1);
        let h_k = emit_stage4_gemm_ptx(h_spec).unwrap();
        let (hbox_m, hbox_n) = derive_gemm_tma_box_mn(h_plan, h_req.epilogue);
        let htma_a = derive_tma_2d_descriptor(
            256, 192, true, hbox_m, h_plan.tile_k, MmaDType::Bf16, TargetSm::Sm90a, h_plan.swizzle,
        )
        .unwrap();
        let htma_b = derive_tma_2d_descriptor(
            128, 192, true, hbox_n, h_plan.tile_k, MmaDType::Bf16, TargetSm::Sm90a, h_plan.swizzle,
        )
        .unwrap();
        let h_grid = [128u32.div_ceil(h_plan.tile_n), 256u32.div_ceil(h_plan.tile_m), 1];
        for (g, c) in h_grid.iter().zip(h_k.formal_abi.required_cluster.iter()) {
            assert_eq!(g % c, 0);
        }
        let h_out_exp = h_k.formal_abi.tma_expectations.iter().find(|e| e.param_index == 2);
        let h_out_binding = match h_out_exp {
            Some(exp) => {
                let swz = match exp.swizzle {
                    crate::codegen::tma::TmaSwizzle::B128 => SwizzleMode::B128,
                    crate::codegen::tma::TmaSwizzle::B64 => SwizzleMode::B64,
                    crate::codegen::tma::TmaSwizzle::B32 => SwizzleMode::B32,
                    _ => SwizzleMode::None,
                };
                let spec = derive_tma_2d_descriptor(
                    256, 128, true, exp.box_dim[1], exp.box_dim[0], MmaDType::Bf16, TargetSm::Sm90a, swz,
                )
                .unwrap();
                Kpb::TmaOutput { ret_index: 0, spec }
            }
            None => Kpb::DeviceRet(0),
        };
        validate_stage4_launch_against_abi(
            &h_k.formal_abi,
            &[
                Kpb::TmaInput { arg_index: 0, spec: htma_a },
                Kpb::TmaInput { arg_index: 1, spec: htma_b },
                h_out_binding,
                Kpb::ScalarU32(256),
                Kpb::ScalarU32(128),
                Kpb::ScalarU32(192),
            ],
            TargetSm::Sm90a,
            &[buf2(Bt::Bf16, 256, 192), buf2(Bt::Bf16, 128, 192)],
            &[buf2(Bt::Bf16, 256, 128)],
            h_grid,
            h_k.formal_abi.required_block,
            h_k.formal_abi.required_cluster,
            h_k.smem_bytes,
            Some(&[]),
        )
        .unwrap();
        let h_a: Vec<f32> = (0..256 * 192)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 13) as f32 - 6.0) * 0.0625)))
            .collect();
        let h_b: Vec<f32> = (0..128 * 192)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 9 + 3) % 11) as f32 - 5.0) * 0.0625)))
            .collect();
        let h_out_param = match h_out_exp {
            Some(exp) => (
                "tmap_out",
                ParamVal::Swizzled(
                    Box::new(ParamVal::Tma2d {
                        buf: 2,
                        rows: 256,
                        cols: 128,
                        box_rows: exp.box_dim[1],
                        box_cols: exp.box_dim[0],
                        elem_bytes: 2,
                    }),
                    exp.swizzle,
                ),
            ),
            None => ("p_out", ParamVal::Buf(2)),
        };
        let h_params = [
            (
                "tmap_a",
                ParamVal::Tma2d {
                    buf: 0,
                    rows: 256,
                    cols: 192,
                    box_rows: htma_a.box_dim[1],
                    box_cols: htma_a.box_dim[0],
                    elem_bytes: 2,
                },
            ),
            (
                "tmap_b",
                ParamVal::Tma2d {
                    buf: 1,
                    rows: 128,
                    cols: 192,
                    box_rows: htma_b.box_dim[1],
                    box_cols: htma_b.box_dim[0],
                    elem_bytes: 2,
                },
            ),
            h_out_param,
            ("p_m", ParamVal::U32(256)),
            ("p_n", ParamVal::U32(128)),
            ("p_k", ParamVal::U32(192)),
        ];
        let h_res = run_ptx_grid(
            &h_k.ptx_text,
            [h_grid[0], h_grid[1]],
            h_k.threads_per_block,
            h_k.smem_bytes,
            &h_params,
            vec![bf16_bytes(&h_a), bf16_bytes(&h_b), vec![0u8; 256 * 128 * 2]],
        );
        let empty_bar0_off = h_plan.stage_stride_bytes * h_plan.stages + h_plan.stages * 8;
        assert_eq!(
            h_res.mbar_wait_tids.get(&empty_bar0_off),
            Some(&vec![0usize]),
            "ONLY producer tid 0 may poll empty_bar[0]"
        );
        let h_out = read_bf16s(&h_res.buffers[2]);
        for r in [0usize, 7, 63, 64, 127, 128, 191, 255] {
            for c in [0usize, 1, 31, 64, 127] {
                let mut want = 0.0f64;
                for kk in 0..192usize {
                    want += (h_a[r * 192 + kk] as f64) * (h_b[c * 192 + kk] as f64);
                }
                let got = h_out[r * 128 + c] as f64;
                let tol = 0.05 * want.abs().max(1.0);
                assert!((got - want).abs() <= tol, "Hopper wgmma ({r},{c}): got={got} want={want}");
            }
        }
        // Mutation witness: deferring the non-issuing producer guard past `L_PROD_SPIN_E` (the
        // pre-fix bug, while still keeping one TMA issuer) MUST be refused by the protocol checker,
        // even though it takes producer warps that come late for it to deadlock.
        let crate::codegen::machine::launch::ParsedKernelBody {
            stmts: mut mut_stmts,
            shared,
            cluster,
        } = crate::codegen::machine::launch::parse_ptx_kernel_body(&h_k.ptx_text).unwrap();
        let elect_seq = crate::codegen::inst::parse_ptx_body(&[
            "setp.lt.u32 %p_wrap, %r_tid, 32;",
            "@!%p_wrap bra L_PROD_EXIT;",
            "elect.sync _|%p_wrap, 0xffffffff;",
            "@!%p_wrap bra L_PROD_EXIT;",
        ])
        .unwrap();
        let spin_stmt = crate::codegen::inst::parse_ptx_body(&["@!%p_wait bra L_PROD_SPIN_E;"]).unwrap().remove(0);
        let guard_stmt = crate::codegen::inst::parse_ptx_body(&["@!%p_t0 bra L_PROD_ADV;"]).unwrap().remove(0);
        let adv_stmt = crate::codegen::inst::parse_ptx_body(&["add.u32 %r_stage, %r_stage, 1;"]).unwrap().remove(0);
        let adv_lbl = crate::codegen::inst::parse_ptx_body(&["L_PROD_ADV:"]).unwrap().remove(0);

        let elect_at = mut_stmts
            .windows(elect_seq.len())
            .position(|w| w == elect_seq.as_slice())
            .expect("Stage 4 producer must emit warp-0 elect.sync prologue");
        mut_stmts.drain(elect_at..elect_at + elect_seq.len());
        let spin_at = mut_stmts
            .iter()
            .position(|s| s == &spin_stmt)
            .expect("Stage 4 producer must emit L_PROD_SPIN_E wait branch");
        mut_stmts.insert(spin_at + 1, guard_stmt);
        let adv_at = mut_stmts[spin_at + 2..]
            .iter()
            .position(|s| s == &adv_stmt)
            .expect("Stage 4 producer must advance %r_stage")
            + spin_at
            + 2;
        mut_stmts.insert(adv_at, adv_lbl);

        let mut_err = match crate::codegen::machine::launch::try_run_ptx_stmts(
            &mut_stmts,
            shared,
            [1, 1, 1],
            cluster,
            h_k.threads_per_block,
            h_k.smem_bytes,
            &h_params,
            vec![bf16_bytes(&h_a), bf16_bytes(&h_b), vec![0u8; 256 * 128 * 2]],
        ) {
            Err(err) => err,
            Ok(_) => panic!("pre-fix non-issuing producer polling empty_bar must be refused, however late warps come"),
        };
        // Behavioral proof that the refusal is the late-warp poll race (not duplicate TMA or a broken mutation):
        // synchronizing all 128 producers right after the spin and before the single-issuer guard makes the exact
        // same mutant pass.
        let prod_bar = crate::codegen::inst::parse_ptx_body(&["bar.sync 2, 128;"]).unwrap().remove(0);
        mut_stmts.insert(spin_at + 1, prod_bar);
        crate::codegen::machine::launch::try_run_ptx_stmts(
            &mut_stmts,
            shared,
            [1, 1, 1],
            cluster,
            h_k.threads_per_block,
            h_k.smem_bytes,
            &h_params,
            vec![bf16_bytes(&h_a), bf16_bytes(&h_b), vec![0u8; 256 * 128 * 2]],
        )
        .unwrap_or_else(|why| panic!("synced producer mutant must pass (unsynced error was: {mut_err}), got: {why}"));

        // 2. Partial runtime buffer overlap on optional `accumulate=true` alias MUST be rejected
        // (distinct F32 C[128,256] vs output shifted +512 B into C), while disjoint and exact
        // in-place buffers MUST pass.
        let acc_k = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm80,
        req: GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            accumulate: true,
            m: 128,
            n: 256,
            k: 64,
            uses_pdl: false,
            ..base
        },
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        let acc_args = [buf2(Bt::Bf16, 128, 64), buf2(Bt::Bf16, 256, 64), buf2(Bt::F32, 128, 256)];
        let acc_rets = [buf2(Bt::F32, 128, 256)];
        assert!(
            validate_runtime_buffers(
                &acc_k.formal_abi,
                &[0x1000_0000, 0x2000_0000, 0x3000_0000],
                &acc_args,
                &[0x3000_0200], // +512 B partial overlap into C!
                &acc_rets,
            )
            .is_err(),
            "partial shifted overlap on optional accumulator alias must be rejected"
        );
        validate_runtime_buffers(
            &acc_k.formal_abi,
            &[0x1000_0000, 0x2000_0000, 0x3000_0000],
            &acc_args,
            &[0x3000_0000], // exact in-place
            &acc_rets,
        )
        .unwrap();
        validate_runtime_buffers(
            &acc_k.formal_abi,
            &[0x1000_0000, 0x2000_0000, 0x3000_0000],
            &acc_args,
            &[0x4000_0000], // disjoint
            &acc_rets,
        )
        .unwrap();

        // 3. Auto tile output block geometry + independent lone tile override + unaligned K=65 on TMA targets:
        // - sm_120a 512x256x256 F8E4M3 step128 + SwiGLU -> MXFP8 auto-selects (32, 128) (32-col segment).
        let s120_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm120a).unwrap();
        let s120_sw_mx = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::StepScales1x128,
            epilogue: GemmEpilogue::SwigluPacked,
            output_dtype: GemmOutputDType::MxFp8,
            m: 512,
            n: 256,
            k: 256,
            uses_pdl: false,
            ..base
        };
        let p_sw_mx = derive_gemm_plan(s120_sw_mx, s120_facts).unwrap();
        assert_eq!((p_sw_mx.tile_m, p_sw_mx.tile_n), (32, 128));
        emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm120a, req: s120_sw_mx, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();

        // - sm_100a BF16 256x64x64 SwiGLU -> MXFP8 auto-selects 1-CTA (128, 64) (32-col segment).
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let b200_sw_mx = GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            output_dtype: GemmOutputDType::MxFp8,
            m: 256,
            n: 64,
            k: 64,
            uses_pdl: false,
            ..base
        };
        let p_b200_sw = derive_gemm_plan(b200_sw_mx, b200).unwrap();
        assert_eq!((p_b200_sw.tile_m, p_b200_sw.tile_n, p_b200_sw.cluster_ctas), (128, 64, 1));
        emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm100a, req: b200_sw_mx, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();

        // - Lone requested_tile_n=64 on 512^3 sm_103a is honored (not dropped!).
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let lone_n = GemmPlanRequest {
            m: 512,
            n: 512,
            k: 512,
            requested_tile_n: 64,
            uses_pdl: false,
            ..base
        };
        let p_lone = derive_gemm_plan(lone_n, b300).unwrap();
        assert_eq!(p_lone.tile_n, 64);

        // - Dense sm_90a & sm_100a BF16 with K = 65, whose rows of 130 bytes TMA cannot load, runs the kernel of K = 64,
        // takes device pointers, and matches f64.
        for sm in [TargetSm::Sm90a, TargetSm::Sm100a] {
            let f_sm = NvidiaTargetFacts::for_sm(sm).unwrap();
            let req65 = GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                m: 32,
                n: 32,
                k: 65,
                persistent: false,
                uses_pdl: false,
                ..base
            };
            let plan65 = derive_gemm_plan(req65, f_sm).unwrap();
            let plan64 = derive_gemm_plan(GemmPlanRequest { k: 64, ..req65 }, f_sm).unwrap();
            let kernel = |p: GemmLaunchPlan| {
                (p.exec_family(), p.tile_m, p.tile_n, p.tile_k, p.tmem_columns, p.threads_per_block, p.swizzle)
            };
            assert_eq!(kernel(plan65), kernel(plan64));
            assert!(plan64.uses_tma && !plan65.uses_tma);
            let spec65 = Stage4GemmSpec { target_sm: sm, req: req65, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
            let p65 = plan_stage4_gemm_with_facts(spec65, f_sm).unwrap().launch_plan.unwrap();
            let cta65 = if p65.uses_cta_group_2 { 2 } else { 1 };
            let g65 = [32u32.div_ceil(p65.tile_n) * cta65, 32u32.div_ceil(p65.tile_m), 1];
            let k65 = emit_stage4_gemm_ptx(spec65).unwrap();
            assert!(!k65.uses_tma);
            validate_stage4_launch_against_abi(
                &k65.formal_abi,
                &[
                    Kpb::DeviceArg(0),
                    Kpb::DeviceArg(1),
                    Kpb::DeviceRet(0),
                    Kpb::ScalarU32(32),
                    Kpb::ScalarU32(32),
                    Kpb::ScalarU32(65),
                ],
                sm,
                &[buf2(Bt::Bf16, 32, 65), buf2(Bt::Bf16, 32, 65)],
                &[buf2(Bt::F32, 32, 32)],
                g65,
                k65.formal_abi.required_block,
                k65.formal_abi.required_cluster,
                k65.smem_bytes,
                Some(&[]),
            )
            .unwrap();
            let a65: Vec<f32> = (0..32 * 65)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 15) as f32 - 7.0) * 0.125)))
                .collect();
            let b65: Vec<f32> = (0..32 * 65)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.125)))
                .collect();
            let r65 = run_ptx_grid(
                &k65.ptx_text,
                [g65[0], g65[1]],
                k65.threads_per_block,
                k65.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(32)),
                    ("p_n", ParamVal::U32(32)),
                    ("p_k", ParamVal::U32(65)),
                ],
                vec![bf16_bytes(&a65), bf16_bytes(&b65), vec![0u8; 32 * 32 * 4]],
            );
            let out65 = read_f32s(&r65.buffers[2]);
            for r in 0..32usize {
                for c in 0..32usize {
                    let mut want = 0.0f64;
                    for kk in 0..65usize {
                        want += (a65[r * 65 + kk] as f64) * (b65[c * 65 + kk] as f64);
                    }
                    assert!((out65[r * 32 + c] as f64 - want).abs() < 1e-4);
                }
            }
        }

        // 4. Dropped-request & metadata-drift guards:
        // - sm_89 FP8 output reports consistent `plan.ptx_version == (8, 4)` (matching `.version 8.4`).
        let sm89_fp8 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm89,
        req: GemmPlanRequest {
            output_dtype: GemmOutputDType::F8E4M3,
            epilogue: GemmEpilogue::ResidualAdd,
            m: 128,
            n: 128,
            k: 64,
            uses_pdl: false,
            ..base
        },
        b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert_eq!(sm89_fp8.plan.ptx_version, (8, 4));
        assert_eq!(sm89_fp8.module.ptx_version, (8, 4));

        // - Ungathered TGMM 512x256x256 advertises `grid_block_n == 1` (matching emitted band-1 walk).
        let p_tgmm_ung = derive_gemm_plan(
            GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                output_dtype: GemmOutputDType::F32,
                m: 512,
                n: 256,
                k: 256,
                groups: 4,
                uses_pdl: false,
                ..base
            },
            b200,
        )
        .unwrap();
        assert_eq!(p_tgmm_ung.grid_block_n, 1);

        // - Unsupported grouped flags (`persistent=false`, `uses_clc=true`), mismatched
        // `(kind, gather_mode)`, and `emit_stage4_gemm_ptx(GroupedGmm)` are explicitly rejected;
        // multi-stage Blackwell `gmm` (`requested_stages=3`) now runs natively on `tcgen05` + TMA.
        assert!(derive_gemm_plan(GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 4, persistent: false, uses_pdl: false, ..base }, b200).is_err());
        assert!(derive_gemm_plan(GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 4, uses_clc: true, uses_pdl: false, ..base }, b200).is_err());
        let p_gmm3 = derive_gemm_plan(GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 4, requested_stages: 3, uses_pdl: false, ..base }, b200).unwrap();
        assert_eq!(p_gmm3.stages, 3);
        assert!(p_gmm3.uses_tma && p_gmm3.tmem_columns > 0);
        for gather_mode in [GemmGatherMode::GatheredSteps, GemmGatherMode::GatheredBoth] {
            assert!(derive_gemm_plan(GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, gather_mode, groups: 4, uses_pdl: false, ..base }, b200).is_err());
        }
        assert!(emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm80, req: GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 4, uses_pdl: false, ..base }, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).is_err());

        // 5. Planner/emitter parity: SM120 step128 512x256x256, SM100 MXFP8 M=64, H100 grouped, TGMM non-Plain.
        let s120_req = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::StepScales1x128,
            m: 512,
            n: 256,
            k: 256,
            uses_pdl: false,
            ..base
        };
        let s120_plan = derive_gemm_plan(s120_req, s120_facts).unwrap();
        assert_eq!((s120_plan.tile_m, s120_plan.tile_n, s120_plan.tile_k), (64, 64, 128));
        let s120_spec = Stage4GemmSpec { target_sm: TargetSm::Sm120a, req: s120_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let s120_emitted = plan_stage4_gemm_with_facts(s120_spec, s120_facts).unwrap().launch_plan.unwrap();
        let s120_k = emit_stage4_gemm_ptx(s120_spec).unwrap();
        assert_eq!(s120_k.smem_bytes, s120_emitted.smem_bytes);
        let (sbox_m, sbox_n) = derive_gemm_tma_box_mn(s120_emitted, s120_req.epilogue);
        let stma_a = derive_tma_2d_descriptor(
            512, 256, true, sbox_m, s120_emitted.tile_k, MmaDType::F8E4M3, TargetSm::Sm120a, s120_emitted.swizzle,
        )
        .unwrap();
        let stma_b = derive_tma_2d_descriptor(
            256, 256, true, sbox_n, s120_emitted.tile_k, MmaDType::F8E4M3, TargetSm::Sm120a, s120_emitted.swizzle,
        )
        .unwrap();
        validate_stage4_launch_against_abi(
            &s120_k.formal_abi,
            &[
                Kpb::TmaInput { arg_index: 0, spec: stma_a },
                Kpb::TmaInput { arg_index: 1, spec: stma_b },
                Kpb::DeviceArg(2),
                Kpb::DeviceArg(3),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(512),
                Kpb::ScalarU32(256),
                Kpb::ScalarU32(256),
            ],
            TargetSm::Sm120a,
            &[
                buf2(Bt::F8E4M3Fn, 512, 256),
                buf2(Bt::F8E4M3Fn, 256, 256),
                buf2(Bt::F32, 2, 512),
                buf2(Bt::F32, 2, 256),
            ],
            &[buf2(Bt::Bf16, 512, 256)],
            [s120_emitted.active_ctas, 1, 1],
            s120_k.formal_abi.required_block,
            s120_k.formal_abi.required_cluster,
            s120_k.smem_bytes,
            Some(&[]),
        )
        .unwrap();

        let mx_req = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::BlockScaledMxFp8,
            m: 64,
            n: 128,
            k: 256,
            uses_pdl: false,
            ..base
        };
        let mx_plan = derive_gemm_plan(mx_req, b200).unwrap();
        assert_eq!((mx_plan.tile_m, mx_plan.tile_n, mx_plan.tmem_turns, mx_plan.tmem_columns), (128, 128, 1, 256));
        let mx_spec = Stage4GemmSpec { target_sm: TargetSm::Sm100a, req: mx_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let mx_emitted = plan_stage4_gemm_with_facts(mx_spec, b200).unwrap();
        let mx_k = emit_stage4_gemm_ptx(mx_spec).unwrap();
        assert_eq!(mx_k.tmem_columns, mx_emitted.tmem_columns);

        let hg_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            m: 512,
            n: 256,
            k: 256,
            groups: 8,
            uses_pdl: false,
            ..base
        };
        let hg_spec = GroupedGemmSpec { target_sm: TargetSm::Sm90a, req: hg_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let hg_plan = derive_gemm_plan(hg_req, h_facts).unwrap();
        let hg_planned = plan_grouped_gmm_with_facts(hg_spec, h_facts).unwrap();
        let hg_k = emit_grouped_gmm_ptx(hg_spec).unwrap();
        // Eight groups share the 512 rows 64 each: a tile of 64 rows, one consumer warpgroup beside the producer's.
        assert_eq!((hg_plan.tile_m, hg_plan.warpgroups, hg_plan.threads_per_block), (64, 1, 256));
        assert_eq!(hg_k.threads_per_block, hg_planned.threads_per_block);
        assert_eq!(hg_k.smem_bytes, hg_planned.launch_plan.unwrap().smem_bytes);
        assert!(hg_plan.uses_tma && hg_k.uses_tma);
        assert_eq!(hg_plan.swizzle, SwizzleMode::B128);

        let bad_tgmm = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            epilogue: GemmEpilogue::Silu,
            groups: 4,
            uses_pdl: false,
            ..base
        };
        assert!(derive_gemm_plan(bad_tgmm, h_facts).is_err());
        assert!(emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm90a, req: bad_tgmm, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).is_err());
    }

    #[test]
    fn behavioral_witness_stage4_fp4_stride_routing_and_lone_overrides() {
        use crate::codegen::abi::validate_stage4_launch_against_abi;
        use crate::codegen::gemm::persistent::{Stage4GemmSpec, emit_stage4_gemm_ptx};
        use crate::codegen::gemm::plan::{
            GemmEpilogue, GemmOutputDType, GemmPlanError, GemmPlanRequest,
            GemmScaleMode, derive_blackwell_tmem_turns, derive_gemm_plan,
        };
        use crate::codegen::machine::launch::{ParamVal, read_f32s, run_ptx_grid};
        use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};

        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let sm120 = NvidiaTargetFacts::for_sm(TargetSm::Sm120a).unwrap();
        let base = base_stage4_req();

        // 1. Odd-K FP4 (`K=63`, `K=65`) is rejected consistently by planner & emitter across all Blackwell targets.
        for sm in [TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            for odd_k in [63u32, 65] {
                for dt in [MmaDType::NvFp4, MmaDType::MxFp4] {
                    let req = GemmPlanRequest {
                        dtype: dt,
                        scale_mode: GemmScaleMode::None,
                        m: 128,
                        n: 128,
                        k: odd_k,
                        uses_pdl: false,
                        ..base
                    };
                    assert_eq!(derive_gemm_plan(req, facts), Err(GemmPlanError::InvalidDimensions));
                    assert!(emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm, req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).is_err());
                }
            }
        }

        // 2. Even non-16B-aligned FP4 (`K=80`, `K=96`, `K=144`) on Blackwell DC keeps `tcgen05.mma`
        //    (`!uses_tma`, `tmem_columns >= 128`), rejects runtime odd
        //    `F4E2M1Fn [128, 65]`, populates full `ceil(tile_n/32)` B-scale panels for wide
        //    `tile_n = 192 / 256` (both NVFP4 and MXFP4 including `id_a = id_b = 2`), and reserves
        //    exact TMEM columns (`tile_n = 248 -> 248 + 12 = 260 -> 512`, no 256-col overflow!).
        assert_eq!(derive_blackwell_tmem_turns(8, false, 512), Ok((2, 32)));
        assert_eq!(derive_blackwell_tmem_turns(16, false, 512), Ok((2, 32)));
        assert_eq!(derive_blackwell_tmem_turns(112, true, 512), Ok((2, 256)));
        assert_eq!(derive_blackwell_tmem_turns(192, true, 512), Ok((2, 512)));
        assert_eq!(derive_blackwell_tmem_turns(248, true, 512), Ok((2, 512)));
        assert_eq!(derive_blackwell_tmem_turns(256, true, 512), Ok((1, 512)));
        assert_eq!(plan::derive_blackwell_tmem_turns_with_scales(240, 24, 512), Ok((2, 512)));
        assert_eq!(plan::derive_blackwell_tmem_turns_with_scales(224, 48, 512), Ok((2, 512)));

        // Attention and the transposed stages of a chunked recurrence have no transposed TF32 on Blackwell, whose tensor
        // cores read it only swizzled in pieces of 32 bytes (PTX ISA 9.7.18.10.1).
        assert_eq!(
            crate::codegen::attention::plan::validate_prefill_tiles(
                NvidiaIsaFamily::BlackwellTcgen05Tmem,
                false,
                MmaDType::Tf32,
                128,
                64,
                64,
                64,
                false,
            ),
            Err(crate::codegen::attention::plan::AttentionPlanError::UnsupportedDTypeOnTarget)
        );
        for (stage, ok) in [
            (crate::codegen::recurrence::RecurrenceStage::IntraChunkSolve, true),
            (crate::codegen::recurrence::RecurrenceStage::InterChunkState, false),
            (crate::codegen::recurrence::RecurrenceStage::ChunkOutput, false),
        ] {
            let res = crate::codegen::recurrence::plan::validate_chunked_recurrence_tiles(
                crate::codegen::recurrence::plan::ChunkedRecurrenceConfig {
                    family: NvidiaIsaFamily::BlackwellTcgen05Tmem,
                    stage,
                    dtype: MmaDType::Tf32,
                    decay: crate::codegen::recurrence::DecayKind::PerHead,
                    chunk_size: 64,
                    key_dim: 64,
                    value_block: 64,
                    stages: 2,
                },
            );
            assert_eq!(res.is_ok(), ok, "Blackwell TF32 recurrence stage {stage:?}");
        }

        // Block-scaled TGMM requires TMA (all real Blackwell targets have TMA and 16B-aligned
        // M_tok multiples); synthetic `supports_tma: false` targets are refused cleanly.
        let mxfp8_tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::F8E4M3,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::BlockScaledMxFp8,
            gather_mode: GemmGatherMode::None,
            m: 1024,
            n: 128,
            k: 128,
            groups: 2,
            persistent: true,
            accumulate: false,
            tiled_scales: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 64,
            requested_stages: 0,
            requested_splits: 1,
        };
        let sm100_no_tma = NvidiaTargetFacts {
            supports_tma: false,
            ..NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap()
        };
        assert!(matches!(
            grouped::emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: TargetSm::Sm100a,
                    req: mxfp8_tgmm_req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                sm100_no_tma,
            ),
            Err(EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily))
        ));

        // Unscaled FP4 `GroupedTgmm` (`scale_mode=None`) must be refused cleanly.
        assert!(
            grouped::emit_grouped_tgmm_ptx(GroupedGemmSpec {
                target_sm: TargetSm::Sm100a,
                req: GemmPlanRequest {
                    dtype: MmaDType::NvFp4,
                    scale_mode: GemmScaleMode::None,
                    requested_tile_k: 64,
                    ..mxfp8_tgmm_req
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            })
            .is_err()
        );
        let decode_e2m1 = |nib: u8| -> f64 {
            const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = MAG[(nib & 0x7) as usize];
            if (nib & 0x8) != 0 { -v } else { v }
        };
        for &(dt, n, req_tn, plan_k, k_len, exp_tk) in &[
            (MmaDType::NvFp4, 64usize, 0u32, 80u32, 80usize, 64u32),
            (MmaDType::NvFp4, 64, 0, 80, 96, 64),
            (MmaDType::NvFp4, 64, 0, 144, 144, 128),
            (MmaDType::NvFp4, 192, 192, 80, 80, 64),
            (MmaDType::NvFp4, 256, 256, 80, 80, 64),
            (MmaDType::MxFp4, 192, 192, 80, 80, 64),
            (MmaDType::MxFp4, 192, 192, 144, 144, 128),
            (MmaDType::MxFp4, 256, 256, 80, 80, 64),
        ] {
            let m = 128usize;
            let req = GemmPlanRequest {
                dtype: dt,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                m: m as u32,
                n: n as u32,
                k: plan_k,
                requested_tile_n: req_tn,
                persistent: false,
                uses_pdl: false,
                ..base
            };
            let plan = derive_gemm_plan(req, b200).unwrap();
            assert!(!plan.uses_tma);
            assert_eq!((plan.tile_m, plan.tile_n, plan.tile_k), (128, n as u32, exp_tk));
            assert!(plan.tmem_columns >= 128);
            let spec = Stage4GemmSpec { target_sm: TargetSm::Sm100a,
            req,
            b_kn: false,
            b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
            let planned = plan_stage4_gemm_with_facts(spec, b200).unwrap();
            let p_launch = planned.launch_plan.unwrap();
            let cta_grp = if p_launch.uses_cta_group_2 { 2 } else { 1 };
            let p_grid = [
                (n as u32).div_ceil(p_launch.tile_n) * cta_grp,
                (m as u32).div_ceil(p_launch.tile_m),
                1,
            ];
            let kern = emit_stage4_gemm_ptx(spec)
            .unwrap();
            assert!(!kern.uses_tma);
            assert_eq!(kern.tmem_columns, planned.tmem_columns);
            let exp_kind = if matches!(dt, MmaDType::NvFp4) {
                format!("tcgen05.mma.cta_group::{cta_grp}.kind::mxf4nvf4")
            } else {
                format!("tcgen05.mma.cta_group::{cta_grp}.kind::mxf4.block_scale")
            };
            assert!(kern.ptx_text.contains(&exp_kind));
            assert!(!kern.ptx_text.contains("mma.sync."));

            let bindings = [
                Kpb::DeviceArg(0),
                Kpb::DeviceArg(1),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(m as u32),
                Kpb::ScalarU32(n as u32),
                Kpb::ScalarU32(k_len as u32),
            ];
            for (in_dt, in_k) in [(Bt::U8, k_len as u64 / 2), (Bt::F4E2M1Fn, k_len as u64)] {
                validate_stage4_launch_against_abi(
                    &kern.formal_abi,
                    &bindings,
                    TargetSm::Sm100a,
                    &[buf2(in_dt, m as u64, in_k), buf2(in_dt, n as u64, in_k)],
                    &[buf2(Bt::F32, m as u64, n as u64)],
                    p_grid,
                    kern.formal_abi.required_block,
                    kern.formal_abi.required_cluster,
                    kern.smem_bytes,
                    Some(&[]),
                )
                .unwrap();
            }
            // Runtime odd native `F4E2M1Fn [128, 65]` MUST be rejected by `LogicalMultipleOf(2)`.
            let odd_bindings = [
                Kpb::DeviceArg(0),
                Kpb::DeviceArg(1),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(m as u32),
                Kpb::ScalarU32(n as u32),
                Kpb::ScalarU32(65),
            ];
            assert!(
                validate_stage4_launch_against_abi(
                    &kern.formal_abi,
                    &odd_bindings,
                    TargetSm::Sm100a,
                    &[buf2(Bt::F4E2M1Fn, m as u64, 65), buf2(Bt::F4E2M1Fn, n as u64, 65)],
                    &[buf2(Bt::F32, m as u64, n as u64)],
                    p_grid,
                    kern.formal_abi.required_block,
                    kern.formal_abi.required_cluster,
                    kern.smem_bytes,
                    Some(&[]),
                )
                .is_err()
            );

            // Execute the real emitted `tcgen05` FP4 kernel in `ptx_eval` with distinct nibbles across
            // every K-tile AND every column panel (including `A[:,0]=B[:,0]=1` so cols >= 128 catch
            // uninitialized B-scale columns immediately!) and compare against exact `f64`.
            let kbytes = k_len / 2;
            let mut a_packed = vec![0u8; m * kbytes];
            let mut b_packed = vec![0u8; n * kbytes];
            let mut a_ref = vec![0.0f64; m * k_len];
            let mut b_ref = vec![0.0f64; n * k_len];
            let nibs: [u8; 8] = [0x0, 0x1, 0x2, 0x3, 0x4, 0x9, 0xA, 0xB];
            for r in 0..m {
                for kk in 0..k_len {
                    let nib = if kk == 0 {
                        0x2 // exact 1.0
                    } else if (r + kk) % 7 == 0 || kk == k_len - 1 || kk == 64 {
                        nibs[(r * 3 + kk * 5) % nibs.len()]
                    } else {
                        0
                    };
                    a_ref[r * k_len + kk] = decode_e2m1(nib);
                    a_packed[r * kbytes + (kk >> 1)] |= nib << ((kk & 1) * 4);
                }
            }
            for c in 0..n {
                for kk in 0..k_len {
                    let nib = if kk == 0 {
                        0x2 // exact 1.0
                    } else if (c * 2 + kk) % 5 == 0 || kk == k_len - 1 || kk == 64 {
                        nibs[(c * 7 + kk * 3 + 1) % nibs.len()]
                    } else {
                        0
                    };
                    b_ref[c * k_len + kk] = decode_e2m1(nib);
                    b_packed[c * kbytes + (kk >> 1)] |= nib << ((kk & 1) * 4);
                }
            }
            let res = run_ptx_grid(
                &kern.ptx_text,
                [p_grid[0], p_grid[1]],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k_len as u32)),
                ],
                vec![a_packed, b_packed, vec![0u8; m * n * 4]],
            );
            let got = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let mut exp = 0.0f64;
                    for kk in 0..k_len {
                        exp += a_ref[r * k_len + kk] * b_ref[c * k_len + kk];
                    }
                    let err = (got[r * n + c] as f64 - exp).abs();
                    assert!(
                        err < 1e-4,
                        "sm_100a tcgen05 {dt:?} N={n} K={k_len} mismatch at ({r},{c}): got {} vs exp {exp}",
                        got[r * n + c]
                    );
                }
            }
        }

        // 3. Lone overrides solve the free dimension / CTA count against full divisibility & area limits.
        // 3a. `sm_103a` BF16 512x48x64 SwiGLU, lone `requested_tile_n=24` -> 1-CTA `(128, 24)`.
        let req_n24 = GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            m: 512,
            n: 48,
            k: 64,
            requested_tile_n: 24,
            uses_pdl: false,
            ..base
        };
        let p_n24 = derive_gemm_plan(req_n24, b300).unwrap();
        assert_eq!((p_n24.tile_m, p_n24.tile_n, p_n24.cluster_ctas, p_n24.uses_cta_group_2), (128, 24, 1, false));
        emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm103a, req: req_n24, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();

        // 3b. `sm_103a` BF16 512x384x64 SwiGLU -> MXFP8, lone `requested_tile_n=192` -> 1-CTA `(128, 192)` (96-col seg).
        let req_n192 = GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            output_dtype: GemmOutputDType::MxFp8,
            m: 512,
            n: 384,
            k: 64,
            requested_tile_n: 192,
            uses_pdl: false,
            ..base
        };
        let p_n192 = derive_gemm_plan(req_n192, b300).unwrap();
        assert_eq!((p_n192.tile_m, p_n192.tile_n, p_n192.cluster_ctas, p_n192.uses_cta_group_2), (128, 192, 1, false));
        emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm103a, req: req_n192, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();

        // 3c. `sm_120a` F8E4M3 step128 512x256x256, lone `requested_tile_m=128` -> `(128, 32)` fitting area 4096.
        let req_m128 = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::StepScales1x128,
            m: 512,
            n: 256,
            k: 256,
            requested_tile_m: 128,
            uses_pdl: false,
            ..base
        };
        let p_m128 = derive_gemm_plan(req_m128, sm120).unwrap();
        assert_eq!((p_m128.tile_m, p_m128.tile_n, p_m128.tile_k), (128, 32, 128));
        emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm120a, req: req_m128, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();

        // 3d. `sm_120a` BF16 512x512x512, lone `requested_tile_n=256` -> `(96, 256)` fitting area 24576;
        //     unsatisfiable lone `requested_tile_m=256` on `step128 + SwiGLU` still rejects cleanly.
        let req_n256 = GemmPlanRequest {
            m: 512,
            n: 512,
            k: 512,
            requested_tile_n: 256,
            uses_pdl: false,
            ..base
        };
        let p_n256 = derive_gemm_plan(req_n256, sm120).unwrap();
        assert_eq!((p_n256.tile_m, p_n256.tile_n), (96, 256));
        let req_unsat = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::StepScales1x128,
            epilogue: GemmEpilogue::SwigluPacked,
            m: 512,
            n: 256,
            k: 256,
            requested_tile_m: 256,
            uses_pdl: false,
            ..base
        };
        assert_eq!(derive_gemm_plan(req_unsat, sm120), Err(GemmPlanError::TileUnsupportedOnFamily));

        // 4. Sibling `emit_gemm_ptx` shares exact TMEM panel sizing (`tile_n=248 -> 512`),
        //    multi-chunk B-scale initialization (`tile_n=192` cols >= 128), and `0x3FFF` desc mask;
        //    and Stage 4 block-scaled NVFP4/MXFP8 accept `tile_n=192` with nonuniform B scales
        //    across column 128 (`StepScales1x128` still retains its 128-register cap).
        let sib_248 = emit_gemm_ptx(&GemmCodegenSpec {
            symbol: "wide248".into(),
            target_sm: TargetSm::Sm100a,
            dtype: MmaDType::NvFp4,
            tile_m: 128,
            tile_n: 248,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 1,
            swizzle: SwizzleMode::B32,
            uses_cta_group_2: false,
            uses_pdl: false,
            allow_nonportable_cluster: false,
        })
        .unwrap();
        assert_eq!(sib_248.tmem_columns, 512);

        let sib_192 = emit_gemm_ptx(&GemmCodegenSpec {
            symbol: "wide".into(),
            target_sm: TargetSm::Sm100a,
            dtype: MmaDType::NvFp4,
            tile_m: 128,
            tile_n: 192,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 1,
            swizzle: SwizzleMode::B32,
            uses_cta_group_2: false,
            uses_pdl: false,
            allow_nonportable_cluster: false,
        })
        .unwrap();
        assert_eq!(sib_192.tmem_columns, 256);
        let mut sib_a = vec![0u8; 128 * 32];
        let mut sib_b = vec![0u8; 192 * 32];
        for r in 0..128 {
            sib_a[r * 32] = 0x02; // A[r, 0] = 1.0
        }
        for c in 0..192 {
            sib_b[c * 32] = 0x02; // B[c, 0] = 1.0
        }
        let sib_res = run_ptx_grid(
            &sib_192.ptx_text,
            [1, 1],
            sib_192.threads_per_block,
            sib_192.smem_bytes,
            &[
                ("out_ptr", ParamVal::Buf(0)),
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: 128,
                        cols: 32,
                        box_rows: 128,
                        box_cols: 32,
                        elem_bytes: 1,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 2,
                        rows: 192,
                        cols: 32,
                        box_rows: 192,
                        box_cols: 32,
                        elem_bytes: 1,
                    },
                ),
                ("k_tiles", ParamVal::U32(1)),
                ("ld_out", ParamVal::U32(192)),
            ],
            vec![vec![0u8; 128 * 192 * 4], sib_a, sib_b],
        );
        let sib_out = read_f32s(&sib_res.buffers[0]);
        for r in 0..128 {
            for c in 0..192 {
                assert!(
                    (sib_out[r * 192 + c] - 1.0).abs() < 1e-5,
                    "sibling emit_gemm_ptx NvFp4 N=192 mismatch at ({r},{c}): got {}",
                    sib_out[r * 192 + c]
                );
            }
        }

        // Stage 4 block-scaled NVFP4 `M=128, N=192, K=256`: auto-derived plan takes `tile_k=256`
        // (batched 4-subtile TMEM scale staging); explicit `requested_tile_k=128` exercises two
        // K=128 byte-addressed `Uint8` TMA tiles across `k_idx=0,1` and nonuniform UE4M3 scales.
        let bs_nv_auto_req = GemmPlanRequest {
            dtype: MmaDType::NvFp4,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            m: 128,
            n: 192,
            k: 256,
            requested_tile_n: 192,
            persistent: false,
            uses_pdl: false,
            ..base
        };
        let bs_nv_auto_plan = derive_gemm_plan(bs_nv_auto_req, b200).unwrap();
        assert_eq!((bs_nv_auto_plan.tile_m, bs_nv_auto_plan.tile_n, bs_nv_auto_plan.tile_k), (128, 192, 256));
        assert_eq!((bs_nv_auto_plan.tmem_turns, bs_nv_auto_plan.tmem_columns), (1, 256));
        let bs_nv_req = GemmPlanRequest {
            requested_tile_k: 128,
            ..bs_nv_auto_req
        };
        let bs_nv_plan = derive_gemm_plan(bs_nv_req, b200).unwrap();
        assert_eq!((bs_nv_plan.tile_m, bs_nv_plan.tile_n, bs_nv_plan.tile_k), (128, 192, 128));
        assert_eq!((bs_nv_plan.tmem_turns, bs_nv_plan.tmem_columns), (1, 256));
        let bs_nv_k = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm100a,
        req: bs_nv_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        let decode_ue4m3 = |byte: u8| -> f64 {
            let exp = (byte >> 3) & 0xF;
            let man = byte & 0x7;
            if exp == 0 {
                (man as f64) * 2.0f64.powi(-9)
            } else {
                (1.0 + (man as f64) / 8.0) * 2.0f64.powi((exp as i32) - 7)
            }
        };
        let sf_pool: [u8; 5] = [0x38, 0x3C, 0x40, 0x34, 0x30]; // 1.0, 1.5, 2.0, 0.75, 0.5 (prime period 5)
        let mut bs_a = vec![0u8; 128 * 128];
        let mut bs_b = vec![0u8; 192 * 128];
        let mut bs_sfa = vec![0u8; 128 * 16];
        let mut bs_sfb = vec![0u8; 192 * 16];
        let mut bs_a_ref = vec![0.0f64; 128 * 256];
        let mut bs_b_ref = vec![0.0f64; 192 * 256];
        let active_ks = [0usize, 16, 64, 80, 112, 128, 144, 192, 208, 240];
        for r in 0..128 {
            for kb in 0..16 {
                bs_sfa[r * 16 + kb] = sf_pool[(r + kb + (kb / 4) * 3) % sf_pool.len()];
            }
            for kk in active_ks {
                let nib = if (r + kk) % 2 == 0 { 0x2u8 } else { 0x3u8 }; // 1.0 or 1.5
                bs_a[r * 128 + (kk >> 1)] |= nib << ((kk & 1) * 4);
                bs_a_ref[r * 256 + kk] = decode_e2m1(nib) * decode_ue4m3(bs_sfa[r * 16 + kk / 16]);
            }
        }
        for c in 0..192 {
            for kb in 0..16 {
                bs_sfb[c * 16 + kb] =
                    sf_pool[(c * 3 + (c / 128) * 2 + kb + (kb / 4) * 3 + 1) % sf_pool.len()];
            }
            for kk in active_ks {
                let nib = if (c + kk) % 3 == 0 { 0xAu8 } else { 0x2u8 }; // -1.0 or 1.0
                bs_b[c * 128 + (kk >> 1)] |= nib << ((kk & 1) * 4);
                bs_b_ref[c * 256 + kk] = decode_e2m1(nib) * decode_ue4m3(bs_sfb[c * 16 + kk / 16]);
            }
        }
        let bs_tma_a = bs_nv_k
            .formal_abi
            .tma_expectations
            .iter()
            .find(|t| t.param_index == 0)
            .expect("tmap_a expectation");
        let bs_tma_b = bs_nv_k
            .formal_abi
            .tma_expectations
            .iter()
            .find(|t| t.param_index == 1)
            .expect("tmap_b expectation");
        let bs_cluster_x = bs_nv_k.formal_abi.required_cluster[0].max(1);
        let bs_res = run_ptx_grid(
            &bs_nv_k.ptx_text,
            [bs_cluster_x, 1],
            bs_nv_k.threads_per_block,
            bs_nv_k.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 0,
                        rows: 128,
                        cols: 128,
                        box_rows: bs_tma_a.box_dim[1],
                        box_cols: bs_tma_a.box_dim[0],
                        elem_bytes: 1,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: 192,
                        cols: 128,
                        box_rows: bs_tma_b.box_dim[1],
                        box_cols: bs_tma_b.box_dim[0],
                        elem_bytes: 1,
                    },
                ),
                ("p_sfa", ParamVal::Buf(2)),
                ("p_sfb", ParamVal::Buf(3)),
                out_bound(&bs_nv_k, 4, 128, 192, 4),
                ("p_m", ParamVal::U32(128)),
                ("p_n", ParamVal::U32(192)),
                ("p_k", ParamVal::U32(256)),
            ],
            vec![bs_a, bs_b, bs_sfa, bs_sfb, vec![0u8; 128 * 192 * 4]],
        );
        let bs_out = read_f32s(&bs_res.buffers[4]);
        for r in 0..128 {
            for c in 0..192 {
                let mut exp = 0.0f64;
                for kk in active_ks {
                    exp += bs_a_ref[r * 256 + kk] * bs_b_ref[c * 256 + kk];
                }
                let err = (bs_out[r * 192 + c] as f64 - exp).abs();
                assert!(
                    err < 1e-4,
                    "sm_100a BlockScaledNvFp4 K=256 N=192 mismatch at ({r},{c}): got {} vs exp {exp}",
                    bs_out[r * 192 + c]
                );
            }
        }

        // MXFP8 block-scaled also allows `requested_tile_n=192`; `StepScales1x128` keeps its 128 cap.
        let bs_mx_req = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::BlockScaledMxFp8,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            m: 128,
            n: 192,
            k: 128,
            requested_tile_n: 192,
            uses_pdl: false,
            ..base
        };
        assert_eq!(derive_gemm_plan(bs_mx_req, b200).unwrap().tile_n, 192);
        emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm100a, req: bs_mx_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
        let step_192 = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::StepScales1x128,
            m: 128,
            n: 192,
            k: 128,
            requested_tile_n: 192,
            uses_pdl: false,
            ..base
        };
        assert_eq!(derive_gemm_plan(step_192, b200), Err(GemmPlanError::TileUnsupportedOnFamily));
    }

    #[test]
    fn behavioral_witness_planar_snake_and_shared_nvfp4_zero_scale_parity() {
        use crate::codegen::gemm::epilogue::{
            emit_epilogue_elem_f32, emit_planar_snake_coords, emit_quadlane_block_quantize_store,
            emit_thread_block_quantize_store, emit_warp_block_quantize_store,
        };
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::rows::plan::{BlockQuantFormat, BlockQuantizeSpec};
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, run_ptx_grid};
        use crate::codegen::rows::quantize::emit_block_quantize_ptx;

        // 1. Planar-snake bijection across partial edge band (`tm=5, tn=7, band=3`) and `band=1`.
        for (tm, tn, band) in [(5u32, 7u32, 3u32), (4u32, 6u32, 1u32)] {
            let total = (tm * tn) as usize;
            let mut body = vec![
                "ld.param.u64 %rd_out, [p_out];".into(),
                "cvta.to.global.u64 %rd_out, %rd_out;".into(),
                "ld.param.u32 %r_tm, [p_tm];".into(),
                "ld.param.u32 %r_tn, [p_tn];".into(),
                "mov.u32 %r_t, %tid.x;".into(),
                format!("setp.ge.u32 %p_oob, %r_t, {total};"),
                "@%p_oob bra L_DONE;".into(),
            ];
            emit_planar_snake_coords(&mut body, "%r_t", "%r_tm", "%r_tn", band, "%r_m", "%r_n");
            body.extend([
                "mul.wide.u32 %rd_off, %r_t, 8;".into(),
                "add.u64 %rd_ptr, %rd_out, %rd_off;".into(),
                "st.global.u32 [%rd_ptr], %r_m;".into(),
                "st.global.u32 [%rd_ptr + 4], %r_n;".into(),
                "L_DONE: ret;".into(),
            ]);
            let k = PtxKernel {
                name: "w_snake".into(),
                params: vec![
                    PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                    PtxParam { name: "p_tm".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                    PtxParam { name: "p_tn".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                ],
                directives: KernelDirectives {
                    reqntid: Some([64, 1, 1]),
                    maxntid: None,
                    minnctapersm: None,
                    reqnctapercluster: None,
                },
                extern_shared_sym: None,
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_ps0"]),
                    PtxRegDecl::named(
                        PtxType::U32,
                        &[
                            "%r_tm", "%r_tn", "%r_t", "%r_m", "%r_n", "%r_ps0", "%r_ps1",
                            "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
                        ],
                    ),
                    PtxRegDecl::named(PtxType::U64, &["%rd_out", "%rd_off", "%rd_ptr"]),
                ],
                body: body.into(),
            };
            let ptx = PtxModule {
                ptx_version: (8, 7),
                target_sm: TargetSm::Sm100a,
                kernels: vec![k],
                mma_throughput: false,
            }
            .emit_text()
            .unwrap();
            let res = run_ptx_grid(
                &ptx,
                [1, 1],
                64,
                0,
                &[
                    ("p_out", ParamVal::Buf(0)),
                    ("p_tm", ParamVal::U32(tm)),
                    ("p_tn", ParamVal::U32(tn)),
                ],
                vec![vec![0u8; total * 8]],
            );
            let mut seen = vec![false; total];
            let mut pairs = Vec::with_capacity(total);
            for chunk in res.buffers[0].as_chunks::<8>().0 {
                let m = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                let n = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                assert!(m < tm && n < tn, "out-of-range snake coord ({m},{n})");
                let idx = (m * tn + n) as usize;
                assert!(!seen[idx], "duplicate snake coord ({m},{n})");
                seen[idx] = true;
                pairs.push((m, n));
            }
            assert!(seen.into_iter().all(|v| v));
            if band == 3 {
                assert_eq!(pairs[(tm * 3) as usize], (tm - 1, 3));
            }
        }

        // 2. Shared NVFP4 zero-scale parity (`tensor_scale=1.0`, block of `-1/1024`):
        // scale rounds to 0, and BOTH `emit_thread_block_quantize_store` and
        // `emit_quadlane_block_quantize_store` MUST pack `+0.0` (`0x00`, NEVER `0x88`),
        // matching `rows::quantize::emit_block_quantize_ptx` bit-for-bit.
        let neg_sub = vec![-1.0f32 / 1024.0; 16];
        let rows_nv = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            format: BlockQuantFormat::NvFp4,
            transpose: false,
            tiled_scales: false,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: false,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 32,
        })
        .unwrap();
        let rows_res = run_ptx_grid(
            &rows_nv.ptx_text,
            [1, 1],
            32,
            rows_nv.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_codes", ParamVal::Buf(1)),
                ("p_scales", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(16)),
                ("p_tensor_scale", ParamVal::F32(1.0)),
            ],
            vec![f32_bytes(&neg_sub), vec![0xaa; 8], vec![0xaa; 1]],
        );
        assert_eq!(rows_res.buffers[2], vec![0x00]);
        assert_eq!(rows_res.buffers[1], vec![0x00; 8]);

        // Thread-owned GEMM epilogue quantizer (Blackwell `tcgen05` path): test BOTH `-1/1024` and `1.875, 1.125`.
        let mut tbody = vec![
            "ld.param.u64 %rd_in, [p_in]; cvta.to.global.u64 %rd_in, %rd_in;".into(),
            "ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into(),
            "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
            "ld.param.u64 %rd_os, [p_os]; cvta.to.global.u64 %rd_os, %rd_os;".into(),
            "ld.param.f32 %f_ts, [p_ts];".into(),
            "mov.u32 %r_tid, %tid.x; setp.ne.u32 %p_skip, %r_tid, 0; @%p_skip bra L_DONE;".into(),
            "mov.u32 %r_row, 0; mov.u32 %r_col0, 0; mov.u32 %r_ld, 16;".into(),
        ];
        let regs16: Vec<String> = (0..16u32).map(|c| format!("%f{c}")).collect();
        for (c, reg) in regs16.iter().enumerate() {
            tbody.push(format!("ld.global.f32 {reg}, [%rd_in + {}];", c * 4));
            tbody.push(format!("mov.u32 %r_c1, {c};"));
            emit_epilogue_elem_f32(
                &mut tbody,
                reg,
                GemmEpilogue::Bias,
                GemmOutputDType::NvFp4,
                false,
                Some("%rd_bias"),
                None,
                None,
                "%r_row",
                "%r_c1",
                "%r_ld",
            );
        }
        emit_thread_block_quantize_store(
            &mut tbody,
            &regs16,
            GemmOutputDType::NvFp4,
            false,
            false,
            "%rd_out",
            "%rd_os",
            Some("%f_ts"),
            "%r_row",
            "%r_col0",
            "%r_ld",
        );
        tbody.push("L_DONE: ret;".into());
        let emit_quant_test = |sm: TargetSm, name: &str, extra_bias: bool, mut reg_decls: Vec<PtxRegDecl>, body: Vec<String>| {
            let mut params = vec![PtxParam { name: "p_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
            if extra_bias {
                params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            }
            params.extend([
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_os".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_ts".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
            ]);
            reg_decls.extend([
                PtxRegDecl::named(PtxType::U16, &["%uh0"]),
                PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
                PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
                PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_out", "%rd_os", "%rd_ep_off", "%rd_ep_ptr"]),
                PtxRegDecl::named(PtxType::F32, &["%f_ts", "%f_qenc", "%f_qheld", "%f_qheld6", "%f_qsc", "%f_qdec", "%f_qden", "%f_qinv", "%f_qodd"]),
            ]);
            PtxModule {
                ptx_version: (8, 7),
                target_sm: sm,
                mma_throughput: false,
                kernels: vec![PtxKernel {
                    name: name.into(),
                    params,
                    directives: KernelDirectives { reqntid: Some([32, 1, 1]), ..KernelDirectives::default() },
                    extern_shared_sym: None,
                    reg_decls,
                    body: body.into(),
                }],
            }
            .emit_text()
            .unwrap()
        };
        let tk = emit_quant_test(
            TargetSm::Sm100a,
            "w_gemm_thread_nvfp4",
            true,
            vec![
                PtxRegDecl::named(PtxType::Pred, &["%p_skip", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos"]),
                PtxRegDecl::named(PtxType::B32, &["%b_qf16x2", "%b_qpair", "%r_pk0", "%r_pk1"]),
                PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_row", "%r_col0", "%r_ld", "%r_c1", "%r_cvt", "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qblk", "%r_qnblks"]),
                PtxRegDecl::named(PtxType::U64, &["%rd_bias"]),
                PtxRegDecl::bank(PtxType::F32, "%f", 16),
                PtxRegDecl::named(PtxType::F32, &["%f_ep_tmp"]),
            ],
            tbody,
        );
        let tres_zero = run_ptx_grid(
            &tk,
            [1, 1],
            32,
            0,
            &[
                ("p_in", ParamVal::Buf(0)),
                ("p_bias", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_os", ParamVal::Buf(3)),
                ("p_ts", ParamVal::F32(1.0)),
            ],
            vec![f32_bytes(&neg_sub), f32_bytes(&[0.0f32; 16]), vec![0xaa; 8], vec![0xaa; 1]],
        );
        assert_eq!(tres_zero.buffers[3], rows_res.buffers[2]);
        assert_eq!(tres_zero.buffers[2], rows_res.buffers[1], "thread quantizer must pack 0x00 (not 0x88) on -1/1024");

        // Quadlane-cooperative GEMM epilogue quantizer (Hopper/SM120 `mma.sync` path) on `-1/1024`.
        let mut qbody = vec![
            "ld.param.u64 %rd_in, [p_in]; cvta.to.global.u64 %rd_in, %rd_in;".into(),
            "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
            "ld.param.u64 %rd_os, [p_os]; cvta.to.global.u64 %rd_os, %rd_os;".into(),
            "ld.param.f32 %f_ts, [p_ts];".into(),
            "mov.u32 %r_tid, %tid.x; and.b32 %r_quad, %r_tid, 3; shl.b32 %r_pr, %r_quad, 1;".into(),
            "shr.u32 %r_row, %r_tid, 2; setp.eq.u32 %p_rok, %r_row, 0; mov.u32 %r_col0, 0; mov.u32 %r_ld, 16;".into(),
            "mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;".into(),
            "@!%p_rok bra L_QLD_DONE;".into(),
            "mul.wide.u32 %rd_ep_off, %r_pr, 4; add.u64 %rd_ep_ptr, %rd_in, %rd_ep_off;".into(),
            "ld.global.f32 %f0, [%rd_ep_ptr]; ld.global.f32 %f1, [%rd_ep_ptr + 4];".into(),
            "ld.global.f32 %f2, [%rd_ep_ptr + 32]; ld.global.f32 %f3, [%rd_ep_ptr + 36];".into(),
            "L_QLD_DONE:".into(),
        ];
        let qregs: Vec<String> = (0..4u32).map(|c| format!("%f{c}")).collect();
        emit_quadlane_block_quantize_store(
            &mut qbody,
            &qregs,
            GemmOutputDType::NvFp4,
            false,
            false,
            "%rd_out",
            "%rd_os",
            Some("%f_ts"),
            "%r_row",
            "%p_rok",
            "%r_col0",
            "%r_pr",
            "%r_ld",
            "qw",
        );
        qbody.push("ret;".into());
        let qk = emit_quant_test(
            TargetSm::Sm120a,
            "w_gemm_quad_nvfp4",
            false,
            vec![
                PtxRegDecl::named(PtxType::Pred, &["%p_rok", "%p_col_ok", "%p_store", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos"]),
                PtxRegDecl::named(PtxType::B32, &["%b_qsi", "%b_qso", "%b_qf16x2", "%b_qpair"]),
                PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_quad", "%r_pr", "%r_row", "%r_col0", "%r_ld", "%r_cvt", "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qblk", "%r_qnblks"]),
                PtxRegDecl::bank(PtxType::F32, "%f", 4),
            ],
            qbody,
        );
        let qres_zero = run_ptx_grid(
            &qk,
            [1, 1],
            32,
            0,
            &[
                ("p_in", ParamVal::Buf(0)),
                ("p_out", ParamVal::Buf(1)),
                ("p_os", ParamVal::Buf(2)),
                ("p_ts", ParamVal::F32(1.0)),
            ],
            vec![f32_bytes(&neg_sub), vec![0xaa; 8], vec![0xaa; 1]],
        );
        assert_eq!(qres_zero.buffers[2], rows_res.buffers[2]);
        assert_eq!(qres_zero.buffers[1], rows_res.buffers[1], "quadlane quantizer must pack 0x00 (not 0x88) on -1/1024");

        // Accurate vs fast NVFP4 parity across all three GEMM epilogue layouts (thread, quadlane,
        // warp) on exact BF16 peak `6.125` at `tscale = 1.0`: fast rounds to `0x38` (1.0), while
        // accurate takes the least E4M3 ceiling `0x39` (1.125) matching `rows` & `bits.nvfp4_blocks`.
        let mut peak6125 = vec![0.0f32; 16];
        peak6125[0] = 6.125;
        peak6125[1] = -3.0;
        let run_thread_case = |accurate: bool| -> (Vec<u8>, Vec<u8>) {
            let mut b = vec![
                "ld.param.u64 %rd_in, [p_in]; cvta.to.global.u64 %rd_in, %rd_in;".into(),
                "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
                "ld.param.u64 %rd_os, [p_os]; cvta.to.global.u64 %rd_os, %rd_os;".into(),
                "ld.param.f32 %f_ts, [p_ts]; mov.u32 %r_tid, %tid.x; setp.ne.u32 %p_skip, %r_tid, 0; @%p_skip bra L_DONE;".into(),
                "mov.u32 %r_row, 0; mov.u32 %r_col0, 0; mov.u32 %r_ld, 16;".into(),
            ];
            for c in 0..16u32 {
                b.push(format!("ld.global.f32 %f{c}, [%rd_in + {}];", c * 4));
            }
            emit_thread_block_quantize_store(
                &mut b, &regs16, GemmOutputDType::NvFp4, false, accurate,
                "%rd_out", "%rd_os", Some("%f_ts"), "%r_row", "%r_col0", "%r_ld",
            );
            b.push("L_DONE: ret;".into());
            let k = emit_quant_test(
                TargetSm::Sm100a,
                if accurate { "w_t_acc" } else { "w_t_fast" },
                false,
                vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p_skip", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos"]),
                    PtxRegDecl::named(PtxType::B32, &["%b_qf16x2", "%b_qpair", "%r_pk0", "%r_pk1"]),
                    PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_row", "%r_col0", "%r_ld", "%r_cvt", "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qblk", "%r_qnblks"]),
                    PtxRegDecl::bank(PtxType::F32, "%f", 16),
                ],
                b,
            );
            let r = run_ptx_grid(
                &k, [1, 1], 32, 0,
                &[("p_in", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)), ("p_os", ParamVal::Buf(2)), ("p_ts", ParamVal::F32(1.0))],
                vec![f32_bytes(&peak6125), vec![0; 8], vec![0; 1]],
            );
            (r.buffers[1].clone(), r.buffers[2].clone())
        };
        let run_quad_case = |accurate: bool| -> (Vec<u8>, Vec<u8>) {
            let mut b = vec![
                "ld.param.u64 %rd_in, [p_in]; cvta.to.global.u64 %rd_in, %rd_in;".into(),
                "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
                "ld.param.u64 %rd_os, [p_os]; cvta.to.global.u64 %rd_os, %rd_os;".into(),
                "ld.param.f32 %f_ts, [p_ts]; mov.u32 %r_tid, %tid.x; and.b32 %r_quad, %r_tid, 3; shl.b32 %r_pr, %r_quad, 1;".into(),
                "shr.u32 %r_row, %r_tid, 2; setp.eq.u32 %p_rok, %r_row, 0; mov.u32 %r_col0, 0; mov.u32 %r_ld, 16;".into(),
                "mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;".into(),
                "@!%p_rok bra L_QLD_DONE; mul.wide.u32 %rd_ep_off, %r_pr, 4; add.u64 %rd_ep_ptr, %rd_in, %rd_ep_off;".into(),
                "ld.global.f32 %f0, [%rd_ep_ptr]; ld.global.f32 %f1, [%rd_ep_ptr + 4]; ld.global.f32 %f2, [%rd_ep_ptr + 32]; ld.global.f32 %f3, [%rd_ep_ptr + 36]; L_QLD_DONE:".into(),
            ];
            emit_quadlane_block_quantize_store(
                &mut b, &qregs, GemmOutputDType::NvFp4, false, accurate,
                "%rd_out", "%rd_os", Some("%f_ts"), "%r_row", "%p_rok", "%r_col0", "%r_pr", "%r_ld", "qa",
            );
            b.push("ret;".into());
            let k = emit_quant_test(
                TargetSm::Sm120a,
                if accurate { "w_q_acc" } else { "w_q_fast" },
                false,
                vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p_rok", "%p_col_ok", "%p_store", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos"]),
                    PtxRegDecl::named(PtxType::B32, &["%b_qsi", "%b_qso", "%b_qf16x2", "%b_qpair"]),
                    PtxRegDecl::named(PtxType::U32, &["%r_tid", "%r_quad", "%r_pr", "%r_row", "%r_col0", "%r_ld", "%r_cvt", "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qblk", "%r_qnblks"]),
                    PtxRegDecl::bank(PtxType::F32, "%f", 4),
                ],
                b,
            );
            let r = run_ptx_grid(
                &k, [1, 1], 32, 0,
                &[("p_in", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)), ("p_os", ParamVal::Buf(2)), ("p_ts", ParamVal::F32(1.0))],
                vec![f32_bytes(&peak6125), vec![0; 8], vec![0; 1]],
            );
            (r.buffers[1].clone(), r.buffers[2].clone())
        };
        let run_warp_case = |accurate: bool| -> (Vec<u8>, Vec<u8>) {
            let mut b = vec![
                "ld.param.u64 %rd_in, [p_in]; cvta.to.global.u64 %rd_in, %rd_in;".into(),
                "ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into(),
                "ld.param.u64 %rd_os, [p_os]; cvta.to.global.u64 %rd_os, %rd_os;".into(),
                "ld.param.f32 %f_ts, [p_ts]; mov.u32 %r_col, %tid.x; mov.u32 %r_row, 0; mov.u32 %r_ld, 16;".into(),
                "setp.lt.u32 %p_in, %r_col, 16; mov.f32 %f_qv, 0f00000000; @!%p_in bra L_WLD;".into(),
                "mul.wide.u32 %rd_ep_off, %r_col, 4; add.u64 %rd_ep_ptr, %rd_in, %rd_ep_off; ld.global.f32 %f_qv, [%rd_ep_ptr]; L_WLD:".into(),
            ];
            emit_warp_block_quantize_store(
                &mut b, "%f_qv", GemmOutputDType::NvFp4, false, accurate,
                ("%rd_out", "%rd_os"), Some("%f_ts"), ("%r_row", "%r_col", "%r_ld"), "%p_in",
            );
            b.push("ret;".into());
            let k = emit_quant_test(
                TargetSm::Sm100a,
                if accurate { "w_w_acc" } else { "w_w_fast" },
                false,
                vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p_in", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos"]),
                    PtxRegDecl::named(PtxType::B32, &["%b_qf16x2", "%b_qpair"]),
                    PtxRegDecl::named(PtxType::U32, &["%r_row", "%r_col", "%r_ld", "%r_cvt", "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst", "%r_qblk", "%r_qnblks"]),
                    PtxRegDecl::named(PtxType::F32, &["%f_qv"]),
                ],
                b,
            );
            let r = run_ptx_grid(
                &k, [1, 1], 32, 0,
                &[("p_in", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)), ("p_os", ParamVal::Buf(2)), ("p_ts", ParamVal::F32(1.0))],
                vec![f32_bytes(&peak6125), vec![0; 8], vec![0; 1]],
            );
            (r.buffers[1].clone(), r.buffers[2].clone())
        };
        let (tf_c, tf_s) = run_thread_case(false);
        let (ta_c, ta_s) = run_thread_case(true);
        let (qf_c, qf_s) = run_quad_case(false);
        let (qa_c, qa_s) = run_quad_case(true);
        let (wf_c, wf_s) = run_warp_case(false);
        let (wa_c, wa_s) = run_warp_case(true);
        assert_eq!(tf_s, vec![0x38]);
        assert_eq!(qf_s, tf_s);
        assert_eq!(wf_s, tf_s);
        assert_eq!(qf_c, tf_c);
        assert_eq!(wf_c, tf_c);
        assert_eq!(ta_s, vec![0x39]);
        assert_eq!(qa_s, ta_s);
        assert_eq!(wa_s, ta_s);
        assert_eq!(qa_c, ta_c);
        assert_eq!(wa_c, ta_c);
        // Dense Blackwell NVFP4 GEMM symbol names must distinguish fast vs accurate.
        let dense_nv_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::NvFp4,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 256,
            n: 256,
            k: 256,
            groups: 1,
            accumulate: false,
            tiled_scales: true,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let dense_fast = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req: dense_nv_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        }).unwrap();
        let dense_acc = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req: GemmPlanRequest { accurate: true, ..dense_nv_req },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        }).unwrap();
        assert_ne!(dense_fast.module.kernels[0].name, dense_acc.module.kernels[0].name);

        // Also confirm `held * fp32(1/6)` rounding on `[1.875, 1.125, 0..]` at `tscale=0.2` -> scale `0x3d`, codes 7/5.
        let mut inp = vec![0.0f32; 16];
        let mut bias = vec![0.0f32; 16];
        inp[0] = 1.0;
        bias[0] = 0.875;
        inp[1] = 0.5;
        bias[1] = 0.625;
        let tres_hi = run_ptx_grid(
            &tk,
            [1, 1],
            32,
            0,
            &[
                ("p_in", ParamVal::Buf(0)),
                ("p_bias", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_os", ParamVal::Buf(3)),
                ("p_ts", ParamVal::F32(0.2)),
            ],
            vec![f32_bytes(&inp), f32_bytes(&bias), vec![0u8; 8], vec![0u8; 1]],
        );
        assert_eq!(tres_hi.buffers[3][0], 0x3d);
        assert_eq!(tres_hi.buffers[2][0] & 0x0f, 7);
        assert_eq!((tres_hi.buffers[2][0] >> 4) & 0x0f, 5);
    }

    #[test]
    fn behavioral_witness_stage4_theme6_halves_swizzle_and_tcgen05_wgmma_grouped() {
        use crate::codegen::abi::validate_stage4_launch_against_abi;
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_f32s, run_ptx_grid};
        use crate::codegen::tma::{
            BufferContract, BufferDType as Bt, KernelParamBinding as Kpb,
            derive_tma_2d_plan_with_swizzle, derive_tma_3d_plan_with_swizzle,
        };

        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let base = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 64,
            n: 192,
            k: 128,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 64,
            requested_tile_n: 192,
            requested_tile_k: 128,
            requested_stages: 0,
            requested_splits: 0,
        };

        // 1. `Tcgen05Rings64` 2D stream `halves_swizzle`: M=64, N=192 BF16 halves (96 cols = 192B)
        //    cap swizzle to B64, whereas M=64, N=256 (128 cols = 256B) and M=128, N=192 keep B128.
        let p64_192 = derive_gemm_plan(base, b300).unwrap();
        assert_eq!(p64_192.swizzle, SwizzleMode::B64);
        let p64_256 = derive_gemm_plan(
            GemmPlanRequest { n: 256, requested_tile_n: 256, ..base },
            b300,
        )
        .unwrap();
        assert_eq!(p64_256.swizzle, SwizzleMode::B128);
        let p128_192 = derive_gemm_plan(
            GemmPlanRequest { m: 128, requested_tile_m: 128, ..base },
            b300,
        )
        .unwrap();
        assert_eq!(p128_192.swizzle, SwizzleMode::B128);

        // 2. Upgraded Blackwell `tcgen05` + double-TMEM + 3D TMA `gmm` (gathered + ungathered) & `tgmm`.
        let gmm_gath_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            gather_mode: GemmGatherMode::GatheredRows,
            epilogue: GemmEpilogue::GegluPacked,
            m: 256,
            n: 256,
            k: 128,
            groups: 4,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            ..base
        };
        let gmm_bw_spec = GroupedGemmSpec { target_sm: TargetSm::Sm103a,
        req: gmm_gath_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let p_bw_gmm = plan_grouped_gmm_with_facts(gmm_bw_spec, b300).unwrap().launch_plan.unwrap();
        assert!(p_bw_gmm.tmem_columns > 0 && p_bw_gmm.tmem_turns == 2 && p_bw_gmm.uses_tma);
        let k_bw_gmm = emit_grouped_gmm_ptx(gmm_bw_spec).unwrap();
        assert!(k_bw_gmm.ptx_text.contains("tcgen05.mma.cta_group::1"));
        assert!(k_bw_gmm.ptx_text.contains("cp.async.bulk.tensor.3d."));
        assert_eq!(k_bw_gmm.formal_abi.tma_expectations.len(), 2);
        let (_, tma_box_n) = derive_gemm_tma_box_mn(p_bw_gmm, gmm_gath_req.epilogue);
        let tma_a_exp = k_bw_gmm.formal_abi.tma_expectations[0];
        let tma_a = derive_tma_2d_plan_with_swizzle(
            [300, 128],
            true,
            [tma_a_exp.box_dim[1], tma_a_exp.box_dim[0]],
            crate::codegen::abi::mma_dtype_to_tma_dtype(MmaDType::Bf16),
            TargetSm::Sm103a,
            Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(p_bw_gmm.swizzle)),
        )
        .unwrap()
        .spec;
        let tma_w = derive_tma_3d_plan_with_swizzle(
            [4, 256, 128],
            [tma_box_n, p_bw_gmm.tile_k],
            crate::codegen::abi::mma_dtype_to_tma_dtype(MmaDType::Bf16),
            TargetSm::Sm103a,
            Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(p_bw_gmm.swizzle)),
        )
        .unwrap()
        .spec;
        validate_stage4_launch_against_abi(
            &k_bw_gmm.formal_abi,
            &[
                Kpb::TmaInput { arg_index: 0, spec: tma_a },
                Kpb::TmaInput { arg_index: 1, spec: tma_w },
                Kpb::DeviceArg(2),
                Kpb::DeviceArg(3),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(4),
                Kpb::ScalarU32(256),
                Kpb::ScalarU32(128),
                Kpb::ScalarU32(300),
                Kpb::ScalarU32(256),
            ],
            TargetSm::Sm103a,
            &[
                BufferContract { dtype: Bt::Bf16, rank: 2, dims: [300, 128, 1, 1, 0] },
                BufferContract { dtype: Bt::Bf16, rank: 3, dims: [4, 256, 128, 1, 0] },
                BufferContract { dtype: Bt::S32, rank: 1, dims: [5, 1, 1, 1, 0] },
                BufferContract { dtype: Bt::S32, rank: 1, dims: [256, 1, 1, 1, 0] },
            ],
            &[BufferContract { dtype: Bt::Bf16, rank: 2, dims: [256, 128, 1, 1, 0] }],
            [p_bw_gmm.active_ctas, 1, 1],
            k_bw_gmm.formal_abi.required_block,
            k_bw_gmm.formal_abi.required_cluster,
            k_bw_gmm.smem_bytes,
            Some(&[]),
        )
        .unwrap();

        // Ungathered Hopper `gmm` binds BOTH 2D TMA `A` and 3D TMA `W` + emits `wgmma.mma_async`.
        let gmm_h_req = GemmPlanRequest {
            gather_mode: GemmGatherMode::None,
            epilogue: GemmEpilogue::Plain,
            ..gmm_gath_req
        };
        let gmm_h_spec = GroupedGemmSpec { target_sm: TargetSm::Sm90a,
        req: gmm_h_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let p_h_gmm = plan_grouped_gmm_with_facts(gmm_h_spec, h100).unwrap().launch_plan.unwrap();
        let k_h_gmm = emit_grouped_gmm_ptx(gmm_h_spec).unwrap();
        assert!(k_h_gmm.ptx_text.contains("wgmma.mma_async"));
        assert_eq!(k_h_gmm.formal_abi.tma_expectations.len(), 2);
        let (hb_m, hb_n) = derive_gemm_tma_box_mn(p_h_gmm, gmm_h_req.epilogue);
        let htma_a = derive_tma_2d_plan_with_swizzle(
            [256, 128],
            true,
            [hb_m, p_h_gmm.tile_k],
            crate::codegen::abi::mma_dtype_to_tma_dtype(MmaDType::Bf16),
            TargetSm::Sm90a,
            Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(p_h_gmm.swizzle)),
        )
        .unwrap()
        .spec;
        let htma_w = derive_tma_3d_plan_with_swizzle(
            [4, 256, 128],
            [hb_n, p_h_gmm.tile_k],
            crate::codegen::abi::mma_dtype_to_tma_dtype(MmaDType::Bf16),
            TargetSm::Sm90a,
            Some(crate::codegen::abi::swizzle_mode_to_tma_swizzle(p_h_gmm.swizzle)),
        )
        .unwrap()
        .spec;
        validate_stage4_launch_against_abi(
            &k_h_gmm.formal_abi,
            &[
                Kpb::TmaInput { arg_index: 0, spec: htma_a },
                Kpb::TmaInput { arg_index: 1, spec: htma_w },
                Kpb::DeviceArg(2),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(4),
                Kpb::ScalarU32(256),
                Kpb::ScalarU32(128),
                Kpb::ScalarU32(256),
                Kpb::ScalarU32(256),
            ],
            TargetSm::Sm90a,
            &[
                BufferContract { dtype: Bt::Bf16, rank: 2, dims: [256, 128, 1, 1, 0] },
                BufferContract { dtype: Bt::Bf16, rank: 3, dims: [4, 256, 128, 1, 0] },
                BufferContract { dtype: Bt::S32, rank: 1, dims: [5, 1, 1, 1, 0] },
            ],
            &[BufferContract { dtype: Bt::Bf16, rank: 2, dims: [256, 256, 1, 1, 0] }],
            [p_h_gmm.active_ctas, 1, 1],
            k_h_gmm.formal_abi.required_block,
            k_h_gmm.formal_abi.required_cluster,
            k_h_gmm.smem_bytes,
            Some(&[]),
        )
        .unwrap();

        // Blackwell & Hopper `tgmm` emit native `tcgen05.mma` + double-TMEM and `wgmma.mma_async`.
        let tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            gather_mode: GemmGatherMode::GatheredSteps,
            epilogue: GemmEpilogue::Plain,
            output_dtype: GemmOutputDType::F32,
            m: 1024,
            n: 128,
            k: 128,
            groups: 4,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            ..base
        };
        let k_bw_tgmm = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm103a,
        req: tgmm_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert!(k_bw_tgmm.tmem_columns > 0 && k_bw_tgmm.ptx_text.contains("tcgen05.mma.cta_group::1"));
        let k_h_tgmm = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm90a,
        req: tgmm_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert!(k_h_tgmm.ptx_text.contains("wgmma.mma_async"));

        // 3. Behavioral `ptx_eval` witness for `GegluPacked` on `emit_grouped_gmm_ptx`.
        let (m, n, k) = (6usize, 16usize, 16usize);
        let ldo = n / 2;
        let a_f: Vec<f32> = (0..m * k).map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.125).collect();
        let w_f: Vec<f32> = (0..n * k).map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.125).collect();
        let a_q: Vec<f32> = a_f.iter().map(|&v| f32::from_bits(v.to_bits() & 0xFFFF_0000)).collect();
        let w_q: Vec<f32> = w_f.iter().map(|&v| f32::from_bits(v.to_bits() & 0xFFFF_0000)).collect();
        let geglu_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            epilogue: GemmEpilogue::GegluPacked,
            output_dtype: GemmOutputDType::F32,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            groups: 1,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            ..base
        };
        let k_geglu = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req: geglu_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        let off_bytes: Vec<u8> = [0i32, m as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let res = run_ptx_grid(
            &k_geglu.ptx_text,
            [1, 1],
            k_geglu.threads_per_block,
            k_geglu.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_m_src", ParamVal::U32(m as u32)),
                ("p_m_out", ParamVal::U32(m as u32)),
            ],
            vec![bf16_bytes(&a_q), bf16_bytes(&w_q), off_bytes, vec![0u8; m * ldo * 4]],
        );
        let got = read_f32s(&res.buffers[3]);
        for r in 0..m {
            for c in 0..ldo {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for kk in 0..k {
                    g += f64::from(a_q[r * k + kk]) * f64::from(w_q[c * k + kk]);
                    u += f64::from(a_q[r * k + kk]) * f64::from(w_q[(ldo + c) * k + kk]);
                }
                let gelu = 0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044715 * g * g * g)).tanh());
                let exp = (gelu * u) as f32;
                assert!(
                    (got[r * ldo + c] - exp).abs() < 1e-3,
                    "GegluPacked mismatch at ({r},{c}): got {} expected {exp}",
                    got[r * ldo + c]
                );
            }
        }
    }

    #[test]
    fn behavioral_witness_stage4_theme6_splitk_gemv_dense_routed_odd_k_and_merge() {
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, read_bf16s, read_f32s, run_ptx_grid, run_ptx_grid_3d,
        };

        let round_bf16 = |x: f32| -> f32 {
            let b = x.to_bits();
            let round = ((b >> 16) & 1) + 0x7FFF;
            f32::from_bits(b.wrapping_add(round) & 0xFFFF_0000)
        };
        let base = GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 3,
            n: 20,
            k: 128,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };

        // What a plan admits can be launched: tiles of columns go along the axis with the most room, rows along another.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let plan = |req: GemmPlanRequest| derive_gemm_plan(req, facts);
        let sized = |m: u32, n: u32| GemmPlanRequest { m, n, requested_splits: 2, ..base };
        assert!(plan(sized(1, 1 << 20)).is_ok());
        assert!(plan(sized(65_535, 64)).is_ok());
        assert!(plan(sized(65_536, 64)).is_err());
        // A split may not end within a block of 32 elements that share a scale.
        for scale_mode in [GemmScaleMode::BlockScaledMxFp8, GemmScaleMode::WeightOnlyMxFp8] {
            let blocks = |tile_k| GemmPlanRequest { scale_mode, requested_tile_k: tile_k, ..sized(3, 32) };
            assert!(plan(blocks(32)).is_ok(), "{scale_mode:?}");
            assert!(plan(blocks(16)).is_err(), "{scale_mode:?}");
        }

        // 1. K in parts, then merged: more parts than steps, 11 parts of 19 steps, and the same with gated halves.
        let (m, out_n) = (3usize, 20usize);
        for (epilogue, k, splits, tile_k) in [
            (GemmEpilogue::Bias, 128usize, 4usize, 0),
            (GemmEpilogue::Bias, 304, 11, 16),
            (GemmEpilogue::SwigluPacked, 304, 11, 16),
        ] {
            let gated = epilogue.is_gated_packed();
            let n = if gated { 2 * out_n } else { out_n };
            let x: Vec<f32> = (0..m * k).map(|i| round_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)).collect();
            let w: Vec<f32> = (0..n * k).map(|i| round_bf16((((i * 7 + 2) % 13) as f32 - 6.0) * 0.125)).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 9.0) * 0.05).collect();
            let spec_sp = SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest {
                    epilogue,
                    n: n as u32,
                    k: k as u32,
                    requested_tile_k: tile_k,
                    requested_splits: splits as u32,
                    ..base
                },
                round_pre_act: false,
            };
            let k_sp = emit_splitk_gemv_ptx(spec_sp).unwrap();
            assert!(k_sp.ptx_text.contains("ld.global.v4.b32"));
            assert_eq!(k_sp.smem_bytes, 0);
            let sp_res = run_ptx_grid_3d(
                &k_sp.ptx_text,
                [out_n.div_ceil(16) as u32, m as u32, splits as u32],
                k_sp.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m_src", ParamVal::U32(m as u32)),
                    ("p_m_out", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_groups", ParamVal::U32(1)),
                ],
                vec![bf16_bytes(&x), bf16_bytes(&w), vec![0u8; m * splits * n * 4]],
            );
            let k_mg = emit_splitk_gemv_merge_ptx(SplitKGemvSpec {
                req: GemmPlanRequest { kind: GemmKernelKind::SplitKGemvMerge, ..spec_sp.req },
                ..spec_sp
            })
            .unwrap();
            let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut params = vec![
                ("p_partials", ParamVal::Buf(0)),
                ("p_bias", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_out_n", ParamVal::U32(out_n as u32)),
            ];
            if gated {
                params.remove(1);
            }
            let mg_res = run_ptx_grid(
                &k_mg.ptx_text,
                [out_n.div_ceil(128) as u32, m as u32],
                k_mg.threads_per_block,
                0,
                &params,
                vec![sp_res.buffers[2].clone(), bias_bytes, vec![0u8; m * out_n * 2]],
            );
            let got_bf16 = read_bf16s(&mg_res.buffers[2]);
            for r in 0..m {
                let dot = |c: usize| -> f64 {
                    (0..k).map(|kk| f64::from(x[r * k + kk]) * f64::from(w[c * k + kk])).sum()
                };
                for c in 0..out_n {
                    let exp = if gated {
                        let gate = dot(c);
                        gate / (1.0 + (-gate).exp()) * dot(out_n + c)
                    } else {
                        dot(c) + f64::from(bias[c])
                    };
                    let got = f64::from(got_bf16[r * out_n + c]);
                    assert!(
                        (got - exp).abs() <= 1e-2 * exp.abs().max(1.0),
                        "SplitKGemv+Merge {epilogue:?} in {splits} at ({r},{c}): got {got} exp {exp}"
                    );
                }
            }
        }

        // 2. Odd K=19 (scalar tail path) + routed active-expert (`G=3, M_src=2, slots=2 -> M_out=4`)
        //    with a dropped route (`99 >= G` -> exact 0.0) + paired `GegluPacked` + `round_pre_act=true`.
        let (g, m_src, m_out, n2, k_odd) = (3usize, 2usize, 4usize, 24usize, 19usize);
        let out_n = n2 / 2;
        let x2: Vec<f32> = (0..m_src * k_odd).map(|i| round_bf16((((i * 13 + 1) % 15) as f32 - 7.0) * 0.25)).collect();
        let w2: Vec<f32> = (0..g * n2 * k_odd).map(|i| round_bf16((((i * 5 + 3) % 11) as f32 - 5.0) * 0.25)).collect();
        let routes = [2i32, 0, 99, 1]; // row 2 is dropped -> must output exact 0.0!
        let routes_bytes: Vec<u8> = routes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let k_rt = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                gather_mode: GemmGatherMode::GatheredRows,
                epilogue: GemmEpilogue::GegluPacked,
                output_dtype: GemmOutputDType::F32,
                m: m_out as u32,
                n: n2 as u32,
                k: k_odd as u32,
                groups: g as u32,
                requested_splits: 1,
                ..base
            },
            round_pre_act: true,
        })
        .unwrap();
        let rt_res = run_ptx_grid_3d(
            &k_rt.ptx_text,
            [(out_n as u32).div_ceil(16), m_out as u32, 1],
            k_rt.threads_per_block,
            0,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_routes", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_m_src", ParamVal::U32(m_src as u32)),
                ("p_m_out", ParamVal::U32(m_out as u32)),
                ("p_n", ParamVal::U32(n2 as u32)),
                ("p_k", ParamVal::U32(k_odd as u32)),
                ("p_groups", ParamVal::U32(g as u32)),
            ],
            vec![bf16_bytes(&x2), bf16_bytes(&w2), routes_bytes, vec![0xAAu8; m_out * out_n * 4]],
        );
        let got_rt = read_f32s(&rt_res.buffers[3]);
        for mo in 0..m_out {
            let ex = routes[mo];
            let ms = mo / (m_out / m_src);
            for c in 0..out_n {
                if ex < 0 || (ex as usize) >= g {
                    assert_eq!(got_rt[mo * out_n + c], 0.0, "dropped route must zero output");
                    continue;
                }
                let e = ex as usize;
                let mut gv = 0.0f64;
                let mut uv = 0.0f64;
                for kk in 0..k_odd {
                    let xv = f64::from(x2[ms * k_odd + kk]);
                    gv += xv * f64::from(w2[(e * n2 + c) * k_odd + kk]);
                    uv += xv * f64::from(w2[(e * n2 + out_n + c) * k_odd + kk]);
                }
                let gr = f64::from(round_bf16(gv as f32));
                let ur = f64::from(round_bf16(uv as f32));
                let gelu = 0.5 * gr * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (gr + 0.044715 * gr * gr * gr)).tanh());
                let gelu_r = f64::from(round_bf16(gelu as f32));
                let exp = (gelu_r * ur) as f32;
                assert!(
                    (got_rt[mo * out_n + c] - exp).abs() < 2e-3,
                    "Routed odd-K GeGLU mismatch at ({mo},{c}): got {} exp {exp}",
                    got_rt[mo * out_n + c]
                );
            }
        }

        // 3. Partial vector-wave witness: BF16 unpaired K=192 (`128 + 64`) all ones MUST return
        //    exact 192.0 (never 256.0 double-counting 128..191), wherever X and W start on the FMA lanes (a row a
        //    block, asked for); the tensor cores' lanes read X and W in 16-byte words, which its ABI states.
        {
            let (m192, n192, k192) = (2usize, 16usize, 192usize);
            let ones_x = vec![1.0f32; m192 * k192];
            let ones_w = vec![1.0f32; n192 * k192];
            let req_192 = GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                output_dtype: GemmOutputDType::F32,
                m: m192 as u32,
                n: n192 as u32,
                k: k192 as u32,
                requested_splits: 1,
                ..base
            };
            let tensor = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: req_192,
                round_pre_act: false,
            })
            .unwrap();
            assert_eq!((tensor.formal_abi.starts.args[0], tensor.formal_abi.starts.args[1]), (16, 16));
            let k_192_sp1 = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest { requested_tile_m: 1, ..req_192 },
                round_pre_act: false,
            })
            .unwrap();
            for (x_at, w_at) in [(0, 0), (2, 0), (0, 2)] {
                let res_192 = run_ptx_grid_3d(
                    &k_192_sp1.ptx_text,
                    [1, m192 as u32, 1],
                    k_192_sp1.threads_per_block,
                    0,
                    &[
                        ("p_x", ParamVal::BufFrom(0, x_at)),
                        ("p_w", ParamVal::BufFrom(1, w_at)),
                        ("p_out", ParamVal::Buf(2)),
                        ("p_m_src", ParamVal::U32(m192 as u32)),
                        ("p_m_out", ParamVal::U32(m192 as u32)),
                        ("p_n", ParamVal::U32(n192 as u32)),
                        ("p_k", ParamVal::U32(k192 as u32)),
                        ("p_groups", ParamVal::U32(1)),
                    ],
                    vec![
                        [vec![0xFF; x_at], bf16_bytes(&ones_x)].concat(),
                        [vec![0xFF; w_at], bf16_bytes(&ones_w)].concat(),
                        vec![0u8; m192 * n192 * 4],
                    ],
                );
                for (idx, &v) in read_f32s(&res_192.buffers[2]).iter().enumerate() {
                    assert_eq!(v, 192.0, "BF16 unpaired K=192 from {x_at}, {w_at} at {idx}: got {v}");
                }
            }
        }

        // 4. Shared launch ABI rejects non-integral routed slots (`X[4,16], routes[9]`) and accepts
        //    integral slots (`X[4,16], routes[8]`), including wire roundtrip for `MultipleOfArgDim`.
        {
            use crate::codegen::abi::{
                decode_formal_abi, encode_formal_abi, validate_stage4_launch_against_abi,
            };
            use crate::codegen::tma::{BufferDType as Bt, KernelParamBinding as Kpb};
            let k_r_bias_sp1 = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::SplitKGemv,
                    gather_mode: GemmGatherMode::GatheredRows,
                    epilogue: GemmEpilogue::Bias,
                    output_dtype: GemmOutputDType::F32,
                    m: 8,
                    n: 16,
                    k: 16,
                    groups: 2,
                    requested_splits: 1,
                    ..base
                },
                round_pre_act: false,
            })
            .unwrap();
            let wire = encode_formal_abi(&k_r_bias_sp1.formal_abi)
                .expect("MultipleOfArgDim encode_formal_abi");
            let decoded = decode_formal_abi(&wire)
                .expect("MultipleOfArgDim decode_formal_abi");
            assert_eq!(decoded, k_r_bias_sp1.formal_abi);
            let bad_args = vec![
                buf2(Bt::Bf16, 4, 16),
                buf3(Bt::Bf16, 2, 16, 16),
                buf1(Bt::S32, 9),
                buf2(Bt::F32, 2, 16),
            ];
            let bad_rets = vec![buf2(Bt::F32, 9, 16)];
            let bad_params = vec![
                Kpb::DeviceArg(0),
                Kpb::DeviceArg(1),
                Kpb::DeviceArg(2),
                Kpb::DeviceArg(3),
                Kpb::DeviceRet(0),
                Kpb::ScalarU32(4),
                Kpb::ScalarU32(9),
                Kpb::ScalarU32(16),
                Kpb::ScalarU32(16),
                Kpb::ScalarU32(2),
            ];
            assert!(
                validate_stage4_launch_against_abi(
                    &k_r_bias_sp1.formal_abi,
                    &bad_params,
                    TargetSm::Sm103a,
                    &bad_args,
                    &bad_rets,
                    [1, 9, 1],
                    [64, 1, 1],
                    [1, 1, 1],
                    0,
                    Some(&[]),
                )
                .is_err(),
                "routed GEMV ABI must reject non-integral slots X[4,16] + routes[9]"
            );
            let ok_args = vec![
                buf2(Bt::Bf16, 4, 16),
                buf3(Bt::Bf16, 2, 16, 16),
                buf1(Bt::S32, 8),
                buf2(Bt::F32, 2, 16),
            ];
            let ok_rets = vec![buf2(Bt::F32, 8, 16)];
            let mut ok_params = bad_params;
            ok_params[6] = Kpb::ScalarU32(8);
            validate_stage4_launch_against_abi(
                &k_r_bias_sp1.formal_abi,
                &ok_params,
                TargetSm::Sm103a,
                &ok_args,
                &ok_rets,
                [1, 8, 1],
                [64, 1, 1],
                [1, 1, 1],
                0,
                Some(&[]),
            )
            .expect("routed GEMV ABI must accept integral slots X[4,16] + routes[8]");

            // 5. Dropped routes (`-1` and `G`) MUST NOT read `bias[expert]` OOB and MUST output
            //    exact 0.0 in BOTH `sp1` and `sp2 + routed bias merge` (with `p_groups` bound to bias rows).
            let (gb, msb, mob, nb, kb) = (2usize, 2usize, 4usize, 16usize, 32usize);
            let xb = vec![1.0f32; msb * kb];
            let mut wb = vec![0.0f32; gb * nb * kb];
            for e in 0..gb {
                for c in 0..nb {
                    for kk in 0..kb {
                        wb[(e * nb + c) * kb + kk] = (e as f32 + 1.0) * 0.5;
                    }
                }
            }
            let bias_g: Vec<f32> = (0..gb * nb).map(|i| (i as f32) * 0.25 + 1.0).collect();
            let bias_g_bytes: Vec<u8> = bias_g.iter().flat_map(|v| v.to_le_bytes()).collect();
            let drop_routes = [-1i32, 1, gb as i32, 0];
            let drop_routes_bytes: Vec<u8> = drop_routes.iter().flat_map(|v| v.to_le_bytes()).collect();

            // 5a. `splits = 1` routed bias with dropped routes `-1` and `G`.
            let sp1_res = run_ptx_grid_3d(
                &k_r_bias_sp1.ptx_text,
                [1, mob as u32, 1],
                k_r_bias_sp1.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_routes", ParamVal::Buf(2)),
                    ("p_bias", ParamVal::Buf(3)),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_m_src", ParamVal::U32(msb as u32)),
                    ("p_m_out", ParamVal::U32(mob as u32)),
                    ("p_n", ParamVal::U32(nb as u32)),
                    ("p_k", ParamVal::U32(kb as u32)),
                    ("p_groups", ParamVal::U32(gb as u32)),
                ],
                vec![
                    bf16_bytes(&xb),
                    bf16_bytes(&wb),
                    drop_routes_bytes.clone(),
                    bias_g_bytes.clone(),
                    vec![0xAAu8; mob * nb * 4],
                ],
            );
            let got_sp1 = read_f32s(&sp1_res.buffers[4]);

            // 5b. `splits = 2` routed partials + routed bias merge with `p_groups` bound to bias rows.
            let r_bias_req = GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                gather_mode: GemmGatherMode::GatheredRows,
                epilogue: GemmEpilogue::Bias,
                output_dtype: GemmOutputDType::F32,
                m: mob as u32,
                n: nb as u32,
                k: kb as u32,
                groups: gb as u32,
                ..base
            };
            let k_r_sp2 = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest { requested_splits: 2, ..r_bias_req },
                round_pre_act: false,
            })
            .unwrap();
            let sp2_res = run_ptx_grid_3d(
                &k_r_sp2.ptx_text,
                [1, mob as u32, 2],
                k_r_sp2.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_routes", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m_src", ParamVal::U32(msb as u32)),
                    ("p_m_out", ParamVal::U32(mob as u32)),
                    ("p_n", ParamVal::U32(nb as u32)),
                    ("p_k", ParamVal::U32(kb as u32)),
                    ("p_groups", ParamVal::U32(gb as u32)),
                ],
                vec![
                    bf16_bytes(&xb),
                    bf16_bytes(&wb),
                    drop_routes_bytes.clone(),
                    vec![0u8; mob * 2 * nb * 4],
                ],
            );
            let k_r_mg = emit_splitk_gemv_merge_ptx(SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest { kind: GemmKernelKind::SplitKGemvMerge, requested_splits: 2, ..r_bias_req },
                round_pre_act: false,
            })
            .unwrap();
            // Verify merge ABI binds `p_groups` to bias arg dim 0 (`EqArgDim { arg: 2, dim: 0 }`).
            assert_eq!(
                k_r_mg.formal_abi.scalar_rules.last().copied(),
                Some(crate::codegen::abi::ScalarParamRule::EqArgDim { arg: 2, dim: 0 })
            );
            let mg_r_res = run_ptx_grid(
                &k_r_mg.ptx_text,
                [1, mob as u32],
                k_r_mg.threads_per_block,
                0,
                &[
                    ("p_partials", ParamVal::Buf(0)),
                    ("p_routes", ParamVal::Buf(1)),
                    ("p_bias", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m", ParamVal::U32(mob as u32)),
                    ("p_out_n", ParamVal::U32(nb as u32)),
                    ("p_groups", ParamVal::U32(gb as u32)),
                ],
                vec![
                    sp2_res.buffers[3].clone(),
                    drop_routes_bytes,
                    bias_g_bytes,
                    vec![0xAAu8; mob * nb * 4],
                ],
            );
            let got_mg = read_f32s(&mg_r_res.buffers[3]);
            for mo in 0..mob {
                let ex = drop_routes[mo];
                for c in 0..nb {
                    let exp = if ex < 0 || (ex as usize) >= gb {
                        0.0
                    } else {
                        let e = ex as usize;
                        (kb as f32) * ((e as f32 + 1.0) * 0.5) + bias_g[e * nb + c]
                    };
                    assert_eq!(got_sp1[mo * nb + c], exp, "sp1 dropped-route bias mismatch at ({mo},{c})");
                    assert_eq!(got_mg[mo * nb + c], exp, "merge dropped-route bias mismatch at ({mo},{c})");
                }
            }
        }

        // 5. W read through its program (`plan_splitk_gemv_hooked`): routed experts' W packed as ternary words
        //    (2-bit codes, word `w` of a 256-deep group holding depth `16c + w`) times each expert row's scale, a
        //    dropped route still zero; and on an A100 a dense W lying as E4M3 bytes made twice itself in BF16.
        {
            use crate::codegen::hooks::{Binary, Bits, Builder, Convert, Dtype, Index, Kind};
            use crate::codegen::machine::launch::{e4m3fn_to_f32, f32_to_e4m3fn_satfinite};
            let ternary = {
                let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
                let code = b.lane(0).unwrap();
                let one = b.integer(1).unwrap();
                let high = b.bits(Bits::Shr, code, one).unwrap();
                let mixed = b.bits(Bits::Xor, code, high).unwrap();
                let nz = b.bits(Bits::And, mixed, one).unwrap();
                let neg = b.bits(Bits::And, high, nz).unwrap();
                let thirty_one = b.integer(31).unwrap();
                let sign = b.bits(Bits::Shl, neg, thirty_one).unwrap();
                let unit = b.integer(0x3F80_0000).unwrap();
                let magnitude = b.bits(Bits::Mul, nz, unit).unwrap();
                let bits = b.bits(Bits::Or, sign, magnitude).unwrap();
                let value = b.convert(Convert::FromBits, bits).unwrap();
                let scale = b.side(Dtype::F32, Index { group: true, ..Index::ROW }).unwrap();
                let scaled = b.binary(Binary::Mul, value, scale).unwrap();
                b.output(scaled, Dtype::Bf16).unwrap();
                b.finish().unwrap()
            };
            let packing = Packing { group: 256, words: 16, planes: [Some(Plane { bits: 2, words: 16, offset: 0 }), None] };
            let (g, m_src, m_out, n, k) = (3usize, 2usize, 4usize, 20usize, 512usize);
            let x: Vec<f32> = (0..m_src * k).map(|i| round_bf16((((i * 13 + 1) % 15) as f32 - 7.0) * 0.25)).collect();
            let code = |e: usize, row: usize, depth: usize| ((e * 7 + row * 3 + depth * 5) % 3) as u32;
            let mut words = vec![0_u32; g * n * (k / 16)];
            for e in 0..g {
                for row in 0..n {
                    for depth in 0..k {
                        let (group, within) = (depth / 256, depth % 256);
                        words[(e * n + row) * (k / 16) + group * 16 + within % 16] |= code(e, row, depth) << (2 * (within / 16));
                    }
                }
            }
            let scales: Vec<f32> = (0..g * n).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
            let routes = [2i32, 0, 99, 1];
            let spec = SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::SplitKGemv,
                    gather_mode: GemmGatherMode::GatheredRows,
                    output_dtype: GemmOutputDType::F32,
                    m: m_out as u32,
                    n: n as u32,
                    k: k as u32,
                    groups: g as u32,
                    requested_splits: 1,
                    ..base
                },
                round_pre_act: false,
            };
            let hooks = Hooks { b: Some(Read { stored: Stored::Packed(packing), program: &ternary }), ..Hooks::default() };
            let kernel = emit_splitk_gemv_ptx_hooked(spec, facts, hooks).unwrap();
            let res = run_ptx_grid_3d(
                &kernel.ptx_text,
                [(n as u32).div_ceil(16), m_out as u32, 1],
                kernel.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_routes", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m_src", ParamVal::U32(m_src as u32)),
                    ("p_m_out", ParamVal::U32(m_out as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_groups", ParamVal::U32(g as u32)),
                    ("p_hook_b0", ParamVal::Buf(4)),
                ],
                vec![
                    bf16_bytes(&x),
                    words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    routes.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    vec![0xAAu8; m_out * n * 4],
                    scales.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ],
            );
            let got = read_f32s(&res.buffers[3]);
            for mo in 0..m_out {
                let ms = mo / (m_out / m_src);
                for c in 0..n {
                    let want = match usize::try_from(routes[mo]).ok().filter(|e| *e < g) {
                        None => 0.0,
                        Some(e) => (0..k)
                            .map(|depth| {
                                let value = [0.0_f32, 1.0, -1.0][code(e, c, depth) as usize];
                                f64::from(x[ms * k + depth]) * f64::from(round_bf16(value * scales[e * n + c]))
                            })
                            .sum::<f64>(),
                    };
                    let got = f64::from(got[mo * n + c]);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "ternary ({mo}, {c}): {got} != {want}");
                }
            }

            let doubled = {
                let mut b = Builder::new(1);
                let lane = b.lane(0).unwrap();
                let two = b.constant(2.0).unwrap();
                let made = b.binary(Binary::Mul, lane, two).unwrap();
                b.output(made, Dtype::Bf16).unwrap();
                b.finish().unwrap()
            };
            let (m, n, k) = (3usize, 20usize, 200usize);
            let x: Vec<f32> = (0..m * k).map(|i| round_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)).collect();
            let codes: Vec<u8> = (0..n * k).map(|i| f32_to_e4m3fn_satfinite(((i * 7 + 2) % 13) as f32 - 6.0)).collect();
            let spec = SplitKGemvSpec {
                target_sm: TargetSm::Sm80,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest { output_dtype: GemmOutputDType::F32, n: n as u32, k: k as u32, requested_splits: 1, ..base },
                round_pre_act: false,
            };
            let hooks = Hooks { b: Some(Read { stored: Stored::Elements(MmaDType::F8E4M3), program: &doubled }), ..Hooks::default() };
            let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
            let kernel = emit_splitk_gemv_ptx_hooked(spec, sm80, hooks).unwrap();
            let res = run_ptx_grid_3d(
                &kernel.ptx_text,
                [(n as u32).div_ceil(16), m as u32, 1],
                kernel.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m_src", ParamVal::U32(m as u32)),
                    ("p_m_out", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_groups", ParamVal::U32(1)),
                ],
                vec![bf16_bytes(&x), codes.clone(), vec![0u8; m * n * 4]],
            );
            let got = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k)
                        .map(|depth| {
                            let weight = round_bf16(2.0 * e4m3fn_to_f32(codes[c * k + depth]));
                            f64::from(x[r * k + depth]) * f64::from(weight)
                        })
                        .sum();
                    let got = f64::from(got[r * n + c]);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "E4M3 ({r}, {c}): {got} != {want}");
                }
            }
            // W packed as Dew's NvFp4 (natural order) times its E4M3 block scales, each weight bit for bit.
            let (nvfp4, program) = nvfp4_natural(false);
            let k = 208_usize;
            let x: Vec<f32> = (0..m * k).map(|i| round_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)).collect();
            let e2m1_codes: Vec<u8> = (0..n * k).map(|i| ((i * 11 + 5) % 16) as u8).collect();
            let block_scales: Vec<u8> = (0..n * k / 16).map(|i| f32_to_e4m3fn_satfinite(0.5 + (i % 4) as f32 * 0.5)).collect();
            let packed_spec = SplitKGemvSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest { k: k as u32, ..spec.req },
                ..spec
            };
            let hooks = Hooks { b: Some(Read { stored: Stored::Packed(nvfp4), program: &program }), ..Hooks::default() };
            let kernel = emit_splitk_gemv_ptx_hooked(packed_spec, facts, hooks).unwrap();
            let res = run_ptx_grid_3d(
                &kernel.ptx_text,
                [(n as u32).div_ceil(16), m as u32, 1],
                kernel.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m_src", ParamVal::U32(m as u32)),
                    ("p_m_out", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_groups", ParamVal::U32(1)),
                    ("p_hook_b0", ParamVal::Buf(3)),
                ],
                vec![bf16_bytes(&x), nvfp4_words(&e2m1_codes), vec![0u8; m * n * 4], block_scales.clone()],
            );
            let got = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k)
                        .map(|depth| {
                            let at = c * k + depth;
                            let weight = round_bf16(e2m1(e2m1_codes[at]) * e4m3fn_to_f32(block_scales[at / 16]));
                            f64::from(x[r * k + depth]) * f64::from(weight)
                        })
                        .sum();
                    let got = f64::from(got[r * n + c]);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "NvFp4 ({r}, {c}): {got} != {want}");
                }
            }
            // A program at the output is not a GEMV's: declined.
            let epilogue = Hooks { epilogue: Some(&doubled), ..Hooks::default() };
            assert!(matches!(plan_splitk_gemv_hooked(spec, sm80, epilogue), Err(GemmPlanError::ProgramUnfit)));
        }
    }

    #[test]
    fn cold_product_choice_includes_the_merge_and_counts_external_input_once() {
        // Compare the two actual launch sequences for the same
        // unpadded operands, including the merge's shared input.
        use crate::codegen::floor::{Evidence, Serial, certify_serial};
        use crate::codegen::tma::{BufferContract, BufferDType};
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let req = GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv,
            m: 1, n: 72, k: 200,
            persistent: false, uses_pdl: false,
            ..base_stage4_req()
        };
        let vector = |kind, requested_splits| SplitKGemvSpec {
            target_sm: facts.target_sm, io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest { kind, requested_splits, ..req }, round_pre_act: false,
        };
        let x = buf2(BufferDType::Bf16, 1, 200);
        let w = buf2(BufferDType::Bf16, 72, 200);
        let y = buf2(BufferDType::Bf16, 1, 72);
        let partials = buf3(BufferDType::F32, 1, 2, 72);
        let direct = vector(req.kind, 1);
        let split = vector(req.kind, 2);
        let merge = vector(GemmKernelKind::SplitKGemvMerge, 2);
        let evidence = |kernel: GeneratedKernel, args: &[BufferContract], output| {
            Evidence::of(&kernel, args, &[output], &[]).unwrap()
        };
        let whole = evidence(emit_splitk_gemv_ptx(direct).unwrap(), &[x, w], y);
        let sums = evidence(emit_splitk_gemv_ptx(split).unwrap(), &[x, w], partials);
        let finish = evidence(emit_splitk_gemv_merge_ptx(merge).unwrap(), &[partials], y);
        // The same padded tensor fragments are issued in both
        // schedules. The merge reads the two produced parts.
        assert_eq!(whole.work.macs.get(&16), Some(&(16 * 128 * 256)));
        assert_eq!(whole.work.macs, sums.work.macs);
        assert_eq!(finish.work.read_bytes, sums.work.write_bytes);
        assert_eq!(finish.work.write_bytes, whole.work.write_bytes);
        let sku = rime_facts::bounds::SkuBounds::for_sku(&whole.bound.gpu).unwrap();
        let quote = |spec: SplitKGemvSpec| {
            let plan = derive_gemm_plan(spec.req, facts).unwrap();
            let seconds = crate::codegen::cost::gemm_product_seconds(
                &spec.req, &plan, &facts, false, super::hooked::Hooks::default(), false,
            ).unwrap().unwrap();
            (seconds * sku.clock_mhz as f64 * 1e6).ceil() as u128
        };
        let alternatives = [
            Serial { launches: &[&whole], quoted: quote(direct) },
            Serial { launches: &[&sums, &finish], quoted: quote(split) + quote(merge) },
        ];
        let bytes = (1 + 72) * 200 * 2;
        let memory = sku.dram.as_ref().unwrap().capacity;
        let dram = memory.min_cycles(bytes).unwrap();
        for candidate in &alternatives {
            let bound = candidate.cold_bound().unwrap();
            assert_eq!((bound.external_bytes, bound.dram_cycles), (bytes, dram));
        }
        let single = whole.bound.cycles().unwrap().max(dram);
        let joined = (sums.bound.cycles().unwrap() + finish.bound.cycles().unwrap()).max(dram);
        let prices = [single.max(alternatives[0].quoted), joined.max(alternatives[1].quoted)];
        let best = usize::from(prices[1] < prices[0]);
        let choice = certify_serial(&alternatives, best).unwrap();
        assert_eq!(choice.rows, [(single, prices[0]), (joined, prices[1])]);
        assert_eq!(choice.lower, single.min(joined));
        // The second projection consumes y and a larger weight
        // matrix. At most y's bytes came from the earlier launch.
        let next = SplitKGemvSpec {
            req: GemmPlanRequest { k: 72, n: 512, ..direct.req }, ..direct
        };
        let projection = evidence(
            emit_splitk_gemv_ptx(next).unwrap(), &[y, buf2(BufferDType::Bf16, 512, 72)],
            buf2(BufferDType::Bf16, 1, 512),
        );
        let two = Serial { launches: &[&whole, &projection], quoted: quote(direct) + quote(next) };
        let bound = two.cold_bound().unwrap();
        let weights = 512 * 72 * 2;
        assert_eq!(bound.external_bytes, weights);
        assert_eq!(bound.dram_cycles, memory.min_cycles(weights).unwrap());
    }

    #[test]
    fn behavioral_witness_tensor_gemv_multiplies_every_row_by_each_load_of_w() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_bf16s, run_ptx_grid, run_ptx_grid_3d};
        use crate::codegen::reduction::ReductionIoDType;

        let round_bf16 = |x: f32| -> f32 {
            let b = x.to_bits();
            let round = ((b >> 16) & 1) + 0x7FFF;
            f32::from_bits(b.wrapping_add(round) & 0xFFFF_0000)
        };
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        // Rows of one block or of two, columns past a block's 64, K past a whole run of 64, in one part or in several
        // merged, plain, with a bias, and as a gated pair: each the product of X's rows by W's.
        for (m, out_n, k, splits, epilogue, rows) in [
            (1usize, 72usize, 200usize, 1u32, GemmEpilogue::Plain, 16u32),
            (5, 72, 200, 3, GemmEpilogue::Bias, 16),
            (16, 64, 256, 1, GemmEpilogue::Bias, 16),
            (17, 40, 136, 2, GemmEpilogue::SwigluPacked, 32),
            (32, 24, 64, 1, GemmEpilogue::SwigluPacked, 32),
            (33, 24, 200, 1, GemmEpilogue::Plain, 32),
        ] {
            let gated = epilogue.is_gated_packed();
            let n = if gated { 2 * out_n } else { out_n };
            let req = GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: splits,
            };
            let plan = derive_gemm_plan(req, facts).unwrap();
            assert_eq!(plan.tile_m, rows, "{m} rows");
            let spec = SplitKGemvSpec { target_sm: TargetSm::Sm103a, io_dtype: ReductionIoDType::Bf16, req, round_pre_act: false };
            let kernel = emit_splitk_gemv_ptx(spec).unwrap();
            let x: Vec<f32> = (0..m * k).map(|i| round_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)).collect();
            let w: Vec<f32> = (0..n * k).map(|i| round_bf16((((i * 7 + 2) % 13) as f32 - 6.0) * 0.125)).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 9.0) * 0.05).collect();
            let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
            let fused_bias = splits == 1 && epilogue.has_bias();
            let mut params = vec![("p_x", ParamVal::Buf(0)), ("p_w", ParamVal::Buf(1))];
            let mut buffers = vec![bf16_bytes(&x), bf16_bytes(&w)];
            if fused_bias {
                params.push(("p_bias", ParamVal::Buf(2)));
                buffers.push(bias_bytes.clone());
            }
            let out_at = buffers.len();
            params.push(("p_out", ParamVal::Buf(out_at)));
            buffers.push(vec![0u8; if splits == 1 { m * out_n * 2 } else { m * splits as usize * n * 4 }]);
            params.extend([
                ("p_m_src", ParamVal::U32(m as u32)),
                ("p_m_out", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_groups", ParamVal::U32(1)),
            ]);
            let grid = [out_n.div_ceil(plan.tile_n as usize) as u32, m.div_ceil(rows as usize) as u32, splits];
            let ran = run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, 0, &params, buffers);
            let got = if splits == 1 {
                read_bf16s(&ran.buffers[out_at])
            } else {
                let merge = emit_splitk_gemv_merge_ptx(SplitKGemvSpec {
                    req: GemmPlanRequest { kind: GemmKernelKind::SplitKGemvMerge, ..req },
                    ..spec
                })
                .unwrap();
                let mut params = vec![
                    ("p_partials", ParamVal::Buf(0)),
                    ("p_bias", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_out_n", ParamVal::U32(out_n as u32)),
                ];
                if !epilogue.has_bias() {
                    params.remove(1);
                }
                let merged = run_ptx_grid(
                    &merge.ptx_text,
                    [out_n.div_ceil(128) as u32, m as u32],
                    merge.threads_per_block,
                    0,
                    &params,
                    vec![ran.buffers[out_at].clone(), bias_bytes, vec![0u8; m * out_n * 2]],
                );
                read_bf16s(&merged.buffers[2])
            };
            for r in 0..m {
                let dot = |c: usize| -> f64 { (0..k).map(|kk| f64::from(x[r * k + kk]) * f64::from(w[c * k + kk])).sum() };
                for c in 0..out_n {
                    let want = match epilogue {
                        GemmEpilogue::SwigluPacked => {
                            let gate = dot(c);
                            gate / (1.0 + (-gate).exp()) * dot(out_n + c)
                        }
                        GemmEpilogue::Bias => dot(c) + f64::from(bias[c]),
                        _ => dot(c),
                    };
                    let had = f64::from(got[r * out_n + c]);
                    assert!(
                        (had - want).abs() <= 1e-2 * want.abs().max(1.0),
                        "{m} rows {epilogue:?} in {splits} at ({r}, {c}): got {had}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn behavioral_witness_stage4_theme6_linear_ce_vocab_tiles_bias_round_and_nan_best() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, f32_bytes, read_bf16s, read_f32s, run_ptx_grid,
        };

        let round_bf16 = |x: f32| -> f32 {
            let b = x.to_bits();
            let round = ((b >> 16) & 1) + 0x7FFF;
            f32::from_bits(b.wrapping_add(round) & 0xFFFF_0000)
        };
        // 3 vocab tiles (`64 + 64 + 19`), of rows that threads load and rows that TMA does.
        let (m, v) = (19usize, 147usize);
        for (target_sm, k) in [(TargetSm::Sm80, 35usize), (TargetSm::Sm120a, 48)] {
            let lce_req = GemmPlanRequest {
                kind: GemmKernelKind::LinearCe,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Bias,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: v as u32,
                k: k as u32,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 32,
                requested_stages: 0,
                requested_splits: 0,
            };
            let k_fwd = emit_linear_ce_fwd_ptx(LinearCeSpec {
                target_sm,
                req: lce_req,
                round_logits: true,
                emit_best: true,
                keep_oob_logsumexp: false,
                store_logits: true,
            })
            .unwrap();
            let k_mg = emit_linear_ce_merge_ptx(LinearCeSpec {
                target_sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::LinearCeMerge,
                    epilogue: GemmEpilogue::Plain,
                    ..lce_req
                },
                round_logits: false,
                emit_best: true,
                keep_oob_logsumexp: false,
                store_logits: false,
            })
            .unwrap();

            let x: Vec<f32> = (0..m * k).map(|i| round_bf16((((i * 9 + 1) % 13) as f32 - 6.0) * 0.125)).collect();
            let w: Vec<f32> = (0..v * k).map(|i| round_bf16((((i * 7 + 3) % 11) as f32 - 5.0) * 0.125)).collect();
            let mut bias: Vec<f32> = (0..v).map(|c| ((c % 17) as f32 - 8.0) * 0.05).collect();
            // Force an exact tie across tile 0 (col 5) and tile 2 (col 130) on row 0 via zeroed row 0 + equal bias!
            let mut x_mut = x.clone();
            x_mut[..k].fill(0.0);
            bias[5] = 3.5;
            bias[130] = 3.5;
            // Include valid targets, negative padding (-1), and OOB target (v) to verify masked loss = 0.
            let targets: Vec<i32> = (0..m)
                .map(|r| match r {
                    0 => 130,
                    1 => -1,
                    2 => v as i32,
                    _ => ((r * 19 + 7) % v) as i32,
                })
                .collect();
            let col_tiles = v.div_ceil(64);
            // TMA loads rows of 32 elements, half as wide as its widest swizzle.
            let operand = |buf: usize, rows: usize| {
                if !k_fwd.uses_tma {
                    return (["p_a", "p_b"][buf], ParamVal::Buf(buf));
                }
                let [box_cols, box_rows, ..] = k_fwd.formal_abi.tma_expectations[buf].box_dim;
                let (rows, cols) = (rows as u32, k as u32);
                let map = ParamVal::Tma2d { buf, rows, cols, box_rows, box_cols, elem_bytes: 2 };
                (["tmap_a", "tmap_b"][buf], map)
            };
            let tgt_bytes: Vec<u8> = targets.iter().flat_map(|t| t.to_le_bytes()).collect();
            let fwd_res = run_ptx_grid(
                &k_fwd.ptx_text,
                [col_tiles as u32, (m as u32).div_ceil(64)],
                k_fwd.threads_per_block,
                k_fwd.smem_bytes,
                &[
                    operand(0, m),
                    operand(1, v),
                    ("p_targets", ParamVal::Buf(2)),
                    ("p_bias", ParamVal::Buf(3)),
                    ("p_out_m", ParamVal::Buf(4)),
                    ("p_out_l", ParamVal::Buf(5)),
                    ("p_out_t", ParamVal::Buf(6)),
                    ("p_out_r", ParamVal::Buf(7)),
                    ("p_out_b", ParamVal::Buf(8)),
                    ("p_out_z", ParamVal::Buf(9)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_v", ParamVal::U32(v as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![
                    bf16_bytes(&x_mut),
                    bf16_bytes(&w),
                    tgt_bytes.clone(),
                    f32_bytes(&bias),
                    vec![0u8; col_tiles * m * 4],
                    vec![0u8; col_tiles * m * 4],
                    vec![0u8; col_tiles * m * 4],
                    vec![0u8; col_tiles * m * 4],
                    vec![0u8; col_tiles * m * 4],
                    vec![0u8; m * v * 2],
                ],
            );
            // Each logit stored as its softmax read it, in the input dtype: its bf16 product plus its bias, rounded.
            let got_z = read_bf16s(&fwd_res.buffers[9]);
            let mg_res = run_ptx_grid(
                &k_mg.ptx_text,
                [(m as u32).div_ceil(128), 1],
                k_mg.threads_per_block,
                0,
                &[
                    ("p_in_m", ParamVal::Buf(0)),
                    ("p_in_l", ParamVal::Buf(1)),
                    ("p_in_t", ParamVal::Buf(2)),
                    ("p_in_r", ParamVal::Buf(3)),
                    ("p_in_b", ParamVal::Buf(4)),
                    ("p_targets", ParamVal::Buf(5)),
                    ("p_loss", ParamVal::Buf(6)),
                    ("p_peak", ParamVal::Buf(7)),
                    ("p_l", ParamVal::Buf(8)),
                    ("p_rest", ParamVal::Buf(9)),
                    ("p_best", ParamVal::Buf(10)),
                    ("p_col_tiles", ParamVal::U32(col_tiles as u32)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_v", ParamVal::U32(v as u32)),
                ],
                vec![
                    fwd_res.buffers[4].clone(),
                    fwd_res.buffers[5].clone(),
                    fwd_res.buffers[6].clone(),
                    fwd_res.buffers[7].clone(),
                    fwd_res.buffers[8].clone(),
                    tgt_bytes,
                    vec![0u8; m * 4],
                    vec![0u8; m * 4],
                    vec![0u8; m * 4],
                    vec![0u8; m * 4],
                    vec![0u8; m * 4],
                ],
            );
            let got_loss = read_f32s(&mg_res.buffers[6]);
            let got_peak = read_f32s(&mg_res.buffers[7]);
            let got_l = read_f32s(&mg_res.buffers[8]);
            let got_rest = read_f32s(&mg_res.buffers[9]);
            let got_best: Vec<u32> = mg_res.buffers[10]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();

            // Row 0 tie between col 5 and col 130 MUST pick smallest index 5!
            assert_eq!(got_best[0], 5, "first-max tie-break across tiles must choose col 5");
            assert_eq!(got_loss[1], 0.0, "negative target must yield zero loss");
            assert_eq!(got_loss[2], 0.0, "target >= V must yield zero loss");
            for r in 0..m {
                let mut logits = vec![0.0f64; v];
                let mut peak = f64::NEG_INFINITY;
                let mut best = 0u32;
                for c in 0..v {
                    let mut dot = 0.0f64;
                    for kk in 0..k {
                        dot += f64::from(x_mut[r * k + kk]) * f64::from(w[c * k + kk]);
                    }
                    let z = f64::from(round_bf16(dot as f32) + bias[c]);
                    assert_eq!(got_z[r * v + c], round_bf16(z as f32), "stored logit mismatch at ({r}, {c})");
                    logits[c] = z;
                    if z > peak {
                        peak = z;
                        best = c as u32;
                    }
                }
                let tgt = targets[r];
                let mut l_sum = 0.0f64;
                let mut r_sum = 0.0f64;
                for (c, &z) in logits.iter().enumerate() {
                    let e = (z - peak).exp();
                    l_sum += e;
                    if tgt < 0 || (tgt as usize) != c {
                        r_sum += e;
                    }
                }
                assert_eq!(got_best[r], best, "best mismatch at row {r}");
                assert!((got_peak[r] - peak as f32).abs() < 1e-4, "peak mismatch at row {r}");
                assert!((got_l[r] - l_sum as f32).abs() / (l_sum.max(1.0) as f32) < 1e-4, "l mismatch at row {r}");
                assert!((got_rest[r] - r_sum as f32).abs() / (r_sum.max(1.0) as f32) < 1e-4, "rest mismatch at row {r}");
                if tgt >= 0 && (tgt as usize) < v {
                    let exp_loss = (peak - logits[tgt as usize] + l_sum.ln()) as f32;
                    assert!(
                        (got_loss[r] - exp_loss).abs() < 2e-3,
                        "loss mismatch at row {r}: got {} exp {exp_loss}",
                        got_loss[r]
                    );
                }
            }
        }
    }

    #[test]
    fn a_dense_gemm_runs_its_element_program_on_a_gated_pair_behavioral_ptx_eval() {
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index, Unary};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };

        // silu(gate) * up * scale[row] as the output, up kept in bf16 as a further output.
        let mut b = Builder::new(2);
        let (gate, up) = (b.lane(0).unwrap(), b.lane(1).unwrap());
        let act = b.unary(Unary::Silu, gate).unwrap();
        let product = b.binary(Binary::Mul, act, up).unwrap();
        let scale = b.side(Dtype::F32, Index::ROW).unwrap();
        let out = b.binary(Binary::Mul, product, scale).unwrap();
        b.output(out, Dtype::F32).unwrap();
        b.output(up, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();

        let (m, n, k) = (64usize, 128usize, 64usize);
        let mut req = base_stage4_req();
        req.m = m as u32;
        req.n = n as u32;
        req.k = k as u32;
        req.epilogue = GemmEpilogue::SwigluPacked;
        req.output_dtype = GemmOutputDType::F32;
        req.persistent = false;
        req.uses_pdl = false;
        req.accurate = true;
        req.requested_tile_m = 64;
        req.requested_tile_n = 128;
        req.requested_tile_k = 32;
        let kernel = emit_stage4_gemm_ptx_hooked(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm80,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap(),
            Hooks { epilogue: Some(&program), ..Hooks::default() },
        )
        .unwrap();
        let a: Vec<f32> =
            (0..m * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.125))).collect();
        let w: Vec<f32> =
            (0..n * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.125))).collect();
        let scale: Vec<f32> = (0..m).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [1, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_hook_s0", ParamVal::Buf(3)),
                ("p_hook_o1", ParamVal::Buf(4)),
            ],
            vec![
                bf16_bytes(&a),
                bf16_bytes(&w),
                vec![0u8; m * (n / 2) * 4],
                f32_bytes(&scale),
                vec![0u8; m * (n / 2) * 2],
            ],
        );
        let (out, ups) = (read_f32s(&res.buffers[2]), read_bf16s(&res.buffers[4]));
        let dot = |r: usize, c: usize| -> f64 {
            (0..k).map(|kk| f64::from(a[r * k + kk]) * f64::from(w[c * k + kk])).sum()
        };
        for r in 0..m {
            for c in 0..n / 2 {
                let (gate, up) = (dot(r, c), dot(r, c + n / 2));
                let want = gate / (1.0 + (-gate).exp()) * up * f64::from(scale[r]);
                let got = f64::from(out[r * (n / 2) + c]);
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "({r}, {c}): {got} != {want}");
                let kept = f64::from(ups[r * (n / 2) + c]);
                assert!((kept - up).abs() <= 1e-2 * up.abs().max(1.0), "({r}, {c}) up: {kept} != {up}");
            }
        }
    }

    #[test]
    fn an_epilogue_reads_a_side_held_whole_entry_by_entry_behavioral_ptx_eval() {
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index, Program};
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid};
        use crate::codegen::tma::BufferDType;

        // acc + sum_e w[row, e] * t[e, col] (row 20045: a row's knot weights and the columns' tables, each side's
        // six entries one buffer read entry by entry, `Node::Entry`), in FP32 in the epilogue, on Ampere's mma.sync
        // stages, Hopper's consumer and Blackwell's tcgen05 ring.
        let entries = 6u16;
        let mut b = Builder::new(1);
        let mut sum = b.lane(0).unwrap();
        let weights = b.declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slots(entries) }).unwrap();
        let tables = b.declare(Dtype::F32, Index { group: false, row: Axis::Broadcast, col: Axis::Parts(entries) }).unwrap();
        for at in 0..entries {
            let (weight, table) = (b.entry(weights, at).unwrap(), b.entry(tables, at).unwrap());
            let term = b.binary(Binary::Mul, weight, table).unwrap();
            sum = b.binary(Binary::Add, sum, term).unwrap();
        }
        b.output(sum, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);

        let (m, n, k, e) = (24usize, 40usize, 64usize, usize::from(entries));
        let a: Vec<f32> = (0..m * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.125))).collect();
        let w: Vec<f32> = (0..n * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.125))).collect();
        let knots: Vec<f32> = (0..m * e).map(|i| ((i * 7 + 3) % 11) as f32 * 0.0625).collect();
        let table: Vec<f32> = (0..e * n).map(|i| ((i * 5 + 1) % 13) as f32 * 0.25 - 1.5).collect();
        for target_sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            let mut req = base_stage4_req();
            req.m = m as u32;
            req.n = n as u32;
            req.k = k as u32;
            req.output_dtype = GemmOutputDType::F32;
            req.persistent = false;
            req.uses_pdl = false;
            let kernel = emit_stage4_gemm_ptx_hooked(
                Stage4GemmSpec {
                    target_sm,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                NvidiaTargetFacts::for_sm(target_sm).unwrap(),
                Hooks { epilogue: Some(&program), ..Hooks::default() },
            )
            .unwrap_or_else(|error| panic!("{target_sm:?}: {error:?}"));
            let tma = kernel.module.kernels[0].params.iter().any(|param| param.name == "tmap_a");
            assert!(!tma || target_sm != TargetSm::Sm80);
            let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter().enumerate()
                .map(|(index, param)| {
                    let tma = |buf: usize, rows: usize, cols: usize, eb: u32| {
                        let expected = kernel.formal_abi.tma_expectations.iter()
                            .find(|expected| usize::from(expected.param_index) == index)
                            .unwrap_or_else(|| panic!("{target_sm:?}: no map for {}", param.name));
                        ParamVal::Swizzled(
                            Box::new(ParamVal::Tma2d {
                                buf,
                                rows: rows as u32,
                                cols: cols as u32,
                                box_rows: expected.box_dim[1],
                                box_cols: expected.box_dim[0],
                                elem_bytes: eb,
                            }),
                            expected.swizzle,
                        )
                    };
                    let bound = match param.name.as_str() {
                        "tmap_a" => tma(0, m, k, 2),
                        "tmap_b" => tma(1, n, k, 2),
                        "tmap_out" => tma(2, m, n, 4),
                        "p_a" => ParamVal::Buf(0),
                        "p_b" => ParamVal::Buf(1),
                        "p_out" => ParamVal::Buf(2),
                        "p_m" => ParamVal::U32(m as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        "p_hook_s0" => ParamVal::Buf(3),
                        "p_hook_s1" => ParamVal::Buf(4),
                        other => panic!("{target_sm:?}: unexpected parameter {other}"),
                    };
                    (param.name.as_str(), bound)
                })
                .collect();
            // The grid its ABI certifies at these buffers (`FormalKernelAbi::eval_launch`, whoever launches): the
            // knots a row's six slots, the tables six parts of the columns.
            let (mu, nu, ku, eu) = (m as u64, n as u64, k as u64, e as u64);
            let args = [
                buf2(BufferDType::Bf16, mu, ku),
                buf2(BufferDType::Bf16, nu, ku),
                buf2(BufferDType::F32, mu, eu),
                buf1(BufferDType::F32, eu * nu),
            ];
            let grid = kernel.formal_abi.eval_launch(target_sm, &args, &[buf2(BufferDType::F32, mu, nu)], &[], None)
                .unwrap_or_else(|error| panic!("{target_sm:?}: {error:?}"))
                .grid();
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid[0], grid[1]],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![bf16_bytes(&a), bf16_bytes(&w), vec![0u8; m * n * 4], f32_bytes(&knots), f32_bytes(&table)],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let dot: f64 = (0..k).map(|kk| f64::from(a[r * k + kk]) * f64::from(w[c * k + kk])).sum();
                    let shift: f64 = (0..e).map(|at| f64::from(knots[r * e + at]) * f64::from(table[at * n + c])).sum();
                    let (want, got) = (dot + shift, f64::from(out[r * n + c]));
                    assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{target_sm:?} ({r}, {c}): {got} != {want}");
                }
            }
        }
    }

    #[test]
    fn behavioral_witness_dense_geglu_and_planner_regressions() {
        use crate::codegen::machine::launch::{ParamVal, read_f32s, run_ptx_grid};

        // Dense `mma.sync` GeGLU behavioral witness: `sm_80` BF16 `M=64, N=128, K=64, epilogue=GegluPacked`,
        // `A[0,0]=1, B_gate[0,0]=1, B_up[0,0]=1` (rest 0) -> `gelu(1) * 1 ≈ 0.84119` (never `silu(1) ≈ 0.73106`).
        {
            let mut req = base_stage4_req();
            req.m = 64;
            req.n = 128;
            req.k = 64;
            req.epilogue = GemmEpilogue::GegluPacked;
            req.output_dtype = GemmOutputDType::F32;
            req.persistent = false;
            req.uses_pdl = false;
            req.requested_tile_m = 64;
            req.requested_tile_n = 128;
            req.requested_tile_k = 32;
            let k_geglu = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm80, req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
            let mut a = vec![0.0f32; 64 * 64];
            let mut b = vec![0.0f32; 128 * 64];
            a[0] = 1.0;
            b[0] = 1.0; // gate col 0
            b[64 * 64] = 1.0; // up col 0 (row ldo=64)
            let res = run_ptx_grid(
                &k_geglu.ptx_text,
                [1, 1],
                k_geglu.threads_per_block,
                k_geglu.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(64)),
                    ("p_n", ParamVal::U32(128)),
                    ("p_k", ParamVal::U32(64)),
                ],
                vec![
                    crate::codegen::machine::launch::bf16_bytes(&a),
                    crate::codegen::machine::launch::bf16_bytes(&b),
                    vec![0u8; 64 * 64 * 4],
                ],
            );
            let got = read_f32s(&res.buffers[2])[0];
            assert!(
                (got - 0.84119_f32).abs() < 2e-3,
                "dense mma.sync GeGLU must apply GELU (~0.84119), not SiLU (~0.73106); got {got}"
            );
        }

        // Planner & emission regression witnesses:
        // (1) BF16 `sm_103a` `M64, tile_n=48, tile_k=64`: no swizzle fits such a tile, and TMA cannot lay
        //     its rows out without one. So they are staged, in pieces of 16 bytes, and `tcgen05` multiplies
        //     them, in Dense, GroupedGmm and LinearCe and with `uses_clc=true`. `tile_n=192` has a swizzle
        //     (`B64`), and TMA loads it.
        assert_eq!(
            derive_gemm_swizzle_for_tile(NvidiaIsaFamily::BlackwellTcgen05Tmem, MmaDType::Bf16, 64, 48, 64),
            SwizzleMode::None
        );
        {
            let facts103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let mut req48 = base_stage4_req();
            req48.m = 64;
            req48.n = 48;
            req48.k = 64;
            req48.output_dtype = GemmOutputDType::F32;
            req48.persistent = false;
            req48.requested_tile_m = 64;
            req48.requested_tile_n = 48;
            req48.requested_tile_k = 64;
            let p48 = derive_gemm_plan(req48, facts103).unwrap();
            assert!(!p48.uses_tma && p48.swizzle == SwizzleMode::None && p48.tmem_columns > 0);
            let k48 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm103a, req: req48, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
            assert!(!k48.uses_tma && k48.formal_abi.tma_expectations.is_empty());
            // Execute it in `ptx_eval` against f64 truth.
            let mut a48 = vec![0.0f32; 64 * 64];
            let mut b48 = vec![0.0f32; 48 * 64];
            for r in 0..64 {
                a48[r * 64 + r] = 1.5;
            }
            for c in 0..48 {
                b48[c * 64 + c] = 2.0;
            }
            let res48 = run_ptx_grid(
                &k48.ptx_text,
                [1, 1],
                k48.threads_per_block,
                k48.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(64)),
                    ("p_n", ParamVal::U32(48)),
                    ("p_k", ParamVal::U32(64)),
                ],
                vec![
                    crate::codegen::machine::launch::bf16_bytes(&a48),
                    crate::codegen::machine::launch::bf16_bytes(&b48),
                    vec![0u8; 64 * 48 * 4],
                ],
            );
            let out48 = read_f32s(&res48.buffers[2]);
            for r in 0..48 {
                assert!((out48[r * 48 + r] - 3.0).abs() < 1e-3, "m64n48k64 diag ({r},{r})={}", out48[r * 48 + r]);
            }
            let clc48 = derive_gemm_plan(GemmPlanRequest { uses_clc: true, ..req48 }, facts103).unwrap();
            assert!(clc48.uses_clc && clc48.tmem_columns > 0);
            // Same shape on GroupedGmm and LinearCe.
            let g48 = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, groups: 2, persistent: true, ..req48 },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
            assert!(!g48.uses_tma && g48.tmem_columns > 0);
            let l48 = emit_linear_ce_fwd_ptx(LinearCeSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest { kind: GemmKernelKind::LinearCe, ..req48 },
                round_logits: false,
                emit_best: false,
                keep_oob_logsumexp: false,
                store_logits: false,
            }).unwrap();
            assert!(!l48.uses_tma && l48.tmem_columns > 0);
            // Contrast: `tile_n=192` keeps legal `B64` TMA descriptor contract (`64B` atoms).
            let k192 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest { n: 192, requested_tile_n: 192, ..req48 },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
            let in_tmas: Vec<_> = k192
                .formal_abi
                .tma_expectations
                .iter()
                .filter(|e| e.param_index < 2)
                .collect();
            assert!(k192.uses_tma && in_tmas.len() == 2);
            for exp in in_tmas {
                assert_eq!(exp.swizzle, crate::codegen::tma::TmaSwizzle::B64);
                assert_eq!(exp.box_dim[0], 32); // 32 BF16 elems = 64B swizzle atom
            }
        }
        // (2) `sm_80` BF16 LinearCe `384x16x16`, `stages=1` budgets SMEM >= `384 * 40 = 15,360` B.
        {
            let mut req = base_stage4_req();
            req.kind = GemmKernelKind::LinearCe;
            req.output_dtype = GemmOutputDType::F32;
            req.m = 384;
            req.n = 4096;
            req.k = 256;
            req.persistent = false;
            req.uses_pdl = false;
            req.requested_tile_m = 384;
            req.requested_tile_n = 16;
            req.requested_tile_k = 16;
            req.requested_stages = 1;
            let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
            let p = derive_gemm_plan(req, facts).unwrap();
            assert!(p.smem_bytes >= 384 * 40, "mma.sync LinearCe SMEM {} < 15360", p.smem_bytes);
        }
        // (3) Odd-K (`K=65`) on `sm_103a` stays on `tcgen05` for both `GroupedGmm` & `LinearCe`.
        {
            let mut g_req = base_stage4_req();
            g_req.kind = GemmKernelKind::GroupedGmm;
            g_req.m = 128;
            g_req.n = 256;
            g_req.k = 65;
            g_req.groups = 2;
            let kg = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm103a, req: g_req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
            assert!(!kg.uses_tma && kg.tmem_columns > 0);
            let mut l_req = base_stage4_req();
            l_req.kind = GemmKernelKind::LinearCe;
            l_req.output_dtype = GemmOutputDType::F32;
            l_req.persistent = false;
            l_req.m = 128;
            l_req.n = 256;
            l_req.k = 65;
            let kl = emit_linear_ce_fwd_ptx(LinearCeSpec { target_sm: TargetSm::Sm103a, req: l_req, round_logits: false, emit_best: false, keep_oob_logsumexp: false, store_logits: false }).unwrap();
            assert!(!kl.uses_tma && kl.tmem_columns > 0);
            // `accurate=true` switches LinearCe forward & merge from `.ftz.` to IEEE-subnormal `ex2`/`lg2`.
            assert!(kl.ptx_text.contains("ex2.approx.ftz.f32"));
            let kl_acc = emit_linear_ce_fwd_ptx(LinearCeSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest { accurate: true, ..l_req },
                round_logits: false,
                emit_best: false,
                keep_oob_logsumexp: false,
                store_logits: false,
            }).unwrap();
            assert!(kl_acc.ptx_text.contains("ex2.approx.f32"));
            assert!(!kl_acc.ptx_text.contains("ex2.approx.ftz.f32"));
            // `LinearCeMerge` rejects `has_bias` and `round_logits`.
            let m_req = GemmPlanRequest { kind: GemmKernelKind::LinearCeMerge, ..l_req };
            assert!(emit_linear_ce_merge_ptx(LinearCeSpec { target_sm: TargetSm::Sm103a, req: m_req, round_logits: true, emit_best: false, keep_oob_logsumexp: false, store_logits: false }).is_err());
            assert!(emit_linear_ce_merge_ptx(LinearCeSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest { epilogue: GemmEpilogue::Bias, ..m_req },
                round_logits: false,
                emit_best: false,
                keep_oob_logsumexp: false,
                store_logits: false,
            }).is_err());
        }
    }

    #[test]
    fn behavioral_witness_v015_linear_ce_oob_lse_and_dense_4096_2cta_256x256_clc() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid, s32_bytes};

        // 1. LinearCeMerge `keep_oob_logsumexp=true` vs `false` on out-of-range targets `-1` and `V`.
        let m_req = GemmPlanRequest {
            kind: GemmKernelKind::LinearCeMerge,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 3,
            n: 100,
            k: 128,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: true,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let k_zero = emit_linear_ce_merge_ptx(LinearCeSpec {
            target_sm: TargetSm::Sm103a,
            req: m_req,
            round_logits: false,
            emit_best: false,
            keep_oob_logsumexp: false,
            store_logits: false,
        })
        .unwrap();
        let k_lse = emit_linear_ce_merge_ptx(LinearCeSpec {
            target_sm: TargetSm::Sm103a,
            req: m_req,
            round_logits: false,
            emit_best: false,
            keep_oob_logsumexp: true,
            store_logits: false,
        })
        .unwrap();
        // Forward rejects `keep_oob_logsumexp=true`.
        assert!(emit_linear_ce_fwd_ptx(LinearCeSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest { kind: GemmKernelKind::LinearCe, ..m_req },
            round_logits: false,
            emit_best: false,
            keep_oob_logsumexp: true,
            store_logits: false,
        }).is_err());

        // 1 tile, 3 rows: row 0 valid target=5 (`tsum=1.5`), row 1 target=-1 (`tsum=0`), row 2 target=100 (`tsum=0`).
        let run_merge = |k: &GeneratedKernel| {
            let res = run_ptx_grid(
                &k.ptx_text,
                [1, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_in_m", ParamVal::Buf(0)),
                    ("p_in_l", ParamVal::Buf(1)),
                    ("p_in_t", ParamVal::Buf(2)),
                    ("p_in_r", ParamVal::Buf(3)),
                    ("p_targets", ParamVal::Buf(4)),
                    ("p_loss", ParamVal::Buf(5)),
                    ("p_peak", ParamVal::Buf(6)),
                    ("p_l", ParamVal::Buf(7)),
                    ("p_rest", ParamVal::Buf(8)),
                    ("p_col_tiles", ParamVal::U32(1)),
                    ("p_m", ParamVal::U32(3)),
                    ("p_v", ParamVal::U32(100)),
                ],
                vec![
                    f32_bytes(&[2.0, 3.0, 4.0]),
                    f32_bytes(&[2.0, 4.0, 8.0]),
                    f32_bytes(&[1.5, 0.0, 0.0]),
                    f32_bytes(&[1.0, 4.0, 8.0]),
                    s32_bytes(&[5, -1, 100]),
                    vec![0u8; 12],
                    vec![0u8; 12],
                    vec![0u8; 12],
                    vec![0u8; 12],
                ],
            );
            read_f32s(&res.buffers[5])
        };
        let loss_zero = run_merge(&k_zero);
        let loss_lse = run_merge(&k_lse);
        let exp0 = 2.0 + 2.0f32.ln() - 1.5;
        let exp1 = 3.0 + 4.0f32.ln();
        let exp2 = 4.0 + 8.0f32.ln();
        assert!((loss_zero[0] - exp0).abs() < 1e-4);
        assert_eq!(loss_zero[1], 0.0);
        assert_eq!(loss_zero[2], 0.0);
        assert!((loss_lse[0] - exp0).abs() < 1e-4);
        assert!((loss_lse[1] - exp1).abs() < 1e-4, "got {} exp {exp1}", loss_lse[1]);
        assert!((loss_lse[2] - exp2).abs() < 1e-4, "got {} exp {exp2}", loss_lse[2]);

        // 2. Dense 4096-class B300 `sm103a` BF16 (fwd/dX/dW) auto-derives 2-CTA `256x256x64`
        //    with double-buffered TMEM (`turns=2, 512 cols`) and supports 2-CTA persistent CLC!
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (m, n, k, clc) in [
            (4096, 4096, 4096, false),
            (8192, 4096, 4096, false),
            (4096, 4096, 4096, true),
            (12288, 4096, 12288, true),
        ] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m,
                n,
                k,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: true,
                uses_clc: clc,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let plan = derive_gemm_plan(req, b300).unwrap();
            assert_eq!((plan.tile_m, plan.tile_n, plan.tile_k), (256, 256, 64));
            assert!(plan.uses_cta_group_2 && plan.cluster_ctas == 2);
            assert_eq!(plan.tmem_turns, 2);
            assert_eq!(plan.tmem_columns, 512);
            assert_eq!(plan.uses_clc, clc);
            let emitted = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false }).unwrap();
            if clc {
                assert!(emitted.ptx_text.contains(
                    "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                ));
            }
        }
    }

    #[test]
    fn a_gated_pairs_halves_in_two_buffers_multiply_as_their_gated_product_behavioral_ptx_eval() {
        // A gated pair's gates and values each their own B (`b_parts = 2`): on Blackwell, Hopper and Ampere, B
        // as [N, K] or [K, N], loaded by TMA (K 64) or copied (K 37, or an N-minor part's rows of 36 columns,
        // rows TMA cannot load though the parts' 72 side by side could be), the product is each output
        // column's gate times its value's, each half read from its own buffer.
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid};

        let m = 64usize;
        let value = |i: usize, salt: usize| bf16_to_f32(f32_to_bf16((((i * salt + 1) % 13) as f32 - 6.0) * 0.125));
        for target_sm in [TargetSm::Sm100a, TargetSm::Sm90a, TargetSm::Sm80] {
            for (b_kn, half) in [(false, 32usize), (true, 32), (true, 36)] {
                for k in [64usize, 37] {
                    let req = GemmPlanRequest {
                        epilogue: GemmEpilogue::SwigluPacked,
                        output_dtype: GemmOutputDType::F32,
                        m: m as u32,
                        n: 2 * half as u32,
                        k: k as u32,
                        persistent: false,
                        uses_pdl: false,
                        requested_tile_m: 64,
                        requested_tile_n: 64,
                        ..base_stage4_req()
                    };
                    let what = format!("{target_sm:?} b_kn {b_kn} half {half} k {k}");
                    let spec = Stage4GemmSpec {
                        target_sm,
                        req,
                        b_kn,
                        b_parts: 2,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    };
                    let kernel = emit_stage4_gemm_ptx(spec).unwrap_or_else(|error| panic!("{what}: {error:?}"));
                    // A, the gates and the values as they lie: the kernel's ABI takes them (a TMA-loaded part's
                    // rows its stride's, which the emulator's maps do not check).
                    let (rows, cols) = if b_kn { (k, half) } else { (half, k) };
                    let bf16 = crate::codegen::tma::BufferDType::Bf16;
                    crate::codegen::abi::check_operands_and_grid_against_abi(
                        &kernel.formal_abi,
                        &[
                            buf2(bf16, m as u64, k as u64),
                            buf2(bf16, rows as u64, cols as u64),
                            buf2(bf16, rows as u64, cols as u64),
                        ],
                    )
                    .unwrap_or_else(|error| panic!("{what}: {error:?}"));
                    let a: Vec<f32> = (0..m * k).map(|i| value(i, 7)).collect();
                    let gates: Vec<f32> = (0..half * k).map(|i| value(i, 11)).collect();
                    let ups: Vec<f32> = (0..half * k).map(|i| value(i, 5)).collect();
                    // Row `n` of a part at depth `kk`, as the part lies.
                    let at = |part: &[f32], n: usize, kk: usize| {
                        if b_kn { part[kk * half + n] } else { part[n * k + kk] }
                    };
                    let tma = |buf: usize, param: usize, rows: usize, cols: usize| {
                        let expected = kernel.formal_abi.tma_expectations.iter()
                            .find(|expected| usize::from(expected.param_index) == param)
                            .unwrap_or_else(|| panic!("{what}: no map for parameter {param}"));
                        ParamVal::Swizzled(
                            Box::new(ParamVal::Tma2d {
                                buf,
                                rows: rows as u32,
                                cols: cols as u32,
                                box_rows: expected.box_dim[1],
                                box_cols: expected.box_dim[0],
                                elem_bytes: if buf == 3 { 4 } else { 2 },
                            }),
                            expected.swizzle,
                        )
                    };
                    let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter().enumerate()
                        .map(|(index, param)| {
                            let bound = match param.name.as_str() {
                                "tmap_a" => tma(0, index, m, k),
                                "tmap_b" => tma(1, index, rows, cols),
                                "tmap_b1" => tma(2, index, rows, cols),
                                "tmap_out" => tma(3, index, m, half),
                                "p_a" => ParamVal::Buf(0),
                                "p_b" => ParamVal::Buf(1),
                                "p_b1" => ParamVal::Buf(2),
                                "p_out" => ParamVal::Buf(3),
                                "p_m" => ParamVal::U32(m as u32),
                                "p_n" => ParamVal::U32(half as u32),
                                "p_k" => ParamVal::U32(k as u32),
                                other => panic!("{what}: unexpected parameter {other}"),
                            };
                            (param.name.as_str(), bound)
                        })
                        .collect();
                    let result = run_ptx_grid(
                        &kernel.ptx_text,
                        [2, 1],
                        kernel.threads_per_block,
                        kernel.smem_bytes,
                        &params,
                        vec![bf16_bytes(&a), bf16_bytes(&gates), bf16_bytes(&ups), vec![0u8; m * half * 4]],
                    );
                    let out = read_f32s(&result.buffers[3]);
                    for r in 0..m {
                        for c in 0..half {
                            let (mut g, mut u) = (0.0f64, 0.0f64);
                            for kk in 0..k {
                                let av = f64::from(a[r * k + kk]);
                                g += av * f64::from(at(&gates, c, kk));
                                u += av * f64::from(at(&ups, c, kk));
                            }
                            let want = g / (1.0 + (-g).exp()) * u;
                            let got = f64::from(out[r * half + c]);
                            assert!(
                                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                                "{what}: ({r}, {c}) got {got}, want {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn b_layout_kn_behavioral_ptx_eval_blackwell_hopper_ampere_and_grouped_gmm() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };

        let base = base_stage4_req();

        // 1. Blackwell `sm_100a` `tcgen05` + MN-major 2D TMA (`b_kn = true`): plain `[64, 64] @ [64, 64]`
        //    AND `SwigluPacked` `[64, 64] @ [64, 64] -> [64, 32]`.
        for epilogue in [GemmEpilogue::Plain, GemmEpilogue::SwigluPacked] {
            let is_sw = epilogue.is_gated_packed();
            let req = GemmPlanRequest {
                epilogue,
                m: 64,
                n: 64,
                k: 64,
                persistent: false,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 64,
                ..base
            };
            let k_bw = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm100a,
            req,
            b_kn: true,
            b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            assert!(k_bw.uses_tma, "Blackwell KN BF16 must use MN-major TMA");
            assert_eq!(k_bw.formal_abi.arg_specs[1].dims[0], crate::codegen::abi::DimConstraint::EqArgDim { arg: 0, dim: 1 });
            let a_exp = k_bw.formal_abi.tma_expectations[0];
            let b_exp = k_bw.formal_abi.tma_expectations[1];
            let out_n = if is_sw { 32usize } else { 64usize };
            let a_vals: Vec<f32> = (0..64 * 64)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 13) as f32 - 6.0) * 0.125)))
                .collect();
            let b_kn_vals: Vec<f32> = (0..64 * 64)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)))
                .collect();
            let res = run_ptx_grid(
                &k_bw.ptx_text,
                [1, 1],
                k_bw.threads_per_block,
                k_bw.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: 64,
                            cols: 64,
                            box_rows: a_exp.box_dim[1],
                            box_cols: a_exp.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: 64,
                            cols: 64,
                            box_rows: b_exp.box_dim[1],
                            box_cols: b_exp.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    out_bound(&k_bw, 2, 64, out_n as u32, 2),
                    ("p_m", ParamVal::U32(64)),
                    ("p_n", ParamVal::U32(64)),
                    ("p_k", ParamVal::U32(64)),
                ],
                vec![bf16_bytes(&a_vals), bf16_bytes(&b_kn_vals), vec![0u8; 64 * out_n * 2]],
            );
            let out = read_bf16s(&res.buffers[2]);
            for r in 0..64usize {
                for c in 0..out_n {
                    let want = if is_sw {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        for kk in 0..64usize {
                            let av = a_vals[r * 64 + kk] as f64;
                            g += av * (b_kn_vals[kk * 64 + c] as f64);
                            u += av * (b_kn_vals[kk * 64 + 32 + c] as f64);
                        }
                        (g / (1.0 + (-g).exp())) * u
                    } else {
                        let mut acc = 0.0f64;
                        for kk in 0..64usize {
                            acc += (a_vals[r * 64 + kk] as f64) * (b_kn_vals[kk * 64 + c] as f64);
                        }
                        acc
                    };
                    let got = out[r * out_n + c] as f64;
                    let tol = 0.05 * want.abs().max(1.0);
                    assert!(
                        (got - want).abs() <= tol,
                        "Blackwell tcgen05 KN ({epilogue:?}) mismatch at ({r},{c}): got={got} want={want}"
                    );
                }
            }
        }

        // 2. Hopper `sm_90a` `wgmma` (`trans_b = 1`) + MN-major 2D TMA (`b_kn = true`).
        let h_req = GemmPlanRequest {
            epilogue: GemmEpilogue::Plain,
            m: 64,
            n: 64,
            k: 64,
            persistent: false,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            ..base
        };
        let k_h = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm90a,
        req: h_req,
        b_kn: true,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        assert!(k_h.uses_tma && k_h.ptx_text.contains(", 1, 1, 1, 0, 1;"));
        let ha_exp = k_h.formal_abi.tma_expectations[0];
        let hb_exp = k_h.formal_abi.tma_expectations[1];
        let ho_exp = k_h.formal_abi.tma_expectations.iter().find(|e| e.param_index == 2);
        let ha: Vec<f32> = (0..64 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 11) as f32 - 5.0) * 0.125)))
            .collect();
        let hb: Vec<f32> = (0..64 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 9 + 3) % 15) as f32 - 7.0) * 0.125)))
            .collect();
        let h_out_param = match ho_exp {
            Some(exp) => (
                "tmap_out",
                ParamVal::Swizzled(
                    Box::new(ParamVal::Tma2d {
                        buf: 2,
                        rows: 64,
                        cols: 64,
                        box_rows: exp.box_dim[1],
                        box_cols: exp.box_dim[0],
                        elem_bytes: 2,
                    }),
                    exp.swizzle,
                ),
            ),
            None => ("p_out", ParamVal::Buf(2)),
        };
        let h_res = run_ptx_grid(
            &k_h.ptx_text,
            [1, 1],
            k_h.threads_per_block,
            k_h.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 0,
                        rows: 64,
                        cols: 64,
                        box_rows: ha_exp.box_dim[1],
                        box_cols: ha_exp.box_dim[0],
                        elem_bytes: 2,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: 64,
                        cols: 64,
                        box_rows: hb_exp.box_dim[1],
                        box_cols: hb_exp.box_dim[0],
                        elem_bytes: 2,
                    },
                ),
                h_out_param,
                ("p_m", ParamVal::U32(64)),
                ("p_n", ParamVal::U32(64)),
                ("p_k", ParamVal::U32(64)),
            ],
            vec![bf16_bytes(&ha), bf16_bytes(&hb), vec![0u8; 64 * 64 * 2]],
        );
        let h_out = read_bf16s(&h_res.buffers[2]);
        for r in 0..64usize {
            for c in 0..64usize {
                let mut want = 0.0f64;
                for kk in 0..64usize {
                    want += (ha[r * 64 + kk] as f64) * (hb[kk * 64 + c] as f64);
                }
                let got = h_out[r * 64 + c] as f64;
                let tol = 0.05 * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "Hopper wgmma KN mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }

        // 3. Blackwell with rows TMA cannot load on either side (`K = 37`, and an N-minor B of `N = 26`)
        //    AND Ampere `sm_80` grouped `gmm` (`W[2, 48, 30]`, `SwigluPacked`, `GatheredRows`).
        let odd_n_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            m: 19,
            n: 26,
            k: 37,
            persistent: false,
            uses_pdl: false,
            ..base
        };
        let odd_spec = Stage4GemmSpec { target_sm: TargetSm::Sm103a,
        req: odd_n_req,
        b_kn: true,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false };
        let odd_plan = plan_stage4_gemm_with_facts(odd_spec, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap()).unwrap().launch_plan.unwrap();
        let k_odd = emit_stage4_gemm_ptx(odd_spec)
        .unwrap();
        assert!(!k_odd.uses_tma && k_odd.tmem_columns > 0);
        let oa: Vec<f32> = (0..19 * 37)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let ob: Vec<f32> = (0..37 * 26)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 2) % 11) as f32 - 5.0) * 0.25)))
            .collect();
        let o_res = run_ptx_grid(
            &k_odd.ptx_text,
            [26u32.div_ceil(odd_plan.tile_n), 19u32.div_ceil(odd_plan.tile_m)],
            k_odd.threads_per_block,
            k_odd.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(19)),
                ("p_n", ParamVal::U32(26)),
                ("p_k", ParamVal::U32(37)),
            ],
            vec![bf16_bytes(&oa), bf16_bytes(&ob), vec![0u8; 19 * 26 * 4]],
        );
        let o_out = read_f32s(&o_res.buffers[2]);
        for r in 0..19usize {
            for c in 0..26usize {
                let mut want = 0.0f64;
                for kk in 0..37usize {
                    want += (oa[r * 37 + kk] as f64) * (ob[kk * 26 + c] as f64);
                }
                let got = o_out[r * 26 + c] as f64;
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "Unaligned-N KN mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }

        // Grouped `gmm` KN (`W[2, 32, 30]` with `SwigluPacked` + `GatheredRows` on `sm_80`).
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::SwigluPacked,
            gather_mode: GemmGatherMode::GatheredRows,
            m: 12,
            n: 30,
            k: 32,
            groups: 2,
            persistent: true,
            uses_pdl: false,
            ..base
        };
        let k_gmm = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req: gmm_req,
        b_kn: true,
        b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        let ga: Vec<f32> = (0..10 * 32)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.125)))
            .collect();
        let gw: Vec<f32> = (0..2 * 32 * 30)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.125)))
            .collect();
        let offs: [i32; 3] = [0, 5, 12];
        let gather: [i32; 12] = [9, 0, 4, 2, 7, 1, 8, 3, 6, 5, 2, 0];
        let mut off_bytes = Vec::new();
        for v in offs {
            off_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut gath_bytes = Vec::new();
        for v in gather {
            gath_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let g_res = run_ptx_grid(
            &k_gmm.ptx_text,
            [2, 1],
            k_gmm.threads_per_block,
            k_gmm.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_gather", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_groups", ParamVal::U32(2)),
                ("p_n", ParamVal::U32(30)),
                ("p_k", ParamVal::U32(32)),
                ("p_m_src", ParamVal::U32(10)),
                ("p_m_out", ParamVal::U32(12)),
            ],
            vec![
                bf16_bytes(&ga),
                bf16_bytes(&gw),
                off_bytes,
                gath_bytes,
                vec![0u8; 12 * 15 * 4],
            ],
        );
        let g_out = read_f32s(&g_res.buffers[4]);
        for t in 0..12usize {
            let grp = if t < 5 { 0usize } else { 1usize };
            let src_r = gather[t] as usize;
            for c in 0..15usize {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for kk in 0..32usize {
                    let av = ga[src_r * 32 + kk] as f64;
                    g += av * (gw[(grp * 32 + kk) * 30 + c] as f64);
                    u += av * (gw[(grp * 32 + kk) * 30 + 15 + c] as f64);
                }
                let want = (g / (1.0 + (-g).exp())) * u;
                let got = g_out[t * 15 + c] as f64;
                assert!(
                    (got - want).abs() <= 0.03 * want.abs().max(1.0),
                    "Grouped GMM KN SwiGLU+Gather mismatch at ({t},{c}): got={got} want={want}"
                );
            }
        }
    }

    #[test]
    fn an_ampere_n_minor_b_copied_as_it_lies_and_read_across_its_rows_behavioral_ptx_eval() {
        // Row 20047: an `mma.sync` stage of an N-minor bf16 B is its rows as they lie, copied 16 bytes at a time
        // (or element by element where its rows lie unaligned) and read by `ldmatrix.trans`: each product is
        // A times B, past every tail of K, of N and of a group.
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid,
        };
        use crate::codegen::tma::BufferDType;

        let base = base_stage4_req();
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        // Dense: K = 37 past a step, N = 40 (rows 16-byte aligned) and N = 26 (not) past a tile.
        for (m, n, k) in [(19usize, 40usize, 37usize), (19, 26, 37)] {
            let req = GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                persistent: true,
                uses_pdl: false,
                ..base
            };
            let kern = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm80,
            req,
            b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            let (a, b) = (draw(m * k, 1), draw(k * n, 2));
            // The grid its ABI certifies at these buffers (`FormalKernelAbi::eval_launch`): the persistent walk
            // strides its tiles by the blocks its plan launches.
            let (mu, nu, ku) = (m as u64, n as u64, k as u64);
            let args = [buf2(BufferDType::Bf16, mu, ku), buf2(BufferDType::Bf16, ku, nu)];
            let rets = [buf2(BufferDType::F32, mu, nu)];
            let grid = kern.formal_abi.eval_launch(TargetSm::Sm80, &args, &rets, &[], None)
                .unwrap_or_else(|error| panic!("dense {m}x{n}x{k}: {error:?}"))
                .grid();
            let res = run_ptx_grid(
                &kern.ptx_text,
                [grid[0], grid[1]],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k).map(|i| a[r * k + i] as f64 * b[i * n + c] as f64).sum();
                    let got = out[r * n + c] as f64;
                    assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "dense {m}x{n}x{k} ({r},{c}): {got} vs {want}");
                }
            }
        }
        // Grouped: rows gathered over three matrices `W[3, 48, 72]`, the second group empty.
        let (groups, n, k, m_src, m_out) = (3usize, 72usize, 48usize, 10usize, 12usize);
        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            output_dtype: GemmOutputDType::F32,
            gather_mode: GemmGatherMode::GatheredRows,
            m: m_out as u32,
            n: n as u32,
            k: k as u32,
            groups: groups as u32,
            persistent: true,
            uses_pdl: false,
            ..base
        };
        let kern = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: TargetSm::Sm80,
        req,
        b_kn: true, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        // The persistent walk strides its tiles by the blocks its plan launches: four tiles, two of each group.
        let (plan, _) =
            derive_gemm_plan_for_layout(req, NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap(), (true, 1), GemmReads::NONE)
                .unwrap();
        let ctas = plan.active_ctas;
        let (a, w) = (draw(m_src * k, 3), draw(groups * k * n, 4));
        let offsets: [i32; 4] = [0, 5, 5, 12];
        let gather: [i32; 12] = [9, 0, 4, 2, 7, 1, 8, 3, 6, 5, 2, 0];
        let words = |values: &[i32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let res = run_ptx_grid(
            &kern.ptx_text,
            [ctas, 1],
            kern.threads_per_block,
            kern.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_gather", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_groups", ParamVal::U32(groups as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_m_src", ParamVal::U32(m_src as u32)),
                ("p_m_out", ParamVal::U32(m_out as u32)),
            ],
            vec![bf16_bytes(&a), bf16_bytes(&w), words(&offsets), words(&gather), vec![0u8; m_out * n * 4]],
        );
        let out = read_f32s(&res.buffers[4]);
        for t in 0..m_out {
            let group = if t < 5 { 0 } else { 2 };
            let row = gather[t] as usize;
            for c in 0..n {
                let want: f64 = (0..k).map(|i| a[row * k + i] as f64 * w[(group * k + i) * n + c] as f64).sum();
                let got = out[t * n + c] as f64;
                assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "grouped ({t},{c}): {got} vs {want}");
            }
        }
    }

    #[test]
    fn epilogue_tensor_and_column_scales_behavioral_ptx_eval_dense_and_grouped_swiglu() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
        };

        let base = base_stage4_req();

        // 1. Dense `sm_100a` `tcgen05` `SwigluPacked` with traced `a_tensor_scale`, `b_tensor_scale`,
        //    and per-column `b_column_scales[N]`: verifies exact order
        //    `gate = acc_g * a_ts * b_ts * b_col[c]`, `up = acc_u * a_ts * b_ts * b_col[N/2 + c]`
        //    BEFORE `silu(gate) * up`.
        let scales = GemmEpilogueScales {
            has_a_tensor_scale: true,
            has_b_tensor_scale: true,
            has_b_column_scales: true,
            has_out_tensor_scale_buf: false,
        };
        let sw_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::SwigluPacked,
            m: 64,
            n: 64,
            k: 64,
            persistent: false,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            ..base
        };
        let k_sw = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: TargetSm::Sm100a,
        req: sw_req,
        b_kn: false,
        b_parts: 1, epilogue_scales: scales, input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        let a_vals: Vec<f32> = (0..64 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.125)))
            .collect();
        let b_vals: Vec<f32> = (0..64 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.125)))
            .collect();
        let a_ts = [0.75f32];
        let b_ts = [1.5f32];
        // Plain output drains a whole row segment at once. Its one
        // or two tensor scales apply to every column exactly once.
        for (a, b) in [(true, false), (false, true), (true, true)] {
            let plain = emit_stage4_gemm_ptx(Stage4GemmSpec {
                req: GemmPlanRequest { epilogue: GemmEpilogue::Plain, ..sw_req },
                target_sm: TargetSm::Sm103a,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales {
                    has_a_tensor_scale: a,
                    has_b_tensor_scale: b,
                    ..GemmEpilogueScales::default()
                },
                input_tiled_scales: false,
                round_pre_act: false,
            }).unwrap();
            let map = |buf: usize| {
                let t = plain.formal_abi.tma_expectations[buf];
                ParamVal::Tma2d { buf, rows: 64, cols: 64, box_rows: t.box_dim[1], box_cols: t.box_dim[0], elem_bytes: 2 }
            };
            let mut bindings = vec![
                ("tmap_a", map(0)), ("tmap_b", map(1)), out_bound(&plain, 4, 64, 64, 4),
                ("p_m", ParamVal::U32(64)), ("p_n", ParamVal::U32(64)), ("p_k", ParamVal::U32(64)),
            ];
            if a { bindings.push(("p_a_tscale", ParamVal::Buf(2))); }
            if b { bindings.push(("p_b_tscale", ParamVal::Buf(3))); }
            let result = run_ptx_grid(
                &plain.ptx_text, [1, 1], plain.threads_per_block, plain.smem_bytes, &bindings,
                vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), f32_bytes(&a_ts), f32_bytes(&b_ts), vec![0; 64 * 64 * 4]],
            );
            let factor = (if a { a_ts[0] } else { 1.0 }) * (if b { b_ts[0] } else { 1.0 });
            for (i, got) in read_f32s(&result.buffers[4]).into_iter().enumerate() {
                let product: f32 = (0..64).map(|k| a_vals[i / 64 * 64 + k] * b_vals[i % 64 * 64 + k]).sum();
                assert_eq!(got, product * factor, "element {i}, scales {a}/{b}");
            }
        }
        let b_cols: Vec<f32> = (0..64).map(|c| 0.5 + (c as f32) * 0.03).collect();
        let a_exp = k_sw.formal_abi.tma_expectations[0];
        let b_exp = k_sw.formal_abi.tma_expectations[1];
        let sw_res = run_ptx_grid(
            &k_sw.ptx_text,
            [1, 1],
            k_sw.threads_per_block,
            k_sw.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 0,
                        rows: 64,
                        cols: 64,
                        box_rows: a_exp.box_dim[1],
                        box_cols: a_exp.box_dim[0],
                        elem_bytes: 2,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: 64,
                        cols: 64,
                        box_rows: b_exp.box_dim[1],
                        box_cols: b_exp.box_dim[0],
                        elem_bytes: 2,
                    },
                ),
                ("p_a_tscale", ParamVal::Buf(2)),
                ("p_b_tscale", ParamVal::Buf(3)),
                ("p_b_col_scales", ParamVal::Buf(4)),
                out_bound(&k_sw, 5, 64, 32, 4),
                ("p_m", ParamVal::U32(64)),
                ("p_n", ParamVal::U32(64)),
                ("p_k", ParamVal::U32(64)),
            ],
            vec![
                bf16_bytes(&a_vals),
                bf16_bytes(&b_vals),
                f32_bytes(&a_ts),
                f32_bytes(&b_ts),
                f32_bytes(&b_cols),
                vec![0u8; 64 * 32 * 4],
            ],
        );
        let sw_out = read_f32s(&sw_res.buffers[5]);
        let ab_ts = (a_ts[0] as f64) * (b_ts[0] as f64);
        for r in 0..64usize {
            for c in 0..32usize {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for kk in 0..64usize {
                    let av = a_vals[r * 64 + kk] as f64;
                    g += av * (b_vals[c * 64 + kk] as f64);
                    u += av * (b_vals[(32 + c) * 64 + kk] as f64);
                }
                let gs = g * ab_ts * (b_cols[c] as f64);
                let us = u * ab_ts * (b_cols[32 + c] as f64);
                let want = (gs / (1.0 + (-gs).exp())) * us;
                let got = sw_out[r * 32 + c] as f64;
                assert!(
                    (got - want).abs() <= 0.03 * want.abs().max(1.0),
                    "Dense SwiGLU epilogue scales mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }

        // 2. Dense `sm_80` `Bias` with traced scales: verifies scale BEFORE bias (`acc * a_ts * b_ts * b_col + bias`).
        let bias_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Bias,
            m: 16,
            n: 24,
            k: 32,
            persistent: false,
            uses_pdl: false,
            ..base
        };
        let b_spec = Stage4GemmSpec { target_sm: TargetSm::Sm80,
        req: bias_req,
        b_kn: true,
        b_parts: 1, epilogue_scales: scales, input_tiled_scales: false, round_pre_act: false };
        let b_plan = plan_stage4_gemm_with_facts(b_spec, NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap()).unwrap().launch_plan.unwrap();
        let k_b = emit_stage4_gemm_ptx(b_spec)
        .unwrap();
        let ba: Vec<f32> = (0..16 * 32)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 2) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let bb: Vec<f32> = (0..32 * 24)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let b_bias: Vec<f32> = (0..24).map(|c| -1.25 + (c as f32) * 0.1).collect();
        let b_cols24: Vec<f32> = (0..24).map(|c| 0.4 + (c as f32) * 0.05).collect();
        let b_res = run_ptx_grid(
            &k_b.ptx_text,
            [24u32.div_ceil(b_plan.tile_n), 16u32.div_ceil(b_plan.tile_m)],
            k_b.threads_per_block,
            k_b.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_a_tscale", ParamVal::Buf(2)),
                ("p_b_tscale", ParamVal::Buf(3)),
                ("p_b_col_scales", ParamVal::Buf(4)),
                ("p_bias", ParamVal::Buf(5)),
                ("p_out", ParamVal::Buf(6)),
                ("p_m", ParamVal::U32(16)),
                ("p_n", ParamVal::U32(24)),
                ("p_k", ParamVal::U32(32)),
            ],
            vec![
                bf16_bytes(&ba),
                bf16_bytes(&bb),
                f32_bytes(&a_ts),
                f32_bytes(&b_ts),
                f32_bytes(&b_cols24),
                f32_bytes(&b_bias),
                vec![0u8; 16 * 24 * 4],
            ],
        );
        let b_out = read_f32s(&b_res.buffers[6]);
        for r in 0..16usize {
            for c in 0..24usize {
                let mut acc = 0.0f64;
                for kk in 0..32usize {
                    acc += (ba[r * 32 + kk] as f64) * (bb[kk * 24 + c] as f64);
                }
                let want = acc * ab_ts * (b_cols24[c] as f64) + (b_bias[c] as f64);
                let got = b_out[r * 24 + c] as f64;
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "Dense KN+Bias epilogue scales mismatch at ({r},{c}): got={got} want={want}"
                );
            }
        }
    }

    #[test]
    fn r1_witness_fp4_kn_splitk_zeroed_kn_schedule_and_sw_e4m3_ue8m0_nan_parity() {
        use crate::codegen::abi::{decode_formal_abi, encode_formal_abi};
        use crate::codegen::gemm::epilogue::derive_gemm_plan_for_layout;
        use crate::codegen::gemm::gemv::{SplitKGemvSpec, emit_splitk_gemv_ptx};
        use crate::codegen::gemm::persistent::{Stage4GemmSpec, emit_stage4_gemm_ptx};
        use crate::codegen::gemm::plan::{
            GemmEpilogue, GemmKernelKind, GemmOutputDType, GemmPlanError,
            GemmPlanRequest, GemmScaleMode,
        };
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, read_f32s, run_ptx_grid_3d,
        };

        let base = base_stage4_req();
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. Packed FP4 KN (`scale_mode=None, b_kn=true`) rejected consistently on sm103a & sm120a.
        for sm in [TargetSm::Sm103a, TargetSm::Sm120a] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let req = GemmPlanRequest {
                dtype: MmaDType::NvFp4,
                output_dtype: GemmOutputDType::F32,
                scale_mode: GemmScaleMode::None,
                m: 128,
                n: 64,
                k: 80,
                uses_pdl: false,
                ..base
            };
            assert_eq!(
                derive_gemm_plan_for_layout(req, facts, (true, 1), GemmReads::NONE),
                Err(GemmPlanError::TileUnsupportedOnFamily)
            );
            assert!(
                emit_stage4_gemm_ptx(Stage4GemmSpec {
                    target_sm: sm,
                    req,
                    b_kn: true,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                })
                .is_err()
            );
        }

        // 2. Dense Split-K F32 (`128x128x16384` on sm103a) encodes `zeroed_ret_indices == [0]` on
        //    its FormalKernelAbi; non-Split-K BF16 output leaves `zeroed_ret_indices` empty.
        let sk_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            m: 128,
            n: 128,
            k: 16384,
            uses_pdl: false,
            ..base
        };
        let sk_k = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: sk_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert_eq!(sk_k.formal_abi.zeroed_ret_indices, vec![0]);
        let wire = encode_formal_abi(&sk_k.formal_abi).unwrap();
        assert_eq!(decode_formal_abi(&wire).unwrap().zeroed_ret_indices, vec![0]);

        let bf_k = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest { output_dtype: GemmOutputDType::Bf16, ..sk_req },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert!(bf_k.formal_abi.zeroed_ret_indices.is_empty());

        // 3. An N-minor B of `N=17` on sm103a, which TMA cannot load: it is staged, beside an A that TMA loads, with CLC
        //    and without.
        let kn17_clc = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            m: 128,
            n: 17,
            k: 1024,
            uses_clc: true,
            uses_pdl: false,
            ..base
        };
        for uses_clc in [true, false] {
            let req = GemmPlanRequest { uses_clc, ..kn17_clc };
            let (plan, swizzle) = derive_gemm_plan_for_layout(req, b300, (true, 1), GemmReads::NONE).unwrap();
            // TMA loads A, whose K is even, and not B.
            assert!(plan.uses_tma && !plan.b_uses_tma && swizzle.is_some());
            assert!(plan.uses_clc == uses_clc && plan.tmem_columns > 0);
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm103a,
                req,
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let emitted_plan = plan_stage4_gemm_with_facts(spec, b300).unwrap().launch_plan.unwrap();
            let kernel = emit_stage4_gemm_ptx(spec).unwrap();
            assert_eq!(kernel.formal_abi.tma_expectations.len(), 1);
            assert_eq!(kernel.smem_bytes, emitted_plan.smem_bytes);
        }
        //    Tensor cores do not read a TF32 B N-minor, whose rows are then of K. TMA loads neither it nor a gathered A, and
        //    two stages fit with the rows kept beside both.
        for (target_sm, n) in
            [(TargetSm::Sm90a, 128), (TargetSm::Sm90a, 129), (TargetSm::Sm100a, 128), (TargetSm::Sm100a, 129)]
        {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::Tf32,
                output_dtype: GemmOutputDType::F32,
                gather_mode: GemmGatherMode::GatheredRows,
                m: 128,
                n,
                k: 128,
                groups: 2,
                uses_pdl: false,
                ..base
            };
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let (plan, swizzle) = derive_gemm_plan_for_layout(req, facts, (true, 1), GemmReads::NONE).unwrap();
            assert!(!plan.uses_tma && !plan.b_uses_tma && swizzle.is_none() && plan.stages >= 2);
            emit_grouped_gmm_ptx(GroupedGemmSpec {
                target_sm,
                req,
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            })
            .unwrap();
        }

        // 4. Software (`sm_80`) vs hardware (`sm_100a`) E4M3FN & UE8M0 NaN decode parity in SplitKGemv.
        let (m_v, n_v, k_v) = (1usize, 16usize, 32usize);
        let x_ones = vec![1.0f32; m_v * k_v];
        let mut w_bytes = vec![0u8; n_v * k_v];
        let mut sf_bytes = vec![0x7Fu8; n_v]; // 2^0 = 1.0
        w_bytes[0] = 0x38;
        w_bytes[k_v] = 0x00;
        w_bytes[k_v + 1] = 0x80;
        w_bytes[2 * k_v] = 0x7E;
        w_bytes[3 * k_v] = 0x7F;
        w_bytes[4 * k_v] = 0xFF;
        w_bytes[5 * k_v] = 0x38;
        sf_bytes[5] = 0xFF;
        w_bytes[6 * k_v] = 0x38;
        sf_bytes[6] = 0x00;
        w_bytes[7 * k_v] = 0x38;
        sf_bytes[7] = 0xFE;

        for sm in [TargetSm::Sm80, TargetSm::Sm100a] {
            let k_gemv = emit_splitk_gemv_ptx(SplitKGemvSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::SplitKGemv,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::BlockScaledMxFp8,
                    m: m_v as u32,
                    n: n_v as u32,
                    k: k_v as u32,
                    persistent: false,
                    uses_pdl: false,
                    requested_splits: 1,
                    ..base
                },
                round_pre_act: false,
            })
            .unwrap();
            if sm == TargetSm::Sm80 {
                assert!(!k_gemv.ptx_text.contains("cvt.rn.f16x2.e4m3x2"));
            } else {
                assert!(k_gemv.ptx_text.contains("cvt.rn.f16x2.e4m3x2"));
            }
            let res = run_ptx_grid_3d(
                &k_gemv.ptx_text,
                [1, 1, 1],
                k_gemv.threads_per_block,
                0,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_wsf", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m_src", ParamVal::U32(1)),
                    ("p_m_out", ParamVal::U32(1)),
                    ("p_n", ParamVal::U32(n_v as u32)),
                    ("p_k", ParamVal::U32(k_v as u32)),
                    ("p_groups", ParamVal::U32(1)),
                ],
                vec![
                    bf16_bytes(&x_ones),
                    w_bytes.clone(),
                    sf_bytes.clone(),
                    vec![0u8; n_v * 4],
                ],
            );
            let got = read_f32s(&res.buffers[3]);
            assert_eq!(got[0], 1.0, "{sm:?} E4M3 0x38");
            assert_eq!(got[1], 0.0, "{sm:?} E4M3 +/-0");
            assert_eq!(got[2], 448.0, "{sm:?} E4M3 0x7E");
            assert!(got[3].is_nan(), "{sm:?} E4M3 0x7F must decode to NaN, got {}", got[3]);
            assert!(got[4].is_nan(), "{sm:?} E4M3 0xFF must decode to NaN, got {}", got[4]);
            assert!(got[5].is_nan(), "{sm:?} UE8M0 0xFF must decode to NaN, got {}", got[5]);
            assert_eq!(got[6], f32::from_bits(0x0040_0000), "{sm:?} UE8M0 0x00");
            assert_eq!(got[7], f32::from_bits(0x7F00_0000), "{sm:?} UE8M0 0xFE");
        }

        // 5. BF16 SwiGLU `round_pre_act=true` rounds BOTH `(gate, up)` AND `silu(gate)` to BF16
        //    before multiplying by `up` (gate=0.5, up=1.5 -> 0.46484375 vs unrounded 0.466796875)
        //    on both `splits=1` (`splitk_gemv`) and `splits=2` (`splitk_gemv_merge`).
        let mut x_sw = vec![0.0f32; 32];
        x_sw[0] = 1.0;
        let mut w_sw = vec![0.0f32; 32 * 32];
        w_sw[0] = 0.5;
        w_sw[16 * 32] = 1.5;
        let sw_req = GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::SwigluPacked,
            scale_mode: GemmScaleMode::None,
            m: 1,
            n: 32,
            k: 32,
            persistent: false,
            uses_pdl: false,
            accurate: true,
            ..base
        };
        let k_sw1 = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest { requested_splits: 1, ..sw_req },
            round_pre_act: true,
        })
        .unwrap();
        let res_sw1 = run_ptx_grid_3d(
            &k_sw1.ptx_text,
            [1, 1, 1],
            k_sw1.threads_per_block,
            0,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m_src", ParamVal::U32(1)),
                ("p_m_out", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(32)),
                ("p_k", ParamVal::U32(32)),
                ("p_groups", ParamVal::U32(1)),
            ],
            vec![bf16_bytes(&x_sw), bf16_bytes(&w_sw), vec![0u8; 16 * 2]],
        );
        let got_sw1 = crate::codegen::machine::launch::read_bf16s(&res_sw1.buffers[2]);
        assert_eq!(got_sw1[0], 0.46484375f32, "splitk_gemv splits=1 post-act BF16 round");

        let k_sw_mg = crate::codegen::gemm::gemv::emit_splitk_gemv_merge_ptx(SplitKGemvSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest { kind: GemmKernelKind::SplitKGemvMerge, requested_splits: 2, ..sw_req },
            round_pre_act: true,
        })
        .unwrap();
        let mut parts = vec![0.0f32; 2 * 2 * 16];
        parts[0] = 0.25;
        parts[16] = 0.75;
        parts[32] = 0.25;
        parts[48] = 0.75;
        let res_mg = crate::codegen::machine::launch::run_ptx_grid(
            &k_sw_mg.ptx_text,
            [1, 1],
            k_sw_mg.threads_per_block,
            0,
            &[
                ("p_partials", ParamVal::Buf(0)),
                ("p_out", ParamVal::Buf(1)),
                ("p_m", ParamVal::U32(1)),
                ("p_out_n", ParamVal::U32(16)),
            ],
            vec![
                crate::codegen::machine::launch::f32_bytes(&parts),
                vec![0u8; 16 * 2],
            ],
        );
        let got_mg = crate::codegen::machine::launch::read_bf16s(&res_mg.buffers[1]);
        assert_eq!(got_mg[0], 0.46484375f32, "splitk_gemv_merge post-act BF16 round");
    }

    #[test]
    fn a_kernel_gradients_element_program_stores_each_groups_sums_narrow_behavioral_ptx_eval() {
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16,
            read_bf16s, run_ptx_grid, s32_bytes,
        };

        // Each group's `dW[g] = dYᵀ X` over its rows, times its group's scale plus its group's bias of each
        // column, stored in bf16: the program at each element of `[G, N, K]` reading its group, the middle
        // group's rows none (its sums zero, the program still its own), on Ada's mma.sync, Hopper's wgmma and
        // Blackwell's tcgen05 kernel gradients.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let scale = b.side(Dtype::F32, Index { group: true, ..Index::SCALAR }).unwrap();
        let bias = b.side(Dtype::F32, Index { group: true, ..Index::COL }).unwrap();
        let scaled = b.binary(Binary::Mul, acc, scale).unwrap();
        let out = b.binary(Binary::Add, scaled, bias).unwrap();
        b.output(out, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();

        let base = base_stage4_req();
        let (m_tok, n, k, groups) = (40usize, 32usize, 64usize, 3usize);
        let offsets = [0i32, 24, 24, 40];
        let dy: Vec<f32> = (0..m_tok * n).map(|i| bf16_to_f32(f32_to_bf16(((i * 3 + 1) % 7) as f32 - 3.0))).collect();
        let x: Vec<f32> = (0..m_tok * k).map(|i| bf16_to_f32(f32_to_bf16(((i * 5 + 2) % 9) as f32 - 4.0))).collect();
        let scales = [0.5f32, 2.0, 0.25];
        let bias: Vec<f32> = (0..groups * k).map(|i| (i % 13) as f32 * 0.5 - 3.0).collect();
        let want: Vec<f32> = (0..groups * n * k)
            .map(|at| {
                let (g, row, col) = (at / (n * k), (at / k) % n, at % k);
                let rows = offsets[g] as usize..offsets[g + 1] as usize;
                let sum: f32 = rows.map(|t| dy[t * n + row] * x[t * k + col]).sum();
                bf16_to_f32(f32_to_bf16(sum * scales[g] + bias[g * k + col]))
            })
            .collect();
        for target_sm in [TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let kernel = emit_grouped_tgmm_ptx_called(
                GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedTgmm,
                        output_dtype: GemmOutputDType::Bf16,
                        epilogue: GemmEpilogue::Plain,
                        m: m_tok as u32,
                        n: n as u32,
                        k: k as u32,
                        groups: groups as u32,
                        accumulate: false,
                        uses_pdl: false,
                        accurate: true,
                        ..base
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                Hooks { epilogue: Some(&program), ..Hooks::default() },
            )
            .unwrap();
            assert!(kernel.formal_abi.zeroed_ret_indices.is_empty(), "{target_sm:?}: a program reads whole sums");
            let grid_x = match kernel.formal_abi.grid_rules[0] {
                crate::codegen::abi::GridDimRule::Fixed(count) => count,
                _ => 1,
            };
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &[
                    &tgmm_operands(&kernel, [m_tok, m_tok], [n, k], 2)[..],
                    &[("p_offsets", ParamVal::Buf(2)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                    ("p_hook_s0", ParamVal::Buf(4)),
                    ("p_hook_s1", ParamVal::Buf(5))][..],
                ]
                .concat(),
                vec![
                    bf16_bytes(&dy),
                    bf16_bytes(&x),
                    s32_bytes(&offsets),
                    vec![0xFFu8; 2 * groups * n * k],
                    f32_bytes(&scales),
                    f32_bytes(&bias),
                ],
            );
            assert_eq!(read_bf16s(&res.buffers[3]), want, "{target_sm:?}");
        }
    }

    #[test]
    fn a_kernel_gradient_reads_its_tokens_through_a_table_and_a_program_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::gemm::hooked::{Read, Stored};
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
        };

        // Row 20075: each group's `dW[g] = A^T X` over its rows, A's rows its tokens' (`dY`'s rows a table names,
        // `GatheredRows`; X's too, `GatheredBoth`), each element of A made by its program where it has one (its own
        // row's scale times it plus its column's shift, rounded to bf16) as its threads stage it: a table's
        // negative entry reads no row, the middle group none, on Ada's mma.sync, Hopper's wgmma and Blackwell's
        // tcgen05 kernel gradients.
        let mut b = Builder::new(1);
        let lane = b.lane(0).unwrap();
        let scale = b.side(Dtype::F32, Index::ROW).unwrap();
        let shift = b.side(Dtype::F32, Index::COL).unwrap();
        let scaled = b.binary(Binary::Mul, lane, scale).unwrap();
        let made = b.binary(Binary::Add, scaled, shift).unwrap();
        b.output(made, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();

        let base = base_stage4_req();
        let (m_tok, n, k, groups) = (40usize, 32usize, 64usize, 3usize);
        let (m_a, m_src) = (50usize, 45usize);
        let offsets = [0i32, 24, 24, 40];
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count).map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 9) as f32 - 4.0) * 0.25))).collect()
        };
        let table = |rows: usize, step: usize, masked: usize| -> Vec<i32> {
            (0..m_tok).map(|t| if t == masked { -1 } else { ((t * step + 3) % rows) as i32 }).collect()
        };
        let scales: Vec<f32> = (0..m_a).map(|i| 0.5 + (i % 4) as f32 * 0.25).collect();
        let shifts: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.5 - 1.0).collect();
        for (gather_mode, read) in [
            (GemmGatherMode::GatheredRows, false),
            (GemmGatherMode::GatheredBoth, true),
            (GemmGatherMode::None, true),
        ] {
            let [gather_a, gather_b] = plan::tgmm_gathers(gather_mode);
            let a_rows = if gather_a { m_a } else { m_tok };
            let x_rows = if gather_b { m_src } else { m_tok };
            let (dy, x) = (draw(a_rows * n, 1), draw(x_rows * k, 2));
            let (table_a, table_x) = (table(m_a, 7, 5), table(m_src, 11, 17));
            let a_row = |t: usize| if gather_a { usize::try_from(table_a[t]).ok() } else { Some(t) };
            let x_row = |t: usize| if gather_b { usize::try_from(table_x[t]).ok() } else { Some(t) };
            let element = |row: usize, col: usize| {
                let v = dy[row * n + col];
                if read { bf16_to_f32(f32_to_bf16(v * scales[row] + shifts[col])) } else { v }
            };
            let want: Vec<f32> = (0..groups * n * k)
                .map(|at| {
                    let (g, row, col) = (at / (n * k), (at / k) % n, at % k);
                    (offsets[g] as usize..offsets[g + 1] as usize)
                        .filter_map(|t| Some(element(a_row(t)?, row) * x[x_row(t)? * k + col]))
                        .sum()
                })
                .collect();
            for target_sm in [TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a] {
                let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
                facts.multiprocessors = 2;
                let reads = Read { stored: Stored::Elements(MmaDType::Bf16), program: &program };
                let kernel = emit_grouped_tgmm_ptx_called(
                    GroupedGemmSpec {
                        target_sm,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::GroupedTgmm,
                            output_dtype: GemmOutputDType::F32,
                            gather_mode,
                            m: m_tok as u32,
                            n: n as u32,
                            k: k as u32,
                            groups: groups as u32,
                            uses_pdl: false,
                            accurate: true,
                            ..base
                        },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    facts,
                    Hooks { a: read.then_some(reads), ..Hooks::default() },
                )
                .unwrap();
                // Each operand uses TMA independently on Hopper and Blackwell when unhooked: on Hopper when
                // ungathered, and on Blackwell also when gathered via hardware `tile::gather4`.
                let bw_g4 = matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a);
                let tma_loads = usize::from(target_sm != TargetSm::Sm89)
                    * (usize::from((!gather_a || bw_g4) && !read) + usize::from(!gather_b || bw_g4));
                assert_eq!(kernel.formal_abi.tma_expectations.len(), tma_loads, "{target_sm:?} {gather_mode:?}");
                let GridDimRule::Fixed(grid_x) = kernel.formal_abi.grid_rules[0] else { panic!("a fixed grid") };
                let mut params = tgmm_operands(&kernel, [a_rows, x_rows], [n, k], 2);
                params.extend([
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(x_rows as u32)),
                ]);
                if gather_a {
                    params.extend([("p_gather_a", ParamVal::Buf(4)), ("p_m_a", ParamVal::U32(m_a as u32))]);
                }
                if gather_b {
                    params.push(("p_gather", ParamVal::Buf(5)));
                }
                if read {
                    params.extend([("p_hook_a0", ParamVal::Buf(6)), ("p_hook_a1", ParamVal::Buf(7))]);
                }
                let res = run_ptx_grid(
                    &kernel.ptx_text,
                    [grid_x, 1],
                    kernel.threads_per_block,
                    kernel.smem_bytes,
                    &params,
                    vec![
                        bf16_bytes(&dy),
                        bf16_bytes(&x),
                        s32_bytes(&offsets),
                        f32_bytes(&vec![0.0f32; groups * n * k]),
                        s32_bytes(&table_a),
                        s32_bytes(&table_x),
                        f32_bytes(&scales),
                        f32_bytes(&shifts),
                    ],
                );
                let got = read_f32s(&res.buffers[3]);
                for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "{target_sm:?} {gather_mode:?} read={read} at {at}: got {got}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_grouped_gemms_element_program_runs_at_a_zero_sum_on_rows_past_its_groups_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index, Unary};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };

        // silu(acc + bias[g, col]) and the biased sum (bf16, a further output) over groups covering rows 2..20 of
        // 24: the rows before them the program at a zero sum with the first group's bias, those past them with
        // the last's, as the product's rows then the program over them read it, on Ada's mma.sync stages,
        // Hopper's consumer and Blackwell's tcgen05 ring.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(Dtype::F32, Index { group: true, ..Index::COL }).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let act = b.unary(Unary::Silu, sum).unwrap();
        b.output(act, Dtype::F32).unwrap();
        b.output(sum, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();

        let base = base_stage4_req();
        let (m_out, n, k, groups) = (24u32, 16u32, 64u32, 2u32);
        let bounds = [2usize, 10, 20];
        let a: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let w: Vec<f32> = (0..(groups * n * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let bias: Vec<f32> = (0..(groups * n) as usize).map(|i| (i as f32) * 0.125 - 1.0).collect();
        for target_sm in [TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let kernel = emit_grouped_gmm_ptx_called(
                GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        m: m_out,
                        n,
                        k,
                        groups,
                        uses_pdl: false,
                        accurate: true,
                        ..base
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                GroupedCall { hooks: Hooks { epilogue: Some(&program), ..Hooks::default() }, ..GroupedCall::default() },
            )
            .unwrap();
            let grid_x = match kernel.formal_abi.grid_rules[0] {
                GridDimRule::Fixed(count) => count,
                _ => 1,
            };
            let offsets: Vec<u8> = bounds.iter().flat_map(|v| (*v as u32).to_le_bytes()).collect();
            let mut params = vec![
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
                ("p_hook_s0", ParamVal::Buf(4)),
                ("p_hook_o1", ParamVal::Buf(5)),
            ];
            // A TMA load's map by its rank: A's rows `[M, K]`, the matrices `[G, N, K]`.
            for expected in &kernel.formal_abi.tma_expectations {
                let (cols, rows) = (expected.box_dim[0], expected.box_dim[1]);
                params.push(if expected.rank == 2 {
                    ("tmap_a", ParamVal::Tma2d { buf: 0, rows: m_out, cols: k, box_rows: rows, box_cols: cols, elem_bytes: 2 })
                } else {
                    ("tmap_w", ParamVal::Tma3d { buf: 1, batches: groups, rows: n, cols: k, box_rows: rows, box_cols: cols, elem_bytes: 2 })
                });
            }
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![
                    bf16_bytes(&a),
                    bf16_bytes(&w),
                    offsets,
                    f32_bytes(&vec![999.0; (m_out * n) as usize]),
                    f32_bytes(&bias),
                    vec![0xFFu8; (2 * m_out * n) as usize],
                ],
            );
            let (out, sums) = (read_f32s(&res.buffers[3]), read_bf16s(&res.buffers[5]));
            for r in 0..m_out as usize {
                let routed = (bounds[0]..bounds[2]).contains(&r);
                let g = usize::from(r >= bounds[1]);
                for c in 0..n as usize {
                    let acc: f64 = if routed {
                        (0..k as usize)
                            .map(|kk| f64::from(a[r * k as usize + kk]) * f64::from(w[(g * n as usize + c) * k as usize + kk]))
                            .sum()
                    } else {
                        0.0
                    };
                    let sum = acc + f64::from(bias[g * n as usize + c]);
                    let want = sum / (1.0 + (-sum).exp());
                    let got = f64::from(out[r * n as usize + c]);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{target_sm:?} ({r}, {c}): {got} != {want}");
                    let kept = f64::from(sums[r * n as usize + c]);
                    assert!((kept - sum).abs() <= 1e-2 * sum.abs().max(1.0), "{target_sm:?} ({r}, {c}) sum: {kept} != {sum}");
                }
            }
        }
    }

    #[test]
    fn an_epilogues_row_sums_over_runs_of_its_columns_store_each_runs_sum_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
        };

        // The biased sum as the output, its squares summed over runs of 8 columns and itself over runs of 16 as
        // two row statistics (`[ceil(n / span), rows]`, FP32), on Blackwell's tcgen05 grouped GEMM: its groups
        // cover rows 2..20 of 24, the rows past them (the program at a zero sum) walking whole runs too; 24
        // columns, so the last run of 16 holds 8. A dense product's squares over runs of 32 of 112 columns, two
        // tiles of 64 whose second holds 48, likewise; Hopper's and Ada's kernels, whose fragments hold a row's
        // columns across threads, refuse such a program.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(Dtype::F32, Index { group: true, ..Index::COL }).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let square = b.binary(Binary::Mul, sum, sum).unwrap();
        b.output(sum, Dtype::F32).unwrap();
        b.output_summed(square, 8).unwrap();
        b.output_summed(sum, 16).unwrap();
        let program = b.finish().unwrap();

        let base = base_stage4_req();
        let (m_out, n, k, groups) = (24usize, 24usize, 64usize, 2usize);
        let bounds = [2usize, 10, 20];
        let a: Vec<f32> =
            (0..m_out * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25))).collect();
        let w: Vec<f32> =
            (0..groups * n * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.25))).collect();
        let bias: Vec<f32> = (0..groups * n).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        facts.multiprocessors = 2;
        let spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm100a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                m: m_out as u32,
                n: n as u32,
                k: k as u32,
                groups: groups as u32,
                uses_pdl: false,
                accurate: true,
                requested_tile_n: 32,
                ..base
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let call = GroupedCall { hooks: Hooks { epilogue: Some(&program), ..Hooks::default() }, ..GroupedCall::default() };
        let kernel = emit_grouped_gmm_ptx_called(spec, facts, call).unwrap();
        let grid_x = match kernel.formal_abi.grid_rules[0] {
            GridDimRule::Fixed(count) => count,
            _ => 1,
        };
        let offsets: Vec<u8> = bounds.iter().flat_map(|v| (*v as u32).to_le_bytes()).collect();
        let mut params = vec![
            ("p_a", ParamVal::Buf(0)),
            ("p_w", ParamVal::Buf(1)),
            ("p_offsets", ParamVal::Buf(2)),
            ("p_out", ParamVal::Buf(3)),
            ("p_groups", ParamVal::U32(groups as u32)),
            ("p_n", ParamVal::U32(n as u32)),
            ("p_k", ParamVal::U32(k as u32)),
            ("p_m_src", ParamVal::U32(m_out as u32)),
            ("p_m_out", ParamVal::U32(m_out as u32)),
            ("p_hook_s0", ParamVal::Buf(4)),
            ("p_hook_o1", ParamVal::Buf(5)),
            ("p_hook_o2", ParamVal::Buf(6)),
        ];
        for expected in &kernel.formal_abi.tma_expectations {
            let (cols, rows) = (expected.box_dim[0], expected.box_dim[1]);
            params.push(if expected.rank == 2 {
                ("tmap_a", ParamVal::Tma2d { buf: 0, rows: m_out as u32, cols: k as u32, box_rows: rows, box_cols: cols, elem_bytes: 2 })
            } else {
                let (batches, rows_w) = (groups as u32, n as u32);
                ("tmap_w", ParamVal::Tma3d { buf: 1, batches, rows: rows_w, cols: k as u32, box_rows: rows, box_cols: cols, elem_bytes: 2 })
            });
        }
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [grid_x, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &params,
            vec![
                bf16_bytes(&a),
                bf16_bytes(&w),
                offsets,
                f32_bytes(&vec![999.0; m_out * n]),
                f32_bytes(&bias),
                f32_bytes(&vec![999.0; n.div_ceil(8) * m_out]),
                f32_bytes(&vec![999.0; n.div_ceil(16) * m_out]),
            ],
        );
        let (out, squares, sums) = (read_f32s(&res.buffers[3]), read_f32s(&res.buffers[5]), read_f32s(&res.buffers[6]));
        let near = |got: f32, want: f64, what: &str| {
            assert!((f64::from(got) - want).abs() <= 1e-3 * want.abs().max(1.0), "{what}: {got} != {want}");
        };
        for r in 0..m_out {
            let routed = (bounds[0]..bounds[2]).contains(&r);
            let g = usize::from(r >= bounds[1]);
            let row: Vec<f64> = (0..n)
                .map(|c| {
                    let acc: f64 = if routed {
                        (0..k).map(|kk| f64::from(a[r * k + kk]) * f64::from(w[(g * n + c) * k + kk])).sum()
                    } else {
                        0.0
                    };
                    acc + f64::from(bias[g * n + c])
                })
                .collect();
            for (c, value) in row.iter().enumerate() {
                near(out[r * n + c], *value, &format!("grouped ({r}, {c})"));
            }
            for (run, columns) in row.chunks(8).enumerate() {
                near(squares[run * m_out + r], columns.iter().map(|v| v * v).sum(), &format!("grouped squares ({run}, {r})"));
            }
            for (run, columns) in row.chunks(16).enumerate() {
                near(sums[run * m_out + r], columns.iter().sum(), &format!("grouped sums ({run}, {r})"));
            }
        }

        // The dense product: its sums and their squares over runs of 32.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let square = b.binary(Binary::Mul, acc, acc).unwrap();
        b.output(acc, Dtype::F32).unwrap();
        b.output_summed(square, 32).unwrap();
        let dense_program = b.finish().unwrap();
        let (m, n, kk) = (128usize, 112usize, 64usize);
        let req = GemmPlanRequest {
            m: m as u32,
            n: n as u32,
            k: kk as u32,
            output_dtype: GemmOutputDType::F32,
            persistent: true,
            uses_pdl: false,
            accurate: true,
            requested_tile_m: 128,
            requested_tile_n: 64,
            requested_tile_k: 64,
            requested_stages: 2,
            ..base_stage4_req()
        };
        let dense_spec = |target_sm| Stage4GemmSpec {
            target_sm,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let dense_hooks = Hooks { epilogue: Some(&dense_program), ..Hooks::default() };
        for target_sm in [TargetSm::Sm90a, TargetSm::Sm89] {
            let planned = plan_stage4_gemm_hooked(dense_spec(target_sm), NvidiaTargetFacts::for_sm(target_sm).unwrap(), dense_hooks);
            assert!(matches!(planned, Err(EmitError::Plan(GemmPlanError::ProgramUnfit))), "{target_sm:?}");
        }
        let mut facts_1sm = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        facts_1sm.multiprocessors = 1;
        let plan = derive_gemm_plan(req, facts_1sm).unwrap();
        let kernel = emit_stage4_gemm_ptx_hooked(dense_spec(TargetSm::Sm100a), facts_1sm, dense_hooks).unwrap();
        let a: Vec<f32> = (0..m * kk).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625))).collect();
        let b: Vec<f32> = (0..n * kk).map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 5) % 15) as f32 - 7.0) * 0.0625))).collect();
        let (box_m, box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [1, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("tmap_a", ParamVal::Tma2d { buf: 0, rows: m as u32, cols: kk as u32, box_rows: box_m, box_cols: plan.tile_k, elem_bytes: 2 }),
                ("tmap_b", ParamVal::Tma2d { buf: 1, rows: n as u32, cols: kk as u32, box_rows: box_n, box_cols: plan.tile_k, elem_bytes: 2 }),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(kk as u32)),
                ("p_hook_o1", ParamVal::Buf(3)),
            ],
            vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4], f32_bytes(&vec![999.0; n.div_ceil(32) * m])],
        );
        let (out, squares) = (read_f32s(&res.buffers[2]), read_f32s(&res.buffers[3]));
        for r in 0..m {
            let row: Vec<f64> = (0..n).map(|c| (0..kk).map(|p| f64::from(a[r * kk + p]) * f64::from(b[c * kk + p])).sum()).collect();
            for (c, value) in row.iter().enumerate() {
                near(out[r * n + c], *value, &format!("dense ({r}, {c})"));
            }
            for (run, columns) in row.chunks(32).enumerate() {
                near(squares[run * m + r], columns.iter().map(|v| v * v).sum(), &format!("dense squares ({run}, {r})"));
            }
        }
        // Unpinned auto-staged Blackwell dense inline-store epilogue exercises ranking + cache
        // separation (`DrainMode.inline_stores`), trims double-buffered TMA SMEM to a single-buffered
        // warp-local box before admission, binds `FormalParamRole::DeviceRet(0)`, and certifies cleanly.
        let unpinned_req = GemmPlanRequest {
            n: 128,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            ..req
        };
        let unpinned_spec = Stage4GemmSpec { req: unpinned_req, ..dense_spec(TargetSm::Sm100a) };
        let unpinned_planned = plan_stage4_gemm_hooked(unpinned_spec, facts_1sm, dense_hooks).unwrap();
        let unpinned_lp = unpinned_planned.launch_plan.unwrap();
        assert!(unpinned_lp.tile_n >= 64, "unpinned N=128 should select a multi-chunk tile");
        let unpinned_base = unpinned_lp.stage_stride_bytes * unpinned_lp.stages
            + plan::gemm_stage_trailer_bytes(unpinned_lp.stages);
        let (_, _, single_ep) = plan::blackwell_epilogue_smem_box(
            unpinned_req,
            unpinned_lp.exec_family(),
            unpinned_lp.tile_m,
            unpinned_lp.tile_n,
            if unpinned_lp.uses_cta_group_2 { 2 } else { 1 },
            unpinned_lp.splits,
            unpinned_lp.smem_bytes.saturating_sub(unpinned_base),
            false,
        );
        assert_eq!(unpinned_lp.smem_bytes, unpinned_base + single_ep);
        let unpinned_kern = emit_stage4_gemm_ptx_hooked(unpinned_spec, facts_1sm, dense_hooks).unwrap();
        assert!(
            unpinned_kern.formal_abi.param_roles.contains(&crate::codegen::abi::FormalParamRole::DeviceRet(0))
                && !unpinned_kern.formal_abi.param_roles.contains(&crate::codegen::abi::FormalParamRole::TmaOutput(0))
        );

        // Legal single-chunk Blackwell inline-store epilogue (`128x32x128 st2`, F32, `sum span=32`):
        // TMEM releases before any hook store (`n_chunks == 1`), so 2D `TmaOutput(0)` stays enabled.
        let one_req = GemmPlanRequest {
            m: 128,
            n: 32,
            k: 256,
            requested_tile_m: 128,
            requested_tile_n: 32,
            requested_tile_k: 128,
            requested_stages: 2,
            ..req
        };
        let one_spec = Stage4GemmSpec { req: one_req, ..dense_spec(TargetSm::Sm100a) };
        let one_kern = emit_stage4_gemm_ptx_hooked(one_spec, facts_1sm, dense_hooks).unwrap();
        assert!(
            one_kern.formal_abi.param_roles.contains(&crate::codegen::abi::FormalParamRole::TmaOutput(0))
                && !one_kern.formal_abi.param_roles.contains(&crate::codegen::abi::FormalParamRole::DeviceRet(0))
        );
        let oa: Vec<f32> = (0..128 * 256).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625))).collect();
        let ob: Vec<f32> = (0..32 * 256).map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 5) % 15) as f32 - 7.0) * 0.0625))).collect();
        let ores = run_ptx_grid(
            &one_kern.ptx_text,
            [1, 1],
            one_kern.threads_per_block,
            one_kern.smem_bytes,
            &[
                ("tmap_a", tma_in_bound(&one_kern, 0, 0, 128, 256, 2)),
                ("tmap_b", tma_in_bound(&one_kern, 1, 1, 32, 256, 2)),
                out_bound(&one_kern, 2, 128, 32, 4),
                ("p_m", ParamVal::U32(128)),
                ("p_n", ParamVal::U32(32)),
                ("p_k", ParamVal::U32(256)),
                ("p_hook_o1", ParamVal::Buf(3)),
            ],
            vec![bf16_bytes(&oa), bf16_bytes(&ob), vec![0u8; 128 * 32 * 4], f32_bytes(&vec![999.0; 128])],
        );
        let (o_out, o_sq) = (read_f32s(&ores.buffers[2]), read_f32s(&ores.buffers[3]));
        for r in 0..128 {
            let row: Vec<f64> = (0..32)
                .map(|c| (0..256).map(|p| f64::from(oa[r * 256 + p]) * f64::from(ob[c * 256 + p])).sum())
                .collect();
            for (c, value) in row.iter().enumerate() {
                near(o_out[r * 32 + c], *value, &format!("dense 1-chunk tma ({r}, {c})"));
            }
            near(o_sq[r], row.iter().map(|v| v * v).sum(), &format!("dense 1-chunk tma sq ({r})"));
        }

        // Forced Blackwell Layout B (`tile_m=128, tile_n=128, cta_group::2`) splits columns across
        // warp halves (64 cols/thread plain, 32 cols/thread gated). `sums_on` must refuse spans
        // wider than actual per-thread width (`ProgramUnfit`) and accept exact divisors numerically.
        let build_sum_prog = |span: u16, lanes: u8| {
            let mut sb = Builder::new(lanes);
            let y = if lanes == 2 {
                let g = sb.lane(0).unwrap();
                let u = sb.lane(1).unwrap();
                sb.binary(Binary::Mul, g, u).unwrap()
            } else {
                sb.lane(0).unwrap()
            };
            let sq = sb.binary(Binary::Mul, y, y).unwrap();
            sb.output(y, Dtype::F32).unwrap();
            sb.output_summed(sq, span).unwrap();
            sb.finish().unwrap()
        };
        let sm100_2 = NvidiaTargetFacts { multiprocessors: 2, ..NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap() };
        let lb_gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            m: 256,
            n: 128,
            k: 1024,
            groups: 2,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 128,
            requested_stages: 4,
            ..base
        };
        let prog_128 = build_sum_prog(128, 1);
        let prog_64 = build_sum_prog(64, 1);
        assert!(matches!(
            plan_grouped_gmm_called(
                test_grouped_spec(TargetSm::Sm100a, lb_gmm_req),
                sm100_2,
                GroupedCall { hooks: Hooks { epilogue: Some(&prog_128), ..Hooks::default() }, ..GroupedCall::default() },
            ),
            Err(EmitError::Plan(GemmPlanError::ProgramUnfit))
        ));
        let lb_call_64 = GroupedCall { hooks: Hooks { epilogue: Some(&prog_64), ..Hooks::default() }, ..GroupedCall::default() };
        let lb_plan = plan_grouped_gmm_called(test_grouped_spec(TargetSm::Sm100a, lb_gmm_req), sm100_2, lb_call_64)
            .unwrap()
            .launch_plan
            .unwrap();
        assert!(lb_plan.uses_cta_group_2 && lb_plan.tile_m == 128 && lb_plan.tile_n == 128);
        let lb_kern = emit_grouped_gmm_ptx_called(test_grouped_spec(TargetSm::Sm100a, lb_gmm_req), sm100_2, lb_call_64).unwrap();
        let (lm, ln, lk, lg) = (256usize, 128usize, 1024usize, 2usize);
        let la: Vec<f32> = (0..lm * lk).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.0625))).collect();
        let lw: Vec<f32> = (0..lg * ln * lk).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.0625))).collect();
        let loff: Vec<u8> = [0u32, 128, 256].into_iter().flat_map(u32::to_le_bytes).collect();
        let lbox = &lb_kern.formal_abi.tma_expectations;
        let lres = run_ptx_grid(
            &lb_kern.ptx_text,
            [lb_plan.active_ctas, 1],
            lb_kern.threads_per_block,
            lb_kern.smem_bytes,
            &[
                ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: lm as u32, cols: lk as u32, box_rows: lbox[0].box_dim[1], box_cols: lbox[0].box_dim[0], elem_bytes: 2 }), lbox[0].swizzle)),
                ("tmap_w", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: lg as u32, rows: ln as u32, cols: lk as u32, box_rows: lbox[1].box_dim[1], box_cols: lbox[1].box_dim[0], elem_bytes: 2 }), lbox[1].swizzle)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(lg as u32)),
                ("p_n", ParamVal::U32(ln as u32)),
                ("p_k", ParamVal::U32(lk as u32)),
                ("p_m_src", ParamVal::U32(lm as u32)),
                ("p_m_out", ParamVal::U32(lm as u32)),
                ("p_hook_o1", ParamVal::Buf(4)),
            ],
            vec![bf16_bytes(&la), bf16_bytes(&lw), loff, vec![0u8; lm * ln * 4], f32_bytes(&vec![999.0; 2 * lm])],
        );
        let (lout, lsq) = (read_f32s(&lres.buffers[3]), read_f32s(&lres.buffers[4]));
        for r in [0usize, 17, 127, 128, 191, 255] {
            let g = usize::from(r >= 128);
            let row: Vec<f64> = (0..ln)
                .map(|c| (0..lk).map(|p| f64::from(la[r * lk + p]) * f64::from(lw[(g * ln + c) * lk + p])).sum())
                .collect();
            for (run, cols) in row.chunks(64).enumerate() {
                near(lout[r * ln + run * 64], cols[0], &format!("layout_b gmm ({r},{run})"));
                near(lsq[run * lm + r], cols.iter().map(|v| v * v).sum(), &format!("layout_b gmm sq ({run},{r})"));
            }
        }
        // Gated Layout B (`SwigluPacked`, `tile_n=128` -> `out_tile_n=64` -> 32 cols/thread).
        let lb_gated_req = GemmPlanRequest { epilogue: GemmEpilogue::SwigluPacked, ..lb_gmm_req };
        let gprog_64 = build_sum_prog(64, 2);
        let gprog_32 = build_sum_prog(32, 2);
        assert!(matches!(
            plan_grouped_gmm_called(
                test_grouped_spec(TargetSm::Sm100a, lb_gated_req),
                sm100_2,
                GroupedCall { hooks: Hooks { epilogue: Some(&gprog_64), ..Hooks::default() }, ..GroupedCall::default() },
            ),
            Err(EmitError::Plan(GemmPlanError::ProgramUnfit))
        ));
        assert!(plan_grouped_gmm_called(
            test_grouped_spec(TargetSm::Sm100a, lb_gated_req),
            sm100_2,
            GroupedCall { hooks: Hooks { epilogue: Some(&gprog_32), ..Hooks::default() }, ..GroupedCall::default() },
        ).is_ok());
    }

    #[test]
    fn a_grouped_gemm_runs_its_element_program_at_every_element_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index, Unary};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };

        // silu(acc + bias[g, col]) as the output, the biased sum rounded to bf16 a further output.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(Dtype::F32, Index { group: true, ..Index::COL }).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let act = b.unary(Unary::Silu, sum).unwrap();
        b.output(act, Dtype::F32).unwrap();
        b.output(sum, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();

        let base = base_stage4_req();
        let mut sm80_2cta = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        sm80_2cta.multiprocessors = 2;
        let (m_out, n, k, groups) = (24u32, 16u32, 32u32, 2u32);
        let kernel = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm80,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    m: m_out,
                    n,
                    k,
                    groups,
                    uses_pdl: false,
                    accurate: true,
                    ..base
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm80_2cta,
            GroupedCall { hooks: Hooks { epilogue: Some(&program), ..Hooks::default() }, ..GroupedCall::default() },
        )
        .unwrap();
        let grid_x = match kernel.formal_abi.grid_rules[0] {
            GridDimRule::Fixed(count) => count,
            _ => 1,
        };
        let a: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let w: Vec<f32> = (0..(groups * n * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let bias: Vec<f32> = (0..(groups * n) as usize).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [grid_x, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
                ("p_hook_s0", ParamVal::Buf(4)),
                ("p_hook_o1", ParamVal::Buf(5)),
            ],
            vec![
                bf16_bytes(&a),
                bf16_bytes(&w),
                offsets,
                f32_bytes(&vec![999.0; (m_out * n) as usize]),
                f32_bytes(&bias),
                vec![0u8; (2 * m_out * n) as usize],
            ],
        );
        let (out, sums) = (read_f32s(&res.buffers[3]), read_bf16s(&res.buffers[5]));
        for r in 0..m_out as usize {
            let g = usize::from(r >= 10);
            for c in 0..n as usize {
                let mut acc = 0.0f64;
                for kk in 0..k as usize {
                    acc += f64::from(a[r * k as usize + kk]) * f64::from(w[(g * n as usize + c) * k as usize + kk]);
                }
                let sum = acc + f64::from(bias[g * n as usize + c]);
                let want = sum / (1.0 + (-sum).exp());
                let got = f64::from(out[r * n as usize + c]);
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "({r}, {c}): {got} != {want}");
                let kept = f64::from(sums[r * n as usize + c]);
                assert!((kept - sum).abs() <= 1e-2 * sum.abs().max(1.0), "({r}, {c}) sum: {kept} != {sum}");
            }
        }

        // 2. On Hopper, W lying as F32 and read through a program as twice itself in BF16 (an f32 master read
        //    narrow, 19641): each group's matrix where W's F32 rows put it, not where BF16 ones would.
        let mut b = Builder::new(1);
        let lane = b.lane(0).unwrap();
        let two = b.constant(2.0).unwrap();
        let doubled = b.binary(Binary::Mul, lane, two).unwrap();
        b.output(doubled, Dtype::Bf16).unwrap();
        let read = b.finish().unwrap();
        let mut sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        sm90.multiprocessors = 2;
        let (m_out, n, k) = (24u32, 64u32, 64u32);
        let kernel = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    m: m_out,
                    n,
                    k,
                    groups,
                    uses_pdl: false,
                    ..base
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm90,
            GroupedCall {
                hooks: Hooks { b: Some(Read { stored: Stored::Elements(MmaDType::Tf32), program: &read }), ..Hooks::default() },
                ..GroupedCall::default()
            },
        )
        .unwrap();
        let grid_x = match kernel.formal_abi.grid_rules[0] {
            GridDimRule::Fixed(count) => count,
            _ => 1,
        };
        let a: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let w: Vec<f32> = (0..(groups * n * k) as usize).map(|i| (((i * 5 + 2) % 9) as f32 - 4.0) * 0.3).collect();
        let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [grid_x, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                a_bound(&kernel, m_out, k),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
            ],
            vec![bf16_bytes(&a), f32_bytes(&w), offsets, f32_bytes(&vec![999.0; (m_out * n) as usize])],
        );
        let out = read_f32s(&res.buffers[3]);
        for r in 0..m_out as usize {
            let g = usize::from(r >= 10);
            for c in 0..n as usize {
                let want: f64 = (0..k as usize)
                    .map(|kk| {
                        let weight = bf16_to_f32(f32_to_bf16(2.0 * w[(g * n as usize + c) * k as usize + kk]));
                        f64::from(a[r * k as usize + kk]) * f64::from(weight)
                    })
                    .sum();
                let got = f64::from(out[r * n as usize + c]);
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "Hopper read ({r}, {c}): {got} != {want}");
            }
        }

        //    And W packed as Dew's NvFp4 (natural order) times each matrix's E4M3 block scales, as they are and owing
        //    2^8 as Dew's decoded values do, through Hopper's wgmma staging and Blackwell's tcgen05 alike, a bank's
        //    matrices and scales read from its second (`GroupedCall::first`): each row of A one depth's one, so each
        //    output is a weight, its code's value times its scale, bit for bit, at every code and at E4M3's largest,
        //    least and zero scales.
        {
            use crate::codegen::machine::launch::{e4m3fn_to_f32, f32_to_e4m3fn_satfinite};
            let bank = groups + 1;
            let code = |matrix: usize, c: usize, depth: usize| ((matrix * 5 + c * 3 + depth) % 16) as u8;
            let codes: Vec<u8> = (0..(bank * n * k) as usize)
                .map(|at| code(at / (n * k) as usize, at / k as usize % n as usize, at % k as usize))
                .collect();
            let scale_values = [0.5_f32, 0.75, 1.0, 448.0, 0.001_953_125, 6.0, 0.0, 0.3125];
            let block_scales: Vec<u8> =
                (0..(bank * n * k / 16) as usize).map(|i| f32_to_e4m3fn_satfinite(scale_values[(i * 3 + i / 7) % 8])).collect();
            let depth_of = |r: usize| (r * 37 + 5) % k as usize;
            let mut a = vec![0.0_f32; (m_out * k) as usize];
            for r in 0..m_out as usize {
                a[r * k as usize + depth_of(r)] = 1.0;
            }
            for by in [None, Some(1.0_f32 / 256.0)] {
                let (nvfp4, program) = nvfp4_scaled(true, by);
                for target_sm in [TargetSm::Sm90a, TargetSm::Sm100a] {
                    let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
                    facts.multiprocessors = 2;
                    let kernel = emit_grouped_gmm_ptx_called(
                        GroupedGemmSpec {
                            target_sm,
                            req: GemmPlanRequest {
                                kind: GemmKernelKind::GroupedGmm,
                                output_dtype: GemmOutputDType::F32,
                                epilogue: GemmEpilogue::Plain,
                                m: m_out,
                                n,
                                k,
                                groups,
                                uses_pdl: false,
                                ..base
                            },
                            b_kn: false,
                            b_parts: 1,
                            epilogue_scales: GemmEpilogueScales::default(),
                            input_tiled_scales: false,
                            round_pre_act: false,
                        },
                        facts,
                        GroupedCall {
                            hooks: Hooks { b: Some(Read { stored: Stored::Packed(nvfp4), program: &program }), ..Hooks::default() },
                            first: true,
                            ..GroupedCall::default()
                        },
                    )
                    .unwrap();
                    let grid_x = match kernel.formal_abi.grid_rules[0] {
                        GridDimRule::Fixed(count) => count,
                        _ => 1,
                    };
                    let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
                    let res = run_ptx_grid(
                        &kernel.ptx_text,
                        [grid_x, 1],
                        kernel.threads_per_block,
                        kernel.smem_bytes,
                        &[
                            a_bound(&kernel, m_out, k),
                            ("p_w", ParamVal::Buf(1)),
                            ("p_offsets", ParamVal::Buf(2)),
                            ("p_out", ParamVal::Buf(3)),
                            ("p_groups", ParamVal::U32(groups)),
                            ("p_n", ParamVal::U32(n)),
                            ("p_k", ParamVal::U32(k)),
                            ("p_m_src", ParamVal::U32(m_out)),
                            ("p_m_out", ParamVal::U32(m_out)),
                            ("p_hook_b0", ParamVal::Buf(4)),
                            ("p_first", ParamVal::Buf(5)),
                            ("p_bank", ParamVal::U32(bank)),
                        ],
                        vec![
                            bf16_bytes(&a),
                            nvfp4_words(&codes),
                            offsets,
                            f32_bytes(&vec![999.0; (m_out * n) as usize]),
                            block_scales.clone(),
                            1_u32.to_le_bytes().to_vec(),
                        ],
                    );
                    let out = read_f32s(&res.buffers[3]);
                    for r in 0..m_out as usize {
                        let (matrix, depth) = (1 + usize::from(r >= 10), depth_of(r));
                        for c in 0..n as usize {
                            let at = (matrix * n as usize + c) * k as usize + depth;
                            let scale = e4m3fn_to_f32(block_scales[at / 16]) * by.unwrap_or(1.0);
                            let want = bf16_to_f32(f32_to_bf16(e2m1(codes[at]) * scale));
                            let got = out[r * n as usize + c];
                            assert!(got == want, "{target_sm:?} NvFp4 by {by:?} ({r}, {c}): {got} != {want}");
                        }
                    }
                }
            }
        }

        // 3. On an A100, whose mma.sync kernels stage an operand read through its program by threads: W lying as
        //    E4M3 bytes read as twice itself in BF16 (FP8 converted on sm80), W packed as BitNet's ternary words
        //    (2-bit codes, word `w` of a 256-deep group holding depth `16c + w`) times each N row's scale, and W
        //    packed as Dew's NvFp4 (natural order) times each matrix's E4M3 block scales, bit for bit.
        use crate::codegen::hooks::{Bits, Convert, Kind};
        use crate::codegen::machine::launch::{e4m3fn_to_f32, f32_to_e4m3fn_satfinite};
        let ternary = {
            let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
            let code = b.lane(0).unwrap();
            let one = b.integer(1).unwrap();
            let high = b.bits(Bits::Shr, code, one).unwrap();
            let mixed = b.bits(Bits::Xor, code, high).unwrap();
            let nz = b.bits(Bits::And, mixed, one).unwrap();
            let neg = b.bits(Bits::And, high, nz).unwrap();
            let thirty_one = b.integer(31).unwrap();
            let sign = b.bits(Bits::Shl, neg, thirty_one).unwrap();
            let unit = b.integer(0x3F80_0000).unwrap();
            let magnitude = b.bits(Bits::Mul, nz, unit).unwrap();
            let bits = b.bits(Bits::Or, sign, magnitude).unwrap();
            let value = b.convert(Convert::FromBits, bits).unwrap();
            let scale = b.side(Dtype::F32, Index::ROW).unwrap();
            let scaled = b.binary(Binary::Mul, value, scale).unwrap();
            b.output(scaled, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        // Two groups at a shallow depth, and one group deep enough that the ring's loop copies the steps past
        // its first stages.
        for (groups, k, offsets) in [(2u32, 256u32, vec![0u32, 10, 24]), (1, 1024, vec![0, 24])] {
            let packing = Packing { group: 256, words: 16, planes: [Some(Plane { bits: 2, words: 16, offset: 0 }), None] };
            let (m_out, n) = (24u32, 16u32);
            let a: Vec<f32> = (0..(m_out * k) as usize)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
                .collect();
            let codes: Vec<u8> = (0..(groups * n * k) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 5 + 2) % 9) as f32 - 4.0)).collect();
            let ternary_code = |g: usize, row: usize, depth: usize| ((g * 7 + row * 3 + depth * 5) % 3) as u32;
            let mut words = vec![0_u32; groups as usize * n as usize * (k as usize / 16)];
            for g in 0..groups as usize {
                for row in 0..n as usize {
                    for depth in 0..k as usize {
                        let (group, within) = (depth / 256, depth % 256);
                        let word = (g * n as usize + row) * (k as usize / 16) + group * 16 + within % 16;
                        words[word] |= ternary_code(g, row, depth) << (2 * (within / 16));
                    }
                }
            }
            let scales: Vec<f32> = (0..n as usize).map(|row| 0.5 + row as f32 * 0.25).collect();
            let (nvfp4, nvfp4_program) = nvfp4_natural(true);
            let (_, owed_program) = nvfp4_scaled(true, Some(1.0 / 256.0));
            let e2m1_codes: Vec<u8> = (0..(groups * n * k) as usize).map(|i| ((i * 7 + 3) % 16) as u8).collect();
            let block_scales: Vec<u8> =
                (0..(groups * n * k / 16) as usize).map(|i| f32_to_e4m3fn_satfinite(0.25 + (i % 5) as f32 * 0.375)).collect();
            let offsets: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
            let sm80 = sm80_2cta;
            for format in ["e4m3", "ternary", "nvfp4", "nvfp4 owing 2^8"] {
                let (stored, program) = match format {
                    "e4m3" => (Stored::Elements(MmaDType::F8E4M3), &read),
                    "ternary" => (Stored::Packed(packing), &ternary),
                    "nvfp4" => (Stored::Packed(nvfp4), &nvfp4_program),
                    _ => (Stored::Packed(nvfp4), &owed_program),
                };
                let kernel = emit_grouped_gmm_ptx_called(
                    GroupedGemmSpec {
                        target_sm: TargetSm::Sm80,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::GroupedGmm,
                            output_dtype: GemmOutputDType::F32,
                            epilogue: GemmEpilogue::Plain,
                            m: m_out,
                            n,
                            k,
                            groups,
                            uses_pdl: false,
                            ..base
                        },
                        b_kn: false,
                        b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false,
                        round_pre_act: false,
                    },
                    sm80,
                    GroupedCall { hooks: Hooks { b: Some(Read { stored, program }), ..Hooks::default() }, ..GroupedCall::default() },
                );
                let kernel = kernel.unwrap();
                let grid_x = match kernel.formal_abi.grid_rules[0] {
                    GridDimRule::Fixed(count) => count,
                    _ => 1,
                };
                let w_bytes = match format {
                    "e4m3" => codes.clone(),
                    "ternary" => words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    _ => nvfp4_words(&e2m1_codes),
                };
                let mut params = vec![
                    ("p_a", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups)),
                    ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)),
                    ("p_m_src", ParamVal::U32(m_out)),
                    ("p_m_out", ParamVal::U32(m_out)),
                ];
                let mut buffers = vec![bf16_bytes(&a), w_bytes, offsets.clone(), f32_bytes(&vec![999.0; (m_out * n) as usize])];
                match format {
                    "e4m3" => {}
                    "ternary" => buffers.push(f32_bytes(&scales)),
                    _ => buffers.push(block_scales.clone()),
                }
                if buffers.len() > 4 {
                    params.push(("p_hook_b0", ParamVal::Buf(4)));
                }
                let res = run_ptx_grid(&kernel.ptx_text, [grid_x, 1], kernel.threads_per_block, kernel.smem_bytes, &params, buffers);
                let out = read_f32s(&res.buffers[3]);
                for r in 0..m_out as usize {
                    let g = usize::from(groups > 1 && r >= 10);
                    for c in 0..n as usize {
                        let want: f64 = (0..k as usize)
                            .map(|kk| {
                                let at = (g * n as usize + c) * k as usize + kk;
                                let weight = match format {
                                    "e4m3" => 2.0 * e4m3fn_to_f32(codes[at]),
                                    "ternary" => [0.0_f32, 1.0, -1.0][ternary_code(g, c, kk) as usize] * scales[c],
                                    "nvfp4" => e2m1(e2m1_codes[at]) * e4m3fn_to_f32(block_scales[at / 16]),
                                    _ => e2m1(e2m1_codes[at]) * (e4m3fn_to_f32(block_scales[at / 16]) / 256.0),
                                };
                                let weight = bf16_to_f32(f32_to_bf16(weight));
                                f64::from(a[r * k as usize + kk]) * f64::from(weight)
                            })
                            .sum();
                        let got = f64::from(out[r * n as usize + c]);
                        assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "sm80 {format} ({r}, {c}): {got} != {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_dense_mma_sync_gemm_makes_both_fragments_through_programs_behavioral_ptx_eval() {
        use crate::codegen::hooks::{Binary, Bits, Builder, Convert, Dtype, Index, Kind};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_to_f32, e4m3fn_to_f32, f32_bytes, f32_to_bf16, f32_to_e4m3fn_satfinite, read_f32s,
            run_ptx_grid,
        };

        // A lying as E4M3 bytes read as twice itself; B packed one sign bit a depth, five words to 128 depths (a
        // spare word each group, so a 64-deep step's row is 20 bytes and the second group's starts unaligned), each
        // bit +1 or -1 times its N row's scale: both fragments made through their programs, on an A100.
        let doubled = {
            let mut b = Builder::new(1);
            let lane = b.lane(0).unwrap();
            let two = b.constant(2.0).unwrap();
            let made = b.binary(Binary::Mul, lane, two).unwrap();
            b.output(made, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let signs = {
            let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
            let code = b.lane(0).unwrap();
            let one = b.integer(1).unwrap();
            let negative = b.bits(Bits::Xor, code, one).unwrap();
            let thirty_one = b.integer(31).unwrap();
            let sign = b.bits(Bits::Shl, negative, thirty_one).unwrap();
            let unit = b.integer(0x3F80_0000).unwrap();
            let bits = b.bits(Bits::Or, sign, unit).unwrap();
            let value = b.convert(Convert::FromBits, bits).unwrap();
            let scale = b.side(Dtype::F32, Index::ROW).unwrap();
            let scaled = b.binary(Binary::Mul, value, scale).unwrap();
            b.output(scaled, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let packing = Packing { group: 128, words: 5, planes: [Some(Plane { bits: 1, words: 1, offset: 0 }), None] };
        let (m, n, k) = (40usize, 24usize, 512usize);
        let mut req = base_stage4_req();
        req.m = m as u32;
        req.n = n as u32;
        req.k = k as u32;
        req.output_dtype = GemmOutputDType::F32;
        req.persistent = false;
        req.uses_pdl = false;
        req.requested_tile_m = 64;
        req.requested_tile_n = 32;
        req.requested_tile_k = 64;
        let kernel = emit_stage4_gemm_ptx_hooked(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm80,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap(),
            Hooks {
                a: Some(Read { stored: Stored::Elements(MmaDType::F8E4M3), program: &doubled }),
                b: Some(Read { stored: Stored::Packed(packing), program: &signs }),
                ..Hooks::default()
            },
        )
        .unwrap();
        let codes: Vec<u8> = (0..m * k).map(|i| f32_to_e4m3fn_satfinite(((i * 7 + 2) % 13) as f32 - 6.0)).collect();
        let sign = |row: usize, depth: usize| (row * 5 + depth * 3 + depth / 7) % 2 == 1;
        let mut words = vec![0_u32; n * (k / 128) * 5];
        for row in 0..n {
            for depth in 0..k {
                if sign(row, depth) {
                    let (group, within) = (depth / 128, depth % 128);
                    words[(row * (k / 128) + group) * 5 + within / 32] |= 1 << (within % 32);
                }
            }
        }
        let scales: Vec<f32> = (0..n).map(|row| 0.5 + row as f32 * 0.25).collect();
        // One 64 x 32 tile holds the whole product.
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [1, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_hook_b0", ParamVal::Buf(3)),
            ],
            vec![
                codes.clone(),
                words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                f32_bytes(&vec![999.0; m * n]),
                f32_bytes(&scales),
            ],
        );
        let out = read_f32s(&res.buffers[2]);
        for r in 0..m {
            for c in 0..n {
                let want: f64 = (0..k)
                    .map(|depth| {
                        let x = bf16_to_f32(f32_to_bf16(2.0 * e4m3fn_to_f32(codes[r * k + depth])));
                        let w = bf16_to_f32(f32_to_bf16(if sign(c, depth) { scales[c] } else { -scales[c] }));
                        f64::from(x) * f64::from(w)
                    })
                    .sum();
                // Every product and partial sum a multiple of 1/4 below 2^16: exact in FP32, whatever the order.
                let got = out[r * n + c];
                assert_eq!(got.to_bits(), (want as f32).to_bits(), "({r}, {c}): {got} != {want}");
            }
        }
    }

    #[test]
    fn a_dense_mma_sync_gemm_absorbs_an_rms_seam_and_reads_f32_masters_behavioral_ptx_eval() {
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
        };

        // A hyper-connection seam absorbed into the projection after it (rows 19640, 19641): A's rows are the
        // summed streams, each depth scaled by its row's inverse RMS of its stream (four streams, 128 depths each)
        // times the norm's weight at that depth; B lies as FP32 master weights read as BF16.
        let streams = 4usize;
        let rms = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let inv = b.side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Block(128) }).unwrap();
            let weight = b.side(Dtype::F32, Index::COL).unwrap();
            let scaled = b.binary(Binary::Mul, x, inv).unwrap();
            let made = b.binary(Binary::Mul, scaled, weight).unwrap();
            b.output(made, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let master = {
            let mut b = Builder::new(1);
            let lane = b.lane(0).unwrap();
            b.output(lane, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let (m, n, k) = (24usize, 40usize, 128 * streams);
        let mut req = base_stage4_req();
        req.m = m as u32;
        req.n = n as u32;
        req.k = k as u32;
        req.output_dtype = GemmOutputDType::F32;
        req.persistent = false;
        req.uses_pdl = false;
        req.accurate = true;
        req.requested_tile_m = 64;
        req.requested_tile_n = 64;
        req.requested_tile_k = 64;
        let kernel = emit_stage4_gemm_ptx_hooked(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm80,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap(),
            Hooks {
                a: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &rms }),
                b: Some(Read { stored: Stored::Elements(MmaDType::Tf32), program: &master }),
                ..Hooks::default()
            },
        )
        .unwrap();
        let x: Vec<f32> = (0..m * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25))).collect();
        let inv_rms: Vec<f32> = (0..m * streams).map(|i| 0.5 + (i % 5) as f32 * 0.125).collect();
        let weight: Vec<f32> = (0..k).map(|i| 0.75 + (i % 3) as f32 * 0.25).collect();
        let masters: Vec<f32> = (0..n * k).map(|i| (((i * 5 + 2) % 11) as f32 - 5.0) * 0.1).collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [1, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_hook_a0", ParamVal::Buf(3)),
                ("p_hook_a1", ParamVal::Buf(4)),
            ],
            vec![bf16_bytes(&x), f32_bytes(&masters), f32_bytes(&vec![999.0; m * n]), f32_bytes(&inv_rms), f32_bytes(&weight)],
        );
        let out = read_f32s(&res.buffers[2]);
        for r in 0..m {
            for c in 0..n {
                let want: f64 = (0..k)
                    .map(|depth| {
                        let a = bf16_to_f32(f32_to_bf16(x[r * k + depth] * inv_rms[r * streams + depth / 128] * weight[depth]));
                        let b = bf16_to_f32(f32_to_bf16(masters[c * k + depth]));
                        f64::from(a) * f64::from(b)
                    })
                    .sum();
                let got = f64::from(out[r * n + c]);
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "({r}, {c}): {got} != {want}");
            }
        }
    }

    #[test]
    fn a_grouped_gemm_absorbs_an_rms_seam_in_its_a_program_on_every_family_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
        };

        // Row 19640 on a routed product: each group's rows scaled per depth by their stream's inverse RMS (a
        // [rows, 4] side in 64-deep blocks) times the norm's weight, through the A program, on the wgmma staging
        // (sm90), the tcgen05 ring's (sm100) and the mma.sync fragments (sm80). Where the tensor cores read staged
        // rows as TMA's, TMA still loads the matrices beside A's program; `mma.sync` stages both.
        let streams = 4usize;
        let rms = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let inv = b.side(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Block(64) }).unwrap();
            let weight = b.side(Dtype::F32, Index::COL).unwrap();
            let scaled = b.binary(Binary::Mul, x, inv).unwrap();
            let made = b.binary(Binary::Mul, scaled, weight).unwrap();
            b.output(made, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let base = base_stage4_req();
        let (m_out, n, k, groups) = (24u32, 16u32, 64 * streams as u32, 2u32);
        let x: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let w: Vec<f32> = (0..(groups * n * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let inv_rms: Vec<f32> = (0..m_out as usize * streams).map(|i| 0.5 + (i % 5) as f32 * 0.125).collect();
        let weight: Vec<f32> = (0..k as usize).map(|i| 0.75 + (i % 3) as f32 * 0.25).collect();
        let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
        for target_sm in [TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm80] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let kernel = emit_grouped_gmm_ptx_called(
                GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        m: m_out,
                        n,
                        k,
                        groups,
                        uses_pdl: false,
                        accurate: true,
                        ..base
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                GroupedCall {
                    hooks: Hooks {
                        a: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &rms }),
                        ..Hooks::default()
                    },
                    ..GroupedCall::default()
                },
            )
            .unwrap();
            let grid_x = match kernel.formal_abi.grid_rules[0] {
                GridDimRule::Fixed(count) => count,
                _ => 1,
            };
            let tensor_cores = target_sm != TargetSm::Sm80;
            let maps = &kernel.formal_abi.tma_expectations;
            assert_eq!(maps.iter().map(|map| map.rank).collect::<Vec<_>>(), if tensor_cores { vec![3] } else { vec![] }, "{target_sm:?}");
            let mut params = vec![
                ("p_a", ParamVal::Buf(0)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
                ("p_hook_a0", ParamVal::Buf(4)),
                ("p_hook_a1", ParamVal::Buf(5)),
            ];
            params.push(match maps.first() {
                Some(map) => {
                    let (box_cols, box_rows) = (map.box_dim[0], map.box_dim[1]);
                    ("tmap_w", ParamVal::Tma3d { buf: 1, batches: groups, rows: n, cols: k, box_rows, box_cols, elem_bytes: 2 })
                }
                None => ("p_w", ParamVal::Buf(1)),
            });
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![
                    bf16_bytes(&x),
                    bf16_bytes(&w),
                    offsets.clone(),
                    f32_bytes(&vec![999.0; (m_out * n) as usize]),
                    f32_bytes(&inv_rms),
                    f32_bytes(&weight),
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for r in 0..m_out as usize {
                let g = usize::from(r >= 10);
                for c in 0..n as usize {
                    let want: f64 = (0..k as usize)
                        .map(|depth| {
                            let made = x[r * k as usize + depth] * inv_rms[r * streams + depth / 64] * weight[depth];
                            let a = bf16_to_f32(f32_to_bf16(made));
                            f64::from(a) * f64::from(w[(g * n as usize + c) * k as usize + depth])
                        })
                        .sum();
                    let got = f64::from(out[r * n as usize + c]);
                    assert!(
                        (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{target_sm:?} ({r}, {c}): {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_dense_product_reading_one_operand_through_a_program_loads_the_other_by_tma_behavioral_ptx_eval() {
        // A decoding step's vocabulary product reads A through the program of the norm before it: where tensor cores
        // read staged rows as TMA's (Hopper's wgmma, Blackwell's tcgen05), TMA still loads the K-minor B beside it,
        // and A beside a B read through a program. Each operand's program scales it by a power of two, so every
        // product is exact past the tails of M, N and K.
        use crate::codegen::hooks::{Binary, Builder, Dtype};
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid};
        use crate::codegen::tma::BufferDType;

        let scaled = |by: f32| {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let factor = b.constant(by).unwrap();
            let made = b.binary(Binary::Mul, x, factor).unwrap();
            b.output(made, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let (halved, doubled) = (scaled(0.5), scaled(2.0));
        let (m, n, k) = (70usize, 40usize, 136usize);
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count).map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125))).collect()
        };
        let (a, b) = (draw(m * k, 1), draw(n * k, 2));
        for target_sm in [TargetSm::Sm90a, TargetSm::Sm100a] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            for (read_a, hooks) in [
                (true, Hooks { a: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &halved }), ..Hooks::default() }),
                (false, Hooks { b: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &doubled }), ..Hooks::default() }),
            ] {
                let what = format!("{target_sm:?} read_a {read_a}");
                let spec = Stage4GemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        output_dtype: GemmOutputDType::F32,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        persistent: true,
                        uses_pdl: false,
                        ..base_stage4_req()
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                let plan = plan_stage4_gemm_hooked(spec, facts, hooks).unwrap().launch_plan.unwrap();
                assert_eq!((plan.uses_tma, plan.b_uses_tma), (!read_a, read_a), "{what}");
                let kernel = emit_stage4_gemm_ptx_hooked(spec, facts, hooks).unwrap();
                let (mu, nu, ku) = (m as u64, n as u64, k as u64);
                let args = [buf2(BufferDType::Bf16, mu, ku), buf2(BufferDType::Bf16, nu, ku)];
                let grid = kernel.formal_abi.eval_launch(target_sm, &args, &[buf2(BufferDType::F32, mu, nu)], &[], None)
                    .unwrap_or_else(|error| panic!("{what}: {error:?}"))
                    .grid();
                let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter().enumerate()
                    .map(|(index, param)| {
                        let tma = |buf: usize, rows: usize, cols: usize, eb: u32| {
                            let expected = kernel.formal_abi.tma_expectations.iter()
                                .find(|expected| usize::from(expected.param_index) == index)
                                .unwrap_or_else(|| panic!("{what}: no map for {}", param.name));
                            ParamVal::Swizzled(
                                Box::new(ParamVal::Tma2d {
                                    buf,
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    box_rows: expected.box_dim[1],
                                    box_cols: expected.box_dim[0],
                                    elem_bytes: eb,
                                }),
                                expected.swizzle,
                            )
                        };
                        let bound = match param.name.as_str() {
                            "tmap_a" => tma(0, m, k, 2),
                            "tmap_b" => tma(1, n, k, 2),
                            "tmap_out" => tma(2, m, n, 4),
                            "p_a" => ParamVal::Buf(0),
                            "p_b" => ParamVal::Buf(1),
                            "p_out" => ParamVal::Buf(2),
                            "p_m" => ParamVal::U32(m as u32),
                            "p_n" => ParamVal::U32(n as u32),
                            "p_k" => ParamVal::U32(k as u32),
                            other => panic!("{what}: unexpected parameter {other}"),
                        };
                        (param.name.as_str(), bound)
                    })
                    .collect();
                let res = run_ptx_grid(
                    &kernel.ptx_text,
                    [grid[0], grid[1]],
                    kernel.threads_per_block,
                    kernel.smem_bytes,
                    &params,
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
                );
                let out = read_f32s(&res.buffers[2]);
                let (by_a, by_b) = if read_a { (0.5, 1.0) } else { (1.0, 2.0) };
                for r in 0..m {
                    for c in 0..n {
                        let want: f64 = (0..k).map(|i| f64::from(a[r * k + i] * by_a) * f64::from(b[c * k + i] * by_b)).sum();
                        let got = f64::from(out[r * n + c]);
                        assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{what} ({r}, {c}): {got} != {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_hopper_product_of_fewer_rows_than_its_tile_loads_them_in_a_box_of_its_rows_behavioral_ptx_eval() {
        // A decode's 8-row products on 64-row tiles, and a 65-row vocabulary product on 128-row ones: A's box holds
        // A's rows, none past them, its transactions the box's; the stage rows past them are never stored.
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid};
        use crate::codegen::tma::BufferDType;

        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count).map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 1) + salt) % 13) as f32 - 6.0) * 0.125))).collect()
        };
        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        facts.multiprocessors = 2;
        for (m, tile_m) in [(8usize, 0u32), (65, 128)] {
            let (n, k) = (40usize, 136usize);
            let (a, b) = (draw(m * k, 1), draw(n * k, 2));
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    output_dtype: GemmOutputDType::F32,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    persistent: true,
                    uses_pdl: false,
                    requested_tile_m: tile_m,
                    ..base_stage4_req()
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let plan = plan_stage4_gemm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
            assert!(m < plan.tile_m as usize && plan.uses_tma, "{m} rows: {plan:?}");
            let kernel = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
            let box_of = |param: &str| {
                let index = kernel.module.kernels[0].params.iter().position(|each| each.name == param).unwrap();
                let expected = kernel.formal_abi.tma_expectations.iter().find(|each| usize::from(each.param_index) == index);
                expected.unwrap_or_else(|| panic!("{m} rows: no map for {param}")).box_dim
            };
            assert_eq!(box_of("tmap_a")[1] as usize, m, "{m} rows on {}-row tiles", plan.tile_m);
            let (mu, nu, ku) = (m as u64, n as u64, k as u64);
            let args = [buf2(BufferDType::Bf16, mu, ku), buf2(BufferDType::Bf16, nu, ku)];
            let grid = kernel.formal_abi.eval_launch(TargetSm::Sm90a, &args, &[buf2(BufferDType::F32, mu, nu)], &[], None)
                .unwrap_or_else(|error| panic!("{m} rows: {error:?}"))
                .grid();
            let tma = |buf: usize, rows: usize, param: &str| {
                let found = box_of(param);
                ParamVal::Tma2d { buf, rows: rows as u32, cols: k as u32, box_rows: found[1], box_cols: found[0], elem_bytes: 2 }
            };
            let tma_out = |buf: usize, rows: usize, cols: usize, elem_bytes: u32, param: &str| {
                let found = box_of(param);
                ParamVal::Tma2d { buf, rows: rows as u32, cols: cols as u32, box_rows: found[1], box_cols: found[0], elem_bytes }
            };
            let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0].params.iter()
                .map(|param| {
                    let bound = match param.name.as_str() {
                        "tmap_a" => tma(0, m, "tmap_a"),
                        "tmap_b" => tma(1, n, "tmap_b"),
                        "tmap_out" => tma_out(2, m, n, 4, "tmap_out"),
                        "p_out" => ParamVal::Buf(2),
                        "p_m" => ParamVal::U32(m as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("{m} rows: unexpected parameter {other}"),
                    };
                    (param.name.as_str(), bound)
                })
                .collect();
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid[0], grid[1]],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 4]],
            );
            let out = read_f32s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k).map(|i| f64::from(a[r * k + i]) * f64::from(b[c * k + i])).sum();
                    let got = f64::from(out[r * n + c]);
                    assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{m} rows ({r}, {c}): {got} != {want}");
                }
            }
        }
    }

    /// Behavioral numerical + audit witness for Hopper dense GEMM's `stmatrix -> smem -> TMA store`
    /// epilogue, once-per-warpgroup `empty_bar` release, 2-CTA cluster B-sharing TMA multicast, and
    /// non-persistent planar-snake L2 swizzle across BF16/F16/F32/FP8 outputs and SwiGLU/Bias/KN layouts.
    #[test]
    fn hopper_tma_store_wg_release_and_nonpersist_swizzle_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f16_to_f32, f32_bytes, f32_to_bf16,
            f32_to_e4m3fn_satfinite, f32_to_f16, read_bf16s, read_f32s, run_ptx_grid,
        };
        use crate::codegen::tma::BufferDType;

        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 3) + salt * 7 + 1) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        facts.multiprocessors = 4;

        // 1. Cooperative 128x128 (once-per-warpgroup empty release, double-buffered `stmatrix` + TMA store,
        //    non-persistent planar-snake L2 swizzle, odd M=135 & non-tile N=144 verifying hardware TMA clipping).
        for (out_dtype, out_buf_dt, out_eb, b_kn, persistent) in [
            (GemmOutputDType::Bf16, BufferDType::Bf16, 2usize, false, true),
            (GemmOutputDType::Bf16, BufferDType::Bf16, 2, true, true),
            (GemmOutputDType::F16, BufferDType::F16, 2, false, false),
            (GemmOutputDType::F32, BufferDType::F32, 4, false, true),
            (GemmOutputDType::F8E4M3, BufferDType::F8E4M3Fn, 1, false, true),
        ] {
            let (m, n, k) = (135usize, 144usize, 128usize);
            let a = draw(m * k, 3);
            let b = draw(n * k, 7);
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    output_dtype: out_dtype,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    persistent,
                    uses_pdl: false,
                    requested_tile_m: 128,
                    requested_tile_n: 128,
                    requested_tile_k: 64,
                    ..base_stage4_req()
                },
                b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let plan = plan_stage4_gemm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
            assert_eq!(plan.cluster_ctas, 1);
            let kernel = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
            assert!(
                kernel.module.kernels[0].params.iter().any(|p| p.name == "tmap_out"),
                "{out_dtype:?} must bind TMA output descriptor"
            );
            let box_of = |param: &str| {
                let index = kernel.module.kernels[0].params.iter().position(|each| each.name == param).unwrap();
                kernel.formal_abi.tma_expectations.iter().find(|each| usize::from(each.param_index) == index).unwrap()
            };
            let (mu, nu, ku) = (m as u64, n as u64, k as u64);
            let b_buf = if b_kn { buf2(BufferDType::Bf16, ku, nu) } else { buf2(BufferDType::Bf16, nu, ku) };
            let grid = kernel
                .formal_abi
                .eval_launch(TargetSm::Sm90a, &[buf2(BufferDType::Bf16, mu, ku), b_buf], &[buf2(out_buf_dt, mu, nu)], &[], None)
                .unwrap()
                .grid();
            let make_tma = |buf: usize, rows: u32, cols: u32, eb: u32, param: &str| {
                let exp = box_of(param);
                ParamVal::Swizzled(
                    Box::new(ParamVal::Tma2d { buf, rows, cols, box_rows: exp.box_dim[1], box_cols: exp.box_dim[0], elem_bytes: eb }),
                    exp.swizzle,
                )
            };
            let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0]
                .params
                .iter()
                .map(|param| {
                    let bound = match param.name.as_str() {
                        "tmap_a" => make_tma(0, m as u32, k as u32, 2, "tmap_a"),
                        "tmap_b" => {
                            if b_kn {
                                make_tma(1, k as u32, n as u32, 2, "tmap_b")
                            } else {
                                make_tma(1, n as u32, k as u32, 2, "tmap_b")
                            }
                        }
                        "tmap_out" => make_tma(2, m as u32, n as u32, out_eb as u32, "tmap_out"),
                        "p_m" => ParamVal::U32(m as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("unexpected param {other}"),
                    };
                    (param.name.as_str(), bound)
                })
                .collect();
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid[0], grid[1]],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * out_eb]],
            );
            for r in 0..m {
                for c in 0..n {
                    let want: f32 = (0..k)
                        .map(|i| {
                            let bv = if b_kn { b[i * n + c] } else { b[c * k + i] };
                            f64::from(a[r * k + i]) * f64::from(bv)
                        })
                        .sum::<f64>() as f32;
                    let idx = r * n + c;
                    match out_dtype {
                        GemmOutputDType::Bf16 => {
                            let got = read_bf16s(&res.buffers[2])[idx];
                            let exp = bf16_to_f32(f32_to_bf16(want));
                            assert!((got - exp).abs() <= 1e-2 * exp.abs().max(1.0), "bf16 ({r},{c}): {got} != {exp}");
                        }
                        GemmOutputDType::F16 => {
                            let got = f16_to_f32(u16::from_le_bytes([res.buffers[2][2 * idx], res.buffers[2][2 * idx + 1]]));
                            let exp = f16_to_f32(f32_to_f16(want));
                            assert!((got - exp).abs() <= 1e-2 * exp.abs().max(1.0), "f16 ({r},{c}): {got} != {exp}");
                        }
                        GemmOutputDType::F32 => {
                            let got = read_f32s(&res.buffers[2])[idx];
                            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "f32 ({r},{c}): {got} != {want}");
                        }
                        GemmOutputDType::F8E4M3 => {
                            let got = e4m3fn_to_f32(res.buffers[2][idx]);
                            let exp = e4m3fn_to_f32(f32_to_e4m3fn_satfinite(want));
                            assert!((got - exp).abs() <= 0.125 * exp.abs().max(1.0), "fp8 ({r},{c}): {got} != {exp}");
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }

        // 2. Ping-pong 64x128 with Bias epilogue & TMA store: 5x2 = 10 tiles across 2 persistent CTAs
        //    (5 tiles/CTA) exercises both WG0 and WG1 and wraps both double-buffered epilogue slots on a
        //    nonzero product.
        let mut pp_facts = facts;
        pp_facts.multiprocessors = 2;
        let (m, n, k) = (258usize, 256usize, 128usize);
        let (a, b, bias) = (draw(m * k, 1), draw(n * k, 2), draw(n, 3));
        assert!(a.iter().any(|&v| v != 0.0) && b.iter().any(|&v| v != 0.0));
        let spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Bias,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                persistent: true,
                uses_pdl: false,
                ..base_stage4_req()
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let plan = plan_stage4_gemm_with_facts(spec, pp_facts).unwrap().launch_plan.unwrap();
        assert!(plan.pingpong, "default 258x256 persistent Hopper dense plan must ping-pong");
        assert_eq!(plan.active_ctas, 2);
        let kernel = emit_stage4_gemm_ptx_with_facts(spec, pp_facts).unwrap();
        let box_of = |param: &str| {
            let index = kernel.module.kernels[0].params.iter().position(|each| each.name == param).unwrap();
            kernel.formal_abi.tma_expectations.iter().find(|each| usize::from(each.param_index) == index).unwrap()
        };
        let make_tma = |buf: usize, rows: u32, cols: u32, eb: u32, param: &str| {
            let exp = box_of(param);
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d { buf, rows, cols, box_rows: exp.box_dim[1], box_cols: exp.box_dim[0], elem_bytes: eb }),
                exp.swizzle,
            )
        };
        let grid = kernel
            .formal_abi
            .eval_launch(
                TargetSm::Sm90a,
                &[buf2(BufferDType::Bf16, m as u64, k as u64), buf2(BufferDType::Bf16, n as u64, k as u64), buf1(BufferDType::F32, n as u64)],
                &[buf2(BufferDType::Bf16, m as u64, n as u64)],
                &[],
                None,
            )
            .unwrap()
            .grid();
        let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0]
            .params
            .iter()
            .map(|param| {
                let bound = match param.name.as_str() {
                    "tmap_a" => make_tma(0, m as u32, k as u32, 2, "tmap_a"),
                    "tmap_b" => make_tma(1, n as u32, k as u32, 2, "tmap_b"),
                    "p_bias" => ParamVal::Buf(2),
                    "tmap_out" => make_tma(3, m as u32, n as u32, 2, "tmap_out"),
                    "p_m" => ParamVal::U32(m as u32),
                    "p_n" => ParamVal::U32(n as u32),
                    "p_k" => ParamVal::U32(k as u32),
                    other => panic!("unexpected param {other}"),
                };
                (param.name.as_str(), bound)
            })
            .collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [grid[0], grid[1]],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &params,
            vec![bf16_bytes(&a), bf16_bytes(&b), f32_bytes(&bias), vec![0u8; m * n * 2]],
        );
        let out = read_bf16s(&res.buffers[3]);
        let mut max_abs_dot = 0.0f32;
        for r in 0..m {
            for c in 0..n {
                let dot = (0..k).map(|i| f64::from(a[r * k + i]) * f64::from(b[c * k + i])).sum::<f64>() as f32;
                max_abs_dot = max_abs_dot.max(dot.abs());
                let want = dot + bias[c];
                let exp = bf16_to_f32(f32_to_bf16(want));
                let got = out[r * n + c];
                assert!((got - exp).abs() <= 1e-2 * exp.abs().max(1.0), "pingpong bias ({r},{c}): {got} != {exp}");
            }
        }
        assert!(max_abs_dot > 0.25, "pingpong test must verify a nonzero product, got max |dot| = {max_abs_dot}");
    }

    #[test]
    fn a_grouped_kernel_gradient_promotes_blockwise_fp8_steps_on_every_family_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::machine::launch::{
            ParamVal, e4m3fn_to_f32, f32_bytes, f32_to_e4m3fn_satfinite, read_f32s, run_ptx_grid,
        };

        // Row 19717: a blockwise FP8 recipe's kernel gradient, each group's rows whole 128-row steps, each step's
        // sums scaled by its output rows' scales (`[M / 128, N]`) and its columns' (`[M / 128, K]`), on Hopper's
        // consumer, Ada's mma.sync stages and Blackwell's tcgen05 ring.
        let base = base_stage4_req();
        let (m_tok, n, k, groups) = (384u32, 16u32, 24u32, 2u32);
        let steps = (m_tok / 128) as usize;
        for target_sm in [TargetSm::Sm90a, TargetSm::Sm89, TargetSm::Sm100a] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let kernel = emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedTgmm,
                        dtype: MmaDType::F8E4M3,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::StepScales1x128,
                        gather_mode: GemmGatherMode::None,
                        m: m_tok,
                        n,
                        k,
                        groups,
                        uses_pdl: false,
                        ..base
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
            )
            .unwrap();
            let grid_x = match kernel.formal_abi.grid_rules[0] {
                GridDimRule::Fixed(count) => count,
                _ => 1,
            };
            let dy: Vec<u8> = (0..(m_tok * n) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 3 + 1) % 7) as f32 - 3.0)).collect();
            let x: Vec<u8> = (0..(m_tok * k) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 5 + 2) % 9) as f32 - 4.0)).collect();
            let sfa: Vec<f32> = (0..steps * n as usize).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect();
            let sfb: Vec<f32> = (0..steps * k as usize).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
            // Group 0 holds one step, group 1 two.
            let bounds = [0u32, 128, 384];
            let offsets: Vec<u8> = bounds.iter().flat_map(|v| v.to_le_bytes()).collect();
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &[
                    &tgmm_operands(&kernel, [m_tok as usize; 2], [n as usize, k as usize], 1)[..],
                    &[("p_offsets", ParamVal::Buf(2)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups)),
                    ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)),
                    ("p_m_tok", ParamVal::U32(m_tok)),
                    ("p_m_src", ParamVal::U32(m_tok)),
                    ("p_sfa", ParamVal::Buf(4)),
                    ("p_sfb", ParamVal::Buf(5))][..],
                ]
                .concat(),
                vec![dy.clone(), x.clone(), offsets, f32_bytes(&vec![0.0; (groups * n * k) as usize]), f32_bytes(&sfa), f32_bytes(&sfb)],
            );
            let dw = read_f32s(&res.buffers[3]);
            for g in 0..groups as usize {
                for r in 0..n as usize {
                    for c in 0..k as usize {
                        let want: f64 = (bounds[g] as usize / 128..bounds[g + 1] as usize / 128)
                            .map(|step| {
                                let sum: f64 = (step * 128..(step + 1) * 128)
                                    .map(|t| {
                                        f64::from(e4m3fn_to_f32(dy[t * n as usize + r]))
                                            * f64::from(e4m3fn_to_f32(x[t * k as usize + c]))
                                    })
                                    .sum();
                                sum * f64::from(sfa[step * n as usize + r]) * f64::from(sfb[step * k as usize + c])
                            })
                            .sum();
                        let got = f64::from(dw[(g * n as usize + r) * k as usize + c]);
                        assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{target_sm:?} g={g} ({r}, {c}): {got} != {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_grouped_gemm_promotes_blockwise_fp8_steps_on_every_family_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::machine::launch::{
            ParamVal, e4m3fn_to_f32, f32_bytes, f32_to_e4m3fn_satfinite, read_f32s, run_ptx_grid,
        };

        // Row 19717: a routed product of E4M3 rows and matrices, each 128-deep step's sums scaled by its rows'
        // scales (`[K / 128, M_src]`) and each matrix's columns' (`[G, K / 128, N]`, or one each 128 columns,
        // `[G, K / 128, ceil(N / 128)]`: blockwise FP8's 128×128 weight blocks, `input_tiled_scales`), on Hopper's
        // consumer, Ada's mma.sync stages and Blackwell's tcgen05 epilogue.
        let base = base_stage4_req();
        let (m_out, n, k, groups) = (24u32, 16u32, 256u32, 2u32);
        let steps = (k / 128) as usize;
        for (target_sm, tiled) in [TargetSm::Sm90a, TargetSm::Sm89, TargetSm::Sm100a].into_iter().flat_map(|sm| [(sm, false), (sm, true)]) {
            let columns = if tiled { n.div_ceil(128) } else { n } as usize;
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let kernel = emit_grouped_gmm_ptx_called(
                GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm,
                        dtype: MmaDType::F8E4M3,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::StepScales1x128,
                        m: m_out,
                        n,
                        k,
                        groups,
                        uses_pdl: false,
                        ..base
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: tiled,
                    round_pre_act: false,
                },
                facts,
                GroupedCall::default(),
            );
            let kernel = kernel.unwrap();
            let grid_x = match kernel.formal_abi.grid_rules[0] {
                GridDimRule::Fixed(count) => count,
                _ => 1,
            };
            let a: Vec<u8> = (0..(m_out * k) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 3 + 1) % 7) as f32 - 3.0)).collect();
            let w: Vec<u8> =
                (0..(groups * n * k) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 5 + 2) % 9) as f32 - 4.0)).collect();
            let sfa: Vec<f32> = (0..steps * m_out as usize).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect();
            let sfb: Vec<f32> = (0..groups as usize * steps * columns).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
            let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut params = vec![
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
                ("p_sfa", ParamVal::Buf(4)),
                ("p_sfb", ParamVal::Buf(5)),
            ];
            // Hopper and Blackwell load A's rows by TMA (`[M, K]`) and each matrix's by its group (`[G, N, K]`).
            if let [a_map, w_map, ..] = kernel.formal_abi.tma_expectations[..] {
                let boxed = |expected: crate::codegen::abi::FormalTmaExpectation| (expected.box_dim[0], expected.box_dim[1]);
                let ((a_cols, a_rows), (w_cols, w_rows)) = (boxed(a_map), boxed(w_map));
                params.push(("tmap_a", ParamVal::Tma2d { buf: 0, rows: m_out, cols: k, box_rows: a_rows, box_cols: a_cols, elem_bytes: 1 }));
                params.push((
                    "tmap_w",
                    ParamVal::Tma3d { buf: 1, batches: groups, rows: n, cols: k, box_rows: w_rows, box_cols: w_cols, elem_bytes: 1 },
                ));
            }
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![a.clone(), w.clone(), offsets, f32_bytes(&vec![999.0; (m_out * n) as usize]), f32_bytes(&sfa), f32_bytes(&sfb)],
            );
            let out = read_f32s(&res.buffers[3]);
            for r in 0..m_out as usize {
                let g = usize::from(r >= 10);
                for c in 0..n as usize {
                    let want: f64 = (0..steps)
                        .map(|step| {
                            let sum: f64 = (step * 128..(step + 1) * 128)
                                .map(|depth| {
                                    f64::from(e4m3fn_to_f32(a[r * k as usize + depth]))
                                        * f64::from(e4m3fn_to_f32(w[(g * n as usize + c) * k as usize + depth]))
                                })
                                .sum();
                            let column = if tiled { c / 128 } else { c };
                            sum * f64::from(sfa[step * m_out as usize + r]) * f64::from(sfb[(g * steps + step) * columns + column])
                        })
                        .sum();
                    let got = f64::from(out[r * n as usize + c]);
                    assert!(
                        (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "{target_sm:?} tiled {tiled} ({r}, {c}): {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_grouped_gemm_promotes_blockwise_fp8_steps_of_gathered_rows_from_a_banks_first_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::machine::launch::{
            ParamVal, e4m3fn_to_f32, f32_bytes, f32_to_e4m3fn_satfinite, read_f32s, run_ptx_grid,
        };

        // Row 19717's blockwise FP8 steps over rows a table gathers from 20 source rows (one -1, one `M_src`: rows
        // no source holds, whose A the copies zero and whose row scales are read nowhere) by a bank's matrices from
        // `first` = 1: each group's column scales its bank matrix's (`sfb[first + g]`), on Hopper's consumer,
        // Ada's mma.sync stages and Blackwell's tcgen05 epilogue.
        let base = base_stage4_req();
        let (m_src, m_out, n, k, groups, bank) = (20u32, 24u32, 16u32, 256u32, 2u32, 3u32);
        let steps = (k / 128) as usize;
        let gather: Vec<i32> = (0..m_out as i32).map(|r| match r {
            3 => -1,
            17 => m_src as i32,
            _ => (r * 7 + 2) % m_src as i32,
        }).collect();
        for target_sm in [TargetSm::Sm90a, TargetSm::Sm89, TargetSm::Sm100a] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let kernel = emit_grouped_gmm_ptx_called(
                GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm,
                        dtype: MmaDType::F8E4M3,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::StepScales1x128,
                        gather_mode: GemmGatherMode::GatheredRows,
                        m: m_out,
                        n,
                        k,
                        groups,
                        uses_pdl: false,
                        ..base
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
                GroupedCall { first: true, ..GroupedCall::default() },
            );
            let kernel = kernel.unwrap();
            let grid_x = match kernel.formal_abi.grid_rules[0] {
                GridDimRule::Fixed(count) => count,
                _ => 1,
            };
            let a: Vec<u8> = (0..(m_src * k) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 3 + 1) % 7) as f32 - 3.0)).collect();
            let w: Vec<u8> =
                (0..(bank * n * k) as usize).map(|i| f32_to_e4m3fn_satfinite(((i * 5 + 2) % 9) as f32 - 4.0)).collect();
            let sfa: Vec<f32> = (0..steps * m_src as usize).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect();
            let sfb: Vec<f32> = (0..bank as usize * steps * n as usize).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
            let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
            let table: Vec<u8> = gather.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut params = vec![
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_src)),
                ("p_m_out", ParamVal::U32(m_out)),
                ("p_sfa", ParamVal::Buf(4)),
                ("p_sfb", ParamVal::Buf(5)),
                ("p_gather", ParamVal::Buf(6)),
                ("p_first", ParamVal::Buf(7)),
                ("p_bank", ParamVal::U32(bank)),
            ];
            // A TMA load's map by its rank: A's rows `[M_src, K]`, the bank's matrices `[bank, N, K]`.
            for expected in &kernel.formal_abi.tma_expectations {
                let (cols, rows) = (expected.box_dim[0], expected.box_dim[1]);
                params.push(if expected.rank == 2 {
                    ("tmap_a", ParamVal::Tma2d { buf: 0, rows: m_src, cols: k, box_rows: rows, box_cols: cols, elem_bytes: 1 })
                } else {
                    ("tmap_w", ParamVal::Tma3d { buf: 1, batches: bank, rows: n, cols: k, box_rows: rows, box_cols: cols, elem_bytes: 1 })
                });
            }
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &params,
                vec![
                    a.clone(),
                    w.clone(),
                    offsets,
                    f32_bytes(&vec![999.0; (m_out * n) as usize]),
                    f32_bytes(&sfa),
                    f32_bytes(&sfb),
                    table,
                    1_i32.to_le_bytes().to_vec(),
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for r in 0..m_out as usize {
                let matrix = 1 + usize::from(r >= 10);
                let source = usize::try_from(gather[r]).ok().filter(|row| *row < m_src as usize);
                for c in 0..n as usize {
                    let want: f64 = source.map_or(0.0, |row| {
                        (0..steps)
                            .map(|step| {
                                let sum: f64 = (step * 128..(step + 1) * 128)
                                    .map(|depth| {
                                        f64::from(e4m3fn_to_f32(a[row * k as usize + depth]))
                                            * f64::from(e4m3fn_to_f32(w[(matrix * n as usize + c) * k as usize + depth]))
                                    })
                                    .sum();
                                sum * f64::from(sfa[step * m_src as usize + row])
                                    * f64::from(sfb[(matrix * steps + step) * n as usize + c])
                            })
                            .sum()
                    });
                    let got = f64::from(out[r * n as usize + c]);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{target_sm:?} ({r}, {c}): {got} != {want}");
                }
            }
        }
    }

    #[test]
    fn a_grouped_gemm_multiplies_a_banks_matrices_from_its_first_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
        };

        // A bank of 4 matrices, of which the call's 2 groups multiply two from `first` on, each with its own bias.
        let base = base_stage4_req();
        let mut sm80_2cta = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        sm80_2cta.multiprocessors = 2;
        let (m_out, n, k, groups, bank) = (24u32, 16u32, 32u32, 2u32, 4u32);
        let kernel = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm80,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Bias,
                    m: m_out,
                    n,
                    k,
                    groups,
                    uses_pdl: false,
                    ..base
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm80_2cta,
            GroupedCall { first: true, ..GroupedCall::default() },
        )
        .unwrap();
        let grid_x = match kernel.formal_abi.grid_rules[0] {
            GridDimRule::Fixed(count) => count,
            _ => 1,
        };
        let a: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let w: Vec<f32> = (0..(bank * n * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let bias: Vec<f32> = (0..(bank * n) as usize).map(|i| i as f32 * 0.5).collect();
        let offsets: Vec<u8> = [0u32, 10, 24].iter().flat_map(|v| v.to_le_bytes()).collect();
        // A first within the bank, one past its room and a negative one: the call's groups stay within the bank,
        // as XLA's dynamic slice takes them (matrices 1-2, 2-3, 0-1).
        for (first, base_matrix) in [(1_i32, 1_usize), (7, 2), (-1, 0)] {
            let res = run_ptx_grid(
                &kernel.ptx_text,
                [grid_x, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_bias", ParamVal::Buf(3)),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_groups", ParamVal::U32(groups)),
                    ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)),
                    ("p_m_src", ParamVal::U32(m_out)),
                    ("p_m_out", ParamVal::U32(m_out)),
                    ("p_first", ParamVal::Buf(5)),
                    ("p_bank", ParamVal::U32(bank)),
                ],
                vec![
                    bf16_bytes(&a),
                    bf16_bytes(&w),
                    offsets.clone(),
                    f32_bytes(&bias),
                    f32_bytes(&vec![999.0; (m_out * n) as usize]),
                    first.to_le_bytes().to_vec(),
                ],
            );
            let out = read_f32s(&res.buffers[4]);
            for r in 0..m_out as usize {
                let matrix = base_matrix + usize::from(r >= 10);
                for c in 0..n as usize {
                    let dot: f64 = (0..k as usize)
                        .map(|kk| {
                            f64::from(a[r * k as usize + kk]) * f64::from(w[(matrix * n as usize + c) * k as usize + kk])
                        })
                        .sum();
                    let want = dot + f64::from(bias[matrix * n as usize + c]);
                    let got = f64::from(out[r * n as usize + c]);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "first {first} ({r}, {c}): {got} != {want}");
                }
            }
        }

        // Its launches hold the call's groups within the bank: offsets of the call's groups, a bank of at least
        // so many matrices (`FormalKernelAbi::eval_launch`, whoever launches).
        use crate::codegen::tma::BufferDType;
        let launch = |matrices: u64, offsets_len: u64| {
            let args = [
                buf2(BufferDType::Bf16, u64::from(m_out), u64::from(k)),
                buf3(BufferDType::Bf16, matrices, u64::from(n), u64::from(k)),
                buf1(BufferDType::S32, offsets_len),
                buf2(BufferDType::F32, matrices, u64::from(n)),
                buf1(BufferDType::S32, 1),
            ];
            let rets = [buf2(BufferDType::F32, u64::from(m_out), u64::from(n))];
            kernel.formal_abi.eval_launch(TargetSm::Sm80, &args, &rets, &[], None)
        };
        let groups_len = u64::from(groups) + 1;
        assert!(launch(u64::from(bank), groups_len).is_ok());
        assert!(launch(u64::from(groups), groups_len).is_ok());
        assert!(launch(u64::from(groups) - 1, groups_len).is_err());
        assert!(launch(u64::from(bank), groups_len + 1).is_err());
    }

    #[test]
    fn grouped_gmm_unrouted_tail_fill_behavioral_ptx_eval() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_f32s, run_ptx_grid,
        };

        let base = base_stage4_req();
        let mut sm80_2cta = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        sm80_2cta.multiprocessors = 2;
        let to_u32_bytes = |vals: &[u32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let fixed_grid_x = |k: &GeneratedKernel| -> u32 {
            match k.formal_abi.grid_rules[0] {
                GridDimRule::Fixed(n) => n,
                _ => 1,
            }
        };

        // 1. `Bias` with leading `[0..4)`, empty interior `[12..12)`, and trailing `[20..28)`
        //    unrouted rows into a pre-poisoned output buffer: routed rows match `A @ W[g]^T + bias[g]`,
        //    unrouted rows are zeroed with no bias added.
        let m_out = 28u32;
        let n = 16u32;
        let k = 32u32;
        let groups = 3u32;
        let bias_spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Bias,
                m: m_out,
                n,
                k,
                groups,
                uses_pdl: false,
                ..base
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let k_bias = emit_grouped_gmm_ptx_with_facts(bias_spec, sm80_2cta).unwrap();
        let a: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25)))
            .collect();
        let w: Vec<f32> = (0..(groups * n * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.25)))
            .collect();
        let bias: Vec<f32> = (0..(groups * n) as usize)
            .map(|i| 2.0 + (i as f32) * 0.1)
            .collect();
        let offsets = [4u32, 12, 12, 20];
        let poison = vec![999.0f32; (m_out * n) as usize];
        let res = run_ptx_grid(
            &k_bias.ptx_text,
            [fixed_grid_x(&k_bias), 1],
            k_bias.threads_per_block,
            k_bias.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_bias", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
            ],
            vec![
                bf16_bytes(&a),
                bf16_bytes(&w),
                to_u32_bytes(&offsets),
                f32_bytes(&bias),
                f32_bytes(&poison),
            ],
        );
        // The product's row `r`, `stored` at the output's row `at`: routed rows `A @ W[g]^T + bias[g]`,
        // unrouted rows 0.0 with no bias added.
        let check_row = |stored: &[f32], r: usize, at: usize| {
            let group_opt = if (4..12).contains(&r) {
                Some(0usize)
            } else if (12..20).contains(&r) {
                Some(2usize)
            } else {
                None
            };
            for c in 0..n as usize {
                let got = stored[at * n as usize + c] as f64;
                match group_opt {
                    None => assert_eq!(got, 0.0, "unrouted row {r} col {c} must be 0.0, got {got}"),
                    Some(g) => {
                        let mut acc = 0.0f64;
                        for kk in 0..k as usize {
                            acc += (a[r * k as usize + kk] as f64)
                                * (w[(g * n as usize + c) * k as usize + kk] as f64);
                        }
                        let want = acc + (bias[g * n as usize + c] as f64);
                        assert!(
                            (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "routed g={g} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }
        };
        let out = read_f32s(&res.buffers[4]);
        for r in 0..m_out as usize {
            check_row(&out, r, r);
        }

        // 1b. The same call scattering its rows (`GroupedCall::scatter`): row `r`, routed or not, lies at
        //     `scatter[r]` of a permutation, but for two rows scattered where the output has none (a negative
        //     one and one past its rows), which store nothing: the rows they would have taken stay poisoned.
        let k_scatter = emit_grouped_gmm_ptx_called(
            bias_spec,
            sm80_2cta,
            GroupedCall { scatter: true, ..GroupedCall::default() },
        )
        .unwrap();
        let permutation: Vec<u32> = (0..m_out).map(|r| (r * 11 + 5) % m_out).collect();
        let mut scatter = permutation.clone();
        scatter[3] = u32::MAX;
        scatter[17] = m_out + 7;
        let scattered = run_ptx_grid(
            &k_scatter.ptx_text,
            [fixed_grid_x(&k_scatter), 1],
            k_scatter.threads_per_block,
            k_scatter.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_bias", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_groups", ParamVal::U32(groups)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(m_out)),
                ("p_m_out", ParamVal::U32(m_out)),
                ("p_scatter", ParamVal::Buf(5)),
            ],
            vec![
                bf16_bytes(&a),
                bf16_bytes(&w),
                to_u32_bytes(&offsets),
                f32_bytes(&bias),
                f32_bytes(&poison),
                to_u32_bytes(&scatter),
            ],
        );
        let out = read_f32s(&scattered.buffers[4]);
        for (r, &at) in scatter.iter().enumerate() {
            if at < m_out {
                check_row(&out, r, at as usize);
            }
        }
        for r in [3, 17] {
            let at = permutation[r] as usize;
            assert!(out[at * n as usize..(at + 1) * n as usize].iter().all(|&v| v == 999.0), "row {at} written");
        }

        // 2. `BiasResidualAdd` with all-empty groups (`offsets = [0, 0, 0]`): every row equals
        //    `0.0 + residual[r, c]` with no group bias added and all poison overwritten.
        let k_res = emit_grouped_gmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm80,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::BiasResidualAdd,
                    m: 16,
                    n,
                    k,
                    groups: 2,
                    uses_pdl: false,
                    ..base
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm80_2cta,
        )
        .unwrap();
        let residual: Vec<f32> = (0..(16 * n) as usize).map(|i| -3.5 + (i as f32) * 0.25).collect();
        let res2 = run_ptx_grid(
            &k_res.ptx_text,
            [fixed_grid_x(&k_res), 1],
            k_res.threads_per_block,
            k_res.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_bias", ParamVal::Buf(3)),
                ("p_residual", ParamVal::Buf(4)),
                ("p_out", ParamVal::Buf(5)),
                ("p_groups", ParamVal::U32(2)),
                ("p_n", ParamVal::U32(n)),
                ("p_k", ParamVal::U32(k)),
                ("p_m_src", ParamVal::U32(16)),
                ("p_m_out", ParamVal::U32(16)),
            ],
            vec![
                bf16_bytes(&a[..(16 * k) as usize]),
                bf16_bytes(&w[..(2 * n * k) as usize]),
                to_u32_bytes(&[0u32, 0, 0]),
                f32_bytes(&bias[..(2 * n) as usize]),
                f32_bytes(&residual),
                f32_bytes(&poison[..(16 * n) as usize]),
            ],
        );
        let out2 = read_f32s(&res2.buffers[5]);
        for i in 0..(16 * n) as usize {
            assert_eq!(out2[i], residual[i], "empty-group BiasResidualAdd mismatch at {i}");
        }
    }

    #[test]
    fn round_pre_act_behavioral_ptx_eval_dense_and_grouped_gmm() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, run_ptx_grid,
        };

        let base = base_stage4_req();
        let rbf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let (m, n, k) = (16usize, 16usize, 32usize);
        let mut a = vec![0.0f32; m * k];
        let mut b = vec![0.0f32; n * k];
        for r in 0..m {
            a[r * k] = 1.0;
            a[r * k + 1] = 1.0 / 256.0;
            a[r * k + 2] = 0.5;
            a[r * k + 3] = 1.0 / 256.0;
        }
        for c in 0..n {
            b[c * k] = if c < 8 { 1.0 } else { 1.5 };
            b[c * k + 1] = 0.875;
        }
        let g_f32 = 1.0f32 + (1.0 / 256.0) * 0.875;
        let u_f32 = 1.5f32 + (1.0 / 256.0) * 0.875;
        let g_r = rbf16(g_f32);
        let u_r = rbf16(u_f32);
        assert_ne!(g_f32, g_r);
        assert_ne!(u_f32, u_r);
        let want_rpa = rbf16(rbf16(g_r / (1.0 + (-g_r).exp())) * u_r);
        let want_raw = rbf16((g_f32 / (1.0 + (-g_f32).exp())) * u_f32);

        // 1. Dense `sm_80` SwiGLU BF16 with `round_pre_act=true` vs `false`.
        let dense_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::SwigluPacked,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            persistent: false,
            uses_pdl: false,
            accurate: true,
            ..base
        };
        let k_rpa = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm80,
            req: dense_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: true,
        })
        .unwrap();
        let k_raw = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm80,
            req: dense_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        assert_ne!(k_rpa.module.kernels[0].name, k_raw.module.kernels[0].name);
        let run_dense = |kern: &GeneratedKernel| -> Vec<f32> {
            let res = run_ptx_grid(
                &kern.ptx_text,
                [1, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_b", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * (n / 2) * 2]],
            );
            read_bf16s(&res.buffers[2])
        };
        let got_rpa = run_dense(&k_rpa);
        let got_raw = run_dense(&k_raw);
        assert_eq!(got_rpa[0], want_rpa);
        assert_eq!(got_raw[0], want_raw);
        assert_ne!(want_rpa, want_raw);

        // 2. Grouped `gmm` `sm_80` SwiGLU BF16 with `round_pre_act=true`.
        let gmm_rpa = emit_grouped_gmm_ptx(GroupedGemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                groups: 1,
                persistent: true,
                ..dense_req
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: true,
        })
        .unwrap();
        assert_ne!(gmm_rpa.module.kernels[0].name, k_rpa.module.kernels[0].name);
        let to_u32_bytes = |vals: &[u32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let gmm_res = run_ptx_grid(
            &gmm_rpa.ptx_text,
            [1, 1],
            gmm_rpa.threads_per_block,
            gmm_rpa.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_m_src", ParamVal::U32(m as u32)),
                ("p_m_out", ParamVal::U32(m as u32)),
            ],
            vec![
                bf16_bytes(&a),
                bf16_bytes(&b),
                to_u32_bytes(&[0u32, m as u32]),
                vec![0u8; m * (n / 2) * 2],
            ],
        );
        assert_eq!(read_bf16s(&gmm_res.buffers[3])[0], want_rpa);

        // 3. Reject `round_pre_act=true` on Plain epilogue, block-quant output, and GroupedTgmm.
        assert!(emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest { epilogue: GemmEpilogue::Plain, ..dense_req },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: true,
        })
        .is_err());
        assert!(emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::MxFp8,
                m: 128,
                n: 128,
                k: 64,
                ..dense_req
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: true,
        })
        .is_err());
        assert!(emit_grouped_tgmm_ptx(GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                epilogue: GemmEpilogue::Plain,
                output_dtype: GemmOutputDType::F32,
                groups: 2,
                persistent: true,
                ..dense_req
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: true,
        })
        .is_err());
    }

    #[test]
    fn behavioral_witness_blackwell_ws_tcgen05_ring_pipeline_persistent_wrap_and_v4_stores() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, run_ptx_grid,
        };

        // 1-SM persistent Blackwell `sm_100a` 256-thread 3-role `RingPipeline`:
        // 128x256x256 BF16 with tile 128x64x64, stages=3, tmem_turns=2 -> ONE CTA runs 4 tiles
        // × 4 K-steps = 16 K-steps, wrapping BOTH the 3-stage SMEM ring (>5×) and the 2-turn TMEM
        // ring (2×) with early `tmem_empty` release and coalesced `st.global.v4.b32` stores.
        let mut facts_1sm = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        facts_1sm.multiprocessors = 1;
        let req = GemmPlanRequest {
            m: 128,
            n: 256,
            k: 256,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_n: 64,
            requested_tile_k: 64,
            requested_stages: 3,
            ..base_stage4_req()
        };
        let plan = derive_gemm_plan(req, facts_1sm).unwrap();
        assert_eq!(plan.threads_per_block, 256);
        assert_eq!(plan.stages, 3);
        assert_eq!(plan.tmem_turns, 2);
        assert_eq!(plan.active_ctas, 1);

        let k = emit_stage4_gemm_ptx_with_facts(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm100a,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            facts_1sm,
        )
        .unwrap();
        assert_eq!(k.threads_per_block, 256);
        assert!(k.ptx_text.contains("st.global.v4.b32"));

        let (m, n, kk) = (128usize, 256usize, 256usize);
        let a: Vec<f32> = (0..m * kk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625)))
            .collect();
        let b: Vec<f32> = (0..n * kk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 5) % 15) as f32 - 7.0) * 0.0625)))
            .collect();
        let (box_m, box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);
        let res = run_ptx_grid(
            &k.ptx_text,
            [1, 1],
            k.threads_per_block,
            k.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 0,
                        rows: m as u32,
                        cols: kk as u32,
                        box_rows: box_m,
                        box_cols: plan.tile_k,
                        elem_bytes: 2,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: n as u32,
                        cols: kk as u32,
                        box_rows: box_n,
                        box_cols: plan.tile_k,
                        elem_bytes: 2,
                    },
                ),
                out_bound(&k, 2, m as u32, n as u32, 2),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(kk as u32)),
            ],
            vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 2]],
        );
        let got = read_bf16s(&res.buffers[2]);
        for r in [0usize, 31, 64, 95, 127] {
            for c in [0usize, 15, 63, 64, 127, 128, 191, 192, 255] {
                let mut acc = 0.0f32;
                for p in 0..kk {
                    acc += a[r * kk + p] * b[c * kk + p];
                }
                let want = bf16_to_f32(f32_to_bf16(acc));
                assert!(
                    (got[r * n + c] - want).abs() <= 1e-2,
                    "WS tcgen05 mismatch at ({r},{c}): got {} want {want}",
                    got[r * n + c]
                );
            }
        }

        // Block-scaled MXFP8 256-thread 3-role `RingPipeline` (`warps 6..7` stage 512 B `[32, 16]`
        // scale panels -> `warp 5` issues `tcgen05.cp.cta_group::1.32x128b.warpx4` + `tcgen05.mma`).
        let mx_req = GemmPlanRequest {
            m: 128,
            n: 128,
            k: 256,
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::BlockScaledMxFp8,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_n: 64,
            requested_tile_k: 128,
            requested_stages: 2,
            ..base_stage4_req()
        };
        let mx_plan = derive_gemm_plan(mx_req, facts_1sm).unwrap();
        assert_eq!(mx_plan.threads_per_block, 256);
        let mx_k = emit_stage4_gemm_ptx_with_facts(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm100a,
                req: mx_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            facts_1sm,
        )
        .unwrap();
        assert!(mx_k.ptx_text.contains("tcgen05.cp.cta_group::1.32x128b.warpx4"));
        let (mx_m, mx_n, mx_kk) = (128usize, 128usize, 256usize);
        let mx_a_bytes: Vec<u8> = (0..mx_m * mx_kk)
            .map(|i| [0x38u8, 0x3Cu8, 0x40u8, 0xB8u8][i % 4]) // 1.0, 1.5, 2.0, -1.0
            .collect();
        let mx_b_bytes: Vec<u8> = (0..mx_n * mx_kk)
            .map(|i| [0x38u8, 0x40u8, 0xBCu8, 0x3Cu8][(i * 3 + 1) % 4]) // 1.0, 2.0, -1.5, 1.5
            .collect();
        let mx_sfa: Vec<u8> = (0..mx_m * (mx_kk / 32))
            .map(|i| 0x7Eu8 + (i % 3) as u8) // 0.5, 1.0, 2.0
            .collect();
        let mx_sfb: Vec<u8> = (0..mx_n * (mx_kk / 32))
            .map(|i| 0x7Eu8 + ((i * 5 + 1) % 3) as u8)
            .collect();
        let (mx_bm, mx_bn) = derive_gemm_tma_box_mn(mx_plan, mx_req.epilogue);
        let mx_res = run_ptx_grid(
            &mx_k.ptx_text,
            [1, 1],
            mx_k.threads_per_block,
            mx_k.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Tma2d {
                        buf: 0,
                        rows: mx_m as u32,
                        cols: mx_kk as u32,
                        box_rows: mx_bm,
                        box_cols: mx_plan.tile_k,
                        elem_bytes: 1,
                    },
                ),
                (
                    "tmap_b",
                    ParamVal::Tma2d {
                        buf: 1,
                        rows: mx_n as u32,
                        cols: mx_kk as u32,
                        box_rows: mx_bn,
                        box_cols: mx_plan.tile_k,
                        elem_bytes: 1,
                    },
                ),
                ("p_sfa", ParamVal::Buf(2)),
                ("p_sfb", ParamVal::Buf(3)),
                out_bound(&mx_k, 4, mx_m as u32, mx_n as u32, 4),
                ("p_m", ParamVal::U32(mx_m as u32)),
                ("p_n", ParamVal::U32(mx_n as u32)),
                ("p_k", ParamVal::U32(mx_kk as u32)),
            ],
            vec![
                mx_a_bytes.clone(),
                mx_b_bytes.clone(),
                mx_sfa.clone(),
                mx_sfb.clone(),
                vec![0u8; mx_m * mx_n * 4],
            ],
        );
        let dec_e4m3 = |b: u8| -> f32 {
            let s = (b & 0x80) != 0;
            let e = ((b >> 3) & 0xF) as i32;
            let m = (b & 0x7) as f32;
            let v = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            if s { -v } else { v }
        };
        let dec_ue8m0 = |b: u8| f32::from_bits((b as u32) << 23);
        let mx_got = crate::codegen::machine::launch::read_f32s(&mx_res.buffers[4]);
        for r in [0usize, 31, 32, 64, 96, 127] {
            for c in [0usize, 31, 32, 63, 64, 95, 127] {
                let mut want = 0.0f32;
                for p in 0..mx_kk {
                    let sa = dec_ue8m0(mx_sfa[r * (mx_kk / 32) + p / 32]);
                    let sb = dec_ue8m0(mx_sfb[c * (mx_kk / 32) + p / 32]);
                    want += (dec_e4m3(mx_a_bytes[r * mx_kk + p]) * sa)
                        * (dec_e4m3(mx_b_bytes[c * mx_kk + p]) * sb);
                }
                assert!(
                    (mx_got[r * mx_n + c] - want).abs() <= 1e-2,
                    "WS tcgen05.cp MXFP8 mismatch at ({r},{c}): got {} want {want}",
                    mx_got[r * mx_n + c]
                );
            }
        }
    }

    #[test]
    fn behavioral_witness_skinny_block_m16_weight_only_mxfp8_grouped_gmm_plain_and_gated() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, run_ptx_grid,
            s32_bytes,
        };

        let dec_e4m3 = |b: u8| -> f32 {
            let s = (b & 0x80) != 0;
            let e = ((b >> 3) & 0xF) as i32;
            let m = (b & 0x7) as f32;
            let v = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            if s { -v } else { v }
        };
        let dec_ue8m0 = |b: u8| -> f32 {
            if b == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits((b as u32) << 23) }
        };

        // Test BOTH `sm_103a` (hardware `cvt.rn.f16x2.e4m3x2`) and `sm_80` (branchless decode)
        // with ragged skinny groups `[0, 3, 3, 11, 14]`, `M_out = 20` unrouted tail zero-fill,
        // `GatheredRows`, and `Bias` (plain) + `SwigluPacked` with `round_pre_act = true`.
        let (g, m_src, m_out, n_plain, kk) = (4usize, 18usize, 20usize, 64usize, 64usize);
        let offsets = [0i32, 3, 3, 11, 14];
        let gather: Vec<i32> = (0..m_out).map(|i| ((i * 5 + 1) % m_src) as i32).collect();
        let a: Vec<f32> = (0..m_src * kk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 2) % 13) as f32 - 6.0) * 0.125)))
            .collect();
        let w_codes: Vec<u8> = (0..g * n_plain * kk)
            .map(|i| [0x38u8, 0x3Cu8, 0x40u8, 0xB8u8, 0xBCu8][(i * 3 + 1) % 5])
            .collect();
        let w_scales: Vec<u8> = (0..g * n_plain * (kk / 32))
            .map(|i| [0x7Eu8, 0x7Fu8, 0x80u8][i % 3])
            .collect();
        let bias: Vec<f32> = (0..g * n_plain).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();

        for target_sm in [TargetSm::Sm103a, TargetSm::Sm80] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Bias,
                scale_mode: GemmScaleMode::WeightOnlyMxFp8,
                gather_mode: GemmGatherMode::GatheredRows,
                m: m_out as u32,
                n: n_plain as u32,
                k: kk as u32,
                groups: g as u32,
                persistent: true,
                uses_pdl: false,
                ..base_stage4_req()
            };
            let gspec = GroupedGemmSpec {
                target_sm,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let plan = super::grouped::plan_grouped_gmm_called(
                gspec,
                facts,
                super::grouped::GroupedCall::default(),
            )
            .unwrap()
            .launch_plan
            .unwrap();
            assert_eq!(plan.tile_m, 16);
            assert!(matches!(plan.tile_n, 32 | 64), "unexpected tile_n={}", plan.tile_n);
            let k = emit_grouped_gmm_ptx_with_facts(gspec, facts).unwrap();
            let res = run_ptx_grid(
                &k.ptx_text,
                [plan.active_ctas, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_sfb", ParamVal::Buf(3)),
                    ("p_gather", ParamVal::Buf(4)),
                    ("p_bias", ParamVal::Buf(5)),
                    ("p_out", ParamVal::Buf(6)),
                    ("p_groups", ParamVal::U32(g as u32)),
                    ("p_n", ParamVal::U32(n_plain as u32)),
                    ("p_k", ParamVal::U32(kk as u32)),
                    ("p_m_src", ParamVal::U32(m_src as u32)),
                    ("p_m_out", ParamVal::U32(m_out as u32)),
                ],
                vec![
                    bf16_bytes(&a),
                    w_codes.clone(),
                    s32_bytes(&offsets),
                    w_scales.clone(),
                    s32_bytes(&gather),
                    f32_bytes(&bias),
                    vec![0xAAu8; m_out * n_plain * 2],
                ],
            );
            let got = read_bf16s(&res.buffers[6]);
            for row in 0..m_out {
                let grp = (0..g).find(|&eg| (row as i32) >= offsets[eg] && (row as i32) < offsets[eg + 1]);
                for col in [0usize, 7, 15, 31, 48, 63] {
                    let want = match grp {
                        None => 0.0f32,
                        Some(eg) => {
                            let sr = gather[row] as usize;
                            let mut acc = 0.0f32;
                            for p in 0..kk {
                                let wv = dec_e4m3(w_codes[(eg * n_plain + col) * kk + p])
                                    * dec_ue8m0(w_scales[(eg * n_plain + col) * (kk / 32) + p / 32]);
                                let wq = bf16_to_f32(f32_to_bf16(wv));
                                acc += a[sr * kk + p] * wq;
                            }
                            bf16_to_f32(f32_to_bf16(acc + bias[eg * n_plain + col]))
                        }
                    };
                    assert!(
                        (got[row * n_plain + col] - want).abs() <= 1e-2,
                        "mxfp8_w {target_sm:?} mismatch at ({row},{col}): got {} want {want}",
                        got[row * n_plain + col]
                    );
                }
            }
        }
    }

    /// Weight-only NVFP4 MoE rows (`nvfp4_w`): BF16 activations a table gathers by K-major E2M1 codes, each 16 depths
    /// scaled by an E4M3 code, as each group's 16-row tiles take them, on a B300 and an A100: each output the reference
    /// product of the gathered rows by the weights made in BF16, unrouted rows zero.
    #[test]
    fn a_banked_gathered_gmm_of_many_groups_certifies_its_cached_rows_staging() {
        // 256 groups of a bank's matrices from `first`, their rows gathered and B lying `[K, N]`, on a B300: each
        // tile's gathered rows read once to shared memory and its pieces walked from there, every launch's copies
        // within the stage its protocol audit holds them to (`certify_kernel`).
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::GatheredRows,
            m: 512,
            n: 512,
            k: 2048,
            groups: 256,
            persistent: true,
            uses_pdl: false,
            ..base_stage4_req()
        };
        let banked = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req,
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            facts,
            GroupedCall { first: true, ..GroupedCall::default() },
        )
        .unwrap();
        assert!(banked.symbol.starts_with("rime_gmm_bf16_"), "{}", banked.symbol);
    }

    #[test]
    fn weight_only_nvfp4_grouped_gmm_matches_its_reference_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
        };
        let m_src = 20usize;
        let m_out = 28usize;
        let g = 3usize;
        let n_plain = 64usize;
        let kk = 64usize;
        let offsets = vec![0i32, 9, 9, 25];
        let gather: Vec<i32> = (0..m_out).map(|r| ((r * 7 + 3) % m_src) as i32).collect();
        let a: Vec<f32> = (0..m_src * kk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 5) % 19) as f32 - 9.0) * 0.125)))
            .collect();
        let e2m1_nibbles: Vec<u8> = (0..g * n_plain * kk).map(|i| ((i * 5 + 3) % 16) as u8).collect();
        let w_codes: Vec<u8> =
            e2m1_nibbles.as_chunks::<2>().0.iter().map(|&[lo, hi]| (lo & 0x0F) | ((hi & 0x0F) << 4)).collect();
        let w_scales: Vec<u8> = (0..g * n_plain * (kk / 16))
            .map(|i| [0x38u8, 0x3Cu8, 0x40u8, 0x34u8, 0x00u8][i % 5])
            .collect();

        for target_sm in [TargetSm::Sm103a, TargetSm::Sm80] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                gather_mode: GemmGatherMode::GatheredRows,
                m: m_out as u32,
                n: n_plain as u32,
                k: kk as u32,
                groups: g as u32,
                persistent: true,
                uses_pdl: false,
                ..base_stage4_req()
            };
            let plan = derive_gemm_plan(req, facts).unwrap();
            assert_eq!(plan.tile_m, 16);
            assert_eq!(plan.tile_n, 64);
            assert_eq!(plan.tile_k, 64);
            let k = emit_grouped_gmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                facts,
            )
            .unwrap();
            assert!(k.symbol.starts_with("rime_gmm_bf16_"), "{}", k.symbol);
            let res = run_ptx_grid(
                &k.ptx_text,
                [plan.active_ctas, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_sfb", ParamVal::Buf(3)),
                    ("p_gather", ParamVal::Buf(4)),
                    ("p_out", ParamVal::Buf(5)),
                    ("p_groups", ParamVal::U32(g as u32)),
                    ("p_n", ParamVal::U32(n_plain as u32)),
                    ("p_k", ParamVal::U32(kk as u32)),
                    ("p_m_src", ParamVal::U32(m_src as u32)),
                    ("p_m_out", ParamVal::U32(m_out as u32)),
                ],
                vec![
                    bf16_bytes(&a),
                    w_codes.clone(),
                    s32_bytes(&offsets),
                    w_scales.clone(),
                    s32_bytes(&gather),
                    vec![0xAAu8; m_out * n_plain * 4],
                ],
            );
            let got = read_f32s(&res.buffers[5]);
            for row in 0..m_out {
                let grp = (0..g).find(|&eg| (row as i32) >= offsets[eg] && (row as i32) < offsets[eg + 1]);
                for col in [0usize, 7, 15, 31, 48, 63] {
                    let want = match grp {
                        None => 0.0f32,
                        Some(eg) => {
                            let sr = gather[row] as usize;
                            let mut acc = 0.0f32;
                            for p in 0..kk {
                                let wv = e2m1(e2m1_nibbles[(eg * n_plain + col) * kk + p])
                                    * e4m3fn_to_f32(w_scales[(eg * n_plain + col) * (kk / 16) + p / 16]);
                                let wq = bf16_to_f32(f32_to_bf16(wv));
                                acc += a[sr * kk + p] * wq;
                            }
                            acc
                        }
                    };
                    assert!(
                        (got[row * n_plain + col] - want).abs() <= 1e-3,
                        "nvfp4_w {target_sm:?} mismatch at ({row},{col}): got {} want {want}",
                        got[row * n_plain + col]
                    );
                }
            }
        }
    }

    #[test]
    fn blackwell_tcgen05_weight_only_nvfp4_k128_sparse_gated_and_extreme_scales_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            bf16_to_f32, e4m3fn_to_f32, f32_to_bf16, read_bf16s, read_f32s,
        };
        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        facts.multiprocessors = 2;

        // 1. Plain `nvfp4_w` at `K = 128` (`tile_k = 128`), sparse `G = 128` experts (mostly empty,
        //    testing the SMEM prefix scan + 9-step branch-free binary search) + extreme E4M3 scales
        //    including subnormal `0x01` (`2^-9`) and max finite `0x7E` (`448.0`) + `GatheredRows`.
        let (g, m_src, m_out, n_plain, kk) = (128usize, 24usize, 26usize, 64usize, 128usize);
        let mut offsets = vec![0i32; g + 1];
        for i in 1..=g {
            offsets[i] = offsets[i - 1]
                + match i - 1 {
                    0 => 2,
                    17 => 5,
                    63 => 9,
                    127 => 6,
                    _ => 0,
                };
        }
        assert_eq!(offsets[g], 22);
        let gather: Vec<i32> = (0..m_out).map(|r| ((r * 5 + 1) % m_src) as i32).collect();
        let a: Vec<f32> = (0..m_src * kk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 15) as f32 - 7.0) * 0.0625)))
            .collect();
        let active_experts = [0usize, 17, 63, 127];
        let mut w_codes = vec![0u8; g * n_plain * (kk / 2)];
        let mut w_scales = vec![0u8; g * n_plain * (kk / 16)];
        let scale_palette = [0x01u8, 0x38, 0x3C, 0x7E, 0x00, 0x20, 0x58, 0x44];
        for &eg in &active_experts {
            for col in 0..n_plain {
                for p in 0..(kk / 2) {
                    let lo = ((eg * 3 + col * 5 + p * 7 + 1) % 16) as u8;
                    let hi = ((eg * 5 + col * 3 + p * 11 + 2) % 16) as u8;
                    w_codes[(eg * n_plain + col) * (kk / 2) + p] = lo | (hi << 4);
                }
                for kb in 0..(kk / 16) {
                    w_scales[(eg * n_plain + col) * (kk / 16) + kb] =
                        scale_palette[(eg + col + kb) % scale_palette.len()];
                }
            }
        }
        fn run_wo_gmm(
            target_sm: TargetSm,
            facts: NvidiaTargetFacts,
            req: GemmPlanRequest,
            round_pre_act: bool,
            inputs: (&[f32], Vec<u8>, &[i32], Vec<u8>),
            gather: Option<&[i32]>,
        ) -> (GeneratedKernel, GemmLaunchPlan, Vec<Vec<u8>>) {
            use crate::codegen::machine::launch::{ParamVal, bf16_bytes, run_ptx_grid, s32_bytes};
            let (a, w_codes, offsets, w_scales) = inputs;
            let gspec = GroupedGemmSpec {
                target_sm,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act,
            };
            let plan = super::grouped::plan_grouped_gmm_called(
                gspec,
                facts,
                super::grouped::GroupedCall::default(),
            )
            .unwrap()
            .launch_plan
            .unwrap();
            let kern = emit_grouped_gmm_ptx_with_facts(gspec, facts).unwrap();
            let out_cols = if req.epilogue.is_gated_packed() { req.n / 2 } else { req.n } as usize;
            let out_eb = req.output_dtype.element_bytes() as usize;
            let m_src = (a.len() / req.k as usize) as u32;
            let mut bufs = vec![bf16_bytes(a), w_codes, s32_bytes(offsets), w_scales];
            let mut params = vec![
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_sfb", ParamVal::Buf(3)),
            ];
            if let Some(g_idx) = gather {
                params.push(("p_gather", ParamVal::Buf(bufs.len())));
                bufs.push(s32_bytes(g_idx));
            }
            params.push(("p_out", ParamVal::Buf(bufs.len())));
            bufs.push(vec![0xAAu8; req.m as usize * out_cols * out_eb]);
            params.extend([
                ("p_groups", ParamVal::U32(req.groups)),
                ("p_n", ParamVal::U32(req.n)),
                ("p_k", ParamVal::U32(req.k)),
                ("p_m_src", ParamVal::U32(m_src)),
                ("p_m_out", ParamVal::U32(req.m)),
            ]);
            let res = run_ptx_grid(
                &kern.ptx_text,
                [plan.active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &params,
                bufs,
            );
            (kern, plan, res.buffers)
        }

        let req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            gather_mode: GemmGatherMode::GatheredRows,
            m: m_out as u32,
            n: n_plain as u32,
            k: kk as u32,
            groups: g as u32,
            persistent: true,
            uses_pdl: false,
            ..base_stage4_req()
        };
        let (k, plan, bufs) = run_wo_gmm(
            TargetSm::Sm103a, facts, req, false, (&a, w_codes, &offsets, w_scales.clone()), Some(&gather),
        );
        assert_eq!((plan.tile_m, plan.tile_n, plan.tile_k), (16, 64, 128));
        assert_eq!(plan.tmem_columns, 32);
        assert_eq!(plan.threads_per_block, super::plan::WEIGHT_ONLY_TCGEN05_THREADS);
        assert!(k.ptx_text.contains("tcgen05.mma.cta_group::1.kind::f16"));
        assert!(k.ptx_text.contains("cvt.rn.f16x2.e2m1x2"));
        assert!(!k.ptx_text.contains("mma.sync"));
        let got = read_f32s(&bufs[5]);
        for row in [0usize, 1, 2, 6, 7, 15, 16, 21, 22, 25] {
            let grp = (0..g).find(|&eg| (row as i32) >= offsets[eg] && (row as i32) < offsets[eg + 1]);
            for col in [0usize, 15, 31, 47, 63] {
                let want = match grp {
                    None => 0.0f32,
                    Some(eg) => {
                        let sr = gather[row] as usize;
                        let mut acc = 0.0f32;
                        for p in 0..kk {
                            let byte = bufs[1][(eg * n_plain + col) * (kk / 2) + p / 2];
                            let nib = if p % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                            let sc = e4m3fn_to_f32(w_scales[(eg * n_plain + col) * (kk / 16) + p / 16]);
                            let wq = bf16_to_f32(f32_to_bf16(e2m1(nib) * sc));
                            acc += a[sr * kk + p] * wq;
                        }
                        acc
                    }
                };
                let tol = 1e-2f32.max(want.abs() * 1e-3);
                assert!(
                    (got[row * n_plain + col] - want).abs() <= tol,
                    "tcgen05 nvfp4_w k128 mismatch at ({row},{col}): got {} want {want}",
                    got[row * n_plain + col]
                );
            }
        }

        // 2. SwiGLU gated `nvfp4_w` (`round_pre_act = true`, `tile_m = 32`, `N = 128` -> `ldo = 64`).
        let (gg, gm, gn, gk) = (2usize, 40usize, 128usize, 128usize);
        let goff = [0i32, 20, 38];
        let ga: Vec<f32> = (0..gm * gk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 11) as f32 - 5.0) * 0.1)))
            .collect();
        let gw_codes: Vec<u8> = (0..gg * gn * (gk / 2))
            .map(|i| (((i * 7 + 1) % 16) as u8) | ((((i * 11 + 3) % 16) as u8) << 4))
            .collect();
        let gw_scales: Vec<u8> = (0..gg * gn * (gk / 16))
            .map(|i| [0x38u8, 0x3Cu8, 0x34u8, 0x40u8][i % 4])
            .collect();
        let greq = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::SwigluPacked,
            scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            gather_mode: GemmGatherMode::None,
            m: gm as u32,
            n: gn as u32,
            k: gk as u32,
            groups: gg as u32,
            persistent: true,
            uses_pdl: false,
            ..base_stage4_req()
        };
        let (_, gplan, gbufs) = run_wo_gmm(
            TargetSm::Sm103a, facts, greq, true, (&ga, gw_codes.clone(), &goff, gw_scales.clone()), None,
        );
        assert_eq!((gplan.tile_m, gplan.tile_n, gplan.tile_k), (32, 64, 128));
        assert_eq!(gplan.tmem_columns, 64);
        let ggot = read_bf16s(&gbufs[4]);
        let ldo = gn / 2;
        for row in [0usize, 15, 19, 20, 35, 37, 38, 39] {
            let grp = (0..gg).find(|&eg| (row as i32) >= goff[eg] && (row as i32) < goff[eg + 1]);
            for col in [0usize, 15, 31, 32, 63] {
                let want = match grp {
                    None => 0.0f32,
                    Some(eg) => {
                        let dot_row = |w_r: usize| -> f32 {
                            let mut acc = 0.0f32;
                            for p in 0..gk {
                                let byte = gw_codes[(eg * gn + w_r) * (gk / 2) + p / 2];
                                let nib = if p % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                                let sc = e4m3fn_to_f32(gw_scales[(eg * gn + w_r) * (gk / 16) + p / 16]);
                                acc += ga[row * gk + p] * bf16_to_f32(f32_to_bf16(e2m1(nib) * sc));
                            }
                            acc
                        };
                        let gv = bf16_to_f32(f32_to_bf16(dot_row(col)));
                        let uv = bf16_to_f32(f32_to_bf16(dot_row(ldo + col)));
                        let silu_g = gv / (1.0 + (-gv).exp());
                        bf16_to_f32(f32_to_bf16(silu_g * uv))
                    }
                };
                let tol = 3e-2f32.max(want.abs() * 2e-2);
                assert!(
                    (ggot[row * ldo + col] - want).abs() <= tol,
                    "tcgen05 nvfp4_w swiglu mismatch at ({row},{col}): got {} want {want}",
                    ggot[row * ldo + col]
                );
            }
        }

        // 3. `mxfp8_w` with `tile_n = 128`, `K = 192` (`K % tile_k != 0`), `N = 96` (N tail inside tile),
        //    and `G = 1024` (proving exact dynamic SMEM prefix sizing with zero 512-group cap).
        let (mg, mm, mn, mk) = (1024usize, 18usize, 96usize, 192usize);
        let mut moff = vec![0i32; mg + 1];
        for g_idx in 0..mg {
            let add = match g_idx {
                0 => 5,
                512 => 7,
                1023 => 6,
                _ => 0,
            };
            moff[g_idx + 1] = moff[g_idx] + add;
        }
        assert_eq!(moff[mg], mm as i32);
        let ma: Vec<f32> = (0..mm * mk)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.0625)))
            .collect();
        let active_mx = [0usize, 512, 1023];
        let mut mw_codes = vec![0u8; mg * mn * mk];
        let mut mw_scales = vec![127u8; mg * mn * (mk / 32)];
        let code_palette = [0x38u8, 0x3C, 0xB8, 0x40, 0x34, 0xBC, 0x30, 0xB4];
        let ue8m0_palette = [126u8, 127, 128, 125];
        for &eg in &active_mx {
            for col in 0..mn {
                for p in 0..mk {
                    mw_codes[(eg * mn + col) * mk + p] =
                        code_palette[(eg + col * 3 + p * 5) % code_palette.len()];
                }
                for kb in 0..(mk / 32) {
                    mw_scales[(eg * mn + col) * (mk / 32) + kb] =
                        ue8m0_palette[(eg + col + kb) % ue8m0_palette.len()];
                }
            }
        }
        let mreq = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::WeightOnlyMxFp8,
            gather_mode: GemmGatherMode::None,
            m: mm as u32,
            n: mn as u32,
            k: mk as u32,
            groups: mg as u32,
            persistent: true,
            uses_pdl: false,
            requested_tile_n: 128,
            ..base_stage4_req()
        };
        let (mkern, mplan, mbufs) = run_wo_gmm(
            TargetSm::Sm103a, facts, mreq, false, (&ma, mw_codes.clone(), &moff, mw_scales.clone()), None,
        );
        assert_eq!((mplan.tile_m, mplan.tile_n, mplan.tile_k), (16, 128, 128));
        assert!(super::plan::is_weight_only_tcgen05(mreq, mplan));
        assert!(mkern.symbol.starts_with("rime_gmm_bf16_"), "{}", mkern.symbol);
        let m512 = plan_grouped_gmm_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest { groups: 512, ..mreq },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            facts,
        )
        .unwrap();
        assert_ne!(mkern.symbol, m512.kernel_name, "tcgen05 weight_only symbol must key on req.groups");

        // Joint (K, stages) selection on real B300 facts: wide prefill picks 64x128x64 x 3 stages
        // for 2 CTAs/SM, explicit requested_stages narrows auto K to fit, and explicit tile_k stays pinned.
        let b300_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let prefill_req = GemmPlanRequest {
            scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            m: 32_768,
            n: 3_072,
            k: 4_096,
            groups: 256,
            requested_tile_n: 0,
            ..mreq
        };
        let prefill_plan = derive_gemm_plan(prefill_req, b300_facts).unwrap();
        assert_eq!((prefill_plan.tile_m, prefill_plan.tile_n, prefill_plan.tile_k, prefill_plan.stages), (64, 128, 64, 3));
        assert_eq!(prefill_plan.threads_per_block, super::plan::WEIGHT_ONLY_TCGEN05_WIDE_THREADS);
        assert_eq!(
            super::plan::weight_only_tcgen05_plan_ep_and_packed(prefill_req, prefill_plan, b300_facts),
            (32, 5),
            "64x128x64 NVFP4 prefill must expand ep_rows to 32 while deriving exact 5-stage async packed-W ring at 2 CTAs/SM"
        );
        assert_eq!(prefill_plan.smem_bytes, 115_712);
        assert!(prefill_plan.active_ctas >= b300_facts.multiprocessors * 2);
        let pinned_s3 = derive_gemm_plan(
            GemmPlanRequest {
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_stages: 3,
                ..prefill_req
            },
            b300_facts,
        )
        .unwrap();
        assert_eq!((pinned_s3.tile_m, pinned_s3.tile_n, pinned_s3.tile_k, pinned_s3.stages), (128, 128, 64, 3));
        assert!(pinned_s3.active_ctas >= b300_facts.multiprocessors * 2);
        let pinned_k128_s3 = derive_gemm_plan(
            GemmPlanRequest {
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 128,
                requested_stages: 3,
                ..prefill_req
            },
            b300_facts,
        )
        .unwrap();
        assert_eq!(
            (pinned_k128_s3.tile_m, pinned_k128_s3.tile_n, pinned_k128_s3.tile_k, pinned_k128_s3.stages),
            (128, 128, 128, 3),
        );
        assert!(pinned_k128_s3.smem_bytes <= b300_facts.max_smem_bytes);
        assert_eq!(
            derive_gemm_plan(
                GemmPlanRequest {
                    requested_tile_m: 128,
                    requested_tile_n: 128,
                    requested_tile_k: 128,
                    requested_stages: 4,
                    ..prefill_req
                },
                b300_facts,
            ),
            Err(GemmPlanError::SmemBudgetExceeded),
        );

        // MXFP8 `tile_k=192` requires `ceil(192/128) = 2` scale quartets (4 full + 2 trailing blocks)
        // so products 4..5 read staged scales rather than unwritten TMEM slots.
        let mxfp8_k192_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::F8E4M3,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::BlockScaledMxFp8,
            gather_mode: GemmGatherMode::None,
            m: 32_768,
            n: 3_072,
            k: 4_096,
            groups: 256,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_k: 192,
            requested_stages: 5,
            ..base_stage4_req()
        };
        assert_eq!(super::plan::block_scale_sf_slots(mxfp8_k192_req, 192), 2);
        let mxfp8_k192_k = emit_grouped_gmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: mxfp8_k192_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            b300_facts,
        )
        .unwrap();
        assert_eq!(mxfp8_k192_k.formal_abi.tma_expectations.len(), 2);
        let mgot = read_f32s(&mbufs[4]);
        for row in [0usize, 4, 5, 11, 12, 17] {
            let eg = (0..mg).find(|&e| (row as i32) >= moff[e] && (row as i32) < moff[e + 1]).unwrap();
            for col in [0usize, 31, 63, 64, 95] {
                let mut want = 0.0f32;
                for p in 0..mk {
                    let c = e4m3fn_to_f32(mw_codes[(eg * mn + col) * mk + p]);
                    let s = f32::from_bits(u32::from(mw_scales[(eg * mn + col) * (mk / 32) + p / 32]) << 23);
                    let wq = bf16_to_f32(f32_to_bf16(c * s));
                    want += ma[row * mk + p] * wq;
                }
                let tol = 1e-2f32.max(want.abs() * 1e-3);
                assert!(
                    (mgot[row * mn + col] - want).abs() <= tol,
                    "tcgen05 mxfp8_w n128 k192 n96 g1024 mismatch at ({row},{col}): got {} want {want}",
                    mgot[row * mn + col]
                );
            }
        }

        // 3b. Packed-ring `div_ceil(K, tile_k)` with 64-element K tail (`M=16, N=128, K=192, tile_k=128, st2`)
        //     enables the 2-stage async packed ring and matches FP32 reference; non-tcgen05 weight-only
        //     planners (`Sm90a` MXFP8 and `Sm103a` pinned `tile_n=32`) preserve `AmpereAdaMmaSync` `exec_family`.
        let (tg, tm, tn, tk) = (2usize, 16usize, 128usize, 192usize);
        let toff = [0i32, 7, 16];
        // Exact dyadic inputs (`1/4 * 1/2 * 1/4 = 1/32` grid, <= 24/term, 192 terms -> exact in FP32)
        // varying across expert, column, and 64-element K slice so any missed pointer advance fails.
        let ta: Vec<f32> = (0..tm * tk)
            .map(|i| {
                let (r, p) = (i / tk, i % tk);
                (((r * 5 + p * 3 + (p / 64) * 7 + 1) % 9) as f32 - 4.0) * 0.25
            })
            .collect();
        let mut tw_codes = vec![0u8; tg * tn * (tk / 2)];
        let mut tw_scales = vec![0u8; tg * tn * (tk / 16)];
        let t_scale_palette = [0x38u8, 0x40, 0x30, 0x48, 0x3C, 0x28, 0x44];
        for eg in 0..tg {
            for col in 0..tn {
                for p in 0..(tk / 2) {
                    let ks = p / 32;
                    let lo = ((eg * 3 + col * 5 + ks * 7 + p * 3 + 1) % 16) as u8;
                    let hi = ((eg * 5 + col * 3 + ks * 11 + p * 5 + 2) % 16) as u8;
                    tw_codes[(eg * tn + col) * (tk / 2) + p] = lo | (hi << 4);
                }
                for kb in 0..(tk / 16) {
                    tw_scales[(eg * tn + col) * (tk / 16) + kb] =
                        t_scale_palette[(eg * 3 + col * 5 + kb) % t_scale_palette.len()];
                }
            }
        }
        let tail_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            gather_mode: GemmGatherMode::None,
            m: tm as u32,
            n: tn as u32,
            k: tk as u32,
            groups: tg as u32,
            persistent: true,
            uses_pdl: false,
            requested_tile_n: 128,
            requested_tile_k: 128,
            requested_stages: 2,
            ..base_stage4_req()
        };
        let (_, tplan, tbufs) = run_wo_gmm(
            TargetSm::Sm103a, facts, tail_req, false, (&ta, tw_codes.clone(), &toff, tw_scales.clone()), None,
        );
        assert_eq!((tplan.tile_n, tplan.tile_k, tplan.stages), (128, 128, 2));
        assert_eq!(
            super::plan::weight_only_tcgen05_plan_ep_and_packed(tail_req, tplan, facts).1,
            2,
            "K=192 tile_k=128 st2 must derive 2 packed-ring stages via div_ceil"
        );
        let tgot = read_f32s(&tbufs[4]);
        for row in 0..tm {
            let eg = (0..tg).find(|&e| (row as i32) >= toff[e] && (row as i32) < toff[e + 1]).unwrap();
            for col in 0..tn {
                let mut want = 0.0f32;
                for p in 0..tk {
                    let byte = tw_codes[(eg * tn + col) * (tk / 2) + p / 2];
                    let nib = if p % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let sc = e4m3fn_to_f32(tw_scales[(eg * tn + col) * (tk / 16) + p / 16]);
                    let wq = bf16_to_f32(f32_to_bf16(e2m1(nib) * sc));
                    want += ta[row * tk + p] * wq;
                }
                assert_eq!(
                    tgot[row * tn + col],
                    want,
                    "tcgen05 nvfp4_w packed-ring K=192 tail mismatch at ({row},{col})"
                );
            }
        }
        let sm90_wo_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm90_wo_plan = super::grouped::plan_grouped_gmm_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    scale_mode: GemmScaleMode::WeightOnlyMxFp8,
                    m: 128, n: 128, k: 128, groups: 2,
                    requested_tile_k: 0, requested_stages: 0,
                    ..tail_req
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            sm90_wo_facts,
        ).unwrap();
        assert_eq!(sm90_wo_plan.exec_family, NvidiaIsaFamily::AmpereAdaMmaSync);
        let sm103_n32_plan = super::grouped::plan_grouped_gmm_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    m: 128, n: 128, k: 128, groups: 2,
                    requested_tile_n: 32, requested_tile_k: 0, requested_stages: 0,
                    ..tail_req
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            b300_facts,
        ).unwrap();
        assert_eq!(sm103_n32_plan.exec_family, NvidiaIsaFamily::AmpereAdaMmaSync);
        // Narrow-slack (10 KiB) 1-CTA F32 dense GEMM with `has_b_column_scales` (`128x160x128 st3`)
        // must keep the 16-col (64 B) drain chunk so hardware 2D TMA store stays enabled.
        let narrow_tma_plan = plan_stage4_gemm_with_facts(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::Dense,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None,
                    m: 128, n: 160, k: 256, persistent: true, uses_pdl: false,
                    requested_tile_m: 128, requested_tile_n: 160, requested_tile_k: 128,
                    requested_stages: 3, requested_splits: 1,
                    ..base_stage4_req()
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales {
                    has_b_column_scales: true,
                    ..GemmEpilogueScales::default()
                },
                input_tiled_scales: false,
                round_pre_act: false,
            },
            b300_facts,
        )
        .unwrap();
        assert_eq!(narrow_tma_plan.formal_abi.tma_expectations.len(), 3);
        assert_eq!(narrow_tma_plan.formal_abi.tma_expectations[2].box_dim[0], 16);

        // 4. `sm_120a` `mma.sync` `nvfp4_w` uses HW `cvt.rn.f16x2.e2m1x2` + `2^112` lift (facts.supports_fp4).
        let mut sm120_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm120a).unwrap();
        sm120_facts.multiprocessors = 2;
        let sreq = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            gather_mode: GemmGatherMode::None,
            m: 16,
            n: 64,
            k: 64,
            groups: 2,
            persistent: true,
            uses_pdl: false,
            ..base_stage4_req()
        };
        let soff = [0i32, 9, 16];
        let sa: Vec<f32> = (0..16 * 64)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 11) as f32 - 5.0) * 0.125)))
            .collect();
        let sw_codes: Vec<u8> = (0..2 * 64 * 32)
            .map(|i| (((i * 5 + 1) % 16) as u8) | ((((i * 7 + 2) % 16) as u8) << 4))
            .collect();
        let sw_scales: Vec<u8> = (0..2 * 64 * 4)
            .map(|i| [0x38u8, 0x3C, 0x40, 0x30][i % 4])
            .collect();
        let (skern, _, sbufs) = run_wo_gmm(
            TargetSm::Sm120a, sm120_facts, sreq, false, (&sa, sw_codes.clone(), &soff, sw_scales.clone()), None,
        );
        assert!(skern.ptx_text.contains("cvt.rn.f16x2.e2m1x2"));
        assert!(!skern.ptx_text.contains("0f43800000"));
        let sgot = read_f32s(&sbufs[4]);
        for row in [0usize, 8, 9, 15] {
            let eg = if row < 9 { 0usize } else { 1 };
            for col in [0usize, 15, 31, 63] {
                let mut want = 0.0f32;
                for p in 0..64 {
                    let byte = sw_codes[(eg * 64 + col) * 32 + p / 2];
                    let nib = if p % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let sc = e4m3fn_to_f32(sw_scales[(eg * 64 + col) * 4 + p / 16]);
                    want += sa[row * 64 + p] * bf16_to_f32(f32_to_bf16(e2m1(nib) * sc));
                }
                let tol = 1e-2f32.max(want.abs() * 1e-3);
                assert!(
                    (sgot[row * 64 + col] - want).abs() <= tol,
                    "sm120a hw e2m1 mismatch at ({row},{col}): got {} want {want}",
                    sgot[row * 64 + col]
                );
            }
        }

        // 5. Parted `b_parts == 2` NVFP4 `SwigluPacked` (`K = 256` -> 2 K-steps exercising cross-K-step
        //    double-buffered W prefetch + `tile_n = 128`, 4 passes) with per-group `[G]` epilogue scale
        //    hook (`silu(g * gs[grp]) * (u * us[grp])`) via 128-bit `can_vec16` + `Hooked::hold`.
        {
            use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index, Unary};
            use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, run_ptx_grid, s32_bytes};

            let mut hb = Builder::new(2);
            let l_g = hb.lane(0).unwrap();
            let l_u = hb.lane(1).unwrap();
            let idx_g = Index { group: true, row: Axis::Broadcast, col: Axis::Broadcast };
            let sg = hb.side(Dtype::F32, idx_g).unwrap();
            let su = hb.side(Dtype::F32, idx_g).unwrap();
            let g_sc = hb.binary(Binary::Mul, l_g, sg).unwrap();
            let u_sc = hb.binary(Binary::Mul, l_u, su).unwrap();
            let act_g = hb.unary(Unary::Silu, g_sc).unwrap();
            let out_v = hb.binary(Binary::Mul, act_g, u_sc).unwrap();
            hb.output(out_v, Dtype::Bf16).unwrap();
            let hook_prog = hb.finish().unwrap();

            let (pg, pm, pn_half, pk) = (2usize, 20usize, 64usize, 256usize);
            let poff = [0i32, 9, 18];
            let pa: Vec<f32> = (0..pm * pk)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.0625)))
                .collect();
            let pw0_codes: Vec<u8> = (0..pg * pn_half * (pk / 2))
                .map(|i| {
                    let row = i / (pk / 2);
                    let kb = i % (pk / 2);
                    let lo = ((kb * 3 + row * 5 + (kb >> 5) * 7 + 1) % 16) as u8;
                    let hi = ((kb * 7 + row * 11 + (kb >> 5) * 13 + 2) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let pw1_codes: Vec<u8> = (0..pg * pn_half * (pk / 2))
                .map(|i| {
                    let row = i / (pk / 2);
                    let kb = i % (pk / 2);
                    let lo = ((kb * 11 + row * 7 + (kb >> 5) * 5 + 3) % 16) as u8;
                    let hi = ((kb * 5 + row * 13 + (kb >> 5) * 3 + 4) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let sc_tbl = [0x34u8, 0x38u8, 0x3Cu8, 0x40u8, 0x36u8, 0x3Au8, 0x3Eu8];
            let ps0: Vec<u8> = (0..pg * pn_half * (pk / 16))
                .map(|i| {
                    let row = i / (pk / 16);
                    let ks = i % (pk / 16);
                    sc_tbl[(ks * 3 + row * 5 + (ks >> 2) * 3) % sc_tbl.len()]
                })
                .collect();
            let ps1: Vec<u8> = (0..pg * pn_half * (pk / 16))
                .map(|i| {
                    let row = i / (pk / 16);
                    let ks = i % (pk / 16);
                    sc_tbl[(ks * 5 + row * 3 + (ks >> 2) * 4 + 1) % sc_tbl.len()]
                })
                .collect();
            assert_ne!(&ps0[0..4], &ps0[4..8]);
            assert_ne!(&ps0[0..8], &ps0[8..16]);
            assert_ne!(&ps1[0..4], &ps1[4..8]);
            assert_ne!(&ps1[0..8], &ps1[8..16]);
            let g_fac = [0.75f32, 1.25f32];
            let u_fac = [1.5f32, 0.5f32];

            for req_tk in [128u32, 64u32] {
                let preq = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::SwigluPacked,
                    scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                    gather_mode: GemmGatherMode::None,
                    m: pm as u32,
                    n: (pn_half * 2) as u32,
                    k: pk as u32,
                    groups: pg as u32,
                    persistent: true,
                    uses_pdl: false,
                    requested_tile_n: 128,
                    requested_tile_k: req_tk,
                    ..base_stage4_req()
                };
                let pspec = GroupedGemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req: preq,
                    b_kn: false,
                    b_parts: 2,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                let pcall = GroupedCall {
                    hooks: Hooks { epilogue: Some(&hook_prog), a: None, b: None },
                    first: false,
                    scatter: false,
                    shared_matrix: false,
                };
                let pplan = plan_grouped_gmm_called(pspec, facts, pcall).unwrap().launch_plan.unwrap();
                assert_eq!((pplan.tile_m, pplan.tile_n, pplan.tile_k), (16, 128, req_tk));
                let (_, p_packed) = super::plan::weight_only_tcgen05_plan_ep_and_packed(preq, pplan, facts);
                let pkern = emit_grouped_gmm_ptx_called(pspec, facts, pcall).unwrap();
                if p_packed >= 2 {
                    assert!(pkern.ptx_text.contains("cp.async.cg.shared.global"));
                } else {
                    assert!(pkern.ptx_text.contains("ld.global.u16"));
                }
                assert!(pkern.ptx_text.contains("st.global.v4.b32"));
                let pbufs = run_ptx_grid(
                    &pkern.ptx_text,
                    [pplan.active_ctas, 1],
                    pkern.threads_per_block,
                    pkern.smem_bytes,
                    &[
                        ("p_a", ParamVal::Buf(0)),
                        ("p_w", ParamVal::Buf(1)),
                        ("p_w1", ParamVal::Buf(2)),
                        ("p_offsets", ParamVal::Buf(3)),
                        ("p_sfb", ParamVal::Buf(4)),
                        ("p_sfb1", ParamVal::Buf(5)),
                        ("p_out", ParamVal::Buf(6)),
                        ("p_groups", ParamVal::U32(pg as u32)),
                        ("p_n", ParamVal::U32(pn_half as u32)),
                        ("p_k", ParamVal::U32(pk as u32)),
                        ("p_m_src", ParamVal::U32(pm as u32)),
                        ("p_m_out", ParamVal::U32(pm as u32)),
                        ("p_hook_s0", ParamVal::Buf(7)),
                        ("p_hook_s1", ParamVal::Buf(8)),
                    ],
                    vec![
                        bf16_bytes(&pa),
                        pw0_codes.clone(),
                        pw1_codes.clone(),
                        s32_bytes(&poff),
                        ps0.clone(),
                        ps1.clone(),
                        vec![0xFFu8; pm * pn_half * 2],
                        f32_bytes(&g_fac),
                        f32_bytes(&u_fac),
                    ],
                );
                let pgot = read_bf16s(&pbufs.buffers[6]);
                for row in [0usize, 8, 9, 17, 18, 19] {
                    let grp = (0..pg).find(|&eg| (row as i32) >= poff[eg] && (row as i32) < poff[eg + 1]);
                    for col in [0usize, 7, 15, 31, 32, 63] {
                        let want = match grp {
                            None => 0.0f32,
                            Some(eg) => {
                                let dot = |codes: &[u8], scales: &[u8]| -> f32 {
                                    let mut acc = 0.0f32;
                                    for p in 0..pk {
                                        let byte = codes[(eg * pn_half + col) * (pk / 2) + p / 2];
                                        let nib = if p % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                                        let sc = e4m3fn_to_f32(scales[(eg * pn_half + col) * (pk / 16) + p / 16]);
                                        acc += pa[row * pk + p] * bf16_to_f32(f32_to_bf16(e2m1(nib) * sc));
                                    }
                                    acc
                                };
                                let gv = dot(&pw0_codes, &ps0) * g_fac[eg];
                                let uv = dot(&pw1_codes, &ps1) * u_fac[eg];
                                let silu_g = gv / (1.0 + (-gv).exp());
                                bf16_to_f32(f32_to_bf16(silu_g * uv))
                            }
                        };
                        let tol = 3e-2f32.max(want.abs() * 2e-2);
                        assert!(
                            (pgot[row * pn_half + col] - want).abs() <= tol,
                            "parted hooked nvfp4_w k={req_tk} mismatch at ({row},{col}): got {} want {want}",
                            pgot[row * pn_half + col]
                        );
                    }
                }
            }
        }
    }

    fn mcast_stage4_spec(
        target_sm: TargetSm,
        (m, n, k): (u32, u32, u32),
        (tm, tn, splits): (u32, u32, u32),
        (out_dt, ep, b_kn): (GemmOutputDType, GemmEpilogue, bool),
    ) -> Stage4GemmSpec {
        Stage4GemmSpec {
            target_sm,
            req: GemmPlanRequest {
                output_dtype: out_dt,
                epilogue: ep,
                m,
                n,
                k,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: 64,
                requested_splits: splits,
                ..base_stage4_req()
            },
            b_kn,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        }
    }

    fn eval_dense_cluster_mcast_case(
        label: &str,
        spec: Stage4GemmSpec,
        facts: NvidiaTargetFacts,
        want_cluster: (u32, bool),
        sample_rows: &[usize],
        sample_cols: &[usize],
    ) {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };

        let draw = |rows: usize, cols: usize, salt: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for c in 0..cols {
                    let v = (((r * 7 + c * 3 + salt * 5 + 1) % 17) as f32 - 8.0) * 0.125;
                    out.push(bf16_to_f32(f32_to_bf16(v)));
                }
            }
            out
        };
        let (m, n, k) = (spec.req.m as usize, spec.req.n as usize, spec.req.k as usize);
        let plan = plan_stage4_gemm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
        assert_eq!((plan.cluster_ctas, plan.uses_cta_group_2), want_cluster, "{label}: {plan:?}");
        let kernel = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
        assert_eq!(kernel.formal_abi.required_cluster, [want_cluster.0, 1, 1], "{label}");

        let a = draw(m, k, 5);
        let b = draw(n, k, 11);
        let is_swiglu = spec.req.epilogue.is_gated_packed();
        let out_n = if is_swiglu { n / 2 } else { n };
        let out_eb = spec.req.output_dtype.element_bytes() as usize;
        let b_bytes = if spec.b_kn {
            let mut b_t = vec![0.0f32; k * n];
            for col in 0..n {
                for p in 0..k {
                    b_t[p * n + col] = b[col * k + p];
                }
            }
            bf16_bytes(&b_t)
        } else {
            bf16_bytes(&b)
        };
        let make_tma = |buf: usize, rows: u32, cols: u32, eb: u32, param: &str| {
            let idx = kernel.module.kernels[0].params.iter().position(|p| p.name == param).unwrap();
            let exp = kernel.formal_abi.tma_expectations.iter().find(|e| usize::from(e.param_index) == idx).unwrap();
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d {
                    buf, rows, cols, box_rows: exp.box_dim[1], box_cols: exp.box_dim[0], elem_bytes: eb,
                }),
                exp.swizzle,
            )
        };
        let a_map = make_tma(0, m as u32, k as u32, 2, "tmap_a");
        let b_map = if spec.b_kn {
            make_tma(1, k as u32, n as u32, 2, "tmap_b")
        } else {
            make_tma(1, n as u32, k as u32, 2, "tmap_b")
        };
        let has_tmap_out = kernel.module.kernels[0].params.iter().any(|p| p.name == "tmap_out");
        let out_param = if has_tmap_out {
            ("tmap_out", ParamVal::Writable(Box::new(make_tma(2, m as u32, out_n as u32, out_eb as u32, "tmap_out"))))
        } else {
            ("p_out", ParamVal::Buf(2))
        };
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [plan.active_ctas, 1],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &[
                ("tmap_a", a_map),
                ("tmap_b", b_map),
                out_param,
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ],
            vec![bf16_bytes(&a), b_bytes, vec![0u8; m * out_n * out_eb]],
        );
        for &r in sample_rows.iter().filter(|&&r| r < m) {
            for &c in sample_cols.iter().filter(|&&c| c < out_n) {
                let dot = |col: usize| -> f32 { (0..k).map(|p| a[r * k + p] * b[col * k + p]).sum() };
                let want = if is_swiglu {
                    let g = dot(c);
                    let u = dot(out_n + c);
                    (g / (1.0 + (-g).exp())) * u
                } else {
                    dot(c)
                };
                let got = match spec.req.output_dtype {
                    GemmOutputDType::F32 => read_f32s(&res.buffers[2])[r * out_n + c],
                    _ => read_bf16s(&res.buffers[2])[r * out_n + c],
                };
                let tol = 3e-2f32.max(want.abs() * 2e-2);
                assert!((got - want).abs() <= tol, "{label} mismatch at ({r},{c}): got {got} want {want}");
            }
        }
    }

    /// Behavioral multi-CTA cluster PTX eval + CM02 pricing witness for Hopper `2×1` TMA cluster
    /// multicast (`tile_m = 256, cluster_ctas = 2, uses_cta_group_2 = false`): K-minor & N-minor
    /// (`b_kn`), odd M (`300`) + non-tile N (`144`) OOB clipping, SwiGLU, F32 `dense_split_k`,
    /// hooked-A residual-RMS prologue (`a_uses_tma = false, b_uses_tma = true`), and H100 CM02
    /// selection on `256 × 4096 × 4096`.
    #[test]
    fn hopper_2x1_cluster_multicast_behavioral_ptx_eval() {
        use crate::codegen::hooks as hk;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, run_ptx_grid,
        };
        use crate::codegen::tma::BufferDType;

        let draw = |rows: usize, cols: usize, salt: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for c in 0..cols {
                    let v = (((r * 7 + c * 3 + salt * 5 + 1) % 17) as f32 - 8.0) * 0.125;
                    out.push(bf16_to_f32(f32_to_bf16(v)));
                }
            }
            out
        };
        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        facts.multiprocessors = 4;

        // 1. K-minor (with ring wrap: 4 K-steps over 2 stages), `b_kn`, odd M=300 / non-tile N=144, SwiGLU, and F32 Split-K.
        for (label, m, n, k, out_dt, ep, b_kn, splits, req_stages) in [
            ("kminor_256_wrap", 256u32, 128u32, 256u32, GemmOutputDType::Bf16, GemmEpilogue::Plain, false, 1u32, 2u32),
            ("bkn_256", 256, 128, 128, GemmOutputDType::Bf16, GemmEpilogue::Plain, true, 1, 0),
            ("odd_m300_n144", 300, 144, 128, GemmOutputDType::Bf16, GemmEpilogue::Plain, false, 1, 0),
            ("swiglu_256", 256, 128, 128, GemmOutputDType::Bf16, GemmEpilogue::SwigluPacked, false, 1, 0),
            ("splitk_f32", 256, 128, 256, GemmOutputDType::F32, GemmEpilogue::Plain, false, 2, 0),
        ] {
            let mut spec = mcast_stage4_spec(TargetSm::Sm90a, (m, n, k), (256, 128, splits), (out_dt, ep, b_kn));
            spec.req.requested_stages = req_stages;
            let out_n = if ep.is_gated_packed() { (n / 2) as usize } else { n as usize };
            eval_dense_cluster_mcast_case(
                label, spec, facts, (2, false),
                &[0, 63, 127, 128, 191, 255, m as usize - 1],
                &[0, 15, 31, 63, out_n - 1],
            );
        }

        // 2. Hooked-A residual RMS prologue (`a_uses_tma = false, b_uses_tma = true`) with 2×1 B multicast.
        let rms_a = {
            let mut b = hk::Builder::new(1);
            let x = b.lane(0).unwrap();
            let inv = b.side(hk::Dtype::F32, hk::Index::ROW).unwrap();
            let w = b.side(hk::Dtype::F32, hk::Index::COL).unwrap();
            let one = b.constant(1.0).unwrap();
            let wp1 = b.binary(hk::Binary::Add, w, one).unwrap();
            let xn = b.binary(hk::Binary::Mul, x, inv).unwrap();
            let y = b.binary(hk::Binary::Mul, xn, wp1).unwrap();
            b.output(y, hk::Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let (hm, hn, hk_dim) = (256usize, 128usize, 128usize);
        let ha = draw(hm, hk_dim, 13);
        let hb = draw(hn, hk_dim, 17);
        let hinv: Vec<f32> = (0..hm).map(|r| 0.5 + ((r % 7) as f32) * 0.1).collect();
        let hw: Vec<f32> = (0..hk_dim).map(|c| ((c % 5) as f32 - 2.0) * 0.1).collect();
        let hspec = Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                m: hm as u32,
                n: hn as u32,
                k: hk_dim as u32,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 256,
                requested_tile_n: 128,
                requested_tile_k: 64,
                ..base_stage4_req()
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let hooks = Hooks {
            a: Some(crate::codegen::gemm::hooked::Read {
                stored: crate::codegen::gemm::hooked::Stored::Elements(MmaDType::Bf16),
                program: &rms_a,
            }),
            ..Hooks::default()
        };
        let tma_param = |kern: &GeneratedKernel,
                         name: &str,
                         buf: usize,
                         rows: usize,
                         cols: usize,
                         elem_bytes: u32,
                         writable: bool| {
            let idx = kern.module.kernels[0].params.iter().position(|p| p.name == name).unwrap();
            let exp = kern
                .formal_abi
                .tma_expectations
                .iter()
                .find(|e| usize::from(e.param_index) == idx)
                .unwrap();
            let swz = ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d {
                    buf,
                    rows: rows as u32,
                    cols: cols as u32,
                    box_rows: exp.box_dim[1],
                    box_cols: exp.box_dim[0],
                    elem_bytes,
                }),
                exp.swizzle,
            );
            if writable { ParamVal::Writable(Box::new(swz)) } else { swz }
        };
        let hkern = emit_stage4_gemm_ptx_hooked(hspec, facts, hooks).unwrap();
        assert_eq!(hkern.formal_abi.required_cluster, [2, 1, 1]);
        let side_names: Vec<String> = hkern.module.kernels[0]
            .params
            .iter()
            .filter(|p| p.name.starts_with("p_hook_a"))
            .map(|p| p.name.clone())
            .collect();
        assert_eq!(side_names.len(), 2);
        let hres = run_ptx_grid(
            &hkern.ptx_text,
            [facts.multiprocessors, 1],
            hkern.threads_per_block,
            hkern.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("tmap_b", tma_param(&hkern, "tmap_b", 1, hn, hk_dim, 2, false)),
                ("tmap_out", tma_param(&hkern, "tmap_out", 2, hm, hn, 2, true)),
                ("p_m", ParamVal::U32(hm as u32)),
                ("p_n", ParamVal::U32(hn as u32)),
                ("p_k", ParamVal::U32(hk_dim as u32)),
                (side_names[0].as_str(), ParamVal::Buf(3)),
                (side_names[1].as_str(), ParamVal::Buf(4)),
            ],
            vec![
                bf16_bytes(&ha),
                bf16_bytes(&hb),
                vec![0u8; hm * hn * 2],
                f32_bytes(&hinv),
                f32_bytes(&hw),
            ],
        );
        let hgot = read_bf16s(&hres.buffers[2]);
        for r in [0usize, 63, 128, 255] {
            for c in [0usize, 31, 64, 127] {
                let want: f32 = (0..hk_dim)
                    .map(|p| {
                        let ax = bf16_to_f32(f32_to_bf16(ha[r * hk_dim + p] * hinv[r] * (hw[p] + 1.0)));
                        ax * hb[c * hk_dim + p]
                    })
                    .sum();
                let tol = 3e-2f32.max(want.abs() * 2e-2);
                assert!(
                    (hgot[r * hn + c] - want).abs() <= tol,
                    "hopper 2x1 mcast hooked-A mismatch at ({r},{c}): got {} want {want}",
                    hgot[r * hn + c]
                );
            }
        }

        // 3. Verify H100 CM02 keeps pipelined `stages >= 3` across C128..large-M shapes, keeping
        //    `cl = 1` when `M < 256` and admitting first-pass `2×1` cluster multicast only at `M >= 256`,
        //    and certify leader-only non-peer-sliced `2×1` multicast (`b_kn=true, N=64, K=776, st=3`)
        //    under full protocol + PTX emulator verification (no mbarrier phase-lap race).
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let _ = BufferDType::Bf16;
        for (m, n, k) in [
            (128u32, 4096u32, 4096u32),
            (256, 4096, 4096),
            (256, 6144, 4096),
            (256, 24576, 4096),
            (8448, 24576, 4096),
        ] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                m,
                n,
                k,
                persistent: true,
                uses_pdl: false,
                ..base_stage4_req()
            };
            let (_, plan, _) = crate::codegen::cost::cheapest_gemm_request_for_layout(
                req,
                &h100,
                (true, 1),
                GemmReads::NONE,
                |_, _| Ok(()),
            )
            .unwrap();
            assert!(
                plan.stages >= 3 && (plan.cluster_ctas == 1 || (m >= 256 && plan.cluster_ctas == 2 && plan.tile_m == 256)),
                "H100 CM02 must keep stages>=3 and cl=1 for M<256 (2x1 mcast only for M>=256) on {m}x{n}x{k}: got {plan:?}"
            );
        }
        {
            let mut f2 = h100;
            f2.multiprocessors = 2;
            let (lm, lk, ln) = (256usize, 776usize, 64usize);
            let lspec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    m: lm as u32,
                    n: ln as u32,
                    k: lk as u32,
                    output_dtype: GemmOutputDType::F32,
                    persistent: true,
                    uses_pdl: false,
                    requested_tile_m: 256,
                    requested_tile_n: 64,
                    requested_tile_k: 192,
                    requested_stages: 3,
                    ..base_stage4_req()
                },
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let lkern = emit_stage4_gemm_ptx_with_facts(lspec, f2)
                .expect("leader-only non-peer-sliced Hopper 2x1 b_kn N=64 multicast must certify");
            assert_eq!(lkern.formal_abi.required_cluster, [2, 1, 1]);
            let la: Vec<f32> = (0..lm * lk).map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.125).collect();
            let lb: Vec<f32> = (0..lk * ln).map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) * 0.125).collect();
            let lres = run_ptx_grid(
                &lkern.ptx_text,
                [2, 1],
                lkern.threads_per_block,
                lkern.smem_bytes,
                &[
                    ("tmap_a", tma_param(&lkern, "tmap_a", 0, lm, lk, 2, false)),
                    ("tmap_b", tma_param(&lkern, "tmap_b", 1, lk, ln, 2, false)),
                    ("tmap_out", tma_param(&lkern, "tmap_out", 2, lm, ln, 4, true)),
                    ("p_m", ParamVal::U32(lm as u32)),
                    ("p_n", ParamVal::U32(ln as u32)),
                    ("p_k", ParamVal::U32(lk as u32)),
                ],
                vec![bf16_bytes(&la), bf16_bytes(&lb), vec![0u8; lm * ln * 4]],
            );
            let lgot = crate::codegen::machine::launch::read_f32s(&lres.buffers[2]);
            for r in [0usize, 63, 127, 128, 191, 255] {
                for c in [0usize, 15, 32, 63] {
                    let want: f32 = (0..lk).map(|p| bf16_to_f32(f32_to_bf16(la[r * lk + p])) * bf16_to_f32(f32_to_bf16(lb[p * ln + c]))).sum();
                    assert!((lgot[r * ln + c] - want).abs() <= 1e-2 * want.abs().max(1.0), "leader-only 2x1 b_kn mismatch ({r},{c}): got {} want {want}", lgot[r * ln + c]);
                }
            }
        }
        // 4. Legacy non-persistent `emit_gemm_ptx` on Hopper with `cluster_ctas = 2` keeps independent
        //    128-row A boxes (`check_transactions` passes with 32,768 B TMA tx).
        let legacy_hopper = emit_gemm_ptx(&GemmCodegenSpec {
            symbol: "legacy_hopper_cl2".into(),
            target_sm: TargetSm::Sm90a,
            dtype: MmaDType::Bf16,
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            swizzle: SwizzleMode::B128,
        })
        .expect("legacy non-persistent Hopper cluster_ctas=2 must pass certification");
        assert_eq!(legacy_hopper.formal_abi.required_cluster, [2, 1, 1]);
        assert_eq!(legacy_hopper.formal_abi.tma_expectations[0].box_dim[1], 128);

        // 5. Blackwell `tcgen05` weight-only uses scalar parity (no 32-bit mask), so 33 stages
        //    fits exact SMEM (`174,080 B <= 232,448 B`) without a 32-stage cap.
        let b300_wo = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let wo33_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            gather_mode: GemmGatherMode::None,
            m: 128,
            n: 256,
            k: 256,
            groups: 8,
            requested_tile_m: 16,
            requested_tile_n: 64,
            requested_tile_k: 32,
            requested_stages: 33,
            ..base_stage4_req()
        };
        let wo33 = derive_gemm_plan(wo33_req, b300_wo).expect("33-stage weight-only must fit exact SMEM");
        assert_eq!(wo33.stages, 33);
        assert!(wo33.smem_bytes <= b300_wo.max_smem_bytes);
    }

    /// B300 (`sm_103a`, 148 SMs) CM02 regression witness across decode and large-M prefill/admission
    /// shapes: cluster stays `cta_group` (`<= 2`), large-M picks wide `tile_n >= 128`, and MMA
    /// K-depth calibration prevents narrow-N / deep-K (`tile_k > 128`) tile collapse.
    #[test]
    fn b300_large_m_and_decode_cm02_plans_stay_wide_and_unclustered() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (m, k, n, b_kn, min_tn) in [
            (64u32, 12288u32, 4096u32, true, 32u32),
            (256, 4096, 6144, true, 64),
            (256, 4096, 24576, true, 128),
            (4160, 4096, 4096, true, 128),
            (8256, 12288, 4096, true, 128),
            (16448, 4096, 4096, true, 128),
            (16448, 4096, 6144, true, 128),
            (16448, 4096, 24576, false, 128),
        ] {
            let req = GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                m, n, k,
                persistent: true,
                uses_pdl: false,
                ..base_stage4_req()
            };
            let (_, plan, _) = crate::codegen::cost::cheapest_gemm_request_for_layout(
                req,
                &b300,
                (b_kn, 1),
                GemmReads::NONE,
                |_, _| Ok(()),
            )
            .unwrap();
            let cg = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
            assert!(
                plan.cluster_ctas == cg || plan.cluster_ctas == cg * 2,
                "B300 {m}x{k}x{n} b_kn={b_kn} must keep cl in {{cta_group, 2*cta_group}}: {plan:?}"
            );
            assert!(
                plan.tile_n >= min_tn && plan.tile_k <= 256 && plan.stages >= 2,
                "B300 {m}x{k}x{n} b_kn={b_kn} collapsed to skinny/deep tile: {plan:?}"
            );
            if m == 64 && k == 12288 && n == 4096 {
                let tn64_req = GemmPlanRequest { requested_tile_n: 64, ..req };
                let (_, tn64_plan, _) = crate::codegen::cost::cheapest_gemm_request_for_layout(
                    tn64_req,
                    &b300,
                    (b_kn, 1),
                    GemmReads::NONE,
                    |_, _| Ok(()),
                )
                .unwrap();
                let s_sel = crate::codegen::cost::gemm_product_seconds(
                    &req, &plan, &b300, b_kn, super::hooked::Hooks::default(), false,
                )
                .unwrap()
                .unwrap();
                let s_64 = crate::codegen::cost::gemm_product_seconds(
                    &tn64_req, &tn64_plan, &b300, b_kn, super::hooked::Hooks::default(), false,
                )
                .unwrap()
                .unwrap();
                assert!(
                    s_sel <= s_64,
                    "B300 64x12288x4096 selected {plan:?} ({:.2} us) must beat pinned TN=64 {tn64_plan:?} ({:.2} us)",
                    s_sel * 1e6, s_64 * 1e6,
                );
            }
        }
    }

    fn assert_planned_gemm_matches_emitted(
        label: &str,
        planned: &PlannedGemmKernel,
        emitted: &GeneratedKernel,
    ) {
        assert_eq!(planned.isa_plan, emitted.plan, "{label} isa_plan mismatch");
        assert_eq!(
            planned.threads_per_block, emitted.threads_per_block,
            "{label} threads_per_block mismatch"
        );
        assert_eq!(
            planned.tmem_columns, emitted.tmem_columns,
            "{label} tmem_columns mismatch"
        );
        let mut norm_emitted_abi = emitted.formal_abi.clone();
        norm_emitted_abi.ptx_blake3 = [0u8; 32];
        norm_emitted_abi.starts = Default::default();
        assert_eq!(
            planned.formal_abi, norm_emitted_abi,
            "{label} formal_abi mismatch between emission-free plan and emitted kernel"
        );
    }

    #[test]
    fn planned_gemm_matches_emitted_abi_and_ptx_version_across_all_emitters() {
        use crate::codegen::reduction::ReductionIoDType;

        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();

        let dense_spec = Stage4GemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Bias,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 256,
                n: 256,
                k: 128,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        assert_planned_gemm_matches_emitted(
            "dense",
            &plan_stage4_gemm_with_facts(dense_spec, facts).unwrap(),
            &emit_stage4_gemm_ptx_with_facts(dense_spec, facts).unwrap(),
        );

        let gmm_spec = GroupedGemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                groups: 4,
                ..dense_spec.req
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        assert_planned_gemm_matches_emitted(
            "grouped_gmm",
            &plan_grouped_gmm_with_facts(gmm_spec, facts).unwrap(),
            &emit_grouped_gmm_ptx_with_facts(gmm_spec, facts).unwrap(),
        );

        let tgmm_spec = GroupedGemmSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                groups: 4,
                requested_splits: 2,
                ..dense_spec.req
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        assert_planned_gemm_matches_emitted(
            "grouped_tgmm",
            &plan_grouped_tgmm_with_facts(tgmm_spec, facts).unwrap(),
            &emit_grouped_tgmm_ptx_with_facts(tgmm_spec, facts).unwrap(),
        );

        let gemv_spec = SplitKGemvSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                epilogue: GemmEpilogue::Plain,
                m: 4,
                n: 256,
                k: 512,
                persistent: false,
                requested_splits: 2,
                ..dense_spec.req
            },
            round_pre_act: false,
        };
        assert_planned_gemm_matches_emitted(
            "splitk_gemv",
            &plan_splitk_gemv_with_facts(gemv_spec, facts).unwrap(),
            &emit_splitk_gemv_ptx_with_facts(gemv_spec, facts).unwrap(),
        );
        assert_planned_gemm_matches_emitted(
            "splitk_gemv_merge",
            &plan_splitk_gemv_merge_with_facts(gemv_spec, facts).unwrap(),
            &emit_splitk_gemv_merge_ptx_with_facts(gemv_spec, facts).unwrap(),
        );

        let lce_fwd_spec = LinearCeSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::LinearCe,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                m: 128,
                n: 256,
                k: 128,
                persistent: false,
                ..dense_spec.req
            },
            round_logits: false,
            emit_best: true,
            keep_oob_logsumexp: false,
            store_logits: false,
        };
        assert_planned_gemm_matches_emitted(
            "linear_ce_fwd",
            &plan_linear_ce_fwd_with_facts(lce_fwd_spec, facts).unwrap(),
            &emit_linear_ce_fwd_ptx_with_facts(lce_fwd_spec, facts).unwrap(),
        );

        let lce_merge_spec = LinearCeSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::LinearCeMerge,
                ..lce_fwd_spec.req
            },
            round_logits: false,
            emit_best: true,
            keep_oob_logsumexp: true,
            store_logits: false,
        };
        assert_planned_gemm_matches_emitted(
            "linear_ce_merge",
            &plan_linear_ce_merge_with_facts(lce_merge_spec, facts).unwrap(),
            &emit_linear_ce_merge_ptx_with_facts(lce_merge_spec, facts).unwrap(),
        );

        let syrk_spec = SyrkSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            batch: None,
            m: 128,
            k: 128,
            a_km: false,
            accumulate: true,
            uses_pdl: false,
            requested_tile: 0,
        };
        assert_planned_gemm_matches_emitted(
            "syrk",
            &plan_syrk_with_facts(syrk_spec, facts).unwrap(),
            &emit_syrk_ptx_with_facts(syrk_spec, facts).unwrap(),
        );

        let chained_spec = ChainedGemmSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            num_outputs: 2,
            m: 128,
            k: 128,
            n_dims: vec![128, 128],
            has_bias: true,
            uses_pdl: false,
        };
        assert_planned_gemm_matches_emitted(
            "chained_gemm",
            &plan_chained_gemm_with_facts(&chained_spec, facts).unwrap(),
            &emit_chained_gemm_ptx_with_facts(&chained_spec, facts).unwrap(),
        );

        let batched_spec = BatchedGemmSpec {
            target_sm: sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Bias,
            batch: 4,
            m: 128,
            n: 128,
            k: 128,
            a_km: false,
            b_kn: false,
            accumulate: true,
            uses_pdl: false,
            accurate: false,
            deterministic: false,
        };
        assert_planned_gemm_matches_emitted(
            "batched_gemm",
            &plan_batched_gemm_with_facts(batched_spec, facts).unwrap(),
            &emit_batched_gemm_ptx_with_facts(batched_spec, facts).unwrap(),
        );

        // An epilogue program (`gemm::hooked`), dense and grouped, the grouped call's matrices a bank's and its
        // rows scattered: planned as emitted.
        let program = {
            use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index, Unary};
            let mut b = Builder::new(1);
            let acc = b.lane(0).unwrap();
            let bias = b.side(HookDtype::F32, Index::COL).unwrap();
            let sum = b.binary(Binary::Add, acc, bias).unwrap();
            let act = b.unary(Unary::Silu, sum).unwrap();
            b.output(act, HookDtype::Bf16).unwrap();
            b.output(sum, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let hooks = Hooks { epilogue: Some(&program), ..Hooks::default() };
        let plain = GemmPlanRequest { epilogue: GemmEpilogue::Plain, ..dense_spec.req };
        let hooked_dense = Stage4GemmSpec { req: plain, ..dense_spec };
        assert_planned_gemm_matches_emitted(
            "hooked_dense",
            &plan_stage4_gemm_hooked(hooked_dense, facts, hooks).unwrap(),
            &emit_stage4_gemm_ptx_hooked(hooked_dense, facts, hooks).unwrap(),
        );
        let hooked_gmm = GroupedGemmSpec { req: GemmPlanRequest { epilogue: GemmEpilogue::Plain, ..gmm_spec.req }, ..gmm_spec };
        let call = GroupedCall { hooks, first: true, scatter: true, shared_matrix: false };
        assert_planned_gemm_matches_emitted(
            "hooked_grouped_gmm",
            &plan_grouped_gmm_called(hooked_gmm, facts, call).unwrap(),
            &emit_grouped_gmm_ptx_called(hooked_gmm, facts, call).unwrap(),
        );
    }

    #[test]
    fn gemm_with_facts_rejects_mismatched_target_sm_and_preserves_narrowed_smem() {
        let sm80_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let sm103_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        let dense_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 128,
                n: 128,
                k: 128,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_stages: 3,
                requested_splits: 0,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        assert!(plan_stage4_gemm_with_facts(dense_spec, sm103_facts).is_err());
        let ok = plan_stage4_gemm_with_facts(dense_spec, sm80_facts).unwrap();
        let mut tight_sm80 = sm80_facts;
        tight_sm80.max_smem_bytes = ok.formal_abi.smem_bytes.saturating_sub(1024);
        assert!(plan_stage4_gemm_with_facts(dense_spec, tight_sm80).is_err());
        assert!(emit_stage4_gemm_ptx_with_facts(dense_spec, tight_sm80).is_err());

        // Narrowed `supports_fp8 = false` on Sm89 must steer WeightOnlyMxFp8 GEMV to software
        // E4M3 unpack in both planning (PTX version) and emission.
        let sm89_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap();
        let mut sm89_no_fp8 = sm89_facts;
        sm89_no_fp8.supports_fp8 = false;
        let gemv_spec = SplitKGemvSpec {
            target_sm: TargetSm::Sm89,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::WeightOnlyMxFp8,
                gather_mode: GemmGatherMode::None,
                m: 1,
                n: 128,
                k: 256,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 1,
            },
            round_pre_act: false,
        };
        let gemv_plan_fp8 = plan_splitk_gemv_with_facts(gemv_spec, sm89_facts).unwrap();
        let gemv_plan_no_fp8 = plan_splitk_gemv_with_facts(gemv_spec, sm89_no_fp8).unwrap();
        let gemv_emit_no_fp8 = emit_splitk_gemv_ptx_with_facts(gemv_spec, sm89_no_fp8).unwrap();
        assert_planned_gemm_matches_emitted("gemv_sm89_no_fp8", &gemv_plan_no_fp8, &gemv_emit_no_fp8);
        assert!(gemv_plan_no_fp8.isa_plan.ptx_version < gemv_plan_fp8.isa_plan.ptx_version);

        // An epilogue program of 252 column sides takes more parameters than the ABI's wire counts (255):
        // rejected at plan time, not deferred to compile.
        let too_many_sides = {
            use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index};
            let mut b = Builder::new(1);
            let mut sum = b.lane(0).unwrap();
            for _ in 0..252 {
                let side = b.side(HookDtype::F32, Index::COL).unwrap();
                sum = b.binary(Binary::Add, sum, side).unwrap();
            }
            b.output(sum, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let plain_dense = Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                ..dense_spec.req
            },
            ..dense_spec
        };
        assert!(plan_stage4_gemm_hooked(plain_dense, sm103_facts, Hooks::default()).is_ok());
        let hooks = Hooks { epilogue: Some(&too_many_sides), ..Hooks::default() };
        assert!(matches!(
            plan_stage4_gemm_hooked(plain_dense, sm103_facts, hooks),
            Err(EmitError::Plan(GemmPlanError::InvalidDimensions))
        ));

        use crate::codegen::hooks::Dtype;
        // Programs a kernel does not take where it runs them are declined at plan time, as a caller falls back from:
        // a dense product's program reading a group, FP8 rounding on a target without FP8 conversions, and a [K, N]
        // B read through a program that a kernel stages only transposed (mma.sync's threads, or Hopper's TF32).
        let unfit = |planned: Result<PlannedGemmKernel, EmitError<GemmPlanError>>| {
            matches!(planned, Err(EmitError::Plan(GemmPlanError::ProgramUnfit)))
        };
        let program = |group: bool, rounded: Dtype| {
            use crate::codegen::hooks::{Binary, Builder, Index};
            let mut b = Builder::new(1);
            let acc = b.lane(0).unwrap();
            let bias = b.side(Dtype::F32, Index { group, ..Index::COL }).unwrap();
            let sum = b.binary(Binary::Add, acc, bias).unwrap();
            let rounded = b.round(rounded, sum).unwrap();
            b.output(rounded, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let (grouped_side, fp8_round) = (program(true, Dtype::Bf16), program(false, Dtype::F8E4M3));
        let epilogue = |program| Hooks { epilogue: Some(program), ..Hooks::default() };
        assert!(unfit(plan_stage4_gemm_hooked(plain_dense, sm103_facts, epilogue(&grouped_side))));
        let sm80_dense = Stage4GemmSpec { target_sm: TargetSm::Sm80, ..plain_dense };
        assert!(plan_stage4_gemm_hooked(sm80_dense, sm80_facts, Hooks::default()).is_ok());
        assert!(unfit(plan_stage4_gemm_hooked(sm80_dense, sm80_facts, epilogue(&fp8_round))));
        let doubled = {
            use crate::codegen::hooks::{Binary, Builder};
            let mut b = Builder::new(1);
            let lane = b.lane(0).unwrap();
            let doubled = b.binary(Binary::Add, lane, lane).unwrap();
            b.output(doubled, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let read_b = Hooks { b: Some(Read { stored: Stored::Elements(MmaDType::Tf32), program: &doubled }), ..Hooks::default() };
        assert!(plan_stage4_gemm_hooked(sm80_dense, sm80_facts, read_b).is_ok());
        assert!(unfit(plan_stage4_gemm_hooked(Stage4GemmSpec { b_kn: true, b_parts: 1, ..sm80_dense }, sm80_facts, read_b)));
        let sm90_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm90_dense = Stage4GemmSpec { target_sm: TargetSm::Sm90a, ..plain_dense };
        assert!(plan_stage4_gemm_hooked(sm90_dense, sm90_facts, read_b).is_ok());
        let tf32_kn = Stage4GemmSpec {
            req: GemmPlanRequest { dtype: MmaDType::Tf32, output_dtype: GemmOutputDType::F32, ..sm90_dense.req },
            b_kn: true,
            b_parts: 1,
            ..sm90_dense
        };
        let tf32 = {
            use crate::codegen::hooks::Builder;
            let mut b = Builder::new(1);
            let lane = b.lane(0).unwrap();
            b.output(lane, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let read_tf32 = Hooks { b: Some(Read { stored: Stored::Elements(MmaDType::Tf32), program: &tf32 }), ..Hooks::default() };
        assert!(unfit(plan_stage4_gemm_hooked(tf32_kn, sm90_facts, read_tf32)));
        // A gated pair's program rounds as its own nodes say: a request rounding the pair before an activation the
        // program has none of is declined, not dropped.
        let gate_less_up = {
            use crate::codegen::hooks::{Binary, Builder};
            let mut b = Builder::new(2);
            let (gate, up) = (b.lane(0).unwrap(), b.lane(1).unwrap());
            let less = b.binary(Binary::Sub, gate, up).unwrap();
            b.output(less, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let gated = Stage4GemmSpec { req: GemmPlanRequest { epilogue: GemmEpilogue::SwigluPacked, ..sm90_dense.req }, ..sm90_dense };
        assert!(plan_stage4_gemm_hooked(gated, sm90_facts, epilogue(&gate_less_up)).is_ok());
        let rounded = Stage4GemmSpec { round_pre_act: true, ..gated };
        assert!(unfit(plan_stage4_gemm_hooked(rounded, sm90_facts, epilogue(&gate_less_up))));
    }

    #[test]
    fn row_20388_part2_blackwell_abox_stages_hopper_gmm_vec_and_2cta_behavioral() {
        use crate::codegen::cost::gemm_product_seconds;
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let base_req = |kind, m, n, k, groups| GemmPlanRequest {
            kind,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m,
            n,
            k,
            groups,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };

        // 1. Blackwell tcgen05 dense few-row A-box (`M=8 < local_m=64`) loads only 8 rows via TMA.
        let bw_few = Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req: base_req(GemmKernelKind::Dense, 8, 64, 64, 1),
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let bw_k = emit_stage4_gemm_ptx_with_facts(bw_few, sm100).expect("Blackwell few-row A-box kernel");
        let tmap_a = bw_k.formal_abi.tma_expectations.iter().find(|t| t.param_index == 0).unwrap();
        assert_eq!(tmap_a.box_dim[1], 8, "Blackwell dense A-box clamps to req.m=8");
        let bw_req8 = base_req(GemmKernelKind::Dense, 8, 128, 8192, 1);
        let bw_req64 = base_req(GemmKernelKind::Dense, 64, 128, 8192, 1);
        let bw_p8 = derive_gemm_plan(bw_req8, sm100).unwrap();
        let bw_p64 = derive_gemm_plan(bw_req64, sm100).unwrap();
        assert_eq!(super::persistent::dense_a_box_rows(&bw_req8, &bw_p8), 8);
        let s8 = gemm_product_seconds(&bw_req8, &bw_p8, &sm100, false, super::hooked::Hooks::default(), false).unwrap().unwrap();
        let s64 = gemm_product_seconds(&bw_req64, &bw_p64, &sm100, false, super::hooked::Hooks::default(), false).unwrap().unwrap();
        assert!(s8 < s64, "Blackwell A-box pricing should price 8 rows ({s8}) below 64 rows ({s64})");

        // 2. Derived ring depth:
        //    - Hopper dense 128x128x64 N=512 preserves epilogue SMEM slack (6 stages + TMA epilogue),
        //      while unaligned N=513 (`out_row_bytes=1026`, no TMA epilogue) keeps all 7 mainloop stages!
        //    - Grouped F8E4M3 (no SMEM epilogue) preserves full stage budget without wasting reserve.
        //    - Hopper TMA auto-derives > 8 stages on small 64x64x64 tiles (13+ stages).
        //    - Ampere `sm_86` `cp.async` rejects `requested_stages = 10` (> CP_ASYNC_PENDING + 1 = 8)
        //      so illegal `cp.async.wait_group 9` is never generated.
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let h100_128_auto = GemmPlanRequest {
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 64,
            ..base_req(GemmKernelKind::Dense, 512, 512, 2048, 1)
        };
        let p_h_auto = derive_gemm_plan(h100_128_auto, sm90).unwrap();
        assert_eq!(p_h_auto.stages, 6, "Hopper auto preserves epilogue SMEM slack on aligned 128x128x64");
        assert!(p_h_auto.smem_bytes > 6 * 32768 + 1024, "Hopper 128x128x64 keeps TMA epilogue SMEM");
        let p_h_n513 = derive_gemm_plan(GemmPlanRequest { n: 513, ..h100_128_auto }, sm90).unwrap();
        assert_eq!(p_h_n513.stages, 7, "unaligned N=513 must not waste epilogue reserve and keeps 7 stages");
        let p_h_gmm_f8 = derive_gemm_plan(
            GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                output_dtype: GemmOutputDType::F8E4M3,
                groups: 2,
                ..h100_128_auto
            },
            sm90,
        )
        .unwrap();
        assert_eq!(p_h_gmm_f8.stages, 7, "GroupedGmm F8E4M3 must not waste epilogue reserve");
        let p_h_st7 = derive_gemm_plan(GemmPlanRequest { requested_stages: 7, ..h100_128_auto }, sm90).unwrap();
        assert_eq!(p_h_st7.stages, 7);
        assert!(p_h_st7.smem_bytes >= 7 * 32768 + 1024 && p_h_st7.smem_bytes <= sm90.max_smem_bytes);
        let p_b_auto = derive_gemm_plan(h100_128_auto, sm100).unwrap();
        assert_eq!(p_b_auto.stages, 6, "Blackwell auto preserves epilogue SMEM slack on aligned 128x128x64");
        assert!(p_b_auto.smem_bytes >= 6 * 32768 + 1024 + 4096, "Blackwell 128x128x64 reserves epilogue SMEM");
        let p_b_st7 = derive_gemm_plan(GemmPlanRequest { requested_stages: 7, ..h100_128_auto }, sm100).unwrap();
        assert_eq!(p_b_st7.stages, 7, "Blackwell explicit 7 stages still fits 128x128x64");
        let h100_deep_auto = GemmPlanRequest {
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            ..base_req(GemmKernelKind::Dense, 64, 64, 1024, 1)
        };
        let p_deep_auto = derive_gemm_plan(h100_deep_auto, sm90).unwrap();
        assert!(p_deep_auto.stages > 8, "Hopper TMA auto must exceed old 8-stage clamp, got {}", p_deep_auto.stages);
        emit_stage4_gemm_ptx_with_facts(
            Stage4GemmSpec { target_sm: TargetSm::Sm90a, req: h100_deep_auto, ..bw_few },
            sm90,
        )
        .expect("Hopper deep auto-stage TMA ring emits certified PTX");
        let sm86_bad_st10 = GemmPlanRequest {
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 32,
            requested_stages: 10,
            ..base_req(GemmKernelKind::Dense, 64, 64, 640, 1)
        };
        assert_eq!(
            derive_gemm_plan(sm86_bad_st10, sm86),
            Err(GemmPlanError::SmemBudgetExceeded),
            "sm_86 cp.async must reject requested_stages=10 (> CP_ASYNC_PENDING + 1 = 8)"
        );
        // Weight-only `cp.async` GMM (`WeightOnlyMxFp8`, 16x64x64 on sm_86 99 KiB) stays bounded
        // at <= CP_ASYNC_PENDING + 1 (8) for auto stages and rejects requested_stages = 10.
        let wo_sm86 = GemmPlanRequest {
            scale_mode: GemmScaleMode::WeightOnlyMxFp8,
            requested_tile_m: 16,
            requested_tile_n: 64,
            requested_tile_k: 64,
            ..base_req(GemmKernelKind::GroupedGmm, 128, 64, 64, 2)
        };
        let wo_auto = derive_gemm_plan(wo_sm86, sm86).expect("sm_86 weight-only auto plan");
        assert!(
            wo_auto.stages <= 8,
            "sm_86 weight-only cp.async auto stages {} must not exceed CP_ASYNC_PENDING + 1 (8)",
            wo_auto.stages
        );
        emit_grouped_gmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm86,
                req: wo_sm86,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm86,
        )
        .expect("sm_86 weight-only auto plan must certify cleanly");
        let wo_over = GemmPlanRequest { requested_stages: 10, ..wo_sm86 };
        assert_eq!(
            derive_gemm_plan(wo_over, sm86),
            Err(GemmPlanError::SmemBudgetExceeded),
            "sm_86 weight-only cp.async must reject requested_stages=10 (> CP_ASYNC_PENDING + 1 = 8)"
        );

        // 3. Hopper grouped `gmm` vectorized SMEM epilogue: execute real PTX with sentinel scatter
        //    (`-1` and `m_out + 7`) and odd runtime width (`N = 129`), verifying exact scattered output
        //    values and untouched poison canaries at skipped sentinel slots.
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };
        let draw_bf16 = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * (2 * salt + 3) + salt * 5 + 1) % 13) as f32 - 6.0) * 0.125)))
                .collect()
        };
        let mut sm90_2cta = sm90;
        sm90_2cta.multiprocessors = 2;
        for (n_dim, scatter_flag) in [(128usize, true), (129usize, true)] {
            let (m_out, k_dim, groups) = (70usize, 64usize, 2usize);
            let offsets: [u32; 3] = [0, 35, 70];
            let a = draw_bf16(m_out * k_dim, 1);
            let w = draw_bf16(groups * n_dim * k_dim, 2);
            let gather: Vec<u32> = (0..m_out as u32).map(|r| (r * 3 + 1) % m_out as u32).collect();
            let mut scatter: Vec<u32> = (0..m_out as u32).map(|r| (r * 11 + 5) % m_out as u32).collect();
            let sentinel_a = scatter[3] as usize;
            let sentinel_b = scatter[37] as usize;
            scatter[3] = u32::MAX;
            scatter[37] = m_out as u32 + 7;
            let gmm_spec = GroupedGemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::Plain,
                    gather_mode: GemmGatherMode::GatheredRows,
                    ..base_req(GemmKernelKind::GroupedGmm, m_out as u32, n_dim as u32, k_dim as u32, groups as u32)
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let gk = emit_grouped_gmm_ptx_called(
                gmm_spec,
                sm90_2cta,
                GroupedCall { scatter: scatter_flag, ..GroupedCall::default() },
            )
            .unwrap();
            let w_exp = &gk.formal_abi.tma_expectations[0];
            let poison_bits = f32_to_bf16(-3.25);
            let poison_buf: Vec<u8> = (0..m_out * n_dim).flat_map(|_| poison_bits.to_le_bytes()).collect();
            let to_u32 = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let grid_x = match gk.formal_abi.grid_rules[0] {
                crate::codegen::abi::GridDimRule::Fixed(g) => g,
                _ => 2,
            };
            let res = run_ptx_grid(
                &gk.ptx_text,
                [grid_x, 1],
                gk.threads_per_block,
                gk.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    (
                        "tmap_w",
                        ParamVal::Swizzled(
                            Box::new(ParamVal::Tma3d {
                                buf: 1,
                                batches: groups as u32,
                                rows: n_dim as u32,
                                cols: k_dim as u32,
                                box_rows: w_exp.box_dim[1],
                                box_cols: w_exp.box_dim[0],
                                elem_bytes: 2,
                            }),
                            w_exp.swizzle,
                        ),
                    ),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_gather", ParamVal::Buf(3)),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                    ("p_m_src", ParamVal::U32(m_out as u32)),
                    ("p_m_out", ParamVal::U32(m_out as u32)),
                    ("p_scatter", ParamVal::Buf(5)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&w), to_u32(&offsets), to_u32(&gather), poison_buf, to_u32(&scatter)],
            );
            let out = read_bf16s(&res.buffers[4]);
            let poison_f32 = bf16_to_f32(poison_bits);
            for slot in [sentinel_a, sentinel_b] {
                for c in 0..n_dim {
                    assert_eq!(out[slot * n_dim + c], poison_f32, "sentinel slot ({slot},{c}) overwritten!");
                }
            }
            for (r, &dst) in scatter.iter().enumerate() {
                if dst >= m_out as u32 {
                    continue;
                }
                let g = usize::from(r >= offsets[1] as usize);
                let src_r = gather[r] as usize;
                for c in 0..n_dim {
                    let want: f32 = (0..k_dim)
                        .map(|kk| f64::from(a[src_r * k_dim + kk]) * f64::from(w[(g * n_dim + c) * k_dim + kk]))
                        .sum::<f64>() as f32;
                    let exp = bf16_to_f32(f32_to_bf16(want));
                    let got = out[dst as usize * n_dim + c];
                    assert!((got - exp).abs() <= 1e-2 * exp.abs().max(1.0), "hopper gmm scatter n={n_dim} ({r}->{dst},{c}): {got} != {exp}");
                }
            }
        }

        // 4. Blackwell `cta_group::2` lifted exclusions:
        //    - GatheredRows GMM & StepScales1x128 emit certified 2-CTA kernels.
        //    - BlockScaled MXFP8 `SwigluPacked` 2-CTA executes on a 2-CTA cluster with distinct B scales
        //      across CTA 0 vs CTA 1 and gate vs up halves, proving `pair * b_seg` scale addressing!
        let gmm_2cta_auto = GroupedGemmSpec {
            target_sm: TargetSm::Sm100a,
            req: GemmPlanRequest {
                gather_mode: GemmGatherMode::GatheredRows,
                ..base_req(GemmKernelKind::GroupedGmm, 512, 128, 64, 2)
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let gmm_2cta_p = derive_gemm_plan(gmm_2cta_auto.req, sm100).unwrap();
        assert!(gmm_2cta_p.uses_cta_group_2 && gmm_2cta_p.cluster_ctas == 2);
        let gmm_2cta = GroupedGemmSpec {
            req: GemmPlanRequest {
                requested_tile_m: 256,
                requested_tile_n: 128,
                ..gmm_2cta_auto.req
            },
            ..gmm_2cta_auto
        };
        let gmm_2cta_k = emit_grouped_gmm_ptx_with_facts(gmm_2cta, sm100).expect("Blackwell GatheredRows 2-CTA");
        assert_eq!(gmm_2cta_k.formal_abi.required_cluster[0], 2);

        let step_2cta_auto = GemmPlanRequest {
            dtype: MmaDType::F8E4M3,
            scale_mode: GemmScaleMode::StepScales1x128,
            ..base_req(GemmKernelKind::Dense, 256, 128, 128, 1)
        };
        let step_2cta_p = derive_gemm_plan(step_2cta_auto, sm100).unwrap();
        assert!(step_2cta_p.uses_cta_group_2 && step_2cta_p.tile_m == 256 && step_2cta_p.tile_n == 128);
        let step_2cta = Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req: GemmPlanRequest {
                requested_tile_m: 256,
                requested_tile_n: 128,
                ..step_2cta_auto
            },
            ..bw_few
        };
        let step_2cta_k = emit_stage4_gemm_ptx_with_facts(step_2cta, sm100).expect("Blackwell StepScales 2-CTA");
        assert_eq!(
            step_2cta_k.formal_abi.required_cluster[0], 2,
            "emitted Blackwell StepScales 2-CTA kernel must require cluster_ctas == 2"
        );

        let mut sm100_2cta = sm100;
        sm100_2cta.multiprocessors = 2;
        let bs_swiglu_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::SwigluPacked,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                m: 256,
                n: 256,
                k: 128,
                persistent: false,
                requested_tile_m: 256,
                requested_tile_n: 256,
                ..base_req(GemmKernelKind::Dense, 256, 256, 128, 1)
            },
            ..bw_few
        };
        let bs_planned = plan_stage4_gemm_with_facts(bs_swiglu_spec, sm100_2cta).unwrap();
        let bs_lp = bs_planned.launch_plan.unwrap();
        assert!(bs_lp.uses_cta_group_2 && bs_lp.cluster_ctas == 2);
        let bs_gk = emit_stage4_gemm_ptx_with_facts(bs_swiglu_spec, sm100_2cta).unwrap();
        // Distinct UE8M0 B scales across CTA 0 gate [0..64), CTA 1 gate [64..128), CTA 0 up [128..192),
        // and CTA 1 up [192..256) so any missing `pair * b_seg` offset immediately mismatches!
        let e4m3_one: u8 = 0x38; // 1.0 in E4M3
        let e4m3_half: u8 = 0x30; // 0.5 in E4M3
        let (bm, bn, bk) = (256usize, 256usize, 128usize);
        let k_blks = bk / 32;
        let mut mx_a = vec![0u8; bm * bk];
        let mut mx_b = vec![0u8; bn * bk];
        let mut mx_sfa = vec![127u8; bm * k_blks];
        let mut mx_sfb = vec![127u8; bn * k_blks];
        for r in 0..bm {
            for kb in 0..k_blks {
                mx_sfa[r * k_blks + kb] = 126 + ((r / 128 + kb) % 2) as u8; // 0.5 or 1.0
                mx_a[r * bk + kb * 32] = if r % 2 == 0 { e4m3_one } else { e4m3_half };
            }
        }
        for c in 0..bn {
            // 4 distinct exponents for the 4 64-col quadrants (CTA0 gate, CTA1 gate, CTA0 up, CTA1 up):
            let quad = c / 64;
            let sf_byte = [125u8, 126, 127, 128][quad]; // 0.25, 0.5, 1.0, 2.0
            for kb in 0..k_blks {
                mx_sfb[c * k_blks + kb] = sf_byte;
                mx_b[c * bk + kb * 32] = e4m3_one;
            }
        }
        let exp_a = &bs_gk.formal_abi.tma_expectations[0];
        let exp_b = &bs_gk.formal_abi.tma_expectations[1];
        let bs_res = run_ptx_grid(
            &bs_gk.ptx_text,
            [2, 1],
            bs_gk.threads_per_block,
            bs_gk.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma2d {
                            buf: 0,
                            rows: bm as u32,
                            cols: bk as u32,
                            box_rows: exp_a.box_dim[1],
                            box_cols: exp_a.box_dim[0],
                            elem_bytes: 1,
                        }),
                        exp_a.swizzle,
                    ),
                ),
                (
                    "tmap_b",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma2d {
                            buf: 1,
                            rows: bn as u32,
                            cols: bk as u32,
                            box_rows: exp_b.box_dim[1],
                            box_cols: exp_b.box_dim[0],
                            elem_bytes: 1,
                        }),
                        exp_b.swizzle,
                    ),
                ),
                ("p_sfa", ParamVal::Buf(2)),
                ("p_sfb", ParamVal::Buf(3)),
                out_bound(&bs_gk, 4, bm as u32, (bn / 2) as u32, 4),
                ("p_m", ParamVal::U32(bm as u32)),
                ("p_n", ParamVal::U32(bn as u32)),
                ("p_k", ParamVal::U32(bk as u32)),
            ],
            vec![mx_a, mx_b, mx_sfa.clone(), mx_sfb.clone(), f32_bytes(&vec![0.0f32; bm * (bn / 2)])],
        );
        let bs_out = read_f32s(&bs_res.buffers[4]);
        let ldo = bn / 2;
        for r in [0usize, 1, 128, 129, 255] {
            let a_val = if r % 2 == 0 { 1.0f64 } else { 0.5f64 };
            let a_sum: f64 = (0..k_blks).map(|kb| a_val * 2.0f64.powi(mx_sfa[r * k_blks + kb] as i32 - 127)).sum();
            for c in [0usize, 32, 63, 64, 96, 127] {
                let g_scale = 2.0f64.powi(mx_sfb[c * k_blks] as i32 - 127);
                let u_scale = 2.0f64.powi(mx_sfb[(c + ldo) * k_blks] as i32 - 127);
                let gate = a_sum * g_scale;
                let up = a_sum * u_scale;
                let want = (gate / (1.0 + (-gate).exp())) * up;
                let got = bs_out[r * ldo + c] as f64;
                assert!(
                    (got - want).abs() <= 1e-2 * want.abs().max(1.0),
                    "2-CTA MXFP8 SwiGLU ({r},{c}): got={got} want={want}"
                );
            }
        }
        assert!(bs_gk.formal_abi.tma_expectations.len() >= 2);

        // 5. Pure-TMA 2-CTA Dense, Dense CLC, and GroupedGmm use `.cta_group::2.shared::cluster.global`
        //    + `mapa.shared::cluster.u32` direct leader arrival (zero `pfull_bars` / `L_MMA_PEER` relay)
        //    and match exact float64 reference across both CTA 0 and CTA 1 halves.
        let direct_dense_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm100a,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                m: 256,
                n: 128,
                k: 128,
                persistent: false,
                requested_tile_m: 256,
                requested_tile_n: 128,
                requested_tile_k: 64,
                ..base_req(GemmKernelKind::Dense, 256, 128, 128, 1)
            },
            ..bw_few
        };
        let direct_dense_k = emit_stage4_gemm_ptx_with_facts(direct_dense_spec, sm100_2cta).unwrap();
        let direct_clc_k = emit_stage4_gemm_ptx_with_facts(
            Stage4GemmSpec {
                req: GemmPlanRequest { persistent: true, uses_clc: true, ..direct_dense_spec.req },
                ..direct_dense_spec
            },
            sm100_2cta,
        )
        .unwrap();
        let direct_gmm_k = emit_grouped_gmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm100a,
                req: GemmPlanRequest {
                    output_dtype: GemmOutputDType::F32,
                    requested_tile_m: 256,
                    requested_tile_n: 128,
                    requested_tile_k: 64,
                    ..base_req(GemmKernelKind::GroupedGmm, 512, 128, 128, 2)
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm100_2cta,
        )
        .unwrap();
        for (label, k, dim) in [
            ("dense_2cta", &direct_dense_k, "2d"),
            ("dense_clc_2cta", &direct_clc_k, "2d"),
            ("gmm_2cta", &direct_gmm_k, "3d"),
        ] {
            let expected_tma = format!("cp.async.bulk.tensor.{dim}.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes");
            assert!(k.ptx_text.contains(&expected_tma), "{label} must emit {expected_tma}");
            assert!(k.ptx_text.contains("mapa.shared::cluster.u32"), "{label} must map leader mbar");
        }
        let (dm, dn, dk) = (256usize, 128usize, 128usize);
        let mut da = vec![0.0f32; dm * dk];
        let mut db = vec![0.0f32; dn * dk];
        for r in 0..dm {
            for k in 0..dk {
                da[r * dk + k] = if r < 128 { 1.0 } else { -0.5 } * if k < 64 { 1.0 } else { 0.25 } + ((r + k) % 3) as f32 * 0.5;
            }
        }
        for c in 0..dn {
            for k in 0..dk {
                db[c * dk + k] = if c < 64 { 0.5 } else { 1.5 } * if k % 2 == 0 { 1.0 } else { -0.5 };
            }
        }
        let tma2d = |buf: usize, rows: usize, cols: usize, exp: &crate::codegen::abi::FormalTmaExpectation| {
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d {
                    buf,
                    rows: rows as u32,
                    cols: cols as u32,
                    box_rows: exp.box_dim[1],
                    box_cols: exp.box_dim[0],
                    elem_bytes: 2,
                }),
                exp.swizzle,
            )
        };
        let d_exp_a = &direct_dense_k.formal_abi.tma_expectations[0];
        let d_exp_b = &direct_dense_k.formal_abi.tma_expectations[1];
        let d_res = run_ptx_grid(
            &direct_dense_k.ptx_text,
            [2, 1],
            direct_dense_k.threads_per_block,
            direct_dense_k.smem_bytes,
            &[
                ("tmap_a", tma2d(0, dm, dk, d_exp_a)),
                ("tmap_b", tma2d(1, dn, dk, d_exp_b)),
                out_bound(&direct_dense_k, 2, dm as u32, dn as u32, 4),
                ("p_m", ParamVal::U32(dm as u32)),
                ("p_n", ParamVal::U32(dn as u32)),
                ("p_k", ParamVal::U32(dk as u32)),
            ],
            vec![bf16_bytes(&da), bf16_bytes(&db), f32_bytes(&vec![0.0f32; dm * dn])],
        );
        let d_out = read_f32s(&d_res.buffers[2]);
        for r in [0usize, 17, 127, 128, 191, 255] {
            for c in [0usize, 31, 63, 64, 95, 127] {
                let want: f64 = (0..dk)
                    .map(|k| bf16_to_f32(f32_to_bf16(da[r * dk + k])) as f64 * bf16_to_f32(f32_to_bf16(db[c * dk + k])) as f64)
                    .sum();
                let got = d_out[r * dn + c] as f64;
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "direct 2-CTA TMA ({r},{c}): got={got} want={want}"
                );
            }
        }

        // 5. Blackwell `TMA gather4` (`tile::gather4` + `.cta_group::2`, Row 20390 R12):
        //    (a) 2-CTA `GroupedGmm` `GatheredRows` eliminates aux stager & `pfull_bars` relay and matches FP32 truth
        //        including negative, `>= M_src`, and past-group-end OOB rows.
        //    (b) 2-CTA `GroupedTgmm` `GatheredBoth` eliminates aux stager & `pfull_bars` relay and matches FP32 truth
        //        including negative, `>= M_src`, and past-part OOB rows.
        let (gm_src, gm_out, gn, gk, gg) = (100usize, 260usize, 128usize, 128usize, 2usize);
        let g4_gmm_k = emit_grouped_gmm_ptx_with_facts(
            test_grouped_spec(
                TargetSm::Sm100a,
                GemmPlanRequest {
                    output_dtype: GemmOutputDType::F32,
                    gather_mode: GemmGatherMode::GatheredRows,
                    requested_tile_m: 256,
                    requested_tile_n: 128,
                    requested_tile_k: 64,
                    ..base_req(GemmKernelKind::GroupedGmm, gm_out as u32, gn as u32, gk as u32, gg as u32)
                },
            ),
            sm100_2cta,
        )
        .unwrap();
        assert!(
            g4_gmm_k.ptx_text.contains(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2"
            ),
            "2-CTA gathered GMM must emit .tile::gather4.cta_group::2"
        );
        let g4_a_exp = &g4_gmm_k.formal_abi.tma_expectations[0];
        let g4_w_exp = &g4_gmm_k.formal_abi.tma_expectations[1];
        assert_eq!(g4_a_exp.box_dim[1], 1, "gather4 tensor map must set box_dim[1] == 1");
        let mut ga = vec![0.0f32; gm_src * gk];
        for r in 0..gm_src {
            for k in 0..gk {
                ga[r * gk + k] = ((r * 7 + k * 3) % 11) as f32 * 0.25 - 1.0;
            }
        }
        let mut gw = vec![0.0f32; gg * gn * gk];
        for g in 0..gg {
            for c in 0..gn {
                for k in 0..gk {
                    gw[(g * gn + c) * gk + k] = if g == 0 { 0.5 } else { -0.5 } * (((c + k) % 5) as f32 * 0.25 + 0.25);
                }
            }
        }
        let g_offsets: Vec<i32> = vec![0, 130, 260];
        let g_indices: Vec<i32> = (0..gm_out)
            .map(|r| if r == 5 { -1 } else if r == 129 { gm_src as i32 + 3 } else { ((r * 13 + 7) % gm_src) as i32 })
            .collect();
        let g4_gmm_res = run_ptx_grid(
            &g4_gmm_k.ptx_text,
            [2, 1],
            g4_gmm_k.threads_per_block,
            g4_gmm_k.smem_bytes,
            &[
                ("tmap_a", tma2d(0, gm_src, gk, g4_a_exp)),
                (
                    "tmap_w",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma3d {
                            buf: 1,
                            batches: gg as u32,
                            rows: gn as u32,
                            cols: gk as u32,
                            box_rows: g4_w_exp.box_dim[1],
                            box_cols: g4_w_exp.box_dim[0],
                            elem_bytes: 2,
                        }),
                        g4_w_exp.swizzle,
                    ),
                ),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_gather", ParamVal::Buf(3)),
                out_bound(&g4_gmm_k, 4, gm_out as u32, gn as u32, 4),
                ("p_groups", ParamVal::U32(gg as u32)),
                ("p_n", ParamVal::U32(gn as u32)),
                ("p_k", ParamVal::U32(gk as u32)),
                ("p_m_src", ParamVal::U32(gm_src as u32)),
                ("p_m_out", ParamVal::U32(gm_out as u32)),
            ],
            vec![
                bf16_bytes(&ga),
                bf16_bytes(&gw),
                g_offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                g_indices.iter().flat_map(|v| v.to_le_bytes()).collect(),
                f32_bytes(&vec![0.0f32; gm_out * gn]),
            ],
        );
        let g4_out = read_f32s(&g4_gmm_res.buffers[4]);
        for r in [0usize, 5, 127, 128, 129, 130, 195, 259] {
            let g = usize::from(r >= 130);
            let idx = g_indices[r];
            for c in [0usize, 31, 64, 127] {
                let want: f64 = if idx < 0 || (idx as usize) >= gm_src {
                    0.0
                } else {
                    let sr = idx as usize;
                    (0..gk)
                        .map(|k| {
                            bf16_to_f32(f32_to_bf16(ga[sr * gk + k])) as f64
                                * bf16_to_f32(f32_to_bf16(gw[(g * gn + c) * gk + k])) as f64
                        })
                        .sum()
                };
                let got = g4_out[r * gn + c] as f64;
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "2-CTA gather4 GMM ({r},{c},idx={idx}): got={got} want={want}"
                );
            }
        }

        let (tm_tok, tm_a, tm_b, tn, tk, tg) = (130usize, 70usize, 80usize, 256usize, 128usize, 2usize);
        let g4_tgmm_k = emit_grouped_tgmm_ptx_with_facts(
            test_grouped_spec(
                TargetSm::Sm100a,
                GemmPlanRequest {
                    output_dtype: GemmOutputDType::F32,
                    gather_mode: GemmGatherMode::GatheredBoth,
                    requested_tile_m: 256,
                    requested_tile_n: 128,
                    requested_tile_k: 64,
                    requested_splits: 1,
                    ..base_req(GemmKernelKind::GroupedTgmm, tm_tok as u32, tn as u32, tk as u32, tg as u32)
                },
            ),
            sm100_2cta,
        )
        .unwrap();
        // Batched TGMM gather4 admits `tile_k = 160` (`stages = 2`) without trailer overflow,
        // and admits global width `120` (240 B, 16 B aligned) with a local `128`-col `B128` tile.
        let g4_k160_spec = test_grouped_spec(
            TargetSm::Sm100a,
            GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                gather_mode: GemmGatherMode::GatheredSteps,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 160,
                requested_stages: 2,
                requested_splits: 1,
                ..base_req(GemmKernelKind::GroupedTgmm, 320, 128, 128, 2)
            },
        );
        let g4_k160_k = emit_grouped_tgmm_ptx_with_facts(g4_k160_spec, sm100_2cta).unwrap();
        assert!(g4_k160_k.ptx_text.contains("tile::gather4"));
        let g4_w120_spec = test_grouped_spec(
            TargetSm::Sm100a,
            GemmPlanRequest {
                output_dtype: GemmOutputDType::F32,
                gather_mode: GemmGatherMode::GatheredSteps,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_splits: 1,
                ..base_req(GemmKernelKind::GroupedTgmm, 128, 128, 120, 2)
            },
        );
        let g4_w120_k = emit_grouped_tgmm_ptx_with_facts(g4_w120_spec, sm100_2cta).unwrap();
        assert!(g4_w120_k.ptx_text.contains("tile::gather4"));
        // Sm86 weight-only NVFP4 `16x128x32` pinned 8 stages agrees across planner (`active_ctas`)
        // and emitter (`minnctapersm == 2`, reservation-aware 100 / (33+1) = 2, not 99 / 33 = 3).
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let sm86_wo_spec = test_grouped_spec(
            TargetSm::Sm86,
            GemmPlanRequest {
                scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                output_dtype: GemmOutputDType::F32,
                requested_tile_m: 16,
                requested_tile_n: 128,
                requested_tile_k: 32,
                requested_stages: 8,
                ..base_req(GemmKernelKind::GroupedGmm, 512, 2048, 256, 32)
            },
        );
        let sm86_wo_plan = plan_grouped_gmm_with_facts(sm86_wo_spec, sm86).unwrap().launch_plan.unwrap();
        let sm86_wo_kern = emit_grouped_gmm_ptx_with_facts(sm86_wo_spec, sm86).unwrap();
        assert_eq!(sm86_wo_kern.module.kernels[0].directives.minnctapersm, Some(2));
        assert_eq!(sm86_wo_plan.active_ctas, sm86.multiprocessors * 2);
        assert!(
            g4_tgmm_k.ptx_text.contains(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2"
            ),
            "2-CTA GatheredBoth TGMM must emit .tile::gather4.cta_group::2"
        );
        assert_eq!(g4_tgmm_k.formal_abi.tma_expectations[0].box_dim[1], 1);
        assert_eq!(g4_tgmm_k.formal_abi.tma_expectations[1].box_dim[1], 1);
        let mut tdy = vec![0.0f32; tm_a * tn];
        for r in 0..tm_a {
            for c in 0..tn {
                tdy[r * tn + c] = ((r * 5 + c) % 9) as f32 * 0.25 - 1.0;
            }
        }
        let mut tx = vec![0.0f32; tm_b * tk];
        for r in 0..tm_b {
            for c in 0..tk {
                tx[r * tk + c] = ((r * 3 + c * 7) % 7) as f32 * 0.25 - 0.75;
            }
        }
        let t_offsets: Vec<i32> = vec![0, 67, 130];
        let t_gath_a: Vec<i32> = (0..tm_tok)
            .map(|r| if r == 3 { -2 } else if r == 66 { tm_a as i32 + 1 } else { ((r * 11 + 5) % tm_a) as i32 })
            .collect();
        let t_gath_b: Vec<i32> = (0..tm_tok)
            .map(|r| if r == 4 { -1 } else if r == 129 { tm_b as i32 + 2 } else { ((r * 7 + 3) % tm_b) as i32 })
            .collect();
        let tg_a_exp = &g4_tgmm_k.formal_abi.tma_expectations[0];
        let tg_b_exp = &g4_tgmm_k.formal_abi.tma_expectations[1];
        let g4_tgmm_res = run_ptx_grid(
            &g4_tgmm_k.ptx_text,
            [2, 1],
            g4_tgmm_k.threads_per_block,
            g4_tgmm_k.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma2d {
                            buf: 0,
                            rows: tm_a as u32,
                            cols: tn as u32,
                            box_rows: tg_a_exp.box_dim[1],
                            box_cols: tg_a_exp.box_dim[0],
                            elem_bytes: 2,
                        }),
                        tg_a_exp.swizzle,
                    ),
                ),
                (
                    "tmap_b",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma2d {
                            buf: 1,
                            rows: tm_b as u32,
                            cols: tk as u32,
                            box_rows: tg_b_exp.box_dim[1],
                            box_cols: tg_b_exp.box_dim[0],
                            elem_bytes: 2,
                        }),
                        tg_b_exp.swizzle,
                    ),
                ),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_gather_a", ParamVal::Buf(3)),
                ("p_gather", ParamVal::Buf(4)),
                ("p_dw", ParamVal::Buf(5)),
                ("p_groups", ParamVal::U32(tg as u32)),
                ("p_n", ParamVal::U32(tn as u32)),
                ("p_k", ParamVal::U32(tk as u32)),
                ("p_m_tok", ParamVal::U32(tm_tok as u32)),
                ("p_m_src", ParamVal::U32(tm_b as u32)),
                ("p_m_a", ParamVal::U32(tm_a as u32)),
            ],
            vec![
                bf16_bytes(&tdy),
                bf16_bytes(&tx),
                t_offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                t_gath_a.iter().flat_map(|v| v.to_le_bytes()).collect(),
                t_gath_b.iter().flat_map(|v| v.to_le_bytes()).collect(),
                f32_bytes(&vec![0.0f32; tg * tn * tk]),
            ],
        );
        let g4_dw = read_f32s(&g4_tgmm_res.buffers[5]);
        for g in 0..tg {
            let (s0, s1) = (t_offsets[g] as usize, t_offsets[g + 1] as usize);
            for r in [0usize, 63, 128, 255] {
                for c in [0usize, 31, 64, 127] {
                    let want: f64 = (s0..s1)
                        .map(|t| {
                            let ia = t_gath_a[t];
                            let ib = t_gath_b[t];
                            if ia < 0 || (ia as usize) >= tm_a || ib < 0 || (ib as usize) >= tm_b {
                                0.0
                            } else {
                                bf16_to_f32(f32_to_bf16(tdy[(ia as usize) * tn + r])) as f64
                                    * bf16_to_f32(f32_to_bf16(tx[(ib as usize) * tk + c])) as f64
                            }
                        })
                        .sum();
                    let got = g4_dw[(g * tn + r) * tk + c] as f64;
                    assert!(
                        (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "2-CTA gather4 TGMM (g={g},{r},{c}): got={got} want={want}"
                    );
                }
            }
        }

        // 6. R6 `blackwell_can_pair` lifts the >=256 wall down to >=129 (M=192 pairs 2-CTA; M=128 stays 1-CTA).
        let b300_full = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let p_m192 = derive_gemm_plan(base_req(GemmKernelKind::Dense, 192, 4096, 4096, 1), b300_full).unwrap();
        let p_m128 = derive_gemm_plan(base_req(GemmKernelKind::Dense, 128, 4096, 4096, 1), b300_full).unwrap();
        assert!(p_m192.uses_cta_group_2, "M=192 Blackwell Dense should admit default 2-CTA: {p_m192:?}");
        assert!(!p_m128.uses_cta_group_2, "M=128 Blackwell Dense must stay 1-CTA: {p_m128:?}");

        // 7. Non-dense `cost.rs` pricing returns positive seconds for GroupedGmm and GroupedTgmm.
        for kind in [GemmKernelKind::GroupedGmm, GemmKernelKind::GroupedTgmm] {
            let req = base_req(kind, 512, 256, 256, 4);
            let p = derive_gemm_plan(req, sm90).unwrap();
            let secs = gemm_product_seconds(&req, &p, &sm90, false, super::hooked::Hooks::default(), false).unwrap();
            assert!(secs.is_some_and(|v| v > 0.0), "{kind:?} should be priced: {secs:?}");
        }
    }

    #[test]
    fn hooked_tgmm_split_pair_behavioral_ptx_eval() {
        use crate::codegen::abi::FormalParamRole;
        use crate::codegen::gemm::grouped::{
            emit_grouped_tgmm_pair, plan_grouped_tgmm_called, plan_grouped_tgmm_pair,
        };
        use crate::codegen::gemm::hooked::Hooks;
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, run_ptx_grid_3d,
        };
        use crate::codegen::tma::{BufferContract, BufferDType};

        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm100 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let (g, m, n, k) = (2usize, 256usize, 128usize, 128usize);

        let mut b = Builder::new(1);
        let lane = b.lane(0).unwrap();
        let half = b.constant(0.5).unwrap();
        let scaled = b.binary(Binary::Mul, lane, half).unwrap();
        let side = b
            .side(Dtype::Bf16, Index { group: true, row: Axis::EACH, col: Axis::EACH })
            .unwrap();
        let sum = b.binary(Binary::Add, scaled, side).unwrap();
        b.output(sum, Dtype::Bf16).unwrap();
        let ep = b.finish().unwrap();
        let hooks = Hooks { epilogue: Some(&ep), ..Hooks::default() };

        let make_spec = |target_sm: TargetSm, splits: u32| GroupedGemmSpec {
            target_sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                groups: g as u32,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_stages: 2,
                requested_splits: splits,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };

        // 1. Single-launch hooked TGMM must explicitly reject requested_splits > 1 instead of
        //    silently clamping to 1.
        let err = plan_grouped_tgmm_called(make_spec(TargetSm::Sm90a, 2), sm90, hooks)
            .expect_err("single-launch hooked TGMM must reject requested_splits > 1");
        assert!(matches!(err, EmitError::Plan(GemmPlanError::ProgramUnfit)), "{err:?}");

        // 2. Hopper split-finish pair honors requested_splits=2 and evaluates numerically exact.
        let spec_h = make_spec(TargetSm::Sm90a, 2);
        let planned_h = plan_grouped_tgmm_pair(spec_h, sm90, hooks)
            .unwrap()
            .expect("expected Hopper TGMM split-finish pair");
        assert_eq!(planned_h.sums.launch_plan.unwrap().splits, 2);
        assert_eq!(planned_h.scratch_bytes, (g * n * k * 4) as u64);

        let pair_h = emit_grouped_tgmm_pair(spec_h, sm90, hooks)
            .unwrap()
            .expect("expected emitted Hopper TGMM split-finish pair");
        let draw = |count: usize, salt: usize| -> Vec<f32> {
            (0..count)
                .map(|i| {
                    bf16_to_f32(f32_to_bf16(
                        (((i * (2 * salt + 3) + salt + 1) % 11) as f32 - 5.0) * 0.0625,
                    ))
                })
                .collect()
        };
        let dy = draw(m * n, 1);
        let x = draw(m * k, 2);
        let side_vals = draw(g * n * k, 3);
        let offsets: [u32; 3] = [0, 130, m as u32];
        let mut off_bytes = Vec::with_capacity(12);
        for v in offsets {
            off_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let sums = &pair_h.sums;
        let sums_args = [
            buf2(BufferDType::Bf16, m as u64, n as u64),
            buf2(BufferDType::Bf16, m as u64, k as u64),
            buf1(BufferDType::S32, (g + 1) as u64),
        ];
        let sums_grid = sums
            .formal_abi
            .eval_launch(TargetSm::Sm90a, &sums_args, &[], &[], None)
            .unwrap()
            .grid();
        let sums_params: Vec<(&str, ParamVal)> = sums.module.kernels[0]
            .params
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let tma = |buf: usize, rows: usize, cols: usize| {
                    let ex = sums
                        .formal_abi
                        .tma_expectations
                        .iter()
                        .find(|e| usize::from(e.param_index) == idx)
                        .unwrap();
                    ParamVal::Tma2d {
                        buf,
                        rows: rows as u32,
                        cols: cols as u32,
                        box_rows: ex.box_dim[1],
                        box_cols: ex.box_dim[0],
                        elem_bytes: 2,
                    }
                };
                let val = match p.name.as_str() {
                    "tmap_a" => tma(0, m, n),
                    "tmap_b" => tma(1, m, k),
                    "p_dy" => ParamVal::Buf(0),
                    "p_x" => ParamVal::Buf(1),
                    "p_offsets" => ParamVal::Buf(2),
                    "p_dw" => ParamVal::Buf(3),
                    "p_groups" => ParamVal::U32(g as u32),
                    "p_n" => ParamVal::U32(n as u32),
                    "p_k" => ParamVal::U32(k as u32),
                    "p_m_tok" => ParamVal::U32(m as u32),
                    "p_m_src" => ParamVal::U32(m as u32),
                    other => panic!("unexpected sums param {other}"),
                };
                (p.name.as_str(), val)
            })
            .collect();
        let sums_out = run_ptx_grid_3d(
            &sums.ptx_text,
            sums_grid,
            sums.threads_per_block,
            sums.smem_bytes,
            &sums_params,
            vec![bf16_bytes(&dy), bf16_bytes(&x), off_bytes, vec![0u8; g * n * k * 4]],
        );

        let finish = &pair_h.finish;
        let buf3 = |dt: BufferDType, d0: u64, d1: u64, d2: u64| BufferContract {
            dtype: dt,
            rank: 3,
            dims: [d0, d1, d2, 1, 0],
        };
        let finish_args = [
            sums_args[0],
            sums_args[1],
            sums_args[2],
            buf3(BufferDType::Bf16, g as u64, n as u64, k as u64),
        ];
        let finish_rets = [buf3(BufferDType::Bf16, g as u64, n as u64, k as u64)];
        let finish_grid = finish
            .formal_abi
            .eval_launch(TargetSm::Sm90a, &finish_args, &finish_rets, &[], None)
            .unwrap()
            .grid();
        assert_eq!(finish_grid, [n as u32, g as u32, 1]);
        let finish_params: Vec<(&str, ParamVal)> = finish.module.kernels[0]
            .params
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let val = match finish.formal_abi.param_roles[idx] {
                    FormalParamRole::Scratch(0) => ParamVal::Buf(0),
                    FormalParamRole::DeviceRet(0) => ParamVal::Buf(1),
                    FormalParamRole::DeviceArg(3) => ParamVal::Buf(2),
                    FormalParamRole::ScalarU32 => match p.name.as_str() {
                        "p_groups" => ParamVal::U32(g as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("unexpected finish scalar param {other}"),
                    },
                    other => panic!("unexpected finish param {} ({other:?})", p.name),
                };
                (p.name.as_str(), val)
            })
            .collect();
        let finished = run_ptx_grid_3d(
            &finish.ptx_text,
            finish_grid,
            finish.threads_per_block,
            finish.smem_bytes,
            &finish_params,
            vec![
                sums_out.buffers[3].clone(),
                vec![0u8; g * n * k * 2],
                bf16_bytes(&side_vals),
            ],
        );
        let got = read_bf16s(&finished.buffers[1]);
        let mut max_dot = 0.0f32;
        for gi in 0..g {
            let t0 = offsets[gi] as usize;
            let t1 = offsets[gi + 1] as usize;
            for r in 0..n {
                for c in 0..k {
                    let mut acc = 0.0f64;
                    for t in t0..t1 {
                        acc += f64::from(dy[t * n + r]) * f64::from(x[t * k + c]);
                    }
                    max_dot = max_dot.max(acc.abs() as f32);
                    let idx = (gi * n + r) * k + c;
                    let want = bf16_to_f32(f32_to_bf16((0.5 * acc) as f32 + side_vals[idx]));
                    assert!(got[idx].is_finite(), "non-finite BF16 output at idx={idx}: {}", got[idx]);
                    assert_eq!(
                        f32_to_bf16(got[idx]),
                        f32_to_bf16(want),
                        "hooked TGMM split-finish pair BF16 mismatch at ({gi},{r},{c}): got {} vs want {want}",
                        got[idx]
                    );
                }
            }
        }
        assert!(max_dot > 0.25, "test inputs must produce non-trivial products: max_dot={max_dot}");

        // 3. Blackwell tcgen05 split-finish pair also certifies cleanly with requested_splits=2,
        //    and `FormalKernelAbi` wire encoding round-trips `ScratchFactor::SubArgDim`.
        let pair_bw = emit_grouped_tgmm_pair(make_spec(TargetSm::Sm100a, 2), sm100, hooks)
            .unwrap()
            .expect("expected Blackwell TGMM split-finish pair");
        assert_eq!(pair_bw.sums.formal_abi.scratch_specs.len(), 1);
        let wire = crate::codegen::abi::encode_formal_abi(&pair_bw.sums.formal_abi).unwrap();
        let decoded = crate::codegen::abi::decode_formal_abi(&wire).unwrap();
        assert_eq!(decoded.scratch_specs, pair_bw.sums.formal_abi.scratch_specs);

        // 4. SM90 F8E4M3 hooked TGMM with `accumulate=true` and `requested_splits=2` must declare
        //    `%h1` and `%b_qf16x2` in `build_tgmm_finish`, pass IR certification, and accumulate accurately.
        let mut f8_b = Builder::new(1);
        let f8_lane = f8_b.lane(0).unwrap();
        let f8_half = f8_b.constant(0.5).unwrap();
        let f8_scaled = f8_b.binary(Binary::Mul, f8_lane, f8_half).unwrap();
        let f8_side = f8_b
            .side(Dtype::Bf16, Index { group: true, row: Axis::EACH, col: Axis::EACH })
            .unwrap();
        let f8_sum = f8_b.binary(Binary::Add, f8_scaled, f8_side).unwrap();
        f8_b.output(f8_sum, Dtype::F8E4M3).unwrap();
        let f8_ep = f8_b.finish().unwrap();
        let f8_hooks = Hooks { epilogue: Some(&f8_ep), ..Hooks::default() };
        let mut f8_spec = make_spec(TargetSm::Sm90a, 2);
        f8_spec.req.output_dtype = GemmOutputDType::F8E4M3;
        f8_spec.req.accumulate = true;
        let pair_f8 = emit_grouped_tgmm_pair(f8_spec, sm90, f8_hooks)
            .unwrap()
            .expect("expected SM90 F8E4M3 accumulate TGMM split-finish pair");
        let f8_fin = &pair_f8.finish;
        let f8_fin_args = [
            sums_args[0],
            sums_args[1],
            sums_args[2],
            buf3(BufferDType::F8E4M3Fn, g as u64, n as u64, k as u64),
            buf3(BufferDType::Bf16, g as u64, n as u64, k as u64),
        ];
        let f8_fin_rets = [buf3(BufferDType::F8E4M3Fn, g as u64, n as u64, k as u64)];
        let f8_fin_grid = f8_fin
            .formal_abi
            .eval_launch(TargetSm::Sm90a, &f8_fin_args, &f8_fin_rets, &[], None)
            .unwrap()
            .grid();
        let acc_f8_bytes = vec![0x38u8; g * n * k]; // +1.0 in E4M3FN
        let f8_fin_params: Vec<(&str, ParamVal)> = f8_fin.module.kernels[0]
            .params
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let val = match f8_fin.formal_abi.param_roles[idx] {
                    FormalParamRole::Scratch(0) => ParamVal::Buf(0),
                    FormalParamRole::DeviceArg(3) => ParamVal::Buf(1),
                    FormalParamRole::DeviceRet(0) => ParamVal::Buf(2),
                    FormalParamRole::DeviceArg(4) => ParamVal::Buf(3),
                    FormalParamRole::ScalarU32 => match p.name.as_str() {
                        "p_groups" => ParamVal::U32(g as u32),
                        "p_n" => ParamVal::U32(n as u32),
                        "p_k" => ParamVal::U32(k as u32),
                        other => panic!("unexpected f8 finish scalar {other}"),
                    },
                    other => panic!("unexpected f8 finish param {} ({other:?})", p.name),
                };
                (p.name.as_str(), val)
            })
            .collect();
        let f8_out = run_ptx_grid_3d(
            &f8_fin.ptx_text,
            f8_fin_grid,
            f8_fin.threads_per_block,
            f8_fin.smem_bytes,
            &f8_fin_params,
            vec![
                sums_out.buffers[3].clone(),
                acc_f8_bytes,
                vec![0u8; g * n * k],
                bf16_bytes(&side_vals),
            ],
        );
        let sums_f32: Vec<f32> = sums_out.buffers[3]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let decode_e4m3fn = |b: u8| -> f32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0x0f;
            let mant = (b & 0x07) as f32;
            let mag = if exp == 0 { mant / 512.0 } else { (1.0 + mant / 8.0) * 2.0f32.powi(i32::from(exp) - 7) };
            sign * mag
        };
        for (idx, &got_byte) in f8_out.buffers[2].iter().enumerate() {
            assert_ne!(got_byte & 0x7f, 0x7f, "unexpected FP8 NaN at idx={idx}");
            let got_f = decode_e4m3fn(got_byte);
            let want_f = 0.5 * sums_f32[idx] + side_vals[idx] + 1.0;
            assert!(
                (got_f - want_f).abs() <= 0.125 * want_f.abs().max(1.0),
                "SM90 F8E4M3 accumulate mismatch at idx={idx}: got {got_f} vs want {want_f}"
            );
        }

        // 5. Block-quantized outputs (`MxFp8` / `NvFp4`) with an F32 hook (which passes `Hooked::fits`)
        //    must be rejected by `check_gemm_grouped_caps` before F32 sums rewrite: first prove the
        //    identical F32 hook succeeds for `GemmOutputDType::F32`, then switch only `output_dtype`.
        let mut f32_b = Builder::new(1);
        let f32_lane = f32_b.lane(0).unwrap();
        let f32_half = f32_b.constant(0.5).unwrap();
        let f32_scaled = f32_b.binary(Binary::Mul, f32_lane, f32_half).unwrap();
        let f32_side = f32_b
            .side(Dtype::Bf16, Index { group: true, row: Axis::EACH, col: Axis::EACH })
            .unwrap();
        let f32_sum = f32_b.binary(Binary::Add, f32_scaled, f32_side).unwrap();
        f32_b.output(f32_sum, Dtype::F32).unwrap();
        let f32_ep = f32_b.finish().unwrap();
        let f32_hooks = Hooks { epilogue: Some(&f32_ep), ..Hooks::default() };
        let mut ok_f32_spec = make_spec(TargetSm::Sm90a, 2);
        ok_f32_spec.req.output_dtype = GemmOutputDType::F32;
        assert!(
            plan_grouped_tgmm_pair(ok_f32_spec, sm90, f32_hooks).unwrap().is_some(),
            "F32 hook control must succeed for GemmOutputDType::F32"
        );
        for bad_out in [GemmOutputDType::MxFp8, GemmOutputDType::NvFp4] {
            let mut bad_spec = ok_f32_spec;
            bad_spec.req.output_dtype = bad_out;
            assert!(
                plan_grouped_tgmm_pair(bad_spec, sm90, f32_hooks).is_err(),
                "plan_grouped_tgmm_pair must reject {bad_out:?} even with F32 hook"
            );
            assert!(
                emit_grouped_tgmm_pair(bad_spec, sm90, f32_hooks).is_err(),
                "emit_grouped_tgmm_pair must reject {bad_out:?} even with F32 hook"
            );
        }

        // 6. Non-identity operand mapping: GatheredRows (operand 3 = gather_idx) + epilogue scales
        //    (4 = a_tscale, 5 = b_col_scales) + acc_in (6) + epilogue side (7) + A read side (8).
        use crate::codegen::gemm::hooked::{Read, Stored};
        let mut rb = Builder::new(1);
        let ra = rb.lane(0).unwrap();
        let rs = rb.side(Dtype::Bf16, Index::ELEMENT).unwrap();
        let rv = rb.binary(Binary::Add, ra, rs).unwrap();
        rb.output(rv, Dtype::Bf16).unwrap();
        let read_prog = rb.finish().unwrap();
        let mut map_spec = make_spec(TargetSm::Sm90a, 2);
        map_spec.req.gather_mode = GemmGatherMode::GatheredRows;
        map_spec.req.accumulate = true;
        map_spec.epilogue_scales = GemmEpilogueScales {
            has_a_tensor_scale: true,
            has_b_tensor_scale: false,
            has_b_column_scales: true,
            has_out_tensor_scale_buf: false,
        };
        let mapped_hooks = Hooks {
            epilogue: Some(&ep),
            a: Some(Read { stored: Stored::Elements(MmaDType::Bf16), program: &read_prog }),
            b: None,
        };
        let mapped_pair = emit_grouped_tgmm_pair(map_spec, sm90, mapped_hooks)
            .unwrap()
            .expect("expected gathered + scaled + hooked TGMM split-finish pair");
        assert_eq!(mapped_pair.sums_operands, vec![0, 1, 2, 3, 8]);
        assert_eq!(mapped_pair.finish_operands, vec![0, 1, 2, 4, 5, 6, 7]);
    }

    #[test]
    fn sm80_packed_depth_bounds_cp_async_stages_and_passes_live_buffers() {
        use crate::codegen::gemm::hooked::{Hooks, Read, Stored};
        use crate::codegen::gemm::persistent::{
            Stage4GemmSpec, emit_stage4_gemm_ptx_hooked, plan_stage4_gemm_hooked,
        };
        use crate::codegen::gemm::plan::{
            GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest,
            GemmScaleMode,
        };
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let (packing, prog) = nvfp4_natural(false);
        let hooks = Hooks {
            epilogue: None,
            a: None,
            b: Some(Read { stored: Stored::Packed(packing), program: &prog }),
        };
        for (req_tk, want_stages) in [(128u32, 2u32), (256u32, 1u32)] {
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm80,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::Dense,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None,
                    gather_mode: GemmGatherMode::None,
                    m: 256,
                    n: 384,
                    k: 256,
                    groups: 1,
                    accumulate: false,
                    tiled_scales: false,
                    persistent: true,
                    uses_pdl: false,
                    uses_clc: false,
                    accurate: false,
                    requested_tile_m: 64,
                    requested_tile_n: 64,
                    requested_tile_k: req_tk,
                    requested_stages: 0,
                    requested_splits: 1,
                },
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let planned = plan_stage4_gemm_hooked(spec, sm80, hooks).unwrap();
            assert_eq!(planned.launch_plan.unwrap().stages, want_stages);
            let emitted = emit_stage4_gemm_ptx_hooked(spec, sm80, hooks)
                .expect("sm80 packed-depth GEMM must pass audit_protocol without LiveBuffers idle stages");
            assert!(emitted.smem_bytes <= sm80.max_smem_bytes);
            // Explicit stage requests above the ABI-pinned K depth must be rejected cleanly at
            // planning rather than emitting dead SMEM stages that trip LiveBuffers at audit.
            let over_spec = Stage4GemmSpec {
                req: GemmPlanRequest { requested_stages: want_stages + 1, ..spec.req },
                ..spec
            };
            assert!(
                matches!(
                    plan_stage4_gemm_hooked(over_spec, sm80, hooks),
                    Err(EmitError::Plan(GemmPlanError::SmemBudgetExceeded))
                ),
                "expected SmemBudgetExceeded for requested_stages={} > k_cap={want_stages}",
                want_stages + 1
            );
        }

        // Non-persistent packed Split-K on Blackwell (`Sm103a`, K=256, tile_k=64, splits=2): each
        // CTA executes only `ceil(4 / 2) = 2` K steps starting from stage 0, so planning must derive
        // `splits` first and cap stages at 2 (passing `LiveBuffers` and rejecting explicit 3).
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let split_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 256,
                n: 384,
                k: 256,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: false,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_stages: 0,
                requested_splits: 2,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let split_planned = plan_stage4_gemm_hooked(split_spec, sm103, hooks).unwrap();
        let split_lp = split_planned.launch_plan.unwrap();
        assert_eq!(split_lp.splits, 2);
        assert_eq!(split_lp.stages, 2);
        let split_emitted = emit_stage4_gemm_ptx_hooked(split_spec, sm103, hooks)
            .expect("sm103 non-persistent packed split-K GEMM must pass LiveBuffers");
        assert!(split_emitted.smem_bytes <= sm103.max_smem_bytes);
        let split_over = Stage4GemmSpec {
            req: GemmPlanRequest { requested_stages: 3, ..split_spec.req },
            ..split_spec
        };
        assert!(
            matches!(
                plan_stage4_gemm_hooked(split_over, sm103, hooks),
                Err(EmitError::Plan(GemmPlanError::SmemBudgetExceeded))
            ),
            "expected SmemBudgetExceeded for non-persistent packed split-K requested_stages=3 > 2"
        );

        // Persistent Ampere `GroupedGmm` (`copies_beside == true`) streams its `WsRing` across
        // tiles without resetting to slot 0, so `stages = 3` (> 2 K-tiles at K=256, tile_k=128)
        // must remain admissible and pass `audit_protocol` / `LiveBuffers`.
        let (grp_packing, grp_prog) = nvfp4_natural(true);
        let grp_hooks = Hooks {
            epilogue: None,
            a: None,
            b: Some(Read { stored: Stored::Packed(grp_packing), program: &grp_prog }),
        };
        let grp_spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 4096,
                n: 512,
                k: 256,
                groups: 2,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 128,
                requested_stages: 3,
                requested_splits: 1,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let grp_call = GroupedCall { hooks: grp_hooks, ..GroupedCall::default() };
        let grp_planned = plan_grouped_gmm_called(grp_spec, sm80, grp_call)
            .expect("SM80 persistent copies_beside GroupedGmm must admit stages=3 across streaming tiles");
        assert_eq!(grp_planned.launch_plan.unwrap().stages, 3);
        let grp_emitted = emit_grouped_gmm_ptx_called(grp_spec, sm80, grp_call)
            .expect("SM80 persistent copies_beside GroupedGmm stages=3 must pass LiveBuffers");
        assert!(grp_emitted.smem_bytes <= sm80.max_smem_bytes);

        // Non-persistent packed auto-split with explicit `requested_stages = 2` (`K=512`, `tile_k=64`,
        // `k_tiles = 8`): unbounded auto-split would pick 8 splits (1 K-step each) and reject
        // `requested_stages = 2`; constraining automatic split candidates selects 4 splits (2 K-steps
        // each, cheapest valid option) while explicit `requested_splits = 8` still fails cleanly.
        let auto_split_spec = Stage4GemmSpec {
            req: GemmPlanRequest {
                k: 512,
                requested_splits: 0,
                requested_stages: 2,
                ..split_spec.req
            },
            ..split_spec
        };
        let auto_planned = plan_stage4_gemm_hooked(auto_split_spec, sm103, hooks)
            .expect("auto-split must pick cheapest valid split count satisfying requested_stages=2");
        let auto_lp = auto_planned.launch_plan.unwrap();
        assert_eq!(auto_lp.splits, 4);
        assert_eq!(auto_lp.stages, 2);
        let auto_emitted = emit_stage4_gemm_ptx_hooked(auto_split_spec, sm103, hooks)
            .expect("sm103 non-persistent packed auto-split=4 stages=2 must pass LiveBuffers");
        assert!(auto_emitted.smem_bytes <= sm103.max_smem_bytes);
        let explicit_conflict = Stage4GemmSpec {
            req: GemmPlanRequest { requested_splits: 8, ..auto_split_spec.req },
            ..auto_split_spec
        };
        assert!(
            matches!(
                plan_stage4_gemm_hooked(explicit_conflict, sm103, hooks),
                Err(EmitError::Plan(GemmPlanError::SmemBudgetExceeded))
            ),
            "explicit requested_splits=8 with requested_stages=2 (> ceil(8/8)=1) must reject"
        );
    }

    #[test]
    fn blackwell_single_tile_persistent_dense_uses_single_tmem_turn_and_passes_live_buffers() {
        // Serving decode/admitting shapes (`M = 8`, `N = 320`/`384`, `K = 1024`, `b_kn = true`,
        // `persistent = true`, `splits > 1`) launch 1 tile per CTA (`total_tiles <= active_ctas`),
        // so Turn 1 of TMEM never executes. Allocating `tmem_turns = 1` (`256` cols instead of
        // `512`) passes `LiveBuffers` while multi-tile launches still double-buffer (`turns = 2`).
        for (target_sm, n_dim, expect_tn) in [
            (TargetSm::Sm103a, 320u32, 160u32),
            (TargetSm::Sm100a, 384u32, 192u32),
        ] {
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 8,
                n: n_dim,
                k: 1024,
                groups: 1,
                persistent: true,
                uses_clc: false,
                uses_pdl: false,
                accumulate: false,
                tiled_scales: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let lp = derive_gemm_plan(GemmPlanRequest { requested_tile_m: 64, requested_tile_n: expect_tn, ..req }, facts).unwrap();
            assert_eq!(lp.tile_n, expect_tn, "{target_sm:?} N={n_dim}: {lp:?}");
            assert_eq!(lp.tmem_turns, 1, "1-tile-per-CTA persistent dense must allocate 1 TMEM turn: {lp:?}");
            assert_eq!(lp.tmem_columns, 256, "tile_n={expect_tn} single turn must allocate 256 cols: {lp:?}");
            let spec = Stage4GemmSpec {
                target_sm,
                req: GemmPlanRequest { requested_tile_m: 64, requested_tile_n: expect_tn, ..req },
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            emit_stage4_gemm_ptx_hooked(spec, facts, Hooks::default())
                .unwrap_or_else(|e| panic!("{target_sm:?} N={n_dim} must pass LiveBuffers: {e:?}"));

            // Also exercise the exact `sums_persist` split-pair path (`output_dtype = Bf16`, `splits = 2`).
            let pair_spec = Stage4GemmSpec {
                req: GemmPlanRequest {
                    output_dtype: GemmOutputDType::Bf16,
                    requested_tile_m: 64,
                    requested_tile_n: expect_tn,
                    requested_splits: 2,
                    ..req
                },
                ..spec
            };
            let pair = emit_stage4_gemm_pair(pair_spec, facts, Hooks::default())
                .unwrap_or_else(|e| panic!("{target_sm:?} N={n_dim} split-pair must pass LiveBuffers: {e:?}"))
                .unwrap_or_else(|| panic!("{target_sm:?} N={n_dim} requested_splits=2 must emit a SplitPair"));
            assert_eq!(pair.sums.tmem_columns, 256, "{target_sm:?} N={n_dim} split-pair sums must use single-turn 256 TMEM cols");

            // Multi-tile control: large M exceeding SM count still double-buffers (`turns = 2`, `512` cols).
            let multi_req = GemmPlanRequest { m: 16384, requested_tile_m: 64, requested_tile_n: expect_tn, ..req };
            let multi_lp = derive_gemm_plan(multi_req, facts).unwrap();
            assert_eq!(multi_lp.tile_n, expect_tn);
            assert_eq!(multi_lp.tmem_turns, 2, "multi-tile persistent dense must keep 2 TMEM turns: {multi_lp:?}");
            assert_eq!(multi_lp.tmem_columns, 512);
        }
    }

    #[test]
    fn blackwell_peak_shared_tmem_smem_epilogue_mxfp4_256_and_grouped_search_behavioral() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::cost::cheapest_gemm_request_for_layout;
        use crate::codegen::gemm::GemmEpilogueScales;
        use crate::codegen::gemm::grouped::{
            GroupedCall, GroupedGemmSpec, emit_grouped_gmm_ptx_called,
        };
        use crate::codegen::gemm::persistent::{
            Stage4GemmSpec, emit_stage4_gemm_pair, emit_stage4_gemm_ptx_with_facts,
        };
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_bf16s, read_f32s, run_ptx_grid};

        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();

        // 1. Shared scale-factor TMEM unlocks `tmem_turns == 2` at `tile_n = 240` (NVFP4)
        // and `tile_n = 224, tile_k = 256` (NVFP4), and `MxFp4` at `K >= 256` defaults to `tile_k = 256`.
        let nv_240 = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::NvFp4,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            gather_mode: GemmGatherMode::None,
            m: 16384,
            n: 480,
            k: 256,
            groups: 1,
            persistent: true,
            uses_clc: false,
            uses_pdl: false,
            accumulate: false,
            tiled_scales: false,
            accurate: false,
            requested_tile_m: 128,
            requested_tile_n: 240,
            requested_tile_k: 128,
            requested_stages: 0,
            requested_splits: 1,
        };
        let p_nv240 = derive_gemm_plan(nv_240, b300).unwrap();
        assert_eq!(p_nv240.tmem_turns, 2);
        assert_eq!(p_nv240.tmem_columns, 512);

        let mx4_req = GemmPlanRequest {
            dtype: MmaDType::MxFp4,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            m: 32768,
            n: 128,
            k: 256,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            ..nv_240
        };
        let p_mx4 = derive_gemm_plan(mx4_req, b300).unwrap();
        assert_eq!(p_mx4.tile_k, 256, "MxFp4 at K>=256 must default to tile_k=256");
        assert_eq!(p_mx4.tmem_turns, 2);

        // 2. 256-expert MoE (`m_per_g = 16`) picks small `tile_m` on Blackwell (not 256!)
        // and `cheapest_gemm_request_for_layout` searches GroupedGmm tiles on Hopper & Blackwell.
        let moe_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 4096,
            n: 4096,
            k: 4096,
            groups: 256,
            persistent: true,
            uses_clc: false,
            uses_pdl: false,
            accumulate: false,
            tiled_scales: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 1,
        };
        let p_moe_bw = derive_gemm_plan(moe_req, b300).unwrap();
        assert_eq!(p_moe_bw.tile_m, 64, "256-expert m_per_g=16 BF16 GroupedGmm should pick tile_m=64");
        let p_moe_h = derive_gemm_plan(moe_req, h100).unwrap();
        assert_eq!((p_moe_h.tile_m, p_moe_h.tile_n), (64, 128));
        let (_, searched_h, _) =
            cheapest_gemm_request_for_layout(moe_req, &h100, (false, 1), GemmReads::NONE, |_, _| Ok(()))
                .unwrap();
        assert!(searched_h.tile_m == 64 && searched_h.tile_n >= 128);

        // 3. Blackwell `local_m=64` and `local_m=128` Dense BF16 GEMMs use the warp-local
        // coalesced SMEM store path (`smem_bytes >= base + local_m * 32`) and match exact math.
        for (m, n, k, tm) in [(64u32, 64u32, 64u32, 64u32), (128, 128, 64, 128)] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m,
                n,
                k,
                groups: 1,
                persistent: true,
                uses_clc: false,
                uses_pdl: false,
                accumulate: false,
                tiled_scales: false,
                accurate: false,
                requested_tile_m: tm,
                requested_tile_n: n,
                requested_tile_k: 64,
                requested_stages: 0,
                requested_splits: 1,
            };
            let lp = derive_gemm_plan(req, b300).unwrap();
            let k_out = emit_stage4_gemm_ptx_with_facts(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                b300,
            )
            .unwrap();
            let base = lp.stage_stride_bytes * lp.stages + plan::gemm_stage_trailer_bytes(lp.stages);
            let (_, _, ep_bytes) = plan::blackwell_epilogue_smem_box(
                req,
                lp.exec_family(),
                lp.tile_m,
                lp.tile_n,
                1,
                lp.splits,
                b300.max_smem_bytes - base,
                true,
            );
            assert!(ep_bytes >= tm * 64, "expected >=64B/row TMA epilogue box, got {ep_bytes}");
            assert_eq!(lp.smem_bytes, base + ep_bytes);
            assert_eq!(k_out.smem_bytes, lp.smem_bytes);
            let a_vals: Vec<f32> = (0..(m * k) as usize)
                .map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let b_vals: Vec<f32> = (0..(n * k) as usize)
                .map(|i| (((i * 5 + 1) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let a_exp = &k_out.formal_abi.tma_expectations[0];
            let b_exp = &k_out.formal_abi.tma_expectations[1];
            let res = run_ptx_grid(
                &k_out.ptx_text,
                [lp.active_ctas, 1],
                k_out.threads_per_block,
                k_out.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: m,
                            cols: k,
                            box_rows: a_exp.box_dim[1],
                            box_cols: a_exp.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: n,
                            cols: k,
                            box_rows: b_exp.box_dim[1],
                            box_cols: b_exp.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    out_bound(&k_out, 2, m, n, 2),
                    ("p_m", ParamVal::U32(m)),
                    ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)),
                ],
                vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), vec![0u8; (m * n * 2) as usize]],
            );
            let got = read_bf16s(&res.buffers[2]);
            for r in 0..m as usize {
                for c in 0..n as usize {
                    let mut acc = 0.0f32;
                    for kk in 0..k as usize {
                        acc += a_vals[r * k as usize + kk] * b_vals[c * k as usize + kk];
                    }
                    let exp = f32::from_bits(acc.to_bits() & 0xffff_0000);
                    let g = got[r * n as usize + c];
                    assert!((g - exp).abs() <= 0.125, "tm={tm} ({r},{c}) got={g} exp={exp}");
                }
            }
        }

        // 4. `build_dense_finish` 2D grid (`grid.y > 1`) + v4 vectorization + unaligned tail.
        for n in [1024u32, 1026u32] {
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: 4,
                n,
                k: 512,
                groups: 1,
                persistent: false,
                uses_clc: false,
                uses_pdl: false,
                accumulate: false,
                tiled_scales: false,
                accurate: false,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 64,
                requested_stages: 0,
                requested_splits: 2,
            };
            let pair = emit_stage4_gemm_pair(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                b300,
                Hooks::default(),
            )
            .unwrap()
            .unwrap();
            let fin = &pair.finish;
            let gy = match fin.formal_abi.grid_rules[1] {
                GridDimRule::Fixed(v) => v,
                other => panic!("unexpected finish grid.y: {other:?}"),
            };
            if n == 1024 {
                assert!(gy > 1, "N=1024 exact-divisor finish_geometry must launch >1 column block, got {gy}");
            } else {
                assert_eq!(gy, 1, "N=1026 non-multiple of 32 falls back to single column block");
            }
            let sums: Vec<f32> = (0..(4 * n) as usize)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.5)
                .collect();
            let sum_bytes: Vec<u8> = sums.iter().flat_map(|v| v.to_le_bytes()).collect();
            let res = run_ptx_grid(
                &fin.ptx_text,
                [4, gy],
                fin.threads_per_block,
                0,
                &[
                    ("p_sums", ParamVal::Buf(0)),
                    ("p_out", ParamVal::Buf(1)),
                    ("p_m", ParamVal::U32(4)),
                    ("p_n", ParamVal::U32(n)),
                ],
                vec![sum_bytes, vec![0u8; (4 * n * 2) as usize]],
            );
            let got = read_bf16s(&res.buffers[1]);
            for idx in 0..(4 * n) as usize {
                assert_eq!(got[idx], sums[idx], "n={n} idx={idx}");
            }
        }

        // 5. Scattered GroupedGmm through warp-local SMEM coalesced store with sentinel `-1`.
        let g_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 64,
            n: 64,
            k: 64,
            groups: 1,
            persistent: true,
            uses_clc: false,
            uses_pdl: false,
            accumulate: false,
            tiled_scales: false,
            accurate: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            requested_stages: 0,
            requested_splits: 1,
        };
        let g_lp = derive_gemm_plan(g_req, b300).unwrap();
        let g_gen = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: g_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            b300,
            GroupedCall { scatter: true, ..GroupedCall::default() },
        )
        .unwrap();
        let a_vals: Vec<f32> = vec![1.0f32; 64 * 64];
        let w_vals: Vec<f32> = vec![0.5f32; 64 * 64];
        let offs: Vec<u8> = [0u32, 64u32].into_iter().flat_map(u32::to_le_bytes).collect();
        let scatter: Vec<u8> = (0..64u32)
            .map(|r| if r == 1 { u32::MAX } else { 63 - r })
            .flat_map(u32::to_le_bytes)
            .collect();
        let ga_exp = &g_gen.formal_abi.tma_expectations[0];
        let gw_exp = &g_gen.formal_abi.tma_expectations[1];
        let g_res = run_ptx_grid(
            &g_gen.ptx_text,
            [g_lp.active_ctas, 1],
            g_gen.threads_per_block,
            g_gen.smem_bytes,
            &[
                (
                    "tmap_a",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma2d {
                            buf: 0,
                            rows: 64,
                            cols: 64,
                            box_rows: ga_exp.box_dim[1],
                            box_cols: ga_exp.box_dim[0],
                            elem_bytes: 2,
                        }),
                        ga_exp.swizzle,
                    ),
                ),
                (
                    "tmap_w",
                    ParamVal::Swizzled(
                        Box::new(ParamVal::Tma3d {
                            buf: 1,
                            batches: 1,
                            rows: 64,
                            cols: 64,
                            box_rows: gw_exp.box_dim[1],
                            box_cols: gw_exp.box_dim[0],
                            elem_bytes: 2,
                        }),
                        gw_exp.swizzle,
                    ),
                ),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_scatter", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_groups", ParamVal::U32(1)),
                ("p_m_src", ParamVal::U32(64)),
                ("p_m_out", ParamVal::U32(64)),
                ("p_n", ParamVal::U32(64)),
                ("p_k", ParamVal::U32(64)),
            ],
            vec![bf16_bytes(&a_vals), bf16_bytes(&w_vals), offs, scatter, vec![0u8; 64 * 64 * 4]],
        );
        let g_out = read_f32s(&g_res.buffers[4]);
        for c in 0..64 {
            assert_eq!(g_out[63 * 64 + c], 32.0, "scattered row 0 -> 63 col {c}");
            assert_eq!(g_out[62 * 64 + c], 0.0, "sentinel row 1 must not write col {c}");
            assert_eq!(g_out[61 * 64 + c], 32.0, "scattered row 2 -> 61 col {c}");
        }
    }

    #[test]
    fn sm103a_nvfp4_k96_triple_stage_and_tail_match_f64_across_1cta_and_2cta_behavioral_ptx_eval() {
        use crate::codegen::cost::gemm_product_seconds;
        use crate::codegen::gemm::GemmEpilogueScales;
        use crate::codegen::gemm::persistent::{Stage4GemmSpec, emit_stage4_gemm_ptx_with_facts};
        use crate::codegen::inst::{PtxInst, PtxStmt, Tcgen05Kind, parse_ptx_body};
        use crate::codegen::machine::launch::{ParamVal, read_f32s, run_ptx_grid};

        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let decode_e2m1 = |nib: u8| -> f64 {
            const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = MAG[(nib & 0x7) as usize];
            if (nib & 0x8) != 0 { -v } else { v }
        };
        let decode_ue4m3 = |b: u8| -> f64 {
            let exp = (b >> 3) & 0xF;
            let man = b & 0x7;
            if exp == 0 {
                (man as f64) * 2.0f64.powi(-9)
            } else {
                (1.0 + (man as f64) / 8.0) * 2.0f64.powi((exp as i32) - 7)
            }
        };
        let nibs = [0x1u8, 0x2, 0x3, 0x4, 0x9, 0xA, 0xB, 0xC];
        let scales = [0x30u8, 0x38, 0x3C, 0x40, 0x34, 0x44]; // 0.5, 1.0, 1.5, 2.0, 0.75, 3.0

        // 1. Verify B300 K=96 NVFP4 pricing reflects the +50% wide K=96 rate vs B200 K=64.
        let large_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::NvFp4,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::BlockScaledNvFp4,
            gather_mode: GemmGatherMode::None,
            m: 4096,
            n: 4096,
            k: 4096,
            groups: 1,
            persistent: true,
            uses_clc: false,
            uses_pdl: false,
            accumulate: false,
            tiled_scales: false,
            accurate: false,
            requested_tile_m: 256,
            requested_tile_n: 256,
            requested_tile_k: 256,
            requested_stages: 0,
            requested_splits: 1,
        };
        let p_b300 = derive_gemm_plan(large_req, b300).unwrap();
        let p_b200 = derive_gemm_plan(large_req, b200).unwrap();
        let t_b300 = gemm_product_seconds(&large_req, &p_b300, &b300, false, super::hooked::Hooks::default(), false).unwrap().unwrap();
        let t_b200 = gemm_product_seconds(&large_req, &p_b200, &b200, false, super::hooked::Hooks::default(), false).unwrap().unwrap();
        assert!(t_b300 < t_b200, "B300 K=96 NVFP4 ({t_b300:.6e}s) must price faster than B200 K=64 ({t_b200:.6e}s)");

        // 2. Behavioral PTX execution + ptxas 13.4 certification across:
        //    - cta_group::1 M=128 N=128 K=768 (pure K=96 3-stage triple crossing X->Y and Y->Z)
        //    - cta_group::1 M=128 N=128 K=1024 (K=96 triple + K=64 1-stage tail)
        //    - cta_group::2 M=256 N=256 K=768 (2-CTA cluster multicast + 2 SFB chunks)
        for (m, n, k, tm, tn) in [
            (128usize, 128usize, 768usize, 128u32, 128u32),
            (128, 128, 1024, 128, 128),
            (256, 256, 768, 256, 256),
        ] {
            let k_bytes = k / 2;
            let kblks = k / 16;
            let mut a = vec![0u8; m * k_bytes];
            let mut b = vec![0u8; n * k_bytes];
            let mut sfa = vec![0u8; m * kblks];
            let mut sfb = vec![0u8; n * kblks];
            for r in 0..m {
                for byte in 0..k_bytes {
                    let lo = nibs[(r * 3 + byte * 5 + 1) % nibs.len()];
                    let hi = nibs[(r * 5 + byte * 7 + 2) % nibs.len()];
                    a[r * k_bytes + byte] = (lo & 0xF) | ((hi & 0xF) << 4);
                }
                for kb in 0..kblks {
                    sfa[r * kblks + kb] = scales[(r * 3 + kb * 7) % scales.len()];
                }
            }
            for c in 0..n {
                for byte in 0..k_bytes {
                    let lo = nibs[(c * 7 + byte * 3 + 2) % nibs.len()];
                    let hi = nibs[(c * 11 + byte * 5 + 3) % nibs.len()];
                    b[c * k_bytes + byte] = (lo & 0xF) | ((hi & 0xF) << 4);
                }
                for kb in 0..kblks {
                    sfb[c * kblks + kb] = scales[(c * 5 + kb * 11 + 1) % scales.len()];
                }
            }
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::NvFp4,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledNvFp4,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                groups: 1,
                persistent: true,
                uses_clc: false,
                uses_pdl: false,
                accumulate: false,
                tiled_scales: false,
                accurate: false,
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: 256,
                requested_stages: 0,
                requested_splits: 1,
            };
            let lp = derive_gemm_plan(req, b300).unwrap();
            let kern = emit_stage4_gemm_ptx_with_facts(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                b300,
            )
            .unwrap();
            let body_lines: Vec<&str> = kern
                .ptx_text
                .split_once('{')
                .unwrap()
                .1
                .rsplit_once('}')
                .unwrap()
                .0
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with("//") && !l.starts_with('.'))
                .collect();
            let k96_count = parse_ptx_body(&body_lines)
                .unwrap()
                .iter()
                .filter(|s| {
                    matches!(
                        s,
                        PtxStmt::Op {
                            inst: PtxInst::Tcgen05Mma { kind: Tcgen05Kind::Mxf4Nvf4Block16, .. },
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(k96_count, 8, "expected 8 K=96 block16 MMAs per 3-stage triple");
            let tma_a = kern.formal_abi.tma_expectations[0];
            let tma_b = kern.formal_abi.tma_expectations[1];
            let res = run_ptx_grid(
                &kern.ptx_text,
                [lp.active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: m as u32,
                            cols: k_bytes as u32,
                            box_rows: tma_a.box_dim[1],
                            box_cols: tma_a.box_dim[0],
                            elem_bytes: 1,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: n as u32,
                            cols: k_bytes as u32,
                            box_rows: tma_b.box_dim[1],
                            box_cols: tma_b.box_dim[0],
                            elem_bytes: 1,
                        },
                    ),
                    ("p_sfa", ParamVal::Buf(2)),
                    ("p_sfb", ParamVal::Buf(3)),
                    out_bound(&kern, 4, m as u32, n as u32, 4),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![a.clone(), b.clone(), sfa.clone(), sfb.clone(), vec![0u8; m * n * 4]],
            );
            let out = read_f32s(&res.buffers[4]);
            let probe_rows: &[usize] = if m == 256 {
                &[0, 31, 32, 127, 128, 159, 255]
            } else {
                &[0, 31, 32, 63, 95, 127]
            };
            let probe_cols: &[usize] = if n == 256 {
                &[0, 31, 32, 127, 128, 159, 255]
            } else {
                &[0, 31, 32, 63, 95, 127]
            };
            for &r in probe_rows {
                for &c in probe_cols {
                    let got = out[r * n + c] as f64;
                    let mut want = 0.0f64;
                    for kk in 0..k {
                        let an = (a[r * k_bytes + (kk >> 1)] >> ((kk & 1) * 4)) & 0xF;
                        let bn = (b[c * k_bytes + (kk >> 1)] >> ((kk & 1) * 4)) & 0xF;
                        let av = decode_e2m1(an) * decode_ue4m3(sfa[r * kblks + kk / 16]);
                        let bv = decode_e2m1(bn) * decode_ue4m3(sfb[c * kblks + kk / 16]);
                        want += av * bv;
                    }
                    assert!(
                        got.is_finite() && (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "sm_103a K=96 ({m}x{n}x{k}) ({r},{c}): got={got} want={want}"
                    );
                }
            }

            // Verify `emitted_work.macs_4_k96` and `emitted_floor` 24576-rate billing.
            {
                use crate::codegen::floor::Evidence;
                use crate::codegen::tma::{BufferContract, BufferDType};
                use rime_facts::bounds::{Capacity, Demand, SkuBounds};

                let k96_depth = (k / 768) * 768;
                let expected_k96_macs = (m * n * k96_depth) as u64;
                let expected_total_macs = (m * n * k) as u64;
                let args = [
                    BufferContract { dtype: BufferDType::U8, rank: 2, dims: [m as u64, k_bytes as u64, 1, 1, 1] },
                    BufferContract { dtype: BufferDType::U8, rank: 2, dims: [n as u64, k_bytes as u64, 1, 1, 1] },
                    BufferContract { dtype: BufferDType::U8, rank: 2, dims: [m as u64, kblks as u64, 1, 1, 1] },
                    BufferContract { dtype: BufferDType::U8, rank: 2, dims: [n as u64, kblks as u64, 1, 1, 1] },
                ];
                let rets = [BufferContract { dtype: BufferDType::F32, rank: 2, dims: [m as u64, n as u64, 1, 1, 1] }];
                let ev = Evidence::of(&kern, &args, &rets, &[]).expect("K96 floor evidence");
                let (priced, _) = crate::codegen::cost::gemm_launch_geometry(&req, &lp, &b300, GemmReads::NONE).unwrap();
                assert_eq!(priced.nvfp4_k96_flops, 2.0 * ev.work.macs_4_k96 as f64);
                assert_eq!(priced.nvfp4_flops + priced.nvfp4_k96_flops, 2.0 * expected_total_macs as f64);
                assert_eq!(ev.work.macs_4_k96, expected_k96_macs, "K96 MAC tally for {m}x{n}x{k}");
                assert_eq!(
                    ev.work.macs.get(&4).copied().unwrap_or(0),
                    expected_total_macs,
                    "total FP4 MAC tally for {m}x{n}x{k}"
                );
                let limits = SkuBounds::for_sku("b300").unwrap();
                let cap = limits.tensor_macs_4_k96.as_ref().unwrap().capacity;
                assert_eq!(cap.rate.units / cap.rate.cycles, 24_576);
                let active = Capacity { instances: ev.shape.ctas.min(u64::from(limits.sms)).into(), ..cap };
                assert!(
                    ev.bound.terms.iter().any(|term| matches!(
                        term.demand,
                        Demand::Rate(c, n_work) if c == active && n_work == u128::from(expected_k96_macs)
                    )),
                    "emitted_floor must bill 24576 MACs/SM/cycle for {m}x{n}x{k}: {:?}",
                    ev.bound.terms
                );
            }
        }
    }

    #[test]
    fn legacy_blackwell_cluster_directive_and_narrow_tmem_min_certify() {
        // 1. Legacy Blackwell dense specs with explicit cluster sizes exceeding `cta_group`
        //    (`cluster_ctas = 2, group2 = false` and `cluster_ctas = 4, group2 = true`) must emit
        //    matching `.reqnctapercluster` directives and certify cleanly.
        for (tile_m, cluster_ctas, uses_cta_group_2) in [(128u32, 2u32, false), (256, 4, true)] {
            let spec = GemmCodegenSpec {
                symbol: format!("legacy_cluster_m{tile_m}_c{cluster_ctas}"),
                target_sm: TargetSm::Sm100a,
                dtype: MmaDType::Bf16,
                tile_m,
                tile_n: 64,
                tile_k: 64,
                stages: 2,
                swizzle: SwizzleMode::B128,
                cluster_ctas,
                allow_nonportable_cluster: false,
                uses_cta_group_2,
                uses_pdl: false,
            };
            let kern = emit_gemm_ptx(&spec)
                .unwrap_or_else(|e| panic!("M={tile_m} cluster={cluster_ctas} g2={uses_cta_group_2}: {e:?}"));
            assert_eq!(kern.formal_abi.required_cluster, [cluster_ctas, 1, 1]);
        }

        // 2. Narrow Blackwell `tile_n ∈ {8, 16}` preserves the 32-column hardware TMEM minimum
        //    via `single_turn_tmem_cols` instead of halving 32 into illegal 16.
        for tile_n in [8u32, 16u32] {
            let spec = GemmCodegenSpec {
                symbol: format!("legacy_narrow_n{tile_n}"),
                target_sm: TargetSm::Sm100a,
                dtype: MmaDType::Bf16,
                tile_m: 128,
                tile_n,
                tile_k: 64,
                stages: 2,
                swizzle: SwizzleMode::B128,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
            };
            let kern = emit_gemm_ptx(&spec)
                .unwrap_or_else(|e| panic!("narrow tile_n={tile_n} must certify with 32 TMEM cols: {e:?}"));
            assert_eq!(kern.tmem_columns, 32, "tile_n={tile_n} must allocate >= 32 TMEM cols");
        }
    }

    #[test]
    fn sm86_tf32_dense_gmm_and_tgmm_round_inputs_rna_instead_of_truncating_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{ParamVal, read_f32s, run_ptx_grid};

        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        // 1.0 + 0.75 * 2^-10: RZ truncation gives 1.0, while RNA rounding gives 1.0 + 2^-10.
        let near_up = f32::from_bits(0x3f80_1800);
        let expected_rna = f32::from_bits(0x3f80_2000);
        assert_eq!(f32::from_bits(near_up.to_bits() & !0x1fff), 1.0);
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        // 1. Dense TF32 on sm_86: 64x64x16 with row 0 holding `near_up`, row 1 holding NaN, row 2 holding +Inf.
        let (m, n, k) = (64usize, 64usize, 16usize);
        let mut a = vec![0.0f32; m * k];
        a[0] = near_up;
        a[k] = f32::from_bits(0x7fff_ffff);
        a[2 * k] = f32::INFINITY;
        let mut b = vec![0.0f32; n * k];
        b[0] = 1.0;
        let dense_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Tf32,
            output_dtype: GemmOutputDType::F32,
            scale_mode: GemmScaleMode::None,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            persistent: false,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 16,
            ..base_stage4_req()
        };
        let dense_kern = emit_stage4_gemm_ptx_with_facts(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm86,
                req: dense_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm86,
        )
        .unwrap();
        let dense_res = run_ptx_grid(
            &dense_kern.ptx_text,
            [1, 1],
            dense_kern.threads_per_block,
            dense_kern.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ],
            vec![f32_bytes(&a), f32_bytes(&b), vec![0u8; m * n * 4]],
        );
        let dense_out = read_f32s(&dense_res.buffers[2]);
        assert_eq!(dense_out[0].to_bits(), expected_rna.to_bits(), "dense TF32 must round RNA");
        assert!(dense_out[n].is_nan(), "dense TF32 must preserve NaN (0x7fffffff must not carry)");
        assert!(dense_out[2 * n].is_infinite() && dense_out[2 * n].is_sign_positive());

        // 2. GroupedGmm TF32 on sm_86.
        let offs = [0i32, m as i32];
        let off_bytes: Vec<u8> = offs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            groups: 1,
            persistent: true,
            ..dense_req
        };
        let gmm_kern = emit_grouped_gmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm86,
                req: gmm_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm86,
        )
        .unwrap();
        let gmm_plan = derive_gemm_plan(gmm_req, sm86).unwrap();
        let gmm_res = run_ptx_grid(
            &gmm_kern.ptx_text,
            [gmm_plan.active_ctas, 1],
            gmm_kern.threads_per_block,
            gmm_kern.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_m_src", ParamVal::U32(m as u32)),
                ("p_m_out", ParamVal::U32(m as u32)),
            ],
            vec![f32_bytes(&a), f32_bytes(&b), off_bytes.clone(), vec![0u8; m * n * 4]],
        );
        let gmm_out = read_f32s(&gmm_res.buffers[3]);
        assert_eq!(gmm_out[0].to_bits(), expected_rna.to_bits(), "grouped_gmm TF32 must round RNA");
        assert!(gmm_out[n].is_nan(), "grouped_gmm TF32 must preserve NaN");

        // 3. GroupedTgmm TF32 on sm_86 (`dW[N, K] = dY[M, N]^T @ X[M, K]`).
        let (tm, tn, tk) = (16usize, 64usize, 64usize);
        let mut dy = vec![0.0f32; tm * tn];
        dy[0] = near_up;
        dy[1] = f32::from_bits(0x7fff_ffff);
        let mut x = vec![0.0f32; tm * tk];
        x[0] = 1.0;
        let tgmm_offs = [0i32, tm as i32];
        let tgmm_off_bytes: Vec<u8> = tgmm_offs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Tf32,
            output_dtype: GemmOutputDType::F32,
            scale_mode: GemmScaleMode::None,
            groups: 1,
            m: tm as u32,
            n: tn as u32,
            k: tk as u32,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 16,
            requested_splits: 1,
            ..base_stage4_req()
        };
        let tgmm_kern = emit_grouped_tgmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm86,
                req: tgmm_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm86,
        )
        .unwrap();
        let tgmm_plan = derive_gemm_plan(tgmm_req, sm86).unwrap();
        let tgmm_res = run_ptx_grid(
            &tgmm_kern.ptx_text,
            [tgmm_plan.active_ctas, 1],
            tgmm_kern.threads_per_block,
            tgmm_kern.smem_bytes,
            &[
                ("p_dy", ParamVal::Buf(0)),
                ("p_x", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_dw", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(tn as u32)),
                ("p_k", ParamVal::U32(tk as u32)),
                ("p_m_tok", ParamVal::U32(tm as u32)),
                ("p_m_src", ParamVal::U32(tm as u32)),
            ],
            vec![f32_bytes(&dy), f32_bytes(&x), tgmm_off_bytes, vec![0u8; tn * tk * 4]],
        );
        let tgmm_out = read_f32s(&tgmm_res.buffers[3]);
        assert_eq!(tgmm_out[0].to_bits(), expected_rna.to_bits(), "grouped_tgmm TF32 must round RNA");
        assert!(tgmm_out[tk].is_nan(), "grouped_tgmm TF32 must preserve NaN");

        // 4. Hopper sm_90a Dense b_kn=true (`Staging::add_n_minor` -> `emit_transpose`) and GroupedTgmm (`emit_tgmm_transpose_stage`).
        let mut sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        sm90.multiprocessors = 2;
        let h_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Tf32,
            output_dtype: GemmOutputDType::F32,
            scale_mode: GemmScaleMode::None,
            m: 64,
            n: 64,
            k: 32,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 32,
            requested_stages: 2,
            ..base_stage4_req()
        };
        let h_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: h_req,
            b_kn: true,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let h_plan = plan_stage4_gemm_with_facts(h_spec, sm90).unwrap().launch_plan.unwrap();
        assert!(!h_plan.b_uses_tma, "Hopper b_kn=true TF32 stages B via emit_transpose");
        let h_kern = emit_stage4_gemm_ptx_with_facts(h_spec, sm90).unwrap();
        let mut ha = vec![0.0f32; 64 * 32];
        ha[0] = 1.0;
        let mut hb_kn = vec![0.0f32; 32 * 64];
        hb_kn[0] = near_up;
        hb_kn[1] = f32::from_bits(0x7fff_ffff);
        let tma_for = |param_idx: usize, buf: usize, rows: u32, cols: u32| {
            let expected = h_kern
                .formal_abi
                .tma_expectations
                .iter()
                .find(|t| usize::from(t.param_index) == param_idx)
                .unwrap();
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d {
                    buf,
                    rows,
                    cols,
                    box_rows: expected.box_dim[1],
                    box_cols: expected.box_dim[0],
                    elem_bytes: 4,
                }),
                expected.swizzle,
            )
        };
        let h_params: Vec<(&str, ParamVal)> = h_kern
            .module
            .kernels[0]
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let v = match p.name.as_str() {
                    "tmap_a" => tma_for(i, 0, 64, 32),
                    "tmap_out" => tma_for(i, 2, 64, 64),
                    "p_b" => ParamVal::Buf(1),
                    "p_out" => ParamVal::Buf(2),
                    "p_m" => ParamVal::U32(64),
                    "p_n" => ParamVal::U32(64),
                    "p_k" => ParamVal::U32(32),
                    other => panic!("unexpected Hopper dense TF32 param {other}"),
                };
                (p.name.as_str(), v)
            })
            .collect();
        let h_res = run_ptx_grid(
            &h_kern.ptx_text,
            [h_plan.active_ctas, 1],
            h_kern.threads_per_block,
            h_kern.smem_bytes,
            &h_params,
            vec![f32_bytes(&ha), f32_bytes(&hb_kn), vec![0u8; 64 * 64 * 4]],
        );
        let h_out = read_f32s(&h_res.buffers[2]);
        assert_eq!(h_out[0].to_bits(), expected_rna.to_bits(), "Hopper b_kn=true staged TF32 B must round RNA");
        assert!(h_out[1].is_nan(), "Hopper b_kn=true staged TF32 B must preserve NaN");

        let ht_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Tf32,
            output_dtype: GemmOutputDType::F32,
            scale_mode: GemmScaleMode::None,
            groups: 1,
            m: 32,
            n: 64,
            k: 64,
            persistent: true,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 32,
            requested_stages: 2,
            requested_splits: 1,
            ..base_stage4_req()
        };
        let ht_kern = emit_grouped_tgmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm90a,
                req: ht_req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            },
            sm90,
        )
        .unwrap();
        let ht_plan = derive_gemm_plan(ht_req, sm90).unwrap();
        let mut hdy = vec![0.0f32; 32 * 64];
        hdy[0] = near_up;
        hdy[1] = f32::from_bits(0x7fff_ffff);
        let mut hx = vec![0.0f32; 32 * 64];
        hx[0] = 1.0;
        let ht_offs: Vec<u8> = [0i32, 32i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let ht_res = run_ptx_grid(
            &ht_kern.ptx_text,
            [ht_plan.active_ctas, 1],
            ht_kern.threads_per_block,
            ht_kern.smem_bytes,
            &[
                ("p_dy", ParamVal::Buf(0)),
                ("p_x", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_dw", ParamVal::Buf(3)),
                ("p_groups", ParamVal::U32(1)),
                ("p_n", ParamVal::U32(64)),
                ("p_k", ParamVal::U32(64)),
                ("p_m_tok", ParamVal::U32(32)),
                ("p_m_src", ParamVal::U32(32)),
            ],
            vec![f32_bytes(&hdy), f32_bytes(&hx), ht_offs, vec![0u8; 64 * 64 * 4]],
        );
        let ht_out = read_f32s(&ht_res.buffers[3]);
        assert_eq!(ht_out[0].to_bits(), expected_rna.to_bits(), "Hopper TGMM TF32 must round RNA");
        assert!(ht_out[64].is_nan(), "Hopper TGMM TF32 must preserve NaN");
    }

    #[test]
    fn hopper_peak_tgmm_smem_epilogue_256n_and_dense_split_k_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, read_bf16s, read_f32s, run_ptx_grid, s32_bytes,
        };

        let mut sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let h100_full = sm90;
        // 1. Wave-derived `tile_n = 256` on H100 `GroupedTgmm` (`[1024, 3584]` dW -> 1 wave of 112 tiles vs 2 waves of 224).
        let wide_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            m: 2048,
            n: 1024,
            k: 3584,
            groups: 1,
            persistent: true,
            uses_pdl: false,
            ..base_stage4_req()
        };
        let wide_plan = derive_gemm_plan(wide_req, h100_full).unwrap();
        assert_eq!((wide_plan.tile_m, wide_plan.tile_n), (128, 256));
        assert!(wide_plan.stages >= 4, "128x256 TGMM + SMEM epilogue must hold >=4 stages: {wide_plan:?}");

        sm90.multiprocessors = 4;

        // 2. Hopper `GroupedTgmm` `128x256` BF16 with `stmatrix` SMEM coalesced 16B epilogue, ragged
        //    group boundaries `offsets = [0, 37, 99]`, and `accumulate = true`.
        {
            let (m_tok, n_dim, k_dim, groups) = (99usize, 128usize, 256usize, 2usize);
            let dy: Vec<f32> = (0..m_tok * n_dim)
                .map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let x: Vec<f32> = (0..m_tok * k_dim)
                .map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let init_dw: Vec<f32> = (0..groups * n_dim * k_dim)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
                .collect();
            let offsets = [0i32, 37, 99];
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                m: m_tok as u32,
                n: n_dim as u32,
                k: k_dim as u32,
                groups: groups as u32,
                accumulate: true,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 256,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let kern = emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                sm90,
            )
            .unwrap();
            assert!(kern.ptx_text.contains("stmatrix.sync.aligned.m8n8.x4.shared.b16"));
            assert!(kern.ptx_text.contains("st.global.v4.b32"));
            let tma_a = kern.formal_abi.tma_expectations[0];
            let tma_b = kern.formal_abi.tma_expectations[1];
            let res = run_ptx_grid(
                &kern.ptx_text,
                [sm90.multiprocessors, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: m_tok as u32,
                            cols: n_dim as u32,
                            box_rows: tma_a.box_dim[1],
                            box_cols: tma_a.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: m_tok as u32,
                            cols: k_dim as u32,
                            box_rows: tma_b.box_dim[1],
                            box_cols: tma_b.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_acc_in", ParamVal::Buf(3)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                vec![bf16_bytes(&dy), bf16_bytes(&x), s32_bytes(&offsets), bf16_bytes(&init_dw)],
            );
            let out = read_bf16s(&res.buffers[3]);
            for g in 0..groups {
                let t0 = offsets[g] as usize;
                let t1 = offsets[g + 1] as usize;
                for r in [0usize, 31, 64, 127] {
                    for c in [0usize, 63, 128, 255] {
                        let idx = (g * n_dim + r) * k_dim + c;
                        let mut want = init_dw[idx] as f64;
                        for t in t0..t1 {
                            want += (dy[t * n_dim + r] as f64) * (x[t * k_dim + c] as f64);
                        }
                        let got = out[idx] as f64;
                        assert!(
                            (got - want).abs() <= 1e-2 * want.abs().max(1.0),
                            "Hopper 128x256 BF16 TGMM SMEM epilogue g={g} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }
        }

        // 3. Hopper `GroupedTgmm` F32 `splits = 2` with SMEM coalesced `red.global.add.v4.f32`.
        {
            let (m_tok, n_dim, k_dim, groups) = (160usize, 128usize, 128usize, 2usize);
            let dy: Vec<f32> = (0..m_tok * n_dim)
                .map(|i| (((i * 5 + 1) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let x: Vec<f32> = (0..m_tok * k_dim)
                .map(|i| (((i * 3 + 2) % 7) as f32 - 3.0) * 0.25)
                .collect();
            let offsets = [0i32, 73, 160];
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                m: m_tok as u32,
                n: n_dim as u32,
                k: k_dim as u32,
                groups: groups as u32,
                accumulate: false,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_splits: 2,
                ..base_stage4_req()
            };
            let kern = emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                sm90,
            )
            .unwrap();
            assert!(kern.ptx_text.contains("red.global.add.v4.f32"));
            let tma_a = kern.formal_abi.tma_expectations[0];
            let tma_b = kern.formal_abi.tma_expectations[1];
            let res = run_ptx_grid(
                &kern.ptx_text,
                [sm90.multiprocessors, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    (
                        "tmap_a",
                        ParamVal::Tma2d {
                            buf: 0,
                            rows: m_tok as u32,
                            cols: n_dim as u32,
                            box_rows: tma_a.box_dim[1],
                            box_cols: tma_a.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    (
                        "tmap_b",
                        ParamVal::Tma2d {
                            buf: 1,
                            rows: m_tok as u32,
                            cols: k_dim as u32,
                            box_rows: tma_b.box_dim[1],
                            box_cols: tma_b.box_dim[0],
                            elem_bytes: 2,
                        },
                    ),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                vec![
                    bf16_bytes(&dy),
                    bf16_bytes(&x),
                    s32_bytes(&offsets),
                    vec![0u8; groups * n_dim * k_dim * 4],
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for g in 0..groups {
                let t0 = offsets[g] as usize;
                let t1 = offsets[g + 1] as usize;
                for r in [0usize, 47, 64, 127] {
                    for c in [0usize, 31, 95, 127] {
                        let idx = (g * n_dim + r) * k_dim + c;
                        let mut want = 0.0f64;
                        for t in t0..t1 {
                            want += (dy[t * n_dim + r] as f64) * (x[t * k_dim + c] as f64);
                        }
                        let got = out[idx] as f64;
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "Hopper F32 TGMM split-K v4 red g={g} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }
        }

        // 4. Hopper Dense Split-K F32 (`TmaReduceAdd` `cp.reduce.async.bulk.tensor.2d...add`) in both
        //    ping-pong (`requested_tile_m = 0`) and cooperative (`requested_tile_m = 128`) schedules,
        //    plus Hopper `emit_stage4_gemm_pair` (`Launch::Sums` + `Launch::Finish`).
        {
            // The only CTA revisits both splits. Five K tiles give the two
            // turns different lengths and the next row tile wraps the ring.
            sm90.multiprocessors = 1;
            let (m_dim, n_dim, k_dim) = (128usize, 128usize, 320usize);
            let a: Vec<f32> = (0..m_dim * k_dim)
                .map(|i| (((i * 7 + 1) % 9) as f32 - 4.0) * 0.25)
                .collect();
            let b: Vec<f32> = (0..n_dim * k_dim)
                .map(|i| (((i * 5 + 3) % 9) as f32 - 4.0) * 0.25)
                .collect();
            for req_tm in [0u32, 128u32] {
                let req = GemmPlanRequest {
                    kind: GemmKernelKind::Dense,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None,
                    m: m_dim as u32,
                    n: n_dim as u32,
                    k: k_dim as u32,
                    groups: 1,
                    accumulate: false,
                    persistent: true,
                    uses_pdl: false,
                    requested_tile_m: req_tm,
                    requested_tile_n: 128,
                    requested_tile_k: 64,
                    requested_splits: 2,
                    ..base_stage4_req()
                };
                let spec = Stage4GemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                let plan = plan_stage4_gemm_with_facts(spec, sm90).unwrap().launch_plan.unwrap();
                assert_eq!(plan.pingpong, req_tm == 0, "{plan:?}");
                assert_eq!(req.k.div_ceil(plan.tile_k) % plan.splits, 1);
                let kern = emit_stage4_gemm_ptx_with_facts(spec, sm90).unwrap();
                assert_eq!(kern.formal_abi.zeroed_ret_indices, vec![0]);
                let tma_a = kern.formal_abi.tma_expectations[0];
                let tma_b = kern.formal_abi.tma_expectations[1];
                let tma_o = kern.formal_abi.tma_expectations[2];
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [sm90.multiprocessors, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &[
                        (
                            "tmap_a",
                            ParamVal::Tma2d {
                                buf: 0,
                                rows: m_dim as u32,
                                cols: k_dim as u32,
                                box_rows: tma_a.box_dim[1],
                                box_cols: tma_a.box_dim[0],
                                elem_bytes: 2,
                            },
                        ),
                        (
                            "tmap_b",
                            ParamVal::Tma2d {
                                buf: 1,
                                rows: n_dim as u32,
                                cols: k_dim as u32,
                                box_rows: tma_b.box_dim[1],
                                box_cols: tma_b.box_dim[0],
                                elem_bytes: 2,
                            },
                        ),
                        (
                            "tmap_out",
                            ParamVal::Writable(Box::new(ParamVal::Tma2d {
                                buf: 2,
                                rows: m_dim as u32,
                                cols: n_dim as u32,
                                box_rows: tma_o.box_dim[1],
                                box_cols: tma_o.box_dim[0],
                                elem_bytes: 4,
                            })),
                        ),
                        ("p_m", ParamVal::U32(m_dim as u32)),
                        ("p_n", ParamVal::U32(n_dim as u32)),
                        ("p_k", ParamVal::U32(k_dim as u32)),
                    ],
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m_dim * n_dim * 4]],
                );
                let out = read_f32s(&res.buffers[2]);
                for r in [0usize, 31, 64, 127] {
                    for c in [0usize, 31, 95, 127] {
                        let mut want = 0.0f64;
                        for k in 0..k_dim {
                            want += (a[r * k_dim + k] as f64) * (b[c * k_dim + k] as f64);
                        }
                        let got = out[r * n_dim + c] as f64;
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "Hopper dense Split-K TMA reduce tm={req_tm} ({r},{c}): got={got} want={want}"
                        );
                    }
                }
            }

            // Hopper split pair (`Sums` + `Finish`) for BF16 output with explicit `requested_splits = 2`.
            let pair = emit_stage4_gemm_pair(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm90a,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::Dense,
                        dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::Bf16,
                        epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::None,
                        m: m_dim as u32,
                        n: n_dim as u32,
                        k: k_dim as u32,
                        groups: 1,
                        persistent: true,
                        uses_pdl: false,
                        requested_splits: 2,
                        ..base_stage4_req()
                    },
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                sm90,
                Hooks::default(),
            )
            .unwrap()
            .expect("Hopper dense split pair must plan and certify");
            assert!(pair.sums.ptx_text.contains("red.global.add.f32"));
            assert!(pair.finish.ptx_text.contains("st.global."));
        }
    }

    #[test]
    fn blackwell_tma_smem_epilogue_prefix_bsearch_gathered_hoist_and_wo_v4() {
        use crate::codegen::abi::FormalParamRole;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid, s32_bytes,
        };
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let dense_spec = |req| Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let tma2 = |k: &GeneratedKernel, idx: usize, buf: usize, rows: u32, cols: u32| {
            let e = k.formal_abi.tma_expectations[idx];
            ParamVal::Tma2d { buf, rows, cols, box_rows: e.box_dim[1], box_cols: e.box_dim[0], elem_bytes: 2 }
        };

        // 1. Double-buffered 2D `TmaStore` (`128x128x128` BF16, 4×32-col chunks exercising `%r_ep_buf` ping-pong).
        {
            let (m, n, k) = (128u32, 128u32, 128u32);
            let req = GemmPlanRequest {
                m, n, k,
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                ..base_stage4_req()
            };
            let kern = emit_stage4_gemm_ptx_with_facts(dense_spec(req), b300).unwrap();
            assert!(kern.formal_abi.param_roles.contains(&FormalParamRole::TmaOutput(0)));
            let lp = plan_stage4_gemm_with_facts(dense_spec(req), b300).unwrap().launch_plan.unwrap();
            let a: Vec<f32> = (0..(m * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.125))).collect();
            let b: Vec<f32> = (0..(n * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 3) % 9) as f32 - 4.0) * 0.125))).collect();
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[("tmap_a", tma2(&kern, 0, 0, m, k)), ("tmap_b", tma2(&kern, 1, 1, n, k)), out_bound(&kern, 2, m, n, 2), ("p_m", ParamVal::U32(m)), ("p_n", ParamVal::U32(n)), ("p_k", ParamVal::U32(k))],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; (m * n * 2) as usize]],
            );
            let got = read_bf16s(&res.buffers[2]);
            for r in [0usize, 17, 63, 64, 95, 127] {
                for c in [0usize, 15, 31, 32, 64, 96, 127] {
                    let want = bf16_to_f32(f32_to_bf16((0..k as usize).map(|p| a[r * k as usize + p] * b[c * k as usize + p]).sum()));
                    assert!((got[r * n as usize + c] - want).abs() <= 1e-2, "TmaStore ({r},{c}): got {} want {want}", got[r * n as usize + c]);
                }
            }
        }

        // 2. Blackwell Split-K F32 double-buffered 2D `TmaReduceAdd` (`splits=2`, `TmaOutput(0)`).
        {
            let (m, n, k) = (64u32, 128u32, 256u32);
            let req = GemmPlanRequest {
                m, n, k,
                output_dtype: GemmOutputDType::F32,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_splits: 2,
                ..base_stage4_req()
            };
            let kern = emit_stage4_gemm_ptx_with_facts(dense_spec(req), b300).unwrap();
            assert!(kern.formal_abi.param_roles.contains(&FormalParamRole::TmaOutput(0)));
            let lp = plan_stage4_gemm_with_facts(dense_spec(req), b300).unwrap().launch_plan.unwrap();
            assert_eq!(lp.splits, 2);
            let a: Vec<f32> = (0..(m * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 2) % 9) as f32 - 4.0) * 0.125))).collect();
            let b: Vec<f32> = (0..(n * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 5) % 11) as f32 - 5.0) * 0.125))).collect();
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[("tmap_a", tma2(&kern, 0, 0, m, k)), ("tmap_b", tma2(&kern, 1, 1, n, k)), out_bound(&kern, 2, m, n, 4), ("p_m", ParamVal::U32(m)), ("p_n", ParamVal::U32(n)), ("p_k", ParamVal::U32(k))],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; (m * n * 4) as usize]],
            );
            let got = read_f32s(&res.buffers[2]);
            for r in [0usize, 15, 32, 63] {
                for c in [0usize, 16, 63, 64, 127] {
                    let want: f32 = (0..k as usize).map(|p| a[r * k as usize + p] * b[c * k as usize + p]).sum();
                    assert!((got[r * n as usize + c] - want).abs() <= 1e-2, "TmaReduceAdd ({r},{c}): got {} want {want}", got[r * n as usize + c]);
                }
            }
        }

        // 3. Blackwell `GroupedGmm`: O(log G) SMEM prefix bsearch (empty experts), hoisted gathered-A
        //    with partial K-tail (`K=104`, 16 B-aligned, not multiple of 64) + OOB gather rows, and
        //    128 B/row F32 `coalesced_acc`.
        {
            let (g, m_src, m_out, n, k) = (6u32, 96u32, 200u32, 128u32, 104u32);
            let offsets: [i32; 7] = [0, 0, 70, 70, 70, 145, 200];
            let gather: Vec<i32> = (0..m_out as usize).map(|i| if i % 19 == 7 { 500 } else { ((i * 11 + 3) % m_src as usize) as i32 }).collect();
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                gather_mode: GemmGatherMode::GatheredRows,
                output_dtype: GemmOutputDType::F32,
                m: m_out, n, k, groups: g,
                accumulate: true,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 128,
                requested_tile_k: 64,
                ..base_stage4_req()
            };
            let gspec = GroupedGemmSpec {
                target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
            };
            let lp = plan_grouped_gmm_with_facts(gspec, b300).unwrap().launch_plan.unwrap();
            assert!(plan::blackwell_gmm_uses_prefix(req, lp));
            let kern = emit_grouped_gmm_ptx_with_facts(gspec, b300).unwrap();
            let a_exp = kern.formal_abi.tma_expectations[0];
            let w_exp = kern.formal_abi.tma_expectations[1];
            let a: Vec<f32> = (0..(m_src * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 9) as f32 - 4.0) * 0.125))).collect();
            let w: Vec<f32> = (0..(g * n * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 11) as f32 - 5.0) * 0.125))).collect();
            let acc_in: Vec<f32> = (0..(m_out * n) as usize).map(|i| ((i * 13 + 7) % 17) as f32 * 0.25 - 2.0).collect();
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[
                    ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: m_src, cols: k, box_rows: a_exp.box_dim[1], box_cols: a_exp.box_dim[0], elem_bytes: 2 }), a_exp.swizzle)),
                    ("tmap_w", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: g, rows: n, cols: k, box_rows: w_exp.box_dim[1], box_cols: w_exp.box_dim[0], elem_bytes: 2 }), w_exp.swizzle)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_gather", ParamVal::Buf(3)),
                    ("p_acc_in", ParamVal::Buf(4)),
                    ("p_out", ParamVal::Buf(5)),
                    ("p_groups", ParamVal::U32(g)),
                    ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)),
                    ("p_m_src", ParamVal::U32(m_src)),
                    ("p_m_out", ParamVal::U32(m_out)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&w), s32_bytes(&offsets), s32_bytes(&gather), f32_bytes(&acc_in), vec![0u8; (m_out * n * 4) as usize]],
            );
            let got = read_f32s(&res.buffers[5]);
            for (grp, win) in offsets.windows(2).enumerate() {
                for r in (win[0] as usize..win[1] as usize).step_by(17) {
                    let sr = gather[r];
                    for c in [0usize, 15, 63, 64, 127] {
                        let dot: f32 = if sr >= 0 && (sr as u32) < m_src {
                            (0..k as usize).map(|p| a[sr as usize * k as usize + p] * w[(grp * n as usize + c) * k as usize + p]).sum()
                        } else {
                            0.0
                        };
                        let want = dot + acc_in[r * n as usize + c];
                        assert!((got[r * n as usize + c] - want).abs() <= 1e-2, "GMM prefix/gath/acc g={grp} ({r},{c}): got {} want {want}", got[r * n as usize + c]);
                    }
                }
            }
        }

        // 4. Blackwell `GroupedTgmm`: 128 B/row batched warp-local SMEM + F32 `coalesced_acc` + `x32`.
        {
            let (g, m_tok, n, k) = (2u32, 64u32, 64u32, 128u32);
            let offsets: [i32; 3] = [0, 32, 64];
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                output_dtype: GemmOutputDType::F32,
                m: m_tok, n, k, groups: g,
                accumulate: true,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let tspec = GroupedGemmSpec {
                target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
            };
            let lp = plan_grouped_tgmm_with_facts(tspec, b300).unwrap().launch_plan.unwrap();
            let kern = emit_grouped_tgmm_ptx_with_facts(tspec, b300).unwrap();
            let dy: Vec<f32> = (0..(m_tok * n) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25))).collect();
            let x: Vec<f32> = (0..(m_tok * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 2) % 9) as f32 - 4.0) * 0.125))).collect();
            let acc_in: Vec<f32> = (0..(g * n * k) as usize).map(|i| ((i * 7 + 1) % 13) as f32 * 0.25 - 1.5).collect();
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[
                    ("tmap_a", tma2(&kern, 0, 0, m_tok, n)),
                    ("tmap_b", tma2(&kern, 1, 1, m_tok, k)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_acc_in", ParamVal::Buf(3)),
                    ("p_dw", ParamVal::Buf(4)),
                    ("p_groups", ParamVal::U32(g)),
                    ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)),
                    ("p_m_tok", ParamVal::U32(m_tok)),
                    ("p_m_src", ParamVal::U32(m_tok)),
                ],
                vec![bf16_bytes(&dy), bf16_bytes(&x), s32_bytes(&offsets), f32_bytes(&acc_in), vec![0u8; (g * n * k * 4) as usize]],
            );
            let got = read_f32s(&res.buffers[4]);
            for (grp, win) in offsets.windows(2).enumerate() {
                for r in [0usize, 15, 32, 63] {
                    for c in [0usize, 31, 64, 127] {
                        let dot: f32 = (win[0] as usize..win[1] as usize)
                            .map(|t| dy[t * n as usize + r] * x[t * k as usize + c])
                            .sum();
                        let idx = (grp * n as usize + r) * k as usize + c;
                        let want = dot + acc_in[idx];
                        assert!((got[idx] - want).abs() <= 1e-2, "TGMM SMEM acc g={grp} ({r},{c}): got {} want {want}", got[idx]);
                    }
                }
            }
        }

        // 5. Blackwell `weight_only` `tile_m=64` + `tcgen05.ld.x32` + 16 B `st.global.v4` epilogue
        //    (plain BF16 and SwiGLU F32) plus unaligned `N=72` fallback.
        for (ep, out_dt, n_val) in [
            (GemmEpilogue::Plain, GemmOutputDType::Bf16, 128u32),
            (GemmEpilogue::SwigluPacked, GemmOutputDType::F32, 128u32),
            (GemmEpilogue::Plain, GemmOutputDType::Bf16, 72u32),
        ] {
            let (g, m, k) = (2u32, 128u32, 64u32);
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                epilogue: ep,
                output_dtype: out_dt,
                m, n: n_val, k, groups: g,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 64,
                ..base_stage4_req()
            };
            let wspec = GroupedGemmSpec {
                target_sm: TargetSm::Sm103a, req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
            };
            let lp = plan_grouped_gmm_with_facts(wspec, b300).unwrap().launch_plan.unwrap();
            let kern = emit_grouped_gmm_ptx_with_facts(wspec, b300).unwrap();
            let offsets: [i32; 3] = [0, 64, 128];
            let a: Vec<f32> = (0..(m * k) as usize).map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 1) % 7) as f32 - 3.0) * 0.25))).collect();
            let w_codes: Vec<u8> = (0..(g * n_val * (k / 2)) as usize).map(|i| ((i % 7) as u8) | ((((i + 2) % 7) as u8) << 4)).collect();
            let sfb: Vec<u8> = vec![0x38u8; (g * n_val * (k / 16)) as usize]; // E4M3FN 1.0
            let out_n = if ep.is_gated_packed() { n_val / 2 } else { n_val };
            let out_eb = out_dt.element_bytes() as usize;
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_sfb", ParamVal::Buf(3)),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_groups", ParamVal::U32(g)),
                    ("p_n", ParamVal::U32(n_val)),
                    ("p_k", ParamVal::U32(k)),
                    ("p_m_src", ParamVal::U32(m)),
                    ("p_m_out", ParamVal::U32(m)),
                ],
                vec![bf16_bytes(&a), w_codes.clone(), s32_bytes(&offsets), sfb, vec![0u8; m as usize * out_n as usize * out_eb]],
            );
            let e2m1 = |c: u8| -> f32 { [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] * if (c & 8) != 0 { -1.0 } else { 1.0 } };
            let got: Vec<f32> = if matches!(out_dt, GemmOutputDType::F32) { read_f32s(&res.buffers[4]) } else { read_bf16s(&res.buffers[4]) };
            for (grp, win) in offsets.windows(2).enumerate() {
                for r in [win[0] as usize, win[0] as usize + 31, win[1] as usize - 1] {
                    for c in [0usize, 7, out_n as usize - 1] {
                        let dot = |col: usize| -> f32 {
                            (0..k as usize).map(|p| {
                                let b = w_codes[(grp * n_val as usize + col) * (k as usize / 2) + p / 2];
                                a[r * k as usize + p] * e2m1(if p & 1 == 0 { b & 0xF } else { b >> 4 })
                            }).sum()
                        };
                        let want = if ep.is_gated_packed() {
                            let gv = dot(c);
                            let uv = dot(out_n as usize + c);
                            (gv / (1.0 + (-gv).exp())) * uv
                        } else {
                            bf16_to_f32(f32_to_bf16(dot(c)))
                        };
                        let gval = got[r * out_n as usize + c];
                        assert!((gval - want).abs() <= 5e-2 * want.abs().max(1.0), "WO v4 ep={ep:?} n={n_val} g={grp} ({r},{c}): got {gval} want {want}");
                    }
                }
            }
        }

        // 6. Blackwell weight-only exact SMEM/TMEM automatic tile derivation honors pinned axes &
        //    stages across plain, gated, pinned-M, and smaller-M variants; wrap-free u32 edge
        //    extents (`N=0xfffffff8` weight-only, `K=u32::MAX` empty TGMM) emit & compute exact bounds.
        let wo_req = |ep, m, n, k, g, tm, tk, st| GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm, scale_mode: GemmScaleMode::WeightOnlyNvFp4,
            epilogue: ep, output_dtype: GemmOutputDType::Bf16, m, n, k, groups: g,
            persistent: true, uses_pdl: false, requested_tile_m: tm, requested_tile_k: tk,
            requested_stages: st, ..base_stage4_req()
        };
        for (ep, m_val, req_m, req_k, req_st, want_tile) in [
            (GemmEpilogue::Plain, 1024u32, 0u32, 128u32, 3u32, (64u32, 128u32, 128u32)),
            (GemmEpilogue::SwigluPacked, 1024, 0, 128, 3, (64, 128, 128)),
            (GemmEpilogue::Plain, 1024, 128, 128, 3, (128, 128, 128)),
            (GemmEpilogue::Plain, 400, 0, 128, 5, (32, 128, 128)),
        ] {
            let lp = derive_gemm_plan(wo_req(ep, m_val, 8192, 4096, 8, req_m, req_k, req_st), b300)
                .unwrap_or_else(|e| panic!("WO auto-fit ep={ep:?} m={m_val} req_m={req_m} st={req_st}: {e:?}"));
            assert_eq!((lp.tile_m, lp.tile_n, lp.tile_k, lp.stages), (want_tile.0, want_tile.1, want_tile.2, req_st));
        }

        // Exercise the actual production tile-count & v4 column-bounds emitters from `weight_only`
        // and empty-TGMM `ring` directly at u32 wrap boundaries (`N=0xfffffff8`, `K=u32::MAX`).
        let mut wrap_body: Vec<String> = vec![
            "ld.param.u64 %rd_o, [p_out];".into(),
            "cvta.to.global.u64 %rd_o, %rd_o;".into(),
            "ld.param.u32 %r_ldo, [p_ldo];".into(),
            "ld.param.u32 %r_K, [p_k];".into(),
            "ld.param.u32 %r_bcol, [p_bcol_ok];".into(),
            "ld.param.u32 %r_kbase, [p_kbase];".into(),
        ];
        super::weight_only::emit_wo_tile_counts(&mut wrap_body, 64, 32);
        wrap_body.extend([
            "mov.u32 %r_v0, 1;".into(),
        ]);
        super::weight_only::emit_wo_v4_tile_in_bounds(&mut wrap_body, 64, "L_WO_OK_FB");
        wrap_body.extend([
            "bra L_WO_OK_DONE;".into(),
            "L_WO_OK_FB:".into(),
            "mov.u32 %r_v0, 0;".into(),
            "L_WO_OK_DONE:".into(),
            "ld.param.u32 %r_bcol, [p_bcol_bad];".into(),
            "mov.u32 %r_v1, 1;".into(),
        ]);
        super::weight_only::emit_wo_v4_tile_in_bounds(&mut wrap_body, 64, "L_WO_BAD_FB");
        wrap_body.extend([
            "bra L_WO_BAD_DONE;".into(),
            "L_WO_BAD_FB:".into(),
            "mov.u32 %r_v1, 0;".into(),
            "L_WO_BAD_DONE:".into(),
            "ld.param.u32 %r_K, [p_tg_k];".into(),
        ]);
        super::ring::emit_tgmm_empty_col_limit(&mut wrap_body, 128, "L_TG_EXIT");
        wrap_body.extend([
            "mov.u32 %r_ch, 112;".into(),
            "mov.u32 %r_v2, 1;".into(),
        ]);
        super::ring::emit_tgmm_empty_v4_check(&mut wrap_body, 8, "L_TG_OK_FB");
        wrap_body.extend([
            "bra L_TG_OK_DONE;".into(),
            "L_TG_OK_FB:".into(),
            "mov.u32 %r_v2, 0;".into(),
            "L_TG_OK_DONE:".into(),
            "mov.u32 %r_ch, 120;".into(),
            "mov.u32 %r_v3, 1;".into(),
        ]);
        super::ring::emit_tgmm_empty_v4_check(&mut wrap_body, 8, "L_TG_BAD_FB");
        wrap_body.extend([
            "bra L_TG_EXIT;".into(),
            "L_TG_BAD_FB:".into(),
            "mov.u32 %r_v3, 0;".into(),
            "L_TG_EXIT:".into(),
            "st.global.u32 [%rd_o], %r_tn;".into(),
            "st.global.u32 [%rd_o + 4], %r_kt;".into(),
            "st.global.u32 [%rd_o + 8], %r_v0;".into(),
            "st.global.u32 [%rd_o + 12], %r_v1;".into(),
            "st.global.u32 [%rd_o + 16], %r_v2;".into(),
            "st.global.u32 [%rd_o + 20], %r_v3;".into(),
            "ret;".into(),
        ]);
        let u32_param = |n: &str| crate::codegen::ir::PtxParam {
            name: n.into(),
            kind: crate::codegen::ir::PtxParamKind::Scalar(crate::codegen::ir::PtxType::U32),
        };
        let wrap_ptx = crate::codegen::ir::PtxModule {
            ptx_version: (8, 5),
            target_sm: TargetSm::Sm103a,
            mma_throughput: false,
            kernels: vec![crate::codegen::ir::PtxKernel {
                name: "wrap_check".into(),
                params: vec![
                    crate::codegen::ir::PtxParam {
                        name: "p_out".into(),
                        kind: crate::codegen::ir::PtxParamKind::Scalar(crate::codegen::ir::PtxType::U64),
                    },
                    u32_param("p_ldo"), u32_param("p_k"), u32_param("p_bcol_ok"),
                    u32_param("p_bcol_bad"), u32_param("p_tg_k"), u32_param("p_kbase"),
                ],
                directives: crate::codegen::ir::KernelDirectives::default(),
                extern_shared_sym: None,
                reg_decls: vec![
                    crate::codegen::ir::PtxRegDecl::named(crate::codegen::ir::PtxType::Pred, &["%p_v", "%p_col_ok"]),
                    crate::codegen::ir::PtxRegDecl::named(
                        crate::codegen::ir::PtxType::U32,
                        &[
                            "%r_ldo", "%r_K", "%r_bcol", "%r_kbase", "%r_tn", "%r_kt", "%r_tmp",
                            "%r_gcol", "%r_ch", "%r_v0", "%r_v1", "%r_v2", "%r_v3",
                        ],
                    ),
                    crate::codegen::ir::PtxRegDecl::named(crate::codegen::ir::PtxType::U64, &["%rd_o"]),
                ],
                body: wrap_body.into(),
            }],
        }
        .emit_text()
        .unwrap();
        let wrap_res = run_ptx_grid(
            &wrap_ptx, [1, 1], 1, 0,
            &[
                ("p_out", ParamVal::Buf(0)),
                ("p_ldo", ParamVal::U32(0xffff_fff8)),
                ("p_k", ParamVal::U32(0xffff_ffe0)),
                ("p_bcol_ok", ParamVal::U32(0xffff_ff80)),
                ("p_bcol_bad", ParamVal::U32(0xffff_ffc0)),
                ("p_tg_k", ParamVal::U32(u32::MAX)),
                ("p_kbase", ParamVal::U32(0xffff_ff80)),
            ],
            vec![vec![0u8; 24]],
        );
        let got_u32 = |off| u32::from_le_bytes(wrap_res.buffers[0][off..off + 4].try_into().unwrap());
        assert_eq!(
            (got_u32(0), got_u32(4), got_u32(8), got_u32(12), got_u32(16), got_u32(20)),
            (0x0400_0000, 0x07ff_ffff, 1, 0, 1, 0),
        );
    }

    #[test]
    fn blackwell_layout_b_and_inplace_red_add_and_tgmm_acc_behavioral() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, read_bf16s, read_f32s, run_ptx_grid};
        let mut sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        sm103.multiprocessors = 4;

        // 1. Blackwell M=128 cta_group::2 Layout B plain BF16 with 2D TmaStore (128x128x64):
        //    proves half-width TMEM (64 cols/turn -> 128 total for 2 turns), protocol certification,
        //    and bit-exact Machine::run output across all 4 active epilogue warps and both cluster CTAs.
        let (m, n, k) = (128usize, 128usize, 64usize);
        let a_vals: Vec<f32> = (0..m * k).map(|i| (((i * 7 + 3) % 9) as f32 - 4.0) * 0.25).collect();
        let b_vals: Vec<f32> = (0..n * k).map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.25).collect();
        let mut ref_c = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a_vals[r * k + kk] * b_vals[c * k + kk];
                }
                ref_c[r * n + c] = acc;
            }
        }
        let lb_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            persistent: true,
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 64,
            requested_stages: 2,
            requested_splits: 1,
            ..base_stage4_req()
        };
        let lb_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: lb_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let (lb_plan, lb_kern) = persistent::emit_stage4_gemm_with_cluster_for_test(lb_spec, sm103, 2)
            .expect("Layout B M=128 cta_group::2 BF16 TmaStore must certify");
        assert!(lb_plan.uses_cta_group_2 && lb_plan.cluster_ctas == 2 && lb_plan.tile_m == 128);
        assert_eq!(lb_plan.tmem_columns, 64, "single-tile Layout B 128x128 occupies N/2=64 TMEM cols");
        assert_eq!(lb_kern.formal_abi.tma_expectations.len(), 3, "Layout B dense BF16 uses TmaStore");
        let lb_res = run_ptx_grid(
            &lb_kern.ptx_text,
            [lb_plan.active_ctas, 1],
            lb_kern.threads_per_block,
            lb_kern.smem_bytes,
            &[
                ("tmap_a", tma_in_bound(&lb_kern, 0, 0, m as u32, k as u32, 2)),
                ("tmap_b", tma_in_bound(&lb_kern, 1, 1, n as u32, k as u32, 2)),
                ("tmap_out", tma_in_bound(&lb_kern, 2, 2, m as u32, n as u32, 2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ],
            vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), vec![0u8; m * n * 2]],
        );
        let got_bf16 = read_bf16s(&lb_res.buffers[2]);
        for (idx, (&got, &want)) in got_bf16.iter().zip(&ref_c).enumerate() {
            assert!((got - want).abs() <= 0.125, "Layout B BF16 TmaStore mismatch at {idx}: got={got} want={want}");
        }

        // 2. Blackwell M=128 cta_group::2 Layout B F32 SmemCoalesced with accumulate=true
        //    exercising BOTH aliased in-place (`out == acc_in`, posted `red.global.add.v4.f32`)
        //    AND out-of-place (`out != acc_in`, batched `ld.global.v4.f32 + add + st.global.v4.f32`).
        let acc_req = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            accumulate: true,
            ..lb_req
        };
        let acc_spec = Stage4GemmSpec { req: acc_req, ..lb_spec };
        let (acc_plan, acc_kern) = persistent::emit_stage4_gemm_with_cluster_for_test(acc_spec, sm103, 2)
            .expect("Layout B F32 accumulate SmemCoalesced must certify");
        assert!(acc_kern.ptx_text.contains("red.global.add.v4.f32"), "aliased in-place path must emit posted red.global.add.v4.f32");
        let acc_init: Vec<f32> = (0..m * n).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
        // 2a/2b. Aliased in-place (`out == acc_in`, buf 2) and disjoint (`out != acc_in`, bufs 2 & 3).
        for aliased in [true, false] {
            let out_buf = if aliased { 2 } else { 3 };
            let mut bufs = vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), f32_bytes(&acc_init)];
            if !aliased {
                bufs.push(vec![0u8; m * n * 4]);
            }
            let acc_res = run_ptx_grid(
                &acc_kern.ptx_text,
                [acc_plan.active_ctas, 1],
                acc_kern.threads_per_block,
                acc_kern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&acc_kern, 0, 0, m as u32, k as u32, 2)),
                    ("tmap_b", tma_in_bound(&acc_kern, 1, 1, n as u32, k as u32, 2)),
                    ("p_acc_in", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(out_buf)),
                    ("p_m", ParamVal::U32(m as u32)),
                    ("p_n", ParamVal::U32(n as u32)),
                    ("p_k", ParamVal::U32(k as u32)),
                ],
                bufs,
            );
            for (idx, (&got, (&base, &prod))) in read_f32s(&acc_res.buffers[out_buf]).iter().zip(acc_init.iter().zip(&ref_c)).enumerate() {
                assert!((got - (base + prod)).abs() <= 1e-4, "Layout B acc (aliased={aliased}) mismatch at {idx}: got={got} want={}", base + prod);
            }
        }

        // 3. Blackwell M=128 cta_group::2 Layout B SwiGLU (128x128x64 -> 128x64 BF16).
        let sw_req = GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            ..lb_req
        };
        let (sw_plan, sw_kern) = persistent::emit_stage4_gemm_with_cluster_for_test(
            Stage4GemmSpec { req: sw_req, ..lb_spec },
            sm103,
            2,
        )
        .expect("Layout B SwiGLU must certify");
        assert!(sw_plan.uses_cta_group_2 && sw_plan.tile_m == 128);
        let sw_res = run_ptx_grid(
            &sw_kern.ptx_text,
            [sw_plan.active_ctas, 1],
            sw_kern.threads_per_block,
            sw_kern.smem_bytes,
            &[
                ("tmap_a", tma_in_bound(&sw_kern, 0, 0, m as u32, k as u32, 2)),
                ("tmap_b", tma_in_bound(&sw_kern, 1, 1, n as u32, k as u32, 2)),
                ("tmap_out", tma_in_bound(&sw_kern, 2, 2, m as u32, (n / 2) as u32, 2)),
                ("p_m", ParamVal::U32(m as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
            ],
            vec![bf16_bytes(&a_vals), bf16_bytes(&b_vals), vec![0u8; m * (n / 2) * 2]],
        );
        let got_sw = read_bf16s(&sw_res.buffers[2]);
        for r in 0..m {
            for c in 0..(n / 2) {
                let g = ref_c[r * n + c];
                let u = ref_c[r * n + (n / 2) + c];
                let want = (g / (1.0 + (-g).exp())) * u;
                let got = got_sw[r * (n / 2) + c];
                let tol = want.abs() * 0.01 + 0.125;
                assert!((got - want).abs() <= tol, "Layout B SwiGLU mismatch at ({r},{c}): got={got} want={want} tol={tol}");
            }
        }

        // 4. 1-split FP32 accumulating Blackwell TGMM exercises 4-wide `%rd_acc_ptr0..3` declaration
        //    and both aliased in-place (`red.global.add.v4.f32`) and out-of-place accumulation.
        let tg_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            scale_mode: GemmScaleMode::None,
            groups: 1,
            m: 64,
            n: 128,
            k: 64,
            accumulate: true,
            persistent: true,
            requested_tile_m: 128,
            requested_tile_n: 64,
            requested_tile_k: 64,
            requested_stages: 2,
            requested_splits: 1,
            ..base_stage4_req()
        };
        let tg_spec = test_grouped_spec(TargetSm::Sm103a, tg_req);
        let tg_plan = plan_grouped_tgmm_with_facts(tg_spec, sm103).unwrap().launch_plan.unwrap();
        let tg_kern = emit_grouped_tgmm_ptx_with_facts(tg_spec, sm103)
            .expect("1-split FP32 accumulating Blackwell TGMM must certify");
        let (tm_t, tn_t, tk_t) = (64usize, 128usize, 64usize);
        let tg_dy: Vec<f32> = (0..tm_t * tn_t).map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) * 0.25).collect();
        let tg_x: Vec<f32> = (0..tm_t * tk_t).map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.25).collect();
        let tg_init: Vec<f32> = (0..tn_t * tk_t).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
        let tg_off: Vec<u8> = [0u32, tm_t as u32].into_iter().flat_map(u32::to_le_bytes).collect();
        let mut tg_ref = vec![0.0f32; tn_t * tk_t];
        for r in 0..tn_t {
            for c in 0..tk_t {
                tg_ref[r * tk_t + c] = tg_init[r * tk_t + c]
                    + (0..tm_t).map(|t| tg_dy[t * tn_t + r] * tg_x[t * tk_t + c]).sum::<f32>();
            }
        }
        for aliased in [true, false] {
            let out_buf = if aliased { 3 } else { 4 };
            let mut bufs = vec![bf16_bytes(&tg_dy), bf16_bytes(&tg_x), tg_off.clone(), f32_bytes(&tg_init)];
            if !aliased {
                bufs.push(vec![0u8; tn_t * tk_t * 4]);
            }
            let tg_res = run_ptx_grid(
                &tg_kern.ptx_text,
                [tg_plan.active_ctas, 1],
                tg_kern.threads_per_block,
                tg_kern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&tg_kern, 0, 0, tm_t as u32, tn_t as u32, 2)),
                    ("tmap_b", tma_in_bound(&tg_kern, 1, 1, tm_t as u32, tk_t as u32, 2)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_acc_in", ParamVal::Buf(3)),
                    ("p_dw", ParamVal::Buf(out_buf)),
                    ("p_groups", ParamVal::U32(1)),
                    ("p_n", ParamVal::U32(tn_t as u32)),
                    ("p_k", ParamVal::U32(tk_t as u32)),
                    ("p_m_tok", ParamVal::U32(tm_t as u32)),
                    ("p_m_src", ParamVal::U32(tm_t as u32)),
                ],
                bufs,
            );
            for (idx, (&got, &want)) in read_f32s(&tg_res.buffers[out_buf]).iter().zip(&tg_ref).enumerate() {
                assert!((got - want).abs() <= 1e-3, "TGMM acc (aliased={aliased}) mismatch at {idx}: got={got} want={want}");
            }
        }

        // 4b. Nonzero `requested_cluster` must never be silently ignored on non-Blackwell, GEMV, or
        //     weight-only paths, and custom SMEM facts must govern `.minnctapersm` (never `for_sm`).
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let sm80_dense_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            m: 128,
            n: 128,
            k: 128,
            uses_pdl: false,
            requested_tile_m: 128,
            requested_tile_n: 128,
            requested_tile_k: 32,
            requested_stages: 4,
            ..base_stage4_req()
        };
        assert!(matches!(
            super::plan::derive_gemm_plan_for_b_cluster(sm80_dense_req, sm80, false, GemmReads::NONE, 2),
            Err(GemmPlanError::TileUnsupportedOnFamily)
        ));
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        assert!(matches!(
            super::plan::derive_gemm_plan_for_b_cluster(sm80_dense_req, sm90, false, GemmReads::NONE, 2),
            Err(GemmPlanError::TileUnsupportedOnFamily)
        ));
        assert!(matches!(
            super::plan::derive_gemm_plan_for_b_cluster(
                GemmPlanRequest { kind: GemmKernelKind::SplitKGemv, ..sm80_dense_req },
                sm103,
                false,
                GemmReads::NONE,
                2,
            ),
            Err(GemmPlanError::TileUnsupportedOnFamily)
        ));
        assert!(matches!(
            super::plan::derive_gemm_plan_for_b_cluster(
                GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                    groups: 2,
                    ..sm80_dense_req
                },
                sm103,
                false,
                GemmReads::NONE,
                2,
            ),
            Err(GemmPlanError::TileUnsupportedOnFamily)
        ));
        // Custom Sm80 with 100 KiB SMEM/SM: 128x128x32 st4 uses 64 KiB -> fits only 1 CTA/SM, so
        // emitter must honor caller facts (`minnctapersm == Some(1)`) instead of default 164 KiB.
        let sm80_tight = NvidiaTargetFacts { smem_per_sm: 100 * 1024, max_smem_bytes: 99 * 1024, ..sm80 };
        let sm80_tight_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm80,
            req: sm80_dense_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let sm80_tight_k = emit_stage4_gemm_ptx_with_facts(sm80_tight_spec, sm80_tight).unwrap();
        assert_eq!(sm80_tight_k.module.kernels[0].directives.minnctapersm, Some(1));
        assert_eq!(super::plan::blackwell_max_active_clusters(128, 4), 32);
        assert_eq!(super::plan::blackwell_max_active_clusters(132, 4), 33);
        assert_eq!(super::plan::blackwell_max_active_clusters(148, 4), 33);
        assert_eq!(super::epilogue::mma_sync_row_swizzle(512).0, super::epilogue::StageLayout::swizzled(512));

        // 5. Blackwell 4-CTA 2x2 cta_group::2 peer-sliced TMA A-multicast (`cluster_ctas == 4`):
        //    Layout F (M=256, N=256, K=64), Layout B (M=128, N=256, K=64), AND odd-tiles_n
        //    Layout B (M=128, N=384, K=64) all certify under 4-CTA lockstep protocol audit and
        //    match FP32 reference numerics across all output elements.
        let sm103_4cta = NvidiaTargetFacts { multiprocessors: 4, ..sm103 };
        for (label, cm, cn, ck, tm, tn) in [
            ("2x2_layout_f_256x256", 256usize, 256usize, 64usize, 256u32, 128u32),
            ("2x2_layout_b_128x256", 128usize, 256usize, 64usize, 128u32, 128u32),
            ("2x2_layout_b_odd_128x384", 128usize, 384usize, 64usize, 128u32, 128u32),
        ] {
            let ca: Vec<f32> = (0..cm * ck).map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.25).collect();
            let cb: Vec<f32> = (0..cn * ck).map(|i| (((i * 13 + 1) % 9) as f32 - 4.0) * 0.25).collect();
            let mut cref = vec![0.0f32; cm * cn];
            for r in 0..cm {
                for c in 0..cn {
                    let mut acc = 0.0f32;
                    for kk in 0..ck {
                        acc += ca[r * ck + kk] * cb[c * ck + kk];
                    }
                    cref[r * cn + c] = acc;
                }
            }
            let c_req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                m: cm as u32,
                n: cn as u32,
                k: ck as u32,
                persistent: true,
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: 64,
                requested_stages: 2,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let (c_plan, c_kern) = persistent::emit_stage4_gemm_with_cluster_for_test(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req: c_req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                },
                sm103_4cta,
                4,
            )
            .unwrap_or_else(|e| panic!("{label} must certify: {e:?}"));
            assert_eq!(c_plan.cluster_ctas, 4, "{label}");
            assert!(c_plan.uses_cta_group_2, "{label}");
            assert!(
                c_kern.ptx_text.contains(
                    "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                ),
                "{label} must emit cta_group::2 peer-sliced A multicast"
            );
            assert!(
                c_kern.ptx_text.contains("mbarrier.init.shared::cta.b64 [%r_empty_bars + 8], 2;"),
                "{label} must init empty_bars with count 2"
            );
            assert_eq!(
                c_kern.formal_abi.tma_expectations[0].box_dim[1],
                (tm / 2) / 2,
                "{label} A TMA box height must be local_m / 2"
            );
            let cres = run_ptx_grid(
                &c_kern.ptx_text,
                [c_plan.active_ctas, 1],
                c_kern.threads_per_block,
                c_kern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&c_kern, 0, 0, cm as u32, ck as u32, 2)),
                    ("tmap_b", tma_in_bound(&c_kern, 1, 1, cn as u32, ck as u32, 2)),
                    ("tmap_out", tma_in_bound(&c_kern, 2, 2, cm as u32, cn as u32, 2)),
                    ("p_m", ParamVal::U32(cm as u32)),
                    ("p_n", ParamVal::U32(cn as u32)),
                    ("p_k", ParamVal::U32(ck as u32)),
                ],
                vec![bf16_bytes(&ca), bf16_bytes(&cb), vec![0u8; cm * cn * 2]],
            );
            let got = read_bf16s(&cres.buffers[2]);
            for (idx, (&g, &w)) in got.iter().zip(&cref).enumerate() {
                assert!((g - w).abs() <= 0.125, "{label} mismatch at {idx}: got={g} want={w}");
            }
        }

        // 5. BF16 B128 (64-col) double-buffered TMA epilogue (Layout F 256x256x64 s6, Layout B
        //    128x256x64 s8, single-chunk Layout B 128x128x64) + interleaved KN A/B TMA issue.
        let sm103_full = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (label, tm, tn, tk, b_kn, want_bufs) in [
            ("bf16_b128_f256_k64", 256u32, 256u32, 64u32, false, 2u32),
            ("bf16_b128_f256_k128_kn", 256u32, 256u32, 128u32, true, 2u32),
            ("bf16_b128_b128x256_k64", 128u32, 256u32, 64u32, false, 2u32),
            ("bf16_b128_b128x128_k64", 128u32, 128u32, 64u32, false, 1u32),
        ] {
            let (bm, bn, bk) = (tm as usize, tn as usize, (tk * 2) as usize);
            let breq = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                m: bm as u32,
                n: bn as u32,
                k: bk as u32,
                persistent: true,
                uses_pdl: false,
                requested_tile_m: tm,
                requested_tile_n: tn,
                requested_tile_k: tk,
                ..base_stage4_req()
            };
            let bspec = Stage4GemmSpec {
                target_sm: TargetSm::Sm103a,
                req: breq,
                b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let (b_plan, bkern) = persistent::emit_stage4_gemm_with_cluster_for_test(
                bspec, sm103_full, 2,
            )
            .unwrap_or_else(|e| panic!("{label} must certify: {e:?}"));
            let base_smem = b_plan.stage_stride_bytes * b_plan.stages
                + plan::gemm_stage_trailer_bytes(b_plan.stages);
            let ep_box = plan::blackwell_epilogue_smem_box(
                breq,
                b_plan.exec_family(),
                b_plan.tile_m,
                b_plan.tile_n,
                2,
                b_plan.splits,
                b_plan.smem_bytes.saturating_sub(base_smem),
                true,
            );
            assert_eq!(
                (ep_box.0, ep_box.1),
                (128, want_bufs),
                "{label}: expected B128 bufs={want_bufs}, got {ep_box:?}"
            );
            let out_tma = &bkern.formal_abi.tma_expectations[2];
            assert_eq!(
                (out_tma.box_dim[0], out_tma.swizzle),
                (64, crate::codegen::tma::TmaSwizzle::B128),
                "{label}: output TMA descriptor must use 64-col B128 swizzle"
            );
            assert_eq!(
                bkern.ptx_text.matches("tcgen05.ld.sync.aligned.32x32b.x32.b32").count(),
                2,
                "{label} 64-col B128 drain must issue two x32 loads before one wait"
            );
            if b_kn && tk == 128 {
                let tma_lines: Vec<&str> = bkern
                    .ptx_text
                    .lines()
                    .filter(|l| l.contains("cp.async.bulk.tensor.2d.") && (l.contains("%rd_tmap_a") || l.contains("%rd_tmap_b")))
                    .collect();
                assert!(tma_lines.len() >= 4, "{label}: {tma_lines:?}");
                assert!(
                    tma_lines[0].contains("%rd_tmap_a")
                        && tma_lines[1].contains("%rd_tmap_b")
                        && tma_lines[2].contains("%rd_tmap_a")
                        && tma_lines[3].contains("%rd_tmap_b"),
                    "{label} KN K=128 must interleave A,B,A,B TMA atoms: {tma_lines:?}"
                );
            }
            let ba: Vec<f32> = (0..bm * bk).map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.0625).collect();
            let bb: Vec<f32> = if b_kn {
                (0..bk * bn).map(|i| (((i * 13 + 5) % 9) as f32 - 4.0) * 0.0625).collect()
            } else {
                (0..bn * bk).map(|i| (((i * 13 + 5) % 9) as f32 - 4.0) * 0.0625).collect()
            };
            let mut bref = vec![0.0f32; bm * bn];
            for r in 0..bm {
                for c in 0..bn {
                    let mut s = 0.0f32;
                    for p in 0..bk {
                        let bv = if b_kn { bb[p * bn + c] } else { bb[c * bk + p] };
                        s += ba[r * bk + p] * bv;
                    }
                    bref[r * bn + c] = s;
                }
            }
            let b_tmap = if b_kn {
                tma_in_bound(&bkern, 1, 1, bk as u32, bn as u32, 2)
            } else {
                tma_in_bound(&bkern, 1, 1, bn as u32, bk as u32, 2)
            };
            let bres = run_ptx_grid(
                &bkern.ptx_text,
                [b_plan.active_ctas, 1],
                bkern.threads_per_block,
                bkern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&bkern, 0, 0, bm as u32, bk as u32, 2)),
                    ("tmap_b", b_tmap),
                    ("tmap_out", tma_in_bound(&bkern, 2, 2, bm as u32, bn as u32, 2)),
                    ("p_m", ParamVal::U32(bm as u32)),
                    ("p_n", ParamVal::U32(bn as u32)),
                    ("p_k", ParamVal::U32(bk as u32)),
                ],
                vec![bf16_bytes(&ba), bf16_bytes(&bb), vec![0u8; bm * bn * 2]],
            );
            let bgot = read_bf16s(&bres.buffers[2]);
            for (idx, (&g, &w)) in bgot.iter().zip(&bref).enumerate() {
                assert!((g - w).abs() <= 0.125, "{label} mismatch at {idx}: got={g} want={w}");
            }
        }
    }

    #[test]
    fn skinny_lora_tiles_and_bf16_f16_coalesced_accumulate_behavioral() {
        use crate::codegen::cost::{DrainMode, OperandReadHooks, cheapest_gemm_launch};
        use crate::codegen::gemm::plan::{derive_gemm_plan_for_b, GemmReads};
        use crate::codegen::hooks::{Binary, Builder, Dtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f16_to_f32, f32_bytes, f32_to_bf16, f32_to_f16,
            read_bf16s, run_ptx_grid, s32_bytes,
        };

        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();

        // 1. Skinny-N (r=16, 2r=32) & skinny-K (r=16, 32) tile derivation + CM02 ranking
        //    across Blackwell sm103 and Hopper sm90 for Dense, GroupedGmm, and GroupedTgmm.
        for (label, facts) in [("sm103", sm103), ("sm90", sm90)] {
            for r in [16u32, 32u32] {
                // Dense A projection: [262144, 2048] @ [2048, r] (b_kn=true)
                let dense_a = GemmPlanRequest {
                    kind: GemmKernelKind::Dense,
                    dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None,
                    m: 262_144,
                    n: r,
                    k: 2048,
                    persistent: true,
                    ..base_stage4_req()
                };
                let plan_a = derive_gemm_plan_for_b(dense_a, facts, true, GemmReads::NONE)
                    .unwrap_or_else(|e| panic!("{label} dense A r={r} plan failed: {e:?}"));
                assert_eq!(plan_a.tile_n, r, "{label} dense A r={r} must not pad tile_n");
                if r == 16 {
                    assert_eq!(plan_a.cluster_ctas, 1, "{label} dense A r=16 must stay 1-CTA (B32 swizzle)");
                }
                let best_a = cheapest_gemm_launch(
                    dense_a,
                    &facts,
                    (true, 1),
                    GemmReads::NONE,
                    OperandReadHooks::NONE,
                    DrainMode::default(),
                    None,
                    |_, _| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label} CM02 dense A r={r} failed: {e:?}"));
                assert_eq!(
                    best_a.1.tile_n, r,
                    "{label} CM02 dense A r={r} must keep tile_n={r}, got {}",
                    best_a.1.tile_n
                );

                // GroupedGmm A projection: G=256, M=262144, K=2048, N=r (b_kn=true)
                let grp_a = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    groups: 256,
                    ..dense_a
                };
                let best_ga = cheapest_gemm_launch(
                    grp_a,
                    &facts,
                    (true, 1),
                    GemmReads::NONE,
                    OperandReadHooks::NONE,
                    DrainMode::default(),
                    None,
                    |_, _| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{label} CM02 grouped A r={r} failed: {e:?}"));
                assert_eq!(best_ga.1.tile_n, r, "{label} CM02 grouped A r={r}");

                // Dense & GroupedGmm B projection: [262144, r] @ [r, 2048] (b_kn=true, accumulate=true)
                for (klabel, kind, groups) in [
                    ("dense", GemmKernelKind::Dense, 1u32),
                    ("grouped", GemmKernelKind::GroupedGmm, 256u32),
                ] {
                    let b_req = GemmPlanRequest {
                        kind,
                        groups,
                        m: 262_144,
                        n: 2048,
                        k: r,
                        accumulate: true,
                        ..dense_a
                    };
                    let plan_b = derive_gemm_plan_for_b(b_req, facts, true, GemmReads::NONE)
                        .unwrap_or_else(|e| panic!("{label} {klabel} B r={r} plan failed: {e:?}"));
                    assert_eq!(plan_b.tile_k, r, "{label} {klabel} B r={r} must pick tile_k={r}");
                    let best_b = cheapest_gemm_launch(
                        b_req,
                        &facts,
                        (true, 1),
                        GemmReads::NONE,
                        OperandReadHooks::NONE,
                        DrainMode::default(),
                        None,
                        |_, _| Ok(()),
                    )
                    .unwrap_or_else(|e| panic!("{label} CM02 {klabel} B r={r} failed: {e:?}"));
                    assert_eq!(
                        best_b.1.tile_k, r,
                        "{label} CM02 {klabel} B r={r} must keep tile_k={r}, got {}",
                        best_b.1.tile_k
                    );
                }
            }
        }
        // GroupedTgmm d_A (out_n=16) and d_B (out_m=16, out_n=2048) on Blackwell sm103.
        let tg_da = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            groups: 256,
            m: 262_144,
            n: 2048,
            k: 16,
            persistent: true,
            ..base_stage4_req()
        };
        let plan_da = derive_gemm_plan_for_b(tg_da, sm103, false, GemmReads::NONE).unwrap();
        assert_eq!(plan_da.tile_n, 16, "sm103 TGMM d_A out_n=16 must pick tile_n=16");
        let tg_db = GemmPlanRequest { n: 16, k: 2048, ..tg_da };
        let plan_db = derive_gemm_plan_for_b(tg_db, sm103, false, GemmReads::NONE).unwrap();
        assert_eq!((plan_db.tile_m, plan_db.tile_n), (64, 256), "sm103 TGMM d_B out_m=16 must pick 64x256");

        // Coalesced BF16/F16 accumulate sub-chunk width derives 128 B on Blackwell.
        assert_eq!(
            super::ring::blackwell_smem_coalesced_sub_bytes(
                128, 32, 128, GemmOutputDType::Bf16, false, true, true, false
            ),
            128
        );
        assert_eq!(
            super::ring::blackwell_smem_coalesced_sub_bytes(
                64, 32, 128, GemmOutputDType::F16, false, true, true, false
            ),
            64
        );

        let f16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect()
        };
        let read_f16s = |buf: &[u8]| -> Vec<f32> {
            buf.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect()
        };
        let sm103_4 = NvidiaTargetFacts { multiprocessors: 4, ..sm103 };
        let sm90_4 = NvidiaTargetFacts { multiprocessors: 4, ..sm90 };
        let sm80_4 = NvidiaTargetFacts { multiprocessors: 4, ..sm80 };

        // 2. Blackwell sm103 dense BF16 skinny-N (128x16, K=64, b_kn=true) behavioral PTX run.
        {
            let (m, n, k) = (128usize, 16usize, 64usize);
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 5 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (((i * 11 + 3) % 7) as f32 - 3.0) * 0.25).collect();
            let req = GemmPlanRequest {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                uses_pdl: false,
                requested_stages: 2,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let plan = derive_gemm_plan_for_b(req, sm103_4, true, GemmReads::NONE).unwrap();
            assert_eq!((plan.tile_m, plan.tile_n, plan.cluster_ctas), (128, 16, 1));
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm103a, req, b_kn: true, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let kern = emit_stage4_gemm_ptx_with_facts(spec, sm103_4)
                .expect("sm103 skinny-N 128x16 b_kn=true must certify");
            let params = [
                ("tmap_a", tma_in_bound(&kern, 0, 0, m as u32, k as u32, 2)),
                ("tmap_b", tma_in_bound(&kern, 1, 1, k as u32, n as u32, 2)),
                out_bound(&kern, 2, m as u32, n as u32, 2),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
            ];
            let res = run_ptx_grid(
                &kern.ptx_text, [plan.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &params, vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 2]],
            );
            let got = read_bf16s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum();
                    assert!(
                        (got[r * n + c] - want).abs() <= 0.125,
                        "sm103 skinny-N 128x16 mismatch at ({r},{c}): got={} want={want}",
                        got[r * n + c]
                    );
                }
            }
        }

        // 3. Vectorized BF16 & F16 accumulate=true (aliased in-place & disjoint, K=16, b_kn=true
        //    plus unaligned/odd tail N=34) on Blackwell sm103, Hopper sm90 (raw DeviceRet paired
        //    accumulate+store), and Ampere sm80, with rounding-sensitive inputs asserting exact
        //    once-rounded output (early narrow rounding before adding `init` fails bit equality).
        for (label, target, facts, m, n, k, dtype, out_dtype, b_kn, expect_bw_smem) in [
            ("sm103_bf16_k16_n64", TargetSm::Sm103a, sm103_4, 128usize, 64usize, 16usize, MmaDType::Bf16, GemmOutputDType::Bf16, true, true),
            ("sm103_f16_k16_n64", TargetSm::Sm103a, sm103_4, 128usize, 64usize, 16usize, MmaDType::F16, GemmOutputDType::F16, true, true),
            ("sm103_bf16_k16_odd34", TargetSm::Sm103a, sm103_4, 128usize, 34usize, 16usize, MmaDType::Bf16, GemmOutputDType::Bf16, false, false),
            ("sm90_bf16_k16_n64", TargetSm::Sm90a, sm90_4, 64usize, 64usize, 16usize, MmaDType::Bf16, GemmOutputDType::Bf16, true, false),
            ("sm90_bf16_k16_odd35", TargetSm::Sm90a, sm90_4, 64usize, 35usize, 16usize, MmaDType::Bf16, GemmOutputDType::Bf16, false, false),
            ("sm80_bf16_k16_n64", TargetSm::Sm80, sm80_4, 64usize, 64usize, 16usize, MmaDType::Bf16, GemmOutputDType::Bf16, false, false),
        ] {
            let is_f16 = matches!(out_dtype, GemmOutputDType::F16);
            // At 1.0: BF16 1 ULP = 2^-7 (quarter = 2^-9, half = 2^-8); F16 1 ULP = 2^-10
            // (quarter = 2^-12, half = 2^-11). Early narrow round of `1 + quarter` yields `1.0`
            // and `round(1.0 + half) = 1.0` (tie-to-even), whereas single-rounded FP32 accumulate
            // computes `round(1.0 + 3*quarter) = 1.0 + 1 ULP`.
            let quarter = if is_f16 { 2.0f32.powi(-12) } else { 2.0f32.powi(-9) };
            let half = if is_f16 { 2.0f32.powi(-11) } else { 2.0f32.powi(-8) };
            let round_once = |v: f32| if is_f16 { f16_to_f32(f32_to_f16(v)) } else { bf16_to_f32(f32_to_bf16(v)) };
            let mut a = vec![0.0f32; m * k];
            let mut b = vec![0.0f32; k * n];
            let mut init = vec![0.0f32; m * n];
            for r in 0..m {
                a[r * k] = if r % 2 == 0 { 1.0 } else { 1.0 + ((r % 3) as f32) * 0.5 };
                a[r * k + 1] = quarter;
                a[r * k + 2] = if r % 2 == 0 { 0.0 } else { ((r % 5) as f32 - 2.0) * 0.25 };
            }
            for c in 0..n {
                let set_b = |buf: &mut [f32], kk: usize, val: f32| {
                    if b_kn { buf[kk * n + c] = val; } else { buf[c * k + kk] = val; }
                };
                set_b(&mut b, 0, 1.0);
                set_b(&mut b, 1, 1.0);
                set_b(&mut b, 2, ((c % 7) as f32 - 3.0) * 0.25);
            }
            for r in 0..m {
                for c in 0..n {
                    init[r * n + c] = if r % 2 == 0 { half } else { (((r + c) % 7) as f32 - 3.0) * 0.5 };
                }
            }
            let mut want = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let prod: f32 = (0..k)
                        .map(|kk| a[r * k + kk] * if b_kn { b[kk * n + c] } else { b[c * k + kk] })
                        .sum();
                    want[r * n + c] = round_once(prod + init[r * n + c]);
                }
            }
            let req = GemmPlanRequest {
                kind: GemmKernelKind::Dense,
                dtype,
                output_dtype: out_dtype,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                accumulate: true,
                persistent: true,
                uses_pdl: !matches!(target, TargetSm::Sm80),
                requested_stages: 2,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let dspec = Stage4GemmSpec {
                target_sm: target,
                req,
                b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let planned = plan_stage4_gemm_with_facts(dspec, facts)
                .unwrap_or_else(|e| panic!("{label} plan failed: {e:?}"));
            let plan = planned.launch_plan.unwrap();
            let base_smem = plan.stages * plan.stage_stride_bytes
                + crate::codegen::gemm::plan::gemm_stage_trailer_bytes(plan.stages);
            if expect_bw_smem {
                assert!(
                    plan.smem_bytes > base_smem,
                    "{label} must allocate Blackwell SMEM coalesced accumulate box: smem={} base={base_smem}",
                    plan.smem_bytes
                );
            }
            let kern = emit_stage4_gemm_ptx_with_facts(dspec, facts)
                .unwrap_or_else(|e| panic!("{label} emit failed: {e:?}"));
            assert!(
                kern.formal_abi.param_roles.contains(&crate::codegen::abi::FormalParamRole::DeviceRet(0)),
                "{label} accumulate=true must bind raw DeviceRet(0), got {:?}",
                kern.formal_abi.param_roles
            );
            let pack = |v: &[f32]| if is_f16 { f16_bytes(v) } else { bf16_bytes(v) };
            let unpack = |v: &[u8]| if is_f16 { read_f16s(v) } else { read_bf16s(v) };
            for aliased in [true, false] {
                let mut params: Vec<(&str, ParamVal)> = Vec::new();
                if plan.uses_tma {
                    params.push(("tmap_a", tma_in_bound(&kern, 0, 0, m as u32, k as u32, 2)));
                } else {
                    params.push(("p_a", ParamVal::Buf(0)));
                }
                if plan.b_uses_tma {
                    let b_idx = if plan.uses_tma { 1 } else { 0 };
                    let (br, bc) = if b_kn { (k as u32, n as u32) } else { (n as u32, k as u32) };
                    params.push(("tmap_b", tma_in_bound(&kern, b_idx, 1, br, bc, 2)));
                } else {
                    params.push(("p_b", ParamVal::Buf(1)));
                }
                params.push(("p_acc_in", ParamVal::Buf(2)));
                params.push(("p_out", ParamVal::Buf(if aliased { 2 } else { 3 })));
                params.push(("p_m", ParamVal::U32(m as u32)));
                params.push(("p_n", ParamVal::U32(n as u32)));
                params.push(("p_k", ParamVal::U32(k as u32)));
                let mut bufs = vec![pack(&a), pack(&b), pack(&init)];
                if !aliased {
                    bufs.push(vec![0u8; m * n * 2]);
                }
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [plan.active_ctas, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &params,
                    bufs,
                );
                let out_buf = if aliased { &res.buffers[2] } else { &res.buffers[3] };
                for (idx, (&g, &w)) in unpack(out_buf).iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{label} aliased={aliased} mismatch at {idx}: got={g} want={w}"
                    );
                }
            }
        }

        // 4. GroupedGmm BF16 accumulate=true (K=16, b_kn=true, aliased & disjoint) on sm103 & sm90,
        //    with rounding-sensitive inputs and exact once-rounded BF16 bit equality.
        for (label, target, facts, m_grp, expect_bw_smem) in [
            ("sm103_gmm_bf16_k16", TargetSm::Sm103a, sm103_4, 64usize, true),
            ("sm90_gmm_bf16_k16", TargetSm::Sm90a, sm90_4, 64usize, false),
        ] {
            let (g, n, k) = (2usize, 64usize, 16usize);
            let m_tot = g * m_grp;
            let offsets: [i32; 3] = [0, m_grp as i32, m_tot as i32];
            let mut a = vec![0.0f32; m_tot * k];
            let mut w = vec![0.0f32; g * k * n];
            let mut init = vec![0.0f32; m_tot * n];
            for r in 0..m_tot {
                a[r * k] = if r % 2 == 0 { 1.0 } else { 1.0 + ((r % 3) as f32) * 0.5 };
                a[r * k + 1] = 2.0f32.powi(-9);
            }
            for grp in 0..g {
                for c in 0..n {
                    w[(grp * k) * n + c] = 1.0 + (grp as f32) * 0.5;
                    w[(grp * k + 1) * n + c] = 1.0;
                }
            }
            for r in 0..m_tot {
                for c in 0..n {
                    init[r * n + c] = if r % 2 == 0 { 2.0f32.powi(-8) } else { (((r + c) % 5) as f32 - 2.0) * 0.25 };
                }
            }
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                groups: g as u32,
                m: m_tot as u32,
                n: n as u32,
                k: k as u32,
                accumulate: true,
                persistent: true,
                requested_stages: 2,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let gspec = GroupedGemmSpec {
                target_sm: target,
                req,
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let lp = plan_grouped_gmm_with_facts(gspec, facts)
                .unwrap_or_else(|e| panic!("{label} plan failed: {e:?}"))
                .launch_plan
                .unwrap();
            let base_smem = lp.stages * lp.stage_stride_bytes
                + crate::codegen::gemm::plan::gemm_stage_trailer_bytes(lp.stages);
            if expect_bw_smem {
                assert!(
                    lp.smem_bytes > base_smem,
                    "{label} must allocate Blackwell SMEM coalesced accumulate box: smem={} base={base_smem}",
                    lp.smem_bytes
                );
            }
            let kern = emit_grouped_gmm_ptx_with_facts(gspec, facts)
                .unwrap_or_else(|e| panic!("{label} emit failed: {e:?}"));
            let a_exp = kern.formal_abi.tma_expectations[0];
            let w_exp = kern.formal_abi.tma_expectations[1];
            for aliased in [true, false] {
                let mut bufs = vec![bf16_bytes(&a), bf16_bytes(&w), s32_bytes(&offsets), bf16_bytes(&init)];
                if !aliased {
                    bufs.push(vec![0u8; m_tot * n * 2]);
                }
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [lp.active_ctas, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &[
                        ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: m_tot as u32, cols: k as u32, box_rows: a_exp.box_dim[1], box_cols: a_exp.box_dim[0], elem_bytes: 2 }), a_exp.swizzle)),
                        ("tmap_w", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: g as u32, rows: k as u32, cols: n as u32, box_rows: w_exp.box_dim[1], box_cols: w_exp.box_dim[0], elem_bytes: 2 }), w_exp.swizzle)),
                        ("p_offsets", ParamVal::Buf(2)),
                        ("p_acc_in", ParamVal::Buf(3)),
                        ("p_out", ParamVal::Buf(if aliased { 3 } else { 4 })),
                        ("p_groups", ParamVal::U32(g as u32)),
                        ("p_n", ParamVal::U32(n as u32)),
                        ("p_k", ParamVal::U32(k as u32)),
                        ("p_m_src", ParamVal::U32(m_tot as u32)),
                        ("p_m_out", ParamVal::U32(m_tot as u32)),
                    ],
                    bufs,
                );
                let got = read_bf16s(if aliased { &res.buffers[3] } else { &res.buffers[4] });
                for grp in 0..g {
                    for r in grp * m_grp..(grp + 1) * m_grp {
                        for c in 0..n {
                            let dot: f32 = (0..k).map(|kk| a[r * k + kk] * w[(grp * k + kk) * n + c]).sum();
                            let want = bf16_to_f32(f32_to_bf16(init[r * n + c] + dot));
                            assert_eq!(
                                got[r * n + c].to_bits(),
                                want.to_bits(),
                                "{label} aliased={aliased} g={grp} ({r},{c}): got={} want={want}",
                                got[r * n + c]
                            );
                        }
                    }
                }
            }
        }

        // 5. Blackwell GroupedTgmm BF16 accumulate=true with an empty group + active group
        //    (aliased in-place empty-group no-op AND out-of-place copy + coalesced once-rounded add).
        {
            let (g, m_tok, n, k) = (2usize, 64usize, 64usize, 64usize);
            let offsets: [i32; 3] = [0, 0, m_tok as i32]; // group 0 empty, group 1 has 64 tokens
            let mut dy = vec![0.0f32; m_tok * n];
            let mut x = vec![0.0f32; m_tok * k];
            let mut init = vec![0.0f32; g * n * k];
            for r in 0..n {
                dy[r] = if r % 2 == 0 { 1.0 } else { 1.5 };
                dy[n + r] = 2.0f32.powi(-9);
            }
            for c in 0..k {
                x[c] = 1.0;
                x[k + c] = 1.0;
            }
            for grp in 0..g {
                for r in 0..n {
                    for c in 0..k {
                        init[(grp * n + r) * k + c] = if grp == 0 {
                            (((r * 3 + c) % 9) as f32 - 4.0) * 0.5
                        } else if r % 2 == 0 {
                            2.0f32.powi(-8)
                        } else {
                            (((r + c) % 7) as f32 - 3.0) * 0.25
                        };
                    }
                }
            }
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                groups: g as u32,
                m: m_tok as u32,
                n: n as u32,
                k: k as u32,
                accumulate: true,
                persistent: true,
                requested_tile_m: 64,
                requested_tile_n: 64,
                requested_tile_k: 64,
                requested_stages: 2,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let tspec = GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            let lp = plan_grouped_tgmm_with_facts(tspec, sm103_4).unwrap().launch_plan.unwrap();
            let base_smem = lp.stages * lp.stage_stride_bytes
                + crate::codegen::gemm::plan::gemm_stage_trailer_bytes(lp.stages);
            assert!(
                lp.smem_bytes > base_smem,
                "sm103 TGMM BF16 acc must allocate SMEM coalesced box: smem={} base={base_smem}",
                lp.smem_bytes
            );
            let kern = emit_grouped_tgmm_ptx_with_facts(tspec, sm103_4)
                .expect("sm103 GroupedTgmm BF16 accumulate must certify");
            for aliased in [true, false] {
                let mut bufs = vec![bf16_bytes(&dy), bf16_bytes(&x), s32_bytes(&offsets), bf16_bytes(&init)];
                if !aliased {
                    bufs.push(vec![0u8; g * n * k * 2]);
                }
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [lp.active_ctas, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &[
                        ("tmap_a", tma_in_bound(&kern, 0, 0, m_tok as u32, n as u32, 2)),
                        ("tmap_b", tma_in_bound(&kern, 1, 1, m_tok as u32, k as u32, 2)),
                        ("p_offsets", ParamVal::Buf(2)),
                        ("p_acc_in", ParamVal::Buf(3)),
                        ("p_dw", ParamVal::Buf(if aliased { 3 } else { 4 })),
                        ("p_groups", ParamVal::U32(g as u32)),
                        ("p_n", ParamVal::U32(n as u32)),
                        ("p_k", ParamVal::U32(k as u32)),
                        ("p_m_tok", ParamVal::U32(m_tok as u32)),
                        ("p_m_src", ParamVal::U32(m_tok as u32)),
                    ],
                    bufs,
                );
                let got = read_bf16s(if aliased { &res.buffers[3] } else { &res.buffers[4] });
                for (grp, win) in offsets.windows(2).enumerate() {
                    for r in (0..n).step_by(7) {
                        for c in (0..k).step_by(5) {
                            let dot: f32 = (win[0] as usize..win[1] as usize)
                                .map(|t| dy[t * n + r] * x[t * k + c])
                                .sum();
                            let idx = (grp * n + r) * k + c;
                            let want = bf16_to_f32(f32_to_bf16(init[idx] + dot));
                            assert_eq!(
                                got[idx].to_bits(),
                                want.to_bits(),
                                "sm103 TGMM BF16 acc aliased={aliased} g={grp} ({r},{c}): got={} want={want}",
                                got[idx]
                            );
                        }
                    }
                }
            }
        }

        // 6. Hooked `Side_f32 -> bf16` (`Combined(wide=True)` `down` `B`: `K=16` & 3-slice `K=48`,
        //    `b_kn=true`, `Round(Bf16, Add(Lane(0), Side_f32(0)))`, `output_dtype=Bf16`) on sm103 & sm90.
        let mut hb = Builder::new(1);
        let h_acc = hb.lane(0).unwrap();
        let h_prior = hb.side(Dtype::F32, Index::ELEMENT).unwrap();
        let h_sum = hb.binary(Binary::Add, h_acc, h_prior).unwrap();
        hb.output(h_sum, Dtype::Bf16).unwrap();
        let wide_add_hook = hb.finish().unwrap();
        for (label, target, facts, m, k) in [
            ("sm103_hook_f32_side_k16", TargetSm::Sm103a, sm103_4, 128usize, 16usize),
            ("sm103_hook_f32_side_k48", TargetSm::Sm103a, sm103_4, 128usize, 48usize),
            ("sm90_hook_f32_side_k16", TargetSm::Sm90a, sm90_4, 64usize, 16usize),
            ("sm90_hook_f32_side_k48", TargetSm::Sm90a, sm90_4, 64usize, 48usize),
        ] {
            let n = 64usize;
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 5 + 3) % 9) as f32 - 4.0) * 0.25).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (((i * 11 + 1) % 9) as f32 - 4.0) * 0.25).collect();
            let prior: Vec<f32> = (0..m * n).map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.125).collect();
            let hreq = GemmPlanRequest {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                requested_stages: 2,
                requested_splits: 1,
                ..base_stage4_req()
            };
            let hspec = Stage4GemmSpec {
                target_sm: target, req: hreq, b_kn: true, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let hooks = Hooks { epilogue: Some(&wide_add_hook), ..Hooks::default() };
            let planned = super::persistent::plan_stage4_gemm_hooked(hspec, facts, hooks)
                .unwrap_or_else(|e| panic!("{label} plan failed: {e:?}"));
            let plan = planned.launch_plan.unwrap();
            if k == 16 {
                assert_eq!(plan.tile_k, 16, "{label} skinny K=16 must keep tile_k=16: {plan:?}");
            }
            let kern = super::persistent::emit_stage4_gemm_ptx_hooked(hspec, facts, hooks)
                .unwrap_or_else(|e| panic!("{label} emit failed: {e:?}"));
            let hparams = [
                ("tmap_a", tma_in_bound(&kern, 0, 0, m as u32, k as u32, 2)),
                ("tmap_b", tma_in_bound(&kern, 1, 1, k as u32, n as u32, 2)),
                out_bound(&kern, 2, m as u32, n as u32, 2),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                ("p_hook_s0", ParamVal::Buf(3)),
            ];
            let res = run_ptx_grid(
                &kern.ptx_text, [plan.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &hparams, vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 2], f32_bytes(&prior)],
            );
            let got = read_bf16s(&res.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let dot: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum();
                    let want = bf16_to_f32(f32_to_bf16(dot + prior[r * n + c]));
                    assert_eq!(
                        got[r * n + c].to_bits(),
                        want.to_bits(),
                        "{label} mismatch at ({r},{c})"
                    );
                }
            }
        }
    }

    #[test]
    fn hopper_tgmm_coalesced_f32_accumulate_pure_hooks_and_distinct_acc_symbols() {
        use crate::codegen::gemm::hooked::Hooks;
        use crate::codegen::hooks::{Binary, Builder, Coordinate, Dtype as HookDtype};
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, read_f32s, run_ptx_grid};

        let mut sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        sm90.multiprocessors = 4;

        // 1. Distinct `kernel_name` between `accumulate=false` and `accumulate=true` on both
        //    `GroupedTgmm` and `GroupedGmm` (prevents kernel-cache symbol collisions).
        let base_tgmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            output_dtype: GemmOutputDType::F32,
            m: 128,
            n: 64,
            k: 64,
            groups: 2,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            requested_stages: 2,
            requested_splits: 1,
            ..base_stage4_req()
        };
        let make_tgmm_spec = |req| GroupedGemmSpec {
            target_sm: TargetSm::Sm90a,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let plain_tgmm = plan_grouped_tgmm_with_facts(make_tgmm_spec(base_tgmm_req), sm90).unwrap();
        let acc_tgmm = plan_grouped_tgmm_with_facts(
            make_tgmm_spec(GemmPlanRequest { accumulate: true, ..base_tgmm_req }),
            sm90,
        )
        .unwrap();
        assert_ne!(
            plain_tgmm.kernel_name, acc_tgmm.kernel_name,
            "GroupedTgmm accumulate=false and accumulate=true must not share a kernel symbol"
        );
        let base_gmm_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            ..base_tgmm_req
        };
        let plain_gmm = plan_grouped_gmm_with_facts(make_tgmm_spec(base_gmm_req), sm90).unwrap();
        let acc_gmm = plan_grouped_gmm_with_facts(
            make_tgmm_spec(GemmPlanRequest { accumulate: true, ..base_gmm_req }),
            sm90,
        )
        .unwrap();
        assert_ne!(
            plain_gmm.kernel_name, acc_gmm.kernel_name,
            "GroupedGmm accumulate=false and accumulate=true must not share a kernel symbol"
        );

        // 2. Hopper F32 `accumulate=true` (`splits=1`) coalesced 16B `ld/add/st.global.v4.f32`
        //    plus 4B-unaligned scalar fallback inside the SMEM coalesced drain (`grouped.rs:1048`)
        //    via `ParamVal::BufFrom(buf, 4)`, tested on both `GroupedTgmm` and `GroupedGmm`
        //    (aliased and disjoint) while asserting SMEM staging was actually allocated.
        for (byte_off, aliased) in [(0usize, true), (0usize, false), (4usize, true), (4usize, false)] {
            let (g_cnt, m_tok, n_rows, k_cols) = (2usize, 128usize, 64usize, 64usize);
            let req = GemmPlanRequest {
                m: m_tok as u32,
                n: n_rows as u32,
                k: k_cols as u32,
                groups: g_cnt as u32,
                accumulate: true,
                ..base_tgmm_req
            };
            let spec = make_tgmm_spec(req);
            let lp = plan_grouped_tgmm_with_facts(spec, sm90).unwrap().launch_plan.unwrap();
            let base_smem = lp.stages * lp.stage_stride_bytes
                + crate::codegen::gemm::plan::gemm_stage_trailer_bytes(lp.stages);
            assert!(lp.smem_bytes > base_smem, "Hopper TGMM K=64 F32 acc must allocate SMEM staging");
            let kern = emit_grouped_tgmm_ptx_with_facts(spec, sm90).unwrap();
            let dy: Vec<f32> = (0..m_tok * n_rows).map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) * 0.25).collect();
            let x: Vec<f32> = (0..m_tok * k_cols).map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.25).collect();
            let acc_in: Vec<f32> = (0..g_cnt * n_rows * k_cols).map(|i| ((i * 11 + 5) % 17) as f32 * 0.25 - 2.0).collect();
            let offs = [0i32, 64, m_tok as i32];
            let offs_bytes: Vec<u8> = offs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut acc_buf = vec![0u8; byte_off];
            acc_buf.extend_from_slice(&f32_bytes(&acc_in));
            let out_buf = if aliased { 3 } else { 4 };
            let mut bufs = vec![bf16_bytes(&dy), bf16_bytes(&x), offs_bytes, acc_buf];
            if !aliased {
                bufs.push(vec![0u8; byte_off + g_cnt * n_rows * k_cols * 4]);
            }
            let kparams = &kern.module.kernels[0].params;
            let a_param = if kparams.iter().any(|p| p.name == "tmap_a") {
                ("tmap_a", tma_in_bound(&kern, 0, 0, m_tok as u32, n_rows as u32, 2))
            } else {
                ("p_dy", ParamVal::Buf(0))
            };
            let b_param = if kparams.iter().any(|p| p.name == "tmap_b") {
                ("tmap_b", tma_in_bound(&kern, 1, 1, m_tok as u32, k_cols as u32, 2))
            } else {
                ("p_x", ParamVal::Buf(1))
            };
            let acc_val = if byte_off == 0 { ParamVal::Buf(3) } else { ParamVal::BufFrom(3, byte_off) };
            let out_val = if byte_off == 0 { ParamVal::Buf(out_buf) } else { ParamVal::BufFrom(out_buf, byte_off) };
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[
                    a_param, b_param, ("p_offsets", ParamVal::Buf(2)),
                    ("p_acc_in", acc_val), ("p_dw", out_val),
                    ("p_groups", ParamVal::U32(g_cnt as u32)), ("p_n", ParamVal::U32(n_rows as u32)),
                    ("p_k", ParamVal::U32(k_cols as u32)), ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                bufs,
            );
            let got = read_f32s(&res.buffers[out_buf][byte_off..]);
            for (grp, win) in offs.windows(2).enumerate() {
                for r in 0..n_rows {
                    for c in 0..k_cols {
                        let dot: f32 = (win[0] as usize..win[1] as usize)
                            .map(|t| dy[t * n_rows + r] * x[t * k_cols + c])
                            .sum();
                        let idx = (grp * n_rows + r) * k_cols + c;
                        let want = dot + acc_in[idx];
                        assert!(
                            (got[idx] - want).abs() <= 1e-2,
                            "Hopper TGMM acc off={byte_off} aliased={aliased} g={grp} ({r},{c}): got {} want {want}",
                            got[idx]
                        );
                    }
                }
            }

            // GroupedGmm F32 coalesced accumulate (`gmm_coalesced_acc`) on the same alignment/alias pair.
            let gmm_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                ..req
            };
            let gmm_spec = GroupedGemmSpec {
                target_sm: TargetSm::Sm90a, req: gmm_req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
            };
            let glp = plan_grouped_gmm_with_facts(gmm_spec, sm90).unwrap().launch_plan.unwrap();
            let gbase = glp.stages * glp.stage_stride_bytes
                + crate::codegen::gemm::plan::gemm_stage_trailer_bytes(glp.stages);
            assert!(glp.smem_bytes > gbase, "Hopper GMM K=64 F32 acc must allocate SMEM staging");
            let gkern = emit_grouped_gmm_ptx_with_facts(gmm_spec, sm90).unwrap();
            let ga: Vec<f32> = (0..m_tok * k_cols).map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let gw: Vec<f32> = (0..g_cnt * n_rows * k_cols).map(|i| (((i * 5 + 2) % 9) as f32 - 4.0) * 0.25).collect();
            let ginit: Vec<f32> = (0..m_tok * n_rows).map(|i| ((i * 7 + 3) % 13) as f32 * 0.25 - 1.5).collect();
            let mut gacc_buf = vec![0u8; byte_off];
            gacc_buf.extend_from_slice(&f32_bytes(&ginit));
            let goffs_bytes: Vec<u8> = offs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut gbufs = vec![bf16_bytes(&ga), bf16_bytes(&gw), goffs_bytes, gacc_buf];
            if !aliased {
                gbufs.push(vec![0u8; byte_off + m_tok * n_rows * 4]);
            }
            let a_exp = gkern.formal_abi.tma_expectations[0];
            let w_exp = gkern.formal_abi.tma_expectations[1];
            let gacc_val = if byte_off == 0 { ParamVal::Buf(3) } else { ParamVal::BufFrom(3, byte_off) };
            let gout_val = if byte_off == 0 { ParamVal::Buf(out_buf) } else { ParamVal::BufFrom(out_buf, byte_off) };
            let gres = run_ptx_grid(
                &gkern.ptx_text, [glp.active_ctas, 1], gkern.threads_per_block, gkern.smem_bytes,
                &[
                    ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: m_tok as u32, cols: k_cols as u32, box_rows: a_exp.box_dim[1], box_cols: a_exp.box_dim[0], elem_bytes: 2 }), a_exp.swizzle)),
                    ("tmap_w", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: g_cnt as u32, rows: n_rows as u32, cols: k_cols as u32, box_rows: w_exp.box_dim[1], box_cols: w_exp.box_dim[0], elem_bytes: 2 }), w_exp.swizzle)),
                    ("p_offsets", ParamVal::Buf(2)), ("p_acc_in", gacc_val), ("p_out", gout_val),
                    ("p_groups", ParamVal::U32(g_cnt as u32)), ("p_n", ParamVal::U32(n_rows as u32)),
                    ("p_k", ParamVal::U32(k_cols as u32)), ("p_m_src", ParamVal::U32(m_tok as u32)),
                    ("p_m_out", ParamVal::U32(m_tok as u32)),
                ],
                gbufs,
            );
            let ggot = read_f32s(&gres.buffers[out_buf][byte_off..]);
            for (grp, win) in offs.windows(2).enumerate() {
                for r in win[0] as usize..win[1] as usize {
                    for c in 0..n_rows {
                        let dot: f32 = (0..k_cols).map(|kk| ga[r * k_cols + kk] * gw[(grp * n_rows + c) * k_cols + kk]).sum();
                        let want = dot + ginit[r * n_rows + c];
                        assert!(
                            (ggot[r * n_rows + c] - want).abs() <= 1e-2,
                            "Hopper GMM acc off={byte_off} aliased={aliased} g={grp} ({r},{c}): got {} want {want}",
                            ggot[r * n_rows + c]
                        );
                    }
                }
            }
        }

        // 3. Hopper pure single-output hooks: (a) coordinate-free `Round(Bf16)` -> F32 and
        //    (b) coordinate-reading `Lane(0) + 0.25 * Row + 0.125 * Col` -> F32, proving exact
        //    numerics without per-element bounds branches on both paths.
        let round_prog = {
            let mut b = Builder::new(1);
            let l = b.lane(0).unwrap();
            let r = b.round(HookDtype::Bf16, l).unwrap();
            b.output(r, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let coord_prog = {
            let mut b = Builder::new(1);
            let l = b.lane(0).unwrap();
            let row = b.coordinate(Coordinate::Row).unwrap();
            let col = b.coordinate(Coordinate::Col).unwrap();
            let c_r = b.constant(0.25).unwrap();
            let c_c = b.constant(0.125).unwrap();
            let tr = b.binary(Binary::Mul, row, c_r).unwrap();
            let tc = b.binary(Binary::Mul, col, c_c).unwrap();
            let s1 = b.binary(Binary::Add, l, tr).unwrap();
            let s2 = b.binary(Binary::Add, s1, tc).unwrap();
            b.output(s2, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        for (with_coords, prog) in [(false, &round_prog), (true, &coord_prog)] {
            let (m_tok, n_rows, k_cols) = (64usize, 64usize, 64usize);
            let req = GemmPlanRequest {
                m: m_tok as u32,
                n: n_rows as u32,
                k: k_cols as u32,
                groups: 1,
                ..base_tgmm_req
            };
            let spec = make_tgmm_spec(req);
            let hooks = Hooks { epilogue: Some(prog), a: None, b: None };
            let planned = plan_grouped_tgmm_called(spec, sm90, hooks).unwrap();
            let lp = planned.launch_plan.unwrap();
            let kern = emit_grouped_tgmm_ptx_called(spec, sm90, hooks).unwrap();
            // Craft BF16-exact inputs whose FP32 sum is NOT BF16-exact (`1.0 + 2^-9` on t=0..1)
            // so `Round(Bf16)` produces a bit-exact distinct result from identity.
            let mut dy = vec![0.0f32; m_tok * n_rows];
            let mut x = vec![0.0f32; m_tok * k_cols];
            for r in 0..n_rows {
                dy[r] = 1.0 + ((r % 5) as f32) * 0.25;
                dy[n_rows + r] = 2.0f32.powi(-9);
                dy[2 * n_rows + r] = ((r % 7) as f32 - 3.0) * 0.5;
            }
            for c in 0..k_cols {
                x[c] = 1.0;
                x[k_cols + c] = 1.0 + ((c % 3) as f32);
                x[2 * k_cols + c] = ((c % 5) as f32 - 2.0) * 0.25;
            }
            let offs_bytes: Vec<u8> = [0i32, m_tok as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
            let res = run_ptx_grid(
                &kern.ptx_text,
                [lp.active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&kern, 0, 0, m_tok as u32, n_rows as u32, 2)),
                    ("tmap_b", tma_in_bound(&kern, 1, 1, m_tok as u32, k_cols as u32, 2)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(1)),
                    ("p_n", ParamVal::U32(n_rows as u32)),
                    ("p_k", ParamVal::U32(k_cols as u32)),
                    ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                vec![bf16_bytes(&dy), bf16_bytes(&x), offs_bytes, vec![0u8; n_rows * k_cols * 4]],
            );
            let got = read_f32s(&res.buffers[3]);
            for r in 0..n_rows {
                for c in 0..k_cols {
                    let dot: f32 = (0..m_tok).map(|t| dy[t * n_rows + r] * x[t * k_cols + c]).sum();
                    let want = if with_coords {
                        dot + 0.25 * (r as f32) + 0.125 * (c as f32)
                    } else {
                        let bits = dot.to_bits();
                        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                        f32::from_bits(round & 0xffff_0000)
                    };
                    let idx = r * k_cols + c;
                    assert_eq!(
                        got[idx].to_bits(),
                        want.to_bits(),
                        "Hopper TGMM pure hook coords={with_coords} ({r},{c}): got {} want {want}",
                        got[idx]
                    );
                }
            }
        }
    }

    #[test]
    fn smem_descriptors_advance_via_add_u64_and_acc_pred_is_uniform() {
        use std::collections::{HashMap, HashSet};
        use crate::codegen::inst::{Operand, PtxInst, PtxStmt, Reg, ScalarOp, SpecialReg, Tcgen05A, WgmmaA};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, run_ptx_grid, run_ptx_grid_3d,
        };

        // Trace actual MMA descriptor operands to their defining 14-bit shifted u32 stage base
        // (`and.b32 ..., 0x3FFF`) + independent `add.u32` delta + `cvt.u64.u32` + template `or.b64`
        // (zero serialized `add.u64` carry chain), and transitively taint registers from `%tid.*`
        // to verify `tcgen05` `%p_acc` predicates are non-empty and lane-uniform.
        let assert_u64_step_and_uniform_acc = |label: &str, kern: &GeneratedKernel, expect_delta_16b: &[(u64, u64)], expect_a_uniform: bool| {
            let stmts = kern.module.kernels[0]
                .body
                .stmts()
                .unwrap_or_else(|e| panic!("{label} parse failed: {e}"));
            let mut tid_dep: HashSet<Reg> = HashSet::new();
            let mut u32_field: HashMap<Reg, (Reg, u64)> = HashMap::new();
            let mut u64_field: HashMap<Reg, (Reg, u64)> = HashMap::new();
            let mut desc_def: HashMap<Reg, (Reg, u64)> = HashMap::new();
            let mut base_builds = 0usize;
            let mut observed_deltas: Vec<(u64, u64)> = Vec::new();
            let mut mma_a_regs: HashSet<Reg> = HashSet::new();
            let mut mma_b_regs: HashSet<Reg> = HashSet::new();
            let mut acc_pred_defs: HashMap<Reg, Vec<bool>> = HashMap::new();
            let mut mma_acc_preds: Vec<Reg> = Vec::new();

            for stmt in stmts {
                let PtxStmt::Op { inst, .. } = stmt else { continue };
                match inst {
                    PtxInst::Scalar { op, dst, srcs } => {
                        let reads_tid = srcs.iter().any(|s| match s {
                            Operand::Special(SpecialReg::Tid(_)) => true,
                            Operand::Reg(r) => tid_dep.contains(r),
                            _ => false,
                        });
                        if reads_tid {
                            tid_dep.insert(dst.clone());
                        }
                        if matches!(op, ScalarOp::SetpEqU32 | ScalarOp::SetpNeU32) {
                            acc_pred_defs.entry(dst.clone()).or_default().push(reads_tid);
                        }
                        match (op, srcs.as_slice()) {
                            (ScalarOp::AndB32, [_, Operand::Imm(imm)]) if imm.bits() == 0x3FFF => {
                                base_builds += 1;
                                u32_field.insert(dst.clone(), (dst.clone(), 0));
                                u64_field.remove(dst);
                                desc_def.remove(dst);
                            }
                            (ScalarOp::AddU32, [Operand::Reg(base), Operand::Imm(imm)]) => {
                                if let Some((root, prev)) = u32_field.get(base).cloned() {
                                    u32_field.insert(dst.clone(), (root, prev + imm.bits()));
                                } else {
                                    u32_field.remove(dst);
                                }
                                u64_field.remove(dst);
                                desc_def.remove(dst);
                            }
                            (ScalarOp::CvtU64U32, [Operand::Reg(src)]) => {
                                if let Some(def) = u32_field.get(src).cloned() {
                                    u64_field.insert(dst.clone(), def);
                                } else {
                                    u64_field.remove(dst);
                                }
                                u32_field.remove(dst);
                                desc_def.remove(dst);
                            }
                            (ScalarOp::OrB64, [Operand::Reg(src), Operand::Imm(imm)]) if imm.bits() > 0xFFFF => {
                                if let Some(def) = u64_field.get(src).cloned() {
                                    desc_def.insert(dst.clone(), def);
                                } else {
                                    desc_def.remove(dst);
                                }
                                u32_field.remove(dst);
                                u64_field.remove(dst);
                            }
                            (ScalarOp::AddU64, [Operand::Reg(base), _]) if desc_def.contains_key(base) => {
                                panic!("{label}: MMA descriptor {base} must use independent u32 offsets, not serialized add.u64");
                            }
                            _ => {
                                u32_field.remove(dst);
                                u64_field.remove(dst);
                                desc_def.remove(dst);
                            }
                        }
                    }
                    PtxInst::Tcgen05Mma { a: Tcgen05A::Desc(a_reg), b: b_reg, accumulate, .. } => {
                        let (_, da) = desc_def
                            .get(a_reg)
                            .unwrap_or_else(|| panic!("{label}: tcgen05 A desc {a_reg} lacks u32-offset descriptor def"));
                        let (_, db) = desc_def
                            .get(b_reg)
                            .unwrap_or_else(|| panic!("{label}: tcgen05 B desc {b_reg} lacks u32-offset descriptor def"));
                        mma_a_regs.insert(a_reg.clone());
                        mma_b_regs.insert(b_reg.clone());
                        observed_deltas.push((*da, *db));
                        let Operand::Reg(pred) = accumulate else {
                            panic!("{label}: tcgen05 accumulate must be a predicate register");
                        };
                        mma_acc_preds.push(pred.clone());
                    }
                    PtxInst::WgmmaMma { a: WgmmaA::Desc(a_reg), b: b_reg, .. } => {
                        let (_, da) = desc_def
                            .get(a_reg)
                            .unwrap_or_else(|| panic!("{label}: wgmma A desc {a_reg} lacks u32-offset descriptor def"));
                        let (_, db) = desc_def
                            .get(b_reg)
                            .unwrap_or_else(|| panic!("{label}: wgmma B desc {b_reg} lacks u32-offset descriptor def"));
                        assert!(
                            !tid_dep.contains(b_reg),
                            "{label}: wgmma B desc {b_reg} transitively depends on %tid.*"
                        );
                        if expect_a_uniform {
                            assert!(
                                !tid_dep.contains(a_reg),
                                "{label}: single-WG wgmma A desc {a_reg} transitively depends on %tid.*"
                            );
                        }
                        mma_a_regs.insert(a_reg.clone());
                        mma_b_regs.insert(b_reg.clone());
                        observed_deltas.push((*da, *db));
                    }
                    _ => {}
                }
            }
            assert_eq!(
                observed_deltas.as_slice(),
                expect_delta_16b,
                "{label}: MMA descriptor 16B-unit offsets mismatch"
            );
            assert!(
                base_builds == 2,
                "{label}: expected 2 stage-base descriptor field builds (A and B), got {base_builds}"
            );
            if expect_delta_16b.windows(2).all(|w| w[1].0 >= w[0].0) {
                assert_eq!(
                    mma_a_regs.len(),
                    1,
                    "{label}: monotonic A descriptor must step in place (no live base reg): {mma_a_regs:?}"
                );
            }
            if expect_delta_16b.windows(2).all(|w| w[1].1 >= w[0].1) {
                assert_eq!(
                    mma_b_regs.len(),
                    1,
                    "{label}: monotonic B descriptor must step in place (no live base reg): {mma_b_regs:?}"
                );
            }
            if !mma_acc_preds.is_empty() {
                for pred in &mma_acc_preds {
                    let defs = acc_pred_defs
                        .get(pred)
                        .unwrap_or_else(|| panic!("{label}: missing setp definition for {pred}"));
                    assert!(
                        !defs.is_empty() && defs.iter().all(|&d| !d),
                        "{label}: accumulate predicate {pred} transitively depends on %tid.*: {defs:?}"
                    );
                }
            }
        };

        let base = base_stage4_req();
        // BF16 `tile_k=64` (128B row, B128 swizzle): 4 K-subtiles of 16 elems (32B = 2 units of 16B).
        let bf16_k64_deltas = [(0u64, 0u64), (2, 2), (4, 4), (6, 6)];
        for (tag, target) in [("sm103", TargetSm::Sm103a), ("sm90", TargetSm::Sm90a)] {
            let mut facts = NvidiaTargetFacts::for_sm(target).unwrap();
            facts.multiprocessors = 4;
            let dense_req = GemmPlanRequest {
                m: 128, n: 64, k: 192, persistent: true,
                requested_tile_m: if target == TargetSm::Sm90a { 64 } else { 128 },
                requested_tile_n: 64, requested_tile_k: 64, requested_stages: 2, requested_splits: 1,
                ..base
            };
            let dspec = Stage4GemmSpec {
                target_sm: target, req: dense_req, b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false,
            };
            let dplan = plan_stage4_gemm_with_facts(dspec, facts).unwrap().launch_plan.unwrap();
            let dkern = emit_stage4_gemm_ptx_with_facts(dspec, facts).unwrap();
            assert_u64_step_and_uniform_acc(&format!("{tag}_dense"), &dkern, &bf16_k64_deltas, true);

            // Real multi-stage (`K=192 > 2*64`) execution with distinct weights per 16-elem K-subtile
            // and stage so any miscomputed descriptor delta or stage wrap fails exact output equality.
            let (m, n, k) = (128usize, 64usize, 192usize);
            let mut a = vec![0.0f32; m * k];
            let mut b = vec![0.0f32; n * k];
            for r in 0..m {
                for kk in 0..k {
                    let sub = (kk / 16) as f32;
                    a[r * k + kk] = if (r + kk) % 7 == 0 { (sub + 1.0) * 0.125 } else { 0.0 };
                }
            }
            for c in 0..n {
                for kk in 0..k {
                    let st = (kk / 64) as f32;
                    let sub = ((kk / 16) % 4) as f32;
                    b[c * k + kk] = if (c * 3 + kk) % 5 == 0 { (st * 2.0 + sub - 3.0) * 0.25 } else { 0.0 };
                }
            }
            let dres = run_ptx_grid(
                &dkern.ptx_text, [dplan.active_ctas, 1], dkern.threads_per_block, dkern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&dkern, 0, 0, m as u32, k as u32, 2)),
                    ("tmap_b", tma_in_bound(&dkern, 1, 1, n as u32, k as u32, 2)),
                    out_bound(&dkern, 2, m as u32, n as u32, 2),
                    ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 2]],
            );
            let dgot = read_bf16s(&dres.buffers[2]);
            for r in 0..m {
                for c in 0..n {
                    let want = bf16_to_f32(f32_to_bf16((0..k).map(|kk| a[r * k + kk] * b[c * k + kk]).sum()));
                    assert_eq!(dgot[r * n + c].to_bits(), want.to_bits(), "{tag}_dense ({r},{c})");
                }
            }

            let gmm_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm, m: 256, n: 256, k: 256, groups: 4,
                requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64,
                requested_stages: 2, requested_splits: 1, ..base
            };
            assert_u64_step_and_uniform_acc(
                &format!("{tag}_gmm"),
                &emit_grouped_gmm_ptx_with_facts(
                    GroupedGemmSpec {
                        target_sm: target, req: gmm_req, b_kn: false, b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false, round_pre_act: false,
                    },
                    facts,
                ).unwrap(),
                &bf16_k64_deltas,
                false,
            );
            let tgmm_req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm, output_dtype: GemmOutputDType::F32, ..gmm_req
            };
            // MN-major TGMM BF16 (`tile_m=128, tile_n=128, tile_k=64`, B128 `128B` atoms):
            // each `k_unit=16` subtile advances `16 * 128 / 16 = 128` 16B-units.
            let tgmm_mn_deltas = [(0u64, 0u64), (128, 128), (256, 256), (384, 384)];
            assert_u64_step_and_uniform_acc(
                &format!("{tag}_tgmm"),
                &emit_grouped_tgmm_ptx_with_facts(
                    GroupedGemmSpec {
                        target_sm: target, req: tgmm_req, b_kn: false, b_parts: 1,
                        epilogue_scales: GemmEpilogueScales::default(),
                        input_tiled_scales: false, round_pre_act: false,
                    },
                    facts,
                ).unwrap(),
                &tgmm_mn_deltas,
                false,
            );
            assert_u64_step_and_uniform_acc(
                &format!("{tag}_linear_ce"),
                &super::linear_ce::emit_linear_ce_fwd_ptx_with_facts(
                    super::linear_ce::LinearCeSpec {
                        target_sm: target,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::LinearCe, output_dtype: GemmOutputDType::F32,
                            m: 128, n: 256, k: 256, persistent: false,
                            requested_tile_k: 64, requested_stages: 2, requested_splits: 1, ..base
                        },
                        round_logits: false, emit_best: false, keep_oob_logsumexp: false, store_logits: false,
                    },
                    facts,
                ).unwrap(),
                &bf16_k64_deltas,
                false,
            );
            let bspec = super::specialized::BatchedGemmSpec {
                target_sm: target, dtype: MmaDType::Bf16, output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain, batch: 2, m: 128, n: 64, k: 192,
                a_km: false, b_kn: false, accumulate: false, uses_pdl: false, accurate: false, deterministic: false,
            };
            let bplan = super::specialized::plan_batched_gemm_with_facts(bspec, facts).unwrap().launch_plan.unwrap();
            let bkern = super::specialized::emit_batched_gemm_ptx_with_facts(bspec, facts).unwrap();
            let b_atom = super::staging::stage_atom_bytes(MmaDType::Bf16, bplan.swizzle, bplan.tile_k);
            let b_ksubs = bplan.tile_k / 16;
            let batched_deltas: Vec<(u64, u64)> = (0..b_ksubs)
                .map(|ks| {
                    let da = crate::codegen::tma::tma_atom_subtile_offset(bplan.tile_m, b_atom, 32, ks) / 16;
                    let db = crate::codegen::tma::tma_atom_subtile_offset(bplan.tile_n, b_atom, 32, ks) / 16;
                    (u64::from(da), u64::from(db))
                })
                .collect();
            assert_u64_step_and_uniform_acc(&format!("{tag}_batched"), &bkern, &batched_deltas, bplan.warpgroups <= 1);
            let (bm, bn, bk, batch) = (128usize, 64usize, 192usize, 2usize);
            let ba: Vec<f32> = (0..batch * bm * bk)
                .map(|i| if i % 7 == 0 { (((i / 16) % 5) as f32 - 2.0) * 0.25 } else { 0.0 })
                .collect();
            let bb: Vec<f32> = (0..batch * bn * bk)
                .map(|i| if i % 5 == 0 { (((i / 16) % 7) as f32 - 3.0) * 0.25 } else { 0.0 })
                .collect();
            let a_exp = bkern.formal_abi.tma_expectations[0];
            let b_exp = bkern.formal_abi.tma_expectations[1];
            let bres = run_ptx_grid_3d(
                &bkern.ptx_text,
                [bn.div_ceil(bplan.tile_n as usize) as u32, bm.div_ceil(bplan.tile_m as usize) as u32, batch as u32],
                bkern.threads_per_block,
                bkern.smem_bytes,
                &[
                    ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 0, batches: batch as u32, rows: bm as u32, cols: bk as u32, box_rows: a_exp.box_dim[1], box_cols: a_exp.box_dim[0], elem_bytes: 2 }), a_exp.swizzle)),
                    ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: batch as u32, rows: bn as u32, cols: bk as u32, box_rows: b_exp.box_dim[1], box_cols: b_exp.box_dim[0], elem_bytes: 2 }), b_exp.swizzle)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_batch", ParamVal::U32(batch as u32)), ("p_m", ParamVal::U32(bm as u32)),
                    ("p_n", ParamVal::U32(bn as u32)), ("p_k", ParamVal::U32(bk as u32)),
                ],
                vec![bf16_bytes(&ba), bf16_bytes(&bb), vec![0u8; batch * bm * bn * 2]],
            );
            let bgot = read_bf16s(&bres.buffers[2]);
            for bi in 0..batch {
                for r in 0..bm {
                    for c in 0..bn {
                        let dot: f32 = (0..bk)
                            .map(|kk| ba[(bi * bm + r) * bk + kk] * bb[(bi * bn + c) * bk + kk])
                            .sum();
                        let want = bf16_to_f32(f32_to_bf16(dot));
                        let idx = (bi * bm + r) * bn + c;
                        assert_eq!(bgot[idx].to_bits(), want.to_bits(), "{tag}_batched b={bi} ({r},{c})");
                    }
                }
            }
        }
        // Blackwell `tcgen05` weight-only NVFP4 (`tile_k=128` -> 8 K-subtiles of 16 elems, 2-atom B128).
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let wo_spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm, scale_mode: GemmScaleMode::WeightOnlyNvFp4,
                m: 128, n: 128, k: 256, groups: 4, persistent: true,
                requested_tile_n: 128, requested_tile_k: 128, requested_stages: 2, ..base
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false, round_pre_act: false,
        };
        let wo_plan = plan_grouped_gmm_with_facts(wo_spec, sm103).unwrap().launch_plan.unwrap();
        let wo_kern = emit_grouped_gmm_ptx_with_facts(wo_spec, sm103).unwrap();
        let wo_a_atom = u64::from(wo_plan.tile_n * 128 / 16);
        let wo_b_atom = u64::from(wo_plan.tile_m * 128 / 16);
        let wo_deltas: Vec<(u64, u64)> = (0..8u64)
            .map(|ks| {
                let atom = ks / 4;
                let sub = (ks % 4) * 2;
                (atom * wo_a_atom + sub, atom * wo_b_atom + sub)
            })
            .collect();
        assert_u64_step_and_uniform_acc("sm103_weight_only_nvfp4", &wo_kern, &wo_deltas, false);
    }

    #[test]
    fn hopper_dense_sums_coalesced_v4_pingpong_pairing_and_scaled_pair_acc_behavioral() {
        use crate::codegen::inst::{PtxInst, PtxStmt, RedOp};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid, run_ptx_grid_3d,
        };
        use crate::codegen::tma::BufferDType;

        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let mut h100_4 = h100;
        h100_4.multiprocessors = 4;

        // 1. Hopper dense `Launch::Sums` SMEM-coalesced 16B `red.global.add.v4.f32` (both 16B-aligned
        //    vector path and 4B-offset scalar fallback via `ParamVal::BufFrom(2, 4)`), verifying exact
        //    sums + BF16 finish output over `b_kn = true` with `splits = 4`.
        {
            let (m, n, k, splits) = (64usize, 128usize, 256usize, 4u32);
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    m: m as u32, n: n as u32, k: k as u32, persistent: true,
                    requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 64,
                    requested_stages: 2, requested_splits: splits,
                    ..base_stage4_req()
                },
                b_kn: true, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let planned = plan_stage4_gemm_pair(spec, h100_4, Hooks::default()).unwrap().expect("Hopper split pair");
            let slp = planned.sums.launch_plan.unwrap();
            let base_smem = slp.stages * slp.stage_stride_bytes
                + crate::codegen::gemm::plan::gemm_stage_trailer_bytes(slp.stages);
            assert!(slp.smem_bytes > base_smem, "Hopper dense Launch::Sums must allocate SMEM coalescing box");
            let pair = emit_stage4_gemm_pair(spec, h100_4, Hooks::default()).unwrap().expect("emitted pair");
            let sums_stmts = pair.sums.module.kernels[0].body.stmts().expect("typed sums PTX");
            assert!(
                sums_stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::RedGlobal { op: RedOp::AddF32, src, .. }, .. } if src.len() == 4
                )),
                "Hopper dense Launch::Sums must emit 16B vectorized red.global.add.v4.f32"
            );
            let a: Vec<f32> = (0..m * k).map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 3) % 9) as f32 - 4.0) * 0.25))).collect();
            let b: Vec<f32> = (0..k * n).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.25))).collect();
            let ops = [buf2(BufferDType::Bf16, m as u64, k as u64), buf2(BufferDType::Bf16, k as u64, n as u64)];
            let sgrid = pair.sums.formal_abi.eval_launch(TargetSm::Sm90a, &ops, &[], &[], None).unwrap().grid();
            let fgrid = pair.finish.formal_abi
                .eval_launch(TargetSm::Sm90a, &ops, &[buf2(BufferDType::Bf16, m as u64, n as u64)], &[], None)
                .unwrap()
                .grid();
            for byte_off in [0usize, 4usize] {
                let s_out = if byte_off == 0 { ParamVal::Buf(2) } else { ParamVal::BufFrom(2, byte_off) };
                let sres = run_ptx_grid_3d(
                    &pair.sums.ptx_text, sgrid, pair.sums.threads_per_block, pair.sums.smem_bytes,
                    &[
                        ("tmap_a", tma_in_bound(&pair.sums, 0, 0, m as u32, k as u32, 2)),
                        ("tmap_b", tma_in_bound(&pair.sums, 1, 1, k as u32, n as u32, 2)),
                        ("p_out", s_out),
                        ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                    ],
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; byte_off + m * n * 4]],
                );
                let sums_f32 = read_f32s(&sres.buffers[2][byte_off..]);
                let fres = run_ptx_grid_3d(
                    &pair.finish.ptx_text, fgrid, pair.finish.threads_per_block, pair.finish.smem_bytes,
                    &[
                        ("p_sums", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1)),
                        ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)),
                    ],
                    vec![f32_bytes(&sums_f32), vec![0u8; m * n * 2]],
                );
                let got = read_bf16s(&fres.buffers[1]);
                for r in 0..m {
                    for c in 0..n {
                        let dot: f32 = (0..k).map(|kk| a[r * k + kk] * b[kk * n + c]).sum();
                        let want = bf16_to_f32(f32_to_bf16(dot));
                        assert_eq!(got[r * n + c].to_bits(), want.to_bits(), "Hopper Sums off={byte_off} ({r},{c})");
                    }
                }
            }
        }

        // 2. Hopper dense `plain_acc_pair` with scalar A/B tensor scales (`has_a_tensor_scale` +
        //    `has_b_tensor_scale`, odd `N = 35` covering both paired and scalar tail columns).
        {
            let (m, n, k) = (64usize, 35usize, 32usize);
            let scales = GemmEpilogueScales {
                has_a_tensor_scale: true, has_b_tensor_scale: true,
                has_b_column_scales: false, has_out_tensor_scale_buf: false,
            };
            let spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    m: m as u32, n: n as u32, k: k as u32, accumulate: true, persistent: true,
                    requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 32,
                    requested_stages: 2, requested_splits: 1,
                    ..base_stage4_req()
                },
                b_kn: false, b_parts: 1, epilogue_scales: scales,
                input_tiled_scales: false, round_pre_act: false,
            };
            let lp = plan_stage4_gemm_with_facts(spec, h100_4).unwrap().launch_plan.unwrap();
            let kern = emit_stage4_gemm_ptx_with_facts(spec, h100_4).unwrap();
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 3 + 1) % 7) as f32 - 3.0) * 0.25).collect();
            let b: Vec<f32> = (0..n * k).map(|i| (((i * 5 + 2) % 9) as f32 - 4.0) * 0.25).collect();
            let init: Vec<f32> = (0..m * n).map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 13) as f32 - 6.0) * 0.25))).collect();
            let res = run_ptx_grid(
                &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                &[
                    ("tmap_a", tma_in_bound(&kern, 0, 0, m as u32, k as u32, 2)),
                    ("tmap_b", tma_in_bound(&kern, 1, 1, n as u32, k as u32, 2)),
                    ("p_a_tscale", ParamVal::Buf(2)), ("p_b_tscale", ParamVal::Buf(3)),
                    ("p_acc_in", ParamVal::Buf(4)), ("p_out", ParamVal::Buf(4)),
                    ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&b), f32_bytes(&[1.5]), f32_bytes(&[0.5]), bf16_bytes(&init)],
            );
            let got = read_bf16s(&res.buffers[4]);
            for r in 0..m {
                for c in 0..n {
                    let dot: f32 = (0..k).map(|kk| a[r * k + kk] * b[c * k + kk]).sum();
                    let want = bf16_to_f32(f32_to_bf16(dot * 0.75 + init[r * n + c]));
                    assert_eq!(got[r * n + c].to_bits(), want.to_bits(), "Hopper scaled pair acc ({r},{c})");
                }
            }
        }

        // 3. Hopper ping-pong L2-coherent tile pairing across all 4 wave regimes on one open-ABI
        //    2-CTA ping-pong kernel (`active_ctas = 2`, `tile_m = 64`):
        //    `T = 1 < A` (partial single), `T = 2 == A` (full single), `T = 3` (partial pair/tail),
        //    and `T = 5 > 2*A` (full pair wave + single tail).
        {
            let mut h100_2 = h100;
            h100_2.multiprocessors = 2;
            let pp_spec = Stage4GemmSpec {
                target_sm: TargetSm::Sm90a,
                req: GemmPlanRequest {
                    m: 258, n: 256, k: 128, persistent: true,
                    ..base_stage4_req()
                },
                b_kn: false, b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let lp = plan_stage4_gemm_with_facts(pp_spec, h100_2).unwrap().launch_plan.unwrap();
            assert!(lp.pingpong && lp.tile_m == 64 && lp.active_ctas == 2, "expected 2-CTA pingpong: {lp:?}");
            let kern = emit_stage4_gemm_ptx_with_facts(pp_spec, h100_2).unwrap();
            let tn = lp.tile_n as usize;
            let k = 128usize;
            for m_tiles in [1usize, 2, 3, 5] {
                let (m, n) = (m_tiles * 64, tn);
                let a: Vec<f32> = (0..m * k).map(|i| if i % 5 == 0 { (((i / 16) % 7) as f32 - 3.0) * 0.25 } else { 0.0 }).collect();
                let b: Vec<f32> = (0..n * k).map(|i| if i % 7 == 0 { (((i / 16) % 5) as f32 - 2.0) * 0.25 } else { 0.0 }).collect();
                let res = run_ptx_grid(
                    &kern.ptx_text, [lp.active_ctas, 1], kern.threads_per_block, kern.smem_bytes,
                    &[
                        ("tmap_a", tma_in_bound(&kern, 0, 0, m as u32, k as u32, 2)),
                        ("tmap_b", tma_in_bound(&kern, 1, 1, n as u32, k as u32, 2)),
                        out_bound(&kern, 2, m as u32, n as u32, 2),
                        ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                    ],
                    vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; m * n * 2]],
                );
                let got = read_bf16s(&res.buffers[2]);
                for r in 0..m {
                    for c in 0..n {
                        let dot: f32 = (0..k).map(|kk| a[r * k + kk] * b[c * k + kk]).sum();
                        let want = bf16_to_f32(f32_to_bf16(dot));
                        assert_eq!(got[r * n + c].to_bits(), want.to_bits(), "Hopper pingpong T={m_tiles} ({r},{c})");
                    }
                }
            }
        }
    }

    #[test]
    fn hooked_epilogue_element_side_aliases_in_place_and_preserves_bf16_rounding() {
        use crate::codegen::abi::AliasRule;
        use crate::codegen::gemm::hooked::Hooks;
        use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index};
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_bf16s, run_ptx_grid};

        let (m, n, k) = (64usize, 32usize, 32usize);
        let mut b = Builder::new(1);
        let lane = b.lane(0).unwrap();
        let rounded = b.round(HookDtype::Bf16, lane).unwrap();
        let side = b.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
        let sum = b.binary(Binary::Add, rounded, side).unwrap();
        b.output(sum, HookDtype::Bf16).unwrap();
        let prog = b.finish().unwrap();

        let spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                persistent: false,
                uses_pdl: false,
                requested_tile_m: 64,
                requested_tile_n: 32,
                requested_tile_k: 32,
                requested_splits: 1,
                ..base_stage4_req()
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let kernel = emit_stage4_gemm_ptx_hooked(
            spec,
            NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap(),
            Hooks { epilogue: Some(&prog), a: None, b: None },
        )
        .unwrap();
        assert_eq!(
            kernel.formal_abi.allowed_aliases,
            vec![AliasRule { arg_index: 2, ret_index: 0, required: false }]
        );

        // Even rows dot to `1.0 + 2^-9` (`bf16(1 + 2^-9) + (-1) == 0.0`, while FP32 accumulate
        // would leave `2^-9`); odd rows dot to `2.5` (`2.5 + (-1) == 1.5`).
        let (mut a, mut b_mat) = (vec![0.0f32; m * k], vec![0.0f32; n * k]);
        for r in 0..m {
            (a[r * k], a[r * k + 1]) = if r % 2 == 0 { (1.0, 2.0f32.powi(-9)) } else { (2.5, 0.0) };
        }
        for c in 0..n {
            (b_mat[c * k], b_mat[c * k + 1]) = (1.0, 1.0);
        }
        // Pass the EXACT SAME buffer slot (`Buf(2)`) as both `p_hook_s0` and `p_out`.
        let params = [
            ("p_a", ParamVal::Buf(0)), ("p_b", ParamVal::Buf(1)), ("p_out", ParamVal::Buf(2)),
            ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)),
            ("p_k", ParamVal::U32(k as u32)), ("p_hook_s0", ParamVal::Buf(2)),
        ];
        let res = run_ptx_grid(
            &kernel.ptx_text, [1, 1], kernel.threads_per_block, kernel.smem_bytes,
            &params, vec![bf16_bytes(&a), bf16_bytes(&b_mat), bf16_bytes(&vec![-1.0f32; m * n])],
        );
        let got = read_bf16s(&res.buffers[2]);
        for r in 0..m {
            let want = if r % 2 == 0 { 0.0f32 } else { 1.5f32 };
            for c in 0..n {
                assert_eq!(got[r * n + c].to_bits(), want.to_bits(), "({r}, {c})");
            }
        }
    }

    #[test]
    fn nvfp4_hopper_prmt_splitk_and_ampere_group_hoist_behavioral() {
        use crate::codegen::inst::{PtxInst, PtxStmt, ScalarOp};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f32_bytes, f32_to_bf16,
            f32_to_e4m3fn_satfinite, read_f32s, run_ptx_grid,
        };

        // Canonical NVFP4 read hook (`g16 w2 p4.1.0`, E4M3 block scale per 16 depths).
        let (packing, nvfp4_prog) = nvfp4_natural(false);
        let read_b = Read { stored: Stored::Packed(packing), program: &nvfp4_prog };
        let hooks = Hooks { b: Some(read_b), ..Hooks::default() };
        let e2m1_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // Coprime 7-entry exact dyadic E4M3FN scale palette so consecutive groups and rows differ.
        let scale_lut: [u8; 7] = [0.25f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0].map(f32_to_e4m3fn_satfinite);
        let build_inputs = |m: usize, n: usize, k: usize| {
            let a: Vec<f32> = (0..m * k)
                .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 9) as f32 - 4.0) * 0.125)))
                .collect();
            let groups_k = k / 16;
            let mut words = vec![0u32; n * groups_k * 2];
            let mut scales = vec![0u8; n * groups_k];
            let mut ref_w = vec![0f32; n * k];
            for r in 0..n {
                for g in 0..groups_k {
                    let sb = scale_lut[(r * 5 + g * 3 + 1) % scale_lut.len()];
                    scales[r * groups_k + g] = sb;
                    let sf = e4m3fn_to_f32(sb);
                    for w_in in 0..16 {
                        let nib = ((r * 13 + g * 7 + w_in * 5 + 3) & 15) as u32;
                        words[(r * groups_k + g) * 2 + w_in / 8] |= nib << ((w_in % 8) * 4);
                        ref_w[r * k + g * 16 + w_in] = bf16_to_f32(f32_to_bf16(e2m1_lut[nib as usize] * sf));
                    }
                }
            }
            (a, words, scales, ref_w)
        };

        // 1. Hopper (`sm_90a`) dense NVFP4 unpinned split-K (`64x768x8192`) + Blackwell (`sm_103a`)
        //    sub-8 `k_tiles` CM02 split-K (`64x1536x1536`, `tile_n=64, tile_k=256` -> `k_tiles=6`),
        //    plus Hopper multi-split execution (`16x64x256`, `k_tiles=4 < 8`, `splits = 2`) emitting
        //    `prmt.b32` 96-thread `(row, group)` settle and matching FP64 bit-exactly.
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let (hm, hn, hk) = (16usize, 64usize, 256usize);
        let (ha, hwords, hscales, href_w) = build_inputs(hm, hn, hk);
        let mut sm90 = h100;
        sm90.multiprocessors = 8;
        let hreq = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            m: hm as u32,
            n: hn as u32,
            k: hk as u32,
            persistent: true,
            uses_pdl: false,
            requested_tile_k: 64,
            requested_splits: 2,
            ..base_stage4_req()
        };
        let hspec = Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: hreq,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let check_split = |facts: NvidiaTargetFacts, m, n, k, tn, tk| {
            let plan = plan_stage4_gemm_hooked(
                Stage4GemmSpec {
                    target_sm: facts.target_sm,
                    req: GemmPlanRequest {
                        m,
                        n,
                        k,
                        requested_tile_m: 0,
                        requested_tile_n: tn,
                        requested_tile_k: tk,
                        requested_splits: 0,
                        ..hreq
                    },
                    ..hspec
                },
                facts,
                hooks,
            )
            .unwrap()
            .launch_plan
            .unwrap();
            assert!(
                plan.splits > 1 && (tk == 0 || (plan.tile_k == tk && k.div_ceil(plan.tile_k) < 8)),
                "{:?} small-M NVFP4 {m}x{n}x{k} (tn={tn}, tk={tk}) must split K: {plan:?}",
                facts.target_sm,
            );
        };
        check_split(h100, 64, 768, 8192, 0, 0);
        check_split(b300, 64, 1536, 1536, 64, 256);
        let hplan = plan_stage4_gemm_hooked(hspec, sm90, hooks).unwrap().launch_plan.unwrap();
        assert_eq!(hplan.splits, 2);
        let hkern = emit_stage4_gemm_ptx_hooked(hspec, sm90, hooks).unwrap();
        let hstmts = hkern.module.kernels[0].body.stmts().expect("typed Hopper PTX");
        assert!(
            hstmts.iter().any(|s| matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::PrmtB32, .. }, .. }
            )),
            "Hopper NVFP4 dense kernel must emit prmt.b32"
        );
        let hres = run_ptx_grid(
            &hkern.ptx_text,
            [hplan.active_ctas, 1],
            hkern.threads_per_block,
            hkern.smem_bytes,
            &[
                ("tmap_a", tma_in_bound(&hkern, 0, 0, hm as u32, hk as u32, 2)),
                ("p_b", ParamVal::Buf(1)),
                out_bound(&hkern, 2, hm as u32, hn as u32, 4),
                ("p_m", ParamVal::U32(hm as u32)),
                ("p_n", ParamVal::U32(hn as u32)),
                ("p_k", ParamVal::U32(hk as u32)),
                ("p_hook_b0", ParamVal::Buf(3)),
            ],
            vec![
                bf16_bytes(&ha),
                hwords.iter().flat_map(|w| w.to_le_bytes()).collect(),
                vec![0u8; hm * hn * 4],
                hscales,
            ],
        );
        let hout = read_f32s(&hres.buffers[2]);
        for r in 0..hm {
            for c in 0..hn {
                let want: f64 = (0..hk).map(|kk| f64::from(ha[r * hk + kk]) * f64::from(href_w[c * hk + kk])).sum();
                assert_eq!(hout[r * hn + c].to_bits(), (want as f32).to_bits(), "sm90 ({r},{c})");
            }
        }

        // 2. Ampere A10 (`sm_86`) dense NVFP4 with group-hoisted `emit_read_fragment` across 8
        //    distinct 16-element K groups and 64 rows: must match FP64 reference bit-exactly.
        let (am, an, ak) = (32usize, 64usize, 128usize);
        let (aa, awords, ascales, aref_w) = build_inputs(am, an, ak);
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let areq = GemmPlanRequest {
            output_dtype: GemmOutputDType::F32,
            m: am as u32,
            n: an as u32,
            k: ak as u32,
            persistent: false,
            uses_pdl: false,
            requested_tile_m: 64,
            requested_tile_n: 64,
            requested_tile_k: 64,
            ..base_stage4_req()
        };
        let aspec = Stage4GemmSpec { target_sm: TargetSm::Sm86, req: areq, ..hspec };
        let akern = emit_stage4_gemm_ptx_hooked(aspec, sm86, hooks).unwrap();
        let ares = run_ptx_grid(
            &akern.ptx_text,
            [1, 1],
            akern.threads_per_block,
            akern.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(am as u32)),
                ("p_n", ParamVal::U32(an as u32)),
                ("p_k", ParamVal::U32(ak as u32)),
                ("p_hook_b0", ParamVal::Buf(3)),
            ],
            vec![
                bf16_bytes(&aa),
                awords.iter().flat_map(|w| w.to_le_bytes()).collect(),
                f32_bytes(&vec![999.0; am * an]),
                ascales,
            ],
        );
        let aout = read_f32s(&ares.buffers[2]);
        for r in 0..am {
            for c in 0..an {
                let want: f64 = (0..ak).map(|kk| f64::from(aa[r * ak + kk]) * f64::from(aref_w[c * ak + kk])).sum();
                assert_eq!(aout[r * an + c].to_bits(), (want as f32).to_bits(), "sm86 ({r},{c})");
            }
        }

        // 3. Ampere (`sm_80`) WeightOnlyMxFp8 Bias + GatheredRows pinned to `32x128x32` (`256`
        //    threads, `8` CTAs, `4` stages): warp-striped `GatheredCached` A copy keeps all 8 warps
        //    participating across multi-tile CTA execution (`G = 9 > 8` CTAs, `K = 96 = 3 * tile_k`),
        //    passing `audit_protocol` (`needed-waits`) and matching FP64 reference bit-exactly.
        let sm80 = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();
        let wo_spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm80,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                scale_mode: GemmScaleMode::WeightOnlyMxFp8,
                epilogue: GemmEpilogue::Bias,
                output_dtype: GemmOutputDType::Bf16,
                gather_mode: GemmGatherMode::GatheredRows,
                m: 16,
                n: 128,
                k: 128,
                groups: 8,
                uses_pdl: false,
                requested_tile_m: 32,
                requested_tile_n: 128,
                requested_tile_k: 32,
                requested_stages: 4,
                ..base_stage4_req()
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let wo_plan = plan_grouped_gmm_with_facts(wo_spec, sm80).unwrap().launch_plan.unwrap();
        assert_eq!((wo_plan.tile_m, wo_plan.tile_n, wo_plan.tile_k, wo_plan.stages), (32, 128, 32, 4));
        assert_eq!(wo_plan.active_ctas, 8);
        let wo_kern = emit_grouped_gmm_ptx_with_facts(wo_spec, sm80)
            .expect("sm80 32x128x32 WeightOnlyMxFp8 GatheredRows must pass audit_protocol");
        // Two full 32-row groups (0 and 8) land on CTA 0 (`active_ctas = 8`), so every warp
        // `0..7` (4 rows/warp, including warps 4..7 on rows 16..31) copies distinct live rows
        // on both Tile 0 and Tile 8.
        let woff: [i32; 10] = [0, 32, 33, 34, 35, 36, 37, 38, 39, 71];
        let (wg, wm_src, wm_out, wn, wk) = (9usize, 79usize, 71usize, 128usize, 96usize);
        let wa: Vec<f32> = (0..wm_src * wk)
            .map(|i| {
                let (row, col) = (i / wk, i % wk);
                let digit = match col {
                    0 => row % 9,
                    1 => (row / 9) % 9,
                    _ => (row * 7 + col * 5 + 1) % 9,
                };
                bf16_to_f32(f32_to_bf16((digit as f32 - 4.0) * 0.125))
            })
            .collect();
        let w_e4m3_pal: [f32; 7] = [0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0];
        let mut ww = vec![0u8; wg * wn * wk];
        let mut wsfb = vec![0u8; wg * wn * (wk / 32)];
        let mut wbias = vec![0f32; wg * wn];
        let mut wref = vec![0f32; wg * wn * wk];
        for g in 0..wg {
            for c in 0..wn {
                wbias[g * wn + c] = (((g * 7 + c * 3) % 9) as f32 - 4.0) * 0.25;
                for kb in 0..(wk / 32) {
                    let sb = 126u8 + ((g * 3 + c * 5 + kb) % 3) as u8;
                    wsfb[(g * wn + c) * (wk / 32) + kb] = sb;
                    let sf = f32::from_bits(u32::from(sb) << 23);
                    for j in 0..32 {
                        let kk = kb * 32 + j;
                        let v = w_e4m3_pal[(g * 11 + c * 7 + kk * 3 + 1) % w_e4m3_pal.len()];
                        let enc = f32_to_e4m3fn_satfinite(v);
                        ww[(g * wn + c) * wk + kk] = enc;
                        wref[(g * wn + c) * wk + kk] = bf16_to_f32(f32_to_bf16(e4m3fn_to_f32(enc) * sf));
                    }
                }
            }
        }
        let wgath: Vec<i32> = (0..wm_out).map(|r| ((r * 7 + 3) % wm_src) as i32).collect();
        let wparams = [
            ("p_a", ParamVal::Buf(0)), ("p_w", ParamVal::Buf(1)),
            ("p_offsets", ParamVal::Buf(2)), ("p_sfb", ParamVal::Buf(3)),
            ("p_gather", ParamVal::Buf(4)), ("p_bias", ParamVal::Buf(5)),
            ("p_out", ParamVal::Buf(6)), ("p_groups", ParamVal::U32(wg as u32)),
            ("p_n", ParamVal::U32(wn as u32)), ("p_k", ParamVal::U32(wk as u32)),
            ("p_m_src", ParamVal::U32(wm_src as u32)), ("p_m_out", ParamVal::U32(wm_out as u32)),
        ];
        let wres = run_ptx_grid(
            &wo_kern.ptx_text,
            [wo_plan.active_ctas, 1],
            wo_kern.threads_per_block,
            wo_kern.smem_bytes,
            &wparams,
            vec![
                bf16_bytes(&wa),
                ww,
                woff.iter().flat_map(|v| v.to_le_bytes()).collect(),
                wsfb,
                wgath.iter().flat_map(|v| v.to_le_bytes()).collect(),
                f32_bytes(&wbias),
                vec![0u8; wm_out * wn * 2],
            ],
        );
        let wout = &wres.buffers[6];
        for g in 0..wg {
            let (start, end) = (woff[g] as usize, woff[g + 1] as usize);
            for (rel, &src_i32) in wgath[start..end].iter().enumerate() {
                let (r, src) = (start + rel, src_i32 as usize);
                for c in 0..wn {
                    let acc: f64 = (0..wk)
                        .map(|kk| f64::from(wa[src * wk + kk]) * f64::from(wref[(g * wn + c) * wk + kk]))
                        .sum();
                    let want = f32_to_bf16((acc as f32) + wbias[g * wn + c]);
                    let idx = (r * wn + c) * 2;
                    let got = u16::from_le_bytes([wout[idx], wout[idx + 1]]);
                    assert_eq!(got, want, "sm80 wo mxfp8 g={g} r={r} c={c}");
                }
            }
        }
    }

    #[test]
    fn fused_2slice_residual_nvfp4_sm100_k64_and_sm103_k96_end_to_end() {
        use crate::codegen::abi::FormalParamRole;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid,
            run_ptx_grid_3d, swizzled_tma2d_param,
        };
        use crate::codegen::reduction::ReductionIoDType;
        use crate::codegen::rows::plan::{BlockQuantFormat, BlockQuantizeSpec};
        use crate::codegen::rows::quantize::{
            BlockQuantizeOptions, emit_block_quantize_ptx_with_options,
        };
        use crate::codegen::tma::{BufferContract, BufferDType};

        let e2m1 = |nibble: u8| -> f64 {
            let lut = [0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let mag = lut[(nibble & 7) as usize];
            if (nibble & 8) != 0 { -mag } else { mag }
        };
        let e4m3 = |byte: u8| -> f64 {
            let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
            let exp = ((byte >> 3) & 0x0F) as i32;
            let mant = (byte & 0x07) as f64;
            if exp == 0 {
                sign * (mant / 8.0) * 2.0f64.powi(-6)
            } else {
                sign * (1.0 + mant / 8.0) * 2.0f64.powi(exp - 7)
            }
        };
        let decode_plane_untiled = |codes: &[u8], scales: &[u8], plane: usize, rows: usize, k: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows * k];
            let k_blks = k / 16;
            for r in 0..rows {
                let pr = plane * rows + r;
                for blk in 0..k_blks {
                    let s = e4m3(scales[pr * k_blks + blk]);
                    for p in 0..8 {
                        let byte = codes[pr * (k / 2) + blk * 8 + p];
                        out[r * k + blk * 16 + 2 * p] = e2m1(byte & 0x0F) * s;
                        out[r * k + blk * 16 + 2 * p + 1] = e2m1(byte >> 4) * s;
                    }
                }
            }
            out
        };
        let quantize_2slice = |sm: TargetSm, vals: &[f32], rows: usize, k: usize, tiled: bool| -> (Vec<u8>, Vec<u8>) {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let bq_spec = BlockQuantizeSpec {
                target_sm: sm, io_dtype: ReductionIoDType::Bf16, format: BlockQuantFormat::NvFp4,
                transpose: false, tiled_scales: tiled, dual_orientation: false,
                tiled_scales_col: false, batched: false, has_live: false, rounded_to: None,
                dynamic_tensor_scale: false, fused_gated_swiglu: false, keep_activation: false,
                accurate: false, uses_pdl: false, threads_per_block: 128,
            };
            let kq = emit_block_quantize_ptx_with_options(
                bq_spec,
                BlockQuantizeOptions { slices: &[0, 1], slice_planes: true, ..Default::default() },
                facts,
            )
            .unwrap();
            let sc_len = if tiled {
                2 * (rows / 128) * (k / 64) * 512
            } else {
                2 * rows * (k / 16)
            };
            let res = run_ptx_grid(
                &kq.ptx_text,
                [rows as u32, (k as u32).div_ceil(kq.threads_per_block)],
                kq.threads_per_block,
                kq.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_codes", ParamVal::Buf(1)),
                    ("p_scales", ParamVal::Buf(2)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(k as u32)),
                    ("p_tensor_scale", ParamVal::F32(1.0)),
                ],
                vec![bf16_bytes(vals), vec![0u8; 2 * rows * (k / 2)], vec![0u8; sc_len]],
            );
            (res.buffers[1].clone(), res.buffers[2].clone())
        };

        // Cover: (1) Sm100a 1-CTA K=64 untiled, (2) Sm100a 2-CTA K=64 tiled,
        // (3) Sm103a 1-CTA K=96 triple + K=64 tail (K=1024, >=3 stages) tiled,
        // (4) Sm103a 2-CTA pure K=96 triple (256x128x768, 3 stages) tiled,
        // (5) Sm103a 4-CTA multicast-A (256x512x1024, persistent, 2 stages -> K=64 overlap),
        // (6) Sm103a 4-CTA nonpersistent odd N-tile count (256x768x768 -> grid.x = 8 = 2 clusters).
        for (label, sm, m, n, k, tile_m, tile_n, tiled, want_cluster, persistent, want_k96) in [
            ("sm100_1cta_k64_untiled", TargetSm::Sm100a, 128usize, 128usize, 256usize, 128u32, 128u32, false, 1u32, true, false),
            ("sm100_2cta_k64_tiled", TargetSm::Sm100a, 256, 128, 256, 256, 128, true, 2, true, false),
            ("sm103_1cta_k96_plus_tail", TargetSm::Sm103a, 128, 128, 1024, 128, 128, true, 1, true, true),
            ("sm103_2cta_k96_pure", TargetSm::Sm103a, 256, 128, 768, 256, 128, true, 2, true, true),
            ("sm103_4cta_2stage_k64", TargetSm::Sm103a, 256, 512, 1024, 256, 256, true, 4, true, false),
            ("sm103_4cta_nonpersist_odd_n", TargetSm::Sm103a, 256, 768, 768, 256, 256, true, 4, false, false),
        ] {
            let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            let a_vals: Vec<f32> = (0..m * k)
                .map(|i| {
                    let r = i / k;
                    let kk = i % k;
                    let v = ((((r * 13 + kk * 7 + 3) % 41) as f32) - 20.0) * 0.087;
                    bf16_to_f32(f32_to_bf16(v))
                })
                .collect();
            let b_vals: Vec<f32> = (0..n * k)
                .map(|i| {
                    let c = i / k;
                    let kk = i % k;
                    let v = ((((c * 17 + kk * 11 + 5) % 37) as f32) - 18.0) * 0.091;
                    bf16_to_f32(f32_to_bf16(v))
                })
                .collect();

            let (a_codes, a_scales) = quantize_2slice(sm, &a_vals, m, k, tiled);
            let (b_codes, b_scales) = quantize_2slice(sm, &b_vals, n, k, tiled);
            // Also obtain untiled scales for the independent mathematical 3-term reference.
            let (_, a_sc_lin) = if tiled { quantize_2slice(sm, &a_vals, m, k, false) } else { (Vec::new(), a_scales.clone()) };
            let (_, b_sc_lin) = if tiled { quantize_2slice(sm, &b_vals, n, k, false) } else { (Vec::new(), b_scales.clone()) };

            let make_res2_spec = |sm: TargetSm, (m, n, k): (u32, u32, u32), (tm, tn, tk): (u32, u32, u32), out: GemmOutputDType, tiled: bool| {
                Stage4GemmSpec {
                    target_sm: sm,
                    req: GemmPlanRequest {
                        dtype: MmaDType::NvFp4, output_dtype: out, epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::BlockScaledNvFp4, m, n, k, persistent: true,
                        uses_pdl: false, requested_tile_m: tm, requested_tile_n: tn,
                        requested_tile_k: tk, requested_splits: 1, ..base_stage4_req()
                    },
                    b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: tiled, round_pre_act: false,
                }
            };
            let mut spec = make_res2_spec(sm, (m as u32, n as u32, k as u32), (tile_m, tile_n, 256), GemmOutputDType::F32, tiled);
            spec.req.persistent = persistent;
            let (lp, kern) = if want_cluster == 4 {
                super::persistent::emit_stage4_gemm_residual2_with_cluster_for_test(spec, facts, 4)
                    .unwrap()
            } else {
                let planned = plan_stage4_gemm_residual2(spec, facts, Hooks::default()).unwrap();
                let lp = planned.launch_plan.unwrap();
                let kern = emit_stage4_gemm_residual2_with_facts(spec, facts, Hooks::default()).unwrap();
                (lp, kern)
            };
            assert_eq!((lp.tile_m, lp.tile_n, lp.tile_k, lp.cluster_ctas, lp.persistent), (tile_m, tile_n, 256, want_cluster, persistent), "{label}");
            if want_cluster == 4 {
                assert_eq!(lp.stages, 2, "{label}: 4-CTA 256x256x256 2-slice must plan 2 stages");
            }
            if want_k96 {
                assert!(lp.stages >= 3, "{label}: K96 fixture must plan >= 3 stages, got {}", lp.stages);
            }
            assert!(lp.tmem_columns <= facts.max_tmem_columns, "{label}: tmem {}", lp.tmem_columns);
            assert!(lp.smem_bytes <= facts.max_smem_bytes, "{label}: smem {}", lp.smem_bytes);
            assert_eq!(
                super::ring::k96_triples(sm, spec.req, lp, false),
                want_k96,
                "{label}: k96_triples mismatch (stages={})",
                lp.stages,
            );
            let k96_mmas = kern.ptx_text.matches(".kind::mxf4nvf4.block_scale.block16 ").count();
            let k64_mmas = kern.ptx_text.matches(".kind::mxf4nvf4.block_scale.scale_vec::4X ").count();
            if want_k96 {
                assert_eq!(k96_mmas, 24, "{label}: K96 triple loop must emit 24 block16 MMAs, got {k96_mmas}");
                assert_eq!(k64_mmas, 12, "{label}: K96 kernel must retain 12 K64 tail MMAs, got {k64_mmas}");
            } else {
                assert_eq!(k96_mmas, 0, "{label}: K64-only fixture must not emit K96 block16 MMAs, got {k96_mmas}");
                assert_eq!(k64_mmas, 12, "{label}: K64 loop must emit 12 scale_vec::4X MMAs, got {k64_mmas}");
            }

            let sf_contract = |rows: usize| {
                if tiled {
                    BufferContract {
                        dtype: BufferDType::F8E4M3Fn,
                        rank: 4,
                        dims: [(2 * rows / 128) as u64, (k / 64) as u64, 32, 16, 1],
                    }
                } else {
                    BufferContract {
                        dtype: BufferDType::F8E4M3Fn,
                        rank: 2,
                        dims: [(2 * rows) as u64, (k / 16) as u64, 1, 1, 1],
                    }
                }
            };
            let args = [
                BufferContract { dtype: BufferDType::U8, rank: 2, dims: [(2 * m) as u64, (k / 2) as u64, 1, 1, 1] },
                BufferContract { dtype: BufferDType::U8, rank: 2, dims: [(2 * n) as u64, (k / 2) as u64, 1, 1, 1] },
                sf_contract(m),
                sf_contract(n),
            ];
            let ret = [BufferContract { dtype: BufferDType::F32, rank: 2, dims: [m as u64, n as u64, 1, 1, 1] }];
            let grid = kern.formal_abi.eval_launch(sm, &args, &ret, &[], None).unwrap().grid();
            if want_cluster == 4 && !persistent {
                assert_eq!(grid, [8, 1, 1], "{label}: odd 3-tile N must round up to 2 full 4-CTA clusters");
            }
            let buffers = vec![a_codes.clone(), b_codes.clone(), a_scales, b_scales, vec![0u8; m * n * 4]];
            let mut params: Vec<(&str, ParamVal)> = Vec::with_capacity(kern.formal_abi.param_roles.len());
            for (pidx, (p, role)) in kern.module.kernels[0].params.iter().zip(&kern.formal_abi.param_roles).enumerate() {
                let name = p.name.as_str();
                let val = match *role {
                    FormalParamRole::TmaInput(0) => swizzled_tma2d_param(&kern.formal_abi, pidx, 0, ((2 * m) as u32, (k / 2) as u32), 1),
                    FormalParamRole::TmaInput(1) => swizzled_tma2d_param(&kern.formal_abi, pidx, 1, ((2 * n) as u32, (k / 2) as u32), 1),
                    FormalParamRole::TmaOutput(0) => swizzled_tma2d_param(&kern.formal_abi, pidx, 4, (m as u32, n as u32), 4),
                    FormalParamRole::DeviceArg(i) => ParamVal::Buf(usize::from(i)),
                    FormalParamRole::DeviceRet(0) => ParamVal::Buf(4),
                    FormalParamRole::ScalarU32 if name == "p_m" => ParamVal::U32(m as u32),
                    FormalParamRole::ScalarU32 if name == "p_n" => ParamVal::U32(n as u32),
                    FormalParamRole::ScalarU32 if name == "p_k" => ParamVal::U32(k as u32),
                    other => panic!("{label}: unexpected role {other:?} ({name})"),
                };
                params.push((name, val));
            }
            let res = run_ptx_grid_3d(&kern.ptx_text, grid, kern.threads_per_block, kern.smem_bytes, &params, buffers);
            let got = read_f32s(&res.buffers[4]);

            // Verify exact 3-term mathematical equivalence `A0@B0 + A0@B1 + A1@B0` AND Check-1 accuracy vs FP64.
            let a0 = decode_plane_untiled(&a_codes, &a_sc_lin, 0, m, k);
            let a1 = decode_plane_untiled(&a_codes, &a_sc_lin, 1, m, k);
            let b0 = decode_plane_untiled(&b_codes, &b_sc_lin, 0, n, k);
            let b1 = decode_plane_untiled(&b_codes, &b_sc_lin, 1, n, k);
            let mut sq_3term = 0.0f64;
            let mut sq_res2 = 0.0f64;
            let mut sq_1sl = 0.0f64;
            let mut sq_fp64 = 0.0f64;
            for r in (0..m).step_by(17) {
                for c in (0..n).step_by(19) {
                    let mut ref_fp64 = 0.0f64;
                    let mut ref_1sl = 0.0f64;
                    let mut ref_3term = 0.0f64;
                    for kk in 0..k {
                        let av = f64::from(a_vals[r * k + kk]);
                        let bv = f64::from(b_vals[c * k + kk]);
                        let a0v = a0[r * k + kk];
                        let a1v = a1[r * k + kk];
                        let b0v = b0[c * k + kk];
                        let b1v = b1[c * k + kk];
                        ref_fp64 += av * bv;
                        ref_1sl += a0v * b0v;
                        ref_3term += a0v * b0v + a0v * b1v + a1v * b0v;
                    }
                    let gv = f64::from(got[r * n + c]);
                    sq_3term += (gv - ref_3term).powi(2);
                    sq_res2 += (gv - ref_fp64).powi(2);
                    sq_1sl += (ref_1sl - ref_fp64).powi(2);
                    sq_fp64 += ref_fp64.powi(2);
                }
            }
            let rel_3term = (sq_3term / sq_fp64.max(1e-30)).sqrt();
            let rel_res2 = (sq_res2 / sq_fp64.max(1e-30)).sqrt();
            let rel_1sl = (sq_1sl / sq_fp64.max(1e-30)).sqrt();
            assert!(
                rel_3term < 1e-4,
                "{label}: fused 2-slice diverged from exact 3-term reference: rel_3term={rel_3term:.3e}",
            );
            assert!(
                rel_res2 < rel_1sl * 0.25,
                "{label}: 2-slice accuracy did not beat 1-slice by 4x: rel_res2={rel_res2:.5} rel_1sl={rel_1sl:.5}",
            );
        }

        // CM02 pricing witness on B300 (4096^3): fused 2-slice must beat 3x standalone single-slice.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let big_spec = Stage4GemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                dtype: MmaDType::NvFp4, output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain, scale_mode: GemmScaleMode::BlockScaledNvFp4,
                m: 4096, n: 4096, k: 4096, persistent: true, uses_pdl: false, requested_splits: 1,
                ..base_stage4_req()
            },
            b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: true, round_pre_act: false,
        };
        let p_res2 = plan_stage4_gemm_residual2(big_spec, b300, Hooks::default()).unwrap().launch_plan.unwrap();
        let t_res2 = crate::codegen::cost::gemm_residual2_seconds(&big_spec.req, &p_res2, &b300, Hooks::default(), false)
            .unwrap()
            .unwrap();
        let p_1sl = plan_stage4_gemm_with_facts(big_spec, b300).unwrap().launch_plan.unwrap();
        let t_1sl = crate::codegen::cost::gemm_product_seconds_for(&big_spec.req, &p_1sl, &b300, false, Hooks::default(), false, false)
            .unwrap()
            .unwrap();
        assert!(
            t_res2 < 3.0 * t_1sl && t_res2 > t_1sl,
            "B300 4096^3 CM02 2-slice must sit between 1x and 3x single-slice: res2={t_res2:.6e} 1sl={t_1sl:.6e}",
        );
    }

    #[test]
    fn blackwell_block_scaled_was_a_gmm_matches_fp64() {
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index as HookIdx};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_to_f32, e4m3fn_to_f32, f32_to_bf16, f32_to_e4m3fn_satfinite, read_bf16s,
            run_ptx_grid,
        };

        let b300_full = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let make_tma_w = |kern: &GeneratedKernel, batches: usize, rows: usize, cols: usize| {
            let w_exp = kern.formal_abi.tma_expectations.iter().find(|e| e.param_index == 1).unwrap();
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma3d {
                    buf: 1,
                    batches: batches as u32,
                    rows: rows as u32,
                    cols: cols as u32,
                    box_rows: w_exp.box_dim[1],
                    box_cols: w_exp.box_dim[0],
                    elem_bytes: 1,
                }),
                w_exp.swizzle,
            )
        };
        let grid_x_of = |kern: &GeneratedKernel| match kern.formal_abi.grid_rules[0] {
            crate::codegen::abi::GridDimRule::Fixed(c) => c,
            _ => 1,
        };

        // 1. CM02 ranking: 128-group native NVFP4 decode shapes select 3D-TMA 224-thread W-as-A
        //    skinny tiles (`tile_m < 128`) and deep rings on single-wave `M=8` batches.
        let bs_bare = GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::NvFp4,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::BlockScaledNvFp4,
                gather_mode: GemmGatherMode::GatheredRows,
                m: 512,
                n: 2304,
                k: 2304,
                groups: 128,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accumulate: false,
                accurate: false,
                tiled_scales: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 1,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let bare_plan = plan_grouped_gmm_with_facts(bs_bare, b300_full)
            .unwrap()
            .launch_plan
            .unwrap();
        assert!(
            plan::is_block_scaled_tcgen05_was_a(bs_bare.req, bare_plan)
                && bare_plan.b_uses_tma
                && bare_plan.threads_per_block == 224,
            "128-group M=512 native NVFP4 must select 3D-TMA W-as-A skinny tile, got {bare_plan:?}",
        );
        let c1_spec = GroupedGemmSpec { req: GemmPlanRequest { m: 8, ..bs_bare.req }, ..bs_bare };
        let c1_plan = plan_grouped_gmm_with_facts(c1_spec, b300_full)
            .unwrap()
            .launch_plan
            .unwrap();
        assert!(
            plan::is_block_scaled_tcgen05_was_a(c1_spec.req, c1_plan)
                && c1_plan.b_uses_tma
                && c1_plan.tile_k == 256
                && c1_plan.stages >= 8,
            "Single-wave M=8 native NVFP4 W-as-A must claim deep TMA ring stages, got {c1_plan:?}",
        );
        let k1152_spec = GroupedGemmSpec {
            req: GemmPlanRequest { m: 4096, k: 1152, ..bs_bare.req },
            ..bs_bare
        };
        let k1152_plan = plan_grouped_gmm_with_facts(k1152_spec, b300_full)
            .unwrap()
            .launch_plan
            .unwrap();
        assert!(
            plan::is_block_scaled_tcgen05_was_a(k1152_spec.req, k1152_plan)
                && k1152_plan.b_uses_tma
                && k1152_plan.tile_k == 128,
            "128-group M=4096 K=1152 native NVFP4 must select zero-padding 3D-TMA W-as-A tile_k=128, got {k1152_plan:?}",
        );

        // 2. NVFP4 gathered W-as-A PTX witness: empty middle group, unrouted tail rows,
        //    non-multiple-of-256 K=1152 tail, bank offset `first`, 128x4 tiled scales, and
        //    `(acc * row_scale[row]) * expert_scale[group]` epilogue hook.
        let scale_hook = {
            let mut b = Builder::new(1);
            let acc = b.lane(0).unwrap();
            let r_side = b.declare(HookDtype::F32, HookIdx::ROW).unwrap();
            let g_side = b
                .declare(HookDtype::F32, HookIdx { group: true, row: Axis::Broadcast, col: Axis::Broadcast })
                .unwrap();
            let rs = b.read(r_side).unwrap();
            let gs = b.read(g_side).unwrap();
            let s = b.binary(Binary::Mul, rs, gs).unwrap();
            let out = b.binary(Binary::Mul, acc, s).unwrap();
            b.output(out, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let e2m1_lut: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let sf_pool: [u8; 5] = [0.25f32, 0.5, 1.0, 1.5, 2.0].map(f32_to_e4m3fn_satfinite);
        let ue8m0 = |b: u8| 2.0f64.powi(b as i32 - 127);

        for &(tile_m, tile_k, k_val, gathered, first_off, tiled_sf) in &[
            (16u32, 128u32, 384usize, true, 0u32, false),
            (32u32, 256u32, 768usize, false, 2u32, false),
            (16u32, 256u32, 1152usize, true, 0u32, false),
            (16u32, 256u32, 512usize, false, 0u32, true),
        ] {
            let (groups, bank_groups, m_src, m_out, n_val) =
                (3usize, 3usize + first_off as usize, 10usize, 14usize, 128usize);
            let offsets: [u32; 4] = [0, 5, 5, 12];
            let a_rows = if gathered { m_src } else { m_out };
            let gather: Vec<i32> = (0..m_out).map(|i| ((i * 3 + 1) % m_src) as i32).collect();
            let k_blks = k_val / 16;
            let mut a_codes = vec![0u8; a_rows * (k_val / 2)];
            let mut a_sf = vec![0u8; a_rows * k_blks];
            for r in 0..a_rows {
                for kb in 0..k_blks {
                    a_sf[r * k_blks + kb] = sf_pool[(r * 3 + kb * 2 + 1) % sf_pool.len()];
                }
                for kk in 0..k_val {
                    let nib = ((r * 7 + kk * 5 + 1) & 15) as u8;
                    a_codes[r * (k_val / 2) + (kk >> 1)] |= nib << ((kk & 1) * 4);
                }
            }
            let mut w_codes = vec![0u8; bank_groups * n_val * (k_val / 2)];
            let mut w_sf = vec![0u8; bank_groups * n_val * k_blks];
            for g in 0..bank_groups {
                for r in 0..n_val {
                    for kb in 0..k_blks {
                        w_sf[(g * n_val + r) * k_blks + kb] =
                            sf_pool[(g * 2 + r * 3 + kb * 4 + 1) % sf_pool.len()];
                    }
                    for kk in 0..k_val {
                        let nib = ((g * 11 + r * 3 + kk * 7 + 2) & 15) as u8;
                        w_codes[(g * n_val + r) * (k_val / 2) + (kk >> 1)] |= nib << ((kk & 1) * 4);
                    }
                }
            }
            let tile_scales_2d = |flat: &[u8], rows: usize| -> Vec<u8> {
                let rt = rows.div_ceil(128);
                let kt = k_blks.div_ceil(4);
                let mut out = vec![0x38u8; rt * kt * 512];
                for r in 0..rows {
                    for kb in 0..k_blks {
                        let t = (r / 128) * kt + (kb / 4);
                        let off = t * 512 + (r % 32) * 16 + ((r / 32) % 4) * 4 + (kb % 4);
                        out[off] = flat[r * k_blks + kb];
                    }
                }
                out
            };
            let a_sf_in = if tiled_sf { tile_scales_2d(&a_sf, a_rows) } else { a_sf.clone() };
            let w_sf_in = if tiled_sf {
                let mut out = Vec::new();
                for g in 0..bank_groups {
                    out.extend_from_slice(&tile_scales_2d(
                        &w_sf[g * n_val * k_blks..(g + 1) * n_val * k_blks],
                        n_val,
                    ));
                }
                out
            } else {
                w_sf.clone()
            };
            let row_scales: Vec<f32> = (0..m_out).map(|i| 0.25 + (i % 5) as f32 * 0.125).collect();
            let exp_scales: Vec<f32> = vec![0.5, 1.0, 0.75];
            let mut sm103_2 = b300_full;
            sm103_2.multiprocessors = 2;
            let wasa_spec = GroupedGemmSpec {
                req: GemmPlanRequest {
                    gather_mode: if gathered { GemmGatherMode::GatheredRows } else { GemmGatherMode::None },
                    m: m_out as u32, n: n_val as u32, k: k_val as u32, groups: groups as u32,
                    requested_tile_m: tile_m, requested_tile_n: 128, requested_tile_k: tile_k,
                    requested_stages: 2, ..bs_bare.req
                },
                input_tiled_scales: tiled_sf,
                ..bs_bare
            };
            let call = GroupedCall {
                hooks: Hooks { epilogue: Some(&scale_hook), ..Hooks::default() },
                first: first_off > 0,
                scatter: false,
                shared_matrix: false,
            };
            let kern = emit_grouped_gmm_ptx_called(wasa_spec, sm103_2, call).unwrap();
            let mut param_list: Vec<(&str, ParamVal)> = vec![
                ("p_a", ParamVal::Buf(0)),
                ("tmap_w", make_tma_w(&kern, bank_groups, n_val, k_val / 2)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_sfa", ParamVal::Buf(3)),
                ("p_sfb", ParamVal::Buf(4)),
            ];
            let mut bufs: Vec<Vec<u8>> = vec![
                a_codes.clone(),
                w_codes.clone(),
                offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                a_sf_in,
                w_sf_in,
            ];
            if gathered {
                param_list.push(("p_gather", ParamVal::Buf(bufs.len())));
                bufs.push(gather.iter().flat_map(|v| v.to_le_bytes()).collect());
            }
            let out_idx = bufs.len();
            param_list.push(("p_out", ParamVal::Buf(out_idx)));
            bufs.push(vec![0xABu8; m_out * n_val * 2]);
            param_list.extend([
                ("p_groups", ParamVal::U32(groups as u32)),
                ("p_n", ParamVal::U32(n_val as u32)),
                ("p_k", ParamVal::U32(k_val as u32)),
                ("p_m_src", ParamVal::U32(a_rows as u32)),
                ("p_m_out", ParamVal::U32(m_out as u32)),
            ]);
            param_list.push(("p_hook_s0", ParamVal::Buf(bufs.len())));
            bufs.push(row_scales.iter().flat_map(|v| v.to_le_bytes()).collect());
            param_list.push(("p_hook_s1", ParamVal::Buf(bufs.len())));
            bufs.push(exp_scales.iter().flat_map(|v| v.to_le_bytes()).collect());
            if first_off > 0 {
                param_list.push(("p_first", ParamVal::Buf(bufs.len())));
                bufs.push(first_off.to_le_bytes().to_vec());
                param_list.push(("p_bank", ParamVal::U32(bank_groups as u32)));
            }
            let res = run_ptx_grid(
                &kern.ptx_text,
                [grid_x_of(&kern), 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &param_list,
                bufs,
            );
            let got = read_bf16s(&res.buffers[out_idx]);
            for r in 0..m_out {
                let grp = if r < 5 { Some(0usize) } else if r < 12 { Some(2usize) } else { None };
                for c in 0..n_val {
                    let want = if let Some(g) = grp {
                        let bg = g + first_off as usize;
                        let sr = if gathered { gather[r] as usize } else { r };
                        let mut acc = 0.0f64;
                        for kk in 0..k_val {
                            let an = (a_codes[sr * (k_val / 2) + (kk >> 1)] >> ((kk & 1) * 4)) & 15;
                            let asf = e4m3fn_to_f32(a_sf[sr * k_blks + kk / 16]) as f64;
                            let wn = (w_codes[(bg * n_val + c) * (k_val / 2) + (kk >> 1)] >> ((kk & 1) * 4)) & 15;
                            let wsf = e4m3fn_to_f32(w_sf[(bg * n_val + c) * k_blks + kk / 16]) as f64;
                            acc += e2m1_lut[an as usize] * asf * e2m1_lut[wn as usize] * wsf;
                        }
                        bf16_to_f32(f32_to_bf16((acc as f32) * (row_scales[r] * exp_scales[g]))) as f64
                    } else {
                        0.0
                    };
                    let gv = got[r * n_val + c] as f64;
                    assert!(
                        (gv - want).abs() <= 2e-2 * want.abs().max(1.0),
                        "W-as-A NVFP4 {tile_m}x128x{tile_k} gath={gathered} first={first_off} tiled={tiled_sf} ({r},{c}): got {gv} want {want}",
                    );
                }
            }
        }

        // 3. MXFP4 (`scale_vec::2X`) & MXFP8 (`scale_vec::1X`) W-as-A behavioral PTX witnesses.
        let e8m0_vals: [u8; 5] = [125, 126, 127, 128, 129];
        let e4m3_vals: [u8; 7] = [0x38, 0x3C, 0x34, 0x40, 0xB8, 0xBC, 0x30];
        let mut sm103_1 = b300_full;
        sm103_1.multiprocessors = 1;
        for &(is_mxf4, m_out, split_r, k_val, tile_m) in &[
            (true, 8usize, 3usize, 256usize, 16u32),
            (false, 10usize, 4usize, 384usize, 32u32),
        ] {
            let (groups, n_val) = (2usize, 128usize);
            let offsets: [u32; 3] = [0, split_r as u32, m_out as u32];
            let k_bytes = if is_mxf4 { k_val / 2 } else { k_val };
            let k_blks = k_val / 32;
            let mut a_codes = vec![0u8; m_out * k_bytes];
            let mut a_sf = vec![0u8; m_out * k_blks];
            for r in 0..m_out {
                for kb in 0..k_blks {
                    a_sf[r * k_blks + kb] = e8m0_vals[(r * 2 + kb * 3 + 1) % e8m0_vals.len()];
                }
                for kk in 0..k_val {
                    if is_mxf4 {
                        let nib = ((r * 5 + kk * 3 + 2) & 15) as u8;
                        a_codes[r * k_bytes + (kk >> 1)] |= nib << ((kk & 1) * 4);
                    } else {
                        a_codes[r * k_bytes + kk] = e4m3_vals[(r * 3 + kk * 5 + 1) % e4m3_vals.len()];
                    }
                }
            }
            let mut w_codes = vec![0u8; groups * n_val * k_bytes];
            let mut w_sf = vec![0u8; groups * n_val * k_blks];
            for g in 0..groups {
                for r in 0..n_val {
                    for kb in 0..k_blks {
                        w_sf[(g * n_val + r) * k_blks + kb] =
                            e8m0_vals[(g * 3 + r * 2 + kb * 4 + 1) % e8m0_vals.len()];
                    }
                    for kk in 0..k_val {
                        if is_mxf4 {
                            let nib = ((g * 7 + r * 5 + kk * 3 + 1) & 15) as u8;
                            w_codes[(g * n_val + r) * k_bytes + (kk >> 1)] |= nib << ((kk & 1) * 4);
                        } else {
                            w_codes[(g * n_val + r) * k_bytes + kk] =
                                e4m3_vals[(g * 2 + r * 3 + kk * 5 + 1) % e4m3_vals.len()];
                        }
                    }
                }
            }
            let spec = GroupedGemmSpec {
                req: GemmPlanRequest {
                    dtype: if is_mxf4 { MmaDType::MxFp4 } else { MmaDType::F8E4M3 },
                    scale_mode: if is_mxf4 { GemmScaleMode::BlockScaledNvFp4 } else { GemmScaleMode::BlockScaledMxFp8 },
                    gather_mode: GemmGatherMode::None,
                    m: m_out as u32, n: n_val as u32, k: k_val as u32, groups: groups as u32,
                    requested_tile_m: tile_m, requested_tile_n: 128, requested_tile_k: 128,
                    requested_stages: 2, ..bs_bare.req
                },
                ..bs_bare
            };
            let kern = emit_grouped_gmm_ptx_with_facts(spec, sm103_1).unwrap();
            if is_mxf4 {
                assert!(kern.ptx_text.contains("kind::mxf4.block_scale.scale_vec::2X"));
            }
            let res = run_ptx_grid(
                &kern.ptx_text,
                [grid_x_of(&kern), 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_a", ParamVal::Buf(0)),
                    ("tmap_w", make_tma_w(&kern, groups, n_val, k_bytes)),
                    ("p_offsets", ParamVal::Buf(2)),
                    ("p_sfa", ParamVal::Buf(3)),
                    ("p_sfb", ParamVal::Buf(4)),
                    ("p_out", ParamVal::Buf(5)),
                    ("p_groups", ParamVal::U32(groups as u32)),
                    ("p_n", ParamVal::U32(n_val as u32)),
                    ("p_k", ParamVal::U32(k_val as u32)),
                    ("p_m_src", ParamVal::U32(m_out as u32)),
                    ("p_m_out", ParamVal::U32(m_out as u32)),
                ],
                vec![
                    a_codes.clone(),
                    w_codes.clone(),
                    offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    a_sf.clone(),
                    w_sf.clone(),
                    vec![0u8; m_out * n_val * 2],
                ],
            );
            let got = read_bf16s(&res.buffers[5]);
            for r in 0..m_out {
                let g = usize::from(r >= split_r);
                for c in 0..n_val {
                    let mut acc = 0.0f64;
                    for kk in 0..k_val {
                        let asf = ue8m0(a_sf[r * k_blks + kk / 32]);
                        let wsf = ue8m0(w_sf[(g * n_val + c) * k_blks + kk / 32]);
                        let (av, wv) = if is_mxf4 {
                            let an = (a_codes[r * k_bytes + (kk >> 1)] >> ((kk & 1) * 4)) & 15;
                            let wn = (w_codes[(g * n_val + c) * k_bytes + (kk >> 1)] >> ((kk & 1) * 4)) & 15;
                            (e2m1_lut[an as usize], e2m1_lut[wn as usize])
                        } else {
                            (
                                e4m3fn_to_f32(a_codes[r * k_bytes + kk]) as f64,
                                e4m3fn_to_f32(w_codes[(g * n_val + c) * k_bytes + kk]) as f64,
                            )
                        };
                        acc += av * asf * wv * wsf;
                    }
                    let want = bf16_to_f32(f32_to_bf16(acc as f32)) as f64;
                    let gv = got[r * n_val + c] as f64;
                    assert!(
                        (gv - want).abs() <= 2e-2 * want.abs().max(1.0),
                        "W-as-A is_mxf4={is_mxf4} ({r},{c}): got {gv} want {want}",
                    );
                }
            }
        }

        // 4. Plain `b_parts = 2` (`w0, w1` + `sfw0, sfw1` -> `[M, 2I]`) on BOTH Blackwell W-as-A
        //    and standard 128-row `tcgen05` (`NVFP4` & `MXFP8`, flat & rank-4/5 tiled scales,
        //    `gathered_rows`, `first`, and 4-side `[M]`/`[G]`/`[G]`/`[2I]` epilogue hook).
        let split_half_hook = {
            let mut b = Builder::new(1);
            let acc = b.lane(0).unwrap();
            let s_row = b.side(HookDtype::F32, HookIdx::ROW).unwrap();
            let s_ts0 = b.side(HookDtype::F32, HookIdx { group: true, row: Axis::Broadcast, col: Axis::Broadcast }).unwrap();
            let s_ts1 = b.side(HookDtype::F32, HookIdx { group: true, row: Axis::Broadcast, col: Axis::Broadcast }).unwrap();
            let s_sel = b.side(HookDtype::F32, HookIdx { group: false, row: Axis::Broadcast, col: Axis::EACH }).unwrap();
            let diff = b.binary(Binary::Sub, s_ts1, s_ts0).unwrap();
            let step = b.binary(Binary::Mul, s_sel, diff).unwrap();
            let g_ts = b.binary(Binary::Add, s_ts0, step).unwrap();
            let sc = b.binary(Binary::Mul, s_row, g_ts).unwrap();
            let out = b.binary(Binary::Mul, acc, sc).unwrap();
            b.output(out, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        for &(is_mxfp8, tile_m, tile_k, tiled_sf) in &[
            (false, 16u32, 128u32, true),
            (false, 128u32, 128u32, false),
            (true, 128u32, 128u32, true),
        ] {
            let (groups, first_off, m_src, m_out, half_n, k_val) =
                (3usize, 1u32, 10usize, 14usize, 128usize, 256usize);
            let bank_groups = groups + first_off as usize;
            let full_n = half_n * 2;
            let offsets: [u32; 4] = [0, 5, 5, 12];
            let gather: Vec<i32> = (0..m_out).map(|i| ((i * 3 + 1) % m_src) as i32).collect();
            let (k_bytes, k_blks, unit_sf) = if is_mxfp8 { (k_val, k_val / 32, 127u8) } else { (k_val / 2, k_val / 16, 0x38u8) };
            let make_codes = |rows: usize, salt: usize| -> Vec<u8> {
                let mut v = vec![0u8; rows * k_bytes];
                for r in 0..rows {
                    for kk in 0..k_val {
                        if is_mxfp8 {
                            v[r * k_bytes + kk] = e4m3_vals[(r * 5 + kk * 3 + salt) % e4m3_vals.len()];
                        } else {
                            let nib = ((r * 7 + kk * 5 + salt) & 15) as u8;
                            v[r * k_bytes + (kk >> 1)] |= nib << ((kk & 1) * 4);
                        }
                    }
                }
                v
            };
            let make_sf = |rows: usize, salt: usize| -> Vec<u8> {
                let pool: &[u8] = if is_mxfp8 { &e8m0_vals } else { &sf_pool };
                (0..rows * k_blks).map(|i| pool[(i * 3 + salt) % pool.len()]).collect()
            };
            let tile_sf = |flat: &[u8], banks: usize, rows: usize| -> Vec<u8> {
                if !tiled_sf {
                    return flat.to_vec();
                }
                let (rt, kt) = (rows.div_ceil(128), k_blks.div_ceil(4));
                let mut out = vec![unit_sf; banks * rt * kt * 512];
                for b in 0..banks {
                    for r in 0..rows {
                        for kb in 0..k_blks {
                            let off = (b * rt * kt + (r / 128) * kt + kb / 4) * 512
                                + (r % 32) * 16 + ((r / 32) % 4) * 4 + (kb % 4);
                            out[off] = flat[(b * rows + r) * k_blks + kb];
                        }
                    }
                }
                out
            };
            let (a_c, w0_c, w1_c) = (make_codes(m_src, 1), make_codes(bank_groups * half_n, 3), make_codes(bank_groups * half_n, 7));
            let (a_s, w0_s, w1_s) = (make_sf(m_src, 1), make_sf(bank_groups * half_n, 2), make_sf(bank_groups * half_n, 5));
            let row_sc: Vec<f32> = (0..m_out).map(|i| 0.5 + (i % 4) as f32 * 0.25).collect();
            let (ts0, ts1) = (vec![0.5f32, 1.0, 0.75], vec![1.25f32, 0.5, 1.5]);
            let col_sel: Vec<f32> = (0..full_n).map(|c| if c < half_n { 0.0 } else { 1.0 }).collect();

            let spec = GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm,
                    dtype: if is_mxfp8 { MmaDType::F8E4M3 } else { MmaDType::NvFp4 },
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: GemmEpilogue::Plain,
                    scale_mode: if is_mxfp8 { GemmScaleMode::BlockScaledMxFp8 } else { GemmScaleMode::BlockScaledNvFp4 },
                    gather_mode: GemmGatherMode::GatheredRows,
                    m: m_out as u32, n: full_n as u32, k: k_val as u32, groups: groups as u32,
                    persistent: true, uses_pdl: false, uses_clc: false, accumulate: false,
                    accurate: false, tiled_scales: false,
                    requested_tile_m: tile_m, requested_tile_n: 128, requested_tile_k: tile_k,
                    requested_stages: 2, requested_splits: 1,
                },
                b_kn: false, b_parts: 2, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: tiled_sf, round_pre_act: false,
            };
            let call = GroupedCall {
                hooks: Hooks { epilogue: Some(&split_half_hook), ..Hooks::default() },
                first: true, scatter: false, shared_matrix: false,
            };
            let kern = emit_grouped_gmm_ptx_called(spec, sm103_1, call).unwrap();
            let eval_for_half = |cand_half: u64| {
                use crate::codegen::tma::{BufferContract, BufferDType};
                let (code_dt, sf_dt) = if is_mxfp8 {
                    (BufferDType::F8E4M3Fn, BufferDType::F8E8M0Fnu)
                } else {
                    (BufferDType::U8, BufferDType::F8E4M3Fn)
                };
                let c1 = |dt, d0| BufferContract { dtype: dt, rank: 1, dims: [d0, 1, 1, 1, 1] };
                let c2 = |dt, d0, d1| BufferContract { dtype: dt, rank: 2, dims: [d0, d1, 1, 1, 1] };
                let c3 = |dt, d0, d1, d2| BufferContract { dtype: dt, rank: 3, dims: [d0, d1, d2, 1, 1] };
                let (sfa_c, sfw_c) = if tiled_sf {
                    let kt = (k_blks as u64).div_ceil(4);
                    (
                        BufferContract { dtype: sf_dt, rank: 4, dims: [(m_src as u64).div_ceil(128), kt, 32, 16, 1] },
                        BufferContract { dtype: sf_dt, rank: 5, dims: [bank_groups as u64, cand_half.div_ceil(128), kt, 32, 16] },
                    )
                } else {
                    (c2(sf_dt, m_src as u64, k_blks as u64), c3(sf_dt, bank_groups as u64, cand_half, k_blks as u64))
                };
                let ops = [
                    c2(code_dt, m_src as u64, k_bytes as u64),
                    c3(code_dt, bank_groups as u64, cand_half, k_bytes as u64),
                    c3(code_dt, bank_groups as u64, cand_half, k_bytes as u64),
                    c1(BufferDType::S32, (groups + 1) as u64),
                    sfa_c, sfw_c, sfw_c,
                    c1(BufferDType::S32, m_out as u64),
                    c1(BufferDType::F32, m_out as u64),
                    c1(BufferDType::F32, groups as u64),
                    c1(BufferDType::F32, groups as u64),
                    c1(BufferDType::F32, cand_half * 2),
                    c1(BufferDType::S32, 1),
                ];
                kern.formal_abi.eval_launch(TargetSm::Sm103a, &ops, &[c2(BufferDType::Bf16, m_out as u64, cand_half * 2)], &[], None)
            };
            assert!(eval_for_half(half_n as u64).is_ok(), "aligned I={half_n} must pass ABI");
            assert!(eval_for_half(256).is_ok(), "aligned I=256 must pass ABI");
            assert!(eval_for_half(192).is_err(), "straddling I=192 must fail ABI for tile_n=128");
            let tma_for = |pname: &str, buf: usize| {
                let idx = kern.module.kernels[0].params.iter().position(|p| p.name == pname).unwrap();
                let exp = kern.formal_abi.tma_expectations.iter().find(|e| usize::from(e.param_index) == idx).unwrap();
                let base = if exp.rank == 2 {
                    ParamVal::Tma2d { buf, rows: m_src as u32, cols: k_bytes as u32, box_rows: exp.box_dim[1], box_cols: exp.box_dim[0], elem_bytes: 1 }
                } else {
                    ParamVal::Tma3d { buf, batches: bank_groups as u32, rows: half_n as u32, cols: k_bytes as u32, box_rows: exp.box_dim[1], box_cols: exp.box_dim[0], elem_bytes: 1 }
                };
                ParamVal::Swizzled(Box::new(base), exp.swizzle)
            };
            let a_is_tma = kern.module.kernels[0].params[0].name == "tmap_a";
            let bufs: Vec<Vec<u8>> = vec![
                a_c.clone(), w0_c.clone(), w1_c.clone(),
                offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                tile_sf(&a_s, 1, m_src), tile_sf(&w0_s, bank_groups, half_n), tile_sf(&w1_s, bank_groups, half_n),
                gather.iter().flat_map(|v| v.to_le_bytes()).collect(),
                vec![0xABu8; m_out * full_n * 2],
                row_sc.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ts0.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ts1.iter().flat_map(|v| v.to_le_bytes()).collect(),
                col_sel.iter().flat_map(|v| v.to_le_bytes()).collect(),
                first_off.to_le_bytes().to_vec(),
            ];
            let params = [
                if a_is_tma { ("tmap_a", tma_for("tmap_a", 0)) } else { ("p_a", ParamVal::Buf(0)) },
                ("tmap_w", tma_for("tmap_w", 1)), ("tmap_w1", tma_for("tmap_w1", 2)),
                ("p_offsets", ParamVal::Buf(3)), ("p_sfa", ParamVal::Buf(4)),
                ("p_sfb", ParamVal::Buf(5)), ("p_sfb1", ParamVal::Buf(6)),
                ("p_gather", ParamVal::Buf(7)), ("p_out", ParamVal::Buf(8)),
                ("p_groups", ParamVal::U32(groups as u32)), ("p_n", ParamVal::U32(half_n as u32)),
                ("p_k", ParamVal::U32(k_val as u32)), ("p_m_src", ParamVal::U32(m_src as u32)),
                ("p_m_out", ParamVal::U32(m_out as u32)), ("p_hook_s0", ParamVal::Buf(9)),
                ("p_hook_s1", ParamVal::Buf(10)), ("p_hook_s2", ParamVal::Buf(11)),
                ("p_hook_s3", ParamVal::Buf(12)), ("p_first", ParamVal::Buf(13)),
                ("p_bank", ParamVal::U32(bank_groups as u32)),
            ];
            let res = run_ptx_grid(&kern.ptx_text, [grid_x_of(&kern), 1], kern.threads_per_block, kern.smem_bytes, &params, bufs);
            let got = read_bf16s(&res.buffers[8]);
            for r in [0usize, 4, 5, 11, 12, 13] {
                let grp = if r < 5 { Some(0usize) } else if r < 12 { Some(2usize) } else { None };
                for c in [0usize, 17, 127, 128, 165, 255] {
                    let want = if let Some(g) = grp {
                        let (bg, sr) = (g + first_off as usize, gather[r] as usize);
                        let (wc, ws, lc, ts) = if c < half_n { (&w0_c, &w0_s, c, ts0[g]) } else { (&w1_c, &w1_s, c - half_n, ts1[g]) };
                        let mut acc = 0.0f64;
                        for kk in 0..k_val {
                            let (av, asf, wv, wsf) = if is_mxfp8 {
                                (
                                    e4m3fn_to_f32(a_c[sr * k_bytes + kk]) as f64,
                                    ue8m0(a_s[sr * k_blks + kk / 32]),
                                    e4m3fn_to_f32(wc[(bg * half_n + lc) * k_bytes + kk]) as f64,
                                    ue8m0(ws[(bg * half_n + lc) * k_blks + kk / 32]),
                                )
                            } else {
                                (
                                    e2m1_lut[((a_c[sr * k_bytes + (kk >> 1)] >> ((kk & 1) * 4)) & 15) as usize],
                                    e4m3fn_to_f32(a_s[sr * k_blks + kk / 16]) as f64,
                                    e2m1_lut[((wc[(bg * half_n + lc) * k_bytes + (kk >> 1)] >> ((kk & 1) * 4)) & 15) as usize],
                                    e4m3fn_to_f32(ws[(bg * half_n + lc) * k_blks + kk / 16]) as f64,
                                )
                            };
                            acc += av * asf * wv * wsf;
                        }
                        bf16_to_f32(f32_to_bf16((acc as f32) * (row_sc[r] * ts))) as f64
                    } else {
                        0.0
                    };
                    let gv = got[r * full_n + c] as f64;
                    assert!(
                        (gv - want).abs() <= 2e-2 * want.abs().max(1.0),
                        "b_parts=2 is_mxfp8={is_mxfp8} tm={tile_m} tiled={tiled_sf} ({r},{c}): got {gv} want {want}",
                    );
                }
            }
        }
    }

    #[test]
    fn blackwell_2cta_mn_tgmm_paired_interior_and_ragged_tails() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid,
        };
        // Multi-group ragged 2-CTA MN-major TGMM on 1 cluster (2 SMs, 2 stages): exercises
        // direct `.cta_group::2.shared::cluster` paired TMA on all full interior stages plus
        // tail-only local `tmad_bars` + peer `pfull_bars` zeroing across stage wraps, empty
        // groups, aligned groups, and repeated partial tails on both stage slots.
        let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        facts.multiprocessors = 2;
        let (groups, n_dim, k_dim) = (5usize, 256usize, 128usize);
        // Group 0: 96 (1 full + 32 tail on slot 1)
        // Group 1: 0 (empty)
        // Group 2: 128 (2 full, no tail)
        // Group 3: 80 (1 full + 16 tail on slot 1 -> flips tail parity on slot 1)
        // Group 4: 20 (20 tail on slot 0 -> exercises slot 0 tail)
        let offsets: [u32; 6] = [0, 96, 96, 224, 304, 324];
        let m_tok = *offsets.last().unwrap() as usize;
        let dy: Vec<f32> = (0..m_tok * n_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625)))
            .collect();
        let x: Vec<f32> = (0..m_tok * k_dim)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.0625)))
            .collect();
        let spec = GroupedGemmSpec {
            target_sm: TargetSm::Sm103a,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: m_tok as u32,
                n: n_dim as u32,
                k: k_dim as u32,
                groups: groups as u32,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accumulate: false,
                accurate: false,
                tiled_scales: false,
                requested_tile_m: 256,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_stages: 2,
                requested_splits: 1,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let kern = emit_grouped_tgmm_ptx_with_facts(spec, facts).unwrap();
        assert_eq!(kern.formal_abi.required_cluster, [2, 1, 1]);
        {
            use crate::codegen::inst::{PtxInst, PtxStmt};
            let stmts = kern.module.kernels[0].body.stmts().unwrap();
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::TmaLoad { cta_group_2: true, .. }, .. }
                )),
                "paired-interior 2-CTA TGMM must emit typed cta_group::2 paired TMA loads",
            );
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::TmaLoad { cta_group_2: false, .. }, .. }
                )),
                "paired-interior 2-CTA TGMM must emit typed local TMA loads for partial tails",
            );
            assert_eq!(
                stmts
                    .iter()
                    .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::MapaCluster { bits64: true, .. }, .. }))
                    .count(),
                2,
                "paired-interior 2-CTA TGMM must have only tail-zeroer + epilogue 64-bit cluster maps (no MMA peer relay)",
            );
        }
        let tma_param = |name: &str, buf: usize, cols: usize| {
            let idx = kern.module.kernels[0].params.iter().position(|p| p.name == name).unwrap();
            let exp = kern
                .formal_abi
                .tma_expectations
                .iter()
                .find(|e| usize::from(e.param_index) == idx)
                .unwrap();
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d {
                    buf,
                    rows: m_tok as u32,
                    cols: cols as u32,
                    box_rows: exp.box_dim[1],
                    box_cols: exp.box_dim[0],
                    elem_bytes: 2,
                }),
                exp.swizzle,
            )
        };
        let params = [
            ("tmap_a", tma_param("tmap_a", 0, n_dim)), ("tmap_b", tma_param("tmap_b", 1, k_dim)),
            ("p_offsets", ParamVal::Buf(2)), ("p_dw", ParamVal::Buf(3)),
            ("p_groups", ParamVal::U32(groups as u32)), ("p_n", ParamVal::U32(n_dim as u32)),
            ("p_k", ParamVal::U32(k_dim as u32)), ("p_m_tok", ParamVal::U32(m_tok as u32)),
            ("p_m_src", ParamVal::U32(m_tok as u32)),
        ];
        let res = run_ptx_grid(
            &kern.ptx_text,
            [2, 1],
            kern.threads_per_block,
            kern.smem_bytes,
            &params,
            vec![
                bf16_bytes(&dy),
                bf16_bytes(&x),
                offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                vec![0u8; groups * n_dim * k_dim * 4],
            ],
        );
        let got = read_f32s(&res.buffers[3]);
        for g in 0..groups {
            let s0 = offsets[g] as usize;
            let s1 = offsets[g + 1] as usize;
            for r in [0usize, 15, 127, 128, 191, 255] {
                for c in [0usize, 7, 63, 64, 95, 127] {
                    let want: f64 = (s0..s1)
                        .map(|t| dy[t * n_dim + r] as f64 * x[t * k_dim + c] as f64)
                        .sum();
                    let gv = got[(g * n_dim + r) * k_dim + c] as f64;
                    assert!(
                        (gv - want).abs() <= 1e-2 * want.abs().max(1.0),
                        "2-CTA paired-interior TGMM mismatch g={g} ({r},{c}): got {gv} want {want}",
                    );
                }
            }
        }
    }

    #[test]
    fn grouped_gmm_shared_matrix_executes_with_compact_group_epilogue_and_tail() {
        use crate::codegen::abi::GridDimRule;
        use crate::codegen::gemm::hooked::Hooks;
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, run_ptx_grid,
        };

        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let g_scale = b.side(HookDtype::F32, Index { group: true, row: Axis::Broadcast, col: Axis::EACH }).unwrap();
        let scaled = b.binary(Binary::Mul, acc, g_scale).unwrap();
        b.output(scaled, HookDtype::Bf16).unwrap();
        let prog = b.finish().unwrap();

        let (m_out, n, k, groups) = (48u32, 64u32, 64u32, 4u32);
        // Ragged offsets with an empty group (`g = 1`) and unrouted tail rows (`36..48`).
        let offsets = [0u32, 11, 11, 25, 36];
        let a: Vec<f32> = (0..(m_out * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 11) as f32 - 5.0) * 0.125)))
            .collect();
        let w: Vec<f32> = (0..(n * k) as usize)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 9) as f32 - 4.0) * 0.125)))
            .collect();
        let g_scales: Vec<f32> = (0..(groups * n) as usize)
            .map(|i| 0.5 + ((i * 3 + 1) % 7) as f32 * 0.25)
            .collect();

        for target_sm in [TargetSm::Sm86, TargetSm::Sm90a, TargetSm::Sm103a] {
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let capped = NvidiaTargetFacts { multiprocessors: facts.multiprocessors.min(4), ..facts };
            for b_kn in [false, true] {
                let spec = GroupedGemmSpec {
                    target_sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm, dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None,
                        m: m_out, n, k, groups, persistent: true,
                        uses_pdl: false, uses_clc: false, accumulate: false, accurate: false,
                        tiled_scales: false, requested_tile_m: 0, requested_tile_n: 0,
                        requested_tile_k: 0, requested_stages: 0, requested_splits: 0,
                    },
                    b_kn, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false, round_pre_act: false,
                };
                let call = GroupedCall {
                    hooks: Hooks { epilogue: Some(&prog), ..Hooks::default() },
                    first: false,
                    scatter: false,
                    shared_matrix: true,
                };
                let kern = emit_grouped_gmm_ptx_called(spec, capped, call).unwrap();
                let grid_x = match kern.formal_abi.grid_rules[0] {
                    GridDimRule::Fixed(count) => count,
                    _ => 1,
                };
                let w_buf = if b_kn {
                    let mut kn = vec![0.0f32; (k * n) as usize];
                    for c in 0..n as usize {
                        for kk in 0..k as usize {
                            kn[kk * n as usize + c] = w[c * k as usize + kk];
                        }
                    }
                    bf16_bytes(&kn)
                } else {
                    bf16_bytes(&w)
                };
                let mut params = vec![
                    ("p_a", ParamVal::Buf(0)), ("p_w", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)), ("p_out", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups)), ("p_n", ParamVal::U32(n)),
                    ("p_k", ParamVal::U32(k)), ("p_m_src", ParamVal::U32(m_out)),
                    ("p_m_out", ParamVal::U32(m_out)), ("p_hook_s0", ParamVal::Buf(4)),
                ];
                for expected in &kern.formal_abi.tma_expectations {
                    let (cols, rows) = (expected.box_dim[0], expected.box_dim[1]);
                    let (name, base) = if expected.rank == 2 {
                        ("tmap_a", ParamVal::Tma2d { buf: 0, rows: m_out, cols: k, box_rows: rows, box_cols: cols, elem_bytes: 2 })
                    } else if b_kn {
                        ("tmap_w", ParamVal::Tma3d { buf: 1, batches: 1, rows: k, cols: n, box_rows: rows, box_cols: cols, elem_bytes: 2 })
                    } else {
                        ("tmap_w", ParamVal::Tma3d { buf: 1, batches: 1, rows: n, cols: k, box_rows: rows, box_cols: cols, elem_bytes: 2 })
                    };
                    params.push((name, ParamVal::Swizzled(Box::new(base), expected.swizzle)));
                }
                let res = run_ptx_grid(
                    &kern.ptx_text,
                    [grid_x, 1],
                    kern.threads_per_block,
                    kern.smem_bytes,
                    &params,
                    vec![
                        bf16_bytes(&a),
                        w_buf,
                        offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        vec![0xABu8; (m_out * n * 2) as usize],
                        f32_bytes(&g_scales),
                    ],
                );
                let got = read_bf16s(&res.buffers[3]);
                for r in [0usize, 10, 11, 24, 25, 35, 36, 47] {
                    let grp = (0..groups as usize).find(|&g| r >= offsets[g] as usize && r < offsets[g + 1] as usize);
                    for c in [0usize, 13, 31, 63] {
                        let want = if let Some(g) = grp {
                            let dot: f64 = (0..k as usize)
                                .map(|kk| a[r * k as usize + kk] as f64 * w[c * k as usize + kk] as f64)
                                .sum();
                            bf16_to_f32(f32_to_bf16((dot as f32) * g_scales[g * n as usize + c])) as f64
                        } else {
                            0.0
                        };
                        let gv = got[r * n as usize + c] as f64;
                        assert!(
                            (gv - want).abs() <= 1e-2 * want.abs().max(1.0),
                            "shared_matrix {target_sm:?} b_kn={b_kn} ({r},{c}) grp={grp:?}: got {gv} want {want}",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ampere_single_barrier_smem_v4_epilogue_and_blackwell_role_sink_witness() {
        use crate::codegen::gemm::hooked::{Read as HookRead, Stored as HookStored};
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index as HookIdx};
        use crate::codegen::inst::{Operand, PtxInst, PtxStmt, Space};
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid,
        };

        let grid_x_of = |kern: &GeneratedKernel| match kern.formal_abi.grid_rules[0] {
            crate::codegen::abi::GridDimRule::Fixed(c) => c,
            _ => 1,
        };
        // 1. Ampere (Sm80/Sm86) persistent mma.sync: single-barrier S-1 overlapped ring +
        //    warp-local SMEM-coalesced `st.global.v4.b32` epilogue (aligned fast path, narrow
        //    `64x16` `rows_per_pass > 16` tile, and unaligned tail fallback).
        for &(sm, out_dt, m, n, k, tm, tn) in &[
            (TargetSm::Sm80, GemmOutputDType::Bf16, 192usize, 192usize, 128usize, 128u32, 128u32),
            (TargetSm::Sm86, GemmOutputDType::F32, 192, 192, 128, 128, 128),
            (TargetSm::Sm86, GemmOutputDType::Bf16, 64, 16, 96, 64, 16),
            (TargetSm::Sm80, GemmOutputDType::Bf16, 135, 135, 96, 128, 128),
        ] {
            let mut facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            facts.multiprocessors = 2;
            let spec = Stage4GemmSpec {
                target_sm: sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::Dense, dtype: MmaDType::Bf16, output_dtype: out_dt,
                    epilogue: GemmEpilogue::Plain, scale_mode: GemmScaleMode::None,
                    gather_mode: GemmGatherMode::None,
                    m: m as u32, n: n as u32, k: k as u32, groups: 1,
                    accumulate: false, tiled_scales: false, persistent: true,
                    uses_pdl: false, uses_clc: false, accurate: false,
                    requested_tile_m: tm, requested_tile_n: tn, requested_tile_k: 32,
                    requested_stages: 3, requested_splits: 1,
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let kern = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
            let stmts = kern.module.kernels[0].body.stmts().unwrap();
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 4
                )),
                "{sm:?} {out_dt:?} must emit 16 B st.global.v4.b32 warp-local SMEM epilogue",
            );
            let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
            let a: Vec<f32> = (0..m * k).map(|i| r_bf16((((i * 5 + 3) % 13) as f32 - 6.0) * 0.0625)).collect();
            let b: Vec<f32> = (0..n * k).map(|i| r_bf16((((i * 7 + 1) % 11) as f32 - 5.0) * 0.0625)).collect();
            let out_bytes = m * n * (out_dt.element_bytes() as usize);
            let params = [
                ("p_a", ParamVal::Buf(0)), ("p_b", ParamVal::Buf(1)), ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
            ];
            let res = run_ptx_grid(
                &kern.ptx_text, [grid_x_of(&kern), 1],
                kern.threads_per_block, kern.smem_bytes, &params,
                vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; out_bytes]],
            );
            for r in [0usize, 7, 15, m / 2, m - 1] {
                for c in [0usize, 1, 7, n / 2, n - 1] {
                    let exp: f64 = (0..k).map(|kk| f64::from(a[r * k + kk]) * f64::from(b[c * k + kk])).sum();
                    let got = if matches!(out_dt, GemmOutputDType::Bf16) {
                        f64::from(read_bf16s(&res.buffers[2])[r * n + c])
                    } else {
                        f64::from(read_f32s(&res.buffers[2])[r * n + c])
                    };
                    let tol = if matches!(out_dt, GemmOutputDType::Bf16) { 2e-2 } else { 2e-3 };
                    assert!((got - exp).abs() <= tol * exp.abs().max(1.0), "{sm:?} {out_dt:?} ({m}x{n}) ({r},{c}): {got} vs {exp}");
                }
            }
        }

        // 2. Blackwell role-private param sinking (epilogue params stay out of pre-dispatch header)
        //    and single-fence `L_AUX_K` under hooked prologue staging.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let gmm = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm, dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::SwigluPacked,
                    scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::GatheredRows,
                    m: 1024, n: 256, k: 256, groups: 8, accumulate: false, tiled_scales: false,
                    persistent: true, uses_pdl: false, uses_clc: false, accurate: false,
                    requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64,
                    requested_stages: 0, requested_splits: 1,
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            b300,
            GroupedCall::default(),
        )
        .unwrap();
        let gmm_stmts = gmm.module.kernels[0].body.stmts().unwrap();
        let init_bar = gmm_stmts
            .iter()
            .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::BarSync { id: 0, threads: None }, .. }))
            .expect("init bar.sync 0 before role dispatch");
        assert!(
            !gmm_stmts[..init_bar].iter().any(|s| matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Load { space: Space::Param, addr, .. }, .. }
                    if matches!(&addr.base, Operand::Symbol(sym) if matches!(sym.as_str(), "p_out" | "p_gather"))
            )),
            "epilogue/TMA pointers must be sunk past init bar.sync 0 / role dispatch",
        );

        let scale_a = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let s = b.side(HookDtype::F32, HookIdx { group: false, row: Axis::EACH, col: Axis::Broadcast }).unwrap();
            let y = b.binary(Binary::Mul, x, s).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let mut b300_1 = b300;
        b300_1.multiprocessors = 1;
        let hooked_k = emit_stage4_gemm_ptx_hooked(
            Stage4GemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::Dense, dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None,
                    m: 128, n: 128, k: 128, groups: 1, accumulate: false, tiled_scales: false,
                    persistent: true, uses_pdl: false, uses_clc: false, accurate: false,
                    requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64,
                    requested_stages: 2, requested_splits: 1,
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            b300_1,
            Hooks {
                a: Some(HookRead { program: &scale_a, stored: HookStored::Elements(MmaDType::Bf16) }),
                ..Hooks::default()
            },
        )
        .unwrap();
        let hstmts = hooked_k.module.kernels[0].body.stmts().unwrap();
        // Verify zero redundant proxy fence after settle release (no second ProxyFence without an
        // intervening shared-memory write or barrier/branch reset).
        let mut seen_fence_since_write = false;
        for s in hstmts {
            match s {
                PtxStmt::Label(_) => seen_fence_since_write = false,
                PtxStmt::Op { inst: PtxInst::Store { space: Space::Shared, .. } | PtxInst::CpAsync { .. }, .. } => {
                    seen_fence_since_write = false;
                }
                PtxStmt::Op { inst: PtxInst::ProxyFence { cluster: false }, .. } => {
                    assert!(
                        !seen_fence_since_write,
                        "redundant consecutive fence.proxy.async.shared::cta with no intervening SMEM write",
                    );
                    seen_fence_since_write = true;
                }
                _ => {}
            }
        }
        let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let a: Vec<f32> = (0..128 * 128).map(|i| r_bf16((((i * 3 + 1) % 9) as f32 - 4.0) * 0.125)).collect();
        let b: Vec<f32> = (0..128 * 128).map(|i| r_bf16((((i * 5 + 2) % 7) as f32 - 3.0) * 0.125)).collect();
        let row_s: Vec<f32> = (0..128).map(|r| 0.5 + (r % 4) as f32 * 0.25).collect();
        let tma_for = |pname: &str, buf: usize| {
            let idx = hooked_k.module.kernels[0].params.iter().position(|p| p.name == pname).unwrap();
            let exp = hooked_k.formal_abi.tma_expectations.iter().find(|e| usize::from(e.param_index) == idx).unwrap();
            ParamVal::Swizzled(
                Box::new(ParamVal::Tma2d {
                    buf, rows: 128, cols: 128, box_rows: exp.box_dim[1], box_cols: exp.box_dim[0], elem_bytes: 2,
                }),
                exp.swizzle,
            )
        };
        let has_tmap_out = hooked_k.module.kernels[0].params.iter().any(|p| p.name == "tmap_out");
        let params = [
            ("p_a", ParamVal::Buf(0)),
            ("tmap_b", tma_for("tmap_b", 1)),
            if has_tmap_out { ("tmap_out", tma_for("tmap_out", 2)) } else { ("p_out", ParamVal::Buf(2)) },
            ("p_m", ParamVal::U32(128)), ("p_n", ParamVal::U32(128)), ("p_k", ParamVal::U32(128)),
            ("p_hook_a0", ParamVal::Buf(3)),
        ];
        let res = run_ptx_grid(
            &hooked_k.ptx_text, [1, 1], hooked_k.threads_per_block, hooked_k.smem_bytes, &params,
            vec![bf16_bytes(&a), bf16_bytes(&b), vec![0u8; 128 * 128 * 2], row_s.iter().flat_map(|v| v.to_le_bytes()).collect()],
        );
        let got = read_bf16s(&res.buffers[2]);
        for r in [0usize, 31, 64, 127] {
            for c in [0usize, 17, 63, 127] {
                let exp: f64 = (0..128).map(|kk| f64::from(r_bf16(a[r * 128 + kk] * row_s[r])) * f64::from(b[c * 128 + kk])).sum();
                let gv = f64::from(got[r * 128 + c]);
                assert!((gv - exp).abs() <= 2e-2 * exp.abs().max(1.0), "hooked L_AUX_K ({r},{c}): {gv} vs {exp}");
            }
        }

        // 3. Blackwell gathered GroupedGmm with an A prologue hook (stages non-TMA gathered A):
        //    verifies `%rd_gath` is initialized inside `L_ROLE_AUX` for `staging.emit_settle`.
        let gath_hooked = emit_grouped_gmm_ptx_called(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm, dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::GatheredRows,
                    m: 20, n: 64, k: 64, groups: 2, accumulate: false, tiled_scales: false,
                    persistent: true, uses_pdl: false, uses_clc: false, accurate: false,
                    requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 64,
                    requested_stages: 2, requested_splits: 1,
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            b300_1,
            GroupedCall {
                hooks: Hooks {
                    a: Some(HookRead { program: &scale_a, stored: HookStored::Elements(MmaDType::Bf16) }),
                    ..Hooks::default()
                },
                ..GroupedCall::default()
            },
        )
        .unwrap();
        let (gm_src, gm_out, gn, gk_d) = (16usize, 20usize, 64usize, 64usize);
        let ga: Vec<f32> = (0..gm_src * gk_d).map(|i| r_bf16((((i * 3 + 2) % 9) as f32 - 4.0) * 0.125)).collect();
        let gw: Vec<f32> = (0..2 * gn * gk_d).map(|i| r_bf16((((i * 5 + 1) % 7) as f32 - 3.0) * 0.125)).collect();
        let goff: [u32; 3] = [0, 9, 18];
        let ggath: Vec<i32> = (0..gm_out).map(|r| ((r * 5 + 3) % gm_src) as i32).collect();
        let gsc: Vec<f32> = (0..gm_src).map(|r| 0.5 + (r % 4) as f32 * 0.25).collect();
        let tw = gath_hooked.formal_abi.tma_expectations[0];
        let gparams = [
            ("p_a", ParamVal::Buf(0)),
            ("tmap_w", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: 2, rows: gn as u32, cols: gk_d as u32, box_rows: tw.box_dim[1], box_cols: tw.box_dim[0], elem_bytes: 2 }), tw.swizzle)),
            ("p_offsets", ParamVal::Buf(2)), ("p_gather", ParamVal::Buf(3)), ("p_out", ParamVal::Buf(4)),
            ("p_groups", ParamVal::U32(2)), ("p_n", ParamVal::U32(gn as u32)), ("p_k", ParamVal::U32(gk_d as u32)),
            ("p_m_src", ParamVal::U32(gm_src as u32)), ("p_m_out", ParamVal::U32(gm_out as u32)),
            ("p_hook_a0", ParamVal::Buf(5)),
        ];
        let gres = run_ptx_grid(
            &gath_hooked.ptx_text, [1, 1], gath_hooked.threads_per_block, gath_hooked.smem_bytes, &gparams,
            vec![
                bf16_bytes(&ga), bf16_bytes(&gw),
                goff.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ggath.iter().flat_map(|v| v.to_le_bytes()).collect(),
                vec![0u8; gm_out * gn * 2],
                gsc.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ],
        );
        let ggot = read_bf16s(&gres.buffers[4]);
        for r in [0usize, 8, 9, 17] {
            let grp = usize::from(r >= 9);
            let sr = ggath[r] as usize;
            for c in [0usize, 13, 63] {
                let exp: f64 = (0..gk_d).map(|kk| f64::from(r_bf16(ga[sr * gk_d + kk] * gsc[sr])) * f64::from(gw[(grp * gn + c) * gk_d + kk])).sum();
                let gv = f64::from(ggot[r * gn + c]);
                assert!((gv - exp).abs() <= 2e-2 * exp.abs().max(1.0), "gathered hooked GMM ({r},{c}): {gv} vs {exp}");
            }
        }

        // 4. Ampere/Ada grouped mma.sync (`build_gmm_mma_sync`, shared `emit_mma_sync_dbl_k_subtiles`
        //    A/B register double-buffering across dense & grouped builders): verifies bank-1 ping-pong
        //    `ldmatrix` loads (`%r_fa8`, `%r_fb2`) and exact `f64` accuracy across ragged groups.
        for &(sm, out_dt, n_cols) in &[
            (TargetSm::Sm80, GemmOutputDType::Bf16, 128usize),
            (TargetSm::Sm86, GemmOutputDType::F32, 64usize),
            (TargetSm::Sm80, GemmOutputDType::Bf16, 88usize),
        ] {
            let mut f = NvidiaTargetFacts::for_sm(sm).unwrap();
            f.multiprocessors = 2;
            let (m_tot, k_dim) = (40usize, 64usize);
            let offs: [u32; 4] = [0, 13, 13, 35];
            let gspec = GroupedGemmSpec {
                target_sm: sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedGmm, dtype: MmaDType::Bf16, output_dtype: out_dt,
                    epilogue: GemmEpilogue::Plain, scale_mode: GemmScaleMode::None,
                    gather_mode: GemmGatherMode::None,
                    m: m_tot as u32, n: n_cols as u32, k: k_dim as u32, groups: 3,
                    accumulate: false, tiled_scales: false, persistent: true,
                    uses_pdl: false, uses_clc: false, accurate: false,
                    requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 32,
                    requested_stages: 3, requested_splits: 1,
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            };
            let gplanned = plan_grouped_gmm_called(gspec, f, GroupedCall::default()).unwrap();
            let gk = emit_grouped_gmm_ptx_called(gspec, f, GroupedCall::default()).unwrap();
            assert_eq!(gplanned.formal_abi.smem_bytes, gk.smem_bytes);
            assert_eq!(gplanned.launch_plan.unwrap().smem_bytes, gk.smem_bytes);
            let gstmts = gk.module.kernels[0].body.stmts().unwrap();
            let (mut ld_a_banks, mut ld_b_banks) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let (mut mma_a_banks, mut mma_b_banks) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let (mut prev_a_ld, mut prev_b_ld): (Option<&[crate::codegen::inst::Reg]>, Option<&[crate::codegen::inst::Reg]>) = (None, None);
            let (mut a_overlap, mut b_overlap) = (false, false);
            for s in gstmts {
                match s {
                    PtxStmt::Op { inst: PtxInst::LdMatrix { dst, .. }, .. } if dst.len() == 4 => {
                        ld_a_banks.insert(dst.as_slice());
                        prev_a_ld = Some(dst.as_slice());
                    }
                    PtxStmt::Op { inst: PtxInst::LdMatrix { dst, .. }, .. } if dst.len() == 2 => {
                        ld_b_banks.insert(dst.as_slice());
                        prev_b_ld = Some(dst.as_slice());
                    }
                    PtxStmt::Op { inst: PtxInst::MmaSync { a, b, .. }, .. } => {
                        mma_a_banks.insert(a.as_slice());
                        mma_b_banks.insert(b.as_slice());
                        if prev_a_ld.is_some_and(|p| p.iter().all(|r| !a.contains(r))) {
                            a_overlap = true;
                        }
                        if prev_b_ld.is_some_and(|p| p.iter().all(|r| !b.contains(r))) {
                            b_overlap = true;
                        }
                    }
                    _ => {}
                }
            }
            assert!(
                ld_a_banks.len() >= 4
                    && ld_b_banks.len() >= 2
                    && mma_a_banks == ld_a_banks
                    && mma_b_banks == ld_b_banks
                    && a_overlap
                    && b_overlap,
                "{sm:?} {out_dt:?} N={n_cols} grouped mma.sync must ping-pong disjoint A/B ldmatrix banks (a={} b={} ov={a_overlap}/{b_overlap})",
                ld_a_banks.len(),
                ld_b_banks.len(),
            );
            let ga: Vec<f32> = (0..m_tot)
                .flat_map(|r| (0..k_dim).map(move |kk| r_bf16((((r * 17 + kk * 5 + 1) % 13) as f32 - 6.0) * 0.0625)))
                .collect();
            let gw: Vec<f32> = (0..3)
                .flat_map(|g| (0..n_cols).flat_map(move |c| (0..k_dim).map(move |kk| r_bf16((((g * 31 + c * 7 + kk * 3 + 2) % 11) as f32 - 5.0) * 0.0625))))
                .collect();
            let gp = [
                ("p_a", ParamVal::Buf(0)), ("p_w", ParamVal::Buf(1)), ("p_offsets", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)), ("p_groups", ParamVal::U32(3)),
                ("p_n", ParamVal::U32(n_cols as u32)), ("p_k", ParamVal::U32(k_dim as u32)),
                ("p_m_src", ParamVal::U32(m_tot as u32)), ("p_m_out", ParamVal::U32(m_tot as u32)),
            ];
            let gr = run_ptx_grid(
                &gk.ptx_text, [grid_x_of(&gk), 1], gk.threads_per_block, gk.smem_bytes, &gp,
                vec![
                    bf16_bytes(&ga), bf16_bytes(&gw),
                    offs.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    vec![0xCDu8; m_tot * n_cols * (out_dt.element_bytes() as usize)],
                ],
            );
            for r in [0usize, 12, 13, 34, 35, 39] {
                let grp = if r < 13 { Some(0usize) } else if r < 35 { Some(2usize) } else { None };
                for c in [0usize, 7, n_cols / 2, n_cols - 1] {
                    let want = grp.map_or(0.0, |g| {
                        (0..k_dim).map(|kk| f64::from(ga[r * k_dim + kk]) * f64::from(gw[(g * n_cols + c) * k_dim + kk])).sum()
                    });
                    let got = if matches!(out_dt, GemmOutputDType::Bf16) {
                        f64::from(read_bf16s(&gr.buffers[3])[r * n_cols + c])
                    } else {
                        f64::from(read_f32s(&gr.buffers[3])[r * n_cols + c])
                    };
                    let tol = if matches!(out_dt, GemmOutputDType::Bf16) { 2e-2 } else { 2e-3 };
                    assert!((got - want).abs() <= tol * want.abs().max(1.0), "gmm smem_v4 {sm:?} {out_dt:?} n={n_cols} ({r},{c}): {got} vs {want}");
                }
            }
        }

        // 5. Blackwell TGMM role-private param sinking: `p_dw`/`p_acc_in` stay out of pre-dispatch header.
        let tgmm = emit_grouped_tgmm_ptx_with_facts(
            GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::GroupedTgmm, dtype: MmaDType::Bf16,
                    output_dtype: GemmOutputDType::F32, epilogue: GemmEpilogue::Plain,
                    scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None,
                    m: 256, n: 128, k: 128, groups: 2, accumulate: true, tiled_scales: false,
                    persistent: true, uses_pdl: false, uses_clc: false, accurate: false,
                    requested_tile_m: 128, requested_tile_n: 128, requested_tile_k: 64,
                    requested_stages: 2, requested_splits: 1,
                },
                b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false, round_pre_act: false,
            },
            b300_1,
        )
        .unwrap();
        let tstmts = tgmm.module.kernels[0].body.stmts().unwrap();
        let tg_bar = tstmts
            .iter()
            .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::BarSync { id: 0, threads: None }, .. }))
            .expect("TGMM init bar.sync 0");
        assert!(
            !tstmts[..tg_bar].iter().any(|s| matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Load { space: Space::Param, addr, .. }, .. }
                    if matches!(&addr.base, Operand::Symbol(sym) if matches!(sym.as_str(), "p_dw" | "p_acc_in"))
            )),
            "TGMM epilogue pointers must be sunk past init bar.sync 0 / role dispatch",
        );

        // 6. Vectorized `Launch::Finish` for `GemmEpilogue::ResidualAdd` across `Bf16` (ordered
        //    2-split `ld.global.v2.b32` + `st.global.v2.b32`) and `F32` (1-plane `ld/st.global.v4.f32`).
        for &(out_dt, det, want_vec) in &[
            (GemmOutputDType::Bf16, true, 2usize),
            (GemmOutputDType::F32, false, 4usize),
        ] {
            let (fm, fn_, fk) = (4usize, 16usize, 256usize);
            let pair = emit_stage4_gemm_pair_for(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::Dense, dtype: MmaDType::Bf16, output_dtype: out_dt,
                        epilogue: GemmEpilogue::ResidualAdd, scale_mode: GemmScaleMode::None,
                        gather_mode: GemmGatherMode::None, m: fm as u32, n: fn_ as u32, k: fk as u32,
                        groups: 1, accumulate: false, tiled_scales: false, persistent: false,
                        uses_pdl: false, uses_clc: false, accurate: false,
                        requested_tile_m: 64, requested_tile_n: 64, requested_tile_k: 64,
                        requested_stages: 2, requested_splits: 2,
                    },
                    b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false, round_pre_act: false,
                },
                b300_1,
                Hooks::default(),
                det,
            )
            .unwrap()
            .expect("ResidualAdd split pair");
            let fstmts = pair.finish.module.kernels[0].body.stmts().unwrap();
            let v_loads = fstmts.iter().filter(|s| matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, dst, .. }, .. }
                    if dst.len() == want_vec
            )).count();
            let scalar_globs = fstmts.iter().filter(|s| matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, dst, .. }, .. } if dst.len() == 1
            ) || matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 1
            )).count();
            let min_loads = if matches!(out_dt, GemmOutputDType::F32) { 2 } else { 1 };
            assert!(
                v_loads >= min_loads
                    && scalar_globs == 0
                    && fstmts.iter().any(|s| matches!(
                        s,
                        PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. }
                            if src.len() == want_vec
                    )),
                "ResidualAdd finish {out_dt:?} det={det} must vectorize residual load+store (v_loads={v_loads}, scalar_globs={scalar_globs})",
            );
            let planes = if det { 2usize } else { 1usize };
            let sums: Vec<f32> = (0..planes * fm * fn_)
                .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.25)
                .collect();
            let res_vals: Vec<f32> = (0..fm * fn_)
                .map(|i| {
                    let v = (((i * 5 + 1) % 13) as f32 - 6.0) * 0.5;
                    if matches!(out_dt, GemmOutputDType::Bf16) { r_bf16(v) } else { v }
                })
                .collect();
            let res_buf = if matches!(out_dt, GemmOutputDType::Bf16) {
                bf16_bytes(&res_vals)
            } else {
                res_vals.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let fgrid = [
                fm as u32,
                match pair.finish.formal_abi.grid_rules[1] {
                    crate::codegen::abi::GridDimRule::Fixed(c) => c,
                    _ => 1,
                },
            ];
            let fr = run_ptx_grid(
                &pair.finish.ptx_text,
                fgrid,
                pair.finish.threads_per_block,
                pair.finish.smem_bytes,
                &[
                    ("p_sums", ParamVal::Buf(0)),
                    ("p_residual", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_m", ParamVal::U32(fm as u32)),
                    ("p_n", ParamVal::U32(fn_ as u32)),
                    ("p_k", ParamVal::U32(fk as u32)),
                ],
                vec![
                    sums.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    res_buf,
                    vec![0x55u8; fm * fn_ * usize::try_from(out_dt.element_bytes()).unwrap()],
                ],
            );
            for i in 0..fm * fn_ {
                let s = if det { sums[i] + sums[fm * fn_ + i] } else { sums[i] };
                let sum_res = s + res_vals[i];
                if matches!(out_dt, GemmOutputDType::Bf16) {
                    assert_eq!(read_bf16s(&fr.buffers[2])[i], r_bf16(sum_res), "bf16 res finish idx={i}");
                } else {
                    assert_eq!(read_f32s(&fr.buffers[2])[i], sum_res, "f32 res finish idx={i}");
                }
            }
        }
    }

    #[test]
    fn wave3_coalesced_residual_batched_epilogue_and_ampere_tgmm_splitk_match_truth() {
        use crate::codegen::inst::{PtxInst, PtxStmt, RedOp, Space};
        use crate::codegen::machine::launch::{
            ParamVal, read_bf16s, read_f32s, run_ptx_grid, run_ptx_grid_3d,
        };
        let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut b300_1 = b300;
        b300_1.multiprocessors = 1;

        // 1. Blackwell Dense BF16 coalesced Phase-B `ResidualAdd` and 16B batched `v4.b32` `accumulate`.
        for &(is_acc, ep) in &[(false, GemmEpilogue::ResidualAdd), (true, GemmEpilogue::Plain)] {
            let (m, n, k) = (128usize, 128usize, 64usize);
            let kern = emit_stage4_gemm_ptx_with_facts(
                Stage4GemmSpec {
                    target_sm: TargetSm::Sm103a,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::Dense, dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::Bf16, epilogue: ep,
                        scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None,
                        m: m as u32, n: n as u32, k: k as u32, groups: 1, accumulate: is_acc,
                        tiled_scales: false, persistent: false, uses_pdl: false, uses_clc: false,
                        accurate: false, requested_tile_m: 128, requested_tile_n: 128,
                        requested_tile_k: 64, requested_stages: 2, requested_splits: 1,
                    },
                    b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false, round_pre_act: false,
                },
                b300_1,
            )
            .unwrap();
            let stmts = kern.module.kernels[0].body.stmts().unwrap();
            assert!(
                stmts.iter().any(|s| matches!(
                    s, PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, dst, .. }, .. } if dst.len() == 4
                )) && stmts.iter().any(|s| matches!(
                    s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 4
                )),
                "Blackwell dense BF16 acc={is_acc} ep={ep:?} must emit 16B v4 Phase-B loads+stores",
            );
            let a: Vec<f32> = (0..m).flat_map(|r| (0..k).map(move |kk| r_bf16((((r * 13 + kk * 5 + 1) % 11) as f32 - 5.0) * 0.0625))).collect();
            let b: Vec<f32> = (0..n).flat_map(|c| (0..k).map(move |kk| r_bf16((((c * 7 + kk * 3 + 2) % 9) as f32 - 4.0) * 0.0625))).collect();
            let side: Vec<f32> = (0..m).flat_map(|r| (0..n).map(move |c| r_bf16((((r * 11 + c * 3 + 5) % 15) as f32 - 7.0) * 0.125))).collect();
            let (ae, be) = (kern.formal_abi.tma_expectations[0], kern.formal_abi.tma_expectations[1]);
            let side_param = if is_acc { "p_acc_in" } else { "p_residual" };
            let res = run_ptx_grid(
                &kern.ptx_text, [1, 1], kern.threads_per_block, kern.smem_bytes,
                &[
                    ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 0, rows: m as u32, cols: k as u32, box_rows: ae.box_dim[1], box_cols: ae.box_dim[0], elem_bytes: 2 }), ae.swizzle)),
                    ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma2d { buf: 1, rows: n as u32, cols: k as u32, box_rows: be.box_dim[1], box_cols: be.box_dim[0], elem_bytes: 2 }), be.swizzle)),
                    (side_param, ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_m", ParamVal::U32(m as u32)), ("p_n", ParamVal::U32(n as u32)), ("p_k", ParamVal::U32(k as u32)),
                ],
                vec![bf16_bytes(&a), bf16_bytes(&b), bf16_bytes(&side), vec![0x55u8; m * n * 2]],
            );
            let got = read_bf16s(&res.buffers[3]);
            for r in [0usize, 15, 31, 64, 97, 127] {
                for c in [0usize, 7, 31, 64, 95, 127] {
                    let dot: f64 = (0..k).map(|kk| f64::from(a[r * k + kk]) * f64::from(b[c * k + kk])).sum();
                    let want = f64::from(r_bf16(dot as f32 + side[r * n + c]));
                    let g = f64::from(got[r * n + c]);
                    assert!((g - want).abs() <= 2e-2 * want.abs().max(1.0), "dense bw acc={is_acc} ({r},{c}): {g} vs {want}");
                }
            }
        }

        // 2. Blackwell `BatchedGemm` warp-local SMEM coalesced `ResidualAdd` across BOTH Layout F
        //    (`M=53 -> tile_m=64`, verifying `%p_row_base` guard) and Layout D (`M=128 -> tile_m=128`).
        for &(bm, bn, bk) in &[(53usize, 64usize, 128usize), (128, 64, 128)] {
            let batch = 2usize;
            let bspec = BatchedGemmSpec {
                target_sm: TargetSm::Sm103a, dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16, epilogue: GemmEpilogue::ResidualAdd,
                batch: batch as u32, m: bm as u32, n: bn as u32, k: bk as u32,
                a_km: false, b_kn: false, accumulate: false, uses_pdl: false,
                accurate: false, deterministic: true,
            };
            let bplan = plan_batched_gemm_with_facts(bspec, b300).unwrap().launch_plan.unwrap();
            let bkern = emit_batched_gemm_ptx_with_facts(bspec, b300).unwrap();
            assert!(
                bkern.module.kernels[0].directives.minnctapersm.unwrap_or(0) >= 2,
                "BatchedGemm M={bm} should size minnctapersm >= 2 when SMEM/TMEM allow, got {:?}",
                bkern.module.kernels[0].directives.minnctapersm,
            );
            let bstmts = bkern.module.kernels[0].body.stmts().unwrap();
            assert!(
                bstmts.iter().any(|s| matches!(
                    s, PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, dst, .. }, .. } if dst.len() == 4
                )) && bstmts.iter().any(|s| matches!(
                    s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 4
                )),
                "BatchedGemm M={bm} ResidualAdd must emit 16B v4 coalesced residual load+store",
            );
            let ba: Vec<f32> = (0..batch * bm * bk).map(|i| r_bf16((((i * 11 + 3) % 13) as f32 - 6.0) * 0.0625)).collect();
            let bb: Vec<f32> = (0..batch * bn * bk).map(|i| r_bf16((((i * 7 + 5) % 11) as f32 - 5.0) * 0.0625)).collect();
            let bres_in: Vec<f32> = (0..batch * bm * bn).map(|i| r_bf16((((i * 5 + 1) % 15) as f32 - 7.0) * 0.125)).collect();
            let (ae, be) = (bkern.formal_abi.tma_expectations[0], bkern.formal_abi.tma_expectations[1]);
            let out = run_ptx_grid_3d(
                &bkern.ptx_text,
                [bn.div_ceil(bplan.tile_n as usize) as u32, bm.div_ceil(bplan.tile_m as usize) as u32, batch as u32],
                bkern.threads_per_block, bkern.smem_bytes,
                &[
                    ("tmap_a", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 0, batches: batch as u32, rows: bm as u32, cols: bk as u32, box_rows: ae.box_dim[1], box_cols: ae.box_dim[0], elem_bytes: 2 }), ae.swizzle)),
                    ("tmap_b", ParamVal::Swizzled(Box::new(ParamVal::Tma3d { buf: 1, batches: batch as u32, rows: bn as u32, cols: bk as u32, box_rows: be.box_dim[1], box_cols: be.box_dim[0], elem_bytes: 2 }), be.swizzle)),
                    ("p_residual", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_batch", ParamVal::U32(batch as u32)), ("p_m", ParamVal::U32(bm as u32)),
                    ("p_n", ParamVal::U32(bn as u32)), ("p_k", ParamVal::U32(bk as u32)),
                ],
                vec![bf16_bytes(&ba), bf16_bytes(&bb), bf16_bytes(&bres_in), vec![0x55u8; batch * bm * bn * 2]],
            );
            let bgot = read_bf16s(&out.buffers[3]);
            for bi in 0..batch {
                for r in [0usize, 15, 16, bm / 2, bm - 1] {
                    for c in [0usize, 7, 16, bn / 2, bn - 1] {
                        let dot: f64 = (0..bk)
                            .map(|kk| f64::from(ba[(bi * bm + r) * bk + kk]) * f64::from(bb[(bi * bn + c) * bk + kk]))
                            .sum();
                        let idx = (bi * bm + r) * bn + c;
                        let want = f64::from(r_bf16(dot as f32 + bres_in[idx]));
                        let g = f64::from(bgot[idx]);
                        assert!((g - want).abs() <= 2e-2 * want.abs().max(1.0), "batched M={bm} b={bi} ({r},{c}): {g} vs {want}");
                    }
                }
            }
        }

        // 3. Ampere (`Sm80`/`Sm86`) Split-K `GroupedTgmm` coalesced XOR-swizzled SMEM `red.global.add.f32`
        //    across both `ep_chunk_n=32` (`tile_n=64`) and `ep_chunk_n=16` (`tile_n=32`) with ragged
        //    groups (including an empty group) and non-aligned `N=53, K=45`.
        for &(sm, tn) in &[(TargetSm::Sm80, 64u32), (TargetSm::Sm86, 32u32)] {
            let mut facts = NvidiaTargetFacts::for_sm(sm).unwrap();
            facts.multiprocessors = 2;
            let (m_tok, n_dim, k_dim, groups) = (51usize, 53usize, 45usize, 3usize);
            let offs: [i32; 4] = [0, 19, 19, 51];
            let tk = emit_grouped_tgmm_ptx_with_facts(
                GroupedGemmSpec {
                    target_sm: sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedTgmm, dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::F32, epilogue: GemmEpilogue::Plain,
                        scale_mode: GemmScaleMode::None, gather_mode: GemmGatherMode::None,
                        m: m_tok as u32, n: n_dim as u32, k: k_dim as u32, groups: groups as u32,
                        accumulate: false, tiled_scales: false, persistent: true, uses_pdl: false,
                        uses_clc: false, accurate: false, requested_tile_m: 64,
                        requested_tile_n: tn, requested_tile_k: 32, requested_stages: 2,
                        requested_splits: 2,
                    },
                    b_kn: false, b_parts: 1, epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false, round_pre_act: false,
                },
                facts,
            )
            .unwrap();
            let tstmts = tk.module.kernels[0].body.stmts().unwrap();
            assert!(
                tstmts.iter().any(|s| matches!(
                    s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Shared, src, .. }, .. } if src.len() == 2
                )) && tstmts.iter().any(|s| matches!(
                    s, PtxStmt::Op { inst: PtxInst::RedGlobal { op: RedOp::AddF32, src, .. }, .. } if src.len() == 1
                )),
                "{sm:?} tn={tn} TGMM split-K must stage via st.shared.v2.f32 and coalesce red.global.add.f32",
            );
            let dy: Vec<f32> = (0..m_tok).flat_map(|t| (0..n_dim).map(move |ni| r_bf16((((t * 13 + ni * 7 + 1) % 11) as f32 - 5.0) * 0.0625))).collect();
            let x: Vec<f32> = (0..m_tok).flat_map(|t| (0..k_dim).map(move |ki| r_bf16((((t * 5 + ki * 11 + 3) % 9) as f32 - 4.0) * 0.0625))).collect();
            let gx = match tk.formal_abi.grid_rules[0] {
                crate::codegen::abi::GridDimRule::Fixed(c) => c,
                _ => 2,
            };
            let tr = run_ptx_grid(
                &tk.ptx_text, [gx, 1], tk.threads_per_block, tk.smem_bytes,
                &[
                    ("p_dy", ParamVal::Buf(0)), ("p_x", ParamVal::Buf(1)),
                    ("p_offsets", ParamVal::Buf(2)), ("p_dw", ParamVal::Buf(3)),
                    ("p_groups", ParamVal::U32(groups as u32)), ("p_n", ParamVal::U32(n_dim as u32)),
                    ("p_k", ParamVal::U32(k_dim as u32)), ("p_m_tok", ParamVal::U32(m_tok as u32)),
                    ("p_m_src", ParamVal::U32(m_tok as u32)),
                ],
                vec![
                    bf16_bytes(&dy), bf16_bytes(&x),
                    offs.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    vec![0u8; groups * n_dim * k_dim * 4],
                ],
            );
            let dw = read_f32s(&tr.buffers[3]);
            for g in 0..groups {
                let (gs, ge) = (offs[g] as usize, offs[g + 1] as usize);
                for ni in [0usize, 7, 16, 31, n_dim - 1] {
                    for ki in [0usize, 1, 15, 31, k_dim - 1] {
                        let want: f64 = (gs..ge)
                            .map(|t| f64::from(dy[t * n_dim + ni]) * f64::from(x[t * k_dim + ki]))
                            .sum();
                        let got = f64::from(dw[(g * n_dim + ni) * k_dim + ki]);
                        assert!(
                            (got - want).abs() <= 2e-3 * want.abs().max(1.0),
                            "{sm:?} tn={tn} tgmm split-K g={g} ({ni},{ki}): {got} vs {want}",
                        );
                    }
                }
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::codegen::legalize::{
        NvidiaIsaFamily, kani_any_nvidia_target_and_facts, legalize_nvidia_request_with_facts,
    };

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_gemm_spec_to_isa_request_and_legalizer_no_panic_or_overflow() {
        let (target_sm, dtype, swizzle, facts) = kani_any_nvidia_target_and_facts();
        let spec = GemmCodegenSpec {
            symbol: String::new(),
            target_sm,
            dtype,
            tile_m: kani::any(),
            tile_n: kani::any(),
            tile_k: kani::any(),
            stages: kani::any(),
            cluster_ctas: kani::any(),
            allow_nonportable_cluster: kani::any(),
            uses_cta_group_2: kani::any(),
            uses_pdl: kani::any(),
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
            if matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
                assert!(tmem >= 32 && tmem.is_power_of_two());
                assert!(spec.tile_n <= 256);
                if spec.dtype.is_block_scaled_fp4() {
                    assert!(tmem >= spec.tile_n + 8);
                } else {
                    assert!(tmem >= spec.tile_n);
                }
            } else {
                assert_eq!(tmem, 0);
                if matches!(
                    plan.family,
                    NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma
                ) {
                    assert!((spec.tile_m as u64) * (spec.tile_n as u64) <= 192 * 128);
                }
            }
        } else if target_sm == TargetSm::Sm100a
            && dtype == MmaDType::Bf16
            && spec.tile_m == 256
            && spec.tile_n == 128
            && spec.tile_k == 64
            && spec.stages == 2
            && spec.cluster_ctas == 2
            && !spec.allow_nonportable_cluster
            && spec.uses_cta_group_2
            && spec.uses_pdl
            && swizzle == SwizzleMode::B128
        {
            panic!("valid Blackwell 2-CTA BF16 GEMM spec must legalize (non-vacuity witness)");
        }
    }
}
