//! Stage 4 unified `rows` kernel family (`sm_80` through `sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Absorbs all row-level & block-scaled GPU kernels cleanly into one hardware-derived PTX family
//! (zero static width caps, 128-bit `v4` bulk vectorization + scalar non-power-of-2 tail, SMEM
//! single-load row staging, `ROW_SHARE = 40` warp sizing, persistent backward partial-row SMEM
//! accumulation, and full `FormalKernelAbi` + `audit_kernel_ir` certification):
//! - `norm`: RMSNorm, LayerNorm, `stream_rms_norm` residual seams (including grouped mHC injected
//!   seams), all 4 Gated RMSNorm forms (`gate_after`/`gate_first` × `rounded`, `silu`/`sigmoid`),
//!   periodic-weight QK-norm/stream-norm, and fused post-norm dynamic FP8 E4M3 quantization (Fwd & Bwd)
//! - `pointwise`: SwiGLU & zero-copy packed SwiGLU (`[..., 2, H]`) Fwd & Bwd, LoopRes+/mHC
//!   `CollapsedRmsNorm` Fwd & Bwd, `MemoryBlend`/`MhcResidualMix` Fwd & Bwd, zero-spill SMEM-backed
//!   checkpointed `Sinkhorn` Fwd & Bwd, and LoopRes+ `MixedSources` depth read (`anchored` & `mixture`)
//! - `quantize`: warp-native `MxFp8` (32-elem block, OCP MX E8M0 + E4M3FN, fused gated SwiGLU+MXFP8,
//!   row/transposed/Blackwell 128×4 tiled), half-warp `NvFp4` (16-elem block, E4M3 + Blackwell
//!   `cvt.rn.satfinite.e2m1x2.f32`), MoE `TopKRouter`, and zero-atomic `GatherSum`/`GatherDot`
//! - `plan`: pure-safe Aeneas-extractable hardware planners and spec validators proved in Lean 4

pub mod chain;
pub mod depth_read;
pub mod expert_order;
pub mod gated_read;
pub mod hooked;
pub mod norm;
pub mod paged_kv;
pub mod plan;
pub mod pointwise;
pub mod primitives;
pub mod quantize;
pub mod row_map;
pub mod scan;
pub mod site_tiled;

pub use chain::{
    RowChainOp, emit_row_chain_ptx, emit_row_chain_ptx_with_facts, parse_row_chain_ops,
    plan_row_chain_with_facts, validate_row_chain_ops,
};
pub use depth_read::{
    DepthReadLayout, DepthReadSpec, depth_read_layout, emit_depth_read_ptx_with_facts,
    plan_depth_read_with_facts,
};
pub use expert_order::{
    ExpertOrderSpec, emit_expert_order_ptx, emit_expert_order_ptx_with_facts, expert_order_layout,
    plan_expert_order_with_facts,
};
pub use paged_kv::{
    PagedKvWriteLayout, PagedKvWriteSpec, emit_paged_kv_write_ptx_with_facts,
    paged_kv_write_layout, plan_paged_kv_write_with_facts,
};
pub use site_tiled::{
    CrossPassBlendLayout, CrossPassBlendSpec, L2ClipLayout, L2ClipSpec, PairRmsNormLayout,
    PairRmsNormSpec, cross_pass_blend_layout, emit_cross_pass_blend_ptx_with_facts,
    emit_l2_clip_ptx_with_facts, emit_pair_rms_norm_ptx_with_facts, l2_clip_layout,
    pair_rms_norm_layout, plan_cross_pass_blend_with_facts, plan_l2_clip_with_facts,
    plan_pair_rms_norm_with_facts,
};
pub use gated_read::{
    GatedReadHooks, GatedReadPriceOpts, GatedReadSpec, emit_gated_read_ptx_with_facts,
    plan_gated_read_with_facts,
};
pub use hooked::{CollapsedHookOut, CollapsedHooks};
pub use norm::{
    RowNormOperands, RowNormPriceOpts, emit_row_norm_bwd_ptx, emit_row_norm_bwd_ptx_hooked,
    emit_row_norm_bwd_ptx_with_facts, emit_row_norm_bwd_ptx_with_operands, emit_row_norm_fwd_ptx,
    emit_row_norm_fwd_ptx_with_facts, emit_row_norm_fwd_ptx_with_operands,
    plan_row_norm_bwd_hooked, plan_row_norm_bwd_with_facts, plan_row_norm_bwd_with_operands,
    plan_row_norm_fwd_with_facts, plan_row_norm_fwd_with_operands, row_norm_fwd_warp_per_row,
};
pub use plan::{
    BLOCK_QUANT_DUAL_SMEM_BYTES, BlockQuantFormat, BlockQuantizeSpec, ChunkedPrefixScanSpec,
    DEFAULT_SCAN_THREADS, GateActivation, GateForm, GatherRowKind, GatherRowSpec, MAX_ABI_STREAM_DIVISOR,
    MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec, PrefixScanOp,
    ROW_CHAIN_MAX_ABI_PARAMS, ROW_CONTROL_REGISTERS, ROW_UNGATED_TWO_WARP_MAX_COLS, ResidualMode,
    RouterSpec, RowCacheTier, RowChainReduce, RowChainSpec, RowLaunchPlan,
    RowNormEpilogue, RowNormKind, RowNormSpec, RowSpecError, SINKHORN_WORKING_MATRICES,
    SinkhornPlan, SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec,
    TOPK_RADIX_WORKSPACE_BYTES, TopKMaskSpec, derive_persistent_ctas, derive_row_launch_plan,
    derive_row_warps, derive_sinkhorn_plan, validate_block_quant_spec,
    validate_chunked_prefix_scan_spec, validate_gather_row_spec, validate_mhc_collapsed_spec,
    validate_mhc_stream_mix_spec, validate_mixed_sources_spec, validate_router_spec,
    validate_row_chain_spec, validate_row_norm_spec, validate_sinkhorn_spec, validate_swiglu_spec,
    validate_top_k_mask_spec,
};
pub use pointwise::{
    MhcCollapsedOptions, MhcStreamMixOptions, MixedSourcesOptions, emit_mhc_collapsed_norm_ptx,
    emit_mhc_collapsed_norm_ptx_hooked, emit_mhc_collapsed_norm_ptx_with_facts,
    emit_mhc_collapsed_norm_ptx_with_options, emit_mhc_stream_mix_ptx,
    emit_mhc_stream_mix_ptx_with_facts, emit_mhc_stream_mix_ptx_with_options,
    emit_mixed_sources_ptx, emit_mixed_sources_ptx_with_facts,
    emit_mixed_sources_ptx_with_options, emit_sinkhorn_ptx, emit_sinkhorn_ptx_with_facts,
    emit_swiglu_ptx, emit_swiglu_ptx_with_facts, plan_mhc_collapsed_norm_hooked,
    plan_mhc_collapsed_norm_with_facts, plan_mhc_collapsed_norm_with_options,
    plan_mhc_stream_mix_with_facts, plan_mhc_stream_mix_with_options,
    plan_mixed_sources_with_facts, plan_mixed_sources_with_options, plan_sinkhorn_with_facts,
    plan_swiglu_with_facts,
};
pub use primitives::PlannedRowKernel;
pub use quantize::{
    BlockQuantizeOptions, RouterGroupScore, RouterOptions, RouterScore, emit_block_quantize_ptx,
    emit_block_quantize_ptx_with_facts, emit_block_quantize_ptx_with_options, emit_gather_row_ptx,
    emit_gather_row_ptx_with_facts, emit_router_ptx, emit_router_ptx_with_facts,
    emit_router_ptx_with_options, plan_block_quantize_with_facts, plan_block_quantize_with_options,
    plan_gather_row_with_facts, plan_router_with_facts, plan_router_with_options,
};
pub use row_map::{
    RowMapOut, RowMapPriceOpts, RowMapSpec, emit_row_map_ptx_with_facts, plan_row_map_with_facts,
    row_map_price_opts,
};
pub use scan::{
    SCAN_ITEMS_PER_THREAD, ScanDType, ScanExtOp, ScanMode, emit_chunked_prefix_scan_ptx,
    emit_chunked_prefix_scan_ptx_with_facts, emit_chunked_prefix_scan_ptx_with_mode,
    emit_top_k_mask_ptx, emit_top_k_mask_ptx_with_facts, plan_chunked_prefix_scan_with_facts,
    plan_chunked_prefix_scan_with_mode, plan_top_k_mask_with_facts, validate_scan_mode,
};

#[cfg(test)]
mod tests {
    use rime_facts::TargetSm;

    use super::*;
    use crate::codegen::legalize::NvidiaTargetFacts;
    use crate::codegen::abi::{
        decode_formal_abi, encode_formal_abi, validate_stage4_launch_against_abi,
    };
    use crate::codegen::ir::audit_kernel_ir;
    use crate::codegen::reduction::ReductionIoDType;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, e4m3fn_to_f32, f16_to_f32, f32_bytes, f32_to_bf16,
        f32_to_e4m3fn_satfinite, f32_to_f16, read_bf16s, read_f32s, read_u32s, run_ptx_grid,
        s32_bytes,
    };
    use crate::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};

    const ALL_SMS: [TargetSm; 7] = [
        TargetSm::Sm80,
        TargetSm::Sm86,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ];

    fn assert_no_cta_barriers(ptx_text: &str, msg: &str) {
        let parsed = crate::codegen::machine::launch::parse_ptx_kernel_body(ptx_text)
            .expect("parse PTX kernel body");
        assert!(
            !parsed.stmts.iter().any(|stmt| matches!(
                stmt,
                crate::codegen::inst::PtxStmt::Op {
                    inst: crate::codegen::inst::PtxInst::BarSync { .. },
                    ..
                }
            )),
            "{msg}"
        );
    }

    fn buf2(dtype: BufferDType, d0: u64, d1: u64) -> BufferContract {
        BufferContract {
            dtype,
            rank: 2,
            dims: [d0, d1, 1, 1, 1],
        }
    }

    fn base_rms_spec(target_sm: TargetSm, io_dtype: ReductionIoDType) -> RowNormSpec {
        RowNormSpec {
            target_sm,
            kind: RowNormKind::RmsNorm,
            io_dtype,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 0,
        }
    }

    fn buf1(dtype: BufferDType, d0: u64) -> BufferContract {
        BufferContract {
            dtype,
            rank: 1,
            dims: [d0, 1, 1, 1, 1],
        }
    }

    fn sinkhorn_fwd_f64(logits: &[f64], h: usize, iters: usize, eps: f64) -> Vec<f64> {
        let mut a = vec![0.0f64; h * h];
        for r in 0..h {
            let row = &logits[r * h..(r + 1) * h];
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|&v| (v - m).exp()).collect();
            let s: f64 = exps.iter().sum();
            for c in 0..h {
                a[r * h + c] = exps[c] / s + eps;
            }
        }
        let col_norm = |m: &mut [f64]| {
            for c in 0..h {
                let mut s = eps;
                for r in 0..h {
                    s += m[r * h + c];
                }
                for r in 0..h {
                    m[r * h + c] /= s;
                }
            }
        };
        let row_norm = |m: &mut [f64]| {
            for r in 0..h {
                let mut s = eps;
                for c in 0..h {
                    s += m[r * h + c];
                }
                for c in 0..h {
                    m[r * h + c] /= s;
                }
            }
        };
        col_norm(&mut a);
        for _ in 1..iters {
            row_norm(&mut a);
            col_norm(&mut a);
        }
        a
    }

    #[test]
    fn row_hardware_planner_preserves_measured_warp_persistent_sinkhorn_and_gather_policies() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();

        // ROW_SHARE = 40: 1 warp <= 128 (ungated & gated), 2 warps <= 2560, 8 warps > 2560; 4 warps gated > 128.
        assert_eq!(derive_row_warps(128, false, 0, h100).unwrap(), 1);
        assert_eq!(derive_row_warps(128, true, 0, h100).unwrap(), 1);
        assert_eq!(derive_row_warps(2560, false, 0, h100).unwrap(), 2);
        assert_eq!(derive_row_warps(4096, false, 0, h100).unwrap(), 8);
        assert_eq!(derive_row_warps(2560, true, 0, h100).unwrap(), 4);

        let p2560 = derive_row_launch_plan(ReductionIoDType::Bf16, 2560, 1, false, 0, b200).unwrap();
        assert!(matches!(p2560.cache_tier, RowCacheTier::SmemStaged { .. }));
        assert_eq!(p2560.vec_elems, 8);
        assert_eq!(p2560.threads_per_block, 64);

        let p_huge = derive_row_launch_plan(ReductionIoDType::F32, 131_072, 1, false, 0, b200).unwrap();
        assert_eq!(p_huge.cache_tier, RowCacheTier::Streaming);
        assert_eq!(p_huge.stage_smem_bytes, 0);
        assert!(p_huge.total_smem_bytes <= b200.max_smem_bytes);

        let ctas_p1 = derive_persistent_ctas(12_288, 2, 1, h100).unwrap();
        assert!((1..=12_288).contains(&ctas_p1));
        assert_eq!(
            derive_persistent_ctas(12_288, 1, 1, h100).unwrap(),
            h100.multiprocessors * 32,
            "1-warp rows target 32 warps/SM persistent occupancy"
        );
        let ctas_p4 = derive_persistent_ctas(12_288, 4, 4, h100).unwrap();
        assert_eq!(ctas_p4 % 4, 0);

        // Sinkhorn H=4 I=20 B200 forward is register-resident (0 B SMEM); backward keeps working
        // state in registers and all 19 checkpoints in SMEM; H=8 I=20 backward uses SMEM cleanly!
        let sk4_fwd = derive_sinkhorn_plan(4, 20, false, 4, b200).unwrap();
        assert!(sk4_fwd.working_in_regs);
        assert_eq!(sk4_fwd.smem_bytes, 0);
        assert_eq!(sk4_fwd.per_thread_floats, 0);
        assert_eq!(sk4_fwd.min_cta_per_sm, 2);

        let sk8_fwd = derive_sinkhorn_plan(8, 20, false, 4, b200).unwrap();
        assert!(sk8_fwd.working_in_regs);
        assert_eq!(sk8_fwd.smem_bytes, 0);
        assert_eq!(sk8_fwd.min_cta_per_sm, 2);

        // H=12 fwd with 256 threads keeps 144 matrix floats + 48 control regs = 192 regs/thread,
        // which fits 1 CTA/SM (255 regs/thread) but not 2 CTAs/SM (128 regs/thread): must emit min_cta_per_sm=1.
        let sk12_t256 = derive_sinkhorn_plan(12, 20, false, 8, b200).unwrap();
        assert!(sk12_t256.working_in_regs);
        assert_eq!(sk12_t256.smem_bytes, 0);
        assert_eq!(sk12_t256.min_cta_per_sm, 1);

        let sk16_fwd = derive_sinkhorn_plan(16, 20, false, 4, b200).unwrap();
        assert!(!sk16_fwd.working_in_regs);
        assert_eq!(sk16_fwd.per_thread_floats, 256);
        assert!(sk16_fwd.smem_bytes > 0 && sk16_fwd.smem_bytes <= b200.max_smem_bytes);

        // H=4 I=20 backward trades full 152 KiB checkpointing (1 CTA/SM) for occupancy-aware
        // stride-3 checkpointing (7 checkpoints = 56 KiB <= smem_per_sm / 3 - reserved, 3 CTAs/SM).
        let sk4 = derive_sinkhorn_plan(4, 20, true, 4, b200).unwrap();
        let b200_three_cta_cap = (b200.smem_per_sm / 3)
            .saturating_sub(b200.reserved_smem_per_cta)
            .min(b200.max_smem_bytes);
        assert!(sk4.working_in_regs);
        assert_eq!(sk4.min_cta_per_sm, 2);
        assert_eq!(sk4.kept_checkpoints, 7);
        assert_eq!(sk4.checkpoint_every, 3);
        assert_eq!(sk4.per_thread_floats, 7 * 16);
        assert!(sk4.smem_bytes <= b200_three_cta_cap);

        // Hardware CTA slots (`resident_blocks`) and per-CTA SMEM reserve bound the occupancy loop:
        // capping to 2 CTA slots keeps stride-2 (10 checkpoints) rather than squeezing to 3 CTAs/SM,
        // and raising per-CTA reserve so 2 CTAs cannot fit forces `min_cta_per_sm = 1`.
        let mut two_slot_b200 = b200;
        two_slot_b200.resident_blocks = 2;
        let sk4_two_slot = derive_sinkhorn_plan(4, 20, true, 4, two_slot_b200).unwrap();
        assert_eq!(sk4_two_slot.kept_checkpoints, 10);
        assert_eq!(sk4_two_slot.checkpoint_every, 2);
        assert_eq!(sk4_two_slot.min_cta_per_sm, 2);
        let mut high_reserve = b200;
        high_reserve.reserved_smem_per_cta = b200.smem_per_sm / 2 + 1;
        let sk4_high_res = derive_sinkhorn_plan(4, 20, true, 4, high_reserve).unwrap();
        assert_eq!(sk4_high_res.kept_checkpoints, 19);
        assert_eq!(sk4_high_res.checkpoint_every, 1);
        assert_eq!(sk4_high_res.min_cta_per_sm, 1);

        let sk4_short = derive_sinkhorn_plan(4, 4, true, 4, b200).unwrap();
        assert_eq!(sk4_short.kept_checkpoints, 3);
        assert_eq!(sk4_short.checkpoint_every, 1);
        assert_eq!(sk4_short.min_cta_per_sm, 2);

        let sk8 = derive_sinkhorn_plan(8, 20, true, 4, b200).unwrap();
        assert!(!sk8.working_in_regs);
        assert_eq!(sk8.threads_per_block, 128);
        assert_eq!(sk8.kept_checkpoints, 1);
        assert!(sk8.smem_bytes <= b200.max_smem_bytes);

        // Gather route capacity is derived from SMEM, supporting routes=64 after a legal K=64 router.
        let g64 = validate_gather_row_spec(
            GatherRowSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                kind: GatherRowKind::GatherSum,
                routes: 64,
                has_weights: true,
                has_initial: false,
                uses_pdl: true,
                threads_per_block: 128,
                row_width_hint: 2560,
            },
            b200,
        )
        .unwrap();
        assert!(g64.stage_smem_bytes >= 64 * 8);
        assert!(g64.total_smem_bytes <= b200.max_smem_bytes);
    }

    #[test]
    fn norm_abi_and_all_sm_audit_certify_non_pow2_widths() {
        for sm in ALL_SMS {
            let pdl = matches!(
                sm,
                TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
            );
            let spec = RowNormSpec {
                residual: ResidualMode::Add,
                weight_offset: true,
                has_stream_cotangent: true,
                uses_pdl: pdl,
                row_width_hint: 2560,
                ..base_rms_spec(sm, ReductionIoDType::Bf16)
            };
            let fwd = emit_row_norm_fwd_ptx(spec).expect("stream rmsnorm fwd emits");
            audit_kernel_ir(&fwd.module.kernels[0]).unwrap();
            for (rows, cols) in [(257u64, 2560u64), (17u64, 127u64)] {
                let abi_rt = decode_formal_abi(&encode_formal_abi(&fwd.formal_abi).unwrap()).unwrap();
                assert_eq!(abi_rt, fwd.formal_abi);
                validate_stage4_launch_against_abi(
                    &fwd.formal_abi,
                    &[
                        KernelParamBinding::DeviceArg(0),
                        KernelParamBinding::DeviceRet(0),
                        KernelParamBinding::DeviceRet(1),
                        KernelParamBinding::DeviceRet(2),
                        KernelParamBinding::DeviceArg(1),
                        KernelParamBinding::DeviceArg(2),
                        KernelParamBinding::ScalarU32(rows as u32),
                        KernelParamBinding::ScalarU32(cols as u32),
                        KernelParamBinding::ScalarF32Bits(1e-6f32.to_bits()),
                    ],
                    sm,
                    &[
                        buf2(BufferDType::Bf16, rows, cols),
                        buf1(BufferDType::Bf16, cols),
                        buf2(BufferDType::Bf16, rows, cols),
                    ],
                    &[
                        buf2(BufferDType::Bf16, rows, cols),
                        buf2(BufferDType::Bf16, rows, cols),
                        buf1(BufferDType::F32, rows),
                    ],
                    [rows as u32, 1, 1],
                    fwd.formal_abi.required_block,
                    fwd.formal_abi.required_cluster,
                    fwd.smem_bytes,
                    Some(&[]),
                )
                .unwrap();
            }

            let bwd = emit_row_norm_bwd_ptx(spec).expect("stream rmsnorm bwd emits");
            audit_kernel_ir(&bwd.module.kernels[0]).unwrap();
            validate_stage4_launch_against_abi(
                &bwd.formal_abi,
                &[
                    KernelParamBinding::DeviceArg(0),
                    KernelParamBinding::DeviceArg(1),
                    KernelParamBinding::DeviceArg(2),
                    KernelParamBinding::DeviceArg(3),
                    KernelParamBinding::DeviceArg(4),
                    KernelParamBinding::DeviceRet(0),
                    KernelParamBinding::DeviceRet(1),
                    KernelParamBinding::ScalarU32(512),
                    KernelParamBinding::ScalarU32(2560),
                ],
                sm,
                &[
                    buf2(BufferDType::Bf16, 512, 2560),
                    buf2(BufferDType::Bf16, 512, 2560),
                    buf1(BufferDType::F32, 512),
                    buf1(BufferDType::Bf16, 2560),
                    buf2(BufferDType::Bf16, 512, 2560),
                ],
                &[
                    buf2(BufferDType::Bf16, 512, 2560),
                    buf2(BufferDType::F32, 128, 2560),
                ],
                [128, 1, 1],
                bwd.formal_abi.required_block,
                bwd.formal_abi.required_cluster,
                bwd.smem_bytes,
                Some(&[]),
            )
            .unwrap();
        }
    }

    /// Behavioral witness (F1): Router ABI enforces `E >= K` and raw PTX guards `E < K`;
    /// GatherSum and GatherDot bind `source_rows` in ABI and ignore negative/OOB S32 routes
    /// without forming out-of-bounds addresses.
    #[test]
    fn behavioral_witness_router_ek_and_gather_bounds() {
        let rt = emit_router_ptx(RouterSpec {
            target_sm: TargetSm::Sm100a,
            top_k: 2,
            renormalize: true,
            emit_counts: true,
            accurate: true,
            uses_pdl: true,
            threads_per_block: 64,
        })
        .unwrap();
        let abi_rt = decode_formal_abi(&encode_formal_abi(&rt.formal_abi).unwrap()).unwrap();
        assert_eq!(abi_rt, rt.formal_abi);

        // ABI MUST reject E=1 < K=2.
        let bad = validate_stage4_launch_against_abi(
            &rt.formal_abi,
            &[
                KernelParamBinding::DeviceArg(0),
                KernelParamBinding::DeviceRet(0),
                KernelParamBinding::DeviceRet(1),
                KernelParamBinding::DeviceRet(2),
                KernelParamBinding::DeviceRet(3),
                KernelParamBinding::ScalarU32(1),
                KernelParamBinding::ScalarU32(1),
            ],
            TargetSm::Sm100a,
            &[buf2(BufferDType::F32, 1, 1)],
            &[
                buf2(BufferDType::F32, 1, 2),
                buf2(BufferDType::S32, 1, 2),
                buf2(BufferDType::F32, 1, 1),
                buf1(BufferDType::S32, 1),
            ],
            [1, 1, 1],
            rt.formal_abi.required_block,
            rt.formal_abi.required_cluster,
            rt.smem_bytes,
            Some(&[]),
        );
        assert!(bad.is_err(), "router ABI must reject E=1 < K=2");

        // Raw PTX with E=1 < K=2 exits cleanly with sentinel outputs untouched (no index E=1 write).
        let sentinel_idx = vec![0x77u8; 8];
        let res_bad = run_ptx_grid(
            &rt.ptx_text,
            [1, 1],
            rt.threads_per_block,
            rt.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_weights", ParamVal::Buf(1)),
                ("p_indices", ParamVal::Buf(2)),
                ("p_scores", ParamVal::Buf(3)),
                ("p_counts", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(1)),
                ("p_experts", ParamVal::U32(1)),
            ],
            vec![f32_bytes(&[0.0]), vec![0u8; 8], sentinel_idx.clone(), vec![0u8; 4], vec![0u8; 4]],
        );
        assert_eq!(res_bad.buffers[2], sentinel_idx);

        // Legal E=2, K=2 produces exact indices [1, 0], renormalized weights, counts [1, 1].
        let res_ok = run_ptx_grid(
            &rt.ptx_text,
            [1, 1],
            rt.threads_per_block,
            rt.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_weights", ParamVal::Buf(1)),
                ("p_indices", ParamVal::Buf(2)),
                ("p_scores", ParamVal::Buf(3)),
                ("p_counts", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(1)),
                ("p_experts", ParamVal::U32(2)),
            ],
            vec![f32_bytes(&[0.0, 1.0]), vec![0u8; 8], vec![0u8; 8], vec![0u8; 8], vec![0u8; 8]],
        );
        assert_eq!(read_u32s(&res_ok.buffers[2]), vec![1, 0]);
        assert_eq!(read_u32s(&res_ok.buffers[4]), vec![1, 1]);
        let w = read_f32s(&res_ok.buffers[1]);
        let e1 = 1.0f32.exp();
        assert!((w[0] - e1 / (1.0 + e1)).abs() < 1e-5);
        assert!((w[1] - 1.0 / (1.0 + e1)).abs() < 1e-5);

        // GatherSum & GatherDot with negative (-1) and OOB (2 == src_rows) routes never dereference OOB.
        let src_vals = vec![
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // row 0
            10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, // row 1
        ];
        let tbl = vec![0i32, -1, 2, 1];
        let wgt = vec![0.5f32, 99.0, 99.0, 0.25];
        let init = vec![100.0f32; 8];

        let gs = emit_gather_row_ptx(GatherRowSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            out_dtype: ReductionIoDType::F32,
            kind: GatherRowKind::GatherSum,
            routes: 4,
            has_weights: true,
            has_initial: true,
            uses_pdl: true,
            threads_per_block: 32,
            row_width_hint: 8,
        })
        .unwrap();
        let gs_res = run_ptx_grid(
            &gs.ptx_text,
            [1, 1],
            gs.threads_per_block,
            gs.smem_bytes,
            &[
                ("p_rows", ParamVal::Buf(0)),
                ("p_table", ParamVal::Buf(1)),
                ("p_weights", ParamVal::Buf(2)),
                ("p_init", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_src_rows", ParamVal::U32(2)),
                ("p_tokens", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(8)),
            ],
            vec![
                f32_bytes(&src_vals),
                s32_bytes(&tbl),
                f32_bytes(&wgt),
                f32_bytes(&init),
                vec![0u8; 32],
            ],
        );
        let gs_out = read_f32s(&gs_res.buffers[4]);
        for c in 0..8 {
            let expected = src_vals[8 + c].mul_add(0.25, src_vals[c].mul_add(0.5, 0.0)) + 100.0;
            assert_eq!(gs_out[c].to_bits(), expected.to_bits(), "col {c}: got {} exp {expected}", gs_out[c]);
        }

        let gd = emit_gather_row_ptx(GatherRowSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            out_dtype: ReductionIoDType::F32,
            kind: GatherRowKind::GatherDot,
            routes: 4,
            has_weights: false,
            has_initial: false,
            uses_pdl: true,
            threads_per_block: 32,
            row_width_hint: 8,
        })
        .unwrap();
        let ag = vec![1.0f32; 8];
        let gd_res = run_ptx_grid(
            &gd.ptx_text,
            [1, 1],
            gd.threads_per_block,
            gd.smem_bytes,
            &[
                ("p_rows", ParamVal::Buf(0)),
                ("p_table", ParamVal::Buf(1)),
                ("p_against", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_src_rows", ParamVal::U32(2)),
                ("p_tokens", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(8)),
            ],
            vec![f32_bytes(&src_vals), s32_bytes(&tbl), f32_bytes(&ag), vec![0u8; 16]],
        );
        let gd_out = read_f32s(&gd_res.buffers[3]);
        assert!((gd_out[0] - 36.0).abs() < 1e-5);
        assert_eq!(gd_out[1], 0.0);
        assert_eq!(gd_out[2], 0.0);
        assert!((gd_out[3] - 360.0).abs() < 1e-5);
    }

    /// Behavioral witness (F2): NVFP4 uses exact `held * fp32(1/6)` (`0f3e2aaaab`), yielding
    /// scale byte `0x3d` and second E2M1 code `3` (not `0x3c` / `4` from `held / 6.0`).
    #[test]
    fn behavioral_witness_nvfp4_reciprocal_six_exact_bits() {
        let nv = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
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

        let mut x = vec![0.0f32; 16];
        x[0] = 1.875;
        x[1] = 1.125;
        let res = run_ptx_grid(
            &nv.ptx_text,
            [1, 1],
            nv.threads_per_block,
            nv.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_codes", ParamVal::Buf(1)),
                ("p_scales", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(16)),
                ("p_tensor_scale", ParamVal::F32(0.2)),
            ],
            vec![bf16_bytes(&x), vec![0u8; 8], vec![0u8; 1]],
        );
        assert_eq!(res.buffers[2][0], 0x3d, "NVFP4 scale byte must be 0x3d (1.625), not 0x3c");
        let code0 = res.buffers[1][0] & 0x0f;
        let code1 = (res.buffers[1][0] >> 4) & 0x0f;
        assert_eq!(code0, 7, "first code must be E2M1 7 (6.0)");
        assert_eq!(code1, 5, "second code must be E2M1 5 (3.0), not 6 (4.0)");
    }

    /// Behavioral witness (F3): Gate-first preserves unrounded FP32 across warp-per-row
    /// register-resident (`D=128`/`131`), single-reg multi-warp (`D=512`), SMEM-staged
    /// (`D=515`/`576` + FP8 `D=128`), and streaming.
    #[test]
    fn behavioral_witness_gate_first_fp32_staged_vs_streaming_parity() {
        #[derive(Clone, Copy)]
        enum ModeExpect {
            WprZeroSmem,
            SingleRegScratchOnly,
            StagedFp32Smem,
        }
        let pad_buf = |pad: usize, raw: &[u8]| -> Vec<u8> {
            let mut out = vec![0x5Au8; pad];
            out.extend_from_slice(raw);
            out
        };
        for (cols, epilogue, expect) in [
            (128u32, RowNormEpilogue::Plain, ModeExpect::WprZeroSmem),
            (131u32, RowNormEpilogue::Plain, ModeExpect::WprZeroSmem),
            (512u32, RowNormEpilogue::Plain, ModeExpect::SingleRegScratchOnly),
            (515u32, RowNormEpilogue::Plain, ModeExpect::StagedFp32Smem),
            (576u32, RowNormEpilogue::Plain, ModeExpect::StagedFp32Smem),
            (128u32, RowNormEpilogue::RowQuantizeFp8E4M3, ModeExpect::StagedFp32Smem),
        ] {
            let make_spec = |hint: u32| RowNormSpec {
                gate_form: GateForm::GateFirst,
                gate_activation: GateActivation::Sigmoid,
                epilogue,
                accurate: true,
                threads_per_block: 64,
                row_width_hint: hint,
                ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
            };
            let staged = emit_row_norm_fwd_ptx(make_spec(cols)).unwrap();
            // `hint = 0` drops SMEM staging, and launching with 2B-misaligned pointers disables
            // `%p_vec`/`%p_single` so the reference executes true 2-pass scalar streaming.
            let stream = emit_row_norm_fwd_ptx(make_spec(0)).unwrap();
            match expect {
                ModeExpect::StagedFp32Smem => {
                    assert!(
                        staged.smem_bytes > stream.smem_bytes,
                        "staged path must allocate FP32 SMEM for cols={cols}"
                    );
                }
                ModeExpect::SingleRegScratchOnly => {
                    assert_eq!(
                        staged.smem_bytes, stream.smem_bytes,
                        "single-reg gate-first path must keep scratch-only SMEM for cols={cols}"
                    );
                }
                ModeExpect::WprZeroSmem => {
                    assert_eq!(staged.smem_bytes, 0, "narrow warp-per-row path must use zero SMEM for cols={cols}");
                    assert_no_cta_barriers(&staged.ptx_text, "narrow warp-per-row path must emit zero CTA barriers");
                }
            }

            let x = bf16_bytes(&vec![1.0f32; cols as usize]);
            let w = bf16_bytes(&vec![1.0f32; cols as usize]);
            let g = bf16_bytes(&vec![bf16_to_f32(0x3dcd); cols as usize]); // exact 0.10009765625

            let run_one = |k: &crate::codegen::ir::GeneratedKernel, pad: usize| {
                let is_fp8 = matches!(epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
                let y_len = if is_fp8 { cols as usize } else { (cols * 2) as usize };
                let p_at = |idx: usize| if pad > 0 { ParamVal::BufFrom(idx, pad) } else { ParamVal::Buf(idx) };
                let mut params = vec![
                    ("p_x", p_at(0)),
                    ("p_y", p_at(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                ];
                let mut bufs = vec![pad_buf(pad, &x), vec![0u8; pad + y_len], vec![0u8; 4]];
                if is_fp8 {
                    params.push(("p_scale_out", ParamVal::Buf(bufs.len())));
                    bufs.push(vec![0u8; 4]);
                }
                params.push(("p_w", p_at(bufs.len())));
                bufs.push(pad_buf(pad, &w));
                params.push(("p_gate", p_at(bufs.len())));
                bufs.push(pad_buf(pad, &g));
                params.push(("p_rows", ParamVal::U32(1)));
                params.push(("p_cols", ParamVal::U32(cols)));
                params.push(("p_eps", ParamVal::F32(1e-5)));
                run_ptx_grid(&k.ptx_text, [1, 1], k.threads_per_block, k.smem_bytes, &params, bufs)
            };

            let r_staged = run_one(&staged, 0);
            let r_stream = run_one(&stream, 2);
            assert_eq!(
                r_staged.buffers[1].as_slice(),
                &r_stream.buffers[1][2..],
                "gate-first staged vs streaming mismatch for cols={cols} epilogue={epilogue:?}"
            );
            if matches!(epilogue, RowNormEpilogue::Plain) {
                let ys = read_bf16s(&r_staged.buffers[1]);
                for (i, &v) in ys.iter().enumerate() {
                    assert_eq!(v, 1.0f32, "col {i} expected 1.0 (not 0.99609375), got {v}");
                }
            }
        }
    }

    /// Behavioral witness (F4): Single-warp (`threads=32`) aligned BF16 `D=128` accurate LayerNorm,
    /// FP8 row norm, and persistent multi-row `MhcCollapsedNorm` backward execute with ZERO
    /// cross-lane SMEM RAW/WAR/WAW ordering hazards under strict barrier tracking.
    #[test]
    fn behavioral_witness_single_warp_smem_ordering_and_persistent_pre_reuse() {
        let cols = 128usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32) - 3.0).collect();
        let w = vec![1.0f32; cols];
        let b = vec![0.0f32; cols];

        // 1. Single-warp aligned BF16 accurate LayerNorm (v4 store -> scalar cvar cross-lane read).
        let ln = emit_row_norm_fwd_ptx(RowNormSpec {
            kind: RowNormKind::LayerNorm,
            gate_activation: GateActivation::Sigmoid,
            has_bias: true,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: 512,
            ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
        })
        .unwrap();
        let ln_res = run_ptx_grid(
            &ln.ptx_text,
            [1, 1],
            32,
            ln.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_y", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_stat1", ParamVal::Buf(3)),
                ("p_w", ParamVal::Buf(4)),
                ("p_b", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(128)),
                ("p_eps", ParamVal::F32(1e-5)),
            ],
            vec![
                bf16_bytes(&x),
                vec![0u8; cols * 2],
                vec![0u8; 4],
                vec![0u8; 4],
                bf16_bytes(&w),
                bf16_bytes(&b),
            ],
        );
        let ln_y = read_bf16s(&ln_res.buffers[1]);
        let y_mean: f32 = ln_y.iter().sum::<f32>() / (cols as f32);
        assert!(y_mean.abs() < 1e-2, "1-warp LayerNorm mean should be ~0, got {y_mean}");

        // 1b. Multi-row-per-CTA warp-resident gated RMSNorm (D=128 BF16, F32 weight, non-multiple
        //     rows=19 at 4 and 16 rows/CTA) and runtime wider/OOB fallback (rows=5, cols=192).
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let wpr_ops = RowNormOperands {
            weight_dtype: Some(ReductionIoDType::F32),
            ..Default::default()
        };
        for tpb in [128u32, 512u32] {
            let warps = tpb / 32;
            let wpr_spec = RowNormSpec {
                gate_form: GateForm::GateAfter,
                threads_per_block: tpb,
                row_width_hint: 128,
                ..base_rms_spec(TargetSm::Sm90a, ReductionIoDType::Bf16)
            };
            let wpr = emit_row_norm_fwd_ptx_with_operands(wpr_spec, wpr_ops, h100).unwrap();
            assert_eq!(wpr.smem_bytes, 0);
            assert_no_cta_barriers(&wpr.ptx_text, "multi-row warp-per-row path must emit zero CTA barriers");
            assert_eq!(
                wpr.formal_abi.grid_rules[0],
                crate::codegen::abi::GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: warps, mul: 1 }
            );
            for &(nrows, ncols) in &[(19usize, 128usize), (5usize, 192usize)] {
                let x_vals: Vec<f32> = (0..nrows * ncols)
                    .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.125)
                    .collect();
                let g_vals: Vec<f32> = (0..nrows * ncols)
                    .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.125)
                    .collect();
                let w_vals: Vec<f32> = (0..ncols)
                    .map(|j| 0.75 + ((j % 9) as f32) * 0.0625)
                    .collect();
                let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let grid_x = nrows.div_ceil(warps as usize) as u32;
                let res = run_ptx_grid(
                    &wpr.ptx_text,
                    [grid_x, 1],
                    wpr.threads_per_block,
                    wpr.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_y", ParamVal::Buf(1)),
                        ("p_stat0", ParamVal::Buf(2)),
                        ("p_w", ParamVal::Buf(3)),
                        ("p_gate", ParamVal::Buf(4)),
                        ("p_rows", ParamVal::U32(nrows as u32)),
                        ("p_cols", ParamVal::U32(ncols as u32)),
                        ("p_eps", ParamVal::F32(1e-6)),
                    ],
                    vec![
                        bf16_bytes(&x_vals),
                        vec![0u8; nrows * ncols * 2],
                        vec![0u8; nrows * 4],
                        w_bytes,
                        bf16_bytes(&g_vals),
                    ],
                );
                let got_y = read_bf16s(&res.buffers[1]);
                let got_msq: Vec<f32> = res.buffers[2]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                let x_q = read_bf16s(&bf16_bytes(&x_vals));
                let g_q = read_bf16s(&bf16_bytes(&g_vals));
                for r in 0..nrows {
                    let row_x = &x_q[r * ncols..(r + 1) * ncols];
                    let row_g = &g_q[r * ncols..(r + 1) * ncols];
                    let msq: f64 = row_x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
                        / (ncols as f64)
                        + 1e-6;
                    assert!(
                        (f64::from(got_msq[r]) - msq).abs() <= 1e-4 * msq.max(1.0),
                        "tpb={tpb} row {r} cols={ncols} msq mismatch: got {} want {msq}",
                        got_msq[r]
                    );
                    let inv = 1.0 / msq.sqrt();
                    for c in 0..ncols {
                        let g = f64::from(row_g[c]);
                        let silu = g / (1.0 + (-g).exp());
                        let want = f64::from(row_x[c]) * inv * f64::from(w_vals[c]) * silu;
                        let got = f64::from(got_y[r * ncols + c]);
                        assert!(
                            (got - want).abs() <= 2e-2 * want.abs().max(1.0),
                            "tpb={tpb} row {r} col {c} cols={ncols}: got {got} want {want}"
                        );
                    }
                }
            }
        }

        // 2. Single-warp aligned BF16 FP8 row norm (v4 store -> scalar FP8 absmax/out cross-lane read).
        let fp8 = emit_row_norm_fwd_ptx(RowNormSpec {
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::RowQuantizeFp8E4M3,
            has_weight: false,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: 512,
            ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
        })
        .unwrap();
        let fp8_res = run_ptx_grid(
            &fp8.ptx_text,
            [1, 1],
            32,
            fp8.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_y", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_scale_out", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(128)),
                ("p_eps", ParamVal::F32(1e-5)),
            ],
            vec![bf16_bytes(&x), vec![0u8; cols], vec![0u8; 4], vec![0u8; 4]],
        );
        assert!(read_f32s(&fp8_res.buffers[3])[0] > 0.0);

        // 3. Persistent 1-warp MhcCollapsedNorm backward with 2 rows per CTA reusing `pre_base`.
        let mhc = emit_mhc_collapsed_norm_ptx(MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            streams: 2,
            has_weight: true,
            weight_offset: false,
            after_cast: false,
            backward: true,
            has_read_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 32,
        })
        .unwrap();
        let rows = 2usize;
        let d = 32usize;
        let streams_in = vec![1.0f32; rows * 2 * d];
        let pre = vec![0.5f32, 0.5, 0.25, 0.75];
        let dy = vec![1.0f32; rows * d];
        let msq = vec![1.0f32; rows];
        let w_mhc = vec![1.0f32; d];
        let mhc_res = run_ptx_grid(
            &mhc.ptx_text,
            [1, 1], // 1 CTA processes both rows -> exercises `pre_base` reuse across rows!
            32,
            mhc.smem_bytes,
            &[
                ("p_streams", ParamVal::Buf(0)),
                ("p_pre", ParamVal::Buf(1)),
                ("p_dy", ParamVal::Buf(2)),
                ("p_msq", ParamVal::Buf(3)),
                ("p_w", ParamVal::Buf(4)),
                ("p_dstreams", ParamVal::Buf(5)),
                ("p_dpre", ParamVal::Buf(6)),
                ("p_dw", ParamVal::Buf(7)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                f32_bytes(&streams_in),
                f32_bytes(&pre),
                f32_bytes(&dy),
                f32_bytes(&msq),
                f32_bytes(&w_mhc),
                vec![0u8; rows * 2 * d * 4],
                vec![0u8; rows * 2 * 4],
                vec![0u8; d * 4],
            ],
        );
        let dw_out = read_f32s(&mhc_res.buffers[7]);
        assert!((dw_out[0] - 2.0).abs() < 1e-4, "expected dw=2.0 across 2 rows, got {}", dw_out[0]);
    }

    /// Behavioral witness (F5): Accurate sigmoid backward uses `s(x) * s(-x)` (non-zero at gate=17)
    /// and LayerNorm `after_cast` backward keeps unrounded centered values for `dx` while casting `dw`.
    #[test]
    fn behavioral_witness_accurate_sigmoid_slope_and_layernorm_after_cast_jacobian() {
        // 1. Gate-after accurate sigmoid at gate = 17.0 (`dgate ≈ 4.1399e-8`, NOT 0).
        let ga_bwd = emit_row_norm_bwd_ptx(RowNormSpec {
            gate_form: GateForm::GateAfter,
            gate_activation: GateActivation::Sigmoid,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: 32,
            ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::F32)
        })
        .unwrap();
        let d = 32usize;
        let ga_res = run_ptx_grid(
            &ga_bwd.ptx_text,
            [1, 1],
            32,
            ga_bwd.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_gate", ParamVal::Buf(4)),
                ("p_dx", ParamVal::Buf(5)),
                ("p_dgate", ParamVal::Buf(6)),
                ("p_dw", ParamVal::Buf(7)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                f32_bytes(&vec![1.0; d]),
                f32_bytes(&vec![1.0; d]),
                f32_bytes(&[1.0]),
                f32_bytes(&vec![1.0; d]),
                f32_bytes(&vec![17.0; d]),
                vec![0u8; d * 4],
                vec![0u8; d * 4],
                vec![0u8; d * 4],
            ],
        );
        let dgate = read_f32s(&ga_res.buffers[6])[0];
        let expected_dg = (-17.0f64).exp() / (1.0 + (-17.0f64).exp()).powi(2);
        assert!(
            ((dgate as f64) - expected_dg).abs() / expected_dg < 1e-4,
            "gate=17 accurate sigmoid dgate={dgate:e}, expected {expected_dg:e}"
        );

        // 2. LayerNorm BF16 `after_cast=true`, alternating +-1 x=dy, w=1, eps=0.001:
        // `dx ≈ +-0.0009985` (NOT 0.0!) and `dw` uses rounded `bf16(xhat) = +-1.0` -> `dw = 1.0`.
        let ln_bwd = emit_row_norm_bwd_ptx(RowNormSpec {
            kind: RowNormKind::LayerNorm,
            gate_activation: GateActivation::Sigmoid,
            after_cast: true,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: 32,
            ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
        })
        .unwrap();
        let alt: Vec<f32> = (0..d).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let ln_res = run_ptx_grid(
            &ln_bwd.ptx_text,
            [1, 1],
            32,
            ln_bwd.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_stat1", ParamVal::Buf(3)),
                ("p_w", ParamVal::Buf(4)),
                ("p_dx", ParamVal::Buf(5)),
                ("p_dw", ParamVal::Buf(6)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                bf16_bytes(&alt),
                bf16_bytes(&alt),
                f32_bytes(&[0.0]),
                f32_bytes(&[1.001]),
                bf16_bytes(&vec![1.0; d]),
                vec![0u8; d * 2],
                vec![0u8; d * 4],
            ],
        );
        let dx = read_bf16s(&ln_res.buffers[5]);
        let dw = read_f32s(&ln_res.buffers[6]);
        let expected_dx = (1.0f64 / 1.001f64.sqrt()) * (1.0 - 1.0 / 1.001);
        assert!(
            ((dx[0] as f64) - expected_dx).abs() < 2e-5,
            "LayerNorm after_cast dx[0]={}, expected ~{expected_dx}",
            dx[0]
        );
        assert!(
            ((dx[1] as f64) + expected_dx).abs() < 2e-5,
            "LayerNorm after_cast dx[1]={}, expected ~-{expected_dx}",
            dx[1]
        );
        assert_eq!(dw[0], 1.0, "dw must still use bf16-rounded xhat");

        // 3. LayerNorm BF16 `after_cast=true` + `inverse_rounded=true`, alternating +-1 x=dy,
        // w=1, msq=1.001: forward rounds inv to q=1.0, cast pullback gives
        // `dx ≈ +-(1 - 1.001^(-3/2)) ≈ +-0.001498` (NOT 0.0!) and `dw = 1.0`.
        let ln_ir_bwd = emit_row_norm_bwd_ptx(RowNormSpec {
            kind: RowNormKind::LayerNorm,
            gate_activation: GateActivation::Sigmoid,
            after_cast: true,
            inverse_rounded: true,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: 32,
            ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
        })
        .unwrap();
        let ln_ir_res = run_ptx_grid(
            &ln_ir_bwd.ptx_text,
            [1, 1],
            32,
            ln_ir_bwd.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_stat1", ParamVal::Buf(3)),
                ("p_w", ParamVal::Buf(4)),
                ("p_dx", ParamVal::Buf(5)),
                ("p_dw", ParamVal::Buf(6)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                bf16_bytes(&alt),
                bf16_bytes(&alt),
                f32_bytes(&[0.0]),
                f32_bytes(&[1.001]),
                bf16_bytes(&vec![1.0; d]),
                vec![0u8; d * 2],
                vec![0u8; d * 4],
            ],
        );
        let dx_ir = read_bf16s(&ln_ir_res.buffers[5]);
        let dw_ir = read_f32s(&ln_ir_res.buffers[6]);
        let expected_dx_ir = 1.0f64 - 1.001f64.powf(-1.5);
        assert!(
            ((dx_ir[0] as f64) - expected_dx_ir).abs() < 2e-5,
            "LayerNorm inverse_rounded dx[0]={}, expected ~{expected_dx_ir}",
            dx_ir[0]
        );
        assert!(
            ((dx_ir[1] as f64) + expected_dx_ir).abs() < 2e-5,
            "LayerNorm inverse_rounded dx[1]={}, expected ~-{expected_dx_ir}",
            dx_ir[1]
        );
        assert_eq!(dw_ir[0], 1.0, "inverse_rounded dw must preserve forward rounding");
    }

    /// Behavioral witness (F6): Sinkhorn backward executes real SMEM checkpoints (H4 I20: 0 replay
    /// rounds vs 190 quadratic replays; H8 I20 B200 128t fits SMEM and matches f64 finite-diff
    /// gradient), and Gather `routes=64` stages all 64 routes under both 32 and 128 threads.
    #[test]
    fn behavioral_witness_sinkhorn_checkpoints_and_gather_64_routes() {
        // 0. Small-matrix Sinkhorn (`dim = 1`, `iters = 20 / 64`, fwd & bwd) states its non-memory
        // loop turns so the protocol auditor's memory-derived step budget admits it.
        for target_sm in [TargetSm::Sm90a, TargetSm::Sm103a] {
            for (iters, backward) in [(20, false), (20, true), (64, false), (64, true)] {
                let sk1 = emit_sinkhorn_ptx(SinkhornSpec {
                    target_sm,
                    io_dtype: ReductionIoDType::F32,
                    dim: 1,
                    iters,
                    backward,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 128,
                })
                .unwrap_or_else(|e| panic!("sinkhorn dim=1 iters={iters} bwd={backward} {target_sm:?}: {e}"));
                assert!(sk1.turns >= u64::from(iters), "expected turns >= {iters}, got {}", sk1.turns);
            }
        }

        // 1. Sinkhorn H=4, I=20 backward on B200 (128 threads): occupancy-bounded SMEM checkpointing
        //    with exact 20-iteration f64 finite-difference gradient parity.
        let sk4_spec = SinkhornSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            dim: 4,
            iters: 20,
            backward: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
        };
        let b200_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let sk4_plan = validate_sinkhorn_spec(sk4_spec, b200_facts).unwrap();
        let sk4 = emit_sinkhorn_ptx(sk4_spec).unwrap();
        let logits4: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.37).sin()).collect();
        let cot4: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.53 + 0.2).cos()).collect();
        let eps = 1e-6f32;
        let sk4_res = run_ptx_grid(
            &sk4.ptx_text,
            [1, 1],
            sk4.threads_per_block,
            sk4.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_cot", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(1)),
                ("p_eps", ParamVal::F32(eps)),
            ],
            vec![f32_bytes(&logits4), f32_bytes(&cot4), vec![0u8; 64]],
        );
        let two_cta_cap = (b200_facts.smem_per_sm / 2)
            .saturating_sub(b200_facts.reserved_smem_per_cta)
            .min(b200_facts.max_smem_bytes);
        assert_eq!(sk4.smem_bytes, sk4_plan.smem_bytes);
        assert!(
            sk4.smem_bytes <= two_cta_cap,
            "expected occupancy-bounded SMEM <= {two_cta_cap}, got {}",
            sk4.smem_bytes
        );
        assert!(sk4_plan.min_cta_per_sm >= 2);
        assert!(sk4_plan.kept_checkpoints > 0 && sk4_plan.kept_checkpoints < 19);
        assert!(sk4_plan.checkpoint_every > 1);

        // Register-resident 4x4 forward uses 0 B SMEM and matches f64 truth.
        let sk4_fwd = emit_sinkhorn_ptx(SinkhornSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            dim: 4,
            iters: 20,
            backward: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        assert_eq!(sk4_fwd.smem_bytes, 0);
        let sk4_fwd_res = run_ptx_grid(
            &sk4_fwd.ptx_text,
            [1, 1],
            sk4_fwd.threads_per_block,
            sk4_fwd.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_out", ParamVal::Buf(1)),
                ("p_rows", ParamVal::U32(1)),
                ("p_eps", ParamVal::F32(eps)),
            ],
            vec![f32_bytes(&logits4), vec![0u8; 64]],
        );
        let got_fwd4 = read_f32s(&sk4_fwd_res.buffers[1]);
        let exp_fwd4 = sinkhorn_fwd_f64(&logits4.iter().map(|&v| v as f64).collect::<Vec<_>>(), 4, 20, eps as f64);
        for (idx, (&g, &e)) in got_fwd4.iter().zip(exp_fwd4.iter()).enumerate() {
            assert!((g as f64 - e).abs() < 1e-5, "H4 I20 fwd[{idx}]={g}, exp={e}");
        }

        let grad4 = read_f32s(&sk4_res.buffers[2]);
        let l4_f64: Vec<f64> = logits4.iter().map(|&v| v as f64).collect();
        let c4_f64: Vec<f64> = cot4.iter().map(|&v| v as f64).collect();
        let delta = 1e-6f64;
        for idx in 0..16 {
            let mut lp = l4_f64.clone();
            let mut lm = l4_f64.clone();
            lp[idx] += delta;
            lm[idx] -= delta;
            let fp = sinkhorn_fwd_f64(&lp, 4, 20, eps as f64);
            let fm = sinkhorn_fwd_f64(&lm, 4, 20, eps as f64);
            let num: f64 = fp
                .iter()
                .zip(fm.iter())
                .zip(c4_f64.iter())
                .map(|((&p, &m), &c)| (p - m) * c)
                .sum::<f64>()
                / (2.0 * delta);
            assert!(
                ((grad4[idx] as f64) - num).abs() < 2e-4,
                "H4 I20 grad[{idx}]={}, fd={num}",
                grad4[idx]
            );
        }

        // 2. Sinkhorn H=8, I=20 backward on B200 with 128 threads succeeds and matches f64 finite-diff.
        let sk8 = emit_sinkhorn_ptx(SinkhornSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            dim: 8,
            iters: 20,
            backward: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let logits8: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.29).sin()).collect();
        let cot8: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.41 + 0.1).cos()).collect();
        let sk8_res = run_ptx_grid(
            &sk8.ptx_text,
            [1, 1],
            sk8.threads_per_block,
            sk8.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_cot", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(1)),
                ("p_eps", ParamVal::F32(eps)),
            ],
            vec![f32_bytes(&logits8), f32_bytes(&cot8), vec![0u8; 256]],
        );
        let grad8 = read_f32s(&sk8_res.buffers[2]);
        let l8_f64: Vec<f64> = logits8.iter().map(|&v| v as f64).collect();
        let c8_f64: Vec<f64> = cot8.iter().map(|&v| v as f64).collect();
        for idx in [0usize, 13, 37, 63] {
            let mut lp = l8_f64.clone();
            let mut lm = l8_f64.clone();
            lp[idx] += delta;
            lm[idx] -= delta;
            let fp = sinkhorn_fwd_f64(&lp, 8, 20, eps as f64);
            let fm = sinkhorn_fwd_f64(&lm, 8, 20, eps as f64);
            let num: f64 = fp
                .iter()
                .zip(fm.iter())
                .zip(c8_f64.iter())
                .map(|((&p, &m), &c)| (p - m) * c)
                .sum::<f64>()
                / (2.0 * delta);
            assert!(
                ((grad8[idx] as f64) - num).abs() < 2e-4,
                "H8 I20 grad[{idx}]={}, fd={num}",
                grad8[idx]
            );
        }

        // 3. Gather routes=64 stages all 64 routes under BOTH threads=32 (strided) and threads=128.
        let d = 8usize;
        let mut src64 = vec![0.0f32; 64 * d];
        for r in 0..64 {
            for c in 0..d {
                src64[r * d + c] = ((r + 1) as f32) + 0.01 * (c as f32);
            }
        }
        let tbl64: Vec<i32> = (0..64).collect();
        let wgt64: Vec<f32> = (0..64).map(|r| if r >= 32 { 2.0 } else { 1.0 }).collect();
        for tpb in [32u32, 128u32] {
            let g64 = emit_gather_row_ptx(GatherRowSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::F32,
                out_dtype: ReductionIoDType::F32,
                kind: GatherRowKind::GatherSum,
                routes: 64,
                has_weights: true,
                has_initial: false,
                uses_pdl: false,
                threads_per_block: tpb,
                row_width_hint: 8,
            })
            .unwrap();
            let res = run_ptx_grid(
                &g64.ptx_text,
                [1, 1],
                g64.threads_per_block,
                g64.smem_bytes,
                &[
                    ("p_rows", ParamVal::Buf(0)),
                    ("p_table", ParamVal::Buf(1)),
                    ("p_weights", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_src_rows", ParamVal::U32(64)),
                    ("p_tokens", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(d as u32)),
                ],
                vec![
                    f32_bytes(&src64),
                    s32_bytes(&tbl64),
                    f32_bytes(&wgt64),
                    vec![0u8; d * 4],
                ],
            );
            let out = read_f32s(&res.buffers[3]);
            for c in 0..d {
                let expected: f32 = (0..64).map(|r| wgt64[r] * src64[r * d + c]).sum();
                assert!(
                    (out[c] - expected).abs() < 1e-3,
                    "tpb={tpb} col {c}: got {} exp {expected}",
                    out[c]
                );
            }
        }
    }

    #[test]
    fn remaining_rows_families_audit_and_reject_illegal_targets() {
        for layout in [SwigluLayout::Apart, SwigluLayout::Packed] {
            for backward in [false, true] {
                for accurate in [false, true] {
                    let g = emit_swiglu_ptx(SwigluSpec {
                        target_sm: TargetSm::Sm100a,
                        io_dtype: ReductionIoDType::Bf16,
                        up_dtype: ReductionIoDType::Bf16,
                        layout,
                        backward,
                        accurate,
                        uses_pdl: true,
                        threads_per_block: 0,
                        row_width_hint: 5120,
                    })
                    .unwrap();
                    audit_kernel_ir(&g.module.kernels[0]).unwrap();
                }
            }
        }
        for kind in [StreamMixKind::MemoryBlend, StreamMixKind::MhcResidualMix] {
            for backward in [false, true] {
                let g = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype: ReductionIoDType::Bf16,
                    kind,
                    streams: 4,
                    backward,
                    uses_pdl: true,
                    threads_per_block: 0,
                    row_width_hint: 2560,
                })
                .unwrap();
                audit_kernel_ir(&g.module.kernels[0]).unwrap();
            }
        }
        for (kind, shifted) in [(MixedSourcesKind::Anchored, true), (MixedSourcesKind::Mixture, false)] {
            let g = emit_mixed_sources_ptx(MixedSourcesSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                kind,
                sources: 4,
                scaled: true,
                has_known: true,
                has_valid: true,
                shifted,
                accurate: false,
                uses_pdl: true,
                threads_per_block: 0,
                row_width_hint: 2560,
            })
            .unwrap();
            audit_kernel_ir(&g.module.kernels[0]).unwrap();
        }
        let mx = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            format: BlockQuantFormat::MxFp8,
            transpose: false,
            tiled_scales: true,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: false,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu: true,
            keep_activation: true,
            accurate: false,
            uses_pdl: true,
            threads_per_block: 128,
        })
        .unwrap();
        audit_kernel_ir(&mx.module.kernels[0]).unwrap();

        assert_eq!(
            emit_block_quantize_ptx(BlockQuantizeSpec {
                target_sm: TargetSm::Sm90a,
                io_dtype: ReductionIoDType::Bf16,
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
                threads_per_block: 128,
            })
            .unwrap_err(),
            RowSpecError::Fp4UnsupportedOnTarget.into()
        );
    }

    #[test]
    fn behavioral_witness_stage4_theme8_row_chain_top_k_mask_and_chunked_prefix_scan_vs_f64() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};

        // 1. Composable `RowChainSpec`: `pre = [AddSide(0), TeeAuxOut(0)]`, `reduce = RmsNorm(w+1)`,
        //    `post = [Silu, MulSide(1)]` across non-power-of-2 width `D = 97`, `rows = 3`.
        let (rows, cols) = (3usize, 97usize);
        let x: Vec<f32> = (0..rows * cols).map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.15).collect();
        let s0: Vec<f32> = (0..rows * cols).map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.1).collect();
        let s1: Vec<f32> = (0..rows * cols).map(|i| (((i * 11 + 2) % 17) as f32 - 8.0) * 0.12).collect();
        let w: Vec<f32> = (0..cols).map(|c| ((c % 11) as f32 - 5.0) * 0.05).collect();
        let eps = 1e-5f32;
        let ch = emit_row_chain_ptx(
            RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::F32,
                out_dtype: ReductionIoDType::F32,
                reduce: RowChainReduce::RmsNorm { has_weight: true, weight_offset: true },
                num_sides: 2,
                num_aux_outs: 1,
                eps_bits: eps.to_bits(),
                accurate: true,
                uses_pdl: false,
                threads_per_block: 64,
                row_width_hint: cols as u32,
            },
            &[RowChainOp::AddSide(0), RowChainOp::TeeAuxOut(0)],
            &[RowChainOp::Silu, RowChainOp::MulSide(1)],
        )
        .unwrap();
        let chp = &ch.module.kernels[0].params;
        let ch_res = run_ptx_grid(
            &ch.ptx_text,
            [rows as u32, 1],
            ch.threads_per_block,
            ch.smem_bytes,
            &[
                (chp[0].name.as_str(), ParamVal::Buf(0)),
                (chp[1].name.as_str(), ParamVal::Buf(1)),
                (chp[2].name.as_str(), ParamVal::Buf(2)),
                (chp[3].name.as_str(), ParamVal::Buf(3)),
                (chp[4].name.as_str(), ParamVal::Buf(4)),
                (chp[5].name.as_str(), ParamVal::Buf(5)),
                (chp[6].name.as_str(), ParamVal::U32(rows as u32)),
                (chp[7].name.as_str(), ParamVal::U32(cols as u32)),
            ],
            vec![
                f32_bytes(&x),
                f32_bytes(&s0),
                f32_bytes(&s1),
                f32_bytes(&w),
                vec![0u8; rows * cols * 4],
                vec![0u8; rows * cols * 4],
            ],
        );
        let got_out = read_f32s(&ch_res.buffers[4]);
        let got_aux = read_f32s(&ch_res.buffers[5]);
        for r in 0..rows {
            let mut msq = 0.0f64;
            for c in 0..cols {
                let h = (x[r * cols + c] as f64) + (s0[r * cols + c] as f64);
                assert!((got_aux[r * cols + c] as f64 - h).abs() < 1e-5, "aux mismatch ({r},{c})");
                msq += h * h;
            }
            let inv = 1.0 / (msq / (cols as f64) + (eps as f64)).sqrt();
            for c in 0..cols {
                let h = (x[r * cols + c] as f64) + (s0[r * cols + c] as f64);
                let nrm = h * inv * (1.0 + (w[c] as f64));
                let silu = nrm / (1.0 + (-nrm).exp());
                let exp = silu * (s1[r * cols + c] as f64);
                assert!(
                    ((got_out[r * cols + c] as f64) - exp).abs() < 1e-4,
                    "RowChain mismatch ({r},{c}): got={} exp={exp}",
                    got_out[r * cols + c]
                );
            }
        }

        // 2. Streaming `top_k_mask` with deterministic lowest-index ties (`K = 4`, `cols = 73`).
        let (tk_rows, tk_cols, top_k) = (2usize, 73usize, 4usize);
        let mut logits: Vec<f32> = (0..tk_rows * tk_cols)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.25)
            .collect();
        logits[4] = 5.0;
        logits[29] = 5.0;
        logits[61] = 5.0;
        logits[12] = 6.0;
        logits[45] = 6.0;
        let tk = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: top_k as u32,
            emit_indices: true,
            emit_values: true,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 64,
        })
        .unwrap();
        let tk_res = run_ptx_grid(
            &tk.ptx_text,
            [tk_rows as u32, 1],
            tk.threads_per_block,
            tk.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_masked", ParamVal::Buf(1)),
                ("p_indices", ParamVal::Buf(2)),
                ("p_values", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(tk_rows as u32)),
                ("p_cols", ParamVal::U32(tk_cols as u32)),
            ],
            vec![
                f32_bytes(&logits),
                vec![0u8; tk_rows * tk_cols * 4],
                vec![0u8; tk_rows * top_k * 4],
                vec![0u8; tk_rows * top_k * 4],
            ],
        );
        let got_masked = read_f32s(&tk_res.buffers[1]);
        let got_idx: Vec<i32> = tk_res.buffers[2]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let got_vals = read_f32s(&tk_res.buffers[3]);
        assert_eq!(&got_idx[0..4], &[12, 45, 4, 29], "top_k_mask must break ties by lowest index");
        assert_eq!(&got_vals[0..4], &[6.0, 6.0, 5.0, 5.0]);
        for c in 0..tk_cols {
            let kept = [12, 45, 4, 29].contains(&c);
            if kept {
                assert_eq!(got_masked[c], logits[c], "kept col {c}");
            } else {
                assert!(got_masked[c] == f32::NEG_INFINITY, "masked col {c} got {}", got_masked[c]);
            }
        }

        // 3. 2-level hierarchical `ChunkedPrefixScanSpec`:
        //    (a) `Add` exclusive reverse with carry-in across `len = 195` (> 128 threads -> multi-pass!).
        //    (b) `Affine` inclusive forward linear recurrence `(a_t, b_t)` with carry-in + chunk totals!
        let (sc_rows, sc_len) = (2usize, 195usize);
        let inp_b: Vec<f32> = (0..sc_rows * sc_len)
            .map(|i| (((i * 7 + 2) % 11) as f32 - 5.0) * 0.1)
            .collect();
        let carry_b = vec![2.5f32, -1.25f32];
        let add_rev = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm103a,
            op: PrefixScanOp::Add,
            exclusive: true,
            reverse: true,
            emit_chunk_totals: true,
            has_carry_in: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let add_res = run_ptx_grid(
            &add_rev.ptx_text,
            [sc_rows as u32, 1],
            add_rev.threads_per_block,
            add_rev.smem_bytes,
            &[
                ("p_b", ParamVal::Buf(0)),
                ("p_carry_b", ParamVal::Buf(1)),
                ("p_out_b", ParamVal::Buf(2)),
                ("p_tot_b", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(sc_rows as u32)),
                ("p_len", ParamVal::U32(sc_len as u32)),
            ],
            vec![
                f32_bytes(&inp_b),
                f32_bytes(&carry_b),
                vec![0u8; sc_rows * sc_len * 4],
                vec![0u8; sc_rows * 4],
            ],
        );
        let got_add = read_f32s(&add_res.buffers[2]);
        let got_tot = read_f32s(&add_res.buffers[3]);
        for r in 0..sc_rows {
            let mut acc = carry_b[r] as f64;
            for t in (0..sc_len).rev() {
                assert!(
                    ((got_add[r * sc_len + t] as f64) - acc).abs() < 1e-4,
                    "Add excl-rev ({r},{t}): got={} exp={acc}",
                    got_add[r * sc_len + t]
                );
                acc += inp_b[r * sc_len + t] as f64;
            }
            assert!(
                ((got_tot[r] as f64) - acc).abs() < 1e-4,
                "Add total ({r}): got={} exp={acc}",
                got_tot[r]
            );
        }

        let inp_a: Vec<f32> = (0..sc_rows * sc_len)
            .map(|i| 0.85 + 0.02 * ((i % 7) as f32))
            .collect();
        let carry_a = vec![0.9f32, 0.75f32];
        let aff = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm103a,
            op: PrefixScanOp::Affine,
            exclusive: false,
            reverse: false,
            emit_chunk_totals: true,
            has_carry_in: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let aff_res = run_ptx_grid(
            &aff.ptx_text,
            [sc_rows as u32, 1],
            aff.threads_per_block,
            aff.smem_bytes,
            &[
                ("p_a", ParamVal::Buf(0)),
                ("p_b", ParamVal::Buf(1)),
                ("p_carry_a", ParamVal::Buf(2)),
                ("p_carry_b", ParamVal::Buf(3)),
                ("p_out_a", ParamVal::Buf(4)),
                ("p_out_b", ParamVal::Buf(5)),
                ("p_tot_a", ParamVal::Buf(6)),
                ("p_tot_b", ParamVal::Buf(7)),
                ("p_rows", ParamVal::U32(sc_rows as u32)),
                ("p_len", ParamVal::U32(sc_len as u32)),
            ],
            vec![
                f32_bytes(&inp_a),
                f32_bytes(&inp_b),
                f32_bytes(&carry_a),
                f32_bytes(&carry_b),
                vec![0u8; sc_rows * sc_len * 4],
                vec![0u8; sc_rows * sc_len * 4],
                vec![0u8; sc_rows * 4],
                vec![0u8; sc_rows * 4],
            ],
        );
        let got_oa = read_f32s(&aff_res.buffers[4]);
        let got_ob = read_f32s(&aff_res.buffers[5]);
        let got_ta = read_f32s(&aff_res.buffers[6]);
        let got_tb = read_f32s(&aff_res.buffers[7]);
        for r in 0..sc_rows {
            let (mut ca, mut cb) = (carry_a[r] as f64, carry_b[r] as f64);
            for t in 0..sc_len {
                let (a, b) = (inp_a[r * sc_len + t] as f64, inp_b[r * sc_len + t] as f64);
                ca *= a;
                cb = a * cb + b;
                assert!(
                    ((got_oa[r * sc_len + t] as f64) - ca).abs() < 1e-4,
                    "Affine a ({r},{t}): got={} exp={ca}",
                    got_oa[r * sc_len + t]
                );
                assert!(
                    ((got_ob[r * sc_len + t] as f64) - cb).abs() < 1e-3,
                    "Affine b ({r},{t}): got={} exp={cb}",
                    got_ob[r * sc_len + t]
                );
            }
            assert!(
                ((got_ta[r] as f64) - ca).abs() < 1e-4,
                "Affine tot_a ({r}): got={} exp={ca}",
                got_ta[r]
            );
            assert!(
                ((got_tb[r] as f64) - cb).abs() < 1e-3,
                "Affine tot_b ({r}): got={} exp={cb}",
                got_tb[r]
            );
        }

        // (c) True multi-tile 2-level hierarchical scan (`len = 700 > tile_elems = 512`, `ntiles = 2`):
        //     Pass 1 (`emit_chunk_totals=true`) -> Pass 2 (exclusive scan of tile totals) -> Pass 3 (`has_carry_in=true`).
        let (ml_rows, ml_len, ml_tiles) = (2usize, 700usize, 2usize);
        let ml_b: Vec<f32> = (0..ml_rows * ml_len)
            .map(|i| (((i * 13 + 5) % 9) as f32 - 4.0) * 0.05)
            .collect();
        let p1 = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm103a,
            op: PrefixScanOp::Add,
            exclusive: true,
            reverse: true,
            emit_chunk_totals: true,
            has_carry_in: false,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let p1_res = run_ptx_grid(
            &p1.ptx_text,
            [ml_rows as u32, ml_tiles as u32],
            p1.threads_per_block,
            p1.smem_bytes,
            &[
                ("p_b", ParamVal::Buf(0)),
                ("p_out_b", ParamVal::Buf(1)),
                ("p_tot_b", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(ml_rows as u32)),
                ("p_len", ParamVal::U32(ml_len as u32)),
            ],
            vec![
                f32_bytes(&ml_b),
                vec![0u8; ml_rows * ml_len * 4],
                vec![0u8; ml_rows * ml_tiles * 4],
            ],
        );
        let p2 = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm103a,
            op: PrefixScanOp::Add,
            exclusive: true,
            reverse: false,
            emit_chunk_totals: false,
            has_carry_in: false,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let p2_res = run_ptx_grid(
            &p2.ptx_text,
            [ml_rows as u32, 1],
            p2.threads_per_block,
            p2.smem_bytes,
            &[
                ("p_b", ParamVal::Buf(0)),
                ("p_out_b", ParamVal::Buf(1)),
                ("p_rows", ParamVal::U32(ml_rows as u32)),
                ("p_len", ParamVal::U32(ml_tiles as u32)),
            ],
            vec![p1_res.buffers[2].clone(), vec![0u8; ml_rows * ml_tiles * 4]],
        );
        let p3 = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm103a,
            op: PrefixScanOp::Add,
            exclusive: true,
            reverse: true,
            emit_chunk_totals: false,
            has_carry_in: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let p3_res = run_ptx_grid(
            &p3.ptx_text,
            [ml_rows as u32, ml_tiles as u32],
            p3.threads_per_block,
            p3.smem_bytes,
            &[
                ("p_b", ParamVal::Buf(0)),
                ("p_carry_b", ParamVal::Buf(1)),
                ("p_out_b", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(ml_rows as u32)),
                ("p_len", ParamVal::U32(ml_len as u32)),
            ],
            vec![
                f32_bytes(&ml_b),
                p2_res.buffers[1].clone(),
                vec![0u8; ml_rows * ml_len * 4],
            ],
        );
        let got_ml = read_f32s(&p3_res.buffers[2]);
        for r in 0..ml_rows {
            let mut acc = 0.0f64;
            for t in (0..ml_len).rev() {
                assert!(
                    ((got_ml[r * ml_len + t] as f64) - acc).abs() < 1e-3,
                    "2-level Add excl-rev ({r},{t}): got={} exp={acc}",
                    got_ml[r * ml_len + t]
                );
                acc += ml_b[r * ml_len + t] as f64;
            }
        }

        // (d) Grid-strided tile loop: launching Pass 1 & Pass 3 with `grid.y = 1 < ntiles = 2`
        //     must execute both tiles per CTA and match exact `f64` scan + chunk totals!
        let p1_stride = run_ptx_grid(
            &p1.ptx_text,
            [ml_rows as u32, 1],
            p1.threads_per_block,
            p1.smem_bytes,
            &[
                ("p_b", ParamVal::Buf(0)),
                ("p_out_b", ParamVal::Buf(1)),
                ("p_tot_b", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(ml_rows as u32)),
                ("p_len", ParamVal::U32(ml_len as u32)),
            ],
            vec![
                f32_bytes(&ml_b),
                vec![0u8; ml_rows * ml_len * 4],
                vec![0u8; ml_rows * ml_tiles * 4],
            ],
        );
        assert_eq!(read_f32s(&p1_stride.buffers[2]), read_f32s(&p1_res.buffers[2]));
        let p3_stride = run_ptx_grid(
            &p3.ptx_text,
            [ml_rows as u32, 1],
            p3.threads_per_block,
            p3.smem_bytes,
            &[
                ("p_b", ParamVal::Buf(0)),
                ("p_carry_b", ParamVal::Buf(1)),
                ("p_out_b", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(ml_rows as u32)),
                ("p_len", ParamVal::U32(ml_len as u32)),
            ],
            vec![
                f32_bytes(&ml_b),
                p2_res.buffers[1].clone(),
                vec![0u8; ml_rows * ml_len * 4],
            ],
        );
        assert_eq!(read_f32s(&p3_stride.buffers[2]), got_ml);

        // 4. Finding #3: `Sum`/`Max`/`Mean` broadcast reduced stat directly; explicit centering
        //    (`PreSubRed`) and normalization (`PreDivRed`) in `post_ops`.
        for (reduce, post_ops, expected) in [
            (RowChainReduce::Sum, &[][..], [4.0f32, 4.0]),
            (RowChainReduce::Max, &[][..], [3.0f32, 3.0]),
            (RowChainReduce::Mean, &[][..], [2.0f32, 2.0]),
            (RowChainReduce::Mean, &[RowChainOp::PreSubRed][..], [-1.0f32, 1.0]),
            (RowChainReduce::Sum, &[RowChainOp::PreDivRed][..], [0.25f32, 0.75]),
        ] {
            let k = emit_row_chain_ptx(
                RowChainSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::F32,
                    out_dtype: ReductionIoDType::F32,
                    reduce,
                    num_sides: 0,
                    num_aux_outs: 0,
                    eps_bits: 1e-6f32.to_bits(),
                    accurate: true,
                    uses_pdl: false,
                    threads_per_block: 32,
                    row_width_hint: 2,
                },
                &[],
                post_ops,
            )
            .unwrap();
            let kp = &k.module.kernels[0].params;
            let res = run_ptx_grid(
                &k.ptx_text,
                [1, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    (kp[0].name.as_str(), ParamVal::Buf(0)),
                    (kp[1].name.as_str(), ParamVal::Buf(1)),
                    (kp[2].name.as_str(), ParamVal::U32(1)),
                    (kp[3].name.as_str(), ParamVal::U32(2)),
                ],
                vec![f32_bytes(&[1.0, 3.0]), vec![0u8; 8]],
            );
            let out = read_f32s(&res.buffers[1]);
            for i in 0..2 {
                assert!(
                    (out[i] - expected[i]).abs() < 1e-5,
                    "reduce={reduce:?} post={post_ops:?} idx={i}: got={} exp={}",
                    out[i],
                    expected[i]
                );
            }
        }
        // Reject `PreSubRed` in `pre_ops`, with `reduce=None`, and invalid `Clamp { lo > hi | NaN }`.
        let base_chain = RowChainSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            out_dtype: ReductionIoDType::F32,
            reduce: RowChainReduce::Sum,
            num_sides: 0,
            num_aux_outs: 0,
            eps_bits: 1e-6f32.to_bits(),
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 4,
        };
        assert_eq!(
            emit_row_chain_ptx(base_chain, &[RowChainOp::PreSubRed], &[]).unwrap_err(),
            RowSpecError::InvalidChainConfig.into()
        );
        assert_eq!(
            emit_row_chain_ptx(
                RowChainSpec { reduce: RowChainReduce::None, ..base_chain },
                &[],
                &[RowChainOp::PreDivRed],
            )
            .unwrap_err(),
            RowSpecError::InvalidChainConfig.into()
        );
        assert_eq!(
            emit_row_chain_ptx(
                base_chain,
                &[RowChainOp::Clamp { lo_bits: 2.0f32.to_bits(), hi_bits: 1.0f32.to_bits() }],
                &[],
            )
            .unwrap_err(),
            RowSpecError::InvalidChainConfig.into()
        );
        assert_eq!(
            emit_row_chain_ptx(
                base_chain,
                &[RowChainOp::Clamp { lo_bits: f32::NAN.to_bits(), hi_bits: 1.0f32.to_bits() }],
                &[],
            )
            .unwrap_err(),
            RowSpecError::InvalidChainConfig.into()
        );

        // 5. Finding #4: `top_k_mask` and `router` handle `[NaN, 2.0], k=2` cleanly (valid indices
        //    `[0, 1]`, never `-1`, original `NaN` retained verbatim).
        let tk_nan = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: 2,
            emit_indices: true,
            emit_values: true,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 32,
        })
        .unwrap();
        let nan_res = run_ptx_grid(
            &tk_nan.ptx_text,
            [1, 1],
            tk_nan.threads_per_block,
            tk_nan.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_masked", ParamVal::Buf(1)),
                ("p_indices", ParamVal::Buf(2)),
                ("p_values", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(2)),
            ],
            vec![f32_bytes(&[f32::NAN, 2.0]), vec![0u8; 8], vec![0u8; 8], vec![0u8; 8]],
        );
        let nan_idx: Vec<i32> = nan_res.buffers[2]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let nan_vals = read_f32s(&nan_res.buffers[3]);
        let nan_masked = read_f32s(&nan_res.buffers[1]);
        assert_eq!(nan_idx, vec![0, 1], "top_k_mask must never emit -1 on [NaN, 2.0]");
        assert!(nan_vals[0].is_nan() && nan_vals[1] == 2.0);
        assert!(nan_masked[0].is_nan() && nan_masked[1] == 2.0);

        let rt_nan = emit_router_ptx(RouterSpec {
            target_sm: TargetSm::Sm103a,
            top_k: 2,
            renormalize: false,
            emit_counts: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
        })
        .unwrap();
        let rt_nan_res = run_ptx_grid(
            &rt_nan.ptx_text,
            [1, 1],
            rt_nan.threads_per_block,
            rt_nan.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_weights", ParamVal::Buf(1)),
                ("p_indices", ParamVal::Buf(2)),
                ("p_scores", ParamVal::Buf(3)),
                ("p_counts", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(1)),
                ("p_experts", ParamVal::U32(2)),
            ],
            vec![
                f32_bytes(&[f32::NAN, 2.0]),
                vec![0u8; 8],
                vec![0u8; 8],
                vec![0u8; 8],
                vec![0u8; 8],
            ],
        );
        assert_eq!(read_u32s(&rt_nan_res.buffers[2]), vec![0, 1]);
        assert_eq!(read_u32s(&rt_nan_res.buffers[4]), vec![1, 1]);

        // 6. Finding #5: Zero arbitrary 8-side / 4-aux / K=64 caps.
        //    9 sides + 5 aux tees on RowChain, and top_k=100 on V=256 TopKMask.
        let ch95 = emit_row_chain_ptx(
            RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::F32,
                out_dtype: ReductionIoDType::F32,
                reduce: RowChainReduce::None,
                num_sides: 9,
                num_aux_outs: 5,
                eps_bits: 1e-6f32.to_bits(),
                accurate: true,
                uses_pdl: false,
                threads_per_block: 32,
                row_width_hint: 4,
            },
            &[
                RowChainOp::AddSide(0),
                RowChainOp::TeeAuxOut(0),
                RowChainOp::AddSide(1),
                RowChainOp::AddSide(2),
                RowChainOp::TeeAuxOut(1),
                RowChainOp::AddSide(3),
                RowChainOp::AddSide(4),
                RowChainOp::TeeAuxOut(2),
                RowChainOp::AddSide(5),
                RowChainOp::AddSide(6),
                RowChainOp::TeeAuxOut(3),
                RowChainOp::AddSide(7),
                RowChainOp::AddSide(8),
                RowChainOp::TeeAuxOut(4),
            ],
            &[],
        )
        .unwrap();
        let mut ch95_bufs: Vec<Vec<u8>> = vec![f32_bytes(&[1.0, 2.0, 3.0, 4.0])];
        for s in 0..9usize {
            ch95_bufs.push(f32_bytes(&[(s + 1) as f32; 4]));
        }
        let out_idx95 = ch95_bufs.len();
        ch95_bufs.push(vec![0u8; 16]);
        for _ in 0..5usize {
            ch95_bufs.push(vec![0u8; 16]);
        }
        let ch95_p = &ch95.module.kernels[0].params;
        let mut ch95_param_refs: Vec<(&str, ParamVal)> = (0..ch95_bufs.len())
            .map(|i| (ch95_p[i].name.as_str(), ParamVal::Buf(i)))
            .collect();
        ch95_param_refs.push((ch95_p[ch95_bufs.len()].name.as_str(), ParamVal::U32(1)));
        ch95_param_refs.push((ch95_p[ch95_bufs.len() + 1].name.as_str(), ParamVal::U32(4)));
        let ch95_res = run_ptx_grid(
            &ch95.ptx_text,
            [1, 1],
            ch95.threads_per_block,
            ch95.smem_bytes,
            &ch95_param_refs,
            ch95_bufs,
        );
        // 1 + (1+2+...+9) = 46, 2 + 45 = 47, ...
        assert_eq!(read_f32s(&ch95_res.buffers[out_idx95]), vec![46.0, 47.0, 48.0, 49.0]);
        assert_eq!(read_f32s(&ch95_res.buffers[out_idx95 + 5]), vec![46.0, 47.0, 48.0, 49.0]);
        assert_eq!(
            emit_row_chain_ptx(
                RowChainSpec {
                    num_sides: ROW_CHAIN_MAX_ABI_PARAMS,
                    num_aux_outs: 0,
                    reduce: RowChainReduce::None,
                    ..base_chain
                },
                &[],
                &[],
            )
            .unwrap_err(),
            RowSpecError::InvalidChainConfig.into()
        );

        let tk100 = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: 100,
            emit_indices: true,
            emit_values: true,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 64,
        })
        .unwrap();
        let logits256: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let tk100_res = run_ptx_grid(
            &tk100.ptx_text,
            [1, 1],
            tk100.threads_per_block,
            tk100.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_masked", ParamVal::Buf(1)),
                ("p_indices", ParamVal::Buf(2)),
                ("p_values", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(256)),
            ],
            vec![f32_bytes(&logits256), vec![0u8; 256 * 4], vec![0u8; 100 * 4], vec![0u8; 100 * 4]],
        );
        let idx100: Vec<i32> = tk100_res.buffers[2]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let val100 = read_f32s(&tk100_res.buffers[3]);
        let msk100 = read_f32s(&tk100_res.buffers[1]);
        assert_eq!(idx100.len(), 100);
        assert_eq!(idx100[0], 255);
        assert_eq!(idx100[99], 156);
        assert_eq!(val100[0], 255.0);
        assert_eq!(val100[99], 156.0);
        assert_eq!(msk100[155], f32::NEG_INFINITY);
        assert_eq!(msk100[156], 156.0);

        // 7. Finding #6: `f32[65536, 128]` scan uses legal `grid=[65536, 1, 1]`, long
        //    `f32[1, 33_554_432]` (`ntiles=65536`) clamps `grid=[1, 65535, 1]`, and
        //    `threads_per_block=1024` on `sm_89` propagates `.minnctapersm 1` (never 2).
        validate_stage4_launch_against_abi(
            &p2.formal_abi,
            &[
                KernelParamBinding::DeviceArg(0),
                KernelParamBinding::DeviceRet(0),
                KernelParamBinding::ScalarU32(65_536),
                KernelParamBinding::ScalarU32(128),
            ],
            TargetSm::Sm103a,
            &[buf2(BufferDType::F32, 65_536, 128)],
            &[buf2(BufferDType::F32, 65_536, 128)],
            [65_536, 1, 1],
            p2.formal_abi.required_block,
            p2.formal_abi.required_cluster,
            p2.smem_bytes,
            Some(&[]),
        )
        .unwrap();
        validate_stage4_launch_against_abi(
            &p2.formal_abi,
            &[
                KernelParamBinding::DeviceArg(0),
                KernelParamBinding::DeviceRet(0),
                KernelParamBinding::ScalarU32(1),
                KernelParamBinding::ScalarU32(33_554_432),
            ],
            TargetSm::Sm103a,
            &[buf2(BufferDType::F32, 1, 33_554_432)],
            &[buf2(BufferDType::F32, 1, 33_554_432)],
            [1, 65_535, 1],
            p2.formal_abi.required_block,
            p2.formal_abi.required_cluster,
            p2.smem_bytes,
            Some(&[]),
        )
        .unwrap();

        let ch_sm89 = emit_row_chain_ptx(
            RowChainSpec {
                target_sm: TargetSm::Sm89,
                threads_per_block: 1024,
                ..base_chain
            },
            &[],
            &[],
        )
        .unwrap();
        let tk_sm89 = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm89,
            io_dtype: ReductionIoDType::F32,
            top_k: 8,
            emit_indices: true,
            emit_values: false,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 1024,
        })
        .unwrap();
        let tk_radix_512 = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm89,
            io_dtype: ReductionIoDType::F32,
            top_k: 8,
            emit_indices: false,
            emit_values: false,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 512,
        })
        .unwrap();
        assert_eq!(tk_radix_512.module.kernels[0].directives.minnctapersm, Some(1));
        assert!(emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm89,
            io_dtype: ReductionIoDType::F32,
            top_k: 8,
            emit_indices: false,
            emit_values: false,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 1024,
        })
        .is_err());
        let sc_sm89 = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
            target_sm: TargetSm::Sm89,
            op: PrefixScanOp::Add,
            exclusive: false,
            reverse: false,
            emit_chunk_totals: false,
            has_carry_in: false,
            uses_pdl: false,
            threads_per_block: 1024,
        })
        .unwrap();
        for (name, k) in [("chain", ch_sm89), ("top_k_mask", tk_sm89), ("scan", sc_sm89)] {
            assert_eq!(
                k.module.kernels[0].directives.minnctapersm,
                Some(1),
                "{name} on sm_89 with threads=1024 must emit .minnctapersm 1"
            );
            assert!(k.ptx_text.contains(".minnctapersm 1"));
        }
    }

    #[test]
    fn behavioral_witness_dual_mxfp8_batched_live_rounded_nvfp4_dyn_and_radix_topk() {
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, read_f32s, run_ptx_grid, run_ptx_grid_3d, s32_bytes};

        // 1. Single-read dual-orientation MXFP8 `[B=2, R=128, D=128]` F32 with `rounded_to=Bf16`,
        //    `has_live=true` (`live=[97]`), `tiled_scales=true`, `tiled_scales_col=true`:
        //    must match single-orientation row + single-orientation transposed BIT-FOR-BIT!
        let (b, r, d) = (2usize, 128usize, 128usize);
        let x: Vec<f32> = (0..b * r * d)
            .map(|i| {
                let s = ((i * 37 + 11) % 97) as f32 - 48.0;
                s * 0.03125 + if i % 257 == 0 { 0.000123 } else { 0.0 }
            })
            .collect();
        let live_val = 97i32;

        let dual = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            format: BlockQuantFormat::MxFp8,
            transpose: false,
            tiled_scales: true,
            dual_orientation: true,
            tiled_scales_col: true,
            batched: true,
            has_live: true,
            rounded_to: Some(ReductionIoDType::Bf16),
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let dual_res = run_ptx_grid_3d(
            &dual.ptx_text,
            [(r / 32) as u32, (d / 32) as u32, b as u32],
            dual.threads_per_block,
            dual.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_live", ParamVal::Buf(1)),
                ("p_codes_r", ParamVal::Buf(2)),
                ("p_scales_r", ParamVal::Buf(3)),
                ("p_codes_c", ParamVal::Buf(4)),
                ("p_scales_c", ParamVal::Buf(5)),
                ("p_batch", ParamVal::U32(b as u32)),
                ("p_rows", ParamVal::U32(r as u32)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                f32_bytes(&x),
                s32_bytes(&[live_val]),
                vec![0u8; b * r * d],
                vec![0u8; b * r * (d / 32)],
                vec![0u8; b * d * r],
                vec![0u8; b * d * (r / 32)],
            ],
        );

        let single_r = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            format: BlockQuantFormat::MxFp8,
            transpose: false,
            tiled_scales: true,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: true,
            has_live: true,
            rounded_to: Some(ReductionIoDType::Bf16),
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let sr_res = run_ptx_grid_3d(
            &single_r.ptx_text,
            [r as u32, d.div_ceil(128 * 4) as u32, b as u32],
            single_r.threads_per_block,
            single_r.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_live", ParamVal::Buf(1)),
                ("p_codes", ParamVal::Buf(2)),
                ("p_scales", ParamVal::Buf(3)),
                ("p_batch", ParamVal::U32(b as u32)),
                ("p_rows", ParamVal::U32(r as u32)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                f32_bytes(&x),
                s32_bytes(&[live_val]),
                vec![0u8; b * r * d],
                vec![0u8; b * r * (d / 32)],
            ],
        );

        let single_c = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            format: BlockQuantFormat::MxFp8,
            transpose: true,
            tiled_scales: true,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: true,
            has_live: true,
            rounded_to: Some(ReductionIoDType::Bf16),
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let sc_res = run_ptx_grid_3d(
            &single_c.ptx_text,
            [d.div_ceil(32) as u32, r.div_ceil(32) as u32, b as u32],
            single_c.threads_per_block,
            single_c.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_live", ParamVal::Buf(1)),
                ("p_codes", ParamVal::Buf(2)),
                ("p_scales", ParamVal::Buf(3)),
                ("p_batch", ParamVal::U32(b as u32)),
                ("p_rows", ParamVal::U32(r as u32)),
                ("p_cols", ParamVal::U32(d as u32)),
            ],
            vec![
                f32_bytes(&x),
                s32_bytes(&[live_val]),
                vec![0u8; b * d * r],
                vec![0u8; b * d * (r / 32)],
            ],
        );

        assert_eq!(dual_res.buffers[2], sr_res.buffers[2], "dual codes_r must be bitwise identical to single_r");
        assert_eq!(dual_res.buffers[3], sr_res.buffers[3], "dual scales_r must be bitwise identical to single_r");
        assert_eq!(dual_res.buffers[4], sc_res.buffers[2], "dual codes_c must be bitwise identical to single_c");
        assert_eq!(dual_res.buffers[5], sc_res.buffers[3], "dual scales_c must be bitwise identical to single_c");
        // Verify dead rows >= 97 are zeroed in codes_r across both batches.
        for bi in 0..b {
            for ri in 97..r {
                for ci in 0..d {
                    assert_eq!(dual_res.buffers[2][(bi * r + ri) * d + ci], 0);
                }
            }
        }

        // Also cover non-square BF16 linear (`64x96`, `ntr=2 != ntc=3`, multi-tile `L_TC_LOOP`
        // with `grid.y = 1` and distinct per-(row,col)-block power-of-two scales to catch any
        // swapped strides or misordered scales) and F16 mixed tiled/linear + `has_live=true`.
        for &(io_dt, rows, cols, gy, tiled_r, tiled_c, live_opt) in &[
            (ReductionIoDType::Bf16, 64usize, 96usize, 1u32, false, false, None),
            (ReductionIoDType::F16, 128, 128, 4, true, false, Some(73i32)),
        ] {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let ri = i / cols;
                    let ci = i % cols;
                    let blk_scale = 2.0f32.powi((((ri / 32) * 3 + (ci / 32)) % 6) as i32 - 2);
                    let row_scale = 2.0f32.powi((ri % 4) as i32 - 1);
                    let base = ((((i * 29 + 7) % 89) as f32 - 44.0) * 0.0625) * blk_scale * row_scale;
                    match io_dt {
                        ReductionIoDType::Bf16 => bf16_to_f32(f32_to_bf16(base)),
                        ReductionIoDType::F16 => f16_to_f32(f32_to_f16(base)),
                        ReductionIoDType::F32 => base,
                    }
                })
                .collect();
            let x_b: Vec<u8> = match io_dt {
                ReductionIoDType::Bf16 => bf16_bytes(&vals),
                ReductionIoDType::F16 => vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
                ReductionIoDType::F32 => f32_bytes(&vals),
            };
            let base = BlockQuantizeSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: io_dt,
                format: BlockQuantFormat::MxFp8,
                transpose: false,
                tiled_scales: tiled_r,
                dual_orientation: false,
                tiled_scales_col: false,
                batched: false,
                has_live: live_opt.is_some(),
                rounded_to: None,
                dynamic_tensor_scale: false,
                fused_gated_swiglu: false,
                keep_activation: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 128,
            };
            let kd = emit_block_quantize_ptx(BlockQuantizeSpec {
                dual_orientation: true,
                tiled_scales_col: tiled_c,
                ..base
            })
            .unwrap();
            let kr = emit_block_quantize_ptx(base).unwrap();
            let kc = emit_block_quantize_ptx(BlockQuantizeSpec {
                transpose: true,
                tiled_scales: tiled_c,
                ..base
            })
            .unwrap();
            let run_2d = |k: &crate::codegen::ir::GeneratedKernel,
                          grid: [u32; 2],
                          ret_specs: &[(&str, usize)]|
             -> Vec<Vec<u8>> {
                let mut params = vec![("p_x", ParamVal::Buf(0))];
                let mut bufs = vec![x_b.clone()];
                if let Some(lv) = live_opt {
                    params.push(("p_live", ParamVal::Buf(bufs.len())));
                    bufs.push(s32_bytes(&[lv]));
                }
                let ret_start = bufs.len();
                for &(name, len) in ret_specs {
                    params.push((name, ParamVal::Buf(bufs.len())));
                    bufs.push(vec![0u8; len]);
                }
                params.extend([("p_rows", ParamVal::U32(rows as u32)), ("p_cols", ParamVal::U32(cols as u32))]);
                let res = run_ptx_grid(&k.ptx_text, grid, k.threads_per_block, k.smem_bytes, &params, bufs);
                res.buffers[ret_start..].to_vec()
            };
            let d_outs = run_2d(
                &kd,
                [(rows / 32) as u32, gy],
                &[
                    ("p_codes_r", rows * cols),
                    ("p_scales_r", rows * (cols / 32)),
                    ("p_codes_c", cols * rows),
                    ("p_scales_c", cols * (rows / 32)),
                ],
            );
            let r_outs = run_2d(
                &kr,
                [rows as u32, cols.div_ceil(128 * (16 / io_dt.element_bytes() as usize)) as u32],
                &[("p_codes", rows * cols), ("p_scales", rows * (cols / 32))],
            );
            let c_outs = run_2d(
                &kc,
                [cols.div_ceil(32) as u32, rows.div_ceil(32) as u32],
                &[("p_codes", cols * rows), ("p_scales", cols * (rows / 32))],
            );
            assert_eq!(d_outs[0], r_outs[0], "dual {io_dt:?} codes_r mismatch");
            assert_eq!(d_outs[1], r_outs[1], "dual {io_dt:?} scales_r mismatch");
            assert_eq!(d_outs[2], c_outs[0], "dual {io_dt:?} codes_c mismatch");
            assert_eq!(d_outs[3], c_outs[1], "dual {io_dt:?} scales_c mismatch");
        }

        // 2. Dynamic NVFP4 tensor_scale (`F32 [1]`) + `has_live` + `batched` (`[2, 4, 16]`):
        //    bitwise identical to static scalar `p_tensor_scale` on live rows and 0 on dead rows.
        let nv_dyn = emit_block_quantize_ptx(BlockQuantizeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            format: BlockQuantFormat::NvFp4,
            transpose: false,
            tiled_scales: false,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: true,
            has_live: true,
            rounded_to: None,
            dynamic_tensor_scale: true,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 32,
        })
        .unwrap();
        let mut x4 = vec![0.0f32; 2 * 4 * 16];
        for bi in 0..2 {
            x4[(bi * 4) * 16] = 1.875;
            x4[(bi * 4) * 16 + 1] = 1.125;
            x4[(bi * 4 + 3) * 16] = 5.0; // dead row (live = 2)
        }
        let nv_res = run_ptx_grid_3d(
            &nv_dyn.ptx_text,
            [4, 1, 2],
            nv_dyn.threads_per_block,
            nv_dyn.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_live", ParamVal::Buf(1)),
                ("p_tscale_buf", ParamVal::Buf(2)),
                ("p_codes", ParamVal::Buf(3)),
                ("p_scales", ParamVal::Buf(4)),
                ("p_batch", ParamVal::U32(2)),
                ("p_rows", ParamVal::U32(4)),
                ("p_cols", ParamVal::U32(16)),
            ],
            vec![
                bf16_bytes(&x4),
                s32_bytes(&[2]),
                f32_bytes(&[0.2]),
                vec![0u8; 2 * 4 * 8],
                vec![0u8; 2 * 4],
            ],
        );
        for bi in 0..2 {
            assert_eq!(nv_res.buffers[4][bi * 4], 0x3d);
            assert_eq!(nv_res.buffers[4][bi * 4 + 3], 0);
            assert_eq!(nv_res.buffers[3][(bi * 4 + 3) * 8], 0);
        }

        // 3. O(V) 3-pass SMEM radix-select `top_k_mask` (`V = 530`, `K = 19`, `has_keep = true`,
        //    `mask_output = true`): tests ties at threshold, `-0.0` == `+0.0`, `NaN > +inf`, `-inf`,
        //    forbidden entries, AND row 1 having fewer allowed entries (`7 < 19`) than `top_k`!
        let (rows_k, cols_k, k_val) = (2usize, 530usize, 19usize);
        let mut sc = vec![0.0f32; rows_k * cols_k];
        let mut keep = vec![1u8; rows_k * cols_k];
        for (c, slot) in sc.iter_mut().enumerate().take(cols_k) {
            *slot = (((c * 17 + 3) % 41) as f32 - 20.0) * 0.5;
        }
        sc[5] = f32::NAN;
        sc[11] = f32::INFINITY;
        sc[12] = -0.0;
        sc[13] = 0.0;
        sc[20] = f32::NEG_INFINITY;
        // Force a 30-way tie right at the top-19 cutoff (`9.5`) with some forbidden entries mixed in.
        for j in 0..30 {
            let idx = 100 + j * 11;
            sc[idx] = 9.5;
            if j % 3 == 0 {
                keep[idx] = 0;
            }
        }
        keep[5] = 0; // forbidden NaN must NOT be selected!
        // Row 1: only 7 allowed entries (< K=19), including -inf and NaN.
        for c in 0..cols_k {
            sc[cols_k + c] = (c as f32) * 0.1;
            keep[cols_k + c] = 0;
        }
        for &c in &[3usize, 17, 64, 129, 256, 400, 529] {
            keep[cols_k + c] = 1;
        }
        sc[cols_k + 17] = f32::NEG_INFINITY;
        sc[cols_k + 400] = f32::NAN;

        let order_key = |v: f32| -> u32 {
            let c = v + 0.0f32;
            if c.is_nan() {
                u32::MAX
            } else {
                let b = c.to_bits();
                if b >= 0x8000_0000 { !b } else { b ^ 0x8000_0000 }
            }
        };
        let make_radix_u8 = |threads_per_block: u32| {
            emit_top_k_mask_ptx(TopKMaskSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::F32,
                top_k: k_val as u32,
                emit_indices: false,
                emit_values: false,
                has_keep: true,
                mask_output: true,
                uses_pdl: false,
                threads_per_block,
            })
            .unwrap()
        };
        let radix_u8 = make_radix_u8(128);
        let radix_u8_192 = make_radix_u8(192);
        for radix_k in [&radix_u8, &radix_u8_192] {
            let threads = radix_k.threads_per_block;
            assert!(radix_k.module.kernels[0].name.contains("topk_radix"));
            let r_res = run_ptx_grid(
                &radix_k.ptx_text,
                [rows_k as u32, 1],
                radix_k.threads_per_block,
                radix_k.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_keep", ParamVal::Buf(1)),
                    ("p_masked", ParamVal::Buf(2)),
                    ("p_rows", ParamVal::U32(rows_k as u32)),
                    ("p_cols", ParamVal::U32(cols_k as u32)),
                ],
                vec![f32_bytes(&sc), keep.clone(), vec![0u8; rows_k * cols_k]],
            );

            for ri in 0..rows_k {
                let mut pairs: Vec<(u32, usize)> = (0..cols_k)
                    .filter(|&c| keep[ri * cols_k + c] != 0)
                    .map(|c| (order_key(sc[ri * cols_k + c]), c))
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut expected = vec![0u8; cols_k];
                for &(_, c) in pairs.iter().take(k_val) {
                    expected[c] = 1;
                }
                let got = &r_res.buffers[2][ri * cols_k..(ri + 1) * cols_k];
                assert_eq!(got, expected.as_slice(), "radix u8 top_k_mask mismatch (threads={threads}) on row {ri}");
            }
        }

        // Multi-chunk vectorized 4-aligned (`V = 1540`, 4 `L_P4V` iterations at 128 threads,
        // exercising both ping-pong banks and bank-0 reuse) with 0xff-seeded outputs so any missed
        // write fails loudly, covering Pass-0 `%p_exact`, ties across the 3rd chunk, `act_quads`
        // tail skip, `allowed < K` shortage, and narrow BF16 vectorized loads.
        let cols_v = 1540usize;
        let rows_v = 3usize;
        let mut sc_v = vec![-5.0f32; rows_v * cols_v];
        let mut keep_v = vec![1u8; rows_v * cols_v];
        for c in 0..cols_v {
            // Row 0: exactly `k_val` entries in distinct high exponent bins spread across all chunks.
            sc_v[c] = if c % 79 == 0 && c / 79 < k_val { 100.0 + (c as f32) } else { -10.0 };
            // Row 1: trailing tail masked out (`c >= 1472`), 9 strictly larger values plus 19
            // cutoff ties spread across chunks 0, 1, and 2 (`c = 1024..1472` reuses bank 0).
            let r1 = cols_v + c;
            if c >= 1472 {
                keep_v[r1] = 0;
                sc_v[r1] = 999.0;
            } else if c < 9 {
                sc_v[r1] = 8.0 + (c as f32);
            } else if (c >= 1024 && (c - 1024) % 23 == 0 && (c - 1024) / 23 < 19)
                || c == 200
                || c == 600
            {
                sc_v[r1] = 3.25;
            } else {
                sc_v[r1] = ((c * 17) % 19) as f32 * 0.125 - 1.0;
            }
            // Row 2: shortage (`allowed = 7 < k_val`), so `%r_prefix == 0`.
            let r2 = 2 * cols_v + c;
            keep_v[r2] = u8::from(matches!(c, 1 | 5 | 513 | 1025 | 1030 | 1200 | 1539));
            sc_v[r2] = (c as f32) * 0.25;
        }
        let radix_bf16 = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            top_k: k_val as u32,
            emit_indices: false,
            emit_values: false,
            has_keep: true,
            mask_output: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let sc_v_bf16: Vec<f32> = sc_v.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        for (label, kernel, vals, input_bytes) in [
            ("f32", &radix_u8, sc_v.as_slice(), f32_bytes(&sc_v)),
            ("bf16", &radix_bf16, sc_v_bf16.as_slice(), bf16_bytes(&sc_v)),
        ] {
            let rv_res = run_ptx_grid(
                &kernel.ptx_text,
                [rows_v as u32, 1],
                kernel.threads_per_block,
                kernel.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_keep", ParamVal::Buf(1)),
                    ("p_masked", ParamVal::Buf(2)),
                    ("p_rows", ParamVal::U32(rows_v as u32)),
                    ("p_cols", ParamVal::U32(cols_v as u32)),
                ],
                vec![input_bytes, keep_v.clone(), vec![0xffu8; rows_v * cols_v]],
            );
            for ri in 0..rows_v {
                let mut pairs: Vec<(u32, usize)> = (0..cols_v)
                    .filter(|&c| keep_v[ri * cols_v + c] != 0)
                    .map(|c| (order_key(vals[ri * cols_v + c]), c))
                    .collect();
                pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut expected = vec![0u8; cols_v];
                for &(_, c) in pairs.iter().take(k_val) {
                    expected[c] = 1;
                }
                let got = &rv_res.buffers[2][ri * cols_v..(ri + 1) * cols_v];
                assert_eq!(got, expected.as_slice(), "vectorized {label} radix u8 top_k_mask mismatch on row {ri}");
            }
        }

        // Also test radix logit-mask mode (`mask_output=false, has_keep=false`) on row 0.
        let radix_logit = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: k_val as u32,
            emit_indices: false,
            emit_values: false,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        let rl_res = run_ptx_grid(
            &radix_logit.ptx_text,
            [1, 1],
            radix_logit.threads_per_block,
            radix_logit.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_masked", ParamVal::Buf(1)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(cols_k as u32)),
            ],
            vec![f32_bytes(&sc[..cols_k]), vec![0u8; cols_k * 4]],
        );
        let got_l = read_f32s(&rl_res.buffers[1]);
        let mut pairs0: Vec<(u32, usize)> = (0..cols_k).map(|c| (order_key(sc[c]), c)).collect();
        pairs0.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut sel0 = vec![false; cols_k];
        for &(_, c) in pairs0.iter().take(k_val) {
            sel0[c] = true;
        }
        for c in 0..cols_k {
            if sel0[c] {
                if sc[c].is_nan() {
                    assert!(got_l[c].is_nan(), "NaN must survive verbatim at col {c}");
                } else {
                    assert_eq!(got_l[c].to_bits(), sc[c].to_bits(), "val mismatch at col {c}");
                }
            } else {
                assert_eq!(got_l[c], f32::NEG_INFINITY, "non-topk must be -inf at col {c}");
            }
        }

        // 4. Frontier `top_k_mask` with `has_keep=true` shortage (`allowed=1 < K=2`),
        //    `emit_indices=true`, `emit_values=true`, `mask_output=true`: forbidden entry `0`
        //    (`100.0`) must never be selected or loaded; missing second slot writes `-1` and `-inf`.
        let fr_short = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: 2,
            emit_indices: true,
            emit_values: true,
            has_keep: true,
            mask_output: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        assert!(!fr_short.module.kernels[0].name.contains("radix"));
        let fr_res = run_ptx_grid(
            &fr_short.ptx_text,
            [1, 1],
            fr_short.threads_per_block,
            fr_short.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_keep", ParamVal::Buf(1)),
                ("p_masked", ParamVal::Buf(2)),
                ("p_indices", ParamVal::Buf(3)),
                ("p_values", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(2)),
            ],
            vec![
                f32_bytes(&[100.0, 2.0]),
                vec![0u8, 1u8],
                vec![0xFFu8; 2],
                vec![0u8; 8],
                vec![0u8; 8],
            ],
        );
        assert_eq!(fr_res.buffers[2], vec![0u8, 1u8]);
        let got_idx: Vec<i32> = fr_res.buffers[3]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let got_val = read_f32s(&fr_res.buffers[4]);
        assert_eq!(got_idx, vec![1, -1]);
        assert_eq!(got_val[0], 2.0);
        assert_eq!(got_val[1], f32::NEG_INFINITY);
    }

    #[test]
    fn with_facts_rejects_mismatched_target_sm_and_preserves_narrowed_smem() {
        let sm103_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let swiglu_sm80 = SwigluSpec {
            target_sm: TargetSm::Sm80,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::Bf16,
            layout: SwigluLayout::Apart,
            backward: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 2048,
        };
        assert_eq!(
            plan_swiglu_with_facts(swiglu_sm80, sm103_facts).unwrap_err(),
            RowSpecError::Legalize(crate::codegen::legalize::IsaLegalityError::CatalogFactUnavailable)
        );
        assert_eq!(
            emit_swiglu_ptx_with_facts(swiglu_sm80, sm103_facts).unwrap_err(),
            crate::codegen::certify::EmitError::Plan(RowSpecError::Legalize(
                crate::codegen::legalize::IsaLegalityError::CatalogFactUnavailable
            ))
        );

        let mut narrowed_sm103 = sm103_facts;
        narrowed_sm103.max_smem_bytes = 32 * 1024;
        let norm_sm103 = RowNormSpec {
            row_width_hint: 2048,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
        };
        let planned = plan_row_norm_fwd_with_facts(norm_sm103, narrowed_sm103).unwrap();
        let emitted = emit_row_norm_fwd_ptx_with_facts(norm_sm103, narrowed_sm103).unwrap();
        assert!(planned.formal_abi.smem_bytes <= narrowed_sm103.max_smem_bytes);
        assert_eq!(planned.formal_abi.smem_bytes, emitted.formal_abi.smem_bytes);
        assert_eq!(emitted.module.target_sm, TargetSm::Sm103a);
        assert!(emitted.module.ptx_version >= (8, 8));

        let mut tiny_sm103 = sm103_facts;
        tiny_sm103.max_smem_bytes = 64;
        assert!(plan_row_norm_fwd_with_facts(norm_sm103, tiny_sm103).is_err());
        assert!(emit_row_norm_fwd_ptx_with_facts(norm_sm103, tiny_sm103).is_err());
    }

    #[test]
    fn swiglu_mixed_dtype_matches_contract_forward_and_backward_across_all_pairs_and_sms() {
        let round_io = |v: f32, dt: ReductionIoDType| -> f32 {
            match dt {
                ReductionIoDType::F32 => v,
                ReductionIoDType::Bf16 => bf16_to_f32(f32_to_bf16(v)),
                ReductionIoDType::F16 => f16_to_f32(f32_to_f16(v)),
            }
        };
        let encode_io = |vals: &[f32], dt: ReductionIoDType| -> Vec<u8> {
            match dt {
                ReductionIoDType::F32 => f32_bytes(vals),
                ReductionIoDType::Bf16 => bf16_bytes(vals),
                ReductionIoDType::F16 => vals
                    .iter()
                    .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                    .collect(),
            }
        };
        let decode_io = decode_row_io;
        let to_buf_dt = crate::codegen::rows::primitives::io_to_buffer_dtype;

        assert_eq!(
            emit_swiglu_ptx(SwigluSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::F32,
                up_dtype: ReductionIoDType::Bf16,
                layout: SwigluLayout::Packed,
                backward: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 128,
            })
            .unwrap_err(),
            crate::codegen::certify::EmitError::Plan(RowSpecError::MixedPackedSwiglu)
        );

        let mixed_pairs = [
            (ReductionIoDType::F32, ReductionIoDType::Bf16),
            (ReductionIoDType::Bf16, ReductionIoDType::F32),
            (ReductionIoDType::F32, ReductionIoDType::F16),
            (ReductionIoDType::F16, ReductionIoDType::F32),
            (ReductionIoDType::Bf16, ReductionIoDType::F16),
            (ReductionIoDType::F16, ReductionIoDType::Bf16),
        ];

        for sm in ALL_SMS {
            let pdl = matches!(
                sm,
                TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
            );
            for (gate_dt, up_dt) in mixed_pairs {
                for backward in [false, true] {
                    let g = emit_swiglu_ptx(SwigluSpec {
                        target_sm: sm,
                        io_dtype: gate_dt,
                        up_dtype: up_dt,
                        layout: SwigluLayout::Apart,
                        backward,
                        accurate: false,
                        uses_pdl: pdl,
                        threads_per_block: 0,
                        row_width_hint: 256,
                    })
                    .unwrap();
                    audit_kernel_ir(&g.module.kernels[0]).unwrap();
                    if backward {
                        validate_stage4_launch_against_abi(
                            &g.formal_abi,
                            &[
                                KernelParamBinding::DeviceArg(0),
                                KernelParamBinding::DeviceArg(1),
                                KernelParamBinding::DeviceArg(2),
                                KernelParamBinding::DeviceRet(0),
                                KernelParamBinding::DeviceRet(1),
                                KernelParamBinding::ScalarU32(3),
                                KernelParamBinding::ScalarU32(13),
                            ],
                            sm,
                            &[
                                buf2(to_buf_dt(gate_dt), 3, 13),
                                buf2(to_buf_dt(up_dt), 3, 13),
                                buf2(BufferDType::F32, 3, 13),
                            ],
                            &[
                                buf2(to_buf_dt(gate_dt), 3, 13),
                                buf2(to_buf_dt(up_dt), 3, 13),
                            ],
                            [3, 1, 1],
                            g.formal_abi.required_block,
                            g.formal_abi.required_cluster,
                            g.smem_bytes,
                            Some(&[]),
                        )
                        .unwrap();
                    } else {
                        validate_stage4_launch_against_abi(
                            &g.formal_abi,
                            &[
                                KernelParamBinding::DeviceArg(0),
                                KernelParamBinding::DeviceArg(1),
                                KernelParamBinding::DeviceRet(0),
                                KernelParamBinding::ScalarU32(3),
                                KernelParamBinding::ScalarU32(13),
                            ],
                            sm,
                            &[
                                buf2(to_buf_dt(gate_dt), 3, 13),
                                buf2(to_buf_dt(up_dt), 3, 13),
                            ],
                            &[buf2(BufferDType::F32, 3, 13)],
                            [3, 1, 1],
                            g.formal_abi.required_block,
                            g.formal_abi.required_cluster,
                            g.smem_bytes,
                            Some(&[]),
                        )
                        .unwrap();
                    }
                }
            }
        }

        let run_swiglu = |k: &crate::codegen::ir::GeneratedKernel,
                          rows: usize,
                          cols: usize,
                          bufs: Vec<Vec<u8>>| {
            let p = &k.module.kernels[0].params;
            let mut bindings: Vec<(&str, ParamVal)> = (0..bufs.len())
                .map(|i| (p[i].name.as_str(), ParamVal::Buf(i)))
                .collect();
            bindings.push((p[bufs.len()].name.as_str(), ParamVal::U32(rows as u32)));
            bindings.push((p[bufs.len() + 1].name.as_str(), ParamVal::U32(cols as u32)));
            run_ptx_grid(&k.ptx_text, [rows as u32, 1], k.threads_per_block, 0, &bindings, bufs)
        };
        for (gate_dt, up_dt) in mixed_pairs {
            for &(rows, cols) in &[(2usize, 12usize), (3usize, 13usize)] {
                let n = rows * cols;
                let gate: Vec<f32> = (0..n)
                    .map(|i| round_io(-2.1 + 0.137 * (i as f32), gate_dt))
                    .collect();
                let up: Vec<f32> = (0..n)
                    .map(|i| round_io(1.4 - 0.083 * (i as f32), up_dt))
                    .collect();
                let dy: Vec<f32> = (0..n)
                    .map(|i| 0.35 + 0.041 * ((i % 11) as f32) - 0.2)
                    .collect();

                for accurate in [false, true] {
                    let fwd = emit_swiglu_ptx(SwigluSpec {
                        target_sm: TargetSm::Sm100a,
                        io_dtype: gate_dt,
                        up_dtype: up_dt,
                        layout: SwigluLayout::Apart,
                        backward: false,
                        accurate,
                        uses_pdl: false,
                        threads_per_block: 128,
                        row_width_hint: cols as u32,
                    })
                    .unwrap();
                    let fwd_res = run_swiglu(
                        &fwd,
                        rows,
                        cols,
                        vec![
                            encode_io(&gate, gate_dt),
                            encode_io(&up, up_dt),
                            vec![0u8; n * 4],
                        ],
                    );
                    let got_out = read_f32s(&fwd_res.buffers[2]);
                    for i in 0..n {
                        let g64 = gate[i] as f64;
                        let sig = 1.0 / (1.0 + (-g64).exp());
                        let act = round_io((g64 * sig) as f32, gate_dt);
                        let exp_out = act * up[i];
                        let tol = if accurate { 1e-5 } else { 2e-3 } * exp_out.abs().max(1.0);
                        assert!(
                            (got_out[i] - exp_out).abs() <= tol,
                            "fwd ({gate_dt:?},{up_dt:?}) acc={accurate} {rows}x{cols} [{i}]: got {} exp {exp_out}",
                            got_out[i]
                        );
                    }

                    let bwd = emit_swiglu_ptx(SwigluSpec {
                        target_sm: TargetSm::Sm100a,
                        io_dtype: gate_dt,
                        up_dtype: up_dt,
                        layout: SwigluLayout::Apart,
                        backward: true,
                        accurate,
                        uses_pdl: false,
                        threads_per_block: 128,
                        row_width_hint: cols as u32,
                    })
                    .unwrap();
                    let bwd_res = run_swiglu(
                        &bwd,
                        rows,
                        cols,
                        vec![
                            encode_io(&gate, gate_dt),
                            encode_io(&up, up_dt),
                            f32_bytes(&dy),
                            vec![0u8; n * gate_dt.element_bytes() as usize],
                            vec![0u8; n * up_dt.element_bytes() as usize],
                        ],
                    );
                    let got_dg = decode_io(&bwd_res.buffers[3], gate_dt);
                    let got_du = decode_io(&bwd_res.buffers[4], up_dt);
                    for i in 0..n {
                        let g64 = gate[i] as f64;
                        let sig = 1.0 / (1.0 + (-g64).exp());
                        let slope = (sig * (1.0 + g64 * (1.0 - sig))) as f32;
                        let exp_dg = round_io((dy[i] * up[i]) * slope, gate_dt);
                        let act_c = round_io((g64 * sig) as f32, gate_dt);
                        let exp_du = round_io(dy[i] * act_c, up_dt);
                        let dg_tol = match gate_dt {
                            ReductionIoDType::F32 => if accurate { 1e-5 } else { 2e-3 },
                            ReductionIoDType::F16 => 3e-3,
                            ReductionIoDType::Bf16 => 2e-2,
                        } * exp_dg.abs().max(1.0);
                        let du_tol = match up_dt {
                            ReductionIoDType::F32 => if accurate { 1e-5 } else { 2e-3 },
                            ReductionIoDType::F16 => 3e-3,
                            ReductionIoDType::Bf16 => 2e-2,
                        } * exp_du.abs().max(1.0);
                        assert!(
                            (got_dg[i] - exp_dg).abs() <= dg_tol,
                            "bwd dg ({gate_dt:?},{up_dt:?}) acc={accurate} {rows}x{cols} [{i}]: got {} exp {exp_dg}",
                            got_dg[i]
                        );
                        assert!(
                            (got_du[i] - exp_du).abs() <= du_tol,
                            "bwd du ({gate_dt:?},{up_dt:?}) acc={accurate} {rows}x{cols} [{i}]: got {} exp {exp_du}",
                            got_du[i]
                        );
                    }
                }
            }
        }

        // Pin exact backward du rounding split: mixed (bf16 gate, f32 up) rounds silu to bf16
        // before multiplying by dy, while same-dtype (bf16, bf16) keeps f32 silu (Liger contract).
        let g_val = 2.0f32;
        let silu_exact = g_val / (1.0 + (-g_val).exp());
        let silu_bf16 = bf16_to_f32(f32_to_bf16(silu_exact));
        let dy_split = 1.125f32;
        let exp_unrounded = bf16_to_f32(f32_to_bf16(dy_split * silu_exact));
        let exp_rounded = bf16_to_f32(f32_to_bf16(dy_split * silu_bf16));
        assert_ne!(exp_unrounded, exp_rounded);

        let mixed_bwd = emit_swiglu_ptx(SwigluSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::F32,
            layout: SwigluLayout::Apart,
            backward: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
            row_width_hint: 4,
        })
        .unwrap();
        let m_res = run_swiglu(
            &mixed_bwd,
            1,
            4,
            vec![
                bf16_bytes(&[g_val; 4]),
                f32_bytes(&[1.0; 4]),
                f32_bytes(&[1.0; 4]),
                vec![0u8; 8],
                vec![0u8; 16],
            ],
        );
        for &v in &read_f32s(&m_res.buffers[4]) {
            assert_eq!(v, silu_bf16, "mixed (bf16,f32) du must use bf16-rounded silu");
        }

        let same_bwd = emit_swiglu_ptx(SwigluSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::Bf16,
            layout: SwigluLayout::Apart,
            backward: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
            row_width_hint: 4,
        })
        .unwrap();
        let s_res = run_swiglu(
            &same_bwd,
            1,
            4,
            vec![
                bf16_bytes(&[g_val; 4]),
                bf16_bytes(&[1.0; 4]),
                bf16_bytes(&[dy_split; 4]),
                vec![0u8; 8],
                vec![0u8; 8],
            ],
        );
        for &v in &read_bf16s(&s_res.buffers[4]) {
            assert_eq!(v, exp_unrounded, "same-dtype (bf16,bf16) du must keep f32 silu");
        }

        // 4. Pin accurate range-protection witnesses:
        //    (a) underflow-protected dgate: BF16 gate=-40, F32 up=2^120, F32 dy=2^-120 -> finite ~-1.66e-16;
        //    (b) overflow-protected dgate (row 15166): gate=0, up=2, dy=2^127 -> 2^127;
        //    (c) join-path dgate: gate=2, up=0, dy=2^127 -> 0.0 (no inf*0 NaN);
        //    (d) finite gate=-88 accurate forward with up=2^120 -> ~-0.7082, while gate=-inf -> 0.0.
        let acc_bwd_bf16_f32 = emit_swiglu_ptx(SwigluSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::F32,
            layout: SwigluLayout::Apart,
            backward: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
            row_width_hint: 4,
        })
        .unwrap();
        let u2_120 = 2.0f32.powi(120);
        let u2_m120 = 2.0f32.powi(-120);
        let u2_127 = 2.0f32.powi(127);
        let edge_bwd = run_swiglu(
            &acc_bwd_bf16_f32,
            1,
            4,
            vec![
                bf16_bytes(&[-40.0, 0.0, 2.0, f32::NEG_INFINITY]),
                f32_bytes(&[u2_120, 2.0, 0.0, 1.0]),
                f32_bytes(&[u2_m120, u2_127, 3.2e38f32, 1.0]),
                vec![0u8; 8],
                vec![0u8; 16],
            ],
        );
        let edge_dg = read_bf16s(&edge_bwd.buffers[3]);
        let g40 = -40.0f64;
        let s40 = 1.0 / (1.0 + (-g40).exp());
        let exp_dg40 = bf16_to_f32(f32_to_bf16((s40 * (1.0 + g40 * (1.0 - s40))) as f32));
        assert!(edge_dg[0] != 0.0 && edge_dg[0].is_finite(), "dgate(-40) must not underflow to 0: {}", edge_dg[0]);
        assert!((edge_dg[0] - exp_dg40).abs() <= 2e-2 * exp_dg40.abs(), "dgate(-40): got {} exp {exp_dg40}", edge_dg[0]);
        assert_eq!(edge_dg[1], u2_127, "row 15166 overflow-safe dgate");
        assert_eq!(edge_dg[2], 0.0, "join path zero up * large dy must stay 0.0, not NaN");
        assert_eq!(edge_dg[3], 0.0, "-inf gate dgate must stay 0.0, not NaN");

        let acc_fwd_bf16_f32 = emit_swiglu_ptx(SwigluSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::F32,
            layout: SwigluLayout::Apart,
            backward: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
            row_width_hint: 4,
        })
        .unwrap();
        let edge_fwd = run_swiglu(
            &acc_fwd_bf16_f32,
            1,
            4,
            vec![
                bf16_bytes(&[-88.0, f32::NEG_INFINITY, 0.0, 2.0]),
                f32_bytes(&[u2_120, u2_120, 1.0, 1.0]),
                vec![0u8; 16],
            ],
        );
        let edge_out = read_f32s(&edge_fwd.buffers[2]);
        let g88 = -88.0f64;
        let silu88_bf16 = bf16_to_f32(f32_to_bf16((g88 / (1.0 + (-g88).exp())) as f32));
        let exp_out88 = silu88_bf16 * u2_120;
        assert!(
            (edge_out[0] - exp_out88).abs() <= 2e-2 * exp_out88.abs(),
            "accurate fwd at gate=-88, up=2^120: got {} exp {exp_out88}",
            edge_out[0]
        );
        assert_eq!(edge_out[1], 0.0, "-inf gate forward must stay 0.0, not NaN");
    }

    #[test]
    fn rows_parity_wave_sinkhorn_hc12_mixed_memblend_wide_gather_and_rounded_inv_rms() {
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();

        // 1. Row 19725: Sinkhorn dim > 8 (9-stream & 12-stream hc12) derives SMEM workspace without
        //    any static H=8 cap, refusing only when workspace exceeds max_smem_bytes.
        let sk9 = validate_sinkhorn_spec(
            SinkhornSpec {
                target_sm: TargetSm::Sm80,
                io_dtype: ReductionIoDType::Bf16,
                dim: 9,
                iters: 20,
                backward: true,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 32,
            },
            NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap(),
        )
        .unwrap();
        assert_eq!(sk9.per_thread_floats, 5 * 81 + 18 + sk9.kept_checkpoints * 81);
        assert!(sk9.smem_bytes <= NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap().max_smem_bytes);

        for sm in ALL_SMS {
            let pdl = matches!(
                sm,
                TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
            );
            for backward in [false, true] {
                let g = emit_sinkhorn_ptx(SinkhornSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    dim: 12,
                    iters: 20,
                    backward,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: 0,
                })
                .unwrap();
                audit_kernel_ir(&g.module.kernels[0]).unwrap();
            }
        }
        // Numerical witness for dim=12 Sinkhorn forward against independent f64 truth.
        let h12 = 12usize;
        let logits12: Vec<f32> = (0..h12 * h12)
            .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.15)
            .collect();
        let sk12_fwd = emit_sinkhorn_ptx(SinkhornSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            dim: 12,
            iters: 10,
            backward: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 0,
        })
        .unwrap();
        let sk12_res = run_ptx_grid(
            &sk12_fwd.ptx_text,
            [1, 1],
            sk12_fwd.threads_per_block,
            sk12_fwd.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_out", ParamVal::Buf(1)),
                ("p_rows", ParamVal::U32(1)),
                ("p_eps", ParamVal::F32(1e-6)),
            ],
            vec![f32_bytes(&logits12), vec![0u8; h12 * h12 * 4]],
        );
        let got_sk12 = read_f32s(&sk12_res.buffers[1]);
        let exp_sk12 = sinkhorn_fwd_f64(
            &logits12.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            h12,
            10,
            1e-6,
        );
        for (i, (&got, &exp)) in got_sk12.iter().zip(exp_sk12.iter()).enumerate() {
            assert!(
                (got as f64 - exp).abs() < 1e-4,
                "sinkhorn dim=12 [{i}]: got {got} exp {exp}"
            );
        }
        assert_eq!(
            validate_sinkhorn_spec(
                SinkhornSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: ReductionIoDType::F32,
                    dim: 200,
                    iters: 4,
                    backward: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
                b200,
            )
            .unwrap_err(),
            RowSpecError::SmemBudgetInsufficient
        );

        // 2. Row 19725: stream-mix, collapsed-norm, and mixed-sources admit S > 16 (and > 128
        //    strided SMEM loads) bounded by checked SMEM & ABI budget rather than a static 16 cap.
        let col132 = emit_mhc_collapsed_norm_ptx(MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            streams: 132,
            has_weight: true,
            weight_offset: false,
            after_cast: false,
            backward: false,
            has_read_cotangent: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: 64,
        })
        .unwrap();
        audit_kernel_ir(&col132.module.kernels[0]).unwrap();
        let mix24 = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::F32,
            kind: StreamMixKind::MemoryBlend,
            streams: 24,
            backward: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 256,
        })
        .unwrap();
        audit_kernel_ir(&mix24.module.kernels[0]).unwrap();
        let ms32 = emit_mixed_sources_ptx(MixedSourcesSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            kind: MixedSourcesKind::Anchored,
            sources: 32,
            scaled: true,
            has_known: false,
            has_valid: false,
            shifted: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 256,
        })
        .unwrap();
        audit_kernel_ir(&ms32.module.kernels[0]).unwrap();
        assert_eq!(
            validate_mhc_stream_mix_spec(
                MhcStreamMixSpec {
                    target_sm: TargetSm::Sm90a,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype: ReductionIoDType::Bf16,
                    kind: StreamMixKind::MemoryBlend,
                    streams: 400,
                    backward: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 64,
                },
                h100,
            )
            .unwrap_err(),
            RowSpecError::SmemBudgetInsufficient
        );
        assert_eq!(
            validate_mixed_sources_spec(
                MixedSourcesSpec {
                    target_sm: TargetSm::Sm90a,
                    io_dtype: ReductionIoDType::Bf16,
                    kind: MixedSourcesKind::Mixture,
                    sources: MAX_ABI_STREAM_DIVISOR + 1,
                    scaled: false,
                    has_known: false,
                    has_valid: false,
                    shifted: false,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 64,
                },
                h100,
            )
            .unwrap_err(),
            RowSpecError::InvalidStreamCount
        );

        // 3. Mixed-dtype memory_blend (bf16 lanes + f32 total): out in bf16, dtotal in f32.
        let s = 2usize;
        let cols = 5usize;
        let lanes: Vec<f32> = (0..s * cols)
            .map(|i| bf16_to_f32(f32_to_bf16(0.25 + 0.1 * (i as f32))))
            .collect();
        let mix_mat = vec![0.6f32, 0.4, 0.3, 0.7];
        let rates = vec![0.25f32, 0.5];
        let total_f32 = vec![1.000_123_4f32, -0.750_312_5, 2.125_488_3, 0.333_333_34, -1.777_777_8];
        let mb_fwd = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::F32,
            kind: StreamMixKind::MemoryBlend,
            streams: s as u32,
            backward: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let mb_fres = run_ptx_grid(
            &mb_fwd.ptx_text,
            [1, 1],
            mb_fwd.threads_per_block,
            mb_fwd.smem_bytes,
            &[
                ("p_lanes", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&lanes),
                f32_bytes(&mix_mat),
                f32_bytes(&rates),
                f32_bytes(&total_f32),
                vec![0u8; s * cols * 2],
            ],
        );
        let got_mb_out = read_bf16s(&mb_fres.buffers[4]);
        for i in 0..s {
            for c in 0..cols {
                let msum: f32 = (0..s).map(|j| mix_mat[i * s + j] * lanes[j * cols + c]).sum();
                let exp = bf16_to_f32(f32_to_bf16((1.0 - rates[i]) * msum + rates[i] * total_f32[c]));
                assert_eq!(got_mb_out[i * cols + c], exp, "memblend fwd ({i},{c})");
            }
        }
        let dout: Vec<f32> = (0..s * cols)
            .map(|i| bf16_to_f32(f32_to_bf16(0.5 + 0.125 * (i as f32))))
            .collect();
        let mb_bwd = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::F32,
            kind: StreamMixKind::MemoryBlend,
            streams: s as u32,
            backward: true,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let mb_bres = run_ptx_grid(
            &mb_bwd.ptx_text,
            [1, 1],
            mb_bwd.threads_per_block,
            mb_bwd.smem_bytes,
            &[
                ("p_dout", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_dlanes", ParamVal::Buf(3)),
                ("p_dbranch", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&dout),
                f32_bytes(&mix_mat),
                f32_bytes(&rates),
                vec![0u8; s * cols * 2],
                vec![0u8; cols * 4],
            ],
        );
        let got_dlanes = read_bf16s(&mb_bres.buffers[3]);
        let got_dtotal = read_f32s(&mb_bres.buffers[4]);
        for c in 0..cols {
            let exp_dt: f32 = (0..s).map(|i| rates[i] * dout[i * cols + c]).sum();
            assert!((got_dtotal[c] - exp_dt).abs() < 1e-6, "memblend bwd dtotal[{c}]");
            for j in 0..s {
                let exp_dl: f32 = (0..s)
                    .map(|i| mix_mat[i * s + j] * (1.0 - rates[i]) * dout[i * cols + c])
                    .sum();
                let exp_dl_bf16 = bf16_to_f32(f32_to_bf16(exp_dl));
                assert_eq!(got_dlanes[j * cols + c], exp_dl_bf16, "memblend bwd dlanes({j},{c})");
            }
        }

        // 4. gather_sum with wider f32 initial and f32 output over bf16 rows (no double rounding),
        //    plus post-sum `has_initial` cancellation witness (`[2^24, -2^24] + 1 = 1`).
        let run_gsum_init = |io_dtype, threads_per_block, cols: u32, rows_b, tbl: &[i32], wgt: &[f32], init: &[f32]| {
            let k = emit_gather_row_ptx(GatherRowSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype,
                out_dtype: ReductionIoDType::F32,
                kind: GatherRowKind::GatherSum,
                routes: 2,
                has_weights: true,
                has_initial: true,
                uses_pdl: false,
                threads_per_block,
                row_width_hint: cols,
            })
            .unwrap();
            let res = run_ptx_grid(
                &k.ptx_text,
                [1, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_rows", ParamVal::Buf(0)),
                    ("p_table", ParamVal::Buf(1)),
                    ("p_weights", ParamVal::Buf(2)),
                    ("p_init", ParamVal::Buf(3)),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_src_rows", ParamVal::U32(2)),
                    ("p_tokens", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(cols)),
                ],
                vec![rows_b, s32_bytes(tbl), f32_bytes(wgt), f32_bytes(init), vec![0u8; (cols as usize) * 4]],
            );
            read_f32s(&res.buffers[4])
        };
        let g_rows: Vec<f32> = vec![
            bf16_to_f32(f32_to_bf16(0.5)), bf16_to_f32(f32_to_bf16(1.25)), bf16_to_f32(f32_to_bf16(-0.75)),
            bf16_to_f32(f32_to_bf16(0.25)), bf16_to_f32(f32_to_bf16(-0.5)), bf16_to_f32(f32_to_bf16(2.0)),
        ];
        let g_init = vec![1.000_061f32, -0.333_333_34, 0.000_122_070_31]; // non-bf16-representable f32
        let g_w = vec![0.3f32, 0.7];
        let got_gs = run_gsum_init(ReductionIoDType::Bf16, 64, 3, bf16_bytes(&g_rows), &[0, 1], &g_w, &g_init);
        for c in 0..3 {
            let exp = g_rows[3 + c].mul_add(g_w[1], g_rows[c].mul_add(g_w[0], 0.0)) + g_init[c];
            assert_eq!(
                got_gs[c].to_bits(),
                exp.to_bits(),
                "gather_sum f32 init/out [{c}]: got {} exp {exp}",
                got_gs[c]
            );
        }
        let got_cancel = run_gsum_init(
            ReductionIoDType::F32,
            32,
            1,
            f32_bytes(&[16_777_216.0f32, -16_777_216.0f32]),
            &[0, 1],
            &[1.0f32, 1.0f32],
            &[1.0f32],
        );
        assert_eq!(got_cancel[0].to_bits(), 1.0f32.to_bits());

        // 5. Row 19669: BF16 inverse_rounded=true unweighted RMSNorm backward matches the
        //    established separate-rounding pullback contract and independent f64 truth.
        let d_rn = 16usize;
        let x_rn: Vec<f32> = (0..d_rn)
            .map(|i| bf16_to_f32(f32_to_bf16(-1.5 + 0.21 * (i as f32))))
            .collect();
        let dy_rn: Vec<f32> = (0..d_rn)
            .map(|i| bf16_to_f32(f32_to_bf16(0.75 - 0.09 * (i as f32))))
            .collect();
        let msq_rn: f32 = x_rn.iter().map(|&v| v * v).sum::<f32>() / (d_rn as f32) + 1e-6;
        let inv_rn = 1.0 / msq_rn.sqrt();
        let mult_rn = bf16_to_f32(f32_to_bf16(inv_rn));
        let red_rn: f32 = bf16_to_f32(f32_to_bf16(
            x_rn.iter()
                .zip(dy_rn.iter())
                .map(|(&x, &dy)| bf16_to_f32(f32_to_bf16(dy * x)))
                .sum::<f32>(),
        ));
        let corr_rn = red_rn * (-0.5 * (inv_rn / msq_rn)) / (d_rn as f32);

        let rn_bwd = emit_row_norm_bwd_ptx(RowNormSpec {
            has_weight: false,
            inverse_rounded: true,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: d_rn as u32,
            ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
        })
        .unwrap();
        let rn_res = run_ptx_grid(
            &rn_bwd.ptx_text,
            [1, 1],
            rn_bwd.threads_per_block,
            rn_bwd.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_dx", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(d_rn as u32)),
            ],
            vec![
                bf16_bytes(&x_rn),
                bf16_bytes(&dy_rn),
                f32_bytes(&[msq_rn]),
                vec![0u8; d_rn * 2],
            ],
        );
        let got_dx = read_bf16s(&rn_res.buffers[3]);
        // Independent float64 analytical gradient of x / sqrt(mean(x^2) + eps).
        let msq64: f64 = x_rn.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d_rn as f64) + 1e-6;
        let inv64 = 1.0 / msq64.sqrt();
        let dot64: f64 = x_rn.iter().zip(dy_rn.iter()).map(|(&x, &dy)| (x as f64) * (dy as f64)).sum();
        for i in 0..d_rn {
            let direct = bf16_to_f32(f32_to_bf16(dy_rn[i] * mult_rn));
            let term2 = bf16_to_f32(f32_to_bf16((2.0 * x_rn[i]) * corr_rn));
            let exp_contract = bf16_to_f32(f32_to_bf16(direct + term2));
            let exp_f64 = (dy_rn[i] as f64) * inv64 - (x_rn[i] as f64) * dot64 * inv64 / (msq64 * d_rn as f64);
            assert_eq!(got_dx[i], exp_contract, "inverse_rounded rms bwd contract [{i}]");
            assert!(
                (got_dx[i] as f64 - exp_f64).abs() <= 2e-2 * exp_f64.abs().max(1.0),
                "inverse_rounded rms bwd f64 [{i}]: got {} exp_f64 {exp_f64}",
                got_dx[i]
            );
        }
    }

    #[test]
    fn row_norm_stats_only_fwd_and_bwd_match_f64_reference() {
        // StatsOnly emits per-stream `inv_rms` (and `stream` when residual != None)
        // without materializing normed output; backward consumes `inv_rms` and `d_inv_rms`.
        let rows = 8usize;
        let cols = 64usize;
        let group = 4u32;
        let eps = 1e-6f32;
        let base = RowNormSpec {
            epilogue: RowNormEpilogue::StatsOnly,
            has_weight: false,
            accurate: true,
            threads_per_block: 32,
            row_width_hint: cols as u32,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
        };

        // 1. Injected residual seam (GatedResidual hc_norm shape): (x, branch, inject) -> (stream, inv_rms).
        let fwd_inj = emit_row_norm_fwd_ptx(RowNormSpec {
            residual: ResidualMode::Injected,
            inject_group_size: group,
            ..base
        })
        .unwrap();
        assert_eq!(fwd_inj.formal_abi.ret_specs.len(), 2);

        let x: Vec<f32> = (0..rows * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 29 + 7) % 61) as f32 - 30.0) * 0.05)))
            .collect();
        let branch: Vec<f32> = (0..(rows / group as usize) * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 19 + 3) % 43) as f32 - 21.0) * 0.04)))
            .collect();
        let inject: Vec<f32> = (0..rows).map(|r| 0.25 + 0.1 * (r as f32)).collect();
        let res_fwd = run_ptx_grid(
            &fwd_inj.ptx_text,
            [rows as u32, 1],
            fwd_inj.threads_per_block,
            fwd_inj.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_stream", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_inject", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::U32(eps.to_bits())),
            ],
            vec![
                bf16_bytes(&x),
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * 4],
                bf16_bytes(&branch),
                f32_bytes(&inject),
            ],
        );
        let got_stream = read_bf16s(&res_fwd.buffers[1]);
        let got_inv = read_f32s(&res_fwd.buffers[2]);

        let mut ref_stream = vec![0.0f64; rows * cols];
        let mut ref_inv = vec![0.0f64; rows];
        for r in 0..rows {
            let b = r / group as usize;
            let mut sum_sq = 0.0f64;
            for c in 0..cols {
                let scaled_b = bf16_to_f32(f32_to_bf16(branch[b * cols + c] * inject[r]));
                let s_bf16 = bf16_to_f32(f32_to_bf16(x[r * cols + c] + scaled_b));
                ref_stream[r * cols + c] = s_bf16 as f64;
                assert_eq!(got_stream[r * cols + c], s_bf16, "stream[{r},{c}] mismatch");
                sum_sq += (s_bf16 as f64) * (s_bf16 as f64);
            }
            ref_inv[r] = 1.0 / (sum_sq / (cols as f64) + eps as f64).sqrt();
            assert!(
                (got_inv[r] as f64 - ref_inv[r]).abs() <= 1e-5 * ref_inv[r],
                "inv_rms[{r}] mismatch: got {} exp {}",
                got_inv[r],
                ref_inv[r]
            );
        }

        // 2. StatsOnly backward with d_stream + injected branch -> (dx, dinject).
        let bwd_inj = emit_row_norm_bwd_ptx(RowNormSpec {
            residual: ResidualMode::Injected,
            inject_group_size: group,
            has_stream_cotangent: true,
            ..base
        })
        .unwrap();
        let d_inv: Vec<f32> = (0..rows).map(|r| -0.7 + 0.23 * (r as f32)).collect();
        let d_stream: Vec<f32> = (0..rows * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 5) % 53) as f32 - 26.0) * 0.03)))
            .collect();
        let res_bwd = run_ptx_grid(
            &bwd_inj.ptx_text,
            [rows as u32, 1],
            bwd_inj.threads_per_block,
            bwd_inj.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_ds", ParamVal::Buf(3)),
                ("p_branch", ParamVal::Buf(4)),
                ("p_dx", ParamVal::Buf(5)),
                ("p_dinject", ParamVal::Buf(6)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                res_fwd.buffers[1].clone(),
                f32_bytes(&d_inv),
                res_fwd.buffers[2].clone(),
                bf16_bytes(&d_stream),
                bf16_bytes(&branch),
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * 4],
            ],
        );
        let got_dx = read_bf16s(&res_bwd.buffers[5]);
        let got_dinj = read_f32s(&res_bwd.buffers[6]);
        for r in 0..rows {
            let b = r / group as usize;
            let inv = ref_inv[r];
            let coeff = -(inv * inv * inv / (cols as f64)) * (d_inv[r] as f64);
            let mut exp_dinj = 0.0f64;
            for c in 0..cols {
                let exp_dx = (d_stream[r * cols + c] as f64) + coeff * ref_stream[r * cols + c];
                assert!(
                    (got_dx[r * cols + c] as f64 - exp_dx).abs() <= 2e-2 * exp_dx.abs().max(1.0),
                    "dx[{r},{c}] mismatch: got {} exp {exp_dx}",
                    got_dx[r * cols + c]
                );
                exp_dinj += exp_dx * (branch[b * cols + c] as f64);
            }
            assert!(
                (got_dinj[r] as f64 - exp_dinj).abs() <= 3e-2 * exp_dinj.abs().max(1.0),
                "dinject[{r}] mismatch: got {} exp {exp_dinj}",
                got_dinj[r]
            );
        }

        // 3. ResidualMode::None returns only `(inv_rms,)` and rejects invalid weight/layernorm combos.
        let fwd_plain = emit_row_norm_fwd_ptx(RowNormSpec {
            accurate: false,
            ..base
        })
        .unwrap();
        assert_eq!(fwd_plain.formal_abi.ret_specs.len(), 1);
        // 4. StatsOnly with `inverse_rounded=true` must still save exact unrounded FP32 `inv_rms`
        //    so backward pullback cubes the true inverse rather than a BF16-rounded value.
        let fwd_ir = emit_row_norm_fwd_ptx(RowNormSpec {
            inverse_rounded: true,
            ..base
        })
        .unwrap();
        let pair_row: Vec<f32> = (0..cols).map(|c| if c % 2 == 0 { 1.0 } else { 2.0 }).collect();
        let res_ir = run_ptx_grid(
            &fwd_ir.ptx_text,
            [1, 1],
            fwd_ir.threads_per_block,
            fwd_ir.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_stat0", ParamVal::Buf(1)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::U32(eps.to_bits())),
            ],
            vec![bf16_bytes(&pair_row), vec![0u8; 4]],
        );
        let ir_inv = read_f32s(&res_ir.buffers[1])[0];
        let exp_ir_inv = 1.0f64 / (2.5f64 + eps as f64).sqrt();
        assert!(
            (ir_inv as f64 - exp_ir_inv).abs() <= 1e-5,
            "StatsOnly + inverse_rounded=true must save unrounded f32 inv_rms: got {ir_inv}, exp {exp_ir_inv}"
        );
        assert!(emit_row_norm_fwd_ptx(RowNormSpec {
            has_weight: true,
            accurate: false,
            ..base
        })
        .is_err());

        // 5. Full RMSNorm backward with `stat_is_inv=true` consumes `StatsOnly` forward's
        //    `inv_rms` directly and combines direct + correction in FP32 before BF16
        //    rounding, matching f64 reference for both default and `inverse_rounded=true`.
        let facts = NvidiaTargetFacts::for_sm(base.target_sm).unwrap();
        let inv_ops = RowNormOperands { stat_is_inv: true, ..Default::default() };
        let full_spec = RowNormSpec {
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            accurate: true,
            ..base
        };
        let dy: Vec<f32> = (0..rows * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 17 + 11) % 47) as f32 - 23.0) * 0.06)))
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|c| bf16_to_f32(f32_to_bf16(0.75 + ((c * 7) % 13) as f32 * 0.04)))
            .collect();
        let res_plain_fwd = run_ptx_grid(
            &fwd_plain.ptx_text,
            [rows as u32, 1],
            fwd_plain.threads_per_block,
            fwd_plain.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_stat0", ParamVal::Buf(1)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::U32(eps.to_bits())),
            ],
            vec![bf16_bytes(&x), vec![0u8; rows * 4]],
        );
        let fwd_inv = read_f32s(&res_plain_fwd.buffers[1]);
        for &(accurate, inverse_rounded) in &[(true, false), (false, false), (true, true)] {
            let s = RowNormSpec { accurate, inverse_rounded, ..full_spec };
            let bwd_inv = emit_row_norm_bwd_ptx_with_operands(s, inv_ops, facts).unwrap();
            assert!(bwd_inv.symbol.starts_with("rime_rows_rmsnorm_bwd_bf16_"));
            let res_bwd_inv = run_ptx_grid(
                &bwd_inv.ptx_text,
                [rows as u32, 1],
                bwd_inv.threads_per_block,
                bwd_inv.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_dy", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_dx", ParamVal::Buf(4)),
                    ("p_dw", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    bf16_bytes(&x),
                    bf16_bytes(&dy),
                    res_plain_fwd.buffers[1].clone(),
                    bf16_bytes(&w),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * cols * 4],
                ],
            );
            let got_dx_inv = read_bf16s(&res_bwd_inv.buffers[4]);
            let got_dw_part = read_f32s(&res_bwd_inv.buffers[5]);
            for r in 0..rows {
                let mut sum_sq = 0.0f64;
                for c in 0..cols {
                    let xv = x[r * cols + c] as f64;
                    sum_sq += xv * xv;
                }
                let msq = sum_sq / (cols as f64) + (eps as f64);
                let inv = 1.0 / msq.sqrt();
                assert!((fwd_inv[r] as f64 - inv).abs() <= 1e-4 * inv);
                let mut dot = 0.0f64;
                for c in 0..cols {
                    dot += (dy[r * cols + c] as f64) * (w[c] as f64) * (x[r * cols + c] as f64) * inv;
                }
                let corr = -0.5 * dot / (msq * (cols as f64));
                for c in 0..cols {
                    let exp_dx = (dy[r * cols + c] as f64) * (w[c] as f64) * inv
                        + 2.0 * (x[r * cols + c] as f64) * corr;
                    let tol = if inverse_rounded { 3e-2 } else { 1.5e-2 };
                    assert!(
                        (got_dx_inv[r * cols + c] as f64 - exp_dx).abs() <= tol * exp_dx.abs().max(1.0),
                        "stat_is_inv dx[{r},{c}] (acc={accurate},ir={inverse_rounded}): got {} exp {exp_dx}",
                        got_dx_inv[r * cols + c]
                    );
                    let exp_dw = (dy[r * cols + c] as f64) * (x[r * cols + c] as f64) * inv;
                    assert!(
                        (got_dw_part[r * cols + c] as f64 - exp_dw).abs() <= 2e-2 * exp_dw.abs().max(1.0),
                        "stat_is_inv dw[{r},{c}] (acc={accurate},ir={inverse_rounded}): got {} exp {exp_dw}",
                        got_dw_part[r * cols + c]
                    );
                }
            }
        }
        // Reject invalid stat_is_inv combinations cleanly.
        assert!(emit_row_norm_fwd_ptx_with_operands(full_spec, inv_ops, facts).is_err());
        assert!(emit_row_norm_bwd_ptx_with_operands(
            RowNormSpec { kind: RowNormKind::LayerNorm, ..full_spec },
            inv_ops,
            facts,
        )
        .is_err());
        assert!(emit_row_norm_bwd_ptx_with_operands(base, inv_ops, facts).is_err());

        // 6. StatsOnly forward with `emit_msq=true` stores BOTH `inv_rms` (`p_stat0`) and exact
        //    `mean(x^2) + eps` (`p_stat1`) so escaped residuals stay bit-identical and tuple arity
        //    is preserved when `y` is absorbed into consumers.
        let msq_ops = RowNormOperands { emit_msq: true, ..Default::default() };
        let fwd_msq = emit_row_norm_fwd_ptx_with_operands(base, msq_ops, facts).unwrap();
        let res_msq = run_ptx_grid(
            &fwd_msq.ptx_text,
            [rows as u32, 1],
            fwd_msq.threads_per_block,
            fwd_msq.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_stat0", ParamVal::Buf(1)),
                ("p_stat1", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::U32(eps.to_bits())),
            ],
            vec![bf16_bytes(&x), vec![0u8; rows * 4], vec![0u8; rows * 4]],
        );
        let got_inv2 = read_f32s(&res_msq.buffers[1]);
        let got_msq = read_f32s(&res_msq.buffers[2]);
        for r in 0..rows {
            let mut sum_sq = 0.0f64;
            for c in 0..cols {
                let xv = x[r * cols + c] as f64;
                sum_sq += xv * xv;
            }
            let exp_msq = sum_sq / (cols as f64) + (eps as f64);
            let exp_inv = 1.0 / exp_msq.sqrt();
            assert!(
                (got_inv2[r] as f64 - exp_inv).abs() <= 1e-4 * exp_inv.max(1.0),
                "emit_msq inv[{r}]: got {} exp {exp_inv}",
                got_inv2[r]
            );
            assert!(
                (got_msq[r] as f64 - exp_msq).abs() <= 1e-4 * exp_msq.max(1.0),
                "emit_msq msq[{r}]: got {} exp {exp_msq}",
                got_msq[r]
            );
        }
        // Exact producer `msq` parity witness: aligned BF16 width 64 (`row_bytes <= 512`,
        // `warp_per_row`), `accurate=true`, `x[0]=1`, `x[2]=x[3]=2^-12`, rest zero, `eps=1e-6`.
        // `Plain` and `StatsOnly(emit_msq=true)` must share the warp reduction order and emit
        // bit-identical `msq` (a serial 8-element CTA sum would lose `2^-23` and differ by `2^-29`).
        let mut cancel_row = vec![0.0f32; cols];
        cancel_row[0] = 1.0;
        cancel_row[2] = f32::from_bits(0x3980_0000); // 2^-12 (exact in BF16)
        cancel_row[3] = f32::from_bits(0x3980_0000);
        let plain_w64_spec = RowNormSpec {
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            accurate: true,
            threads_per_block: 128,
            ..base
        };
        let stats_w64_spec = RowNormSpec {
            epilogue: RowNormEpilogue::StatsOnly,
            has_weight: false,
            accurate: true,
            threads_per_block: 128,
            ..base
        };
        let plain_w64 = emit_row_norm_fwd_ptx_with_operands(
            plain_w64_spec,
            RowNormOperands::default(),
            facts,
        )
        .unwrap();
        let stats_w64 = emit_row_norm_fwd_ptx_with_operands(stats_w64_spec, msq_ops, facts).unwrap();
        assert_eq!(plain_w64.smem_bytes, 0);
        assert_eq!(stats_w64.smem_bytes, 0);
        let plain_w64_res = run_ptx_grid(
            &plain_w64.ptx_text,
            [1, 1],
            plain_w64.threads_per_block,
            plain_w64.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_y", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::U32(eps.to_bits())),
            ],
            vec![bf16_bytes(&cancel_row), vec![0u8; cols * 2], vec![0u8; 4], bf16_bytes(&w)],
        );
        let stats_w64_res = run_ptx_grid(
            &stats_w64.ptx_text,
            [1, 1],
            stats_w64.threads_per_block,
            stats_w64.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_stat0", ParamVal::Buf(1)),
                ("p_stat1", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::U32(eps.to_bits())),
            ],
            vec![bf16_bytes(&cancel_row), vec![0u8; 4], vec![0u8; 4]],
        );
        let plain_cancel_msq = read_f32s(&plain_w64_res.buffers[2])[0];
        let stats_cancel_msq = read_f32s(&stats_w64_res.buffers[2])[0];
        assert_eq!(
            stats_cancel_msq.to_bits(),
            plain_cancel_msq.to_bits(),
            "StatsOnly(emit_msq=true) must match Plain msq bit-for-bit on width-64 cancellation: got {stats_cancel_msq:#?} ({:#010x}) vs plain {plain_cancel_msq:#?} ({:#010x})",
            stats_cancel_msq.to_bits(),
            plain_cancel_msq.to_bits(),
        );
        assert!(emit_row_norm_fwd_ptx_with_operands(full_spec, msq_ops, facts).is_err());
        assert!(emit_row_norm_bwd_ptx_with_operands(base, msq_ops, facts).is_err());

        // 7. Forward and backward `gated_read` with `streams_prologue` fed by the actual
        //    `StatsOnly(emit_msq=true)` producer (`rsqrt(msq)`) must round the prologue output to
        //    its declared BF16 dtype before multiplying by `logistic(up)`, matching materialized
        //    `row_norm_fwd(Plain)` -> `gated_read` bit-for-bit at a BF16 rounding boundary
        //    (`x = [1, 1, 3, 5]`, unit weight, `msq = 9`, `up = 0` -> `0.1669921875`, not
        //    unrounded `0.16666667`) across both contiguous (`run_cols=0`) and interleaved
        //    (`run_cols=2`) read layouts.
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};
        let gr_rows = 1usize;
        let gr_ways = 4usize;
        let gr_cols = 4usize;
        let gr_wcols = gr_ways * gr_cols;
        let mut hb = Builder::new(1);
        let lane0 = hb.lane(0).unwrap();
        let msq_side = hb
            .side(
                HookDtype::F32,
                Index { group: false, row: Axis::EACH, col: Axis::Block(gr_cols as u16) },
            )
            .unwrap();
        let inv_val = hb.unary(Unary::Rsqrt, msq_side).unwrap();
        let sc_side = hb
            .side(
                HookDtype::Bf16,
                Index { group: false, row: Axis::Broadcast, col: Axis::EACH },
            )
            .unwrap();
        let one = hb.constant(1.0).unwrap();
        let sc_add = hb.binary(Binary::Add, sc_side, one).unwrap();
        let sc_p1 = hb.round(HookDtype::Bf16, sc_add).unwrap();
        let x_inv = hb.binary(Binary::Mul, lane0, inv_val).unwrap();
        let normed = hb.binary(Binary::Mul, x_inv, sc_p1).unwrap();
        hb.output(normed, HookDtype::Bf16).unwrap();
        let gr_prog = hb.finish().unwrap();

        let gr_x: Vec<f32> = (0..gr_ways).flat_map(|_| [1.0f32, 1.0, 3.0, 5.0]).collect();
        let gr_sc = vec![0.0f32; gr_wcols];
        let mat_norm_spec = RowNormSpec {
            weight_offset: true,
            weight_period: gr_ways as u32,
            accurate: true,
            threads_per_block: 64,
            row_width_hint: gr_cols as u32,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
        };
        let mat_norm = emit_row_norm_fwd_ptx_with_operands(
            mat_norm_spec,
            RowNormOperands::default(),
            facts,
        )
        .unwrap();
        let mat_norm_res = run_ptx_grid(
            &mat_norm.ptx_text,
            [gr_ways as u32, 1],
            mat_norm.threads_per_block,
            mat_norm.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_y", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(gr_ways as u32)),
                ("p_cols", ParamVal::U32(gr_cols as u32)),
                ("p_eps", ParamVal::U32(0.0f32.to_bits())),
            ],
            vec![
                bf16_bytes(&gr_x),
                vec![0u8; gr_wcols * 2],
                vec![0u8; gr_ways * 4],
                bf16_bytes(&gr_sc),
            ],
        );
        let mat_y_bytes = mat_norm_res.buffers[1].clone();
        let split_norm_spec = RowNormSpec {
            epilogue: RowNormEpilogue::StatsOnly,
            has_weight: false,
            weight_offset: false,
            weight_period: 1,
            ..mat_norm_spec
        };
        let split_norm = emit_row_norm_fwd_ptx_with_operands(split_norm_spec, msq_ops, facts).unwrap();
        let split_norm_res = run_ptx_grid(
            &split_norm.ptx_text,
            [gr_ways as u32, 1],
            split_norm.threads_per_block,
            split_norm.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_stat0", ParamVal::Buf(1)),
                ("p_stat1", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(gr_ways as u32)),
                ("p_cols", ParamVal::U32(gr_cols as u32)),
                ("p_eps", ParamVal::U32(0.0f32.to_bits())),
            ],
            vec![bf16_bytes(&gr_x), vec![0u8; gr_ways * 4], vec![0u8; gr_ways * 4]],
        );
        assert_eq!(
            split_norm_res.buffers[2], mat_norm_res.buffers[2],
            "StatsOnly(emit_msq=true) producer msq must match Plain row_norm_fwd bit-for-bit"
        );
        let gr_inv_bytes = split_norm_res.buffers[2].clone();

        for &(run_cols, up_dt, out_dt) in &[
            (0u32, ReductionIoDType::F32, ReductionIoDType::F32),
            (2u32, ReductionIoDType::F32, ReductionIoDType::F32),
            (0u32, ReductionIoDType::Bf16, ReductionIoDType::Bf16),
        ] {
            let gr_spec = GatedReadSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                up_dtype: up_dt,
                out_dtype: out_dt,
                ways: gr_ways as u32,
                run_cols,
                backward: false,
                has_other: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 64,
                row_width_hint: gr_cols as u32,
            };
            let plain_gr = emit_gated_read_ptx_with_facts(
                gr_spec,
                GatedReadHooks::default(),
                facts,
            )
            .unwrap();
            let fused_gr = emit_gated_read_ptx_with_facts(
                gr_spec,
                GatedReadHooks { streams_prologue: Some(&gr_prog), cotangent: None },
                facts,
            )
            .unwrap();
            let up_bytes = if matches!(up_dt, ReductionIoDType::F32) {
                vec![0u8; gr_rows * gr_wcols * 4]
            } else {
                bf16_bytes(&vec![0.0f32; gr_rows * gr_wcols])
            };
            let out_bytes = gr_rows * gr_cols * (out_dt.element_bytes() as usize);
            let plain_res = run_ptx_grid(
                &plain_gr.ptx_text,
                [gr_rows as u32, 1],
                plain_gr.threads_per_block,
                plain_gr.smem_bytes,
                &[
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", ParamVal::Buf(1)),
                    ("p_out", ParamVal::Buf(2)),
                    ("p_rows", ParamVal::U32(gr_rows as u32)),
                    ("p_cols", ParamVal::U32(gr_cols as u32)),
                ],
                vec![up_bytes.clone(), mat_y_bytes.clone(), vec![0u8; out_bytes]],
            );
            let fused_res = run_ptx_grid(
                &fused_gr.ptx_text,
                [gr_rows as u32, 1],
                fused_gr.threads_per_block,
                fused_gr.smem_bytes,
                &[
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", ParamVal::Buf(1)),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_hook_a1", ParamVal::Buf(3)),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_rows", ParamVal::U32(gr_rows as u32)),
                    ("p_cols", ParamVal::U32(gr_cols as u32)),
                ],
                vec![
                    up_bytes,
                    bf16_bytes(&gr_x),
                    gr_inv_bytes.clone(),
                    bf16_bytes(&gr_sc),
                    vec![0u8; out_bytes],
                ],
            );
            assert_eq!(
                fused_res.buffers[4], plain_res.buffers[2],
                "gated_read streams_prologue must match materialized row_norm_fwd->gated_read bit-for-bit (run_cols={run_cols}, up={up_dt:?}, out={out_dt:?})"
            );
            // Backward `gated_read` with `streams_prologue` + `has_other` must match materialized
            // `row_norm_fwd -> gated_read(backward=true)` bit-for-bit for both `d_up` and `d_streams`.
            let bwd_spec = GatedReadSpec { backward: true, has_other: true, ..gr_spec };
            let plain_bwd = emit_gated_read_ptx_with_facts(bwd_spec, GatedReadHooks::default(), facts).unwrap();
            let fused_bwd = emit_gated_read_ptx_with_facts(
                bwd_spec,
                GatedReadHooks { streams_prologue: Some(&gr_prog), cotangent: None },
                facts,
            )
            .unwrap();
            let dr_f32: Vec<f32> = (0..gr_rows * gr_cols)
                .map(|i| ((i as f32) * 0.21 - 0.5).sin() * 0.75)
                .collect();
            let dr_bytes = if matches!(out_dt, ReductionIoDType::F32) {
                f32_bytes(&dr_f32)
            } else {
                bf16_bytes(&dr_f32)
            };
            let oth_bytes = bf16_bytes(
                &(0..gr_rows * gr_wcols)
                    .map(|i| ((i as f32) * 0.13 + 0.2).cos() * 0.5)
                    .collect::<Vec<_>>(),
            );
            let up_bwd_f32: Vec<f32> = (0..gr_rows * gr_wcols)
                .map(|i| ((i as f32) * 0.17 - 0.3).sin() * 1.1)
                .collect();
            let up_bwd_bytes = if matches!(up_dt, ReductionIoDType::F32) {
                f32_bytes(&up_bwd_f32)
            } else {
                bf16_bytes(&up_bwd_f32)
            };
            let plain_bwd_res = run_ptx_grid(
                &plain_bwd.ptx_text,
                [gr_rows as u32, 1],
                plain_bwd.threads_per_block,
                plain_bwd.smem_bytes,
                &[
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", ParamVal::Buf(1)),
                    ("p_dread", ParamVal::Buf(2)),
                    ("p_other", ParamVal::Buf(3)),
                    ("p_dup", ParamVal::Buf(4)),
                    ("p_dstreams", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(gr_rows as u32)),
                    ("p_cols", ParamVal::U32(gr_cols as u32)),
                ],
                vec![
                    up_bwd_bytes.clone(),
                    mat_y_bytes.clone(),
                    dr_bytes.clone(),
                    oth_bytes.clone(),
                    vec![0xFFu8; up_bwd_bytes.len()],
                    vec![0xFFu8; mat_y_bytes.len()],
                ],
            );
            let fused_bwd_res = run_ptx_grid(
                &fused_bwd.ptx_text,
                [gr_rows as u32, 1],
                fused_bwd.threads_per_block,
                fused_bwd.smem_bytes,
                &[
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", ParamVal::Buf(1)),
                    ("p_dread", ParamVal::Buf(2)),
                    ("p_other", ParamVal::Buf(3)),
                    ("p_hook_a0", ParamVal::Buf(4)),
                    ("p_hook_a1", ParamVal::Buf(5)),
                    ("p_dup", ParamVal::Buf(6)),
                    ("p_dstreams", ParamVal::Buf(7)),
                    ("p_rows", ParamVal::U32(gr_rows as u32)),
                    ("p_cols", ParamVal::U32(gr_cols as u32)),
                ],
                vec![
                    up_bwd_bytes,
                    bf16_bytes(&gr_x),
                    dr_bytes,
                    oth_bytes,
                    gr_inv_bytes.clone(),
                    bf16_bytes(&gr_sc),
                    vec![0xFFu8; gr_rows * gr_wcols * (up_dt.element_bytes() as usize)],
                    vec![0xFFu8; mat_y_bytes.len()],
                ],
            );
            assert_eq!(
                fused_bwd_res.buffers[6], plain_bwd_res.buffers[4],
                "gated_read bwd streams_prologue d_up must match bit-for-bit (run_cols={run_cols}, up={up_dt:?}, out={out_dt:?})"
            );
            assert_eq!(
                fused_bwd_res.buffers[7], plain_bwd_res.buffers[5],
                "gated_read bwd streams_prologue d_streams must match bit-for-bit (run_cols={run_cols}, up={up_dt:?}, out={out_dt:?})"
            );
            if matches!(out_dt, ReductionIoDType::F32) {
                let got_f32 = read_f32s(&fused_res.buffers[4]);
                assert_eq!(
                    got_f32[0],
                    171.0_f32 / 1024.0,
                    "expected BF16-rounded 1/3 * 0.5 = 171/1024 = 0.1669921875 (not unrounded 1/6), got {}",
                    got_f32[0]
                );
            }
        }
    }

    #[test]
    fn router_warpgroup_topk_matches_f64_reference_across_cached_uncached_and_large_k() {
        let cases: &[(usize, u32, bool, bool, u32)] = &[
            // (experts, top_k, renormalize, accurate, threads_per_block)
            (256, 8, true, false, 128),  // B200 MoE training shape (cached + ping-pong + Warp-0)
            (192, 6, false, true, 128),  // non-stride-multiple E, non-pow2 top_k, unrenormalized
            (1536, 8, true, false, 128), // uncached global fallback (E > 8 * stride)
            (64, 40, true, false, 128),  // top_k > 32 Thread-0 SMEM fallback
            (256, 8, true, false, 512),  // warps = 16 single-bank fallback
        ];
        for &(experts, top_k, renormalize, accurate, threads) in cases {
            let kern = emit_router_ptx(RouterSpec {
                target_sm: TargetSm::Sm100a,
                top_k,
                renormalize,
                emit_counts: false,
                accurate,
                uses_pdl: false,
                threads_per_block: threads,
            })
            .unwrap();
            let mut logits = Vec::with_capacity(experts);
            for e in 0..experts {
                // Include deliberate ties (e.g. e == 17 and e == 145) and wide spread.
                let v = if e == 17 || e == 145 {
                    3.25f32
                } else {
                    (((e * 37 + 11) % 97) as f32 - 48.0) * 0.0625
                };
                logits.push(v);
            }
            let res = run_ptx_grid(
                &kern.ptx_text,
                [1, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_weights", ParamVal::Buf(1)),
                    ("p_indices", ParamVal::Buf(2)),
                    ("p_scores", ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_experts", ParamVal::U32(experts as u32)),
                ],
                vec![
                    f32_bytes(&logits),
                    vec![0u8; (top_k as usize) * 4],
                    vec![0u8; (top_k as usize) * 4],
                    vec![0u8; experts * 4],
                ],
            );
            let got_w = read_f32s(&res.buffers[1]);
            let got_idx = read_u32s(&res.buffers[2]);
            let got_sc = read_f32s(&res.buffers[3]);

            // Float64 reference softmax + deterministic lowest-index top-k + optional renorm.
            let max_l = logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
            let exps: Vec<f64> = logits.iter().map(|&v| ((v as f64) - max_l).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let ref_sc: Vec<f64> = exps.iter().map(|&v| v / sum_e).collect();
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| {
                // Sort by quantized f32 score order (matching PTX), lowest index on ties.
                let sa = (ref_sc[a] as f32).to_bits();
                let sb = (ref_sc[b] as f32).to_bits();
                sb.cmp(&sa).then_with(|| a.cmp(&b))
            });
            let exp_idx: Vec<u32> = order.iter().take(top_k as usize).map(|&i| i as u32).collect();
            let exp_w: Vec<f64> = if renormalize {
                let cmax = exp_idx
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, &i| a.max(logits[i as usize] as f64));
                let cexps: Vec<f64> = exp_idx
                    .iter()
                    .map(|&i| ((logits[i as usize] as f64) - cmax).exp())
                    .collect();
                let csum: f64 = cexps.iter().sum();
                cexps.iter().map(|&v| v / csum).collect()
            } else {
                exp_idx.iter().map(|&i| ref_sc[i as usize]).collect()
            };

            assert_eq!(
                got_idx, exp_idx,
                "router top-k indices mismatch (E={experts}, K={top_k}, rn={renormalize}, t={threads})"
            );
            for (j, (&gw, &ew)) in got_w.iter().zip(exp_w.iter()).enumerate() {
                assert!(
                    (gw as f64 - ew).abs() <= 2e-4,
                    "router weight[{j}] mismatch (E={experts}, K={top_k}, rn={renormalize}, t={threads}): got {gw} exp {ew}"
                );
            }
            for (e, (&gs, &es)) in got_sc.iter().zip(ref_sc.iter()).enumerate() {
                assert!(
                    (gs as f64 - es).abs() <= 2e-4,
                    "router score[{e}] mismatch (E={experts}, K={top_k}, rn={renormalize}, t={threads}): got {gs} exp {es}"
                );
            }
        }
    }

    #[test]
    fn router_sigmoid_sqrtsoftplus_bias_and_grouped_topk_emulator_oracle() {
        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let cases: &[(&str, usize, u32, bool, bool, bool, RouterOptions)] = &[
            // DeepSeek-V3 / Kimi-K2 cached: sigmoid + selection bias + 8 groups top2 -> 4 groups + linear renorm
            (
                "deepseek_v3_cached",
                256,
                8,
                true,
                true,
                false,
                RouterOptions {
                    score_function: RouterScore::Sigmoid,
                    has_bias: true,
                    bias_in_weights: false,
                    expert_groups: 8,
                    groups_per_token: 4,
                    group_score: RouterGroupScore::Top2,
                    excluded_group_score_bits: None,
                    weight_sum_epsilon_bits: 1e-20f32.to_bits(),
                    weight_sum_min_bits: 0.0f32.to_bits(),
                    atomic_counts: false,
                },
            ),
            // DeepSeek-V3 uncached (E > 8 * stride): tests global fallback with bias + groups + linear renorm
            (
                "deepseek_v3_uncached",
                1536,
                8,
                true,
                false,
                false,
                RouterOptions {
                    score_function: RouterScore::Sigmoid,
                    has_bias: true,
                    bias_in_weights: false,
                    expert_groups: 8,
                    groups_per_token: 4,
                    group_score: RouterGroupScore::Top2,
                    excluded_group_score_bits: Some(0.0f32.to_bits()),
                    weight_sum_epsilon_bits: 1e-20f32.to_bits(),
                    weight_sum_min_bits: 0.0f32.to_bits(),
                    atomic_counts: false,
                },
            ),
            // DeepSeek-V4.1 sqrt(softplus) + bias_in_weights + max group score + weight_sum_min + top_k > 32
            (
                "deepseek_v4_sqrtsoftplus_k40",
                64,
                40,
                true,
                true,
                true,
                RouterOptions {
                    score_function: RouterScore::SqrtSoftplus,
                    has_bias: true,
                    bias_in_weights: true,
                    expert_groups: 4,
                    groups_per_token: 3,
                    group_score: RouterGroupScore::Max,
                    excluded_group_score_bits: None,
                    weight_sum_epsilon_bits: 1e-6f32.to_bits(),
                    weight_sum_min_bits: 0.25f32.to_bits(),
                    atomic_counts: false,
                },
            ),
            // Softmax + bias (not in weights) + unrenormalized
            (
                "softmax_bias_unnorm",
                128,
                6,
                false,
                false,
                true,
                RouterOptions {
                    score_function: RouterScore::Softmax,
                    has_bias: true,
                    bias_in_weights: false,
                    expert_groups: 4,
                    groups_per_token: 2,
                    group_score: RouterGroupScore::Top2,
                    excluded_group_score_bits: None,
                    weight_sum_epsilon_bits: 0.0f32.to_bits(),
                    weight_sum_min_bits: 0.0f32.to_bits(),
                    atomic_counts: false,
                },
            ),
        ];

        let order_key_f64 = |v: f64| -> u64 {
            let n = v + 0.0f64;
            if n.is_nan() {
                return u64::MAX;
            }
            let b = n.to_bits();
            if b >= 0x8000_0000_0000_0000 { b ^ u64::MAX } else { b ^ 0x8000_0000_0000_0000 }
        };

        for &(label, experts, top_k, renormalize, emit_counts, accurate, opts) in cases {
            let spec = RouterSpec {
                target_sm: sm,
                top_k,
                renormalize,
                emit_counts,
                accurate,
                uses_pdl: false,
                threads_per_block: 128,
            };
            let kern = emit_router_ptx_with_options(spec, opts, facts).unwrap();
            let logits: Vec<f32> = (0..experts)
                .map(|e| {
                    if e == 3 && matches!(opts.score_function, RouterScore::SqrtSoftplus) {
                        -25.0f32 // exercises exp(x/2) tail branch below ln(eps)
                    } else {
                        (((e * 41 + 7) % 101) as f32 - 50.0) * 0.09
                    }
                })
                .collect();
            let bias: Vec<f32> = (0..experts)
                .map(|e| (((e * 17 + 3) % 31) as f32 - 15.0) * 0.03)
                .collect();

            let mut params: Vec<(&str, ParamVal)> = vec![("p_logits", ParamVal::Buf(0))];
            let mut bufs: Vec<Vec<u8>> = vec![f32_bytes(&logits)];
            if opts.has_bias {
                params.push(("p_bias", ParamVal::Buf(bufs.len())));
                bufs.push(f32_bytes(&bias));
            }
            let w_buf = bufs.len();
            params.push(("p_weights", ParamVal::Buf(w_buf)));
            bufs.push(vec![0u8; (top_k as usize) * 4]);
            let i_buf = bufs.len();
            params.push(("p_indices", ParamVal::Buf(i_buf)));
            bufs.push(vec![0u8; (top_k as usize) * 4]);
            let s_buf = bufs.len();
            params.push(("p_scores", ParamVal::Buf(s_buf)));
            bufs.push(vec![0u8; experts * 4]);
            let c_buf = if emit_counts {
                let idx = bufs.len();
                params.push(("p_counts", ParamVal::Buf(idx)));
                bufs.push(vec![0u8; experts * 4]);
                Some(idx)
            } else {
                None
            };
            params.push(("p_rows", ParamVal::U32(1)));
            params.push(("p_experts", ParamVal::U32(experts as u32)));

            let res = run_ptx_grid(
                &kern.ptx_text,
                [1, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &params,
                bufs,
            );
            let got_w = read_f32s(&res.buffers[w_buf]);
            let got_idx = read_u32s(&res.buffers[i_buf]);
            let got_sc = read_f32s(&res.buffers[s_buf]);

            // Float64 reference oracle matching Dew's `moe.Router`.
            let ref_sc: Vec<f64> = match opts.score_function {
                RouterScore::Softmax => {
                    let m = logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
                    let ex: Vec<f64> = logits.iter().map(|&v| ((v as f64) - m).exp()).collect();
                    let s: f64 = ex.iter().sum();
                    ex.into_iter().map(|v| v / s).collect()
                }
                RouterScore::Sigmoid => logits.iter().map(|&v| 1.0 / (1.0 + (-(v as f64)).exp())).collect(),
                RouterScore::SqrtSoftplus => {
                    let tail = (f32::EPSILON as f64).ln();
                    logits
                        .iter()
                        .map(|&v| {
                            let x = v as f64;
                            if x < tail {
                                (x * 0.5).exp()
                            } else {
                                (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt()
                            }
                        })
                        .collect()
                }
            };
            for (e, (&gs, &es)) in got_sc.iter().zip(ref_sc.iter()).enumerate() {
                assert!(
                    (gs as f64 - es).abs() <= 2e-4,
                    "{label} score[{e}] mismatch: got {gs} exp {es}"
                );
            }
            // Independent FP64 selection oracle (never derived from candidate `got_sc`).
            let mut sel: Vec<f64> = (0..experts)
                .map(|e| if opts.has_bias { ref_sc[e] + f64::from(bias[e]) } else { ref_sc[e] })
                .collect();
            if opts.expert_groups > 1 {
                let g_cnt = opts.expert_groups as usize;
                let per_g = experts / g_cnt;
                let mut gscores = Vec::with_capacity(g_cnt);
                for g in 0..g_cnt {
                    let mut vals: Vec<f64> = sel[g * per_g..(g + 1) * per_g].to_vec();
                    vals.sort_by_key(|&a| std::cmp::Reverse(order_key_f64(a)));
                    let gs = match opts.group_score {
                        RouterGroupScore::Max => vals[0],
                        RouterGroupScore::Top2 => vals[0] + vals[1],
                    };
                    gscores.push((order_key_f64(gs), g));
                }
                gscores.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut kept = vec![false; g_cnt];
                for &(_, g) in gscores.iter().take(opts.groups_per_token as usize) {
                    kept[g] = true;
                }
                let fill = opts
                    .excluded_group_score_bits
                    .map(|b| f64::from(f32::from_bits(b)))
                    .unwrap_or(f64::NEG_INFINITY);
                for (e, s) in sel.iter_mut().enumerate() {
                    if !kept[e / per_g] {
                        *s = fill;
                    }
                }
            }
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| {
                order_key_f64(sel[b]).cmp(&order_key_f64(sel[a])).then_with(|| a.cmp(&b))
            });
            let exp_idx: Vec<u32> = order.iter().take(top_k as usize).map(|&i| i as u32).collect();
            assert_eq!(got_idx, exp_idx, "{label} indices mismatch");

            let gating: Vec<f64> = (0..experts)
                .map(|e| if opts.bias_in_weights { ref_sc[e] + bias[e] as f64 } else { ref_sc[e] })
                .collect();
            let chosen_g: Vec<f64> = exp_idx.iter().map(|&i| gating[i as usize]).collect();
            let exp_w: Vec<f64> = if renormalize {
                let weps = f32::from_bits(opts.weight_sum_epsilon_bits) as f64;
                let wmin = f32::from_bits(opts.weight_sum_min_bits) as f64;
                let mut total = chosen_g.iter().sum::<f64>() + weps;
                if wmin > 0.0 {
                    total = total.max(wmin);
                }
                chosen_g.iter().map(|&v| v / total).collect()
            } else {
                chosen_g
            };
            for (j, (&gw, &ew)) in got_w.iter().zip(exp_w.iter()).enumerate() {
                assert!(
                    (gw as f64 - ew).abs() <= 2e-4,
                    "{label} weight[{j}] mismatch: got {gw} exp {ew}"
                );
            }
            if let Some(cb) = c_buf {
                let got_c = read_u32s(&res.buffers[cb]);
                let mut exp_c = vec![0u32; experts];
                for &i in &exp_idx {
                    exp_c[i as usize] += 1;
                }
                assert_eq!(got_c, exp_c, "{label} counts mismatch");
            }
        }

        // Multi-token (`rows = 4`) 1-warp-per-token register-only butterfly grouped router
        // (`E=256, G=8, P=32, groups_per_token=4, top_k=8`, sigmoid + visible eps + atomic
        // `emit_counts`) plus softmax Max grouped variant (comparing against selected logits),
        // matching float64 reference across all tokens and summing atomic counts across CTAs.
        for &(mlabel, score_fn, gscore, eps_val) in &[
            ("warp_deepseek_256_sig_top2_multi", RouterScore::Sigmoid, RouterGroupScore::Top2, 0.05f32),
            ("warp_grouped_256_sm_max_multi", RouterScore::Softmax, RouterGroupScore::Max, 0.0f32),
        ] {
            let t_rows = 4usize;
            let experts = 256usize;
            let top_k = 8u32;
            let opts = RouterOptions {
                score_function: score_fn,
                has_bias: true,
                bias_in_weights: false,
                expert_groups: 8,
                groups_per_token: 4,
                group_score: gscore,
                excluded_group_score_bits: Some(0.0f32.to_bits()),
                weight_sum_epsilon_bits: eps_val.to_bits(),
                weight_sum_min_bits: 0.0f32.to_bits(),
                atomic_counts: true,
            };
            let spec = RouterSpec {
                target_sm: sm,
                top_k,
                renormalize: true,
                emit_counts: true,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 32,
            };
            let kern = emit_router_ptx_with_options(spec, opts, facts).unwrap();
            assert_eq!(kern.formal_abi.zeroed_ret_indices, vec![3]);
            let logits: Vec<f32> = (0..t_rows * experts)
                .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.07)
                .collect();
            let bias: Vec<f32> = (0..experts)
                .map(|e| (((e * 13 + 5) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let res = run_ptx_grid(
                &kern.ptx_text,
                [t_rows as u32, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_bias", ParamVal::Buf(1)),
                    ("p_weights", ParamVal::Buf(2)),
                    ("p_indices", ParamVal::Buf(3)),
                    ("p_scores", ParamVal::Buf(4)),
                    ("p_counts", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(t_rows as u32)),
                    ("p_experts", ParamVal::U32(experts as u32)),
                ],
                vec![
                    f32_bytes(&logits),
                    f32_bytes(&bias),
                    vec![0u8; t_rows * (top_k as usize) * 4],
                    vec![0u8; t_rows * (top_k as usize) * 4],
                    vec![0u8; t_rows * experts * 4],
                    vec![0u8; experts * 4],
                ],
            );
            let got_w = read_f32s(&res.buffers[2]);
            let got_idx = read_u32s(&res.buffers[3]);
            let got_sc = read_f32s(&res.buffers[4]);
            let got_cnt = read_u32s(&res.buffers[5]);
            let mut exp_cnt = vec![0u32; experts];
            for r in 0..t_rows {
                let row_log = &logits[r * experts..(r + 1) * experts];
                let row_sc = &got_sc[r * experts..(r + 1) * experts];
                let ref_sc: Vec<f64> = match score_fn {
                    RouterScore::Softmax => {
                        let m = row_log.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
                        let ex: Vec<f64> = row_log.iter().map(|&v| ((v as f64) - m).exp()).collect();
                        let s: f64 = ex.iter().sum();
                        ex.into_iter().map(|v| v / s).collect()
                    }
                    _ => row_log.iter().map(|&v| 1.0 / (1.0 + (-(v as f64)).exp())).collect(),
                };
                for (e, (&gs, &es)) in row_sc.iter().zip(ref_sc.iter()).enumerate() {
                    assert!((gs as f64 - es).abs() <= 2e-4, "{mlabel}[{r},{e}]: {gs} vs {es}");
                }
                // Independent FP64 grouped selection oracle (never derived from candidate `row_sc`).
                let mut sel: Vec<f64> = (0..experts).map(|e| ref_sc[e] + f64::from(bias[e])).collect();
                let mut gscores = Vec::with_capacity(8);
                for g in 0..8 {
                    let mut vals: Vec<f64> = sel[g * 32..(g + 1) * 32].to_vec();
                    vals.sort_by_key(|&a| std::cmp::Reverse(order_key_f64(a)));
                    let gs = match gscore {
                        RouterGroupScore::Max => vals[0],
                        RouterGroupScore::Top2 => vals[0] + vals[1],
                    };
                    gscores.push((order_key_f64(gs), g));
                }
                gscores.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut kept = [false; 8];
                for &(_, g) in gscores.iter().take(4) {
                    kept[g] = true;
                }
                for (e, s) in sel.iter_mut().enumerate() {
                    if !kept[e / 32] {
                        *s = 0.0;
                    }
                }
                let mut order: Vec<usize> = (0..experts).collect();
                order.sort_by(|&a, &b| {
                    order_key_f64(sel[b]).cmp(&order_key_f64(sel[a])).then_with(|| a.cmp(&b))
                });
                let exp_idx: Vec<u32> = order.iter().take(top_k as usize).map(|&i| i as u32).collect();
                assert_eq!(&got_idx[r * 8..(r + 1) * 8], &exp_idx[..], "{mlabel} row {r} idx");
                for &i in &exp_idx {
                    exp_cnt[i as usize] += 1;
                }
                let exp_w: Vec<f64> = match score_fn {
                    RouterScore::Softmax => {
                        let chosen_l: Vec<f64> = exp_idx.iter().map(|&i| f64::from(row_log[i as usize])).collect();
                        let m = chosen_l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let ex: Vec<f64> = chosen_l.iter().map(|&v| (v - m).exp()).collect();
                        let s: f64 = ex.iter().sum();
                        ex.into_iter().map(|v| v / s).collect()
                    }
                    _ => {
                        let chosen: Vec<f64> = exp_idx.iter().map(|&i| ref_sc[i as usize]).collect();
                        let total = chosen.iter().sum::<f64>() + f64::from(eps_val);
                        chosen.into_iter().map(|c| c / total).collect()
                    }
                };
                for (j, (&gw, &ew)) in got_w[r * 8..(r + 1) * 8].iter().zip(exp_w.iter()).enumerate() {
                    assert!((gw as f64 - ew).abs() <= 2e-4, "{mlabel} row {r} w[{j}]: {gw} vs {ew}");
                }
            }
            assert_eq!(got_cnt, exp_cnt, "{mlabel} multi-token atomic counts mismatch");
        }

        // Row 20611: negative-tail `sqrtsoftplus` logits `[0, -15, -14.75, -16]` with
        // `top_k=2` MUST preserve ordering without `1 + exp(x)` cancellation and select `[0, 2]`
        // (never tying 1 and 2 to pick `[0, 1]`) in both default and `accurate` modes.
        for accurate in [false, true] {
            let logits = [0.0f32, -15.0, -14.75, -16.0];
            let opts = RouterOptions {
                score_function: RouterScore::SqrtSoftplus,
                ..RouterOptions::default()
            };
            let spec = RouterSpec {
                target_sm: sm,
                top_k: 2,
                renormalize: true,
                emit_counts: true,
                accurate,
                uses_pdl: false,
                threads_per_block: 32,
            };
            let kern = emit_router_ptx_with_options(spec, opts, facts).unwrap();
            let res = run_ptx_grid(
                &kern.ptx_text,
                [1, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_weights", ParamVal::Buf(1)),
                    ("p_indices", ParamVal::Buf(2)),
                    ("p_scores", ParamVal::Buf(3)),
                    ("p_counts", ParamVal::Buf(4)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_experts", ParamVal::U32(4)),
                ],
                vec![
                    f32_bytes(&logits),
                    vec![0u8; 2 * 4],
                    vec![0u8; 2 * 4],
                    vec![0u8; 4 * 4],
                    vec![0u8; 4 * 4],
                ],
            );
            let got_w = read_f32s(&res.buffers[1]);
            let got_idx = read_u32s(&res.buffers[2]);
            let got_sc = read_f32s(&res.buffers[3]);
            let got_cnt = read_u32s(&res.buffers[4]);
            let ref_sc: Vec<f64> = logits
                .iter()
                .map(|&v| {
                    let x = f64::from(v);
                    (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt()
                })
                .collect();
            for (e, (&gs, &es)) in got_sc.iter().zip(ref_sc.iter()).enumerate() {
                assert!(
                    (f64::from(gs) - es).abs() <= 1e-5,
                    "sqrtsoftplus tail accurate={accurate} score[{e}]: got {gs} exp {es}"
                );
            }
            assert!(
                got_sc[2] > got_sc[1],
                "sqrtsoftplus tail accurate={accurate} must keep -14.75 ({}) > -15.0 ({})",
                got_sc[2],
                got_sc[1]
            );
            assert_eq!(got_idx, vec![0, 2], "sqrtsoftplus tail accurate={accurate} indices");
            assert_eq!(got_cnt, vec![1, 0, 1, 0], "sqrtsoftplus tail accurate={accurate} counts");
            let total = ref_sc[0] + ref_sc[2];
            for (j, &e) in [0usize, 2usize].iter().enumerate() {
                let ew = ref_sc[e] / total;
                assert!(
                    (f64::from(got_w[j]) - ew).abs() <= 1e-5,
                    "sqrtsoftplus tail accurate={accurate} weight[{j}]: got {} exp {ew}",
                    got_w[j]
                );
            }
        }

        // Grouped router ABI MUST reject indivisible E=5, G=2, Top2, k=1 and raw PTX exits cleanly;
        // single-token raw FFI `emit_counts` (`atomic_counts=false`) needs no pre-zeroing.
        {
            let g2_opts = RouterOptions {
                expert_groups: 2,
                groups_per_token: 1,
                group_score: RouterGroupScore::Top2,
                ..RouterOptions::default()
            };
            let g2_spec = RouterSpec {
                target_sm: sm,
                top_k: 1,
                renormalize: false,
                emit_counts: true,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 32,
            };
            let g2_k = emit_router_ptx_with_options(g2_spec, g2_opts, facts).unwrap();
            assert!(g2_k.formal_abi.zeroed_ret_indices.is_empty());
            let bad_div = validate_stage4_launch_against_abi(
                &g2_k.formal_abi,
                &[
                    KernelParamBinding::DeviceArg(0),
                    KernelParamBinding::DeviceRet(0),
                    KernelParamBinding::DeviceRet(1),
                    KernelParamBinding::DeviceRet(2),
                    KernelParamBinding::DeviceRet(3),
                    KernelParamBinding::ScalarU32(1),
                    KernelParamBinding::ScalarU32(5),
                ],
                sm,
                &[buf2(BufferDType::F32, 1, 5)],
                &[
                    buf2(BufferDType::F32, 1, 1),
                    buf2(BufferDType::S32, 1, 1),
                    buf2(BufferDType::F32, 1, 5),
                    buf1(BufferDType::S32, 5),
                ],
                [1, 1, 1],
                g2_k.formal_abi.required_block,
                g2_k.formal_abi.required_cluster,
                g2_k.smem_bytes,
                Some(&[]),
            );
            assert!(bad_div.is_err(), "grouped router ABI must reject E=5 not divisible by G=2");
            let sentinel = vec![0x77u8; 20];
            let res_bad = run_ptx_grid(
                &g2_k.ptx_text,
                [1, 1],
                g2_k.threads_per_block,
                g2_k.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_weights", ParamVal::Buf(1)),
                    ("p_indices", ParamVal::Buf(2)),
                    ("p_scores", ParamVal::Buf(3)),
                    ("p_counts", ParamVal::Buf(4)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_experts", ParamVal::U32(5)),
                ],
                vec![f32_bytes(&[0.1, 0.2, 0.3, 0.4, 0.5]), vec![0u8; 4], vec![0u8; 4], sentinel.clone(), sentinel.clone()],
            );
            assert_eq!(res_bad.buffers[3], sentinel, "indivisible E=5 must exit without touching scores");
            assert_eq!(res_bad.buffers[4], sentinel, "indivisible E=5 must exit without touching counts");

            // Valid 1-token E=4 overwrites dirty `p_counts` without caller pre-zeroing.
            let dirty_cnt = s32_bytes(&[99, 99, 99, 99]);
            let res_ok = run_ptx_grid(
                &g2_k.ptx_text,
                [1, 1],
                g2_k.threads_per_block,
                g2_k.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_weights", ParamVal::Buf(1)),
                    ("p_indices", ParamVal::Buf(2)),
                    ("p_scores", ParamVal::Buf(3)),
                    ("p_counts", ParamVal::Buf(4)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_experts", ParamVal::U32(4)),
                ],
                vec![f32_bytes(&[0.1, 0.2, 0.8, 0.4]), vec![0u8; 4], vec![0u8; 4], vec![0u8; 16], dirty_cnt],
            );
            assert_eq!(read_u32s(&res_ok.buffers[2]), vec![2]);
            assert_eq!(read_u32s(&res_ok.buffers[4]), vec![0, 0, 1, 0]);
        }
    }

    #[test]
    fn extended_rows_mhc_row_map_block_quant_and_table_mixed_sources_emulator_witnesses() {
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Program, Unary};

        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();

        // 1. MhcCollapsedNorm BF16 streams + F32 weight + F32 output + epilogue_hook +
        //    exact forward/backward emulator parity.
        let rows = 2usize;
        let cols = 32usize;
        let streams = 3usize;
        let eps = 1e-5_f32;
        let st_vals: Vec<f32> = (0..rows * streams * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 19 + 7) % 41) as f32 - 20.0) * 0.08)))
            .collect();
        let pre_vals = vec![0.4f32, 0.35, 0.25, 0.2, 0.5, 0.3];
        let w_vals: Vec<f32> = (0..cols).map(|c| 0.7 + 0.03 * (c as f32)).collect();
        let side_vals: Vec<f32> = (0..rows * cols).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let dy_vals: Vec<f32> = (0..rows * cols).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();

        let fwd_ep = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let sq = b.binary(Binary::Mul, x, x).unwrap();
            let s = b.side(HookDtype::F32, Index::ELEMENT).unwrap();
            let y = b.binary(Binary::Add, sq, s).unwrap();
            b.output(y, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let bwd_ep = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let slope = b.binary(Binary::Add, x, x).unwrap();
            b.output(slope, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let mhc_opts = MhcCollapsedOptions {
            out_dtype: Some(ReductionIoDType::F32),
            weight_dtype: Some(ReductionIoDType::F32),
            weight_first: false,
            inverse_rounded: false,
        };
        let mhc_fwd_spec = MhcCollapsedNormSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            streams: streams as u32,
            has_weight: true,
            weight_offset: false,
            after_cast: false,
            backward: false,
            has_read_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: cols as u32,
        };
        let k_mhc_f = emit_mhc_collapsed_norm_ptx_with_options(
            mhc_fwd_spec,
            mhc_opts,
            CollapsedHooks { formed: None, epilogue: Some(&fwd_ep), cotangent: None },
            facts,
        )
        .unwrap();
        let k_mhc_b = emit_mhc_collapsed_norm_ptx_with_options(
            MhcCollapsedNormSpec { backward: true, ..mhc_fwd_spec },
            mhc_opts,
            CollapsedHooks { formed: None, epilogue: Some(&bwd_ep), cotangent: None },
            facts,
        )
        .unwrap();
        let mhc_f_res = run_ptx_grid(
            &k_mhc_f.ptx_text,
            [rows as u32, 1],
            k_mhc_f.threads_per_block,
            k_mhc_f.smem_bytes,
            &[
                ("p_streams", ParamVal::Buf(0)),
                ("p_pre", ParamVal::Buf(1)),
                ("p_w", ParamVal::Buf(2)),
                ("p_hook_b0", ParamVal::Buf(3)),
                ("p_y", ParamVal::Buf(4)),
                ("p_read", ParamVal::Buf(5)),
                ("p_msq", ParamVal::Buf(6)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::F32(eps)),
            ],
            vec![
                bf16_bytes(&st_vals),
                f32_bytes(&pre_vals),
                f32_bytes(&w_vals),
                f32_bytes(&side_vals),
                vec![0u8; rows * cols * 4],
                vec![0u8; rows * cols * 2],
                vec![0u8; rows * 4],
            ],
        );
        let got_y = read_f32s(&mhc_f_res.buffers[4]);
        let got_msq = read_f32s(&mhc_f_res.buffers[6]);
        let mhc_b_res = run_ptx_grid(
            &k_mhc_b.ptx_text,
            [1, 1],
            k_mhc_b.threads_per_block,
            k_mhc_b.smem_bytes,
            &[
                ("p_streams", ParamVal::Buf(0)),
                ("p_pre", ParamVal::Buf(1)),
                ("p_dy", ParamVal::Buf(2)),
                ("p_msq", ParamVal::Buf(3)),
                ("p_w", ParamVal::Buf(4)),
                ("p_dstreams", ParamVal::Buf(5)),
                ("p_dpre", ParamVal::Buf(6)),
                ("p_dw", ParamVal::Buf(7)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&st_vals),
                f32_bytes(&pre_vals),
                f32_bytes(&dy_vals),
                mhc_f_res.buffers[6].clone(),
                f32_bytes(&w_vals),
                vec![0u8; rows * streams * cols * 2],
                vec![0u8; rows * streams * 4],
                vec![0u8; cols * 4],
            ],
        );
        let got_dst = read_bf16s(&mhc_b_res.buffers[5]);
        let got_dpre = read_f32s(&mhc_b_res.buffers[6]);
        let got_dw = read_f32s(&mhc_b_res.buffers[7]);
        for r in 0..rows {
            let mut read = vec![0.0f64; cols];
            for c in 0..cols {
                let mut acc = 0.0f64;
                for s in 0..streams {
                    acc += f64::from(pre_vals[r * streams + s]) * f64::from(st_vals[(r * streams + s) * cols + c]);
                }
                read[c] = f64::from(bf16_to_f32(f32_to_bf16(acc as f32)));
            }
            let msq = read.iter().map(|v| v * v).sum::<f64>() / (cols as f64) + f64::from(eps);
            assert!((f64::from(got_msq[r]) - msq).abs() < 1e-4);
            let inv = msq.sqrt().recip();
            for c in 0..cols {
                let y_pre = read[c] * inv * f64::from(w_vals[c]);
                let want = y_pre * y_pre + f64::from(side_vals[r * cols + c]);
                assert!((f64::from(got_y[r * cols + c]) - want).abs() < 1e-4);
            }
        }
        // Check backward `dw`, `dpre`, and `dstreams` against exact analytical f64 VJP.
        let mut exp_dw = vec![0.0f64; cols];
        for r in 0..rows {
            let mut read = vec![0.0f64; cols];
            for c in 0..cols {
                let mut acc = 0.0f64;
                for s in 0..streams {
                    acc += f64::from(pre_vals[r * streams + s]) * f64::from(st_vals[(r * streams + s) * cols + c]);
                }
                read[c] = f64::from(bf16_to_f32(f32_to_bf16(acc as f32)));
            }
            let inv = (read.iter().map(|v| v * v).sum::<f64>() / (cols as f64) + f64::from(eps)).sqrt().recip();
            let dy_pre: Vec<f64> = (0..cols)
                .map(|c| {
                    let y_pre = read[c] * inv * f64::from(w_vals[c]);
                    f64::from(dy_vals[r * cols + c]) * (2.0 * y_pre)
                })
                .collect();
            let dot: f64 = (0..cols).map(|c| dy_pre[c] * f64::from(w_vals[c]) * read[c] * inv).sum();
            let mut dpre_exp = vec![0.0f64; streams];
            for c in 0..cols {
                let dx = inv * (dy_pre[c] * f64::from(w_vals[c]) - (dot / cols as f64) * read[c] * inv);
                exp_dw[c] += dy_pre[c] * read[c] * inv;
                for s in 0..streams {
                    let idx = (r * streams + s) * cols + c;
                    let want_ds = dx * f64::from(pre_vals[r * streams + s]);
                    assert!((f64::from(got_dst[idx]) - want_ds).abs() < 1e-2);
                    dpre_exp[s] += dx * f64::from(st_vals[idx]);
                }
            }
            for s in 0..streams {
                assert!((f64::from(got_dpre[r * streams + s]) - dpre_exp[s]).abs() < 1e-3);
            }
        }
        for c in 0..cols {
            assert!((f64::from(got_dw[c]) - exp_dw[c]).abs() < 1e-3);
        }

        // 2. rime.row_map with Parted input + per-row scalar + Parted & RowSums outputs.
        let rm_prog = {
            let mut b = Builder::new(0);
            let a = b.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } }).unwrap();
            let c = b.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } }).unwrap();
            let sc = b.side(HookDtype::F32, Index::ROW).unwrap();
            let sa = b.unary(Unary::Sigmoid, a).unwrap();
            let o0 = b.binary(Binary::Mul, sa, c).unwrap();
            let o1 = b.binary(Binary::Mul, a, sc).unwrap();
            b.output(o0, HookDtype::F32).unwrap();
            b.output(o1, HookDtype::F32).unwrap();
            b.output(o0, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let rm_outs = RowMapOut::parse_list(Some("parted:2,rowsums:1"), &rm_prog).unwrap();
        let k_rm = emit_row_map_ptx_with_facts(
            RowMapSpec { target_sm: sm, accurate: true, uses_pdl: false, threads_per_block: 32, row_width_hint: 32 },
            &rm_prog,
            &rm_outs,
            facts,
        )
        .unwrap();
        assert!(!k_rm.formal_abi.allowed_aliases.is_empty(), "row_map should advertise safe parted alias");
        let rm_in: Vec<f32> = (0..2 * 2 * 32).map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.1).collect();
        let rm_sc = vec![2.5f32, -1.5f32];
        let rm_res = run_ptx_grid(
            &k_rm.ptx_text,
            [2, 1],
            k_rm.threads_per_block,
            k_rm.smem_bytes,
            &[
                ("p_hook_s0", ParamVal::Buf(0)),
                ("p_hook_s1", ParamVal::Buf(0)),
                ("p_hook_s2", ParamVal::Buf(1)),
                ("p_hook_o0", ParamVal::Buf(2)),
                ("p_hook_o1", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(2)),
                ("p_cols", ParamVal::U32(32)),
            ],
            vec![f32_bytes(&rm_in), f32_bytes(&rm_sc), vec![0u8; 2 * 2 * 32 * 4], vec![0u8; 2 * 4]],
        );
        let rm_out0 = read_f32s(&rm_res.buffers[2]);
        let rm_sums = read_f32s(&rm_res.buffers[3]);
        for r in 0..2 {
            let mut sum = 0.0f64;
            for col in 0..32 {
                let av = f64::from(rm_in[(r * 2) * 32 + col]);
                let cv = f64::from(rm_in[(r * 2 + 1) * 32 + col]);
                let e0 = (1.0 / (1.0 + (-av).exp())) * cv;
                let e1 = av * f64::from(rm_sc[r]);
                sum += e0;
                assert!((f64::from(rm_out0[(r * 2) * 32 + col]) - e0).abs() < 1e-5);
                assert!((f64::from(rm_out0[(r * 2 + 1) * 32 + col]) - e1).abs() < 1e-5);
            }
            assert!((f64::from(rm_sums[r]) - sum).abs() < 1e-4);
        }

        // 3. BlockQuantize ABI + IR certification across FP8-capable SMs for prologue,
        //    decoded_dtype, and scale_group_blocks=4.
        let bq_pro = {
            let mut b = Builder::new(2);
            let l0 = b.lane(0).unwrap();
            let l1 = b.lane(1).unwrap();
            let y = b.binary(Binary::Mul, l0, l1).unwrap();
            b.output(y, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        for bq_sm in [TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a] {
            let f = NvidiaTargetFacts::for_sm(bq_sm).unwrap();
            let base_bq = BlockQuantizeSpec {
                target_sm: bq_sm,
                io_dtype: ReductionIoDType::Bf16,
                format: BlockQuantFormat::MxFp8,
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
                accurate: true,
                uses_pdl: false,
                threads_per_block: 128,
            };
            let k_pro = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { transpose: true, ..base_bq },
                BlockQuantizeOptions {
                    prologue: Some(&bq_pro),
                    input_parts: 2,
                    kept_dtype: Some(ReductionIoDType::F32),
                    ..Default::default()
                },
                f,
            )
            .unwrap();
            audit_kernel_ir(&k_pro.module.kernels[0]).unwrap();
            let k_dec = emit_block_quantize_ptx_with_options(
                base_bq,
                BlockQuantizeOptions { decoded_dtype: Some(ReductionIoDType::Bf16), ..Default::default() },
                f,
            )
            .unwrap();
            audit_kernel_ir(&k_dec.module.kernels[0]).unwrap();
            let k_g4 = emit_block_quantize_ptx_with_options(
                base_bq,
                BlockQuantizeOptions { scale_group_blocks: 4, ..Default::default() },
                f,
            )
            .unwrap();
            audit_kernel_ir(&k_g4.module.kernels[0]).unwrap();
            // MXFP8 `ceil_pow2_scale = true` (vLLM `ceil_pow2(amax * fp32(1/448))`, no 1e-4 floor):
            // exact power-of-two preservation, subnormal `(2^-127, 2^-126) -> e=1`, zero block -> 0,
            // infinite amax -> `e=254` & `+/-448`, NaN block -> `e=255` & NaN kept / finite zeroed,
            // plus 2-part gated prologue with `[rows]` fp32 routing-weight side & protocol audit.
            let k_cp2_f32 = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { io_dtype: ReductionIoDType::F32, ..base_bq },
                BlockQuantizeOptions { ceil_pow2_scale: true, ..Default::default() },
                f,
            )
            .unwrap();
            let k_ocp_f32 = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { io_dtype: ReductionIoDType::F32, ..base_bq },
                BlockQuantizeOptions::default(),
                f,
            )
            .unwrap();
            assert_ne!(
                k_cp2_f32.module.kernels[0].name, k_ocp_f32.module.kernels[0].name,
                "ceil_pow2_scale must disambiguate kernel symbol from OCP default"
            );
            audit_kernel_ir(&k_cp2_f32.module.kernels[0]).unwrap();
            assert!(emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { format: BlockQuantFormat::NvFp4, ..base_bq },
                BlockQuantizeOptions { ceil_pow2_scale: true, ..Default::default() },
                f,
            )
            .is_err());
            assert!(emit_block_quantize_ptx_with_options(
                base_bq,
                BlockQuantizeOptions { scale_group_blocks: 4, ceil_pow2_scale: true, ..Default::default() },
                f,
            )
            .is_err());
            let k_cp2_dual = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { io_dtype: ReductionIoDType::F32, dual_orientation: true, ..base_bq },
                BlockQuantizeOptions { ceil_pow2_scale: true, ..Default::default() },
                f,
            )
            .unwrap();
            let k_ocp_dual = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { io_dtype: ReductionIoDType::F32, dual_orientation: true, ..base_bq },
                BlockQuantizeOptions::default(),
                f,
            )
            .unwrap();
            assert_ne!(
                k_cp2_dual.module.kernels[0].name, k_ocp_dual.module.kernels[0].name,
                "dual_orientation ceil_pow2_scale must disambiguate kernel symbol from OCP default"
            );
            audit_kernel_ir(&k_cp2_dual.module.kernels[0]).unwrap();
            if bq_sm == TargetSm::Sm100a {
                let audited = crate::codegen::protocol::audit_protocol(
                    &k_cp2_f32.module.kernels[0], &k_cp2_f32.formal_abi, f, k_cp2_f32.turns,
                )
                .expect("ceil_pow2_scale protocol audit");
                assert!(audited.defects.is_empty(), "ceil_pow2_scale defects: {:?}", audited.defects);
                let cp2_ref = |vals: &[f32]| -> (Vec<u8>, Vec<u8>) {
                    let mut codes = vec![0u8; vals.len()];
                    let mut scales = vec![0u8; vals.len() / 32];
                    for (b, chunk) in vals.as_chunks::<32>().0.iter().enumerate() {
                        let mut amax = 0.0f32;
                        let mut has_nan = false;
                        for &v in chunk {
                            if v.is_nan() {
                                has_nan = true;
                            } else {
                                amax = amax.max(v.abs());
                            }
                        }
                        let (e, inv) = if has_nan {
                            (255u8, 0.0f32)
                        } else {
                            let raw = amax * (1.0f32 / 448.0f32);
                            let rbits = raw.to_bits();
                            let e = if rbits <= 0x0040_0000 {
                                0u32
                            } else {
                                (((rbits.wrapping_add(0x007f_ffff)) & 0x7f80_0000) >> 23).min(254)
                            };
                            let inv = match e {
                                0 => f32::from_bits(0x7f00_0000),
                                254 => f32::from_bits(0x0040_0000),
                                _ => f32::from_bits((254 - e) << 23),
                            };
                            (e as u8, inv)
                        };
                        scales[b] = e;
                        for (i, &v) in chunk.iter().enumerate() {
                            codes[b * 32 + i] = f32_to_e4m3fn_satfinite(v * inv);
                        }
                    }
                    (codes, scales)
                };
                // 8 blocks of 32 = 256 cols covering every boundary case.
                let mut edge_x = vec![0.0f32; 256];
                // blk 0: all zeros -> e=0, codes=0
                // blk 1: raw == 2^-127 exactly (1.75 * 2^-119) -> e=0, inv=2^127, code=+448 (0x7e)
                edge_x[32] = f32::from_bits(0x0460_0000);
                edge_x[33] = -f32::from_bits(0x0460_0000);
                // blk 2: raw in (2^-127, 2^-126) (2^-118) -> e=1, inv=2^126, code=256 (0x70)
                edge_x[64] = f32::from_bits(0x0480_0000);
                // blk 3: raw == 2^-126 exactly (1.75 * 2^-118) -> e=1, inv=2^126, code=+448 (0x7e)
                edge_x[96] = f32::from_bits(0x04e0_0000);
                // blk 4: exact power of two raw == 1.0 (448.0) -> e=127, code=+448 (0x7e)
                edge_x[128] = 448.0;
                edge_x[129] = -224.0;
                // blk 5: non-power-of-two 450.0 -> ceil_pow2 e=128 (vs OCP e=127!)
                edge_x[160] = 450.0;
                edge_x[161] = -100.0;
                // blk 6: infinite amax -> e=254, +inf->+448, -inf->-448, f32::MAX->2.0, 0->0
                edge_x[192] = f32::INFINITY;
                edge_x[193] = f32::NEG_INFINITY;
                edge_x[194] = f32::MAX;
                edge_x[195] = 0.0;
                // blk 7: NaN block -> e=255, NaN->0x7f, finite->0
                edge_x[224] = f32::NAN;
                edge_x[225] = 3.5;
                edge_x[226] = -7.25;
                let (want_cp2_c, want_cp2_s) = cp2_ref(&edge_x);
                assert_eq!(want_cp2_s, vec![0, 0, 1, 1, 127, 128, 254, 255]);
                assert_eq!(want_cp2_c[192], 0x7e); // +inf -> +448
                assert_eq!(want_cp2_c[193], 0xfe); // -inf -> -448
                assert_eq!(want_cp2_c[224], 0x7f); // NaN kept
                assert_eq!(want_cp2_c[225] & 0x7f, 0); // finite zeroed
                assert_eq!(want_cp2_c[226] & 0x7f, 0); // finite zeroed

                let run_mx = |kern: &crate::codegen::ir::GeneratedKernel| {
                    run_ptx_grid(
                        &kern.ptx_text,
                        [1, 256u32.div_ceil(kern.threads_per_block * 4)],
                        kern.threads_per_block,
                        kern.smem_bytes,
                        &[
                            ("p_x", ParamVal::Buf(0)),
                            ("p_codes", ParamVal::Buf(1)),
                            ("p_scales", ParamVal::Buf(2)),
                            ("p_rows", ParamVal::U32(1)),
                            ("p_cols", ParamVal::U32(256)),
                        ],
                        vec![f32_bytes(&edge_x), vec![0u8; 256], vec![0u8; 8]],
                    )
                };
                let res_cp2 = run_mx(&k_cp2_f32);
                assert_eq!(res_cp2.buffers[2], want_cp2_s, "ceil_pow2_scale scales mismatch");
                assert_eq!(res_cp2.buffers[1], want_cp2_c, "ceil_pow2_scale codes mismatch");
                // Confirm OCP default is untouched (block 5 amax=450 floors to e=127, not 128).
                let res_ocp = run_mx(&k_ocp_f32);
                assert_eq!(res_ocp.buffers[2][5], 127, "OCP default must stay floor exponent 127 for 450.0");

                // 2-part gated prologue + `[rows]` fp32 routing-weight side under `ceil_pow2_scale=true`.
                let mut rb = Builder::new(2);
                let rl0 = rb.lane(0).unwrap();
                let rl1 = rb.lane(1).unwrap();
                let rprod = rb.binary(Binary::Mul, rl0, rl1).unwrap();
                let rw = rb.side(HookDtype::F32, Index::ROW).unwrap();
                let rout = rb.binary(Binary::Mul, rprod, rw).unwrap();
                rb.output(rout, HookDtype::F32).unwrap();
                let rpro = rb.finish().unwrap();
                let k_cp2_pro = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec { threads_per_block: 64, ..base_bq },
                    BlockQuantizeOptions {
                        prologue: Some(&rpro),
                        input_parts: 2,
                        ceil_pow2_scale: true,
                        ..Default::default()
                    },
                    f,
                )
                .unwrap();
                audit_kernel_ir(&k_cp2_pro.module.kernels[0]).unwrap();
                let (pr_r, pr_c) = (2usize, 64usize);
                let rw_vals = vec![0.75f32, 1.5f32];
                let mut pr_x = vec![0.0f32; pr_r * 2 * pr_c];
                let mut pr_eff = vec![0.0f32; pr_r * pr_c];
                for r in 0..pr_r {
                    for c in 0..pr_c {
                        let a = bf16_to_f32(f32_to_bf16((((r * 19 + c * 7 + 3) % 23) as f32 - 11.0) * 0.5));
                        let b = bf16_to_f32(f32_to_bf16((((r * 13 + c * 11 + 5) % 19) as f32 - 9.0) * 0.4));
                        pr_x[r * 2 * pr_c + c] = a;
                        pr_x[r * 2 * pr_c + pr_c + c] = b;
                        pr_eff[r * pr_c + c] = (a * b) * rw_vals[r];
                    }
                }
                let (want_pc, want_ps) = cp2_ref(&pr_eff);
                let res_pro = run_ptx_grid(
                    &k_cp2_pro.ptx_text,
                    [pr_r as u32, 1],
                    k_cp2_pro.threads_per_block,
                    k_cp2_pro.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_hook_a0", ParamVal::Buf(1)),
                        ("p_codes", ParamVal::Buf(2)),
                        ("p_scales", ParamVal::Buf(3)),
                        ("p_rows", ParamVal::U32(pr_r as u32)),
                        ("p_cols", ParamVal::U32(pr_c as u32)),
                    ],
                    vec![bf16_bytes(&pr_x), f32_bytes(&rw_vals), vec![0u8; pr_r * pr_c], vec![0u8; pr_r * (pr_c / 32)]],
                );
                assert_eq!(res_pro.buffers[3], want_ps, "ceil_pow2_scale prologue scales mismatch");
                assert_eq!(res_pro.buffers[2], want_pc, "ceil_pow2_scale prologue codes mismatch");

                // Dual-orientation MXFP8 (`dual_orientation = true`, `ceil_pow2_scale = true`)
                // applies ceil-pow2 scales to both row and transposed column outputs cleanly.
                let dual_audited = crate::codegen::protocol::audit_protocol(
                    &k_cp2_dual.module.kernels[0], &k_cp2_dual.formal_abi, f, k_cp2_dual.turns,
                )
                .expect("dual_orientation ceil_pow2_scale protocol audit");
                assert!(dual_audited.defects.is_empty(), "dual ceil_pow2_scale defects: {:?}", dual_audited.defects);
                let mut dual_x = vec![0.0f32; 32 * 32];
                dual_x[0] = 450.0; // row 0 & col 0 -> ceil_pow2 e=128 (OCP would emit 127)
                dual_x[1] = -200.0;
                dual_x[32 + 1] = f32::INFINITY; // row 1 & col 1 -> e=254, +inf -> +448
                dual_x[2 * 32 + 2] = f32::NAN; // row 2 & col 2 -> e=255, NaN kept & finite zeroed
                dual_x[2 * 32 + 3] = 5.0;
                let mut dual_x_t = vec![0.0f32; 32 * 32];
                for r in 0..32 {
                    for c in 0..32 {
                        dual_x_t[c * 32 + r] = dual_x[r * 32 + c];
                    }
                }
                let (want_rc, want_rs) = cp2_ref(&dual_x);
                let (want_cc, want_cs) = cp2_ref(&dual_x_t);
                let res_dual = run_ptx_grid(
                    &k_cp2_dual.ptx_text,
                    [1, 1],
                    k_cp2_dual.threads_per_block,
                    k_cp2_dual.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_codes_r", ParamVal::Buf(1)),
                        ("p_scales_r", ParamVal::Buf(2)),
                        ("p_codes_c", ParamVal::Buf(3)),
                        ("p_scales_c", ParamVal::Buf(4)),
                        ("p_rows", ParamVal::U32(32)),
                        ("p_cols", ParamVal::U32(32)),
                    ],
                    vec![f32_bytes(&dual_x), vec![0u8; 1024], vec![0u8; 32], vec![0u8; 1024], vec![0u8; 32]],
                );
                assert_eq!(res_dual.buffers[2], want_rs, "dual ceil_pow2_scale row scales mismatch");
                assert_eq!(res_dual.buffers[1], want_rc, "dual ceil_pow2_scale row codes mismatch");
                assert_eq!(res_dual.buffers[4], want_cs, "dual ceil_pow2_scale col scales mismatch");
                assert_eq!(res_dual.buffers[3], want_cc, "dual ceil_pow2_scale col codes mismatch");
            }
            // Bit-exact simulator check for NVFP4 multi-term residual slices (`[0, 1, 0]`)
            // against `bits.nvfp4_slices` Dekker-split reference on Blackwell (`sm_100a`).
            if bq_sm == TargetSm::Sm100a {
                let k_sl = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec { format: BlockQuantFormat::NvFp4, accurate: false, ..base_bq },
                    BlockQuantizeOptions { slices: &[0, 1, 0], ..Default::default() },
                    f,
                )
                .unwrap();
                audit_kernel_ir(&k_sl.module.kernels[0]).unwrap();
                let sl_rows = 2usize;
                let sl_cols = 32usize; // 2 blocks of 16 per row
                let tscale = 0.37f32;
                let x_vals: Vec<f32> = (0..sl_rows * sl_cols)
                    .map(|i| bf16_to_f32(f32_to_bf16((((i * 29 + 5) % 61) as f32 - 30.0) * 0.13)))
                    .collect();
                let run_sl = |kern: &crate::codegen::ir::GeneratedKernel, code_bytes: usize, scale_bytes: usize| {
                    run_ptx_grid(
                        &kern.ptx_text,
                        [sl_rows as u32, 1],
                        kern.threads_per_block,
                        kern.smem_bytes,
                        &[
                            ("p_x", ParamVal::Buf(0)),
                            ("p_codes", ParamVal::Buf(1)),
                            ("p_scales", ParamVal::Buf(2)),
                            ("p_rows", ParamVal::U32(sl_rows as u32)),
                            ("p_cols", ParamVal::U32(sl_cols as u32)),
                            ("p_tensor_scale", ParamVal::F32(tscale)),
                        ],
                        vec![bf16_bytes(&x_vals), vec![0u8; code_bytes], vec![0u8; scale_bytes]],
                    )
                };
                let res = run_sl(&k_sl, sl_rows * (sl_cols / 2) * 3, sl_rows * (sl_cols / 16) * 3);
                let got_codes = &res.buffers[1];
                let got_scales = &res.buffers[2];
                // Reference matching `emit_nvfp4_scale_from_peak` + Dekker split `bits.nvfp4_slices`:
                let e2m1_lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let quant_e2m1 = |v: f32| -> (u8, f32) {
                    let sign = if v.is_sign_negative() { 8u8 } else { 0u8 };
                    let a = v.abs().min(6.0);
                    let mut best = 0usize;
                    let mut best_d = f32::INFINITY;
                    for (idx, &cand) in e2m1_lut.iter().enumerate() {
                        let d = (a - cand).abs();
                        if d < best_d || (d == best_d && idx.is_multiple_of(2)) {
                            best = idx;
                            best_d = d;
                        }
                    }
                    let q = if sign != 0 { -e2m1_lut[best] } else { e2m1_lut[best] };
                    (sign | (best as u8), q)
                };
                let ts_hi = f32::from_bits(tscale.to_bits() & 0xffff_f000);
                let ts_lo = tscale - ts_hi;
                let enc = 1.0f32 / tscale;
                let held = enc.min(f32::MAX);
                let held6 = held * f32::from_bits(0x3e2aaaab);
                for r in 0..sl_rows {
                    for b in 0..(sl_cols / 16) {
                        let mut cur = [0.0f32; 16];
                        cur.copy_from_slice(&x_vals[r * sl_cols + b * 16..r * sl_cols + (b + 1) * 16]);
                        let mut term_codes = [[0u8; 8]; 2];
                        let mut term_scales = [0u8; 2];
                        for term in 0..2 {
                            let peak = cur.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let sb = f32_to_e4m3fn_satfinite(peak * held6);
                            let sdec = e4m3fn_to_f32(sb);
                            let inv = if sdec > 0.0 { held / sdec } else { 0.0 };
                            term_scales[term] = sb;
                            for p in 0..8 {
                                let e_sc = if sdec > 0.0 { cur[2 * p] * inv } else { 0.0 };
                                let o_sc = if sdec > 0.0 { cur[2 * p + 1] * inv } else { 0.0 };
                                let (ec, eq) = quant_e2m1(e_sc);
                                let (oc, oq) = quant_e2m1(o_sc);
                                term_codes[term][p] = ec | (oc << 4);
                                if term == 0 {
                                    let ev = eq * sdec;
                                    cur[2 * p] = (cur[2 * p] - ev * ts_hi) - ev * ts_lo;
                                    let ov = oq * sdec;
                                    cur[2 * p + 1] = (cur[2 * p + 1] - ov * ts_hi) - ov * ts_lo;
                                }
                            }
                        }
                        for (copy, &t_idx) in [0usize, 1, 0].iter().enumerate() {
                            let blk_out = b * 3 + copy;
                            let sc_off = r * ((sl_cols / 16) * 3) + blk_out;
                            assert_eq!(got_scales[sc_off], term_scales[t_idx], "scale mismatch r={r} b={b} copy={copy}");
                            let c_off = r * ((sl_cols / 2) * 3) + blk_out * 8;
                            assert_eq!(&got_codes[c_off..c_off + 8], &term_codes[t_idx], "codes mismatch r={r} b={b} copy={copy}");
                        }
                    }
                }
                // Plane-stacked 2-slice NVFP4 (`slice_planes = true`, untiled `[2*R, K/2]` +
                // `[2*R, K/16]` and tiled `[2*(R/128), K/64, 32, 16]`): verify bit-exact match
                // against K-interleaved `[0, 1]` terms.
                let k_pl = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec { format: BlockQuantFormat::NvFp4, accurate: false, ..base_bq },
                    BlockQuantizeOptions { slices: &[0, 1], slice_planes: true, ..Default::default() },
                    f,
                )
                .unwrap();
                audit_kernel_ir(&k_pl.module.kernels[0]).unwrap();
                let res_pl = run_sl(&k_pl, 2 * sl_rows * (sl_cols / 2), 2 * sl_rows * (sl_cols / 16));
                for plane in 0..2usize {
                    for r in 0..sl_rows {
                        for b in 0..(sl_cols / 16) {
                            let pl_sc = res_pl.buffers[2][(plane * sl_rows + r) * (sl_cols / 16) + b];
                            let il_sc = got_scales[r * ((sl_cols / 16) * 3) + b * 3 + plane];
                            assert_eq!(pl_sc, il_sc, "plane scale mismatch p={plane} r={r} b={b}");
                            let pl_c = (plane * sl_rows + r) * (sl_cols / 2) + b * 8;
                            let il_c = r * ((sl_cols / 2) * 3) + (b * 3 + plane) * 8;
                            assert_eq!(
                                &res_pl.buffers[1][pl_c..pl_c + 8],
                                &got_codes[il_c..il_c + 8],
                                "plane code mismatch p={plane} r={r} b={b}",
                            );
                        }
                    }
                }
                let k_pl_tiled = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec {
                        format: BlockQuantFormat::NvFp4,
                        tiled_scales: true,
                        accurate: false,
                        ..base_bq
                    },
                    BlockQuantizeOptions { slices: &[0, 1], slice_planes: true, ..Default::default() },
                    f,
                )
                .unwrap();
                audit_kernel_ir(&k_pl_tiled.module.kernels[0]).unwrap();
                assert!(
                    emit_block_quantize_ptx_with_options(
                        BlockQuantizeSpec { format: BlockQuantFormat::NvFp4, ..base_bq },
                        BlockQuantizeOptions { slice_planes: true, ..Default::default() },
                        f,
                    )
                    .is_err(),
                    "slice_planes without slices must be rejected",
                );
                // Bit-exact accurate NVFP4 (`bits.nvfp4_blocks` + Dekker `bits.nvfp4_slices`):
                // exercises least-E4M3 ceiling on `nextafter(6 * e4m3, inf)`, subnormal words 1..4,
                // signed zeros, and multi-term residual `[0, 1, 0]` with `accurate = true`.
                let acc_spec = BlockQuantizeSpec {
                    format: BlockQuantFormat::NvFp4,
                    io_dtype: ReductionIoDType::F32,
                    accurate: true,
                    dynamic_tensor_scale: true,
                    ..base_bq
                };
                let k_sl_acc = emit_block_quantize_ptx_with_options(
                    acc_spec,
                    BlockQuantizeOptions { slices: &[0, 1, 0], ..Default::default() },
                    f,
                )
                .unwrap();
                let k_sl_fast_same = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec { accurate: false, ..acc_spec },
                    BlockQuantizeOptions { slices: &[0, 1, 0], ..Default::default() },
                    f,
                )
                .unwrap();
                assert_ne!(k_sl_acc.module.kernels[0].name, k_sl_fast_same.module.kernels[0].name);
                audit_kernel_ir(&k_sl_acc.module.kernels[0]).unwrap();
                let acc_tscale = 3.0f32;
                let mut acc_x = vec![0.0f32; 64]; // 4 blocks of 16
                // Block 0: ceiling trigger just above `6 * e4m3(0x38 = 1.0) = 6.0` scaled by `acc_tscale`
                acc_x[0] = f32::from_bits((6.0f32 * acc_tscale).to_bits() + 4);
                acc_x[1] = -0.0f32;
                for (j, slot) in acc_x.iter_mut().enumerate().take(16).skip(2) {
                    *slot = ((j as f32) - 7.5) * 1.13;
                }
                // Block 1: subnormal words 1..=3 under tscale=1.0 stay zero; here quotient is tiny.
                acc_x[16] = f32::from_bits(3) * acc_tscale;
                acc_x[17] = -0.0f32;
                // Block 2: subnormal word 4 bumps scale to 1.
                acc_x[32] = f32::from_bits(4) * acc_tscale;
                // Block 3: all-zero with negative zero.
                acc_x[48] = -0.0f32;
                let res_acc = run_ptx_grid(
                    &k_sl_acc.ptx_text,
                    [1, 1],
                    k_sl_acc.threads_per_block,
                    k_sl_acc.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_tscale_buf", ParamVal::Buf(1)),
                        ("p_codes", ParamVal::Buf(2)),
                        ("p_scales", ParamVal::Buf(3)),
                        ("p_rows", ParamVal::U32(1)),
                        ("p_cols", ParamVal::U32(64)),
                    ],
                    vec![
                        acc_x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        acc_tscale.to_le_bytes().to_vec(),
                        vec![0u8; 32 * 3],
                        vec![0u8; 4 * 3],
                    ],
                );
                let acc_ts_hi = f32::from_bits(acc_tscale.to_bits() & 0xffff_f000);
                let acc_ts_lo = acc_tscale - acc_ts_hi;
                for b in 0..4usize {
                    let mut cur = [0.0f32; 16];
                    cur.copy_from_slice(&acc_x[b * 16..(b + 1) * 16]);
                    let mut term_codes = [[0u8; 8]; 2];
                    let mut term_scales = [0u8; 2];
                    for term in 0..2 {
                        let quots: [f32; 16] = std::array::from_fn(|i| cur[i] / acc_tscale);
                        let peak_bits = (0..16).fold(0u32, |m, i| {
                            let mag = quots[i].to_bits() & 0x7fff_ffff;
                            let entry = if mag > 0x7f80_0000 && cur[i].is_finite() { 0 } else { mag };
                            m.max(entry)
                        });
                        let ts_bits = acc_tscale.to_bits();
                        let invalid = ts_bits > 0x7f80_0000 || (peak_bits == 0 && ts_bits == 0);
                        let ratio = f32::from_bits(peak_bits) * f32::from_bits(0x3e2aaaab);
                        let nearest = f32_to_e4m3fn_satfinite(ratio);
                        let limit = (e4m3fn_to_f32(nearest) * 6.0f32).to_bits().max(3);
                        let mut rounded = if limit < peak_bits { nearest.saturating_add(1).min(126) } else { nearest };
                        if peak_bits > 0x7f80_0000 || invalid {
                            rounded = 127;
                        }
                        let sdec = e4m3fn_to_f32(rounded);
                        term_scales[term] = rounded;
                        for (p, code_slot) in term_codes[term].iter_mut().enumerate() {
                            let mut lane_q = [0.0f32; 2];
                            let mut lane_c = [0u8; 2];
                            for k in 0..2 {
                                let idx = 2 * p + k;
                                let mag = quots[idx].to_bits() & 0x7fff_ffff;
                                let v = if sdec > 0.0 {
                                    if mag > 0x7f80_0000 { f32::INFINITY } else { quots[idx] }
                                } else {
                                    0.0f32
                                };
                                let sc = v / if sdec > 0.0 { sdec } else { 1.0f32 };
                                let (c, q) = quant_e2m1(sc);
                                lane_c[k] = c;
                                lane_q[k] = q;
                            }
                            *code_slot = lane_c[0] | (lane_c[1] << 4);
                            if term == 0 {
                                for (&lq, dst) in lane_q.iter().zip(&mut cur[2 * p..2 * p + 2]) {
                                    let ev = lq * sdec;
                                    *dst = (*dst - ev * acc_ts_hi) - ev * acc_ts_lo;
                                }
                            }
                        }
                    }
                    for (copy, &t_idx) in [0usize, 1, 0].iter().enumerate() {
                        let blk_out = b * 3 + copy;
                        assert_eq!(res_acc.buffers[3][blk_out], term_scales[t_idx], "acc scale b={b} copy={copy}");
                        assert_eq!(&res_acc.buffers[2][blk_out * 8..blk_out * 8 + 8], &term_codes[t_idx], "acc codes b={b} copy={copy}");
                    }
                }
                // `has_live` zeros source inputs BEFORE running the prologue (matching Dew
                // `composites/rows.py:831-850`), so `x + 1` on past-`live` row 1 quantizes `1.0`
                // and writes `1.0` to `kept`.
                let add1_pro = {
                    let mut b = Builder::new(1);
                    let x_in = b.lane(0).unwrap();
                    let one = b.constant(1.0).unwrap();
                    let sum = b.binary(Binary::Add, x_in, one).unwrap();
                    b.output(sum, HookDtype::F32).unwrap();
                    b.finish().unwrap()
                };
                let k_live_pro = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec {
                        format: BlockQuantFormat::NvFp4,
                        io_dtype: ReductionIoDType::F32,
                        has_live: true,
                        accurate: false,
                        ..base_bq
                    },
                    BlockQuantizeOptions {
                        prologue: Some(&add1_pro),
                        input_parts: 1,
                        kept_dtype: Some(ReductionIoDType::F32),
                        ..Default::default()
                    },
                    f,
                )
                .unwrap();
                audit_kernel_ir(&k_live_pro.module.kernels[0]).unwrap();
                let live_in: Vec<f32> = (0..32).map(|i| if i < 16 { 2.0 } else { 99.0 }).collect();
                let live_res = run_ptx_grid(
                    &k_live_pro.ptx_text,
                    [2, 1],
                    k_live_pro.threads_per_block,
                    k_live_pro.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_live", ParamVal::Buf(1)),
                        ("p_codes", ParamVal::Buf(2)),
                        ("p_scales", ParamVal::Buf(3)),
                        ("p_kept", ParamVal::Buf(4)),
                        ("p_rows", ParamVal::U32(2)),
                        ("p_cols", ParamVal::U32(16)),
                        ("p_tensor_scale", ParamVal::F32(1.0)),
                    ],
                    vec![
                        live_in.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        1i32.to_le_bytes().to_vec(),
                        vec![0u8; 16],
                        vec![0u8; 2],
                        vec![0u8; 32 * 4],
                    ],
                );
                let kept_out: Vec<f32> = live_res.buffers[4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                assert!(kept_out[..16].iter().all(|&v| v == 3.0), "row 0 kept={:?}", &kept_out[..16]);
                assert!(kept_out[16..].iter().all(|&v| v == 1.0), "row 1 kept={:?}", &kept_out[16..]);
                assert_ne!(live_res.buffers[3][1], 0, "row 1 scale must be nonzero for x+1=1.0");
                assert!(live_res.buffers[2][8..16].iter().all(|&b| b != 0), "row 1 codes must encode 1.0");

                // Per-row 4/6 MAE NVFP4 witness (plain cached + uncached + NaN propagation + 2-part
                // prologue with row-indexed gamma side) against exact scalar reference.
                let pr46_ref = |x: &[f32], rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
                    let e2m1_rt = |v: f32| -> (u8, f32) {
                        let a = v.abs();
                        let code: u8 = if a <= 0.25 { 0 } else if a < 0.75 { 1 }
                            else if a <= 1.25 { 2 } else if a < 1.75 { 3 }
                            else if a <= 2.5 { 4 } else if a < 3.5 { 5 }
                            else if a <= 5.0 { 6 } else { 7 };
                        let val = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][code as usize];
                        let sign = (v.to_bits() >> 31) as u8;
                        (code | (sign << 3), if sign != 0 { -val } else { val })
                    };
                    let mut codes = vec![0u8; rows * (cols / 2)];
                    let mut scales = vec![0u8; rows * (cols / 16)];
                    let mut rscales = vec![0f32; rows];
                    for r in 0..rows {
                        let row = &x[r * cols..(r + 1) * cols];
                        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let outer = amax * (1.0f32 / 1536.0f32);
                        rscales[r] = outer;
                        let enc = if amax > 0.0 { (1536.0f32 / amax).min(f32::MAX) } else { 0.0 };
                        let dec = if amax > 0.0 { 1.0f32 / enc } else { 1.0 };
                        for b in 0..(cols / 16) {
                            let blk = &row[b * 16..(b + 1) * 16];
                            let bmax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let eval = |fac: f32| -> ([u8; 8], u8, f32) {
                                let sb = f32_to_e4m3fn_satfinite((bmax * (enc * fac)).min(448.0));
                                let sf = e4m3fn_to_f32(sb);
                                let den = sf * dec;
                                let inv = if den > 0.0 { (1.0f32 / den).min(f32::MAX) } else { 0.0 };
                                let mut pk = [0u8; 8];
                                let mut errs = [0f32; 16];
                                for i in 0..16 {
                                    let sc = if den > 0.0 { blk[i] * inv } else { 0.0 };
                                    let (nib, q) = e2m1_rt(sc);
                                    if i & 1 == 0 { pk[i / 2] = nib; } else { pk[i / 2] |= nib << 4; }
                                    errs[i] = ((q * sf) * outer - blk[i]).abs();
                                }
                                let mut sum = errs.to_vec();
                                while sum.len() > 1 {
                                    sum = sum.chunks(2).map(|c| c[0] + c[1]).collect();
                                }
                                (pk, sb, sum[0])
                            };
                            let (p6, s6, e6) = eval(1.0f32 / 6.0f32);
                            let (p4, s4, e4) = eval(0.25f32);
                            let (pk, sb) = if e4 < e6 { (p4, s4) } else { (p6, s6) };
                            codes[r * (cols / 2) + b * 8..r * (cols / 2) + (b + 1) * 8].copy_from_slice(&pk);
                            scales[r * (cols / 16) + b] = sb;
                        }
                    }
                    (codes, scales, rscales)
                };
                let pr_rows = 3usize;
                let pr_spec = BlockQuantizeSpec {
                    format: BlockQuantFormat::NvFp4,
                    io_dtype: ReductionIoDType::Bf16,
                    accurate: false,
                    threads_per_block: 64,
                    ..base_bq
                };
                // Cover all 3 runtime paths at 64t: register-resident `L_FAST` (`D=64 <= 1024`),
                // SMEM-cached slow path (`D=1056 > 1024`, `hint=1056`), and uncached two-pass
                // slow path (`D=1056 > 1024`, `hint=0`), including NaN propagation on each.
                for (c_width, hint, expect_smem) in [
                    (64usize, 64u32, 16u32),
                    (1056usize, 1056u32, 16 + 1056 * 4),
                    (1056usize, 0u32, 16u32),
                ] {
                    let mut pr_x = vec![0f32; pr_rows * c_width];
                    for c in 0..c_width {
                        pr_x[c] = bf16_to_f32(f32_to_bf16(if c < 16 {
                            ((c as f32) - 7.5) * 0.45
                        } else if c < 32 {
                            if c == 16 { 4.0 } else { ((c % 5) as f32 - 2.0) * 0.35 }
                        } else {
                            (((c * 13 + 7) % 29) as f32 - 14.0) * 0.19
                        }));
                        pr_x[2 * c_width + c] = bf16_to_f32(f32_to_bf16((((c * 17 + 3) % 23) as f32 - 11.0) * 0.25));
                    }
                    let (want_c, want_s, want_r) = pr46_ref(&pr_x, pr_rows, c_width);
                    let k_pr = emit_block_quantize_ptx_with_options(
                        pr_spec,
                        BlockQuantizeOptions { per_row_46_mae: true, row_width_hint: hint, ..Default::default() },
                        f,
                    )
                    .unwrap();
                    audit_kernel_ir(&k_pr.module.kernels[0]).unwrap();
                    assert_eq!(k_pr.smem_bytes, expect_smem, "per_row_46_mae D={c_width} hint={hint} smem mismatch");
                    let run_pr = |data: &[f32]| {
                        run_ptx_grid(
                            &k_pr.ptx_text,
                            [pr_rows as u32, 1],
                            k_pr.threads_per_block,
                            k_pr.smem_bytes,
                            &[
                                ("p_x", ParamVal::Buf(0)),
                                ("p_codes", ParamVal::Buf(1)),
                                ("p_scales", ParamVal::Buf(2)),
                                ("p_row_scales", ParamVal::Buf(3)),
                                ("p_rows", ParamVal::U32(pr_rows as u32)),
                                ("p_cols", ParamVal::U32(c_width as u32)),
                            ],
                            vec![
                                bf16_bytes(data),
                                vec![0u8; pr_rows * (c_width / 2)],
                                vec![0u8; pr_rows * (c_width / 16)],
                                vec![0u8; pr_rows * 4],
                            ],
                        )
                    };
                    let pr_res = run_pr(&pr_x);
                    assert_eq!(read_f32s(&pr_res.buffers[3]), want_r, "per_row_46_mae D={c_width} hint={hint} row_scales mismatch");
                    assert_eq!(pr_res.buffers[2], want_s, "per_row_46_mae D={c_width} hint={hint} scales mismatch");
                    assert_eq!(pr_res.buffers[1], want_c, "per_row_46_mae D={c_width} hint={hint} codes mismatch");
                    let mut nan_x = pr_x.clone();
                    nan_x[c_width + 5] = f32::NAN;
                    let nan_res = run_pr(&nan_x);
                    assert!(read_f32s(&nan_res.buffers[3])[1].is_nan(), "per_row_46_mae D={c_width} hint={hint} must propagate NaN");
                    assert_eq!(nan_res.buffers[2][c_width / 16], 0x7f, "per_row_46_mae D={c_width} hint={hint} NaN block scale must be E4M3 NaN");
                }
                let pr_cols = 64usize;
                // 2-part prologue (`(gate * up) * gamma[row] -> bf16`) fused with per_row_46_mae.
                let mul_gamma_pro = {
                    let mut b = Builder::new(2);
                    let g = b.lane(0).unwrap();
                    let u = b.lane(1).unwrap();
                    let gs = b.declare(HookDtype::F32, Index::ROW).unwrap();
                    let gv = b.read(gs).unwrap();
                    let gu = b.binary(Binary::Mul, g, u).unwrap();
                    let y = b.binary(Binary::Mul, gu, gv).unwrap();
                    b.output(y, HookDtype::Bf16).unwrap();
                    b.finish().unwrap()
                };
                let gammas = vec![0.75f32, 0.0, 1.25];
                let mut pr2_in = vec![0f32; pr_rows * 2 * pr_cols];
                let mut pr2_exp = vec![0f32; pr_rows * pr_cols];
                for r in 0..pr_rows {
                    for c in 0..pr_cols {
                        let g = bf16_to_f32(f32_to_bf16((((r * 19 + c * 7 + 1) % 17) as f32 - 8.0) * 0.25));
                        let u = bf16_to_f32(f32_to_bf16((((r * 11 + c * 5 + 3) % 13) as f32 - 6.0) * 0.25));
                        pr2_in[r * 2 * pr_cols + c] = g;
                        pr2_in[r * 2 * pr_cols + pr_cols + c] = u;
                        pr2_exp[r * pr_cols + c] = bf16_to_f32(f32_to_bf16((g * u) * gammas[r]));
                    }
                }
                let (want2_c, want2_s, want2_r) = pr46_ref(&pr2_exp, pr_rows, pr_cols);
                let pr2_opts = BlockQuantizeOptions {
                    prologue: Some(&mul_gamma_pro),
                    input_parts: 2,
                    per_row_46_mae: true,
                    row_width_hint: pr_cols as u32,
                    ..Default::default()
                };
                let k_pr2 = emit_block_quantize_ptx_with_options(pr_spec, pr2_opts, f).unwrap();
                let k_pr2_acc = emit_block_quantize_ptx_with_options(
                    BlockQuantizeSpec { accurate: true, ..pr_spec },
                    pr2_opts,
                    f,
                )
                .unwrap();
                assert_ne!(
                    k_pr2.module.kernels[0].name, k_pr2_acc.module.kernels[0].name,
                    "per_row_46_mae accurate flag must disambiguate prologue symbol keys"
                );
                audit_kernel_ir(&k_pr2.module.kernels[0]).unwrap();
                let pr2_res = run_ptx_grid(
                    &k_pr2.ptx_text,
                    [pr_rows as u32, 1],
                    k_pr2.threads_per_block,
                    k_pr2.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_hook_a0", ParamVal::Buf(1)),
                        ("p_codes", ParamVal::Buf(2)),
                        ("p_scales", ParamVal::Buf(3)),
                        ("p_row_scales", ParamVal::Buf(4)),
                        ("p_rows", ParamVal::U32(pr_rows as u32)),
                        ("p_cols", ParamVal::U32(pr_cols as u32)),
                    ],
                    vec![
                        bf16_bytes(&pr2_in),
                        f32_bytes(&gammas),
                        vec![0u8; pr_rows * (pr_cols / 2)],
                        vec![0u8; pr_rows * (pr_cols / 16)],
                        vec![0u8; pr_rows * 4],
                    ],
                );
                assert_eq!(read_f32s(&pr2_res.buffers[4]), want2_r, "per_row_46_mae prologue row_scales mismatch");
                assert_eq!(pr2_res.buffers[3], want2_s, "per_row_46_mae prologue scales mismatch");
                assert_eq!(pr2_res.buffers[2], want2_c, "per_row_46_mae prologue codes mismatch");

                // Register-resident 1-thread-per-block fast path (`L_FAST`) vs unaligned slow
                // fallback (`BufFrom(0, pad)`) bit-exact parity for BF16 (`D=1152`, 2-part + row
                // side + `keep_activation`) and F32 (`D=32`, 2-part + `keep_activation`).
                let check_pr_kept = |io_dt: ReductionIoDType,
                                     tpb: u32,
                                     pro: &Program,
                                     rows: usize,
                                     cols: usize,
                                     in_bytes: Vec<u8>,
                                     side_bytes: Option<Vec<u8>>,
                                     exp: &[f32],
                                     exp_bytes: Vec<u8>,
                                     unalign_pad: usize| {
                    let (want_c, want_s, want_r) = pr46_ref(exp, rows, cols);
                    let k = emit_block_quantize_ptx_with_options(
                        BlockQuantizeSpec {
                            format: BlockQuantFormat::NvFp4,
                            io_dtype: io_dt,
                            keep_activation: true,
                            accurate: false,
                            threads_per_block: tpb,
                            ..base_bq
                        },
                        BlockQuantizeOptions {
                            prologue: Some(pro),
                            input_parts: 2,
                            per_row_46_mae: true,
                            row_width_hint: cols as u32,
                            ..Default::default()
                        },
                        f,
                    )
                    .unwrap();
                    audit_kernel_ir(&k.module.kernels[0]).unwrap();
                    assert_eq!(k.smem_bytes, 16, "register-resident per_row_46_mae must use 0 cache SMEM");
                    let run = |pad: usize| {
                        let mut x_buf = vec![0u8; pad];
                        x_buf.extend_from_slice(&in_bytes);
                        let mut params = vec![(
                            "p_x",
                            if pad > 0 { ParamVal::BufFrom(0, pad) } else { ParamVal::Buf(0) },
                        )];
                        let mut bufs = vec![x_buf];
                        if let Some(sb) = side_bytes.as_ref() {
                            params.push(("p_hook_a0", ParamVal::Buf(bufs.len())));
                            bufs.push(sb.clone());
                        }
                        let base_out = bufs.len();
                        for (name, len) in [
                            ("p_codes", rows * (cols / 2)),
                            ("p_scales", rows * (cols / 16)),
                            ("p_row_scales", rows * 4),
                            ("p_kept", rows * cols * (io_dt.element_bytes() as usize)),
                        ] {
                            params.push((name, ParamVal::Buf(bufs.len())));
                            bufs.push(vec![0u8; len]);
                        }
                        params.extend([
                            ("p_rows", ParamVal::U32(rows as u32)),
                            ("p_cols", ParamVal::U32(cols as u32)),
                        ]);
                        let res = run_ptx_grid(&k.ptx_text, [rows as u32, 1], k.threads_per_block, k.smem_bytes, &params, bufs);
                        (base_out, res.buffers)
                    };
                    let (o, fast) = run(0);
                    let (_, slow) = run(unalign_pad);
                    assert_eq!(read_f32s(&fast[o + 2]), want_r, "fast per_row_46_mae row_scales mismatch");
                    assert_eq!(fast[o + 1], want_s, "fast per_row_46_mae scales mismatch");
                    assert_eq!(fast[o], want_c, "fast per_row_46_mae codes mismatch");
                    assert_eq!(fast[o + 3], exp_bytes, "fast per_row_46_mae kept mismatch");
                    for idx in o..o + 4 {
                        assert_eq!(fast[idx], slow[idx], "fast vs slow per_row_46_mae buf[{idx}] parity mismatch");
                    }
                };
                let (w_rows, w_cols) = (2usize, 1152usize);
                let w_gammas = vec![0.875f32, 1.125f32];
                let mut w_in = vec![0f32; w_rows * 2 * w_cols];
                let mut w_exp = vec![0f32; w_rows * w_cols];
                for r in 0..w_rows {
                    for c in 0..w_cols {
                        let g = bf16_to_f32(f32_to_bf16((((r * 31 + c * 13 + 5) % 29) as f32 - 14.0) * 0.2));
                        let u = bf16_to_f32(f32_to_bf16((((r * 17 + c * 7 + 3) % 23) as f32 - 11.0) * 0.2));
                        w_in[r * 2 * w_cols + c] = g;
                        w_in[r * 2 * w_cols + w_cols + c] = u;
                        w_exp[r * w_cols + c] = bf16_to_f32(f32_to_bf16((g * u) * w_gammas[r]));
                    }
                }
                check_pr_kept(
                    ReductionIoDType::Bf16,
                    128,
                    &mul_gamma_pro,
                    w_rows,
                    w_cols,
                    bf16_bytes(&w_in),
                    Some(f32_bytes(&w_gammas)),
                    &w_exp,
                    bf16_bytes(&w_exp),
                    2,
                );
                let el_bias_pro = {
                    let mut b = Builder::new(2);
                    let (g, u) = (b.lane(0).unwrap(), b.lane(1).unwrap());
                    let s = b.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
                    let gu = b.binary(Binary::Mul, g, u).unwrap();
                    let y = b.binary(Binary::Add, gu, s).unwrap();
                    b.output(y, HookDtype::Bf16).unwrap();
                    b.finish().unwrap()
                };
                let (e_rows, e_cols) = (2usize, 32usize);
                let e_in: Vec<f32> = (0..e_rows * 2 * e_cols).map(|i| bf16_to_f32(f32_to_bf16(((i % 15) as f32 - 7.0) * 0.2))).collect();
                let e_side: Vec<f32> = (0..e_rows * e_cols).map(|i| bf16_to_f32(f32_to_bf16(((i % 11) as f32 - 5.0) * 0.15))).collect();
                let mut e_exp = vec![0f32; e_rows * e_cols];
                for r in 0..e_rows {
                    for c in 0..e_cols {
                        e_exp[r * e_cols + c] = bf16_to_f32(f32_to_bf16(
                            e_in[r * 2 * e_cols + c] * e_in[r * 2 * e_cols + e_cols + c] + e_side[r * e_cols + c],
                        ));
                    }
                }
                check_pr_kept(
                    ReductionIoDType::Bf16, 32, &el_bias_pro, e_rows, e_cols,
                    bf16_bytes(&e_in), Some(bf16_bytes(&e_side)), &e_exp, bf16_bytes(&e_exp), 2,
                );
                let f32_pro = {
                    let mut b = Builder::new(2);
                    let (g, u) = (b.lane(0).unwrap(), b.lane(1).unwrap());
                    let y = b.binary(Binary::Mul, g, u).unwrap();
                    b.output(y, HookDtype::F32).unwrap();
                    b.finish().unwrap()
                };
                let (f32_rows, f32_cols) = (2usize, 32usize);
                let f32_in: Vec<f32> = (0..f32_rows * 2 * f32_cols).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
                let mut f32_exp = vec![0f32; f32_rows * f32_cols];
                for r in 0..f32_rows {
                    for c in 0..f32_cols {
                        f32_exp[r * f32_cols + c] = f32_in[r * 2 * f32_cols + c] * f32_in[r * 2 * f32_cols + f32_cols + c];
                    }
                }
                check_pr_kept(
                    ReductionIoDType::F32,
                    32,
                    &f32_pro,
                    f32_rows,
                    f32_cols,
                    f32_bytes(&f32_in),
                    None,
                    &f32_exp,
                    f32_bytes(&f32_exp),
                    4,
                );
            }
        }

        // 4. MixedSources table-folded (`table_rows=6, R_w=2 -> R=4, persistent G=2,
        //    sparse weights with 4 zero knots per row, want_dweights=true`) exact forward + VJP.
        let ms_rows = 4usize;
        let ms_wrows = 2usize;
        let ms_r = 6usize;
        let ms_n = 3usize;
        let ms_exp_n = 2usize;
        let ms_cols = 32usize;
        let ms_g = 2usize;
        let ms_src: Vec<f32> = (0..ms_rows * ms_exp_n * ms_cols).map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.07).collect();
        // Sparse weights: row-group 0 activates knots (1, 4); row-group 1 activates knots (0, 5).
        // Knots 2 and 3 are zero everywhere — their `d_weights` MUST still match finite differences!
        let ms_w = vec![
            0.0f32, 0.7, 0.0, 0.0, 0.3, 0.0,
            0.4, 0.0, 0.0, 0.0, 0.0, 0.6,
        ];
        let ms_q: Vec<f32> = (0..ms_r * ms_cols).map(|i| ((i * 23 % 29) as f32 - 14.0) * 0.05).collect();
        let ms_st = vec![0.5f32, 0.3, 0.2];
        let ms_bias: Vec<f32> = (0..ms_r * ms_n * ms_cols).map(|i| ((i * 13 % 19) as f32 - 9.0) * 0.04).collect();
        let ms_kn: Vec<f32> = (0..ms_r * ms_n).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.03).collect();
        let ms_val = vec![1.0f32, 0.0, 1.0];
        let ms_state: Vec<f32> = (0..ms_rows * ms_cols).map(|i| ((i * 29 % 37) as f32 - 18.0) * 0.06).collect();
        let ms_anch: Vec<f32> = (0..ms_rows * ms_cols).map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.05).collect();
        let ms_dout: Vec<f32> = (0..ms_rows * ms_cols).map(|i| ((i * 31 % 29) as f32 - 14.0) * 0.08).collect();
        let ms_dstr: Vec<f32> = (0..ms_rows * ms_cols).map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.06).collect();

        let ms_spec = MixedSourcesSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::F32,
            kind: MixedSourcesKind::Anchored,
            sources: ms_n as u32,
            scaled: true,
            has_known: true,
            has_valid: true,
            shifted: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: ms_cols as u32,
        };
        let k_ms_f = emit_mixed_sources_ptx_with_options(
            ms_spec,
            MixedSourcesOptions {
                backward: false,
                last_partial: true,
                emit_stream: true,
                table_rows: ms_r as u32,
                want_dweights: false,
            },
            facts,
        )
        .unwrap();
        let k_ms_b = emit_mixed_sources_ptx_with_options(
            ms_spec,
            MixedSourcesOptions {
                backward: true,
                last_partial: true,
                emit_stream: true,
                table_rows: ms_r as u32,
                want_dweights: true,
            },
            facts,
        )
        .unwrap();
        let f_res = run_ptx_grid(
            &k_ms_f.ptx_text,
            [ms_rows as u32, 1],
            k_ms_f.threads_per_block,
            k_ms_f.smem_bytes,
            &[
                ("p_sources", ParamVal::Buf(0)),
                ("p_weights", ParamVal::Buf(1)),
                ("p_query", ParamVal::Buf(2)),
                ("p_starts", ParamVal::Buf(3)),
                ("p_bias", ParamVal::Buf(4)),
                ("p_known", ParamVal::Buf(5)),
                ("p_valid", ParamVal::Buf(6)),
                ("p_state", ParamVal::Buf(7)),
                ("p_anchor", ParamVal::Buf(8)),
                ("p_out", ParamVal::Buf(9)),
                ("p_stream_out", ParamVal::Buf(10)),
                ("p_rows", ParamVal::U32(ms_rows as u32)),
                ("p_cols", ParamVal::U32(ms_cols as u32)),
                ("p_weight_rows", ParamVal::U32(ms_wrows as u32)),
                ("p_eps", ParamVal::F32(eps)),
            ],
            vec![
                f32_bytes(&ms_src),
                f32_bytes(&ms_w),
                f32_bytes(&ms_q),
                f32_bytes(&ms_st),
                f32_bytes(&ms_bias),
                f32_bytes(&ms_kn),
                f32_bytes(&ms_val),
                f32_bytes(&ms_state),
                f32_bytes(&ms_anch),
                vec![0u8; ms_rows * ms_cols * 4],
                vec![0u8; ms_rows * ms_cols * 4],
            ],
        );
        let b_res = run_ptx_grid(
            &k_ms_b.ptx_text,
            [ms_g as u32, 1],
            k_ms_b.threads_per_block,
            k_ms_b.smem_bytes,
            &[
                ("p_sources", ParamVal::Buf(0)),
                ("p_weights", ParamVal::Buf(1)),
                ("p_query", ParamVal::Buf(2)),
                ("p_starts", ParamVal::Buf(3)),
                ("p_bias", ParamVal::Buf(4)),
                ("p_known", ParamVal::Buf(5)),
                ("p_valid", ParamVal::Buf(6)),
                ("p_state", ParamVal::Buf(7)),
                ("p_anchor", ParamVal::Buf(8)),
                ("p_dout", ParamVal::Buf(9)),
                ("p_dstream", ParamVal::Buf(10)),
                ("p_dsources", ParamVal::Buf(11)),
                ("p_dquery", ParamVal::Buf(12)),
                ("p_dstarts", ParamVal::Buf(13)),
                ("p_dbias", ParamVal::Buf(14)),
                ("p_dknown", ParamVal::Buf(15)),
                ("p_dstate", ParamVal::Buf(16)),
                ("p_danchor", ParamVal::Buf(17)),
                ("p_dweights", ParamVal::Buf(18)),
                ("p_rows", ParamVal::U32(ms_rows as u32)),
                ("p_cols", ParamVal::U32(ms_cols as u32)),
                ("p_weight_rows", ParamVal::U32(ms_wrows as u32)),
                ("p_eps", ParamVal::F32(eps)),
            ],
            vec![
                f32_bytes(&ms_src),
                f32_bytes(&ms_w),
                f32_bytes(&ms_q),
                f32_bytes(&ms_st),
                f32_bytes(&ms_bias),
                f32_bytes(&ms_kn),
                f32_bytes(&ms_val),
                f32_bytes(&ms_state),
                f32_bytes(&ms_anch),
                f32_bytes(&ms_dout),
                f32_bytes(&ms_dstr),
                vec![0u8; ms_rows * ms_exp_n * ms_cols * 4],
                vec![0u8; ms_g * ms_r * ms_cols * 4],
                vec![0u8; ms_rows * ms_n * 4],
                vec![0u8; ms_g * ms_r * ms_n * ms_cols * 4],
                vec![0u8; ms_rows * ms_n * 4],
                vec![0u8; ms_rows * ms_cols * 4],
                vec![0u8; ms_rows * ms_cols * 4],
                vec![0u8; ms_rows * ms_r * 4],
            ],
        );

        let eval_tbl = |src: &[f64], w: &[f64], q: &[f64], st: &[f64], bias: &[f64], kn: &[f64], state: &[f64], anch: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut out = vec![0.0f64; ms_rows * ms_cols];
            let mut sout = vec![0.0f64; ms_rows * ms_cols];
            let per = ms_rows / ms_wrows;
            let fac = (ms_cols as f64).sqrt().recip();
            for row in 0..ms_rows {
                let wr = row / per;
                let mut v = vec![vec![0.0f64; ms_cols]; ms_n];
                for s in 0..ms_exp_n {
                    for c in 0..ms_cols {
                        v[s][c] = src[(row * ms_exp_n + s) * ms_cols + c];
                    }
                }
                for c in 0..ms_cols {
                    v[ms_n - 1][c] = state[row * ms_cols + c] - anch[row * ms_cols + c];
                }
                let mut q_row = vec![0.0f64; ms_cols];
                for k in 0..ms_r {
                    let wk = w[wr * ms_r + k];
                    for c in 0..ms_cols {
                        q_row[c] += wk * q[k * ms_cols + c];
                    }
                }
                let mut scores = vec![f64::NEG_INFINITY; ms_n];
                let mut vcnt = 0.0f64;
                for s in 0..ms_n {
                    if ms_val[s] > 0.0 {
                        vcnt += 1.0;
                        let sq: f64 = v[s].iter().map(|x| x * x).sum();
                        let inv = (sq / ms_cols as f64 + f64::from(eps)).sqrt().recip();
                        let dot: f64 = (0..ms_cols).map(|c| v[s][c] * q_row[c]).sum();
                        let kn_eff: f64 = (0..ms_r).map(|k| w[wr * ms_r + k] * kn[k * ms_n + s]).sum();
                        scores[s] = dot * inv * fac + kn_eff;
                    }
                }
                let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&sc| (sc - mx).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                let shares: Vec<f64> = exps.iter().map(|&e| e * vcnt / sum_e).collect();
                for c in 0..ms_cols {
                    let mut dep = 0.0f64;
                    let mut sv = 0.0f64;
                    for s in 0..ms_n {
                        let b_eff: f64 = (0..ms_r).map(|k| w[wr * ms_r + k] * bias[(k * ms_n + s) * ms_cols + c]).sum();
                        dep += (shares[s] * (st[s] + b_eff) - st[s]) * v[s][c];
                        sv += st[s] * v[s][c];
                    }
                    out[row * ms_cols + c] = state[row * ms_cols + c] + dep;
                    sout[row * ms_cols + c] = sv;
                }
            }
            (out, sout)
        };
        let to64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
        let (s64, w64, q64, st64, b64, k64, ste64, a64) = (
            to64(&ms_src), to64(&ms_w), to64(&ms_q), to64(&ms_st),
            to64(&ms_bias), to64(&ms_kn), to64(&ms_state), to64(&ms_anch),
        );
        let (want_o, want_s) = eval_tbl(&s64, &w64, &q64, &st64, &b64, &k64, &ste64, &a64);
        let got_o = read_f32s(&f_res.buffers[9]);
        let got_s = read_f32s(&f_res.buffers[10]);
        for i in 0..ms_rows * ms_cols {
            assert!((f64::from(got_o[i]) - want_o[i]).abs() < 1e-4, "tbl fwd out[{i}]");
            assert!((f64::from(got_s[i]) - want_s[i]).abs() < 1e-4, "tbl fwd str[{i}]");
        }
        // Check backward VJP across ALL 8 inputs, including ZERO-WEIGHT knots in `w`!
        let g_dsrc = read_f32s(&b_res.buffers[11]);
        let g_dq_parts = read_f32s(&b_res.buffers[12]);
        let g_dst_rows = read_f32s(&b_res.buffers[13]);
        let g_db_parts = read_f32s(&b_res.buffers[14]);
        let g_dscore = read_f32s(&b_res.buffers[15]);
        let g_dstate = read_f32s(&b_res.buffers[16]);
        let g_danch = read_f32s(&b_res.buffers[17]);
        let g_dw_rows = read_f32s(&b_res.buffers[18]);
        let mut g_dq = vec![0.0f64; ms_r * ms_cols];
        let mut g_db = vec![0.0f64; ms_r * ms_n * ms_cols];
        for g in 0..ms_g {
            for i in 0..ms_r * ms_cols {
                g_dq[i] += f64::from(g_dq_parts[g * ms_r * ms_cols + i]);
            }
            for i in 0..ms_r * ms_n * ms_cols {
                g_db[i] += f64::from(g_db_parts[g * ms_r * ms_n * ms_cols + i]);
            }
        }
        let mut g_st = vec![0.0f64; ms_n];
        let mut g_kn = vec![0.0f64; ms_r * ms_n];
        let mut g_w = vec![0.0f64; ms_wrows * ms_r];
        let per = ms_rows / ms_wrows;
        for row in 0..ms_rows {
            let wr = row / per;
            for s in 0..ms_n {
                g_st[s] += f64::from(g_dst_rows[row * ms_n + s]);
                let dsc = f64::from(g_dscore[row * ms_n + s]);
                for k in 0..ms_r {
                    g_kn[k * ms_n + s] += w64[wr * ms_r + k] * dsc;
                }
            }
            for k in 0..ms_r {
                g_w[wr * ms_r + k] += f64::from(g_dw_rows[row * ms_r + k]);
            }
        }
        let pert = |n: usize, seed: usize| -> Vec<f64> {
            (0..n).map(|i| (((i * 37 + seed * 19) % 23) as f64 - 11.0) * 0.1).collect()
        };
        let (ps, pw, pq, pst, pb, pk, pste, pa) = (
            pert(s64.len(), 1), pert(w64.len(), 2), pert(q64.len(), 3), pert(st64.len(), 4),
            pert(b64.len(), 5), pert(k64.len(), 6), pert(ste64.len(), 7), pert(a64.len(), 8),
        );
        let loss_at = |h: f64| -> f64 {
            let add = |a: &[f64], d: &[f64]| -> Vec<f64> { a.iter().zip(d).map(|(&x, &dx)| x + h * dx).collect() };
            let (o, s) = eval_tbl(
                &add(&s64, &ps), &add(&w64, &pw), &add(&q64, &pq), &add(&st64, &pst),
                &add(&b64, &pb), &add(&k64, &pk), &add(&ste64, &pste), &add(&a64, &pa),
            );
            o.iter().zip(&ms_dout).map(|(&x, &g)| x * f64::from(g)).sum::<f64>()
                + s.iter().zip(&ms_dstr).map(|(&x, &g)| x * f64::from(g)).sum::<f64>()
        };
        let fd_all = (loss_at(1e-6) - loss_at(-1e-6)) / 2e-6;
        let dot32 = |g: &[f32], p: &[f64]| -> f64 { g.iter().zip(p).map(|(&x, &y)| f64::from(x) * y).sum() };
        let dot64 = |g: &[f64], p: &[f64]| -> f64 { g.iter().zip(p).map(|(&x, &y)| x * y).sum() };
        let got_all = dot32(&g_dsrc, &ps)
            + dot64(&g_w, &pw)
            + dot64(&g_dq, &pq)
            + dot64(&g_st, &pst)
            + dot64(&g_db, &pb)
            + dot64(&g_kn, &pk)
            + dot32(&g_dstate, &pste)
            + dot32(&g_danch, &pa);
        let rel = (got_all - fd_all).abs() / fd_all.abs().max(1.0);
        assert!(rel < 2e-4, "table-folded mixed_sources VJP mismatch: got={got_all} fd={fd_all} rel={rel}");
        // Specifically prove a ZERO-weight knot (knot 2, w==0 everywhere) gets exact non-zero d_weights!
        let loss_w2 = |h: f64| -> f64 {
            let mut w_mod = w64.clone();
            w_mod[2] += h;
            let (o, s) = eval_tbl(&s64, &w_mod, &q64, &st64, &b64, &k64, &ste64, &a64);
            o.iter().zip(&ms_dout).map(|(&x, &g)| x * f64::from(g)).sum::<f64>()
                + s.iter().zip(&ms_dstr).map(|(&x, &g)| x * f64::from(g)).sum::<f64>()
        };
        let fd_w2 = (loss_w2(1e-6) - loss_w2(-1e-6)) / 2e-6;
        assert!(fd_w2.abs() > 1e-4, "test setup must give non-zero gradient on zero knot 2");
        assert!((g_w[2] - fd_w2).abs() < 2e-4, "zero-weight knot 2 d_weights mismatch: got={} fd={fd_w2}", g_w[2]);

        // 5. MhcStreamMix forward with `emit_squares=true` computes exact rounded-before-square
        //    sum of squares across all streams and columns in one pass.
        let sm_rows = 2usize;
        let sm_cols = 32usize;
        let sm_s = 4usize;
        let sm_in: Vec<f32> = (0..sm_rows * sm_s * sm_cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 3) % 29) as f32 - 14.0) * 0.1)))
            .collect();
        let sm_mix: Vec<f32> = (0..sm_rows * sm_s * sm_s)
            .map(|i| if (i % (sm_s * sm_s)) / sm_s == (i % sm_s) { 0.75 } else { 0.08 })
            .collect();
        let sm_rate: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25];
        let sm_br: Vec<f32> = (0..sm_rows * sm_cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 5) % 19) as f32 - 9.0) * 0.15)))
            .collect();
        let k_sm = emit_mhc_stream_mix_ptx_with_options(
            MhcStreamMixSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                branch_dtype: ReductionIoDType::Bf16,
                kind: StreamMixKind::MhcResidualMix,
                streams: sm_s as u32,
                backward: false,
                uses_pdl: false,
                threads_per_block: 32,
                row_width_hint: sm_cols as u32,
            },
            MhcStreamMixOptions { emit_squares: true },
            facts,
        )
        .unwrap();
        let sm_res = run_ptx_grid(
            &k_sm.ptx_text,
            [sm_rows as u32, 1],
            k_sm.threads_per_block,
            k_sm.smem_bytes,
            &[
                ("p_lanes", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_squares", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(sm_rows as u32)),
                ("p_cols", ParamVal::U32(sm_cols as u32)),
            ],
            vec![
                bf16_bytes(&sm_in),
                f32_bytes(&sm_mix),
                f32_bytes(&sm_rate),
                bf16_bytes(&sm_br),
                vec![0u8; sm_rows * sm_s * sm_cols * 2],
                vec![0u8; sm_rows * 4],
            ],
        );
        let sm_out = read_bf16s(&sm_res.buffers[4]);
        let sm_sq = read_f32s(&sm_res.buffers[5]);
        for r in 0..sm_rows {
            let mut exp_sq = 0.0f64;
            for s in 0..sm_s {
                for c in 0..sm_cols {
                    let v = f64::from(sm_out[(r * sm_s + s) * sm_cols + c]);
                    exp_sq += v * v;
                }
            }
            assert!(
                (f64::from(sm_sq[r]) - exp_sq).abs() < 1e-3,
                "mhc_stream_mix emit_squares[{r}] mismatch: got={} exp={exp_sq}",
                sm_sq[r]
            );
        }
    }

    #[test]
    fn vectorized_norm_fwd_bwd_fp8_mixed_and_mhc_collapsed_parity() {
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let eps = 1e-6f32;

        // 1. Mixed-dtype F32 -> BF16 RowNorm forward (vectorized v2.b32 store + scalar tail).
        for cols in [128usize, 131] {
            let rows = 2usize;
            let x: Vec<f32> = (0..rows * cols).map(|i| ((i % 29) as f32 - 14.0) * 0.13).collect();
            let w: Vec<f32> = (0..cols).map(|i| 0.7 + ((i % 11) as f32) * 0.05).collect();
            let spec = RowNormSpec {
                accurate: true,
                threads_per_block: 64,
                row_width_hint: 512,
                ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::F32)
            };
            let ops = RowNormOperands {
                out_dtype: Some(ReductionIoDType::Bf16),
                weight_dtype: Some(ReductionIoDType::Bf16),
                ..Default::default()
            };
            let k = emit_row_norm_fwd_ptx_with_operands(spec, ops, b200).unwrap();
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_y", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(eps)),
                ],
                vec![f32_bytes(&x), vec![0u8; rows * cols * 2], vec![0u8; rows * 4], bf16_bytes(&w)],
            );
            let y_got = read_bf16s(&res.buffers[1]);
            for r in 0..rows {
                let msq: f64 = x[r * cols..(r + 1) * cols].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
                    / (cols as f64)
                    + f64::from(eps);
                let inv = 1.0 / msq.sqrt();
                for c in 0..cols {
                    let wq = f64::from(bf16_to_f32(f32_to_bf16(w[c])));
                    let exp = bf16_to_f32(f32_to_bf16((f64::from(x[r * cols + c]) * inv * wq) as f32));
                    let got = y_got[r * cols + c];
                    assert!((got - exp).abs() <= 1e-2, "mixed F32->BF16 cols={cols} ({r},{c}): got={got} exp={exp}");
                }
            }
        }

        // 2. FP8 RowNorm forward (vectorized v2.b32 store on D=128 + scalar tail on D=131).
        for cols in [128usize, 131] {
            let rows = 2usize;
            let x: Vec<f32> = (0..rows * cols).map(|i| ((i % 23) as f32 - 11.0) * 0.17).collect();
            let w: Vec<f32> = (0..cols).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
            let spec = RowNormSpec {
                epilogue: RowNormEpilogue::RowQuantizeFp8E4M3,
                accurate: true,
                threads_per_block: 64,
                row_width_hint: cols as u32,
                ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
            };
            let k = emit_row_norm_fwd_ptx_with_facts(spec, b200).unwrap();
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_y", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_scale_out", ParamVal::Buf(3)),
                    ("p_w", ParamVal::Buf(4)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(eps)),
                ],
                vec![bf16_bytes(&x), vec![0u8; rows * cols], vec![0u8; rows * 4], vec![0u8; rows * 4], bf16_bytes(&w)],
            );
            let scales = read_f32s(&res.buffers[3]);
            for r in 0..rows {
                let xq: Vec<f64> = x[r * cols..(r + 1) * cols].iter().map(|&v| f64::from(bf16_to_f32(f32_to_bf16(v)))).collect();
                let msq: f64 = xq.iter().map(|&v| v * v).sum::<f64>() / (cols as f64) + f64::from(eps);
                let inv = 1.0 / msq.sqrt();
                let ys: Vec<f64> = (0..cols)
                    .map(|c| xq[c] * inv * f64::from(bf16_to_f32(f32_to_bf16(w[c]))))
                    .collect();
                let absmax = ys.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-12);
                let exp_scale = (absmax / 448.0) as f32;
                assert!((scales[r] - exp_scale).abs() <= 1e-4, "fp8 scale[{r}] cols={cols}: got={} exp={exp_scale}", scales[r]);
                for c in 0..cols {
                    let got_val = e4m3fn_to_f32(res.buffers[1][r * cols + c]) * scales[r];
                    let exp_val = e4m3fn_to_f32(f32_to_e4m3fn_satfinite((ys[c] / f64::from(exp_scale)) as f32)) * exp_scale;
                    assert!((got_val - exp_val).abs() <= 0.15, "fp8 cols={cols} ({r},{c}): got={got_val} exp={exp_val}");
                }
            }
        }

        // 3. RowNorm backward Tier A (1-warp D=128 QK-norm), Tier B (single-chunk D=512), and Tier C (multi-chunk D=640 on 64 threads).
        for (cols, threads, rows) in [(128usize, 32u32, 4usize), (512, 64, 2), (640, 64, 2)] {
            let x: Vec<f32> = (0..rows * cols).map(|i| ((i % 19) as f32 - 9.0) * 0.11).collect();
            let dy: Vec<f32> = (0..rows * cols).map(|i| ((i % 17) as f32 - 8.0) * 0.09).collect();
            let w: Vec<f32> = (0..cols).map(|i| 0.75 + ((i % 9) as f32) * 0.05).collect();
            let msq: Vec<f32> = (0..rows)
                .map(|r| {
                    let s: f64 = x[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&v| {
                            let q = f64::from(bf16_to_f32(f32_to_bf16(v)));
                            q * q
                        })
                        .sum();
                    (s / (cols as f64) + f64::from(eps)) as f32
                })
                .collect();
            let spec = RowNormSpec {
                accurate: true,
                threads_per_block: threads,
                row_width_hint: cols as u32,
                ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::Bf16)
            };
            let k = emit_row_norm_bwd_ptx_with_facts(spec, b200).unwrap();
            let ctas = 2u32;
            let res = run_ptx_grid(
                &k.ptx_text,
                [ctas, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_dy", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_dx", ParamVal::Buf(4)),
                    ("p_dw", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    bf16_bytes(&x),
                    bf16_bytes(&dy),
                    f32_bytes(&msq),
                    bf16_bytes(&w),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; (ctas as usize) * cols * 4],
                ],
            );
            let dx_got = read_bf16s(&res.buffers[4]);
            let dw_partials = read_f32s(&res.buffers[5]);
            let mut exp_dw = vec![0.0f64; cols];
            for r in 0..rows {
                let inv = 1.0 / f64::from(msq[r]).sqrt();
                let mut dot = 0.0f64;
                for c in 0..cols {
                    let xv = f64::from(bf16_to_f32(f32_to_bf16(x[r * cols + c])));
                    let dyv = f64::from(bf16_to_f32(f32_to_bf16(dy[r * cols + c])));
                    let wv = f64::from(bf16_to_f32(f32_to_bf16(w[c])));
                    dot += dyv * wv * xv * inv;
                    exp_dw[c] += dyv * xv * inv;
                }
                let corr = -0.5 * dot / (f64::from(msq[r]) * (cols as f64));
                for c in 0..cols {
                    let xv = f64::from(bf16_to_f32(f32_to_bf16(x[r * cols + c])));
                    let dyv = f64::from(bf16_to_f32(f32_to_bf16(dy[r * cols + c])));
                    let wv = f64::from(bf16_to_f32(f32_to_bf16(w[c])));
                    let exp_dx = bf16_to_f32(f32_to_bf16((dyv * wv * inv + 2.0 * xv * corr) as f32));
                    let got = dx_got[r * cols + c];
                    assert!((got - exp_dx).abs() <= 2e-2, "bwd cols={cols} thr={threads} ({r},{c}): got={got} exp={exp_dx}");
                }
            }
            for c in 0..cols {
                let got_dw: f64 = (0..ctas as usize).map(|g| f64::from(dw_partials[g * cols + c])).sum();
                assert!((got_dw - exp_dw[c]).abs() <= 5e-3, "bwd dw cols={cols} thr={threads} c={c}: got={got_dw} exp={}", exp_dw[c]);
            }
        }

        // 4. 4-stream MhcCollapsedNorm fwd & bwd (D=128 vectorized v4 + D=131 scalar tail, weighted + dread).
        for cols in [128usize, 131] {
            let rows = 2usize;
            let s_cnt = 4usize;
            let streams: Vec<f32> = (0..rows * s_cnt * cols).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
            let pre: Vec<f32> = (0..rows * s_cnt).map(|i| 0.2 + ((i % 5) as f32) * 0.1).collect();
            let w: Vec<f32> = (0..cols).map(|i| 0.8 + ((i % 7) as f32) * 0.04).collect();
            let dy: Vec<f32> = (0..rows * cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
            let dread: Vec<f32> = (0..rows * cols).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();

            let fwd_spec = MhcCollapsedNormSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::Bf16,
                streams: s_cnt as u32,
                backward: false,
                has_weight: true,
                weight_offset: false,
                after_cast: false,
                has_read_cotangent: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 64,
                row_width_hint: cols as u32,
            };
            let kf = emit_mhc_collapsed_norm_ptx_with_facts(fwd_spec, b200).unwrap();
            let rf = run_ptx_grid(
                &kf.ptx_text,
                [rows as u32, 1],
                kf.threads_per_block,
                kf.smem_bytes,
                &[
                    ("p_streams", ParamVal::Buf(0)),
                    ("p_pre", ParamVal::Buf(1)),
                    ("p_w", ParamVal::Buf(2)),
                    ("p_y", ParamVal::Buf(3)),
                    ("p_read", ParamVal::Buf(4)),
                    ("p_msq", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(eps)),
                ],
                vec![
                    bf16_bytes(&streams),
                    f32_bytes(&pre),
                    bf16_bytes(&w),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * 4],
                ],
            );
            let y_got = read_bf16s(&rf.buffers[3]);
            let read_got = read_bf16s(&rf.buffers[4]);
            let msq_got = read_f32s(&rf.buffers[5]);

            let bwd_spec = MhcCollapsedNormSpec {
                backward: true,
                has_read_cotangent: true,
                ..fwd_spec
            };
            let kb = emit_mhc_collapsed_norm_ptx_with_facts(bwd_spec, b200).unwrap();
            let rb = run_ptx_grid(
                &kb.ptx_text,
                [rows as u32, 1],
                kb.threads_per_block,
                kb.smem_bytes,
                &[
                    ("p_streams", ParamVal::Buf(0)),
                    ("p_pre", ParamVal::Buf(1)),
                    ("p_w", ParamVal::Buf(2)),
                    ("p_dy", ParamVal::Buf(3)),
                    ("p_msq", ParamVal::Buf(4)),
                    ("p_dread", ParamVal::Buf(5)),
                    ("p_dstreams", ParamVal::Buf(6)),
                    ("p_dpre", ParamVal::Buf(7)),
                    ("p_dw", ParamVal::Buf(8)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    bf16_bytes(&streams),
                    f32_bytes(&pre),
                    bf16_bytes(&w),
                    bf16_bytes(&dy),
                    f32_bytes(&msq_got),
                    bf16_bytes(&dread),
                    vec![0u8; rows * s_cnt * cols * 2],
                    vec![0u8; rows * s_cnt * 4],
                    vec![0u8; rows * cols * 4],
                ],
            );
            let dst_got = read_bf16s(&rb.buffers[6]);
            let dpre_got = read_f32s(&rb.buffers[7]);
            let dw_got = read_f32s(&rb.buffers[8]);

            let mut exp_dw = vec![0.0f64; cols];
            for r in 0..rows {
                let mut read_r = vec![0.0f64; cols];
                for c in 0..cols {
                    let mut acc = 0.0f64;
                    for s in 0..s_cnt {
                        let sv = f64::from(bf16_to_f32(f32_to_bf16(streams[(r * s_cnt + s) * cols + c])));
                        acc += f64::from(pre[r * s_cnt + s]) * sv;
                    }
                    let rq = f64::from(bf16_to_f32(f32_to_bf16(acc as f32)));
                    read_r[c] = rq;
                    assert!((f64::from(read_got[r * cols + c]) - rq).abs() <= 1e-2);
                }
                let msq = read_r.iter().map(|&v| v * v).sum::<f64>() / (cols as f64) + f64::from(eps);
                let inv = 1.0 / msq.sqrt();
                assert!((f64::from(msq_got[r]) - msq).abs() <= 1e-4);
                let mut dot = 0.0f64;
                for c in 0..cols {
                    let wv = f64::from(bf16_to_f32(f32_to_bf16(w[c])));
                    let yexp = bf16_to_f32(f32_to_bf16((read_r[c] * inv * wv) as f32));
                    assert!((y_got[r * cols + c] - yexp).abs() <= 2e-2);
                    let dyv = f64::from(bf16_to_f32(f32_to_bf16(dy[r * cols + c])));
                    dot += dyv * wv * read_r[c] * inv;
                    exp_dw[c] += dyv * read_r[c] * inv;
                }
                let corr = -0.5 * dot / (msq * (cols as f64));
                let mut exp_dpre = [0.0f64; 4];
                for c in 0..cols {
                    let wv = f64::from(bf16_to_f32(f32_to_bf16(w[c])));
                    let dyv = f64::from(bf16_to_f32(f32_to_bf16(dy[r * cols + c])));
                    let dr = f64::from(bf16_to_f32(f32_to_bf16(dread[r * cols + c])));
                    let dx = dyv * wv * inv + 2.0 * read_r[c] * corr + dr;
                    for s in 0..s_cnt {
                        let sv = f64::from(bf16_to_f32(f32_to_bf16(streams[(r * s_cnt + s) * cols + c])));
                        exp_dpre[s] += sv * dx;
                        let exp_ds = bf16_to_f32(f32_to_bf16((f64::from(pre[r * s_cnt + s]) * dx) as f32));
                        let got_ds = dst_got[(r * s_cnt + s) * cols + c];
                        assert!((got_ds - exp_ds).abs() <= 2e-2, "mhc bwd cols={cols} ({r},{s},{c}): got={got_ds} exp={exp_ds}");
                    }
                }
                for s in 0..s_cnt {
                    assert!((f64::from(dpre_got[r * s_cnt + s]) - exp_dpre[s]).abs() <= 1e-2);
                }
            }
            for c in 0..cols {
                let got_dw: f64 = (0..rows).map(|r| f64::from(dw_got[r * cols + c])).sum();
                assert!((got_dw - exp_dw[c]).abs() <= 5e-3);
            }
        }

        // 5. GMEM partial-accumulator ordering witness (`row_width_hint = 0`, `stage_cap == 0`,
        //    1-warp F32 RMSNorm bwd at `cols = 132` and `cols = 129`, 2 persistent rows on 1 CTA).
        for cols in [132usize, 129] {
            let rows = 2usize;
            let x: Vec<f32> = (0..rows * cols).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
            let dy: Vec<f32> = (0..rows * cols).map(|i| ((i % 11) as f32 - 5.0) * 0.15).collect();
            let w: Vec<f32> = (0..cols).map(|i| 0.9 + ((i % 5) as f32) * 0.05).collect();
            let msq: Vec<f32> = (0..rows)
                .map(|r| {
                    let s: f64 = x[r * cols..(r + 1) * cols].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    (s / (cols as f64) + f64::from(eps)) as f32
                })
                .collect();
            let spec = RowNormSpec {
                accurate: true,
                threads_per_block: 32,
                ..base_rms_spec(TargetSm::Sm100a, ReductionIoDType::F32)
            };
            let k = emit_row_norm_bwd_ptx_with_facts(spec, b200).unwrap();
            let res = run_ptx_grid(
                &k.ptx_text,
                [1, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_dy", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_dx", ParamVal::Buf(4)),
                    ("p_dw", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    f32_bytes(&x),
                    f32_bytes(&dy),
                    f32_bytes(&msq),
                    f32_bytes(&w),
                    vec![0u8; rows * cols * 4],
                    vec![0u8; cols * 4],
                ],
            );
            let dw_got = read_f32s(&res.buffers[5]);
            for c in 0..cols {
                let mut exp_dw = 0.0f64;
                for r in 0..rows {
                    let inv = 1.0 / f64::from(msq[r]).sqrt();
                    exp_dw += f64::from(dy[r * cols + c]) * f64::from(x[r * cols + c]) * inv;
                }
                assert!((f64::from(dw_got[c]) - exp_dw).abs() <= 1e-4, "gmem partial cols={cols} c={c}: got={} exp={exp_dw}", dw_got[c]);
            }
        }

        // 6. mHC `weight_first` discontinuous-slope parity witness: F32 `read=3, w=7, msq=9`
        //    gives `(read * w) * (1/3) == 7.0`, whereas `read * ((1/3) * w) == nextafter(7.0, +inf)`.
        //    Forward & backward epilogue hooks with threshold `y_pre > 7.0` must both evaluate `false`.
        {
            use crate::codegen::hooks::{Builder, Compare, Dtype as HookDtype};

            let thresh_slope = {
                let mut b = Builder::new(1);
                let y = b.lane(0).unwrap();
                let seven = b.constant(7.0).unwrap();
                let zero = b.constant(0.0).unwrap();
                let one = b.constant(1.0).unwrap();
                let gt = b.compare(Compare::Gt, y, seven).unwrap();
                let sel = b.select(gt, one, zero).unwrap();
                b.output(sel, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let cols = 4usize;
            let opts = MhcCollapsedOptions {
                weight_first: true,
                ..Default::default()
            };
            let base = MhcCollapsedNormSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: ReductionIoDType::F32,
                streams: 1,
                backward: false,
                has_weight: true,
                weight_offset: false,
                after_cast: false,
                has_read_cotangent: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 32,
                row_width_hint: 4,
            };
            let kf = emit_mhc_collapsed_norm_ptx_with_options(
                base,
                opts,
                CollapsedHooks { epilogue: Some(&thresh_slope), ..Default::default() },
                b200,
            )
            .unwrap();
            let kb = emit_mhc_collapsed_norm_ptx_with_options(
                MhcCollapsedNormSpec { backward: true, ..base },
                opts,
                CollapsedHooks { epilogue: Some(&thresh_slope), ..Default::default() },
                b200,
            )
            .unwrap();
            let rf = run_ptx_grid(
                &kf.ptx_text,
                [1, 1],
                kf.threads_per_block,
                kf.smem_bytes,
                &[
                    ("p_streams", ParamVal::Buf(0)),
                    ("p_pre", ParamVal::Buf(1)),
                    ("p_w", ParamVal::Buf(2)),
                    ("p_y", ParamVal::Buf(3)),
                    ("p_read", ParamVal::Buf(4)),
                    ("p_msq", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(0.0)),
                ],
                vec![
                    f32_bytes(&[3.0; 4]),
                    f32_bytes(&[1.0]),
                    f32_bytes(&[7.0; 4]),
                    vec![0u8; 16],
                    vec![0u8; 16],
                    vec![0u8; 4],
                ],
            );
            assert_eq!(read_f32s(&rf.buffers[3]), vec![0.0; 4], "fwd weight_first (3*7)*(1/3) must equal 7.0");
            let rb = run_ptx_grid(
                &kb.ptx_text,
                [1, 1],
                kb.threads_per_block,
                kb.smem_bytes,
                &[
                    ("p_streams", ParamVal::Buf(0)),
                    ("p_pre", ParamVal::Buf(1)),
                    ("p_w", ParamVal::Buf(2)),
                    ("p_dy", ParamVal::Buf(3)),
                    ("p_msq", ParamVal::Buf(4)),
                    ("p_dstreams", ParamVal::Buf(5)),
                    ("p_dpre", ParamVal::Buf(6)),
                    ("p_dw", ParamVal::Buf(7)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    f32_bytes(&[3.0; 4]),
                    f32_bytes(&[1.0]),
                    f32_bytes(&[7.0; 4]),
                    f32_bytes(&[1.0; 4]),
                    f32_bytes(&[9.0]),
                    vec![0u8; 16],
                    vec![0u8; 4],
                    vec![0u8; 16],
                ],
            );
            assert_eq!(read_f32s(&rb.buffers[7]), vec![0.0; 4], "bwd weight_first hook must reconstruct (3*7)*(1/3) == 7.0, giving 0 slope");
        }
    }

    #[test]
    fn multi_warp_wpr_row_norm_bwd_matches_f64_across_gated_bias_and_period() {
        let sm90 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. Gated RMSNorm (BF16 io/gate, F32 weight, GateAfter SiLU, C=128, R=19 non-multiple of
        //    ctas*warps=8) on H100: multi-warp `_wpr4` must match single-warp and exact f64.
        let r_g = 19usize;
        let c_g = 128usize;
        let ctas_g = 2u32;
        let eps = 1e-6f64;
        let spec_g = RowNormSpec {
            gate_form: GateForm::GateAfter,
            threads_per_block: 128,
            row_width_hint: c_g as u32,
            ..base_rms_spec(TargetSm::Sm90a, ReductionIoDType::Bf16)
        };
        let ops_g = RowNormOperands { weight_dtype: Some(ReductionIoDType::F32), ..Default::default() };
        let kb_wpr4 = emit_row_norm_bwd_ptx_with_operands(spec_g, ops_g, sm90).unwrap();

        // Exercise matched width (C=128 fast register path), narrow dynamic width (C=96 per-warp
        // SMEM path), and wide dynamic width (C=192 warp-0 GMEM path) on the SAME hint=128 kernel,
        // validating all three against an independent f64 oracle on BF16-rounded inputs.
        for c_run in [c_g, 96usize, 192usize] {
            let x_raw: Vec<f32> = (0..r_g * c_run).map(|i| ((i as f32) * 0.13).sin() * 1.3).collect();
            let dy_raw: Vec<f32> = (0..r_g * c_run).map(|i| ((i as f32) * 0.19 + 0.4).cos() * 0.9).collect();
            let g_raw: Vec<f32> = (0..r_g * c_run).map(|i| ((i as f32) * 0.07 - 0.3).sin() * 2.0).collect();
            let x_b = bf16_bytes(&x_raw);
            let dy_b = bf16_bytes(&dy_raw);
            let g_b = bf16_bytes(&g_raw);
            let x_q = read_bf16s(&x_b);
            let dy_q = read_bf16s(&dy_b);
            let g_q = read_bf16s(&g_b);
            let w_f32: Vec<f32> = (0..c_run).map(|j| 0.75 + 0.5 * ((j as f32) * 0.11).cos()).collect();
            let msq_g: Vec<f32> = (0..r_g)
                .map(|r| {
                    let s: f64 = x_q[r * c_run..(r + 1) * c_run].iter().map(|&v| (v as f64) * (v as f64)).sum();
                    (s / (c_run as f64) + eps) as f32
                })
                .collect();
            let res4 = run_ptx_grid(
                &kb_wpr4.ptx_text,
                [ctas_g, 1],
                kb_wpr4.threads_per_block,
                kb_wpr4.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_dy", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_gate", ParamVal::Buf(4)),
                    ("p_dx", ParamVal::Buf(5)),
                    ("p_dgate", ParamVal::Buf(6)),
                    ("p_dw", ParamVal::Buf(7)),
                    ("p_rows", ParamVal::U32(r_g as u32)),
                    ("p_cols", ParamVal::U32(c_run as u32)),
                ],
                vec![
                    x_b,
                    dy_b,
                    f32_bytes(&msq_g),
                    f32_bytes(&w_f32),
                    g_b,
                    vec![0xFFu8; r_g * c_run * 2],
                    vec![0xFFu8; r_g * c_run * 2],
                    vec![0xFFu8; (ctas_g as usize) * c_run * 4],
                ],
            );
            let got_dx = read_bf16s(&res4.buffers[5]);
            let got_dg = read_bf16s(&res4.buffers[6]);
            let dw_parts = read_f32s(&res4.buffers[7]);
            let mut exp_dw = vec![0.0f64; c_run];
            for r in 0..r_g {
                let msq = msq_g[r] as f64;
                let inv = 1.0 / msq.sqrt();
                let mut sum0 = 0.0f64;
                let mut m_row = vec![0.0f64; c_run];
                for j in 0..c_run {
                    let x = x_q[r * c_run + j] as f64;
                    let dy = dy_q[r * c_run + j] as f64;
                    let g = g_q[r * c_run + j] as f64;
                    let w = w_f32[j] as f64;
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let gact = g * sig;
                    let gslope = sig * (1.0 + g * (1.0 - sig));
                    let xhat = x * inv;
                    let exp_dg = dy * (xhat * w) * gslope;
                    let tol_dg = 2e-2 * exp_dg.abs().max(1.0);
                    assert!(
                        ((got_dg[r * c_run + j] as f64) - exp_dg).abs() < tol_dg,
                        "c={c_run} dgate[{r},{j}]: got {} exp {exp_dg}",
                        got_dg[r * c_run + j]
                    );
                    let dy_eff = dy * gact;
                    exp_dw[j] += dy_eff * xhat;
                    let m = dy_eff * w;
                    m_row[j] = m;
                    sum0 += m * xhat;
                }
                let corr = -sum0 / (msq * (c_run as f64));
                for j in 0..c_run {
                    let x = x_q[r * c_run + j] as f64;
                    let exp_dx = m_row[j] * inv + x * corr;
                    let tol_dx = 2e-2 * exp_dx.abs().max(1.0);
                    assert!(
                        ((got_dx[r * c_run + j] as f64) - exp_dx).abs() < tol_dx,
                        "c={c_run} dx[{r},{j}]: got {} exp {exp_dx}",
                        got_dx[r * c_run + j]
                    );
                }
            }
            for j in 0..c_run {
                let got_sum = (dw_parts[j] as f64) + (dw_parts[c_run + j] as f64);
                let tol_dw = 1e-2 * exp_dw[j].abs().max(1.0);
                assert!(
                    (got_sum - exp_dw[j]).abs() < tol_dw,
                    "c={c_run} dw[{j}]: got {got_sum} exp {}",
                    exp_dw[j]
                );
            }
        }

        // 2. LayerNorm (F32, has_weight + has_bias, weight_period=2, C=64, R=15, ctas=2)
        //    on B300: verifies single-barrier SMEM flush of both dw & db AND residue-preserving
        //    stride (`cta 0` accumulates even rows, `cta 1` accumulates odd rows).
        let r_l = 15usize;
        let c_l = 64usize;
        let ctas_l = 2u32;
        let spec_l = RowNormSpec {
            kind: RowNormKind::LayerNorm,
            has_bias: true,
            weight_period: 2,
            accurate: true,
            threads_per_block: 128,
            row_width_hint: c_l as u32,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::F32)
        };
        let kl = emit_row_norm_bwd_ptx_with_facts(spec_l, sm103).unwrap();
        let xl: Vec<f32> = (0..r_l * c_l).map(|i| ((i as f32) * 0.17).sin() * 1.4).collect();
        let dyl: Vec<f32> = (0..r_l * c_l).map(|i| ((i as f32) * 0.23 - 0.2).cos()).collect();
        let wl: Vec<f32> = (0..2 * c_l).map(|i| 0.6 + 0.4 * ((i as f32) * 0.09).sin()).collect();
        let mut meanl = vec![0f32; r_l];
        let mut varl = vec![0f32; r_l];
        for r in 0..r_l {
            let m: f64 = xl[r * c_l..(r + 1) * c_l].iter().map(|&v| v as f64).sum::<f64>() / (c_l as f64);
            let v: f64 = xl[r * c_l..(r + 1) * c_l]
                .iter()
                .map(|&x| {
                    let d = (x as f64) - m;
                    d * d
                })
                .sum::<f64>()
                / (c_l as f64)
                + eps;
            meanl[r] = m as f32;
            varl[r] = v as f32;
        }
        let rl = run_ptx_grid(
            &kl.ptx_text,
            [ctas_l, 1],
            kl.threads_per_block,
            kl.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_stat1", ParamVal::Buf(3)),
                ("p_w", ParamVal::Buf(4)),
                ("p_dx", ParamVal::Buf(5)),
                ("p_dw", ParamVal::Buf(6)),
                ("p_db", ParamVal::Buf(7)),
                ("p_rows", ParamVal::U32(r_l as u32)),
                ("p_cols", ParamVal::U32(c_l as u32)),
            ],
            vec![
                f32_bytes(&xl),
                f32_bytes(&dyl),
                f32_bytes(&meanl),
                f32_bytes(&varl),
                f32_bytes(&wl),
                vec![0xFFu8; r_l * c_l * 4],
                vec![0xFFu8; 2 * c_l * 4],
                vec![0xFFu8; 2 * c_l * 4],
            ],
        );
        let got_dx = read_f32s(&rl.buffers[5]);
        let got_dw = read_f32s(&rl.buffers[6]);
        let got_db = read_f32s(&rl.buffers[7]);
        let mut exp_dw = vec![0.0f64; 2 * c_l];
        let mut exp_db = vec![0.0f64; 2 * c_l];
        for r in 0..r_l {
            let res = r % 2;
            let inv = 1.0 / (varl[r] as f64).sqrt();
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            for j in 0..c_l {
                let xhat = ((xl[r * c_l + j] as f64) - (meanl[r] as f64)) * inv;
                let dy = dyl[r * c_l + j] as f64;
                let m = dy * (wl[res * c_l + j] as f64);
                s0 += m;
                s1 += m * xhat;
                exp_dw[res * c_l + j] += dy * xhat;
                exp_db[res * c_l + j] += dy;
            }
            for j in 0..c_l {
                let xhat = ((xl[r * c_l + j] as f64) - (meanl[r] as f64)) * inv;
                let m = (dyl[r * c_l + j] as f64) * (wl[res * c_l + j] as f64);
                let exp = (m - s0 / (c_l as f64) - xhat * (s1 / (c_l as f64))) * inv;
                assert!(
                    ((got_dx[r * c_l + j] as f64) - exp).abs() < 1e-4,
                    "ln dx[{r},{j}]: got {} exp {exp}",
                    got_dx[r * c_l + j]
                );
            }
        }
        for i in 0..2 * c_l {
            assert!(((got_dw[i] as f64) - exp_dw[i]).abs() < 1e-4, "ln dw[{i}]: got {} exp {}", got_dw[i], exp_dw[i]);
            assert!(((got_db[i] as f64) - exp_db[i]).abs() < 1e-4, "ln db[{i}]: got {} exp {}", got_db[i], exp_db[i]);
        }

        // 3. Unweighted single-warp C=256 F32 preserves the 1-warp 8-elem/lane WPR register path
        //    (only multi-warp WPR requires partial_rows > 0).
        let spec_unw = RowNormSpec {
            has_weight: false,
            threads_per_block: 32,
            row_width_hint: 256,
            ..base_rms_spec(TargetSm::Sm90a, ReductionIoDType::F32)
        };
        let unw_plan =
            super::norm::derive_row_norm_bwd_plan(spec_unw, RowNormPriceOpts::default(), sm90).unwrap();
        assert!(unw_plan.warp_per_row && unw_plan.wpr_multi_elems.is_none());
    }

    #[test]
    fn radix_topk_mask_output_unifies_pass4_across_aligned_and_tail_widths() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, run_ptx_grid};

        // 1. Large K=8192 `mask_output=true` with `has_keep=true` must emit and pass full
        //    protocol audit across Hopper/Blackwell (no unreachable duplicate scalar ballot loop).
        std::thread::scope(|scope| {
            let handles: Vec<_> = [TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a]
                .into_iter()
                .map(|sm| {
                    scope.spawn(move || {
                        let _ = emit_top_k_mask_ptx(TopKMaskSpec {
                            target_sm: sm,
                            io_dtype: ReductionIoDType::F32,
                            top_k: 8192,
                            emit_indices: false,
                            emit_values: false,
                            has_keep: true,
                            mask_output: true,
                            uses_pdl: false,
                            threads_per_block: 0,
                        })
                        .expect("radix top_k_mask k=8192 mask_output must pass audit");
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("radix top_k_mask k=8192 audit worker panicked");
            }
        });

        // 2. Behavioral PTX evaluation for 3-byte tail without `keep` (`cols=67, k=17`) and
        //    1-byte tail with `keep` (`cols=73, k=17`) under ties and `mask_output=true`.
        std::thread::scope(|scope| {
            let handles: Vec<_> = [(67usize, 17usize, false), (73usize, 17usize, true)]
                .into_iter()
                .map(|(cols, top_k, has_keep)| {
                    scope.spawn(move || {
                        let rows = 2usize;
                        let kern = emit_top_k_mask_ptx(TopKMaskSpec {
                            target_sm: TargetSm::Sm103a,
                            io_dtype: ReductionIoDType::F32,
                            top_k: top_k as u32,
                            emit_indices: false,
                            emit_values: false,
                            has_keep,
                            mask_output: true,
                            uses_pdl: false,
                            threads_per_block: 64,
                        })
                        .expect("radix top_k_mask behavioral witness must emit");
                        let mut logits = vec![0.0f32; rows * cols];
                        let mut keep = vec![1u8; rows * cols];
                        for r in 0..rows {
                            for c in 0..cols {
                                logits[r * cols + c] = match (c + r * 5) % 7 {
                                    0 => 5.0,
                                    1 => 2.0,
                                    2 => -1.5,
                                    3 => 2.0,
                                    4 => 0.0,
                                    5 => 5.0,
                                    _ => 1.0,
                                };
                                if has_keep && (c + r) % 9 == 0 {
                                    keep[r * cols + c] = 0;
                                }
                            }
                            logits[r * cols + cols - 1] = 5.0;
                            keep[r * cols + cols - 1] = 1;
                        }
                        let res = if has_keep {
                            run_ptx_grid(
                                &kern.ptx_text,
                                [rows as u32, 1],
                                kern.threads_per_block,
                                kern.smem_bytes,
                                &[
                                    ("p_logits", ParamVal::Buf(0)),
                                    ("p_keep", ParamVal::Buf(1)),
                                    ("p_masked", ParamVal::Buf(2)),
                                    ("p_rows", ParamVal::U32(rows as u32)),
                                    ("p_cols", ParamVal::U32(cols as u32)),
                                ],
                                vec![f32_bytes(&logits), keep.clone(), vec![0xAAu8; rows * cols]],
                            )
                        } else {
                            run_ptx_grid(
                                &kern.ptx_text,
                                [rows as u32, 1],
                                kern.threads_per_block,
                                kern.smem_bytes,
                                &[
                                    ("p_logits", ParamVal::Buf(0)),
                                    ("p_masked", ParamVal::Buf(1)),
                                    ("p_rows", ParamVal::U32(rows as u32)),
                                    ("p_cols", ParamVal::U32(cols as u32)),
                                ],
                                vec![f32_bytes(&logits), vec![0xAAu8; rows * cols]],
                            )
                        };
                        let got = &res.buffers[if has_keep { 2 } else { 1 }];
                        for r in 0..rows {
                            let mut eligible: Vec<(f32, usize)> = (0..cols)
                                .filter(|&c| !has_keep || keep[r * cols + c] != 0)
                                .map(|c| (logits[r * cols + c], c))
                                .collect();
                            eligible.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            let mut exp = vec![0u8; cols];
                            for &(_, c) in eligible.iter().take(top_k) {
                                exp[c] = 1;
                            }
                            assert_eq!(
                                &got[r * cols..(r + 1) * cols],
                                &exp[..],
                                "radix top_k_mask mismatch for cols={cols} k={top_k} has_keep={has_keep} row={r}"
                            );
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("radix_topk_mask worker panicked");
            }
        });
    }

    #[test]
    fn single_reg_row_norm_fwd_matches_staged_and_preserves_unaligned_staging() {
        use crate::codegen::hooks::{Builder, Dtype as HookDtype};
        use crate::codegen::rows::norm::{RowNormPriceOpts, derive_row_norm_fwd_plan};

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        // 384 BF16 cols = 768 B (> 512 B warp-per-row cap), <= 64 * 8 = 512 cols, 8-aligned.
        let base_spec = RowNormSpec {
            residual: ResidualMode::Injected,
            weight_period: 4,
            inject_group_size: 4,
            weight_offset: true,
            threads_per_block: 64,
            row_width_hint: 384,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
        };
        let fwd_plan = derive_row_norm_fwd_plan(base_spec, RowNormPriceOpts::default(), facts).unwrap();
        assert!(!fwd_plan.warp_per_row);
        assert!(fwd_plan.single_reg_at_cols(384));
        assert_eq!(fwd_plan.launch.stage_smem_bytes, 0);
        assert_eq!(fwd_plan.launch.total_smem_bytes, 128);
        assert_eq!(fwd_plan.launch.cache_tier, RowCacheTier::Streaming);

        // Unaligned static width (385 BF16 cols) cannot take `%p_single`: must keep staging SMEM.
        let unaligned_spec = RowNormSpec { row_width_hint: 385, ..base_spec };
        let unaligned_plan = derive_row_norm_fwd_plan(unaligned_spec, RowNormPriceOpts::default(), facts).unwrap();
        assert!(!unaligned_plan.single_reg_at_cols(385));
        assert!(unaligned_plan.launch.stage_smem_bytes >= 385 * 2);
        assert!(unaligned_plan.smem_staged_at_cols(unaligned_spec, 385));
        assert!(!unaligned_plan.smem_staged_at_cols(unaligned_spec, 520));

        // Accurate RMSNorm stays eligible for single-reg; accurate LayerNorm keeps staging for centered variance.
        let acc_rms = derive_row_norm_fwd_plan(
            RowNormSpec { accurate: true, ..base_spec },
            RowNormPriceOpts::default(),
            facts,
        )
        .unwrap();
        assert!(acc_rms.single_reg_at_cols(384));
        assert_eq!(acc_rms.launch.stage_smem_bytes, 0);
        assert_eq!(acc_rms.launch.cache_tier, RowCacheTier::Streaming);
        let acc_ln_spec = RowNormSpec { kind: RowNormKind::LayerNorm, accurate: true, ..base_spec };
        let acc_ln = derive_row_norm_fwd_plan(acc_ln_spec, RowNormPriceOpts::default(), facts).unwrap();
        assert!(!acc_ln.single_reg_at_cols(384));
        assert!(acc_ln.launch.stage_smem_bytes >= 384 * 2);
        assert!(acc_ln.smem_staged_at_cols(acc_ln_spec, 384));
        assert!(!acc_ln.smem_staged_at_cols(acc_ln_spec, 520));

        // 2048 BF16 / 256 threads also plans 0 staging and 128 B scratch SMEM.
        let wide_plan = derive_row_norm_fwd_plan(
            RowNormSpec { threads_per_block: 256, row_width_hint: 2048, ..base_spec },
            RowNormPriceOpts::default(),
            facts,
        )
        .unwrap();
        assert!(wide_plan.single_reg_at_cols(2048));
        assert_eq!(wide_plan.launch.total_smem_bytes, 128);
        assert_eq!(wide_plan.launch.cache_tier, RowCacheTier::Streaming);

        // Identity epilogue hook stays single-reg (`smem_bytes == 128`) and bit-exact with plain
        // `base_spec`; `threads_per_block = 32` (`384 > 32 * 8`) forces SMEM staging (`L_p1_vec` + `L_p2_vec`).
        let mut hb = Builder::new(1);
        let lane0 = hb.lane(0).unwrap();
        hb.output(lane0, HookDtype::F32).unwrap();
        let id_prog = hb.finish().unwrap();

        for accurate in [false, true] {
            let spec = RowNormSpec { accurate, ..base_spec };
            let sr_fast = emit_row_norm_fwd_ptx_with_operands(spec, RowNormOperands::default(), facts).unwrap();
            assert_eq!(sr_fast.smem_bytes, 128, "single-reg rmsnorm_fwd must allocate scratch-only 128 B SMEM");
            let sr_hooked = emit_row_norm_fwd_ptx_with_operands(
                spec,
                RowNormOperands { epilogue_hook: Some(&id_prog), ..RowNormOperands::default() },
                facts,
            )
            .unwrap();
            assert_eq!(sr_hooked.smem_bytes, 128, "hooked single-reg rmsnorm_fwd must keep scratch-only 128 B SMEM");
            let sr_staged = emit_row_norm_fwd_ptx_with_operands(
                RowNormSpec { threads_per_block: 32, ..spec },
                RowNormOperands::default(),
                facts,
            )
            .unwrap();
            assert!(
                sr_staged.smem_bytes >= 128 + 384 * 2,
                "reference staged rmsnorm_fwd must allocate row staging SMEM (got {} B)",
                sr_staged.smem_bytes
            );

            // Check both single-reg hit (`cols = 384`) and runtime `%p_single == 0` fallback (`cols = 520`).
            for sr_cols in [384usize, 520usize] {
                let sr_rows = 8usize;
                let sr_x: Vec<f32> = (0..sr_rows * sr_cols).map(|i| ((i as f32) * 0.11 - 0.3).sin()).collect();
                let sr_br: Vec<f32> =
                    (0..(sr_rows / 4) * sr_cols).map(|i| ((i as f32) * 0.07 + 0.2).cos() * 0.5).collect();
                let sr_inj: Vec<f32> = (0..sr_rows).map(|r| 0.25 + 0.1 * (r as f32)).collect();
                let sr_w: Vec<f32> = (0..4 * sr_cols).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();
                let run_sr = |k: &crate::codegen::ir::GeneratedKernel| {
                    run_ptx_grid(
                        &k.ptx_text,
                        [sr_rows as u32, 1],
                        k.threads_per_block,
                        k.smem_bytes,
                        &[
                            ("p_x", ParamVal::Buf(0)),
                            ("p_w", ParamVal::Buf(1)),
                            ("p_branch", ParamVal::Buf(2)),
                            ("p_inject", ParamVal::Buf(3)),
                            ("p_y", ParamVal::Buf(4)),
                            ("p_stream", ParamVal::Buf(5)),
                            ("p_stat0", ParamVal::Buf(6)),
                            ("p_rows", ParamVal::U32(sr_rows as u32)),
                            ("p_cols", ParamVal::U32(sr_cols as u32)),
                            ("p_eps", ParamVal::F32(1e-6)),
                        ],
                        vec![
                            bf16_bytes(&sr_x),
                            bf16_bytes(&sr_w),
                            bf16_bytes(&sr_br),
                            f32_bytes(&sr_inj),
                            vec![0u8; sr_rows * sr_cols * 2],
                            vec![0u8; sr_rows * sr_cols * 2],
                            vec![0u8; sr_rows * 4],
                        ],
                    )
                };
                let fast_out = run_sr(&sr_fast);
                let hook_out = run_sr(&sr_hooked);
                let ref_out = run_sr(&sr_staged);
                assert_eq!(fast_out.buffers[4], hook_out.buffers[4], "hooked y mismatch (accurate={accurate}, cols={sr_cols})");
                assert_eq!(fast_out.buffers[5], hook_out.buffers[5], "hooked stream mismatch (accurate={accurate}, cols={sr_cols})");
                assert_eq!(fast_out.buffers[6], hook_out.buffers[6], "hooked stat0 mismatch (accurate={accurate}, cols={sr_cols})");
                assert_eq!(fast_out.buffers[5], ref_out.buffers[5], "staged stream mismatch (accurate={accurate}, cols={sr_cols})");
                for (i, (a, b)) in read_bf16s(&fast_out.buffers[4]).into_iter().zip(read_bf16s(&ref_out.buffers[4])).enumerate() {
                    assert!((a - b).abs() <= 2e-2 * b.abs().max(1.0), "staged y[{i}] mismatch: fast={a} ref={b}");
                }
                for (r, (a, b)) in read_f32s(&fast_out.buffers[6]).into_iter().zip(read_f32s(&ref_out.buffers[6])).enumerate() {
                    assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "staged stat0[{r}] mismatch: fast={a} ref={b}");
                }
            }
        }
    }

    #[test]
    fn hooked_row_norm_fwd_and_bwd_wpr_and_single_reg_match_f64_and_unaligned() {
        use crate::codegen::hooks::{Binary as HBin, Builder as HBuild, Dtype as HDt, Index as HIdx};
        use crate::codegen::rows::norm::{derive_row_norm_bwd_plan, derive_row_norm_fwd_plan};

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let pad_buf = |pad: usize, raw: &[u8]| -> Vec<u8> {
            let mut v = vec![0x5Au8; pad];
            v.extend_from_slice(raw);
            v
        };
        let eps = 1e-6f64;

        // Forward epilogue hook: `y * col_scale[col] + el_bias[row, col]` (`RowHookRole::Formed`).
        let fwd_hook = {
            let mut b = HBuild::new(1);
            let y = b.lane(0).unwrap();
            let s_col = b.side(HDt::F32, HIdx::COL).unwrap();
            let s_el = b.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let scaled = b.binary(HBin::Mul, y, s_col).unwrap();
            let out = b.binary(HBin::Add, scaled, s_el).unwrap();
            b.output(out, HDt::F32).unwrap();
            b.finish().unwrap()
        };

        // 1. Forward hooked WPR (`D=128` BF16, `smem=0`) and multi-warp `single_reg` (`D=384` BF16, `smem=128`).
        for (cols, expect_wpr, expect_smem) in [(128usize, true, 0u32), (384usize, false, 128u32)] {
            let rows = 6usize;
            let spec = RowNormSpec {
                threads_per_block: 64,
                row_width_hint: cols as u32,
                ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
            };
            let ops = RowNormOperands { epilogue_hook: Some(&fwd_hook), ..Default::default() };
            let fplan = derive_row_norm_fwd_plan(spec, ops.price_opts(), facts).unwrap();
            assert_eq!(fplan.warp_per_row, expect_wpr);
            assert_eq!(fplan.single_reg_at_cols(cols as u32), !expect_wpr);
            let k = emit_row_norm_fwd_ptx_with_operands(spec, ops, facts).unwrap();
            assert_eq!(k.smem_bytes, expect_smem);

            let x_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.13 - 0.2).sin() * 1.2).collect();
            let w_raw: Vec<f32> = (0..cols).map(|j| 0.8 + 0.3 * ((j as f32) * 0.09).cos()).collect();
            let scol: Vec<f32> = (0..cols).map(|j| 0.5 + 0.25 * ((j as f32) * 0.17).sin()).collect();
            let sel_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.05 + 0.1).cos() * 0.4).collect();
            let x_b = bf16_bytes(&x_raw);
            let w_b = bf16_bytes(&w_raw);
            let scol_b = f32_bytes(&scol);
            let sel_b = bf16_bytes(&sel_raw);
            let x_q = read_bf16s(&x_b);
            let w_q = read_bf16s(&w_b);
            let sel_q = read_bf16s(&sel_b);

            let grid_x = if expect_wpr { (rows as u32).div_ceil(2) } else { rows as u32 };
            let aligned = run_ptx_grid(
                &k.ptx_text,
                [grid_x, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_hook_a1", ParamVal::Buf(3)),
                    ("p_y", ParamVal::Buf(4)),
                    ("p_stat0", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(1e-6)),
                ],
                vec![
                    x_b.clone(),
                    w_b.clone(),
                    scol_b.clone(),
                    sel_b.clone(),
                    vec![0xFFu8; rows * cols * 2],
                    vec![0xFFu8; rows * 4],
                ],
            );
            let unaligned = run_ptx_grid(
                &k.ptx_text,
                [grid_x, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::BufFrom(0, 2)),
                    ("p_w", ParamVal::BufFrom(1, 2)),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_hook_a1", ParamVal::Buf(3)),
                    ("p_y", ParamVal::BufFrom(4, 2)),
                    ("p_stat0", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(1e-6)),
                ],
                vec![
                    pad_buf(2, &x_b),
                    pad_buf(2, &w_b),
                    scol_b,
                    sel_b,
                    vec![0xFFu8; 2 + rows * cols * 2],
                    vec![0xFFu8; rows * 4],
                ],
            );
            let got_fast = read_bf16s(&aligned.buffers[4]);
            let got_sca = read_bf16s(&unaligned.buffers[4][2..]);
            for r in 0..rows {
                let msq: f64 = x_q[r * cols..(r + 1) * cols].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / (cols as f64)
                    + eps;
                let inv = 1.0 / msq.sqrt();
                for j in 0..cols {
                    let idx = r * cols + j;
                    let exp = (x_q[idx] as f64) * inv * (w_q[j] as f64) * (scol[j] as f64) + (sel_q[idx] as f64);
                    let tol = 2e-2 * exp.abs().max(1.0);
                    assert!(((got_fast[idx] as f64) - exp).abs() < tol, "fwd fast cols={cols} [{r},{j}]: got {} exp {exp}", got_fast[idx]);
                    assert!(((got_sca[idx] as f64) - exp).abs() < tol, "fwd sca cols={cols} [{r},{j}]: got {} exp {exp}", got_sca[idx]);
                }
            }
        }

        // Backward cotangent hooks: 1-output (`dx + d_res`, `omit_dx=true`) and 2-output (`dx + d_res`, `dx * row_scale`).
        let cot_1out = {
            let mut b = HBuild::new(1);
            let dx = b.lane(0).unwrap();
            let dres = b.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let sum = b.binary(HBin::Add, dx, dres).unwrap();
            b.output(sum, HDt::Bf16).unwrap();
            b.finish().unwrap()
        };
        let cot_2out = {
            let mut b = HBuild::new(1);
            let dx = b.lane(0).unwrap();
            let dres = b.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let rsc = b.side(HDt::F32, HIdx::ROW).unwrap();
            let o0 = b.binary(HBin::Add, dx, dres).unwrap();
            let o1 = b.binary(HBin::Mul, dx, rsc).unwrap();
            b.output(o0, HDt::Bf16).unwrap();
            b.output(o1, HDt::F32).unwrap();
            b.finish().unwrap()
        };

        // 2. Backward hooked `wpr_bwd_multi` (split cleanly between gated RMSNorm and biased
        //    LayerNorm, since gated RMSNorm forbids bias) and multi-warp `single_reg` (`D=256`,
        //    2 warps, verifying `%rd_coff`-based hook columns across `tid >= 32`), both 1-out
        //    (`omit_dx=true`) and 2-out (`omit_dx=false`), aligned fast vs unaligned scalar + `f64` oracle.
        #[derive(Clone, Copy)]
        enum HookBwdCase {
            WprGatedRms,
            WprBiasedLn,
            SingleRegRms,
        }
        for (case, two_out) in [
            (HookBwdCase::WprGatedRms, false),
            (HookBwdCase::WprGatedRms, true),
            (HookBwdCase::WprBiasedLn, false),
            (HookBwdCase::WprBiasedLn, true),
            (HookBwdCase::SingleRegRms, false),
            (HookBwdCase::SingleRegRms, true),
        ] {
            let is_wpr_multi = !matches!(case, HookBwdCase::SingleRegRms);
            let is_ln = matches!(case, HookBwdCase::WprBiasedLn);
            let is_gated = matches!(case, HookBwdCase::WprGatedRms);
            let cols = if is_wpr_multi { 128usize } else { 256usize };
            let rows = if is_wpr_multi { 13usize } else { 7usize };
            let period = if is_wpr_multi { 2usize } else { 1usize };
            let ctas = 2u32;
            let spec = RowNormSpec {
                kind: if is_ln { RowNormKind::LayerNorm } else { RowNormKind::RmsNorm },
                has_bias: is_ln,
                gate_form: if is_gated { GateForm::GateAfter } else { GateForm::None },
                weight_period: period as u32,
                threads_per_block: if is_wpr_multi { 128 } else { 64 },
                row_width_hint: if is_wpr_multi { cols as u32 } else { 0 },
                ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
            };
            let cot = if two_out { &cot_2out } else { &cot_1out };
            let omit_dx = !two_out;
            let ops = RowNormOperands {
                cotangent_hook: Some(cot),
                omit_dx,
                ..Default::default()
            };
            let bplan = derive_row_norm_bwd_plan(spec, ops.price_opts(), facts).unwrap();
            assert_eq!(bplan.wpr_multi_elems, is_wpr_multi.then_some(4));
            assert!(bplan.single_reg_at_cols(spec, cols as u32));
            let k = emit_row_norm_bwd_ptx_with_operands(spec, ops, facts).unwrap();

            let x_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.11 - 0.3).sin() * 1.1).collect();
            let dy_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17 + 0.2).cos() * 0.8).collect();
            let w_raw: Vec<f32> = (0..period * cols).map(|i| 0.7 + 0.3 * ((i as f32) * 0.07).sin()).collect();
            let g_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.09 - 0.1).sin() * 1.5).collect();
            let dres_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.06 + 0.4).cos() * 0.5).collect();
            let rsc: Vec<f32> = (0..rows).map(|r| 0.5 + 0.1 * (r as f32)).collect();
            let x_b = bf16_bytes(&x_raw);
            let dy_b = bf16_bytes(&dy_raw);
            let w_b = bf16_bytes(&w_raw);
            let g_b = bf16_bytes(&g_raw);
            let dres_b = bf16_bytes(&dres_raw);
            let rsc_b = f32_bytes(&rsc);
            let x_q = read_bf16s(&x_b);
            let dy_q = read_bf16s(&dy_b);
            let w_q = read_bf16s(&w_b);
            let g_q = read_bf16s(&g_b);
            let dres_q = read_bf16s(&dres_b);
            let mut mean = vec![0f32; rows];
            let mut msq = vec![0f32; rows];
            for r in 0..rows {
                if is_ln {
                    let mu: f64 = x_q[r * cols..(r + 1) * cols].iter().map(|&v| v as f64).sum::<f64>() / (cols as f64);
                    let var: f64 = x_q[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&v| {
                            let d = (v as f64) - mu;
                            d * d
                        })
                        .sum::<f64>()
                        / (cols as f64)
                        + eps;
                    mean[r] = mu as f32;
                    msq[r] = var as f32;
                } else {
                    let s: f64 = x_q[r * cols..(r + 1) * cols].iter().map(|&v| (v as f64) * (v as f64)).sum();
                    msq[r] = (s / (cols as f64) + eps) as f32;
                }
            }

            // Exercise `hko`-ONLY misalignment (`p_hook_o0` at +2B while every other tensor stays
            // 16B-aligned) to prove `emit_bwd_or_base_ptrs` catches misaligned hook outputs alone.
            let run_bwd = |misalign_hko_only: bool| {
                let hko_pad = if misalign_hko_only { 2usize } else { 0usize };
                let mut params: Vec<(&str, ParamVal)> = Vec::new();
                let mut bufs: Vec<Vec<u8>> = Vec::new();
                let mut add_buf = |name: &'static str, data: Vec<u8>, off: usize| -> usize {
                    let idx = bufs.len();
                    bufs.push(data);
                    params.push((name, if off > 0 { ParamVal::BufFrom(idx, off) } else { ParamVal::Buf(idx) }));
                    idx
                };
                add_buf("p_x", x_b.clone(), 0);
                add_buf("p_dy", dy_b.clone(), 0);
                if is_ln {
                    add_buf("p_stat0", f32_bytes(&mean), 0);
                    add_buf("p_stat1", f32_bytes(&msq), 0);
                } else {
                    add_buf("p_stat0", f32_bytes(&msq), 0);
                }
                add_buf("p_w", w_b.clone(), 0);
                if is_gated {
                    add_buf("p_gate", g_b.clone(), 0);
                }
                add_buf("p_hook_s0", dres_b.clone(), 0);
                if two_out {
                    add_buf("p_hook_s1", rsc_b.clone(), 0);
                }
                let dx_idx = (!omit_dx).then(|| add_buf("p_dx", vec![0xFFu8; rows * cols * 2], 0));
                let dg_idx = is_gated.then(|| add_buf("p_dgate", vec![0xFFu8; rows * cols * 2], 0));
                let dw_idx = add_buf("p_dw", vec![0xFFu8; (ctas as usize) * cols * 4], 0);
                let db_idx = is_ln.then(|| add_buf("p_db", vec![0xFFu8; (ctas as usize) * cols * 4], 0));
                let hko0_idx = add_buf("p_hook_o0", vec![0xFFu8; hko_pad + rows * cols * 2], hko_pad);
                let hko1_idx = two_out.then(|| add_buf("p_hook_o1", vec![0xFFu8; rows * cols * 4], 0));
                params.push(("p_rows", ParamVal::U32(rows as u32)));
                params.push(("p_cols", ParamVal::U32(cols as u32)));
                let res = run_ptx_grid(&k.ptx_text, [ctas, 1], k.threads_per_block, k.smem_bytes, &params, bufs);
                (res, hko_pad, dx_idx, dg_idx, dw_idx, db_idx, hko0_idx, hko1_idx)
            };

            let (res_fast, p0, dx0, dg0, dw0, db0, ho0_0, ho1_0) = run_bwd(false);
            let (res_sca, p1, dx1, dg1, dw1, db1, ho0_1, ho1_1) = run_bwd(true);

            // Decode all output buffers once outside the element loops.
            let ho0_fast = read_bf16s(&res_fast.buffers[ho0_0][p0..]);
            let ho0_sca = read_bf16s(&res_sca.buffers[ho0_1][p1..]);
            let dx_fast = dx0.map(|i| read_bf16s(&res_fast.buffers[i]));
            let dx_sca = dx1.map(|i| read_bf16s(&res_sca.buffers[i]));
            let dg_fast = dg0.map(|i| read_bf16s(&res_fast.buffers[i]));
            let dg_sca = dg1.map(|i| read_bf16s(&res_sca.buffers[i]));
            let ho1_fast = ho1_0.map(|i| read_f32s(&res_fast.buffers[i]));
            let ho1_sca = ho1_1.map(|i| read_f32s(&res_sca.buffers[i]));

            let mut exp_dw = vec![0.0f64; period * cols];
            let mut exp_db = vec![0.0f64; period * cols];
            for r in 0..rows {
                let res_id = r % period;
                let mu = if is_ln { mean[r] as f64 } else { 0.0 };
                let m = msq[r] as f64;
                let inv = 1.0 / m.sqrt();
                let mut sum0 = 0.0f64;
                let mut sum1 = 0.0f64;
                let mut m_row = vec![0.0f64; cols];
                let mut xhat_row = vec![0.0f64; cols];
                for j in 0..cols {
                    let idx = r * cols + j;
                    let xc = (x_q[idx] as f64) - mu;
                    let mut dy = dy_q[idx] as f64;
                    let w = w_q[res_id * cols + j] as f64;
                    let xhat = xc * inv;
                    xhat_row[j] = xhat;
                    if is_gated {
                        let g = g_q[idx] as f64;
                        let sig = 1.0 / (1.0 + (-g).exp());
                        let gact = g * sig;
                        let gslope = sig * (1.0 + g * (1.0 - sig));
                        let exp_dg = dy * (xhat * w) * gslope;
                        let tol_dg = 2e-2 * exp_dg.abs().max(1.0);
                        assert!(((dg_fast.as_ref().unwrap()[idx] as f64) - exp_dg).abs() < tol_dg, "dgate fast [{r},{j}]");
                        assert!(((dg_sca.as_ref().unwrap()[idx] as f64) - exp_dg).abs() < tol_dg, "dgate sca [{r},{j}]");
                        dy *= gact;
                    }
                    exp_dw[res_id * cols + j] += dy * xhat;
                    if is_ln {
                        exp_db[res_id * cols + j] += dy;
                    }
                    let mv = dy * w;
                    m_row[j] = mv;
                    if is_ln {
                        sum0 += mv;
                        sum1 += mv * xhat;
                    } else {
                        sum0 += mv * xhat;
                    }
                }
                let (s0, s1, corr) = if is_ln {
                    (sum0 / (cols as f64), sum1 / (cols as f64), 0.0)
                } else {
                    (0.0, 0.0, -sum0 / (m * (cols as f64)))
                };
                for j in 0..cols {
                    let idx = r * cols + j;
                    let exp_dx = if is_ln {
                        (m_row[j] - s0) * inv - xhat_row[j] * s1 * inv
                    } else {
                        m_row[j] * inv + (x_q[idx] as f64) * corr
                    };
                    // Cotangent hook consumes `dx` rounded to `spec.io_dtype` (BF16).
                    let dx_q = bf16_to_f32(f32_to_bf16(exp_dx as f32)) as f64;
                    let exp_o0 = dx_q + (dres_q[idx] as f64);
                    let tol = 2.5e-2 * exp_o0.abs().max(1.0);
                    assert!(((ho0_fast[idx] as f64) - exp_o0).abs() < tol, "wpr={is_wpr_multi} ln={is_ln} two={two_out} hko0 fast [{r},{j}]: got {} exp {exp_o0}", ho0_fast[idx]);
                    assert!(((ho0_sca[idx] as f64) - exp_o0).abs() < tol, "wpr={is_wpr_multi} ln={is_ln} two={two_out} hko0 sca [{r},{j}]: got {} exp {exp_o0}", ho0_sca[idx]);
                    if let (Some(df), Some(ds)) = (dx_fast.as_ref(), dx_sca.as_ref()) {
                        let tol_dx = 2.5e-2 * dx_q.abs().max(1.0);
                        assert!(((df[idx] as f64) - dx_q).abs() < tol_dx, "dx fast [{r},{j}]");
                        assert!(((ds[idx] as f64) - dx_q).abs() < tol_dx, "dx sca [{r},{j}]");
                    }
                    if let (Some(o1f), Some(o1s)) = (ho1_fast.as_ref(), ho1_sca.as_ref()) {
                        let exp_o1 = dx_q * (rsc[r] as f64);
                        let tol_o1 = 2.5e-2 * exp_o1.abs().max(1.0);
                        assert!(((o1f[idx] as f64) - exp_o1).abs() < tol_o1, "hko1 fast [{r},{j}]");
                        assert!(((o1s[idx] as f64) - exp_o1).abs() < tol_o1, "hko1 sca [{r},{j}]");
                        // Exact BF16-rounded `dx` check: `hko1` must equal each path's stored BF16 `dx * rsc[r]`.
                        if let (Some(df), Some(ds)) = (dx_fast.as_ref(), dx_sca.as_ref()) {
                            assert_eq!(o1f[idx].to_bits(), (df[idx] * rsc[r]).to_bits(), "hko1 fast exact bf16(dx)*rsc [{r},{j}]");
                            assert_eq!(o1s[idx].to_bits(), (ds[idx] * rsc[r]).to_bits(), "hko1 sca exact bf16(dx)*rsc [{r},{j}]");
                        }
                    }
                }
            }
            let dw_fast = read_f32s(&res_fast.buffers[dw0]);
            let dw_sca = read_f32s(&res_sca.buffers[dw1]);
            for res_id in 0..period {
                for j in 0..cols {
                    let got_f = if period == 1 { (dw_fast[j] + dw_fast[cols + j]) as f64 } else { dw_fast[res_id * cols + j] as f64 };
                    let got_s = if period == 1 { (dw_sca[j] + dw_sca[cols + j]) as f64 } else { dw_sca[res_id * cols + j] as f64 };
                    let exp = exp_dw[res_id * cols + j];
                    let tol = 2e-2 * exp.abs().max(1.0);
                    assert!((got_f - exp).abs() < tol, "dw fast [{res_id},{j}]: got {got_f} exp {exp}");
                    assert!((got_s - exp).abs() < tol, "dw sca [{res_id},{j}]: got {got_s} exp {exp}");
                }
            }
            if let (Some(i0), Some(i1)) = (db0, db1) {
                let db_fast = read_f32s(&res_fast.buffers[i0]);
                let db_sca = read_f32s(&res_sca.buffers[i1]);
                for res_id in 0..period {
                    for j in 0..cols {
                        let exp = exp_db[res_id * cols + j];
                        let tol = 2e-2 * exp.abs().max(1.0);
                        assert!(((db_fast[res_id * cols + j] as f64) - exp).abs() < tol, "db fast [{res_id},{j}]");
                        assert!(((db_sca[res_id * cols + j] as f64) - exp).abs() < tol, "db sca [{res_id},{j}]");
                    }
                }
            }
        }

        // 3. Mixed-dtype per-pointer alignment: F32 IO + BF16 cotangent hook output emits 8-byte
        //    `st.global.v2.b32`, so `single_reg_col_align == 4` and width `132` (`264 B` BF16 stride,
        //    8B-aligned!) stays `single_reg` (even at an 8B-only aligned `p_hook_o0`), while `130`
        //    (`130 % 4 != 0`) and 2B-misaligned `p_hook_o0` fall back cleanly to scalar.
        {
            let mix_spec = RowNormSpec {
                threads_per_block: 64,
                row_width_hint: 0,
                ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::F32)
            };
            let mix_ops = RowNormOperands { cotangent_hook: Some(&cot_1out), omit_dx: true, ..Default::default() };
            let mix_plan = derive_row_norm_bwd_plan(mix_spec, mix_ops.price_opts(), facts).unwrap();
            assert_eq!(mix_plan.single_reg_col_align, 4);
            assert!(mix_plan.single_reg_at_cols(mix_spec, 132));
            assert!(!mix_plan.single_reg_at_cols(mix_spec, 130));
            let k_mix = emit_row_norm_bwd_ptx_with_operands(mix_spec, mix_ops, facts).unwrap();
            for (cols, hko_off) in [(132usize, 0usize), (132usize, 8usize), (132usize, 2usize), (130usize, 0usize)] {
                let rows = 3usize;
                let x: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.13).sin()).collect();
                let dy: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.19).cos()).collect();
                let w: Vec<f32> = (0..cols).map(|j| 0.8 + 0.2 * ((j as f32) * 0.07).sin()).collect();
                let dres_raw: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.05).sin() * 0.3).collect();
                let dres_b = bf16_bytes(&dres_raw);
                let dres_q = read_bf16s(&dres_b);
                let msq: Vec<f32> = (0..rows)
                    .map(|r| (x[r * cols..(r + 1) * cols].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (cols as f64) + eps) as f32)
                    .collect();
                let res = run_ptx_grid(
                    &k_mix.ptx_text,
                    [1, 1],
                    k_mix.threads_per_block,
                    k_mix.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_dy", ParamVal::Buf(1)),
                        ("p_stat0", ParamVal::Buf(2)),
                        ("p_w", ParamVal::Buf(3)),
                        ("p_hook_s0", ParamVal::Buf(4)),
                        ("p_dw", ParamVal::Buf(5)),
                        ("p_hook_o0", if hko_off > 0 { ParamVal::BufFrom(6, hko_off) } else { ParamVal::Buf(6) }),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                    ],
                    vec![
                        f32_bytes(&x),
                        f32_bytes(&dy),
                        f32_bytes(&msq),
                        f32_bytes(&w),
                        dres_b,
                        vec![0xFFu8; cols * 4],
                        vec![0xFFu8; hko_off + rows * cols * 2],
                    ],
                );
                let got_o0 = read_bf16s(&res.buffers[6][hko_off..]);
                for r in 0..rows {
                    let m = msq[r] as f64;
                    let inv = 1.0 / m.sqrt();
                    let sum0: f64 = (0..cols).map(|j| (dy[r * cols + j] as f64) * (w[j] as f64) * (x[r * cols + j] as f64) * inv).sum();
                    let corr = -sum0 / (m * (cols as f64));
                    for (j, &wj) in w.iter().enumerate() {
                        let idx = r * cols + j;
                        let exp = (dy[idx] as f64) * (wj as f64) * inv + (x[idx] as f64) * corr + (dres_q[idx] as f64);
                        assert!(((got_o0[idx] as f64) - exp).abs() < 2e-2 * exp.abs().max(1.0), "mix cols={cols} off={hko_off} [{r},{j}]");
                    }
                }
            }
        }

        // 4. Streaming (`cols = 2064 > 2048`) BF16 hooked `row_norm_fwd` + `row_norm_bwd` with
        //    mixed BF16 + multiple F32 column-contiguous hook sides (`epilogue_hook` + `cotangent_hook`):
        //    proves 128-bit `v4` loads for `%hkvp` (8x BF16) and 4-elem-reloaded `%hkv` (2x4 F32
        //    without cross-side aliasing), both 16B-aligned and unaligned side pointers.
        {
            let mut ep_b = HBuild::new(1);
            let ypre = ep_b.lane(0).unwrap();
            let es_bf16 = ep_b.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let es_f32 = ep_b.side(HDt::F32, HIdx::ELEMENT).unwrap();
            let e_sum = ep_b.binary(HBin::Add, ypre, es_bf16).unwrap();
            let e_out = ep_b.binary(HBin::Mul, e_sum, es_f32).unwrap();
            ep_b.output(e_out, HDt::F32).unwrap();
            let ep_prog = ep_b.finish().unwrap();

            let mut cot_b = HBuild::new(1);
            let dx_l = cot_b.lane(0).unwrap();
            let cs_bf16 = cot_b.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let cs_f32_a = cot_b.side(HDt::F32, HIdx::ELEMENT).unwrap();
            let cs_f32_b = cot_b.side(HDt::F32, HIdx::ELEMENT).unwrap();
            let c0 = cot_b.binary(HBin::Add, dx_l, cs_bf16).unwrap();
            let c1 = cot_b.binary(HBin::Mul, cs_f32_a, cs_f32_b).unwrap();
            let c_out = cot_b.binary(HBin::Add, c0, c1).unwrap();
            cot_b.output(c_out, HDt::F32).unwrap();
            let cot_prog = cot_b.finish().unwrap();

            let has_v4_side = |k: &crate::codegen::ir::GeneratedKernel, want_ty: crate::codegen::ir::PtxType, prefix: &str| {
                k.module.kernels[0].body.stmts().unwrap().iter().any(|s| {
                    matches!(
                        s,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::Load {
                                space: crate::codegen::inst::Space::Global,
                                ty,
                                dst,
                                ..
                            },
                            ..
                        } if *ty == want_ty
                            && dst.len() == 4
                            && dst[0]
                                .as_str()
                                .strip_prefix(prefix)
                                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
                    )
                })
            };
            let stream_spec = RowNormSpec {
                threads_per_block: 256,
                row_width_hint: 0,
                ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
            };
            let fwd_ops = RowNormOperands { epilogue_hook: Some(&ep_prog), ..Default::default() };
            let bwd_ops = RowNormOperands {
                epilogue_hook: Some(&ep_prog),
                cotangent_hook: Some(&cot_prog),
                omit_dx: true,
                ..Default::default()
            };
            let k_fwd = emit_row_norm_fwd_ptx_with_operands(stream_spec, fwd_ops, facts).unwrap();
            let k_bwd = emit_row_norm_bwd_ptx_with_operands(stream_spec, bwd_ops, facts).unwrap();
            assert!(
                has_v4_side(&k_fwd, crate::codegen::ir::PtxType::B32, "%hkvp")
                    && has_v4_side(&k_fwd, crate::codegen::ir::PtxType::F32, "%hkv"),
                "fwd must emit both v4.b32 %hkvp and v4.f32 %hkv hook side loads"
            );
            assert!(
                has_v4_side(&k_bwd, crate::codegen::ir::PtxType::B32, "%hkvp")
                    && has_v4_side(&k_bwd, crate::codegen::ir::PtxType::F32, "%hkv"),
                "bwd must emit both v4.b32 %hkvp and v4.f32 %hkv hook side loads"
            );

            let (rows, cols) = (1usize, 2064usize);
            let x_b = bf16_bytes(&(0..cols).map(|i| ((i as f32) * 0.11).sin()).collect::<Vec<_>>());
            let x = read_bf16s(&x_b);
            let dy_b = bf16_bytes(&(0..cols).map(|i| ((i as f32) * 0.17).cos()).collect::<Vec<_>>());
            let dy = read_bf16s(&dy_b);
            let w_b = bf16_bytes(&(0..cols).map(|i| 0.75 + 0.25 * ((i as f32) * 0.05).sin()).collect::<Vec<_>>());
            let w = read_bf16s(&w_b);
            let eb_b = bf16_bytes(&(0..cols).map(|i| ((i as f32) * 0.09).cos() * 0.4).collect::<Vec<_>>());
            let eb = read_bf16s(&eb_b);
            let ef: Vec<f32> = (0..cols).map(|i| 0.6 + 0.3 * ((i as f32) * 0.07).sin()).collect();
            let cb_b = bf16_bytes(&(0..cols).map(|i| ((i as f32) * 0.03).sin() * 0.5).collect::<Vec<_>>());
            let cb = read_bf16s(&cb_b);
            let cfa: Vec<f32> = (0..cols).map(|i| 0.2 + 0.4 * ((i as f32) * 0.13).cos()).collect();
            let cfb: Vec<f32> = (0..cols).map(|i| -0.3 + 0.5 * ((i as f32) * 0.19).sin()).collect();

            for side_pad in [0usize, 4usize] {
                let mut ef_buf = vec![0x5Au8; side_pad];
                ef_buf.extend_from_slice(&f32_bytes(&ef));
                let mut cfa_buf = vec![0x5Au8; side_pad];
                cfa_buf.extend_from_slice(&f32_bytes(&cfa));
                let mut cfb_buf = vec![0x5Au8; side_pad];
                cfb_buf.extend_from_slice(&f32_bytes(&cfb));
                let fwd_res = run_ptx_grid(
                    &k_fwd.ptx_text,
                    [1, 1],
                    k_fwd.threads_per_block,
                    k_fwd.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_y", ParamVal::Buf(1)),
                        ("p_stat0", ParamVal::Buf(2)),
                        ("p_w", ParamVal::Buf(3)),
                        ("p_hook_a0", ParamVal::Buf(4)),
                        ("p_hook_a1", if side_pad > 0 { ParamVal::BufFrom(5, side_pad) } else { ParamVal::Buf(5) }),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                        ("p_eps", ParamVal::F32(eps as f32)),
                    ],
                    vec![
                        x_b.clone(),
                        vec![0xFFu8; cols * 2],
                        vec![0xFFu8; 4],
                        w_b.clone(),
                        eb_b.clone(),
                        ef_buf.clone(),
                    ],
                );
                let got_y = read_bf16s(&fwd_res.buffers[1]);
                let msq = read_f32s(&fwd_res.buffers[2])[0] as f64;
                let inv = 1.0 / msq.sqrt();
                for j in 0..cols {
                    let ypre = (x[j] as f64) * inv * (w[j] as f64);
                    let exp_y = (ypre + (eb[j] as f64)) * (ef[j] as f64);
                    assert!(((got_y[j] as f64) - exp_y).abs() < 2e-2 * exp_y.abs().max(1.0), "stream fwd pad={side_pad} [{j}]");
                }
                let bwd_res = run_ptx_grid(
                    &k_bwd.ptx_text,
                    [1, 1],
                    k_bwd.threads_per_block,
                    k_bwd.smem_bytes,
                    &[
                        ("p_x", ParamVal::Buf(0)),
                        ("p_dy", ParamVal::Buf(1)),
                        ("p_stat0", ParamVal::Buf(2)),
                        ("p_w", ParamVal::Buf(3)),
                        ("p_hook_a0", ParamVal::Buf(4)),
                        ("p_hook_a1", if side_pad > 0 { ParamVal::BufFrom(5, side_pad) } else { ParamVal::Buf(5) }),
                        ("p_hook_s0", ParamVal::Buf(6)),
                        ("p_hook_s1", if side_pad > 0 { ParamVal::BufFrom(7, side_pad) } else { ParamVal::Buf(7) }),
                        ("p_hook_s2", if side_pad > 0 { ParamVal::BufFrom(8, side_pad) } else { ParamVal::Buf(8) }),
                        ("p_dw", ParamVal::Buf(9)),
                        ("p_hook_o0", ParamVal::Buf(10)),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                    ],
                    vec![
                        x_b.clone(),
                        dy_b.clone(),
                        fwd_res.buffers[2].clone(),
                        w_b.clone(),
                        eb_b.clone(),
                        ef_buf,
                        cb_b.clone(),
                        cfa_buf,
                        cfb_buf,
                        vec![0xFFu8; cols * 4],
                        vec![0xFFu8; cols * 4],
                    ],
                );
                let got_o0 = read_f32s(&bwd_res.buffers[10]);
                let dy_eff: Vec<f64> = (0..cols)
                    .map(|j| (dy[j] as f64) * (((x[j] as f64) * inv * (w[j] as f64) + (eb[j] as f64)) * (ef[j] as f64)))
                    .collect();
                let sum0: f64 = (0..cols).map(|j| dy_eff[j] * (w[j] as f64) * (x[j] as f64) * inv).sum();
                let corr = -sum0 / (msq * (cols as f64));
                for j in 0..cols {
                    let dx = dy_eff[j] * (w[j] as f64) * inv + (x[j] as f64) * corr;
                    let exp = dx + (cb[j] as f64) + (cfa[j] as f64) * (cfb[j] as f64);
                    assert!(((got_o0[j] as f64) - exp).abs() < 2.5e-2 * exp.abs().max(1.0), "stream bwd pad={side_pad} [{j}]: got {} exp {exp}", got_o0[j]);
                }
            }
        }
    }

    #[test]
    fn gated_read_vec16_pipelined_matches_scalar_across_dtypes_and_ways() {
        use crate::codegen::machine::launch::f32_to_f16;

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let encode = |dt: ReductionIoDType, vals: &[f32]| -> Vec<u8> {
            match dt {
                ReductionIoDType::Bf16 => bf16_bytes(vals),
                ReductionIoDType::F16 => vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
                ReductionIoDType::F32 => f32_bytes(vals),
            }
        };
        let prepend = |pad: usize, raw: &[u8]| -> Vec<u8> {
            let mut out = vec![0x5Au8; pad];
            out.extend_from_slice(raw);
            out
        };
        let mk_gr = |io_dtype, up_dtype, out_dtype, ways, threads_per_block, row_width_hint| GatedReadSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype,
            up_dtype,
            out_dtype,
            ways,
            run_cols: 0,
            backward: false,
            has_other: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block,
            row_width_hint,
        };

        // 32 threads * vec_elems + vec_elems forces 2 full `L_vcol` iterations (264 for BF16/F16, 132 for F32).
        // ways=3 exercises unrolled pipelining; ways=9 exercises paired loop + odd tail; ways=10 paired loop even.
        let rows = 2usize;
        for dt in [ReductionIoDType::Bf16, ReductionIoDType::F16, ReductionIoDType::F32] {
            let elem_bytes = dt.element_bytes() as usize;
            let vec_elems = 16 / elem_bytes;
            let cols = 32 * vec_elems + vec_elems;
            for ways in [3usize, 9usize, 10usize] {
                let wcols = ways * cols;
                let up: Vec<f32> = (0..rows * wcols)
                    .map(|i| ((i as f32) * 0.17 - 0.4).sin() * 1.4 + ((i % 7) as f32) * 0.05)
                    .collect();
                let streams: Vec<f32> = (0..rows * wcols)
                    .map(|i| ((i as f32) * 0.13 + 0.3).cos() * 0.9 - ((i % 5) as f32) * 0.04)
                    .collect();
                let up_b = encode(dt, &up);
                let st_b = encode(dt, &streams);

                // Forward: aligned `v4.b32` pipelined path vs unaligned `BufFrom(idx, elem_bytes)` scalar fallback.
                let fwd_spec = mk_gr(dt, dt, dt, ways as u32, 32, cols as u32);
                let fwd = emit_gated_read_ptx_with_facts(fwd_spec, GatedReadHooks::default(), facts).unwrap();
                let out_len = rows * cols * elem_bytes;
                let vec_fwd = run_ptx_grid(
                    &fwd.ptx_text,
                    [rows as u32, 1],
                    fwd.threads_per_block,
                    fwd.smem_bytes,
                    &[
                        ("p_up", ParamVal::Buf(0)),
                        ("p_streams", ParamVal::Buf(1)),
                        ("p_out", ParamVal::Buf(2)),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                    ],
                    vec![up_b.clone(), st_b.clone(), vec![0u8; out_len]],
                );
                let sca_fwd = run_ptx_grid(
                    &fwd.ptx_text,
                    [rows as u32, 1],
                    fwd.threads_per_block,
                    fwd.smem_bytes,
                    &[
                        ("p_up", ParamVal::BufFrom(0, elem_bytes)),
                        ("p_streams", ParamVal::BufFrom(1, elem_bytes)),
                        ("p_out", ParamVal::BufFrom(2, elem_bytes)),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                    ],
                    vec![
                        prepend(elem_bytes, &up_b),
                        prepend(elem_bytes, &st_b),
                        vec![0u8; elem_bytes + out_len],
                    ],
                );
                assert_eq!(
                    vec_fwd.buffers[2],
                    sca_fwd.buffers[2][elem_bytes..],
                    "gated_read fwd vec16 vs scalar mismatch (dt={dt:?}, ways={ways})"
                );

                // Backward (without and with `has_other`): aligned `v4.b32` vs unaligned scalar fallback.
                let dread: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i as f32) * 0.23 - 0.6).sin() * 0.8)
                    .collect();
                let other: Vec<f32> = (0..rows * wcols)
                    .map(|i| ((i as f32) * 0.19 + 0.1).cos() * 0.6)
                    .collect();
                let dr_b = encode(dt, &dread);
                let oth_b = encode(dt, &other);
                for has_other in [false, true] {
                    let bwd_spec = GatedReadSpec { backward: true, has_other, ..fwd_spec };
                    let bwd = emit_gated_read_ptx_with_facts(bwd_spec, GatedReadHooks::default(), facts).unwrap();
                    let mut vec_params = vec![
                        ("p_up", ParamVal::Buf(0)),
                        ("p_streams", ParamVal::Buf(1)),
                        ("p_dread", ParamVal::Buf(2)),
                    ];
                    let mut sca_params = vec![
                        ("p_up", ParamVal::BufFrom(0, elem_bytes)),
                        ("p_streams", ParamVal::BufFrom(1, elem_bytes)),
                        ("p_dread", ParamVal::BufFrom(2, elem_bytes)),
                    ];
                    let mut vec_bufs = vec![up_b.clone(), st_b.clone(), dr_b.clone()];
                    let mut sca_bufs = vec![
                        prepend(elem_bytes, &up_b),
                        prepend(elem_bytes, &st_b),
                        prepend(elem_bytes, &dr_b),
                    ];
                    if has_other {
                        vec_params.push(("p_other", ParamVal::Buf(3)));
                        sca_params.push(("p_other", ParamVal::BufFrom(3, elem_bytes)));
                        vec_bufs.push(oth_b.clone());
                        sca_bufs.push(prepend(elem_bytes, &oth_b));
                    }
                    let dup_idx = vec_bufs.len();
                    let dst_idx = dup_idx + 1;
                    vec_params.extend([
                        ("p_dup", ParamVal::Buf(dup_idx)),
                        ("p_dstreams", ParamVal::Buf(dst_idx)),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                    ]);
                    sca_params.extend([
                        ("p_dup", ParamVal::BufFrom(dup_idx, elem_bytes)),
                        ("p_dstreams", ParamVal::BufFrom(dst_idx, elem_bytes)),
                        ("p_rows", ParamVal::U32(rows as u32)),
                        ("p_cols", ParamVal::U32(cols as u32)),
                    ]);
                    vec_bufs.extend([vec![0u8; up_b.len()], vec![0u8; st_b.len()]]);
                    sca_bufs.extend([
                        vec![0u8; elem_bytes + up_b.len()],
                        vec![0u8; elem_bytes + st_b.len()],
                    ]);
                    let vec_bwd = run_ptx_grid(
                        &bwd.ptx_text,
                        [rows as u32, 1],
                        bwd.threads_per_block,
                        bwd.smem_bytes,
                        &vec_params,
                        vec_bufs,
                    );
                    let sca_bwd = run_ptx_grid(
                        &bwd.ptx_text,
                        [rows as u32, 1],
                        bwd.threads_per_block,
                        bwd.smem_bytes,
                        &sca_params,
                        sca_bufs,
                    );
                    assert_eq!(
                        vec_bwd.buffers[dup_idx],
                        sca_bwd.buffers[dup_idx][elem_bytes..],
                        "gated_read bwd d_up mismatch (dt={dt:?}, ways={ways}, has_other={has_other})"
                    );
                    assert_eq!(
                        vec_bwd.buffers[dst_idx],
                        sca_bwd.buffers[dst_idx][elem_bytes..],
                        "gated_read bwd d_streams mismatch (dt={dt:?}, ways={ways}, has_other={has_other})"
                    );
                }
            }
        }

        // Mixed-dtype contiguous `gated_read` (16B v4 / 8B v2 vectorized) vs misaligned scalar fallback,
        // including 8B-aligned width `132` (`F32 -> BF16` stride 264B = 8 mod 16) and distinct `_t{stride}` symbols.
        for &(io_dt, up_dt, out_dt, ways, cols) in &[
            (ReductionIoDType::Bf16, ReductionIoDType::F32, ReductionIoDType::F32, 4usize, 20usize),
            (ReductionIoDType::Bf16, ReductionIoDType::F32, ReductionIoDType::F32, 9, 20),
            (ReductionIoDType::F32, ReductionIoDType::Bf16, ReductionIoDType::F32, 4, 20),
            (ReductionIoDType::Bf16, ReductionIoDType::F16, ReductionIoDType::Bf16, 4, 32),
            (ReductionIoDType::F32, ReductionIoDType::F32, ReductionIoDType::Bf16, 3, 132),
        ] {
            let rows = 2usize;
            let wcols = ways * cols;
            let up_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.13 - 0.5).sin() * 1.4).collect();
            let st_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.17 + 0.3).cos() * 0.9).collect();
            let dr_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.23 - 0.6).sin() * 0.8).collect();
            let oth_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.19 + 0.1).cos() * 0.6).collect();
            let up_b = encode(up_dt, &up_v);
            let st_b = encode(io_dt, &st_v);
            let dr_b = encode(out_dt, &dr_v);
            let oth_b = encode(io_dt, &oth_v);
            let (io_eb, up_eb, out_eb) = (
                io_dt.element_bytes() as usize,
                up_dt.element_bytes() as usize,
                out_dt.element_bytes() as usize,
            );
            let fwd_spec = mk_gr(io_dt, up_dt, out_dt, ways as u32, 32, cols as u32);
            let fwd = emit_gated_read_ptx_with_facts(fwd_spec, GatedReadHooks::default(), facts).unwrap();
            let run_fwd = |shifts: [usize; 3]| {
                let bufs = vec![prepend(shifts[0], &up_b), prepend(shifts[1], &st_b), vec![0u8; shifts[2] + rows * cols * out_eb]];
                let p = |i: usize| if shifts[i] > 0 { ParamVal::BufFrom(i, shifts[i]) } else { ParamVal::Buf(i) };
                let params = [("p_up", p(0)), ("p_streams", p(1)), ("p_out", p(2)), ("p_rows", ParamVal::U32(rows as u32)), ("p_cols", ParamVal::U32(cols as u32))];
                run_ptx_grid(&fwd.ptx_text, [rows as u32, 1], fwd.threads_per_block, fwd.smem_bytes, &params, bufs).buffers[2][shifts[2]..].to_vec()
            };
            assert_eq!(run_fwd([0, 0, 0]), run_fwd([up_eb, io_eb, out_eb]), "mixed fwd ({io_dt:?}/{up_dt:?}/{out_dt:?}, ways={ways})");

            let bwd = emit_gated_read_ptx_with_facts(
                GatedReadSpec { backward: true, has_other: true, ..fwd_spec },
                GatedReadHooks::default(),
                facts,
            )
            .unwrap();
            let run_bwd = |shifts: [usize; 6]| {
                let bufs = vec![
                    prepend(shifts[0], &up_b),
                    prepend(shifts[1], &st_b),
                    prepend(shifts[2], &dr_b),
                    prepend(shifts[3], &oth_b),
                    vec![0u8; shifts[4] + up_b.len()],
                    vec![0u8; shifts[5] + st_b.len()],
                ];
                let p = |i: usize| if shifts[i] > 0 { ParamVal::BufFrom(i, shifts[i]) } else { ParamVal::Buf(i) };
                let params = [
                    ("p_up", p(0)), ("p_streams", p(1)), ("p_dread", p(2)), ("p_other", p(3)),
                    ("p_dup", p(4)), ("p_dstreams", p(5)), ("p_rows", ParamVal::U32(rows as u32)), ("p_cols", ParamVal::U32(cols as u32)),
                ];
                let res = run_ptx_grid(&bwd.ptx_text, [rows as u32, 1], bwd.threads_per_block, bwd.smem_bytes, &params, bufs);
                (res.buffers[4][shifts[4]..].to_vec(), res.buffers[5][shifts[5]..].to_vec())
            };
            // For `ways == 9`, shift ONLY `p_dup` to verify single-pointer misalignment guards
            // the `ways > 8` paired-loop + odd-tail vectorized path cleanly.
            let bwd_shifts = if ways == 9 { [0, 0, 0, 0, up_eb, 0] } else { [up_eb, io_eb, out_eb, io_eb, up_eb, io_eb] };
            let (vb_up, vb_st) = run_bwd([0; 6]);
            let (sb_up, sb_st) = run_bwd(bwd_shifts);
            assert_eq!(vb_up, sb_up, "mixed bwd d_up ({io_dt:?}/{up_dt:?}/{out_dt:?}, ways={ways})");
            assert_eq!(vb_st, sb_st, "mixed bwd d_streams ({io_dt:?}/{up_dt:?}/{out_dt:?}, ways={ways})");
        }
        let gr_sym = |threads_per_block| {
            emit_gated_read_ptx_with_facts(
                mk_gr(ReductionIoDType::Bf16, ReductionIoDType::F32, ReductionIoDType::F32, 4, threads_per_block, 256),
                GatedReadHooks::default(),
                facts,
            )
            .unwrap()
            .module
            .kernels[0]
            .name
            .clone()
        };
        assert_ne!(gr_sym(32), gr_sym(64), "threads_per_block must disambiguate gated_read symbol");

        // Vectorized hooked `GatedRead` (`streams_prologue`, `Parted(Bf16)` + `Row(F32)` cotangents,
        // and non-float `Row(U8)` scalar fallback): bit-exact vector vs single-pointer misaligned
        // scalar fallback parity.
        {
            use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
            let (rows, cols, ways) = (2usize, 16usize, 4usize);
            let wcols = ways * cols;
            let up_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.13 - 0.5).sin()).collect();
            let st_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.11 + 0.2).cos()).collect();
            let sc_v: Vec<f32> = (0..wcols).map(|i| 0.5 + ((i as f32) * 0.07).sin() * 0.25).collect();
            let dr_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.23 - 0.4).sin()).collect();
            let oth_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.17 + 0.3).cos() * 0.5).collect();
            let res_v: Vec<f32> = (0..rows * wcols).map(|i| ((i as f32) * 0.09 - 0.2).sin() * 0.7).collect();
            let up_b = encode(ReductionIoDType::Bf16, &up_v);
            let st_b = encode(ReductionIoDType::Bf16, &st_v);
            let sc_b = encode(ReductionIoDType::F32, &sc_v);
            let dr_b = encode(ReductionIoDType::Bf16, &dr_v);
            let oth_b = encode(ReductionIoDType::Bf16, &oth_v);
            let res_b = encode(ReductionIoDType::Bf16, &res_v);

            let pro_prog = {
                let mut b = Builder::new(1);
                let l0 = b.lane(0).unwrap();
                let sc = b.side(HookDtype::F32, Index::COL).unwrap();
                let y = b.binary(Binary::Mul, l0, sc).unwrap();
                b.output(y, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let cot_parted = {
                let mut b = Builder::new(ways as u8);
                let side = b
                    .declare(
                        HookDtype::Bf16,
                        Index { group: false, row: Axis::EACH, col: Axis::Parts(ways as u16) },
                    )
                    .unwrap();
                for s in 0..ways as u16 {
                    let ls = b.lane(s as u8).unwrap();
                    let rs = b.entry(side, s).unwrap();
                    let sum = b.binary(Binary::Add, ls, rs).unwrap();
                    b.output(sum, HookDtype::Bf16).unwrap();
                }
                b.finish().unwrap()
            };
            let cot_row_f32 = {
                let mut b = Builder::new(ways as u8);
                let mut acc = b.lane(0).unwrap();
                for s in 1..ways as u8 {
                    let ls = b.lane(s).unwrap();
                    acc = b.binary(Binary::Add, acc, ls).unwrap();
                }
                b.output(acc, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let cot_row_f8 = {
                let mut b = Builder::new(ways as u8);
                let l0 = b.lane(0).unwrap();
                b.output(l0, HookDtype::F8E4M3).unwrap();
                b.finish().unwrap()
            };

            // (a) Forward BF16 + `streams_prologue`: aligned v4 vs misaligned `p_streams` fallback.
            let fwd_spec = mk_gr(ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16, ways as u32, 32, cols as u32);
            let fwd_pro = emit_gated_read_ptx_with_facts(
                fwd_spec,
                GatedReadHooks { streams_prologue: Some(&pro_prog), cotangent: None },
                facts,
            )
            .unwrap();
            let run_fwd_pro = |shift_st: usize| {
                let bufs = vec![up_b.clone(), prepend(shift_st, &st_b), sc_b.clone(), vec![0u8; rows * cols * 2]];
                let params = [
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", if shift_st > 0 { ParamVal::BufFrom(1, shift_st) } else { ParamVal::Buf(1) }),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ];
                run_ptx_grid(&fwd_pro.ptx_text, [rows as u32, 1], fwd_pro.threads_per_block, fwd_pro.smem_bytes, &params, bufs)
                    .buffers[3]
                    .clone()
            };
            assert_eq!(run_fwd_pro(0), run_fwd_pro(2), "hooked fwd streams_prologue vector vs scalar drift");

            // (a2) `ways == 1` forward BF16 + `streams_prologue` verifies `!%p_vnxt` early exit
            //      never reads unwritten prefetch registers.
            let w1_spec = mk_gr(ReductionIoDType::Bf16, ReductionIoDType::Bf16, ReductionIoDType::Bf16, 1, 32, cols as u32);
            let w1_pro = emit_gated_read_ptx_with_facts(
                w1_spec,
                GatedReadHooks { streams_prologue: Some(&pro_prog), cotangent: None },
                facts,
            )
            .unwrap();
            let run_w1 = |shift_st: usize| {
                let w1_up = encode(ReductionIoDType::Bf16, &up_v[..rows * cols]);
                let w1_st = encode(ReductionIoDType::Bf16, &st_v[..rows * cols]);
                let w1_sc = encode(ReductionIoDType::F32, &sc_v[..cols]);
                let bufs = vec![w1_up, prepend(shift_st, &w1_st), w1_sc, vec![0u8; rows * cols * 2]];
                let params = [
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", if shift_st > 0 { ParamVal::BufFrom(1, shift_st) } else { ParamVal::Buf(1) }),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ];
                run_ptx_grid(&w1_pro.ptx_text, [rows as u32, 1], w1_pro.threads_per_block, w1_pro.smem_bytes, &params, bufs)
                    .buffers[3]
                    .clone()
            };
            assert_eq!(run_w1(0), run_w1(2), "ways=1 hooked fwd streams_prologue vector vs scalar drift");

            // (b) Backward BF16 + `streams_prologue` + `has_other` + `Parted(Bf16)` cotangent:
            //     aligned v4 vs ONLY `p_hook_o0` shifted by 2 bytes.
            let bwd_spec = GatedReadSpec { backward: true, has_other: true, ..fwd_spec };
            let bwd_parted = emit_gated_read_ptx_with_facts(
                bwd_spec,
                GatedReadHooks {
                    streams_prologue: Some(&pro_prog),
                    cotangent: Some((&cot_parted, &[CollapsedHookOut::Parted(HookDtype::Bf16)])),
                },
                facts,
            )
            .unwrap();
            let run_bwd_parted = |shift_hko: usize| {
                let bufs = vec![
                    up_b.clone(),
                    st_b.clone(),
                    dr_b.clone(),
                    oth_b.clone(),
                    res_b.clone(),
                    sc_b.clone(),
                    vec![0u8; up_b.len()],
                    vec![0u8; shift_hko + st_b.len()],
                ];
                let params = [
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", ParamVal::Buf(1)),
                    ("p_dread", ParamVal::Buf(2)),
                    ("p_other", ParamVal::Buf(3)),
                    ("p_hook_s0", ParamVal::Buf(4)),
                    ("p_hook_a0", ParamVal::Buf(5)),
                    ("p_dup", ParamVal::Buf(6)),
                    ("p_hook_o0", if shift_hko > 0 { ParamVal::BufFrom(7, shift_hko) } else { ParamVal::Buf(7) }),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ];
                let res = run_ptx_grid(
                    &bwd_parted.ptx_text,
                    [rows as u32, 1],
                    bwd_parted.threads_per_block,
                    bwd_parted.smem_bytes,
                    &params,
                    bufs,
                );
                (res.buffers[6].clone(), res.buffers[7][shift_hko..].to_vec())
            };
            assert_eq!(run_bwd_parted(0), run_bwd_parted(2), "hooked bwd Parted(Bf16) vector vs p_hook_o0 misaligned drift");

            // (c) Backward BF16 + `Row(F32)` cotangent (mixed 4-wide vector: 8B BF16 + 16B F32):
            //     aligned vs ONLY `p_hook_o0` shifted by 4 bytes.
            let bwd_row = emit_gated_read_ptx_with_facts(
                GatedReadSpec { has_other: false, ..bwd_spec },
                GatedReadHooks {
                    streams_prologue: None,
                    cotangent: Some((&cot_row_f32, &[CollapsedHookOut::Row(HookDtype::F32)])),
                },
                facts,
            )
            .unwrap();
            let run_bwd_row = |shift_hko: usize| {
                let bufs = vec![
                    up_b.clone(),
                    st_b.clone(),
                    dr_b.clone(),
                    vec![0u8; up_b.len()],
                    vec![0u8; shift_hko + rows * cols * 4],
                ];
                let params = [
                    ("p_up", ParamVal::Buf(0)),
                    ("p_streams", ParamVal::Buf(1)),
                    ("p_dread", ParamVal::Buf(2)),
                    ("p_dup", ParamVal::Buf(3)),
                    ("p_hook_o0", if shift_hko > 0 { ParamVal::BufFrom(4, shift_hko) } else { ParamVal::Buf(4) }),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ];
                let res = run_ptx_grid(
                    &bwd_row.ptx_text,
                    [rows as u32, 1],
                    bwd_row.threads_per_block,
                    bwd_row.smem_bytes,
                    &params,
                    bufs,
                );
                (res.buffers[3].clone(), res.buffers[4][shift_hko..].to_vec())
            };
            assert_eq!(run_bwd_row(0), run_bwd_row(4), "hooked bwd Row(F32) mixed vector vs p_hook_o0 misaligned drift");

            // (d) Non-16/32-bit `Row(F8E4M3)` cotangent safely stays scalar (`vec_elems == 1`) and certifies.
            let f8_hooks = GatedReadHooks {
                streams_prologue: None,
                cotangent: Some((&cot_row_f8, &[CollapsedHookOut::Row(HookDtype::F8E4M3)])),
            };
            let f8_spec = GatedReadSpec { has_other: false, ..bwd_spec };
            assert_eq!(
                crate::codegen::rows::gated_read::validate_gated_read_spec(f8_spec, f8_hooks, facts)
                    .unwrap()
                    .vec_elems,
                1
            );
            let bwd_f8 = emit_gated_read_ptx_with_facts(f8_spec, f8_hooks, facts).unwrap();
            assert_eq!(bwd_f8.formal_abi.ret_specs[1].dtype_mask, crate::codegen::abi::dtype_bit(crate::codegen::tma::BufferDType::F8E4M3Fn));
        }
    }

    #[test]
    fn mhc_collapsed_formed_matches_raw_reduction_grouping_bit_for_bit() {
        use crate::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};

        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let make_identity_formed = || {
            let mut b = Builder::new(0);
            let s0 = b
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } })
                .unwrap();
            let s1 = b
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } })
                .unwrap();
            b.output(s0, HookDtype::Bf16).unwrap();
            b.output(s1, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let formed_id = make_identity_formed();
        let run_fwd = |k: &crate::codegen::ir::GeneratedKernel, formed: bool, bufs: Vec<Vec<u8>>, rows: usize, cols: usize| {
            let mut params: Vec<(&str, ParamVal)> = if formed {
                vec![
                    ("p_pre", ParamVal::Buf(0)),
                    ("p_w", ParamVal::Buf(1)),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_hook_a1", ParamVal::Buf(2)),
                ]
            } else {
                vec![
                    ("p_streams", ParamVal::Buf(0)),
                    ("p_pre", ParamVal::Buf(1)),
                    ("p_w", ParamVal::Buf(2)),
                ]
            };
            params.extend([
                ("p_y", ParamVal::Buf(3)),
                ("p_read", ParamVal::Buf(4)),
                ("p_msq", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_eps", ParamVal::F32(0.0)),
            ]);
            run_ptx_grid(&k.ptx_text, [rows as u32, 1], k.threads_per_block, k.smem_bytes, &params, bufs)
        };

        let make_mhc_spec = |io_dtype, cols, accurate| MhcCollapsedNormSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype,
            streams: 2,
            has_weight: true,
            weight_offset: false,
            after_cast: false,
            backward: false,
            has_read_cotangent: false,
            accurate,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        };
        let run_bwd = |k: &crate::codegen::ir::GeneratedKernel,
                       formed: bool,
                       o0_off: Option<usize>,
                       bufs: Vec<Vec<u8>>,
                       rows: usize,
                       cols: usize| {
            let mut params: Vec<(&str, ParamVal)> = if formed {
                vec![
                    ("p_pre", ParamVal::Buf(0)),
                    ("p_dy", ParamVal::Buf(1)),
                    ("p_msq", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_hook_a0", ParamVal::Buf(4)),
                    ("p_hook_a1", ParamVal::Buf(4)),
                ]
            } else {
                vec![
                    ("p_streams", ParamVal::Buf(0)),
                    ("p_pre", ParamVal::Buf(1)),
                    ("p_dy", ParamVal::Buf(2)),
                    ("p_msq", ParamVal::Buf(3)),
                    ("p_w", ParamVal::Buf(4)),
                ]
            };
            if let Some(off) = o0_off {
                let o0 = if off == 0 { ParamVal::Buf(7) } else { ParamVal::BufFrom(7, off) };
                params.extend([("p_dpre", ParamVal::Buf(5)), ("p_dw", ParamVal::Buf(6)), ("p_hook_o0", o0)]);
                if bufs.len() > 8 {
                    params.push(("p_hook_o1", ParamVal::Buf(8)));
                }
            } else {
                params.extend([
                    ("p_dstreams", ParamVal::Buf(5)),
                    ("p_dpre", ParamVal::Buf(6)),
                    ("p_dw", ParamVal::Buf(7)),
                ]);
            }
            params.extend([("p_rows", ParamVal::U32(rows as u32)), ("p_cols", ParamVal::U32(cols as u32))]);
            run_ptx_grid(&k.ptx_text, [rows as u32, 1], k.threads_per_block, k.smem_bytes, &params, bufs)
        };
        // and `read = [1.0, 2^-12 × 7]` gives `sumsq = 1.0` under 8-wide grouping vs `> 1.0` under
        // scalar threads; also check unaligned `C = 12` so scalar fallback agrees bit-for-bit too.
        for &(cols, accurate) in &[(8usize, true), (8, false), (12, true)] {
            let rows = 2usize;
            let streams = 2usize;
            let mut st_f32 = vec![0.0f32; rows * streams * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let v0 = if c == 0 {
                        if r == 0 { 1.0f32 } else { 2.0f32 }
                    } else {
                        2.0f32.powi(-12)
                    };
                    st_f32[(r * streams) * cols + c] = bf16_to_f32(f32_to_bf16(v0));
                    st_f32[(r * streams + 1) * cols + c] =
                        bf16_to_f32(f32_to_bf16(((r + c) % 5) as f32 * 0.25));
                }
            }
            let pre_f32: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0];
            let w_f32: Vec<f32> = (0..cols).map(|c| bf16_to_f32(f32_to_bf16(1.0 + (c as f32) * 0.0625))).collect();
            let dy_f32: Vec<f32> = (0..rows * cols)
                .map(|i| bf16_to_f32(f32_to_bf16(if i % cols == 0 { 1.0 } else { 2.0f32.powi(-12) })))
                .collect();

            let fwd_spec = make_mhc_spec(ReductionIoDType::Bf16, cols, accurate);
            let kf_raw = emit_mhc_collapsed_norm_ptx_with_facts(fwd_spec, b200).unwrap();
            let kf_formed = emit_mhc_collapsed_norm_ptx_hooked(
                fwd_spec,
                CollapsedHooks { formed: Some(&formed_id), ..Default::default() },
                b200,
            )
            .unwrap();
            let st_b = bf16_bytes(&st_f32);
            let pre_b = f32_bytes(&pre_f32);
            let w_b = bf16_bytes(&w_f32);
            let dy_b = bf16_bytes(&dy_f32);

            let rf_raw = run_fwd(
                &kf_raw,
                false,
                vec![
                    st_b.clone(),
                    pre_b.clone(),
                    w_b.clone(),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * 4],
                ],
                rows,
                cols,
            );
            let rf_formed = run_fwd(
                &kf_formed,
                true,
                vec![
                    pre_b.clone(),
                    w_b.clone(),
                    st_b.clone(),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * 4],
                ],
                rows,
                cols,
            );
            assert_eq!(rf_formed.buffers[3], rf_raw.buffers[3], "fwd y bits mismatch (cols={cols}, acc={accurate})");
            assert_eq!(rf_formed.buffers[4], rf_raw.buffers[4], "fwd read bits mismatch (cols={cols}, acc={accurate})");
            assert_eq!(rf_formed.buffers[5], rf_raw.buffers[5], "fwd msq bits mismatch (cols={cols}, acc={accurate})");
            if cols == 8 && accurate {
                // Under 8-wide grouping, `1 + 7 * 2^-24 == 1.0`, so `msq[0] == 1.0 / 8.0`.
                assert_eq!(read_f32s(&rf_formed.buffers[5])[0], 0.125f32);
            }

            // Backward raw vs `formed` bit-for-bit equality (same `vlen_bwd` grouping).
            let bwd_spec = MhcCollapsedNormSpec { backward: true, ..fwd_spec };
            let kb_raw = emit_mhc_collapsed_norm_ptx_with_facts(bwd_spec, b200).unwrap();
            let kb_formed = emit_mhc_collapsed_norm_ptx_hooked(
                bwd_spec,
                CollapsedHooks { formed: Some(&formed_id), ..Default::default() },
                b200,
            )
            .unwrap();
            let msq_b = rf_raw.buffers[5].clone();
            let rb_raw = run_bwd(
                &kb_raw,
                false,
                None,
                vec![
                    st_b.clone(),
                    pre_b.clone(),
                    dy_b.clone(),
                    msq_b.clone(),
                    w_b.clone(),
                    vec![0u8; st_b.len()],
                    vec![0u8; pre_b.len()],
                    vec![0u8; rows * cols * 4],
                ],
                rows,
                cols,
            );
            let rb_formed = run_bwd(
                &kb_formed,
                true,
                None,
                vec![
                    pre_b.clone(),
                    dy_b.clone(),
                    msq_b.clone(),
                    w_b.clone(),
                    st_b.clone(),
                    vec![0u8; st_b.len()],
                    vec![0u8; pre_b.len()],
                    vec![0u8; rows * cols * 4],
                ],
                rows,
                cols,
            );
            assert_eq!(rb_formed.buffers[5], rb_raw.buffers[5], "bwd dstreams bits mismatch (cols={cols}, acc={accurate})");
            assert_eq!(rb_formed.buffers[6], rb_raw.buffers[6], "bwd dpre bits mismatch (cols={cols}, acc={accurate})");
            assert_eq!(rb_formed.buffers[7], rb_raw.buffers[7], "bwd dw bits mismatch (cols={cols}, acc={accurate})");

            // Vectorized backward `formed + cotangent` (`Parted` + `RowSums`) matches raw `dstreams`
            // and `dpre`/`dw` bit-for-bit.
            let cot_prog = {
                let mut b = Builder::new(2);
                let l0 = b.lane(0).unwrap();
                let l1 = b.lane(1).unwrap();
                let sc = b.constant(1.0).unwrap();
                let p0 = b.binary(Binary::Mul, l0, sc).unwrap();
                let p1 = b.binary(Binary::Mul, l1, sc).unwrap();
                b.output(p0, HookDtype::Bf16).unwrap();
                b.output(p1, HookDtype::Bf16).unwrap();
                b.output(l0, HookDtype::F32).unwrap();
                b.output(l1, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let cot_outs = [CollapsedHookOut::Parted(HookDtype::Bf16), CollapsedHookOut::RowSums(HookDtype::F32)];
            let kb_both = emit_mhc_collapsed_norm_ptx_hooked(
                bwd_spec,
                CollapsedHooks {
                    formed: Some(&formed_id),
                    cotangent: Some((&cot_prog, &cot_outs)),
                    epilogue: None,
                },
                b200,
            )
            .unwrap();
            let ho_v4_store_count = |k: &crate::codegen::ir::GeneratedKernel| {
                k.module.kernels[0].body.stmts().unwrap().iter().filter(|s| {
                    matches!(
                        s,
                        crate::codegen::inst::PtxStmt::Op {
                            inst: crate::codegen::inst::PtxInst::Store {
                                space: crate::codegen::inst::Space::Global,
                                ty: crate::codegen::ir::PtxType::B32,
                                src,
                                ..
                            },
                            ..
                        } if src.len() == 4
                            && matches!(src[0], crate::codegen::inst::Operand::Reg(ref r) if r.as_str().starts_with("%r_ho"))
                    )
                }).count()
            };
            assert_eq!(
                ho_v4_store_count(&kb_both),
                streams,
                "mhc_collapsed_norm bwd cotangent Parted(Bf16) must emit one v4.b32 store per stream"
            );
            let cot_bufs = |o0: Vec<u8>, o1: Vec<u8>| {
                vec![
                    pre_b.clone(), dy_b.clone(), msq_b.clone(), w_b.clone(), st_b.clone(),
                    vec![0u8; rows * streams * 4], vec![0u8; rows * cols * 4], o0, o1,
                ]
            };
            let rb_both = run_bwd(&kb_both, true, Some(0), cot_bufs(vec![0u8; st_b.len()], vec![0u8; rows * streams * 4]), rows, cols);
            assert_eq!(rb_both.buffers[5], rb_raw.buffers[6], "bwd formed+cot dpre bits mismatch (cols={cols})");
            assert_eq!(rb_both.buffers[6], rb_raw.buffers[7], "bwd formed+cot dw bits mismatch (cols={cols})");
            assert_eq!(rb_both.buffers[7], rb_raw.buffers[5], "bwd formed+cot parted dstreams bits mismatch (cols={cols})");
            // Unaligned `p_hook_o0` (`BufFrom(..., 2)`) must keep Pass-1 reduction grouping
            // identical (`dpre`/`dw` bit-exact) and drain cotangent outputs cleanly via scalar stores.
            let rb_misaligned = run_bwd(
                &kb_both, true, Some(2), cot_bufs(vec![0x5Au8; 2 + st_b.len()], vec![0u8; rows * streams * 4]), rows, cols,
            );
            assert_eq!(rb_misaligned.buffers[5], rb_raw.buffers[6], "bwd misaligned dpre bits mismatch (cols={cols})");
            assert_eq!(rb_misaligned.buffers[6], rb_raw.buffers[7], "bwd misaligned dw bits mismatch (cols={cols})");
            assert_eq!(&rb_misaligned.buffers[7][..2], &[0x5Au8; 2]);
            assert_eq!(&rb_misaligned.buffers[7][2..], &rb_raw.buffers[5][..], "bwd misaligned p_hook_o0 mismatch (cols={cols})");
            // Mixed widening `Parted(F32)` (`2 x v4.b32` per stream) + `Row(Bf16)` (`v4.b32`) matches raw `dstreams`.
            let cot_mix = {
                let mut b = Builder::new(2);
                let (l0, l1) = (b.lane(0).unwrap(), b.lane(1).unwrap());
                let sum = b.binary(Binary::Add, l0, l1).unwrap();
                b.output(l0, HookDtype::F32).unwrap();
                b.output(l1, HookDtype::F32).unwrap();
                b.output(sum, HookDtype::Bf16).unwrap();
                b.finish().unwrap()
            };
            let mix_outs = [CollapsedHookOut::Parted(HookDtype::F32), CollapsedHookOut::Row(HookDtype::Bf16)];
            let kb_mix = emit_mhc_collapsed_norm_ptx_hooked(
                bwd_spec,
                CollapsedHooks { formed: Some(&formed_id), cotangent: Some((&cot_mix, &mix_outs)), epilogue: None },
                b200,
            )
            .unwrap();
            assert_eq!(
                ho_v4_store_count(&kb_mix),
                streams * 2 + 1,
                "mhc_collapsed_norm bwd Parted(F32)+Row(Bf16) must emit 2*S + 1 v4.b32 stores"
            );
            // 4-stream `Parted(F32)` + `Row(Bf16)` (previously 36 > 32 words) drains in 16B vector groups.
            let cot_4s = {
                let mut b = Builder::new(4);
                let ls: Vec<_> = (0..4u8).map(|s| b.lane(s).unwrap()).collect();
                for &l in &ls {
                    b.output(l, HookDtype::F32).unwrap();
                }
                let s01 = b.binary(Binary::Add, ls[0], ls[1]).unwrap();
                b.output(s01, HookDtype::Bf16).unwrap();
                b.finish().unwrap()
            };
            let kb_4s = emit_mhc_collapsed_norm_ptx_hooked(
                MhcCollapsedNormSpec { streams: 4, threads_per_block: 0, row_width_hint: 4096, ..bwd_spec },
                CollapsedHooks { cotangent: Some((&cot_4s, &mix_outs)), ..Default::default() },
                b200,
            )
            .unwrap();
            assert_eq!(
                ho_v4_store_count(&kb_4s),
                4 * 2 + 1,
                "4-stream Parted(F32)+Row(Bf16) must drain via 9 v4.b32 stores within hardware reg budget"
            );
            // 4-stream `Parted(Bf16)` + `RowSums(F32)` backward must pass `audit_protocol` (incl.
            // `CoalescedStores` across >=2 rows on both `dpre` and `RowSums`) and agree across
            // aligned and misaligned (`+4`) `p_dpre`/`p_hook_o1` buffers.
            if cols == 8 && !accurate {
                let cot_4rs = {
                    let mut b = Builder::new(4);
                    let ls: Vec<_> = (0..4u8).map(|s| b.lane(s).unwrap()).collect();
                    for &l in &ls {
                        b.output(l, HookDtype::Bf16).unwrap();
                    }
                    for &l in &ls {
                        b.output(l, HookDtype::F32).unwrap();
                    }
                    b.finish().unwrap()
                };
                let outs_4rs = [CollapsedHookOut::Parted(HookDtype::Bf16), CollapsedHookOut::RowSums(HookDtype::F32)];
                let kb_4rs = emit_mhc_collapsed_norm_ptx_hooked(
                    MhcCollapsedNormSpec { streams: 4, threads_per_block: 64, ..bwd_spec },
                    CollapsedHooks { cotangent: Some((&cot_4rs, &outs_4rs)), ..Default::default() },
                    b200,
                )
                .unwrap();
                let audited_4rs = crate::codegen::protocol::audit_protocol(
                    &kb_4rs.module.kernels[0], &kb_4rs.formal_abi, b200, kb_4rs.turns,
                )
                .expect("4-stream mhc_collapsed_norm bwd must pass protocol audit");
                assert!(
                    audited_4rs.defects.is_empty(),
                    "4-stream mhc_collapsed_norm bwd must have zero overlap/CoalescedStores defects: {:?}",
                    audited_4rs.defects
                );
                let run_4rs = |off_dp: usize, off_rs: usize| {
                    let st4 = bf16_bytes(&vec![0.5f32; rows * 4 * cols]);
                    let pre4 = f32_bytes(&[0.25, 0.5, 0.75, 1.0, 1.0, 0.75, 0.5, 0.25]);
                    let params = [
                        ("p_streams", ParamVal::Buf(0)), ("p_pre", ParamVal::Buf(1)),
                        ("p_dy", ParamVal::Buf(2)), ("p_msq", ParamVal::Buf(3)), ("p_w", ParamVal::Buf(4)),
                        ("p_dpre", if off_dp == 0 { ParamVal::Buf(5) } else { ParamVal::BufFrom(5, off_dp) }),
                        ("p_dw", ParamVal::Buf(6)), ("p_hook_o0", ParamVal::Buf(7)),
                        ("p_hook_o1", if off_rs == 0 { ParamVal::Buf(8) } else { ParamVal::BufFrom(8, off_rs) }),
                        ("p_rows", ParamVal::U32(rows as u32)), ("p_cols", ParamVal::U32(cols as u32)),
                    ];
                    run_ptx_grid(
                        &kb_4rs.ptx_text, [rows as u32, 1], kb_4rs.threads_per_block, kb_4rs.smem_bytes, &params,
                        vec![
                            st4, pre4, dy_b.clone(), msq_b.clone(), w_b.clone(),
                            vec![0x5Au8; off_dp + rows * 4 * 4], vec![0u8; rows * cols * 4],
                            vec![0u8; rows * 4 * cols * 2], vec![0x5Au8; off_rs + rows * 4 * 4],
                        ],
                    )
                };
                let r_al = run_4rs(0, 0);
                let r_mis = run_4rs(4, 4);
                assert_eq!(&r_mis.buffers[5][..4], &[0x5Au8; 4]);
                assert_eq!(&r_mis.buffers[5][4..], &r_al.buffers[5][..], "4-stream misaligned dpre mismatch");
                assert_eq!(&r_mis.buffers[8][..4], &[0x5Au8; 4]);
                assert_eq!(&r_mis.buffers[8][4..], &r_al.buffers[8][..], "4-stream misaligned RowSums mismatch");

                // 16-stream `RowSums(F8E4M3)` (16 B/row) must also pass `audit_protocol`
                // (`CoalescedStores` via packed `v4.b32` FP8 drains) and match aligned vs `+1` unaligned.
                let cot_16fp8 = {
                    let mut b = Builder::new(16);
                    for s in 0..16u8 {
                        let l = b.lane(s).unwrap();
                        b.output(l, HookDtype::F8E4M3).unwrap();
                    }
                    b.finish().unwrap()
                };
                let outs_16fp8 = [CollapsedHookOut::RowSums(HookDtype::F8E4M3)];
                let kb_16fp8 = emit_mhc_collapsed_norm_ptx_hooked(
                    MhcCollapsedNormSpec { streams: 16, threads_per_block: 64, ..bwd_spec },
                    CollapsedHooks { cotangent: Some((&cot_16fp8, &outs_16fp8)), ..Default::default() },
                    b200,
                )
                .unwrap();
                let aud_16fp8 = crate::codegen::protocol::audit_protocol(
                    &kb_16fp8.module.kernels[0], &kb_16fp8.formal_abi, b200, kb_16fp8.turns,
                )
                .expect("16-stream FP8 RowSums bwd must pass protocol audit");
                assert!(
                    aud_16fp8.defects.is_empty(),
                    "16-stream FP8 RowSums bwd must have zero CoalescedStores defects: {:?}",
                    aud_16fp8.defects
                );
                let run_16fp8 = |off_rs: usize| {
                    let st16 = bf16_bytes(&(0..rows * 16 * cols).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect::<Vec<_>>());
                    let pre16 = f32_bytes(&(0..rows * 16).map(|i| 0.1 + 0.05 * ((i % 5) as f32)).collect::<Vec<_>>());
                    let params = [
                        ("p_streams", ParamVal::Buf(0)), ("p_pre", ParamVal::Buf(1)),
                        ("p_dy", ParamVal::Buf(2)), ("p_msq", ParamVal::Buf(3)), ("p_w", ParamVal::Buf(4)),
                        ("p_dpre", ParamVal::Buf(5)), ("p_dw", ParamVal::Buf(6)),
                        ("p_hook_o0", if off_rs == 0 { ParamVal::Buf(7) } else { ParamVal::BufFrom(7, off_rs) }),
                        ("p_rows", ParamVal::U32(rows as u32)), ("p_cols", ParamVal::U32(cols as u32)),
                    ];
                    run_ptx_grid(
                        &kb_16fp8.ptx_text, [rows as u32, 1], kb_16fp8.threads_per_block, kb_16fp8.smem_bytes, &params,
                        vec![
                            st16, pre16, dy_b.clone(), msq_b.clone(), w_b.clone(),
                            vec![0u8; rows * 16 * 4], vec![0u8; rows * cols * 4],
                            vec![0x5Au8; off_rs + rows * 16],
                        ],
                    )
                };
                let fp8_al = run_16fp8(0);
                let fp8_mis = run_16fp8(1);
                assert_eq!(fp8_mis.buffers[7][0], 0x5Au8);
                assert_eq!(&fp8_mis.buffers[7][1..], &fp8_al.buffers[7][..], "16-stream misaligned FP8 RowSums mismatch");
            }
            let rb_mix = run_bwd(
                &kb_mix, true, Some(0), cot_bufs(vec![0u8; rows * streams * cols * 4], vec![0u8; rows * cols * 2]), rows, cols,
            );
            let rb_mix_mis = run_bwd(
                &kb_mix, true, Some(4), cot_bufs(vec![0x5Au8; 4 + rows * streams * cols * 4], vec![0u8; rows * cols * 2]), rows, cols,
            );
            assert_eq!(&rb_mix_mis.buffers[7][..4], &[0x5Au8; 4]);
            assert_eq!(&rb_mix_mis.buffers[7][4..], &rb_mix.buffers[7][..], "bwd misaligned Parted(F32) mismatch (cols={cols})");
            assert_eq!(rb_mix_mis.buffers[8], rb_mix.buffers[8], "bwd misaligned mix Row(Bf16) mismatch (cols={cols})");
            let raw_dstreams = read_bf16s(&rb_raw.buffers[5]);
            assert_eq!(read_f32s(&rb_mix.buffers[7]), raw_dstreams, "bwd Parted(F32) vec store mismatch (cols={cols})");
            let raw_ref = raw_dstreams.as_slice();
            let want_row_sum: Vec<f32> = (0..rows)
                .flat_map(|r| {
                    (0..cols).map(move |c| {
                        let a = raw_ref[(r * streams) * cols + c];
                        let b = raw_ref[(r * streams + 1) * cols + c];
                        bf16_to_f32(f32_to_bf16(a + b))
                    })
                })
                .collect();
            assert_eq!(read_bf16s(&rb_mix.buffers[8]), want_row_sum, "bwd Row(Bf16) vec store mismatch (cols={cols})");
            let got_rowsums = read_f32s(&rb_both.buffers[8]);
            assert_eq!(got_rowsums.len(), rows * streams);
            for r in 0..rows {
                for s in 0..streams {
                    let base = (r * streams + s) * cols;
                    let exp: f32 = raw_dstreams[base..base + cols].iter().copied().sum();
                    let got = got_rowsums[r * streams + s];
                    assert!(
                        (got - exp).abs() <= 1e-4,
                        "bwd formed+cot RowSums mismatch at (r={r}, s={s}, cols={cols}): {got} vs {exp}"
                    );
                }
            }
        }

        // Mixed-width epilogue msq parity (`F32` streams/read, `C = 4`, 2 rows so row 1 BF16 `y`
        // starts at offset 8 mod 16): BF16 `y` (8B `v2.b32` store) vs widening F32 epilogue
        // (16B `v4.f32` store) + `formed` must both run the 4-wide vector reduction on row 1,
        // giving bit-exact `msq[1] == 0.25` (`sumsq = 1.0`, not scalar `1.0 + 2^-23`).
        {
            let rows = 2usize;
            let cols = 4usize;
            let streams = 2usize;
            let row_vals = [1.0f32, 2.0f32.powi(-12), 2.0f32.powi(-12), 2.0f32.powi(-12)];
            let mut st_f32 = vec![0.0f32; rows * streams * cols];
            for r in 0..rows {
                let off = r * streams * cols;
                st_f32[off..off + cols].copy_from_slice(&row_vals);
            }
            let pre_b = f32_bytes(&[1.0, 0.0, 1.0, 0.0]);
            let st_b = f32_bytes(&st_f32);
            let w_b = f32_bytes(&[1.0; 4]);
            let formed_f32 = {
                let mut b = Builder::new(0);
                let s0 = b.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } }).unwrap();
                let s1 = b.side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } }).unwrap();
                b.output(s0, HookDtype::F32).unwrap();
                b.output(s1, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let ep_widen = {
                let mut b = Builder::new(1);
                let l0 = b.lane(0).unwrap();
                let r = b.round(HookDtype::Bf16, l0).unwrap();
                b.output(r, HookDtype::F32).unwrap();
                b.finish().unwrap()
            };
            let spec = make_mhc_spec(ReductionIoDType::F32, 4, true);
            let k_bf16_y = emit_mhc_collapsed_norm_ptx_with_options(
                spec,
                MhcCollapsedOptions { out_dtype: Some(ReductionIoDType::Bf16), ..Default::default() },
                CollapsedHooks::default(),
                b200,
            )
            .unwrap();
            let k_f32_ep = emit_mhc_collapsed_norm_ptx_with_options(
                spec,
                MhcCollapsedOptions::default(),
                CollapsedHooks { formed: Some(&formed_f32), cotangent: None, epilogue: Some(&ep_widen) },
                b200,
            )
            .unwrap();
            let r_bf = run_fwd(
                &k_bf16_y,
                false,
                vec![st_b.clone(), pre_b.clone(), w_b.clone(), vec![0u8; rows * cols * 2], vec![0u8; rows * cols * 4], vec![0u8; rows * 4]],
                rows,
                cols,
            );
            let r_ep = run_fwd(
                &k_f32_ep,
                true,
                vec![pre_b, w_b, st_b, vec![0u8; rows * cols * 4], vec![0u8; rows * cols * 4], vec![0u8; rows * 4]],
                rows,
                cols,
            );
            assert_eq!(r_ep.buffers[4], r_bf.buffers[4], "mixed-width read mismatch");
            assert_eq!(r_ep.buffers[5], r_bf.buffers[5], "mixed-width msq mismatch on row 1");
            assert_eq!(read_f32s(&r_bf.buffers[5]), vec![0.25f32, 0.25f32]);
        }
    }

    fn decode_row_io(bytes: &[u8], dt: ReductionIoDType) -> Vec<f32> {
        match dt {
            ReductionIoDType::F32 => read_f32s(bytes),
            ReductionIoDType::Bf16 => read_bf16s(bytes),
            ReductionIoDType::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect(),
        }
    }

    fn encode_row_io(vals: &[f32], dt: ReductionIoDType) -> Vec<u8> {
        match dt {
            ReductionIoDType::F32 => f32_bytes(vals),
            ReductionIoDType::Bf16 => bf16_bytes(vals),
            ReductionIoDType::F16 => vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
        }
    }

    fn quant_row_io(v: f32, dt: ReductionIoDType) -> f32 {
        match dt {
            ReductionIoDType::F32 => v,
            ReductionIoDType::Bf16 => bf16_to_f32(f32_to_bf16(v)),
            ReductionIoDType::F16 => f16_to_f32(f32_to_f16(v)),
        }
    }

    #[test]
    fn gather_row_vectorized_matches_scalar_across_mixed_dtypes_routes_and_alignment() {
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let encode_io = encode_row_io;
        let quant_io = quant_row_io;

        // 1. `GatherSum`: aligned 128-bit `v4` vs misaligned-buffer scalar fallback across
        //    uniform BF16/F16 (`routes=8`/`12` hoisted, `routes=32` & `512t` `routes=8` looped),
        //    BF16->F32, F32->BF16 (`cols=4` 8B `v2.b32` row-1 parity), and non-16B stride (`cols=20`).
        for &(io_dt, out_dt, routes, cols, tpb, has_w, has_init) in &[
            (ReductionIoDType::Bf16, ReductionIoDType::Bf16, 8usize, 24usize, 64u32, true, true),
            (ReductionIoDType::F16, ReductionIoDType::F16, 8, 24, 64, true, true),
            (ReductionIoDType::Bf16, ReductionIoDType::F32, 8, 16, 64, true, true),
            (ReductionIoDType::F32, ReductionIoDType::Bf16, 4, 4, 64, true, true),
            (ReductionIoDType::Bf16, ReductionIoDType::Bf16, 12, 16, 64, true, false),
            (ReductionIoDType::Bf16, ReductionIoDType::Bf16, 32, 16, 64, true, false),
            (ReductionIoDType::Bf16, ReductionIoDType::F32, 8, 16, 512, true, true),
            (ReductionIoDType::Bf16, ReductionIoDType::Bf16, 8, 20, 64, false, true),
        ] {
            let src_rows = 5usize;
            let tokens = 2usize;
            let src_f32: Vec<f32> = (0..src_rows * cols)
                .map(|i| quant_io((((i * 7 + 3) % 19) as f32 - 9.0) * 0.25, io_dt))
                .collect();
            let tbl: Vec<i32> = (0..tokens * routes)
                .map(|i| match i % 5 {
                    1 => -1,
                    3 => 99,
                    _ => (i % src_rows) as i32,
                })
                .collect();
            let wgt: Vec<f32> = (0..tokens * routes).map(|i| 0.125 * ((i % 7) as f32 + 1.0)).collect();
            let init_f32: Vec<f32> = (0..tokens * cols)
                .map(|i| quant_io(if i % 3 == 0 { 16.0 } else { -0.5 * (i % 5) as f32 }, out_dt))
                .collect();

            let k = emit_gather_row_ptx_with_facts(
                GatherRowSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: io_dt,
                    out_dtype: out_dt,
                    kind: GatherRowKind::GatherSum,
                    routes: routes as u32,
                    has_weights: has_w,
                    has_initial: has_init,
                    uses_pdl: false,
                    threads_per_block: tpb,
                    row_width_hint: cols as u32,
                },
                b200,
            )
            .unwrap();
            let src_b = encode_io(&src_f32, io_dt);
            let tbl_b = s32_bytes(&tbl);
            let wgt_b = f32_bytes(&wgt);
            let init_b = encode_io(&init_f32, out_dt);
            let out_len = tokens * cols * (out_dt.element_bytes() as usize);
            let pad = out_dt.element_bytes() as usize;

            let run_sum = |misalign_out: bool| {
                let mut params = vec![
                    ("p_rows", ParamVal::Buf(0)),
                    ("p_table", ParamVal::Buf(1)),
                ];
                let mut bufs = vec![src_b.clone(), tbl_b.clone()];
                if has_w {
                    params.push(("p_weights", ParamVal::Buf(bufs.len())));
                    bufs.push(wgt_b.clone());
                }
                if has_init {
                    params.push(("p_init", ParamVal::Buf(bufs.len())));
                    bufs.push(init_b.clone());
                }
                let out_idx = bufs.len();
                if misalign_out {
                    params.push(("p_out", ParamVal::BufFrom(out_idx, pad)));
                    bufs.push(vec![0u8; pad + out_len]);
                } else {
                    params.push(("p_out", ParamVal::Buf(out_idx)));
                    bufs.push(vec![0u8; out_len]);
                }
                params.extend([
                    ("p_src_rows", ParamVal::U32(src_rows as u32)),
                    ("p_tokens", ParamVal::U32(tokens as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ]);
                let res = run_ptx_grid(&k.ptx_text, [tokens as u32, 1], k.threads_per_block, k.smem_bytes, &params, bufs);
                if misalign_out { res.buffers[out_idx][pad..].to_vec() } else { res.buffers[out_idx].clone() }
            };
            let vec_out = run_sum(false);
            let sca_out = run_sum(true);
            assert_eq!(
                vec_out, sca_out,
                "gather_sum vec vs scalar mismatch (io={io_dt:?}, out={out_dt:?}, routes={routes}, cols={cols}, tpb={tpb})"
            );
            let mut want_f32 = vec![0.0f32; tokens * cols];
            for t in 0..tokens {
                for c in 0..cols {
                    let mut acc = 0.0f32;
                    for r in 0..routes {
                        let idx = tbl[t * routes + r];
                        if idx >= 0 && (idx as usize) < src_rows {
                            let v = src_f32[(idx as usize) * cols + c];
                            acc = if has_w { v.mul_add(wgt[t * routes + r], acc) } else { acc + v };
                        }
                    }
                    if has_init {
                        acc += init_f32[t * cols + c];
                    }
                    want_f32[t * cols + c] = acc;
                }
            }
            assert_eq!(
                vec_out,
                encode_io(&want_f32, out_dt),
                "gather_sum exact oracle mismatch (io={io_dt:?}, out={out_dt:?}, routes={routes}, cols={cols}, tpb={tpb})"
            );
        }

        let run_gather_dot = |k: &crate::codegen::ir::GeneratedKernel,
                              src_b: &[u8],
                              tbl_b: &[u8],
                              ag_b: &[u8],
                              src_rows: usize,
                              tokens: usize,
                              cols: usize,
                              routes: usize,
                              misalign_pad: usize|
         -> Vec<u8> {
            let (ag_param, ag_buf) = if misalign_pad > 0 {
                let mut padded = vec![0u8; misalign_pad];
                padded.extend_from_slice(ag_b);
                (ParamVal::BufFrom(2, misalign_pad), padded)
            } else {
                (ParamVal::Buf(2), ag_b.to_vec())
            };
            run_ptx_grid(
                &k.ptx_text,
                [tokens as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_rows", ParamVal::Buf(0)),
                    ("p_table", ParamVal::Buf(1)),
                    ("p_against", ag_param),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_src_rows", ParamVal::U32(src_rows as u32)),
                    ("p_tokens", ParamVal::U32(tokens as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![src_b.to_vec(), tbl_b.to_vec(), ag_buf, vec![0u8; tokens * routes * 4]],
            )
            .buffers[3]
                .clone()
        };

        // Distinct thread counts emit distinct symbols (stride & hoisting differ).
        let emit_sum_tpb = |threads_per_block| {
            emit_gather_row_ptx_with_facts(
                GatherRowSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: ReductionIoDType::Bf16,
                    out_dtype: ReductionIoDType::F32,
                    kind: GatherRowKind::GatherSum,
                    routes: 8,
                    has_weights: true,
                    has_initial: true,
                    uses_pdl: false,
                    threads_per_block,
                    row_width_hint: 4096,
                },
                b200,
            )
            .unwrap()
        };
        assert_ne!(emit_sum_tpb(256).module.kernels[0].name, emit_sum_tpb(512).module.kernels[0].name);

        // 2. `GatherDot`: vectorized `fused_dot` (`routes=8`/`12` within 64t scratch budget) and
        //    unfused loop (`routes=20` exceeding `2 warps * routes * 4 = 160 > 128B` scratch)
        //    across BF16/F16/F32, aligned vs misaligned-`p_against` scalar fallback, and non-16B stride.
        for &(io_dt, routes, cols) in &[
            (ReductionIoDType::Bf16, 8usize, 24usize),
            (ReductionIoDType::F16, 8, 24),
            (ReductionIoDType::Bf16, 12, 24),
            (ReductionIoDType::Bf16, 20, 24),
            (ReductionIoDType::F32, 8, 12),
            (ReductionIoDType::Bf16, 8, 20),
        ] {
            let src_rows = 5usize;
            let tokens = 2usize;
            let src_f32: Vec<f32> = (0..src_rows * cols)
                .map(|i| quant_io((((i * 11 + 5) % 17) as f32 - 8.0) * 0.25, io_dt))
                .collect();
            let ag_f32: Vec<f32> = (0..tokens * cols)
                .map(|i| quant_io((((i * 5 + 1) % 13) as f32 - 6.0) * 0.25, io_dt))
                .collect();
            let tbl: Vec<i32> = (0..tokens * routes)
                .map(|i| if i % 4 == 1 { -1 } else if i % 4 == 3 { 77 } else { (i % src_rows) as i32 })
                .collect();
            let k = emit_gather_row_ptx_with_facts(
                GatherRowSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: io_dt,
                    out_dtype: ReductionIoDType::F32,
                    kind: GatherRowKind::GatherDot,
                    routes: routes as u32,
                    has_weights: false,
                    has_initial: false,
                    uses_pdl: false,
                    threads_per_block: 64,
                    row_width_hint: cols as u32,
                },
                b200,
            )
            .unwrap();
            let src_b = encode_io(&src_f32, io_dt);
            let tbl_b = s32_bytes(&tbl);
            let ag_b = encode_io(&ag_f32, io_dt);
            let pad = io_dt.element_bytes() as usize;
            let vec_out = run_gather_dot(&k, &src_b, &tbl_b, &ag_b, src_rows, tokens, cols, routes, 0);
            let sca_out = run_gather_dot(&k, &src_b, &tbl_b, &ag_b, src_rows, tokens, cols, routes, pad);
            assert_eq!(
                vec_out, sca_out,
                "gather_dot aligned vs misaligned grouping mismatch (io={io_dt:?}, routes={routes}, cols={cols})"
            );
            let got = read_f32s(&vec_out);
            for t in 0..tokens {
                for r in 0..routes {
                    let idx = tbl[t * routes + r];
                    let exp = if idx >= 0 && (idx as usize) < src_rows {
                        (0..cols)
                            .map(|c| (src_f32[(idx as usize) * cols + c] as f64) * (ag_f32[t * cols + c] as f64))
                            .sum::<f64>()
                    } else {
                        0.0
                    };
                    let actual = got[t * routes + r] as f64;
                    assert!(
                        (actual - exp).abs() <= 1e-4,
                        "gather_dot mismatch (io={io_dt:?}, routes={routes}, cols={cols}) at ({t},{r}): {actual} vs {exp}"
                    );
                }
            }
        }

        // 3. `GatherDot` alignment-invariant cancellation witness for both fused (`routes=4`,
        //    `routes=12` within 64t scratch) and looped (`routes=20` exceeding 128B scratch) paths:
        //    `row=[64, 1, -64, 0]`, `against=[64, 2^-12, 64, 0]` must preserve exact 16B per-thread
        //    grouping across aligned `v4` and misaligned `BufFrom(4)`.
        let cancel_row = f32_bytes(&[64.0, 1.0, -64.0, 0.0]);
        let cancel_ag = f32_bytes(&[64.0, 2.0f32.powi(-12), 64.0, 0.0]);
        for routes in [4usize, 12, 20] {
            let tbl = s32_bytes(&vec![0i32; routes]);
            let k = emit_gather_row_ptx_with_facts(
                GatherRowSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: ReductionIoDType::F32,
                    out_dtype: ReductionIoDType::F32,
                    kind: GatherRowKind::GatherDot,
                    routes: routes as u32,
                    has_weights: false,
                    has_initial: false,
                    uses_pdl: false,
                    threads_per_block: 64,
                    row_width_hint: 4,
                },
                b200,
            )
            .unwrap();
            let aligned = run_gather_dot(&k, &cancel_row, &tbl, &cancel_ag, 1, 1, 4, routes, 0);
            let misaligned = run_gather_dot(&k, &cancel_row, &tbl, &cancel_ag, 1, 1, 4, routes, 4);
            assert_eq!(aligned, misaligned, "gather_dot cancellation alignment drift (routes={routes})");
            assert_eq!(read_f32s(&aligned), vec![0.0f32; routes]);
        }

        // 4. Persistent grid-stride execution (`grid.x = 3 < tokens = 11`) + zero-SMEM direct
        //    routes (`routes = 8`) + `cheapest_row_spec` zero-dead-thread selection on `cols = 2048` BF16.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let moe_spec = GatherRowSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            out_dtype: ReductionIoDType::Bf16,
            kind: GatherRowKind::GatherSum,
            routes: 8,
            has_weights: true,
            has_initial: true,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 2048,
        };
        let picked = crate::codegen::cost::cheapest_row_spec(
            crate::codegen::cost::RowPriceSpec::GatherRow(moe_spec),
            131_072,
            2048,
            &b300,
        )
        .expect("cheapest_row_spec GatherRow B300 2048");
        let picked_threads = picked.requested_threads();
        assert!(
            picked_threads > 0 && picked_threads <= 256,
            "cols=2048 BF16 has 256 v4 vectors; must never pick >256 dead threads, got {picked_threads}"
        );
        let p_tokens = 11usize;
        let p_cols = 24usize;
        let p_src_rows = 7usize;
        let p_routes = 8usize;
        let p_src_f32: Vec<f32> = (0..p_src_rows * p_cols)
            .map(|i| quant_io((((i * 7 + 3) % 19) as f32 - 9.0) * 0.25, ReductionIoDType::Bf16))
            .collect();
        let p_tbl: Vec<i32> = (0..p_tokens * p_routes)
            .map(|i| if i % 5 == 0 { -1 } else if i % 7 == 0 { 99 } else { (i % p_src_rows) as i32 })
            .collect();
        let p_wgt: Vec<f32> = (0..p_tokens * p_routes).map(|i| 0.125 * ((i % 7) as f32 + 1.0)).collect();
        let p_init_f32: Vec<f32> = (0..p_tokens * p_cols)
            .map(|i| quant_io((i % 9) as f32 * 0.5 - 2.0, ReductionIoDType::Bf16))
            .collect();
        let pk_sum = emit_gather_row_ptx_with_facts(
            GatherRowSpec { threads_per_block: 128, ..moe_spec },
            b300,
        )
        .unwrap();
        assert_eq!(pk_sum.smem_bytes, 0, "direct 8-route GatherSum must use 0 SMEM and 0 barriers");
        let p_res = run_ptx_grid(
            &pk_sum.ptx_text,
            [3, 1],
            pk_sum.threads_per_block,
            pk_sum.smem_bytes,
            &[
                ("p_rows", ParamVal::Buf(0)),
                ("p_table", ParamVal::Buf(1)),
                ("p_weights", ParamVal::Buf(2)),
                ("p_init", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_src_rows", ParamVal::U32(p_src_rows as u32)),
                ("p_tokens", ParamVal::U32(p_tokens as u32)),
                ("p_cols", ParamVal::U32(p_cols as u32)),
            ],
            vec![
                encode_io(&p_src_f32, ReductionIoDType::Bf16),
                s32_bytes(&p_tbl),
                f32_bytes(&p_wgt),
                encode_io(&p_init_f32, ReductionIoDType::Bf16),
                vec![0u8; p_tokens * p_cols * 2],
            ],
        );
        let mut p_want = vec![0.0f32; p_tokens * p_cols];
        for t in 0..p_tokens {
            for c in 0..p_cols {
                let mut acc = 0.0f32;
                for r in 0..p_routes {
                    let idx = p_tbl[t * p_routes + r];
                    if idx >= 0 && (idx as usize) < p_src_rows {
                        acc = p_src_f32[(idx as usize) * p_cols + c].mul_add(p_wgt[t * p_routes + r], acc);
                    }
                }
                p_want[t * p_cols + c] = acc + p_init_f32[t * p_cols + c];
            }
        }
        assert_eq!(p_res.buffers[4], encode_io(&p_want, ReductionIoDType::Bf16), "persistent grid GatherSum mismatch");

        let pk_dot = emit_gather_row_ptx_with_facts(
            GatherRowSpec {
                kind: GatherRowKind::GatherDot,
                out_dtype: ReductionIoDType::F32,
                has_weights: false,
                has_initial: false,
                threads_per_block: 64,
                ..moe_spec
            },
            b300,
        )
        .unwrap();
        let dot_res = run_ptx_grid(
            &pk_dot.ptx_text,
            [3, 1],
            pk_dot.threads_per_block,
            pk_dot.smem_bytes,
            &[
                ("p_rows", ParamVal::Buf(0)),
                ("p_table", ParamVal::Buf(1)),
                ("p_against", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_src_rows", ParamVal::U32(p_src_rows as u32)),
                ("p_tokens", ParamVal::U32(p_tokens as u32)),
                ("p_cols", ParamVal::U32(p_cols as u32)),
            ],
            vec![
                encode_io(&p_src_f32, ReductionIoDType::Bf16),
                s32_bytes(&p_tbl),
                encode_io(&p_init_f32, ReductionIoDType::Bf16),
                vec![0u8; p_tokens * p_routes * 4],
            ],
        );
        let got_dot = read_f32s(&dot_res.buffers[3]);
        for t in 0..p_tokens {
            for r in 0..p_routes {
                let idx = p_tbl[t * p_routes + r];
                let exp: f64 = if idx >= 0 && (idx as usize) < p_src_rows {
                    (0..p_cols)
                        .map(|c| f64::from(p_src_f32[(idx as usize) * p_cols + c]) * f64::from(p_init_f32[t * p_cols + c]))
                        .sum()
                } else {
                    0.0
                };
                assert!((f64::from(got_dot[t * p_routes + r]) - exp).abs() <= 1e-3);
            }
        }
    }

    #[test]
    fn mixed_sources_vectorized_matches_scalar_and_cancellation() {
        let b200 = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).unwrap();
        let encode_io = encode_row_io;
        let quant_io = quant_row_io;

        // Distinct thread counts & q_stage_cols emit distinct entry symbols.
        let mk_spec = |threads_per_block, row_width_hint| MixedSourcesSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::Bf16,
            kind: MixedSourcesKind::Anchored,
            sources: 3,
            scaled: true,
            has_known: true,
            has_valid: true,
            shifted: true,
            accurate: false,
            uses_pdl: false,
            threads_per_block,
            row_width_hint,
        };
        let tbl_opts = MixedSourcesOptions {
            backward: false,
            last_partial: false,
            emit_stream: false,
            table_rows: 4,
            want_dweights: false,
        };
        assert_ne!(
            emit_mixed_sources_ptx_with_options(mk_spec(64, 256), tbl_opts, b200).unwrap().module.kernels[0].name,
            emit_mixed_sources_ptx_with_options(mk_spec(256, 256), tbl_opts, b200).unwrap().module.kernels[0].name,
        );
        assert_ne!(
            emit_mixed_sources_ptx_with_options(mk_spec(64, 0), tbl_opts, b200).unwrap().module.kernels[0].name,
            emit_mixed_sources_ptx_with_options(mk_spec(64, 256), tbl_opts, b200).unwrap().module.kernels[0].name,
        );

        // Tight-SMEM `want_dweights` boundary: `Sm86` 256t with `table_rows=25000` leaves exactly
        // one 1024 B `dweights` tile past the base head; verify exact planning on `sm86` and full
        // emission + protocol certification on an isomorphic small-trip tight budget (`1408 B`,
        // `table_rows=8`, `k_tile=1`) so the symbolic protocol audit finishes in milliseconds.
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();
        let tight_spec = MixedSourcesSpec {
            target_sm: TargetSm::Sm86,
            sources: 4,
            threads_per_block: 256,
            row_width_hint: 0,
            ..mk_spec(256, 0)
        };
        let tight_opts = MixedSourcesOptions {
            backward: true,
            last_partial: false,
            emit_stream: true,
            table_rows: 25_000,
            want_dweights: true,
        };
        let tight_plan = plan_mixed_sources_with_options(tight_spec, tight_opts, sm86).unwrap();
        assert!(tight_plan.formal_abi.smem_bytes <= sm86.max_smem_bytes);
        let small_tight_facts = NvidiaTargetFacts { max_smem_bytes: 1_408, ..sm86 };
        let small_tight_opts = MixedSourcesOptions { table_rows: 8, ..tight_opts };
        let tight_k = emit_mixed_sources_ptx_with_options(tight_spec, small_tight_opts, small_tight_facts).unwrap();
        assert!(tight_k.smem_bytes <= small_tight_facts.max_smem_bytes);
        audit_kernel_ir(&tight_k.module.kernels[0]).unwrap();

        // 1. Aligned vector (`v4.f32`/`v2.b32`) vs misaligned-`p_query` (`BufFrom(pad=4)`) scalar
        //    fallback across BF16/F16/F32, Anchored/Mixture, shifted/unshifted, last_partial,
        //    emit_stream, hardware-derived `pass1_batch > 4` (`sources = 6` in 1 chunk and
        //    `sources = 9` across 2 uneven chunks `5 + 4` at `64t`), and table-folded +
        //    `want_dweights`: every output buffer must be bitwise equal.
        for &(io_dt, kind, shifted, last_partial, emit_stream, table_rows, cols, n_src, threads) in &[
            (ReductionIoDType::Bf16, MixedSourcesKind::Anchored, true, true, true, 0u32, 16usize, 3usize, 32u32),
            (ReductionIoDType::F16, MixedSourcesKind::Mixture, false, false, true, 0, 12, 3, 32),
            (ReductionIoDType::F32, MixedSourcesKind::Anchored, true, true, true, 4, 8, 3, 32),
            (ReductionIoDType::Bf16, MixedSourcesKind::Anchored, true, false, false, 4, 16, 3, 32),
            (ReductionIoDType::Bf16, MixedSourcesKind::Anchored, true, true, true, 4, 5, 3, 32),
            (ReductionIoDType::Bf16, MixedSourcesKind::Anchored, true, true, true, 0, 32, 6, 64),
            (ReductionIoDType::Bf16, MixedSourcesKind::Anchored, true, true, true, 0, 32, 9, 64),
        ] {
            let rows = 2usize;
            let exp_n = if last_partial { n_src - 1 } else { n_src };
            let r_tbl = if table_rows > 0 { table_rows as usize } else { rows };
            let is_anch = matches!(kind, MixedSourcesKind::Anchored);
            let has_state = shifted || last_partial;
            let out_eb = if shifted { io_dt.element_bytes() as usize } else { 4 };
            let io_eb = io_dt.element_bytes() as usize;

            let srcs: Vec<f32> = (0..rows * exp_n * cols)
                .map(|i| quant_io((((i * 7 + 3) % 19) as f32 - 9.0) * 0.25, io_dt))
                .collect();
            let weights: Vec<f32> = (0..rows * r_tbl).map(|i| if i % 3 == 0 { 0.0 } else { 0.25 * ((i % 5) as f32 + 1.0) }).collect();
            let q: Vec<f32> = (0..r_tbl * cols).map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.125).collect();
            let starts: Vec<f32> = (0..n_src).map(|i| 0.2 + 0.15 * (i as f32)).collect();
            let bias: Vec<f32> = (0..r_tbl * n_src * cols).map(|i| (((i * 3 + 2) % 13) as f32 - 6.0) * 0.125).collect();
            let known: Vec<f32> = (0..r_tbl * n_src).map(|i| 0.1 * ((i % 7) as f32 - 3.0)).collect();
            let valid: Vec<f32> = vec![1.0; n_src];
            let state: Vec<f32> = (0..rows * cols).map(|i| quant_io((((i * 11 + 1) % 15) as f32 - 7.0) * 0.25, io_dt)).collect();
            let anchor: Vec<f32> = (0..rows * cols).map(|i| quant_io((((i * 13 + 5) % 15) as f32 - 7.0) * 0.25, io_dt)).collect();
            let dout: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let v = (((i * 9 + 4) % 17) as f32 - 8.0) * 0.125;
                    if shifted { quant_io(v, io_dt) } else { v }
                })
                .collect();
            let dstr: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let v = (((i * 6 + 2) % 13) as f32 - 6.0) * 0.125;
                    if shifted { quant_io(v, io_dt) } else { v }
                })
                .collect();

            let spec = MixedSourcesSpec {
                target_sm: TargetSm::Sm100a,
                io_dtype: io_dt,
                kind,
                sources: n_src as u32,
                scaled: true,
                has_known: true,
                has_valid: true,
                shifted,
                accurate: false,
                uses_pdl: false,
                threads_per_block: threads,
                row_width_hint: cols as u32,
            };
            let count_bar_sync = |k: &crate::codegen::ir::GeneratedKernel| {
                k.module.kernels[0]
                    .body
                    .stmts()
                    .unwrap()
                    .iter()
                    .filter(|s| {
                        matches!(
                            s,
                            crate::codegen::inst::PtxStmt::Op {
                                inst: crate::codegen::inst::PtxInst::BarSync { .. },
                                ..
                            }
                        )
                    })
                    .count()
            };
            for backward in [false, true] {
                let opts = MixedSourcesOptions {
                    backward,
                    last_partial,
                    emit_stream,
                    table_rows,
                    want_dweights: backward && table_rows > 0,
                };
                let k = emit_mixed_sources_ptx_with_options(spec, opts, b200).unwrap();
                if threads == 64 && backward && (n_src == 6 || n_src == 9) {
                    // `n_src = 6` fits in one hardware-derived Pass-1 chunk (`<= 4` `bar.sync`);
                    // `n_src = 9` splits into two balanced chunks `5 + 4` (`<= 5` `bar.sync`).
                    let max_bars = if n_src == 6 { 4 } else { 5 };
                    assert!(
                        count_bar_sync(&k) <= max_bars,
                        "batched MixedSources bwd (n_src={n_src}) must collapse Pass-1 barriers: got {} > {max_bars}",
                        count_bar_sync(&k)
                    );
                }
                let run_ms = |misalign_q: bool| -> Vec<Vec<u8>> {
                    let mut params: Vec<(&str, ParamVal)> = Vec::new();
                    let mut bufs: Vec<Vec<u8>> = Vec::new();
                    params.push(("p_sources", ParamVal::Buf(bufs.len())));
                    bufs.push(encode_io(&srcs, io_dt));
                    if table_rows > 0 {
                        params.push(("p_weights", ParamVal::Buf(bufs.len())));
                        bufs.push(f32_bytes(&weights));
                    }
                    let qb = f32_bytes(&q);
                    if misalign_q {
                        let mut qp = vec![0u8; 4];
                        qp.extend_from_slice(&qb);
                        params.push(("p_query", ParamVal::BufFrom(bufs.len(), 4)));
                        bufs.push(qp);
                    } else {
                        params.push(("p_query", ParamVal::Buf(bufs.len())));
                        bufs.push(qb);
                    }
                    params.push(("p_starts", ParamVal::Buf(bufs.len())));
                    bufs.push(f32_bytes(&starts));
                    if is_anch {
                        params.push(("p_bias", ParamVal::Buf(bufs.len())));
                        bufs.push(f32_bytes(&bias));
                    }
                    params.push(("p_known", ParamVal::Buf(bufs.len())));
                    bufs.push(f32_bytes(&known));
                    params.push(("p_valid", ParamVal::Buf(bufs.len())));
                    bufs.push(f32_bytes(&valid));
                    if has_state {
                        params.push(("p_state", ParamVal::Buf(bufs.len())));
                        bufs.push(encode_io(&state, io_dt));
                    }
                    if last_partial {
                        params.push(("p_anchor", ParamVal::Buf(bufs.len())));
                        bufs.push(encode_io(&anchor, io_dt));
                    }
                    if backward {
                        params.push(("p_dout", ParamVal::Buf(bufs.len())));
                        bufs.push(if shifted { encode_io(&dout, io_dt) } else { f32_bytes(&dout) });
                        if emit_stream {
                            params.push(("p_dstream", ParamVal::Buf(bufs.len())));
                            bufs.push(if shifted { encode_io(&dstr, io_dt) } else { f32_bytes(&dstr) });
                        }
                    }
                    let ret_start = bufs.len();
                    let grid_x = if backward && table_rows > 0 { 2u32 } else { rows as u32 };
                    if !backward {
                        params.push(("p_out", ParamVal::Buf(bufs.len())));
                        bufs.push(vec![0u8; rows * cols * out_eb]);
                        if emit_stream {
                            params.push(("p_stream_out", ParamVal::Buf(bufs.len())));
                            bufs.push(vec![0u8; rows * cols * out_eb]);
                        }
                    } else {
                        params.push(("p_dsources", ParamVal::Buf(bufs.len())));
                        bufs.push(vec![0u8; rows * exp_n * cols * io_eb]);
                        params.push(("p_dquery", ParamVal::Buf(bufs.len())));
                        bufs.push(vec![0u8; (if table_rows > 0 { grid_x as usize * r_tbl } else { rows }) * cols * 4]);
                        params.push(("p_dstarts", ParamVal::Buf(bufs.len())));
                        bufs.push(vec![0u8; rows * n_src * 4]);
                        if is_anch {
                            params.push(("p_dbias", ParamVal::Buf(bufs.len())));
                            bufs.push(vec![0u8; (if table_rows > 0 { grid_x as usize * r_tbl } else { rows }) * n_src * cols * 4]);
                        }
                        params.push(("p_dknown", ParamVal::Buf(bufs.len())));
                        bufs.push(vec![0u8; rows * n_src * 4]);
                        if has_state {
                            params.push(("p_dstate", ParamVal::Buf(bufs.len())));
                            bufs.push(vec![0u8; rows * cols * io_eb]);
                        }
                        if last_partial {
                            params.push(("p_danchor", ParamVal::Buf(bufs.len())));
                            bufs.push(vec![0u8; rows * cols * io_eb]);
                        }
                        if opts.want_dweights {
                            params.push(("p_dweights", ParamVal::Buf(bufs.len())));
                            bufs.push(vec![0u8; rows * r_tbl * 4]);
                        }
                    }
                    params.push(("p_rows", ParamVal::U32(rows as u32)));
                    params.push(("p_cols", ParamVal::U32(cols as u32)));
                    if table_rows > 0 {
                        params.push(("p_weight_rows", ParamVal::U32(rows as u32)));
                    }
                    params.push(("p_eps", ParamVal::F32(1e-6)));
                    let res = run_ptx_grid(&k.ptx_text, [grid_x, 1], k.threads_per_block, k.smem_bytes, &params, bufs);
                    res.buffers[ret_start..].to_vec()
                };
                let aligned = run_ms(false);
                let misaligned = run_ms(true);
                assert_eq!(
                    aligned,
                    misaligned,
                    "mixed_sources vec vs scalar mismatch (io={io_dt:?}, kind={kind:?}, bwd={backward}, tbl={table_rows}, cols={cols})"
                );
                // On non-multiple-of-4 `cols = 5` (scalar `%p_l0..3` tail in both runs), verify
                // the final column `c = 4` of forward `stream_out = sum_s start_s * v_s` against
                // an independent oracle so a dropped tail lane cannot pass silently.
                if !backward && cols == 5 && emit_stream {
                    let got_str = read_bf16s(&aligned[1]);
                    for r_idx in 0..rows {
                        let c = cols - 1;
                        let mut acc = 0.0f32;
                        for s in 0..n_src {
                            let v = if last_partial && s == n_src - 1 {
                                quant_io(state[r_idx * cols + c] - anchor[r_idx * cols + c], io_dt)
                            } else {
                                srcs[(r_idx * exp_n + s) * cols + c]
                            };
                            acc = starts[s].mul_add(v, acc);
                        }
                        let exp = quant_io(acc, io_dt);
                        assert_eq!(
                            got_str[r_idx * cols + c].to_bits(),
                            exp.to_bits(),
                            "cols=5 tail stream_out oracle mismatch at row {r_idx}"
                        );
                    }
                }
            }
        }

        // 2. FP32 cancellation witness (`cols = 4`, `v0 = [64, 1, -64, 0]`, `v1 = [1, 0, -1, 0]`
        //    orthogonal to `q = [64, 2^-12, 64, 0]`): under 4-lane sequential chunking both dots
        //    equal 0, so shares equal starts (0.5) and forward departure is exact zero across both
        //    aligned `v4.f32` and misaligned `BufFrom(4)`.
        let c_src = f32_bytes(&[64.0, 1.0, -64.0, 0.0, 1.0, 0.0, -1.0, 0.0]);
        let c_q = f32_bytes(&[64.0, 2.0f32.powi(-12), 64.0, 0.0]);
        let c_st = f32_bytes(&[0.5, 0.5]);
        let c_do = f32_bytes(&[1.0, -0.5, 0.25, 0.75]);
        let c_spec = MixedSourcesSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            kind: MixedSourcesKind::Mixture,
            sources: 2,
            scaled: true,
            has_known: false,
            has_valid: false,
            shifted: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: 4,
        };
        for backward in [false, true] {
            let k = emit_mixed_sources_ptx_with_options(
                c_spec,
                MixedSourcesOptions { backward, ..Default::default() },
                b200,
            )
            .unwrap();
            let run_c = |misalign: bool| {
                let (qp, qb) = if misalign {
                    let mut p = vec![0u8; 4];
                    p.extend_from_slice(&c_q);
                    (ParamVal::BufFrom(1, 4), p)
                } else {
                    (ParamVal::Buf(1), c_q.clone())
                };
                let mut params = vec![
                    ("p_sources", ParamVal::Buf(0)),
                    ("p_query", qp),
                    ("p_starts", ParamVal::Buf(2)),
                ];
                let mut bufs = vec![c_src.clone(), qb, c_st.clone()];
                let ret_start = if !backward {
                    params.push(("p_out", ParamVal::Buf(3)));
                    bufs.push(vec![0u8; 16]);
                    3
                } else {
                    params.push(("p_dout", ParamVal::Buf(3)));
                    bufs.push(c_do.clone());
                    params.push(("p_dsources", ParamVal::Buf(4)));
                    bufs.push(vec![0u8; 32]);
                    params.push(("p_dquery", ParamVal::Buf(5)));
                    bufs.push(vec![0u8; 16]);
                    params.push(("p_dstarts", ParamVal::Buf(6)));
                    bufs.push(vec![0u8; 8]);
                    4
                };
                params.extend([
                    ("p_rows", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(4)),
                    ("p_eps", ParamVal::F32(1e-6)),
                ]);
                run_ptx_grid(&k.ptx_text, [1, 1], k.threads_per_block, k.smem_bytes, &params, bufs).buffers
                    [ret_start..]
                    .to_vec()
            };
            let aligned = run_c(false);
            let misaligned = run_c(true);
            assert_eq!(aligned, misaligned, "mixed_sources cancellation alignment drift (bwd={backward})");
            if !backward {
                assert_eq!(read_f32s(&aligned[0]), vec![0.0f32; 4], "equal-logit departure must be exact zero");
            }
        }

        // 3. Multi-tile `want_dweights` (`k_tile < r`, forcing `L_dwt_loop`) cancellation witness
        //    plus non-multiple-of-4 (`cols = 5`) tail guard: `max_smem_bytes = 1024`, `r = 8`,
        //    `threads = 32` gives `k_tile = 6 < 8`, exercising BOTH tile 0 (`0..6`) and extra tile
        //    1 (`6..8`) with large cancelling `bias`/`q` values across aligned vs misaligned `p_query`.
        let mut tiny_smem = b200;
        tiny_smem.max_smem_bytes = 1024;
        let mt_r = 8usize;
        let mt_n = 2usize;
        let mt_cols = 4usize;
        let mt_spec = MixedSourcesSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            kind: MixedSourcesKind::Anchored,
            sources: mt_n as u32,
            scaled: true,
            has_known: false,
            has_valid: false,
            shifted: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 0,
        };
        let mt_opts = MixedSourcesOptions {
            backward: true,
            last_partial: false,
            emit_stream: false,
            table_rows: mt_r as u32,
            want_dweights: true,
        };
        let k_mt = emit_mixed_sources_ptx_with_options(mt_spec, mt_opts, tiny_smem).unwrap();
        let mt_srcs = f32_bytes(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let mt_w = f32_bytes(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let mut mt_q = vec![0.0f32; mt_r * mt_cols];
        let mut mt_bias = vec![0.0f32; mt_r * mt_n * mt_cols];
        for knot in [0usize, 6] {
            // Source 0 adds +4096 on lanes 0..3; source 1 adds -4096; `dq * q` adds 2^-12 on lane 1,
            // so source-major 4-lane order vs lane-interleaved order yields different FP32 bits!
            mt_q[knot * mt_cols..knot * mt_cols + 4].copy_from_slice(&[64.0, 2.0f32.powi(-12), -64.0, 0.0]);
            mt_bias[(knot * mt_n) * mt_cols..(knot * mt_n) * mt_cols + 4]
                .copy_from_slice(&[4096.0, 2.0f32.powi(-12), -4096.0, 1.0]);
            mt_bias[(knot * mt_n + 1) * mt_cols..(knot * mt_n + 1) * mt_cols + 4]
                .copy_from_slice(&[-4096.0, 1.0, 4096.0, 2.0f32.powi(-12)]);
        }
        let mt_st = f32_bytes(&[0.5, 0.5]);
        let mt_do = f32_bytes(&[1.0, 1.0, 1.0, 1.0]);
        let mt_qb = f32_bytes(&mt_q);
        let mt_bb = f32_bytes(&mt_bias);
        let run_mt = |misalign: bool| {
            let (qp, qb) = if misalign {
                let mut p = vec![0u8; 4];
                p.extend_from_slice(&mt_qb);
                (ParamVal::BufFrom(2, 4), p)
            } else {
                (ParamVal::Buf(2), mt_qb.clone())
            };
            run_ptx_grid(
                &k_mt.ptx_text,
                [1, 1],
                k_mt.threads_per_block,
                k_mt.smem_bytes,
                &[
                    ("p_sources", ParamVal::Buf(0)),
                    ("p_weights", ParamVal::Buf(1)),
                    ("p_query", qp),
                    ("p_starts", ParamVal::Buf(3)),
                    ("p_bias", ParamVal::Buf(4)),
                    ("p_dout", ParamVal::Buf(5)),
                    ("p_dsources", ParamVal::Buf(6)),
                    ("p_dquery", ParamVal::Buf(7)),
                    ("p_dstarts", ParamVal::Buf(8)),
                    ("p_dbias", ParamVal::Buf(9)),
                    ("p_dweights", ParamVal::Buf(10)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(mt_cols as u32)),
                    ("p_weight_rows", ParamVal::U32(1)),
                    ("p_eps", ParamVal::F32(1e-6)),
                ],
                vec![
                    mt_srcs.clone(),
                    mt_w.clone(),
                    qb,
                    mt_st.clone(),
                    mt_bb.clone(),
                    mt_do.clone(),
                    vec![0u8; mt_n * mt_cols * 4],
                    vec![0u8; mt_r * mt_cols * 4],
                    vec![0u8; mt_n * 4],
                    vec![0u8; mt_r * mt_n * mt_cols * 4],
                    vec![0u8; mt_r * 4],
                ],
            )
            .buffers[6..]
                .to_vec()
        };
        let mt_aligned = run_mt(false);
        let mt_misaligned = run_mt(true);
        assert_eq!(mt_aligned, mt_misaligned, "multi-tile dweights cancellation alignment drift");
        let want_dw = 2.0f32 + 2.0f32.powi(-12);
        let mut exp_dw = vec![0.0f32; mt_r];
        exp_dw[0] = want_dw;
        exp_dw[6] = want_dw;
        assert_eq!(
            read_f32s(&mt_aligned[4]),
            exp_dw,
            "multi-tile dweights oracle mismatch (tile 0 knot 0 and extra tile 1 knot 6)"
        );
    }

    #[test]
    fn row_chain_vectorized_matches_scalar_and_cancellation() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};

        let decode = decode_row_io;

        // 1. Mixed-width & streaming/staged parity across all reductions + ops (aligned vs misaligned scalar fallback):
        //    includes F32->BF16 at cols=132 (264 B stride = 8 mod 16 -> vectorized v2.b32), BF16->F32 (2x v4.f32)
        //    LayerNorm with TeeAuxOut(0) before PreSubRed verified against an independent f64 oracle,
        //    F16->F16 staged Softmax, and pure pointwise with non-multiple tail.
        type RowChainCase<'a> = (
            &'a str,
            ReductionIoDType,
            ReductionIoDType,
            RowChainReduce,
            usize,
            usize,
            u32,
            &'a [RowChainOp],
            &'a [RowChainOp],
        );
        let cases: &[RowChainCase<'_>] = &[
            (
                "f32_to_bf16_rmsnorm_132",
                ReductionIoDType::F32,
                ReductionIoDType::Bf16,
                RowChainReduce::RmsNorm { has_weight: true, weight_offset: true },
                2,
                132,
                132,
                &[RowChainOp::AddSide(0), RowChainOp::TeeAuxOut(0)],
                &[RowChainOp::Gelu],
            ),
            (
                "bf16_to_f32_layernorm_stream",
                ReductionIoDType::Bf16,
                ReductionIoDType::F32,
                RowChainReduce::LayerNorm { has_weight: true, has_bias: true },
                2,
                72,
                0,
                &[RowChainOp::SubSide(0), RowChainOp::ScaleConst(0.5f32.to_bits())],
                &[RowChainOp::Tanh, RowChainOp::TeeAuxOut(0), RowChainOp::PreSubRed],
            ),
            (
                "f16_softmax_staged",
                ReductionIoDType::F16,
                ReductionIoDType::F16,
                RowChainReduce::Softmax,
                2,
                40,
                40,
                &[RowChainOp::BiasConst((-0.25f32).to_bits())],
                &[RowChainOp::ReluSq],
            ),
            (
                "bf16_pointwise_tail_75",
                ReductionIoDType::Bf16,
                ReductionIoDType::Bf16,
                RowChainReduce::None,
                2,
                75,
                0,
                &[RowChainOp::MulSide(0), RowChainOp::CastRoundIo],
                &[RowChainOp::Silu, RowChainOp::TeeAuxOut(0)],
            ),
            (
                "f32_mean_prediv",
                ReductionIoDType::F32,
                ReductionIoDType::F32,
                RowChainReduce::Mean,
                2,
                20,
                20,
                &[RowChainOp::Abs, RowChainOp::BiasConst(1.0f32.to_bits())],
                &[RowChainOp::PreDivRed],
            ),
        ];

        for &(label, in_dt, out_dt, reduce, rows, cols, width_hint, pre, post) in cases {
            let num_sides = u32::from(pre.iter().chain(post).any(|op| {
                matches!(op, RowChainOp::AddSide(_) | RowChainOp::SubSide(_) | RowChainOp::MulSide(_))
            }));
            let num_aux_outs = u32::from(
                pre.iter().chain(post).any(|op| matches!(op, RowChainOp::TeeAuxOut(_))),
            );
            let has_w = matches!(
                reduce,
                RowChainReduce::RmsNorm { has_weight: true, .. }
                    | RowChainReduce::LayerNorm { has_weight: true, .. }
            );
            let has_b = matches!(reduce, RowChainReduce::LayerNorm { has_bias: true, .. });
            let k = emit_row_chain_ptx(
                RowChainSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: in_dt,
                    out_dtype: out_dt,
                    reduce,
                    num_sides,
                    num_aux_outs,
                    eps_bits: 1e-5f32.to_bits(),
                    accurate: true,
                    uses_pdl: false,
                    threads_per_block: 64,
                    row_width_hint: width_hint,
                },
                pre,
                post,
            )
            .unwrap();
            let x_vals: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.13)
                .collect();
            let s_vals: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.11)
                .collect();
            let w_vals: Vec<f32> = (0..cols).map(|c| 0.8 + ((c % 7) as f32) * 0.05).collect();
            let b_vals: Vec<f32> = (0..cols).map(|c| ((c % 5) as f32 - 2.0) * 0.04).collect();
            let in_eb = in_dt.element_bytes() as usize;
            let out_eb = out_dt.element_bytes() as usize;

            let kp = &k.module.kernels[0].params;
            let run = |shift_out_only: bool, shift_x: bool| {
                let mut params: Vec<(&str, ParamVal)> = Vec::new();
                let mut bufs: Vec<Vec<u8>> = Vec::new();
                let x_raw = encode_row_io(&x_vals, in_dt);
                if shift_x {
                    let mut b = vec![0u8; in_eb];
                    b.extend_from_slice(&x_raw);
                    params.push((kp[params.len()].name.as_str(), ParamVal::BufFrom(bufs.len(), in_eb)));
                    bufs.push(b);
                } else {
                    params.push((kp[params.len()].name.as_str(), ParamVal::Buf(bufs.len())));
                    bufs.push(x_raw);
                }
                if num_sides == 1 {
                    params.push((kp[params.len()].name.as_str(), ParamVal::Buf(bufs.len())));
                    bufs.push(encode_row_io(&s_vals, in_dt));
                }
                if has_w {
                    params.push((kp[params.len()].name.as_str(), ParamVal::Buf(bufs.len())));
                    bufs.push(encode_row_io(&w_vals, in_dt));
                }
                if has_b {
                    params.push((kp[params.len()].name.as_str(), ParamVal::Buf(bufs.len())));
                    bufs.push(encode_row_io(&b_vals, in_dt));
                }
                let out_idx = bufs.len();
                let out_shift = if shift_out_only { out_eb } else { 0 };
                params.push((
                    kp[params.len()].name.as_str(),
                    if out_shift > 0 {
                        ParamVal::BufFrom(out_idx, out_shift)
                    } else {
                        ParamVal::Buf(out_idx)
                    },
                ));
                bufs.push(vec![0u8; out_shift + rows * cols * out_eb]);
                let aux_idx = if num_aux_outs == 1 {
                    let idx = bufs.len();
                    params.push((kp[params.len()].name.as_str(), ParamVal::Buf(idx)));
                    bufs.push(vec![0u8; rows * cols * in_eb]);
                    Some(idx)
                } else {
                    None
                };
                params.push((kp[params.len()].name.as_str(), ParamVal::U32(rows as u32)));
                params.push((kp[params.len()].name.as_str(), ParamVal::U32(cols as u32)));
                let res = run_ptx_grid(&k.ptx_text, [rows as u32, 1], k.threads_per_block, k.smem_bytes, &params, bufs);
                let out = decode(&res.buffers[out_idx][out_shift..], out_dt);
                let aux = aux_idx.map(|i| decode(&res.buffers[i], in_dt));
                (out, aux)
            };

            let (aligned_out, aligned_aux) = run(false, false);
            let (mis_x_out, mis_x_aux) = run(false, true);
            assert_eq!(aligned_out, mis_x_out, "{label}: aligned vs misaligned p_x drift");
            assert_eq!(aligned_aux, mis_x_aux, "{label}: aligned vs misaligned aux drift");
            if in_dt == ReductionIoDType::F32 && out_dt == ReductionIoDType::Bf16 {
                let (mis_out, _) = run(true, false);
                assert_eq!(aligned_out, mis_out, "{label}: misaligned p_out-only drift");
            }
            if matches!(reduce, RowChainReduce::LayerNorm { .. }) {
                // Independent f64 oracle checking LayerNorm (variance, weight, bias, Tanh) via `aux0`
                // and `PreSubRed` (`pre - sum(pre)`) via `out`.
                let aux = aligned_aux.as_ref().expect("layernorm tee aux");
                for r in 0..rows {
                    let pre_r: Vec<f64> = (0..cols)
                        .map(|c| {
                            let xv = f64::from(quant_row_io(x_vals[r * cols + c], in_dt));
                            let sv = f64::from(quant_row_io(s_vals[r * cols + c], in_dt));
                            (xv - sv) * 0.5
                        })
                        .collect();
                    let sum: f64 = pre_r.iter().sum();
                    let mean = sum / (cols as f64);
                    let var = pre_r.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (cols as f64);
                    let inv = 1.0 / (var + 1e-5f64).sqrt();
                    for c in 0..cols {
                        let wv = f64::from(quant_row_io(w_vals[c], in_dt));
                        let bv = f64::from(quant_row_io(b_vals[c], in_dt));
                        let want_aux = (((pre_r[c] - mean) * inv) * wv + bv).tanh();
                        let want_out = pre_r[c] - sum;
                        assert!(
                            (f64::from(aux[r * cols + c]) - want_aux).abs() < 1e-2,
                            "layernorm aux oracle ({r},{c}): got={} exp={want_aux}",
                            aux[r * cols + c]
                        );
                        assert!(
                            (f64::from(aligned_out[r * cols + c]) - want_out).abs() < 1e-4,
                            "layernorm PreSubRed oracle ({r},{c}): got={} exp={want_out}",
                            aligned_out[r * cols + c]
                        );
                    }
                }
            }
        }

        // 2. Alignment-invariant FP32 cancellation witness (`[64, 2^-20, -64, 1]`):
        //    sequential lane order gives `(((64 + 2^-20) - 64) + 1) == 1.0` (since 2^-20 < ULP(64)/2),
        //    whereas the old 1-lane-per-thread butterfly paired `(64 + -64) + (2^-20 + 1) == 1 + 2^-20`.
        //    Both aligned (vectorized v4) and misaligned (`BufFrom(0, 4)`, chunked scalar) must yield 1.0.
        let base = RowChainSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            out_dtype: ReductionIoDType::Bf16,
            reduce: RowChainReduce::RmsNorm { has_weight: true, weight_offset: false },
            num_sides: 0,
            num_aux_outs: 0,
            eps_bits: 1e-6f32.to_bits(),
            accurate: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: 128,
        };
        let sum_spec = RowChainSpec {
            io_dtype: ReductionIoDType::F32,
            out_dtype: ReductionIoDType::F32,
            reduce: RowChainReduce::Sum,
            accurate: true,
            row_width_hint: 4,
            ..base
        };
        let run_f32_row4 = |k: &crate::codegen::ir::GeneratedKernel, vals: &[f32], shift: usize| {
            let mut xb = vec![0u8; shift];
            xb.extend_from_slice(&f32_bytes(vals));
            let px = if shift > 0 { ParamVal::BufFrom(0, shift) } else { ParamVal::Buf(0) };
            let kp = &k.module.kernels[0].params;
            let params = [
                (kp[0].name.as_str(), px),
                (kp[1].name.as_str(), ParamVal::Buf(1)),
                (kp[2].name.as_str(), ParamVal::U32(1)),
                (kp[3].name.as_str(), ParamVal::U32(4)),
            ];
            read_f32s(&run_ptx_grid(&k.ptx_text, [1, 1], k.threads_per_block, k.smem_bytes, &params, vec![xb, vec![0u8; 16]]).buffers[1])
        };
        let cancel_x = [64.0f32, 2.0f32.powi(-20), -64.0, 1.0];
        let sum_k = emit_row_chain_ptx(sum_spec, &[], &[]).unwrap();
        let c_al = run_f32_row4(&sum_k, &cancel_x, 0);
        let c_mis = run_f32_row4(&sum_k, &cancel_x, 4);
        assert_eq!(c_al, vec![1.0f32; 4], "aligned cancellation must follow sequential chunk order");
        assert_eq!(c_al, c_mis, "aligned vs misaligned cancellation drift");

        // 3. Distinct CUPTI symbols across threads, stage_cap (staged vs streaming), and eps_bits.
        let s0 = emit_row_chain_ptx(base, &[], &[]).unwrap().module.kernels[0].name.clone();
        let s_t = emit_row_chain_ptx(RowChainSpec { threads_per_block: 128, ..base }, &[], &[])
            .unwrap()
            .module
            .kernels[0]
            .name
            .clone();
        let s_st = emit_row_chain_ptx(RowChainSpec { row_width_hint: 0, ..base }, &[], &[])
            .unwrap()
            .module
            .kernels[0]
            .name
            .clone();
        let s_eps = emit_row_chain_ptx(
            RowChainSpec { eps_bits: 1e-5f32.to_bits(), ..base },
            &[],
            &[],
        )
        .unwrap()
        .module
        .kernels[0]
        .name
        .clone();
        assert_ne!(s0, s_t, "threads_per_block must disambiguate row_chain symbol");
        assert_ne!(s0, s_st, "stage_cap_elems must disambiguate row_chain symbol");
        assert_ne!(s0, s_eps, "eps_bits must disambiguate row_chain symbol");

        // Distinct symbols & ABIs across RMSNorm/LayerNorm option flags and pre/post op splits.
        let s_wo = emit_row_chain_ptx(
            RowChainSpec {
                reduce: RowChainReduce::RmsNorm { has_weight: true, weight_offset: true },
                ..base
            },
            &[],
            &[],
        )
        .unwrap();
        let s_nw = emit_row_chain_ptx(
            RowChainSpec {
                reduce: RowChainReduce::RmsNorm { has_weight: false, weight_offset: false },
                ..base
            },
            &[],
            &[],
        )
        .unwrap();
        assert_ne!(s0, s_wo.module.kernels[0].name, "weight_offset must disambiguate rmsnorm symbol");
        assert_ne!(s0, s_nw.module.kernels[0].name, "has_weight must disambiguate rmsnorm symbol");
        assert_eq!(s_wo.formal_abi.arg_specs.len(), 2);
        assert_eq!(s_nw.formal_abi.arg_specs.len(), 1);

        let ln_wb = emit_row_chain_ptx(
            RowChainSpec { reduce: RowChainReduce::LayerNorm { has_weight: true, has_bias: true }, ..base },
            &[],
            &[],
        )
        .unwrap();
        let ln_w = emit_row_chain_ptx(
            RowChainSpec { reduce: RowChainReduce::LayerNorm { has_weight: true, has_bias: false }, ..base },
            &[],
            &[],
        )
        .unwrap();
        let ln_0 = emit_row_chain_ptx(
            RowChainSpec { reduce: RowChainReduce::LayerNorm { has_weight: false, has_bias: false }, ..base },
            &[],
            &[],
        )
        .unwrap();
        assert_ne!(ln_wb.module.kernels[0].name, ln_w.module.kernels[0].name, "has_bias must disambiguate layernorm");
        assert_ne!(ln_w.module.kernels[0].name, ln_0.module.kernels[0].name, "has_weight must disambiguate layernorm");
        assert_eq!(ln_wb.formal_abi.arg_specs.len(), 3);
        assert_eq!(ln_w.formal_abi.arg_specs.len(), 2);
        assert_eq!(ln_0.formal_abi.arg_specs.len(), 1);

        let split_a = emit_row_chain_ptx(sum_spec, &[RowChainOp::Neg, RowChainOp::Abs], &[RowChainOp::Silu]).unwrap();
        let split_b = emit_row_chain_ptx(sum_spec, &[RowChainOp::Neg], &[RowChainOp::Abs, RowChainOp::Silu]).unwrap();
        assert_ne!(
            split_a.module.kernels[0].name, split_b.module.kernels[0].name,
            "pre/post boundary must disambiguate row_chain symbol"
        );
        // Verify distinct execution outputs on `[1.0, -2.0, 0.5, -0.5]`:
        // split_a sums `| -x | = [1, 2, 0.5, 0.5] -> 4.0 -> silu(4.0) > 3.9`;
        // split_b sums `-x = [-1, 2, -0.5, 0.5] -> 1.0 -> silu(|1.0|) < 0.8`.
        let split_x = [1.0f32, -2.0, 0.5, -0.5];
        let va = run_f32_row4(&split_a, &split_x, 0)[0];
        let vb = run_f32_row4(&split_b, &split_x, 0)[0];
        assert!(va > 3.5 && vb < 1.0, "expected distinct pre/post split results, got {va} vs {vb}");
    }

    #[test]
    fn mhc_stream_mix_alignment_guards_squares_order_and_pointwise_symbol_keys() {
        use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};

        // 1. `MhcStreamMix` forward (`emit_squares=true`) with misaligned pointer fallback (`BufFrom(0, 4)`)
        //    on cancellation values `[64.0, 1/64, 1/64, 1/64]` (`squares = [4096, 2^-12, 2^-12, 2^-12]`,
        //    stream 1 all zero): sequential lane RN stays at `4096.0` (each `+ 2^-12` is an exact tie
        //    to even at `ULP(4096) = 2^-11`), whereas the old 1-lane-per-thread butterfly pairs
        //    `(4096 + 2^-12) + (2^-12 + 2^-12) == 4096 + 2^-11`. Both aligned (`v4`) and misaligned
        //    must stay safe (zero misaligned access) and produce bit-exact `4096.0`.
        let (rows, cols, streams) = (2usize, 4usize, 2usize);
        let mix_spec = MhcStreamMixSpec {
            target_sm: TargetSm::Sm103a,
            kind: StreamMixKind::MhcResidualMix,
            io_dtype: ReductionIoDType::F32,
            branch_dtype: ReductionIoDType::F32,
            streams: streams as u32,
            backward: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        };
        let k_fwd = emit_mhc_stream_mix_ptx_with_options(
            mix_spec,
            MhcStreamMixOptions { emit_squares: true },
            NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(),
        )
        .unwrap();
        // Identity mix M = I, rate = 0 => out == lanes.
        let lanes: Vec<f32> = vec![
            64.0, 1.0 / 64.0, 1.0 / 64.0, 1.0 / 64.0,
            0.0, 0.0, 0.0, 0.0,
            0.25, -0.5, 0.75, 1.0,
            -0.25, 0.5, -0.75, -1.0,
        ];
        let mix = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let rate = vec![0.0f32; rows * streams];
        let branch = vec![0.0f32; rows * cols];
        let run_mix = |misalign_branch_only: bool, misalign_in: bool| {
            let mut in_b = if misalign_in { vec![0u8; 4] } else { Vec::new() };
            in_b.extend_from_slice(&f32_bytes(&lanes));
            let mut br_b = if misalign_branch_only { vec![0u8; 4] } else { Vec::new() };
            br_b.extend_from_slice(&f32_bytes(&branch));
            let res = run_ptx_grid(
                &k_fwd.ptx_text,
                [rows as u32, 1],
                k_fwd.threads_per_block,
                k_fwd.smem_bytes,
                &[
                    ("p_lanes", if misalign_in { ParamVal::BufFrom(0, 4) } else { ParamVal::Buf(0) }),
                    ("p_mix", ParamVal::Buf(1)),
                    ("p_rate", ParamVal::Buf(2)),
                    ("p_branch", if misalign_branch_only { ParamVal::BufFrom(3, 4) } else { ParamVal::Buf(3) }),
                    ("p_out", ParamVal::Buf(4)),
                    ("p_squares", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    in_b,
                    f32_bytes(&mix),
                    f32_bytes(&rate),
                    br_b,
                    vec![0u8; rows * streams * cols * 4],
                    vec![0u8; rows * 4],
                ],
            );
            (read_f32s(&res.buffers[4]), read_f32s(&res.buffers[5]))
        };
        let (out_al, sq_al) = run_mix(false, false);
        let (out_mi, sq_mi) = run_mix(false, true);
        let (out_mb, sq_mb) = run_mix(true, false);
        assert_eq!(out_al, out_mi, "mhc_stream_mix misaligned p_lanes output mismatch");
        assert_eq!(out_al, out_mb, "mhc_stream_mix misaligned p_branch output mismatch");
        assert_eq!(sq_al, sq_mi, "mhc_stream_mix misaligned p_lanes squares order drift");
        assert_eq!(sq_al, sq_mb, "mhc_stream_mix misaligned p_branch squares order drift");
        assert_eq!(sq_al[0], 4096.0f32, "expected exact sequential square sum 4096.0 (vs butterfly 4096+2^-11) on row 0");

        // 1b. Non-multiple width (`cols = 5`, `S = 2`, `emit_squares = true`): stream 0 starts
        //     16-byte aligned (coalesced v4 store on cols 0..4 + scalar tail at col 4) while stream 1
        //     starts at byte offset 20 (4 mod 16, scalar fallback). Verify exact outputs & squares.
        let lanes5: Vec<f32> = (0..2 * 5).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let res5 = run_ptx_grid(
            &k_fwd.ptx_text,
            [1, 1],
            k_fwd.threads_per_block,
            k_fwd.smem_bytes,
            &[
                ("p_lanes", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_squares", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(1)),
                ("p_cols", ParamVal::U32(5)),
            ],
            vec![
                f32_bytes(&lanes5),
                f32_bytes(&[1.0f32, 0.0, 0.0, 1.0]),
                f32_bytes(&[0.0f32, 0.0]),
                f32_bytes(&[0.0f32; 5]),
                vec![0u8; 2 * 5 * 4],
                vec![0u8; 4],
            ],
        );
        assert_eq!(read_f32s(&res5.buffers[4]), lanes5, "cols=5 mixed-stream alignment output mismatch");
        let want_sq5: f32 = lanes5.iter().map(|&v| v * v).sum();
        assert!((read_f32s(&res5.buffers[5])[0] - want_sq5).abs() < 1e-5, "cols=5 squares mismatch");

        // 2. `MhcStreamMix` MemoryBlend backward aligned vs misaligned `p_dbranch`-only parity.
        let bwd_spec = MhcStreamMixSpec {
            kind: StreamMixKind::MemoryBlend,
            backward: true,
            ..mix_spec
        };
        let k_bwd = emit_mhc_stream_mix_ptx(bwd_spec).unwrap();
        let bwd_mix = vec![0.6f32, 0.4, 0.3, 0.7, 0.8, 0.2, 0.1, 0.9];
        let bwd_rate = vec![0.25f32, 0.5, 0.35, 0.15];
        let run_bwd = |shift_dbr: bool| {
            let dbr_off = if shift_dbr { 4 } else { 0 };
            let res = run_ptx_grid(
                &k_bwd.ptx_text,
                [rows as u32, 1],
                k_bwd.threads_per_block,
                k_bwd.smem_bytes,
                &[
                    ("p_dout", ParamVal::Buf(0)),
                    ("p_mix", ParamVal::Buf(1)),
                    ("p_rate", ParamVal::Buf(2)),
                    ("p_dlanes", ParamVal::Buf(3)),
                    (
                        "p_dbranch",
                        if shift_dbr { ParamVal::BufFrom(4, 4) } else { ParamVal::Buf(4) },
                    ),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    f32_bytes(&lanes),
                    f32_bytes(&bwd_mix),
                    f32_bytes(&bwd_rate),
                    vec![0u8; rows * streams * cols * 4],
                    vec![0u8; dbr_off + rows * cols * 4],
                ],
            );
            (read_f32s(&res.buffers[3]), read_f32s(&res.buffers[4][dbr_off..]))
        };
        assert_eq!(run_bwd(false), run_bwd(true), "mhc_stream_mix bwd misaligned p_dbranch drift");

        // 3. Distinct CUPTI symbols across `threads_per_block` for SwiGLU, MhcStreamMix, and Sinkhorn.
        let sw_base = SwigluSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            up_dtype: ReductionIoDType::Bf16,
            layout: SwigluLayout::Packed,
            backward: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: 512,
        };
        assert_ne!(
            emit_swiglu_ptx(sw_base).unwrap().module.kernels[0].name,
            emit_swiglu_ptx(SwigluSpec { threads_per_block: 128, ..sw_base }).unwrap().module.kernels[0].name,
            "threads_per_block must disambiguate swiglu symbol"
        );
        assert_ne!(
            emit_mhc_stream_mix_ptx(mix_spec).unwrap().module.kernels[0].name,
            emit_mhc_stream_mix_ptx(MhcStreamMixSpec { threads_per_block: 128, ..mix_spec })
                .unwrap()
                .module
                .kernels[0]
                .name,
            "threads_per_block must disambiguate mhc_stream_mix symbol"
        );
        let sk_base = SinkhornSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            dim: 4,
            iters: 10,
            backward: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 64,
        };
        assert_ne!(
            emit_sinkhorn_ptx(sk_base).unwrap().module.kernels[0].name,
            emit_sinkhorn_ptx(SinkhornSpec { threads_per_block: 128, ..sk_base }).unwrap().module.kernels[0].name,
            "threads_per_block must disambiguate sinkhorn symbol"
        );
    }

    #[test]
    fn block_quantize_tiled_transpose_matches_scalar_across_geometries_and_symbol_keys() {
        use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype};
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, read_f32s, run_ptx_grid, s32_bytes};

        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. Transposed NVFP4 with odd-16 rows (48 = 3*16) and non-32 cols (40), `has_live=true`
        //    (live=37), `accurate=true`: tiled SMEM transpose at 64t (2 warps looped), 96t (3 warps
        //    non-pow2 looped), 128t (4 warps unrolled), and 256t (8 warps unrolled) must all match
        //    32t non-tiled bit-for-bit across codes and scales, including grid.y=1 persistent loop.
        let (rows, cols, live_val, tscale) = (48usize, 40usize, 37i32, 0.43f32);
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let c = i % cols;
                let s = 2.0f32.powi((((r / 16) * 5 + (c / 8)) % 5) as i32 - 2);
                bf16_to_f32(f32_to_bf16((((i * 37 + 11) % 73) as f32 - 36.0) * 0.09 * s))
            })
            .collect();
        let x_bf16 = bf16_bytes(&vals);
        let nv_base = BlockQuantizeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            format: BlockQuantFormat::NvFp4,
            transpose: true,
            tiled_scales: false,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: true,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
        };
        let run_bq = |k: &crate::codegen::ir::GeneratedKernel,
                      grid: [u32; 2],
                      r: usize,
                      c: usize,
                      extra: &[(&str, ParamVal)],
                      bufs: Vec<Vec<u8>>| {
            let mut params = vec![
                ("p_x", ParamVal::Buf(0)),
                ("p_live", ParamVal::Buf(1)),
                ("p_codes", ParamVal::Buf(2)),
                ("p_scales", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(r as u32)),
                ("p_cols", ParamVal::U32(c as u32)),
            ];
            params.extend_from_slice(extra);
            run_ptx_grid(&k.ptx_text, grid, k.threads_per_block, k.smem_bytes, &params, bufs)
        };
        let run_nv = |threads: u32, grid: [u32; 2], slices: &[u8]| {
            let k = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec { threads_per_block: threads, ..nv_base },
                BlockQuantizeOptions { slices, ..Default::default() },
                facts,
            )
            .unwrap();
            let copies = if slices.is_empty() { 1 } else { slices.len() };
            let res = run_bq(
                &k,
                grid,
                rows,
                cols,
                &[("p_tensor_scale", ParamVal::F32(tscale))],
                vec![
                    x_bf16.clone(),
                    s32_bytes(&[live_val]),
                    vec![0u8; cols * (rows / 2) * copies],
                    vec![0u8; cols * (rows / 16) * copies],
                ],
            );
            (k.module.kernels[0].name.clone(), k.smem_bytes, res.buffers[2].clone(), res.buffers[3].clone())
        };
        let (sym_32, smem_32, ref_c, ref_s) = run_nv(32, [cols as u32, rows.div_ceil(32) as u32], &[]);
        assert_eq!(smem_32, 0, "32t fallback must use zero SMEM");
        assert!(ref_c.iter().any(|&b| b != 0), "NVFP4 reference must produce non-zero codes");
        let mut syms = std::collections::HashSet::from([sym_32]);
        for &(threads, gy) in &[(64u32, 2u32), (96, 1), (128, 1), (256, 2)] {
            let (sym, smem, got_c, got_s) = run_nv(threads, [cols.div_ceil(32) as u32, gy], &[]);
            assert_eq!(smem, BLOCK_QUANT_DUAL_SMEM_BYTES, "tiled transpose {threads}t must use padded SMEM");
            assert!(syms.insert(sym), "BlockQuantize {threads}t must produce a distinct symbol");
            assert_eq!(got_c, ref_c, "NVFP4 tiled transpose {threads}t gy={gy} codes mismatch");
            assert_eq!(got_s, ref_s, "NVFP4 tiled transpose {threads}t gy={gy} scales mismatch");
        }

        // 2. Transposed NVFP4 multi-slice (`&[0, 1, 0]` and 16-copy `&[0; 16]`) matches 32t non-tiled bit-for-bit.
        let (_, _, sl_ref_c, sl_ref_s) = run_nv(32, [cols as u32, rows.div_ceil(32) as u32], &[0, 1, 0]);
        let (_, sl_smem, sl_got_c, sl_got_s) = run_nv(128, [cols.div_ceil(32) as u32, 1], &[0, 1, 0]);
        assert_eq!(sl_smem, BLOCK_QUANT_DUAL_SMEM_BYTES);
        assert_eq!(sl_got_c, sl_ref_c, "NVFP4 multi-slice tiled transpose codes mismatch");
        assert_eq!(sl_got_s, sl_ref_s, "NVFP4 multi-slice tiled transpose scales mismatch");
        let sl16 = [0u8; 16];
        let (_, _, sl16_ref_c, sl16_ref_s) = run_nv(32, [cols as u32, rows.div_ceil(32) as u32], &sl16);
        let (_, sl16_smem, sl16_got_c, sl16_got_s) = run_nv(128, [cols.div_ceil(32) as u32, 1], &sl16);
        assert_eq!(sl16_smem, BLOCK_QUANT_DUAL_SMEM_BYTES);
        assert_eq!(sl16_got_c, sl16_ref_c, "NVFP4 16-slice tiled transpose codes mismatch");
        assert_eq!(sl16_got_s, sl16_ref_s, "NVFP4 16-slice tiled transpose scales mismatch");

        // 3. Transposed MXFP8 with 2-part prologue + `kept_dtype=F32` + `has_live=true` (64x40):
        //    tiled transpose (128t) matches 32t non-tiled across codes, scales, AND kept buffer.
        let bq_pro = {
            let mut b = Builder::new(2);
            let l0 = b.lane(0).unwrap();
            let l1 = b.lane(1).unwrap();
            let y = b.binary(Binary::Add, l0, l1).unwrap();
            let c1 = b.constant(0.25).unwrap();
            let out = b.binary(Binary::Add, y, c1).unwrap();
            b.output(out, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let (pro_rows, pro_cols, pro_live) = (64usize, 40usize, 51i32);
        let pro_x: Vec<f32> = (0..pro_rows * 2 * pro_cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 19 + 3) % 53) as f32 - 26.0) * 0.125)))
            .collect();
        let pro_x_b = bf16_bytes(&pro_x);
        let run_pro = |threads: u32, grid: [u32; 2]| {
            let k = emit_block_quantize_ptx_with_options(
                BlockQuantizeSpec {
                    format: BlockQuantFormat::MxFp8,
                    accurate: false,
                    threads_per_block: threads,
                    ..nv_base
                },
                BlockQuantizeOptions {
                    prologue: Some(&bq_pro),
                    input_parts: 2,
                    kept_dtype: Some(ReductionIoDType::F32),
                    ..Default::default()
                },
                facts,
            )
            .unwrap();
            let res = run_bq(
                &k,
                grid,
                pro_rows,
                pro_cols,
                &[("p_kept", ParamVal::Buf(4))],
                vec![
                    pro_x_b.clone(),
                    s32_bytes(&[pro_live]),
                    vec![0u8; pro_cols * pro_rows],
                    vec![0u8; pro_cols * (pro_rows / 32)],
                    vec![0u8; pro_rows * pro_cols * 4],
                ],
            );
            (res.buffers[2].clone(), res.buffers[3].clone(), read_f32s(&res.buffers[4]))
        };
        let (pr_c, pr_s, pr_k) = run_pro(32, [pro_cols as u32, pro_rows.div_ceil(32) as u32]);
        let (pt_c, pt_s, pt_k) = run_pro(128, [pro_cols.div_ceil(32) as u32, 1]);
        assert_eq!(pt_c, pr_c, "prologue tiled transpose codes mismatch");
        assert_eq!(pt_s, pr_s, "prologue tiled transpose scales mismatch");
        assert_eq!(pt_k, pr_k, "prologue tiled transpose kept mismatch");
        // Verify past-live row 51 ran `prologue(0, 0) = 0.25`.
        assert_eq!(pt_k[51 * pro_cols], 0.25f32);

        // 4. Router symbol disambiguation across `threads_per_block` (32t warp-grouped vs 128t).
        let rt_opts = RouterOptions { expert_groups: 4, groups_per_token: 2, ..RouterOptions::default() };
        let rt_32 = emit_router_ptx_with_options(
            RouterSpec {
                target_sm: TargetSm::Sm103a,
                top_k: 4,
                renormalize: true,
                emit_counts: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 32,
            },
            rt_opts,
            facts,
        )
        .unwrap();
        let rt_128 = emit_router_ptx_with_options(
            RouterSpec {
                target_sm: TargetSm::Sm103a,
                top_k: 4,
                renormalize: true,
                emit_counts: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 128,
            },
            rt_opts,
            facts,
        )
        .unwrap();
        assert_ne!(
            rt_32.module.kernels[0].name, rt_128.module.kernels[0].name,
            "threads_per_block must disambiguate router symbol"
        );
    }

    #[test]
    fn block_quantize_untransposed_vectorized_matches_scalar_fallback() {
        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let make_vals = |n: usize, dt: ReductionIoDType, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = ((((i * 31 + 11) % 97) as f32) - 48.0) * scale;
                    match dt {
                        ReductionIoDType::Bf16 => bf16_to_f32(f32_to_bf16(v)),
                        ReductionIoDType::F16 => f16_to_f32(f32_to_f16(v)),
                        ReductionIoDType::F32 => v,
                    }
                })
                .collect()
        };
        let encode_vals = |vals: &[f32], dt: ReductionIoDType| -> Vec<u8> {
            match dt {
                ReductionIoDType::Bf16 => bf16_bytes(vals),
                ReductionIoDType::F16 => vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
                ReductionIoDType::F32 => f32_bytes(vals),
            }
        };
        let prepend = |n: usize, bytes: &[u8]| -> Vec<u8> {
            let mut out = vec![0xA5u8; n];
            out.extend_from_slice(bytes);
            out
        };

        // 1. Plain + fused_gated_swiglu (MXFP8) + keep_activation + ceil_pow2_scale + ABI-valid
        //    128-row tiled_scales + accurate NVFP4 + multi-CTA grid.y > 1: aligned 128-bit
        //    vectorized fast path matches unaligned scalar fallback bit-for-bit across BF16, F16,
        //    and F32, with grids certified via `FormalKernelAbi::eval_launch`.
        use crate::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};
        let buf1 = |dtype, d0: usize| BufferContract { dtype, rank: 1, dims: [d0 as u64, 0, 0, 0, 0] };
        let buf2 = |dtype, d0: usize, d1: usize| BufferContract { dtype, rank: 2, dims: [d0 as u64, d1 as u64, 0, 0, 0] };
        let buf4 = |dtype, d0: usize, d1: usize, d2: usize, d3: usize| BufferContract {
            dtype,
            rank: 4,
            dims: [d0 as u64, d1 as u64, d2 as u64, d3 as u64, 0],
        };
        #[derive(Clone, Copy)]
        struct BqVecCase {
            label: &'static str,
            io_dt: ReductionIoDType,
            fmt: BlockQuantFormat,
            tiled: bool,
            gated: bool,
            keep: bool,
            accurate: bool,
            cp2: bool,
            rows: usize,
            cols: usize,
        }
        let cases = [
            BqVecCase { label: "mxfp8_bf16_gated_kept_tiled_grid2", io_dt: ReductionIoDType::Bf16, fmt: BlockQuantFormat::MxFp8, tiled: true, gated: true, keep: true, accurate: false, cp2: false, rows: 128, cols: 384 },
            BqVecCase { label: "mxfp8_f16_cp2_linear", io_dt: ReductionIoDType::F16, fmt: BlockQuantFormat::MxFp8, tiled: false, gated: false, keep: false, accurate: false, cp2: true, rows: 2, cols: 256 },
            BqVecCase { label: "mxfp8_f32_ocp_grid4", io_dt: ReductionIoDType::F32, fmt: BlockQuantFormat::MxFp8, tiled: false, gated: false, keep: false, accurate: false, cp2: false, rows: 2, cols: 512 },
            BqVecCase { label: "nvfp4_bf16_fast_tiled_grid2", io_dt: ReductionIoDType::Bf16, fmt: BlockQuantFormat::NvFp4, tiled: true, gated: false, keep: false, accurate: false, cp2: false, rows: 128, cols: 320 },
            BqVecCase { label: "nvfp4_bf16_acc_linear", io_dt: ReductionIoDType::Bf16, fmt: BlockQuantFormat::NvFp4, tiled: false, gated: false, keep: false, accurate: true, cp2: false, rows: 2, cols: 256 },
            BqVecCase { label: "nvfp4_f32_acc_linear", io_dt: ReductionIoDType::F32, fmt: BlockQuantFormat::NvFp4, tiled: false, gated: false, keep: false, accurate: true, cp2: false, rows: 2, cols: 128 },
        ];
        let make_spec = |io_dtype, format, tiled_scales, fused_gated_swiglu, keep_activation, accurate| BlockQuantizeSpec {
            target_sm: sm,
            io_dtype,
            format,
            transpose: false,
            tiled_scales,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: true,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu,
            keep_activation,
            accurate,
            uses_pdl: false,
            threads_per_block: 32,
        };
        for &BqVecCase { label, io_dt, fmt, tiled, gated, keep, accurate, cp2, rows, cols } in &cases {
            let is_fp4 = matches!(fmt, BlockQuantFormat::NvFp4);
            let parts = if gated { 2 } else { 1 };
            let blk = if is_fp4 { 16 } else { 32 };
            let vec_elems = 16 / io_dt.element_bytes();
            let spec = make_spec(io_dt, fmt, tiled, gated, keep, accurate);
            let opts = BlockQuantizeOptions { ceil_pow2_scale: cp2, ..Default::default() };
            let k = emit_block_quantize_ptx_with_options(spec, opts, facts).unwrap();
            let audited = crate::codegen::protocol::audit_protocol(
                &k.module.kernels[0], &k.formal_abi, facts, k.turns,
            )
            .expect(label);
            assert!(audited.defects.is_empty(), "{label} defects: {:?}", audited.defects);
            let code_dt = if is_fp4 { BufferDType::U8 } else { BufferDType::F8E4M3Fn };
            let scale_dt = if is_fp4 { BufferDType::F8E4M3Fn } else { BufferDType::F8E8M0Fnu };
            let io_bdt = primitives::io_to_buffer_dtype(io_dt);
            let args = [buf2(io_bdt, rows, parts * cols), buf1(BufferDType::S32, 1)];
            let mut rets = vec![
                buf2(code_dt, rows, if is_fp4 { cols / 2 } else { cols }),
                if tiled {
                    buf4(scale_dt, rows / 128, cols / (4 * blk), 32, 16)
                } else {
                    buf2(scale_dt, rows, cols / blk)
                },
            ];
            if keep {
                rets.push(buf2(io_bdt, rows, cols));
            }
            let free: Vec<KernelParamBinding> = if is_fp4 {
                vec![KernelParamBinding::ScalarF32Bits(0.35f32.to_bits())]
            } else {
                vec![]
            };
            let certified = k.formal_abi.eval_launch(sm, &args, &rets, &free, None).expect(label);
            let grid = certified.grid();
            assert_eq!(grid[0], rows as u32, "{label} grid.x");
            assert_eq!(grid[1], (cols as u32).div_ceil(32 * vec_elems), "{label} grid.y");
            let vals = make_vals(rows * parts * cols, io_dt, if cp2 { 11.5 } else { 0.13 });
            let x_b = encode_vals(&vals, io_dt);
            let live_b = s32_bytes(&[(rows - 1) as i32]);
            let code_len = rows * if is_fp4 { cols / 2 } else { cols };
            let scale_len = if tiled {
                (rows / 128) * (cols / (4 * blk)) * 512
            } else {
                rows * (cols / blk)
            };
            let kept_len = rows * cols * (io_dt.element_bytes() as usize);

            let run_one = |shift_x: usize| {
                let mut params = vec![
                    ("p_x", if shift_x > 0 { ParamVal::BufFrom(0, shift_x) } else { ParamVal::Buf(0) }),
                    ("p_live", ParamVal::Buf(1)),
                    ("p_codes", ParamVal::Buf(2)),
                    ("p_scales", ParamVal::Buf(3)),
                ];
                let mut bufs = vec![
                    prepend(shift_x, &x_b),
                    live_b.clone(),
                    vec![0x5Au8; code_len],
                    vec![0x5Au8; scale_len],
                ];
                if keep {
                    params.push(("p_kept", ParamVal::Buf(bufs.len())));
                    bufs.push(vec![0x5Au8; kept_len]);
                }
                params.extend([
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ]);
                if is_fp4 {
                    params.push(("p_tensor_scale", ParamVal::F32(0.35)));
                }
                let res = run_ptx_grid(&k.ptx_text, [grid[0], grid[1]], k.threads_per_block, k.smem_bytes, &params, bufs);
                let kept_out = if keep { Some(res.buffers[4].clone()) } else { None };
                (res.buffers[2].clone(), res.buffers[3].clone(), kept_out)
            };
            let (vc, vs, vk) = run_one(0);
            let (sc, ss, sk) = run_one(io_dt.element_bytes() as usize);
            assert_eq!(vc, sc, "{label}: vectorized codes differ from scalar fallback");
            assert_eq!(vs, ss, "{label}: vectorized scales differ from scalar fallback");
            assert_eq!(vk, sk, "{label}: vectorized kept differs from scalar fallback");
        }

        // 2. 2-part NVFP4 prologue (the valid multi-part NVFP4 form, with both `Index::ROW` F32
        //    and `Index::COL` F32 + BF16 sides + `kept_dtype=F32` + `has_live=true` where past-live
        //    row runs `prologue(0, 0)`): aligned vectorized matches unaligned scalar bit-for-bit.
        use crate::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index};
        let mut pb = Builder::new(2);
        let l0 = pb.lane(0).unwrap();
        let l1 = pb.lane(1).unwrap();
        let rw = pb.side(HookDtype::F32, Index::ROW).unwrap();
        let cw = pb.side(HookDtype::F32, Index::COL).unwrap();
        let cb = pb.side(HookDtype::Bf16, Index::COL).unwrap();
        let p0 = pb.binary(Binary::Mul, l0, l1).unwrap();
        let p1 = pb.binary(Binary::Mul, p0, rw).unwrap();
        let p2 = pb.binary(Binary::Add, p1, cw).unwrap();
        let p3 = pb.binary(Binary::Add, p2, cb).unwrap();
        pb.output(p3, HookDtype::F32).unwrap();
        let pro = pb.finish().unwrap();

        let (rows, cols) = (3usize, 128usize);
        let k_pro = emit_block_quantize_ptx_with_options(
            make_spec(ReductionIoDType::Bf16, BlockQuantFormat::NvFp4, false, false, false, true),
            BlockQuantizeOptions {
                prologue: Some(&pro),
                input_parts: 2,
                kept_dtype: Some(ReductionIoDType::F32),
                ..Default::default()
            },
            facts,
        )
        .unwrap();
        let audited = crate::codegen::protocol::audit_protocol(
            &k_pro.module.kernels[0], &k_pro.formal_abi, facts, k_pro.turns,
        )
        .unwrap();
        assert!(audited.defects.is_empty(), "prologue vec defects: {:?}", audited.defects);
        let pro_grid = k_pro
            .formal_abi
            .eval_launch(
                sm,
                &[
                    buf2(BufferDType::Bf16, rows, 2 * cols),
                    buf1(BufferDType::S32, 1),
                    buf1(BufferDType::F32, rows),
                    buf1(BufferDType::F32, cols),
                    buf1(BufferDType::Bf16, cols),
                ],
                &[
                    buf2(BufferDType::U8, rows, cols / 2),
                    buf2(BufferDType::F8E4M3Fn, rows, cols / 16),
                    buf2(BufferDType::F32, rows, cols),
                ],
                &[KernelParamBinding::ScalarF32Bits(0.4f32.to_bits())],
                None,
            )
            .unwrap()
            .grid();
        let x_b = bf16_bytes(&make_vals(rows * 2 * cols, ReductionIoDType::Bf16, 0.11));
        let rw_b = f32_bytes(&[0.75, 1.25, 0.5]);
        let cw_b = f32_bytes(&make_vals(cols, ReductionIoDType::F32, 0.05));
        let cb_b = bf16_bytes(&make_vals(cols, ReductionIoDType::Bf16, 0.03));
        let run_pro = |shift: usize| {
            let res = run_ptx_grid(
                &k_pro.ptx_text,
                [pro_grid[0], pro_grid[1]],
                k_pro.threads_per_block,
                k_pro.smem_bytes,
                &[
                    ("p_x", if shift > 0 { ParamVal::BufFrom(0, shift) } else { ParamVal::Buf(0) }),
                    ("p_live", ParamVal::Buf(1)),
                    ("p_hook_a0", ParamVal::Buf(2)),
                    ("p_hook_a1", ParamVal::Buf(3)),
                    ("p_hook_a2", ParamVal::Buf(4)),
                    ("p_codes", ParamVal::Buf(5)),
                    ("p_scales", ParamVal::Buf(6)),
                    ("p_kept", ParamVal::Buf(7)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_tensor_scale", ParamVal::F32(0.4)),
                ],
                vec![
                    prepend(shift, &x_b),
                    s32_bytes(&[2]),
                    rw_b.clone(),
                    cw_b.clone(),
                    cb_b.clone(),
                    vec![0u8; rows * (cols / 2)],
                    vec![0u8; rows * (cols / 16)],
                    vec![0u8; rows * cols * 4],
                ],
            );
            (res.buffers[5].clone(), res.buffers[6].clone(), res.buffers[7].clone())
        };
        let (vc, vs, vk) = run_pro(0);
        let (sc, ss, sk) = run_pro(2);
        assert_eq!(vc, sc, "prologue vec codes mismatch");
        assert_eq!(vs, ss, "prologue vec scales mismatch");
        assert_eq!(vk, sk, "prologue vec kept mismatch");
    }

    #[test]
    fn router_multi_warp_packed_and_cta_histogram_matches_single_warp() {
        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let make_inputs = |rows: usize, experts: usize| -> (Vec<f32>, Vec<f32>) {
            let logits = (0..rows * experts)
                .map(|i| (((i * 43 + 17) % 103) as f32 - 51.0) * 0.06)
                .collect();
            let bias = (0..experts)
                .map(|e| (((e * 19 + 7) % 37) as f32 - 18.0) * 0.03)
                .collect();
            (logits, bias)
        };
        use crate::codegen::tma::{BufferContract, BufferDType};
        let rt_grid = |k: &crate::codegen::ir::GeneratedKernel, rows: usize, experts: usize, top_k: usize| {
            let b1 = |dtype, d0: usize| BufferContract { dtype, rank: 1, dims: [d0 as u64, 0, 0, 0, 0] };
            let b2 = |dtype, d0: usize, d1: usize| BufferContract { dtype, rank: 2, dims: [d0 as u64, d1 as u64, 0, 0, 0] };
            k.formal_abi
                .eval_launch(
                    sm,
                    &[b2(BufferDType::F32, rows, experts), b1(BufferDType::F32, experts)],
                    &[
                        b2(BufferDType::F32, rows, top_k),
                        b2(BufferDType::S32, rows, top_k),
                        b2(BufferDType::F32, rows, experts),
                        b1(BufferDType::S32, experts),
                    ],
                    &[],
                    None,
                )
                .unwrap()
                .grid()
        };
        let run_router = |k: &crate::codegen::ir::GeneratedKernel,
                          rows: usize,
                          experts: usize,
                          top_k: usize,
                          logits: &[f32],
                          bias: &[f32]| {
            let grid = rt_grid(k, rows, experts, top_k);
            let res = run_ptx_grid(
                &k.ptx_text,
                [grid[0], grid[1]],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_logits", ParamVal::Buf(0)),
                    ("p_bias", ParamVal::Buf(1)),
                    ("p_weights", ParamVal::Buf(2)),
                    ("p_indices", ParamVal::Buf(3)),
                    ("p_scores", ParamVal::Buf(4)),
                    ("p_counts", ParamVal::Buf(5)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_experts", ParamVal::U32(experts as u32)),
                ],
                vec![
                    f32_bytes(logits),
                    f32_bytes(bias),
                    vec![0u8; rows * top_k * 4],
                    vec![0u8; rows * top_k * 4],
                    vec![0u8; rows * experts * 4],
                    vec![0u8; experts * 4],
                ],
            );
            (
                res.buffers[2].clone(),
                res.buffers[3].clone(),
                res.buffers[4].clone(),
                read_u32s(&res.buffers[5]),
            )
        };

        let make_grouped = |score_function,
                            expert_groups,
                            groups_per_token,
                            group_score,
                            excluded_group_score_bits,
                            eps: f32,
                            top_k: usize| {
            let opts = RouterOptions {
                score_function,
                has_bias: true,
                expert_groups,
                groups_per_token,
                group_score,
                excluded_group_score_bits,
                weight_sum_epsilon_bits: eps.to_bits(),
                atomic_counts: true,
                ..Default::default()
            };
            let base = RouterSpec {
                target_sm: sm,
                top_k: top_k as u32,
                renormalize: true,
                emit_counts: true,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 32,
            };
            (base, opts)
        };

        // 1. DeepSeek V3 (`E=256, G=8, P=32`, `W=8`, `rows=19`) AND `P < 32` (`E=128, G=8, P=16`,
        //    `W=4`, `rows=11`) with tail inactive warps crossing both CTA-SMEM histogram barriers:
        //    bit-exact parity vs 32t, certified launch grid, and zero symbolic protocol defects.
        for (label, score_fn, gscore, eps_val, rows, experts, top_k, tpb) in [
            ("packed_256_sig_top2_w8_hist", RouterScore::Sigmoid, RouterGroupScore::Top2, 0.05f32, 19usize, 256usize, 8usize, 256u32),
            ("packed_256_sm_max_w8_hist", RouterScore::Softmax, RouterGroupScore::Max, 0.0f32, 19usize, 256usize, 8usize, 256u32),
            ("packed_128_p16_sig_top2_w4_hist", RouterScore::Sigmoid, RouterGroupScore::Top2, 0.05f32, 11usize, 128usize, 4usize, 128u32),
        ] {
            let (base, opts) = make_grouped(score_fn, 8, 4, gscore, Some(0.0f32.to_bits()), eps_val, top_k);
            let k1 = emit_router_ptx_with_options(base, opts, facts).unwrap();
            let kw = emit_router_ptx_with_options(
                RouterSpec { threads_per_block: tpb, ..base },
                opts,
                facts,
            )
            .unwrap();
            assert_eq!(kw.smem_bytes, 1024, "{label}: 8-group CTA histogram must reserve 1024 B");
            let warps = tpb / 32;
            assert_eq!(
                kw.formal_abi.grid_rules[0],
                crate::codegen::abi::GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: warps, mul: 1 }
            );
            let audited = crate::codegen::protocol::audit_protocol(
                &kw.module.kernels[0], &kw.formal_abi, facts, kw.turns,
            )
            .expect(label);
            assert!(audited.defects.is_empty(), "{label} defects: {:?}", audited.defects);
            let (logits, bias) = make_inputs(rows, experts);
            let (w1, i1, s1, c1) = run_router(&k1, rows, experts, top_k, &logits, &bias);
            let (ww, iw, sw, cw) = run_router(&kw, rows, experts, top_k, &logits, &bias);
            assert_eq!(ww, w1, "{label}: weights mismatch");
            assert_eq!(iw, i1, "{label}: indices mismatch");
            assert_eq!(sw, s1, "{label}: scores mismatch");
            assert_eq!(cw, c1, "{label}: CTA-histogram counts mismatch");
            assert_eq!(cw.iter().sum::<u32>(), (rows * top_k) as u32);
        }

        // 2. Runtime `P > 32` fallback (`E=144, G=4, P=36, rows=6, W=4 -> grid.x=2`): exercises
        //    multi-row `L_general` (`L_row_loop`) across both full (4-row) and tail (2-row) CTAs.
        let (rows, experts, top_k) = (6usize, 144usize, 4usize);
        let (base, opts) = make_grouped(RouterScore::Softmax, 4, 2, RouterGroupScore::Top2, None, 0.0, top_k);
        let k1 = emit_router_ptx_with_options(base, opts, facts).unwrap();
        let k4 = emit_router_ptx_with_options(
            RouterSpec { threads_per_block: 128, ..base },
            opts,
            facts,
        )
        .unwrap();
        let (logits, bias) = make_inputs(rows, experts);
        let (w1, i1, s1, c1) = run_router(&k1, rows, experts, top_k, &logits, &bias);
        let (w4, i4, s4, c4) = run_router(&k4, rows, experts, top_k, &logits, &bias);
        assert_eq!(i4, i1, "P>32 multi-row L_general indices mismatch");
        assert_eq!(c4, c1, "P>32 multi-row L_general counts mismatch");
        for (idx, (&a, &b)) in read_f32s(&w4).iter().zip(read_f32s(&w1).iter()).enumerate() {
            assert!((a - b).abs() <= 1e-5, "P>32 weight[{idx}] {a} vs {b}");
        }
        for (idx, (&a, &b)) in read_f32s(&s4).iter().zip(read_f32s(&s1).iter()).enumerate() {
            assert!((a - b).abs() <= 1e-5, "P>32 score[{idx}] {a} vs {b}");
        }
    }

    #[test]
    fn rows_occupancy_targets_for_gated_read_memblend_and_streaming_rmsnorm_bwd() {
        use crate::codegen::rows::norm::{RowNormPriceOpts, derive_row_norm_bwd_plan};

        let sm103 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).unwrap();

        // 1. GatedRead 256t unhooked targets 4 CTAs/SM (64-reg ceiling) except Sm86 bwd+other (3 CTAs/SM, 80 regs).
        for (sm, facts) in [(TargetSm::Sm103a, sm103), (TargetSm::Sm86, sm86)] {
            for (backward, has_other) in [(false, false), (true, false), (true, true)] {
                let want_ctas = if sm == TargetSm::Sm86 && backward && has_other { 3 } else { 4 };
                let k = emit_gated_read_ptx_with_facts(
                    GatedReadSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::Bf16,
                        up_dtype: ReductionIoDType::Bf16,
                        out_dtype: ReductionIoDType::Bf16,
                        ways: 4,
                        run_cols: 0,
                        backward,
                        has_other,
                        accurate: false,
                        uses_pdl: false,
                        threads_per_block: 256,
                        row_width_hint: 2048,
                    },
                    GatedReadHooks::default(),
                    facts,
                )
                .unwrap();
                assert_eq!(k.module.kernels[0].directives.minnctapersm, Some(want_ctas));
            }
            // 2. MhcStreamMix (MemoryBlend S=4) 256t targets 4 CTAs/SM on datacenter fwd (64 regs),
            //    and 3 CTAs/SM on bwd or 1536-thread SMs (80 regs).
            for backward in [false, true] {
                let want_ctas = if !backward && sm == TargetSm::Sm103a { 4 } else { 3 };
                let k = emit_mhc_stream_mix_ptx_with_options(
                    MhcStreamMixSpec {
                        target_sm: sm,
                        io_dtype: ReductionIoDType::Bf16,
                        branch_dtype: ReductionIoDType::Bf16,
                        kind: StreamMixKind::MemoryBlend,
                        streams: 4,
                        backward,
                        uses_pdl: false,
                        threads_per_block: 256,
                        row_width_hint: 2048,
                    },
                    MhcStreamMixOptions::default(),
                    facts,
                )
                .unwrap();
                assert_eq!(k.module.kernels[0].directives.minnctapersm, Some(want_ctas));
            }
        }

        // 3. Streaming RMSNorm backward (`hint = 2048` at `64t`, `64 * 8 = 512 < 2048`) drops
        //    dead `single_reg`, caps `minnctapersm` by SMEM/regs/blocks (`16` on sm103, `10` on
        //    sm86), and matches `256t` `single_reg` bit-for-bit on a real injected-seam run.
        let seam_base = RowNormSpec {
            residual: ResidualMode::Injected,
            weight_period: 4,
            inject_group_size: 4,
            has_stream_cotangent: true,
            threads_per_block: 64,
            row_width_hint: 2048,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
        };
        let bwd64_103 = derive_row_norm_bwd_plan(seam_base, RowNormPriceOpts::default(), sm103).unwrap();
        assert!(!bwd64_103.single_reg_eligible);
        assert_eq!(bwd64_103.launch.min_cta_per_sm, 16);
        let bwd64_86 = derive_row_norm_bwd_plan(
            RowNormSpec { target_sm: TargetSm::Sm86, ..seam_base },
            RowNormPriceOpts::default(),
            sm86,
        )
        .unwrap();
        assert!(!bwd64_86.single_reg_eligible);
        assert_eq!(bwd64_86.launch.min_cta_per_sm, 10);
        let bwd256_103 = derive_row_norm_bwd_plan(
            RowNormSpec { threads_per_block: 256, ..seam_base },
            RowNormPriceOpts::default(),
            sm103,
        )
        .unwrap();
        assert!(bwd256_103.single_reg_eligible);
        assert!(bwd256_103.single_reg_at_cols(RowNormSpec { threads_per_block: 256, ..seam_base }, 2048));

        // Execution parity: `32t` (`hint=512`, `!single_reg_eligible`) vs `64t` (`hint=512`, `single_reg`).
        let (rows, cols, ctas) = (8usize, 512usize, 4usize);
        let k_stream = emit_row_norm_bwd_ptx(RowNormSpec {
            threads_per_block: 32,
            row_width_hint: cols as u32,
            ..seam_base
        })
        .unwrap();
        let k_sreg = emit_row_norm_bwd_ptx(RowNormSpec {
            threads_per_block: 64,
            row_width_hint: cols as u32,
            ..seam_base
        })
        .unwrap();
        let k_stream_64_2048 = emit_row_norm_bwd_ptx(seam_base).unwrap();
        assert_ne!(
            k_sreg.module.kernels[0].name,
            k_stream_64_2048.module.kernels[0].name,
            "64t hint=512 (single_reg) vs 64t hint=2048 (streaming) must have distinct entry symbols"
        );
        let k_fwd_64_512 = emit_row_norm_fwd_ptx(RowNormSpec {
            threads_per_block: 64,
            row_width_hint: 512,
            ..seam_base
        })
        .unwrap();
        let k_fwd_64_2048 = emit_row_norm_fwd_ptx(seam_base).unwrap();
        assert_ne!(
            k_fwd_64_512.module.kernels[0].name,
            k_fwd_64_2048.module.kernels[0].name,
            "64t fwd hint=512 (single_reg) vs 64t fwd hint=2048 (staged) must have distinct entry symbols"
        );
        // Single-warp (`32t`) weightless WPR backward also specializes on `row_width_hint` (32 vs 64).
        let wpr1_base = RowNormSpec {
            has_weight: false,
            threads_per_block: 32,
            ..base_rms_spec(TargetSm::Sm103a, ReductionIoDType::Bf16)
        };
        let k_wpr1_32 = emit_row_norm_bwd_ptx(RowNormSpec { row_width_hint: 32, ..wpr1_base }).unwrap();
        let k_wpr1_64 = emit_row_norm_bwd_ptx(RowNormSpec { row_width_hint: 64, ..wpr1_base }).unwrap();
        assert_ne!(
            k_wpr1_32.module.kernels[0].name,
            k_wpr1_64.module.kernels[0].name,
            "32t single-warp WPR bwd hints 32 vs 64 must have distinct entry symbols"
        );
        let x: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.07 - 0.5).sin()).collect();
        let dy: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.11 + 0.2).cos()).collect();
        let ds: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.05).sin() * 0.3).collect();
        let br: Vec<f32> = (0..(rows / 4) * cols).map(|i| ((i as f32) * 0.09).cos()).collect();
        let w: Vec<f32> = (0..4 * cols).map(|i| 0.8 + ((i % 13) as f32) * 0.05).collect();
        let msq: Vec<f32> = (0..rows).map(|r| 0.5 + (r as f32) * 0.1).collect();
        let run_seam = |k: &crate::codegen::ir::GeneratedKernel| {
            run_ptx_grid(
                &k.ptx_text,
                [ctas as u32, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_dy", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                    ("p_w", ParamVal::Buf(3)),
                    ("p_ds", ParamVal::Buf(4)),
                    ("p_branch", ParamVal::Buf(5)),
                    ("p_dx", ParamVal::Buf(6)),
                    ("p_dinject", ParamVal::Buf(7)),
                    ("p_dw", ParamVal::Buf(8)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                ],
                vec![
                    bf16_bytes(&x),
                    bf16_bytes(&dy),
                    f32_bytes(&msq),
                    bf16_bytes(&w),
                    bf16_bytes(&ds),
                    bf16_bytes(&br),
                    vec![0u8; rows * cols * 2],
                    vec![0u8; rows * 4],
                    vec![0u8; ctas * cols * 4],
                ],
            )
        };
        let out_st = run_seam(&k_stream);
        let out_sr = run_seam(&k_sreg);
        for (i, (a, b)) in read_bf16s(&out_st.buffers[6])
            .into_iter()
            .zip(read_bf16s(&out_sr.buffers[6]))
            .enumerate()
        {
            assert!(
                (a - b).abs() <= 2e-2 * b.abs().max(1.0),
                "streaming vs single-reg dx[{i}] {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in read_f32s(&out_st.buffers[7])
            .iter()
            .zip(read_f32s(&out_sr.buffers[7]).iter())
            .enumerate()
        {
            assert!((a - b).abs() <= 1e-4, "dinject[{i}] {a} vs {b}");
        }
        for (i, (&a, &b)) in read_f32s(&out_st.buffers[8])
            .iter()
            .zip(read_f32s(&out_sr.buffers[8]).iter())
            .enumerate()
        {
            assert!((a - b).abs() <= 1e-4, "streaming vs single-reg dw[{i}] {a} vs {b}");
        }
    }

    #[test]
    fn harvested_row_composites_match_float64_truth_across_fast_and_streaming_paths() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. `rime.expert_order`: stable multi-tile scatter, dropped sentinels, no static 256/8192 cap.
        let big_eo = ExpertOrderSpec {
            target_sm: TargetSm::Sm103a,
            experts: 512,
            slots: 16_384,
            uses_pdl: false,
            threads_per_block: 0,
        };
        assert!(expert_order_layout(big_eo, facts).is_ok(), "hardware-derived layout accepts >256 experts and >8192 slots");
        let (experts, slots) = (7u32, 300usize);
        let eo_spec = ExpertOrderSpec {
            target_sm: TargetSm::Sm103a,
            experts,
            slots: slots as u32,
            uses_pdl: false,
            threads_per_block: 256,
        };
        let eo_k = emit_expert_order_ptx_with_facts(eo_spec, facts).unwrap();
        let idx_in: Vec<i32> = (0..slots)
            .map(|i| match i % 11 {
                0 => -1,
                1 => (experts + 3) as i32,
                _ => ((i * 5 + 3) % (experts as usize)) as i32,
            })
            .collect();
        let eo_res = run_ptx_grid(
            &eo_k.ptx_text,
            [1, 1],
            eo_k.threads_per_block,
            eo_k.smem_bytes,
            &[
                ("p_ids", ParamVal::Buf(0)),
                ("p_slots", ParamVal::Buf(1)),
                ("p_sorted_ids", ParamVal::Buf(2)),
                ("p_bounds", ParamVal::Buf(3)),
                ("p_inverse", ParamVal::Buf(4)),
            ],
            vec![
                s32_bytes(&idx_in),
                vec![0u8; slots * 4],
                vec![0u8; slots * 4],
                vec![0u8; (experts as usize + 1) * 4],
                vec![0u8; slots * 4],
            ],
        );
        let mut expected_buckets: Vec<Vec<usize>> = vec![Vec::new(); experts as usize + 1];
        for (pos, &raw) in idx_in.iter().enumerate() {
            let b = if raw >= 0 && (raw as u32) < experts { raw as usize } else { experts as usize };
            expected_buckets[b].push(pos);
        }
        let mut exp_slots = Vec::with_capacity(slots);
        let mut exp_ids = Vec::with_capacity(slots);
        let mut exp_bounds = Vec::with_capacity(experts as usize + 1);
        let mut exp_inv = vec![0u32; slots];
        let mut cur = 0u32;
        for (b, bucket) in expected_buckets.iter().enumerate() {
            exp_bounds.push(cur);
            for &pos in bucket {
                exp_slots.push(pos as u32);
                exp_ids.push(b as u32);
                exp_inv[pos] = cur;
                cur += 1;
            }
        }
        assert_eq!(read_u32s(&eo_res.buffers[1]), exp_slots);
        assert_eq!(read_u32s(&eo_res.buffers[2]), exp_ids);
        assert_eq!(read_u32s(&eo_res.buffers[3]), exp_bounds);
        assert_eq!(read_u32s(&eo_res.buffers[4]), exp_inv);

        // 2. `rime.paged_kv_write`: overlapped K/V scatter with drop & OOB sentinel safety.
        let pkv_spec = PagedKvWriteSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            layers: 2,
            num_kv_heads: 2,
            num_pages: 4,
            page_size: 4,
            head_dim: 16,
            value_dim: 8,
            table_rows: 2,
            max_pages: 2,
            uses_pdl: false,
            threads_per_block: 0,
        };
        let pkv_k = emit_paged_kv_write_ptx_with_facts(pkv_spec, facts).unwrap();
        assert_no_cta_barriers(&pkv_k.ptx_text, "paged_kv_write uses zero CTA barriers");
        let n_tok = 3usize;
        let k_vals: Vec<f32> = (0..n_tok * 2 * 16).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let v_vals: Vec<f32> = (0..n_tok * 2 * 8).map(|i| -(i as f32 + 1.0) * 0.5).collect();
        let table = vec![1i32, 3, 2, -1];
        let tok_rows = vec![0i32, 1, 0];
        let tok_pos = vec![5i32, 6, -1]; // tok0 -> table[0,1]=3 off=1; tok1 -> table[1,1]=-1 drop; tok2 -> pos<0 drop
        let layer_idx = vec![1i32];
        let k_pool_len = 2 * 2 * 4 * 4 * 16;
        let v_pool_len = 2 * 2 * 4 * 4 * 8;
        let pkv_res = run_ptx_grid(
            &pkv_k.ptx_text,
            [n_tok as u32, 1],
            pkv_k.threads_per_block,
            0,
            &[
                ("p_kpool", ParamVal::Buf(0)),
                ("p_vpool", ParamVal::Buf(1)),
                ("p_k", ParamVal::Buf(2)),
                ("p_v", ParamVal::Buf(3)),
                ("p_table", ParamVal::Buf(4)),
                ("p_rows", ParamVal::Buf(5)),
                ("p_pos", ParamVal::Buf(6)),
                ("p_layer", ParamVal::Buf(7)),
                ("p_tokens", ParamVal::U32(n_tok as u32)),
            ],
            vec![
                vec![0u8; k_pool_len * 2],
                vec![0u8; v_pool_len * 2],
                bf16_bytes(&k_vals),
                bf16_bytes(&v_vals),
                s32_bytes(&table),
                s32_bytes(&tok_rows),
                s32_bytes(&tok_pos),
                s32_bytes(&layer_idx),
            ],
        );
        let kp_out = read_bf16s(&pkv_res.buffers[0]);
        let vp_out = read_bf16s(&pkv_res.buffers[1]);
        let k_ref = read_bf16s(&bf16_bytes(&k_vals));
        let v_ref = read_bf16s(&bf16_bytes(&v_vals));
        for h in 0..2usize {
            let k_base = (((1 * 2 + h) * 4 + 3) * 4 + 1) * 16;
            let v_base = (((1 * 2 + h) * 4 + 3) * 4 + 1) * 8;
            assert_eq!(&kp_out[k_base..k_base + 16], &k_ref[h * 16..(h + 1) * 16]);
            assert_eq!(&vp_out[v_base..v_base + 8], &v_ref[h * 8..(h + 1) * 8]);
        }
        assert_eq!(kp_out.iter().filter(|&&v| v != 0.0).count(), 32);
        assert_eq!(vp_out.iter().filter(|&&v| v != 0.0).count(), 16);

        // 3. `rime.depth_read`: verify 2-barrier fast_reg (256 cols) + streaming (19 cols) with extra & normalize_values.
        for &(cols, fast_expect) in &[(256usize, true), (19usize, false)] {
            let dr_spec = DepthReadSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                query_dtype: ReductionIoDType::F32,
                sources: 3,
                num_queries: 2,
                has_extra: true,
                normalize_values: true,
                scaled: true,
                row_width_hint: cols as u32,
                uses_pdl: false,
                threads_per_block: 0,
            };
            let layout = depth_read_layout(dr_spec, facts).unwrap();
            assert_eq!(layout.fast_reg, fast_expect);
            let dr_k = emit_depth_read_ptx_with_facts(dr_spec, facts).unwrap();
            if fast_expect {
                // Single-warp (`32t`) needs 0 CTA barriers; multi-warp (`256t`, e.g. cols=2048) uses 2.
                let multi_k = emit_depth_read_ptx_with_facts(
                    DepthReadSpec { row_width_hint: 512, ..dr_spec },
                    facts,
                )
                .unwrap();
                let bar_count = multi_k.ptx_text.lines().filter(|l| l.trim() == "bar.sync 0;").count();
                assert_eq!(bar_count, 2, "multi-warp depth_read uses 2 CTA barriers, not 4");
            }
            let rows = 2usize;
            let eps = 1e-5f32;
            let vals: Vec<f32> = (0..rows * 2 * cols).map(|i| ((i * 7 + 3) % 19) as f32 * 0.1 - 0.9).collect();
            let extra: Vec<f32> = (0..rows * cols).map(|i| ((i * 11 + 5) % 17) as f32 * 0.1 - 0.8).collect();
            let queries: Vec<f32> = (0..2 * cols).map(|i| ((i * 3 + 1) % 13) as f32 * 0.1 - 0.6).collect();
            let dr_res = run_ptx_grid(
                &dr_k.ptx_text,
                [rows as u32, 1],
                dr_k.threads_per_block,
                dr_k.smem_bytes,
                &[
                    ("p_vals", ParamVal::Buf(0)),
                    ("p_q", ParamVal::Buf(1)),
                    ("p_extra", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(eps)),
                ],
                vec![
                    bf16_bytes(&vals),
                    f32_bytes(&queries),
                    bf16_bytes(&extra),
                    vec![0u8; rows * 2 * cols * 2],
                ],
            );
            let got = read_bf16s(&dr_res.buffers[3]);
            let v_q = read_bf16s(&bf16_bytes(&vals));
            let e_q = read_bf16s(&bf16_bytes(&extra));
            let scale = 1.0 / (cols as f64).sqrt();
            for r in 0..rows {
                let mut src = vec![vec![0.0f64; cols]; 3];
                for s in 0..2 {
                    for c in 0..cols { src[s][c] = f64::from(v_q[(r * 2 + s) * cols + c]); }
                }
                for c in 0..cols { src[2][c] = f64::from(e_q[r * cols + c]); }
                let mut norm_src = vec![vec![0.0f64; cols]; 3];
                for s in 0..3 {
                    let msq: f64 = src[s].iter().map(|v| v * v).sum::<f64>() / (cols as f64);
                    let inv = 1.0 / (msq + f64::from(eps)).sqrt();
                    for c in 0..cols {
                        norm_src[s][c] = f64::from(bf16_to_f32(f32_to_bf16((src[s][c] * inv) as f32)));
                    }
                }
                for q in 0..2 {
                    let mut logits = [0.0f64; 3];
                    for s in 0..3 {
                        let dot: f64 = (0..cols).map(|c| norm_src[s][c] * f64::from(queries[q * cols + c])).sum();
                        logits[s] = dot * scale;
                    }
                    let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for c in 0..cols {
                        let exp_v: f64 = (0..3).map(|s| (exps[s] / denom) * norm_src[s][c]).sum();
                        let got_v = f64::from(got[(r * 2 + q) * cols + c]);
                        assert!((got_v - exp_v).abs() <= 3e-2, "depth_read cols={cols} r={r} q={q} c={c}: {got_v} vs {exp_v}");
                    }
                }
            }
        }

        // 4. `rime.l2_clip` (TiledProgram): zero-SMEM subwarp fast_vec (cols=64) + periodic scale + streaming (cols=19).
        for &(cols, fast_expect) in &[(64usize, true), (19usize, false)] {
            let spec = L2ClipSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                has_scale: true,
                scale_dtype: ReductionIoDType::F32,
                scale_period: 3,
                row_width_hint: cols as u32,
                uses_pdl: false,
                threads_per_block: 128,
            };
            let layout = l2_clip_layout(spec, facts).unwrap();
            assert_eq!(layout.fast_vec, fast_expect);
            let k = emit_l2_clip_ptx_with_facts(spec, facts).unwrap();
            assert_eq!(k.smem_bytes, 0);
            assert_no_cta_barriers(&k.ptx_text, "l2_clip uses zero CTA barriers");
            let rows = 5usize;
            let thr = 1.5f32;
            let eps = 1e-6f32;
            let x: Vec<f32> = (0..rows * cols).map(|i| ((i * 5 + 1) % 23) as f32 * 0.15 - 1.5).collect();
            let scale: Vec<f32> = (0..3 * cols).map(|i| 0.5 + ((i * 3) % 11) as f32 * 0.1).collect();
            let p = &k.module.kernels[0].params;
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows.div_ceil(layout.rows_per_cta as usize) as u32, 1],
                k.threads_per_block,
                0,
                &[
                    (p[0].name.as_str(), ParamVal::Buf(0)),
                    (p[1].name.as_str(), ParamVal::Buf(1)),
                    (p[2].name.as_str(), ParamVal::Buf(2)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_thr", ParamVal::F32(thr)),
                    ("p_eps", ParamVal::F32(eps)),
                ],
                vec![bf16_bytes(&x), f32_bytes(&scale), vec![0u8; rows * cols * 2]],
            );
            let got = read_bf16s(&res.buffers[2]);
            let x_q = read_bf16s(&bf16_bytes(&x));
            for r in 0..rows {
                let sv: Vec<f64> = (0..cols)
                    .map(|c| f64::from(x_q[r * cols + c]) * f64::from(scale[(r % 3) * cols + c]))
                    .collect();
                let ss: f64 = sv.iter().map(|v| v * v).sum();
                let fac = (f64::from(thr) / (ss.sqrt() + f64::from(eps))).min(1.0);
                for c in 0..cols {
                    let exp = sv[c] * fac;
                    let g = f64::from(got[r * cols + c]);
                    assert!((g - exp).abs() <= 3e-2, "l2_clip cols={cols} r={r} c={c}: {g} vs {exp}");
                }
            }
        }

        // 5. `rime.pair_rms_norm` (TiledProgram): fast_reg (256 cols) + streaming (19 cols), shared_u + raw_site_inner + emit_sigma.
        for &(cols, fast_expect) in &[(256usize, true), (19usize, false)] {
            let sites = 2usize;
            let raw_total = 4usize;
            let raw_off = 1usize;
            let rows = 3usize;
            let eps = 1e-5f32;
            let spec = PairRmsNormSpec {
                target_sm: TargetSm::Sm103a,
                u_dtype: ReductionIoDType::Bf16,
                raw_dtype: ReductionIoDType::F32,
                out_dtype: ReductionIoDType::Bf16,
                sites: sites as u32,
                raw_total_sites: raw_total as u32,
                raw_site_offset: raw_off as u32,
                shared_u: true,
                raw_site_inner: true,
                emit_sigma: true,
                row_width_hint: cols as u32,
                uses_pdl: false,
                threads_per_block: 0,
            };
            let layout = pair_rms_norm_layout(spec, facts).unwrap();
            assert_eq!(layout.fast_reg, fast_expect);
            let k = emit_pair_rms_norm_ptx_with_facts(spec, facts).unwrap();
            let u: Vec<f32> = (0..rows * cols).map(|i| ((i * 7 + 1) % 19) as f32 * 0.1 - 0.9).collect();
            let raw: Vec<f32> = (0..rows * raw_total * cols).map(|i| ((i * 5 + 2) % 17) as f32 * 0.1 - 0.8).collect();
            let p = &k.module.kernels[0].params;
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, sites as u32],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    (p[0].name.as_str(), ParamVal::Buf(0)),
                    (p[1].name.as_str(), ParamVal::Buf(1)),
                    (p[2].name.as_str(), ParamVal::Buf(2)),
                    (p[3].name.as_str(), ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_cols", ParamVal::U32(cols as u32)),
                    ("p_eps", ParamVal::F32(eps)),
                ],
                vec![
                    bf16_bytes(&u),
                    f32_bytes(&raw),
                    vec![0u8; sites * rows * 2 * cols * 2],
                    vec![0u8; sites * rows * 4],
                ],
            );
            let got = read_bf16s(&res.buffers[2]);
            let sig = read_f32s(&res.buffers[3]);
            let u_q = read_bf16s(&bf16_bytes(&u));
            for s in 0..sites {
                for r in 0..rows {
                    let ssu: f64 = (0..cols).map(|c| f64::from(u_q[r * cols + c]).powi(2)).sum();
                    let ssr: f64 = (0..cols)
                        .map(|c| f64::from(raw[(r * raw_total + s + raw_off) * cols + c]).powi(2))
                        .sum();
                    let sig_u = (ssu / (cols as f64) + f64::from(eps)).sqrt();
                    let sig_r = (ssr / (cols as f64) + f64::from(eps)).sqrt();
                    assert!((f64::from(sig[s * rows + r]) - sig_u).abs() <= 1e-4);
                    for c in 0..cols {
                        let base = (s * rows + r) * 2 * cols;
                        let exp_u = f64::from(u_q[r * cols + c]) / sig_u;
                        let exp_r = f64::from(raw[(r * raw_total + s + raw_off) * cols + c]) / sig_r;
                        assert!((f64::from(got[base + c]) - exp_u).abs() <= 3e-2);
                        assert!((f64::from(got[base + cols + c]) - exp_r).abs() <= 3e-2);
                    }
                }
            }
        }

        // 6. `rime.cross_pass_blend` (TiledProgram): both `!has_norm` (RowProgram) and `has_norm` (RowReduceProgram).
        for &(has_norm, cols) in &[(false, 256usize), (true, 256usize), (true, 19usize)] {
            let sites = 2usize;
            let rows = 2usize;
            let eps = 1e-5f32;
            let spec = CrossPassBlendSpec {
                target_sm: TargetSm::Sm103a,
                u_dtype: ReductionIoDType::Bf16,
                raw_dtype: ReductionIoDType::Bf16,
                gates_dtype: ReductionIoDType::Bf16,
                norm_weight_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                sites: sites as u32,
                raw_total_sites: sites as u32,
                raw_site_offset: 0,
                shared_u: false,
                raw_site_inner: false,
                additive: true,
                has_sigma: true,
                has_norm,
                shared_norm_weight: false,
                scale_offset: true,
                scale_after_cast: true,
                round_before_norm: true,
                row_width_hint: cols as u32,
                uses_pdl: false,
                threads_per_block: 0,
            };
            let k = emit_cross_pass_blend_ptx_with_facts(spec, facts).unwrap();
            let u: Vec<f32> = (0..sites * rows * cols).map(|i| ((i * 5 + 1) % 17) as f32 * 0.1 - 0.8).collect();
            let raw: Vec<f32> = (0..sites * rows * cols).map(|i| ((i * 7 + 2) % 19) as f32 * 0.1 - 0.9).collect();
            let gates: Vec<f32> = (0..sites * rows * 3 * cols).map(|i| ((i * 3 + 1) % 13) as f32 * 0.1 - 0.6).collect();
            let sigma: Vec<f32> = (0..sites * rows).map(|i| 0.5 + (i as f32) * 0.25).collect();
            let nw: Vec<f32> = (0..sites * cols).map(|i| ((i * 11) % 15) as f32 * 0.05 - 0.3).collect();
            let p = &k.module.kernels[0].params;
            let mut bufs = vec![bf16_bytes(&u), bf16_bytes(&raw), bf16_bytes(&gates), f32_bytes(&sigma)];
            let mut params = vec![
                (p[0].name.as_str(), ParamVal::Buf(0)),
                (p[1].name.as_str(), ParamVal::Buf(1)),
                (p[2].name.as_str(), ParamVal::Buf(2)),
                (p[3].name.as_str(), ParamVal::Buf(3)),
            ];
            let out_buf_idx = if has_norm {
                bufs.push(bf16_bytes(&nw));
                params.push((p[4].name.as_str(), ParamVal::Buf(4)));
                bufs.push(vec![0u8; sites * rows * cols * 2]);
                params.push((p[5].name.as_str(), ParamVal::Buf(5)));
                5
            } else {
                bufs.push(vec![0u8; sites * rows * cols * 2]);
                params.push((p[4].name.as_str(), ParamVal::Buf(4)));
                4
            };
            params.push(("p_rows", ParamVal::U32(rows as u32)));
            params.push(("p_cols", ParamVal::U32(cols as u32)));
            params.push((p.last().unwrap().name.as_str(), ParamVal::F32(eps)));
            let res = run_ptx_grid(
                &k.ptx_text,
                [rows as u32, sites as u32],
                k.threads_per_block,
                k.smem_bytes,
                &params,
                bufs,
            );
            let got = read_bf16s(&res.buffers[out_buf_idx]);
            let u_q = read_bf16s(&bf16_bytes(&u));
            let r_q = read_bf16s(&bf16_bytes(&raw));
            let g_q = read_bf16s(&bf16_bytes(&gates));
            let nw_q = read_bf16s(&bf16_bytes(&nw));
            for s in 0..sites {
                for r in 0..rows {
                    let sr = s * rows + r;
                    let mut xs = vec![0.0f64; cols];
                    for c in 0..cols {
                        let g0 = f64::from(g_q[sr * 3 * cols + c]).tanh();
                        let f0 = f64::from(g_q[sr * 3 * cols + cols + c]).tanh();
                        let a0 = f64::from(g_q[sr * 3 * cols + 2 * cols + c]).tanh();
                        let x = (1.0 - f0) * f64::from(u_q[sr * cols + c])
                            + f64::from(sigma[sr]) * (g0 * f64::from(r_q[sr * cols + c]) + a0);
                        xs[c] = if has_norm {
                            f64::from(bf16_to_f32(f32_to_bf16(x as f32)))
                        } else {
                            x
                        };
                    }
                    let inv = if has_norm {
                        let msq: f64 = xs.iter().map(|v| v * v).sum::<f64>() / (cols as f64);
                        1.0 / (msq + f64::from(eps)).sqrt()
                    } else {
                        1.0
                    };
                    for c in 0..cols {
                        let exp = if has_norm {
                            let n = f64::from(bf16_to_f32(f32_to_bf16((xs[c] * inv) as f32)));
                            let w = f64::from(bf16_to_f32(f32_to_bf16((f64::from(nw_q[s * cols + c]) + 1.0) as f32)));
                            n * w
                        } else {
                            xs[c]
                        };
                        let g = f64::from(got[sr * cols + c]);
                        assert!((g - exp).abs() <= 3e-2, "cp_blend norm={has_norm} cols={cols} s={s} r={r} c={c}: {g} vs {exp}");
                    }
                }
            }
        }
    }
}
