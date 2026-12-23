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
pub mod norm;
pub mod plan;
pub mod pointwise;
pub mod primitives;
#[cfg(test)]
pub(crate) mod ptx_eval;
pub mod quantize;
pub mod scan;

pub use chain::{
    RowChainOp, emit_row_chain_ptx, emit_row_chain_ptx_with_facts, plan_row_chain_with_facts,
    validate_row_chain_ops,
};
pub use norm::{
    emit_row_norm_bwd_ptx, emit_row_norm_bwd_ptx_with_facts, emit_row_norm_fwd_ptx,
    emit_row_norm_fwd_ptx_with_facts, plan_row_norm_bwd_with_facts, plan_row_norm_fwd_with_facts,
};
pub use plan::{
    BLOCK_QUANT_DUAL_SMEM_BYTES, BlockQuantFormat, BlockQuantizeSpec, ChunkedPrefixScanSpec,
    GateActivation, GateForm, GatedReadSpec, GatherRowKind, GatherRowSpec, MAX_FUSED_STREAMS,
    MAX_SINKHORN_DIM, MhcCollapsedNormSpec, MhcFormedStatisticsSpec, MhcMixesReverseSpec,
    MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec, PrefixScanOp,
    ROW_CHAIN_MAX_ABI_PARAMS, ROW_CONTROL_REGISTERS, ROW_UNGATED_TWO_WARP_MAX_COLS, ResidualMode,
    RouterSpec, RowCacheTier, RowChainReduce, RowChainSpec, RowLaunchPlan,
    RowNormEpilogue, RowNormKind, RowNormSpec, RowSpecError, SINKHORN_WORKING_MATRICES,
    SinkhornPlan, SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec,
    TOPK_RADIX_WORKSPACE_BYTES, TopKMaskSpec, derive_persistent_ctas, derive_row_launch_plan,
    derive_row_warps, derive_sinkhorn_plan, validate_block_quant_spec,
    validate_chunked_prefix_scan_spec, validate_gated_read_spec, validate_gather_row_spec,
    validate_mhc_collapsed_spec, validate_mhc_formed_statistics_spec,
    validate_mhc_mixes_reverse_spec, validate_mhc_stream_mix_spec, validate_mixed_sources_spec,
    validate_router_spec, validate_row_chain_spec, validate_row_norm_spec, validate_sinkhorn_spec,
    validate_swiglu_spec, validate_top_k_mask_spec,
};
pub use pointwise::{
    emit_gated_read_ptx, emit_gated_read_ptx_with_facts, emit_mhc_collapsed_norm_ptx,
    emit_mhc_collapsed_norm_ptx_with_facts, emit_mhc_formed_statistics_ptx,
    emit_mhc_formed_statistics_ptx_with_facts, emit_mhc_mixes_reverse_ptx,
    emit_mhc_mixes_reverse_ptx_with_facts, emit_mhc_stream_mix_ptx,
    emit_mhc_stream_mix_ptx_with_facts, emit_mixed_sources_ptx, emit_mixed_sources_ptx_with_facts,
    emit_sinkhorn_ptx, emit_sinkhorn_ptx_with_facts, emit_swiglu_ptx, emit_swiglu_ptx_with_facts,
    plan_gated_read_with_facts, plan_mhc_collapsed_norm_with_facts,
    plan_mhc_formed_statistics_with_facts, plan_mhc_mixes_reverse_with_facts,
    plan_mhc_stream_mix_with_facts, plan_mixed_sources_with_facts, plan_sinkhorn_with_facts,
    plan_swiglu_with_facts,
};
pub use primitives::PlannedRowKernel;
pub use quantize::{
    emit_block_quantize_ptx, emit_block_quantize_ptx_with_facts, emit_gather_row_ptx,
    emit_gather_row_ptx_with_facts, emit_router_ptx, emit_router_ptx_with_facts,
    plan_block_quantize_with_facts, plan_gather_row_with_facts, plan_router_with_facts,
};
pub use scan::{
    emit_chunked_prefix_scan_ptx, emit_chunked_prefix_scan_ptx_with_facts, emit_top_k_mask_ptx,
    emit_top_k_mask_ptx_with_facts, plan_chunked_prefix_scan_with_facts,
    plan_top_k_mask_with_facts,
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
    use crate::codegen::rows::ptx_eval::{
        ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, read_bf16s, read_f32s, read_u32s,
        run_ptx_grid, s32_bytes,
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

    fn buf2(dtype: BufferDType, d0: u64, d1: u64) -> BufferContract {
        BufferContract {
            dtype,
            rank: 2,
            dims: [d0, d1, 1, 1, 1],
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

        // ROW_SHARE = 40: 1 warp <= 128, 2 warps <= 2560, 8 warps > 2560; 4 warps gated.
        assert_eq!(derive_row_warps(128, false, 0, h100).unwrap(), 1);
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
        let ctas_p4 = derive_persistent_ctas(12_288, 4, 4, h100).unwrap();
        assert_eq!(ctas_p4 % 4, 0);

        // Sinkhorn H=4 I=20 B200 keeps all 19 checkpoints (stride=1); H=8 I=20 B200 128t fits cleanly in SMEM!
        let sk4 = derive_sinkhorn_plan(4, 20, true, 4, b200).unwrap();
        assert_eq!(sk4.kept_checkpoints, 19);
        assert_eq!(sk4.checkpoint_every, 1);
        assert!(sk4.smem_bytes <= b200.max_smem_bytes);

        let sk8 = derive_sinkhorn_plan(8, 20, true, 4, b200).unwrap();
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
                target_sm: sm,
                kind: RowNormKind::RmsNorm,
                io_dtype: ReductionIoDType::Bf16,
                residual: ResidualMode::Add,
                gate_form: GateForm::None,
                gate_activation: GateActivation::Silu,
                epilogue: RowNormEpilogue::Plain,
                has_weight: true,
                has_bias: false,
                weight_f32: false,
                weight_offset: true,
                after_cast: false,
                inverse_rounded: false,
                weight_first: false,
                weight_period: 1,
                inject_group_size: 1,
                has_stream_cotangent: true,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 2560,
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
            let expected = 100.0 + 0.5 * src_vals[c] + 0.25 * src_vals[8 + c];
            assert!((gs_out[c] - expected).abs() < 1e-5, "col {c}: got {} exp {expected}", gs_out[c]);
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

    /// Behavioral witness (F3): Gate-first preserves unrounded FP32 across staged and streaming
    /// paths for bulk (`D=128`), scalar tail (`D=131`), and FP8 epilogue.
    #[test]
    fn behavioral_witness_gate_first_fp32_staged_vs_streaming_parity() {
        for (cols, epilogue) in [
            (128u32, RowNormEpilogue::Plain),
            (131u32, RowNormEpilogue::Plain),
            (128u32, RowNormEpilogue::RowQuantizeFp8E4M3),
        ] {
            let make_spec = |hint: u32| RowNormSpec {
                target_sm: TargetSm::Sm100a,
                kind: RowNormKind::RmsNorm,
                io_dtype: ReductionIoDType::Bf16,
                residual: ResidualMode::None,
                gate_form: GateForm::GateFirst,
                gate_activation: GateActivation::Sigmoid,
                epilogue,
                has_weight: true,
                has_bias: false,
                weight_f32: false,
                weight_offset: false,
                after_cast: false,
                inverse_rounded: false,
                weight_first: false,
                weight_period: 1,
                inject_group_size: 1,
                has_stream_cotangent: false,
                accurate: true,
                uses_pdl: false,
                threads_per_block: 64,
                row_width_hint: hint,
            };
            let staged = emit_row_norm_fwd_ptx(make_spec(cols)).unwrap();
            let stream = emit_row_norm_fwd_ptx(make_spec(0)).unwrap();
            assert!(staged.smem_bytes > stream.smem_bytes, "staged path must allocate FP32 SMEM");

            let x = bf16_bytes(&vec![1.0f32; cols as usize]);
            let w = bf16_bytes(&vec![1.0f32; cols as usize]);
            let g = bf16_bytes(&vec![bf16_to_f32(0x3dcd); cols as usize]); // exact 0.10009765625

            let run_one = |k: &crate::codegen::ir::GeneratedKernel| {
                let is_fp8 = matches!(epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
                let y_len = if is_fp8 { cols as usize } else { (cols * 2) as usize };
                let mut params = vec![
                    ("p_x", ParamVal::Buf(0)),
                    ("p_y", ParamVal::Buf(1)),
                    ("p_stat0", ParamVal::Buf(2)),
                ];
                let mut bufs = vec![x.clone(), vec![0u8; y_len], vec![0u8; 4]];
                if is_fp8 {
                    params.push(("p_scale_out", ParamVal::Buf(bufs.len())));
                    bufs.push(vec![0u8; 4]);
                }
                params.push(("p_w", ParamVal::Buf(bufs.len())));
                bufs.push(w.clone());
                params.push(("p_gate", ParamVal::Buf(bufs.len())));
                bufs.push(g.clone());
                params.push(("p_rows", ParamVal::U32(1)));
                params.push(("p_cols", ParamVal::U32(cols)));
                params.push(("p_eps", ParamVal::F32(1e-5)));
                run_ptx_grid(&k.ptx_text, [1, 1], k.threads_per_block, k.smem_bytes, &params, bufs)
            };

            let r_staged = run_one(&staged);
            let r_stream = run_one(&stream);
            assert_eq!(
                r_staged.buffers[1], r_stream.buffers[1],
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
            target_sm: TargetSm::Sm100a,
            kind: RowNormKind::LayerNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: true,
            weight_f32: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 128,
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

        // 2. Single-warp aligned BF16 FP8 row norm (v4 store -> scalar FP8 absmax/out cross-lane read).
        let fp8 = emit_row_norm_fwd_ptx(RowNormSpec {
            target_sm: TargetSm::Sm100a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::RowQuantizeFp8E4M3,
            has_weight: false,
            has_bias: false,
            weight_f32: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 128,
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
            target_sm: TargetSm::Sm100a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::F32,
            residual: ResidualMode::None,
            gate_form: GateForm::GateAfter,
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_f32: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 32,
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
            target_sm: TargetSm::Sm100a,
            kind: RowNormKind::LayerNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_f32: false,
            weight_offset: false,
            after_cast: true,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 32,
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
            target_sm: TargetSm::Sm100a,
            kind: RowNormKind::LayerNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_f32: false,
            weight_offset: false,
            after_cast: true,
            inverse_rounded: true,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 32,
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
        // 1. Sinkhorn H=4, I=20 backward on B200 (128 threads): 0 replay rounds + exact f64 grad.
        let sk4 = emit_sinkhorn_ptx(SinkhornSpec {
            target_sm: TargetSm::Sm100a,
            io_dtype: ReductionIoDType::F32,
            dim: 4,
            iters: 20,
            backward: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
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
        // Zero replay rounds (`L_rp_r_oe`), 18 checkpoint-advance rounds (`L_ck_r_oe`), 19 capture rounds (`L_br_r_oe`).
        assert_eq!(sk4_res.label_hits.get("L_rp_r_oe").copied().unwrap_or(0), 0);
        assert_eq!(sk4_res.label_hits.get("L_ck_r_oe").copied().unwrap_or(0), 18);
        assert_eq!(sk4_res.label_hits.get("L_br_r_oe").copied().unwrap_or(0), 19);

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
            for comb_transposed in [false, true] {
                for backward in [false, true] {
                    let g = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
                        target_sm: TargetSm::Sm100a,
                        io_dtype: ReductionIoDType::Bf16,
                        branch_dtype: if matches!(kind, StreamMixKind::MemoryBlend) {
                            ReductionIoDType::F32
                        } else {
                            ReductionIoDType::Bf16
                        },
                        kind,
                        streams: 4,
                        comb_transposed,
                        backward,
                        uses_pdl: true,
                        threads_per_block: 0,
                        row_width_hint: 2560,
                    })
                    .unwrap();
                    audit_kernel_ir(&g.module.kernels[0]).unwrap();
                }
            }
        }
        for has_table in [false, true] {
            for comb_transposed in [false, true] {
                let g = emit_mhc_formed_statistics_ptx(MhcFormedStatisticsSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    kind: StreamMixKind::MhcResidualMix,
                    streams: 4,
                    comb_transposed,
                    has_table,
                    uses_pdl: true,
                    threads_per_block: 0,
                    row_width_hint: 2560,
                })
                .unwrap();
                audit_kernel_ir(&g.module.kernels[0]).unwrap();
            }
        }
        for compute_dtable in [false, true] {
            let g = emit_mhc_mixes_reverse_ptx(MhcMixesReverseSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                compute_dtable,
                uses_pdl: true,
                threads_per_block: 0,
            })
            .unwrap();
            audit_kernel_ir(&g.module.kernels[0]).unwrap();
        }
        for (backward, has_other, run_cols) in [
            (false, false, 0),
            (false, false, 16),
            (true, false, 0),
            (true, true, 16),
        ] {
            let g = emit_gated_read_ptx(GatedReadSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                ways: 4,
                run_cols,
                backward,
                has_other,
                accurate: true,
                uses_pdl: true,
                threads_per_block: 0,
                row_width_hint: 2048,
            })
            .unwrap();
            audit_kernel_ir(&g.module.kernels[0]).unwrap();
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
        use ptx_eval::{ParamVal, f32_bytes, read_f32s, run_ptx_grid};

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
        let ch_res = run_ptx_grid(
            &ch.ptx_text,
            [rows as u32, 1],
            ch.threads_per_block,
            ch.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_side0", ParamVal::Buf(1)),
                ("p_side1", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_aux0", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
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
            let res = run_ptx_grid(
                &k.ptx_text,
                [1, 1],
                k.threads_per_block,
                k.smem_bytes,
                &[
                    ("p_x", ParamVal::Buf(0)),
                    ("p_out", ParamVal::Buf(1)),
                    ("p_rows", ParamVal::U32(1)),
                    ("p_cols", ParamVal::U32(2)),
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
        let mut ch95_params: Vec<(String, ParamVal)> = vec![("p_x".into(), ParamVal::Buf(0))];
        let mut ch95_bufs: Vec<Vec<u8>> = vec![f32_bytes(&[1.0, 2.0, 3.0, 4.0])];
        for s in 0..9usize {
            ch95_params.push((format!("p_side{s}"), ParamVal::Buf(ch95_bufs.len())));
            ch95_bufs.push(f32_bytes(&[(s + 1) as f32; 4]));
        }
        ch95_params.push(("p_out".into(), ParamVal::Buf(ch95_bufs.len())));
        let out_idx95 = ch95_bufs.len();
        ch95_bufs.push(vec![0u8; 16]);
        for a in 0..5usize {
            ch95_params.push((format!("p_aux{a}"), ParamVal::Buf(ch95_bufs.len())));
            ch95_bufs.push(vec![0u8; 16]);
        }
        ch95_params.push(("p_rows".into(), ParamVal::U32(1)));
        ch95_params.push(("p_cols".into(), ParamVal::U32(4)));
        let ch95_param_refs: Vec<(&str, ParamVal)> =
            ch95_params.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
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
            emit_indices: false,
            emit_values: false,
            has_keep: false,
            mask_output: false,
            uses_pdl: false,
            threads_per_block: 1024,
        })
        .unwrap();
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
        use ptx_eval::{ParamVal, bf16_bytes, f32_bytes, read_f32s, run_ptx_grid, run_ptx_grid_3d, s32_bytes};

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
            [r as u32, (d / 128) as u32, b as u32],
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
            [d as u32, (r / 128) as u32, b as u32],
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

        let radix_u8 = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            top_k: k_val as u32,
            emit_indices: false,
            emit_values: false,
            has_keep: true,
            mask_output: true,
            uses_pdl: false,
            threads_per_block: 128,
        })
        .unwrap();
        assert!(radix_u8.module.kernels[0].name.contains("topk_radix"));
        let r_res = run_ptx_grid(
            &radix_u8.ptx_text,
            [rows_k as u32, 1],
            radix_u8.threads_per_block,
            radix_u8.smem_bytes,
            &[
                ("p_logits", ParamVal::Buf(0)),
                ("p_keep", ParamVal::Buf(1)),
                ("p_masked", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(rows_k as u32)),
                ("p_cols", ParamVal::U32(cols_k as u32)),
            ],
            vec![f32_bytes(&sc), keep.clone(), vec![0u8; rows_k * cols_k]],
        );

        let order_key = |v: f32| -> u32 {
            let c = v + 0.0f32;
            if c.is_nan() {
                u32::MAX
            } else {
                let b = c.to_bits();
                if b >= 0x8000_0000 { !b } else { b ^ 0x8000_0000 }
            }
        };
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
            assert_eq!(got, expected.as_slice(), "radix u8 top_k_mask mismatch on row {ri}");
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
            target_sm: TargetSm::Sm103a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_f32: false,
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
            row_width_hint: 2048,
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
    fn behavioral_witness_mhc_transposed_comb_formed_stats_and_mixes_reverse() {
        use super::ptx_eval::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid,
        };

        // (1) MhcResidualMix Fwd & Bwd with comb_transposed=true on asymmetric comb[r, j, k].
        let (rows, streams, cols) = (2usize, 4usize, 13usize);
        let lanes: Vec<f32> = (0..rows * streams * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 17 + 3) % 23) as f32 - 11.0) * 0.125)))
            .collect();
        let comb: Vec<f32> = (0..rows * streams * streams)
            .map(|i| (((i * 29 + 5) % 19) as f32 - 9.0) * 0.07 + if i % 5 == 0 { 0.3 } else { 0.0 })
            .collect();
        let post: Vec<f32> = (0..rows * streams)
            .map(|i| 0.25 + (i as f32) * 0.1)
            .collect();
        let branch: Vec<f32> = (0..rows * cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 7) % 17) as f32 - 8.0) * 0.2)))
            .collect();

        let fwd = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::Bf16,
            kind: StreamMixKind::MhcResidualMix,
            streams: streams as u32,
            comb_transposed: true,
            backward: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let fwd_res = run_ptx_grid(
            &fwd.ptx_text,
            [rows as u32, 1],
            fwd.threads_per_block,
            fwd.smem_bytes,
            &[
                ("p_lanes", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&lanes),
                f32_bytes(&comb),
                f32_bytes(&post),
                bf16_bytes(&branch),
                vec![0u8; rows * streams * cols * 2],
            ],
        );
        let got_out = read_bf16s(&fwd_res.buffers[4]);
        let mut ref_out = vec![0.0f32; rows * streams * cols];
        for r in 0..rows {
            for k in 0..streams {
                for d in 0..cols {
                    let mut acc = 0.0f64;
                    for j in 0..streams {
                        // comb_transposed=true reads comb[r, j, k] ([from, to]).
                        acc += (comb[r * streams * streams + j * streams + k] as f64)
                            * (lanes[(r * streams + j) * cols + d] as f64);
                    }
                    acc += (post[r * streams + k] as f64) * (branch[r * cols + d] as f64);
                    let expected = bf16_to_f32(f32_to_bf16(acc as f32));
                    let idx = (r * streams + k) * cols + d;
                    ref_out[idx] = expected;
                    assert!(
                        (got_out[idx] - expected).abs() <= 1e-2,
                        "mhcmix ct fwd mismatch at ({r},{k},{d}): got {} vs {}",
                        got_out[idx],
                        expected
                    );
                }
            }
        }

        let bwd = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::Bf16,
            kind: StreamMixKind::MhcResidualMix,
            streams: streams as u32,
            comb_transposed: true,
            backward: true,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let dout = lanes.clone();
        let bwd_res = run_ptx_grid(
            &bwd.ptx_text,
            [rows as u32, 1],
            bwd.threads_per_block,
            bwd.smem_bytes,
            &[
                ("p_dout", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_dlanes", ParamVal::Buf(3)),
                ("p_dbranch", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&dout),
                f32_bytes(&comb),
                f32_bytes(&post),
                vec![0u8; rows * streams * cols * 2],
                vec![0u8; rows * cols * 2],
            ],
        );
        let got_dlanes = read_bf16s(&bwd_res.buffers[3]);
        let got_dbranch = read_bf16s(&bwd_res.buffers[4]);
        for r in 0..rows {
            for d in 0..cols {
                let mut dbr = 0.0f64;
                for k in 0..streams {
                    dbr += (post[r * streams + k] as f64) * (dout[(r * streams + k) * cols + d] as f64);
                }
                let exp_dbr = bf16_to_f32(f32_to_bf16(dbr as f32));
                assert!((got_dbranch[r * cols + d] - exp_dbr).abs() <= 1e-2);
                for j in 0..streams {
                    let mut dl = 0.0f64;
                    for k in 0..streams {
                        dl += (comb[r * streams * streams + j * streams + k] as f64)
                            * (dout[(r * streams + k) * cols + d] as f64);
                    }
                    let exp_dl = bf16_to_f32(f32_to_bf16(dl as f32));
                    let idx = (r * streams + j) * cols + d;
                    assert!((got_dlanes[idx] - exp_dl).abs() <= 1e-2);
                }
            }
        }

        // (2) MhcFormedStatistics with table (mixes = 11 > TILE_M = 8 to exercise multi-tile path).
        let mixes = 11usize;
        let width = streams * cols;
        let table: Vec<f32> = (0..mixes * width)
            .map(|i| (((i * 19 + 7) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let fs_k = emit_mhc_formed_statistics_ptx(MhcFormedStatisticsSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            kind: StreamMixKind::MhcResidualMix,
            streams: streams as u32,
            comb_transposed: true,
            has_table: true,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let fs_res = run_ptx_grid(
            &fs_k.ptx_text,
            [rows as u32, 1],
            fs_k.threads_per_block,
            fs_k.smem_bytes,
            &[
                ("p_lanes", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_table", ParamVal::Buf(4)),
                ("p_out", ParamVal::Buf(5)),
                ("p_squares", ParamVal::Buf(6)),
                ("p_sums", ParamVal::Buf(7)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
                ("p_mixes", ParamVal::U32(mixes as u32)),
            ],
            vec![
                bf16_bytes(&lanes),
                f32_bytes(&comb),
                f32_bytes(&post),
                bf16_bytes(&branch),
                f32_bytes(&table),
                vec![0u8; rows * width * 2],
                vec![0u8; rows * 4],
                vec![0u8; rows * mixes * 4],
            ],
        );
        let fs_out = read_bf16s(&fs_res.buffers[5]);
        let fs_sq = read_f32s(&fs_res.buffers[6]);
        let fs_sums = read_f32s(&fs_res.buffers[7]);
        assert_eq!(fs_out, got_out);
        for r in 0..rows {
            let exp_sq: f64 = (0..width)
                .map(|c| {
                    let v = ref_out[r * width + c] as f64;
                    v * v
                })
                .sum();
            assert!(
                (fs_sq[r] as f64 - exp_sq).abs() <= 1e-2,
                "formed stats squares mismatch row {r}: got {} vs {exp_sq}",
                fs_sq[r]
            );
            for m in 0..mixes {
                let exp_sum: f64 = (0..width)
                    .map(|c| (ref_out[r * width + c] as f64) * (table[m * width + c] as f64))
                    .sum();
                assert!(
                    (fs_sums[r * mixes + m] as f64 - exp_sum).abs() <= 1e-2,
                    "formed stats sum mismatch ({r},{m}): got {} vs {exp_sum}",
                    fs_sums[r * mixes + m]
                );
            }
        }

        // (3) MhcMixesReverse with compute_dtable=true, width=73 (non-multiple of 64), mixes=11 (> 8).
        let (mr_rows, mr_width, mr_mixes) = (5usize, 73usize, 11usize);
        let mr_streams: Vec<f32> = (0..mr_rows * mr_width)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 5) % 21) as f32 - 10.0) * 0.125)))
            .collect();
        let mr_scaled: Vec<f32> = (0..mr_rows * mr_mixes)
            .map(|i| (((i * 23 + 3) % 17) as f32 - 8.0) * 0.08)
            .collect();
        let mr_coeff: Vec<f32> = (0..mr_rows).map(|r| 0.3 - (r as f32) * 0.15).collect();
        let mr_table: Vec<f32> = (0..mr_mixes * mr_width)
            .map(|i| (((i * 31 + 11) % 25) as f32 - 12.0) * 0.06)
            .collect();
        let mr_k = emit_mhc_mixes_reverse_ptx(MhcMixesReverseSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            compute_dtable: true,
            uses_pdl: false,
            threads_per_block: 64,
        })
        .unwrap();
        let mr_grid_x = (mr_width as u32).div_ceil(mr_k.threads_per_block);
        let mr_res = run_ptx_grid(
            &mr_k.ptx_text,
            [mr_grid_x, 1],
            mr_k.threads_per_block,
            mr_k.smem_bytes,
            &[
                ("p_streams", ParamVal::Buf(0)),
                ("p_scaled", ParamVal::Buf(1)),
                ("p_coeff", ParamVal::Buf(2)),
                ("p_table", ParamVal::Buf(3)),
                ("p_dstreams", ParamVal::Buf(4)),
                ("p_dtable", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(mr_rows as u32)),
                ("p_cols", ParamVal::U32(mr_width as u32)),
                ("p_mixes", ParamVal::U32(mr_mixes as u32)),
            ],
            vec![
                bf16_bytes(&mr_streams),
                f32_bytes(&mr_scaled),
                f32_bytes(&mr_coeff),
                f32_bytes(&mr_table),
                vec![0u8; mr_rows * mr_width * 2],
                vec![0u8; mr_mixes * mr_width * 4],
            ],
        );
        let got_dstreams = read_bf16s(&mr_res.buffers[4]);
        let got_dtable = read_f32s(&mr_res.buffers[5]);
        for r in 0..mr_rows {
            for c in 0..mr_width {
                let mut acc = (mr_coeff[r] as f64) * (mr_streams[r * mr_width + c] as f64);
                for m in 0..mr_mixes {
                    acc += (mr_scaled[r * mr_mixes + m] as f64) * (mr_table[m * mr_width + c] as f64);
                }
                let exp = bf16_to_f32(f32_to_bf16(acc as f32));
                assert!(
                    (got_dstreams[r * mr_width + c] - exp).abs() <= 1e-2,
                    "mixes_reverse dstreams mismatch ({r},{c}): got {} vs {exp}",
                    got_dstreams[r * mr_width + c]
                );
            }
        }
        for m in 0..mr_mixes {
            for c in 0..mr_width {
                let mut acc = 0.0f64;
                for r in 0..mr_rows {
                    acc += (mr_scaled[r * mr_mixes + m] as f64) * (mr_streams[r * mr_width + c] as f64);
                }
                assert!(
                    (got_dtable[m * mr_width + c] as f64 - acc).abs() <= 1e-3,
                    "mixes_reverse dtable mismatch ({m},{c}): got {} vs {acc}",
                    got_dtable[m * mr_width + c]
                );
            }
        }

        // 4. `memory_blend` with mixed F32 total alongside BF16 lanes (`out` in BF16, `dtotal` in
        //    full F32 precision without BF16 double-rounding).
        let total_f32: Vec<f32> = (0..rows * cols)
            .map(|i| 1.0001221 + (i as f32) * 0.000317)
            .collect();
        let mb_fwd = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::F32,
            kind: StreamMixKind::MemoryBlend,
            streams: streams as u32,
            comb_transposed: false,
            backward: false,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let mb_fwd_res = run_ptx_grid(
            &mb_fwd.ptx_text,
            [rows as u32, 1],
            mb_fwd.threads_per_block,
            mb_fwd.smem_bytes,
            &[
                ("p_lanes", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_branch", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&lanes),
                f32_bytes(&comb),
                f32_bytes(&post),
                f32_bytes(&total_f32),
                vec![0u8; rows * streams * cols * 2],
            ],
        );
        let got_mb_out = read_bf16s(&mb_fwd_res.buffers[4]);
        for r in 0..rows {
            for i in 0..streams {
                for d in 0..cols {
                    let mut mixed = 0.0f64;
                    for j in 0..streams {
                        mixed += (comb[r * streams * streams + i * streams + j] as f64)
                            * (lanes[(r * streams + j) * cols + d] as f64);
                    }
                    let rate = post[r * streams + i] as f64;
                    let exp = bf16_to_f32(f32_to_bf16(
                        ((1.0 - rate) * mixed + rate * (total_f32[r * cols + d] as f64)) as f32,
                    ));
                    let idx = (r * streams + i) * cols + d;
                    assert!(
                        (got_mb_out[idx] - exp).abs() <= 1e-2,
                        "memblend mixed f32 total fwd mismatch ({r},{i},{d}): got {} vs {exp}",
                        got_mb_out[idx]
                    );
                }
            }
        }
        let mb_bwd = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            branch_dtype: ReductionIoDType::F32,
            kind: StreamMixKind::MemoryBlend,
            streams: streams as u32,
            comb_transposed: false,
            backward: true,
            uses_pdl: false,
            threads_per_block: 64,
            row_width_hint: cols as u32,
        })
        .unwrap();
        let mb_bwd_res = run_ptx_grid(
            &mb_bwd.ptx_text,
            [rows as u32, 1],
            mb_bwd.threads_per_block,
            mb_bwd.smem_bytes,
            &[
                ("p_dout", ParamVal::Buf(0)),
                ("p_mix", ParamVal::Buf(1)),
                ("p_rate", ParamVal::Buf(2)),
                ("p_dlanes", ParamVal::Buf(3)),
                ("p_dbranch", ParamVal::Buf(4)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_cols", ParamVal::U32(cols as u32)),
            ],
            vec![
                bf16_bytes(&dout),
                f32_bytes(&comb),
                f32_bytes(&post),
                vec![0u8; rows * streams * cols * 2],
                vec![0u8; rows * cols * 4],
            ],
        );
        let got_dtotal = read_f32s(&mb_bwd_res.buffers[4]);
        for r in 0..rows {
            for d in 0..cols {
                let mut acc = 0.0f64;
                for i in 0..streams {
                    acc += (post[r * streams + i] as f64) * (dout[(r * streams + i) * cols + d] as f64);
                }
                assert!(
                    (got_dtotal[r * cols + d] as f64 - acc).abs() <= 1e-5,
                    "memblend mixed f32 dtotal precision mismatch ({r},{d}): got {} vs {acc}",
                    got_dtotal[r * cols + d]
                );
            }
        }

        // 5. `gather_sum` with BF16 source rows and wider F32 initial + F32 output preserves full
        //    F32 precision on `initial` and rounds once into F32 (no BF16 double-rounding).
        let gs_src = vec![bf16_to_f32(f32_to_bf16(0.5)); 4 * 8];
        let gs_tbl: Vec<i32> = vec![0, 2, 1, 3];
        let gs_init: Vec<f32> = (0..2 * 8)
            .map(|i| 1.0001221 + (i as f32) * 0.000137)
            .collect();
        let gs_k = emit_gather_row_ptx(GatherRowSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            out_dtype: ReductionIoDType::F32,
            kind: GatherRowKind::GatherSum,
            routes: 2,
            has_weights: false,
            has_initial: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: 8,
        })
        .unwrap();
        let gs_tbl_bytes: Vec<u8> = gs_tbl.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gs_res = run_ptx_grid(
            &gs_k.ptx_text,
            [2, 1],
            gs_k.threads_per_block,
            gs_k.smem_bytes,
            &[
                ("p_rows", ParamVal::Buf(0)),
                ("p_table", ParamVal::Buf(1)),
                ("p_init", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_src_rows", ParamVal::U32(4)),
                ("p_tokens", ParamVal::U32(2)),
                ("p_cols", ParamVal::U32(8)),
            ],
            vec![
                bf16_bytes(&gs_src),
                gs_tbl_bytes,
                f32_bytes(&gs_init),
                vec![0u8; 2 * 8 * 4],
            ],
        );
        let got_gs = read_f32s(&gs_res.buffers[3]);
        for i in 0..2 * 8 {
            let exp = gs_init[i] + 1.0;
            assert!(
                (got_gs[i] - exp).abs() <= 1e-6,
                "gather_sum wider f32 initial/out mismatch [{i}]: got {} vs {exp}",
                got_gs[i]
            );
        }

        // (6) GatedRead Fwd (contiguous) + Bwd (interleaved run_cols=4 with other) against f64 truth.
        let (gr_rows, gr_ways, gr_w, gr_run) = (2usize, 4usize, 12usize, 4usize);
        let gr_units = gr_w / gr_run;
        let gr_up: Vec<f32> = (0..gr_rows * gr_ways * gr_w)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 7) % 29) as f32 - 14.0) * 0.25)))
            .collect();
        let gr_st: Vec<f32> = (0..gr_rows * gr_ways * gr_w)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 19 + 5) % 23) as f32 - 11.0) * 0.125)))
            .collect();
        let gr_dr: Vec<f32> = (0..gr_rows * gr_w)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 3) % 17) as f32 - 8.0) * 0.2)))
            .collect();
        let gr_oth: Vec<f32> = (0..gr_rows * gr_ways * gr_w)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 1) % 19) as f32 - 9.0) * 0.1)))
            .collect();
        let gr_fwd = emit_gated_read_ptx(GatedReadSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            ways: gr_ways as u32,
            run_cols: 0,
            backward: false,
            has_other: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: gr_w as u32,
        })
        .unwrap();
        let gr_fwd_res = run_ptx_grid(
            &gr_fwd.ptx_text,
            [gr_rows as u32, 1],
            gr_fwd.threads_per_block,
            gr_fwd.smem_bytes,
            &[
                ("p_up", ParamVal::Buf(0)),
                ("p_streams", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_rows", ParamVal::U32(gr_rows as u32)),
                ("p_width", ParamVal::U32(gr_w as u32)),
            ],
            vec![bf16_bytes(&gr_up), bf16_bytes(&gr_st), vec![0u8; gr_rows * gr_w * 2]],
        );
        let got_gr_out = read_bf16s(&gr_fwd_res.buffers[2]);
        for r in 0..gr_rows {
            for c in 0..gr_w {
                let mut acc = 0.0f64;
                for w in 0..gr_ways {
                    let idx = (r * gr_ways + w) * gr_w + c;
                    let sig = 1.0f64 / (1.0f64 + (-(gr_up[idx] as f64)).exp());
                    let g = bf16_to_f32(f32_to_bf16(sig as f32)) as f64;
                    let p = bf16_to_f32(f32_to_bf16((g * gr_st[idx] as f64) as f32)) as f64;
                    acc += p;
                }
                let exp = bf16_to_f32(f32_to_bf16((acc / gr_ways as f64) as f32));
                assert!(
                    (got_gr_out[r * gr_w + c] - exp).abs() <= 2e-2,
                    "gated_read fwd [{r},{c}]: got {} vs {exp}",
                    got_gr_out[r * gr_w + c]
                );
            }
        }
        // Interleave up into [rows, units, ways, run_cols] and test read_reverse with other.
        let mut gr_up_int = vec![0.0f32; gr_rows * gr_ways * gr_w];
        for r in 0..gr_rows {
            for u in 0..gr_units {
                for w in 0..gr_ways {
                    for l in 0..gr_run {
                        let c = u * gr_run + l;
                        let src = (r * gr_ways + w) * gr_w + c;
                        let dst = r * gr_ways * gr_w + (u * gr_ways + w) * gr_run + l;
                        gr_up_int[dst] = gr_up[src];
                    }
                }
            }
        }
        let gr_bwd = emit_gated_read_ptx(GatedReadSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            ways: gr_ways as u32,
            run_cols: gr_run as u32,
            backward: true,
            has_other: true,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: gr_w as u32,
        })
        .unwrap();
        let gr_bwd_res = run_ptx_grid(
            &gr_bwd.ptx_text,
            [gr_rows as u32, 1],
            gr_bwd.threads_per_block,
            gr_bwd.smem_bytes,
            &[
                ("p_up", ParamVal::Buf(0)),
                ("p_streams", ParamVal::Buf(1)),
                ("p_dread", ParamVal::Buf(2)),
                ("p_other", ParamVal::Buf(3)),
                ("p_dup", ParamVal::Buf(4)),
                ("p_dstreams", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(gr_rows as u32)),
                ("p_width", ParamVal::U32(gr_w as u32)),
            ],
            vec![
                bf16_bytes(&gr_up_int),
                bf16_bytes(&gr_st),
                bf16_bytes(&gr_dr),
                bf16_bytes(&gr_oth),
                vec![0u8; gr_rows * gr_ways * gr_w * 2],
                vec![0u8; gr_rows * gr_ways * gr_w * 2],
            ],
        );
        let got_dup = read_bf16s(&gr_bwd_res.buffers[4]);
        let got_dst = read_bf16s(&gr_bwd_res.buffers[5]);
        for r in 0..gr_rows {
            for u in 0..gr_units {
                for w in 0..gr_ways {
                    for l in 0..gr_run {
                        let c = u * gr_run + l;
                        let st_idx = (r * gr_ways + w) * gr_w + c;
                        let up_idx = r * gr_ways * gr_w + (u * gr_ways + w) * gr_run + l;
                        let sig = 1.0f64 / (1.0f64 + (-(gr_up[st_idx] as f64)).exp());
                        let slope = sig * (1.0f64 - sig);
                        let scaled = (gr_dr[r * gr_w + c] as f64) / (gr_ways as f64);
                        let exp_du = bf16_to_f32(f32_to_bf16((scaled * gr_st[st_idx] as f64 * slope) as f32));
                        let exp_ds = bf16_to_f32(f32_to_bf16((scaled * sig + gr_oth[st_idx] as f64) as f32));
                        assert!(
                            (got_dup[up_idx] - exp_du).abs() <= 2e-2,
                            "gated_read bwd dup [{r},{w},{c}]: got {} vs {exp_du}",
                            got_dup[up_idx]
                        );
                        assert!(
                            (got_dst[st_idx] - exp_ds).abs() <= 2e-2,
                            "gated_read bwd dstreams [{r},{w},{c}]: got {} vs {exp_ds}",
                            got_dst[st_idx]
                        );
                    }
                }
            }
        }

        // (7) RowNorm Fwd & Bwd with BF16 activations and FP32 master weight (`weight_f32=true`,
        // `weight_offset=true`, cols=13 exercising both vectorized 8-elem v4 + scalar tail).
        let (wf_rows, wf_cols) = (2usize, 13usize);
        let wf_x: Vec<f32> = (0..wf_rows * wf_cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 2) % 19) as f32 - 9.0) * 0.2)))
            .collect();
        let wf_w: Vec<f32> = (0..wf_cols).map(|c| 0.05 * (c as f32) - 0.3).collect();
        let wf_dy: Vec<f32> = (0..wf_rows * wf_cols)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 1) % 13) as f32 - 6.0) * 0.15)))
            .collect();
        let wf_spec = RowNormSpec {
            target_sm: TargetSm::Sm103a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_f32: true,
            weight_offset: true,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: false,
            threads_per_block: 32,
            row_width_hint: wf_cols as u32,
        };
        let wf_fwd = emit_row_norm_fwd_ptx(wf_spec).unwrap();
        assert!(wf_fwd.module.kernels[0].name.contains("_wf32_"));
        let wf_fwd_res = run_ptx_grid(
            &wf_fwd.ptx_text,
            [wf_rows as u32, 1],
            wf_fwd.threads_per_block,
            wf_fwd.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_y", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(wf_rows as u32)),
                ("p_cols", ParamVal::U32(wf_cols as u32)),
                ("p_eps", ParamVal::F32(1e-6)),
            ],
            vec![
                bf16_bytes(&wf_x),
                vec![0u8; wf_rows * wf_cols * 2],
                vec![0u8; wf_rows * 4],
                f32_bytes(&wf_w),
            ],
        );
        let got_wf_y = read_bf16s(&wf_fwd_res.buffers[1]);
        let got_wf_msq = read_f32s(&wf_fwd_res.buffers[2]);
        for r in 0..wf_rows {
            let msq = wf_x[r * wf_cols..(r + 1) * wf_cols]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / (wf_cols as f64)
                + 1e-6;
            let inv = 1.0 / msq.sqrt();
            for c in 0..wf_cols {
                let exp = bf16_to_f32(f32_to_bf16((wf_x[r * wf_cols + c] as f64 * inv * (wf_w[c] as f64 + 1.0)) as f32));
                assert!(
                    (got_wf_y[r * wf_cols + c] - exp).abs() <= 2e-2,
                    "weight_f32 rmsnorm fwd [{r},{c}]: got {} vs {exp}",
                    got_wf_y[r * wf_cols + c]
                );
            }
        }
        let wf_bwd = emit_row_norm_bwd_ptx(wf_spec).unwrap();
        let wf_bwd_res = run_ptx_grid(
            &wf_bwd.ptx_text,
            [1, 1],
            wf_bwd.threads_per_block,
            wf_bwd.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_dy", ParamVal::Buf(1)),
                ("p_stat0", ParamVal::Buf(2)),
                ("p_w", ParamVal::Buf(3)),
                ("p_dx", ParamVal::Buf(4)),
                ("p_dw", ParamVal::Buf(5)),
                ("p_rows", ParamVal::U32(wf_rows as u32)),
                ("p_cols", ParamVal::U32(wf_cols as u32)),
            ],
            vec![
                bf16_bytes(&wf_x),
                bf16_bytes(&wf_dy),
                f32_bytes(&got_wf_msq),
                f32_bytes(&wf_w),
                vec![0u8; wf_rows * wf_cols * 2],
                vec![0u8; wf_cols * 4],
            ],
        );
        let got_wf_dx = read_bf16s(&wf_bwd_res.buffers[4]);
        let got_wf_dw = read_f32s(&wf_bwd_res.buffers[5]);
        let mut exp_dw = vec![0.0f64; wf_cols];
        for r in 0..wf_rows {
            let inv = 1.0 / (got_wf_msq[r] as f64).sqrt();
            let mut dot = 0.0f64;
            for c in 0..wf_cols {
                let x = wf_x[r * wf_cols + c] as f64;
                let dy = wf_dy[r * wf_cols + c] as f64;
                let w = wf_w[c] as f64 + 1.0;
                dot += dy * w * x;
                exp_dw[c] += dy * x * inv;
            }
            let mean_dot = dot / (wf_cols as f64);
            for c in 0..wf_cols {
                let x = wf_x[r * wf_cols + c] as f64;
                let dy = wf_dy[r * wf_cols + c] as f64;
                let w = wf_w[c] as f64 + 1.0;
                let exp_dx = bf16_to_f32(f32_to_bf16(((dy * w - x * mean_dot * inv * inv) * inv) as f32));
                assert!(
                    (got_wf_dx[r * wf_cols + c] - exp_dx).abs() <= 2e-2,
                    "weight_f32 rmsnorm bwd dx [{r},{c}]: got {} vs {exp_dx}",
                    got_wf_dx[r * wf_cols + c]
                );
            }
        }
        for c in 0..wf_cols {
            assert!(
                (got_wf_dw[c] - exp_dw[c] as f32).abs() <= 1e-3,
                "weight_f32 rmsnorm bwd dw [{c}]: got {} vs {}",
                got_wf_dw[c],
                exp_dw[c]
            );
        }
    }
}
