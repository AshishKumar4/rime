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

pub mod norm;
pub mod plan;
pub mod pointwise;
pub mod primitives;
#[cfg(test)]
mod ptx_eval;
pub mod quantize;

pub use norm::{
    emit_row_norm_bwd_ptx, emit_row_norm_bwd_ptx_with_facts, emit_row_norm_fwd_ptx,
    emit_row_norm_fwd_ptx_with_facts,
};
pub use plan::{
    BlockQuantFormat, BlockQuantizeSpec, GateActivation, GateForm, GatherRowKind, GatherRowSpec,
    MAX_FUSED_STREAMS, MAX_SINKHORN_DIM, MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind,
    MixedSourcesSpec, ROW_CONTROL_REGISTERS, ROW_UNGATED_TWO_WARP_MAX_COLS, ResidualMode,
    RouterSpec, RowCacheTier, RowHardwareFacts, RowLaunchPlan, RowNormEpilogue, RowNormKind,
    RowNormSpec, RowSpecError, SINKHORN_WORKING_MATRICES, SinkhornPlan, SinkhornSpec,
    StreamMixKind, SwigluLayout, SwigluSpec, derive_persistent_ctas, derive_row_launch_plan,
    derive_row_warps, derive_sinkhorn_plan, validate_block_quant_spec, validate_gather_row_spec,
    validate_mhc_collapsed_spec, validate_mhc_stream_mix_spec, validate_mixed_sources_spec,
    validate_router_spec, validate_row_norm_spec, validate_sinkhorn_spec, validate_swiglu_spec,
};
pub use pointwise::{
    emit_mhc_collapsed_norm_ptx, emit_mhc_collapsed_norm_ptx_with_facts, emit_mhc_stream_mix_ptx,
    emit_mhc_stream_mix_ptx_with_facts, emit_mixed_sources_ptx, emit_mixed_sources_ptx_with_facts,
    emit_sinkhorn_ptx, emit_sinkhorn_ptx_with_facts, emit_swiglu_ptx, emit_swiglu_ptx_with_facts,
};
pub use quantize::{
    emit_block_quantize_ptx, emit_block_quantize_ptx_with_facts, emit_gather_row_ptx,
    emit_gather_row_ptx_with_facts, emit_router_ptx, emit_router_ptx_with_facts,
};

#[cfg(test)]
mod tests {
    use rime_facts::TargetSm;

    use super::*;
    use crate::codegen::abi::{
        decode_formal_abi, encode_formal_abi, validate_stage4_launch_against_abi,
    };
    use crate::codegen::ir::audit_kernel_ir;
    use crate::codegen::reduction::ReductionIoDType;
    use crate::codegen::rows::ptx_eval::{
        ParamVal, bf16_to_f32, f32_to_bf16, run_ptx_grid,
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
            dims: [d0, d1, 1, 1],
        }
    }

    fn buf1(dtype: BufferDType, d0: u64) -> BufferContract {
        BufferContract {
            dtype,
            rank: 1,
            dims: [d0, 1, 1, 1],
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn read_f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn read_bf16s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()
    }

    fn s32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn read_u32s(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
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
        let h100 = RowHardwareFacts::for_sm(TargetSm::Sm90a).unwrap();
        let b200 = RowHardwareFacts::for_sm(TargetSm::Sm100a).unwrap();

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
            for backward in [false, true] {
                let g = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
                    target_sm: TargetSm::Sm100a,
                    io_dtype: ReductionIoDType::Bf16,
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
                fused_gated_swiglu: false,
                keep_activation: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 128,
            })
            .unwrap_err(),
            RowSpecError::Fp4UnsupportedOnTarget
        );
    }
}
