//! Real offline `ptxas` + ELF64 `.nv.info` zero-spill certification across ALL Stage 4 PTX
//! codegen families (`reduction`, `gemm`, `attention` fwd & bwd, `recurrence`) and ALL supported
//! NVIDIA GPU architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`).
//!
//! Resolves `ptxas` strictly from `DEW_PTXAS` or `PATH` (zero hardcoded fleet paths). When
//! `DEW_REQUIRE_PTXAS=1` is set (standard on remote CPU fleet runs), missing `ptxas` fails loudly.

use std::path::{Path, PathBuf};

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest,
    AttentionScheduleKind, FlashDecodeSpec, QsaAttentionSpec, emit_attention_ptx,
    emit_flash_decode_merge_ptx, emit_flash_decode_split_kv_ptx, emit_qsa_attention_bwd_ptx,
    emit_qsa_attention_fwd_ptx,
};
use rime_ptx::codegen::gemm::{
    GemmCodegenSpec, GemmEpilogue, GemmEpilogueScales, GemmGateActivation, GemmGatherMode,
    GemmHookKernelSpec, GemmHookOp, GemmKernelKind, GemmOutputDType, GemmPlanRequest,
    GemmScaleMode, GroupedGemmSpec, LinearCeSpec, SplitKGemvSpec, Stage4GemmSpec,
    emit_gemm_hook_epilogue_ptx, emit_gemm_hook_epilogue_vjp_ptx, emit_gemm_ptx,
    emit_grouped_gmm_ptx, emit_grouped_tgmm_ptx, emit_linear_ce_fwd_ptx, emit_linear_ce_merge_ptx,
    emit_splitk_gemv_merge_ptx, emit_splitk_gemv_ptx, emit_stage4_gemm_ptx,
};
use rime_ptx::codegen::ir::{MmaDType, SwizzleMode};
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, DepthwiseConv1dSpec, RecurrenceCodegenSpec,
    RecurrenceKernelKind, RecurrencePlanRequest, RecurrenceStage, RecurrenceStepSpec,
    emit_depthwise_conv1d_bwd_ptx, emit_depthwise_conv1d_fwd_ptx, emit_recurrence_bwd_ptx,
    emit_recurrence_chunk_bwd_dq_dh_ptx, emit_recurrence_chunk_bwd_wy_key_ptx, emit_recurrence_ptx,
    emit_recurrence_step_pool_ptx, emit_recurrence_step_ptx,
};
use rime_ptx::codegen::reduction::{
    ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
};
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeSpec, ChunkedPrefixScanSpec, GateActivation, GateForm,
    GatherRowKind, GatherRowSpec, MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind,
    MixedSourcesSpec, PrefixScanOp, ResidualMode, RouterSpec, RowChainOp, RowChainReduce,
    RowChainSpec, RowNormEpilogue, RowNormKind, RowNormSpec, SinkhornSpec, StreamMixKind,
    SwigluLayout, SwigluSpec, TopKMaskSpec, emit_block_quantize_ptx,
    emit_chunked_prefix_scan_ptx, emit_gather_row_ptx, emit_mhc_collapsed_norm_ptx,
    emit_mhc_stream_mix_ptx, emit_mixed_sources_ptx, emit_router_ptx, emit_row_chain_ptx,
    emit_row_norm_bwd_ptx, emit_row_norm_fwd_ptx, emit_sinkhorn_ptx, emit_swiglu_ptx,
    emit_top_k_mask_ptx,
};
use rime_ptx::ptxas::{
    assemble_ptx, fingerprint_ptxas, ptxas_scratch_dir, ptxas_supports_target,
    require_blackwell_ptxas_if_enforced, resolve_ptxas_from_env,
};

fn resolve_ptxas() -> Option<PathBuf> {
    resolve_ptxas_from_env().expect("resolve ptxas from env")
}

fn require_blackwell_targets_if_enforced(version: (u32, u32, u32)) {
    require_blackwell_ptxas_if_enforced(version).expect("blackwell ptxas version check");
}

fn scratch_root() -> PathBuf {
    ptxas_scratch_dir(Path::new(env!("CARGO_TARGET_TMPDIR"))).expect("create ptxas scratch dir")
}

fn check_clean_cubin(
    label: &str,
    ptx: &str,
    sm: TargetSm,
    expected_symbol: &str,
    ptxas: &Path,
    scratch: &Path,
    failures: &mut Vec<String>,
) {
    let assembled = match assemble_ptx(ptx, sm, ptxas, scratch, &[]) {
        Ok(a) => a,
        Err(err) => {
            let short = err.to_string();
            let first_lines: String = short.lines().take(6).collect::<Vec<_>>().join("\n  ");
            eprintln!("[PTXAS FAIL] {label} ({sm}): {first_lines}");
            failures.push(format!("{label} ({sm}): {first_lines}"));
            return;
        }
    };
    if !assembled.info.is_executable() {
        failures.push(format!(
            "{label} ({sm}): CUBIN is not ET_EXEC (e_type={})",
            assembled.info.elf_type
        ));
        return;
    }
    let Some(entry) = assembled
        .info
        .kernels
        .iter()
        .find(|k| k.name == expected_symbol)
    else {
        failures.push(format!(
            "{label} ({sm}): missing kernel entry `{expected_symbol}` in CUBIN ({:?})",
            assembled.info.kernels
        ));
        return;
    };
    if !entry.is_kernel_entry || !entry.has_text {
        failures.push(format!(
            "{label} ({sm}): symbol `{expected_symbol}` is not an executable kernel entry"
        ));
        return;
    }
    if !entry.has_regcount || entry.registers == 0 {
        failures.push(format!("{label} ({sm}): missing EIATTR_REGCOUNT ({entry:?})"));
        return;
    }
    if entry.frame_bytes != 0 || entry.min_stack_bytes != 0 {
        let msg = format!(
            "{label} ({sm}): register spill frame_bytes={} min_stack_bytes={} (regs={}) notes={:?}",
            entry.frame_bytes, entry.min_stack_bytes, entry.registers, assembled.notes
        );
        eprintln!("[PTXAS SPILL] {msg}");
        failures.push(msg);
        return;
    }
    let bad_notes: Vec<_> = assembled
        .notes
        .iter()
        .filter(|n| n.code == "C7507")
        .collect();
    if !bad_notes.is_empty() {
        failures.push(format!(
            "{label} ({sm}): ptxas emitted C7507 IGNORED_RAISE: {bad_notes:?}"
        ));
        return;
    }
    eprintln!(
        "[PTXAS OK] {:<36} sm={:<7} sym={:<34} regs={:>3} frame={}B smem_static={}B notes={}",
        label,
        sm,
        entry.name,
        entry.registers,
        entry.frame_bytes,
        entry.static_smem_bytes,
        assembled.notes.len()
    );
}

#[test]
fn ptxas_certifies_reduction_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm86,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let pdl = matches!(
            sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        );
        let specs = [
            (
                "rmsnorm_bf16_fast",
                ReductionSpec {
                    target_sm: sm,
                    kind: ReductionKind::RmsNorm,
                    io_dtype: ReductionIoDType::Bf16,
                    epilogue: ReductionEpilogue::Plain,
                    has_weight: true,
                    has_bias: false,
                    has_residual: true,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: 256,
                    row_width_hint: 4096,
                },
            ),
            (
                "rmsnorm_bf16_silu_gate",
                ReductionSpec {
                    target_sm: sm,
                    kind: ReductionKind::RmsNorm,
                    io_dtype: ReductionIoDType::Bf16,
                    epilogue: ReductionEpilogue::SiluGate,
                    has_weight: true,
                    has_bias: false,
                    has_residual: false,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: 256,
                    row_width_hint: 4096,
                },
            ),
            (
                "layernorm_f32_accurate",
                ReductionSpec {
                    target_sm: sm,
                    kind: ReductionKind::LayerNorm,
                    io_dtype: ReductionIoDType::F32,
                    epilogue: ReductionEpilogue::Plain,
                    has_weight: true,
                    has_bias: true,
                    has_residual: true,
                    accurate: true,
                    uses_pdl: false,
                    threads_per_block: 256,
                    row_width_hint: 4096,
                },
            ),
            (
                "softmax_bf16_fast",
                ReductionSpec {
                    target_sm: sm,
                    kind: ReductionKind::RowSoftmax,
                    io_dtype: ReductionIoDType::Bf16,
                    epilogue: ReductionEpilogue::Plain,
                    has_weight: false,
                    has_bias: false,
                    has_residual: false,
                    accurate: false,
                    uses_pdl: pdl,
                    threads_per_block: 128,
                    row_width_hint: 1024,
                },
            ),
        ];
        for (tag, spec) in specs {
            let generated = emit_reduction_kernel(spec).expect("emit reduction");
            let sym = &generated.module.kernels[0].name;
            check_clean_cubin(tag, &generated.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }
        if matches!(
            sm,
            TargetSm::Sm89
                | TargetSm::Sm90a
                | TargetSm::Sm100a
                | TargetSm::Sm103a
                | TargetSm::Sm120a
        ) {
            let fp8 = emit_reduction_kernel(ReductionSpec {
                target_sm: sm,
                kind: ReductionKind::RmsNorm,
                io_dtype: ReductionIoDType::Bf16,
                epilogue: ReductionEpilogue::RowQuantizeFp8E4M3,
                has_weight: true,
                has_bias: false,
                has_residual: false,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 256,
                row_width_hint: 4096,
            })
            .expect("emit fp8 rmsnorm");
            let sym = &fp8.module.kernels[0].name;
            check_clean_cubin(
                "rmsnorm_bf16_fp8_quant",
                &fp8.ptx_text,
                sm,
                sym,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }
    }
    assert!(failures.is_empty(), "reduction ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_certifies_gemm_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    let cases = [
        (
            "gemm_bf16_sm80",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_sm80".into(),
                target_sm: TargetSm::Sm80,
                dtype: MmaDType::Bf16,
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            },
        ),
        (
            "gemm_bf16_sm89",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_sm89".into(),
                target_sm: TargetSm::Sm89,
                dtype: MmaDType::Bf16,
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            },
        ),
        (
            "gemm_bf16_sm90a",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_sm90a".into(),
                target_sm: TargetSm::Sm90a,
                dtype: MmaDType::Bf16,
                tile_m: 128,
                tile_n: 128,
                tile_k: 64,
                stages: 3,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: true,
                swizzle: SwizzleMode::B128,
            },
        ),
        (
            "gemm_fp8_sm90a",
            GemmCodegenSpec {
                symbol: "rime_gemm_fp8_sm90a".into(),
                target_sm: TargetSm::Sm90a,
                dtype: MmaDType::F8E4M3,
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                stages: 3,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle: SwizzleMode::B128,
            },
        ),
        (
            "gemm_bf16_1cta_sm100a",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_1cta_sm100a".into(),
                target_sm: TargetSm::Sm100a,
                dtype: MmaDType::Bf16,
                tile_m: 128,
                tile_n: 128,
                tile_k: 64,
                stages: 3,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: true,
                swizzle: SwizzleMode::B128,
            },
        ),
        (
            "gemm_bf16_2cta_sm100a",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_2cta_sm100a".into(),
                target_sm: TargetSm::Sm100a,
                dtype: MmaDType::Bf16,
                tile_m: 256,
                tile_n: 128,
                tile_k: 64,
                stages: 3,
                cluster_ctas: 2,
                allow_nonportable_cluster: false,
                uses_cta_group_2: true,
                uses_pdl: true,
                swizzle: SwizzleMode::B128,
            },
        ),
        (
            "gemm_nvfp4_sm100a",
            GemmCodegenSpec {
                symbol: "rime_gemm_nvfp4_sm100a".into(),
                target_sm: TargetSm::Sm100a,
                dtype: MmaDType::NvFp4,
                tile_m: 128,
                tile_n: 128,
                tile_k: 64,
                stages: 3,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: true,
                swizzle: SwizzleMode::B32,
            },
        ),
        (
            "gemm_bf16_2cta_sm103a",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_2cta_sm103a".into(),
                target_sm: TargetSm::Sm103a,
                dtype: MmaDType::Bf16,
                tile_m: 256,
                tile_n: 128,
                tile_k: 64,
                stages: 3,
                cluster_ctas: 2,
                allow_nonportable_cluster: false,
                uses_cta_group_2: true,
                uses_pdl: true,
                swizzle: SwizzleMode::B128,
            },
        ),
        (
            "gemm_mxfp4_sm103a",
            GemmCodegenSpec {
                symbol: "rime_gemm_mxfp4_sm103a".into(),
                target_sm: TargetSm::Sm103a,
                dtype: MmaDType::MxFp4,
                tile_m: 128,
                tile_n: 128,
                tile_k: 64,
                stages: 3,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: true,
                swizzle: SwizzleMode::B32,
            },
        ),
        (
            "gemm_bf16_sm120a",
            GemmCodegenSpec {
                symbol: "rime_gemm_bf16_sm120a".into(),
                target_sm: TargetSm::Sm120a,
                dtype: MmaDType::Bf16,
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                swizzle: SwizzleMode::None,
            },
        ),
    ];

    for (label, spec) in cases {
        if !ptxas_supports_target(fp.version, spec.target_sm) {
            continue;
        }
        let generated = emit_gemm_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(
            label,
            &generated.ptx_text,
            spec.target_sm,
            &spec.symbol,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }
    assert!(failures.is_empty(), "gemm ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_certifies_attention_fwd_and_bwd_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    let fwd_cases = [
        ("attn_fwd_sm80", TargetSm::Sm80, 64, 64, 64, 2, 1, false, SwizzleMode::None),
        ("attn_fwd_sm90a", TargetSm::Sm90a, 64, 64, 128, 2, 1, false, SwizzleMode::B128),
        ("attn_fwd_1cta_sm100a", TargetSm::Sm100a, 128, 64, 128, 2, 1, false, SwizzleMode::B128),
        ("attn_fwd_2cta_sm100a", TargetSm::Sm100a, 256, 64, 128, 2, 2, true, SwizzleMode::B128),
        ("attn_fwd_1cta_sm103a", TargetSm::Sm103a, 128, 64, 128, 2, 1, false, SwizzleMode::B128),
        ("attn_fwd_sm120a", TargetSm::Sm120a, 64, 64, 64, 2, 1, false, SwizzleMode::B128),
    ];
    for (label, sm, bq, bkv, hd, stages, cluster, g2, swz) in fwd_cases {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: bq,
            block_kv: bkv,
            head_dim: hd,
            stages,
            cluster_ctas: cluster,
            allow_nonportable_cluster: false,
            uses_cta_group_2: g2,
            uses_pdl: matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a),
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 4,
            swizzle: swz,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(
            label,
            &generated.ptx_text,
            sm,
            &spec.symbol,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }

    if ptxas_supports_target(fp.version, TargetSm::Sm100a) {
        let fp8_bkv16 = AttentionCodegenSpec {
            symbol: "rime_attn_fwd_fp8_bkv16_sm100a".into(),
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
            uses_pdl: true,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
        };
        let generated = emit_attention_ptx(&fp8_bkv16)
            .unwrap_or_else(|e| panic!("emit attn_fwd_fp8_bkv16_sm100a: {e}"));
        check_clean_cubin(
            "attn_fwd_fp8_bkv16_sm100a",
            &generated.ptx_text,
            TargetSm::Sm100a,
            &fp8_bkv16.symbol,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }

    let bwd_cases = [
        ("attn_bwd_sm80", TargetSm::Sm80, 64, 64, 64, SwizzleMode::None),
        ("attn_bwd_sm90a", TargetSm::Sm90a, 64, 64, 64, SwizzleMode::B128),
        ("attn_bwd_sm100a", TargetSm::Sm100a, 128, 64, 128, SwizzleMode::B128),
        ("attn_bwd_sm103a", TargetSm::Sm103a, 128, 64, 128, SwizzleMode::B128),
        ("attn_bwd_sm120a", TargetSm::Sm120a, 64, 64, 64, SwizzleMode::B128),
    ];
    for (label, sm, bq, bkv, hd, swz) in bwd_cases {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_{label}"),
            target_sm: sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: bq,
            block_kv: bkv,
            head_dim: hd,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: 4,
            swizzle: swz,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
        check_clean_cubin(
            label,
            &generated.ptx_text,
            sm,
            &spec.symbol,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }
    assert!(failures.is_empty(), "attention ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_certifies_recurrence_all_stages_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let swz = if matches!(sm, TargetSm::Sm80) {
            SwizzleMode::None
        } else {
            SwizzleMode::B128
        };
        for (stage_tag, stage, decay, dt) in [
            ("intra_pkd_bf16", RecurrenceStage::IntraChunkSolve, DecayKind::PerKeyDim, MmaDType::Bf16),
            ("intra_pkd_f16", RecurrenceStage::IntraChunkSolve, DecayKind::PerKeyDim, MmaDType::F16),
            ("intra_ph_bf16", RecurrenceStage::IntraChunkSolve, DecayKind::PerHead, MmaDType::Bf16),
            ("inter", RecurrenceStage::InterChunkState, DecayKind::PerHead, MmaDType::Bf16),
            ("out", RecurrenceStage::ChunkOutput, DecayKind::PerHead, MmaDType::Bf16),
            ("out_pkd", RecurrenceStage::ChunkOutput, DecayKind::PerKeyDim, MmaDType::Bf16),
        ] {
            let label = format!("rec_{stage_tag}_{}", sm.ptx_arch_name().unwrap());
            let spec = RecurrenceCodegenSpec {
                symbol: format!("rime_{label}"),
                target_sm: sm,
                stage,
                decay,
                delta_rule: true,
                dtype: dt,
                chunk_size: 64,
                key_dim: 64,
                value_block: 64,
                stages: 2,
                uses_pdl: matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a),
                swizzle: swz,
            };
            let generated = emit_recurrence_ptx(&spec).unwrap_or_else(|e| panic!("emit {label}: {e}"));
            check_clean_cubin(
                &label,
                &generated.ptx_text,
                sm,
                &spec.symbol,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }
    }
    assert!(failures.is_empty(), "recurrence ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_certifies_rows_family_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let pdl = matches!(
            sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        );
        // 1. Unified RowNorm Fwd + Bwd (stream RMSNorm @ non-pow2 2560, gated RMSNorm, LayerNorm+injected).
        let stream_rms = RowNormSpec {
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
        for (tag, g) in [
            ("rows_stream_rmsnorm_fwd_2560", emit_row_norm_fwd_ptx(stream_rms).unwrap()),
            ("rows_stream_rmsnorm_bwd_2560", emit_row_norm_bwd_ptx(stream_rms).unwrap()),
        ] {
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        let gated_rms = RowNormSpec {
            gate_form: GateForm::GateAfterRounded,
            residual: ResidualMode::None,
            has_stream_cotangent: false,
            row_width_hint: 128,
            ..stream_rms
        };
        for (tag, g) in [
            ("rows_gated_rmsnorm_fwd", emit_row_norm_fwd_ptx(gated_rms).unwrap()),
            ("rows_gated_rmsnorm_bwd", emit_row_norm_bwd_ptx(gated_rms).unwrap()),
        ] {
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        let ln_inj = RowNormSpec {
            kind: RowNormKind::LayerNorm,
            io_dtype: ReductionIoDType::F32,
            residual: ResidualMode::Injected,
            has_bias: true,
            weight_period: 4,
            inject_group_size: 4,
            accurate: true,
            row_width_hint: 3072,
            ..stream_rms
        };
        for (tag, g) in [
            ("rows_layernorm_inj_fwd_3072", emit_row_norm_fwd_ptx(ln_inj).unwrap()),
            ("rows_layernorm_inj_bwd_3072", emit_row_norm_bwd_ptx(ln_inj).unwrap()),
        ] {
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        // 2. SwiGLU packed Fwd + Bwd (fast & accurate).
        for (tag, backward, accurate) in [
            ("rows_swiglu_packed_fwd", false, false),
            ("rows_swiglu_packed_bwd_acc", true, true),
        ] {
            let g = emit_swiglu_ptx(SwigluSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                layout: SwigluLayout::Packed,
                backward,
                accurate,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 5120,
            })
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        // 3. LoopRes+/mHC collapsed RMSNorm + StreamMix + Sinkhorn + MixedSources.
        for (tag, backward) in [
            ("rows_mhc_collapsed_fwd", false),
            ("rows_mhc_collapsed_bwd", true),
        ] {
            let g = emit_mhc_collapsed_norm_ptx(MhcCollapsedNormSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                streams: 4,
                has_weight: true,
                weight_offset: false,
                after_cast: false,
                backward,
                has_read_cotangent: backward,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 2560,
            })
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        for (tag, backward) in [
            ("rows_memblend_fwd", false),
            ("rows_memblend_bwd", true),
        ] {
            let g = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                kind: StreamMixKind::MemoryBlend,
                streams: 4,
                backward,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 2560,
            })
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        for (tag, dim, backward) in [
            ("rows_sinkhorn_h4_i20_fwd", 4u32, false),
            ("rows_sinkhorn_h4_i20_bwd", 4u32, true),
            ("rows_sinkhorn_h8_i20_bwd", 8u32, true),
        ] {
            let g = emit_sinkhorn_ptx(SinkhornSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                dim,
                iters: 20,
                backward,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 0,
            })
            .unwrap();
            let sym = &g.module.kernels[0].name;
            check_clean_cubin(tag, &g.ptx_text, sm, sym, &ptxas, &scratch, &mut failures);
        }

        // Single-warp accurate LayerNorm + FP8 row norm + GateFirst BF16 (SMEM ordering & FP32 staging).
        let ln_1w = emit_row_norm_fwd_ptx(RowNormSpec {
            target_sm: sm,
            kind: RowNormKind::LayerNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::None,
            gate_activation: GateActivation::Sigmoid,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: true,
            weight_offset: false,
            after_cast: true,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: true,
            uses_pdl: pdl,
            threads_per_block: 32,
            row_width_hint: 128,
        })
        .unwrap();
        check_clean_cubin("rows_ln_1warp_acc", &ln_1w.ptx_text, sm, &ln_1w.module.kernels[0].name, &ptxas, &scratch, &mut failures);

        let gf_rms = emit_row_norm_fwd_ptx(RowNormSpec {
            target_sm: sm,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::None,
            gate_form: GateForm::GateFirst,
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
            uses_pdl: pdl,
            threads_per_block: 64,
            row_width_hint: 128,
        })
        .unwrap();
        check_clean_cubin("rows_rms_gate_first_fp32_stage", &gf_rms.ptx_text, sm, &gf_rms.module.kernels[0].name, &ptxas, &scratch, &mut failures);

        let ms = emit_mixed_sources_ptx(MixedSourcesSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            kind: MixedSourcesKind::Anchored,
            sources: 4,
            scaled: true,
            has_known: true,
            has_valid: true,
            shifted: true,
            accurate: false,
            uses_pdl: pdl,
            threads_per_block: 0,
            row_width_hint: 2560,
        })
        .unwrap();
        check_clean_cubin(
            "rows_mixed_sources_anchored",
            &ms.ptx_text,
            sm,
            &ms.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        // 4. Router + GatherSum + GatherDot.
        let rt = emit_router_ptx(RouterSpec {
            target_sm: sm,
            top_k: 8,
            renormalize: true,
            emit_counts: true,
            accurate: false,
            uses_pdl: pdl,
            threads_per_block: 128,
        })
        .unwrap();
        check_clean_cubin(
            "rows_router_top8",
            &rt.ptx_text,
            sm,
            &rt.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
        for (tag, kind, routes, hw, hi, tpb) in [
            ("rows_gather_sum_k8", GatherRowKind::GatherSum, 8u32, true, true, 128u32),
            ("rows_gather_dot_k8", GatherRowKind::GatherDot, 8u32, false, false, 128u32),
            ("rows_gather_sum_k64_1w", GatherRowKind::GatherSum, 64u32, true, false, 32u32),
        ] {
            let g = emit_gather_row_ptx(GatherRowSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: if matches!(kind, GatherRowKind::GatherDot) {
                    ReductionIoDType::F32
                } else {
                    ReductionIoDType::Bf16
                },
                kind,
                routes,
                has_weights: hw,
                has_initial: hi,
                uses_pdl: pdl,
                threads_per_block: tpb,
                row_width_hint: 2560,
            })
            .unwrap();
            check_clean_cubin(
                tag,
                &g.ptx_text,
                sm,
                &g.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        // 5. Block-scaled quantization: MXFP8 on sm_89+, NVFP4 on sm_100a/sm_103a/sm_120a.
        if !matches!(sm, TargetSm::Sm80) {
            let mx = emit_block_quantize_ptx(BlockQuantizeSpec {
                target_sm: sm,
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
                uses_pdl: pdl,
                threads_per_block: 128,
            })
            .unwrap();
            check_clean_cubin(
                "rows_mxfp8_gated_tiled",
                &mx.ptx_text,
                sm,
                &mx.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }
        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a) {
            let fp4 = emit_block_quantize_ptx(BlockQuantizeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                format: BlockQuantFormat::NvFp4,
                transpose: true,
                tiled_scales: true,
                dual_orientation: false,
                tiled_scales_col: false,
                batched: false,
                has_live: false,
                rounded_to: None,
                dynamic_tensor_scale: false,
                fused_gated_swiglu: false,
                keep_activation: false,
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 128,
            })
            .unwrap();
            check_clean_cubin(
                "rows_nvfp4_transposed_tiled",
                &fp4.ptx_text,
                sm,
                &fp4.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }
    }
    assert!(failures.is_empty(), "rows family ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_certifies_stage4_gemm_and_moe_grouped_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let pdl = matches!(
            sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        );
        let base_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::Bf16,
            epilogue: GemmEpilogue::BiasResidualAdd,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 512,
            n: 256,
            k: 256,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: pdl,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
        };
        let dense = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
        req: base_req,
        b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_dense_persist_bias_res",
            &dense.ptx_text,
            sm,
            &dense.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let swiglu = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            epilogue: GemmEpilogue::SwigluPacked,
            ..base_req
        },
        b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_swiglu_packed",
            &swiglu.ptx_text,
            sm,
            &swiglu.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            let clc = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                uses_clc: true,
                epilogue: GemmEpilogue::Gelu,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_clc_gelu",
                &clc.ptx_text,
                sm,
                &clc.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let nvfp4 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::NvFp4,
                scale_mode: GemmScaleMode::BlockScaledNvFp4,
                output_dtype: GemmOutputDType::NvFp4,
                epilogue: GemmEpilogue::Plain,
                tiled_scales: true,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_nvfp4_tiled",
                &nvfp4.ptx_text,
                sm,
                &nvfp4.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let step128 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::StepScales1x128,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_step128",
                &step128.ptx_text,
                sm,
                &step128.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let mxfp8_in = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_mxfp8_in",
                &mxfp8_in.ptx_text,
                sm,
                &mxfp8_in.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let mxfp8_m64 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                m: 64,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_mxfp8_m64",
                &mxfp8_m64.ptx_text,
                sm,
                &mxfp8_m64.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            for (label, dt, n_len, req_tn, k_len) in [
                ("gemm_s4_dc_nvfp4_k80_nontma", MmaDType::NvFp4, 64u32, 0u32, 80u32),
                ("gemm_s4_dc_nvfp4_k144_nontma", MmaDType::NvFp4, 64, 0, 144),
                ("gemm_s4_dc_nvfp4_n192_k80_nontma", MmaDType::NvFp4, 192, 192, 80),
                ("gemm_s4_dc_nvfp4_n256_k80_nontma", MmaDType::NvFp4, 256, 256, 80),
                ("gemm_s4_dc_mxfp4_n192_k80_nontma", MmaDType::MxFp4, 192, 192, 80),
            ] {
                let fp4_nt = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
                req: GemmPlanRequest {
                    dtype: dt,
                    scale_mode: GemmScaleMode::None,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    m: 128,
                    n: n_len,
                    k: k_len,
                    requested_tile_n: req_tn,
                    persistent: false,
                    ..base_req
                },
                b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
                .unwrap();
                check_clean_cubin(
                    label,
                    &fp4_nt.ptx_text,
                    sm,
                    &fp4_nt.module.kernels[0].name,
                    &ptxas,
                    &scratch,
                    &mut failures,
                );
            }

            let bs_nv_192 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::NvFp4,
                scale_mode: GemmScaleMode::BlockScaledNvFp4,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                m: 128,
                n: 192,
                k: 128,
                requested_tile_n: 192,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_nvfp4_block_scaled_n192",
                &bs_nv_192.ptx_text,
                sm,
                &bs_nv_192.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let bs_mx_192 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                m: 128,
                n: 192,
                k: 128,
                requested_tile_n: 192,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_mxfp8_block_scaled_n192",
                &bs_mx_192.ptx_text,
                sm,
                &bs_mx_192.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            for tn in [192u32, 248] {
                let sib = emit_gemm_ptx(&GemmCodegenSpec {
                    symbol: format!("wide_{tn}"),
                    target_sm: sm,
                    dtype: MmaDType::NvFp4,
                    tile_m: 128,
                    tile_n: tn,
                    tile_k: 64,
                    stages: 2,
                    cluster_ctas: 1,
                    swizzle: SwizzleMode::B32,
                    uses_cta_group_2: false,
                    uses_pdl: pdl,
                    allow_nonportable_cluster: false,
                })
                .unwrap();
                check_clean_cubin(
                    &format!("gemm_sibling_dc_nvfp4_n{tn}"),
                    &sib.ptx_text,
                    sm,
                    &sib.module.kernels[0].name,
                    &ptxas,
                    &scratch,
                    &mut failures,
                );
            }

            let lone_n192 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                epilogue: GemmEpilogue::SwigluPacked,
                output_dtype: GemmOutputDType::MxFp8,
                m: 512,
                n: 384,
                k: 64,
                requested_tile_n: 192,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_swiglu_mxfp8_n192",
                &lone_n192.ptx_text,
                sm,
                &lone_n192.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let sw_tail24 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                m: 128,
                n: 48,
                k: 64,
                epilogue: GemmEpilogue::SwigluPacked,
                requested_tile_m: 128,
                requested_tile_n: 24,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_swiglu_tail24",
                &sw_tail24.ptx_text,
                sm,
                &sw_tail24.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let sw_fp4 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::NvFp4,
                epilogue: GemmEpilogue::SwigluPacked,
                tiled_scales: true,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_blackwell_swiglu_nvfp4",
                &sw_fp4.ptx_text,
                sm,
                &sw_fp4.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        if matches!(sm, TargetSm::Sm120a) {
            let sm120_nvfp4 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::NvFp4,
                scale_mode: GemmScaleMode::BlockScaledNvFp4,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_nvfp4_block_scaled",
                &sm120_nvfp4.ptx_text,
                sm,
                &sm120_nvfp4.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let sm120_mxfp8 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::BlockScaledMxFp8,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_mxfp8_block_scaled",
                &sm120_mxfp8.ptx_text,
                sm,
                &sm120_mxfp8.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let sm120_fp4_k80 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::NvFp4,
                scale_mode: GemmScaleMode::None,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                m: 128,
                n: 64,
                k: 80,
                persistent: false,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_nvfp4_k80_nontma",
                &sm120_fp4_k80.ptx_text,
                sm,
                &sm120_fp4_k80.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let sm120_step128_m128 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::StepScales1x128,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                requested_tile_m: 128,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_sm120_step128_lone_m128",
                &sm120_step128_m128.ptx_text,
                sm,
                &sm120_step128_m128.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        if matches!(sm, TargetSm::Sm89 | TargetSm::Sm90a | TargetSm::Sm120a) {
            let step128_other = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                dtype: MmaDType::F8E4M3,
                scale_mode: GemmScaleMode::StepScales1x128,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_step128_fp8",
                &step128_other.ptx_text,
                sm,
                &step128_other.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        if matches!(sm, TargetSm::Sm90a | TargetSm::Sm100a) {
            let unaligned_k65 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                m: 128,
                n: 128,
                k: 65,
                epilogue: GemmEpilogue::Plain,
                persistent: false,
                uses_pdl: false,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            assert!(!unaligned_k65.uses_tma);
            check_clean_cubin(
                "gemm_s4_unaligned_k65_non_tma",
                &unaligned_k65.ptx_text,
                sm,
                &unaligned_k65.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        if matches!(sm, TargetSm::Sm90a) {
            let h_nonpersist = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                m: 256,
                n: 128,
                k: 64,
                epilogue: GemmEpilogue::Plain,
                persistent: false,
                uses_pdl: false,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_hopper_nonpersist_odd_n",
                &h_nonpersist.ptx_text,
                sm,
                &h_nonpersist.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        if matches!(sm, TargetSm::Sm89 | TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a) {
            let f8_res_acc = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::F8E4M3,
                epilogue: GemmEpilogue::ResidualAdd,
                accumulate: true,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_f8e4m3_residual_accumulate",
                &f8_res_acc.ptx_text,
                sm,
                &f8_res_acc.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let mx = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::MxFp8,
                epilogue: GemmEpilogue::Plain,
                tiled_scales: matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a),
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_mxfp8_epilogue",
                &mx.ptx_text,
                sm,
                &mx.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        let gmm = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            gather_mode: GemmGatherMode::GatheredRows,
            epilogue: GemmEpilogue::SwigluPacked,
            groups: 8,
            ..base_req
        },
        b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_gmm_gathered_swiglu",
            &gmm.ptx_text,
            sm,
            &gmm.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let gmm_acc = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            epilogue: GemmEpilogue::Plain,
            accumulate: true,
            groups: 8,
            ..base_req
        },
        b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_gmm_accumulate",
            &gmm_acc.ptx_text,
            sm,
            &gmm_acc.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let tgmm = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            kind: GemmKernelKind::GroupedTgmm,
            gather_mode: GemmGatherMode::GatheredSteps,
            epilogue: GemmEpilogue::Plain,
            output_dtype: GemmOutputDType::F32,
            accumulate: true,
            m: 1024,
            n: 128,
            k: 128,
            groups: 4,
            ..base_req
        },
        b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_tgmm_splitk_gathered_acc",
            &tgmm.ptx_text,
            sm,
            &tgmm.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let gmm_geglu = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
        req: GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            epilogue: GemmEpilogue::GegluPacked,
            groups: 8,
            ..base_req
        },
        b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_moe_gmm_seq_geglu",
            &gmm_geglu.ptx_text,
            sm,
            &gmm_geglu.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        // Theme #6: Split-K GEMV (unpaired 128x16, paired routed GeGLU 64x16 + narrow FP8/BF16,
        // and companion merge), LinearCe fwd + merge, and composable hooks fwd + derived VJP.
        let gemv_unp = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                epilogue: GemmEpilogue::Bias,
                output_dtype: GemmOutputDType::Bf16,
                m: 4,
                n: 2560,
                k: 5120,
                persistent: false,
                ..base_req
            },
            round_pre_act: false,
            requested_splits: 0,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_unpaired",
            &gemv_unp.ptx_text,
            sm,
            &gemv_unp.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let gemv_routed = emit_splitk_gemv_ptx(SplitKGemvSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemv,
                gather_mode: GemmGatherMode::GatheredRows,
                epilogue: GemmEpilogue::GegluPacked,
                output_dtype: GemmOutputDType::Bf16,
                m: 4,
                n: 5120,
                k: 2560,
                groups: 8,
                persistent: false,
                ..base_req
            },
            round_pre_act: true,
            requested_splits: 1,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_routed_geglu",
            &gemv_routed.ptx_text,
            sm,
            &gemv_routed.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let gemv_merge = emit_splitk_gemv_merge_ptx(SplitKGemvSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemvMerge,
                epilogue: GemmEpilogue::SwigluPacked,
                output_dtype: GemmOutputDType::Bf16,
                m: 4,
                n: 5120,
                k: 2560,
                persistent: false,
                ..base_req
            },
            round_pre_act: true,
            requested_splits: 4,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_merge_swiglu",
            &gemv_merge.ptx_text,
            sm,
            &gemv_merge.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let gemv_merge_rbias = emit_splitk_gemv_merge_ptx(SplitKGemvSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: GemmPlanRequest {
                kind: GemmKernelKind::SplitKGemvMerge,
                gather_mode: GemmGatherMode::GatheredRows,
                epilogue: GemmEpilogue::Bias,
                output_dtype: GemmOutputDType::Bf16,
                m: 8,
                n: 2560,
                k: 2560,
                groups: 8,
                persistent: false,
                ..base_req
            },
            round_pre_act: false,
            requested_splits: 4,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_splitk_gemv_merge_routed_bias",
            &gemv_merge_rbias.ptx_text,
            sm,
            &gemv_merge_rbias.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let lce_fwd = emit_linear_ce_fwd_ptx(LinearCeSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::LinearCe,
                epilogue: GemmEpilogue::Bias,
                output_dtype: GemmOutputDType::F32,
                m: 128,
                n: 151_936,
                k: 2560,
                persistent: false,
                ..base_req
            },
            round_logits: true,
            emit_best: true,
            keep_oob_logsumexp: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_linear_ce_fwd_bias_best",
            &lce_fwd.ptx_text,
            sm,
            &lce_fwd.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let lce_merge = emit_linear_ce_merge_ptx(LinearCeSpec {
            target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::LinearCeMerge,
                epilogue: GemmEpilogue::Plain,
                output_dtype: GemmOutputDType::F32,
                m: 128,
                n: 151_936,
                k: 2560,
                persistent: false,
                ..base_req
            },
            round_logits: false,
            emit_best: true,
            keep_oob_logsumexp: false,
        })
        .unwrap();
        check_clean_cubin(
            "gemm_s4_linear_ce_merge_best",
            &lce_merge.ptx_text,
            sm,
            &lce_merge.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let hook_spec = GemmHookKernelSpec {
            target_sm: sm,
            ops: vec![
                GemmHookOp::GatedMul {
                    gate_act: GemmGateActivation::Gelu,
                    pre_round: Some(ReductionIoDType::Bf16),
                },
                GemmHookOp::BiasCol { side_idx: 0 },
                GemmHookOp::ScaleConst { scale_bits: 0.5f32.to_bits() },
            ],
            out_dtype: ReductionIoDType::Bf16,
            cotangent_dtype: ReductionIoDType::Bf16,
            num_sides: 1,
            accurate: false,
            uses_pdl: pdl,
        };
        let (hk_fwd, _) = emit_gemm_hook_epilogue_ptx(&hook_spec).unwrap();
        check_clean_cubin(
            "gemm_s4_hook_epilogue_fwd",
            &hk_fwd.ptx_text,
            sm,
            &hk_fwd.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
        let (hk_vjp, _) = emit_gemm_hook_epilogue_vjp_ptx(&hook_spec).unwrap();
        check_clean_cubin(
            "gemm_s4_hook_epilogue_vjp",
            &hk_vjp.ptx_text,
            sm,
            &hk_vjp.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        if matches!(sm, TargetSm::Sm90a) {
            // Non-16-bit Hopper WGMMA (`F8E4M3` GMM/TGMM and `Tf32` LinearCe) must emit the exact
            // 3-scale-operand WGMMA form (no trailing `0, 0` transpose flags).
            for (label, k_gen) in [
                (
                    "gemm_s4_hopper_f8e4m3_gmm",
                    emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm,
                        dtype: MmaDType::F8E4M3,
                        output_dtype: GemmOutputDType::Bf16,
                        epilogue: GemmEpilogue::Plain,
                        m: 128,
                        n: 256,
                        k: 128,
                        groups: 4,
                        ..base_req
                    },
                    b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
                    .unwrap(),
                ),
                (
                    "gemm_s4_hopper_f8e4m3_tgmm",
                    emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedTgmm,
                        dtype: MmaDType::F8E4M3,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        m: 128,
                        n: 256,
                        k: 128,
                        groups: 4,
                        ..base_req
                    },
                    b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
                    .unwrap(),
                ),
                (
                    "gemm_s4_hopper_tf32_linear_ce",
                    emit_linear_ce_fwd_ptx(LinearCeSpec {
                        target_sm: sm,
                        req: GemmPlanRequest {
                            kind: GemmKernelKind::LinearCe,
                            dtype: MmaDType::Tf32,
                            output_dtype: GemmOutputDType::F32,
                            epilogue: GemmEpilogue::Plain,
                            m: 128,
                            n: 256,
                            k: 128,
                            persistent: false,
                            ..base_req
                        },
                        round_logits: false,
                        emit_best: true,
                        keep_oob_logsumexp: false,
                    })
                    .unwrap(),
                ),
            ] {
                check_clean_cubin(
                    label,
                    &k_gen.ptx_text,
                    sm,
                    &k_gen.module.kernels[0].name,
                    &ptxas,
                    &scratch,
                    &mut failures,
                );
            }
        }

        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            // `Tcgen05Rings64` 2D stream `halves_swizzle` (`M=64, N=192, K=128` -> `B64`).
            let halves = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                m: 64,
                n: 192,
                k: 128,
                requested_tile_m: 64,
                requested_tile_n: 192,
                requested_tile_k: 128,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_tcgen05_rings64_halves_swizzle_192",
                &halves.ptx_text,
                sm,
                &halves.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            // Odd-K (`K=65`) non-TMA `mma.sync` fallback on Blackwell DC for both `GroupedGmm` & `LinearCe`.
            let odd_gmm = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                m: 128,
                n: 256,
                k: 65,
                groups: 4,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_odd_k65_gmm",
                &odd_gmm.ptx_text,
                sm,
                &odd_gmm.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            let odd_lce = emit_linear_ce_fwd_ptx(LinearCeSpec {
                target_sm: sm,
                req: GemmPlanRequest {
                    kind: GemmKernelKind::LinearCe,
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    m: 128,
                    n: 256,
                    k: 65,
                    persistent: false,
                    ..base_req
                },
                round_logits: false,
                emit_best: false,
                keep_oob_logsumexp: false,
            })
            .unwrap();
            check_clean_cubin(
                "gemm_s4_dc_odd_k65_linear_ce",
                &odd_lce.ptx_text,
                sm,
                &odd_lce.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            let m64_n48 = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                m: 64,
                n: 48,
                k: 64,
                output_dtype: GemmOutputDType::F32,
                persistent: false,
                requested_tile_m: 64,
                requested_tile_n: 48,
                requested_tile_k: 64,
                ..base_req
            },
            b_kn: false, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            assert!(!m64_n48.uses_tma && m64_n48.formal_abi.tma_expectations.is_empty());
            check_clean_cubin(
                "gemm_s4_dc_m64_n48_k64_non_tma",
                &m64_n48.ptx_text,
                sm,
                &m64_n48.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            // Zero-copy N-minor `b_kn = true` (`B[K, N]` / `W[G, K, N]`): dense BF16, SwiGLU,
            // FP8, unaligned-N (`N=260`), and grouped `gmm` (`W[8, K, N]`, `SwigluPacked` + gather).
            for (tag, ep, dt, n_dim) in [
                ("gemm_kn_bf16", GemmEpilogue::Plain, MmaDType::Bf16, 4096u32),
                ("gemm_kn_swiglu", GemmEpilogue::SwigluPacked, MmaDType::Bf16, 4096u32),
                ("gemm_kn_fp8", GemmEpilogue::Plain, MmaDType::F8E4M3, 512u32),
                ("gemm_kn_unaligned_n260", GemmEpilogue::Plain, MmaDType::Bf16, 260u32),
            ] {
                let kn_k = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
                req: GemmPlanRequest {
                    dtype: dt,
                    output_dtype: GemmOutputDType::Bf16,
                    epilogue: ep,
                    m: 512,
                    n: n_dim,
                    k: 512,
                    ..base_req
                },
                b_kn: true, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
                .unwrap();
                check_clean_cubin(
                    tag,
                    &kn_k.ptx_text,
                    sm,
                    &kn_k.module.kernels[0].name,
                    &ptxas,
                    &scratch,
                    &mut failures,
                );
            }
            let gmm_kn = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                epilogue: GemmEpilogue::SwigluPacked,
                gather_mode: GemmGatherMode::GatheredRows,
                m: 512,
                n: 512,
                k: 256,
                groups: 8,
                ..base_req
            },
            b_kn: true, epilogue_scales: GemmEpilogueScales::default(), input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gmm_kn_swiglu_gath",
                &gmm_kn.ptx_text,
                sm,
                &gmm_kn.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            // Traced device-buffer tensor/column scales (+ NVFP4 output tensor scale buffer on Blackwell).
            let dev_scales = GemmEpilogueScales {
                has_a_tensor_scale: true,
                has_b_tensor_scale: true,
                has_b_column_scales: true,
                has_out_tensor_scale_buf: matches!(
                    sm,
                    TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
                ),
            };
            let sc_dense = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                output_dtype: if dev_scales.has_out_tensor_scale_buf {
                    GemmOutputDType::NvFp4
                } else {
                    GemmOutputDType::Bf16
                },
                epilogue: GemmEpilogue::SwigluPacked,
                m: 256,
                n: 256,
                k: 128,
                ..base_req
            },
            b_kn: false, epilogue_scales: dev_scales, input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gemm_traced_dev_scales_swiglu",
                &sc_dense.ptx_text,
                sm,
                &sc_dense.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            let sc_gmm = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
            req: GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                epilogue: GemmEpilogue::SwigluPacked,
                m: 256,
                n: 256,
                k: 128,
                groups: 4,
                ..base_req
            },
            b_kn: true, epilogue_scales: GemmEpilogueScales {
                has_a_tensor_scale: true,
                has_b_tensor_scale: true,
                has_b_column_scales: true,
                has_out_tensor_scale_buf: false,
            }, input_tiled_scales: false, round_pre_act: false })
            .unwrap();
            check_clean_cubin(
                "gmm_kn_traced_dev_scales_swiglu",
                &sc_gmm.ptx_text,
                sm,
                &sc_gmm.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
            // v0.1.6: rank-4/5 tiled input scales + block-scaled MXFP8/NVFP4 GroupedGmm & GroupedTgmm.
            if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a) {
                for (tag, dt, scale_mode, tiled_in) in [
                    ("dense_mxfp8_tiled_in", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, true),
                    ("dense_nvfp4_tiled_in", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, true),
                ] {
                    let k_dt = emit_stage4_gemm_ptx(Stage4GemmSpec { target_sm: sm,
                    req: GemmPlanRequest {
                        dtype: dt,
                        output_dtype: GemmOutputDType::Bf16,
                        scale_mode,
                        m: 256,
                        n: 256,
                        k: 256,
                        ..base_req
                    },
                    b_kn: false,
                    epilogue_scales: GemmEpilogueScales {
                        has_a_tensor_scale: true,
                        has_b_tensor_scale: true,
                        has_b_column_scales: false,
                        has_out_tensor_scale_buf: false,
                    }, input_tiled_scales: tiled_in, round_pre_act: false })
                    .unwrap();
                    check_clean_cubin(
                        tag,
                        &k_dt.ptx_text,
                        sm,
                        &k_dt.module.kernels[0].name,
                        &ptxas,
                        &scratch,
                        &mut failures,
                    );
                }
                for (tag, dt, scale_mode, ep, gath, tiled_in) in [
                    (
                        "gmm_mxfp8_tiled_gath",
                        MmaDType::F8E4M3,
                        GemmScaleMode::BlockScaledMxFp8,
                        GemmEpilogue::Plain,
                        GemmGatherMode::GatheredRows,
                        true,
                    ),
                    (
                        "gmm_nvfp4_tiled_swiglu",
                        MmaDType::NvFp4,
                        GemmScaleMode::BlockScaledNvFp4,
                        GemmEpilogue::SwigluPacked,
                        GemmGatherMode::None,
                        true,
                    ),
                ] {
                    let k_gmm = emit_grouped_gmm_ptx(GroupedGemmSpec { target_sm: sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedGmm,
                        dtype: dt,
                        output_dtype: GemmOutputDType::Bf16,
                        epilogue: ep,
                        scale_mode,
                        gather_mode: gath,
                        m: 256,
                        n: 256,
                        k: 256,
                        groups: 4,
                        ..base_req
                    },
                    b_kn: false,
                    epilogue_scales: GemmEpilogueScales {
                        has_a_tensor_scale: true,
                        has_b_tensor_scale: true,
                        has_b_column_scales: true,
                        has_out_tensor_scale_buf: false,
                    }, input_tiled_scales: tiled_in, round_pre_act: false })
                    .unwrap();
                    check_clean_cubin(
                        tag,
                        &k_gmm.ptx_text,
                        sm,
                        &k_gmm.module.kernels[0].name,
                        &ptxas,
                        &scratch,
                        &mut failures,
                    );
                }
                for (tag, dt, scale_mode, tiled_in) in [
                    ("tgmm_mxfp8_tiled", MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, true),
                    ("tgmm_nvfp4_tiled", MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, true),
                ] {
                    let k_tgmm = emit_grouped_tgmm_ptx(GroupedGemmSpec { target_sm: sm,
                    req: GemmPlanRequest {
                        kind: GemmKernelKind::GroupedTgmm,
                        dtype: dt,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: GemmEpilogue::Plain,
                        scale_mode,
                        gather_mode: GemmGatherMode::None,
                        m: 512,
                        n: 256,
                        k: 256,
                        groups: 4,
                        accumulate: true,
                        ..base_req
                    },
                    b_kn: false,
                    epilogue_scales: GemmEpilogueScales {
                        has_a_tensor_scale: true,
                        has_b_tensor_scale: true,
                        has_b_column_scales: true,
                        has_out_tensor_scale_buf: false,
                    }, input_tiled_scales: tiled_in, round_pre_act: false })
                    .unwrap();
                    check_clean_cubin(
                        tag,
                        &k_tgmm.ptx_text,
                        sm,
                        &k_tgmm.module.kernels[0].name,
                        &ptxas,
                        &scratch,
                        &mut failures,
                    );
                }
            }
        }
    }
    assert!(failures.is_empty(), "Stage 4 GEMM/MoE ptxas failures:\n{}", failures.join("\n"));
}

#[test]
fn ptxas_certifies_stage4_flash_decode_and_qsa_attention_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let pdl = matches!(
            sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        );
        let base_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
            dtype: MmaDType::Bf16,
            batch: 2,
            seq_q: 1,
            seq_kv: 8192,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 192,
            value_dim: 128,
            page_size: 16,
            mask: AttentionMask::SlidingWindow { window_size: 4096 },
            softcap: true,
            has_sinks: true,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: pdl,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let sp = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: base_req,
            kv_head_major_pages: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_decode_split_paged_sink_cap",
            &sp.ptx_text,
            sm,
            &sp.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let mg = emit_flash_decode_merge_ptx(FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeMerge,
                ..base_req
            },
            kv_head_major_pages: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_decode_merge",
            &mg.ptx_text,
            sm,
            &mg.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let qf = emit_qsa_attention_fwd_ptx(QsaAttentionSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::QsaForward,
                seq_q: 1024,
                seq_kv: 1024,
                page_size: 0,
                has_doc_ids: true,
                ..base_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_qsa_fwd_doc_sink_mla",
            &qf.ptx_text,
            sm,
            &qf.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let qb = emit_qsa_attention_bwd_ptx(QsaAttentionSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::QsaBackward,
                seq_q: 1024,
                seq_kv: 1024,
                page_size: 0,
                has_doc_ids: true,
                ..base_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_qsa_bwd_doc_sink_mla",
            &qb.ptx_text,
            sm,
            &qb.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }

    // Absorbed MLA `Dqk=576 (512+64), Dv=512` on Blackwell B300 + tight-SMEM auto prefill on L4 (`sm_89`).
    if ptxas_supports_target(fp.version, TargetSm::Sm103a) {
        let mla576_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
            dtype: MmaDType::Bf16,
            batch: 4,
            seq_q: 2,
            seq_kv: 4096,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 576,
            value_dim: 512,
            page_size: 16,
            mask: AttentionMask::Causal,
            softcap: true,
            has_sinks: true,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: true,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let sp576 = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: mla576_req,
            kv_head_major_pages: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_decode_split_mla576",
            &sp576.ptx_text,
            TargetSm::Sm103a,
            &sp576.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
        let qb576 = emit_qsa_attention_bwd_ptx(QsaAttentionSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::QsaBackward,
                seq_q: 128,
                seq_kv: 128,
                page_size: 0,
                has_doc_ids: true,
                ..mla576_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_qsa_bwd_mla576",
            &qb576.ptx_text,
            TargetSm::Sm103a,
            &qb576.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }
    if ptxas_supports_target(fp.version, TargetSm::Sm89) {
        let l4_hw = rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(TargetSm::Sm89).unwrap();
        let l4_plan = rime_ptx::codegen::attention::derive_attention_plan(
            AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                dtype: MmaDType::Bf16,
                batch: 1,
                seq_q: 256,
                seq_kv: 256,
                num_q_heads: 8,
                num_kv_heads: 4,
                head_dim: 192,
                value_dim: 192,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: true,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 0,
            },
            l4_hw,
        )
        .unwrap();
        let l4_gen = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "rime_attn_l4_d192_auto".into(),
            target_sm: TargetSm::Sm89,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: l4_plan.block_q,
            block_kv: l4_plan.block_kv,
            head_dim: l4_plan.head_dim,
            stages: l4_plan.stages,
            cluster_ctas: l4_plan.cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: l4_plan.uses_cta_group_2,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: true,
            gqa_ratio: l4_plan.gqa_ratio,
            swizzle: l4_plan.swizzle,
        })
        .unwrap();
        check_clean_cubin(
            "attn_s4_l4_d192_auto_prefill",
            &l4_gen.ptx_text,
            TargetSm::Sm89,
            &l4_gen.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }

    // Theme #7: Tensor-core GQA-packed DecodeDirect + DecodeSplitKv, LDG.E.128 MLA 576/512
    // DecodeDirect, and Tensor-core QSA Forward + Q-Stationary Backward across ALL 6 NVIDIA SMs.
    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let pdl = matches!(sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a);
        let tc_dec_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeDirect,
            dtype: MmaDType::Bf16,
            batch: 1,
            seq_q: 1,
            seq_kv: 65536,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            value_dim: 128,
            page_size: 16,
            mask: AttentionMask::SlidingWindow { window_size: 8192 },
            softcap: true,
            has_sinks: true,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: pdl,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let dec_dir = rime_ptx::codegen::attention::emit_flash_decode_direct_ptx(FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: tc_dec_req,
            kv_head_major_pages: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_t7_tc_decode_direct",
            &dec_dir.ptx_text,
            sm,
            &dec_dir.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
        let dec_sp = emit_flash_decode_split_kv_ptx(FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeSplitKv,
                ..tc_dec_req
            },
            kv_head_major_pages: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_t7_tc_decode_split",
            &dec_sp.ptx_text,
            sm,
            &dec_sp.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
        let tc_qsa_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::QsaForward,
            dtype: MmaDType::Bf16,
            batch: 2,
            seq_q: 1024,
            seq_kv: 1024,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            value_dim: 128,
            page_size: 0,
            mask: AttentionMask::Causal,
            softcap: true,
            has_sinks: true,
            has_doc_ids: true,
            accurate: false,
            uses_pdl: pdl,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let qsa_f = emit_qsa_attention_fwd_ptx(QsaAttentionSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: tc_qsa_req,
        })
        .unwrap();
        check_clean_cubin(
            "attn_t7_tc_qsa_fwd",
            &qsa_f.ptx_text,
            sm,
            &qsa_f.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
        let qsa_b = emit_qsa_attention_bwd_ptx(QsaAttentionSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::QsaBackward,
                ..tc_qsa_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "attn_t7_tc_qsa_bwd",
            &qsa_b.ptx_text,
            sm,
            &qsa_b.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }
    if ptxas_supports_target(fp.version, TargetSm::Sm103a) {
        let mla_dir = rime_ptx::codegen::attention::emit_flash_decode_direct_ptx(FlashDecodeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                dtype: MmaDType::Bf16,
                batch: 1,
                seq_q: 1,
                seq_kv: 65536,
                num_q_heads: 32,
                num_kv_heads: 4,
                head_dim: 576,
                value_dim: 512,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: true,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 0,
            },
            kv_head_major_pages: false,
        })
        .unwrap();
        check_clean_cubin(
            "attn_t7_mla576_decode_direct",
            &mla_dir.ptx_text,
            TargetSm::Sm103a,
            &mla_dir.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );
    }
    assert!(
        failures.is_empty(),
        "Stage 4 FlashDecoding/QSA ptxas failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn ptxas_certifies_stage4_recurrence_step_bwd_and_conv1d_across_all_nvidia_sms_zero_spills() {
    let Some(ptxas) = resolve_ptxas() else {
        return;
    };
    let fp = fingerprint_ptxas(&ptxas, &[]).expect("fingerprint ptxas");
    require_blackwell_targets_if_enforced(fp.version);
    let scratch = scratch_root();
    let mut failures = Vec::new();

    for sm in [
        TargetSm::Sm80,
        TargetSm::Sm89,
        TargetSm::Sm90a,
        TargetSm::Sm100a,
        TargetSm::Sm103a,
        TargetSm::Sm120a,
    ] {
        if !ptxas_supports_target(fp.version, sm) {
            continue;
        }
        let pdl = matches!(
            sm,
            TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm120a
        );
        let base_req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStep,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerKeyDim,
            delta_rule: true,
            batch: 2,
            seq_len: 1,
            num_heads: 16,
            key_dim: 128,
            value_dim: 128,
            conv_width: 0,
            has_skip: true,
            has_state_in: true,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: pdl,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        let step_k = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: base_req,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pkd_delta_skip",
            &step_k.ptx_text,
            sm,
            &step_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let step_stateless = emit_recurrence_step_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                has_state_in: false,
                has_state_out: false,
                ..base_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pkd_delta_stateless",
            &step_stateless.ptx_text,
            sm,
            &step_stateless.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let bwd_k = emit_recurrence_bwd_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentBackward,
                seq_len: 64,
                has_skip: true,
                has_state_out: true,
                ..base_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_bwd_pkd_delta_skip_dhf",
            &bwd_k.ptx_text,
            sm,
            &bwd_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let bwd_lin = emit_recurrence_bwd_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentBackward,
                decay: DecayKind::PerHead,
                delta_rule: false,
                seq_len: 64,
                has_skip: true,
                has_state_out: false,
                ..base_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_bwd_phd_linear_skip",
            &bwd_lin.ptx_text,
            sm,
            &bwd_lin.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        for w in [4u32, 16u32, 31u32] {
            let conv_base = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dFwd,
                dtype: MmaDType::Bf16,
                decay: DecayKind::None,
                delta_rule: false,
                batch: 2,
                seq_len: 256,
                num_heads: 1,
                key_dim: 1,
                value_dim: 2560,
                conv_width: w,
                has_skip: false,
                has_state_in: true,
                has_state_out: true,
                has_silu: true,
                has_bias: true,
                accurate: false,
                uses_pdl: pdl,
                requested_chunk_size: 0,
                requested_value_block: 0,
            };
            let cf = emit_depthwise_conv1d_fwd_ptx(DepthwiseConv1dSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: conv_base,
            })
            .unwrap();
            check_clean_cubin(
                &format!("rec_s4_conv1d_fwd_w{w}_silu_state_2560"),
                &cf.ptx_text,
                sm,
                &cf.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );

            let cb = emit_depthwise_conv1d_bwd_ptx(DepthwiseConv1dSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: RecurrencePlanRequest {
                    kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
                    has_state_out: true,
                    ..conv_base
                },
            })
            .unwrap();
            check_clean_cubin(
                &format!("rec_s4_conv1d_bwd_w{w}_silu_dsin_dsout_2560"),
                &cb.ptx_text,
                sm,
                &cb.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        // Theme #8: Forked/checkpointed state-pool decode (`LDG.E.128`), chunked GDN/KDA/SSD
        // backward (`ChunkBwdDqDh` + `ChunkBwdWyKey` `vq=128` held-sum on B300/H100), composable
        // `rows` chains, `top_k_mask`, and 2-level hierarchical chunked prefix scan (`add` & `affine`).
        let pool_k = emit_recurrence_step_pool_ptx(RecurrenceStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentStepPool,
                ..base_req
            },
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_step_pool_pkd_delta_ldg128",
            &pool_k.ptx_text,
            sm,
            &pool_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let cbwd_dim = if matches!(sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a) {
            128u32
        } else {
            64u32
        };
        let cbwd_base = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::ChunkBwdDqDh,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerHead,
            delta_rule: true,
            batch: 2,
            seq_len: 256,
            num_heads: 8,
            key_dim: cbwd_dim,
            value_dim: 128,
            conv_width: 0,
            has_skip: false,
            has_state_in: false,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: pdl,
            requested_chunk_size: 64,
            requested_value_block: 0,
        };
        let dqdh_k = emit_recurrence_chunk_bwd_dq_dh_ptx(ChunkRecurrenceBwdSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: cbwd_base,
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_chunk_bwd_dq_dh",
            &dqdh_k.ptx_text,
            sm,
            &dqdh_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let wykey_k = emit_recurrence_chunk_bwd_wy_key_ptx(ChunkRecurrenceBwdSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::ChunkBwdWyKey,
                has_state_out: false,
                ..cbwd_base
            },
        })
        .unwrap();
        check_clean_cubin(
            "rec_s4_chunk_bwd_wy_key_vq_held",
            &wykey_k.ptx_text,
            sm,
            &wykey_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let rch_k = emit_row_chain_ptx(
            RowChainSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::RmsNorm { has_weight: true, weight_offset: true },
                num_sides: 2,
                num_aux_outs: 1,
                eps_bits: 1e-6f32.to_bits(),
                accurate: false,
                uses_pdl: pdl,
                threads_per_block: 0,
                row_width_hint: 2560,
            },
            &[RowChainOp::AddSide(0), RowChainOp::TeeAuxOut(0)],
            &[RowChainOp::Silu, RowChainOp::MulSide(1)],
        )
        .unwrap();
        check_clean_cubin(
            "rows_s4_chain_rmsnorm_silu_mul",
            &rch_k.ptx_text,
            sm,
            &rch_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        let tkm_k = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            top_k: 100,
            emit_indices: true,
            emit_values: true,
            has_keep: false,
            mask_output: false,
            uses_pdl: pdl,
            threads_per_block: 0,
        })
        .unwrap();
        check_clean_cubin(
            "rows_s4_top_k_mask_k100",
            &tkm_k.ptx_text,
            sm,
            &tkm_k.module.kernels[0].name,
            &ptxas,
            &scratch,
            &mut failures,
        );

        for (tag, op, excl, rev) in [
            ("rows_s4_prefix_scan_add_rev", PrefixScanOp::Add, true, true),
            ("rows_s4_prefix_scan_affine_fwd", PrefixScanOp::Affine, false, false),
        ] {
            let sc_k = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
                target_sm: sm,
                op,
                exclusive: excl,
                reverse: rev,
                emit_chunk_totals: true,
                has_carry_in: true,
                uses_pdl: pdl,
                threads_per_block: 0,
            })
            .unwrap();
            check_clean_cubin(
                tag,
                &sc_k.ptx_text,
                sm,
                &sc_k.module.kernels[0].name,
                &ptxas,
                &scratch,
                &mut failures,
            );
        }

        // Asymmetric V-swizzle & unpadded T=192 chunked recurrence certs on Blackwell DC.
        if matches!(sm, TargetSm::Sm100a | TargetSm::Sm103a) {
            for (tag, stage, c, dk, vb, swz) in [
                ("rec_s4_intra_t192_c64_dk128", RecurrenceStage::IntraChunkSolve, 64u32, 128u32, 128u32, SwizzleMode::B128),
                ("rec_s4_intra_dk128_dv32", RecurrenceStage::IntraChunkSolve, 128, 128, 32, SwizzleMode::B128),
                ("rec_s4_state_dk128_dv8", RecurrenceStage::InterChunkState, 64, 128, 8, SwizzleMode::B128),
                ("rec_s4_out_dk384_dv64", RecurrenceStage::ChunkOutput, 64, 384, 64, SwizzleMode::B128),
            ] {
                let g = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                    symbol: format!("{tag}_{}", sm.ptx_arch_name().unwrap()),
                    target_sm: sm,
                    stage,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    dtype: MmaDType::Bf16,
                    chunk_size: c,
                    key_dim: dk,
                    value_block: vb,
                    stages: 2,
                    uses_pdl: pdl,
                    swizzle: swz,
                })
                .unwrap();
                check_clean_cubin(tag, &g.ptx_text, sm, &g.module.kernels[0].name, &ptxas, &scratch, &mut failures);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Stage 4 Recurrence/Conv1d ptxas failures:\n{}",
        failures.join("\n")
    );
}
